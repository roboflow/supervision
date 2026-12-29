"""Private image-operation and image-I/O fallbacks."""

from __future__ import annotations

import io
import math
import os
import struct
import zlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from supervision._cv2._common import _cast_array_like_opencv
from supervision._cv2.constants import (
    _BORDER_CONSTANT,
    _IMREAD_COLOR,
    _IMREAD_GRAYSCALE,
    _IMREAD_UNCHANGED,
    _INTER_LINEAR,
    _INTER_NEAREST,
)
from supervision.utils.internal import warn_deprecated


def _flip(src: npt.NDArray[Any], flipCode: int) -> npt.NDArray[Any]:
    """Flip an image vertically, horizontally, or along both axes.

    Flip direction follows the sign of `flipCode`, as in `cv2.flip`: `0` flips
    vertically, any positive code flips horizontally, and any negative code flips along
    both axes. The camelCase `flipCode` mirrors `cv2.flip(src, flipCode)` so keyword
    calls bind on both backends; keep it when editing.
    """
    if flipCode == 0:
        axes: tuple[int, ...] = (0,)
    elif flipCode > 0:
        axes = (1,)
    else:
        axes = (0, 1)
    return np.ascontiguousarray(np.flip(src, axis=axes))


def _copy_make_border(
    image: npt.NDArray[Any],
    top: int,
    bottom: int,
    left: int,
    right: int,
    border_type: int,
    value: int | float | Sequence[int | float] = 0,
) -> npt.NDArray[Any]:
    """Add a constant border around an image."""
    if border_type != _BORDER_CONSTANT:
        raise ValueError("Only BORDER_CONSTANT is supported by the fallback")
    if min(top, bottom, left, right) < 0:
        raise ValueError("Border sizes must be non-negative")

    height, width = image.shape[:2]
    shape = (height + top + bottom, width + left + right, *image.shape[2:])

    # OpenCV's Scalar(v) fills only channel 0 and zero-pads the rest for
    # multichannel images — a bare scalar is treated the same as a
    # length-1 sequence, not broadcast to every channel.
    sequence_value = value if isinstance(value, Sequence) else (value,)
    values = np.asarray(sequence_value).reshape(-1)
    if image.ndim == 2:
        fill_value: Any = (
            _cast_array_like_opencv(values[:1], image.dtype)[0] if values.size else 0
        )
    else:
        fill = np.zeros(image.shape[2], dtype=image.dtype)
        fill_count = min(values.size, image.shape[2])
        if fill_count > 0:
            fill[:fill_count] = _cast_array_like_opencv(
                values[:fill_count], image.dtype
            )
        # A scalar fill avoids broadcasting a repeated BGR triplet per pixel.
        if (
            # A multichannel uint8 image, the BGR frame case the comment above names.
            image.ndim == 3
            and image.dtype == np.uint8
            # All channels equal, so a scalar fits; `fill.size` guards `fill[0]`.
            and fill.size
            and np.all(fill == fill[0])
        ):
            fill_value = fill[0]
        else:
            fill_value = fill.reshape((1, 1, -1))

    result = np.full(shape, fill_value, dtype=image.dtype)
    result[top : top + height, left : left + width] = image
    return result


# OpenCV's `addWeighted` blends these depths in float32 rather than float64.
_FLOAT32_BLEND_DTYPES = tuple(
    np.dtype(dtype) for dtype in (np.uint8, np.int8, np.uint16, np.int16, np.float32)
)


def _fused_multiply_add_float32(
    values: npt.NDArray[Any], weight: np.float64, addend: npt.NDArray[Any] | np.float64
) -> npt.NDArray[np.float32]:
    """Compute `values * weight + addend` with a single rounding to float32.

    `values` holds 8-bit, 16-bit or float32 numbers and `weight` and `addend` are
    float32 numbers held as float64. The product is then exact in float64, but adding
    the addend can still round once to float64 and again to float32. That double
    rounding is wrong when the float64 sum lands on a float32 midpoint: the part the
    float64 sum dropped decides the direction. The dropped part is recovered exactly
    (Knuth's two-sum) and breaks the tie.

    Examples:
        The product `97 * weight` is `0.5 + 2**-25`, exactly between two float32
        numbers; the tiny addend tips the sum to the upper one:

        ```pycon
        >>> values = np.array([97.0])
        >>> weight = np.float64(172961 / 2**25)
        >>> fused = _fused_multiply_add_float32(values, weight, np.array([2.0**-60]))
        >>> bool(fused[0] == 0.5 + 2**-24)
        True

        ```
    """
    product = values.astype(np.float64) * weight
    total = product + addend
    # Two-sum: `error` is exactly what rounding `product + addend` to float64 lost.
    virtual = total - product
    error = (product - (total - virtual)) + (addend - virtual)
    rounded = total.astype(np.float32)
    above = total > rounded
    # The float32 neighbour on the side of the float64 sum, and the midpoint between.
    neighbour = np.nextafter(
        rounded, np.where(above, np.inf, -np.inf).astype(np.float32)
    )
    midpoint = (rounded.astype(np.float64) + neighbour.astype(np.float64)) / 2
    # On a tie the nearest-even choice stands unless the lost part pushes away from it.
    away = (total == midpoint) & ((error > 0) == above) & (error != 0)
    fused: npt.NDArray[np.float32] = np.where(away, neighbour, rounded)
    return fused


def _blend_like_opencv_float32(
    src1: npt.NDArray[Any],
    alpha: float,
    src2: npt.NDArray[Any],
    beta: float,
    gamma: float,
) -> npt.NDArray[np.float32]:
    """Compute `src1 * alpha + src2 * beta + gamma` the way OpenCV's SIMD loop does.

    The weights are cast to float32 and the sum is taken with two fused multiply-adds,
    `fma(src1, alpha, fma(src2, beta, gamma))`, each rounded once to float32 by
    :func:`~supervision._cv2._image._fused_multiply_add_float32`. Float32 images take
    the same path.
    """
    alpha32, beta32, gamma32 = (
        np.float64(np.float32(value)) for value in (alpha, beta, gamma)
    )
    with np.errstate(invalid="ignore", over="ignore"):
        inner = _fused_multiply_add_float32(src2, beta32, gamma32)
        return _fused_multiply_add_float32(src1, alpha32, inner.astype(np.float64))


_ADD_WEIGHTED_STRIP_ROWS = 64
_UINT8_LUT_SIZE = 256**2
# Leave headroom for rounding both products and their sum for any uint8 pair.
_UINT8_LUT_MAX_WEIGHT = float(np.finfo(np.float32).max) / 1024


@lru_cache(maxsize=64)
def _uint8_add_weighted_lut(
    alpha32: float, beta32: float, gamma32: float
) -> npt.NDArray[np.uint8]:
    """Build a bit-exact 256x256 lookup table for uint8 `addWeighted`.

    Evaluates the exact OpenCV float32 FMA emulation over all 65,536 uint8 pairs once
    per `(alpha, beta, gamma)` weight tuple so full-frame blends reduce to indexed
    lookups without allocating float64 frame temporaries.
    """
    values = np.arange(256, dtype=np.uint8)
    src1_grid = np.broadcast_to(values[:, np.newaxis], (256, 256))
    src2_grid = np.broadcast_to(values[np.newaxis, :], (256, 256))
    return cast(
        npt.NDArray[np.uint8],
        _cast_array_like_opencv(
            _blend_like_opencv_float32(src1_grid, alpha32, src2_grid, beta32, gamma32),
            np.dtype(np.uint8),
        ),
    )


def _can_stream_blend(
    first: npt.NDArray[Any], second: npt.NDArray[Any], dst: npt.NDArray[Any]
) -> bool:
    """Check whether strip writes preserve all future reads and destination order."""
    if not dst.flags.c_contiguous:
        return False
    address = dst.__array_interface__["data"][0]
    # Each source is unrelated to `dst` or is `dst`, so no write alters unread rows.
    return all(
        # The buffers cannot overlap, so writing `dst` never touches this source.
        not np.may_share_memory(src, dst)
        # Same buffer as `dst` (start, dtype, layout), so each strip is read first.
        or (
            src.flags.c_contiguous
            and src.dtype == dst.dtype
            and src.__array_interface__["data"][0] == address
        )
        for src in (first, second)
    )


def _add_weighted(
    src1: npt.NDArray[Any],
    alpha: float,
    src2: npt.NDArray[Any],
    beta: float,
    gamma: float,
    dst: npt.NDArray[Any] | None = None,
    dtype: int | None = None,
) -> npt.NDArray[Any]:
    """Blend two arrays with OpenCV-compatible saturation and optional mutation."""
    if dtype is not None and dtype != -1:
        raise ValueError(
            "addWeighted fallback only supports the default output depth; "
            f"unsupported dtype: {dtype}"
        )
    if src1.shape != src2.shape:
        raise ValueError("addWeighted inputs must have equal shapes")

    # Lookup-table path for large uint8 pairs; anything else takes the float branches.
    if (
        # A large input, since smaller ones skip the 65,536-entry table.
        src1.size >= _UINT8_LUT_SIZE
        # Both inputs are uint8, the only pairs the table is indexed by.
        and src1.dtype == np.uint8
        and src2.dtype == np.uint8
        # No destination, or one shaped like the inputs: strips fill `dst` by row.
        and (dst is None or dst.shape == src1.shape)
        # The full table evaluates pairs absent from the inputs, including zeros.
        and np.geterr()["under"] == "ignore"
        # Finite weights small enough to leave float32 rounding headroom for any pair.
        and all(
            math.isfinite(weight) and abs(weight) <= _UINT8_LUT_MAX_WEIGHT
            for weight in (alpha, beta, gamma)
        )
    ):
        plain = type(src1) is np.ndarray and type(src2) is np.ndarray
        weights = (
            float(np.float32(alpha)),
            float(np.float32(beta)),
            float(np.float32(gamma)),
        )
        # Each uint16 intermediate uses twice the storage of a source byte.
        # Limit the new temporaries to about 128 KiB each for ordinary frames.
        strip = _ADD_WEIGHTED_STRIP_ROWS
        if plain and src1.ndim >= 2:
            strip = max(1, min(strip, (1 << 16) // src1[0].size))
        # Special case: a 0.5/0.5 ndarray average into a new array, in integer strips.
        if plain and weights == (0.5, 0.5, 0.0) and dst is None and src1.ndim >= 2:
            # Half-integer ties round to the even neighbor. Increment the sum
            # before halving when the low bit of its integer half is set.
            averaged = np.empty(src1.shape, dtype=np.uint8)
            for start in range(0, src1.shape[0], strip):
                rows = slice(start, start + strip)
                total = np.add(src1[rows], src2[rows], dtype=np.uint16)
                total += (total >> 1) & 1
                total >>= 1
                averaged[rows] = total
            return averaged
        lut = _uint8_add_weighted_lut(*weights)
        # Stream in row strips to keep temporaries small; else look up the whole frame.
        if (
            # Tall enough to cut into more than one strip of rows.
            src1.ndim >= 2
            and src1.shape[0] > _ADD_WEIGHTED_STRIP_ROWS
            # A fresh output, or a `dst` no strip write can corrupt for later strips.
            and (dst is None or _can_stream_blend(src1, src2, dst))
        ):
            target = dst if dst is not None else np.empty(src1.shape, dtype=np.uint8)
            for start in range(0, src1.shape[0], strip):
                stop = min(start + strip, src1.shape[0])
                # Case: an ndarray subclass uses 2-D indexing, not the packed index.
                if not plain:
                    target[start:stop] = lut[src1[start:stop], src2[start:stop]]
                    continue
                indices = np.left_shift(src1[start:stop], 8, dtype=np.uint16)
                indices |= src2[start:stop]
                target[start:stop] = lut.ravel()[indices]
            return target
        # Materialize the lookup before writing an overlapping destination.
        result = lut[src1, src2]
    elif src1.dtype in _FLOAT32_BLEND_DTYPES:
        result = _cast_array_like_opencv(
            _blend_like_opencv_float32(src1, alpha, src2, beta, gamma), src1.dtype
        )
    else:
        result = _cast_array_like_opencv(
            src1.astype(np.float64) * alpha + src2.astype(np.float64) * beta + gamma,
            src1.dtype,
        )

    if dst is not None:
        dst[...] = result
        return dst
    return np.asarray(result, order="C")


def _convert_scale_abs(
    image: npt.NDArray[Any], alpha: float = 1, beta: float = 0
) -> npt.NDArray[np.uint8]:
    """Scale, offset, take the absolute value, and saturate to uint8.

    OpenCV does this arithmetic in float32 for every source depth, with `alpha` and
    `beta` cast to float32 first, so the value is rounded to float32 before the final
    round-half-to-even. Doing it in float64 lands on the other side of a `.5` tie for
    inputs like `95 * 1.3`, which is `123.5` in float64 but just under it in float32.
    OpenCV's SIMD path computes `src * alpha + beta` as one fused multiply-add, so
    the product is not rounded on its own: `38 * 1.3 + 0.1` gives `50`, while
    rounding the product to float32 first gives `49`. The fused helper also preserves
    small offsets that a float64 addition could lose at a float32 midpoint.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        fused = _fused_multiply_add_float32(
            image.astype(np.float32),
            np.float64(np.float32(alpha)),
            np.float64(np.float32(beta)),
        )
        values = np.abs(fused)
    return _cast_array_like_opencv(values, np.dtype(np.uint8))


def _mean(
    image: npt.NDArray[Any], mask: npt.NDArray[Any] | None = None
) -> tuple[float, float, float, float]:
    """Return OpenCV's four-value mean with float64 accumulation."""
    if mask is None:
        selected = (
            image.reshape(-1, 1)
            if image.ndim == 2
            else image.reshape(-1, image.shape[2])
        )
    else:
        if mask.shape != image.shape[:2]:
            raise ValueError("Mean mask must match the image height and width")
        selected = image[mask != 0]
        if image.ndim == 2:
            selected = selected.reshape(-1, 1)
    if selected.size == 0:
        means = np.zeros(4, dtype=np.float64)
    else:
        means = np.zeros(4, dtype=np.float64)
        # OpenCV multiplies the sum by `1. / count` rather than dividing by
        # the count, so a 7x7 block of 100 averages to 99.99999999999999.
        sums = np.sum(selected, axis=0, dtype=np.float64)
        means[: selected.shape[1]] = sums * (1.0 / selected.shape[0])
    return cast(
        tuple[float, float, float, float],
        tuple(float(value) for value in means),
    )


def _resize(
    src: npt.NDArray[Any],
    dsize: tuple[int, int] | None,
    fx: float = 0,
    fy: float = 0,
    interpolation: int = _INTER_LINEAR,
) -> npt.NDArray[Any]:
    """Resize with OpenCV-compatible nearest or linear sampling."""
    source_height, source_width = src.shape[:2]
    width, height = dsize if dsize is not None else (0, 0)
    # Like OpenCV, when the size comes from `fx`/`fy`, pixels are mapped with
    # those factors rather than with the ratio of the rounded sizes.
    scale_from_factors = width == 0 or height == 0
    if scale_from_factors:
        width = round(source_width * fx)
        height = round(source_height * fy)
        # OpenCV copies the image unchanged when the size stays the same.
        scale_from_factors = (width, height) != (source_width, source_height)
    if min(width, height, source_width, source_height) <= 0:
        raise ValueError("Resize dimensions must be positive")
    if scale_from_factors:
        scale_x, scale_y = 1 / fx, 1 / fy
    else:
        # OpenCV steps through the source with the reciprocal of the size ratio
        # (`ifx = 1. / (dsize.width / ssize.width)`), whose rounding can put a
        # whole-number position such as 17 * 6 / 34 just below 3.0, so the
        # exact integer ratio would pick a different pixel there.
        scale_x = 1 / (width / source_width)
        scale_y = 1 / (height / source_height)

    if interpolation == _INTER_NEAREST:
        y_indices = np.floor(np.arange(height) * scale_y).astype(np.int64)
        x_indices = np.floor(np.arange(width) * scale_x).astype(np.int64)
        y_indices = np.minimum(y_indices, source_height - 1)
        x_indices = np.minimum(x_indices, source_width - 1)
        return np.ascontiguousarray(src[y_indices[:, np.newaxis], x_indices])

    if interpolation != _INTER_LINEAR:
        raise ValueError(f"Unsupported interpolation mode: {interpolation}")

    if src.dtype == np.uint8:
        if (width, height) == (source_width, source_height):
            # `cv2.resize` copies the image when the size does not change.
            return np.array(src, order="C", copy=True)
        if scale_from_factors and (fx, fy) == (0.5, 0.5):
            # OpenCV resizes an exact 2x reduction with its fast area path.
            return _resize_half_uint8(src, width, height)
        # At exact integer reductions the pixel centers have the same phase
        # throughout the image. Keep the general path where float32 no longer
        # represents every half-integer, or user factors determine the grid.
        if (
            # From `dsize`, not from scale factors that would set the sampling grid.
            not scale_from_factors
            # Exact ndarray and plain `int` sizes: a real buffer, exact products.
            and type(src) is np.ndarray
            and type(width) is int
            and type(height) is int
            # float32 still represents every half-integer pixel center.
            and max(source_height, source_width) <= 2**23
            # One whole factor >= 2 on both axes that divides both sizes exactly.
            and scale_x == scale_y
            and scale_x >= 2
            and scale_x == int(scale_x)
            and source_width == width * int(scale_x)
            and source_height == height * int(scale_x)
            # Grayscale or a 3-D image of up to four channels (gray, BGR, BGRA).
            and (src.ndim == 2 or (src.ndim == 3 and src.shape[2] <= 4))
        ):
            return _resize_integer_grid(src, int(scale_x))
        return _resize_linear_uint8(src, width, height, scale_x, scale_y)

    y = (np.arange(height) + 0.5) * scale_y - 0.5
    x = (np.arange(width) + 0.5) * scale_x - 0.5
    y_floor = np.floor(y).astype(np.int64)
    x_floor = np.floor(x).astype(np.int64)
    y0 = np.clip(y_floor, 0, source_height - 1)
    y1 = np.clip(y_floor + 1, 0, source_height - 1)
    x0 = np.clip(x_floor, 0, source_width - 1)
    x1 = np.clip(x_floor + 1, 0, source_width - 1)
    wy = y - y_floor
    wx = x - x_floor

    if src.ndim == 3:
        wx = wx[np.newaxis, :, np.newaxis]
    else:
        wx = wx[np.newaxis, :]
    resized = np.empty((height, width, *src.shape[2:]), dtype=src.dtype)
    channels = 1 if src.ndim == 2 else src.shape[2]
    block = max(1, _RESIZE_BLOCK_ELEMENTS // (width * channels))
    # Limit the four float64 sampling buffers to a block of output rows.
    for start in range(0, height, block):
        stop = min(start + block, height)
        rows0 = y0[start:stop, np.newaxis]
        rows1 = y1[start:stop, np.newaxis]
        weights = wy[start:stop]
        if src.ndim == 3:
            weights = weights[:, np.newaxis, np.newaxis]
        else:
            weights = weights[:, np.newaxis]
        top_left = src[rows0, x0].astype(np.float64)
        top_right = src[rows0, x1].astype(np.float64)
        bottom_left = src[rows1, x0].astype(np.float64)
        bottom_right = src[rows1, x1].astype(np.float64)
        values = (
            top_left * (1 - wx) * (1 - weights)
            + top_right * wx * (1 - weights)
            + bottom_left * (1 - wx) * weights
            + bottom_right * wx * weights
        )
        resized[start:stop] = _cast_array_like_opencv(values, src.dtype)
    return resized


# OpenCV's uint8 `INTER_LINEAR` resize uses 11-bit fixed-point weights.
_INTER_RESIZE_COEF_BITS = 11
_INTER_RESIZE_COEF_SCALE = 1 << _INTER_RESIZE_COEF_BITS


def _linear_resize_taps(
    size: int, source_size: int, scale: float, clamp_weights: bool
) -> tuple[
    npt.NDArray[np.intp],
    npt.NDArray[np.intp],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
]:
    """Return OpenCV's two source taps and fixed-point weights for one axis.

    Positions are computed in `float32` like `resizeGeneric_`. Along columns OpenCV
    snaps samples left of the first or right of the last pixel to that pixel with a
    zero fraction; along rows it only clamps the row index and keeps the fraction, so
    the weights of an edge row come from the unclamped position.

    For a two-pixel source axis, horizontal taps snap at both edges:

    ```pycon
    >>> left, right, weight_left, weight_right = _linear_resize_taps(
    ...     3, 2, 2 / 3, clamp_weights=True
    ... )
    >>> left.tolist(), right.tolist()
    ([0, 0, 1], [1, 1, 1])
    >>> weight_left.tolist(), weight_right.tolist()
    ([2048, 1024, 2048], [0, 1024, 0])

    ```

    Vertical taps keep the fractional weights at the clamped edge rows:

    ```pycon
    >>> _, _, weight_top, weight_bottom = _linear_resize_taps(
    ...     3, 2, 2 / 3, clamp_weights=False
    ... )
    >>> weight_top.tolist(), weight_bottom.tolist()
    ([341, 1024, 1707], [1707, 1024, 341])

    ```
    """
    position = ((np.arange(size) + 0.5) * scale - 0.5).astype(np.float32)
    first = np.floor(position).astype(np.intp)
    fraction = (position - first).astype(np.float32)
    if clamp_weights:
        before = first < 0
        fraction[before] = 0
        first[before] = 0
        after = first >= source_size - 1
        fraction[after] = 0
        first[after] = source_size - 1
    second = np.clip(first + 1, 0, source_size - 1)
    first = np.clip(first, 0, source_size - 1)
    weight_second = np.rint(fraction * _INTER_RESIZE_COEF_SCALE).astype(np.int32)
    weight_first = np.rint(
        (np.float32(1) - fraction) * _INTER_RESIZE_COEF_SCALE
    ).astype(np.int32)
    return first, second, weight_first, weight_second


# Output rows per block in the uint8 passes, sized so the `int32` work buffers of a
# block stay near 4 MiB whatever the image size.
_RESIZE_BLOCK_ELEMENTS = 1 << 20


def _resize_integer_grid(
    src: npt.NDArray[np.uint8], step: int
) -> npt.NDArray[np.uint8]:
    """Sample the central pixel or four central pixels on an integer grid.

    Args:
        src: Image whose spatial dimensions are multiples of the step.
        step: Integer reduction factor shared by both axes.

    Returns:
        A new image with the same channels and fixed-point linear rounding.

    Example:
        ```pycon
        >>> _resize_integer_grid(np.arange(9, dtype=np.uint8).reshape(3, 3), 3).tolist()
        [[4]]

        ```
    """
    image = src if src.ndim == 3 else src[..., None]
    h, w, channels = image.shape
    result = np.empty((h // step, w // step, channels), dtype=np.uint8)
    center = step // 2
    if step % 2:
        for channel in range(channels):
            result[..., channel] = image[center::step, center::step, channel]
    else:
        # Both fixed-point weights are 1024. The two vertical products
        # reduce exactly to the two unscaled horizontal sums.
        block = max(1, _RESIZE_BLOCK_ELEMENTS // result.shape[1])
        for start in range(0, result.shape[0], block):
            stop = min(start + block, result.shape[0])
            rows = image[start * step : stop * step]
            for channel in range(channels):
                top = rows[center - 1 :: step, :, channel]
                bottom = rows[center::step, :, channel]
                total = np.add(
                    top[:, center - 1 :: step], top[:, center::step], dtype=np.uint16
                )
                total += bottom[:, center - 1 :: step]
                total += bottom[:, center::step]
                total += 2
                total >>= 2
                result[start:stop, :, channel] = total
    return result if src.ndim == 3 else result[..., 0]


def _resize_linear_uint8(
    src: npt.NDArray[np.uint8],
    width: int,
    height: int,
    scale_x: float,
    scale_y: float,
) -> npt.NDArray[np.uint8]:
    """Resize uint8 images like OpenCV's generic fixed-point `INTER_LINEAR` kernel.

    `cv2.resize` does not always match this kernel: on macOS arm64 with OpenCV 5.1,
    images of one to four channels differed by a few levels in measurements, and
    some exact halvings by much more.

    Each row is first interpolated horizontally into `int32` sums scaled by
    `2**11`. The vertical pass then mirrors OpenCV's SIMD `VResizeLinearVec_32s8u`:
    each sum is shifted right by 4, multiplied by its 11-bit row weight keeping the
    high 16 bits, and the two products are added and rounded with `(sum + 2) >> 2`.
    Output rows are produced in blocks so the intermediate buffers stay bounded.

    A 4-by-4 image with constant 2-by-2 regions resizes to those four values:

    ```pycon
    >>> source = np.array(
    ...     [[0, 0, 100, 100], [0, 0, 100, 100],
    ...      [200, 200, 255, 255], [200, 200, 255, 255]],
    ...     dtype=np.uint8,
    ... )
    >>> _resize_linear_uint8(source, 2, 2, 2.0, 2.0).tolist()
    [[0, 100], [200, 255]]

    ```
    """
    source_height, source_width = src.shape[:2]
    x0, x1, wx0, wx1 = _linear_resize_taps(
        width, source_width, scale_x, clamp_weights=True
    )
    y0, y1, wy0, wy1 = _linear_resize_taps(
        height, source_height, scale_y, clamp_weights=False
    )
    # Work on `(rows, width * channels)` so every weight broadcasts along the
    # contiguous axis; each channel of a column shares that column's taps.
    channels = 1 if src.ndim == 2 else src.shape[2]
    row_length = width * channels
    channel_offsets = np.arange(channels)
    columns0 = (x0[:, np.newaxis] * channels + channel_offsets).ravel()
    columns1 = (x1[:, np.newaxis] * channels + channel_offsets).ravel()
    weights0 = np.repeat(wx0, channels)
    weights1 = np.repeat(wx1, channels)
    flat = src.reshape(source_height, source_width * channels)
    resized = np.empty((height, row_length), dtype=np.uint8)
    block = max(1, _RESIZE_BLOCK_ELEMENTS // row_length)

    for start in range(0, height, block):
        stop = min(start + block, height)
        block_y0, block_y1 = y0[start:stop], y1[start:stop]
        # Interpolate only the source rows this block of output rows reads.
        used_rows, row_index = np.unique(
            np.concatenate((block_y0, block_y1)), return_inverse=True
        )
        rows = flat[used_rows]
        horizontal = np.take(rows, columns0, axis=1).astype(np.int32)
        horizontal *= weights0
        right = np.take(rows, columns1, axis=1).astype(np.int32)
        right *= weights1
        horizontal += right
        del right
        horizontal >>= 4

        top = np.take(horizontal, row_index[: stop - start], axis=0)
        top *= wy0[start:stop, np.newaxis]
        top >>= 16
        bottom = np.take(horizontal, row_index[stop - start :], axis=0)
        del horizontal
        bottom *= wy1[start:stop, np.newaxis]
        bottom >>= 16
        top += bottom
        del bottom
        top += 2
        top >>= 2
        np.clip(top, 0, 255, out=top)
        resized[start:stop] = top
    return resized.reshape((height, width, *src.shape[2:]))


def _resize_half_uint8(
    src: npt.NDArray[np.uint8], width: int, height: int
) -> npt.NDArray[np.uint8]:
    """Halve a uint8 image like OpenCV's `resizeAreaFast_` for `fx = fy = 0.5`.

    A full 2x2 block is rounded with `(sum + 2) >> 2` when the image has 1, 3 or 4
    channels and with `cvRound(sum * 0.25f)` (half to even) otherwise. A block cut
    by an odd last row or column averages its in-bounds pixels with `cvRound`.

    On macOS arm64 with OpenCV 5.1, `cv2.resize` differs widely from this function
    for some images with an odd width or height (by more than 100 levels on some
    random-noise images). Even sizes match for one, three and four channels;
    two-channel images can differ by one level.

    Odd edges average only their available pixels, rounding half to even:

    ```pycon
    >>> source = np.arange(1, 10, dtype=np.uint8).reshape(3, 3)
    >>> _resize_half_uint8(source, 2, 2).tolist()
    [[3, 4], [8, 9]]

    ```
    """
    source_height, source_width = src.shape[:2]
    image = src if src.ndim == 3 else src[:, :, np.newaxis]
    channels = image.shape[2]
    # The halved size is rounded half to even, so an odd side either drops its
    # last pixel or ends in a cut block; zero-pad the cut blocks and count how many
    # of their pixels are real.
    image = image[: 2 * height, : 2 * width]
    padded = np.pad(
        image,
        ((0, 2 * height - image.shape[0]), (0, 2 * width - image.shape[1]), (0, 0)),
    ).astype(np.int32)
    sums = (
        padded[0::2, 0::2]
        + padded[0::2, 1::2]
        + padded[1::2, 0::2]
        + padded[1::2, 1::2]
    )
    count_y = np.clip(source_height - 2 * np.arange(height), 0, 2)
    count_x = np.clip(source_width - 2 * np.arange(width), 0, 2)
    counts = count_y[:, np.newaxis] * count_x[np.newaxis, :]

    full = counts == 4
    if channels in (1, 3, 4):
        rounded = (sums + 2) >> 2
    else:
        rounded = np.rint(sums.astype(np.float32) * np.float32(0.25))
    averaged = np.rint(
        sums.astype(np.float32) / counts[:, :, np.newaxis].astype(np.float32)
    )
    resized = np.where(full[:, :, np.newaxis], rounded, averaged)
    return np.ascontiguousarray(
        resized.astype(np.uint8).reshape((height, width, *src.shape[2:]))
    )


_EXIF_ORIENTATION_TAG = 0x0112


def _exif_oriented(image: Any) -> Any:
    """Rotate and flip a Pillow image by its EXIF orientation tag, as OpenCV does.

    `cv2.imread` and `cv2.imdecode` apply the tag on every read except
    `IMREAD_UNCHANGED`. An image without the tag, or with the identity orientation `1`,
    is returned as it is rather than copied.
    """
    from PIL import ImageOps

    if image.getexif().get(_EXIF_ORIENTATION_TAG, 1) == 1:
        return image
    return ImageOps.exif_transpose(image)


def _opencv_unchanged_mode(image: Any) -> str | None:
    """Return the Pillow mode whose pixels match `cv2.imread(IMREAD_UNCHANGED)`.

    OpenCV keeps an image's bit depth and alpha, but never returns a two-channel or
    boolean array the way Pillow's own modes do: it expands palettes to BGR, whether
    or not they carry an alpha channel of their own, adds an alpha channel for
    grayscale with alpha and for a palette or RGB image with a transparent color, and
    reads 1-bit images as 8-bit `0` and `255`. It also never returns CMYK ink values,
    whose black channel would pass for alpha: a CMYK JPEG is converted to BGR, and a
    CMYK TIFF to BGRA with an opaque alpha channel. `None` means the image's own mode
    already matches.
    """
    has_transparency = "transparency" in image.info
    if image.mode in {"P", "PA"}:
        return "RGBA" if has_transparency else "RGB"
    # OpenCV adds alpha for grayscale with alpha and for RGB with a transparent color.
    if image.mode == "LA" or (image.mode == "RGB" and has_transparency):
        return "RGBA"
    if image.mode == "1":
        return "L"
    if image.mode == "CMYK":
        return "RGBA" if image.format == "TIFF" else "RGB"
    return None


def _read_grayscale_pil_image(image: Any) -> npt.NDArray[np.uint8]:
    """Decode one luminance channel, retaining PNG and JPEG decoder semantics.

    For 8-bit PNG colors, libpng truncates both its 15-bit RGB coefficients and the
    weighted sum; Pillow's regular ``convert("L")`` rounds instead. JPEG's native
    grayscale decode uses the encoded luminance, so request it before EXIF transposition
    can load RGB pixels. Other codecs and color modes can retain Pillow/OpenCV
    differences, including color PNGs whose 16-bit channels Pillow has already reduced
    to 8 bits.
    """
    image_format = image.format
    if image_format == "JPEG":
        image.draft("L", image.size)
    image = _exif_oriented(image)
    if image.mode in {"I", "I;16", "I;16B", "I;16L"}:
        values = np.clip(np.asarray(image), 0, 65535).astype(np.uint16)
        return cast(npt.NDArray[np.uint8], (values >> 8).astype(np.uint8))
    if image_format == "PNG" and image.mode not in {"1", "L", "LA"}:
        values = np.asarray(image.convert("RGB"), dtype=np.uint32)
        grayscale = (
            values[..., 0] * 9797 + values[..., 1] * 19234 + values[..., 2] * 3737
        ) >> 15
        return cast(npt.NDArray[np.uint8], grayscale.astype(np.uint8))
    return np.array(image.convert("L"), dtype=np.uint8)


def _read_source_bytes(source: Any) -> bytes:
    """Read a path or stream for unchanged decoding, rewinding when possible.

    Example:
        ```pycon
        >>> _read_source_bytes(io.BytesIO(b"encoded"))
        b'encoded'

        ```
    """
    if isinstance(source, (str, bytes, os.PathLike)):
        with open(source, "rb") as file:
            return file.read()
    try:
        source.seek(0)
    except (AttributeError, io.UnsupportedOperation):
        pass
    return cast(bytes, source.read())


def _read_unchanged_pil_image(image: Any, data: bytes) -> npt.NDArray[Any]:
    """Keep the source bit depth and alpha, using raw bytes for color PNGs.

    Long, thin, filtered 16-bit color PNGs decode at 8 bits through Pillow, which
    can lose transparency keyed to a 16-bit RGB value.

    Example:
        ```pycon
        >>> from PIL import Image
        >>> with Image.new("LA", (1, 1), (12, 34)) as image:
        ...     print(_read_unchanged_pil_image(image, b"").tolist())
        [[[12, 12, 12, 34]]]

        ```
    """
    values = _decode_png_16bit_color(data) if image.format == "PNG" else None
    if values is not None:
        return values
    unchanged_mode = _opencv_unchanged_mode(image)
    if unchanged_mode is None:
        return np.asarray(image)
    converted = image.convert(unchanged_mode)
    values = np.asarray(converted)
    converted.close()
    return values


def _read_color_pil_image(image: Any) -> npt.NDArray[Any]:
    """Decode oriented RGB pixels, retaining only the high byte of 16-bit samples.

    Example:
        ```pycon
        >>> from PIL import Image
        >>> samples = np.array([[129, 256]], dtype=np.uint16)
        >>> with Image.fromarray(samples) as image:
        ...     print(_read_color_pil_image(image).tolist())
        [[[0, 0, 0], [1, 1, 1]]]

        ```
    """
    if image.mode in {"I", "I;16", "I;16B", "I;16L"}:
        values: npt.NDArray[Any] = np.asarray(_exif_oriented(image)).astype(np.float64)
        # OpenCV discards the low byte of 16-bit samples. Rounding would
        # brighten values such as 129 to 1 instead of keeping their high byte.
        values = np.clip(np.floor(values / 256), 0, 255).astype(np.uint8)
        if values.ndim == 2:
            values = np.repeat(values[..., np.newaxis], 3, axis=2)
        return values
    return np.asarray(_exif_oriented(image).convert("RGB"))


def _pil_to_bgr_values(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return contiguous OpenCV channel order while preserving grayscale layouts.

    Example:
        ```pycon
        >>> _pil_to_bgr_values(np.array([[[1, 2, 3, 4]]])).tolist()
        [[[3, 2, 1, 4]]]

        ```
    """
    if values.ndim == 3 and values.shape[2] == 3:
        values = values[..., ::-1]
    elif values.ndim == 3 and values.shape[2] == 4:
        values = values[..., [2, 1, 0, 3]]
    return np.ascontiguousarray(values)


def _read_pil_source(source: Any, flags: int) -> npt.NDArray[Any] | None:
    """Decode grayscale, BGR or BGRA arrays.

    Unchanged reads keep the 16-bit color of non-interlaced PNGs that the built-in PNG
    reader accepts, except long, thin, filtered ones.
    """
    from PIL import Image

    values: npt.NDArray[Any]
    is_path = isinstance(source, (str, bytes, os.PathLike))
    try:
        data = b""
        if flags == _IMREAD_UNCHANGED and not is_path:
            # A stream is read once, so Pillow and the PNG decoder see the same bytes.
            data = _read_source_bytes(source)
            source = io.BytesIO(data)

        # Pillow checks image dimensions on open, before decoding pixel data.
        with Image.open(source) as image:
            if image.format == "TIFF":
                # Pillow 11.0 to 13.0 scramble a non-square uncompressed TIFF that its
                # EXIF orientation turns by 90 degrees when they memory-map the file.
                # They map only named files; without a name they read it correctly.
                image.filename = ""
            if flags == _IMREAD_GRAYSCALE:
                values = _read_grayscale_pil_image(image)
            elif flags == _IMREAD_UNCHANGED:
                if is_path and image.format == "PNG":
                    # Only a PNG needs its raw bytes, and only once Pillow has
                    # accepted its header, so other files are never buffered.
                    data = _read_source_bytes(source)
                values = _read_unchanged_pil_image(image, data)
            else:
                values = _read_color_pil_image(image)
    except (FileNotFoundError, OSError, ValueError):
        return None

    return _pil_to_bgr_values(values)


def _imread(filename: str, flags: int = _IMREAD_COLOR) -> npt.NDArray[Any] | None:
    """Read an image file as a grayscale, BGR or BGRA array."""
    return _read_pil_source(filename, flags)


def _imdecode(
    buf: npt.NDArray[Any], flags: int = _IMREAD_COLOR
) -> npt.NDArray[Any] | None:
    """Decode encoded image bytes as grayscale, BGR or BGRA arrays."""
    data = np.asarray(buf, dtype=np.uint8).tobytes()
    return _read_pil_source(io.BytesIO(data), flags)


def _bgr_to_pil_values(
    image: npt.NDArray[Any], image_format: str | None = None
) -> npt.NDArray[Any]:
    """Normalize channel layouts and order for a Pillow image encoder.

    Pillow expects grayscale as a 2D array. JPEG has no alpha channel, so discard alpha
    without compositing, as OpenCV does; other formats retain it.
    """
    values = np.asarray(image)
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[..., 0]
    if values.ndim == 3 and values.shape[2] == 3:
        values = values[..., ::-1]
    elif values.ndim == 3 and values.shape[2] == 4:
        channels = [2, 1, 0] if image_format == "JPEG" else [2, 1, 0, 3]
        values = values[..., channels]
    return np.ascontiguousarray(values)


# Sample types OpenCV's encoders write as they are. `cv2.imwrite` and `cv2.imencode`
# convert any other type to 8 bits before encoding; formats not listed keep theirs.
_OPENCV_ENCODER_DTYPES: dict[str, frozenset[np.dtype[Any]]] = {
    "BMP": frozenset({np.dtype(np.uint8)}),
    "JPEG": frozenset({np.dtype(np.uint8)}),
    "WEBP": frozenset({np.dtype(np.uint8)}),
    "PNG": frozenset({np.dtype(np.uint8), np.dtype(np.uint16)}),
    "TIFF": frozenset(
        np.dtype(dtype)
        for dtype in (
            np.uint8,
            np.int8,
            np.uint16,
            np.int16,
            np.int32,
            np.float32,
            np.float64,
        )
    ),
}

_BMP_FILE_HEADER_SIZE = 14
_BMP_V5_HEADER_SIZE = 124
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_COLOR_TYPES = {3: 2, 4: 6}
_PNG_MAX_UNFILTER_DIAGONALS = 16_384
_PNG_MIN_UNFILTER_SIDE = 256


def _parse_png_16bit_header(data: bytes) -> tuple[int, int, int] | None:
    """Return width, height and channels for a supported 16-bit color PNG.

    Example:
        ```pycon
        >>> data = _encode_png_16bit_color(np.zeros((2, 1, 3), dtype=np.uint16))
        >>> _parse_png_16bit_header(data)
        (1, 2, 3)

        ```
    """
    if len(data) < 45 or not data.startswith(_PNG_SIGNATURE):
        return None
    length, tag, width, height, depth, color, compression, filtering, interlace = (
        struct.unpack_from(">I4sIIBBBBB", data, len(_PNG_SIGNATURE))
    )
    header = (13, b"IHDR", 16, 0, 0, 0)
    if (length, tag, depth, compression, filtering, interlace) != header:
        return None
    if not (0 < width < 2**31 and 0 < height < 2**31 and color in (2, 6)):
        return None
    channels = 3 if color == 2 else 4
    return width, height, channels


def _collect_png_payloads(
    data: bytes, channels: int
) -> tuple[list[memoryview], tuple[int, int, int] | None] | None:
    """Collect consecutive IDAT payloads and an optional RGB transparency key.

    The header has already been checked. Reject malformed chunk framing and
    unsupported critical chunks, leaving CRCs unchecked.

    Example:
        ```pycon
        >>> data = _encode_png_16bit_color(np.zeros((1, 1, 3), dtype=np.uint16))
        >>> payloads, transparent = _collect_png_payloads(data, channels=3)
        >>> len(payloads), transparent
        (1, None)

        ```
    """
    payloads: list[memoryview] = []
    idat_end = None
    transparent = None
    offset, data_end = 33, len(data) - 12  # Skip the fixed IHDR and IEND framing.
    if data[data_end:-4] != b"\0\0\0\0IEND":
        return None
    while offset + 12 <= data_end:
        length, tag = struct.unpack_from(">I4s", data, offset)
        end = offset + length + 12
        if end > data_end:
            return None
        if tag == b"IDAT":
            if idat_end is not None and offset != idat_end:
                return None
            payloads.append(memoryview(data)[offset + 8 : end - 4])
            idat_end = end
        elif tag == b"tRNS":
            # Reject any tRNS but one 6-byte RGB color key that precedes pixel data.
            if channels != 3 or length != 6 or transparent is not None or payloads:
                return None
            transparent = cast(
                tuple[int, int, int], struct.unpack_from(">3H", data, offset + 8)
            )
        elif tag != b"PLTE" and tag[:1].isupper():
            return None
        offset = end
    if offset != data_end:
        return None
    return payloads, transparent


def _inflate_png_rows(
    payloads: list[memoryview], height: int, row_size: int
) -> npt.NDArray[np.uint8] | None:
    """Inflate one complete zlib stream with exactly the expected scanline bytes.

    Example:
        ```pycon
        >>> payloads = [memoryview(zlib.compress(bytes(range(7))))]
        >>> _inflate_png_rows(payloads, height=1, row_size=7).tolist()
        [[0, 1, 2, 3, 4, 5, 6]]

        ```
    """
    size = height * row_size
    stream = zlib.decompressobj()
    try:
        raw = stream.decompress(b"".join(payloads), size + 1)
    except (zlib.error, OverflowError):
        return None
    if len(raw) != size or not stream.eof or stream.unused_data:
        return None
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, row_size)


def _unfilter_png_pixels(
    pixels: npt.NDArray[np.uint8], filters: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Undo the validated scanline filters in byte order before decoding samples.

    Example:
        ```pycon
        >>> pixels = np.ones((1, 2, 6), dtype=np.uint8)
        >>> _unfilter_png_pixels(pixels, np.array([1], dtype=np.uint8))[..., 0].tolist()
        [[1, 2]]

        ```
    """
    if not np.any(filters):
        return pixels
    height, width, pixel_size = pixels.shape
    # A diagonal's left, up and upper-left neighbors are on earlier diagonals.
    # Zero padding supplies missing neighbors. Reconstruct the whole diagonal
    # at once so the filters can use the bytes of already reconstructed pixels.
    decoded = np.zeros((height + 1, width + 1, pixel_size), dtype=np.uint8)
    for diagonal in range(height + width - 1):
        y = np.arange(max(0, diagonal - width + 1), min(height, diagonal + 1))
        x = diagonal - y
        left = decoded[y + 1, x].astype(np.int16)
        up = decoded[y, x + 1].astype(np.int16)
        corner = decoded[y, x].astype(np.int16)
        dl = np.abs(up - corner)
        du = np.abs(left - corner)
        dc = np.abs(left + up - 2 * corner)
        # The closest predictor breaks ties in left, up, then corner order.
        nearest = np.where(du <= dc, up, corner)
        nearest = np.where(dl <= np.minimum(du, dc), left, nearest)
        kind = filters[y, np.newaxis]
        predictor = np.select(
            [kind == 1, kind == 2, kind == 3, kind == 4],
            [left, up, (left + up) // 2, nearest],
        )
        decoded[y + 1, x + 1] = (pixels[y, x] + predictor).astype(np.uint8)
    return decoded[1:, 1:]


def _decode_png_16bit_color(data: bytes) -> npt.NDArray[np.uint16] | None:
    """Decode non-interlaced RGB(A) PNG samples that Pillow reduces to 8 bits.

    Return native-endian RGB(A) uint16 samples, or None if input is unsupported,
    structurally invalid, or exceeds the unfilter work limit. Chunk CRCs are left
    unchecked.
    """
    header = _parse_png_16bit_header(data)
    if header is None:
        return None
    width, height, channels = header
    pixel_size = 2 * channels
    row_size = 1 + width * pixel_size

    chunks = _collect_png_payloads(data, channels)
    if chunks is None:
        return None
    payloads, transparent = chunks
    rows = _inflate_png_rows(payloads, height, row_size)
    if rows is None:
        return None
    filters = rows[:, 0]
    if np.any(filters > 4):
        return None
    # Unfiltering takes one Python iteration per diagonal. That overhead only
    # dominates long, thin images, and unfiltered rows skip the sweep.
    # Decline, so Pillow decodes at 8 bits, when unfiltering costs too much.
    if (
        # Some row is filtered; only an all-unfiltered image skips the sweep.
        np.any(filters)
        # Many diagonals, hence many Python iterations of the sweep.
        and width + height - 1 > _PNG_MAX_UNFILTER_DIAGONALS
        # A thin image, whose diagonals hold too few pixels to outweigh that overhead.
        and min(width, height) < _PNG_MIN_UNFILTER_SIDE
    ):
        return None
    pixels = rows[:, 1:].reshape(height, width, pixel_size)
    pixels = _unfilter_png_pixels(pixels, filters)

    # NumPy 1.21 requires the entire array to be contiguous for a dtype-size view.
    values = np.ascontiguousarray(pixels).view(">u2").astype(np.uint16)
    if transparent is not None:
        alpha = np.where(np.all(values == transparent, axis=2), 0, 65535)
        values = np.dstack((values, alpha.astype(np.uint16)))
    return values


def _opencv_encoder_values(
    image: npt.NDArray[Any], image_format: str | None
) -> npt.NDArray[Any]:
    """Convert samples to a type OpenCV's encoder for `image_format` writes.

    OpenCV writes JPEG, BMP and WebP as 8-bit, PNG as 8- or 16-bit and TIFF in most
    types. It saturates any other type to `uint8`, rounding half to even with NaN
    becoming 0, and logs an "Unsupported depth" warning instead of failing.
    The fallback converts boolean samples to 0 and 1 in every format. This is
    deprecated in `0.34.0`. From `0.37.0` it will use 0 and 255 like OpenCV 5.1.

    Example:
        ```pycon
        >>> values = np.array([[0.5, 1.5, -3.0, 300.0, np.nan]], dtype=np.float32)
        >>> _opencv_encoder_values(values, "PNG").tolist()
        [[0, 2, 0, 255, 0]]

        ```
    """
    values = np.asarray(image)
    if values.dtype == np.bool_:
        warn_deprecated(
            "Writing boolean images as 0 and 1 without OpenCV is deprecated in "
            "`0.34.0`. From `0.37.0`, they will be written as 0 and 255. "
            "Pass `array.astype(np.uint8)` to keep 0 and 1 or "
            "`array.astype(np.uint8) * 255` to use 0 and 255 now."
        )
        return values.astype(np.uint8)
    supported = _OPENCV_ENCODER_DTYPES.get(image_format or "")
    if supported is None or values.dtype in supported:
        return values
    if values.dtype.kind == "f":
        values = np.where(np.isnan(values), 0, values)
    return _cast_array_like_opencv(values, np.dtype(np.uint8))


def _encode_png_16bit_color(values: npt.NDArray[np.uint16]) -> bytes:
    """Encode a 16-bit RGB or RGBA array as PNG, which Pillow cannot write.

    Pillow has no 16-bit color modes, so the PNG is assembled here: a header, one zlib
    stream of unfiltered big-endian scanlines, and the end marker.
    """
    height, width, channels = values.shape
    if height == 0 or width == 0:
        raise ValueError("PNG dimensions must be nonzero")
    rows = np.ascontiguousarray(values, dtype=">u2").view(np.uint8)
    # Every scanline starts with filter type 0, which stores bytes as they are.
    scanlines = np.hstack(
        (np.zeros((height, 1), dtype=np.uint8), rows.reshape(height, -1))
    )

    def chunk(tag: bytes, data: bytes) -> bytes:
        """Frame one PNG chunk with its length and CRC."""
        crc = zlib.crc32(tag + data)
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    header = struct.pack(
        ">IIBBBBB", width, height, 16, _PNG_COLOR_TYPES[channels], 0, 0, 0
    )
    return (
        _PNG_SIGNATURE
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(scanlines.tobytes()))
        + chunk(b"IEND", b"")
    )


def _encode_bmp_bgra(values: npt.NDArray[np.uint8]) -> bytes:
    """Encode an 8-bit RGBA array as a 32-bit BMP that declares its alpha channel.

    Pillow stores the alpha bytes but writes a header without channel masks, so
    readers treat them as padding and return an opaque image. OpenCV writes a
    `BITMAPV5HEADER` whose masks name the alpha channel; this writes the same file.

    Raises:
        ValueError: If either dimension is zero or the file exceeds the BMP size limit.

    Example:
        ```pycon
        >>> data = _encode_bmp_bgra(np.array([[[1, 2, 3, 4]]], dtype=np.uint8))
        >>> len(data), data[-4:]
        (142, b'\\x03\\x02\\x01\\x04')

        ```
    """
    height, width = values.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("BMP dimensions must be nonzero")
    pixel_offset = _BMP_FILE_HEADER_SIZE + _BMP_V5_HEADER_SIZE
    file_size = pixel_offset + values.size
    if file_size > np.iinfo(np.uint32).max:
        raise ValueError("File size is too large for the BMP format")
    file_header = struct.pack("<2sIII", b"BM", file_size, 0, pixel_offset)
    info_header = struct.pack(
        "<IiiHHI20x4I4s",
        _BMP_V5_HEADER_SIZE,
        width,
        height,
        1,  # Color planes.
        32,  # Bits per pixel.
        3,  # BI_BITFIELDS: the masks below locate each channel.
        0x00FF0000,  # Red.
        0x0000FF00,  # Green.
        0x000000FF,  # Blue.
        0xFF000000,  # Alpha.
        b"BGRs",  # LCS_sRGB, stored little-endian.
    ).ljust(_BMP_V5_HEADER_SIZE, b"\0")
    # BMP stores rows from the bottom up, with channels in BGRA order.
    return file_header + info_header + values[::-1][..., [2, 1, 0, 3]].tobytes()


def _save_like_opencv(
    image: npt.NDArray[Any], image_format: str | None, target: Any
) -> None:
    """Encode a BGR or BGRA array to a path or binary buffer as OpenCV would.

    Samples are first converted as
    :func:`~supervision._cv2._image._opencv_encoder_values` describes. Pillow
    encodes the result, except 16-bit color PNGs, which it cannot write, and BGRA
    BMPs, whose alpha it does not declare.
    """
    from PIL import Image

    values = _bgr_to_pil_values(
        _opencv_encoder_values(image, image_format), image_format
    )
    data: bytes | None = None
    # A 16-bit color PNG is assembled by hand, because Pillow cannot write one.
    if (
        # 16-bit samples going into a PNG.
        image_format == "PNG"
        and values.dtype == np.uint16
        # RGB or RGBA samples; 16-bit grayscale keeps going through Pillow.
        and values.ndim == 3
        and values.shape[2] in _PNG_COLOR_TYPES
    ):
        data = _encode_png_16bit_color(values)
    # Pillow's BMP header does not declare alpha, so readers would drop it.
    elif image_format == "BMP" and values.ndim == 3 and values.shape[2] == 4:
        data = _encode_bmp_bgra(values)
    if data is not None:
        if isinstance(target, (str, os.PathLike)):
            with open(target, "wb") as file:
                file.write(data)
        else:
            target.write(data)
        return
    Image.fromarray(values).save(
        target, format=image_format, **_opencv_default_save_options(image_format)
    )


def _opencv_default_save_options(image_format: str | None) -> dict[str, Any]:
    """Return the Pillow save options that encode like OpenCV's default writers.

    Given no parameters, `cv2.imwrite` and `cv2.imencode` write JPEG at quality 95 and
    WebP losslessly, while Pillow's defaults are JPEG at quality 75 and lossy WebP at
    quality 80. Formats such as PNG, BMP and TIFF are lossless in both libraries.
    """
    if image_format == "JPEG":
        return {"quality": 95}
    if image_format == "WEBP":
        return {"lossless": True}
    return {}


def _imwrite(
    filename: str, image: npt.NDArray[Any], params: Sequence[int] | None = None
) -> bool:
    """Write a BGR or BGRA array with Pillow and return OpenCV's boolean status.

    Sample types the format cannot hold are converted to 8 bits, as OpenCV does; see
    :func:`~supervision._cv2._image._opencv_encoder_values`. `False` is returned
    when Pillow cannot write the result, such as multi-channel TIFFs of types other
    than `uint8`, which OpenCV writes.

    `params` is accepted for compatibility with `cv2.imwrite`'s signature and is
    ignored: the file is encoded with the OpenCV defaults that
    :func:`~supervision._cv2._image._opencv_default_save_options` returns, not
    with the quality or compression the caller asked for.
    """
    from PIL import Image

    del params
    extension = os.path.splitext(filename)[1].lower()
    image_format = Image.registered_extensions().get(extension)
    try:
        _save_like_opencv(image, image_format, filename)
    except (KeyError, OSError, TypeError, ValueError):
        return False
    return True


def _imencode(
    ext: str, image: npt.NDArray[Any], params: Sequence[int] | None = None
) -> tuple[bool, npt.NDArray[np.uint8] | None]:
    """Encode a BGR or BGRA array in memory, mirroring `cv2.imencode`'s return.

    Samples are converted and unsupported results reported exactly as in
    :func:`~supervision._cv2._image._imwrite`.

    `params` is accepted for compatibility with `cv2.imencode`'s signature and is
    ignored: the image is encoded with the OpenCV defaults that
    :func:`~supervision._cv2._image._opencv_default_save_options` returns, not
    with the quality or compression the caller asked for.
    """
    import io

    from PIL import Image

    del params
    # A suffix is not its codec's name, so resolve it through the same registry
    # `_imwrite` and `Image.save` consult for a file path. An unregistered suffix
    # resolves to None, which `Image.save` rejects for a buffer with no file name.
    extension = f".{ext.lstrip('.').lower()}"
    image_format = Image.registered_extensions().get(extension)
    buffer = io.BytesIO()
    try:
        _save_like_opencv(image, image_format, buffer)
    except (KeyError, OSError, TypeError, ValueError):
        return False, None
    return True, np.frombuffer(buffer.getvalue(), dtype=np.uint8)
