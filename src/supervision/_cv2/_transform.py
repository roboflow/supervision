"""Private transform and filter fallbacks."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt

from supervision._cv2._common import _cast_array_like_opencv
from supervision._cv2.constants import _BORDER_CONSTANT

_FLT_EPSILON = float(np.finfo(np.float32).eps)
_QUAD_SHAPES = ((4, 2), (4, 1, 2), (1, 4, 2))


def _blur(
    src: npt.NDArray[Any], ksize: tuple[int, int], borderType: int = 4
) -> npt.NDArray[Any]:
    """Apply a box filter with a reflect-101 border by default.

    A zero border (`BORDER_CONSTANT`) requires `float32` input and filters the
    underlying values regardless of any NumPy mask. Other dtypes with a zero border and
    all modes except reflect-101 and constant raise `ValueError`.

    Parameter names mirror `cv2.blur(src, ksize, borderType=...)` so keyword calls bind
    on both backends; keep them when editing.
    """
    if min(ksize) <= 0:
        raise ValueError("Blur kernel dimensions must be positive")
    zero_border = borderType == _BORDER_CONSTANT and src.dtype == np.float32
    if borderType != 4 and not zero_border:
        raise ValueError("Unsupported blur border for this image dtype")
    if src.dtype == np.uint8:
        return _box_blur_uint8(src, ksize)
    if src.dtype in (np.uint16, np.int16):
        return _box_blur_16bit(src, ksize)

    from scipy import ndimage

    size = (*ksize[::-1], 1) if src.ndim == 3 else ksize[::-1]
    if zero_border:
        values = ndimage.uniform_filter(
            src, size=size, mode="constant", output=np.float64
        )
    else:
        values = ndimage.uniform_filter(
            src.astype(np.float64), size=size, mode="mirror"
        )
    return np.ascontiguousarray(_cast_array_like_opencv(values, src.dtype))


_BLUR_STRIP_ROWS = 128


def _scale_uint8_box_sums(
    sums: npt.NDArray[np.integer], area: int
) -> npt.NDArray[np.uint8]:
    """Scale exact integer window sums back to uint8 with OpenCV rounding."""
    if area <= 256:
        scale = (1 << 23) / area
        divisor_scale = int(scale)
        divisor_delta = area // 2
        if scale - divisor_scale < 0.5:
            divisor_delta += 1
        else:
            divisor_scale += 1
        quotient = ((sums.astype(np.int64) + divisor_delta) * divisor_scale) >> 23
        return cast(npt.NDArray[np.uint8], np.minimum(quotient, 255).astype(np.uint8))
    scaled = sums.astype(np.float32) * np.float32(1.0 / area)
    return cast(
        npt.NDArray[np.uint8], _cast_array_like_opencv(scaled, np.dtype(np.uint8))
    )


def _box_blur_uint8(
    image: npt.NDArray[np.uint8], ksize: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """Box-filter an 8-bit image with OpenCV's integer rounding.

    OpenCV sums each window exactly over a reflect-101 border, with the anchor at
    `ksize // 2`. For kernels of at most 256 pixels it divides by the area with a
    23-bit fixed-point reciprocal, `((sum + delta) * scale) >> 23`, which this
    reproduces exactly. Larger kernels multiply by a float32 reciprocal and round
    half to even; OpenCV computes a few trailing columns of each row in float64
    instead, depending on the CPU's vector width, so those can differ by one in
    rare ties.

    Args:
        image: `(height, width)` or `(height, width, channels)` 8-bit image.
        ksize: Positive kernel `(width, height)`.

    Returns:
        A new blurred image of the same shape and dtype.

    Example:
        ```pycon
        >>> image = np.array([[0, 0, 255]], dtype=np.uint8)
        >>> _box_blur_uint8(image, (3, 1)).tolist()
        [[0, 85, 85]]

        ```
    """
    kernel_width, kernel_height = ksize
    area = kernel_width * kernel_height
    if area == 1:
        return cast(npt.NDArray[np.uint8], image.copy())
    # Window sums are exact integers either way; int32 halves memory whenever the
    # largest possible sum fits.
    sum_dtype: type[np.signedinteger[Any]] = (
        np.int32 if 255 * area < 2**31 else np.int64
    )
    height = image.shape[0]
    if height > _BLUR_STRIP_ROWS >= kernel_height:
        # Limit each strip's reflected halo to fewer rows than the strip itself.
        # Taller kernels would repeatedly sum most of the same input rows.
        pad_top = kernel_height // 2
        pad_bottom = kernel_height - 1 - pad_top
        row_indices = np.pad(
            np.arange(height, dtype=np.intp), (pad_top, pad_bottom), mode="reflect"
        )
        out = np.empty_like(image)
        for start in range(0, height, _BLUR_STRIP_ROWS):
            stop = min(start + _BLUR_STRIP_ROWS, height)
            strip_len = stop - start
            src_rows = row_indices[start : stop + kernel_height - 1]
            # Quoted: NumPy < 1.22 cannot subscript `np.signedinteger` at runtime.
            strip = cast(
                "npt.NDArray[np.signedinteger[Any]]", image[src_rows].astype(sum_dtype)
            )
            cumulative = np.cumsum(strip, axis=0, dtype=sum_dtype)
            upper = cumulative[kernel_height - 1 : kernel_height - 1 + strip_len]
            lower = np.zeros_like(upper)
            if strip_len > 1:
                lower[1:] = cumulative[: strip_len - 1]
            strip_column_sums = cast(
                "npt.NDArray[np.signedinteger[Any]]", upper - lower
            )
            sums = _window_sums(strip_column_sums, kernel_width, axis=1)
            out[start:stop] = _scale_uint8_box_sums(sums, area)
        return out

    image_sums = cast("npt.NDArray[np.signedinteger[Any]]", image.astype(sum_dtype))
    column_sums = _window_sums(image_sums, kernel_height, axis=0)
    sums = _window_sums(column_sums, kernel_width, axis=1)
    return _scale_uint8_box_sums(sums, area)


def _box_blur_16bit(
    image: npt.NDArray[np.uint16] | npt.NDArray[np.int16], ksize: tuple[int, int]
) -> npt.NDArray[Any]:
    """Box-filter a 16-bit image with OpenCV's exact sums and scaling precision.

    OpenCV sums each window exactly, then multiplies the sum by the reciprocal of
    the area and rounds half to even. For kernel areas up to 32,768 (`uint16`) or
    65,536 (`int16`) it scales in float32; averaging in float64 instead lands a hair
    above or below exact `.5` ties and rounds them the other way. Larger kernels are
    scaled in float64, as OpenCV does. Like the 8-bit path, OpenCV computes a few
    trailing columns of each row in float64 on the float32 path, depending on the
    CPU's vector width, so those can differ by one in rare ties.

    Args:
        image: `(height, width)` or `(height, width, channels)` 16-bit image.
        ksize: Positive kernel `(width, height)`.

    Returns:
        A new blurred image of the same shape and dtype.

    Example:
        ```pycon
        >>> image = np.array([[4, 4, 0, 3, 0], [3, 1, 4, 1, 5]], dtype=np.uint16)
        >>> _box_blur_16bit(image, (2, 3))[0, 4].item()
        2

        ```
    """
    kernel_width, kernel_height = ksize
    area = kernel_width * kernel_height
    column_sums = _window_sums(image.astype(np.int64), kernel_height, axis=0)
    sums = _window_sums(column_sums, kernel_width, axis=1)
    # OpenCV keeps int32 sums and float32 scaling only up to these kernel areas;
    # larger kernels sum and scale every pixel in float64.
    if area <= (1 << 15 if image.dtype == np.uint16 else 1 << 16):
        scaled = sums.astype(np.float32) * np.float32(1.0 / area)
    else:
        scaled = sums.astype(np.float64) * (1.0 / area)
    return _cast_array_like_opencv(scaled, image.dtype)


def _window_sums(
    values: npt.NDArray[np.integer], size: int, axis: int
) -> npt.NDArray[np.integer]:
    """Sum `size`-long windows along one axis over an OpenCV reflect-101 border.

    The window for output `i` covers `i - size // 2` to `i + size - 1 - size // 2`,
    the anchor OpenCV uses. Only this axis is padded, so a kernel much larger than
    the image costs one padded copy of the image along a single axis rather than
    along both.

    Args:
        values: Integer array to sum, in a dtype wide enough for every window sum.
        size: Positive window length.
        axis: Axis to sum along.

    Returns:
        Window sums with the same shape and dtype as `values`.

    Example:
        ```pycon
        >>> _window_sums(np.array([1, 2, 3, 4]), 3, axis=0).tolist()
        [5, 6, 9, 10]

        ```
    """
    length = values.shape[axis]
    padding = [(0, 0)] * values.ndim
    padding[axis] = (size // 2, size - 1 - size // 2)
    cumulative = np.cumsum(
        np.pad(values, padding, mode="reflect"), axis=axis, dtype=values.dtype
    )
    upper = np.take(cumulative, np.arange(size - 1, size - 1 + length), axis=axis)
    lower = np.take(cumulative, np.arange(-1, length - 1), axis=axis)
    # Index -1 above wrapped to the last row; the first window starts at zero.
    first = [slice(None)] * values.ndim
    first[axis] = slice(0, 1)
    lower[tuple(first)] = 0
    sums: npt.NDArray[np.integer] = upper - lower
    return sums


def _as_quad(points: npt.NDArray[Any], name: str) -> npt.NDArray[np.float64]:
    """Validate an OpenCV four-point float32 vector and return it as (4, 2) float64."""
    if not isinstance(points, np.ndarray) or points.dtype != np.float32:
        raise TypeError(f"{name} must be a float32 NumPy array, as in OpenCV")
    if points.shape not in _QUAD_SHAPES:
        raise ValueError(
            f"{name} must have shape (4, 2), (4, 1, 2) or (1, 4, 2), got {points.shape}"
        )
    quad = points.reshape(4, 2).astype(np.float64)
    if not np.all(np.isfinite(quad)):
        raise ValueError(f"{name} points must be finite")
    return quad


def _get_perspective_transform(
    src: npt.NDArray[np.float32], dst: npt.NDArray[np.float32]
) -> npt.NDArray[np.float64]:
    """Compute the perspective transform that maps four source points onto four targets.

    Solves OpenCV's eight-equation system in float64. OpenCV forms the product terms
    of that system (``-x*u``, ``-y*u``, ``-x*v``, ``-y*v``) from float32 point
    products, so the two backends agree to that float32 rounding rather than bit for
    bit, and this fallback is the more accurate of the two.

    The fallback does not check conditioning: a near-singular system, such as three
    nearly collinear source points, returns a finite ill-conditioned matrix. OpenCV
    instead switches to an SVD null-space solution (unit norm, ``m[2, 2] != 1``) when
    its LU solve fails or leaves a residual of at least 1e-8.

    Only OpenCV's default solve is supported: there is no ``solveMethod`` argument,
    and ``src`` and ``dst`` must be native-endian float32 arrays. Non-finite points
    raise, where OpenCV returns an all-NaN matrix.

    Raises:
        TypeError: If ``src`` or ``dst`` is not a float32 NumPy array.
        ValueError: If ``src`` or ``dst`` has an unsupported shape.
        ValueError: If ``src`` or ``dst`` has a non-finite point.
        ValueError: If the system is exactly singular (a zero LU pivot), where
            OpenCV returns a degenerate matrix instead.
    """
    x, y = _as_quad(src, "src").T
    u, v = _as_quad(dst, "dst").T
    ones = np.ones(4)
    zeros = np.zeros(4)
    # Rows follow OpenCV: u = (m00 x + m01 y + m02) / (m20 x + m21 y + 1),
    # rearranged to be linear in the eight unknown matrix entries.
    coefficients = np.vstack(
        (
            np.column_stack((x, y, ones, zeros, zeros, zeros, -x * u, -y * u)),
            np.column_stack((zeros, zeros, zeros, x, y, ones, -x * v, -y * v)),
        )
    )
    try:
        solution = np.linalg.solve(coefficients, np.concatenate((u, v)))
    except np.linalg.LinAlgError:
        raise ValueError("the perspective system of src and dst is singular") from None
    return np.append(solution, 1.0).reshape(3, 3)


def _perspective_transform(
    src: npt.NDArray[np.floating[Any]], m: npt.NDArray[Any]
) -> npt.NDArray[np.floating[Any]] | None:
    """Map two-channel points through a 3x3 perspective matrix like OpenCV.

    Points whose ``w`` is NaN or has ``|w| <= FLT_EPSILON`` map to ``(0, 0)``; other
    non-finite values follow IEEE arithmetic, as in OpenCV. The output keeps the
    shape and dtype of ``src``; empty input returns ``None``.

    Only 2-D points are supported: ``src`` is a native-endian float32 or float64 array
    of shape ``(rows, cols, 2)`` and ``m`` a ``(3, 3)`` integer or floating array.
    OpenCV's other forms are rejected: 3-D points with a 4x4 matrix, an affine
    ``(2, 3)`` matrix and a bool matrix.
    """
    if not isinstance(src, np.ndarray) or src.dtype not in (np.float32, np.float64):
        raise TypeError("src must be a float32 or float64 NumPy array, as in OpenCV")
    # Whether `m` is a real NumPy array; `isinstance` goes first to guard `m.dtype`.
    is_real_matrix = isinstance(m, np.ndarray) and (
        # An integer or floating dtype, which OpenCV accepts for the matrix.
        np.issubdtype(m.dtype, np.integer) or np.issubdtype(m.dtype, np.floating)
    )
    if not is_real_matrix:
        raise TypeError("m must be a real-valued NumPy array")
    if src.ndim != 3 or src.shape[-1] != 2:
        raise ValueError(
            f"src must have shape (rows, cols, 2), such as (N, 1, 2), got {src.shape}"
        )
    if m.shape != (3, 3):
        raise ValueError(f"m must have shape (3, 3) for 2-D points, got {m.shape}")
    if src.size == 0:
        return None

    points = src.reshape(-1, 2).astype(np.float64, copy=False)
    matrix = m.astype(np.float64, copy=False)
    x = points[:, 0]
    y = points[:, 1]
    # Points whose w is NaN or |w| <= FLT_EPSILON map to (0, 0) below; other
    # non-finite intermediates follow IEEE arithmetic as in OpenCV, so skip warnings.
    # Overflow, in the sums and again in the final cast to float32, gives IEEE
    # infinity as in OpenCV, so it must not raise under a caller's strict error policy.
    with np.errstate(invalid="ignore", over="ignore"):
        # Spell out the per-point sums instead of a matmul: matches OpenCV within FMA
        # rounding (bit-exact for float32).
        projected_x = x * matrix[0, 0] + y * matrix[0, 1] + matrix[0, 2]
        projected_y = x * matrix[1, 0] + y * matrix[1, 1] + matrix[1, 2]
        w = x * matrix[2, 0] + y * matrix[2, 1] + matrix[2, 2]
        # OpenCV maps points at or near infinity (|w| <= FLT_EPSILON, or NaN) to 0.
        finite_w = np.abs(w) > _FLT_EPSILON
        inverse_w = np.reciprocal(w, out=np.zeros_like(w), where=finite_w)
        mapped = np.column_stack((projected_x * inverse_w, projected_y * inverse_w))
        # Zero explicitly: an infinite coordinate times a zero inverse_w would be NaN.
        mapped[~finite_w] = 0.0
        result = mapped.astype(src.dtype, copy=False)
    return result.reshape(src.shape)
