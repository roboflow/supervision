"""Transform and composite images in memory.

Purpose: Share pixel operations between the public image utilities, drawing primitives
and annotators. Scope: Crop, resize, pad, tint and convert arrays or Pillow images. The
private     compositing functions also handle grayscale and straight-alpha BGRA
canvases. Usage: Call the public transforms with an image and the target dimensions or
color. Drawing code uses the private helpers on NumPy arrays. Outputs: The transforms
return images or dimensions. The overlay and coverage     helpers can write directly
into the destination. Failure: Invalid inputs raise as documented by each operation or
by its backend. Used by: The package API, annotators, inference slicing and visual
primitives.
"""

from __future__ import annotations

import math
import numbers
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.draw.color import Color, unify_to_bgr
from supervision.image.conversion import (
    _annotation_coverage_for,
    _mark_annotation_coverage,
    _reject_overlapping_pixels,
    ensure_cv2_image_for_standalone_function,
)
from supervision.image.types import ImageType, _is_bgra
from supervision.utils.internal import (
    has_masked_values,
    unwrap_legacy_real_scalar,
    warn_deprecated,
)


def _color_for_canvas(
    color_bgr: tuple[int, int, int], canvas: npt.NDArray[np.uint8]
) -> tuple[int, ...]:
    """Return the color as the pixel value OpenCV drawing writes to `canvas`.

    A grayscale canvas, shaped ``(H, W)`` or ``(H, W, 1)``, takes the first (blue)
    channel, as ``cv2.rectangle`` and ``cv2.fillPoly`` do, so masks match the boxes and
    polygons other annotators draw on the same scene. A BGRA canvas gets an opaque
    alpha, because OpenCV pads a 3-value color with 0 and would leave the drawn pixels
    fully transparent.
    """
    # The fallback blends higher-rank arrays using the same third-axis rule.
    if canvas.ndim == 2 or canvas.shape[2] == 1:
        return color_bgr[:1]
    if canvas.shape[2] == 4:
        return (*color_bgr, 255)
    return color_bgr


def _opacity_alpha(
    shape_hw: tuple[int, int],
    opacity: float,
    where: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.floating[Any]]:
    """Build per-pixel alpha with a trailing channel axis.

    Args:
        shape_hw: Height and width of the constant coverage array.
        opacity: Coverage value in covered pixels.
        where: Optional mask of shape `(H, W)`. Uncovered pixels receive zero.

    Returns:
        Coverage of shape `(H, W, 1)`. The constant form is float32. The masked
        form follows NumPy's promotion rules for a float32 array times the supplied
        scalar.

    Example:
        ```pycon
        >>> _opacity_alpha((1, 2), 0.5).tolist()
        [[[0.5], [0.5]]]
        >>> _opacity_alpha((1, 2), 0.5, np.array([[True, False]])).tolist()
        [[[0.5], [0.0]]]

        ```
    """
    if where is None:
        return np.full((*shape_hw, 1), opacity, dtype=np.float32)
    return where[..., None].astype(np.float32) * opacity


def _uint16_to_uint8_high_byte(values: npt.NDArray[np.uint16]) -> npt.NDArray[np.uint8]:
    """Reduce 16-bit pixel samples to 8 bits by dropping the low byte.

    Args:
        values: Unsigned 16-bit samples in any shape.

    Returns:
        High bytes of the samples, with the input shape preserved.

    Example:
        ```pycon
        >>> samples = np.array([255, 511, 65535], dtype=np.uint16)
        >>> _uint16_to_uint8_high_byte(samples).tolist()
        [0, 1, 255]

        ```
    """
    return (values >> 8).astype(np.uint8)


def _composite_over_bgra(
    scene: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.floating[Any]],
) -> npt.NDArray[np.uint8]:
    """Composite `overlay` over a straight-alpha BGRA region.

    Colors are weighted by how much each layer shows and divided by the result's
    alpha, so a translucent draw on a transparent scene keeps its color instead of
    fading toward the scene's hidden one. Where the result has no alpha at all the
    scene's color is kept.

    Args:
        scene: BGRA region of shape `(H, W, 4)`.
        overlay: BGR pixels of shape `(H, W, 3)`.
        alpha: Overlay coverage in `[0, 1]`, of shape `(H, W, 1)`.

    Returns:
        The composited BGRA region of shape `(H, W, 4)`.
    """
    scene_colors = scene[..., :3].astype(np.float32)
    scene_weight = (1 - alpha) * (scene[..., 3:].astype(np.float32) / 255.0)
    output_alpha = alpha + scene_weight
    colors = np.divide(
        alpha * overlay + scene_weight * scene_colors,
        output_alpha,
        out=scene_colors.copy(),
        where=np.broadcast_to(output_alpha > 0, scene_colors.shape),
    )
    return cast(
        npt.NDArray[np.uint8],
        cv2.convertScaleAbs(np.dstack([colors, output_alpha * 255.0])),
    )


#: Below this coverage, gather sparse pixels within a band or fallback region.
#: Indexing costs about 16 bytes per pixel. Above roughly one quarter coverage,
#: compositing the whole region is just as fast.
_MASKED_COMPOSITE_COVERAGE = 0.25


def _composites_pixel_by_pixel(scene: npt.NDArray[np.uint8], opacity: Any) -> bool:
    """Tell whether compositing only masked pixels gives the whole-scene result.

    That holds for a plain array whose pixels do not share memory, at a built-in
    or NumPy scalar opacity in `[0, 1]` that keeps alpha in float32. Zero alpha
    then leaves unmasked pixels unchanged, while a subclass, an opacity that
    overflows or is NaN, or pixels written twice through overlapping strides can
    change them.

    Args:
        scene: BGRA scene of shape `(H, W, 4)`.
        opacity: Opacity to composite at.

    Returns:
        `True` when only the masked pixels need compositing.

    Example:
        ```pycon
        >>> scene = np.zeros((2, 3, 4), dtype=np.uint8)
        >>> _composites_pixel_by_pixel(scene, 0.5)
        True
        >>> _composites_pixel_by_pixel(scene, float("nan"))
        False
        >>> _composites_pixel_by_pixel(np.broadcast_to(scene[:1], (2, 3, 4)), 0.5)
        False
        >>> column = np.lib.stride_tricks.as_strided(scene, (3, 1, 4), (2, 0, 1))
        >>> _composites_pixel_by_pixel(column, 0.5)
        False

        ```
    """
    if type(scene) is not np.ndarray:
        return False
    # Exact scalar types only: a subclass may compare or convert differently.
    # Reject an opacity that is neither a built-in number nor a NumPy scalar.
    if type(opacity) not in (int, float) and not (
        # A NumPy scalar; `__module__` rules out subclasses defined elsewhere.
        isinstance(opacity, (np.integer, np.floating))
        and type(opacity).__module__ == "numpy"
    ):
        return False
    if not 0 <= opacity <= 1:
        return False
    # OpenCV can round float64 ties differently for one pixel and a full row.
    if np.result_type(np.float32, opacity) != np.float32:
        return False
    rows, cols, channels = (abs(stride) for stride in scene.strides)
    height, width = scene.shape[:2]
    # A single column's stride is never used, so its row holds just one pixel.
    row_bytes = cols * width if width > 1 else 4
    # Pixels stay apart when channels are bytes, a pixel fits between columns
    # and a row fits between rows.
    return (
        # One byte between channels, so a pixel's four bytes stay together.
        channels == 1
        # A pixel (4 bytes) fits between columns; a single column has no step.
        and (width == 1 or cols >= 4)
        # A row fits between rows; a single row has no step.
        and (height == 1 or rows >= row_bytes)
    )


def _composite_masked_over_bgra(
    scene: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
    opacity: float,
) -> None:
    """Composite `overlay` over a BGRA scene in place where `mask` is set.

    Writable uint8 regions with independent pixels and float32 alpha use
    :func:`~supervision.image.ops._composite_bands_over_bgra` when
    :func:`~supervision.image.ops._composites_pixel_by_pixel` permits it and
    NumPy ignores underflow. Otherwise, gather only masked pixels below
    :data:`~supervision.image.ops._MASKED_COMPOSITE_COVERAGE` when safe, or
    composite the whole region.

    Args:
        scene: BGRA region of shape `(H, W, 4)`, modified in place.
        overlay: BGR pixels of shape `(H, W, 3)`.
        mask: Pixels to composite, of shape `(H, W)`.
        opacity: Opacity of `overlay` where `mask` is set.

    Example:
        ```pycon
        >>> scene = np.full((1, 8, 4), 200, dtype=np.uint8)
        >>> overlay = np.zeros((1, 8, 3), dtype=np.uint8)
        >>> mask = np.zeros((1, 8), dtype=bool)
        >>> mask[0, 0] = True
        >>> _composite_masked_over_bgra(scene, overlay, mask, 0.5)
        >>> scene[0, :2].tolist()
        [[88, 88, 88, 228], [200, 200, 200, 200]]

        ```
    """
    # Use bands only when skipped pixels and write errors stay unchanged.
    if (
        # Other dtypes may change even at zero alpha.
        scene.dtype == np.uint8
        # Preserve write errors even when no pixels are covered.
        and scene.flags.writeable
        # A later underflow must not leave earlier bands painted.
        and np.geterr()["under"] == "ignore"
        # Rule out shared pixels, subclasses and unsafe opacities.
        and _composites_pixel_by_pixel(scene, opacity)
    ):
        alpha = _opacity_alpha((1, 1), opacity, where=np.ones((1, 1), dtype=bool))
        # Higher precision can round a lone pixel differently in a band.
        if alpha.dtype == np.float32:
            _composite_bands_over_bgra(scene, overlay, mask, alpha)
            return

    covered = np.count_nonzero(mask)
    # Composite the whole scene, or only masked pixels when that is safe and cheaper.
    # A read-only scene keeps raising on the whole-scene write below.
    if (
        # Large coverage, where indexing is no faster than compositing everything.
        covered >= _MASKED_COMPOSITE_COVERAGE * mask.size
        # Unmasked pixels are not known to stay unchanged, so composite it all.
        or not _composites_pixel_by_pixel(scene, opacity)
        # An empty mask on a read-only scene: the masked path would not raise.
        or (covered == 0 and not scene.flags.writeable)
    ):
        alpha = _opacity_alpha(scene.shape[:2], opacity, where=mask)
        scene[:] = _composite_over_bgra(scene, overlay, alpha)
        return
    if covered == 0:
        # No pixel would change, and OpenCV 5.0 returns None for an empty pixel set.
        return
    rows, cols = np.nonzero(mask)
    # The pixels form an (N, 1) image, and an all-True mask gives their alpha the
    # same float type as the whole-scene path, so the results match bit for bit.
    pixels = scene[rows, cols][:, None]
    alpha = _opacity_alpha(
        pixels.shape[:2], opacity, where=np.ones(pixels.shape[:2], dtype=bool)
    )
    scene[rows, cols] = _composite_over_bgra(
        pixels, overlay[rows, cols][:, None], alpha
    )[:, 0]


#: Rows composited at a time by
#: :func:`~supervision.image.ops._composite_bands_over_bgra`, few enough to keep its
#: float temporaries small and in cache.
_COMPOSITE_BAND_ROWS = 32


def _composite_bands_over_bgra(
    scene: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
    alpha: npt.NDArray[np.floating[Any]],
) -> None:
    """Composite `overlay` in place where `mask` is set, a band of rows at a time.

    Bands keep the float temporaries small however large the scene is. In each band
    only the columns between the first and last masked pixel are composited, or just
    the masked pixels when they cover less than
    :data:`~supervision.image.ops._MASKED_COMPOSITE_COVERAGE` of that part. Other
    pixels are never written. Array subclasses and scenes whose pixels share memory
    are composited in one go, so every pixel is read before any is written, and so is
    any scene at a `float64` alpha.

    Args:
        scene: BGRA region of shape `(H, W, 4)`, modified in place.
        overlay: BGR pixels of shape `(H, W, 3)`.
        mask: Pixels to composite, a plain boolean array of shape `(H, W)`.
        alpha: Opacity of `overlay` where `mask` is set, of shape `(1, 1, 1)`.

    Example:
        ```pycon
        >>> scene = np.full((1, 3, 4), 200, dtype=np.uint8)
        >>> overlay = np.zeros((1, 3, 3), dtype=np.uint8)
        >>> mask = np.array([[True, False, False]])
        >>> alpha = _opacity_alpha((1, 1), 0.5)
        >>> _composite_bands_over_bgra(scene, overlay, mask, alpha)
        >>> scene[0].tolist()
        [[88, 88, 88, 228], [200, 200, 200, 200], [200, 200, 200, 200]]

        ```
    """
    masked_rows = np.flatnonzero(mask.any(axis=1))
    if masked_rows.size == 0:
        return
    first, stop = int(masked_rows[0]), int(masked_rows[-1]) + 1
    # Pixels that share memory are all read before any is written. OpenCV rounds
    # float64 ties differently for a lone pixel, so float64 alpha is not split either.
    is_plain = alpha.dtype == np.float32 and _composites_pixel_by_pixel(scene, 1.0)
    band_rows = _COMPOSITE_BAND_ROWS if is_plain else stop - first
    for start in range(first, stop, band_rows):
        rows = slice(start, min(start + band_rows, stop))
        columns = np.flatnonzero(mask[rows].any(axis=0))
        if columns.size == 0:
            continue
        band = (rows, slice(int(columns[0]), int(columns[-1]) + 1))
        band_scene, band_overlay, band_mask = scene[band], overlay[band], mask[band]
        is_sparse = (
            np.count_nonzero(band_mask) < _MASKED_COMPOSITE_COVERAGE * band_mask.size
        )
        if is_sparse or not is_plain:
            # The pixels form an (N, 1) image.
            pixels = np.nonzero(band_mask) if is_sparse else band_mask
            band_scene[pixels] = _composite_over_bgra(
                band_scene[pixels][:, None], band_overlay[pixels][:, None], alpha
            )[:, 0]
        else:
            composited = _composite_over_bgra(band_scene, band_overlay, alpha)
            if band_mask.all():
                band_scene[...] = composited
            else:
                np.copyto(band_scene, composited, where=band_mask[..., None])


def _composite_coverage_over_bgra(
    scene: npt.NDArray[np.uint8],
    colors: npt.NDArray[np.uint8] | npt.NDArray[np.float32] | tuple[int, int, int],
    coverage: npt.NDArray[np.uint8] | npt.NDArray[np.float32],
    opacity: float,
) -> npt.NDArray[np.uint8]:
    """Composite drawn colors over a BGRA scene in place, by coverage times opacity.

    Only the bounding box of the covered pixels is composited, so pixels outside the
    drawn shapes are left untouched. Colors may vary per pixel and coverage may
    be fractional (anti-aliased edges). For a uniform fill, use
    :func:`~supervision.draw.primitives._fill_over_bgra`.

    Args:
        scene: BGRA scene of shape `(H, W, 4)`, modified in place.
        colors: BGR colors of shape `(H, W, 3)`, or one BGR color for every pixel.
        coverage: Shape coverage of shape `(H, W)`, in `[0, 255]` for `uint8` or
            `[0, 1]` for floats.
        opacity: Opacity applied on top of the coverage, in `[0, 1]`.

    Returns:
        The composited scene.
    """
    bounds = _true_bounds(coverage)
    if bounds is None:
        return scene
    x_min, y_min, x_max, y_max = bounds
    region = (slice(y_min, y_max), slice(x_min, x_max))
    scale = opacity / 255.0 if coverage.dtype == np.uint8 else opacity
    alpha = coverage[region][..., None].astype(np.float32) * scale
    overlay = np.asarray(colors)
    if overlay.ndim == 3:
        overlay = overlay[region]
    scene[region] = _composite_over_bgra(scene[region], overlay, alpha)
    return scene


def _blend_colors_inside_mask(
    scene: npt.NDArray[np.uint8],
    where: npt.NDArray[np.bool_],
    colors: npt.NDArray[np.uint8],
    opacity: float,
) -> None:
    """Blend `colors` into `scene` in place at `opacity`, only where `where` is set.

    `colors` has the scene's `(H, W, 3)` shape. The blend is `addWeighted`, as in the
    other annotators. Blending the whole image and copying it through the mask is
    several times faster than gathering and scattering the masked pixels. Hidden
    mask entries and hidden scene channels are left as they were.

    Args:
        scene: 3-channel `uint8` image, changed in place.
        where: `(H, W)` boolean mask of the pixels to change.
        colors: `uint8` colors of the same shape as `scene`.
        opacity: Weight of `colors`. `<= 0` changes nothing and `>= 1` copies `colors`.

    Raises:
        ValueError: If a selective write could affect overlapping pixels or
            the scene mask shares memory with the pixels.

    Examples:
        ```pycon
        >>> scene = np.zeros((1, 3, 3), dtype=np.uint8)
        >>> colors = np.full((1, 3, 3), 200, dtype=np.uint8)
        >>> _blend_colors_inside_mask(
        ...     scene, np.array([[True, False, True]]), colors, 0.5
        ... )
        >>> scene[0, :, 0].tolist()
        [100, 0, 100]

        ```
    """
    where = np.ma.filled(where, False)
    if opacity <= 0 or not where.any():
        return
    painted: npt.NDArray[np.uint8]
    if opacity >= 1:
        painted = colors
    else:
        painted = cv2.addWeighted(colors, opacity, scene, 1 - opacity, 0)
    # A full assignment would clear the mask on a masked scene.
    if type(scene) is np.ndarray and type(where) is np.ndarray and where.all():
        scene[...] = painted
        return
    # `np.copyto` runs faster with a mask spelled out per channel than with a
    # broadcast `(H, W, 1)` one, so the mask is repeated over the channels.
    channel_mask = np.repeat(where[..., np.newaxis], scene.shape[2], axis=2)
    # Either the selection or the scene mask can hide a pixel sharing these bytes.
    _reject_overlapping_pixels(scene)
    if isinstance(scene, np.ma.MaskedArray):
        if np.shares_memory(scene, scene.mask):
            raise ValueError("Cannot draw into overlapping scene pixels and mask.")
        channel_mask &= ~np.ma.getmaskarray(scene)
    np.copyto(scene, painted, where=channel_mask)


def _true_bounds(mask: npt.NDArray[Any]) -> tuple[int, int, int, int] | None:
    """Return the tight box around the non-zero pixels of a 2-D array.

    The box is `(x_min, y_min, x_max, y_max)` with exclusive right and bottom edges, so
    it slices the array directly. An array with no non-zero pixel returns `None`.

    Example:
        ```pycon
        >>> mask = np.zeros((4, 6), dtype=bool)
        >>> mask[1:3, 2:5] = True
        >>> _true_bounds(mask)
        (2, 1, 5, 3)
        >>> _true_bounds(np.zeros((4, 6), dtype=bool)) is None
        True

        ```
    """
    row_any = np.asarray(mask.any(axis=1))
    if not row_any.any():
        return None
    height, width = mask.shape
    y_min = int(row_any.argmax())
    y_max = height - int(row_any[::-1].argmax())
    col_any = np.asarray(mask[y_min:y_max].any(axis=0))
    x_min = int(col_any.argmax())
    x_max = width - int(col_any[::-1].argmax())
    return x_min, y_min, x_max, y_max


def _clip_xyxy_to_size(
    xyxy: tuple[float, float, float, float], resolution_wh: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Bound each crop coordinate independently before truncating it.

    Args:
        xyxy: Coordinates in left, top, right, bottom order. Callers that need
            rounding should round before clipping.
        resolution_wh: Image width and height in pixels.

    Returns:
        Clipped coordinates in the same order, truncated toward zero.

    Example:
        ```pycon
        >>> _clip_xyxy_to_size((-1.5, 1.8, 8.5, 3.9), (8, 6))
        (0, 1, 8, 3)

        ```
    """
    x_min, y_min, x_max, y_max = xyxy
    width, height = resolution_wh
    return (
        int(np.clip(x_min, 0, width)),
        int(np.clip(y_min, 0, height)),
        int(np.clip(x_max, 0, width)),
        int(np.clip(y_max, 0, height)),
    )


def _has_infinite_crop_bound(bounds: npt.NDArray[Any]) -> bool:
    """Distinguish source infinities from finite values that overflow float64.

    Example:
        ```pycon
        >>> from decimal import Decimal
        >>> _has_infinite_crop_bound(np.array([0, 0, Decimal("1e400"), 3]))
        False
        >>> _has_infinite_crop_bound(np.array([0, 0, np.inf, 3]))
        True

        ```
    """
    for bound in bounds.flat:
        if isinstance(bound, bytes):
            bound = bound.decode("ascii")
        if isinstance(bound, str):
            # Finite numeric strings can also overflow when cast to float64.
            if bound.strip().lower().lstrip("+-") in ("inf", "infinity"):
                return True
        elif bound in (math.inf, -math.inf):
            return True
    return False


@ensure_cv2_image_for_standalone_function
def crop_image(
    image: ImageType,
    xyxy: npt.NDArray[np.number] | list[int] | tuple[int, int, int, int],
) -> ImageType:
    """Crop image based on bounding box coordinates.

    Args:
        image: The image to crop.
        xyxy:
            Bounding box coordinates in `(x_min, y_min, x_max, y_max)` format.
            Arrays are flattened in row-major order.

    Returns:
        Cropped image matching input
            type.

    Raises:
        TypeError: If ``image`` is not a ``numpy.ndarray`` or ``PIL.Image.Image``.
        ValueError: If ``xyxy`` cannot be interpreted as exactly four real numeric
            coordinates or contains NaN, NaT or a masked coordinate as described below.

    Note:
        Coordinates are rounded to integers and clipped to the image bounds
        before slicing. This keeps NumPy and Pillow inputs aligned and avoids
        negative-index wrap-around on NumPy arrays.
        A box with no pixels inside the image (outside it, or with no area)
        returns an empty image of the input type.

        Masked coordinates are rejected in NumPy masked arrays (including
        `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples
        up to NumPy's depth limit, or stored in object array cells. This covers
        stored items of subclasses such as namedtuples. Other containers and
        custom iteration, indexing or array protocols have no such guarantee.

        Infinite coordinates clip to the image edges. Complex coordinates with
        zero imaginary part use their real part. Passing either is deprecated
        in `0.34.2` and will raise `ValueError` from `0.37.0`. Pass finite
        real coordinates instead.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> xyxy = (400, 400, 800, 800)
        >>> cropped_image = sv.crop_image(image=image, xyxy=xyxy)
        >>> cropped_image.shape
        (400, 400, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> xyxy = (400, 400, 800, 800)
        >>> cropped_image = sv.crop_image(image=image, xyxy=xyxy)
        >>> cropped_image.shape
        (400, 400)

        ```

    ![crop-image](https://media.roboflow.com/supervision-docs/supervision-docs-crop-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    if has_masked_values(xyxy):
        raise ValueError("xyxy contains a masked coordinate.")
    try:
        raw_xyxy = np.asarray(xyxy)
    except np.ma.MaskError as exc:
        raise ValueError("xyxy contains a masked coordinate.") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "xyxy must contain exactly four finite numeric values."
        ) from exc
    if raw_xyxy.size != 4:
        raise ValueError(
            f"xyxy must contain exactly four values; got shape {raw_xyxy.shape}."
        )
    has_complex = False
    # A float cast can discard an imaginary part or turn NaT into a finite integer.
    if raw_xyxy.dtype.kind in "cOmMUS":
        # Keep the original precision and leave the caller's array untouched. Text
        # in a mixed list promotes every entry to text, so scan the original objects.
        scanned = (
            raw_xyxy
            if raw_xyxy.dtype.kind in "cOmM"
            else np.asarray(xyxy, dtype=object)
        )
        real_xyxy = np.empty(4, dtype=object)
        for index, bound in enumerate(scanned.flat):
            # Unwrap object entries without converting NumPy NaT scalars to None.
            seen: set[int] = set()
            while isinstance(bound, np.ndarray) and bound.size == 1:
                # A self-referential object array has no scalar coordinate.
                if id(bound) in seen:
                    raise ValueError("xyxy contains a cyclic coordinate.")
                seen.add(id(bound))
                bound = bound.flat[0]
            if isinstance(bound, (complex, np.complexfloating)):
                # Only a zero imaginary part preserves the coordinate exactly.
                if bound.imag != 0:
                    raise ValueError(
                        "xyxy must contain only finite real numeric values."
                    )
                has_complex = True
                bound = bound.real
            if isinstance(bound, (np.datetime64, np.timedelta64)) and np.isnat(bound):
                raise ValueError("xyxy must not contain NaT.")
            real_xyxy[index] = bound
        raw_xyxy = real_xyxy
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            xyxy_arr = np.asarray(raw_xyxy, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "xyxy must contain exactly four finite numeric values."
        ) from exc
    if np.isnan(xyxy_arr).any():
        raise ValueError("xyxy must not contain NaN.")
    if has_complex:
        warn_deprecated(
            "Passing complex coordinates to `crop_image` is deprecated in `0.34.2` "
            "and will raise `ValueError` from `0.37.0`. "
            "Pass real coordinates instead."
        )
    if np.isinf(xyxy_arr).any() and _has_infinite_crop_bound(raw_xyxy):
        warn_deprecated(
            "Passing infinite coordinates to `crop_image` is deprecated in `0.34.2` "
            "and will raise `ValueError` from `0.37.0`. "
            "Pass finite coordinates instead."
        )
    x_min, y_min, x_max, y_max = xyxy_arr.round().flatten()
    rounded_xyxy = (x_min, y_min, x_max, y_max)

    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        left, top, right, bottom = _clip_xyxy_to_size(rounded_xyxy, (width, height))
        return image[top:bottom, left:right]

    if isinstance(image, Image.Image):
        left, top, right, bottom = _clip_xyxy_to_size(rounded_xyxy, image.size)
        right, bottom = max(left, right), max(top, bottom)
        return image.crop((float(left), float(top), float(right), float(bottom)))

    raise TypeError(
        f"`image` must be a numpy.ndarray or PIL.Image.Image. Received {type(image)}"
    )


def _keep_single_channel_axis(
    result: npt.NDArray[Any], image: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Give ``result`` back the channel axis of an ``(H, W, 1)`` ``image``.

    OpenCV's ``resize`` and ``copyMakeBorder`` return ``(H, W)`` for an ``(H, W, 1)``
    input, while the NumPy fallback keeps the axis, so the shape would otherwise depend
    on whether OpenCV is installed.
    """
    if image.ndim == 3 and _is_single_channel(image) and result.ndim == 2:
        return result[..., np.newaxis]
    return result


def _is_single_channel(image: npt.NDArray[Any]) -> bool:
    """Return whether ``image`` is grayscale, shaped ``(H, W)`` or ``(H, W, 1)``."""
    # A grayscale image is either a plain 2D array or a 3D one with one channel.
    return image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)


def _resize_linear(
    image: npt.NDArray[Any], size_wh: tuple[int, int]
) -> npt.NDArray[Any]:
    """Resize ``image`` to ``size_wh`` with linear interpolation.

    A uint8 BGRA image whose alpha varies is interpolated with its colors weighted by
    alpha. Interpolating straight colors mixes the color hidden under a transparent
    pixel into its visible neighbors, which shows as a colored fringe along alpha edges.
    Fully transparent results keep the colors of a plain resize.
    """
    resized = cast(
        npt.NDArray[Any], cv2.resize(image, size_wh, interpolation=cv2.INTER_LINEAR)
    )
    is_bgra = image.dtype == np.uint8 and _is_bgra(image)
    # Keep the plain resize unless alpha-weighted interpolation can change the result.
    if (
        # Only uint8 BGRA images have an alpha channel to weight the colors by.
        not is_bgra
        # An identity resize, which keeps the plain result exactly.
        or size_wh == (image.shape[1], image.shape[0])
        # Uniform alpha, where the plain result is exact; its two scans run last.
        or image[..., 3].min() == image[..., 3].max()
    ):
        # Identity and uniform-alpha resizes preserve the plain result exactly.
        return resized
    alpha = image[..., 3:].astype(np.float32) / 255.0
    premultiplied = np.dstack([image[..., :3].astype(np.float32) * alpha, alpha])
    resized_premultiplied = cv2.resize(
        premultiplied, size_wh, interpolation=cv2.INTER_LINEAR
    )
    resized_alpha = resized_premultiplied[..., 3:]
    output_alpha = np.clip(np.rint(resized_alpha * 255.0), 0, 255).astype(np.uint8)
    # Restore straight colors in place, retaining the plain RGB wherever the
    # quantized output is transparent. This avoids another full float image.
    visible = output_alpha[..., 0] > 0
    np.divide(
        resized_premultiplied[..., :3],
        resized_alpha,
        out=resized_premultiplied[..., :3],
        where=visible[..., np.newaxis],
    )
    np.rint(resized_premultiplied[..., :3], out=resized_premultiplied[..., :3])
    np.clip(resized_premultiplied[..., :3], 0, 255, out=resized_premultiplied[..., :3])
    np.copyto(
        resized[..., :3],
        resized_premultiplied[..., :3],
        where=visible[..., np.newaxis],
        casting="unsafe",
    )
    resized[..., 3:] = output_alpha
    return resized


def _is_plain_complex(value: Any) -> bool:
    """Return whether ``value`` is a NumPy complex scalar or 0-d complex array.

    Only exact types count: a subclass may redefine the arithmetic.

    Example:
        ```pycon
        >>> _is_plain_complex(np.array(1j)), _is_plain_complex(np.array([1j]))
        (True, False)

        ```
    """
    value_type = type(value)
    complex_types = (np.complex64, np.complex128, np.clongdouble)
    # Compare by identity: `in` uses equality, which a metaclass can override.
    if any(value_type is complex_type for complex_type in complex_types):
        return True
    if value_type is not np.ndarray or value.ndim:
        return False
    return bool(value.dtype.kind == "c")


def _complex_image_dimension(size: int, scale_factor: np.complexfloating) -> int:
    """Truncate the complex product to at least one pixel, as in 0.34.1.

    Example:
        ```pycon
        >>> _complex_image_dimension(100, np.complex128(0.58))
        57

        ```
    """
    return max(1, int((size * scale_factor).real))


def _scaled_image_dimension(size: int, scale_factor: float) -> int:
    """Truncate the scaled dimension to at least one pixel.

    Example:
        ```pycon
        >>> _scaled_image_dimension(720, 0.7), _scaled_image_dimension(2, 1 - 2**-53)
        (504, 1)

        ```
    """
    scaled = size * scale_factor
    # Recover an integer one binary64 step above a fractional product, but only
    # when the multiplication rounded: an exact product such as 2 * (1 - 2**-53)
    # is genuinely fractional. Preserve multiplication and truncation for other
    # NumPy scalar precisions.
    # Nudge the product up one step only when the float multiplication rounded.
    if (
        # A binary64 product; other NumPy scalar precisions keep plain truncation.
        isinstance(scaled, float)
        # A fractional product; a whole one needs no recovery.
        and not scaled.is_integer()
        # Exact product differs from the float one, so it rounded; costliest, so last.
        and Fraction(size) * Fraction(float(scale_factor)) != Fraction(scaled)
    ):
        scaled = math.nextafter(scaled, math.inf)
    return max(1, int(scaled))


def _is_positive_finite_scale_factor(scale_factor: Any) -> bool:
    """Return whether ``scale_factor`` is a positive, finite real number.

    Uses type-aware checks for arbitrary-precision ``int``, ``Fraction``, and
    ``Decimal`` values so huge finite factors do not overflow a ``float`` cast.

    Example:
        ```pycon
        >>> from decimal import Decimal
        >>> _is_positive_finite_scale_factor(Decimal("1e10000"))
        True

        ```
    """
    # One-element arrays were unwrapped by the caller; anything left is no scalar.
    if isinstance(scale_factor, np.ndarray):
        return False
    non_real_types = (bool, np.bool_, complex, np.complexfloating, str, bytes)
    if isinstance(scale_factor, (*non_real_types, np.datetime64, np.timedelta64)):
        return False
    if isinstance(scale_factor, (int, np.integer, Fraction)):
        return bool(scale_factor > 0)
    if isinstance(scale_factor, Decimal):
        return scale_factor.is_finite() and scale_factor > 0
    if isinstance(scale_factor, (float, np.floating)):
        return bool(np.isfinite(scale_factor)) and bool(scale_factor > 0)
    try:
        is_finite = bool(math.isfinite(scale_factor))
    except (TypeError, ValueError, OverflowError):
        return False
    return is_finite and bool(scale_factor > 0)


@ensure_cv2_image_for_standalone_function
def scale_image(image: ImageType, scale_factor: float) -> ImageType:
    """Scale image by given factor. Scale factor > 1.0 zooms in, < 1.0 zooms out.

    Args:
        image: The image to scale.
        scale_factor: Factor by which to scale the image.

    Returns:
        Scaled image matching input
            type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If scale factor is non-numeric, non-finite, or non-positive.

    Note:
        `True` scales like `1` and a `numpy.timedelta64` whose `.item()` is an
        integer (such as nanoseconds) scales like that integer count. An exact
        NumPy complex scalar or plain zero-dimensional complex `numpy.ndarray`
        with zero imaginary part truncates the real part of the product without
        rounding correction. Other factors retain their `0.34.2` behavior,
        including scalar and array subclasses. A one-element or object array
        holding one zero-imaginary NumPy complex value still scales by its real
        part. Passing any of these factors is deprecated in `0.34.2` and will
        raise `ValueError` from `0.37.0`. A Python `complex` already raises
        `ValueError`, also inside an object array.
        Each axis is truncated to at least one pixel. A fractional product that
        is an instance of `float` can be corrected to the next integer when the
        multiplication rounded the product to the binary64 value just below it.
        A factor within one binary64 step of `1.0` can then leave a small image
        unchanged.
        A uint8 BGRA image whose alpha varies is interpolated with alpha-weighted
        colors, so the color hidden under a transparent pixel does not bleed into
        its visible neighbors.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> scaled_image = sv.scale_image(image=image, scale_factor=0.5)
        >>> scaled_image.shape
        (540, 960, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> scaled_image = sv.scale_image(image=image, scale_factor=0.5)
        >>> scaled_image.shape
        (960, 540)

        ```

    ![scale-image](https://media.roboflow.com/supervision-docs/supervision-docs-scale-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    raw_factor: Any = scale_factor
    try:
        scale_factor, is_deprecated_type = unwrap_legacy_real_scalar(
            scale_factor, temporal="timedelta"
        )
    except ValueError as exc:
        raise ValueError("Scale factor must be a positive finite real number.") from exc
    if not _is_positive_finite_scale_factor(scale_factor):
        raise ValueError("Scale factor must be a positive finite real number.")
    # Warn only for a call that still succeeds until the removal.
    if is_deprecated_type:
        warn_deprecated(
            "Passing a boolean, NumPy complex or `numpy.timedelta64` `scale_factor` "
            "to `scale_image` is deprecated in `0.34.2` and will raise `ValueError` "
            "from `0.37.0`. Pass a real number instead."
        )

    width_old, height_old = image.shape[1], image.shape[0]
    # A plain complex factor multiplies as given, so 0.34.1's size is reproduced.
    # Everything else takes the path of 0.34.2.
    if _is_plain_complex(raw_factor):
        width_new = _complex_image_dimension(width_old, raw_factor)
        height_new = _complex_image_dimension(height_old, raw_factor)
    else:
        width_new = _scaled_image_dimension(width_old, scale_factor)
        height_new = _scaled_image_dimension(height_old, scale_factor)
    resized = _resize_linear(image, (width_new, height_new))
    return cast(npt.NDArray[np.uint8], _keep_single_channel_axis(resized, image))


def _python_size_wh(resolution_wh: tuple[int, int]) -> tuple[int, int]:
    """Convert NumPy size scalars before aspect ratio and padding arithmetic.

    Narrow NumPy integers can overflow in aspect ratio products, and NumPy 1.x can
    produce floating-point results when subtracting from an unsigned size.

    Args:
        resolution_wh: Width followed by height, each a Python or NumPy integer.

    Returns:
        Width and height as native Python integers.

    Example:
        ```pycon
        >>> size = _python_size_wh((np.int32(640), np.uint64(480)))
        >>> size
        (640, 480)
        >>> type(size[0]) is int and type(size[1]) is int
        True

        ```
    """
    return cast(
        tuple[int, int],
        tuple(int(v) if isinstance(v, np.integer) else v for v in resolution_wh),
    )


@ensure_cv2_image_for_standalone_function
def resize_image(
    image: ImageType,
    resolution_wh: tuple[int, int],
    keep_aspect_ratio: bool = False,
) -> ImageType:
    """Resize image to specified resolution. Can optionally maintain aspect ratio.

    Args:
        image: The image to resize.
        resolution_wh: Target resolution as `(width, height)`. Dimensions may be
            Python integers or NumPy integer scalars.
        keep_aspect_ratio: Flag to maintain original aspect ratio.
            Defaults to `False`.

    Returns:
        Resized image matching input
            type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If `keep_aspect_ratio=True` and the source image has zero
            width or height.

    Note:
        With `keep_aspect_ratio=True` the fitted axis is rounded down to a whole
        pixel and keeps at least one pixel, so an aspect ratio too extreme to fit
        the target box returns a one-pixel-wide or one-pixel-tall image rather
        than raising. A target with the same aspect ratio as the image returns
        exactly the target size. A uint8 BGRA image whose alpha varies is
        interpolated with alpha-weighted colors, so the color hidden under a
        transparent pixel does not bleed into its visible neighbors.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> resized_image = sv.resize_image(
        ...     image=image, resolution_wh=(1000, 1000), keep_aspect_ratio=True
        ... )
        >>> resized_image.shape
        (562, 1000, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> resized_image = sv.resize_image(
        ...     image=image, resolution_wh=(1000, 1000), keep_aspect_ratio=True
        ... )
        >>> resized_image.shape
        (1000, 562)

        ```

    ![resize-image](https://media.roboflow.com/supervision-docs/supervision-docs-resize-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    target_width, target_height = _python_size_wh(resolution_wh)

    if keep_aspect_ratio:
        height_old, width_old = image.shape[:2]
        if height_old <= 0 or width_old <= 0:
            raise ValueError("Resize dimensions must be positive")
        # Compare and scale with integer products, not float ratios. A ratio such as
        # 640 / 427 is inexact, so `640 / (640 / 427)` gives 426.99999999999994 and
        # `int()` dropped a pixel from a fitted axis whose exact size is whole.
        # The fitted axis truncates to zero once the aspect ratio outgrows the target
        # box, and `cv2.resize` answers a zero-sized target with a bare assertion.
        # One pixel is the smallest image that still exists, so clamp there instead.
        if width_old * target_height >= target_width * height_old:
            width_new = target_width
            height_new = max(1, int(target_width * height_old // width_old))
        else:
            height_new = target_height
            width_new = max(1, int(target_height * width_old // height_old))
    else:
        width_new, height_new = target_width, target_height

    resized = _resize_linear(image, (width_new, height_new))
    return cast(npt.NDArray[np.uint8], _keep_single_channel_axis(resized, image))


@ensure_cv2_image_for_standalone_function
def letterbox_image(
    image: ImageType,
    resolution_wh: tuple[int, int],
    color: tuple[int, int, int] | Color = Color.BLACK,
) -> ImageType:
    """Resize image and pad with color to achieve desired resolution while maintaining
    aspect ratio.

    Args:
        image: The image to resize and pad. Accepts BGR arrays of shape
            ``(H, W, 3)``, BGRA arrays of shape ``(H, W, 4)``, grayscale
            arrays of shape ``(H, W)`` or ``(H, W, 1)``, or a PIL ``Image``.
        resolution_wh: Target resolution as `(width, height)`.
        color: Padding color. If tuple, should be in BGR format.
            Defaults to :attr:`~supervision.draw.color.Color.BLACK`.

    Returns:
        Letterboxed image matching input type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If the source image has zero width or height.

    Note:
        For BGRA inputs, the alpha channel in the padding region is set to
        0 (fully transparent). Grayscale inputs receive scalar padding
        from ``color[0]``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> letterboxed_image = sv.letterbox_image(
        ...     image=image, resolution_wh=(1000, 1000)
        ... )
        >>> letterboxed_image.shape
        (1000, 1000, 3)
        >>> gray = np.zeros((4, 6), dtype=np.uint8)
        >>> sv.letterbox_image(image=gray, resolution_wh=(10, 10)).shape
        (10, 10)

        ```

    ![letterbox-image](https://media.roboflow.com/supervision-docs/supervision-docs-letterbox-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    color = unify_to_bgr(color=color)
    target_width, target_height = _python_size_wh(resolution_wh)
    resized_image = resize_image(
        image=image, resolution_wh=resolution_wh, keep_aspect_ratio=True
    )
    height_new, width_new = resized_image.shape[:2]
    padding_top = (target_height - height_new) // 2
    padding_bottom = target_height - height_new - padding_top
    padding_left = (target_width - width_new) // 2
    padding_right = target_width - width_new - padding_left
    image_with_borders = cv2.copyMakeBorder(
        resized_image,
        padding_top,
        padding_bottom,
        padding_left,
        padding_right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return cast(
        npt.NDArray[np.uint8], _keep_single_channel_axis(image_with_borders, image)
    )


def _match_overlay_to_scene_channels(
    overlay: npt.NDArray[np.uint8], roi: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Return ``overlay`` in the channel layout of the scene region ``roi``.

    A grayscale scene, shaped ``(H, W)`` or ``(H, W, 1)``, takes a BGR overlay, such as
    an icon, as its gray luminance. A grayscale overlay is reshaped to the scene's
    layout, because ``cv2.resize`` drops the channel axis of a crop taken from an ``(H,
    W, 1)`` scene. A BGRA scene, shaped ``(H, W, 4)``, takes a BGR overlay with an
    opaque alpha, as :func:`~supervision.draw.primitives.draw_image` does, and a
    grayscale overlay as opaque gray.
    """
    if _is_bgra(roi):
        if _is_single_channel(overlay):
            # Gray fills every color channel, as it does when broadcast into BGR,
            # instead of landing in the alpha channel as well.
            gray = overlay.reshape(*overlay.shape[:2], 1)
            overlay = np.repeat(gray, 3, axis=2)
        if overlay.shape[2] == 3:
            opaque = np.full((*overlay.shape[:2], 1), 255, dtype=np.uint8)
            return np.concatenate((overlay, opaque), axis=2)
        return overlay
    if roi.ndim == 3 and roi.shape[2] != 1:
        return overlay
    if overlay.ndim == 3 and overlay.shape[2] == 3:
        overlay = cast(
            npt.NDArray[np.uint8],
            cv2.cvtColor(np.ascontiguousarray(overlay), cv2.COLOR_BGR2GRAY),
        )
    return overlay.reshape(roi.shape)


def _overlay_image(
    image: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    anchor: tuple[int, int],
) -> npt.NDArray[np.uint8]:
    """Overlay `overlay` onto `image` at `anchor`, clipping to scene bounds.

    Args:
        image: Background array, BGR of shape ``(H, W, 3)``, BGRA of shape
            ``(H, W, 4)``, or grayscale of shape ``(H, W)`` or ``(H, W, 1)``.
            Modified in place and returned.
        overlay: Overlay array of shape ``(H, W, 3)`` or ``(H, W, 4)``, or
            grayscale like ``image``; channel 4, when present, is treated as
            alpha. A BGR overlay is drawn as gray luminance on a grayscale
            ``image``, and a grayscale overlay as opaque gray on a BGRA ``image``.
            On a BGRA ``image``, an alpha overlay is composited over the scene's
            alpha, so hidden colors of transparent pixels do not darken it.
        anchor: ``(x, y)`` pixel position of the overlay top-left corner. May
            be negative (partial off-screen placement is clipped).

    Returns:
        The ``image`` array with the overlay applied.
    """
    scene_height, scene_width = image.shape[:2]
    image_height, image_width = overlay.shape[:2]
    anchor_x, anchor_y = anchor

    is_out_horizontally = anchor_x + image_width <= 0 or anchor_x >= scene_width
    is_out_vertically = anchor_y + image_height <= 0 or anchor_y >= scene_height

    if is_out_horizontally or is_out_vertically:
        return image

    x_min = max(anchor_x, 0)
    y_min = max(anchor_y, 0)
    x_max = min(scene_width, anchor_x + image_width)
    y_max = min(scene_height, anchor_y + image_height)

    crop_x_min = max(-anchor_x, 0)
    crop_y_min = max(-anchor_y, 0)
    crop_x_max = image_width - max((anchor_x + image_width) - scene_width, 0)
    crop_y_max = image_height - max((anchor_y + image_height) - scene_height, 0)

    overlay_crop = overlay[crop_y_min:crop_y_max, crop_x_min:crop_x_max]
    roi = image[y_min:y_max, x_min:x_max]
    alpha = None
    if _is_bgra(overlay_crop):
        alpha = overlay_crop[:, :, 3]
        overlay_crop = overlay_crop[:, :, :3]
    # Copy only when the opaque overlay gives the same result as compositing.
    if (
        # A plain uint8 overlay preserves the values copied into the scene.
        alpha is not None
        and type(overlay) is np.ndarray
        and overlay_crop.dtype == np.uint8
        # The BGRA scene must have independent pixels for direct assignment.
        and roi.dtype == np.uint8
        and _is_bgra(roi)
        and _composites_pixel_by_pixel(roi, 1.0)
        # Any translucent pixel still needs blending.
        and (alpha == 255).all()
    ):
        # An opaque overlay replaces the scene, so there is nothing to blend.
        roi[...] = overlay[crop_y_min:crop_y_max, crop_x_min:crop_x_max]
        return image
    if _is_bgra(roi) and alpha is not None:
        alpha_f32 = alpha.astype(np.float32)[..., None] / 255.0
        image[y_min:y_max, x_min:x_max] = _composite_over_bgra(
            roi, overlay_crop, alpha_f32
        )
        return image
    overlay_crop = _match_overlay_to_scene_channels(overlay=overlay_crop, roi=roi)

    coverage = _annotation_coverage_for(roi)
    if coverage is not None:
        opacity = 1.0 if alpha is None else alpha / 255
        _mark_annotation_coverage(coverage, overlay_crop == roi, opacity)

    if alpha is not None:
        alpha_f32 = alpha.astype(np.float32) / 255.0
        if roi.ndim == 3:
            alpha_f32 = alpha_f32[:, :, None]
        overlay_color = overlay_crop.astype(np.float32)
        blended = roi.astype(np.float32) * (1 - alpha_f32) + overlay_color * alpha_f32
        image[y_min:y_max, x_min:x_max] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        image[y_min:y_max, x_min:x_max] = overlay_crop

    return image


@ensure_cv2_image_for_standalone_function
def tint_image(
    image: ImageType,
    color: Color = Color.BLACK,
    opacity: float = 0.5,
) -> ImageType:
    """Tint image with solid color overlay at specified opacity.

    Args:
        image: The image to tint. Accepts BGR arrays of shape ``(H, W, 3)``,
            uint8 BGRA arrays of shape ``(H, W, 4)``, grayscale arrays of shape
            ``(H, W)`` or ``(H, W, 1)``, or a PIL ``Image``.
        color: Overlay tint color. Defaults to :attr:`~supervision.draw.color.Color.BLACK`.
        opacity: Blend ratio between overlay and image (0.0-1.0).
            Defaults to `0.5`. For BGRA arrays, this is the tint's alpha;
            the alpha component of `color` is ignored.

    Returns:
        Tinted image matching input
            type. The input image is left unchanged. A grayscale input comes back
            as a BGR array (or an RGB ``Image``), since the tint has a color.
            A BGRA input is composited using straight alpha, so transparent
            pixels become visible in proportion to `opacity` and opaque pixels
            match their BGR counterparts within rounding.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If opacity is non-real, non-finite, or outside [0.0, 1.0].

    Note:
        One-element arrays containing a valid opacity are accepted. Passing a boolean
        or a NumPy complex scalar with zero imaginary part is deprecated in
        `0.34.3` and will raise `ValueError` from `0.37.0`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> tinted_image = sv.tint_image(
        ...     image=image, color=sv.Color.ROBOFLOW, opacity=0.5
        ... )
        >>> tinted_image.shape
        (100, 100, 3)
        >>> int(image.max())
        0

        ```

    ![tint-image](https://media.roboflow.com/supervision-docs/supervision-docs-tint-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    opacity_error = "opacity must be a real number between 0.0 and 1.0"
    try:
        opacity, is_deprecated_type = unwrap_legacy_real_scalar(opacity)
    except ValueError as exc:
        raise ValueError(opacity_error) from exc
    # Reject invalid scalar types before comparing them to the opacity range.
    if (
        # NumPy registers timedelta64 as a real number despite its units.
        isinstance(opacity, np.timedelta64)
        # Decimal is a real opacity value but does not register with numbers.Real.
        or not isinstance(opacity, (numbers.Real, Decimal))
    ):
        raise ValueError(opacity_error)
    if isinstance(opacity, Decimal):
        is_valid_opacity = opacity.is_finite() and 0 <= opacity <= 1
    elif isinstance(opacity, (float, np.floating)):
        is_valid_opacity = bool(np.isfinite(opacity)) and bool(0.0 <= opacity <= 1.0)
    else:
        is_valid_opacity = bool(0 <= opacity <= 1)
    if not is_valid_opacity:
        raise ValueError("opacity must be between 0.0 and 1.0")
    if is_deprecated_type:
        warn_deprecated(
            "Passing a boolean or NumPy complex `opacity` to `tint_image` is "
            "deprecated in `0.34.3` and will raise `ValueError` from `0.37.0`. "
            "Pass a real number instead."
        )

    assert isinstance(image, np.ndarray)
    if _is_single_channel(image):
        # A three-channel overlay cannot be blended into a single-channel image.
        image = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    if _is_bgra(image):
        overlay = np.full_like(image[..., :3], fill_value=color.as_bgr())
        # Cast to the float32 alpha buffer directly to avoid double rounding.
        alpha = _opacity_alpha(image.shape[:2], opacity)
        return _composite_over_bgra(image, overlay, alpha)
    overlay = np.full_like(image, fill_value=color.as_bgr(), dtype=image.dtype)
    # No `dst`: let the blend allocate its own buffer. Passing `image` there wrote
    # the tint back into the caller's array for a NumPy input, while a Pillow input
    # was shielded by the ndarray conversion the decorator makes.
    # Compute the complement before narrowing either weight for the backend.
    if isinstance(opacity, Decimal):
        # At or below half the gap to the float below 1.0, beta rounds to 1.0.
        # Avoid constructing a Fraction with a huge denominator for tiny Decimals.
        beta = 1.0
        if opacity > Decimal.from_float(2.0**-54):
            # Fraction subtraction is independent of the caller's Decimal context.
            beta = float(1 - Fraction(opacity))
    else:
        beta = float(1 - opacity)
    return cast(
        npt.NDArray[np.uint8],
        cv2.addWeighted(
            src1=overlay,
            alpha=float(opacity),
            src2=image,
            beta=beta,
            gamma=0,
        ),
    )


@ensure_cv2_image_for_standalone_function
def grayscale_image(image: ImageType) -> ImageType:
    """Convert image to 3-channel grayscale. Luminance channel is broadcast to all three
    channels for compatibility with color-based drawing helpers.

    Args:
        image: The image to convert to grayscale. Accepts BGR arrays of shape
            ``(H, W, 3)``, grayscale arrays of shape ``(H, W)`` or ``(H, W, 1)``,
            or a PIL ``Image``.

    Returns:
        3-channel grayscale image
            matching input type.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        >>> grayscale_image = sv.grayscale_image(image=image)
        >>> grayscale_image.shape
        (100, 100, 3)

        ```

    ![grayscale-image](https://media.roboflow.com/supervision-docs/supervision-docs-grayscale-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    assert isinstance(image, np.ndarray)
    if _is_single_channel(image):
        return cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    grayscaled = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    return cast(npt.NDArray[np.uint8], cv2.cvtColor(grayscaled, cv2.COLOR_GRAY2BGR))


def get_image_resolution_wh(image: ImageType) -> tuple[int, int]:
    """Get image width and height as a tuple `(width, height)` for various image
    formats.

    Supports both `numpy.ndarray` images (with shape `(H, W, ...)`) and
    `PIL.Image.Image` inputs.

    Args:
        image: Input image.

    Returns:
        Image resolution as `(width, height)`.

    Raises:
        ValueError: If a `numpy.ndarray` image has fewer than 2 dimensions.
        TypeError: If `image` is not a supported type (`numpy.ndarray` or
            `PIL.Image.Image`).

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> sv.get_image_resolution_wh(image)
        (1920, 1080)

        ```
    """
    if isinstance(image, np.ndarray):
        if image.ndim < 2:
            raise ValueError(
                "NumPy image must have at least 2 dimensions (H, W, ...). "
                f"Received shape: {image.shape}"
            )
        height, width = image.shape[:2]
        return int(width), int(height)

    if isinstance(image, Image.Image):
        width, height = image.size
        return int(width), int(height)

    raise TypeError(
        "`image` must be a numpy.ndarray or PIL.Image.Image. "
        f"Received type: {type(image)}"
    )
