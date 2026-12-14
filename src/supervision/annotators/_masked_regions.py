"""Blur and pixelate the pixels inside a mask, using only the pixels inside it."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2


def _mask_bounds(region: npt.NDArray[np.bool_]) -> tuple[int, int, int, int] | None:
    """Return the exclusive bounds of the true pixels of a mask.

    Args:
        region: Boolean array of shape `(height, width)`.

    Returns:
        `(x1, y1, x2, y2)`, or `None` when no pixel is true.

    Examples:
        ```pycon
        >>> region = np.zeros((6, 8), dtype=bool)
        >>> region[1:3, 2:5] = True
        >>> _mask_bounds(region)
        (2, 1, 5, 3)
        >>> _mask_bounds(np.zeros((6, 8), dtype=bool)) is None
        True

        ```
    """
    rows = np.flatnonzero(region.any(axis=1))
    if rows.size == 0:
        return None
    columns = np.flatnonzero(region.any(axis=0))
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def _write_inside_mask(
    pixels: npt.NDArray[Any],
    region: npt.NDArray[np.bool_],
    values: npt.NDArray[np.float32] | npt.NDArray[np.float64],
) -> None:
    """Store `values` into `pixels` where `region` is true, rounding integer types.

    Args:
        pixels: Image crop of shape `(h, w)` or `(h, w, c)`, changed in place; it may
            be a view of the scene.
        region: Boolean array of shape `(h, w)` selecting the pixels to store.
        values: New pixel values with the same shape as `pixels`.

    Examples:
        ```pycon
        >>> pixels = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        >>> region = np.array([[True, False], [False, True]])
        >>> _write_inside_mask(pixels, region, np.array([[1.4, 9.0], [9.0, 2.6]]))
        >>> pixels.tolist()
        [[1, 20], [30, 3]]

        ```
    """
    if np.issubdtype(pixels.dtype, np.integer):
        limits = np.iinfo(pixels.dtype)
        values = np.clip(np.rint(values), limits.min, limits.max)
    # Converting the whole crop and copying under a broadcast mask is several times
    # faster than indexing the three-channel array with a boolean mask.
    where = region[..., np.newaxis] if pixels.ndim == 3 else region
    np.copyto(pixels, values.astype(pixels.dtype), where=where)


def _weighted_pixels(
    pixels: npt.NDArray[Any], region: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Return the pixel values and the 0/1 weights, both zero outside `region`.

    Args:
        pixels: Image crop of shape `(h, w)` or `(h, w, c)`.
        region: Boolean array of shape `(h, w)`.

    Returns:
        The weighted pixels with shape `(h, w, c)` and the weights with shape
            `(h, w)`; a grayscale crop gets a single channel axis.

    Examples:
        ```pycon
        >>> pixels = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        >>> region = np.array([[True, False], [False, True]])
        >>> weighted, weight = _weighted_pixels(pixels, region)
        >>> weighted[..., 0].tolist()
        [[10.0, 0.0], [0.0, 40.0]]
        >>> weighted.shape, weight.tolist()
        ((2, 2, 1), [[1.0, 0.0], [0.0, 1.0]])

        ```
    """
    weight = region.astype(np.float32)
    # `np.asarray` drops a masked array's mask, and `where` zero-fills the pixels
    # outside the region, so no hidden value can reach the filter.
    channels = np.asarray(pixels).reshape(*region.shape, -1).astype(np.float32)
    return np.where(region[..., np.newaxis], channels, np.float32(0)), weight


def blur_inside_mask(
    scene: npt.NDArray[Any], region: npt.NDArray[np.bool_], kernel_size: int
) -> None:
    """Replace each pixel in `region` with the mean of the region pixels around it.

    The result at a pixel is `blur(scene * region) / blur(region)`, so a pixel
    outside `region` never contributes, however close it is. Pixels outside `region`
    are left byte-identical.

    Args:
        scene: Image of shape `(H, W)`, `(H, W, 1)`, `(H, W, 3)` or `(H, W, 4)`,
            changed in place.
        region: Boolean array of shape `(H, W)` marking the pixels to blur.
        kernel_size: Side of the square averaging window in pixels.

    Note:
        The sums are in `float32`, so for windows of more than about 65,000 pixels the
        mean of an 8-bit image can be off by one level.

    Examples:
        ```pycon
        >>> scene = np.zeros((1, 6), dtype=np.uint8)
        >>> scene[0, :3] = 90
        >>> scene[0, 3:] = 255
        >>> region = np.array([[True, True, True, False, False, False]])
        >>> blur_inside_mask(scene, region, 3)
        >>> scene.tolist()
        [[90, 90, 90, 255, 255, 255]]

        ```
    """
    bounds = _mask_bounds(region)
    if bounds is None:
        return
    x1, y1, x2, y2 = bounds
    crop_region = region[y1:y2, x1:x2]
    crop = scene[y1:y2, x1:x2]
    weighted, weight = _weighted_pixels(crop, crop_region)
    crop_height, crop_width = crop_region.shape
    # A window of twice the crop's length reaches every pixel of the crop from any
    # pixel in it, so a larger one adds only zeros. Capping it keeps the padding, and
    # the memory, bounded by the crop instead of by `kernel_size`.
    window_x = min(kernel_size, 2 * crop_width)
    window_y = min(kernel_size, 2 * crop_height)
    # Zero padding at least as wide as the window keeps the border of the crop, and
    # any reflection OpenCV makes there, from reading pixels outside the region.
    pad = ((window_y, window_y), (window_x, window_x))
    window = (window_x, window_y)
    total = np.asarray(cv2.blur(np.pad(weighted, (*pad, (0, 0))), window))
    count = np.asarray(cv2.blur(np.pad(weight, pad), window))
    total = total.reshape(*count.shape, -1)[window_y:-window_y, window_x:-window_x]
    count = count[window_y:-window_y, window_x:-window_x]
    # Inside the region the window holds at least the pixel itself.
    mean = total / np.where(crop_region, count, 1.0)[..., np.newaxis]
    _write_inside_mask(crop, crop_region, mean.reshape(crop.shape))


def pixelate_inside_mask(
    scene: npt.NDArray[Any], region: npt.NDArray[np.bool_], pixel_size: int
) -> None:
    """Replace each pixel in `region` with the mean of its block's region pixels.

    Blocks are `pixel_size` pixels square and aligned to the top-left corner of the
    scene, so the result does not depend on where `region` lies. A block takes the mean
    of only its pixels inside `region`, so a pixel outside it never contributes, and
    pixels outside `region` are left byte-identical.

    Args:
        scene: Image of shape `(H, W)`, `(H, W, 1)`, `(H, W, 3)` or `(H, W, 4)`,
            changed in place.
        region: Boolean array of shape `(H, W)` marking the pixels to pixelate.
        pixel_size: Side of a block in pixels.

    Examples:
        ```pycon
        >>> scene = np.array([[10, 30, 100, 200]], dtype=np.uint8)
        >>> region = np.array([[True, True, True, False]])
        >>> pixelate_inside_mask(scene, region, 2)
        >>> scene.tolist()
        [[20, 20, 100, 200]]

        ```
    """
    bounds = _mask_bounds(region)
    if bounds is None:
        return
    height, width = region.shape
    x1, y1, x2, y2 = bounds
    # Snap the crop to the block grid, so each block is whole or cut by the scene edge.
    x1, y1 = x1 // pixel_size * pixel_size, y1 // pixel_size * pixel_size
    x2 = min(width, -(-x2 // pixel_size) * pixel_size)
    y2 = min(height, -(-y2 // pixel_size) * pixel_size)
    crop_region = region[y1:y2, x1:x2]
    crop = scene[y1:y2, x1:x2]
    weighted, weight = _weighted_pixels(crop, crop_region)
    crop_height, crop_width = crop_region.shape
    # The crop starts on the grid, so a crop shorter than a block is one partial block.
    # Using its length as the block side keeps the padding and the expanded means
    # bounded by the crop instead of by `pixel_size`.
    block_y = min(pixel_size, crop_height)
    block_x = min(pixel_size, crop_width)
    blocks_high = -(-crop_height // block_y)
    blocks_wide = -(-crop_width // block_x)
    to_blocks = (
        (0, blocks_high * block_y - crop_height),
        (0, blocks_wide * block_x - crop_width),
    )
    channels = weighted.shape[2]
    total = (
        np.pad(weighted, (*to_blocks, (0, 0)))
        .reshape(blocks_high, block_y, blocks_wide, block_x, channels)
        .sum(axis=(1, 3), dtype=np.float64)
    )
    count = (
        np.pad(weight, to_blocks)
        .reshape(blocks_high, block_y, blocks_wide, block_x)
        .sum(axis=(1, 3), dtype=np.float64)
    )
    mean = total / np.maximum(count, 1.0)[..., np.newaxis]
    expanded = np.repeat(np.repeat(mean, block_y, axis=0), block_x, axis=1)
    _write_inside_mask(
        crop, crop_region, expanded[:crop_height, :crop_width].reshape(crop.shape)
    )
