"""Rasterize detection footprints onto one boolean canvas."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision._cv2._drawing import _fill_poly
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.shapes.compact_mask import (
    CompactMask,
    _rle_split_cols,
)

if TYPE_CHECKING:
    from supervision.detection.core import Detections


def _validate_shape(
    actual: tuple[int, ...], expected: tuple[int | str, ...], name: str
) -> None:
    """Reject an array whose shape differs from ``expected`` before it is reduced.

    Args:
        actual: Shape of the array to check.
        expected: Required shape; a string entry names a free dimension of any size.
        name: How the array is called in the error message.

    Raises:
        ValueError: If the dimension count differs.
        ValueError: If a fixed dimension mismatches.
    """
    fixed_match = all(
        isinstance(want, str) or want == got
        for want, got in zip(expected, actual, strict=False)
    )
    if len(actual) != len(expected) or not fixed_match:
        expected_text = "(" + ", ".join(str(dim) for dim in expected) + ")"
        raise ValueError(
            f"{name} must have shape {expected_text}; got shape {tuple(actual)}."
        )


def _polygons_union_mask(
    polygons: npt.NDArray[np.number], resolution_wh: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """Rasterize the union of filled polygons onto one boolean canvas.

    Polygons rising more than a canvas height above the canvas are rasterized by
    the NumPy port of OpenCV's ``fillPoly``, which paints the same pixels but only
    visits canvas rows, so their cost is bounded by the canvas, not their extent.

    Args:
        polygons: Polygon vertices of shape ``(N, K, 2)`` in ``x``, ``y`` pixels,
            with ``K`` at least 1, truncated to integers as
            :func:`~supervision.detection.shapes.converters.polygon_to_mask` does.
            Polygons with non-finite vertices cover nothing.
        resolution_wh: Canvas width and height in pixels.

    Returns:
        Boolean array of shape ``(height, width)`` marking covered pixels.
    """
    width, height = resolution_wh
    canvas = np.zeros((height, width), dtype=np.uint8)
    finite = np.isfinite(polygons).all(axis=(1, 2))
    # One `fillPoly` call shares a single even-odd fill across all its contours,
    # so overlapping polygons would cancel each other out. Painting each polygon
    # separately onto the same canvas keeps their union.
    # Narrowing first can round a vertex just below a pixel boundary up to it.
    dtype = np.result_type(polygons.dtype, np.float64)
    valid = np.trunc(polygons[finite].astype(dtype, copy=False))
    limits = np.iinfo(np.int32)
    if np.any((valid < limits.min) | (valid > limits.max)):
        raise ValueError(
            "Polygon corner coordinates must fit in int32 after truncation; check "
            "that oriented box corners, and any coord_transform mapping them, give "
            "frame-scale pixel coordinates."
        )
    for polygon in valid.astype(np.int32):
        # OpenCV scans every row from a polygon's top vertex, including rows above
        # the canvas, so one corner far above the frame stalls it without painting
        # anything. Rows below, left or right of the canvas cost nothing, and a
        # polygon rising at most a canvas height above keeps OpenCV's speed.
        fill = _fill_poly if polygon[:, 1].min() < -height else cv2.fillPoly
        fill(canvas, [polygon], color=(1,))
    return canvas.astype(bool)


def _boxes_union_mask(
    xyxy: npt.NDArray[np.number], resolution_wh: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """Rasterize the union of half-open axis-aligned boxes onto one boolean canvas.

    Covers the same pixels as
    :func:`~supervision.detection.shapes.converters.xyxy_to_mask` with
    ``coordinate_convention="exclusive"`` reduced over the boxes, but allocates
    only the canvas, never one mask per box: box corners are accumulated in a
    2D difference array whose prefix sums count how many boxes cover each pixel.

    Args:
        xyxy: Boxes of shape ``(N, 4)`` as ``x_min``, ``y_min``, ``x_max``,
            ``y_max`` pixels, truncated toward zero. Boxes with a non-finite
            coordinate cover nothing.
        resolution_wh: Canvas width and height in pixels.

    Returns:
        Boolean array of shape ``(height, width)`` marking covered pixels.
    """
    width, height = resolution_wh
    boxes = np.asarray(xyxy, dtype=np.float64)
    boxes = boxes[np.isfinite(boxes).all(axis=1)]
    # Truncate like `int()` in `xyxy_to_mask`, then clip every edge into the
    # canvas so each half-open span [min, max) indexes inside the counter below.
    limits = np.array([width, height, width, height], dtype=np.float64)
    edges = np.clip(np.trunc(boxes), 0, limits).astype(np.intp)
    edges = edges[(edges[:, 2] > edges[:, 0]) & (edges[:, 3] > edges[:, 1])]
    x_min, y_min, x_max, y_max = edges.T
    # +1 at the top-left and bottom-right corners, -1 at the other two; the
    # prefix sums along both axes turn this into a per-pixel coverage count.
    # `np.add.at` accumulates corners shared by duplicate or adjacent boxes.
    coverage = np.zeros((height + 1, width + 1), dtype=np.int32)
    np.add.at(coverage, (y_min, x_min), 1)
    np.add.at(coverage, (y_min, x_max), -1)
    np.add.at(coverage, (y_max, x_min), -1)
    np.add.at(coverage, (y_max, x_max), 1)
    np.cumsum(coverage, axis=0, out=coverage)
    np.cumsum(coverage, axis=1, out=coverage)
    return coverage[:height, :width] > 0


def _detections_to_union_mask(
    detections: Detections, resolution_wh: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    """Rasterize the union of all detection footprints onto one boolean canvas.

    The footprint source follows the order
    :attr:`~supervision.detection.core.Detections.area` uses: segmentation masks
    (dense or :class:`~supervision.detection.shapes.compact_mask.CompactMask`, which is
    never densified), then oriented boxes stored in
    ``data[ORIENTED_BOX_COORDINATES]``, then axis-aligned boxes. Axis-aligned
    boxes use the exclusive convention of
    :attr:`~supervision.detection.core.Detections.box_area`, so a box
    ``[0, 0, 10, 10]`` covers 100 pixels.

    The canvas shares its origin with the frame the detections come from, but
    need not share its size: masks are cropped to the canvas when the frame is
    larger and zero-padded when it is smaller, and boxes are clipped to it.

    Args:
        detections: Detections whose footprints are unioned.
        resolution_wh: Canvas width and height in pixels.

    Returns:
        Boolean array of shape ``(height, width)`` marking covered pixels; all
            `False` for empty `detections`.

    Raises:
        ValueError: If a dense mask is not of shape ``(N, H, W)``, with ``N``
            detections.
        ValueError: If the oriented box corners are not of shape ``(N, 4, 2)``, with
            ``N`` detections.
    """
    width, height = resolution_wh
    if len(detections) == 0:
        return np.zeros((height, width), dtype=bool)
    mask = detections.mask
    if mask is not None:
        if not isinstance(mask, CompactMask):
            _validate_shape(np.shape(mask), (len(detections), "H", "W"), "mask")
        canvas = np.zeros((height, width), dtype=bool)
        if isinstance(mask, CompactMask):
            # Read only columns intersecting the zone; even a single foreground
            # run can span a crop too large to decode or expand into intervals.
            for rle, shape, offset in zip(mask._rles, mask._crop_shapes, mask.offsets):
                crop_h, crop_w = (int(value) for value in shape)
                offset_x, offset_y = (int(value) for value in offset)
                x_start = max(0, -offset_x)
                x_stop = min(crop_w, width - offset_x)
                # Crop lies fully left, right, below or above the canvas: skip it.
                if x_stop <= x_start or offset_y >= height or offset_y + crop_h <= 0:
                    continue
                columns = _rle_split_cols(rle, crop_h, crop_w, x_start, x_stop - 1)
                for x, runs in enumerate(columns, start=x_start + offset_x):
                    y = offset_y
                    for index, length in enumerate(runs):
                        end = y + length
                        # Odd runs are foreground; paint those overlapping the canvas.
                        if index % 2 and end > 0 and y < height:
                            canvas[max(y, 0) : min(end, height), x] = True
                        y = end
        else:
            # Reduce only the overlapping window: pixels beyond the canvas are
            # outside the zone, and canvas pixels beyond the frame stay empty.
            overlap_h = min(int(mask.shape[1]), height)
            overlap_w = min(int(mask.shape[2]), width)
            canvas[:overlap_h, :overlap_w] = np.any(
                mask[:, :overlap_h, :overlap_w], axis=0
            )
        return canvas
    if ORIENTED_BOX_COORDINATES in detections.data:
        polygons = np.asarray(detections.data[ORIENTED_BOX_COORDINATES])
        # Oriented boxes have exactly four corners; any other count would be
        # rasterized as a different shape, or fail inside the backend.
        _validate_shape(
            polygons.shape,
            (len(detections), 4, 2),
            f"data[{ORIENTED_BOX_COORDINATES!r}]",
        )
        return _polygons_union_mask(polygons, resolution_wh)
    return _boxes_union_mask(detections.xyxy, resolution_wh)


def _oriented_box_corners(detections: Detections) -> npt.NDArray[np.number]:
    """Read oriented boxes as four ordered points per detection.

    Args:
        detections: Detections with ordered ``(x, y)`` corners in
            ``data[ORIENTED_BOX_COORDINATES]`` shaped ``(N, 4, 2)`` or ``(N, 8)``,
            where ``N`` is the number of detections.

    Returns:
        Corners of shape ``(N, 4, 2)`` in the original order and dtype.

    Raises:
        ValueError: If the corners match neither layout for ``N`` detections.

    Example:
        ```pycon
        >>> import supervision as sv
        >>> flat = np.array([[1, 0, 3, 0, 3, 2, 1, 2]])
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[1, 0, 3, 2]]),
        ...     data={ORIENTED_BOX_COORDINATES: flat},
        ... )
        >>> _oriented_box_corners(detections).tolist()
        [[[1, 0], [3, 0], [3, 2], [1, 2]]]

        ```
    """
    corners = np.asarray(detections.data[ORIENTED_BOX_COORDINATES])
    count = len(detections)
    if corners.shape == (count, 8):
        return corners.reshape(count, 4, 2)
    if corners.shape != (count, 4, 2):
        raise ValueError(
            f"data[{ORIENTED_BOX_COORDINATES!r}] must have shape "
            f"({count}, 4, 2) or ({count}, 8); got shape {corners.shape}."
        )
    return corners
