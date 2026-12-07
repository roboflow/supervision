from __future__ import annotations

from typing import cast

import numpy as np
import numpy.typing as npt

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.inference.inference_slicer import InferenceSlicer
from supervision.detection.shapes.boxes import (
    clip_boxes,
    move_boxes,
    move_oriented_boxes,
    obb_polygon_area,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.image.ops import crop_image, get_image_resolution_wh
from supervision.image.types import ImageType


def _validate_wh_pair(
    value: int | tuple[int, int], name: str, *, min_value: int
) -> tuple[int, int]:
    """Validate and normalize a scalar or 2-tuple resolution/overlap pair."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        pair = (int(value), int(value))
    elif isinstance(value, tuple) and len(value) == 2:
        w, h = value
        if (
            not isinstance(w, (int, np.integer))
            or isinstance(w, bool)
            or not isinstance(h, (int, np.integer))
            or isinstance(h, bool)
        ):
            raise ValueError(
                f"{name} tuple elements must be integers, "
                f"got ({type(w).__name__}, {type(h).__name__})."
            )
        pair = (int(w), int(h))
    else:
        raise ValueError(
            f"{name} must be an integer or a 2-tuple of integers, got {value!r}."
        )

    for axis_name, component in zip(("width", "height"), pair):
        if component < min_value:
            raise ValueError(
                f"{name} {axis_name} must be >= {min_value}, got {component}."
            )
    return pair


def _validate_min_visibility(min_visibility: float) -> float:
    """Validate that `min_visibility` is a finite number in `[0.0, 1.0]`."""
    if isinstance(min_visibility, bool) or not isinstance(
        min_visibility, (int, float, np.number)
    ):
        raise ValueError(
            f"min_visibility must be a number in [0.0, 1.0], got {min_visibility!r}."
        )
    value = float(min_visibility)
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError(
            f"min_visibility must be between 0.0 and 1.0 inclusive, got {value!r}."
        )
    return value


def _polygon_area_2d(points: list[tuple[float, float]]) -> float:
    """Compute polygon area from ordered 2D vertices via the shoelace formula."""
    if len(points) < 3:
        return 0.0
    area = 0.0
    num_pts = len(points)
    for idx in range(num_pts):
        x1, y1 = points[idx]
        x2, y2 = points[(idx + 1) % num_pts]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _clip_polygon_to_half_plane(
    polygon: list[tuple[float, float]],
    axis: int,
    bound: float,
    keep_greater: bool,
) -> list[tuple[float, float]]:
    """Clip a non-empty 2D polygon against a single axis-aligned half-plane."""

    def is_inside(pt: tuple[float, float]) -> bool:
        """Return whether `pt` lies inside the active half-plane."""
        coord = pt[axis]
        return coord >= bound if keep_greater else coord <= bound

    def intersect(
        p1: tuple[float, float], p2: tuple[float, float]
    ) -> tuple[float, float]:
        """Compute edge intersection with `coord == bound`."""
        c1, c2 = p1[axis], p2[axis]
        # Only called for straddling edges (`curr_in != prev_in`), so `c1 != c2`.
        t = (bound - c1) / (c2 - c1)
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        return (x, y)

    output: list[tuple[float, float]] = []
    prev = polygon[-1]
    prev_in = is_inside(prev)
    for curr in polygon:
        curr_in = is_inside(curr)
        if curr_in:
            if not prev_in:
                output.append(intersect(prev, curr))
            output.append(curr)
        elif prev_in:
            output.append(intersect(prev, curr))
        prev = curr
        prev_in = curr_in
    return output


def _clipped_obb_areas(
    shifted_obb: npt.NDArray[np.number],
    tile_w: int,
    tile_h: int,
) -> npt.NDArray[np.float64]:
    """Compute exact intersection areas between OBB polygons and a tile rectangle."""
    num_boxes = shifted_obb.shape[0]
    areas = np.zeros(num_boxes, dtype=np.float64)
    w_bound = float(tile_w)
    h_bound = float(tile_h)
    half_planes: tuple[tuple[int, float, bool], ...] = (
        (0, 0.0, True),
        (0, w_bound, False),
        (1, 0.0, True),
        (1, h_bound, False),
    )

    for idx in range(num_boxes):
        poly: list[tuple[float, float]] = [
            (float(shifted_obb[idx, c, 0]), float(shifted_obb[idx, c, 1]))
            for c in range(4)
        ]
        for axis, bound, keep_greater in half_planes:
            poly = _clip_polygon_to_half_plane(poly, axis, bound, keep_greater)
            if len(poly) < 3:
                break
        areas[idx] = _polygon_area_2d(poly)
    return areas


def _box_areas(xyxy: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute non-negative areas for `(N, 4)` `[x1, y1, x2, y2]` boxes."""
    widths = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
    heights = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
    return widths * heights


def _empty_tile_detections(
    detections: Detections, tile_w: int, tile_h: int
) -> Detections:
    """Create an empty :class:`~supervision.detection.core.Detections` for one tile."""
    empty = detections.select(slice(0))
    if isinstance(detections.mask, CompactMask):
        empty.mask = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (tile_h, tile_w),
        )
    elif detections.mask is not None:
        empty.mask = np.empty((0, tile_h, tile_w), dtype=detections.mask.dtype)
    return empty


def _crop_tile_image(image: ImageType, offset: npt.NDArray[np.int_]) -> ImageType:
    """Crop a tile image and return an independent copy."""
    if isinstance(image, np.ndarray):
        tx1, ty1, tx2, ty2 = (int(v) for v in offset)
        return cast(ImageType, image[ty1:ty2, tx1:tx2].copy())
    return crop_image(image=image, xyxy=offset)


class TrainingSlicer:
    """Slice labeled images into overlapping tiles for training datasets.

    `TrainingSlicer` splits an image and its ground-truth
    :class:`~supervision.detection.core.Detections` into grid tiles matching
    :class:`~supervision.detection.inference.inference_slicer.InferenceSlicer`,
    translating boxes, oriented bounding boxes, and masks into each tile's
    coordinate frame while filtering out boundary objects that fall below
    `min_visibility`.

    Tile sizing follows the same grid rules as
    :class:`~supervision.detection.inference.inference_slicer.InferenceSlicer`:
    - When `overlap_wh > 0` along an axis and the image exceeds `slice_wh`,
      the final tile snaps inward so all tiles along that axis have full
      `slice_wh` extent.
    - When `overlap_wh == 0` and an image dimension is not evenly divisible by
      `slice_wh`, the trailing edge tile is cropped to the remaining pixels.
    - When an image dimension is smaller than or equal to `slice_wh`, a single
      tile spans `[0, image_size]`.

    Args:
        slice_wh: Dimensions `(width, height)` or square size of each tile in
            pixels. Must contain positive integers. Defaults to `320`.
        overlap_wh: Overlap `(width, height)` or square overlap in pixels
            between adjacent tiles. Must contain non-negative integers strictly
            smaller than `slice_wh`. Defaults to `64`.
        min_visibility: Minimum fraction in `[0.0, 1.0]` of an annotation's
            original area (mask pixels when masks are attached, OBB polygon area
            when oriented boxes are present without masks, otherwise box area)
            that must remain inside a tile to keep the detection. Detections
            with zero intersection are always dropped, even when
            `min_visibility=0.0`. Defaults to `0.2`.
        keep_empty_tiles: If `True`, tiles with no surviving detections are
            still returned with an empty
            :class:`~supervision.detection.core.Detections`. If `False`, empty
            tiles are omitted. Defaults to `True`.

    Raises:
        ValueError: If `slice_wh` contains non-positive or non-integer values,
            `overlap_wh` contains negative or non-integer values or meets/exceeds
            `slice_wh`, `min_visibility` is outside `[0.0, 1.0]`, or
            `keep_empty_tiles` is not a `bool`.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[10, 10, 40, 40], [70, 70, 90, 90]], dtype=float),
        ...     class_id=np.array([0, 1]),
        ... )
        >>> slicer = sv.TrainingSlicer(slice_wh=60, overlap_wh=20, min_visibility=0.5)
        >>> tiles = slicer(image, detections)
        >>> len(tiles)
        4
        >>> tiles[0][0].shape
        (60, 60, 3)
        >>> tiles[0][1].xyxy.tolist()
        [[10.0, 10.0, 40.0, 40.0]]

        ```
    """

    def __init__(
        self,
        slice_wh: int | tuple[int, int] = 320,
        overlap_wh: int | tuple[int, int] = 64,
        min_visibility: float = 0.2,
        keep_empty_tiles: bool = True,
    ) -> None:
        self.slice_wh = _validate_wh_pair(slice_wh, "slice_wh", min_value=1)
        self.overlap_wh = _validate_wh_pair(overlap_wh, "overlap_wh", min_value=0)
        InferenceSlicer._validate_overlap(
            slice_wh=self.slice_wh, overlap_wh=self.overlap_wh
        )
        self.min_visibility = _validate_min_visibility(min_visibility)
        if not isinstance(keep_empty_tiles, bool):
            raise ValueError(
                "keep_empty_tiles must be a bool, "
                f"got {type(keep_empty_tiles).__name__}."
            )
        self.keep_empty_tiles = keep_empty_tiles

    def __call__(
        self, image: ImageType, detections: Detections
    ) -> list[tuple[ImageType, Detections]]:
        """Slice an image and its detections into `(tile_image, tile_detections)` pairs.

        Args:
            image: Input image as a `numpy.ndarray` `(H, W, ...)` or
                `PIL.Image.Image`.
            detections: Ground-truth
                :class:`~supervision.detection.core.Detections` in `image`
                coordinates.

        Returns:
            List of `(tile_image, tile_detections)` tuples ordered row-major
            (left-to-right within each row, top-to-bottom across rows). Each
            returned tile array and detection object is an independent copy.

        Raises:
            TypeError: If `image` is not a supported image type or `detections`
                is not a :class:`~supervision.detection.core.Detections`.
            ValueError: If `image` has non-positive dimensions or attached mask
                dimensions do not match `image`.
        """
        if not isinstance(detections, Detections):
            raise TypeError(
                "detections must be a Detections instance, "
                f"got {type(detections).__name__}."
            )

        resolution_wh = get_image_resolution_wh(image)
        img_w, img_h = resolution_wh
        if img_w <= 0 or img_h <= 0:
            raise ValueError(
                f"image dimensions must be positive, got {(img_w, img_h)}."
            )

        if detections.mask is not None:
            mask_hw = (
                detections.mask.image_shape
                if isinstance(detections.mask, CompactMask)
                else (int(detections.mask.shape[1]), int(detections.mask.shape[2]))
            )
            if mask_hw != (img_h, img_w):
                raise ValueError(
                    f"detections.mask spatial shape {mask_hw} does not match "
                    f"image height and width {(img_h, img_w)}."
                )

        offsets = InferenceSlicer._generate_offset(
            resolution_wh=resolution_wh,
            slice_wh=self.slice_wh,
            overlap_wh=self.overlap_wh,
        )

        if len(detections) == 0:
            if not self.keep_empty_tiles:
                return []
            empty_results: list[tuple[ImageType, Detections]] = []
            for offset in offsets:
                tx1, ty1, tx2, ty2 = (int(v) for v in offset)
                tile_image = _crop_tile_image(image, offset)
                empty_det = _empty_tile_detections(
                    detections, tile_w=tx2 - tx1, tile_h=ty2 - ty1
                )
                empty_results.append((tile_image, empty_det))
            return empty_results

        orig_xyxy_f64 = detections.xyxy.astype(np.float64)
        orig_box_areas = _box_areas(orig_xyxy_f64)

        orig_mask_areas: npt.NDArray[np.float64] | None = None
        if isinstance(detections.mask, CompactMask):
            orig_mask_areas = detections.mask.area.astype(np.float64)
        elif detections.mask is not None:
            orig_mask_areas = detections.mask.sum(axis=(1, 2), dtype=np.int64).astype(
                np.float64
            )

        has_obb = ORIENTED_BOX_COORDINATES in detections.data
        orig_obb: npt.NDArray[np.number] | None = None
        orig_obb_areas: npt.NDArray[np.float64] | None = None
        if has_obb:
            orig_obb = cast(
                npt.NDArray[np.number], detections.data[ORIENTED_BOX_COORDINATES]
            )
            orig_obb_areas = obb_polygon_area(orig_obb)

        results: list[tuple[ImageType, Detections]] = []
        for offset in offsets:
            tx1, ty1, tx2, ty2 = (int(v) for v in offset)
            tile_w = tx2 - tx1
            tile_h = ty2 - ty1

            tile_det = self._slice_detections_for_tile(
                detections=detections,
                tx1=tx1,
                ty1=ty1,
                tx2=tx2,
                ty2=ty2,
                tile_w=tile_w,
                tile_h=tile_h,
                orig_box_areas=orig_box_areas,
                orig_mask_areas=orig_mask_areas,
                orig_obb=orig_obb,
                orig_obb_areas=orig_obb_areas,
            )
            if len(tile_det) == 0 and not self.keep_empty_tiles:
                continue
            tile_image = _crop_tile_image(image, offset)
            results.append((tile_image, tile_det))

        return results

    def _slice_detections_for_tile(
        self,
        detections: Detections,
        tx1: int,
        ty1: int,
        tx2: int,
        ty2: int,
        tile_w: int,
        tile_h: int,
        orig_box_areas: npt.NDArray[np.float64],
        orig_mask_areas: npt.NDArray[np.float64] | None,
        orig_obb: npt.NDArray[np.number] | None,
        orig_obb_areas: npt.NDArray[np.float64] | None,
    ) -> Detections:
        """Transform, clip, and filter detections inside a single tile window."""
        neg_offset = np.array([-tx1, -ty1], dtype=np.int64)
        moved_xyxy = move_boxes(xyxy=detections.xyxy, offset=neg_offset)
        clipped_xyxy_f64 = cast(
            npt.NDArray[np.float64],
            clip_boxes(
                xyxy=moved_xyxy.astype(np.float64),
                resolution_wh=(tile_w, tile_h),
            ),
        )
        clipped_box_areas = _box_areas(clipped_xyxy_f64)

        tile_masks: npt.NDArray[np.bool_] | CompactMask | None = None
        if isinstance(detections.mask, CompactMask):
            tile_masks = detections.mask.with_offset(
                dx=-tx1, dy=-ty1, new_image_shape=(tile_h, tile_w)
            )
            clipped_mask_areas = tile_masks.area.astype(np.float64)
        elif detections.mask is not None:
            tile_masks = detections.mask[:, ty1:ty2, tx1:tx2]
            clipped_mask_areas = tile_masks.sum(axis=(1, 2), dtype=np.int64).astype(
                np.float64
            )
        else:
            clipped_mask_areas = None

        shifted_obb: npt.NDArray[np.number] | None = None
        if orig_obb is not None:
            shifted_obb = move_oriented_boxes(xyxyxyxy=orig_obb, offset=neg_offset)

        keep_mask = self._compute_keep_mask(
            orig_box_areas=orig_box_areas,
            clipped_box_areas=clipped_box_areas,
            orig_mask_areas=orig_mask_areas,
            clipped_mask_areas=clipped_mask_areas,
            orig_obb_areas=orig_obb_areas,
            shifted_obb=shifted_obb,
            tile_w=tile_w,
            tile_h=tile_h,
        )

        if not keep_mask.any():
            return _empty_tile_detections(detections, tile_w=tile_w, tile_h=tile_h)

        kept = detections.select(keep_mask)
        if np.issubdtype(detections.xyxy.dtype, np.floating):
            kept.xyxy = clipped_xyxy_f64[keep_mask].astype(
                detections.xyxy.dtype, copy=False
            )
        else:
            kept.xyxy = np.rint(clipped_xyxy_f64[keep_mask]).astype(
                detections.xyxy.dtype
            )

        if shifted_obb is not None:
            kept.data[ORIENTED_BOX_COORDINATES] = shifted_obb[keep_mask]

        if isinstance(tile_masks, CompactMask):
            kept.mask = tile_masks[keep_mask]
        elif tile_masks is not None:
            kept.mask = tile_masks[keep_mask].copy()

        return kept

    def _compute_keep_mask(
        self,
        orig_box_areas: npt.NDArray[np.float64],
        clipped_box_areas: npt.NDArray[np.float64],
        orig_mask_areas: npt.NDArray[np.float64] | None,
        clipped_mask_areas: npt.NDArray[np.float64] | None,
        orig_obb_areas: npt.NDArray[np.float64] | None,
        shifted_obb: npt.NDArray[np.number] | None,
        tile_w: int,
        tile_h: int,
    ) -> npt.NDArray[np.bool_]:
        """Compute boolean survival mask from `min_visibility` and overlap checks."""
        if (
            orig_mask_areas is not None
            and clipped_mask_areas is not None
            and orig_mask_areas.any()
        ):
            has_nonzero_mask = orig_mask_areas > 0.0
            safe_orig_mask = np.where(has_nonzero_mask, orig_mask_areas, 1.0)
            mask_vis = np.where(
                has_nonzero_mask, clipped_mask_areas / safe_orig_mask, 0.0
            )
            box_has_pos = orig_box_areas > 0.0
            safe_orig_box = np.where(box_has_pos, orig_box_areas, 1.0)
            box_vis = np.where(box_has_pos, clipped_box_areas / safe_orig_box, 0.0)
            visibility = np.where(has_nonzero_mask, mask_vis, box_vis)
            has_intersection = np.where(
                has_nonzero_mask,
                clipped_mask_areas > 0.0,
                clipped_box_areas > 0.0,
            )
        elif (
            orig_obb_areas is not None
            and shifted_obb is not None
            and orig_obb_areas.any()
        ):
            clipped_obb_areas = _clipped_obb_areas(
                shifted_obb=shifted_obb, tile_w=tile_w, tile_h=tile_h
            )
            has_pos_obb = orig_obb_areas > 0.0
            safe_orig_obb = np.where(has_pos_obb, orig_obb_areas, 1.0)
            visibility = np.where(has_pos_obb, clipped_obb_areas / safe_orig_obb, 0.0)
            has_intersection = clipped_obb_areas > 0.0
        else:
            has_pos_box = orig_box_areas > 0.0
            safe_orig_box = np.where(has_pos_box, orig_box_areas, 1.0)
            visibility = np.where(has_pos_box, clipped_box_areas / safe_orig_box, 0.0)
            has_intersection = clipped_box_areas > 0.0

        return has_intersection & (visibility >= self.min_visibility)
