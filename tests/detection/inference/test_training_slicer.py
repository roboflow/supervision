"""Tests for `TrainingSlicer` tiled dataset generation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from PIL import Image

import supervision as sv
from supervision.config import (
    AREA_DATA_FIELD,
    COCO_RAW_SEGMENTATION,
    HEADING_DATA_FIELD,
    IMAGE_DIMENSIONS_METADATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    SOURCE_IMAGE_METADATA_FIELD,
)
from supervision.detection.core import Detections
from supervision.detection.inference.training_slicer import TrainingSlicer
from supervision.detection.shapes.compact_mask import CompactMask


def _make_quadrant_image(height: int = 100, width: int = 100) -> np.ndarray:
    """Create an image with distinct constant intensities in each quadrant."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    mid_y = height // 2
    mid_x = width // 2
    image[:mid_y, :mid_x] = 10
    image[:mid_y, mid_x:] = 20
    image[mid_y:, :mid_x] = 30
    image[mid_y:, mid_x:] = 40
    return image


class TestTrainingSlicerValidation:
    """Validate constructor parameters and runtime inputs on `TrainingSlicer`."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param(
                {"slice_wh": 0}, "slice_wh width must be >= 1", id="slice-zero"
            ),
            pytest.param(
                {"slice_wh": -32}, "slice_wh width must be >= 1", id="slice-neg"
            ),
            pytest.param(
                {"slice_wh": (64, 0)},
                "slice_wh height must be >= 1",
                id="slice-tuple-zero-h",
            ),
            pytest.param(
                {"slice_wh": True}, "must be an integer or a 2-tuple", id="slice-bool"
            ),
            pytest.param(
                {"slice_wh": (True, 64)},
                "slice_wh tuple elements must be integers",
                id="slice-tuple-bool",
            ),
            pytest.param(
                {"slice_wh": 64.0},
                "must be an integer or a 2-tuple",
                id="slice-float-scalar",
            ),
            pytest.param(
                {"slice_wh": (64.5, 64)},
                "slice_wh tuple elements must be integers",
                id="slice-tuple-float",
            ),
            pytest.param(
                {"slice_wh": (64,)},
                "must be an integer or a 2-tuple",
                id="slice-tuple-len-1",
            ),
            pytest.param(
                {"slice_wh": [64, 64]},
                "must be an integer or a 2-tuple",
                id="slice-list",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": -1},
                "overlap_wh width must be >= 0",
                id="overlap-neg",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": (0, -2)},
                "overlap_wh height must be >= 0",
                id="overlap-neg-h",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": False},
                "overlap_wh must be an integer or a 2-tuple",
                id="overlap-bool",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": (0, True)},
                "overlap_wh tuple elements must be integers",
                id="overlap-tuple-bool",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": (10.5, 0)},
                "overlap_wh tuple elements must be integers",
                id="overlap-tuple-float",
            ),
            pytest.param(
                {"slice_wh": 64, "overlap_wh": 64},
                "`overlap_wh` must be smaller than `slice_wh`",
                id="overlap-eq-slice",
            ),
            pytest.param(
                {"slice_wh": (64, 64), "overlap_wh": (10, 65)},
                "`overlap_wh` must be smaller than `slice_wh`",
                id="overlap-gt-slice-h",
            ),
            pytest.param(
                {"min_visibility": -0.01},
                "min_visibility must be between 0.0 and 1.0",
                id="vis-negative",
            ),
            pytest.param(
                {"min_visibility": 1.01},
                "min_visibility must be between 0.0 and 1.0",
                id="vis-gt-one",
            ),
            pytest.param(
                {"min_visibility": float("nan")},
                "min_visibility must be between 0.0 and 1.0",
                id="vis-nan",
            ),
            pytest.param(
                {"min_visibility": float("inf")},
                "min_visibility must be between 0.0 and 1.0",
                id="vis-inf",
            ),
            pytest.param(
                {"min_visibility": True},
                "min_visibility must be a number",
                id="vis-bool",
            ),
            pytest.param(
                {"min_visibility": "0.5"},
                "min_visibility must be a number",
                id="vis-str",
            ),
            pytest.param(
                {"keep_empty_tiles": 1},
                "keep_empty_tiles must be a bool",
                id="keep-empty-int",
            ),
        ],
    )
    def test_invalid_init_params_raise_value_error(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        """Reject invalid constructor arguments cleanly."""
        with pytest.raises(ValueError, match=match):
            TrainingSlicer(**kwargs)

    def test_numpy_integer_sizes_accepted(self) -> None:
        """Accept NumPy integer scalars inside `slice_wh` and `overlap_wh`."""
        slice_size: Any = np.int64(64)
        overlap_size: Any = (np.int32(16), np.int32(8))
        slicer = TrainingSlicer(slice_wh=slice_size, overlap_wh=overlap_size)

        assert slicer.slice_wh == (64, 64)
        assert slicer.overlap_wh == (16, 8)

    def test_invalid_detections_type_raises_type_error(self) -> None:
        """Raise TypeError when `detections` is not a `Detections` object."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        with pytest.raises(TypeError, match="detections must be a Detections instance"):
            slicer(image, [])  # type: ignore[arg-type]

    def test_zero_sized_image_raises_value_error(self) -> None:
        """Raise ValueError when an image dimension is zero."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((0, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="image dimensions must be positive"):
            slicer(image, Detections.empty())

    def test_dense_mask_shape_mismatch_raises_value_error(self) -> None:
        """Raise ValueError when dense mask spatial size differs from the image."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=float),
            mask=np.ones((1, 32, 32), dtype=bool),
        )

        with pytest.raises(ValueError, match="does not match image height and width"):
            slicer(image, detections)

    def test_compact_mask_shape_mismatch_raises_value_error(self) -> None:
        """Raise ValueError when `CompactMask.image_shape` differs from the image."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        xyxy = np.array([[10, 10, 20, 20]], dtype=np.float32)
        dense = np.zeros((1, 32, 32), dtype=bool)
        dense[0, 10:20, 10:20] = True
        cm = CompactMask.from_dense(dense, xyxy, image_shape=(32, 32))
        detections = Detections(xyxy=xyxy, mask=cm)

        with pytest.raises(ValueError, match="does not match image height and width"):
            slicer(image, detections)

    def test_invalid_obb_shape_raises_value_error(self) -> None:
        """Raise ValueError when `xyxyxyxy` shape is not `(N, 4, 2)` or `(N, 8)`."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=float),
            data={ORIENTED_BOX_COORDINATES: np.zeros((1, 3, 2), dtype=float)},
        )

        with pytest.raises(ValueError, match="Expected 'xyxyxyxy' to have shape"):
            slicer(image, detections)

    def test_nonempty_coco_raw_segmentation_without_masks_raises_value_error(
        self,
    ) -> None:
        """Reject non-empty `coco_raw_segmentation` when `mask` is `None`."""
        slicer = TrainingSlicer(slice_wh=64, overlap_wh=0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        raw_seg = np.empty(1, dtype=object)
        raw_seg[0] = [[10.0, 10.0, 20.0, 10.0, 20.0, 20.0, 10.0, 20.0]]
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=float),
            data={COCO_RAW_SEGMENTATION: raw_seg},
        )

        with pytest.raises(ValueError, match="coco_raw_segmentation"):
            slicer(image, detections)


class TestTrainingSlicerTiling:
    """Verify tile ordering, edge policies, copy isolation, and image types."""

    def test_top_level_export_matches_class(self) -> None:
        """Expose `TrainingSlicer` at the top level of `supervision`."""
        assert sv.TrainingSlicer is TrainingSlicer

    def test_row_major_tile_order_and_copy_isolation(self) -> None:
        """Emit tiles in row-major order and isolate returned arrays from source."""
        image = _make_quadrant_image(100, 100)
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0)

        tiles = slicer(image, Detections.empty())

        assert len(tiles) == 4
        expected_means = [10, 20, 30, 40]
        for (tile_img, tile_det), expected_val in zip(tiles, expected_means):
            assert isinstance(tile_img, np.ndarray)
            assert tile_img.shape == (50, 50, 3)
            assert np.all(tile_img == expected_val)
            assert len(tile_det) == 0

        tiles[0][0][:] = 255
        assert int(image[0, 0, 0]) == 10

    def test_overlapping_edge_tiles_snap_inward_to_full_slice_wh(self) -> None:
        """Snap trailing tiles inward to full `slice_wh` when overlap > 0."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        slicer = TrainingSlicer(slice_wh=60, overlap_wh=20)

        tiles = slicer(image, Detections.empty())

        assert len(tiles) == 4
        for tile_img, _ in tiles:
            assert isinstance(tile_img, np.ndarray)
            assert tile_img.shape == (60, 60, 3)

        tiles[0][0][0, 50] = 99
        assert int(tiles[1][0][0, 10, 0]) == 0

    def test_non_overlapping_remainder_produces_partial_edge_tiles(self) -> None:
        """Crop partial trailing tiles when overlap is 0 and not divisible."""
        image = np.zeros((70, 90, 3), dtype=np.uint8)
        slicer = TrainingSlicer(slice_wh=(50, 50), overlap_wh=(0, 0))

        tiles = slicer(image, Detections.empty())

        shapes = [t[0].shape[:2] for t in tiles if isinstance(t[0], np.ndarray)]
        assert shapes == [(50, 50), (50, 40), (20, 50), (20, 40)]

    def test_image_smaller_than_slice_returns_single_image_tile(self) -> None:
        """Return one un-padded tile matching the image when smaller than `slice_wh`."""
        image = _make_quadrant_image(40, 60)
        detections = Detections(xyxy=np.array([[5, 5, 25, 25]], dtype=float))
        slicer = TrainingSlicer(slice_wh=100, overlap_wh=20)

        tiles = slicer(image, detections)

        assert len(tiles) == 1
        tile_img, tile_det = tiles[0]
        assert isinstance(tile_img, np.ndarray)
        assert tile_img.shape == (40, 60, 3)
        assert np.array_equal(tile_det.xyxy, detections.xyxy)

    def test_pil_image_and_nested_metadata_isolated(self) -> None:
        """Support PIL images and isolate nested mutable metadata and data fields."""
        arr = _make_quadrant_image(80, 80)
        pil_img = Image.fromarray(arr)
        nested_meta = {"nested": {"id": 1}}
        obj_data = np.empty(1, dtype=object)
        obj_data[0] = {"tag": "initial"}
        detections = Detections(
            xyxy=np.array([[5, 5, 25, 25]], dtype=float),
            confidence=np.array([0.92]),
            class_id=np.array([3]),
            tracker_id=np.array([7]),
            data={"label": ["car"], "extra": obj_data},
            metadata={
                "camera": nested_meta,
                IMAGE_DIMENSIONS_METADATA_FIELD: [80, 80],
                SOURCE_IMAGE_METADATA_FIELD: arr,
            },
        )
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, keep_empty_tiles=False)

        tiles = slicer(pil_img, detections)

        assert len(tiles) == 1
        tile_img, tile_det = tiles[0]
        assert isinstance(tile_img, Image.Image)
        assert tile_img.size == (40, 40)
        assert tile_det.confidence is not None
        assert tile_det.confidence.tolist() == pytest.approx([0.92])
        assert tile_det.class_id is not None
        assert tile_det.class_id.tolist() == [3]
        assert tile_det.tracker_id is not None
        assert tile_det.tracker_id.tolist() == [7]
        assert list(tile_det.data["label"]) == ["car"]
        assert tile_det.metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [40, 40]
        assert tile_det.metadata[SOURCE_IMAGE_METADATA_FIELD] is arr

        tile_det.metadata["camera"]["nested"]["id"] = 999
        tile_det.data["extra"][0]["tag"] = "mutated"
        assert nested_meta["nested"]["id"] == 1
        assert obj_data[0]["tag"] == "initial"


class TestTrainingSlicerBoxes:
    """Test bounding-box translation, clipping, visibility, and empty tiles."""

    @pytest.mark.parametrize(
        ("min_visibility", "expected_boxes"),
        [
            pytest.param(0.0, [[40.0, 10.0, 50.0, 30.0]], id="vis-0.0-keeps-clip"),
            pytest.param(0.25, [[40.0, 10.0, 50.0, 30.0]], id="vis-0.25-exact-keep"),
            pytest.param(0.26, [], id="vis-0.26-drops-quarter"),
            pytest.param(1.0, [], id="vis-1.0-drops-partial"),
        ],
    )
    def test_min_visibility_threshold_filters_partial_box(
        self, min_visibility: float, expected_boxes: list[list[float]]
    ) -> None:
        """Filter a 25%/75% split box cleanly according to `min_visibility`."""
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        detections = Detections(xyxy=np.array([[40, 10, 80, 30]], dtype=float))
        slicer = TrainingSlicer(
            slice_wh=50, overlap_wh=0, min_visibility=min_visibility
        )

        tiles = slicer(image, detections)

        assert len(tiles) == 2
        assert tiles[0][1].xyxy.tolist() == expected_boxes

    def test_zero_intersection_dropped_even_when_min_visibility_zero(self) -> None:
        """Drop non-overlapping and zero-area boxes even if `min_visibility=0.0`."""
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array(
                [
                    [60, 10, 80, 30],
                    [50, 10, 70, 30],
                    [10, 10, 10, 30],
                ],
                dtype=float,
            )
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, min_visibility=0.0)

        tiles = slicer(image, detections)

        assert len(tiles[0][1]) == 0
        assert tiles[1][1].xyxy.tolist() == [
            [10.0, 10.0, 30.0, 30.0],
            [0.0, 10.0, 20.0, 30.0],
        ]

    def test_keep_empty_tiles_false_omits_empty_tiles(self) -> None:
        """Skip tiles with zero surviving detections when `keep_empty_tiles=False`."""
        image = _make_quadrant_image(100, 100)
        detections = Detections(xyxy=np.array([[60, 60, 90, 90]], dtype=float))
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, keep_empty_tiles=False)

        tiles = slicer(image, detections)

        assert len(tiles) == 1
        assert isinstance(tiles[0][0], np.ndarray)
        assert int(tiles[0][0][0, 0, 0]) == 40
        assert tiles[0][1].xyxy.tolist() == [[10.0, 10.0, 40.0, 40.0]]

    def test_empty_detections_with_keep_empty_false_returns_empty_list(self) -> None:
        """Return an empty list for empty detections when `keep_empty_tiles=False`."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, keep_empty_tiles=False)

        assert slicer(image, Detections.empty()) == []

    def test_int32_xyxy_dtype_preserved(self) -> None:
        """Preserve `int32` `xyxy` dtype cleanly when slicing boxes."""
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        det_i32 = Detections(xyxy=np.array([[10, 10, 40, 40]], dtype=np.int32))
        slicer = TrainingSlicer(slice_wh=300, overlap_wh=0, keep_empty_tiles=False)

        tiles_i32 = slicer(image, det_i32)

        assert tiles_i32[0][1].xyxy.dtype == np.int32
        assert tiles_i32[0][1].xyxy.tolist() == [[10, 10, 40, 40]]

    def test_uint8_xyxy_dtype_clipped_without_underflow(self) -> None:
        """Translate and clip `uint8` `xyxy` coordinates without underflow."""
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        det_u8 = Detections(xyxy=np.array([[10, 10, 250, 250]], dtype=np.uint8))
        slicer_small = TrainingSlicer(slice_wh=100, overlap_wh=0, min_visibility=0.1)

        tiles_u8 = slicer_small(image, det_u8)

        assert tiles_u8[0][1].xyxy.dtype == np.uint8
        assert tiles_u8[0][1].xyxy.tolist() == [[10, 10, 100, 100]]
        assert tiles_u8[1][1].xyxy.tolist() == [[0, 10, 100, 100]]

    def test_coco_area_updated_and_empty_raw_seg_allowed_without_masks(self) -> None:
        """Update `area` to clipped box area and allow empty `coco_raw_segmentation`."""
        image = np.zeros((50, 100, 3), dtype=np.uint8)
        raw_seg = np.empty(1, dtype=object)
        raw_seg[0] = []
        detections = Detections(
            xyxy=np.array([[30, 10, 70, 30]], dtype=float),
            data={
                AREA_DATA_FIELD: np.array([800.0], dtype=np.float64),
                COCO_RAW_SEGMENTATION: raw_seg,
            },
            metadata={IMAGE_DIMENSIONS_METADATA_FIELD: [50, 100]},
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, min_visibility=0.25)

        tiles = slicer(image, detections)

        assert list(tiles[0][1].data[AREA_DATA_FIELD]) == pytest.approx([400.0])
        assert tiles[0][1].metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [50, 50]
        assert list(tiles[0][1].data[COCO_RAW_SEGMENTATION]) == [[]]

    def test_empty_detections_updates_image_dimensions_metadata(self) -> None:
        """Update `image_dimensions` metadata on tiles from empty detections."""
        image = np.zeros((50, 90, 3), dtype=np.uint8)
        empty = Detections(
            xyxy=np.empty((0, 4), dtype=float),
            metadata={IMAGE_DIMENSIONS_METADATA_FIELD: [50, 90]},
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0)

        tiles = slicer(image, empty)

        assert tiles[0][1].metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [50, 50]
        assert tiles[1][1].metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [50, 40]


class TestTrainingSlicerMasksAndOBB:
    """Test dense masks, `CompactMask`, and oriented bounding boxes."""

    def test_dense_mask_cropped_filtered_and_coco_fields_updated(self) -> None:
        """Measure visibility on dense mask pixels and update COCO `area`."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        masks = np.zeros((2, 40, 80), dtype=bool)
        masks[0, 5:10, 45:55] = True
        masks[1, 10:20, 30:50] = True
        raw_seg = np.empty(2, dtype=object)
        raw_seg[0] = [[45.0, 5.0]]
        raw_seg[1] = [[30.0, 10.0]]
        xyxy = np.array([[20, 5, 60, 25], [30, 10, 50, 20]], dtype=float)
        detections = Detections(
            xyxy=xyxy,
            mask=masks,
            class_id=np.array([0, 1]),
            data={
                AREA_DATA_FIELD: np.array([50, 200], dtype=np.int64),
                COCO_RAW_SEGMENTATION: raw_seg,
            },
        )
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, min_visibility=0.4)

        tiles = slicer(image, detections)

        det0 = tiles[0][1]
        assert det0.class_id is not None
        assert det0.class_id.tolist() == [1]
        assert isinstance(det0.mask, np.ndarray)
        assert det0.mask.shape == (1, 40, 40)
        assert int(det0.mask.sum()) == 100
        assert list(det0.data[AREA_DATA_FIELD]) == [100.0]
        assert COCO_RAW_SEGMENTATION not in det0.data

        det1 = tiles[1][1]
        assert det1.class_id is not None
        assert det1.class_id.tolist() == [0, 1]
        assert list(det1.data[AREA_DATA_FIELD]) == [50.0, 100.0]

    def test_dense_mask_empty_after_filtering_preserves_shape(self) -> None:
        """Preserve `(0, tile_h, tile_w)` dense mask shape on tiles without hits."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        masks = np.zeros((1, 40, 80), dtype=bool)
        masks[0, 10:20, 10:20] = True
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=float), mask=masks
        )
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0)

        tiles = slicer(image, detections)

        det1 = tiles[1][1]
        assert len(det1) == 0
        assert isinstance(det1.mask, np.ndarray)
        assert det1.mask.shape == (0, 40, 40)

    def test_empty_detections_with_dense_mask_preserves_tile_shape(self) -> None:
        """Preserve `(0, tile_h, tile_w)` dense mask shape for empty inputs."""
        image = np.zeros((40, 90, 3), dtype=np.uint8)
        empty_mask_det = Detections(
            xyxy=np.empty((0, 4), dtype=float),
            mask=np.empty((0, 40, 90), dtype=bool),
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0)

        empty_tiles = slicer(image, empty_mask_det)

        assert isinstance(empty_tiles[1][1].mask, np.ndarray)
        assert empty_tiles[1][1].mask.shape == (0, 40, 40)

    def test_all_false_dense_mask_falls_back_to_box_visibility(self) -> None:
        """Fall back to box visibility when all attached masks are empty."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[10, 10, 30, 30]], dtype=float),
            mask=np.zeros((1, 40, 80), dtype=bool),
        )
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, min_visibility=0.5)

        tiles = slicer(image, detections)

        assert len(tiles[0][1]) == 1
        assert len(tiles[1][1]) == 0

    def test_mixed_mask_and_empty_mask_obb_uses_per_detection_geometry(self) -> None:
        """Select mask or OBB visibility per detection within the same batch."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        masks = np.zeros((2, 40, 80), dtype=bool)
        # Detection 0: real mask inside tile 0 + AREA_DATA_FIELD (used for mix path).
        masks[0, 10:20, 10:20] = True
        # Detection 1: empty mask + OBB in tile 1 whose AABB touches tile 0 corner
        # [35,40)x[18,30) while the rotated polygon sits outside [0,40)x[0,30).
        obb_inside = np.array([[10, 10], [20, 10], [20, 20], [10, 20]], dtype=float)
        obb_miss_tile0 = np.array([[35, 38], [55, 18], [60, 23], [40, 43]], dtype=float)
        obbs = np.stack([obb_inside, obb_miss_tile0], axis=0)
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(obbs),
            mask=masks,
            class_id=np.array([0, 1]),
            data={
                ORIENTED_BOX_COORDINATES: obbs,
                AREA_DATA_FIELD: np.array([100.0, 200.0]),
            },
        )
        slicer = TrainingSlicer(
            slice_wh=(40, 30), overlap_wh=(0, 0), min_visibility=0.05
        )

        tiles = slicer(image, detections)

        det0 = tiles[0][1]
        assert det0.class_id is not None
        assert det0.class_id.tolist() == [0]
        assert list(det0.data[AREA_DATA_FIELD]) == pytest.approx([100.0])

    def test_compact_mask_cropped_matches_dense_slices(self) -> None:
        """Crop `CompactMask` in compressed form without densifying."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        dense = np.zeros((2, 40, 80), dtype=bool)
        dense[0, 10:20, 10:20] = True
        dense[1, 10:20, 30:50] = True
        xyxy = np.array([[10, 10, 20, 20], [30, 10, 50, 20]], dtype=np.float32)
        cm = CompactMask.from_dense(dense, xyxy, image_shape=(40, 80))
        detections = Detections(xyxy=xyxy, mask=cm)
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, min_visibility=0.4)

        tiles = slicer(image, detections)

        det0 = tiles[0][1]
        assert isinstance(det0.mask, CompactMask)
        assert det0.mask.image_shape == (40, 40)
        assert np.array_equal(det0.mask.to_dense(), dense[:, :, :40])

        det1 = tiles[1][1]
        assert isinstance(det1.mask, CompactMask)
        assert det1.mask.image_shape == (40, 40)
        assert np.array_equal(det1.mask.to_dense(), dense[1:2, :, 40:80])

    def test_empty_compact_mask_preserves_tile_shape(self) -> None:
        """Update `CompactMask.image_shape` on tiles with no detections."""
        image = np.zeros((40, 90, 3), dtype=np.uint8)
        empty_cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (40, 90),
        )
        detections = Detections(xyxy=np.empty((0, 4), dtype=np.float32), mask=empty_cm)
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0)

        tiles = slicer(image, detections)

        assert isinstance(tiles[1][1].mask, CompactMask)
        assert tiles[1][1].mask.image_shape == (40, 40)
        assert len(tiles[1][1].mask) == 0

    def test_obb_translated_and_filtered_by_exact_polygon_intersection(self) -> None:
        """Translate `xyxyxyxy` and drop OBBs whose polygon misses the tile."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        obb_inside = np.array([[20, 10], [30, 20], [20, 30], [10, 20]], dtype=float)
        # Envelope intersects tile 0 ([0, 40) x [0, 30)) with area 60/625 = 0.096,
        # above min_visibility=0.05, while the rotated polygon has 0 intersection.
        obb_miss_tile0 = np.array([[35, 38], [55, 18], [60, 23], [40, 43]], dtype=float)
        obbs = np.stack([obb_inside, obb_miss_tile0], axis=0)
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(obbs),
            class_id=np.array([0, 1]),
            data={
                ORIENTED_BOX_COORDINATES: obbs,
                NATIVE_OBB_DATA_FIELD: np.array([True, True]),
                HEADING_DATA_FIELD: np.array([True, False]),
            },
            metadata={NATIVE_OBB_DATA_FIELD: True},
        )
        slicer = TrainingSlicer(
            slice_wh=(40, 30), overlap_wh=(0, 0), min_visibility=0.05
        )

        tiles = slicer(image, detections)

        det0 = tiles[0][1]
        assert det0.class_id is not None
        assert det0.class_id.tolist() == [0]
        assert np.allclose(det0.data[ORIENTED_BOX_COORDINATES][0], obb_inside)
        assert det0.metadata[NATIVE_OBB_DATA_FIELD] is True
        assert list(det0.data[HEADING_DATA_FIELD]) == [True]

    def test_flat_n8_obb_layout_supported_and_preserved(self) -> None:
        """Accept flat `(N, 8)` OBB coordinates and preserve `(N, 8)` output shape."""
        image = np.zeros((60, 100, 3), dtype=np.uint8)
        corners = np.array([[[10, 10], [30, 10], [30, 30], [10, 30]]], dtype=np.float64)
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(corners),
            data={ORIENTED_BOX_COORDINATES: corners.reshape(1, 8)},
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, keep_empty_tiles=False)

        tiles = slicer(image, detections)

        assert len(tiles) == 1
        out_obb = tiles[0][1].data[ORIENTED_BOX_COORDINATES]
        assert isinstance(out_obb, np.ndarray)
        assert out_obb.shape == (1, 8)
        assert np.allclose(out_obb, corners.reshape(1, 8))

    def test_tiny_float64_obb_at_large_offset_not_cancelled_to_zero(self) -> None:
        """Keep tiny OBBs at `(256, 256)` without shoelace cancellation."""
        image = np.zeros((300, 300, 3), dtype=np.uint8)
        side = 2.0**-20
        x0, y0 = 256.0, 256.0
        tiny_obb = np.array(
            [[[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]]],
            dtype=np.float64,
        )
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(tiny_obb),
            data={ORIENTED_BOX_COORDINATES: tiny_obb},
        )
        slicer = TrainingSlicer(
            slice_wh=300, overlap_wh=0, min_visibility=0.0, keep_empty_tiles=False
        )

        tiles = slicer(image, detections)

        assert len(tiles) == 1
        assert len(tiles[0][1]) == 1

    def test_large_obb_crossing_tile_without_corners_inside_is_kept(self) -> None:
        """Keep a rotated OBB crossing a tile even when all 4 corners lie outside."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        big_diamond = np.array([[25, -5], [55, 25], [25, 55], [-5, 25]], dtype=float)
        obbs = big_diamond[None, ...]
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(obbs),
            data={ORIENTED_BOX_COORDINATES: obbs},
        )
        slicer = TrainingSlicer(slice_wh=50, overlap_wh=0, min_visibility=0.5)

        tiles = slicer(image, detections)

        assert len(tiles[0][1]) == 1
        assert np.allclose(tiles[0][1].data[ORIENTED_BOX_COORDINATES][0], big_diamond)

    def test_degenerate_zero_area_obb_is_dropped(self) -> None:
        """Drop a degenerate collinear OBB cleanly without division-by-zero."""
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        flat_obb = np.array([[[10, 10], [20, 10], [20, 10], [10, 10]]], dtype=float)
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 10]], dtype=float),
            data={ORIENTED_BOX_COORDINATES: flat_obb},
        )
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, min_visibility=0.0)

        tiles = slicer(image, detections)

        assert len(tiles[0][1]) == 0
