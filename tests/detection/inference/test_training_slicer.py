"""Tests for `TrainingSlicer` tiled dataset generation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from PIL import Image

import supervision as sv
from supervision.config import (
    HEADING_DATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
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

        # Mutating returned tiles must not corrupt the source image.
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

        # Verify overlapping tile mutation isolation.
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

    def test_pil_image_and_metadata_preserved(self) -> None:
        """Support PIL images and carry detection fields and metadata per tile."""
        arr = _make_quadrant_image(80, 80)
        pil_img = Image.fromarray(arr)
        detections = Detections(
            xyxy=np.array([[5, 5, 25, 25]], dtype=float),
            confidence=np.array([0.92]),
            class_id=np.array([3]),
            tracker_id=np.array([7]),
            data={"label": np.array(["car"])},
            metadata={"camera": "cam-1"},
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
        assert tile_det.metadata == {"camera": "cam-1"}

        # Mutating metadata on one tile must not affect original detections.
        tile_det.metadata["camera"] = "mutated"
        assert detections.metadata["camera"] == "cam-1"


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
        # Box spans x=[40, 80), y=[10, 30): width 40, height 20.
        # Tile 0 is x=[0, 50) -> overlap width 10 -> 25% visibility.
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
                    [60, 10, 80, 30],  # strictly in tile 1
                    [50, 10, 70, 30],  # touches boundary x=50, 0 overlap in tile 0
                    [10, 10, 10, 30],  # degenerate zero-width box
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

    def test_integer_xyxy_dtypes_preserve_safely(self) -> None:
        """Preserve `int32` and `uint8` `xyxy` dtypes cleanly without underflow."""
        image = np.zeros((400, 400, 3), dtype=np.uint8)
        det_i32 = Detections(xyxy=np.array([[10, 10, 40, 40]], dtype=np.int32))
        slicer = TrainingSlicer(slice_wh=300, overlap_wh=0, keep_empty_tiles=False)

        tiles_i32 = slicer(image, det_i32)
        assert tiles_i32[0][1].xyxy.dtype == np.int32
        assert tiles_i32[0][1].xyxy.tolist() == [[10, 10, 40, 40]]

        # Box at x=[200..250] clipped in tile 1 ([300..400]) or uint8 box shifted left.
        det_u8 = Detections(xyxy=np.array([[10, 10, 250, 250]], dtype=np.uint8))
        slicer_small = TrainingSlicer(slice_wh=100, overlap_wh=0, min_visibility=0.1)
        tiles_u8 = slicer_small(image, det_u8)
        assert tiles_u8[0][1].xyxy.dtype == np.uint8
        assert tiles_u8[0][1].xyxy.tolist() == [[10, 10, 100, 100]]
        assert tiles_u8[1][1].xyxy.tolist() == [[0, 10, 100, 100]]


class TestTrainingSlicerMasksAndOBB:
    """Test dense masks, `CompactMask`, and oriented bounding boxes."""

    def test_dense_mask_cropped_and_filtered_by_mask_area(self) -> None:
        """Measure visibility on dense mask pixels and preserve tile mask shapes."""
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        # Concave L-shaped mask whose bbox intersects tile 0, but pixels sit only
        # in tile 1 (x >= 40), plus a second mask split across both tiles.
        masks = np.zeros((2, 40, 80), dtype=bool)
        masks[0, 5:10, 45:55] = True
        masks[1, 10:20, 30:50] = True
        xyxy = np.array([[20, 5, 60, 25], [30, 10, 50, 20]], dtype=float)
        detections = Detections(xyxy=xyxy, mask=masks, class_id=np.array([0, 1]))
        slicer = TrainingSlicer(slice_wh=40, overlap_wh=0, min_visibility=0.4)

        tiles = slicer(image, detections)

        assert len(tiles) == 2
        det0 = tiles[0][1]
        assert det0.class_id is not None
        assert det0.class_id.tolist() == [1]
        assert isinstance(det0.mask, np.ndarray)
        assert det0.mask.shape == (1, 40, 40)
        assert int(det0.mask.sum()) == 100

        det1 = tiles[1][1]
        assert det1.class_id is not None
        assert det1.class_id.tolist() == [0, 1]
        assert isinstance(det1.mask, np.ndarray)
        assert det1.mask.shape == (2, 40, 40)

    def test_dense_mask_empty_in_tile_preserves_shape(self) -> None:
        """Preserve `(0, tile_h, tile_w)` dense mask shape on empty tiles."""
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

        # Also test originally empty detections carrying dense masks.
        empty_mask_det = Detections(
            xyxy=np.empty((0, 4), dtype=float),
            mask=np.empty((0, 40, 80), dtype=bool),
        )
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

    def test_compact_mask_stays_compact_and_matches_dense_slices(self) -> None:
        """Crop `CompactMask` in compressed form and update empty tile shapes."""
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

        # Completely out-of-tile tile has empty CompactMask with tile shape.
        det_empty = slicer(image, detections.select(slice(0)))[0][1]
        assert isinstance(det_empty.mask, CompactMask)
        assert det_empty.mask.image_shape == (40, 40)
        assert len(det_empty.mask) == 0

    def test_obb_translated_and_filtered_by_exact_polygon_intersection(self) -> None:
        """Translate `xyxyxyxy` and filter via exact OBB-tile intersection area."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # 1) Diagonal diamond strictly inside tile 0 ([0, 50) x [0, 50)).
        # 2) Diagonal strip whose AABB overlaps tile 0 corner (x<50, y<50)
        #    at [30, 50), [0, 50) while the rotated polygon sits in x+y >= 95!
        #    Note: tile 0 has x+y <= 98 barely touching, let's place in x=[55..85].
        obb_inside = np.array([[20, 10], [30, 20], [20, 30], [10, 20]], dtype=float)
        # Put obb_miss_tile0 around x=35..60, y=18..43 so its AABB overlaps tile 0
        # ([0, 40) x [0, 30)) while the rotated polygon itself has zero intersection.
        obb_miss_tile0 = np.array([[35, 38], [55, 18], [60, 23], [40, 43]], dtype=float)
        # Check at tile [0, 40) x [0, 30): AABB covers x=[35,60], y=[18,43] -> overlaps
        # [35,40]x[18,30], wait at x=40 line: from (35,38) to (55,18) has x+y=73 so at
        # x=40, y=33 > 30! So zero polygon overlap with [0,40)x[0,30)!
        obbs = np.stack([obb_inside, obb_miss_tile0], axis=0)
        xyxy = sv.xyxyxyxy_to_xyxy(obbs)
        detections = Detections(
            xyxy=xyxy,
            class_id=np.array([0, 1]),
            data={
                ORIENTED_BOX_COORDINATES: obbs,
                NATIVE_OBB_DATA_FIELD: np.array([True, True]),
                HEADING_DATA_FIELD: np.array([True, False]),
            },
            metadata={NATIVE_OBB_DATA_FIELD: True},
        )
        slicer = TrainingSlicer(
            slice_wh=(40, 30), overlap_wh=(0, 0), min_visibility=0.1
        )

        tiles = slicer(image, detections)

        det0 = tiles[0][1]
        assert det0.class_id is not None
        assert det0.class_id.tolist() == [0]
        assert np.allclose(det0.data[ORIENTED_BOX_COORDINATES][0], obb_inside)
        assert det0.metadata[NATIVE_OBB_DATA_FIELD] is True
        assert list(det0.data[HEADING_DATA_FIELD]) == [True]

    def test_large_obb_crossing_tile_without_corners_inside_is_kept(self) -> None:
        """Keep a rotated OBB crossing a tile even when all 4 corners lie outside."""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # Diamond centered at (25, 25) covering the entire [10, 40] x [10, 40] tile.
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

    def test_degenerate_zero_area_obb_falls_back_cleanly(self) -> None:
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
