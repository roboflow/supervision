from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest

from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.masks import (
    _compact_masks_to_roi,
    _mask_to_roi,
    _masks_to_roi,
    calculate_masks_centroids,
    contains_holes,
    contains_multiple_segments,
    filter_segments_by_distance,
    mask_to_roi,
    move_masks,
    resize_masks,
)


class TestMaskROIHelpers:
    """Tests for _mask_to_roi, _compact_masks_to_roi, _masks_to_roi helpers."""

    def test_mask_to_roi_public_helper_exposes_exclusive_bounds(self) -> None:
        """Public mask_to_roi should return slice-friendly exclusive bounds."""
        mask = np.zeros((10, 15), dtype=bool)
        mask[3, 5] = True
        assert mask_to_roi(mask) == (5, 3, 6, 4)

    def test_mask_to_roi_all_false_returns_none(self) -> None:
        """All-false mask should return None."""
        mask = np.zeros((10, 15), dtype=bool)
        assert _mask_to_roi(mask) is None

    @pytest.mark.parametrize(
        ("shape", "rows", "columns", "expected"),
        [
            pytest.param(
                (10, 15), slice(3, 4), slice(5, 6), (5, 3, 6, 4), id="single-pixel"
            ),
            pytest.param(
                (10, 15), slice(0, 1), slice(0, 1), (0, 0, 1, 1), id="top-left-pixel"
            ),
            pytest.param(
                (8, 12), slice(None), slice(None), (0, 0, 12, 8), id="full-image"
            ),
            pytest.param(
                (80, 90),
                slice(10, 20),
                slice(15, 25),
                (15, 10, 25, 20),
                id="inner-region",
            ),
        ],
    )
    def test_mask_to_roi_returns_exclusive_bounds(
        self,
        shape: tuple[int, int],
        rows: slice,
        columns: slice,
        expected: tuple[int, int, int, int],
    ) -> None:
        """Foreground region yields (x1, y1, x2, y2) with exclusive upper bounds."""
        mask = np.zeros(shape, dtype=bool)
        mask[rows, columns] = True
        assert _mask_to_roi(mask) == expected

    def test_compact_masks_to_roi_empty_returns_none(self) -> None:
        """Zero-length CompactMask should return None."""
        masks = np.zeros((0, 10, 10), dtype=bool)
        xyxy = np.empty((0, 4), dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
        assert _compact_masks_to_roi(cm, (10, 10)) is None

    def test_compact_masks_to_roi_single_detection_coordinates(self) -> None:
        """Single compact mask with known crop should give correct exclusive bounds."""
        masks = np.zeros((1, 20, 20), dtype=bool)
        masks[0, 5:10, 3:8] = True
        xyxy = np.array([[3.0, 5.0, 7.0, 9.0]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(20, 20))
        result = _compact_masks_to_roi(cm, (20, 20))
        assert result is not None
        x1, y1, x2, y2 = result
        assert x1 <= 3
        assert y1 <= 5
        assert x2 >= 8
        assert y2 >= 10

    def test_all_false_compact_masks_have_no_roi(self) -> None:
        """A nonempty compact collection without foreground has no ROI."""
        masks = np.zeros((1, 60, 80), dtype=bool)
        xyxy = np.array([[0, 0, 79, 59]], dtype=np.float32)
        compact = CompactMask.from_dense(masks, xyxy, image_shape=(60, 80))

        result = _compact_masks_to_roi(compact, (60, 80))

        assert result is None

    @pytest.mark.parametrize("empty_index", [0, 1])
    @patch.object(CompactMask, "to_dense", MagicMock(side_effect=AssertionError))
    @patch.object(CompactMask, "crop", MagicMock(side_effect=AssertionError))
    def test_empty_compact_crops_do_not_expand_roi(self, empty_index: int) -> None:
        """An empty full-frame crop leaves the foreground crop's bounds unchanged."""
        masks = np.zeros((2, 60, 80), dtype=bool)
        masks[1 - empty_index, 40:45, 60:65] = True
        xyxy = np.array([[0, 0, 79, 59], [0, 0, 79, 59]], dtype=np.float32)
        xyxy[1 - empty_index] = [60, 40, 64, 44]
        compact = CompactMask.from_dense(masks, xyxy, image_shape=(60, 80))

        result = _compact_masks_to_roi(compact, (60, 80))

        assert result == (60, 40, 65, 45)

    def test_compact_masks_to_roi_two_detections_union(self) -> None:
        """Two disjoint compact masks union should span both regions."""
        masks = np.zeros((2, 30, 40), dtype=bool)
        masks[0, 2:8, 1:6] = True
        masks[1, 15:25, 20:35] = True
        xyxy = np.array(
            [[1.0, 2.0, 5.0, 7.0], [20.0, 15.0, 34.0, 24.0]], dtype=np.float32
        )
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(30, 40))
        result = _compact_masks_to_roi(cm, (30, 40))
        assert result is not None
        x1, y1, x2, y2 = result
        assert x1 <= 1
        assert y1 <= 2
        assert x2 >= 35
        assert y2 >= 25

    def test_masks_to_roi_empty_array_returns_none(self) -> None:
        """Zero-element dense mask array (N=0) should return None."""
        masks = np.zeros((0, 10, 10), dtype=bool)
        assert _masks_to_roi(masks, (10, 10)) is None

    def test_masks_to_roi_2d_array(self) -> None:
        """2D boolean array (single mask) should work as union mask."""
        mask = np.zeros((10, 15), dtype=bool)
        mask[3:6, 7:11] = True
        assert _masks_to_roi(mask, (10, 15)) == (7, 3, 11, 6)

    def test_masks_to_roi_dense_with_xyxy_uses_box_union(self) -> None:
        """Dense path with xyxy should return union of boxes (O(N) path)."""
        masks = np.zeros((2, 30, 40), dtype=bool)
        masks[0, 5:10, 5:10] = True
        masks[1, 20:25, 25:30] = True
        xyxy = np.array([[5.0, 5.0, 9.0, 9.0], [25.0, 20.0, 29.0, 24.0]])
        result = _masks_to_roi(masks, (30, 40), xyxy)
        assert result is not None
        x1, y1, x2, y2 = result
        assert x1 <= 5
        assert y1 <= 5
        assert x2 >= 30
        assert y2 >= 25

    def test_masks_to_roi_dense_with_xyxy_loose_box_returns_box_union(self) -> None:
        """Loose xyxy (larger than pixel region) returns box union, not tight bounds."""
        masks = np.zeros((1, 30, 40), dtype=bool)
        masks[0, 10:12, 10:12] = True  # tiny 2x2 pixel region
        # box is much larger than the pixel region
        xyxy = np.array([[2.0, 2.0, 20.0, 20.0]])
        result = _masks_to_roi(masks, (30, 40), xyxy)
        assert result is not None
        x1, y1, x2, y2 = result
        # fast-path returns box union (conservative bound), not tight pixel bound
        assert x1 <= 2
        assert y1 <= 2
        assert x2 >= 21  # floor(20.0) + 1
        assert y2 >= 21

    def test_masks_to_roi_dense_with_xyxy_falls_back_for_pixels_outside_box(
        self,
    ) -> None:
        """Dense xyxy path scans pixels when true pixels fall outside the box union."""
        masks = np.zeros((1, 30, 40), dtype=bool)
        masks[0, 10:12, 10:12] = True
        masks[0, 25:27, 30:32] = True
        xyxy = np.array([[10.0, 10.0, 11.0, 11.0]])

        result = _masks_to_roi(masks, (30, 40), xyxy)

        assert result == (10, 10, 32, 27)

    def test_masks_to_roi_dense_with_xyxy_all_false_returns_none(self) -> None:
        """All-false masks with xyxy provided should still return None."""
        masks = np.zeros((2, 30, 40), dtype=bool)
        xyxy = np.array([[5.0, 5.0, 20.0, 20.0], [10.0, 10.0, 25.0, 25.0]])
        result = _masks_to_roi(masks, (30, 40), xyxy)
        assert result is None

    @pytest.mark.parametrize("empty_index", [0, 1])
    def test_masks_to_roi_dense_with_xyxy_ignores_empty_mask_boxes(
        self, empty_index: int
    ) -> None:
        """An all-False mask's full-frame box does not widen the dense box union."""
        masks = np.zeros((2, 60, 80), dtype=bool)
        masks[1 - empty_index, 40:45, 60:65] = True
        xyxy = np.array([[0, 0, 79, 59], [0, 0, 79, 59]], dtype=np.float32)
        xyxy[1 - empty_index] = [60, 40, 64, 44]

        result = _masks_to_roi(masks, (60, 80), xyxy)

        assert result == (60, 40, 65, 45)


class TestResizeMasks:
    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((1, 0, 4), id="empty-height"),
            pytest.param((1, 4, 0), id="empty-width"),
            pytest.param((1, 0, 0), id="empty-both-axes"),
            pytest.param((1, 0, 641), id="empty-height-over-limit"),
        ],
    )
    def test_rejects_empty_spatial_axes(self, shape: tuple[int, int, int]) -> None:
        """Reject masks without pixels on either spatial axis."""
        masks = np.zeros(shape, dtype=bool)

        with pytest.raises(ValueError, match="spatial dimensions must be positive"):
            resize_masks(masks)

    def test_does_not_upscale_small_masks(self) -> None:
        """Small masks keep their original dimensions and storage."""
        masks = np.zeros((2, 4, 5), dtype=bool)
        masks[:, 1:3, 2:4] = True

        result = resize_masks(masks, max_dimension=640)

        assert result is masks
        assert result.shape == (2, 4, 5)

    @pytest.mark.parametrize(
        ("height", "width", "expected_height", "expected_width"),
        [
            pytest.param(1, 1024, 1, 640, id="single-row"),
            pytest.param(1024, 1, 640, 1, id="single-column"),
            pytest.param(4, 4096, 1, 640, id="wide-strip"),
            pytest.param(4096, 4, 640, 1, id="tall-strip"),
        ],
    )
    def test_keeps_both_spatial_axes(
        self, height: int, width: int, expected_height: int, expected_width: int
    ) -> None:
        """Downscaling a narrow mask keeps at least one pixel on each axis."""
        masks = np.ones((2, height, width), dtype=bool)
        masks[1] = False

        result = resize_masks(masks, max_dimension=640)

        assert result.shape == (2, expected_height, expected_width)
        assert result.dtype == np.bool_
        assert result[0].all()
        assert not result[1].any()

    @pytest.mark.parametrize(
        ("batch_size", "shape", "max_dimension", "expected_shape"),
        [
            pytest.param(2, (480, 704), 480, (327, 480), id="longest-axis"),
            pytest.param(2, (704, 480), 480, (480, 327), id="longest-axis-tall"),
            pytest.param(2, (360, 640), 224, (126, 224), id="shorter-axis"),
            pytest.param(0, (480, 704), 480, (327, 480), id="empty-batch"),
        ],
    )
    def test_keeps_exact_whole_dimensions(
        self,
        batch_size: int,
        shape: tuple[int, int],
        max_dimension: int,
        expected_shape: tuple[int, int],
    ) -> None:
        """Each axis gets `axis * max_dimension // longest_axis` pixels."""
        masks = np.zeros((batch_size, *shape), dtype=bool)
        masks[:, 0, 0] = masks[:, -1, -1] = True
        expected = np.zeros((batch_size, *expected_shape), dtype=bool)
        expected[:, 0, 0] = expected[:, -1, -1] = True

        result = resize_masks(masks, max_dimension=max_dimension)

        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("masks", "offset", "resolution_wh", "expected_result", "exception"),
    [
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([0, 0]),
            (4, 4),
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-1, -1]),
            (4, 4),
            np.array(
                [
                    [
                        [True, True, False, False],
                        [True, True, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-2, -2]),
            (4, 4),
            np.array(
                [
                    [
                        [True, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-3, -3]),
            (4, 4),
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-2, -1]),
            (4, 4),
            np.array(
                [
                    [
                        [True, False, False, False],
                        [True, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-1, -2]),
            (4, 4),
            np.array(
                [
                    [
                        [True, True, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([-2, 2]),
            (4, 4),
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                        [True, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([3, 3]),
            (4, 4),
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        (
            np.array(
                [
                    [
                        [False, False, False, False],
                        [False, True, True, False],
                        [False, True, True, False],
                        [False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
            np.array([3, 3]),
            (6, 6),
            np.array(
                [
                    [
                        [False, False, False, False, False, False],
                        [False, False, False, False, False, False],
                        [False, False, False, False, False, False],
                        [False, False, False, False, False, False],
                        [False, False, False, False, True, True],
                        [False, False, False, False, True, True],
                    ]
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
    ],
)
def test_move_masks(
    masks: np.ndarray,
    offset: np.ndarray,
    resolution_wh: tuple[int, int],
    expected_result: np.ndarray,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = move_masks(masks=masks, offset=offset, resolution_wh=resolution_wh)
        np.testing.assert_array_equal(result, expected_result)


class TestMoveMasksIntegerOffsets:
    @pytest.mark.parametrize("dtype_name", ["int8", "uint8"])
    @pytest.mark.parametrize(
        "offset_values",
        [pytest.param((0, 0), id="zero"), pytest.param((1, 2), id="positive")],
    )
    def test_moves_masks_into_larger_frames(
        self, dtype_name: str, offset_values: tuple[int, int]
    ) -> None:
        """Narrow offsets do not restrict the dimensions of the destination frame."""
        masks = np.zeros((2, 300, 400), dtype=bool)
        masks[0, 2, 3] = True
        masks[1, 295, 395] = True
        offset = np.array(offset_values, dtype=dtype_name)
        dx, dy = offset_values
        expected = np.zeros((2, 480, 640), dtype=bool)
        expected[0, 2 + dy, 3 + dx] = True
        expected[1, 295 + dy, 395 + dx] = True

        result = move_masks(masks, offset, resolution_wh=(640, 480))

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.bool_
        assert masks.sum() == 2
        np.testing.assert_array_equal(offset, offset_values)

    @pytest.mark.parametrize(
        ("dtype_name", "offset_values", "expected_wh"),
        [
            pytest.param("int8", (-128, 0), (72, 200), id="minimum-int8-x"),
            pytest.param("int8", (0, -128), (200, 72), id="minimum-int8-y"),
            pytest.param("uint8", (250, 0), (0, 0), id="unsigned-outside-x"),
            pytest.param("uint8", (0, 250), (0, 0), id="unsigned-outside-y"),
            pytest.param("int64", (-(2**63), 0), (0, 0), id="minimum-int64"),
            pytest.param("uint64", (2**64 - 1, 0), (0, 0), id="maximum-uint64"),
        ],
    )
    def test_clips_shifts_at_integer_boundaries(
        self,
        dtype_name: str,
        offset_values: tuple[int, int],
        expected_wh: tuple[int, int],
    ) -> None:
        """Boundary offsets retain only the foreground inside the destination."""
        masks = np.ones((2, 200, 200), dtype=bool)
        offset = np.array(offset_values, dtype=dtype_name)
        width, height = expected_wh
        expected = np.zeros_like(masks)
        expected[:, :height, :width] = True

        with np.errstate(over="raise"):
            result = move_masks(masks, offset, resolution_wh=(200, 200))

        np.testing.assert_array_equal(result, expected)
        assert masks.all()
        np.testing.assert_array_equal(offset, offset_values)

    @pytest.mark.parametrize("dtype_name", ["float32", "float64"])
    def test_rejects_floating_offsets(self, dtype_name: str) -> None:
        """Floating offsets still require integer slice indices, without truncation."""
        masks = np.ones((1, 2, 3), dtype=bool)
        offset = np.array([1.5, 2.0], dtype=dtype_name)

        with pytest.raises(TypeError, match="slice indices must be integers"):
            move_masks(masks, offset, resolution_wh=(8, 9))

    @pytest.mark.parametrize(
        "dtype_name", ["int16", "uint16", "int32", "uint32", "int64", "uint64"]
    )
    def test_accepts_numpy_frame_dimensions(self, dtype_name: str) -> None:
        """A large offset stays outside a frame whose dimensions use NumPy scalars."""
        masks = np.ones((1, 2, 3), dtype=bool)
        width, height = np.array([9, 8], dtype=dtype_name)
        offset = np.array([2**40, 0], dtype=np.int64)

        result = move_masks(masks, offset, resolution_wh=(width, height))

        np.testing.assert_array_equal(result, np.zeros((1, 8, 9), dtype=bool))


@pytest.mark.parametrize(
    ("masks", "expected_result", "exception"),
    [
        (
            np.array(
                [
                    [
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                        [0, 0, 0, 0],
                    ]
                ]
            ),
            np.array([[0, 0]]),
            DoesNotRaise(),
        ),  # single mask with all zeros
        (
            np.array(
                [
                    [
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                    ]
                ]
            ),
            np.array([[2, 2]]),
            DoesNotRaise(),
        ),  # single mask with all ones
        (
            np.array(
                [
                    [
                        [0, 1, 1, 0],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [0, 1, 1, 0],
                    ]
                ]
            ),
            np.array([[2, 2]]),
            DoesNotRaise(),
        ),  # single mask with symmetric ones
        (
            np.array(
                [
                    [
                        [0, 0, 0, 0],
                        [0, 0, 1, 1],
                        [0, 0, 1, 1],
                        [0, 0, 0, 0],
                    ]
                ]
            ),
            np.array([[3, 2]]),
            DoesNotRaise(),
        ),  # single mask with asymmetric ones
        (
            np.array(
                [
                    [
                        [0, 1, 1, 0],
                        [1, 1, 1, 1],
                        [1, 1, 1, 1],
                        [0, 1, 1, 0],
                    ],
                    [
                        [0, 0, 0, 0],
                        [0, 0, 1, 1],
                        [0, 0, 1, 1],
                        [0, 0, 0, 0],
                    ],
                ]
            ),
            np.array([[2, 2], [3, 2]]),
            DoesNotRaise(),
        ),  # two masks
        pytest.param(
            CompactMask(
                rles=[np.array([0, 4], dtype=np.int32)],
                crop_shapes=np.array([[1, 2]], dtype=np.int32),
                offsets=np.array([[0, 0]], dtype=np.int32),
                image_shape=(1, 2),
            ),
            np.array([[1, 0]]),
            DoesNotRaise(),
            id="compact-runs-past-crop-ignored",
        ),
    ],
)
def test_calculate_masks_centroids(
    masks: np.ndarray | CompactMask,
    expected_result: np.ndarray,
    exception: AbstractContextManager[object],
) -> None:
    """Each mask yields the integer (x, y) centroid of its in-bounds foreground."""
    with exception:
        result = calculate_masks_centroids(masks=masks)
        assert np.array_equal(result, expected_result)


@pytest.mark.parametrize(
    ("mask", "expected_result", "exception"),
    [
        (
            np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]]).astype(
                bool
            ),
            False,
            DoesNotRaise(),
        ),  # foreground object in one continuous piece
        (
            np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 1, 0]]).astype(
                bool
            ),
            False,
            DoesNotRaise(),
        ),  # foreground object in 2 separate elements
        (
            np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]).astype(
                bool
            ),
            False,
            DoesNotRaise(),
        ),  # no foreground pixels in mask
        (
            np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]).astype(
                bool
            ),
            False,
            DoesNotRaise(),
        ),  # only foreground pixels in mask
        (
            np.array([[1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]]).astype(
                bool
            ),
            True,
            DoesNotRaise(),
        ),  # foreground object has 1 hole
        (
            np.array([[1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]]).astype(
                bool
            ),
            True,
            DoesNotRaise(),
        ),  # foreground object has 2 holes
    ],
)
def test_contains_holes(
    mask: npt.NDArray[np.bool_],
    expected_result: bool,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = contains_holes(mask)
        assert result == expected_result


@pytest.mark.parametrize(
    ("mask", "connectivity", "expected_result", "exception"),
    [
        (
            np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]]).astype(
                bool
            ),
            4,
            False,
            DoesNotRaise(),
        ),  # foreground object in one continuous piece
        (
            np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 1, 1, 0]]).astype(
                bool
            ),
            4,
            True,
            DoesNotRaise(),
        ),  # foreground object in 2 separate elements
        (
            np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]).astype(
                bool
            ),
            4,
            False,
            DoesNotRaise(),
        ),  # no foreground pixels in mask
        (
            np.array([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]).astype(
                bool
            ),
            4,
            False,
            DoesNotRaise(),
        ),  # only foreground pixels in mask
        (
            np.array([[1, 1, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]]).astype(
                bool
            ),
            4,
            False,
            DoesNotRaise(),
        ),  # foreground object has 2 holes, but is in single piece
        (
            np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 0, 1, 1]]).astype(
                bool
            ),
            4,
            True,
            DoesNotRaise(),
        ),  # foreground object in 2 elements with respect to 4-way connectivity
        (
            np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 0, 1, 1]]).astype(
                bool
            ),
            8,
            False,
            DoesNotRaise(),
        ),  # foreground object in single piece with respect to 8-way connectivity
        (
            np.array([[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 0, 1, 1]]).astype(
                bool
            ),
            5,
            None,
            pytest.raises(ValueError, match="Incorrect connectivity value"),
        ),  # Incorrect connectivity parameter value, raises ValueError
    ],
)
def test_contains_multiple_segments(
    mask: npt.NDArray[np.bool_],
    connectivity: int,
    expected_result: bool,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = contains_multiple_segments(mask=mask, connectivity=connectivity)
        assert result == expected_result


@pytest.mark.parametrize(
    (
        "mask",
        "connectivity",
        "mode",
        "absolute_distance",
        "relative_distance",
        "expected_result",
        "exception",
    ),
    [
        # single component, unchanged
        (
            np.array(
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            8,
            "edge",
            2.0,
            None,
            np.array(
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 1, 1, 1, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        # two components, edge distance 2, kept with abs=1
        (
            np.array(
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 1],
                    [0, 1, 1, 1, 0, 1],
                    [0, 1, 1, 1, 0, 1],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            8,
            "edge",
            2.0,
            None,
            np.array(
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 1],
                    [0, 1, 1, 1, 0, 1],
                    [0, 1, 1, 1, 0, 1],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        # centroid mode, far centroids, dropped with small relative threshold
        (
            np.array(
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 1, 1],
                    [0, 0, 0, 1, 1, 1],
                ],
                dtype=bool,
            ),
            8,
            "centroid",
            None,
            0.3,  # diagonal ~8.49, threshold ~2.55, centroid gap ~4.24
            np.array(
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        # centroid mode, larger relative threshold, kept
        (
            np.array(
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 1, 1],
                    [0, 0, 0, 1, 1, 1],
                ],
                dtype=bool,
            ),
            8,
            "centroid",
            None,
            0.6,  # diagonal ~8.49, threshold ~5.09, centroid gap ~4.24
            np.array(
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 1, 1, 1],
                    [0, 0, 0, 1, 1, 1],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        # empty mask
        (
            np.zeros((4, 4), dtype=bool),
            4,
            "edge",
            2.0,
            None,
            np.zeros((4, 4), dtype=bool),
            DoesNotRaise(),
        ),
        # full mask
        (
            np.ones((4, 4), dtype=bool),
            8,
            "centroid",
            None,
            0.2,
            np.ones((4, 4), dtype=bool),
            DoesNotRaise(),
        ),
        # two components, pixel distance = 2, kept with abs=2
        (
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            8,
            "edge",
            2.0,  # was 1.0
            None,
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 1, 1, 1, 0, 1, 1, 1],
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
        # two components, pixel distance = 3, dropped with abs=2
        (
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0, 0, 1, 1],
                    [0, 1, 1, 1, 0, 0, 0, 1, 1],
                    [0, 1, 1, 1, 0, 0, 0, 1, 1],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            8,
            "edge",
            2.0,  # keep threshold below 3 so the right blob is removed
            None,
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=bool,
            ),
            DoesNotRaise(),
        ),
    ],
)
def test_filter_segments_by_distance_sweep(
    mask: npt.NDArray[np.bool_],
    connectivity: int,
    mode: str,
    absolute_distance: float | None,
    relative_distance: float | None,
    expected_result: npt.NDArray[np.bool_] | None,
    exception: AbstractContextManager[object],
) -> None:
    """Segments far from the main component are removed for each distance mode."""
    with exception:
        result = filter_segments_by_distance(
            mask=mask,
            connectivity=connectivity,
            mode=mode,  # type: ignore[arg-type]
            absolute_distance=absolute_distance,
            relative_distance=relative_distance,
        )
        assert expected_result is not None
        assert np.array_equal(result, expected_result)
