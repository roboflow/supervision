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
        pytest.param(
            np.empty((0, 4, 5), dtype=bool),
            np.empty((0, 2), dtype=int),
            DoesNotRaise(),
            id="empty-batch",
        ),
        pytest.param(
            np.empty((2, 0, 5), dtype=bool),
            np.zeros((2, 2), dtype=int),
            DoesNotRaise(),
            id="empty-height",
        ),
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
        pytest.param(
            CompactMask(
                # Omit one pixel just right of center. Split runs to fit int32.
                rles=[
                    np.array(
                        [
                            0,
                            1_600_000_000,
                            0,
                            1_600_000_000,
                            1,
                            1_600_000_000,
                            0,
                            1_599_999_999,
                        ],
                        dtype=np.int32,
                    )
                ],
                crop_shapes=np.array([[4, 1_600_000_000]], dtype=np.int32),
                offsets=np.array([[0, 0]], dtype=np.int32),
                image_shape=(4, 1_600_000_000),
            ),
            np.array([[799_999_999, 2]]),
            DoesNotRaise(),
            id="compact-centroid-just-below-integer",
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


@pytest.mark.parametrize("side", [64, 65, 96, 97, 257])
def test_centroids_preserve_pixel_centers_and_empty_masks(side: int) -> None:
    """Offset, disjoint and empty masks retain their anchors in a strided batch."""
    masks = np.zeros((3, side, side * 2), dtype=bool)[:, :, ::2]
    masks[0, 7:11, 12:18] = True
    masks[1, 0, 0] = masks[1, -1, -1] = True

    centers = calculate_masks_centroids(masks)

    np.testing.assert_array_equal(centers, [[15, 9], [side // 2, side // 2], [0, 0]])
    assert centers.dtype == np.int_


@pytest.mark.parametrize("side", [96, 97])
def test_centroids_preserve_masked_array_data(side: int) -> None:
    """Projections use the same underlying pixels as compact mask encoding."""
    pixels = np.zeros((1, side, side), dtype=bool)
    pixels[0, 12:17, 14:19] = True
    masks = np.ma.array(pixels, mask=pixels)

    centers = calculate_masks_centroids(masks)

    np.testing.assert_array_equal(centers, [[16, 14]])


@pytest.mark.parametrize("side", [96, 97])
def test_centroids_weight_numeric_masks_by_total_mass(side: int) -> None:
    """Numeric masks divide weighted moments by total weight on both paths."""
    base = np.zeros((1, side, side), dtype=bool)
    base[0, 2:6, 2:6] = True
    uint8_mask = base.astype(np.uint8) * 255
    uniform_float = base.astype(np.float32) * 0.5
    weighted = np.zeros((1, side, side), dtype=np.float32)
    weighted[0, 5, 2], weighted[0, 5, 8] = 0.9, 0.1
    cancelling = np.zeros((1, side, side), dtype=np.float32)
    cancelling[0, 5, 2], cancelling[0, 5, 8] = 1.0, -1.0

    uint8_center = calculate_masks_centroids(uint8_mask)  # type: ignore[arg-type]
    uniform_center = calculate_masks_centroids(uniform_float)  # type: ignore[arg-type]
    weighted_center = calculate_masks_centroids(weighted)  # type: ignore[arg-type]
    cancelling_center = calculate_masks_centroids(cancelling)  # type: ignore[arg-type]

    np.testing.assert_array_equal(uint8_center, [[4, 4]])
    np.testing.assert_array_equal(uniform_center, [[4, 4]])
    np.testing.assert_array_equal(weighted_center, [[3, 5]])
    np.testing.assert_array_equal(cancelling_center, [[0, 0]])


@pytest.mark.parametrize("side", [96, 97])
@pytest.mark.parametrize("float_dtype", [np.float32, np.float64])
def test_centroids_handle_decimal_cancellation_and_non_finite_masks(
    side: int, float_dtype: type[np.float32] | type[np.float64]
) -> None:
    """Decimal-cancelling signed floats and non-finite totals return (0, 0)."""
    dec_cancel = np.zeros((1, side, side), dtype=float_dtype)
    dec_cancel[0, 5, 2], dec_cancel[0, 5, 5], dec_cancel[0, 5, 8] = 0.1, 0.2, -0.3
    order_cancel = np.zeros((1, side, side), dtype=np.float64)
    order_cancel[0, 1, 2], order_cancel[0, 40, 5], order_cancel[0, 80, 8] = (
        1.0,
        1e-16,
        -1.0,
    )
    nan_mask = np.zeros((1, side, side), dtype=float_dtype)
    nan_mask[0, 5, 5] = np.nan
    overflow_mask = np.zeros((1, side, side), dtype=np.float64)
    overflow_mask[0, 5, 2], overflow_mask[0, 5, 8] = 1e308, 1e308

    dec_center = calculate_masks_centroids(dec_cancel)  # type: ignore[arg-type]
    order_center = calculate_masks_centroids(order_cancel)  # type: ignore[arg-type]
    nan_center = calculate_masks_centroids(nan_mask)  # type: ignore[arg-type]
    overflow_center = calculate_masks_centroids(overflow_mask)  # type: ignore[arg-type]

    np.testing.assert_array_equal(dec_center, [[0, 0]])
    np.testing.assert_array_equal(order_center, [[0, 0]])
    np.testing.assert_array_equal(nan_center, [[0, 0]])
    np.testing.assert_array_equal(overflow_center, [[0, 0]])


@pytest.mark.parametrize("side", [9, 96, 97])
def test_centroids_preserve_resolvable_signed_and_large_mass(side: int) -> None:
    """Padding and large cancelling magnitudes keep resolvable nonzero centroids."""
    near_cancel = np.zeros((1, side, side), dtype=np.float32)
    a = np.float32(1.0 - 2**-16)
    near_cancel[0, 5, [2, 4, 6, 8]] = [1.0, -a, -a, 1.0]
    large_cancel = np.zeros((1, side, side), dtype=np.float64)
    large_cancel[0, 1:3, 1:3] = [[1e308, -1e308], [-1e308, 1e308]]
    large_cancel[0, 3, 3] = 1e307

    near_center = calculate_masks_centroids(near_cancel)  # type: ignore[arg-type]
    large_center = calculate_masks_centroids(large_cancel)  # type: ignore[arg-type]

    np.testing.assert_array_equal(near_center, [[5, 5]])
    np.testing.assert_array_equal(large_center, [[3, 3]])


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


def _mask_with_main_block_and_pixel(
    offset_xy: tuple[int, int],
) -> npt.NDArray[np.bool_]:
    """Return a 10x10 main block and one pixel offset from its bottom-right pixel."""
    offset_x, offset_y = offset_xy
    mask = np.zeros((10 + offset_y + 1, 10 + offset_x + 1), dtype=bool)
    mask[0:10, 0:10] = True
    mask[9 + offset_y, 9 + offset_x] = True
    return mask


def _filter_segments_by_nearest_pixel_distance(
    mask: npt.NDArray[np.bool_], threshold: float
) -> npt.NDArray[np.bool_]:
    """Reference edge filter: compare every pixel pair of two components."""
    points = np.argwhere(mask)
    # Group pixels into 8-connected components with a small union-find.
    parent = np.arange(len(points))

    def find(index: int) -> int:
        """Return the root of a pixel's component."""
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = int(parent[index])
        return index

    touching = np.abs(points[:, None, :] - points[None, :, :]).max(axis=2) <= 1
    for first, second in np.argwhere(np.triu(touching, k=1)):
        parent[find(int(first))] = find(int(second))
    roots = np.array([find(index) for index in range(len(points))])
    components = [points[roots == root] for root in np.unique(roots)]
    # Largest first; equal areas fall back to the leftmost, then topmost box.
    main = min(
        components,
        key=lambda pixels: (-len(pixels), pixels[:, 1].min(), pixels[:, 0].min()),
    )
    result = np.zeros_like(mask)
    for pixels in components:
        gaps = np.sqrt(((pixels[:, None, :] - main[None, :, :]) ** 2).sum(axis=2))
        if gaps.min() <= threshold:
            result[pixels[:, 0], pixels[:, 1]] = True
    return result


class TestFilterSegmentsByDistanceEdgeMode:
    """Edge mode measures the Euclidean distance between the nearest pixels."""

    @pytest.mark.parametrize(
        ("offset_xy", "absolute_distance", "expected_kept"),
        [
            pytest.param((104, 0), 100.0, False, id="horizontal-104-beyond-100"),
            pytest.param((0, 104), 100.0, False, id="vertical-104-beyond-100"),
            pytest.param((100, 0), 100.0, True, id="horizontal-100-at-100"),
            pytest.param((88, 44), 100.0, True, id="oblique-98.39-within-100"),
            pytest.param((72, 72), 100.0, False, id="diagonal-101.82-beyond-100"),
            pytest.param((70, 70), 100.0, True, id="diagonal-98.99-within-100"),
            pytest.param((3, 4), 5.0, True, id="three-four-five-at-5"),
            pytest.param((3, 4), 4.99, False, id="three-four-five-beyond-4.99"),
            pytest.param((23, 0), 22.0, False, id="horizontal-23-beyond-22"),
            pytest.param((30, 20), 1e300, True, id="huge-finite-threshold"),
            pytest.param((30, 20), 0.0, False, id="zero-threshold"),
            pytest.param((30, 20), 0.5, False, id="fraction-below-one-pixel"),
        ],
    )
    def test_segment_is_kept_only_within_euclidean_distance(
        self,
        offset_xy: tuple[int, int],
        absolute_distance: float,
        expected_kept: bool,
    ) -> None:
        """A segment is kept exactly when its nearest pixel is within the threshold."""
        mask = _mask_with_main_block_and_pixel(offset_xy)
        offset_x, offset_y = offset_xy

        result = filter_segments_by_distance(
            mask=mask, absolute_distance=absolute_distance, mode="edge"
        )

        assert bool(result[9 + offset_y, 9 + offset_x]) is expected_kept
        assert result[0:10, 0:10].all()

    def test_keeps_nearer_segment_and_removes_farther_one(self) -> None:
        """Of two segments, the one closer to the main component survives."""
        mask = np.zeros((60, 130), dtype=bool)
        mask[0:10, 0:10] = True
        mask[5, 113] = True  # 104 px right of the main block
        mask[53, 97] = True  # 88 px right and 44 px down: 98.39 px away
        expected = mask.copy()
        expected[5, 113] = False

        result = filter_segments_by_distance(mask, absolute_distance=100, mode="edge")

        np.testing.assert_array_equal(result, expected)

    def test_relative_threshold_overrides_absolute_cutoff(self) -> None:
        """Keep a segment inside the relative cutoff and outside the absolute cutoff."""
        mask = _mask_with_main_block_and_pixel((88, 44))
        diagonal = float(np.hypot(*mask.shape))

        result = filter_segments_by_distance(
            mask=mask,
            absolute_distance=90.0,
            relative_distance=100.0 / diagonal,
            mode="edge",
        )

        np.testing.assert_array_equal(result, mask)

    def test_matches_nearest_pixel_reference_on_seeded_masks(self) -> None:
        """Agree with a brute-force nearest-pixel filter on random block masks."""
        rng = np.random.default_rng(20261127)
        thresholds = [0.0, 1.0, 1.5, 2.0, 2.83, 3.0, 5.0, 7.08, 10.0, 14.2]

        for _ in range(200):
            height, width = (int(side) for side in rng.integers(4, 30, size=2))
            mask = np.zeros((height, width), dtype=bool)
            for _ in range(int(rng.integers(1, 6))):
                top, left = int(rng.integers(0, height)), int(rng.integers(0, width))
                block_height, block_width = (int(s) for s in rng.integers(1, 5, size=2))
                mask[top : top + block_height, left : left + block_width] = True
            threshold = float(rng.choice(thresholds))

            result = filter_segments_by_distance(
                mask=mask, absolute_distance=threshold, mode="edge"
            )

            np.testing.assert_array_equal(
                result, _filter_segments_by_nearest_pixel_distance(mask, threshold)
            )
