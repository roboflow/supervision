from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import numpy.typing as npt
import pytest

import supervision.detection.overlap.nms as nms_module
from supervision import Detections
from supervision.detection.overlap._fusion import (
    _box_weighted_box_fusion,
    _box_weighted_fusion_clusters,
    _oriented_box_weighted_fusion_clusters,
)
from supervision.detection.overlap.iou import (
    _HAS_BITWISE_COUNT,
    OverlapMetric,
    _foreground_boxes,
    _pack_boxed_masks,
    _pack_masks,
    box_iou_batch,
    mask_iou_batch,
)
from supervision.detection.overlap.nms import (
    _borrow_compact_masks,
    _box_non_max_suppression,
    _box_non_max_suppression_from_arrays,
    _box_soft_non_max_suppression,
    _CropCache,
    _group_overlapping_boxes,
    _group_overlapping_compact_masks,
    _grow_group_on_encoded_masks,
    _mask_non_max_suppression,
    _mask_soft_non_max_suppression,
    _mergeable_window,
    _nms_loop_from_iou_matrix,
    _oriented_box_soft_non_max_suppression,
    _ranks_near_box,
    _update_mask_candidate,
    box_non_max_merge,
    mask_non_max_merge,
    oriented_box_non_max_merge,
)
from supervision.detection.shapes.compact_mask import CompactMask, _compact_mask_union
from tests.helpers import peak_traced_bytes


@pytest.mark.parametrize(
    ("predictions", "iou_threshold", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 5), dtype=float),
            0.5,
            [],
            DoesNotRaise(),
        ),
        (
            np.array([[0, 0, 10, 10, 1.0]]),
            0.5,
            [[0]],
            DoesNotRaise(),
        ),
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 9, 9, 1.0]]),
            0.5,
            [[1, 0]],
            DoesNotRaise(),
        ),  # High overlap, tie-break to second det
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 9, 9, 0.99]]),
            0.5,
            [[0, 1]],
            DoesNotRaise(),
        ),  # High overlap, merge to high confidence
        (
            np.array([[0, 0, 10, 10, 0.99], [0, 0, 9, 9, 1.0]]),
            0.5,
            [[1, 0]],
            DoesNotRaise(),
        ),  # (test symmetry) High overlap, merge to high confidence
        (
            np.array([[0, 0, 10, 10, 0.90], [0, 0, 9, 9, 1.0]]),
            0.5,
            [[1, 0]],
            DoesNotRaise(),
        ),  # (test symmetry) High overlap, merge to high confidence
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 9, 9, 1.0]]),
            1.0,
            [[1], [0]],
            DoesNotRaise(),
        ),  # High IOU required
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 9, 9, 1.0]]),
            0.0,
            [[1, 0]],
            DoesNotRaise(),
        ),  # No IOU required
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 5, 5, 0.9]]),
            0.25,
            [[0, 1]],
            DoesNotRaise(),
        ),  # Below IOU requirement
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 5, 5, 0.9]]),
            0.26,
            [[0], [1]],
            DoesNotRaise(),
        ),  # Above IOU requirement
        (
            np.array([[0, 0, 10, 10, 1.0], [0, 0, 9, 9, 1.0], [0, 0, 8, 8, 1.0]]),
            0.5,
            [[2, 1, 0]],
            DoesNotRaise(),
        ),  # 3 boxes
        (
            np.array(
                [
                    [0, 0, 10, 10, 1.0],
                    [0, 0, 9, 9, 1.0],
                    [5, 5, 10, 10, 1.0],
                    [6, 6, 10, 10, 1.0],
                    [9, 9, 10, 10, 1.0],
                ]
            ),
            0.5,
            [[4], [3, 2], [1, 0]],
            DoesNotRaise(),
        ),  # 5 boxes, 2 merges, 1 separate
        (
            np.array(
                [
                    [0, 0, 2, 1, 1.0],
                    [1, 0, 3, 1, 1.0],
                    [2, 0, 4, 1, 1.0],
                    [3, 0, 5, 1, 1.0],
                    [4, 0, 6, 1, 1.0],
                ]
            ),
            0.33,
            [[4, 3], [2, 1], [0]],
            DoesNotRaise(),
        ),  # sequential merge, half overlap
        (
            np.array(
                [
                    [0, 0, 2, 1, 0.9],
                    [1, 0, 3, 1, 0.9],
                    [2, 0, 4, 1, 1.0],
                    [3, 0, 5, 1, 0.9],
                    [4, 0, 6, 1, 0.9],
                ]
            ),
            0.33,
            [[2, 3, 1], [4], [0]],
            DoesNotRaise(),
        ),  # confidence
    ],
)
def test_group_overlapping_boxes(
    predictions: np.ndarray,
    iou_threshold: float,
    expected_result: list[list[int]],
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = _group_overlapping_boxes(
            predictions=predictions, iou_threshold=iou_threshold
        )

        assert result == expected_result


@pytest.mark.parametrize(
    ("predictions", "iou_threshold", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 5)),
            0.5,
            np.array([]),
            DoesNotRaise(),
        ),  # single box with no category
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.8]]),
            0.5,
            np.array([True]),
            DoesNotRaise(),
        ),  # single box with no category
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.8, 0]]),
            0.5,
            np.array([True]),
            DoesNotRaise(),
        ),  # single box with category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8],
                    [15.0, 15.0, 40.0, 40.0, 0.9],
                ]
            ),
            0.5,
            np.array([False, True]),
            DoesNotRaise(),
        ),  # two boxes with no category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8, 0],
                    [15.0, 15.0, 40.0, 40.0, 0.9, 1],
                ]
            ),
            0.5,
            np.array([True, True]),
            DoesNotRaise(),
        ),  # two boxes with different category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8, 0],
                    [15.0, 15.0, 40.0, 40.0, 0.9, 0],
                ]
            ),
            0.5,
            np.array([False, True]),
            DoesNotRaise(),
        ),  # two boxes with same category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8],
                    [5.0, 5.0, 35.0, 45.0, 0.9],
                    [10.0, 10.0, 40.0, 50.0, 0.85],
                ]
            ),
            0.5,
            np.array([False, True, False]),
            DoesNotRaise(),
        ),  # three boxes with no category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8, 0],
                    [5.0, 5.0, 35.0, 45.0, 0.9, 1],
                    [10.0, 10.0, 40.0, 50.0, 0.85, 2],
                ]
            ),
            0.5,
            np.array([True, True, True]),
            DoesNotRaise(),
        ),  # three boxes with same category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8, 0],
                    [5.0, 5.0, 35.0, 45.0, 0.9, 0],
                    [10.0, 10.0, 40.0, 50.0, 0.85, 1],
                ]
            ),
            0.5,
            np.array([False, True, True]),
            DoesNotRaise(),
        ),  # three boxes with different category
    ],
)
def test_box_non_max_suppression(
    predictions: np.ndarray,
    iou_threshold: float,
    expected_result: np.ndarray | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = _box_non_max_suppression(
            predictions=predictions, iou_threshold=iou_threshold
        )
        assert expected_result is not None
        assert np.array_equal(result, expected_result)


def _boxes_with_masked_first_block(count: int, dtype: type) -> np.ma.MaskedArray:
    """Build disjoint 64-bit integer boxes whose first 64 rows are fully masked."""
    starts = np.arange(count) * 20
    boxes: npt.NDArray[np.integer] = np.column_stack(
        (starts, np.zeros(count), starts + 10, np.full(count, 10))
    ).astype(dtype)
    mask = np.zeros((count, 4), dtype=bool)
    mask[:64] = True
    return np.ma.array(boxes, mask=mask)


def _assert_masked_equal(result: np.ndarray, expected: np.ndarray) -> None:
    """Compare data and mask separately, since plain equality skips masked entries."""
    np.testing.assert_array_equal(np.ma.getdata(result), np.ma.getdata(expected))
    np.testing.assert_array_equal(
        np.ma.getmaskarray(result), np.ma.getmaskarray(expected)
    )


def _overlap_call_shapes(
    boxes: np.ndarray, scores: np.ndarray
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Run array NMS and return its keep mask and the row counts of each overlap
    call."""
    with patch.object(nms_module, "box_iou_batch", wraps=box_iou_batch) as overlap:
        keep = _box_non_max_suppression_from_arrays(boxes, scores, None)
    shapes = [(len(call.args[0]), len(call.args[1])) for call in overlap.call_args_list]
    return keep, shapes


class TestBoxNonMaxSuppressionBlocks:
    def test_uses_only_winners_across_block_boundary(self) -> None:
        """A suppressed middle box must leave its lower-scoring neighbor alive."""
        boxes = np.zeros((66, 4), dtype=int)
        boxes[-3:] = [[0, 0, 4, 4], [1, 0, 5, 4], [2, 0, 6, 4]]
        expected = np.ones(len(boxes), dtype=bool)
        expected[-2] = False

        keep = nms_module._suppress_box_blocks(
            boxes, np.zeros(len(boxes)), 0.5, OverlapMetric.IOU
        )

        np.testing.assert_array_equal(keep, expected)

    def test_discards_duplicates_before_building_the_next_block(self) -> None:
        """Bound the overlap work when one box suppresses every other box."""
        boxes = np.tile([0, 0, 4, 4], (513, 1))
        scores = np.arange(len(boxes))

        keep, shapes = _overlap_call_shapes(boxes, scores)

        np.testing.assert_array_equal(np.flatnonzero(keep), [512])
        assert len(shapes) == 1
        first_rows, second_rows = shapes[0]
        assert first_rows <= 64
        assert second_rows == len(boxes)

    def test_subclasses_keep_the_original_array_dispatch(self) -> None:
        """Keep masked arrays on the bounded fallback without pruning candidates."""
        boxes = np.ma.array(np.tile([0.0, 0.0, 4.0, 4.0], (65, 1)))
        scores = np.arange(65)

        with patch.object(nms_module, "_suppress_box_blocks") as blocked:
            keep = nms_module._box_non_max_suppression_from_arrays(boxes, scores, None)

        blocked.assert_not_called()
        np.testing.assert_array_equal(np.flatnonzero(keep), [64])

    def test_preserves_underflow_in_skipped_pair(self) -> None:
        """Keep underflow observable even if both affected boxes would be removed."""
        boxes = np.tile([0.0, 0.0, 1.0, 1.0], (67, 1))
        boxes[-2:] = [[0, 0, 1e-200, 1], [0, 0, 1, 1e-200]]
        scores = np.arange(len(boxes), 0, -1)

        with np.errstate(under="raise"), pytest.raises(FloatingPointError):
            nms_module._box_non_max_suppression_from_arrays(
                boxes, scores, None, 0.5, OverlapMetric.IOS
            )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
    @pytest.mark.parametrize("class_agnostic", [False, True])
    @pytest.mark.parametrize("overlap_metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize(
        ("count", "start_limit", "size_limit", "threshold"),
        [
            pytest.param(0, 20, 20, 0.3, id="empty"),
            pytest.param(1, 20, 20, 0.3, id="single-box"),
            pytest.param(63, 20, 20, 0.3, id="below-block"),
            pytest.param(64, 20, 20, 0.3, id="one-block"),
            pytest.param(65, 20, 20, 0.3, id="past-block"),
            pytest.param(129, 20, 20, 0.3, id="multiple-blocks"),
            pytest.param(193, 100, 35, 0.0, id="sparse-zero-threshold"),
            pytest.param(193, 100, 35, 0.5, id="sparse-half-threshold"),
            pytest.param(193, 100, 35, 1.0, id="sparse-unit-threshold"),
        ],
    )
    def test_matches_dense_suppression(
        self,
        count: int,
        start_limit: int,
        size_limit: int,
        threshold: float,
        overlap_metric: OverlapMetric,
        class_agnostic: bool,
        dtype: type,
    ) -> None:
        """Preserve dense results across block boundaries, ties and degenerate boxes."""
        rng = np.random.default_rng(42)
        starts = rng.integers(0, start_limit, size=(count, 2))
        sizes = rng.integers(0, size_limit, size=(count, 2))
        boxes: npt.NDArray[np.number] = np.concatenate(
            (starts, starts + sizes), axis=1
        ).astype(dtype)
        if dtype == np.int64:
            boxes += 2**53
        scores = rng.integers(0, 4, size=count).astype(np.float64)
        categories = None
        if not class_agnostic:
            categories = rng.integers(0, 3, size=count) + 2**53
        order = np.flip(scores.argsort())
        sorted_categories = (
            np.zeros(count, dtype=np.intp) if categories is None else categories[order]
        )
        expected = _nms_loop_from_iou_matrix(
            box_iou_batch(boxes[order], boxes[order], overlap_metric),
            sorted_categories,
            threshold,
        )[order.argsort()]

        result = _box_non_max_suppression_from_arrays(
            boxes,
            scores,
            categories,
            iou_threshold=threshold,
            overlap_metric=overlap_metric,
        )

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.bool_

    @pytest.mark.parametrize("metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize("class_agnostic", [False, True])
    @pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
    def test_matches_dense_suppression_for_integer_scores(
        self, metric: OverlapMetric, class_agnostic: bool, threshold: float
    ) -> None:
        """Match square NMS for small integer boxes, scores and class IDs."""
        rng = np.random.default_rng(42)
        xy = rng.integers(0, 100, size=(193, 2))
        boxes = np.column_stack((xy, xy + rng.integers(0, 35, size=xy.shape)))
        scores = rng.integers(0, 8, size=len(xy))
        categories = None if class_agnostic else rng.integers(0, 3, size=len(xy))
        order, labels = nms_module._sort_for_nms(scores, categories)
        overlaps = box_iou_batch(boxes[order], boxes[order], metric)
        expected = _nms_loop_from_iou_matrix(overlaps, labels, threshold)

        actual = _box_non_max_suppression_from_arrays(
            boxes, scores, categories, threshold, metric
        )

        np.testing.assert_array_equal(actual[order], expected)

    def test_compares_float32_overlap_to_unrounded_threshold(self) -> None:
        """Retain the strict comparison when the threshold rounds up to the overlap."""
        boxes = np.tile([0, 0, 2, 1], (65, 1))
        boxes[-1, 2] = 1
        scores = np.arange(65, 0, -1)
        threshold = float(np.nextafter(0.5, 0.0))

        keep = _box_non_max_suppression_from_arrays(boxes, scores, None, threshold)

        np.testing.assert_array_equal(np.flatnonzero(keep), [0])

    @pytest.mark.parametrize(
        ("count", "second_index"),
        [
            pytest.param(2, 1, id="two-boxes"),
            pytest.param(65, 1, id="second-in-first-block"),
            pytest.param(65, 64, id="second-in-next-block"),
            pytest.param(129, 1, id="many-blocks-second-in-first"),
            pytest.param(129, 128, id="many-blocks-second-in-last"),
        ],
    )
    @pytest.mark.parametrize(
        ("overlap_metric", "second_box"),
        [
            pytest.param(OverlapMetric.IOU, [0, 0, 1, 1], id="iou"),
            pytest.param(OverlapMetric.IOS, [1, 0, 3, 1], id="ios"),
        ],
    )
    @pytest.mark.parametrize(
        ("threshold", "keep_second"),
        [
            pytest.param(0.0, False, id="positive-overlap"),
            pytest.param(float(np.nextafter(0.5, 0.0)), False, id="just-below-half"),
            pytest.param(0.5, True, id="exactly-half"),
            pytest.param(1.0, True, id="unit-threshold"),
        ],
    )
    def test_preserves_threshold_boundaries(
        self,
        count: int,
        second_index: int,
        overlap_metric: OverlapMetric,
        second_box: list[int],
        threshold: float,
        keep_second: bool,
    ) -> None:
        """Compare rounded overlaps in float64 while keeping disjoint boxes at zero."""
        starts = np.arange(count) * 4
        boxes = np.column_stack((starts, np.zeros(count), starts + 2, np.ones(count)))
        boxes[second_index] = second_box
        detections = Detections(
            xyxy=boxes,
            confidence=np.linspace(1.0, 0.0, count),
            data={"index": np.arange(count)},
        )
        expected = np.arange(count)
        if not keep_second:
            expected = np.delete(expected, second_index)

        result = detections.with_nms(
            threshold=threshold,
            class_agnostic=True,
            overlap_metric=overlap_metric,
        )

        np.testing.assert_array_equal(result.data["index"], expected)

    @pytest.mark.parametrize("count", [129, 257])
    def test_bounds_pairwise_allocation(self, count: int) -> None:
        """Large inputs never request the full square overlap matrix."""
        starts = np.arange(count) * 2
        boxes = np.column_stack((starts, starts, starts + 1, starts + 1))
        scores = np.linspace(1.0, 0.0, count)
        expected = [(min(64, left), left) for left in range(count, 0, -64)]

        keep, shapes = _overlap_call_shapes(boxes, scores)

        assert keep.all()
        assert shapes == expected

    @pytest.mark.parametrize("count", [64, 65, 129])
    def test_keeps_numpy_mask_from_masked_category(self, count: int) -> None:
        """Match dense suppression when the top-scoring box has a masked category."""
        boxes = np.tile([0.0, 0.0, 10.0, 10.0], (count, 1))
        scores = np.linspace(1.0, 0.0, count)
        categories = np.ma.array(np.zeros(count, dtype=int), mask=np.arange(count) == 0)
        expected = _nms_loop_from_iou_matrix(
            box_iou_batch(boxes, boxes), categories, 0.5
        )

        result = _box_non_max_suppression_from_arrays(boxes, scores, categories)

        _assert_masked_equal(result, expected)

    @pytest.mark.parametrize("count", [65, 129])
    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_matches_dense_when_first_block_fully_masked(
        self, count: int, dtype: type
    ) -> None:
        """Match dense suppression when every 64-bit box in the top block is masked."""
        boxes = _boxes_with_masked_first_block(count, dtype)
        scores = np.linspace(1.0, 0.0, count)
        categories = np.zeros(count, dtype=int)
        expected = _nms_loop_from_iou_matrix(
            box_iou_batch(boxes, boxes), categories, 0.5
        )

        result = _box_non_max_suppression_from_arrays(boxes, scores, categories)

        _assert_masked_equal(result, expected)

    @pytest.mark.parametrize("count", [65, 129])
    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_with_nms_keeps_dense_rows_when_first_block_fully_masked(
        self, count: int, dtype: type
    ) -> None:
        """Keep the dense selection through `with_nms` on a fully masked top block."""
        boxes = _boxes_with_masked_first_block(count, dtype)
        class_id = np.zeros(count, dtype=int)
        detections = Detections(
            xyxy=boxes,
            confidence=np.linspace(1.0, 0.0, count),
            class_id=class_id,
            data={"index": np.arange(count)},
        )
        expected = _nms_loop_from_iou_matrix(box_iou_batch(boxes, boxes), class_id, 0.5)

        result = detections.with_nms(threshold=0.5)

        np.testing.assert_array_equal(result.data["index"], np.flatnonzero(expected))


def test_box_soft_non_max_suppression_preserves_agnostic_score_precision() -> None:
    """Keep a positive decayed score for five-column float32 predictions."""
    predictions = np.array(
        [[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.01]], dtype=np.float32
    )

    result = _box_soft_non_max_suppression(predictions, sigma=0.01)

    assert result.dtype == np.float64
    assert result[1] > 0.0


@pytest.mark.parametrize(
    ("predictions", "sigma", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 5)),
            0.1,
            np.array([]),
            DoesNotRaise(),
        ),  # empty predictions
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.8]]),
            0.8,
            np.array([0.8]),
            DoesNotRaise(),
        ),  # single box with no category
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.8, 0]]),
            0.9,
            np.array([0.8]),
            DoesNotRaise(),
        ),  # single box with category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8],
                    [15.0, 15.0, 40.0, 40.0, 0.9],
                ]
            ),
            0.2,
            np.array([0.07176137, 0.9]),
            DoesNotRaise(),
        ),  # two boxes with no category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8, 0],
                    [15.0, 15.0, 40.0, 40.0, 0.9, 1],
                ]
            ),
            0.3,
            np.array([0.8, 0.9]),
            DoesNotRaise(),
        ),  # two boxes with different category
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.8, 0],
                    [15.0, 15.0, 40.0, 40.0, 0.9, 0],
                ]
            ),
            0.9,
            np.array([0.46814354, 0.9]),
            DoesNotRaise(),
        ),  # two boxes with same category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8],
                    [5.0, 5.0, 35.0, 45.0, 0.9],
                    [10.0, 10.0, 40.0, 50.0, 0.85],
                ]
            ),
            0.7,
            np.array([0.42648529, 0.9, 0.53109062]),
            DoesNotRaise(),
        ),  # three boxes with no category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8, 0],
                    [5.0, 5.0, 35.0, 45.0, 0.9, 1],
                    [10.0, 10.0, 40.0, 50.0, 0.85, 2],
                ]
            ),
            0.5,
            np.array([0.8, 0.9, 0.85]),
            DoesNotRaise(),
        ),  # three boxes with different category
        (
            np.array(
                [
                    [0.0, 0.0, 30.0, 40.0, 0.8, 0],
                    [5.0, 5.0, 35.0, 45.0, 0.9, 0],
                    [10.0, 10.0, 40.0, 50.0, 0.85, 1],
                ]
            ),
            0.9,
            np.array([0.55491779, 0.9, 0.85]),
            DoesNotRaise(),
        ),  # three boxes with different category, one class isolated
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.5]]),
            0.0,
            None,
            pytest.raises(ValueError, match="sigma"),
        ),  # sigma at the lower boundary (not > 0) must raise
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.5]]),
            -0.1,
            None,
            pytest.raises(ValueError, match="sigma"),
        ),  # negative sigma must raise
        (
            np.array([[10.0, 10.0, 40.0, 40.0, 0.5]]),
            5.0,
            np.array([0.5]),
            DoesNotRaise(),
        ),  # sigma > 1 is valid for Soft-NMS (no upper bound)
        (
            np.array(
                [
                    [10.0, 10.0, 40.0, 40.0, 0.7],
                    [10.0, 10.0, 40.0, 40.0, 0.7],
                ]
            ),
            0.5,
            np.array([0.0947347, 0.7]),
            DoesNotRaise(),
        ),  # tied confidence: argsort's tie order picks a winner, exactly one of
        # the two identical, fully-overlapping boxes is decayed
    ],
)
def test_box_soft_non_max_suppression(
    predictions: np.ndarray,
    sigma: float,
    expected_result: np.ndarray | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = _box_soft_non_max_suppression(predictions=predictions, sigma=sigma)
        assert expected_result is not None
        np.testing.assert_almost_equal(result, expected_result, decimal=5)


@pytest.mark.parametrize(
    ("predictions", "masks", "iou_threshold", "expected_result", "exception"),
    [
        pytest.param(
            np.array([[0, 0, 2, 1, 0.8], [0, 0, 2, 1, 0.9]]),
            np.ma.array(
                np.ones((2, 1, 2), dtype=bool), mask=[[[True, False]], [[False, True]]]
            ),
            0.5,
            np.array([True, True]),
            DoesNotRaise(),
            id="disjoint-visible-pixels",
        ),
        (
            np.empty((0, 6)),
            np.empty((0, 5, 5)),
            0.5,
            np.array([]),
            DoesNotRaise(),
        ),  # empty predictions and masks
        (
            np.array([[0, 0, 0, 0, 0.8]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.5,
            np.array([True]),
            DoesNotRaise(),
        ),  # single mask with no category
        (
            np.array([[0, 0, 0, 0, 0.8, 0]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.5,
            np.array([True]),
            DoesNotRaise(),
        ),  # single mask with category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, True, True],
                        [False, False, False, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.5,
            np.array([True, True]),
            DoesNotRaise(),
        ),  # two masks non-overlapping with no category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.4,
            np.array([False, True]),
            DoesNotRaise(),
        ),  # two masks partially overlapping with no category
        (
            np.array([[0, 0, 0, 0, 0.8, 0], [0, 0, 0, 0, 0.9, 1]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.5,
            np.array([True, True]),
            DoesNotRaise(),
        ),  # two masks partially overlapping with different category
        (
            np.array(
                [
                    [0, 0, 0, 0, 0.8],
                    [0, 0, 0, 0, 0.85],
                    [0, 0, 0, 0, 0.9],
                ]
            ),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, False, True, True],
                        [False, False, False, True, True],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.5,
            np.array([False, True, True]),
            DoesNotRaise(),
        ),  # three masks with no category
        (
            np.array(
                [
                    [0, 0, 0, 0, 0.8, 0],
                    [0, 0, 0, 0, 0.85, 1],
                    [0, 0, 0, 0, 0.9, 2],
                ]
            ),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.5,
            np.array([True, True, True]),
            DoesNotRaise(),
        ),  # three masks with different category
    ],
)
def test_mask_non_max_suppression(
    predictions: np.ndarray,
    masks: np.ndarray,
    iou_threshold: float,
    expected_result: np.ndarray | None,
    exception: AbstractContextManager[object],
) -> None:
    """Keep predictions whose visible masks do not exceed the overlap threshold."""
    with exception:
        result = _mask_non_max_suppression(
            predictions=predictions, masks=masks, iou_threshold=iou_threshold
        )
        assert expected_result is not None
        assert np.array_equal(result, expected_result)


class TestMaskNonMaxSuppression:
    """Keep rows in input order when dense masks overlap."""

    @pytest.mark.parametrize(
        ("suppress", "expected"),
        [
            pytest.param(_mask_non_max_suppression, [True, False], id="hard"),
            pytest.param(
                _mask_soft_non_max_suppression, [0.9, 0.6 * np.exp(-2)], id="soft"
            ),
        ],
    )
    def test_custom_sort_indices_retain_their_indexing_behavior(
        self, suppress: Callable[..., np.ndarray], expected: list[float]
    ) -> None:
        """Index subclasses can support gathering without supporting comparison."""

        class Rows(np.ndarray):
            """Preserve the subclass through sorting and reject equality checks."""

            def __array_function__(
                self, func: Any, types: Any, args: Any, kwargs: Any
            ) -> Any:
                """Reject comparisons of custom indices."""
                if func is np.array_equal:
                    raise TypeError("unsupported comparison")
                return super().__array_function__(func, types, args, kwargs)

        rows = np.array([[0, 0, 6, 4, 0.9, 0], [0, 0, 6, 4, 0.6, 0]])
        masks = np.ones((2, 5, 7), dtype=bool)

        result = suppress(rows.view(Rows), masks)

        np.testing.assert_allclose(np.asarray(result), expected)
        assert result[0] > result[1]

    @pytest.mark.parametrize(
        ("suppress", "scores", "expected", "borrowed"),
        [
            pytest.param(
                _mask_non_max_suppression,
                [0.9, 0.6, 0.3],
                [True, False, True],
                True,
                id="sorted",
            ),
            pytest.param(
                _mask_non_max_suppression,
                [0.3, 0.6, 0.9],
                [False, True, True],
                False,
                id="reversed",
            ),
            pytest.param(
                _mask_non_max_suppression,
                [0.5, 0.5, 0.5],
                [False, True, True],
                False,
                id="equal",
            ),
            pytest.param(
                _mask_soft_non_max_suppression,
                [0.9, 0.6, 0.3],
                [0.9, 0.6 * np.exp(-2), 0.3],
                True,
                id="soft-sorted",
            ),
            pytest.param(
                _mask_soft_non_max_suppression,
                [0.3, 0.6, 0.9],
                [0.3 * np.exp(-2), 0.6, 0.9],
                False,
                id="soft-reversed",
            ),
            pytest.param(
                _mask_soft_non_max_suppression,
                [0.5, 0.5, 0.5],
                [0.5 * np.exp(-2), 0.5, 0.5],
                False,
                id="soft-equal",
            ),
        ],
    )
    def test_only_the_lower_ranked_duplicate_is_suppressed(
        self,
        suppress: Callable[..., np.ndarray],
        scores: list[float],
        expected: list[float],
        borrowed: bool,
    ) -> None:
        """The disjoint mask survives and only the duplicate loses its score."""
        predictions = np.column_stack((np.zeros((3, 4)), scores))
        masks = np.zeros((3, 9, 15), dtype=bool)
        masks[:2, 1:6, 2:7] = True
        masks[2, 4:, 10:] = True
        before = masks.copy()
        with patch.object(
            nms_module, "mask_iou_batch", wraps=mask_iou_batch
        ) as compare:
            result = suppress(predictions, masks)

        np.testing.assert_allclose(result, expected)
        np.testing.assert_array_equal(masks, before)
        assert np.shares_memory(compare.call_args.args[0], masks) is borrowed

    @pytest.mark.parametrize(
        ("suppress", "expected"),
        [
            pytest.param(
                _mask_non_max_suppression, [True, False, True, False], id="hard"
            ),
            pytest.param(
                _mask_soft_non_max_suppression,
                [0.9, 0.8 * np.exp(-2), 0.7, 0.6 * np.exp(-2)],
                id="soft",
            ),
        ],
    )
    def test_sorted_masks_need_less_memory_than_a_reordered_stack(
        self, suppress: Callable[..., np.ndarray], expected: list[float]
    ) -> None:
        """Already ranked masks give identical results without a stack copy."""
        masks = np.zeros((4, 240, 320), dtype=bool)
        masks[:2, 4:40, 7:51] = True
        masks[2:, 91:152, 87:124] = True
        predictions = np.column_stack((np.zeros((4, 4)), [0.9, 0.8, 0.7, 0.6]))

        # Force the original whole-stack gather even for the identity permutation.
        with patch.object(nms_module, "_can_borrow_sorted_masks", return_value=False):
            reference, baseline = peak_traced_bytes(
                lambda: suppress(predictions, masks)
            )

        result, peak = peak_traced_bytes(lambda: suppress(predictions, masks))

        np.testing.assert_array_equal(result, reference)
        np.testing.assert_allclose(result, expected)
        # Skipping one whole stack should save at least half after IoU scratch space.
        assert baseline - peak > masks.nbytes // 2


@pytest.mark.parametrize(
    ("predictions", "masks", "sigma", "expected_result", "exception"),
    [
        pytest.param(
            np.array([[0, 0, 1, 1, 0.8], [0, 0, 1, 1, 0.9]]),
            np.ma.array(np.ones((2, 1, 1), dtype=bool), mask=True),
            0.5,
            np.array([0.8, 0.9]),
            DoesNotRaise(),
            id="fully-masked-scores-unchanged",
        ),
        (
            np.empty((0, 6)),
            np.empty((0, 5, 5)),
            0.1,
            np.array([]),
            DoesNotRaise(),
        ),  # empty predictions and masks
        (
            np.array([[0, 0, 0, 0, 0.8]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.2,
            np.array([0.8]),
            DoesNotRaise(),
        ),  # single mask with no category
        (
            np.array([[0, 0, 0, 0, 0.8, 0]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.99,
            np.array([0.8]),
            DoesNotRaise(),
        ),  # single mask with category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, True, True],
                        [False, False, False, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.8,
            np.array([0.8, 0.9]),
            DoesNotRaise(),
        ),  # two masks non-overlapping with no category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.6,
            np.array([0.5273925, 0.9]),
            DoesNotRaise(),
        ),  # two masks partially overlapping with no category — exact
        # full-resolution IoU (this module no longer resizes masks before
        # computing IoU, matching _mask_non_max_suppression's convention)
        (
            np.array([[0, 0, 0, 0, 0.8, 0], [0, 0, 0, 0, 0.9, 1]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.9,
            np.array([0.8, 0.9]),
            DoesNotRaise(),
        ),  # two masks partially overlapping with different category
        (
            np.array([[0, 0, 0, 0, 0.5]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.0,
            None,
            pytest.raises(ValueError, match="sigma"),
        ),  # sigma at the lower boundary (not > 0) must raise
    ],
)
def test_mask_soft_non_max_suppression(
    predictions: np.ndarray,
    masks: np.ndarray,
    sigma: float,
    expected_result: np.ndarray | None,
    exception: AbstractContextManager[object],
) -> None:
    """Decay scores only for overlapping visible masks in the same class."""
    with exception:
        result = _mask_soft_non_max_suppression(
            predictions=predictions, masks=masks, sigma=sigma
        )
        assert expected_result is not None
        np.testing.assert_almost_equal(result, expected_result, decimal=5)


@pytest.mark.parametrize(
    ("predictions", "masks", "iou_threshold", "expected_result", "exception"),
    [
        (
            np.empty((0, 6)),
            np.empty((0, 5, 5)),
            0.5,
            [],
            DoesNotRaise(),
        ),  # empty predictions and masks
        (
            np.array([[0, 0, 0, 0, 0.8]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.5,
            [[0]],
            DoesNotRaise(),
        ),  # single mask with no category
        (
            np.array([[0, 0, 0, 0, 0.8, 0]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ]
            ),
            0.5,
            [[0]],
            DoesNotRaise(),
        ),  # single mask with category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, False, False],
                        [False, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, True, True],
                        [False, False, False, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.5,
            [[0], [1]],
            DoesNotRaise(),
        ),  # two masks non-overlapping with no category
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.4,
            [[0, 1]],
            DoesNotRaise(),
        ),  # two masks partially overlapping with no category, merge
        (
            np.array([[0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0.9]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.6,
            [[0], [1]],
            DoesNotRaise(),
        ),  # two masks partially overlapping with no category, no merge
        (
            np.array([[0, 0, 0, 0, 0.8, 0], [0, 0, 0, 0, 0.9, 1]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.4,
            [[0], [1]],
            DoesNotRaise(),
        ),  # two masks partially overlapping with different categories
        (
            np.array([[0, 0, 0, 0, 0.8, 0], [0, 0, 0, 0, 0.9, 0]]),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ],
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, False, False, False],
                    ],
                ]
            ),
            0.4,
            [[0, 1]],
            DoesNotRaise(),
        ),  # two masks partially overlapping with same category
    ],
)
def test_mask_non_max_merge(
    predictions: np.ndarray,
    masks: np.ndarray,
    iou_threshold: float,
    expected_result: list[list[int]],
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = mask_non_max_merge(
            predictions=predictions, masks=masks, iou_threshold=iou_threshold
        )
        sorted_result = sorted([sorted(group) for group in result])
        sorted_expected_result = sorted([sorted(group) for group in expected_result])
        assert sorted_result == sorted_expected_result


def test_mask_non_max_merge_uses_exact_iou() -> None:
    """Mask NMM compares masks at full resolution."""
    predictions = np.array(
        [[0, 0, 4, 4, 0.9, 0], [0, 0, 4, 4, 0.8, 0]], dtype=np.float32
    )
    masks = np.zeros((2, 4, 4), dtype=bool)
    masks[0, 0, 0] = True
    masks[0, 0, 1] = True
    masks[1, 0, 0] = True
    masks[1, 1, 0] = True

    result = mask_non_max_merge(
        predictions=predictions,
        masks=masks,
        iou_threshold=0.9,
    )

    assert sorted([sorted(group) for group in result]) == [[0], [1]]


def test_mask_non_max_merge_compact_mask_matches_dense_chained_union() -> None:
    """CompactMask NMM matches dense masks when only the grown union admits a mask.

    Masks 0 and 1 overlap at IoS 1/3. Mask 2 overlaps each of them at IoS 1/6, below the
    threshold, but their union at IoS 1/3.
    """
    predictions = np.array(
        [
            [0, 0, 15, 0, 0.9, 0],
            [0, 0, 15, 0, 0.8, 0],
            [0, 0, 15, 0, 0.7, 0],
        ],
        dtype=np.float32,
    )
    masks = np.zeros((3, 1, 16), dtype=bool)
    masks[0, 0, 0:6] = True
    masks[1, 0, 4:10] = True
    masks[2, 0, [1, 8, 12, 13, 14, 15]] = True
    compact_mask = CompactMask.from_dense(
        masks=masks,
        xyxy=np.array([[0, 0, 15, 0]] * 3, dtype=np.float32),
        image_shape=(1, 16),
    )

    dense_result = mask_non_max_merge(
        predictions=predictions,
        masks=masks,
        iou_threshold=0.3,
        overlap_metric=OverlapMetric.IOS,
    )
    compact_result = mask_non_max_merge(
        predictions=predictions,
        masks=compact_mask,
        iou_threshold=0.3,
        overlap_metric=OverlapMetric.IOS,
    )

    assert sorted([sorted(group) for group in dense_result]) == [[0, 1, 2]]
    assert sorted([sorted(group) for group in compact_result]) == [[0, 1, 2]]


#: Matched-index arrays covering unordered, single-element and int64 selections.
_ABOVE_IDX_CASES = [
    pytest.param(np.array([3, 1, 2]), id="unordered"),
    pytest.param(np.array([2]), id="single-element"),
    pytest.param(np.array([2, 0, 3], dtype=np.int64), id="int64"),
]


def _compact_masks_for_candidate_update() -> CompactMask:
    """Build four compact masks with distinct crops and offsets on an 8x10 image."""
    rectangles = [[0, 0, 4, 3], [2, 1, 7, 5], [6, 4, 10, 8], [1, 5, 3, 8]]
    dense = np.zeros((len(rectangles), 8, 10), dtype=bool)
    for index, (left, top, right, bottom) in enumerate(rectangles):
        dense[index, top:bottom, left:right] = True
    xyxy = np.array([[x1, y1, x2 - 1, y2 - 1] for x1, y1, x2, y2 in rectangles])
    return CompactMask.from_dense(masks=dense, xyxy=xyxy, image_shape=(8, 10))


class TestUpdateMaskCandidate:
    """_update_mask_candidate unions matched compact masks into the candidate."""

    @pytest.mark.parametrize("above_idx", _ABOVE_IDX_CASES)
    def test_union_matches_dense_logical_or(self, above_idx: np.ndarray) -> None:
        """The compact union of matched masks and candidate equals the dense OR."""
        masks = _compact_masks_for_candidate_update()
        candidate = masks[[0]]
        dense_masks = masks.to_dense()
        expected = np.logical_or.reduce(
            np.concatenate([dense_masks[above_idx], dense_masks[[0]]]), axis=0
        )

        result = _update_mask_candidate(masks, candidate, above_idx)

        assert isinstance(result, CompactMask)
        np.testing.assert_array_equal(result.to_dense()[0], expected)

    @pytest.mark.parametrize("above_idx", _ABOVE_IDX_CASES)
    def test_leaves_read_only_inputs_unchanged_and_unshared(
        self, above_idx: np.ndarray
    ) -> None:
        """Read-only source RLEs are not written to, nor shared with the result."""
        masks = _compact_masks_for_candidate_update()
        candidate = masks[[0]]
        for rle in masks._rles:
            rle.flags.writeable = False
        rles_before = [rle.copy() for rle in masks._rles]
        crop_shapes_before = masks._crop_shapes.copy()
        offsets_before = masks._offsets.copy()

        result = _update_mask_candidate(masks, candidate, above_idx)

        assert isinstance(result, CompactMask)
        for rle, rle_before in zip(masks._rles, rles_before):
            np.testing.assert_array_equal(rle, rle_before)
            assert not rle.flags.writeable
        np.testing.assert_array_equal(masks._crop_shapes, crop_shapes_before)
        np.testing.assert_array_equal(masks._offsets, offsets_before)
        assert not any(
            np.shares_memory(result_rle, rle)
            for result_rle in result._rles
            for rle in masks._rles
        )

    @pytest.mark.parametrize("above_idx", _ABOVE_IDX_CASES)
    @patch.object(nms_module, "_compact_mask_union", wraps=_compact_mask_union)
    def test_borrows_matched_rle_buffers_instead_of_copying(
        self, union_spy: Mock, above_idx: np.ndarray
    ) -> None:
        """The union receives the very RLE arrays of the matched masks, uncopied."""
        masks = _compact_masks_for_candidate_update()
        candidate = masks[[0]]

        _update_mask_candidate(masks, candidate, above_idx)

        union_spy.assert_called_once()
        matched, passed_candidate = union_spy.call_args.args[0]
        assert passed_candidate is candidate
        assert len(matched._rles) == len(above_idx)
        for borrowed, index in zip(matched._rles, above_idx):
            assert borrowed is masks._rles[int(index)]


# ---------------------------------------------------------------------------
# box_non_max_merge
# ---------------------------------------------------------------------------


def _compact_rectangles(
    rectangles: list[list[int]], image_shape: tuple[int, int], padding: int = 0
) -> CompactMask:
    """Build compact masks of solid `[x1, y1, x2, y2]` pixel rectangles.

    Each crop is its rectangle, widened by `padding` background pixels on every side
    that stays inside the image.
    """
    height, width = image_shape
    crops, offsets = [], []
    for left, top, right, bottom in rectangles:
        x_start, y_start = max(left - padding, 0), max(top - padding, 0)
        x_stop, y_stop = min(right + padding, width), min(bottom + padding, height)
        crop = np.zeros((y_stop - y_start, x_stop - x_start), dtype=bool)
        crop[top - y_start : bottom - y_start, left - x_start : right - x_start] = True
        crops.append(crop)
        offsets.append([x_start, y_start])
    return CompactMask.from_crops(crops, np.array(offsets), image_shape)


def _descending_scores(count: int) -> np.ndarray:
    """Predictions whose confidence falls with the index; their boxes are not read."""
    predictions = np.zeros((count, 5))
    predictions[:, 4] = np.linspace(0.9, 0.5, count)
    return predictions


def _crowded_scene(seed: int) -> tuple[np.ndarray, CompactMask]:
    """Build overlapping random rectangles with tied scores, some of them copies.

    Returns:
        Predictions of shape `(n, 5)` and the compact masks of their rectangles on
        a 26x26 image. The first half of the rectangles appears twice.
    """
    rng = np.random.default_rng(seed)
    count = int(rng.integers(2, 12))
    corners = rng.integers(0, 18, size=(count, 2))
    sizes = rng.integers(1, 8, size=(count, 2))
    rectangles = np.column_stack([corners, corners + sizes]).tolist()
    # Exact copies merge at every threshold.
    rectangles += rectangles[: count // 2]
    masks = _compact_rectangles(rectangles, (26, 26), int(rng.integers(0, 3)))
    predictions = _descending_scores(len(rectangles))
    predictions[:, 4] = np.round(rng.random(len(rectangles)), 1)
    return predictions, masks


def test_borrow_compact_masks_shares_run_lengths() -> None:
    """Borrowed masks are the selected rows, backed by the same run-length arrays."""
    masks = _compact_rectangles([[0, 0, 2, 2], [3, 3, 6, 6], [1, 1, 4, 4]], (8, 8))

    result = _borrow_compact_masks(masks, np.array([2, 0]))

    np.testing.assert_array_equal(result.to_dense(), masks.to_dense()[[2, 0]])
    assert result._rles[0] is masks._rles[2]
    assert result._rles[1] is masks._rles[0]


class TestCropCache:
    """Decoded crops are kept only while they fit the pixel budget."""

    def test_borrow_decodes_once_within_limit(self) -> None:
        """A borrowed crop is decoded again only when it did not fit the budget.

        The crops have four, nine and four pixels and the budget is eight, so the second
        one is never kept.
        """
        masks = _compact_rectangles([[0, 0, 2, 2], [3, 3, 6, 6], [1, 1, 3, 3]], (8, 8))

        with patch.object(
            CompactMask, "crop", autospec=True, side_effect=CompactMask.crop
        ) as crop_spy:
            cache = _CropCache(masks, limit=8)
            first = cache.borrow(0)
            again = cache.borrow(0)
            cache.borrow(1)
            cache.borrow(1)
            cache.borrow(2)

        assert again is first
        assert crop_spy.call_count == 4
        assert sorted(cache.crops) == [0, 2]
        assert cache.pixels == 8
        np.testing.assert_array_equal(first, np.ones((2, 2), dtype=bool))

    def test_take_and_drop_free_the_budget(self) -> None:
        """A crop that leaves the cache gives its pixels back, kept or not."""
        masks = _compact_rectangles([[0, 0, 2, 2], [3, 3, 6, 6], [1, 1, 3, 3]], (8, 8))
        cache = _CropCache(masks, limit=8)
        kept = cache.borrow(0)
        cache.borrow(2)

        assert cache.take(0) is kept
        assert cache.pixels == 4
        cache.drop(2)
        cache.drop(2)
        assert cache.pixels == 0
        assert cache.crops == {}
        np.testing.assert_array_equal(cache.take(1), np.ones((3, 3), dtype=bool))
        assert cache.pixels == 0


@pytest.mark.parametrize(
    ("limit", "box", "expected"),
    [
        pytest.param(4, (3, 3, 4, 4), [0], id="skips-the-rank-that-cannot-join"),
        pytest.param(4, (4, 4, 5, 5), [1], id="meets-in-one-pixel"),
        pytest.param(1, (4, 4, 5, 5), [], id="below-the-limit-only"),
        pytest.param(4, (0, 0, 9, 9), [0, 1, 3], id="every-joinable-rank"),
        pytest.param(4, (4, 0, 4, 9), [], id="between-the-boxes"),
    ],
)
def test_ranks_near_box(
    limit: int, box: tuple[int, int, int, int], expected: list[int]
) -> None:
    """Only joinable ranks below the limit whose crop boxes meet the box are found.

    The crop boxes are `[0, 0, 3, 3]`, `[5, 5, 8, 8]`, `[2, 2, 6, 6]` and the pixel `[9,
    9, 9, 9]`, with inclusive edges. The third one cannot join.
    """
    lefts = tops = np.array([0, 5, 2, 9])
    rights = bottoms = np.array([3, 8, 6, 9])
    joinable = np.array([True, True, False, True])

    result = _ranks_near_box(joinable, (lefts, tops, rights, bottoms), limit, box)

    assert result == expected


@pytest.mark.parametrize(
    ("other_box", "other_pixels", "needed", "is_iou", "expected"),
    [
        pytest.param((5, 5, 14, 14), 100, 0.1, True, (5, 10, 5, 10), id="iou-in-reach"),
        pytest.param((5, 5, 14, 14), 100, 0.5, True, None, id="iou-out-of-reach"),
        pytest.param(
            (8, 8, 9, 9), 4, 0.5, False, (8, 10, 8, 10), id="ios-small-inside"
        ),
        pytest.param((8, 8, 9, 9), 4, 0.5, True, None, id="iou-inside"),
        pytest.param((9, 9, 12, 12), 16, 0.0, True, (9, 10, 9, 10), id="one-pixel"),
        pytest.param((5, 5, 14, 14), 0, 0.0, True, None, id="no-pixels"),
    ],
)
def test_mergeable_window(
    other_box: tuple[int, int, int, int],
    other_pixels: int,
    needed: float,
    is_iou: bool,
    expected: tuple[int, int, int, int] | None,
) -> None:
    """A pair is ruled out when its boxes and pixel counts cap the overlap too low.

    The first mask fills the box `[0, 0, 9, 9]` with 100 pixels. The overlap is at most
    the shared window, or the smaller mask, over the union for IoU and over the smaller
    mask for IoS.
    """
    window = _mergeable_window(
        (0, 0, 9, 9), 100, other_box, other_pixels, needed, is_iou
    )

    assert window == expected


def test_grow_group_on_encoded_masks_marks_the_ranks_that_join() -> None:
    """Masks that reach the encoded union join the group and are marked.

    Four strips, the best one first. The second overlaps the first, the third only their
    union, and the fourth nothing.
    """
    masks = _compact_rectangles(
        [[0, 0, 4, 4], [2, 0, 6, 4], [5, 0, 8, 4], [10, 0, 12, 4]], (4, 12)
    )
    order = np.array([3, 2, 1, 0])
    edges = tuple(masks.bbox_xyxy[order].T)
    group = [0]
    grouped = np.zeros(4, dtype=bool)
    joinable = np.ones(4, dtype=bool)

    _grow_group_on_encoded_masks(
        masks, order, 3, group, grouped, joinable, edges, 0.1, OverlapMetric.IOU
    )

    assert group == [0, 1, 2]
    assert grouped.tolist() == [False, True, True, False]
    assert joinable.tolist() == [True, False, False, True]


class TestGroupOverlappingCompactMasks:
    """Compact masks are grouped as by the union-candidate route, with less work."""

    @pytest.mark.parametrize(
        "overlap_metric",
        [
            pytest.param(OverlapMetric.IOU, id="iou"),
            pytest.param(OverlapMetric.IOS, id="ios"),
        ],
    )
    @pytest.mark.parametrize("iou_threshold", [0.0, 0.3, 0.5, 1.0])
    @pytest.mark.parametrize(
        ("cache_pixels", "canvas_pixels"),
        [
            pytest.param(16 * 1024 * 1024, 16 * 1024 * 1024, id="default-limits"),
            pytest.param(0, 16 * 1024 * 1024, id="no-crop-cache"),
            pytest.param(40, 16 * 1024 * 1024, id="small-crop-cache"),
            pytest.param(16 * 1024 * 1024, 0, id="no-union-canvas"),
            pytest.param(40, 60, id="small-cache-and-canvas"),
        ],
    )
    @pytest.mark.parametrize("seed", range(8))
    def test_random_scene_matches_union_candidate_route(
        self,
        overlap_metric: OverlapMetric,
        iou_threshold: float,
        cache_pixels: int,
        canvas_pixels: int,
        seed: int,
    ) -> None:
        """A random crowded scene gives the groups of the union-candidate route."""
        predictions, masks = _crowded_scene(seed)
        expected = nms_module._greedy_nmm_via_mask_candidate(
            predictions, masks, iou_threshold, overlap_metric
        )

        with (
            patch.object(nms_module, "_COMPACT_NMM_CROP_CACHE_PIXELS", cache_pixels),
            patch.object(nms_module, "_COMPACT_NMM_CANVAS_PIXELS", canvas_pixels),
        ):
            result = _group_overlapping_compact_masks(
                predictions, masks, iou_threshold, overlap_metric
            )

        assert result == expected
        assert len(result) < len(masks)

    @pytest.mark.parametrize("seed", range(8))
    def test_public_merge_matches_dense_masks_per_class(self, seed: int) -> None:
        """Compact masks are grouped per class like their dense copies.

        The groups come from
        :func:`~supervision.detection.overlap.nms.mask_non_max_merge`.
        """
        predictions, masks = _crowded_scene(seed)
        predictions = np.column_stack([predictions, np.arange(len(masks)) % 2])
        expected = mask_non_max_merge(predictions, masks.to_dense(), iou_threshold=0.3)

        result = mask_non_max_merge(predictions, masks, iou_threshold=0.3)

        assert result == expected

    @pytest.mark.parametrize(
        ("rectangles", "iou_threshold"),
        [
            pytest.param(
                [[0, 0, 10, 10], [20, 0, 30, 10], [0, 20, 10, 30]],
                0.0,
                id="separate-boxes",
            ),
            pytest.param(
                [[0, 0, 10, 10], [9, 0, 19, 10], [18, 0, 28, 10]],
                0.5,
                id="shared-strip-below-threshold",
            ),
        ],
    )
    def test_decodes_no_crop_when_boxes_rule_out_a_merge(
        self, rectangles: list[list[int]], iou_threshold: float
    ) -> None:
        """Masks that cannot merge by their crop boxes alone are never decoded."""
        masks = _compact_rectangles(rectangles, (32, 32))

        with patch.object(CompactMask, "crop", autospec=True) as crop_spy:
            result = _group_overlapping_compact_masks(
                _descending_scores(len(rectangles)), masks, iou_threshold
            )

        assert result == [[0], [1], [2]]
        crop_spy.assert_not_called()

    @pytest.mark.parametrize(
        ("cache_pixels", "expected_decodes"),
        [
            pytest.param(16 * 1024 * 1024, 4, id="cached-once-each"),
            pytest.param(0, 9, id="no-cache-decodes-per-use"),
        ],
    )
    def test_decodes_each_crop_once_within_cache_limit(
        self, cache_pixels: int, expected_decodes: int
    ) -> None:
        """A crop compared in several rounds is decoded once while the cache has room.

        Mask 1 joins mask 0, mask 2 joins only their union, and mask 3 is compared with
        every union without sharing a pixel.
        """
        masks = np.zeros((4, 1, 16), dtype=bool)
        masks[0, 0, 0:6] = True
        masks[1, 0, 4:10] = True
        masks[2, 0, [1, 8, 12, 13, 14, 15]] = True
        masks[3, 0, [10, 11]] = True
        compact_mask = CompactMask.from_dense(
            masks=masks,
            xyxy=np.array([[0, 0, 15, 0]] * 4, dtype=np.float32),
            image_shape=(1, 16),
        )

        with (
            patch.object(nms_module, "_COMPACT_NMM_CROP_CACHE_PIXELS", cache_pixels),
            patch.object(
                CompactMask, "crop", autospec=True, side_effect=CompactMask.crop
            ) as crop_spy,
        ):
            result = _group_overlapping_compact_masks(
                _descending_scores(4), compact_mask, 0.3, OverlapMetric.IOS
            )

        assert result == [[0, 1, 2], [3]]
        assert crop_spy.call_count == expected_decodes

    @pytest.mark.parametrize(
        ("canvas_pixels", "encoded_unions"),
        [
            pytest.param(100, 0, id="fits-canvas"),
            pytest.param(99, 2, id="wider-than-canvas"),
        ],
    )
    def test_union_wider_than_canvas_limit_stays_encoded(
        self, canvas_pixels: int, encoded_unions: int
    ) -> None:
        """A group whose boxes outgrow the canvas limit keeps merging on encoded masks.

        A row and a column of ten pixels cross in one pixel, so their boxes span a
        square of ten by ten pixels. Mask 2 touches only the column and mask 3 nothing.
        """
        masks = _compact_rectangles(
            [[0, 5, 10, 6], [5, 0, 6, 10], [5, 8, 7, 10], [0, 0, 2, 2]], (10, 10)
        )

        with (
            patch.object(nms_module, "_COMPACT_NMM_CANVAS_PIXELS", canvas_pixels),
            patch.object(
                nms_module, "_compact_mask_union", wraps=_compact_mask_union
            ) as union_spy,
        ):
            result = _group_overlapping_compact_masks(_descending_scores(4), masks, 0.0)

        assert result == [[0, 1, 2], [3]]
        assert union_spy.call_count == encoded_unions

    @pytest.mark.parametrize(
        ("canvas_pixels", "encoded_unions"),
        [
            pytest.param(100, 0, id="fits-canvas"),
            pytest.param(99, 2, id="best-mask-box-over-limit"),
        ],
    )
    def test_union_in_box_over_canvas_limit_stays_encoded(
        self, canvas_pixels: int, encoded_unions: int
    ) -> None:
        """A group whose first box is over the canvas limit merges on encoded masks.

        The best mask is the top and the bottom row of a ten by ten image, so its box is
        the whole image and no later mask can make it grow. Mask 1 hangs from the top
        row and joins it. Mask 2 touches only mask 1, so it joins their union, and mask
        3 touches nothing.
        """
        dense = np.zeros((4, 10, 10), dtype=bool)
        dense[0, [0, 9], :] = True
        dense[1, 0:5, 5] = True
        dense[2, 4:6, 5:7] = True
        dense[3, 7, 2] = True
        boxes = np.array(
            [[0, 0, 9, 9], [5, 0, 5, 4], [5, 4, 6, 5], [2, 7, 2, 7]], dtype=np.float32
        )
        masks = CompactMask.from_dense(masks=dense, xyxy=boxes, image_shape=(10, 10))
        predictions = _descending_scores(4)

        with (
            patch.object(nms_module, "_COMPACT_NMM_CANVAS_PIXELS", canvas_pixels),
            patch.object(
                nms_module, "_compact_mask_union", wraps=_compact_mask_union
            ) as union_spy,
        ):
            result = _group_overlapping_compact_masks(predictions, masks, 0.0)

        assert result == [[0, 1, 2], [3]]
        assert result == nms_module._greedy_nmm_via_mask_candidate(
            predictions, masks, 0.0
        )
        assert union_spy.call_count == encoded_unions

    @pytest.mark.parametrize(
        ("iou_threshold", "expected"),
        [
            pytest.param(1 / 3, [[0, 1]], id="exact-ratio"),
            pytest.param(0.33333334, [[0, 1]], id="between-exact-and-float32-ratio"),
            pytest.param(0.33333337, [[0], [1]], id="above-float32-ratio"),
        ],
    )
    def test_window_bound_follows_float32_overlap(
        self, iou_threshold: float, expected: list[list[int]]
    ) -> None:
        """A pair is skipped by its shared window only when rounding cannot merge it.

        Two solid 4-by-2 rectangles share the whole window of their boxes: four of
        twelve pixels. In float32 that overlap rounds up to 0.33333334326.
        """
        masks = _compact_rectangles([[0, 0, 4, 2], [2, 0, 6, 2]], (2, 6))
        predictions = _descending_scores(2)

        result = _group_overlapping_compact_masks(predictions, masks, iou_threshold)

        assert result == expected
        assert result == nms_module._greedy_nmm_via_mask_candidate(
            predictions, masks, iou_threshold
        )

    def test_masks_without_pixels_stay_alone(self) -> None:
        """An all-background crop and a zero-size crop never join a group."""
        solid = _compact_rectangles([[0, 0, 4, 4], [0, 0, 4, 4]], (8, 8))
        background = CompactMask.from_crops(
            [np.zeros((4, 4), dtype=bool)], np.array([[0, 0]]), (8, 8)
        )
        zero_size = CompactMask(
            rles=[np.array([0], dtype=np.int32)],
            crop_shapes=np.array([[0, 3]], dtype=np.int32),
            offsets=np.array([[1, 1]], dtype=np.int32),
            image_shape=(8, 8),
        )
        masks = CompactMask.merge([solid, background, zero_size])

        result = _group_overlapping_compact_masks(_descending_scores(4), masks, 0.0)

        assert result == [[0, 1], [2], [3]]

    @pytest.mark.parametrize(
        ("count", "exception"),
        [
            pytest.param(1, DoesNotRaise(), id="single-mask"),
            pytest.param(
                2, pytest.raises(ValueError, match="Invalid value"), id="pair"
            ),
        ],
    )
    def test_metric_is_read_once_two_masks_are_compared(
        self, count: int, exception: AbstractContextManager[Any]
    ) -> None:
        """An unknown metric name raises only when two masks have to be compared."""
        masks = _compact_rectangles([[0, 0, 4, 4]] * count, (8, 8))

        with exception:
            result = _group_overlapping_compact_masks(
                _descending_scores(count), masks, 0.5, "overlap"
            )
            assert result == [[0]]

    def test_metric_name_is_accepted(self) -> None:
        """The metric may be given by its case-insensitive name."""
        masks = _compact_rectangles([[0, 0, 4, 4], [0, 0, 2, 2]], (8, 8))

        result = _group_overlapping_compact_masks(
            _descending_scores(2), masks, 0.9, "ios"
        )

        assert result == [[0, 1]]


class TestBoxNonMaxMerge:
    """box_non_max_merge groups overlapping boxes into clusters."""

    def test_disjoint_boxes_share_overlap_calls(self) -> None:
        """Compute several winner rows together while preserving score order."""
        boxes = np.arange(32, dtype=np.float64).reshape(8, 4)
        scores = np.arange(8, dtype=np.float64)

        with (
            np.errstate(under="ignore"),
            patch.object(nms_module, "box_iou_batch", wraps=box_iou_batch) as overlap,
        ):
            groups = nms_module._group_overlapping_box_arrays(boxes, scores)

        assert groups == [[i] for i in reversed(range(8))]
        assert overlap.call_count == 1
        assert overlap.call_args.args[0].shape == (7, 4)

    def test_empty_input_returns_empty_list(self) -> None:
        """An empty predictions array produces no merge groups."""
        predictions = np.empty((0, 5), dtype=np.float32)
        result = box_non_max_merge(predictions, iou_threshold=0.5)
        assert result == []

    def test_large_boxes_do_not_overflow_on_unused_diagonal(self) -> None:
        """A large box with finite pairwise unions never needs its self-IoU."""
        predictions = np.array(
            [[0, 0, 1, 1, 0.9], [0, 0, 1e154, 1e154, 0.8], [2, 2, 3, 3, 0.7]]
        )

        with np.errstate(over="raise"):
            groups = box_non_max_merge(predictions, iou_threshold=0.5)

        assert groups == [[0], [1], [2]]

    def test_consumed_box_cannot_trigger_underflow(self) -> None:
        """A discarded box has a tiny intersection with the last box."""
        side = 1e-150
        larger = np.nextafter(side, np.inf)
        predictions = np.array(
            [
                [0, 0, side, side, 0.9],
                [0, 0, larger, larger, 0.8],
                [side, side, 2 * side, 2 * side, 0.7],
            ]
        )

        with np.errstate(under="raise"):
            groups = box_non_max_merge(predictions, iou_threshold=0.5)

        assert groups == [[0, 1], [2]]

    @pytest.mark.parametrize("metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    def test_consumed_boxes_cannot_link_groups(self, metric: OverlapMetric) -> None:
        """A lower-ranked duplicate cannot expand the winner across a block boundary."""
        left = np.arange(70, dtype=np.float64) * 20
        left[[31, 33]] = left[1]
        left[[32, 65, 68]] = [3, 0, 6]
        scores = np.linspace(1.0, 0.1, len(left))
        predictions = np.column_stack(
            (left, np.zeros_like(left), left + 10, np.full_like(left, 10), scores)
        )

        groups = box_non_max_merge(
            predictions, iou_threshold=0.5, overlap_metric=metric
        )

        assert groups == [
            [0, 32, 65],
            [1, 31, 33],
            *[[i] for i in range(2, 70) if i not in (31, 32, 33, 65)],
        ]

    @pytest.mark.parametrize(
        ("rows", "iou_threshold", "expected_sizes"),
        [
            pytest.param(
                [[0, 0, 10, 10, 0.9], [20, 20, 30, 30, 0.8], [50, 50, 60, 60, 0.7]],
                0.5,
                [1, 1, 1],
                id="non-overlapping-boxes-stay-singletons",
            ),
            pytest.param(
                [[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.8], [0, 0, 10, 10, 0.7]],
                0.5,
                [3],
                id="identical-boxes-merge-into-one-group",
            ),
            pytest.param(
                [
                    [0, 0, 10, 10, 0.9],
                    [1, 1, 11, 11, 0.85],
                    [50, 50, 60, 60, 0.8],
                    [51, 51, 61, 61, 0.75],
                ],
                0.3,
                [2, 2],
                id="two-distinct-clusters",
            ),
            pytest.param(
                [[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 1]],
                0.5,
                [1, 1],
                id="different-class-ids-stay-separate",
            ),
            pytest.param(
                [[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]],
                0.5,
                [2],
                id="same-class-id-merges",
            ),
        ],
    )
    def test_groups_boxes_by_overlap_and_class(
        self,
        rows: list[list[float]],
        iou_threshold: float,
        expected_sizes: list[int],
    ) -> None:
        """Only overlapping boxes of one class share a merge group."""
        predictions = np.array(rows, dtype=np.float32)

        result = box_non_max_merge(predictions, iou_threshold=iou_threshold)

        assert sorted(len(group) for group in result) == expected_sizes


def _disjoint_tied_boxes() -> np.ndarray:
    """Build twenty disjoint equal-score boxes of one class, right to left."""
    x_min = np.arange(20)[::-1] * 20.0
    return np.column_stack(
        [
            x_min,
            np.zeros(20),
            x_min + 10.0,
            np.full(20, 10.0),
            np.full(20, 0.5),
            np.zeros(20),
        ]
    )


class TestBoxWeightedBoxFusion:
    """_box_weighted_box_fusion fuses overlapping boxes into confidence-weighted
    ones."""

    def test_fuses_overlap_just_above_threshold(self) -> None:
        """Fuse boxes whose float64 overlap rounds down to the threshold in float32."""
        predictions = np.array(
            [[0, 0, 100, 100, 0.9, 0], [0, 0, 100, 50.000002, 0.8, 0]],
            dtype=np.float64,
        )

        result = _box_weighted_box_fusion(predictions)

        assert result.shape == (1, 6)

    def test_keeps_identical_boxes_with_large_coordinates_in_one_cluster(self) -> None:
        """Fuse identical boxes at a huge coordinate origin into a single cluster.

        Averaging absolute coordinates of 1e16 loses low bits, which would shift the
        fused box away from its identical members and split the cluster.
        """
        predictions = np.array(
            [
                [1e16, 0, 1e16 + 2, 2, 0.9, 0],
                [1e16, 0, 1e16 + 2, 2, 0.8, 0],
                [1e16, 0, 1e16 + 2, 2, 0.7, 0],
            ],
            dtype=np.float64,
        )

        result = _box_weighted_box_fusion(predictions)

        assert result.shape == (1, 6)
        assert np.allclose(result[0, 4], 0.8)

    @pytest.mark.parametrize(
        ("overlap_metric", "expected_result"),
        [
            pytest.param(
                OverlapMetric.IOU,
                [[0.0, 0.0, 10.0, 10.0, 0.9], [2.0, 2.0, 8.0, 8.0, 0.6]],
                id="iou-keeps-contained-box-separate",
            ),
            pytest.param(
                OverlapMetric.IOS,
                [[0.8, 0.8, 9.2, 9.2, 0.75]],
                id="ios-fuses-contained-box",
            ),
        ],
    )
    def test_overlap_metric_controls_fusion_of_contained_box(
        self, overlap_metric: OverlapMetric, expected_result: list[list[float]]
    ) -> None:
        """A contained box fuses under IOS but stays separate under IOU."""
        predictions = np.array([[0.0, 0.0, 10.0, 10.0, 0.9], [2.0, 2.0, 8.0, 8.0, 0.6]])

        result = _box_weighted_box_fusion(
            predictions, iou_threshold=0.5, overlap_metric=overlap_metric
        )

        assert result.shape == np.shape(expected_result)
        np.testing.assert_allclose(result, expected_result)

    @pytest.mark.parametrize(
        ("iou_threshold", "second_box", "expected_result"),
        [
            pytest.param(
                0.0,
                [20.0, 0.0, 30.0, 10.0, 0.6],
                [[0.0, 0.0, 10.0, 10.0, 0.9], [20.0, 0.0, 30.0, 10.0, 0.6]],
                id="zero-threshold-keeps-disjoint-boxes",
            ),
            pytest.param(
                0.0,
                [10.0, 0.0, 20.0, 10.0, 0.6],
                [[0.0, 0.0, 10.0, 10.0, 0.9], [10.0, 0.0, 20.0, 10.0, 0.6]],
                id="zero-threshold-keeps-touching-boxes",
            ),
            pytest.param(
                0.0,
                [2.0, 2.0, 8.0, 8.0, 0.6],
                [[0.8, 0.8, 9.2, 9.2, 0.75]],
                id="zero-threshold-fuses-positive-overlap",
            ),
            pytest.param(
                1.0,
                [0.0, 0.0, 10.0, 10.0, 0.6],
                [[0.0, 0.0, 10.0, 10.0, 0.9], [0.0, 0.0, 10.0, 10.0, 0.6]],
                id="unit-threshold-keeps-identical-boxes",
            ),
        ],
    )
    def test_threshold_endpoints_require_strictly_greater_overlap(
        self,
        iou_threshold: float,
        second_box: list[float],
        expected_result: list[list[float]],
    ) -> None:
        """Endpoint thresholds accept only overlaps strictly above the threshold."""
        predictions = np.array([[0.0, 0.0, 10.0, 10.0, 0.9], second_box])

        result = _box_weighted_box_fusion(predictions, iou_threshold=iou_threshold)

        assert result.shape == np.shape(expected_result)
        np.testing.assert_allclose(result, expected_result)

    @pytest.mark.parametrize(
        ("predictions", "iou_threshold", "expected_result"),
        [
            pytest.param(
                np.empty(shape=(0, 6)),
                0.5,
                np.empty(shape=(0, 6)),
                id="empty-input-preserves-shape",
            ),
            pytest.param(
                np.array([[10.0, 10.0, 40.0, 40.0, 0.8, 0.0]]),
                0.5,
                np.array([[10.0, 10.0, 40.0, 40.0, 0.8, 0.0]]),
                id="single-box-returned-unchanged",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
                    ]
                ),
                0.5,
                np.array([[0.8 / 1.7, 0.8 / 1.7, 17.8 / 1.7, 17.8 / 1.7, 0.85, 0.0]]),
                id="two-overlapping-same-class-confidence-weighted-fuse",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 5.0, 5.0, 0.7, 0.0],
                        [100.0, 100.0, 110.0, 110.0, 0.9, 1.0],
                    ]
                ),
                0.5,
                np.array(
                    [
                        [100.0, 100.0, 110.0, 110.0, 0.9, 1.0],
                        [0.0, 0.0, 5.0, 5.0, 0.7, 0.0],
                    ]
                ),
                id="non-overlapping-kept-and-ordered-by-score",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 10.0, 0.8, 1.0],
                    ]
                ),
                0.5,
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 10.0, 0.8, 1.0],
                    ]
                ),
                id="same-box-different-class-not-fused",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9],
                        [1.0, 1.0, 11.0, 11.0, 0.8],
                    ]
                ),
                0.5,
                np.array([[0.8 / 1.7, 0.8 / 1.7, 17.8 / 1.7, 17.8 / 1.7, 0.85]]),
                id="no-class-column-fuses-and-keeps-five-columns",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [3.0, 0.0, 13.0, 10.0, 0.8, 0.0],
                        [4.0, 0.0, 14.0, 10.0, 0.7, 0.0],
                    ]
                ),
                0.5,
                np.array([[5.2 / 2.4, 0.0, 29.2 / 2.4, 10.0, 0.8, 0.0]]),
                id="three-box-chain-joins-drifted-fused-box",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.95, 0.0],
                        [3.0, 0.0, 13.0, 10.0, 0.9, 0.0],
                        [4.5, 0.0, 14.5, 10.0, 0.8, 0.0],
                    ]
                ),
                0.5,
                np.array([[6.3 / 2.65, 0.0, 32.8 / 2.65, 10.0, 2.65 / 3, 0.0]]),
                id="three-box-chain-missing-seed-joins-fused-box",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [6.0, 0.0, 16.0, 10.0, 0.8, 0.0],
                        [4.0, 0.0, 14.0, 10.0, 0.7, 0.0],
                    ]
                ),
                0.3,
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [7.6 / 1.5, 0.0, 22.6 / 1.5, 10.0, 0.75, 0.0],
                    ]
                ),
                id="box-joins-best-overlapping-cluster-not-first",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 5.0, 0.8, 0.0],
                    ]
                ),
                0.5,
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 5.0, 0.8, 0.0],
                    ]
                ),
                id="overlap-equal-to-threshold-keeps-boxes-apart",
            ),
            # A zero-confidence box is accepted and joins without moving the cluster.
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.8, 0.0],
                        [1.0, 1.0, 11.0, 11.0, 0.0, 0.0],
                    ]
                ),
                0.5,
                np.array([[0.0, 0.0, 10.0, 10.0, 0.4, 0.0]]),
                id="zero-confidence-box-adds-no-weight",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
                    ],
                    dtype=np.float32,
                ),
                0.5,
                np.array([[0.8 / 1.7, 0.8 / 1.7, 17.8 / 1.7, 17.8 / 1.7, 0.85, 0.0]]),
                id="float32-input-fuses-to-weighted-box-and-mean-score",
            ),
        ],
    )
    def test_fuses_same_class_boxes_and_preserves_other_predictions(
        self,
        predictions: np.ndarray,
        iou_threshold: float,
        expected_result: np.ndarray,
    ) -> None:
        """WBF fuses overlapping same-class boxes by confidence-weighted averaging."""
        result = _box_weighted_box_fusion(
            predictions=predictions, iou_threshold=iou_threshold
        )

        assert result.shape == expected_result.shape
        assert np.allclose(result, expected_result)

    def test_zero_scores_use_uniform_average(self) -> None:
        """All-zero confidences fuse via a plain coordinate average."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.0, 0.0],
                [1.0, 1.0, 11.0, 11.0, 0.0, 0.0],
            ]
        )

        result = _box_weighted_box_fusion(predictions, iou_threshold=0.5)

        assert result.shape == (1, 6)
        assert np.allclose(result[0, :4], [0.5, 0.5, 10.5, 10.5])

    def test_pulls_toward_higher_confidence_box(self) -> None:
        """The fused box lies closer to its higher-confidence member."""
        high_box = np.array([0.0, 0.0, 10.0, 10.0])
        low_box = np.array([4.0, 4.0, 14.0, 14.0])
        predictions = np.array(
            [
                [*high_box, 0.95, 0.0],
                [*low_box, 0.55, 0.0],
            ]
        )

        fused_box = _box_weighted_box_fusion(predictions, iou_threshold=0.2)[0, :4]

        assert np.all(np.abs(fused_box - high_box) < np.abs(fused_box - low_box))

    @pytest.mark.parametrize(
        "num_models", [2, pytest.param(np.int64(2), id="numpy-integer")]
    )
    def test_num_models_demotes_box_missed_by_other_models(
        self, num_models: int
    ) -> None:
        """A box seen by one of two models is halved; a box both models saw is not."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [50.0, 50.0, 60.0, 60.0, 0.9, 0.0],
                [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
            ]
        )
        result = _box_weighted_box_fusion(
            predictions, iou_threshold=0.5, num_models=num_models
        )
        assert np.allclose(result[:, 4], [0.85, 0.45])

    def test_cluster_larger_than_num_models_keeps_mean_score(self) -> None:
        """A cluster with more boxes than models keeps its plain mean confidence."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
                [0.0, 1.0, 10.0, 11.0, 0.7, 0.0],
            ]
        )
        result = _box_weighted_box_fusion(predictions, iou_threshold=0.5, num_models=2)
        assert np.allclose(result[:, 4], [0.8])

    @pytest.mark.parametrize("num_models", [None, 1])
    def test_single_model_count_keeps_unscaled_confidence(
        self, num_models: int | None
    ) -> None:
        """Setting num_models to 1 gives the same output as leaving it unset."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
                [50.0, 50.0, 60.0, 60.0, 0.6, 0.0],
                [0.0, 0.0, 10.0, 10.0, 0.7, 1.0],
            ]
        )
        expected = np.array(
            [
                [0.8 / 1.7, 0.8 / 1.7, 17.8 / 1.7, 17.8 / 1.7, 0.85, 0.0],
                [0.0, 0.0, 10.0, 10.0, 0.7, 1.0],
                [50.0, 50.0, 60.0, 60.0, 0.6, 0.0],
            ]
        )

        result = _box_weighted_box_fusion(
            predictions, iou_threshold=0.5, num_models=num_models
        )

        assert result.shape == expected.shape
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize("num_models", [0, -1, 2.0, True])
    def test_rejects_num_models_is_not_positive_integer(self, num_models: int) -> None:
        """A zero, negative, float or bool model count raises even for empty input."""
        predictions = np.empty((0, 6))
        with pytest.raises(ValueError, match="num_models must be a positive integer"):
            _box_weighted_box_fusion(predictions, num_models=num_models)

    @pytest.mark.parametrize(
        ("predictions", "expected_result"),
        [
            # Equal-score boxes of different classes come back in ascending class id.
            pytest.param(
                np.array(
                    [
                        [40.0, 0.0, 50.0, 10.0, 0.5, 2.0],
                        [0.0, 0.0, 10.0, 10.0, 0.5, 0.0],
                        [20.0, 0.0, 30.0, 10.0, 0.5, 1.0],
                    ]
                ),
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.5, 0.0],
                        [20.0, 0.0, 30.0, 10.0, 0.5, 1.0],
                        [40.0, 0.0, 50.0, 10.0, 0.5, 2.0],
                    ]
                ),
                id="tied-classes-ordered-by-class-id",
            ),
            # Twenty disjoint equal-score boxes of one class keep input order.
            pytest.param(
                _disjoint_tied_boxes(),
                _disjoint_tied_boxes(),
                id="tied-boxes-of-one-class-keep-input-order",
            ),
            # Scores that tie only once rounded to float32 still order by class id.
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.5, 1.0],
                        [
                            0.0,
                            0.0,
                            10.0,
                            10.0,
                            np.nextafter(np.float32(0.5), np.float32(1.0)),
                            1.0,
                        ],
                        [50.0, 50.0, 60.0, 60.0, 0.5, 0.0],
                    ],
                    dtype=np.float32,
                ),
                np.array(
                    [
                        [50.0, 50.0, 60.0, 60.0, 0.5, 0.0],
                        [0.0, 0.0, 10.0, 10.0, 0.5, 1.0],
                    ],
                    dtype=np.float32,
                ),
                id="float32-rounded-ties-keep-class-order",
            ),
            # Degenerate boxes with equal corners are accepted and returned unfused.
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 0.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 0.0, 0.8, 0.0],
                    ]
                ),
                np.array(
                    [
                        [0.0, 0.0, 0.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 0.0, 0.8, 0.0],
                    ]
                ),
                id="zero-width-and-zero-height-boxes-kept",
            ),
        ],
    )
    def test_returns_exact_rows_in_stable_order(
        self, predictions: np.ndarray, expected_result: np.ndarray
    ) -> None:
        """Fusion output matches expected rows bit for bit, ties ordered stably."""
        result = _box_weighted_box_fusion(predictions, iou_threshold=0.5)

        assert np.array_equal(result, expected_result)

    @pytest.mark.parametrize("confidence", [-0.5, np.nan, np.inf, -np.inf])
    def test_rejects_negative_or_non_finite_confidence(self, confidence: float) -> None:
        """A negative, NaN or infinite confidence raises instead of fusing a bad box."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [1.0, 1.0, 11.0, 11.0, confidence, 0.0],
            ]
        )
        with pytest.raises(ValueError, match="must be finite and non-negative"):
            _box_weighted_box_fusion(predictions, iou_threshold=0.5)

    @pytest.mark.parametrize(
        "predictions",
        [
            pytest.param(np.empty((0, 6)), id="empty-input"),
            pytest.param(np.array([[0.0, 0.0, 10.0, 10.0, 0.9, 0.0]]), id="single-box"),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [0.0, 0.0, 10.0, 10.0, 0.8, 1.0],
                    ]
                ),
                id="one-box-per-class",
            ),
            pytest.param(
                np.array(
                    [
                        [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                        [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
                    ]
                ),
                id="overlapping-boxes",
            ),
        ],
    )
    def test_rejects_invalid_overlap_metric(self, predictions: np.ndarray) -> None:
        """An unknown overlap metric raises even when no overlap is ever computed."""
        with pytest.raises(ValueError, match="Invalid value"):
            _box_weighted_box_fusion(
                predictions,
                overlap_metric="bogus",  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "predictions",
        [
            pytest.param(np.zeros((2, 4)), id="four-columns"),
            pytest.param(np.zeros((2, 7)), id="seven-columns"),
            pytest.param(
                np.array([0.0, 0.0, 10.0, 10.0, 0.9, 0.0]), id="one-dimensional-row"
            ),
            pytest.param(np.zeros((1, 2, 6)), id="three-dimensional"),
            pytest.param(np.empty((0,)), id="empty-one-dimensional"),
            pytest.param(np.empty((0, 4)), id="empty-four-columns"),
        ],
    )
    def test_rejects_predictions_without_five_or_six_columns(
        self, predictions: np.ndarray
    ) -> None:
        """Predictions not shaped (n, 5) or (n, 6) raise a clear ValueError."""
        with pytest.raises(ValueError, match=r"must have shape \(n, 5\) or \(n, 6\)"):
            _box_weighted_box_fusion(predictions, iou_threshold=0.5)

    @pytest.mark.parametrize("box_count", [0, 2])
    @pytest.mark.parametrize("column_count", [5, 6])
    def test_keeps_column_count_of_valid_predictions(
        self, box_count: int, column_count: int
    ) -> None:
        """Empty and non-empty (n, 5) and (n, 6) predictions keep their column count."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [1.0, 1.0, 11.0, 11.0, 0.8, 0.0],
            ]
        )[:box_count, :column_count]
        result = _box_weighted_box_fusion(predictions, iou_threshold=0.5)
        assert result.shape[1] == column_count

    @pytest.mark.parametrize(
        ("dtype", "expected_dtype"),
        [
            pytest.param(np.float32, np.float32, id="float32-stays-float32"),
            pytest.param(np.float64, np.float64, id="float64-stays-float64"),
            pytest.param(np.int16, np.float32, id="int16-becomes-float32"),
            pytest.param(np.int64, np.float64, id="int64-becomes-float64"),
        ],
    )
    @pytest.mark.parametrize("box_count", [0, 2])
    def test_output_dtype_is_same_for_empty_and_fused_input(
        self, dtype: type, expected_dtype: type, box_count: int
    ) -> None:
        """Float input keeps its dtype and integer input turns float, empty or not."""
        predictions: np.ndarray = np.array(
            [
                [0, 0, 10, 10, 1, 0],
                [1, 1, 11, 11, 1, 0],
            ],
            dtype=dtype,
        )[:box_count]
        result = _box_weighted_box_fusion(predictions, iou_threshold=0.5)
        assert result.dtype == expected_dtype

    @pytest.mark.parametrize(
        ("predictions", "expected_result"),
        [
            pytest.param(
                [
                    [0.0, 0.0, 100.0, 100.0, 1e308, 0.0],
                    [5.0, 5.0, 105.0, 105.0, 1e308, 0.0],
                ],
                [[2.5, 2.5, 102.5, 102.5, 1e308, 0.0]],
                id="equal-huge-scores-average-shifted-boxes",
            ),
            pytest.param(
                [
                    [0.0, 0.0, 10.0, 10.0, 1e308, 0.0],
                    [1.0, 1.0, 11.0, 11.0, 1e308, 0.0],
                ],
                [[0.5, 0.5, 10.5, 10.5, 1e308, 0.0]],
                id="equal-huge-scores-average-unit-shift",
            ),
            pytest.param(
                [
                    [0.0, 0.0, 100.0, 100.0, 1e308, 0.0],
                    [6.0, 6.0, 106.0, 106.0, 5e307, 0.0],
                ],
                [[2.0, 2.0, 102.0, 102.0, 7.5e307, 0.0]],
                id="unequal-huge-scores-keep-weighting",
            ),
            pytest.param(
                [
                    [0.0, 0.0, 10.0, 10.0, np.finfo(np.float64).max, 0.0],
                    [0.0, 0.0, 10.0, 10.0, np.finfo(np.float64).max, 0.0],
                ],
                [[0.0, 0.0, 10.0, 10.0, np.finfo(np.float64).max, 0.0]],
                id="largest-finite-score-stays-finite",
            ),
        ],
    )
    def test_huge_finite_confidences_fuse_without_overflow(
        self, predictions: list[list[float]], expected_result: list[list[float]]
    ) -> None:
        """Scores near the float64 limit fuse to the weighted box and mean score."""
        predictions_array = np.array(predictions, dtype=np.float64)

        result = _box_weighted_box_fusion(predictions_array, iou_threshold=0.5)

        np.testing.assert_allclose(result, expected_result)

    @pytest.mark.parametrize(
        ("predictions", "threshold", "expected_x"),
        [
            pytest.param(
                [[0.0, 0.0, 1e308, 0.1, 0.125]]
                + [[8e307, 0.0, 1.6e308, 0.1, 0.125]] * 5,
                0.1,
                6.666666666666666e307,
                id="finite-mean-of-overflowing-offsets",
            ),
            pytest.param(
                [[0.0, 0.0, 1e150, 1.0, 1e308], [1e148, 0.0, 1.01e150, 1.0, 1e-24]],
                0.5,
                1e-184,
                id="representable-offset-with-underflowing-weight",
            ),
        ],
    )
    def test_retains_weighted_offsets_across_extreme_ranges(
        self, predictions: list[list[float]], threshold: float, expected_x: float
    ) -> None:
        """A representable weighted coordinate neither overflows nor rounds to zero."""
        result = _box_weighted_box_fusion(
            np.array(predictions, dtype=np.float64), iou_threshold=threshold
        )

        assert result.shape == (1, 5)
        assert result[0, 0] == pytest.approx(expected_x, rel=1e-12, abs=0)

    @pytest.mark.parametrize("class_id", [np.nan, np.inf, -np.inf])
    def test_rejects_non_finite_class_ids(self, class_id: float) -> None:
        """A NaN or infinite class id raises instead of forming its own fused class."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, class_id],
                [1.0, 1.0, 11.0, 11.0, 0.8, class_id],
            ]
        )

        with pytest.raises(
            ValueError,
            match="Class ids passed to Weighted Box Fusion must be finite",
        ):
            _box_weighted_box_fusion(predictions, iou_threshold=0.5)

    @pytest.mark.parametrize(
        "invalid_box",
        [
            pytest.param([np.nan, 0.0, 10.0, 10.0], id="nan-coordinate"),
            pytest.param([0.0, 0.0, np.inf, 10.0], id="infinite-coordinate"),
            pytest.param([10.0, 0.0, 0.0, 10.0], id="reversed-x-corners"),
            pytest.param([0.0, 10.0, 10.0, 0.0], id="reversed-y-corners"),
        ],
    )
    def test_rejects_non_finite_or_reversed_boxes(
        self, invalid_box: list[float]
    ) -> None:
        """A box with a non-finite coordinate or reversed corners raises."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [*invalid_box, 0.8, 0.0],
            ]
        )

        with pytest.raises(
            ValueError, match="Boxes passed to Weighted Box Fusion must have finite"
        ):
            _box_weighted_box_fusion(predictions, iou_threshold=0.5)


class TestBoxWeightedFusionClusters:
    """The private cluster kernel reports which fused row each input row joined."""

    def test_labels_point_at_rows_sorted_by_fused_confidence(self) -> None:
        """Labels index the returned rows, not creation order or input order."""
        boxes = np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], dtype=np.float64
        )
        scores = np.array([0.9, 0.8, 0.95])
        class_ids = np.array([0, 0, 1])

        fused_boxes, fused_scores, labels = _box_weighted_fusion_clusters(
            boxes, scores, class_ids, 0.5, OverlapMetric.IOU
        )

        assert np.allclose(fused_scores, [0.95, 0.85])
        assert np.array_equal(labels, [1, 1, 0])
        weighted_corner = 0.8 / 1.7
        assert np.allclose(
            fused_boxes[1],
            [
                weighted_corner,
                weighted_corner,
                10 + weighted_corner,
                10 + weighted_corner,
            ],
        )

    def test_tied_scores_keep_class_then_creation_order(self) -> None:
        """Equal fused scores order by class id, then by cluster creation order."""
        boxes = np.array(
            [[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float64
        )
        scores = np.array([0.9, 0.9, 0.9])
        class_ids = np.array([0, 1, 0])

        _, _, labels = _box_weighted_fusion_clusters(
            boxes, scores, class_ids, 0.5, OverlapMetric.IOU
        )

        assert np.array_equal(labels, [0, 2, 1])

    @pytest.mark.parametrize(
        ("rows", "scores", "iou_threshold", "kwargs", "expected_scores", "labels"),
        [
            # Passing no class ids puts overlapping boxes of any class in one cluster.
            pytest.param(
                [[0, 0, 10, 10], [1, 1, 11, 11]],
                [0.9, 0.8],
                0.5,
                {},
                [0.85],
                [0, 0],
                id="no-class-ids-fuse-across-classes",
            ),
            # A second box of the same source starts its own cluster.
            pytest.param(
                [[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]],
                [0.9, 0.8, 0.6],
                0.5,
                {"sources": np.array([0, 0, 1])},
                [0.8, 0.75],
                [1, 0, 1],
                id="sources-keep-one-box-per-source",
            ),
            # A full best cluster does not hide an eligible runner-up.
            pytest.param(
                [[0, 0, 10, 10], [5, 0, 15, 10], [1, 0, 11, 10]],
                [0.9, 0.8, 0.7],
                0.4,
                {"sources": np.array([0, 1, 0])},
                [0.9, 0.75],
                [0, 1, 1],
                id="source-eligibility-checked-before-best-cluster",
            ),
        ],
    )
    def test_reports_fused_scores_and_row_labels(
        self,
        rows: list[list[int]],
        scores: list[float],
        iou_threshold: float,
        kwargs: dict[str, Any],
        expected_scores: list[float],
        labels: list[int],
    ) -> None:
        """Eligible overlapping rows share a cluster and report its mean score."""
        boxes = np.array(rows, dtype=np.float64)

        _, fused_scores, result_labels = _box_weighted_fusion_clusters(
            boxes, np.array(scores), None, iou_threshold, OverlapMetric.IOU, **kwargs
        )

        assert np.allclose(fused_scores, expected_scores)
        assert np.array_equal(result_labels, labels)

    def test_output_dtype_applies_to_boxes_and_scores(self) -> None:
        """The fused boxes and scores come back in the requested dtype."""
        boxes = np.array([[0, 0, 10, 10]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)

        fused_boxes, fused_scores, _ = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.5, OverlapMetric.IOU, output_dtype=np.float32
        )

        assert fused_boxes.dtype == np.float32
        assert fused_scores.dtype == np.float32

    def test_uniform_box_weights_average_boxes_without_changing_scores(self) -> None:
        """Uniform weights give the plain mean box and the same mean score."""
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float64)
        scores = np.array([0.9, 0.1])

        uniform_boxes, uniform_scores, _ = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.5, OverlapMetric.IOU, box_weights="uniform"
        )
        confidence_boxes, confidence_scores, _ = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.5, OverlapMetric.IOU
        )

        assert np.allclose(uniform_boxes, [[0.5, 0.5, 10.5, 10.5]])
        assert np.allclose(confidence_boxes, [[0.1, 0.1, 10.1, 10.1]])
        assert np.allclose(uniform_scores, [0.5])
        assert np.array_equal(uniform_scores, confidence_scores)

    def test_uniform_box_weights_survive_subnormal_seed_score(self) -> None:
        """A subnormal score with uniform weights neither overflows nor gives NaN."""
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float64)
        scores = np.array([1e-310, 1e-310])

        fused_boxes, fused_scores, _ = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.5, OverlapMetric.IOU, box_weights="uniform"
        )

        assert np.allclose(fused_boxes, [[0.5, 0.5, 10.5, 10.5]])
        assert np.allclose(fused_scores, [1e-310], rtol=1e-6, atol=0)

    def test_unknown_box_weights_raises(self) -> None:
        """Only 'confidence' and 'uniform' are valid box weights."""
        with pytest.raises(ValueError, match="box_weights must be"):
            _box_weighted_fusion_clusters(
                np.zeros((1, 4)),
                np.ones(1),
                None,
                0.5,
                OverlapMetric.IOU,
                box_weights="median",  # type: ignore[arg-type]
            )

    def test_empty_input_returns_empty_arrays(self) -> None:
        """No boxes yield no fused rows and no labels."""
        fused_boxes, fused_scores, labels = _box_weighted_fusion_clusters(
            np.empty((0, 4)), np.empty(0), None, 0.5, OverlapMetric.IOU
        )

        assert fused_boxes.shape == (0, 4)
        assert fused_scores.shape == (0,)
        assert labels.shape == (0,)


def _nmm_groups(kind: str, rectangles: list[list[int]]) -> list[list[int]]:
    """Run the NMM grouping for `kind` on pixel rectangles at `iou_threshold=0`.

    Each `[x1, y1, x2, y2]` rectangle covers pixels `x1:x2` by `y1:y2`; masks and
    oriented boxes are derived from it so every kind sees the same geometry. Confidences
    descend with the index.
    """
    boxes = np.array(rectangles, dtype=np.float32)
    confidence = np.linspace(0.9, 0.5, len(rectangles), dtype=np.float32)
    predictions = np.column_stack([boxes, confidence, np.zeros(len(boxes))])
    if kind == "box":
        return box_non_max_merge(predictions, iou_threshold=0.0)
    if kind == "oriented-box":
        x1, y1, x2, y2 = boxes.T
        corners = np.stack(
            [
                np.stack([x1, y1], axis=1),
                np.stack([x2, y1], axis=1),
                np.stack([x2, y2], axis=1),
                np.stack([x1, y2], axis=1),
            ],
            axis=1,
        )
        return oriented_box_non_max_merge(predictions, corners, iou_threshold=0.0)

    height = width = int(boxes.max()) + 1
    masks = np.zeros((len(rectangles), height, width), dtype=bool)
    for index, (left, top, right, bottom) in enumerate(rectangles):
        masks[index, top:bottom, left:right] = True
    if kind == "dense-mask":
        return mask_non_max_merge(predictions, masks, iou_threshold=0.0)
    compact_mask = CompactMask.from_dense(
        masks=masks,
        xyxy=np.tile([0, 0, width - 1, height - 1], (len(rectangles), 1)),
        image_shape=(height, width),
    )
    return mask_non_max_merge(predictions, compact_mask, iou_threshold=0.0)


@pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "oriented-box"])
@pytest.mark.parametrize(
    ("rectangles", "expected_groups"),
    [
        pytest.param(
            [[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210]],
            [[0], [1], [2]],
            id="disjoint-stay-separate",
        ),
        pytest.param(
            [[0, 0, 10, 10], [10, 0, 20, 10]],
            [[0], [1]],
            id="shared-edge-stays-separate",
        ),
        pytest.param(
            [[0, 0, 10, 10], [9, 9, 19, 19]],
            [[0, 1]],
            id="one-pixel-overlap-merges",
        ),
    ],
)
def test_groups_only_overlapping_detections(
    kind: str, rectangles: list[list[int]], expected_groups: list[list[int]]
) -> None:
    """At threshold zero only pairs with positive overlap share a group."""
    groups = _nmm_groups(kind, rectangles)

    assert sorted(sorted(group) for group in groups) == expected_groups


class TestMaskNonMaxMergeDenseInputs:
    """Dense inputs of mask NMM keep their values and shape contract on any NumPy."""

    def test_float_mask_values_are_kept_in_first_overlap_step(self) -> None:
        """Non-bool masks keep their raw values in the first overlap step."""
        masks = np.zeros((2, 1, 4), dtype=np.float32)
        masks[0] = 0.6
        masks[1] = 1.0
        predictions = np.array([[0, 0, 3, 0, 0.9, 0], [0, 0, 3, 0, 0.8, 0]])

        result = mask_non_max_merge(predictions, masks, iou_threshold=0.7)

        assert result == [[0], [1]]

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((3, 12), id="flattened-2d"),
            pytest.param((3, 2, 3, 2), id="four-dimensional"),
        ],
    )
    def test_rejects_masks_are_not_3d(self, shape: tuple[int, ...]) -> None:
        """Boolean masks that are not (N, H, W) raise, as they do on the matmul path."""
        masks = np.ones(shape, dtype=bool)
        predictions = np.array(
            [[0, 0, 1, 1, 0.9, 0], [0, 0, 1, 1, 0.8, 0], [0, 0, 1, 1, 0.7, 0]]
        )

        with pytest.raises(ValueError, match="3D"):
            mask_non_max_merge(predictions, masks, iou_threshold=0.5)


def _corners_of(xyxy: Sequence[Sequence[float]]) -> np.ndarray:
    """Corners (top-left, top-right, bottom-right, bottom-left) of axis-aligned
    boxes."""
    boxes = np.asarray(xyxy, dtype=np.float64)
    x1, y1, x2, y2 = boxes.T
    return np.stack(
        [
            np.stack([x1, y1], axis=1),
            np.stack([x2, y1], axis=1),
            np.stack([x2, y2], axis=1),
            np.stack([x1, y2], axis=1),
        ],
        axis=1,
    )


class TestOrientedBoxWeightedFusionClusters:
    """The oriented cluster kernel mirrors the axis-aligned one on unrotated boxes."""

    def test_labels_and_scores_match_axis_aligned_kernel(self) -> None:
        """Two classes with tied scores give the same rows and labels as the boxes."""
        xyxy = [[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10], [50, 50, 60, 60]]
        scores = np.array([0.9, 0.8, 0.9, 0.9])
        class_ids = np.array([0, 0, 1, 0])
        _, expected_scores, expected_labels = _box_weighted_fusion_clusters(
            np.asarray(xyxy, dtype=np.float64),
            scores,
            class_ids,
            0.5,
            OverlapMetric.IOU,
        )

        fused, fused_scores, labels = _oriented_box_weighted_fusion_clusters(
            _corners_of(xyxy), scores, class_ids, 0.5, OverlapMetric.IOU
        )

        assert fused.shape == (3, 4, 2)
        assert np.allclose(fused_scores, expected_scores)
        assert np.array_equal(labels, expected_labels)

    def test_one_box_per_source_in_cluster(self) -> None:
        """A box never joins a cluster that already holds a box of its source."""
        corners = _corners_of([[0, 0, 10, 10], [1, 1, 11, 11], [2, 2, 12, 12]])
        scores = np.array([0.9, 0.8, 0.7])
        sources = np.array([0, 0, 1])

        _, _, labels = _oriented_box_weighted_fusion_clusters(
            corners, scores, None, 0.5, OverlapMetric.IOU, sources=sources
        )

        assert labels[0] != labels[1]
        assert labels[2] in (labels[0], labels[1])

    def test_uniform_weights_average_extents_but_keep_score(self) -> None:
        """Uniform box weights give the plain mean box, leaving the score unchanged."""
        corners = _corners_of([[0, 0, 10, 10], [2, 0, 12, 10]])
        scores = np.array([0.9, 0.1])

        fused, fused_scores, _ = _oriented_box_weighted_fusion_clusters(
            corners, scores, None, 0.5, OverlapMetric.IOU, box_weights="uniform"
        )

        assert np.allclose(fused[0].min(axis=0), [1, 0])
        assert np.allclose(fused[0].max(axis=0), [11, 10])
        assert np.allclose(fused_scores, [0.5])

    def test_empty_input_returns_empty_arrays(self) -> None:
        """No boxes give empty fused corners, scores and labels."""
        fused, fused_scores, labels = _oriented_box_weighted_fusion_clusters(
            np.empty((0, 4, 2)), np.empty(0), None, 0.5, OverlapMetric.IOU
        )

        assert fused.shape == (0, 4, 2)
        assert len(fused_scores) == 0
        assert len(labels) == 0

    def test_unknown_box_weights_raise(self) -> None:
        """Only `confidence` and `uniform` weightings exist."""
        with pytest.raises(ValueError, match="box_weights must be"):
            _oriented_box_weighted_fusion_clusters(
                _corners_of([[0, 0, 10, 10]]),
                np.array([0.9]),
                None,
                0.5,
                OverlapMetric.IOU,
                box_weights="median",  # type: ignore[arg-type]
            )


class TestSoftNmsRescoringOrder:
    """Soft-NMS selects highest current score at each step (Bodla et al., ICCV 2017)."""

    @pytest.mark.parametrize("kind", ["box", "mask", "oriented-box"])
    def test_decayed_detection_does_not_penalize_higher_remaining_neighbor(
        self, kind: str
    ) -> None:
        """Decaying B below C lets C stay undecayed and decay B instead."""
        # A=[0,0,10,10] (0.90), B=[0,4,10,14] (0.80), C=[0,10,10,20] (0.75)
        # IoU(A, B) = 60/140, IoU(B, C) = 40/160 = 0.25, IoU(A, C) = 0
        boxes = np.array(
            [[0, 0, 10, 10], [0, 4, 10, 14], [0, 10, 10, 20]], dtype=np.float32
        )
        scores = np.array([0.90, 0.80, 0.75], dtype=np.float64)
        predictions = np.column_stack([boxes, scores, np.zeros(3)])
        b_after_a = 0.80 * np.exp(-((60 / 140) ** 2) / 0.5)
        b_after_c = b_after_a * np.exp(-((40 / 160) ** 2) / 0.5)
        expected = np.array([0.90, b_after_c, 0.75])

        if kind == "box":
            result = _box_soft_non_max_suppression(predictions, sigma=0.5)
        elif kind == "mask":
            masks = np.zeros((3, 22, 12), dtype=bool)
            for idx, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
                masks[idx, y1:y2, x1:x2] = True
            result = _mask_soft_non_max_suppression(predictions, masks, sigma=0.5)
        else:
            x1, y1, x2, y2 = boxes.T
            corners = np.stack(
                [
                    np.stack([x1, y1], axis=1),
                    np.stack([x2, y1], axis=1),
                    np.stack([x2, y2], axis=1),
                    np.stack([x1, y2], axis=1),
                ],
                axis=1,
            )
            result = _oriented_box_soft_non_max_suppression(
                predictions, corners, sigma=0.5
            )

        np.testing.assert_allclose(result, expected, rtol=1e-6)

    def test_duplicate_cluster_decays_neighbor_only_through_cluster_winner(
        self,
    ) -> None:
        """Eight exact duplicates decay each other before reaching a weaker neighbor."""
        # Duplicate boxes [0,0,10,10] all at 0.90; neighbor [0,5,10,15] (IoU=50/150=1/3)
        dup_boxes = np.tile([0.0, 0.0, 10.0, 10.0], (8, 1))
        neighbor = np.array([[0.0, 5.0, 10.0, 15.0]])
        boxes = np.vstack([dup_boxes, neighbor])
        scores = np.array([0.90] * 8 + [0.78], dtype=np.float64)
        predictions = np.column_stack([boxes, scores, np.zeros(9)])

        result = _box_soft_non_max_suppression(predictions, sigma=0.5)

        # Only the first winner among duplicates remains above 0.78; the other 7
        # drop to 0.90 * exp(-1/0.5) ~= 0.1218, so neighbor is decayed once.
        expected_neighbor = 0.78 * np.exp(-((1.0 / 3.0) ** 2) / 0.5)
        assert result[-1] == pytest.approx(expected_neighbor, rel=1e-6)

    def test_random_scenes_follow_sequential_greedy_decay_order(
        self,
    ) -> None:
        """Random multi-class box scenes follow sequential greedy Gaussian decay."""
        rng = np.random.default_rng(2950)
        for _ in range(100):
            count = int(rng.integers(2, 10))
            xy = rng.uniform(0.0, 20.0, size=(count, 2))
            wh = rng.uniform(2.0, 15.0, size=(count, 2))
            boxes = np.hstack([xy, xy + wh])
            scores = rng.uniform(0.1, 1.0, size=count)
            categories = rng.integers(0, 3, size=count)
            predictions = np.column_stack([boxes, scores, categories])

            actual = _box_soft_non_max_suppression(predictions, sigma=0.5)

            ious = box_iou_batch(boxes, boxes)
            expected = scores.copy()
            remaining = list(range(count))
            while remaining:
                best = max(remaining, key=lambda idx: expected[idx])
                remaining.remove(best)
                for idx in remaining:
                    if categories[idx] == categories[best]:
                        expected[idx] *= np.exp(-(float(ious[best, idx]) ** 2) / 0.5)

            np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_negative_inf_scores_stay_finite_free_without_revisiting_processed(
        self,
    ) -> None:
        """Negative-infinity scores do not collide with the loop sentinel."""
        predictions = np.array(
            [
                [0.0, 0.0, 10.0, 10.0, 0.9, 0.0],
                [0.0, 0.0, 10.0, 10.0, -np.inf, 0.0],
                [0.0, 0.0, 10.0, 10.0, -np.inf, 0.0],
            ]
        )

        result = _box_soft_non_max_suppression(predictions, sigma=0.5)

        assert result[0] == 0.9
        assert np.all(result[1:] == -np.inf)


def _random_masks(seed: int, shape: tuple[int, int], count: int = 8) -> np.ndarray:
    """Return boolean masks with rectangles, speckle, an empty and a full mask."""
    rng = np.random.default_rng(seed)
    height, width = shape
    masks = np.zeros((count, height, width), dtype=bool)
    masks[1] = True
    masks[2] = rng.random(shape) < 0.3
    for mask in masks[3:]:
        top, left = rng.integers(0, height), rng.integers(0, width)
        mask[top : top + height // 2 + 1, left : left + width // 2 + 1] = True
    return masks


class TestCroppedMasks:
    """Comparing masks within their boxes gives the groups of comparing them whole."""

    @pytest.mark.parametrize("seed", range(3))
    @pytest.mark.parametrize("shape", [(1, 1), (5, 7), (9, 64), (3, 200), (40, 65)])
    def test_pack_matches_whole_masks(self, shape: tuple[int, int], seed: int) -> None:
        """The words equal those of the whole masks, in the order of the rows."""
        masks = _random_masks(seed, shape)
        rows = np.array([3, 0, 1, 7, 2])

        selected = [masks[row] for row in rows]
        boxes = _foreground_boxes(selected)
        words = _pack_boxed_masks(selected, boxes)

        np.testing.assert_array_equal(words, _pack_masks(masks[rows]))
        for mask, (x_min, y_min, x_max, y_max) in zip(masks[rows], boxes):
            assert np.count_nonzero(mask[y_min:y_max, x_min:x_max]) == mask.sum()
        assert boxes[1].tolist() == [0, 0, 0, 0]
        assert boxes[2].tolist() == [0, 0, shape[1], shape[0]]

    @pytest.mark.parametrize("side", [32, 400])
    def test_merges_only_visible_foreground(self, side: int) -> None:
        """A fully masked detection stays separate from two overlapping masks."""
        pixels = np.zeros((3, side, side), dtype=bool)
        pixels[:, 10:20, 10:20] = True
        hidden = np.zeros_like(pixels)
        hidden[0] = True
        hidden[1, 10:12] = True
        masks = np.ma.array(pixels, mask=hidden)
        predictions = np.array(
            [[10, 10, 20, 20, 0.9], [10, 10, 20, 20, 0.8], [10, 10, 20, 20, 0.7]]
        )

        groups = mask_non_max_merge(predictions, masks)

        assert groups == [[0], [1, 2]]
        np.testing.assert_array_equal(pixels[:, 10:20, 10:20], True)

    @pytest.mark.skipif(
        not _HAS_BITWISE_COUNT, reason="Packed masks need NumPy >= 2.0."
    )
    @pytest.mark.parametrize("seed", range(8))
    @pytest.mark.parametrize("classes", [1, 3])
    @pytest.mark.parametrize("threshold", [0.0, 0.2, 0.5, 1.0])
    @pytest.mark.parametrize("metric", list(OverlapMetric))
    def test_groups_match_whole_masks(
        self,
        metric: OverlapMetric,
        threshold: float,
        classes: int,
        seed: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Both routes group the same masks, and neither changes them."""
        masks = _random_masks(seed, (40, 65), count=12)
        before = masks.copy()
        rng = np.random.default_rng(seed)
        predictions = np.zeros((len(masks), 6))
        predictions[:, 4] = rng.random(len(masks))
        categories = rng.integers(0, classes, len(masks))
        predictions[:, 5] = categories
        packed = Mock(wraps=nms_module._group_overlapping_packed_masks)
        cropped = Mock(wraps=nms_module._group_overlapping_cropped_masks)
        monkeypatch.setattr(nms_module, "_group_overlapping_packed_masks", packed)
        monkeypatch.setattr(nms_module, "_group_overlapping_cropped_masks", cropped)
        monkeypatch.setattr(nms_module, "_PACK_WHOLE_MASK_MAX_PIXELS", masks[0].size)
        expected = mask_non_max_merge(
            predictions=predictions,
            masks=masks,
            iou_threshold=threshold,
            overlap_metric=metric,
        )
        whole_mask_calls = packed.call_count, cropped.call_count
        monkeypatch.setattr(nms_module, "_PACK_WHOLE_MASK_MAX_PIXELS", 0)

        groups = mask_non_max_merge(
            predictions=predictions,
            masks=masks,
            iou_threshold=threshold,
            overlap_metric=metric,
        )

        assert whole_mask_calls == (len(np.unique(categories)), 0)
        assert cropped.call_count == np.count_nonzero(np.bincount(categories) > 1)
        assert groups == expected
        np.testing.assert_array_equal(masks, before)
