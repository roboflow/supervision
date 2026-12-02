"""Characterize the shared geometry and count calculations of recall metrics."""

import re

import numpy as np
import numpy.typing as npt
import pytest

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.metrics import MeanAverageRecall, MetricTarget, Recall


def _rectangle_detections(
    boxes: list[list[int]], metric_target: MetricTarget, compact: bool
) -> Detections:
    """Represent the same pixel-aligned rectangles as boxes, masks, or corners."""
    xyxy = np.array(boxes, dtype=np.float32)
    if metric_target == MetricTarget.MASKS:
        image_shape = (8, 8)
        y, x = np.indices(image_shape)
        x1, y1, x2, y2 = xyxy.T[:, :, None, None]
        dense = (x1 <= x) & (x < x2) & (y1 <= y) & (y < y2)
        mask = CompactMask.from_dense(dense, xyxy, image_shape) if compact else dense
        return Detections(xyxy=xyxy, mask=mask)
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        corners = xyxy[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
        return Detections(
            xyxy=xyxy, data={ORIENTED_BOX_COORDINATES: corners.astype(np.float16)}
        )
    return Detections(xyxy=xyxy)


class TestMetricContent:
    """Compare the geometry consumed by Recall and MeanAverageRecall."""

    @pytest.fixture(
        params=[
            pytest.param((MetricTarget.BOXES, False), id="boxes"),
            pytest.param((MetricTarget.MASKS, False), id="dense-masks"),
            pytest.param((MetricTarget.MASKS, True), id="compact-masks"),
            pytest.param(
                (MetricTarget.ORIENTED_BOUNDING_BOXES, False), id="oriented-boxes"
            ),
        ]
    )
    def geometry(self, request: pytest.FixtureRequest) -> tuple[MetricTarget, bool]:
        """Select one of the four supported geometry representations."""
        geometry: tuple[MetricTarget, bool] = request.param
        return geometry

    def test_returns_matching_detection_content(
        self, geometry: tuple[MetricTarget, bool]
    ) -> None:
        """Both metrics return the same representation and detection data."""
        metric_target, compact = geometry
        detections = _rectangle_detections([[1, 2, 3, 4]], metric_target, compact)
        expected = Recall(metric_target)._detections_content(detections)
        metric = MeanAverageRecall(metric_target)

        content = metric._detections_content(detections)

        assert type(content) is type(expected)
        content_array = np.asarray(content)
        expected_array = np.asarray(expected)
        assert content_array.dtype == expected_array.dtype
        np.testing.assert_array_equal(content_array, expected_array)

    @pytest.mark.parametrize(
        ("target_slice", "prediction_slice"),
        [
            pytest.param(slice(None), slice(None), id="targets-and-predictions"),
            pytest.param(slice(0), slice(None), id="empty-targets"),
            pytest.param(slice(None), slice(0), id="empty-predictions"),
        ],
    )
    def test_returns_target_by_prediction_ious(
        self,
        geometry: tuple[MetricTarget, bool],
        target_slice: slice,
        prediction_slice: slice,
    ) -> None:
        """Identical, half-overlapping, and disjoint rectangles retain their IoUs."""
        metric_target, compact = geometry
        recall = Recall(metric_target)
        metric = MeanAverageRecall(metric_target)
        targets = _rectangle_detections(
            [[0, 0, 4, 4], [4, 4, 8, 8]], metric_target, compact
        )
        predictions = _rectangle_detections(
            [[0, 0, 4, 4], [4, 4, 6, 8], [0, 4, 4, 8]], metric_target, compact
        )
        target_contents = recall._detections_content(targets)[target_slice]
        prediction_contents = recall._detections_content(predictions)[prediction_slice]
        expected = recall._compute_iou_matrix(target_contents, prediction_contents)
        values = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]])[
            target_slice, prediction_slice
        ]

        overlaps = metric._compute_iou_matrix(target_contents, prediction_contents)

        assert overlaps.dtype == expected.dtype
        np.testing.assert_array_equal(overlaps, expected)
        np.testing.assert_array_equal(overlaps, values)

    @pytest.mark.parametrize(
        ("metric_target", "shape", "dtype"),
        [
            pytest.param(MetricTarget.BOXES, (0, 4), np.float32, id="boxes"),
            pytest.param(MetricTarget.MASKS, (0, 0, 0), np.bool_, id="masks"),
            pytest.param(
                MetricTarget.ORIENTED_BOUNDING_BOXES, (0, 4, 2), np.float32, id="obb"
            ),
        ],
    )
    def test_returns_empty_content_for_target(
        self,
        metric_target: MetricTarget,
        shape: tuple[int, ...],
        dtype: type[np.float32] | type[np.bool_],
    ) -> None:
        """The empty arrays preserve each target's shape and dtype."""
        expected = Recall(metric_target)._make_empty_content()
        metric = MeanAverageRecall(metric_target)

        content = metric._make_empty_content()

        np.testing.assert_array_equal(content, expected)
        assert content.shape == shape
        assert content.dtype == np.dtype(dtype)

    def test_handles_detections_with_no_rows(
        self, geometry: tuple[MetricTarget, bool]
    ) -> None:
        """Empty detections without geometry yield the target's empty array."""
        metric_target, _ = geometry
        detections = Detections.empty()
        expected = np.asarray(Recall(metric_target)._detections_content(detections))
        metric = MeanAverageRecall(metric_target)

        content = metric._detections_content(detections)

        assert isinstance(content, np.ndarray)
        assert content.dtype == expected.dtype
        np.testing.assert_array_equal(content, expected)

    @pytest.mark.parametrize(
        ("metric_class", "metric_name"),
        [
            pytest.param(Recall, "Recall", id="recall"),
            pytest.param(
                MeanAverageRecall, "MeanAverageRecall", id="mean-average-recall"
            ),
        ],
    )
    def test_names_metric_when_masks_are_missing(
        self, metric_class: type[Recall] | type[MeanAverageRecall], metric_name: str
    ) -> None:
        """Nonempty detections without masks raise the metric-specific error."""
        detections = Detections(xyxy=np.array([[0, 0, 2, 2]], dtype=np.float32))
        metric = metric_class(metric_target=MetricTarget.MASKS)
        message = (
            f"{metric_name} with `MetricTarget.MASKS` requires "
            "detections to include masks."
        )

        with pytest.raises(ValueError, match=rf"\A{re.escape(message)}\Z"):
            metric._detections_content(detections)


class TestConfusionMatrixByClass:
    """Compare per-class counts for sorted prediction matches."""

    @pytest.mark.parametrize(
        ("prediction_limit", "counts", "expected_counts"),
        [
            pytest.param(
                4,
                [2, 0, 1],
                [
                    [[1, 0, 1], [0, 2, 2]],
                    [[0, 1, 0], [0, 0, 0]],
                    [[0, 0, 1], [0, 0, 1]],
                ],
                id="matches-and-ignored-predictions",
            ),
            pytest.param(
                4,
                [0, 0],
                [[[0, 1, 0], [0, 2, 0]], [[0, 1, 0], [0, 0, 0]]],
                id="empty-targets",
            ),
            pytest.param(
                0,
                [2, 1],
                [[[0, 0, 2], [0, 0, 2]], [[0, 0, 1], [0, 0, 1]]],
                id="empty-predictions",
            ),
        ],
    )
    def test_counts_true_positives_false_positives_and_false_negatives(
        self,
        prediction_limit: int,
        counts: list[int],
        expected_counts: list[list[list[int]]],
    ) -> None:
        """TP, FP, and FN counts respect classes, thresholds, and ignored matches."""
        classes = np.arange(len(counts), dtype=np.int32)
        class_counts = np.array(counts, dtype=np.int64)
        prediction_classes = np.array([0, 0, 1, 1], dtype=np.int32)[:prediction_limit]
        matches = np.zeros((prediction_limit, 2), dtype=bool)
        matches[:1, 0] = class_counts[0] > 0
        ignored = np.array(
            [[False, False], [True, False], [False, True], [True, True]]
        )[:prediction_limit]
        inputs = (matches, ignored, prediction_classes, classes, class_counts)
        expected = Recall._compute_confusion_matrix(*inputs)
        values: npt.NDArray[np.float64] = np.array(expected_counts, dtype=np.float64)

        confusion_matrix = MeanAverageRecall._compute_confusion_matrix(*inputs)

        assert confusion_matrix.dtype == values.dtype
        np.testing.assert_array_equal(confusion_matrix, expected)
        np.testing.assert_array_equal(confusion_matrix, values)
