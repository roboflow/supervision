import warnings
from collections.abc import Callable
from functools import partial
from threading import Lock
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from supervision import DetectionDataset
from supervision.config import (
    AREA_DATA_FIELD,
    ISCROWD_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import oriented_box_iou_batch
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.metrics import (
    F1Score,
    MeanAverageRecall,
    MetricTarget,
    Precision,
    Recall,
)
from supervision.metrics.utils.object_size import (
    ObjectSizeCategory,
    get_detection_areas,
)
from supervision.utils.internal import SupervisionWarnings
from tests.helpers import peak_traced_bytes
from tests.metrics.coco_reference import evaluate_detections


class TestMeanAverageRecallResultParity:
    def test_mask_recall_follows_logical_boolean_values(self) -> None:
        """Identical foreground is recalled even when true bytes differ."""
        boxes = np.array([[0, 0, 2, 1]], dtype=np.float32)
        class_id = np.array([0])
        predictions = Detections(
            xyxy=boxes,
            mask=np.ones((1, 1, 2), dtype=bool),
            class_id=class_id,
            confidence=np.array([0.9]),
        )
        target_mask = np.array([[[1, 255]]], dtype=np.uint8).view(np.bool_)
        targets = Detections(xyxy=boxes, mask=target_mask, class_id=class_id)

        result = (
            MeanAverageRecall(metric_target=MetricTarget.MASKS)
            .update(predictions, targets)
            .compute()
        )

        np.testing.assert_array_equal(result.recall_per_class, np.ones((3, 1, 10)))
        assert result.small_objects is not None
        np.testing.assert_array_equal(
            result.small_objects.recall_per_class, np.ones((3, 1, 10))
        )

    @pytest.mark.parametrize("num_targets", [1, 2])
    def test_oriented_target_with_area_and_no_corners_is_miss(
        self, num_targets: int
    ) -> None:
        """Area-only oriented targets yield zero recall."""
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        class_id = np.zeros(num_targets, dtype=int)
        corners = np.array(
            [
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[20, 20], [30, 20], [30, 30], [20, 30]],
            ],
            dtype=np.float32,
        )
        predictions = Detections(
            xyxy=boxes[:num_targets],
            class_id=class_id,
            confidence=np.array([0.9, 0.8])[:num_targets],
            data={ORIENTED_BOX_COORDINATES: corners[:num_targets]},
        )
        targets = Detections(
            xyxy=boxes[:num_targets],
            class_id=class_id,
            data={AREA_DATA_FIELD: np.full(num_targets, 100.0)},
        )

        result = (
            MeanAverageRecall(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
            .update(predictions, targets)
            .compute()
        )

        np.testing.assert_array_equal(result.recall_per_class, np.zeros((3, 1, 10)))
        assert result.small_objects is not None
        np.testing.assert_array_equal(
            result.small_objects.recall_per_class, np.zeros((3, 1, 10))
        )

    def test_bucket_thresholds_have_independent_storage(self) -> None:
        """Changing a bucket's thresholds leaves overall and sibling results intact."""
        result = MeanAverageRecall().compute()
        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None

        result.small_objects.iou_thresholds[0] = 0

        assert result.iou_thresholds[0] == 0.5
        assert result.medium_objects.iou_thresholds[0] == 0.5
        assert result.large_objects.iou_thresholds[0] == 0.5


@pytest.mark.parametrize("value", ["camera-a", 7, True])
def test_shared_target_data_does_not_change_recall(value: str | int | bool) -> None:
    """A shared scalar does not stop recall for small and large objects."""
    boxes = np.array([[0, 0, 10, 10], [0, 0, 100, 100]], dtype=np.float32)
    predictions = Detections(
        xyxy=boxes.copy(),
        confidence=np.array([0.9, 0.8]),
        class_id=np.array([0, 0]),
    )
    targets = Detections(
        xyxy=boxes.copy(),
        class_id=np.array([0, 0]),
        data={"source": np.array(value)},
    )

    result = MeanAverageRecall().update(predictions, targets).compute()

    assert result.small_objects is not None
    assert result.large_objects is not None
    np.testing.assert_allclose(result.recall_scores, [0.5, 1, 1])
    np.testing.assert_allclose(result.small_objects.recall_scores, 1)
    np.testing.assert_allclose(result.large_objects.recall_scores, [0, 1, 1])
    np.testing.assert_array_equal(targets.data["source"], np.array(value))
    np.testing.assert_array_equal(targets.xyxy, boxes)


class TestMeanAverageRecallTargetSelection:
    """Verify target size filtering with image metadata."""

    @pytest.mark.parametrize("compact", [False, True])
    def test_size_bucket_recall_with_unused_lock_metadata(self, compact: bool) -> None:
        """Recall by size still works with a lock in target metadata."""
        boxes = np.array([[0, 0, 2, 2], [3, 3, 5, 5], [6, 6, 8, 8]], dtype=np.float32)
        masks = np.zeros((3, 8, 8), dtype=bool)
        masks[0, :2, :2] = True
        masks[1, 3:5, 3:5] = True
        masks[2, 6:8, 6:8] = True
        target_masks = (
            CompactMask.from_dense(masks, xyxy=boxes, image_shape=(8, 8))
            if compact
            else masks.copy()
        )
        areas = np.array([32**2, 96**2, 4])
        frame_context = Lock()
        predictions = Detections(
            xyxy=boxes[:2].copy(),
            mask=target_masks[:2],
            confidence=np.array([0.9, 0.8]),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=boxes.copy(),
            mask=target_masks,
            class_id=np.array([0, 0, 0]),
            data={AREA_DATA_FIELD: areas.copy()},
            metadata={"frame_context": frame_context},
        )

        metric = MeanAverageRecall(metric_target=MetricTarget.MASKS)
        result = metric.update(predictions, targets).compute()

        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        np.testing.assert_allclose(
            [
                result.mAR_at_100,
                result.small_objects.mAR_at_100,
                result.medium_objects.mAR_at_100,
                result.large_objects.mAR_at_100,
            ],
            [2 / 3, 1 / 2, 1, 1],
        )
        assert targets.metadata["frame_context"] is frame_context
        assert targets.mask is target_masks
        np.testing.assert_array_equal(targets.xyxy, boxes)
        np.testing.assert_array_equal(np.asarray(targets.mask), masks)
        np.testing.assert_array_equal(targets.data[AREA_DATA_FIELD], areas)

    @pytest.mark.parametrize("hidden_area", [-1.0, 1e12])
    def test_masked_target_area_does_not_change_recall(
        self, hidden_area: float
    ) -> None:
        """A target whose area is masked counts by its box, whatever the mask hides."""
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        predictions = Detections(
            xyxy=boxes[:1], confidence=np.array([0.9]), class_id=np.array([0])
        )
        areas = np.ma.array([100.0, hidden_area], mask=[False, True])
        targets = Detections(
            xyxy=boxes, class_id=np.array([0, 0]), data={AREA_DATA_FIELD: areas}
        )

        result = MeanAverageRecall().update(predictions, targets).compute()

        assert result.mAR_at_100 == 0.5

    @pytest.mark.parametrize(
        "metric_target",
        [
            pytest.param(MetricTarget.BOXES, id="boxes"),
            pytest.param(MetricTarget.MASKS, id="masks"),
        ],
    )
    @pytest.mark.parametrize("masked_area", [False, True])
    def test_size_bucket_recall_accepts_previously_validated_legacy_mask(
        self, metric_target: MetricTarget, masked_area: bool
    ) -> None:
        """A previously accepted non-bool mask retains its values without warnings."""
        boxes = np.array([[0, 0, 2, 1]], dtype=np.float32)
        predictions = Detections(
            xyxy=boxes.copy(),
            mask=np.array([[[True, True]]]),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )
        area_data: dict[str, np.ndarray | list[Any]] = {}
        if masked_area:
            area_data = {AREA_DATA_FIELD: np.ma.array([1.0], mask=[True])}
        with pytest.warns(SupervisionWarnings, match="mask of type uint8"):
            targets = Detections(
                xyxy=boxes,
                mask=np.array([[[2, 0]]], dtype=np.uint8),
                class_id=np.array([0]),
                data=area_data,
            )
        metric = MeanAverageRecall(metric_target=metric_target)

        with warnings.catch_warnings():
            warnings.simplefilter("error", SupervisionWarnings)
            result = metric.update(predictions, targets).compute()

        assert result.small_objects is not None
        assert result.small_objects.mAR_at_100 == pytest.approx(1.0)


class TestMeanAverageRecallConfidenceMatching:
    """Verify COCO confidence-ordered matching across mAR geometries."""

    def test_limit_accepts_masked_array(self) -> None:
        """The cutoff honors the same masked limit array as matching."""
        boxes = np.array([[0, 0, 2, 2], [2, 0, 4, 2]])
        predictions = Detections(
            xyxy=boxes, class_id=np.zeros(2, dtype=int), confidence=np.array([0.9, 0.8])
        )
        target = predictions[1:]
        assert isinstance(target, Detections)
        metric = MeanAverageRecall()
        metric.max_detections = np.ma.array([1], dtype=np.int32)

        result = metric.update(predictions, target).compute()

        np.testing.assert_array_equal(result.recall_scores, [0.0])

    def test_ranked_compact_masks_share_encoded_runs_and_crops(self) -> None:
        """Select compact predictions in rank order, sharing runs and cached crops."""
        crop = np.indices((8, 8)).sum(axis=0) % 2 == 0
        masks = CompactMask.from_crops(
            [crop, ~crop, crop],
            offsets=np.zeros((3, 2), dtype=np.int32),
            image_shape=(8, 8),
            cache_crops=True,
        )
        predictions = Detections(
            xyxy=masks.bbox_xyxy,
            mask=masks,
            class_id=np.zeros(3, dtype=int),
            confidence=np.array([0.1, 0.5, 0.9]),
        )
        target = predictions[0:1]
        assert isinstance(target, Detections)
        metric = MeanAverageRecall(MetricTarget.MASKS)
        metric.max_detections = np.array([2])

        with patch.object(
            metric, "_compute_iou_matrix", wraps=metric._compute_iou_matrix
        ) as iou:
            result = metric.update(predictions, target).compute()

        selected = iou.call_args.args[1]
        assert isinstance(selected, CompactMask)
        assert selected._cached_crops is not None
        assert masks._cached_crops is not None
        for row, source in enumerate([2, 1]):
            assert selected._rles[row] is masks._rles[source]
            assert selected._cached_crops[row] is masks._cached_crops[source]
        np.testing.assert_array_equal(result.recall_scores, [1.0])

    def test_oriented_cutoff_preserves_mixed_coordinate_precision(self) -> None:
        """A discarded non-finite row must not switch the overlap precision."""
        origin = 2**53
        corners = np.array([[[0, 0], [2, 0], [2, 3], [0, 3]]]) + np.array([origin, 0])
        target_corners = corners + np.array([1, 0])
        prediction_corners = np.vstack(
            [corners, np.full_like(corners, np.nan, dtype=float)]
        )
        boxes = np.array([[0, 0, 2, 3]])
        targets = Detections(
            xyxy=boxes,
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: target_corners},
        )
        predictions = Detections(
            xyxy=np.repeat(boxes, 2, axis=0),
            class_id=np.array([0, 0]),
            confidence=np.array([0.9, 0.1]),
            data={ORIENTED_BOX_COORDINATES: prediction_corners},
        )
        metric = MeanAverageRecall(MetricTarget.ORIENTED_BOUNDING_BOXES)
        metric.max_detections = np.array([1])

        result = metric.update(predictions, targets).compute()

        overlap = oriented_box_iou_batch(target_corners, prediction_corners)[0, 0]
        np.testing.assert_array_equal(
            result.recall_per_class[0, 0], overlap >= result.iou_thresholds
        )

    @pytest.mark.parametrize("ranked", [True, False])
    def test_top_dense_masks_do_not_need_a_second_stack(self, ranked: bool) -> None:
        """Keep the last eligible match without copying every retained mask at once."""
        masks = np.zeros((101, 256, 256), dtype=bool)
        masks[:, :4, :4] = True
        masks[99] = False
        masks[99, 4:8, 4:8] = True
        boxes = np.tile([0, 0, 4, 4], (101, 1))
        boxes[99] = [4, 4, 8, 8]
        predictions = Detections(
            xyxy=boxes,
            confidence=np.linspace(1, 0, 101),
            class_id=np.zeros(101, dtype=int),
            mask=masks,
        )
        targets = predictions[99:100]
        assert isinstance(targets, Detections)
        inputs = predictions if ranked else predictions[::-1]
        assert isinstance(inputs, Detections)
        metric = MeanAverageRecall(MetricTarget.MASKS).update(inputs, targets)
        compute_iou = metric._compute_iou_matrix
        sizes: list[int] = []

        def record_rows(
            target_contents: np.ndarray, prediction_contents: np.ndarray
        ) -> np.ndarray:
            """Count rows without holding on to the masks between calls."""
            sizes.append(len(prediction_contents))
            return compute_iou(target_contents, prediction_contents)

        with patch.object(metric, "_compute_iou_matrix", record_rows):
            result, peak = peak_traced_bytes(metric.compute)

        assert sum(sizes) == 100
        assert peak < masks[:100].nbytes
        np.testing.assert_array_equal(result.recall_scores, [0.0, 0.0, 1.0])

    @pytest.mark.parametrize(
        ("metric_target", "compact"),
        [
            pytest.param(MetricTarget.BOXES, False, id="boxes"),
            pytest.param(MetricTarget.ORIENTED_BOUNDING_BOXES, False, id="oriented"),
            pytest.param(MetricTarget.MASKS, False, id="dense"),
            pytest.param(MetricTarget.MASKS, True, id="compact"),
        ],
    )
    def test_only_top_predictions_per_class_reach_iou(
        self, metric_target: MetricTarget, compact: bool
    ) -> None:
        """Keep the first tied box and the other class's low score at the cutoff."""
        boxes = np.array([[0, 0, 2, 2], [4, 0, 6, 2], [2, 0, 4, 2], [6, 0, 8, 2]])
        corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
        columns = np.arange(8)
        rows = (boxes[:, :1] <= columns) & (columns < boxes[:, 2:3])
        masks = np.repeat(rows[:, None, :], 2, axis=1)
        predictions = Detections(
            xyxy=boxes,
            confidence=np.array([0.8, 0.8, 0.1, 0.9]),
            class_id=np.array([0, 0, 1, 0]),
            data={ORIENTED_BOX_COORDINATES: corners},
            mask=CompactMask.from_dense(masks, boxes, (2, 8)) if compact else masks,
        )
        targets = predictions[[0, 2]]
        assert isinstance(targets, Detections)
        frame_context = Lock()
        predictions.metadata["frame_context"] = frame_context
        metric = MeanAverageRecall(metric_target)
        metric.max_detections = np.array([2, 1])

        with (
            patch.object(
                metric, "_compute_iou_matrix", wraps=metric._compute_iou_matrix
            ) as iou,
            patch.object(predictions, "select", wraps=predictions.select) as select,
        ):
            result = metric.update(predictions, targets).compute()

        # Selecting whole detections would also gather unrelated masks and data.
        select.assert_not_called()
        iou.assert_called_once()
        selected = iou.call_args.args[1]
        assert len(selected) == 3
        assert isinstance(selected, CompactMask) == compact
        assert predictions.metadata["frame_context"] is frame_context
        np.testing.assert_array_equal(result.recall_scores, [1.0, 0.5])

    @pytest.mark.parametrize(
        "metric_target",
        [MetricTarget.BOXES, MetricTarget.MASKS, MetricTarget.ORIENTED_BOUNDING_BOXES],
    )
    @pytest.mark.parametrize(
        "confidence",
        [
            pytest.param([0.9, 0.8], id="higher-score-first"),
            pytest.param([0.8, 0.9], id="higher-score-second"),
            pytest.param([0.9, 0.9], id="tied-scores"),
        ],
    )
    def test_overlapping_targets_match_in_confidence_order(
        self,
        metric_target: MetricTarget,
        confidence: list[float],
    ) -> None:
        """Higher-scored detections get first choice of overlapping targets."""
        target_boxes = np.array([[0, 0, 100, 100], [10, 0, 110, 100]], dtype=np.float32)
        predicted_boxes = np.array(
            [[15, 0, 115, 100], [10, 0, 110, 100]], dtype=np.float32
        )
        targets = Detections(xyxy=target_boxes, class_id=np.array([0, 0]))
        predictions = Detections(
            xyxy=predicted_boxes,
            confidence=np.array(confidence, dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        for detections in (targets, predictions):
            if metric_target == MetricTarget.MASKS:
                detections.mask = np.zeros((2, 100, 150), dtype=bool)
                for index, (x1, y1, x2, y2) in enumerate(detections.xyxy.astype(int)):
                    detections.mask[index, y1:y2, x1:x2] = True
            elif metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
                boxes = detections.xyxy
                detections.data[ORIENTED_BOX_COORDINATES] = boxes[
                    :, [0, 1, 2, 1, 2, 3, 0, 3]
                ].reshape(2, 4, 2)

        result = MeanAverageRecall(metric_target).update(predictions, targets).compute()

        # These oriented boxes are axis aligned, so bbox evaluation is equivalent.
        reference_target = metric_target
        if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
            reference_target = MetricTarget.BOXES
        reference = evaluate_detections(predictions, targets, reference_target)
        assert result.large_objects is not None
        np.testing.assert_allclose(result.recall_scores, reference.stats[6:9])
        np.testing.assert_allclose(
            result.large_objects.recall_scores,
            reference.eval["recall"][:, :, 3, :].mean(axis=(0, 1)),
        )

    @pytest.mark.parametrize(
        "metric_target",
        [MetricTarget.BOXES, MetricTarget.MASKS, MetricTarget.ORIENTED_BOUNDING_BOXES],
    )
    @pytest.mark.parametrize("ignore_field", [None, ISCROWD_DATA_FIELD, "ignore"])
    def test_equal_iou_targets_follow_coco_tie_rule(
        self, metric_target: MetricTarget, ignore_field: str | None
    ) -> None:
        """COCO's last-target tie preserves later matches beside ignored regions."""
        target_boxes = [[0, 0, 10, 10], [10, 0, 20, 10]]
        target_data: dict[str, np.ndarray | list[Any]] = {}
        if ignore_field is not None:
            target_boxes.append([0, 0, 20, 10])
            target_data[ignore_field] = np.array([0, 0, 1])
        targets = Detections(
            xyxy=np.array(target_boxes, dtype=np.float32),
            class_id=np.zeros(len(target_boxes), dtype=np.int32),
            data=target_data,
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, 20, 10], [0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        for detections in (targets, predictions):
            if metric_target == MetricTarget.MASKS:
                detections.mask = np.zeros((len(detections), 10, 20), dtype=bool)
                for index, (x1, y1, x2, y2) in enumerate(detections.xyxy.astype(int)):
                    detections.mask[index, y1:y2, x1:x2] = True
            elif metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
                detections.data[ORIENTED_BOX_COORDINATES] = detections.xyxy[
                    :, [0, 1, 2, 1, 2, 3, 0, 3]
                ].reshape(len(detections), 4, 2)

        result = MeanAverageRecall(metric_target).update(predictions, targets).compute()

        assert result.small_objects is not None
        np.testing.assert_allclose(result.recall_scores, [0.05, 0.55, 0.55])
        np.testing.assert_allclose(
            result.small_objects.recall_scores, [0.05, 0.55, 0.55]
        )


@pytest.fixture
def complex_scenario_targets() -> list[np.ndarray]:
    """Ground truth for complex multi-image scenario.

    15 images with varying object counts and classes.
    Total: class_0=17, class_1=19 objects.
    """
    return [
        # img 0 (2 GT: c0, c1)
        np.array(
            [
                [100, 120, 260, 400, 1.0, 0],
                [500, 200, 760, 640, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 1 (3 GT: c0, c0, c1)
        np.array(
            [
                [50, 60, 180, 300, 1.0, 0],
                [210, 70, 340, 310, 1.0, 0],
                [400, 90, 620, 360, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 2 (1 GT: c1)
        np.array(
            [
                [320, 200, 540, 520, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 3 (4 GT: c0, c1, c0, c1)
        np.array(
            [
                [100, 100, 240, 340, 1.0, 0],
                [260, 110, 410, 350, 1.0, 1],
                [430, 120, 580, 360, 1.0, 0],
                [600, 130, 760, 370, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 4 (2 GT: c0, c0)
        np.array(
            [
                [120, 400, 260, 700, 1.0, 0],
                [300, 420, 480, 720, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 5 (3 GT: c1, c1, c1)
        np.array(
            [
                [50, 50, 200, 260, 1.0, 1],
                [230, 60, 380, 270, 1.0, 1],
                [410, 70, 560, 280, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 6 (1 GT: c0)
        np.array(
            [
                [600, 60, 780, 300, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 7 (5 GT: c0, c1, c1, c0, c1)
        np.array(
            [
                [60, 360, 180, 600, 1.0, 0],
                [200, 350, 340, 590, 1.0, 1],
                [360, 340, 500, 580, 1.0, 1],
                [520, 330, 660, 570, 1.0, 0],
                [680, 320, 820, 560, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 8 (2 GT: c1, c1)
        np.array(
            [
                [100, 100, 220, 300, 1.0, 1],
                [260, 110, 380, 310, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 9 (1 GT: c0)
        np.array(
            [
                [420, 400, 600, 700, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 10 (4 GT: c0, c1, c1, c0)
        np.array(
            [
                [50, 500, 180, 760, 1.0, 0],
                [200, 500, 350, 760, 1.0, 1],
                [370, 500, 520, 760, 1.0, 1],
                [540, 500, 690, 760, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 11 (2 GT: c1, c0)
        np.array(
            [
                [150, 150, 300, 420, 1.0, 1],
                [330, 160, 480, 430, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 12 (3 GT: c0, c1, c1)
        np.array(
            [
                [600, 200, 760, 460, 1.0, 0],
                [100, 220, 240, 480, 1.0, 1],
                [260, 230, 400, 490, 1.0, 1],
            ],
            dtype=np.float32,
        ),
        # img 13 (1 GT: c0)
        np.array(
            [
                [50, 50, 190, 250, 1.0, 0],
            ],
            dtype=np.float32,
        ),
        # img 14 (2 GT: c1, c0)
        np.array(
            [
                [420, 80, 560, 300, 1.0, 1],
                [580, 90, 730, 310, 1.0, 0],
            ],
            dtype=np.float32,
        ),
    ]


@pytest.fixture
def complex_scenario_predictions() -> list[np.ndarray]:
    """Predictions for complex multi-image scenario.

    15 images with varying detection quality:
    - True positives, false positives, false negatives
    - Class mismatches and IoU variations
    - Different confidence levels
    """
    return [
        # img 0: 2 TP + 1 class mismatch FP
        np.array(
            [
                [102, 118, 258, 398, 0.94, 0],  # TP (c0)
                [500, 200, 760, 640, 0.90, 1],  # TP (c1)
                [100, 120, 260, 400, 0.55, 1],  # FP (class mismatch)
            ],
            dtype=np.float32,
        ),
        # img 1: TPs for two c0, miss c1 (FN) + background FP
        np.array(
            [
                [50, 60, 180, 300, 0.91, 0],  # TP (c0)
                [210, 70, 340, 310, 0.88, 0],  # TP (c0)
                [600, 400, 720, 560, 0.42, 1],  # FP (no GT nearby)
            ],
            dtype=np.float32,
        ),
        # img 2: Low-IoU (miss) + random FP
        np.array(
            [
                [300, 180, 500, 430, 0.83, 1],  # Low IoU (shifted, suppose < threshold)
                [50, 50, 140, 140, 0.30, 0],  # FP
            ],
            dtype=np.float32,
        ),
        # img 3: Only match two (others FN) + one mismatch
        np.array(
            [
                [100, 100, 240, 340, 0.90, 0],  # TP (c0)
                [260, 110, 410, 350, 0.87, 1],  # TP (c1)
                [430, 120, 580, 360, 0.70, 1],  # FP (class mismatch; GT is c0)
            ],
            dtype=np.float32,
        ),
        # img 4: No predictions (2 FN)
        np.array([], dtype=np.float32).reshape(0, 6),
        # img 5: All three matched + class mismatch
        np.array(
            [
                [50, 50, 200, 260, 0.95, 1],  # TP (c1)
                [230, 60, 380, 270, 0.92, 1],  # TP (c1)
                [410, 70, 560, 280, 0.90, 1],  # TP (c1)
                [50, 50, 200, 260, 0.40, 0],  # FP (class mismatch)
            ],
            dtype=np.float32,
        ),
        # img 6: Wrong class over GT (0 recall)
        np.array(
            [
                [600, 60, 780, 300, 0.89, 1],  # FP (class mismatch)
            ],
            dtype=np.float32,
        ),
        # img 7: 3 TP, 1 miss (only 3/5 recalled)
        np.array(
            [
                [60, 360, 180, 600, 0.93, 0],  # TP (c0)
                [200, 350, 340, 590, 0.90, 1],  # TP (c1)
                [360, 340, 500, 580, 0.88, 1],  # TP (c1)
                [520, 330, 660, 570, 0.50, 1],  # FP (class mismatch; GT is c0)
            ],
            dtype=np.float32,
        ),
        # img 8: 2 TP
        np.array(
            [
                [100, 100, 220, 300, 0.96, 1],  # TP
                [262, 112, 378, 308, 0.89, 1],  # TP
            ],
            dtype=np.float32,
        ),
        # img 9: 1 TP + 1 FP
        np.array(
            [
                [418, 398, 602, 702, 0.86, 0],  # TP
                [100, 100, 140, 160, 0.33, 1],  # FP
            ],
            dtype=np.float32,
        ),
        # img 10: Perfect (all 4 TP)
        np.array(
            [
                [50, 500, 180, 760, 0.94, 0],  # TP
                [200, 500, 350, 760, 0.93, 1],  # TP
                [370, 500, 520, 760, 0.92, 1],  # TP
                [540, 500, 690, 760, 0.91, 0],  # TP
            ],
            dtype=np.float32,
        ),
        # img 11: 1 TP, 1 low IoU (FN remains) + FP
        np.array(
            [
                [150, 150, 300, 420, 0.90, 1],  # TP (c1)
                [
                    332,
                    162,
                    478,
                    428,
                    0.58,
                    0,
                ],  # TP? (slight shift) treat as TP if IoU high enough; assume OK
                [148, 148, 298, 415, 0.52, 0],  # FP (class mismatch over c1)
            ],
            dtype=np.float32,
        ),
        # img 12: 2 TP + 1 miss (one c1 missed)
        np.array(
            [
                [600, 200, 760, 460, 0.92, 0],  # TP
                [100, 220, 240, 480, 0.90, 1],  # TP
                [260, 230, 400, 490, 0.40, 0],  # FP (class mismatch; GT is c1)
            ],
            dtype=np.float32,
        ),
        # img 13: No predictions (1 FN)
        np.array([], dtype=np.float32).reshape(0, 6),
        # img 14: Class swapped (0 recall) + one correct + one FP
        np.array(
            [
                [420, 80, 560, 300, 0.88, 0],  # FP (class mismatch; GT is c1)
                [580, 90, 730, 310, 0.86, 1],  # FP (class mismatch; GT is c0)
            ],
            dtype=np.float32,
        ),
    ]


def _two_class_two_image_detections() -> tuple[list[Detections], list[Detections]]:
    """Scenario: 2 images, each with one perfect detection per class.

    The most confident class differs between the images, so an image-wide
    detection limit would keep a different class in each image.

    Returns:
        tuple: `(predictions, targets)`
            - Image 1: `class_0` (conf=0.9) > `class_1` (conf=0.8)
            - Image 2: `class_1` (conf=0.95) > `class_0` (conf=0.7)
    """
    targets = [
        Detections(
            xyxy=np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32),
            class_id=np.array([0, 1], dtype=np.int32),
        ),
        Detections(
            xyxy=np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32),
            class_id=np.array([0, 1], dtype=np.int32),
        ),
    ]

    predictions = [
        Detections(
            xyxy=np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([0, 1], dtype=np.int32),
        ),
        Detections(
            xyxy=np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32),
            confidence=np.array([0.7, 0.95], dtype=np.float32),
            class_id=np.array([0, 1], dtype=np.int32),
        ),
    ]

    return predictions, targets


def _three_class_single_image_detections() -> tuple[list[Detections], list[Detections]]:
    """Scenario: 1 image with 3 classes, one perfect detection per class.

    An image-wide detection limit would count only the most confident of them,
    while COCO counts the top detection of every class.

    Returns:
        tuple: `(predictions, targets)`
            - Single image with 3 perfect detections
            - Confidences: `[0.9, 0.8, 0.7]` for classes `[0, 1, 2]`
    """
    targets = [
        Detections(
            xyxy=np.array(
                [[10, 10, 50, 50], [60, 60, 100, 100], [110, 110, 150, 150]],
                dtype=np.float32,
            ),
            class_id=np.array([0, 1, 2], dtype=np.int32),
        )
    ]

    predictions = [
        Detections(
            xyxy=np.array(
                [[10, 10, 50, 50], [60, 60, 100, 100], [110, 110, 150, 150]],
                dtype=np.float32,
            ),
            confidence=np.array([0.9, 0.8, 0.7], dtype=np.float32),
            class_id=np.array([0, 1, 2], dtype=np.int32),
        )
    ]

    return predictions, targets


@pytest.mark.parametrize(
    "missing_attribute",
    ["predictions_class_id", "targets_class_id", "predictions_confidence"],
)
def test_compute_value_error_for_missing_required_fields_after_update(
    missing_attribute: str,
) -> None:
    """Raises ValueError when required detection fields are missing."""
    metric = MeanAverageRecall()
    boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
    class_id = np.array([0], dtype=np.int32)
    confidence = np.array([0.9], dtype=np.float32)

    predictions = Detections(
        xyxy=boxes,
        confidence=confidence,
        class_id=class_id,
    )
    targets = Detections(
        xyxy=boxes,
        class_id=class_id,
    )

    if missing_attribute == "predictions_class_id":
        predictions = Detections(
            xyxy=boxes,
            confidence=confidence,
        )
    elif missing_attribute == "targets_class_id":
        targets = Detections(xyxy=boxes)
    else:
        predictions = Detections(
            xyxy=boxes,
            class_id=class_id,
        )

    with pytest.raises(ValueError, match="MeanAverageRecall metric requires"):
        metric.update(predictions, targets).compute()


def test_mask_content_preserves_compact_mask() -> None:
    """CompactMask inputs stay compact for mask IoU."""
    dense_mask = np.zeros((1, 4, 5), dtype=bool)
    dense_mask[0, 1:3, 1:4] = True
    xyxy = np.array([[1, 1, 4, 3]], dtype=np.float64)
    compact_mask = CompactMask.from_dense(
        dense_mask, xyxy=xyxy, image_shape=dense_mask.shape[1:]
    )
    detections = Detections(xyxy=xyxy, mask=compact_mask)
    metric = MeanAverageRecall(metric_target=MetricTarget.MASKS)

    content = metric._detections_content(detections)

    assert content is compact_mask


def test_compute_with_compact_mask_matches_dense() -> None:
    """MeanAverageRecall.compute() yields same recall_scores for CompactMask."""
    masks = np.zeros((1, 50, 50), dtype=bool)
    masks[0, 10:20, 10:20] = True
    xyxy = np.array([[10, 10, 19, 19]], dtype=np.float64)
    cm = CompactMask.from_dense(masks, xyxy, image_shape=(50, 50))
    det_dense = Detections(
        xyxy=xyxy, mask=masks, confidence=np.array([0.9]), class_id=np.array([0])
    )
    det_compact = Detections(
        xyxy=xyxy, mask=cm, confidence=np.array([0.9]), class_id=np.array([0])
    )
    metric = MeanAverageRecall(metric_target=MetricTarget.MASKS)

    r_dense = metric.update(det_dense, det_dense).compute()
    metric.reset()
    r_compact = metric.update(det_compact, det_compact).compute()

    np.testing.assert_allclose(r_dense.recall_scores, r_compact.recall_scores)


def test_single_perfect_detection() -> None:
    """Test that a single perfect detection yields 1.0 recall."""
    detections = Detections(
        xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)
    metric.update([detections], [detections])
    result = metric.compute()

    # For a single GT, if it's recalled, the score is 1.0 across all K
    expected = np.array([1.0, 1.0, 1.0])
    np.testing.assert_almost_equal(result.recall_scores, expected, decimal=6)


@pytest.mark.parametrize(
    ("ignore_field", "target_class_ids"),
    [
        pytest.param(ISCROWD_DATA_FIELD, [0, 0], id="crowd-target"),
        pytest.param("ignore", [0, 0], id="ignored-target"),
        # A class whose every target is a crowd region does not score zero recall.
        pytest.param(ISCROWD_DATA_FIELD, [0, 1], id="class-with-only-crowd-targets"),
    ],
)
def test_crowd_or_ignored_target_is_not_counted_as_miss(
    ignore_field: str, target_class_ids: list[int]
) -> None:
    """A COCO ignore region (crowd or ignore flag) is left out of recall."""
    targets = Detections(
        xyxy=np.array([[0, 0, 50, 50], [100, 0, 200, 100]], dtype=np.float32),
        class_id=np.array(target_class_ids, dtype=np.int32),
        data={ignore_field: np.array([0, 1])},
    )
    predictions = Detections(
        xyxy=np.array([[0, 0, 50, 50]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)

    result = metric.update(predictions, targets).compute()

    np.testing.assert_almost_equal(result.recall_scores, [1.0, 1.0, 1.0])
    assert result.matched_classes.tolist() == [0]


def test_recall_per_class_keeps_each_max_detection_cutoff() -> None:
    """Per-class recall must expose @1, @10 and @100 instead of only @100."""
    predictions = Detections(
        xyxy=np.array(
            [[0, 0, 10, 10], [100, 100, 110, 110], [20, 20, 30, 30]],
            dtype=np.float32,
        ),
        confidence=np.array([0.5, 0.9, 0.8], dtype=np.float32),
        class_id=np.array([0, 1, 1], dtype=np.int32),
    )
    targets = Detections(
        xyxy=np.array(
            [[0, 0, 10, 10], [20, 20, 30, 30]],
            dtype=np.float32,
        ),
        class_id=np.array([0, 1], dtype=np.int32),
    )
    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)

    result = metric.update([predictions], [targets]).compute()

    # Class 1 ranks a false positive first, so only its top-2 contain the true
    # positive. Class 0 is recalled at every cutoff although it scores lowest.
    assert result.recall_per_class.shape == (3, 2, 10)
    np.testing.assert_allclose(result.recall_per_class[0, :, 0], [1.0, 0.0])
    np.testing.assert_allclose(result.recall_per_class[1, :, 0], [1.0, 1.0])
    np.testing.assert_allclose(result.recall_per_class[2, :, 0], [1.0, 1.0])


def test_empty_inputs_keep_max_detection_axis() -> None:
    """Empty inputs must keep mAR result shapes aligned with max detections."""
    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)

    result = metric.update([Detections.empty()], [Detections.empty()]).compute()

    assert result.recall_scores.shape == result.max_detections.shape
    assert result.recall_per_class.shape == (
        result.max_detections.shape[0],
        0,
        result.iou_thresholds.shape[0],
    )
    np.testing.assert_allclose(
        result.recall_scores,
        np.full(result.max_detections.shape[0], -1.0),
    )
    assert result.mAR_at_1 == -1.0
    assert result.mAR_at_10 == -1.0
    assert result.mAR_at_100 == -1.0
    assert result.matched_classes.shape == (0,)


@pytest.mark.parametrize(
    "targets",
    [
        pytest.param(Detections.empty(), id="no-targets"),
        pytest.param(
            Detections(
                xyxy=np.array([[0, 0, 200, 200]], dtype=np.float32),
                class_id=np.array([0], dtype=np.int32),
            ),
            id="only-large-targets",
        ),
    ],
)
def test_results_without_targets_match_coco_sentinel(targets: Detections) -> None:
    """MAR without targets is `-1`, like COCO AR and `MeanAveragePrecision`."""
    predictions = Detections(
        xyxy=np.array([[0, 0, 200, 200]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )

    result = MeanAverageRecall().update(predictions, targets).compute()

    reference = evaluate_detections(predictions, targets)
    np.testing.assert_allclose(result.recall_scores, reference.stats[6:9])
    assert result.small_objects is not None
    assert result.medium_objects is not None
    assert result.large_objects is not None
    np.testing.assert_allclose(
        [
            result.small_objects.mAR_at_100,
            result.medium_objects.mAR_at_100,
            result.large_objects.mAR_at_100,
        ],
        reference.stats[9:12],
    )


def test_empty_prediction_without_class_id_misses_targets() -> None:
    """An empty prediction without `class_id` counts its image's target as missed."""
    box = np.array([[0, 0, 10, 10]], dtype=np.float32)
    predictions = [
        Detections(xyxy=box, class_id=np.array([0]), confidence=np.array([0.9])),
        Detections(xyxy=np.empty((0, 4))),
    ]
    targets = [
        Detections(xyxy=box, class_id=np.array([0])),
        Detections(xyxy=box, class_id=np.array([0])),
    ]

    result = MeanAverageRecall().update(predictions, targets).compute()

    reference = evaluate_detections(predictions, targets)
    np.testing.assert_allclose(result.recall_scores, reference.stats[6:9])
    assert result.mAR_at_100 == pytest.approx(0.5)


def test_medium_bucket_scores_target_matched_small_prediction() -> None:
    """Medium-object mAR keeps valid matches even if the prediction is small."""
    predictions = Detections(
        xyxy=np.array([[0, 0, 31, 31]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    targets = Detections(
        xyxy=np.array([[0, 0, 32, 32]], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )

    result = (
        MeanAverageRecall(metric_target=MetricTarget.BOXES)
        .update(
            [predictions],
            [targets],
        )
        .compute()
    )

    assert result.medium_objects is not None
    assert result.medium_objects.mAR_at_1 == pytest.approx(0.9)
    assert result.medium_objects.mAR_at_10 == pytest.approx(0.9)
    assert result.medium_objects.mAR_at_100 == pytest.approx(0.9)


@pytest.mark.parametrize(
    "missing_attribute",
    ["predictions_class_id", "targets_class_id", "predictions_confidence"],
)
def test_compute_value_error_for_missing_required_fields(
    missing_attribute: str,
) -> None:
    """Test compute raises ValueError when required fields are missing."""
    metric = MeanAverageRecall()
    boxes = np.array([[10, 10, 50, 50]], dtype=np.float32)
    class_id = np.array([0], dtype=np.int32)
    confidence = np.array([0.9], dtype=np.float32)

    predictions = Detections(
        xyxy=boxes,
        confidence=confidence,
        class_id=class_id,
    )
    targets = Detections(
        xyxy=boxes,
        class_id=class_id,
    )

    if missing_attribute == "predictions_class_id":
        predictions = Detections(
            xyxy=boxes,
            confidence=confidence,
        )
    elif missing_attribute == "targets_class_id":
        targets = Detections(xyxy=boxes)
    else:
        predictions = Detections(
            xyxy=boxes,
            class_id=class_id,
        )

    with pytest.raises(ValueError, match="MeanAverageRecall metric requires"):
        metric.update(predictions, targets).compute()


def test_complex_integration_scenario(
    complex_scenario_predictions: list[np.ndarray],
    complex_scenario_targets: list[np.ndarray],
) -> None:
    """Test integration scenario with multiple images and varying performance."""

    def mock_detections_list(boxes_list: list[np.ndarray]) -> list[Detections]:
        """Convert fixture arrays to aligned detections."""
        return [
            Detections(
                xyxy=boxes[:, :4],
                confidence=boxes[:, 4],
                class_id=boxes[:, 5].astype(int),
            )
            for boxes in boxes_list
        ]

    predictions_list = mock_detections_list(complex_scenario_predictions)
    targets_list = mock_detections_list(complex_scenario_targets)

    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)
    metric.update(predictions_list, targets_list)
    result = metric.compute()

    reference = evaluate_detections(predictions_list, targets_list)
    np.testing.assert_allclose(result.recall_scores, reference.stats[6:9], atol=1e-6)


def _two_targets_per_class_detections() -> tuple[Detections, Detections]:
    """Scenario: 1 image, 2 classes with two perfect detections each.

    `mAR @ 1` keeps one detection per class, so classes with two targets get half.
    """
    boxes = np.array(
        [[0, 0, 10, 10], [20, 20, 30, 30], [100, 0, 110, 10], [120, 20, 130, 30]],
        dtype=np.float32,
    )
    class_ids = np.array([0, 0, 1, 1], dtype=np.int32)
    targets = Detections(xyxy=boxes, class_id=class_ids)
    predictions = Detections(
        xyxy=boxes,
        confidence=np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32),
        class_id=class_ids,
    )
    return predictions, targets


def _tied_confidence_detections() -> tuple[Detections, Detections]:
    """Scenario: equal-confidence predictions rank in input order.

    COCO's stable sort keeps this order.
    """
    # Two score levels in an irregular order; NumPy's default sort reorders these ties.
    confidence = np.full(24, 0.5, dtype=np.float32)
    confidence[[5, 6, 8, 9, 11, 12, 13, 15, 20]] = 0.9
    boxes = np.tile(np.array([[500, 500, 510, 510]], dtype=np.float32), (24, 1))
    first_top_scored = int(np.argmax(confidence))
    boxes[first_top_scored] = [0, 0, 10, 10]
    targets = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        class_id=np.array([0], dtype=np.int32),
    )
    predictions = Detections(
        xyxy=boxes,
        confidence=confidence,
        class_id=np.zeros(24, dtype=np.int32),
    )
    return predictions, targets


def _close_confidence_detections(false_positives: int) -> tuple[Detections, Detections]:
    """Place a higher-scoring match last with scores that tie in float32."""
    count = false_positives + 1
    boxes = np.tile(np.array([[20, 20, 30, 30]], dtype=np.float32), (count, 1))
    boxes[-1] = [0, 0, 10, 10]
    confidence = np.full(count, 0.8, dtype=np.float64)
    confidence[-1] = 0.80000001
    predictions = Detections(
        xyxy=boxes, confidence=confidence, class_id=np.zeros(count, dtype=np.int32)
    )
    targets = Detections(xyxy=boxes[-1:], class_id=np.array([0]))
    return predictions, targets


def _confidence_against_iou_detections() -> tuple[Detections, Detections]:
    """Scenario: confidence order disagrees with IoU order.

    The higher-confidence prediction claims its best eligible target first.
    """
    targets = Detections(
        xyxy=np.array([[0, 0, 10, 10], [8, 0, 18, 10]], dtype=np.float32),
        class_id=np.array([0, 0], dtype=np.int32),
    )
    predictions = Detections(
        xyxy=np.array([[0, 0, 18, 10], [0, 0, 10, 10]], dtype=np.float32),
        confidence=np.array([0.9, 0.8], dtype=np.float32),
        class_id=np.array([0, 0], dtype=np.int32),
    )
    return predictions, targets


@pytest.mark.parametrize(
    ("build_detections", "metric_options"),
    [
        pytest.param(
            _two_class_two_image_detections,
            {"metric_target": MetricTarget.BOXES},
            id="per-class-across-images",
        ),
        pytest.param(
            _three_class_single_image_detections,
            {"metric_target": MetricTarget.BOXES},
            id="per-class-within-one-image",
        ),
        pytest.param(
            _two_targets_per_class_detections,
            {"metric_target": MetricTarget.BOXES},
            id="two-targets-per-class-in-one-image",
        ),
        pytest.param(
            _tied_confidence_detections, {}, id="tied-confidences-in-input-order"
        ),
        pytest.param(partial(_close_confidence_detections, 1), {}, id="float64-at-1"),
        pytest.param(partial(_close_confidence_detections, 10), {}, id="float64-at-10"),
        pytest.param(
            partial(_close_confidence_detections, 100), {}, id="float64-at-100"
        ),
        pytest.param(
            _confidence_against_iou_detections,
            {},
            id="confidence-order-against-iou-order",
        ),
    ],
)
def test_mar_at_k_matches_coco_ranking(
    build_detections: Callable[
        [], tuple[Detections | list[Detections], Detections | list[Detections]]
    ],
    metric_options: dict[str, Any],
) -> None:
    """`mAR @ K` limits and ranks predictions per class and image, as COCO does."""
    predictions, targets = build_detections()
    metric = MeanAverageRecall(**metric_options)

    result = metric.update(predictions, targets).compute()

    reference = evaluate_detections(predictions, targets)
    np.testing.assert_allclose(result.recall_scores, reference.stats[6:9])


@pytest.mark.parametrize(
    ("sorted_class_ids", "expected_ranks"),
    [
        pytest.param([0, 1, 0, 0, 1], [0, 0, 1, 2, 1], id="interleaved-classes"),
        pytest.param([3, 3, 3], [0, 1, 2], id="single-class"),
        pytest.param([2, 0, 1], [0, 0, 0], id="all-distinct-classes"),
        pytest.param([5], [0], id="single-prediction"),
    ],
)
def test_rank_within_class_counts_predictions_of_same_class(
    sorted_class_ids: list[int], expected_ranks: list[int]
) -> None:
    """Each prediction is ranked only among predictions of its own class."""
    class_ids = np.array(sorted_class_ids, dtype=np.int32)

    ranks = MeanAverageRecall._rank_within_class(class_ids)

    assert ranks.tolist() == expected_ranks


def test_dataset_split_integration(yolo_dataset_two_classes: dict[str, Any]) -> None:
    """Test mAR with a roboflow-format dataset loaded from disk.

    Uses a synthetic YOLO-format dataset loaded via DetectionDataset.from_yolo()
    to validate that the mAR metric works correctly with dataset splits - an
    important real-world use case.

    Scenarios tested:
    - Multiple images with varying object counts
    - Two classes with different distributions
    - Predictions with different confidence levels
    - mAR @ K correctly limits detections per class in each image
    """
    dataset_info = yolo_dataset_two_classes
    rng = np.random.default_rng(42)  # Match fixture seed for offset generation

    # Load dataset from YOLO format
    dataset = DetectionDataset.from_yolo(
        images_directory_path=dataset_info["images_dir"],
        annotations_directory_path=dataset_info["labels_dir"],
        data_yaml_path=dataset_info["data_yaml_path"],
    )

    assert len(dataset) == dataset_info["num_images"]
    assert dataset.classes == ["class_0", "class_1"]

    # Create predictions and targets from loaded dataset
    predictions_list = []
    targets_list = []

    for idx, (img_path, img, gt_detections) in enumerate(dataset):
        targets_list.append(gt_detections)

        # Create predictions based on GT with small offsets
        if len(gt_detections) > 0:
            pred_xyxy = gt_detections.xyxy.copy().astype(np.float32)
            # Add small random offset (±3 pixels)
            offset = rng.integers(-3, 4, pred_xyxy.shape).astype(np.float32)
            pred_xyxy = np.clip(pred_xyxy + offset, 0, 640)

            # Generate decreasing confidence scores
            assert gt_detections.class_id is not None
            num_preds = len(pred_xyxy)
            confidences = np.linspace(0.95, 0.65, num_preds, dtype=np.float32)

            predictions_list.append(
                Detections(
                    xyxy=pred_xyxy,
                    confidence=confidences,
                    class_id=gt_detections.class_id.copy(),
                )
            )
        else:
            predictions_list.append(Detections.empty())

    # Calculate mAR
    metric = MeanAverageRecall(metric_target=MetricTarget.BOXES)
    metric.update(predictions_list, targets_list)
    result = metric.compute()

    # Expected behavior validation
    expected_min_mar_at_100 = 0.8  # High recall with small offsets

    # Verify expected behavior
    assert 0.0 <= result.mAR_at_1 <= 1.0
    assert 0.0 <= result.mAR_at_10 <= 1.0
    assert 0.0 <= result.mAR_at_100 <= 1.0

    # mAR should increase with more detections considered
    assert result.mAR_at_1 <= result.mAR_at_10
    assert result.mAR_at_10 <= result.mAR_at_100

    # With good predictions (small offsets), expect high recall
    assert result.mAR_at_100 > expected_min_mar_at_100

    # mAR@1 should be lower than mAR@10 because images hold several objects of the
    # same class, and K=1 keeps only the top detection of each class
    assert result.mAR_at_1 < result.mAR_at_10


def test_mar_at_k_ignores_predictions_ranked_below_each_limit() -> None:
    """A prediction outside each top-K cutoff cannot take a target inside it."""
    targets = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        class_id=np.array([0]),
    )
    intermediate_predictions = np.tile(
        np.array([[20, 20, 30, 30]], dtype=np.float32), (9, 1)
    )
    predictions = Detections(
        xyxy=np.vstack(
            [
                np.array([[0, 0, 10, 14]], dtype=np.float32),
                intermediate_predictions,
                np.array([[0, 0, 10, 10]], dtype=np.float32),
            ]
        ),
        confidence=np.array(
            [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.1],
            dtype=np.float32,
        ),
        class_id=np.zeros(11, dtype=int),
    )

    result = MeanAverageRecall().update(predictions, targets).compute()

    # The tighter duplicate ranks 11th, so it must not displace the top prediction
    # at K=1 or K=10. Its IoU of 100/140 matches five of ten thresholds.
    assert result.mAR_at_1 == pytest.approx(0.5)
    assert result.mAR_at_10 == pytest.approx(0.5)
    assert result.mAR_at_100 == pytest.approx(1.0)


def test_greedy_matching_two_valid_pairs() -> None:
    """Greedy matching finds both TPs; np.unique style missed the second pair.

    IoU matrix: [[1.0, 0.667], [0.333, 0.538]]. At iou>=0.5 the optimal
    assignment is T0<->P0 and T1<->P1. mAR@100 at iou=0.5 is 1.0.
    """
    preds = Detections(
        xyxy=np.array([[40, 60, 380, 470], [108, 60, 448, 470]], dtype=np.float32),
        confidence=np.array([0.95, 0.90]),
        class_id=np.array([0, 0]),
    )
    targets = Detections(
        xyxy=np.array([[40, 60, 380, 470], [210, 60, 550, 470]], dtype=np.float32),
        class_id=np.array([0, 0]),
    )

    result = MeanAverageRecall().update(preds, targets).compute()

    # At iou=0.5 both pairs match (recall=1.0); IoU(T1,P1)=0.538 < 0.55 so only
    # the first threshold has 2 TPs. mAR@100 = (1.0 + 0.5*9) / 10 = 0.55.
    # The buggy np.unique algorithm gave 0.5 (only 1 TP even at iou=0.5).
    assert result.mAR_at_100 == pytest.approx(0.55)


class TestMeanAverageRecallCocoSizeBuckets:
    """MAR size buckets must match inclusive COCO / mAP ranges (issue #2846)."""

    @pytest.mark.parametrize(
        ("xyxy", "expected_recall"),
        [
            pytest.param([[0, 0, 32, 32]], [1.0, 1.0, -1.0], id="at-32"),
            pytest.param([[0, 0, 96, 96]], [-1.0, 1.0, 1.0], id="at-96"),
            pytest.param(
                [[0, 0, 32, 32], [0, 0, 96, 96]],
                [1.0, 1.0, 1.0],
                id="both-boundaries",
            ),
        ],
    )
    def test_boundary_area_belongs_to_both_coco_size_buckets(
        self, xyxy: list[list[float]], expected_recall: list[float]
    ) -> None:
        """Boundary-sized boxes count in both neighbouring COCO buckets."""
        boxes = np.array(xyxy, dtype=np.float32)
        class_id = np.zeros(len(boxes), dtype=np.int32)
        confidence = np.ones(len(boxes), dtype=np.float32)
        predictions = Detections(xyxy=boxes, confidence=confidence, class_id=class_id)
        targets = Detections(xyxy=boxes.copy(), class_id=class_id.copy())

        result = MeanAverageRecall().update(predictions, targets).compute()

        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        np.testing.assert_allclose(
            [
                result.small_objects.mAR_at_100,
                result.medium_objects.mAR_at_100,
                result.large_objects.mAR_at_100,
            ],
            expected_recall,
        )

    def test_float16_box_area_does_not_overflow(self) -> None:
        """A float16 256x256 box has a finite area and stays in the large bucket."""
        boxes = np.array([[0, 0, 256, 256]], dtype=np.float16)
        areas = get_detection_areas(Detections(xyxy=boxes))
        np.testing.assert_allclose(areas, [65536.0])

    def test_computes_per_image_iou_once_across_size_buckets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Caching per-image IoU avoids recomputing IoU per COCO size bucket."""
        import supervision.metrics.mean_average_recall as mar_mod
        from supervision.detection.overlap.iou import box_iou_batch as original_box_iou

        calls = 0

        def counting_box_iou(*args: Any, **kwargs: Any) -> np.ndarray:
            """Count box_iou_batch invocations while delegating to original."""
            nonlocal calls
            calls += 1
            return original_box_iou(*args, **kwargs)

        monkeypatch.setattr(mar_mod, "box_iou_batch", counting_box_iou)
        boxes = np.array(
            [
                [0, 0, 10, 10],  # small (100)
                [100, 100, 160, 160],  # medium (3600)
                [200, 200, 320, 320],  # large (14400)
            ],
            dtype=np.float32,
        )
        preds = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.8, 0.7], dtype=np.float32),
            class_id=np.array([0, 0, 1], dtype=np.int32),
        )
        targets = Detections(
            xyxy=boxes.copy(),
            class_id=np.array([0, 0, 1], dtype=np.int32),
        )

        result = mar_mod.MeanAverageRecall().update([preds], [targets]).compute()

        assert calls == 1
        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        assert result.mAR_at_100 == pytest.approx(1.0)
        assert result.small_objects.mAR_at_100 == pytest.approx(1.0)
        assert result.medium_objects.mAR_at_100 == pytest.approx(1.0)
        assert result.large_objects.mAR_at_100 == pytest.approx(1.0)

    def test_mask_target_raises_on_maskless_background_or_empty_preds(self) -> None:
        """MetricTarget.MASKS rejects maskless inputs even on background/empty sides."""
        maskless_preds = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            data={"area": np.array([400.0], dtype=np.float32)},
        )
        ignored_target = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            data={ISCROWD_DATA_FIELD: np.array([1])},
        )
        maskless_targets = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            data={"area": np.array([400.0], dtype=np.float32)},
        )

        with pytest.raises(ValueError, match="masks"):
            MeanAverageRecall(metric_target=MetricTarget.MASKS).update(
                maskless_preds, Detections.empty()
            ).compute()

        with pytest.raises(ValueError, match="masks"):
            MeanAverageRecall(metric_target=MetricTarget.MASKS).update(
                maskless_preds, ignored_target
            ).compute()

        with pytest.raises(ValueError, match="masks"):
            MeanAverageRecall(metric_target=MetricTarget.MASKS).update(
                Detections.empty(), maskless_targets
            ).compute()

    def test_any_size_excludes_targets_above_coco_max_area(self) -> None:
        """Check pycocotools parity for one finite oversized target."""
        predictions = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            confidence=np.array([0.9], dtype=np.float32),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32),
            class_id=np.array([0, 0], dtype=np.int32),
            data={AREA_DATA_FIELD: np.array([100.0, 1e5**2 + 1.0])},
        )

        coco_result = evaluate_detections(predictions, targets)
        result = MeanAverageRecall().update(predictions, targets).compute()

        assert result.mAR_at_100 == pytest.approx(float(coco_result.stats[8]))
        assert result.mAR_at_100 == pytest.approx(1.0)
        assert result.large_objects is not None
        assert result.large_objects.mAR_at_100 == pytest.approx(-1.0)

    def test_any_size_returns_minus_one_when_all_targets_exceed_coco_max_area(
        self,
    ) -> None:
        """All oversized targets leave no evaluable objects for overall mAR."""
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            data={AREA_DATA_FIELD: np.array([1e5**2 + 1.0])},
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0], dtype=np.int32),
            confidence=np.array([0.9], dtype=np.float32),
        )

        result = MeanAverageRecall().update(predictions, targets).compute()

        assert result.mAR_at_100 == pytest.approx(-1.0)


def _make_compact_rect(width: int, shape: tuple[int, int]) -> Detections:
    """Create a single-detection rectangular CompactMask on the given canvas."""
    mask = CompactMask.from_crops(
        [np.ones((100, width), dtype=bool)],
        np.array([[0, 0]]),
        shape,
    )
    return Detections(
        xyxy=np.array([[0, 0, width, 100]], dtype=np.float32),
        mask=mask,
        class_id=np.array([0]),
        confidence=np.array([0.9]),
    )


_MASK_METRIC_CASES = [
    pytest.param(Precision, "precision_scores", id="precision"),
    pytest.param(Recall, "recall_scores", id="recall"),
    pytest.param(F1Score, "f1_scores", id="f1"),
    pytest.param(MeanAverageRecall, "recall_per_class", id="mar"),
]


def _assert_mask_score(
    result: Any, score_field: str, threshold_index: int, expected: float
) -> None:
    """Check the score of the single class 0 at one IoU threshold."""
    np.testing.assert_array_equal(result.matched_classes, [0])
    scores = np.asarray(getattr(result, score_field))[..., threshold_index]
    # An empty class axis would match any expected score.
    assert scores.size > 0
    np.testing.assert_allclose(scores, expected)


@pytest.mark.parametrize(("metric_class", "score_field"), _MASK_METRIC_CASES)
@pytest.mark.parametrize(
    ("shape", "width", "threshold_index"),
    [
        pytest.param((1080, 1920), 60, 2, id="1080p-060"),
        pytest.param((1080, 1920), 70, 4, id="1080p-070"),
        pytest.param((4320, 7680), 60, 2, id="8k-060"),
        pytest.param((4320, 7680), 70, 4, id="8k-070"),
    ],
)
def test_compact_mask_matches_exact_iou_thresholds(
    metric_class: type[Precision | Recall | F1Score | MeanAverageRecall],
    score_field: str,
    shape: tuple[int, int],
    width: int,
    threshold_index: int,
) -> None:
    """Match exact IoU thresholds consistently on 1080p and 8K CompactMask canvases."""
    pred, gt = _make_compact_rect(width, shape), _make_compact_rect(100, shape)
    result = metric_class(MetricTarget.MASKS).update(pred, gt).compute()

    _assert_mask_score(result, score_field, threshold_index, expected=1.0)


@pytest.mark.parametrize(("metric_class", "score_field"), _MASK_METRIC_CASES)
@pytest.mark.parametrize("target_dense", [False, True])
def test_small_dense_mask_matches_exact_threshold(
    metric_class: type[Precision | Recall | F1Score | MeanAverageRecall],
    score_field: str,
    target_dense: bool,
) -> None:
    """Match a 0.70 IoU when predictions use dense masks."""
    pred = _make_compact_rect(70, (1080, 1920))
    gt = _make_compact_rect(100, (1080, 1920))
    pred.mask = np.asarray(pred.mask)
    gt.mask = np.asarray(gt.mask) if target_dense else gt.mask

    result = metric_class(MetricTarget.MASKS).update(pred, gt).compute()

    _assert_mask_score(result, score_field, threshold_index=4, expected=1.0)


@pytest.mark.parametrize(("metric_class", "score_field"), _MASK_METRIC_CASES)
def test_large_canvas_compact_mask_does_not_round_up_below_threshold(
    metric_class: type[Precision | Recall | F1Score | MeanAverageRecall],
    score_field: str,
) -> None:
    """Keep an IoU that rounds up in float32 below the 0.75 threshold."""
    shape = (8192, 8192)
    area = shape[0] * shape[1]
    overlap = 3 * area // 4 - 1
    crop_shapes = np.array([shape], dtype=np.int32)
    offsets = np.array([[0, 0]], dtype=np.int32)
    pred = Detections(
        xyxy=np.array([[0, 0, shape[1], shape[0]]], dtype=np.float32),
        mask=CompactMask(
            [np.array([0, overlap, area - overlap], dtype=np.int32)],
            crop_shapes,
            offsets,
            shape,
        ),
        class_id=np.array([0]),
        confidence=np.array([0.9]),
    )
    gt = Detections(
        xyxy=np.array([[0, 0, shape[1], shape[0]]], dtype=np.float32),
        mask=CompactMask(
            [np.array([0, area], dtype=np.int32)], crop_shapes, offsets, shape
        ),
        class_id=np.array([0]),
    )
    result = metric_class(MetricTarget.MASKS).update(pred, gt).compute()

    _assert_mask_score(result, score_field, threshold_index=5, expected=0.0)


@pytest.mark.parametrize(("metric_class", "score_field"), _MASK_METRIC_CASES)
def test_large_mask_metric_preserves_float32_threshold_grid(
    metric_class: type[Precision | Recall | F1Score | MeanAverageRecall],
    score_field: str,
) -> None:
    """Keep nominal thresholds in float32 while matching exact large-mask IoU."""
    pred, gt = (
        _make_compact_rect(85, (4320, 7680)),
        _make_compact_rect(100, (4320, 7680)),
    )

    result = metric_class(MetricTarget.MASKS).update(pred, gt).compute()

    assert result.iou_thresholds.dtype == np.float32
    np.testing.assert_array_equal(
        result.iou_thresholds, np.linspace(0.5, 0.95, 10, dtype=np.float32)
    )
    _assert_mask_score(result, score_field, threshold_index=7, expected=1.0)


def test_precision_retains_custom_threshold_above_overlap() -> None:
    """Reject 0.75 IoU at a cutoff that would round down to 0.75."""
    shape = (4320, 7680)
    pred, gt = _make_compact_rect(75, shape), _make_compact_rect(100, shape)
    custom_thresholds = np.array([0.751], dtype=np.float64)
    stats_by_size: dict[ObjectSizeCategory, list[Any]] = {ObjectSizeCategory.ANY: []}
    precision = Precision(MetricTarget.MASKS)

    precision._collect_image_stats(
        predictions=pred,
        targets=gt,
        size_categories=(ObjectSizeCategory.ANY,),
        iou_thresholds=custom_thresholds,
        stats_by_size=stats_by_size,
    )

    matches, *_ = stats_by_size[ObjectSizeCategory.ANY][0]
    assert not bool(matches[0, 0])


def test_mean_average_recall_retains_custom_threshold_above_overlap() -> None:
    """Reject 0.75 IoU at a cutoff that would round down to 0.75."""
    mar = MeanAverageRecall(MetricTarget.MASKS)
    custom_thresholds = np.array([0.751], dtype=np.float64)

    matches = mar._match_top_predictions(
        sorted_prediction_class_ids=np.array([0], dtype=np.int32),
        class_ranks=np.array([0], dtype=np.int64),
        target_class_ids=np.array([0], dtype=np.int32),
        sorted_iou=np.array([[0.75]], dtype=np.float64),
        iou_thresholds=custom_thresholds,
    )

    assert not bool(matches[0, 0, 0])
