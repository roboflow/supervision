"""Tests for confidence thresholding across the F1 score, precision and recall."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose

from supervision.config import ISCROWD_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.metrics import (
    AveragingMethod,
    ConfidenceThresholdResult,
    F1Score,
    MetricTarget,
    Precision,
    Recall,
)


def _filter_by_confidence(
    predictions_list: list[Detections], threshold: float
) -> list[Detections]:
    """Filter each frame's predictions by ``confidence >= threshold``."""
    filtered: list[Detections] = []
    for pred in predictions_list:
        if len(pred) == 0 or pred.confidence is None:
            filtered.append(pred)
        else:
            keep = pred.confidence >= threshold
            filtered.append(cast(Detections, pred[keep]))
    return filtered


def _recomputed_per_class_scores(
    metric_cls: type[F1Score | Precision | Recall],
    averaging: AveragingMethod,
    preds: list[Detections],
    targets: list[Detections],
    opt: ConfidenceThresholdResult,
) -> npt.NDArray[np.float64]:
    """Recompute the sweep's per-class curves at IoU 0.5 from filtered predictions.

    A class that a cutoff filters out of the recomputed result scores ``0.0``, the value
    the sweep reports for it.
    """
    per_class_attr = {
        F1Score: "f1_per_class",
        Precision: "precision_per_class",
        Recall: "recall_per_class",
    }[metric_cls]
    class_rows = {
        class_id: row for row, class_id in enumerate(opt.matched_classes.tolist())
    }
    expected = np.zeros_like(opt.per_class_scores)
    for column, cutoff in enumerate(opt.thresholds.tolist()):
        result = (
            metric_cls(averaging_method=averaging)
            .update(_filter_by_confidence(preds, cutoff), targets)
            .compute()
        )
        per_class = getattr(result, per_class_attr)
        for row, class_id in enumerate(result.matched_classes.tolist()):
            expected[class_rows[class_id], column] = per_class[row, 0]
    return expected


def _detections_with_all_geometries(
    boxes: list[list[int]], **fields: Any
) -> Detections:
    """Build detections whose masks and oriented corners cover the given boxes."""
    xyxy = np.array(boxes, dtype=np.float32)
    masks = np.zeros((len(boxes), 64, 64), dtype=bool)
    for mask, (x_min, y_min, x_max, y_max) in zip(masks, boxes):
        mask[y_min:y_max, x_min:x_max] = True
    corners = xyxy[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    return Detections(
        xyxy=xyxy, mask=masks, data={ORIENTED_BOX_COORDINATES: corners}, **fields
    )


def _highest_best_cutoff(thresholds: list[float], scores: list[float]) -> float:
    """Return the highest cutoff among those reaching the best score."""
    best_score = max(scores)
    return max(t for t, s in zip(thresholds, scores) if s == best_score)


class TestConfidenceThresholdOptimization:
    """Tests verifying exact mathematical parity and optimal cutoffs."""

    @pytest.fixture
    def dataset_batches(self) -> tuple[list[Detections], list[Detections]]:
        """Multi-image dataset with ties, false positives, crowd and pred-only class."""
        preds = [
            Detections(
                xyxy=np.array(
                    [
                        [0, 0, 20, 20],  # cls 0 TP (conf 0.90)
                        [30, 0, 50, 20],  # cls 0 FP (conf 0.60)
                        [60, 0, 80, 20],  # cls 1 TP (conf 0.40)
                        [90, 0, 110, 20],  # cls 2 pred-only FP (conf 0.25)
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.90, 0.60, 0.40, 0.25], dtype=np.float32),
                class_id=np.array([0, 0, 1, 2]),
            ),
            Detections(
                xyxy=np.array(
                    [
                        [0, 30, 20, 50],  # cls 0 TP (conf 0.60, tie)
                        [30, 30, 50, 50],  # cls 1 inside crowd (conf 0.80)
                        [60, 30, 80, 50],  # cls 1 FP (conf 0.15)
                    ],
                    dtype=np.float32,
                ),
                confidence=np.array([0.60, 0.80, 0.15], dtype=np.float32),
                class_id=np.array([0, 1, 1]),
            ),
        ]
        targets = [
            Detections(
                xyxy=np.array([[0, 0, 20, 20], [60, 0, 80, 20]], dtype=np.float32),
                class_id=np.array([0, 1]),
            ),
            Detections(
                xyxy=np.array([[0, 30, 20, 50], [30, 30, 50, 50]], dtype=np.float32),
                class_id=np.array([0, 1]),
                data={ISCROWD_DATA_FIELD: np.array([False, True])},
            ),
        ]
        return preds, targets

    @pytest.mark.parametrize(
        ("metric_cls", "result_attr"),
        [
            pytest.param(F1Score, "f1_50", id="f1-score"),
            pytest.param(Precision, "precision_at_50", id="precision"),
            pytest.param(Recall, "recall_at_50", id="recall"),
        ],
    )
    @pytest.mark.parametrize(
        "averaging",
        [
            pytest.param(AveragingMethod.WEIGHTED, id="weighted"),
            pytest.param(AveragingMethod.MACRO, id="macro"),
            pytest.param(AveragingMethod.MICRO, id="micro"),
        ],
    )
    def test_matches_recomputing_filtered_predictions_at_every_threshold(
        self,
        dataset_batches: tuple[list[Detections], list[Detections]],
        metric_cls: type[F1Score | Precision | Recall],
        result_attr: str,
        averaging: AveragingMethod,
    ) -> None:
        """Sweep scores match :meth:`~supervision.metrics.core.Metric.compute`."""
        preds, targets = dataset_batches
        metric = metric_cls(averaging_method=averaging).update(preds, targets)

        opt = metric.optimize_confidence_threshold(iou_threshold=0.5)

        expected_scores = [
            getattr(
                metric_cls(averaging_method=averaging)
                .update(_filter_by_confidence(preds, float(tau)), targets)
                .compute(),
                result_attr,
            )
            for tau in opt.thresholds
        ]
        assert_allclose(opt.scores, expected_scores, rtol=1e-6, atol=1e-7)
        assert opt.score == pytest.approx(float(np.max(expected_scores)))

    @pytest.mark.parametrize(
        "metric_cls",
        [
            pytest.param(F1Score, id="f1-score"),
            pytest.param(Precision, id="precision"),
            pytest.param(Recall, id="recall"),
        ],
    )
    @pytest.mark.parametrize(
        "averaging",
        [
            pytest.param(AveragingMethod.WEIGHTED, id="weighted"),
            pytest.param(AveragingMethod.MACRO, id="macro"),
            pytest.param(AveragingMethod.MICRO, id="micro"),
        ],
    )
    @pytest.mark.parametrize(
        "thresholds",
        [
            pytest.param(None, id="default-grid"),
            pytest.param([0.9, 0.2, 0.6, 0.2], id="unsorted-grid-with-duplicate"),
        ],
    )
    def test_per_class_scores_and_thresholds_match_filtered_compute(
        self,
        dataset_batches: tuple[list[Detections], list[Detections]],
        metric_cls: type[F1Score | Precision | Recall],
        averaging: AveragingMethod,
        thresholds: list[float] | None,
    ) -> None:
        """Per-class curves and best cutoffs match recomputing on filtered input."""
        preds, targets = dataset_batches
        metric = metric_cls(averaging_method=averaging).update(preds, targets)

        opt = metric.optimize_confidence_threshold(thresholds=thresholds)

        expected_scores = _recomputed_per_class_scores(
            metric_cls, averaging, preds, targets, opt
        )
        expected_thresholds = {
            class_id: _highest_best_cutoff(opt.thresholds.tolist(), row.tolist())
            for class_id, row in zip(opt.matched_classes.tolist(), expected_scores)
        }
        assert_allclose(opt.per_class_scores, expected_scores, atol=1e-7)
        assert opt.per_class_thresholds == pytest.approx(expected_thresholds)

    @pytest.mark.parametrize(
        ("metric_cls", "confidences", "is_match", "expected_threshold"),
        [
            pytest.param(
                Recall, [0.9, 0.6, 0.3], [True, True, False], 0.6, id="recall"
            ),
            pytest.param(
                Precision, [0.9, 0.6, 0.3], [True, True, False], 0.9, id="precision"
            ),
            pytest.param(
                F1Score,
                [0.9, 0.7, 0.5, 0.3],
                [True, False, False, True],
                0.9,
                id="f1-score",
            ),
        ],
    )
    def test_breaks_ties_in_favor_of_higher_threshold(
        self,
        metric_cls: type[Recall | F1Score | Precision],
        confidences: list[float],
        is_match: list[bool],
        expected_threshold: float,
    ) -> None:
        """Two cutoffs tied at the best score resolve to the higher one."""
        target_boxes = iter([[0, 0, 10, 10], [20, 0, 30, 10]])
        pred_boxes = [
            next(target_boxes) if hit else [50 + 20 * i, 50, 60 + 20 * i, 60]
            for i, hit in enumerate(is_match)
        ]
        preds = Detections(
            xyxy=np.array(pred_boxes, dtype=np.float32),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.zeros(len(confidences), dtype=int),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32),
            class_id=np.array([0, 0]),
        )

        opt = metric_cls().update(preds, targets).optimize_confidence_threshold()

        assert np.count_nonzero(opt.scores == opt.score) == 2
        assert opt.threshold == pytest.approx(expected_threshold)
        assert opt.per_class_thresholds == {0: pytest.approx(expected_threshold)}

    def test_treats_scores_within_rounding_noise_as_tied(self) -> None:
        """Averaged scores equal in exact arithmetic resolve to the higher cutoff.

        Weighted F1 is exactly 7/10 at both cutoffs, but the two floating-point sums
        differ in the last digit.
        """
        target_classes = np.array([0, 0, 0, 0, 1, 1, 2, 2])
        hit_confidences = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.4, 0.4])
        miss_classes = np.array([1, 2, 2, 2, 0, 0, 2, 2, 2])
        miss_confidences = np.array([0.9, 0.9, 0.9, 0.9, 0.4, 0.4, 0.4, 0.4, 0.4])
        target_boxes = np.array(
            [[20 * i, 0, 20 * i + 10, 10] for i in range(target_classes.size)],
            dtype=np.float32,
        )
        miss_boxes = np.array(
            [[20 * i, 50, 20 * i + 10, 60] for i in range(miss_classes.size)],
            dtype=np.float32,
        )
        preds = Detections(
            xyxy=np.concatenate([target_boxes, miss_boxes]),
            confidence=np.concatenate([hit_confidences, miss_confidences]),
            class_id=np.concatenate([target_classes, miss_classes]),
        )
        targets = Detections(xyxy=target_boxes, class_id=target_classes)

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert opt.thresholds.tolist() == [0.4, 0.9]
        assert opt.threshold == 0.9
        assert opt.score == opt.scores[1]

    def test_finds_distinct_per_class_thresholds(self) -> None:
        """Per-class optimal thresholds capture distinct precision/recall tradeoffs."""
        preds = Detections(
            xyxy=np.array(
                [
                    [0, 0, 10, 10],  # cls 0 TP @ 0.90
                    [20, 0, 30, 10],  # cls 0 FP @ 0.50
                    [0, 20, 10, 30],  # cls 1 TP @ 0.70
                    [20, 20, 30, 30],  # cls 1 TP @ 0.45
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.90, 0.50, 0.70, 0.45], dtype=np.float32),
            class_id=np.array([0, 0, 1, 1]),
        )
        targets = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [0, 20, 10, 30], [20, 20, 30, 30]],
                dtype=np.float32,
            ),
            class_id=np.array([0, 1, 1]),
        )

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert opt.per_class_thresholds[0] == pytest.approx(0.90)
        assert opt.per_class_thresholds[1] == pytest.approx(0.45)

    @pytest.mark.parametrize(
        ("iou_threshold", "expected_score", "expected_threshold"),
        [
            pytest.param(0.5, 1.0, 0.75, id="exact-match-at-loose-iou"),
            pytest.param(0.8, 0.0, 0.9, id="unmatched-at-strict-iou"),
        ],
    )
    def test_custom_unsorted_threshold_grid_and_iou_boundary(
        self,
        iou_threshold: float,
        expected_score: float,
        expected_threshold: float,
    ) -> None:
        """Unsorted custom thresholds preserve order and honor exact cutoffs."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.75], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[2, 0, 12, 10]], dtype=np.float32),  # IoU = 80/120 = 0.667
            class_id=np.array([0]),
        )
        metric = F1Score().update(preds, targets)

        opt = metric.optimize_confidence_threshold(
            iou_threshold=iou_threshold, thresholds=[0.9, 0.75, 0.3]
        )

        assert opt.thresholds.tolist() == [0.9, 0.75, 0.3]
        assert opt.score == pytest.approx(expected_score)
        assert opt.threshold == pytest.approx(expected_threshold)

    @pytest.mark.parametrize(
        "metric_cls",
        [
            pytest.param(F1Score, id="f1-score"),
            pytest.param(Precision, id="precision"),
            pytest.param(Recall, id="recall"),
        ],
    )
    def test_recomputes_matching_when_competing_predictions_change(
        self, metric_cls: type[F1Score | Precision | Recall]
    ) -> None:
        """Highest-IoU assignment changes when lower-confidence competitor drops out."""
        preds = Detections(
            xyxy=np.array(
                [
                    [0, 0, 12, 10],  # IoU 0.833 with target (conf 0.9)
                    [0, 0, 10, 10],  # IoU 1.000 exact competitor (conf 0.2)
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.9, 0.2], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )

        opt = metric_cls().update(preds, targets).optimize_confidence_threshold()

        assert opt.threshold == pytest.approx(0.9)
        assert opt.score == pytest.approx(1.0)

    def test_crowd_absorbed_predictions_stay_in_default_candidates(self) -> None:
        """Crowd-only detections retain their observed confidences in candidates."""
        preds = Detections(
            xyxy=np.array([[5, 5, 15, 15]], dtype=np.float32),
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            class_id=np.array([0]),
            data={ISCROWD_DATA_FIELD: np.array([True])},
        )

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert_allclose(opt.thresholds, [0.8], atol=1e-7)
        assert opt.threshold == pytest.approx(0.8)
        assert opt.score == 0.0

    @pytest.mark.parametrize(
        ("confidence_val", "expected_score"),
        [
            pytest.param(0.89999998, 0.0, id="below-float64-boundary"),
            pytest.param(0.9, 1.0, id="exact-float64-boundary"),
        ],
    )
    def test_preserves_float64_confidence_boundary(
        self, confidence_val: float, expected_score: float
    ) -> None:
        """Float64 confidences are compared without float32 rounding."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([confidence_val], dtype=np.float64),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )

        opt = (
            F1Score()
            .update(preds, targets)
            .optimize_confidence_threshold(thresholds=[0.9])
        )

        assert opt.score == pytest.approx(expected_score)

    @pytest.mark.parametrize(
        ("dtype", "confidence", "thresholds"),
        [
            pytest.param(np.float32, 0.7, [0.7, 0.9], id="float32-at-lowest-cutoff"),
            pytest.param(np.float32, 0.9, [0.9, 0.95], id="float32-rounded-down"),
            pytest.param(
                np.float32, 0.9, [0.5, 0.7, 0.9, 0.95], id="float32-four-cutoffs"
            ),
            pytest.param(np.float16, 0.9, [0.9, 0.95], id="float16-rounded-down"),
            pytest.param(np.float64, 0.9, [0.9, 0.95], id="float64-exact"),
        ],
    )
    def test_explicit_grid_matches_filtering_at_cutoff_equal_to_confidence(
        self,
        dtype: type[np.floating],
        confidence: float,
        thresholds: list[float],
    ) -> None:
        """A confidence equal to a cutoff is kept there and dropped above it."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([confidence], dtype=dtype),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        metric = F1Score().update(preds, targets)

        opt = metric.optimize_confidence_threshold(thresholds=thresholds)

        expected_scores = [
            F1Score()
            .update(_filter_by_confidence([preds], cutoff), [targets])
            .compute()
            .f1_50
            for cutoff in thresholds
        ]
        assert_allclose(opt.scores, expected_scores, atol=1e-6)

    def test_mixed_dtype_default_grid_matches_filtering(self) -> None:
        """Default cutoffs over float32 and float64 images match filtered recompute."""
        targets = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                class_id=np.array([0]),
            ),
            Detections(
                xyxy=np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32),
                class_id=np.array([0, 0]),
            ),
        ]
        preds = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([0.7], dtype=np.float32),
                class_id=np.array([0]),
            ),
            Detections(
                xyxy=np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32),
                confidence=np.array([0.7, 0.8], dtype=np.float64),
                class_id=np.array([0, 0]),
            ),
        ]
        metric = F1Score().update(preds, targets)

        opt = metric.optimize_confidence_threshold()

        expected_scores = [
            F1Score()
            .update(_filter_by_confidence(preds, cutoff), targets)
            .compute()
            .f1_50
            for cutoff in opt.thresholds.tolist()
        ]
        assert opt.thresholds.tolist() == [float(np.float32(0.7)), 0.7, 0.8]
        assert_allclose(opt.scores, expected_scores, atol=1e-6)


class TestConfidenceThresholdPartialCrowdOverlap:
    """Tests for a class whose only prediction lies 60% inside a crowd region."""

    @pytest.fixture
    def partial_crowd_batch(self) -> tuple[Detections, Detections]:
        """Class 0 has a match and a false positive; class 1 has only a crowd target."""
        preds = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], dtype=np.float32
            ),
            confidence=np.array([0.9, 0.5, 0.8], dtype=np.float32),
            class_id=np.array([0, 0, 1]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 0, 46, 10]], dtype=np.float32),
            class_id=np.array([0, 1]),
            data={ISCROWD_DATA_FIELD: np.array([False, True])},
        )
        return preds, targets

    @pytest.mark.parametrize(
        ("metric_cls", "expected_scores"),
        [
            pytest.param(F1Score, [2 / 3, 1.0, 1.0], id="f1-score"),
            pytest.param(Precision, [0.5, 1.0, 1.0], id="precision"),
            pytest.param(Recall, [1.0, 1.0, 1.0], id="recall"),
        ],
    )
    def test_macro_leaves_out_class_absorbed_at_sweep_iou(
        self,
        partial_crowd_batch: tuple[Detections, Detections],
        metric_cls: type[F1Score | Precision | Recall],
        expected_scores: list[float],
    ) -> None:
        """Macro sweep averages only class 0 while class 1 is crowd-absorbed."""
        preds, targets = partial_crowd_batch
        metric = metric_cls(averaging_method=AveragingMethod.MACRO)
        metric.update(preds, targets)

        opt = metric.optimize_confidence_threshold(iou_threshold=0.5)

        assert_allclose(opt.thresholds, [0.5, 0.8, 0.9], atol=1e-7)
        assert_allclose(opt.scores, expected_scores, atol=1e-6)

    @pytest.mark.parametrize(
        ("metric_cls", "result_attr"),
        [
            pytest.param(F1Score, "f1_50", id="f1-score"),
            pytest.param(Precision, "precision_at_50", id="precision"),
            pytest.param(Recall, "recall_at_50", id="recall"),
        ],
    )
    @pytest.mark.parametrize(
        "averaging",
        [
            pytest.param(AveragingMethod.WEIGHTED, id="weighted"),
            pytest.param(AveragingMethod.MICRO, id="micro"),
        ],
    )
    def test_weighted_and_micro_match_filtered_compute(
        self,
        partial_crowd_batch: tuple[Detections, Detections],
        metric_cls: type[F1Score | Precision | Recall],
        result_attr: str,
        averaging: AveragingMethod,
    ) -> None:
        """Weighted and micro-averaged sweeps match recomputing on filtered input."""
        preds, targets = partial_crowd_batch
        metric = metric_cls(averaging_method=averaging).update(preds, targets)

        opt = metric.optimize_confidence_threshold(iou_threshold=0.5)

        expected_scores = [
            getattr(
                metric_cls(averaging_method=averaging)
                .update(_filter_by_confidence([preds], cutoff), [targets])
                .compute(),
                result_attr,
            )
            for cutoff in opt.thresholds.tolist()
        ]
        assert_allclose(opt.scores, expected_scores, atol=1e-6)


class TestConfidenceThresholdGeometriesAndEdgeCases:
    """Tests for masks, OBBs, empty inputs, NaNs, validation, and rendering."""

    def test_optimizes_compact_masks(self) -> None:
        """Mask sweeps accept :class:`~supervision.CompactMask` predictions."""
        dense = np.zeros((2, 20, 20), dtype=bool)
        dense[0, 2:10, 2:10] = True
        dense[1, 12:18, 12:18] = True
        xyxy = np.array([[2, 2, 10, 10], [12, 12, 18, 18]], dtype=np.float32)
        compact = CompactMask.from_dense(dense, xyxy=xyxy, image_shape=(20, 20))
        preds = Detections(
            xyxy=xyxy,
            mask=compact,
            confidence=np.array([0.9, 0.3], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(xyxy=xyxy[:1], mask=dense[:1], class_id=np.array([0]))

        opt = (
            F1Score(metric_target=MetricTarget.MASKS)
            .update(preds, targets)
            .optimize_confidence_threshold()
        )

        assert opt.threshold == pytest.approx(0.9)
        assert opt.score == pytest.approx(1.0)

    def test_optimizes_oriented_bounding_boxes(self) -> None:
        """Threshold optimization works on oriented bounding boxes."""
        diamond = np.array(
            [[[10.0, 0.0], [20.0, 10.0], [10.0, 20.0], [0.0, 10.0]]],
            dtype=np.float32,
        )
        preds = Detections(
            xyxy=np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float32),
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: diamond},
        )
        targets = Detections(
            xyxy=np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: diamond},
        )

        opt = (
            F1Score(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
            .update(preds, targets)
            .optimize_confidence_threshold()
        )

        assert opt.threshold == pytest.approx(0.8)
        assert opt.score == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("prediction_has_corners", "target_has_corners"),
        [
            pytest.param(False, True, id="prediction-without-corners"),
            pytest.param(True, False, id="target-without-corners"),
            pytest.param(False, None, id="no-targets-prediction-without-corners"),
        ],
    )
    def test_rejects_detections_without_oriented_corners(
        self, prediction_has_corners: bool, target_has_corners: bool | None
    ) -> None:
        """An oriented sweep rejects non-empty detections lacking oriented corners."""
        box = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float32)
        corners = np.array(
            [[[10.0, 0.0], [20.0, 10.0], [10.0, 20.0], [0.0, 10.0]]],
            dtype=np.float32,
        )
        corner_data = {ORIENTED_BOX_COORDINATES: corners}
        preds = Detections(
            xyxy=box,
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
            data=dict(corner_data) if prediction_has_corners else {},
        )
        targets = Detections.empty()
        if target_has_corners is not None:
            targets = Detections(
                xyxy=box,
                class_id=np.array([0]),
                data=dict(corner_data) if target_has_corners else {},
            )
        metric = F1Score(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
        metric.update(preds, targets)

        with pytest.raises(ValueError, match="oriented bounding boxes are not"):
            metric.optimize_confidence_threshold()

    @pytest.mark.parametrize(
        ("prediction_shape", "target_shape"),
        [
            pytest.param((1, 8), (1, 4, 2), id="flattened-prediction-corners"),
            pytest.param((1, 4, 2), (1, 8), id="flattened-target-corners"),
            pytest.param((1, 4, 3), (1, 4, 2), id="three-coordinates-per-corner"),
        ],
    )
    def test_rejects_misshaped_oriented_corners(
        self, prediction_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> None:
        """An oriented sweep rejects corners not shaped ``(N, 4, 2)``."""
        box = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float32)
        preds = Detections(
            xyxy=box,
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: np.ones(prediction_shape)},
        )
        targets = Detections(
            xyxy=box,
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: np.ones(target_shape)},
        )
        metric = F1Score(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
        metric.update(preds, targets)

        with pytest.raises(ValueError, match=r"must be shaped \(N, 4, 2\)"):
            metric.optimize_confidence_threshold()

    @pytest.mark.parametrize(
        "empty_predictions",
        [
            pytest.param(True, id="empty-predictions"),
            pytest.param(False, id="empty-targets"),
        ],
    )
    def test_oriented_sweep_accepts_empty_side(self, empty_predictions: bool) -> None:
        """An oriented sweep skips empty batches without requiring corners."""
        box = np.array([[0.0, 0.0, 20.0, 20.0]], dtype=np.float32)
        corners = np.array(
            [[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]]],
            dtype=np.float32,
        )
        non_empty = Detections(
            xyxy=box,
            confidence=np.array([0.8], dtype=np.float32)
            if not empty_predictions
            else None,
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )
        preds = Detections.empty() if empty_predictions else non_empty
        targets = non_empty if empty_predictions else Detections.empty()

        result = (
            F1Score(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
            .update(preds, targets)
            .optimize_confidence_threshold()
        )

        assert result.score == pytest.approx(0.0)
        assert result.matched_classes.tolist() == [0]

    @pytest.mark.parametrize(
        ("prediction_has_mask", "target_has_mask"),
        [
            pytest.param(False, True, id="prediction-without-mask"),
            pytest.param(True, False, id="target-without-mask"),
        ],
    )
    def test_rejects_detections_without_masks(
        self, prediction_has_mask: bool, target_has_mask: bool
    ) -> None:
        """A mask sweep rejects non-empty detections lacking masks."""
        box = np.array([[0.0, 0.0, 4.0, 4.0]], dtype=np.float32)
        mask = np.ones((1, 4, 4), dtype=bool)
        preds = Detections(
            xyxy=box,
            mask=mask if prediction_has_mask else None,
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=box, mask=mask if target_has_mask else None, class_id=np.array([0])
        )
        metric = F1Score(metric_target=MetricTarget.MASKS).update(preds, targets)

        with pytest.raises(ValueError, match="requires detections to include masks"):
            metric.optimize_confidence_threshold()

    @pytest.mark.parametrize(
        "metric_target",
        [
            pytest.param(MetricTarget.MASKS, id="masks"),
            pytest.param(MetricTarget.ORIENTED_BOUNDING_BOXES, id="oriented-boxes"),
        ],
    )
    def test_crowd_target_sweep_matches_filtered_compute(
        self, metric_target: MetricTarget
    ) -> None:
        """Mask and oriented sweeps absorb crowd matches as ``compute`` does."""
        preds = _detections_with_all_geometries(
            [[0, 0, 10, 10], [22, 22, 30, 30], [50, 50, 60, 60]],
            confidence=np.array([0.9, 0.6, 0.3]),
            class_id=np.array([0, 0, 0]),
        )
        targets = _detections_with_all_geometries(
            [[0, 0, 10, 10], [20, 20, 40, 40]], class_id=np.array([0, 0])
        )
        targets.data[ISCROWD_DATA_FIELD] = np.array([False, True])
        metric = F1Score(metric_target=metric_target).update(preds, targets)

        opt = metric.optimize_confidence_threshold()

        expected = [
            F1Score(metric_target=metric_target)
            .update(_filter_by_confidence([preds], cutoff), [targets])
            .compute()
            .f1_50
            for cutoff in opt.thresholds.tolist()
        ]
        assert_allclose(opt.scores, expected, atol=1e-7)
        assert_allclose(opt.scores, [2 / 3, 1.0, 1.0], atol=1e-7)

    def test_infinite_confidences_follow_the_cutoff_comparison(self) -> None:
        """A ``+inf`` prediction is kept at every cutoff and ``-inf`` at none."""
        boxes = np.array(
            [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], dtype=np.float32
        )
        preds = Detections(
            xyxy=boxes,
            confidence=np.array([np.inf, 0.5, -np.inf]),
            class_id=np.array([0, 0, 0]),
        )
        targets = Detections(xyxy=boxes[:1], class_id=np.array([0]))
        metric = Precision().update(preds, targets)

        opt = metric.optimize_confidence_threshold(thresholds=[0.5, 0.9])

        assert_allclose(opt.scores, [0.5, 1.0])

    @pytest.mark.parametrize(
        ("flag_field", "first_target", "num_predictions", "expected_classes"),
        [
            pytest.param("ignore", 0, 1, [0], id="ignore-region-beside-scored-class"),
            pytest.param(
                ISCROWD_DATA_FIELD, 0, 1, [0], id="crowd-region-beside-scored-class"
            ),
            pytest.param("ignore", 1, 0, [], id="only-ignored-target-no-predictions"),
        ],
    )
    def test_class_present_only_on_unscored_targets_is_not_swept(
        self,
        flag_field: str,
        first_target: int,
        num_predictions: int,
        expected_classes: list[int],
    ) -> None:
        """A class seen only on crowd or ignore targets gets no curve or cutoff."""
        boxes = np.array([[0, 0, 10, 10], [40, 40, 50, 50]], dtype=np.float32)
        preds = Detections(
            xyxy=boxes[:num_predictions],
            confidence=np.full(num_predictions, 0.9),
            class_id=np.zeros(num_predictions, dtype=int),
        )
        targets = Detections(
            xyxy=boxes[first_target:],
            class_id=np.array([0, 4])[first_target:],
            data={flag_field: np.array([False, True])[first_target:]},
        )

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert opt.matched_classes.tolist() == expected_classes
        assert list(opt.per_class_thresholds) == expected_classes
        assert opt.per_class_scores.shape[0] == len(expected_classes)

    def test_handles_target_class_with_zero_predictions(self) -> None:
        """Targets whose class receives zero predictions count as false negatives."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.85], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
            class_id=np.array([0, 1]),
        )

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert opt.matched_classes.tolist() == [0, 1]
        assert opt.per_class_scores[1, 0] == 0.0
        assert opt.score == pytest.approx(0.5)

    def test_weighted_averaging_with_predictions_only(self) -> None:
        """Prediction-only batches under weighted averaging score zero cleanly."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.75], dtype=np.float32),
            class_id=np.array([0]),
        )

        opt = (
            F1Score(averaging_method=AveragingMethod.WEIGHTED)
            .update(preds, Detections.empty())
            .optimize_confidence_threshold()
        )

        assert opt.score == 0.0
        assert opt.threshold == pytest.approx(0.75)

    @pytest.mark.parametrize(
        ("preds", "targets", "thresholds", "expected_threshold", "expected_classes"),
        [
            pytest.param([], [], None, 0.0, [], id="no-updates"),
            pytest.param([], [], [0.3, 0.7], 0.7, [], id="no-updates-custom-grid"),
            pytest.param(
                [Detections.empty()],
                [
                    Detections(
                        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                        class_id=np.array([0]),
                    )
                ],
                [0.4, 0.8],
                0.8,
                [0],
                id="targets-only-custom-grid",
            ),
            pytest.param(
                [
                    Detections(
                        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                        confidence=np.array([np.nan], dtype=np.float32),
                        class_id=np.array([0]),
                    )
                ],
                [
                    Detections(
                        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                        class_id=np.array([0]),
                    )
                ],
                None,
                0.0,
                [0],
                id="all-nan-confidence",
            ),
            pytest.param(
                [
                    Detections(
                        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                        confidence=np.array([np.nan], dtype=np.float32),
                        class_id=np.array([0]),
                    )
                ],
                [
                    Detections(
                        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                        class_id=np.array([0]),
                    )
                ],
                [0.2, 0.6],
                0.6,
                [0],
                id="all-nan-custom-grid",
            ),
        ],
    )
    def test_empty_target_only_and_all_nan_inputs(
        self,
        preds: list[Detections],
        targets: list[Detections],
        thresholds: list[float] | None,
        expected_threshold: float,
        expected_classes: list[int],
    ) -> None:
        """Empty, zero-prediction, and all-NaN inputs return finite zero scores."""
        metric = F1Score()
        if preds:
            metric.update(preds, targets)

        opt = metric.optimize_confidence_threshold(thresholds=thresholds)

        assert opt.score == 0.0
        assert opt.threshold == pytest.approx(expected_threshold)
        assert opt.matched_classes.tolist() == expected_classes

    def test_ignores_nan_confidence_alongside_valid_predictions(self) -> None:
        """NaN prediction confidences are excluded cleanly alongside valid scores."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
            confidence=np.array([0.8, np.nan], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )

        opt = F1Score().update(preds, targets).optimize_confidence_threshold()

        assert opt.threshold == pytest.approx(0.8)
        assert opt.score == pytest.approx(1.0)
        assert np.isfinite(opt.thresholds).all()

    @pytest.mark.parametrize(
        ("iou_threshold", "thresholds"),
        [
            pytest.param(0.0, None, id="iou-zero"),
            pytest.param(1e-50, None, id="iou-rounds-to-zero-in-float32"),
            pytest.param(1.1, None, id="iou-above-one"),
            pytest.param(float("nan"), None, id="iou-nan"),
            pytest.param(True, None, id="iou-bool"),
            pytest.param("0.5", None, id="iou-string"),
            pytest.param(0.5, [0.2, float("inf")], id="infinite-threshold"),
            pytest.param(0.5, [], id="empty-thresholds"),
            pytest.param(0.5, [0.2, float("nan")], id="nan-threshold"),
            pytest.param(0.5, [[0.5]], id="non-1d-thresholds"),
            pytest.param(0.5, [True, False], id="bool-thresholds"),
        ],
    )
    def test_rejects_invalid_arguments(
        self,
        iou_threshold: object,
        thresholds: object,
    ) -> None:
        """Invalid IoU or threshold candidate inputs fail with ValueError."""
        metric = F1Score()

        with pytest.raises(ValueError, match=r"iou_threshold|thresholds"):
            metric.optimize_confidence_threshold(
                iou_threshold=iou_threshold,  # type: ignore[arg-type]
                thresholds=thresholds,  # type: ignore[arg-type]
            )

    def test_predictions_only_batch_scores_zero_when_filtered_out(self) -> None:
        """Threshold filtering out all false positives on target-free images."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.3], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections.empty()

        res = (
            Precision()
            .update(preds, targets)
            .optimize_confidence_threshold(thresholds=[0.3, 0.8])
        )

        assert_allclose(res.scores, [0.0, 0.0], atol=1e-6)
        assert_allclose(res.per_class_scores[0], [0.0, 0.0], atol=1e-6)
        assert res.per_class_thresholds == {0: pytest.approx(0.8)}

    @pytest.mark.parametrize(
        ("preds", "targets", "message"),
        [
            pytest.param(
                Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32)),
                Detections.empty(),
                r"`class_id` and `confidence` on predictions",
                id="prediction-only-image-without-metadata",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                r"requires `confidence` on predictions",
                id="prediction-without-confidence",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.5]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                r"`class_id` on both predictions and targets",
                id="prediction-without-class-id",
            ),
            pytest.param(
                Detections.empty(),
                Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32)),
                r"`class_id` on both predictions and targets",
                id="target-without-class-id",
            ),
        ],
    )
    def test_rejects_detections_missing_metadata(
        self, preds: Detections, targets: Detections, message: str
    ) -> None:
        """Missing confidence or class IDs raise ValueError when the sweep runs."""
        metric = F1Score().update(preds, targets)

        with pytest.raises(ValueError, match=message):
            metric.optimize_confidence_threshold()

    def test_default_grid_is_sorted_distinct_finite_confidences(self) -> None:
        """Default cutoffs merge images, drop duplicates and skip non-finite values."""
        preds = [
            Detections(
                xyxy=np.array(
                    [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]],
                    dtype=np.float32,
                ),
                confidence=np.array([0.8, 0.3, np.nan]),
                class_id=np.array([0, 0, 0]),
            ),
            Detections(
                xyxy=np.array(
                    [[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]],
                    dtype=np.float32,
                ),
                confidence=np.array([0.3, np.inf, 0.5, -np.inf]),
                class_id=np.array([0, 0, 0, 0]),
            ),
        ]
        metric = F1Score().update(preds, [Detections.empty(), Detections.empty()])

        opt = metric.optimize_confidence_threshold()

        assert opt.thresholds.tolist() == [0.3, 0.5, 0.8]

    def test_explicit_grid_array_is_left_unchanged(self) -> None:
        """A caller's unsorted cutoff array is neither reordered nor aliased."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 0, 30, 10]], dtype=np.float32),
            confidence=np.array([0.8, 0.3], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        thresholds = np.array([0.9, 0.2, 0.5, 0.2])
        metric = F1Score().update(preds, targets)

        opt = metric.optimize_confidence_threshold(thresholds=thresholds)

        assert thresholds.tolist() == [0.9, 0.2, 0.5, 0.2]
        assert not np.shares_memory(opt.thresholds, thresholds)

    def test_crowd_absorbed_prediction_excluded_from_macro_score(self) -> None:
        """A crowd-absorbed prediction leaves the macro score and cutoff unchanged."""
        preds = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]], dtype=np.float32
            ),
            confidence=np.array([0.9, 0.6, 0.8], dtype=np.float32),
            class_id=np.array([0, 0, 1]),
        )
        targets = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [20, 20, 30, 30], [45, 45, 70, 70]], dtype=np.float32
            ),
            class_id=np.array([0, 0, 1]),
            data={ISCROWD_DATA_FIELD: np.array([False, False, True])},
        )

        res = (
            F1Score(averaging_method=AveragingMethod.MACRO)
            .update(preds, targets)
            .optimize_confidence_threshold()
        )
        expected = [
            F1Score(averaging_method=AveragingMethod.MACRO)
            .update(_filter_by_confidence([preds], float(t)), [targets])
            .compute()
            .f1_50
            for t in res.thresholds
        ]

        assert_allclose(res.scores, expected, atol=1e-6)
        assert res.threshold == pytest.approx(0.6)
        assert res.score == pytest.approx(1.0)

    def test_filtered_prediction_only_class_remains_in_matched_classes(self) -> None:
        """Prediction-only class filtered out at all cutoffs remains in output."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.3], dtype=np.float32),
            class_id=np.array([7]),
        )

        res = (
            F1Score()
            .update(preds, Detections.empty())
            .optimize_confidence_threshold(thresholds=[0.8])
        )

        assert res.matched_classes.tolist() == [7]
        assert res.per_class_thresholds == {7: pytest.approx(0.8)}
        assert_allclose(res.per_class_scores, [[0.0]], atol=1e-6)
        assert res.score == pytest.approx(0.0)

    def test_result_to_pandas_returns_sweep_dataframe(self) -> None:
        """The pandas export has one row per evaluated confidence threshold."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 40, 50, 50]], dtype=np.float32),
            confidence=np.array([0.8, 0.3], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        res = F1Score().update(preds, targets).optimize_confidence_threshold()

        df = res.to_pandas()

        assert list(df.columns) == ["confidence_threshold", "score"]
        assert len(df) == 2

    def test_result_str_formats_best_cutoff_and_per_class(self) -> None:
        """The text summary includes the metric name and the formatted best cutoff."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        res = F1Score().update(preds, targets).optimize_confidence_threshold()

        summary = str(res)

        assert "F1Score" in summary
        assert "0.8000" in summary

    def test_empty_result_str_prints_no_classes_matched(self) -> None:
        """The text summary of a result without classes says no classes matched."""
        empty_res = F1Score().optimize_confidence_threshold()

        summary = str(empty_res)

        assert "No classes matched" in summary

    def test_result_plot_renders_curve(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Plot renders threshold vs score chart and invokes plt.show()."""
        from matplotlib import pyplot as plt

        shown: list[bool] = []
        monkeypatch.setattr(plt, "show", lambda: shown.append(True))
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 40, 50, 50]], dtype=np.float32),
            confidence=np.array([0.8, 0.3], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        res: ConfidenceThresholdResult = (
            F1Score().update(preds, targets).optimize_confidence_threshold()
        )

        res.plot()
        plt.close("all")

        assert shown == [True]


def _count_image_matches(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the sweep's per-image matches; each call appends one entry."""
    from supervision.metrics import _confusion_matrix as cm_mod

    calls: list[int] = []
    original = cm_mod._image_prediction_outcomes

    def counted(**kwargs: Any) -> tuple[Any, ...]:
        """Record one per-image match, then delegate to the original."""
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(cm_mod, "_image_prediction_outcomes", counted)
    return calls


class TestConfidenceThresholdIncrementalSweep:
    """Tests for how often the sweep matches an image again as cutoffs rise."""

    @pytest.fixture
    def single_prediction_batches(
        self,
    ) -> tuple[list[Detections], list[Detections]]:
        """Twenty matched images with distinct confidences plus a NaN-only image."""
        preds_list = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([(i + 1) / 21], dtype=np.float32),
                class_id=np.array([i % 3]),
            )
            for i in range(20)
        ]
        preds_list.append(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([np.nan], dtype=np.float32),
                class_id=np.array([0]),
            )
        )
        targets_list = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                class_id=np.array([i % 3]),
            )
            for i in range(20)
        ]
        targets_list.append(Detections.empty())
        return preds_list, targets_list

    def test_default_grid_matches_each_finite_image_once(
        self,
        single_prediction_batches: tuple[list[Detections], list[Detections]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Images are matched once; dropping an only prediction needs no new match."""
        preds_list, targets_list = single_prediction_batches
        metric = F1Score().update(preds_list, targets_list)
        calls = _count_image_matches(monkeypatch)

        opt = metric.optimize_confidence_threshold()

        assert len(opt.thresholds) == 20
        assert len(calls) == len(preds_list) - 1

    def test_dropping_unmatched_or_crowd_absorbed_predictions_keeps_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dropping false positives or crowd-absorbed predictions reuses the match."""
        preds = Detections(
            xyxy=np.array(
                [
                    [0, 0, 10, 10],  # true positive (conf 0.9)
                    [20, 0, 30, 10],  # false positive (conf 0.8)
                    [40, 0, 50, 10],  # false positive of another class (conf 0.7)
                    [60, 0, 70, 10],  # false positive (conf 0.6)
                    [82, 2, 88, 8],  # inside the crowd region (conf 0.5)
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.9, 0.8, 0.7, 0.6, 0.5], dtype=np.float32),
            class_id=np.array([0, 0, 1, 0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [80, 0, 90, 10]], dtype=np.float32),
            class_id=np.array([0, 0]),
            data={ISCROWD_DATA_FIELD: np.array([False, True])},
        )
        metric = Precision().update(preds, targets)
        calls = _count_image_matches(monkeypatch)

        opt = metric.optimize_confidence_threshold()

        expected_scores = [
            Precision()
            .update(_filter_by_confidence([preds], cutoff), [targets])
            .compute()
            .precision_at_50
            for cutoff in opt.thresholds.tolist()
        ]
        assert len(calls) == 1
        assert_allclose(opt.scores, expected_scores, atol=1e-6)

    def test_dropping_ignore_absorbed_prediction_frees_region_for_near_tie(
        self,
    ) -> None:
        """A freed ignore region absorbs a kept prediction tied with it in float32."""
        preds = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [40, 0, 50, 10], [40, 0, 50, 10]], dtype=np.float32
            ),
            confidence=np.array([0.9, 0.5, 0.5 + 1e-12], dtype=np.float64),
            class_id=np.array([0, 0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 0, 50, 10]], dtype=np.float32),
            class_id=np.array([0, 0]),
            data={"ignore": np.array([False, True])},
        )
        metric = Precision().update(preds, targets)

        opt = metric.optimize_confidence_threshold()

        expected_scores = [
            Precision()
            .update(_filter_by_confidence([preds], cutoff), [targets])
            .compute()
            .precision_at_50
            for cutoff in opt.thresholds.tolist()
        ]
        assert opt.thresholds.tolist() == [0.5, 0.5 + 1e-12, 0.9]
        assert_allclose(opt.scores, expected_scores, atol=1e-6)

    def test_unsorted_grid_with_duplicates_matches_filtering(
        self,
        single_prediction_batches: tuple[list[Detections], list[Detections]],
    ) -> None:
        """Unsorted cutoffs with a duplicate match recomputing on filtered input."""
        preds_list, targets_list = single_prediction_batches
        metric = F1Score().update(preds_list, targets_list)

        opt = metric.optimize_confidence_threshold(thresholds=[0.9, 0.2, 0.5, 0.2])

        expected_scores = [
            F1Score()
            .update(_filter_by_confidence(preds_list, cutoff), targets_list)
            .compute()
            .f1_50
            for cutoff in opt.thresholds.tolist()
        ]
        assert opt.thresholds.tolist() == [0.9, 0.2, 0.5, 0.2]
        assert_allclose(opt.scores, expected_scores, atol=1e-6)
