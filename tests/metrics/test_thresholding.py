"""Tests for confidence thresholding across F1Score, Precision, and Recall."""

from __future__ import annotations

from typing import cast

import numpy as np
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
            pytest.param(Recall, id="recall"),
            pytest.param(F1Score, id="f1-score"),
            pytest.param(Precision, id="precision"),
        ],
    )
    def test_breaks_ties_in_favor_of_higher_threshold(
        self, metric_cls: type[Recall | F1Score | Precision]
    ) -> None:
        """Equal max metric scores break ties toward the highest confidence cutoff."""
        preds = Detections(
            xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float32),
            confidence=np.array([0.85, 0.20], dtype=np.float32),
            class_id=np.array([0, 0]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )

        opt = metric_cls().update(preds, targets).optimize_confidence_threshold()

        assert opt.score == pytest.approx(1.0)
        assert opt.threshold == pytest.approx(0.85)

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


class TestConfidenceThresholdGeometriesAndEdgeCases:
    """Tests for masks, OBBs, empty inputs, NaNs, validation, and rendering."""

    def test_optimizes_compact_masks(self) -> None:
        """Threshold optimization works with MetricTarget.MASKS and CompactMask."""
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
        """Threshold optimization works with MetricTarget.ORIENTED_BOUNDING_BOXES."""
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
        """Prediction-only batches under WEIGHTED averaging score zero cleanly."""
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
            pytest.param(1.1, None, id="iou-above-one"),
            pytest.param(float("nan"), None, id="iou-nan"),
            pytest.param(True, None, id="iou-bool"),
            pytest.param(0.5, [], id="empty-thresholds"),
            pytest.param(0.5, [0.2, float("nan")], id="nan-threshold"),
            pytest.param(0.5, [[0.5]], id="non-1d-thresholds"),
            pytest.param(0.5, [True, False], id="bool-thresholds"),
        ],
    )
    def test_rejects_invalid_arguments(
        self,
        iou_threshold: float,
        thresholds: object,
    ) -> None:
        """Invalid IoU or threshold candidate inputs fail with ValueError."""
        metric = F1Score()

        with pytest.raises(ValueError, match=r"iou_threshold|thresholds"):
            metric.optimize_confidence_threshold(
                iou_threshold=iou_threshold,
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

    def test_prepare_image_cache_rejects_missing_prediction_metadata(self) -> None:
        """_prepare_image_cache raises when predictions lack confidence or class_id."""
        metric = F1Score()
        preds = Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        targets = Detections.empty()

        with pytest.raises(ValueError, match="confidence"):
            metric._prepare_image_cache(preds, targets)

    def test_prepare_image_cache_rejects_missing_target_class_id(self) -> None:
        """_prepare_image_cache raises when targets lack class_id."""
        metric = F1Score()
        preds = Detections.empty()
        targets = Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with pytest.raises(ValueError, match="class_id"):
            metric._prepare_image_cache(preds, targets)

    def test_result_to_pandas_returns_sweep_dataframe(self) -> None:
        """to_pandas returns one row per evaluated confidence threshold."""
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
        """__str__ includes metric name and formatted optimal threshold."""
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
        """__str__ reports 'No classes matched' when per_class_thresholds is empty."""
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
