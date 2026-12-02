"""Tests for supervision.metrics.utils.aggregate — result aggregation helpers."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest

from supervision.visual.color import LEGACY_COLOR_PALETTE
from supervision.metrics.core import AveragingMethod, MetricResult, MetricTarget
from supervision.metrics.f1_score import F1ScoreResult
from supervision.metrics.keypoint_mean_average_precision import (
    KeyPointMeanAveragePrecisionResult,
)
from supervision.metrics.mean_average_precision import MeanAveragePrecisionResult
from supervision.metrics.mean_average_recall import MeanAverageRecallResult
from supervision.metrics.precision import PrecisionResult
from supervision.metrics.recall import RecallResult
from supervision.metrics.utils.aggregate import (
    aggregate_metric_results,
    plot_aggregate_metric_results,
)


def _make_f1_result(
    f1_50: float = 0.8,
    f1_75: float = 0.6,
    *,
    metric_target: MetricTarget = MetricTarget.BOXES,
    averaging_method: AveragingMethod = AveragingMethod.WEIGHTED,
) -> F1ScoreResult:
    """Build a minimal F1ScoreResult for testing."""
    scores = np.array([f1_50, 0.0, 0.0, 0.0, 0.0, f1_75, 0.0, 0.0, 0.0, 0.0])
    return F1ScoreResult(
        metric_target=metric_target,
        averaging_method=averaging_method,
        f1_scores=scores,
        f1_per_class=np.zeros((1, 10)),
        iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
        matched_classes=np.array([0], dtype=np.int32),
        small_objects=None,
        medium_objects=None,
        large_objects=None,
    )


def _make_precision_result(p50: float = 0.9, p75: float = 0.7) -> PrecisionResult:
    """Build a minimal PrecisionResult for testing."""
    scores = np.array([p50, 0.0, 0.0, 0.0, 0.0, p75, 0.0, 0.0, 0.0, 0.0])
    return PrecisionResult(
        metric_target=MetricTarget.BOXES,
        averaging_method=AveragingMethod.WEIGHTED,
        precision_scores=scores,
        precision_per_class=np.zeros((1, 10)),
        iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
        matched_classes=np.array([0], dtype=np.int32),
        small_objects=None,
        medium_objects=None,
        large_objects=None,
    )


def _make_map_result(
    map50: float = 0.85,
    map75: float = 0.65,
    *,
    metric_target: MetricTarget = MetricTarget.BOXES,
    is_class_agnostic: bool = False,
) -> MeanAveragePrecisionResult:
    """Build a minimal MeanAveragePrecisionResult for testing."""
    scores = np.array([map50, 0.0, 0.0, 0.0, 0.0, map75, 0.0, 0.0, 0.0, 0.0])
    return MeanAveragePrecisionResult(
        metric_target=metric_target,
        is_class_agnostic=is_class_agnostic,
        mAP_scores=scores,
        ap_per_class=np.zeros((1, 10)),
        iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float64),
        matched_classes=np.array([0], dtype=np.int32),
        small_objects=None,
        medium_objects=None,
        large_objects=None,
    )


def _make_keypoint_map_result(
    map50: float = 0.85, map75: float = 0.65
) -> KeyPointMeanAveragePrecisionResult:
    """Build a minimal KeyPointMeanAveragePrecisionResult for testing."""
    scores = np.array([map50, 0.0, 0.0, 0.0, 0.0, map75, 0.0, 0.0, 0.0, 0.0])
    return KeyPointMeanAveragePrecisionResult(
        is_class_agnostic=False,
        mAP_scores=scores,
        ap_per_class=np.zeros((1, 10)),
        oks_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float64),
        matched_classes=np.array([0], dtype=np.int32),
    )


def _make_recall_result(r50: float = 0.85, r75: float = 0.65) -> RecallResult:
    """Build a minimal RecallResult for testing."""
    scores = np.array([r50, 0.0, 0.0, 0.0, 0.0, r75, 0.0, 0.0, 0.0, 0.0])
    return RecallResult(
        metric_target=MetricTarget.BOXES,
        averaging_method=AveragingMethod.WEIGHTED,
        recall_scores=scores,
        recall_per_class=np.zeros((1, 10)),
        iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
        matched_classes=np.array([0], dtype=np.int32),
        small_objects=None,
        medium_objects=None,
        large_objects=None,
    )


def _make_mar_result(
    mar1: float = 0.4, mar10: float = 0.7, mar100: float = 0.8
) -> MeanAverageRecallResult:
    """Build a minimal MeanAverageRecallResult for testing."""
    return MeanAverageRecallResult(
        metric_target=MetricTarget.BOXES,
        recall_scores=np.array([mar1, mar10, mar100]),
        recall_per_class=np.zeros((3, 1, 10)),
        max_detections=np.array([1, 10, 100], dtype=np.int32),
        iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
        matched_classes=np.array([0], dtype=np.int32),
        small_objects=None,
        medium_objects=None,
        large_objects=None,
    )


class TestAggregateMetricResults:
    """Tests for the aggregate_metric_results function."""

    def test_empty_list_raises(self) -> None:
        """Empty input raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            aggregate_metric_results([])

    def test_mixed_types_raises(self) -> None:
        """Mixing different result types raises TypeError."""
        f1 = _make_f1_result()
        precision = _make_precision_result()
        with pytest.raises(TypeError, match="same type"):
            aggregate_metric_results([f1, precision])

    def test_model_names_length_mismatch_raises(self) -> None:
        """model_names with wrong length raises ValueError."""
        f1 = _make_f1_result()
        with pytest.raises(ValueError, match="model_names length"):
            aggregate_metric_results([f1], model_names=["a", "b"])

    def test_basic_aggregation(self) -> None:
        """Two F1 results produce a DataFrame with two rows."""
        r1 = _make_f1_result(f1_50=0.8, f1_75=0.6)
        r2 = _make_f1_result(f1_50=0.9, f1_75=0.7)
        df = aggregate_metric_results([r1, r2])
        assert len(df) == 2
        assert "F1@50" in df.columns
        assert "F1@75" in df.columns

    def test_model_names_as_index(self) -> None:
        """model_names become the DataFrame index."""
        r1 = _make_f1_result()
        r2 = _make_f1_result()
        df = aggregate_metric_results([r1, r2], model_names=["YOLO", "DETR"])
        assert list(df.index) == ["YOLO", "DETR"]

    def test_exclude_object_sizes(self) -> None:
        """Object-size columns are dropped when include_object_sizes=False."""
        small = _make_f1_result(f1_50=0.5, f1_75=0.3)
        r1 = F1ScoreResult(
            metric_target=MetricTarget.BOXES,
            averaging_method=AveragingMethod.WEIGHTED,
            f1_scores=np.array([0.8, 0, 0, 0, 0, 0.6, 0, 0, 0, 0]),
            f1_per_class=np.zeros((1, 10)),
            iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
            matched_classes=np.array([0], dtype=np.int32),
            small_objects=small,
            medium_objects=None,
            large_objects=None,
        )
        df_no_sizes = aggregate_metric_results([r1], include_object_sizes=False)
        size_cols = [
            c
            for c in df_no_sizes.columns
            if c.startswith(("small_objects_", "medium_objects_", "large_objects_"))
        ]
        assert size_cols == []

    def test_include_object_sizes(self) -> None:
        """Object-size columns are kept when include_object_sizes=True."""
        small = _make_f1_result(f1_50=0.5, f1_75=0.3)
        r1 = F1ScoreResult(
            metric_target=MetricTarget.BOXES,
            averaging_method=AveragingMethod.WEIGHTED,
            f1_scores=np.array([0.8, 0, 0, 0, 0, 0.6, 0, 0, 0, 0]),
            f1_per_class=np.zeros((1, 10)),
            iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
            matched_classes=np.array([0], dtype=np.int32),
            small_objects=small,
            medium_objects=None,
            large_objects=None,
        )
        df = aggregate_metric_results([r1], include_object_sizes=True)
        size_cols = [c for c in df.columns if c.startswith("small_objects_")]
        assert len(size_cols) > 0

    def test_map_results_aggregation(self) -> None:
        """MeanAveragePrecisionResult results can be aggregated."""
        r1 = _make_map_result(map50=0.85, map75=0.65)
        r2 = _make_map_result(map50=0.90, map75=0.70)
        df = aggregate_metric_results([r1, r2])
        assert len(df) == 2
        assert "mAP@50" in df.columns


class TestPlotAggregateMetricResults:
    """Tests for the plot_aggregate_metric_results function."""

    @patch("matplotlib.pyplot.show", autospec=True)
    def test_mar_plot_distinguishes_unavailable_from_zero(
        self, mock_show: MagicMock
    ) -> None:
        """The standalone plot labels undefined recall distinctly from zero."""
        result = _make_mar_result(mar1=-1.0, mar10=0.0, mar100=0.5)

        result.plot()

        ax = plt.gcf().axes[0]
        assert [text.get_text() for text in ax.texts] == ["N/A", "0.00", "0.50"]
        assert ax.texts[0].get_position()[1] >= ax.get_ylim()[0]
        mock_show.assert_called_once()
        plt.close(plt.gcf())

    def test_aggregate_plot_distinguishes_unavailable_size_buckets(self) -> None:
        """The comparison plot labels an empty bucket for each model."""
        first = _make_mar_result(mar1=0.0, mar10=0.5, mar100=1.0)
        second = _make_mar_result(mar1=0.0, mar10=0.5, mar100=1.0)
        first.small_objects = _make_mar_result(mar1=-1.0, mar10=-1.0, mar100=-1.0)
        second.small_objects = _make_mar_result(mar1=-1.0, mar10=-1.0, mar100=-1.0)

        plot_aggregate_metric_results([first, second], include_object_sizes=True)

        ax = plt.gcf().axes[0]
        assert [text.get_text() for text in ax.texts] == [
            "0.00",
            "0.50",
            "1.00",
            "N/A",
            "N/A",
            "N/A",
            "0.00",
            "0.50",
            "1.00",
            "N/A",
            "N/A",
            "N/A",
        ]
        assert ax.texts[3].get_position()[1] >= ax.get_ylim()[0]
        plt.close(plt.gcf())

    @pytest.mark.parametrize(
        "plot",
        [
            pytest.param(lambda result: result.plot(), id="standalone"),
            pytest.param(
                lambda result: plot_aggregate_metric_results([result]),
                id="comparison",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "make_result",
        [
            pytest.param(_make_map_result, id="map"),
            pytest.param(_make_keypoint_map_result, id="keypoint-map"),
        ],
    )
    @patch("matplotlib.pyplot.show", autospec=True)
    def test_map_plot_labels_unavailable_score_inside_axis(
        self,
        mock_show: MagicMock,
        make_result: Callable[..., MetricResult],
        plot: Callable[[MetricResult], None],
    ) -> None:
        """Both mAP plots label an undefined score N/A inside the score axis."""
        result = make_result(map50=-1.0, map75=0.0)

        plot(result)

        ax = plt.gcf().axes[0]
        assert [text.get_text() for text in ax.texts] == ["0.00", "N/A", "0.00"]
        assert ax.texts[1].get_position()[1] >= ax.get_ylim()[0]
        plt.close(plt.gcf())

    def test_aggregate_plot_preserves_other_negative_labels(self) -> None:
        """The comparison plot preserves negative values for other metrics."""
        result = _make_f1_result(f1_50=-0.5, f1_75=0.0)

        plot_aggregate_metric_results([result])

        ax = plt.gcf().axes[0]
        assert [text.get_text() for text in ax.texts] == ["-0.50", "0.00"]
        plt.close(plt.gcf())

    def test_empty_list_raises(self) -> None:
        """Empty input raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            plot_aggregate_metric_results([])

    def test_mixed_types_raises(self) -> None:
        """Mixing different result types raises TypeError."""
        f1 = _make_f1_result()
        precision = _make_precision_result()
        with pytest.raises(TypeError, match="same type"):
            plot_aggregate_metric_results([f1, precision])

    def test_model_names_length_mismatch_raises(self) -> None:
        """model_names with wrong length raises ValueError."""
        f1 = _make_f1_result()
        with pytest.raises(ValueError, match="model_names length"):
            plot_aggregate_metric_results([f1], model_names=["a", "b"])

    @patch("matplotlib.pyplot.show")
    def test_plot_skips_show_by_default(self, mock_show: MagicMock) -> None:
        """Plotting does not display a figure unless requested."""
        r1 = _make_f1_result(f1_50=0.8, f1_75=0.6)
        r2 = _make_f1_result(f1_50=0.9, f1_75=0.7)
        plot_aggregate_metric_results([r1, r2], model_names=["YOLO", "DETR"])
        mock_show.assert_not_called()

    @patch("matplotlib.pyplot.show")
    def test_plot_shows_when_requested(self, mock_show: MagicMock) -> None:
        """Plotting displays a figure when show=True."""
        r1 = _make_f1_result(f1_50=0.8, f1_75=0.6)
        r2 = _make_f1_result(f1_50=0.9, f1_75=0.7)
        plot_aggregate_metric_results([r1, r2], model_names=["YOLO", "DETR"], show=True)
        mock_show.assert_called_once()

    def test_plot_keeps_user_font_family(self) -> None:
        """Plotting leaves the font family the user configured in rcParams."""
        from matplotlib import pyplot as plt

        results: list[MetricResult] = [
            _make_f1_result(),
            _make_f1_result(f1_50=0.9, f1_75=0.7),
        ]

        with plt.rc_context({"font.family": "serif"}):
            plot_aggregate_metric_results(results)
            font_family = plt.rcParams["font.family"]
        plt.close("all")

        assert font_family == ["serif"]

    def test_label_mismatch_raises(self) -> None:
        """Results with different object-size populations raise ValueError."""
        small = _make_f1_result(f1_50=0.5, f1_75=0.3)
        r_with_sizes = F1ScoreResult(
            metric_target=MetricTarget.BOXES,
            averaging_method=AveragingMethod.WEIGHTED,
            f1_scores=np.array([0.8, 0, 0, 0, 0, 0.6, 0, 0, 0, 0]),
            f1_per_class=np.zeros((1, 10)),
            iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
            matched_classes=np.array([0], dtype=np.int32),
            small_objects=small,
            medium_objects=None,
            large_objects=None,
        )
        r_without_sizes = _make_f1_result()
        with pytest.raises(ValueError, match="Label mismatch"):
            plot_aggregate_metric_results(
                [r_with_sizes, r_without_sizes], include_object_sizes=True
            )

    @pytest.mark.parametrize(
        ("metric_target", "averaging_method"),
        [
            pytest.param(
                MetricTarget.BOXES,
                AveragingMethod.MACRO,
                id="averaging-method",
            ),
            pytest.param(
                MetricTarget.MASKS,
                AveragingMethod.WEIGHTED,
                id="metric-target",
            ),
        ],
    )
    def test_configuration_mismatch_raises(
        self, metric_target: MetricTarget, averaging_method: AveragingMethod
    ) -> None:
        """Incompatible plot configurations raise instead of sharing a title."""
        first = _make_f1_result()
        second = _make_f1_result(
            metric_target=metric_target, averaging_method=averaging_method
        )

        with pytest.raises(ValueError, match="Plot configuration mismatch"):
            plot_aggregate_metric_results([first, second])

    def test_map_target_mismatch_raises(self) -> None:
        """MAP results with different targets cannot be combined."""
        first = _make_map_result(metric_target=MetricTarget.BOXES)
        second = _make_map_result(metric_target=MetricTarget.MASKS)

        with pytest.raises(ValueError, match="Plot configuration mismatch"):
            plot_aggregate_metric_results([first, second])

    def test_map_class_agnostic_mismatch_raises(self) -> None:
        """MAP results with different class handling cannot be combined."""
        first = _make_map_result(is_class_agnostic=False)
        second = _make_map_result(is_class_agnostic=True)

        with pytest.raises(ValueError, match="Plot configuration mismatch"):
            plot_aggregate_metric_results([first, second])


class TestGetPlotDetails:
    """Tests for _get_plot_details across result types."""

    def test_f1_without_object_sizes(self) -> None:
        """F1 plot details without object sizes has only 2 labels."""
        r = _make_f1_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert details.labels == ["F1@50", "F1@75"]
        assert len(details.values) == 2
        assert len(details.colors) == 2

    def test_f1_with_object_sizes(self) -> None:
        """F1 plot details preserve size-bucket order while skipping missing buckets."""
        small = _make_f1_result(f1_50=0.5, f1_75=0.3)
        large = _make_f1_result(f1_50=0.2, f1_75=0.1)
        r = F1ScoreResult(
            metric_target=MetricTarget.BOXES,
            averaging_method=AveragingMethod.WEIGHTED,
            f1_scores=np.array([0.8, 0, 0, 0, 0, 0.6, 0, 0, 0, 0]),
            f1_per_class=np.zeros((1, 10)),
            iou_thresholds=np.linspace(0.5, 0.95, 10, dtype=np.float32),
            matched_classes=np.array([0], dtype=np.int32),
            small_objects=small,
            medium_objects=None,
            large_objects=large,
        )
        details = r._get_plot_details(include_object_sizes=True)
        assert details.labels == [
            "F1@50",
            "F1@75",
            "Small: F1@50",
            "Small: F1@75",
            "Large: F1@50",
            "Large: F1@75",
        ]
        assert details.values == [0.8, 0.6, 0.5, 0.3, 0.2, 0.1]
        assert details.colors == (
            [LEGACY_COLOR_PALETTE[0]] * 2
            + [LEGACY_COLOR_PALETTE[3]] * 2
            + [LEGACY_COLOR_PALETTE[4]] * 2
        )

    def test_map_plot_details(self) -> None:
        """MeanAveragePrecisionResult returns 3 labels without sizes."""
        r = _make_map_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert details.labels == ["mAP@50:95", "mAP@50", "mAP@75"]

    def test_precision_plot_details(self) -> None:
        """PrecisionResult returns 2 labels without sizes."""
        r = _make_precision_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert details.labels == ["Precision@50", "Precision@75"]

    def test_recall_plot_details(self) -> None:
        """RecallResult returns 2 labels without sizes."""
        r = _make_recall_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert details.labels == ["Recall@50", "Recall@75"]

    def test_mar_plot_details(self) -> None:
        """MeanAverageRecallResult returns 3 labels without sizes."""
        r = _make_mar_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert details.labels == ["mAR @ 1", "mAR @ 10", "mAR @ 100"]

    def test_mar_with_object_sizes(self) -> None:
        """MAR plot details append all three values for an available size bucket."""
        medium = _make_mar_result(mar1=0.1, mar10=0.2, mar100=0.3)
        r = _make_mar_result()
        r.medium_objects = medium

        details = r._get_plot_details(include_object_sizes=True)

        assert details.labels == [
            "mAR @ 1",
            "mAR @ 10",
            "mAR @ 100",
            "Medium: mAR @ 1",
            "Medium: mAR @ 10",
            "Medium: mAR @ 100",
        ]
        assert details.values == [0.4, 0.7, 0.8, 0.1, 0.2, 0.3]
        assert (
            details.colors
            == [LEGACY_COLOR_PALETTE[0]] * 3 + [LEGACY_COLOR_PALETTE[2]] * 3
        )

    def test_title_excludes_object_size_when_disabled(self) -> None:
        """Title omits 'by Object Size' when include_object_sizes=False."""
        r = _make_f1_result()
        details = r._get_plot_details(include_object_sizes=False)
        assert "by Object Size" not in details.title

    def test_title_includes_object_size_when_enabled(self) -> None:
        """Title includes 'by Object Size' when include_object_sizes=True."""
        r = _make_f1_result()
        details = r._get_plot_details(include_object_sizes=True)
        assert "by Object Size" in details.title

    def test_metric_result_is_abstract(self) -> None:
        """MetricResult cannot be instantiated directly."""
        with pytest.raises(TypeError):
            MetricResult()  # type: ignore[abstract]
