from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from supervision.detection.core import Detections
from supervision.draw.color import LEGACY_COLOR_PALETTE
from supervision.metrics._confusion_matrix import (
    _ConfusionMatrixMetric,
    _format_result,
    _optional_result_view,
    _plot_result,
    _result_to_pandas,
    _ResultLabels,
    _ResultView,
    _split_confusion_matrix,
)
from supervision.metrics.core import (
    AveragingMethod,
    ConfidenceThresholdResult,
    MetricResult,
    MetricTarget,
    PlotDetails,
    _append_object_size_plot_details,
)

if TYPE_CHECKING:
    import pandas as pd

_F1_LABELS = _ResultLabels(
    short="F1",
    long="F1",
    plot_title="F1 Score",
    metric_target_padding=" ",
)


class F1Score(_ConfusionMatrixMetric["F1ScoreResult"]):
    """F1 Score is a metric used to evaluate object detection models. It is the harmonic
    mean of precision and recall, calculated at different IoU thresholds.

    In simple terms, F1 Score is a measure of a model's balance between precision and
    recall (accuracy and completeness), calculated as:

    `F1 = 2 * (precision * recall) / (precision + recall)`

    Targets marked as crowd regions in `targets.data["iscrowd"]`, loaded by
    :meth:`~supervision.dataset.core.DetectionDataset.from_coco`, or marked in
    `targets.data["ignore"]` are COCO ignore regions, as in
    :class:`~supervision.metrics.mean_average_precision.MeanAveragePrecision`: they
    are not counted as missed objects, and a prediction matched to one is neither a
    true nor a false positive. A crowd region can absorb any number of predictions,
    each overlapping it by the share of its own area inside the region.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> from supervision.metrics import F1Score
        >>> predictions = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0]),
        ...     confidence=np.array([0.9])
        ... )
        >>> targets = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0])
        ... )
        >>> f1_metric = F1Score()
        >>> f1_result = f1_metric.update(predictions, targets).compute()
        >>> round(float(f1_result.f1_50), 2)
        1.0

        ```

    ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/f1_plot_example.png
    ){ align=center width="800" }
    """

    _metric_name = "F1Score"

    def __init__(
        self,
        metric_target: MetricTarget = MetricTarget.BOXES,
        averaging_method: AveragingMethod = AveragingMethod.WEIGHTED,
    ):
        """Initialize the F1Score metric.

        Args:
            metric_target: The type of detection data to use.
            averaging_method: The averaging method used to compute the
                F1 scores. Determines how the F1 scores are aggregated across classes.
        """
        self._metric_target = metric_target
        self.averaging_method = averaging_method

        self._predictions_list: list[Detections] = []
        self._targets_list: list[Detections] = []

    def reset(self) -> None:
        """Reset the metric to its initial state, clearing all stored data."""
        self._predictions_list = []
        self._targets_list = []

    def update(
        self,
        predictions: Detections | list[Detections],
        targets: Detections | list[Detections],
    ) -> F1Score:
        """Add new predictions and targets to the metric, but do not compute the result.

        Args:
            predictions: The predicted detections.
            targets: The target detections.

        Returns:
            The updated metric instance.
        """
        if not isinstance(predictions, list):
            predictions = [predictions]
        if not isinstance(targets, list):
            targets = [targets]

        if len(predictions) != len(targets):
            raise ValueError(
                f"The number of predictions ({len(predictions)}) and"
                f" targets ({len(targets)}) during the update must be the same."
            )

        self._predictions_list.extend(predictions)
        self._targets_list.extend(targets)

        return self

    def compute(self) -> F1ScoreResult:
        """Calculate the F1 score metric based on the stored predictions and ground-
        truth data, at different IoU thresholds.

        Returns:
            The F1 score metric result.
        """
        result, small, medium, large = self._compute_all_sizes()
        result.small_objects = small
        result.medium_objects = medium
        result.large_objects = large

        return result

    def optimize_confidence_threshold(
        self,
        iou_threshold: float = 0.5,
        thresholds: Sequence[float] | npt.NDArray[np.floating] | None = None,
    ) -> ConfidenceThresholdResult:
        """Find the confidence cutoff maximizing accumulated F1 score.

        Args:
            iou_threshold: IoU matching threshold in ``(0, 1]``. Defaults to
                ``0.5``.
            thresholds: Optional candidate confidence cutoffs. When ``None``,
                every distinct finite observed prediction confidence is evaluated
                (crowd/ignore predictions included), or ``[0.0]`` when there is
                none. Non-finite confidences are never candidates: a NaN
                prediction is never kept, ``+inf`` is kept at every cutoff and
                ``-inf`` never.

        Returns:
            :class:`~supervision.metrics.core.ConfidenceThresholdResult` with
            the optimal cutoff, score curve, and per-class thresholds.

        Raises:
            ValueError: If ``iou_threshold`` is a boolean, non-numeric, outside
                ``(0, 1]`` or rounds to 0 in float32; if ``thresholds`` is empty,
                of boolean dtype, not 1-D or non-finite; if non-empty predictions
                lack ``class_id`` or ``confidence``; if targets are non-empty and
                they or the predictions, even empty ones, lack ``class_id``; or if
                non-empty predictions or targets lack masks under
                :attr:`~supervision.metrics.core.MetricTarget.MASKS`, or oriented
                corners shaped ``(N, 4, 2)`` under
                :attr:`~supervision.metrics.core.MetricTarget.ORIENTED_BOUNDING_BOXES`.

        Note:
            The sweep keeps one target-by-prediction IoU matrix per stored image
            until it returns, so its memory grows with ``targets * predictions``
            summed over all images.

            The score at a cutoff matches
            :meth:`~supervision.metrics.f1_score.F1Score.compute`, run on the
            predictions with ``confidence >= cutoff``, at the same IoU level for
            ``WEIGHTED`` and ``MICRO`` averaging. Under ``MACRO`` it can differ for
            a class with no scored targets whose kept predictions are all
            crowd/ignore-absorbed at ``iou_threshold``.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from supervision.metrics import F1Score
            >>> predictions = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]]),
            ...     confidence=np.array([0.9, 0.3]),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> targets = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     class_id=np.array([0]),
            ... )
            >>> opt = (
            ...     F1Score()
            ...     .update(predictions, targets)
            ...     .optimize_confidence_threshold()
            ... )
            >>> round(opt.threshold, 2), round(opt.score, 2)
            (0.9, 1.0)

            ```
        """
        return self._optimize_confidence_threshold(
            iou_threshold=iou_threshold,
            thresholds=thresholds,
        )

    def _score_from_confusion_matrix(
        self, confusion_matrix: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Return the F1 score implied by each entry of the confusion matrix."""
        return self._compute_f1(confusion_matrix)

    def _build_result(
        self,
        scores: npt.NDArray[np.float64],
        per_class_scores: npt.NDArray[np.float64],
        iou_thresholds: npt.NDArray[np.float32],
        matched_classes: npt.NDArray[np.int32],
    ) -> F1ScoreResult:
        """Wrap the computed F1 scores in a
        :class:`~supervision.metrics.f1_score.F1ScoreResult`."""
        return F1ScoreResult(
            metric_target=self._metric_target,
            averaging_method=self.averaging_method,
            f1_scores=scores,
            f1_per_class=per_class_scores,
            iou_thresholds=iou_thresholds,
            matched_classes=matched_classes,
            small_objects=None,
            medium_objects=None,
            large_objects=None,
        )

    @staticmethod
    def _compute_f1(
        confusion_matrix: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Broadcastable function, computing the F1 score from the confusion matrix.

        Args:
            confusion_matrix: shape (N, ..., 3), where the last dimension
                contains the true positives, false positives, and false negatives.

        Returns:
            shape (N, ...), containing the F1 score for each element.
        """
        true_positives, false_positives, false_negatives = _split_confusion_matrix(
            confusion_matrix
        )

        # Alternate formula, avoids multiple zero division checks
        denominator = 2 * true_positives + false_positives + false_negatives
        f1_score = np.divide(
            2 * true_positives,
            denominator,
            out=np.zeros_like(denominator, dtype=np.float64),
            where=denominator != 0,
        )

        result_f1_score: npt.NDArray[np.float64] = f1_score
        return result_f1_score


@dataclass
class F1ScoreResult(MetricResult):
    """The results of the F1 score metric calculation.

    Defaults to `0` if no detections or targets were provided.

    Attributes:
        metric_target: the type of data used for the metric -
            boxes, masks or oriented bounding boxes.
        averaging_method: the averaging method used to compute the
            F1 scores. Determines how the F1 scores are aggregated across classes.
        f1_50: the F1 score at IoU threshold of `0.5`.
        f1_75: the F1 score at IoU threshold of `0.75`.
        f1_scores: the F1 scores at each IoU threshold.
            Shape: `(num_iou_thresholds,)`
        f1_per_class: the F1 scores per class and IoU threshold.
            Shape: `(num_classes, num_iou_thresholds)`
        iou_thresholds: the IoU thresholds used in the calculations.
        matched_classes: the class IDs present in either predictions or ground
            truth. Corresponds to the rows of `f1_per_class`. Classes that
            appear only in predictions (no ground-truth instances) are
            included; their per-threshold F1 values will be `0.0`.
        small_objects: the F1 metric results
            for small objects (area < 32²).
        medium_objects: the F1 metric results
            for medium objects (32² ≤ area < 96²).
        large_objects: the F1 metric results
            for large objects (area ≥ 96²).
    """

    metric_target: MetricTarget
    averaging_method: AveragingMethod

    @property
    def f1_50(self) -> float:
        return float(self.f1_scores[0])

    @property
    def f1_75(self) -> float:
        return float(self.f1_scores[5])

    f1_scores: npt.NDArray[np.float64]
    f1_per_class: npt.NDArray[np.float64]
    iou_thresholds: npt.NDArray[np.float32]
    matched_classes: npt.NDArray[np.int32]

    small_objects: F1ScoreResult | None
    medium_objects: F1ScoreResult | None
    large_objects: F1ScoreResult | None

    def _result_view(self) -> _ResultView:
        """Describe this result in the form the shared renderers consume."""
        return _ResultView(
            class_name=self.__class__.__name__,
            labels=_F1_LABELS,
            metric_target=self.metric_target,
            averaging_method=self.averaging_method,
            score_at_50=self.f1_50,
            score_at_75=self.f1_75,
            scores=self.f1_scores,
            per_class_scores=self.f1_per_class,
            iou_thresholds=self.iou_thresholds,
            matched_classes=self.matched_classes,
            small_objects=_optional_result_view(self.small_objects),
            medium_objects=_optional_result_view(self.medium_objects),
            large_objects=_optional_result_view(self.large_objects),
        )

    def __str__(self) -> str:
        """Format as a pretty string.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from supervision.metrics import F1Score
            >>> predictions = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     class_id=np.array([0]),
            ...     confidence=np.array([0.9])
            ... )
            >>> targets = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     class_id=np.array([0])
            ... )
            >>> f1_metric = F1Score()
            >>> f1_result = f1_metric.update(predictions, targets).compute()
            >>> print(f1_result)  # doctest: +ELLIPSIS
            F1ScoreResult:
            Metric target: MetricTarget.BOXES
            Averaging method: AveragingMethod.WEIGHTED
            F1 @ 50:     1.0000
            F1 @ 75:     1.0000
            F1 @ thresh: [1. ... 1.]
            IoU thresh:  [0.5  0.55 ... 0.95]
            F1 per class:
              0: [1. ... 1.]
            ...
            Medium objects:
              F1ScoreResult:
              Metric target: MetricTarget.BOXES
              Averaging method: AveragingMethod.WEIGHTED
              F1 @ 50:     0.0000
              ...

            ```
        """
        return _format_result(self._result_view())

    def to_pandas(self) -> pd.DataFrame:
        """Convert the result to a pandas DataFrame.

        Returns:
            The result as a DataFrame.
        """
        return _result_to_pandas(self._result_view())

    def _get_plot_details(self, include_object_sizes: bool = True) -> PlotDetails:
        """Return bar-chart data for F1 scores.

        Args:
            include_object_sizes: When ``True``, include bars for
                small / medium / large object-size categories.
        """
        labels = ["F1@50", "F1@75"]
        values = [self.f1_50, self.f1_75]
        colors = [LEGACY_COLOR_PALETTE[0]] * 2
        _append_object_size_plot_details(
            labels,
            values,
            colors,
            include_object_sizes=include_object_sizes,
            metric_labels=["F1@50", "F1@75"],
            small_objects=self.small_objects,
            medium_objects=self.medium_objects,
            large_objects=self.large_objects,
            value_getter=lambda result: [result.f1_50, result.f1_75],
        )

        size_suffix = ", by Object Size" if include_object_sizes else ""
        title = (
            f"F1 Score{size_suffix}"
            f"\n(target: {self.metric_target.value},"
            f" averaging: {self.averaging_method.value})"
        )
        return PlotDetails(labels=labels, values=values, colors=colors, title=title)

    def plot(self) -> None:
        """Plot the F1 results.

        ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/f1_plot_example.png
        ){ align=center width="800" }
        """
        _plot_result(self._result_view())
