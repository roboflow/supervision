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

_RECALL_LABELS = _ResultLabels(
    short="R",
    long="Recall",
    plot_title="Recall",
    metric_target_padding="    ",
)


class Recall(_ConfusionMatrixMetric["RecallResult"]):
    """Recall is a metric used to evaluate object detection models. It is the ratio of
    true positive detections to the total number of ground truth instances. We calculate
    it at different IoU thresholds.

    In simple terms, Recall is a measure of a model's completeness, calculated as:

    `Recall = TP / (TP + FN)`

    Here, `TP` is the number of true positives (correct detections), and `FN` is the
    number of false negatives (missed detections).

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
        >>> from supervision.metrics import Recall
        >>> predictions = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0]),
        ...     confidence=np.array([0.9])
        ... )
        >>> targets = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0])
        ... )
        >>> recall_metric = Recall()
        >>> recall_result = recall_metric.update(predictions, targets).compute()
        >>> round(float(recall_result.recall_at_50), 2)
        1.0

        ```

        A class that only ever appears in the predictions (for example a detection
        on a background image with no ground truth) has no instances to recall, so
        it is tracked with a recall of `0.0` rather than dropped. This keeps the
        tracked class set aligned with Precision and F1Score for the same input:

        ```pycon
        >>> predictions = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10], [100, 0, 110, 10]]),
        ...     class_id=np.array([0, 1]),  # class 1 has no ground-truth instance
        ...     confidence=np.array([0.9, 0.8])
        ... )
        >>> targets = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0])
        ... )
        >>> recall_result = Recall().update(predictions, targets).compute()
        >>> recall_result.matched_classes.tolist()
        [0, 1]
        >>> round(float(recall_result.recall_per_class[0][0]), 2)  # matched class 0
        1.0
        >>> round(float(recall_result.recall_per_class[1][0]), 2)  # prediction-only
        0.0

        ```

    ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/recall_plot_example.png
    ){ align=center width="800" }
    """

    _metric_name = "Recall"

    def __init__(
        self,
        metric_target: MetricTarget = MetricTarget.BOXES,
        averaging_method: AveragingMethod = AveragingMethod.WEIGHTED,
    ):
        """Initialize the Recall metric.

        Args:
            metric_target: The type of detection data to use.
            averaging_method: The averaging method used to compute the
                recall. Determines how the recall is aggregated across classes.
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
    ) -> Recall:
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

    def compute(self) -> RecallResult:
        """Calculate the recall metric based on the stored predictions and ground-truth
        data, at different IoU thresholds.

        Returns:
            The recall metric result.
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
        """Find the confidence cutoff maximizing accumulated recall.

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
            :meth:`~supervision.metrics.recall.Recall.compute`, run on the
            predictions with ``confidence >= cutoff``, at the same IoU level for
            ``WEIGHTED`` and ``MICRO`` averaging. Under ``MACRO`` it can differ for
            a class with no scored targets whose kept predictions are all
            crowd/ignore-absorbed at ``iou_threshold``.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from supervision.metrics import Recall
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
            ...     Recall()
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
        """Return the recall implied by each entry of the confusion matrix."""
        return self._compute_recall(confusion_matrix)

    def _build_result(
        self,
        scores: npt.NDArray[np.float64],
        per_class_scores: npt.NDArray[np.float64],
        iou_thresholds: npt.NDArray[np.float32],
        matched_classes: npt.NDArray[np.int32],
    ) -> RecallResult:
        """Wrap the computed recall scores in a
        :class:`~supervision.metrics.recall.RecallResult`."""
        return RecallResult(
            metric_target=self._metric_target,
            averaging_method=self.averaging_method,
            recall_scores=scores,
            recall_per_class=per_class_scores,
            iou_thresholds=iou_thresholds,
            matched_classes=matched_classes,
            small_objects=None,
            medium_objects=None,
            large_objects=None,
        )

    @staticmethod
    def _compute_recall(
        confusion_matrix: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Broadcastable function, computing the recall from the confusion matrix.

        Args:
            confusion_matrix: shape (N, ..., 3), where the last dimension
                contains the true positives, false positives, and false negatives.

        Returns:
            shape (N, ...), containing the recall for each element.
        """
        true_positives, _, false_negatives = _split_confusion_matrix(confusion_matrix)

        denominator = true_positives + false_negatives
        recall = np.divide(
            true_positives,
            denominator,
            out=np.zeros_like(true_positives),
            where=denominator != 0,
        )

        result_recall: npt.NDArray[np.float64] = recall
        return result_recall


@dataclass
class RecallResult(MetricResult):
    """The results of the recall metric calculation.

    Defaults to `0` if no detections or targets were provided.

    Attributes:
        metric_target: the type of data used for the metric -
            boxes, masks or oriented bounding boxes.
        averaging_method: the averaging method used to compute the
            recall. Determines how the recall is aggregated across classes.
        recall_at_50: the recall at IoU threshold of `0.5`.
        recall_at_75: the recall at IoU threshold of `0.75`.
        recall_scores: the recall scores at each IoU threshold.
            Shape: `(num_iou_thresholds,)`
        recall_per_class: the recall scores per class and IoU threshold.
            Shape: `(num_classes, num_iou_thresholds)`
        iou_thresholds: the IoU thresholds used in the calculations.
        matched_classes: the class IDs present in either predictions or ground
            truth. Corresponds to the rows of `recall_per_class`. Classes that
            appear only in predictions (no ground-truth instances) are included;
            their per-threshold recall values will be `0.0`.
        small_objects: the Recall metric results
            for small objects (area < 32²).
        medium_objects: the Recall metric results
            for medium objects (32² ≤ area < 96²).
        large_objects: the Recall metric results
            for large objects (area ≥ 96²).
    """

    metric_target: MetricTarget
    averaging_method: AveragingMethod

    @property
    def recall_at_50(self) -> float:
        return float(self.recall_scores[0])

    @property
    def recall_at_75(self) -> float:
        return float(self.recall_scores[5])

    recall_scores: npt.NDArray[np.float64]
    recall_per_class: npt.NDArray[np.float64]
    iou_thresholds: npt.NDArray[np.float32]
    matched_classes: npt.NDArray[np.int32]

    small_objects: RecallResult | None
    medium_objects: RecallResult | None
    large_objects: RecallResult | None

    def _result_view(self) -> _ResultView:
        """Describe this result in the form the shared renderers consume."""
        return _ResultView(
            class_name=self.__class__.__name__,
            labels=_RECALL_LABELS,
            metric_target=self.metric_target,
            averaging_method=self.averaging_method,
            score_at_50=self.recall_at_50,
            score_at_75=self.recall_at_75,
            scores=self.recall_scores,
            per_class_scores=self.recall_per_class,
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
            >>> from supervision.metrics import Recall
            >>> predictions = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     class_id=np.array([0]),
            ...     confidence=np.array([0.9])
            ... )
            >>> targets = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     class_id=np.array([0])
            ... )
            >>> recall_metric = Recall()
            >>> recall_result = recall_metric.update(predictions, targets).compute()
            >>> print(recall_result)  # doctest: +ELLIPSIS
            RecallResult:
            Metric target:    MetricTarget.BOXES
            Averaging method: AveragingMethod.WEIGHTED
            R @ 50:     1.0000
            R @ 75:     1.0000
            R @ thresh: [1. ... 1.]
            IoU thresh: [0.5  0.55 ... 0.95]
            Recall per class:
              0: [1. ... 1.]
            ...
            Medium objects:
              RecallResult:
              Metric target:    MetricTarget.BOXES
              Averaging method: AveragingMethod.WEIGHTED
              R @ 50:     0.0000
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
        """Return bar-chart data for recall scores.

        Args:
            include_object_sizes: When ``True``, include bars for
                small / medium / large object-size categories.
        """
        labels = ["Recall@50", "Recall@75"]
        values = [self.recall_at_50, self.recall_at_75]
        colors = [LEGACY_COLOR_PALETTE[0]] * 2
        _append_object_size_plot_details(
            labels,
            values,
            colors,
            include_object_sizes=include_object_sizes,
            metric_labels=["R@50", "R@75"],
            small_objects=self.small_objects,
            medium_objects=self.medium_objects,
            large_objects=self.large_objects,
            value_getter=lambda result: [result.recall_at_50, result.recall_at_75],
        )

        size_suffix = ", by Object Size" if include_object_sizes else ""
        title = (
            f"Recall{size_suffix}"
            f"\n(target: {self.metric_target.value},"
            f" averaging: {self.averaging_method.value})"
        )
        return PlotDetails(labels=labels, values=values, colors=colors, title=title)

    def plot(self) -> None:
        """Plot the recall results.

        ![example_plot](
        https://media.roboflow.com/supervision-docs/metrics/recall_plot_example.png
        ){ align=center width="800" }
        """
        _plot_result(self._result_view())
