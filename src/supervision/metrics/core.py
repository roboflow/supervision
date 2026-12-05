from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt

from supervision.draw.color import LEGACY_COLOR_PALETTE
from supervision.metrics.utils.utils import ensure_pandas_installed

if TYPE_CHECKING:
    import pandas as pd

R = TypeVar("R")
T = TypeVar("T")


def _append_object_size_plot_details(
    labels: list[str],
    values: list[float],
    colors: list[str],
    *,
    include_object_sizes: bool,
    metric_labels: list[str],
    small_objects: T | None,
    medium_objects: T | None,
    large_objects: T | None,
    value_getter: Callable[[T], list[float]],
) -> None:
    """Append available object-size bars using the shared category order and colors."""
    if not include_object_sizes:
        return

    for name, palette_index, object_sizes in (
        ("Small", 3, small_objects),
        ("Medium", 2, medium_objects),
        ("Large", 4, large_objects),
    ):
        if object_sizes is None:
            continue
        labels.extend(f"{name}: {metric_label}" for metric_label in metric_labels)
        values.extend(value_getter(object_sizes))
        colors.extend([LEGACY_COLOR_PALETTE[palette_index]] * len(metric_labels))


def _mean_valid_score(scores: npt.NDArray[np.float64]) -> float:
    """Average the scores that are not the `-1` sentinel, or return `-1`."""
    valid_scores = scores[scores > -1]
    if len(valid_scores) > 0:
        return float(valid_scores.mean())
    return -1


def _scores_to_pandas(
    scores: dict[str, float],
    object_sizes: list[tuple[str, MetricResult | None]],
) -> pd.DataFrame:
    """Build a one-row DataFrame of scores and prefixed per-size scores.

    Args:
        scores: Column name to score for the overall result.
        object_sizes: `(prefix, result)` pairs; each present result's own
            :meth:`~supervision.metrics.core.MetricResult.to_pandas` columns are
            added as `{prefix}_{column}`.

    Returns:
        A DataFrame with a single row.
    """
    ensure_pandas_installed()
    import pandas as pd

    pandas_data: dict[str, object] = dict(scores)
    for prefix, result in object_sizes:
        if result is None:
            continue
        for key, value in result.to_pandas().items():
            pandas_data[f"{prefix}_{key}"] = value
    return pd.DataFrame(pandas_data, index=[0])


def _score_bar_label(value: float, *, has_sentinel: bool) -> tuple[str, float]:
    """Return the text of a score bar label and the height to draw it at.

    When `has_sentinel` is set, a `-1` score means the metric is undefined, for example
    without targets, so it reads `N/A` just above the axis instead of a numeric label
    below the visible `[0, 1]` range.
    """
    if has_sentinel and value == -1:
        return "N/A", 0.02
    return f"{value:.2f}", value + 0.02


def _show_bar_plot(details: PlotDetails) -> None:
    """Draw score bars with their values on a `[0, 1]` axis and show them.

    Every caller reports undefined scores as `-1`, so such bars are labelled `N/A`.
    """
    from matplotlib import pyplot as plt
    from matplotlib import rc_context

    with rc_context({"font.family": "monospace"}):
        _, ax = plt.subplots(figsize=(10, 6))
        ax.set_ylim(0, 1)
        ax.set_ylabel("Value", fontweight="bold")
        ax.set_title(details.title, fontweight="bold")

        x_positions = range(len(details.labels))
        bars = ax.bar(x_positions, details.values, color=details.colors, align="center")

        ax.set_xticks(x_positions)
        ax.set_xticklabels(details.labels, rotation=45, ha="right")

        for bar in bars:
            label, label_y = _score_bar_label(bar.get_height(), has_sentinel=True)
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                label_y,
                label,
                ha="center",
                va="bottom",
            )

    plt.tight_layout()
    plt.show()


@dataclass
class PlotDetails:
    """Container for bar-chart data returned by ``MetricResult._get_plot_details``.

    Attributes:
        labels: Bar labels (x-axis tick labels).
        values: Bar heights (metric values).
        colors: One hex color string per bar (e.g. ``"#A351FB"``).
        title: Chart title.
    """

    labels: list[str] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    colors: list[str] = field(default_factory=list)
    title: str = ""


class MetricResult(ABC):
    """Abstract base class shared by all metric result dataclasses."""

    @abstractmethod
    def to_pandas(self) -> pd.DataFrame:
        """Convert the result to a :class:`~pandas.DataFrame`."""
        raise NotImplementedError

    @abstractmethod
    def plot(self) -> None:
        """Render a bar-chart of the result."""
        raise NotImplementedError

    @abstractmethod
    def _get_plot_details(self, include_object_sizes: bool = True) -> PlotDetails:
        """Return labels, values, colors, and title for a bar chart.

        Args:
            include_object_sizes: When ``True`` (default), include bars for
                small / medium / large object-size categories.
        """
        raise NotImplementedError


class Metric(ABC, Generic[R]):
    """The base class for all supervision metrics."""

    @abstractmethod
    def update(self, *args: Any, **kwargs: Any) -> Metric[R]:
        """Add data to the metric, without computing the result.

        Return the metric itself to allow method chaining.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset internal metric state."""
        raise NotImplementedError

    @abstractmethod
    def compute(self, *args: Any, **kwargs: Any) -> R:
        """Compute the metric from the internal state and return the result."""
        raise NotImplementedError


class MetricTarget(Enum):
    """Specifies what type of detection is used to compute the metric.

    Attributes:
        BOXES: xyxy bounding boxes
        MASKS: Binary masks
        ORIENTED_BOUNDING_BOXES: Oriented bounding boxes (OBB)
    """

    BOXES = "boxes"
    MASKS = "masks"
    ORIENTED_BOUNDING_BOXES = "obb"


class AveragingMethod(Enum):
    """Defines different ways of averaging the metric results.

    Suppose, before returning the final result, a metric is computed for each class.
    How do you combine those to get the final number?

    Attributes:
        MACRO: Calculate the metric for each class and average the results. The simplest
            averaging method, but it does not take class imbalance into account.
        MICRO: Calculate the metric globally by counting the total true positives, false
            positives, and false negatives. Micro averaging is useful when you want to
            give more importance to classes with more samples. It's also more
            appropriate if you have an imbalance in the number of instances per class.
        WEIGHTED: Calculate the metric for each class and average the results, weighted
            by the number of true instances of each class. Use weighted averaging if
            you want to take class imbalance into account.
    """

    MACRO = "macro"
    MICRO = "micro"
    WEIGHTED = "weighted"


@dataclass
class ConfidenceThresholdResult:
    """Result of sweeping confidence thresholds on accumulated predictions and targets.

    Produced by
    :meth:`~supervision.metrics.f1_score.F1Score.optimize_confidence_threshold`,
    :meth:`~supervision.metrics.precision.Precision.optimize_confidence_threshold`,
    and :meth:`~supervision.metrics.recall.Recall.optimize_confidence_threshold`.

    Attributes:
        metric_name: Display name of the optimized metric (e.g. ``"F1Score"``).
        metric_target: Detection geometry evaluated (boxes, masks, or OBBs).
        averaging_method: Class-aggregation mode used when computing ``scores``.
        iou_threshold: IoU matching threshold used during evaluation.
        threshold: Confidence cutoff achieving the highest metric score. Ties
            are broken in favor of the highest threshold; scores within
            ``1e-12`` of the maximum count as tied.
        score: Metric score at ``threshold``.
        thresholds: Candidate confidence thresholds evaluated, shape ``(K,)``.
        scores: Overall metric score at each candidate threshold, shape ``(K,)``.
        per_class_thresholds: Mapping from each class ID in ``matched_classes``
            to its own optimal confidence threshold.
        per_class_scores: Per-class metric scores of shape
            ``(len(matched_classes), K)``.
        matched_classes: Sorted class IDs present in the predictions or in the
            scored (neither crowd nor ignore) ground truth.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> from supervision.metrics import F1Score
        >>> predictions = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10], [40, 40, 50, 50]]),
        ...     confidence=np.array([0.85, 0.25]),
        ...     class_id=np.array([0, 0]),
        ... )
        >>> targets = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0]),
        ... )
        >>> result = (
        ...     F1Score().update(predictions, targets).optimize_confidence_threshold()
        ... )
        >>> round(result.threshold, 2), round(result.score, 2)
        (0.85, 1.0)

        ```
    """

    metric_name: str
    metric_target: MetricTarget
    averaging_method: AveragingMethod
    iou_threshold: float
    threshold: float
    score: float
    thresholds: npt.NDArray[np.float64]
    scores: npt.NDArray[np.float64]
    per_class_thresholds: dict[int, float]
    per_class_scores: npt.NDArray[np.float64]
    matched_classes: npt.NDArray[np.int32]

    def __str__(self) -> str:
        """Render a concise summary of the optimal confidence cutoff and score.

        Returns:
            Multi-line summary of the optimal global threshold, best score,
                and per-class thresholds.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision.metrics import F1Score
            >>> res = F1Score().optimize_confidence_threshold()
            >>> "No classes matched" in str(res)
            True

            ```
        """
        lines = [
            f"{self.metric_name} Confidence Threshold Optimization:",
            f"Metric target:     {self.metric_target}",
            f"Averaging method:  {self.averaging_method}",
            f"IoU threshold:     {self.iou_threshold:.2f}",
            f"Best threshold:    {self.threshold:.4f}",
            f"Best score:        {self.score:.4f}",
            "Per-class thresholds:",
        ]
        if not self.per_class_thresholds:
            lines.append("  No classes matched")
        else:
            for class_id, class_threshold in self.per_class_thresholds.items():
                lines.append(f"  {class_id}: {class_threshold:.4f}")
        return "\n".join(lines)

    def to_pandas(self) -> pd.DataFrame:
        """Convert the threshold sweep curve to a :class:`~pandas.DataFrame`.

        Returns:
            DataFrame with ``confidence_threshold`` and metric score columns,
                one row per evaluated candidate threshold.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision.metrics import F1Score
            >>> res = F1Score().optimize_confidence_threshold(thresholds=[0.3, 0.7])
            >>> list(res.to_pandas().columns), len(res.to_pandas())
            (['confidence_threshold', 'score'], 2)

            ```
        """
        ensure_pandas_installed()
        import pandas as pd

        return pd.DataFrame(
            {
                "confidence_threshold": self.thresholds,
                "score": self.scores,
            }
        )

    def plot(self) -> None:
        """Plot the metric score curve against evaluated confidence thresholds.

        Displays the Matplotlib figure with a dashed marker at ``threshold``
        and returns ``None``.

        Example:
            ```pycon
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from supervision.metrics import F1Score
            >>> res = F1Score().optimize_confidence_threshold(thresholds=[0.3, 0.7])
            >>> res.plot()  # doctest: +SKIP

            ```
        """
        from matplotlib import pyplot as plt
        from matplotlib import rc_context

        order = np.argsort(self.thresholds)
        sorted_thresholds = self.thresholds[order]
        sorted_scores = self.scores[order]

        with rc_context({"font.family": "monospace"}):
            _, ax = plt.subplots(figsize=(10, 6))
            ax.plot(
                sorted_thresholds,
                sorted_scores,
                color=LEGACY_COLOR_PALETTE[0],
                linewidth=2.0,
                label=self.metric_name,
            )
            ax.axvline(
                self.threshold,
                color=LEGACY_COLOR_PALETTE[1],
                linestyle="--",
                linewidth=1.5,
                label=f"Best ({self.threshold:.3f})",
            )
            ax.scatter(
                [self.threshold],
                [self.score],
                color=LEGACY_COLOR_PALETTE[1],
                zorder=5,
            )
            ax.set_ylim(0, 1.05)
            ax.set_xlabel("Confidence Threshold", fontweight="bold")
            ax.set_ylabel(self.metric_name, fontweight="bold")
            ax.set_title(
                f"{self.metric_name} vs Confidence Threshold"
                f"\n(IoU@{self.iou_threshold:.2f}, target: {self.metric_target.value},"
                f" averaging: {self.averaging_method.value})",
                fontweight="bold",
            )
            ax.legend()

        plt.tight_layout()
        plt.show()
