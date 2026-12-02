from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from supervision.metrics.core import MetricResult, _score_bar_label
from supervision.metrics.keypoint_mean_average_precision import (
    KeyPointMeanAveragePrecisionResult,
)
from supervision.metrics.mean_average_precision import MeanAveragePrecisionResult
from supervision.metrics.mean_average_recall import MeanAverageRecallResult
from supervision.metrics.utils.utils import ensure_pandas_installed
from supervision.visual.color import LEGACY_COLOR_PALETTE

if TYPE_CHECKING:
    import pandas as pd

#: Result types that report an undefined score as the `-1` sentinel.
_SENTINEL_RESULT_TYPES = (
    KeyPointMeanAveragePrecisionResult,
    MeanAveragePrecisionResult,
    MeanAverageRecallResult,
)


def aggregate_metric_results(
    metric_results: list[MetricResult],
    *,
    model_names: list[str] | None = None,
    include_object_sizes: bool = False,
) -> pd.DataFrame:
    """Combine several :class:`~supervision.metrics.core.MetricResult` objects into a
    single DataFrame.

    Each row corresponds to one result (one model). All results must be of the
    same concrete type (e.g. all :class:`~supervision.metrics.f1_score.F1ScoreResult`).

    Args:
        metric_results: A list of metric results to aggregate.
        model_names: Optional display names for each result. When provided,
            the DataFrame index is set to these names. Must have the same
            length as *metric_results*.
        include_object_sizes: When ``True``, include columns for
            small / medium / large object-size categories.

    Returns:
        A :class:`~pandas.DataFrame` with one row per result and columns for
        each metric value.

    Raises:
        ValueError: If the list is empty.
        ValueError: If *model_names* length does not match *metric_results*.
        TypeError: If the list contains mixed result types.
    """
    if not metric_results:
        raise ValueError("metric_results must not be empty.")

    ensure_pandas_installed()
    import pandas as pd

    result_type = type(metric_results[0])
    for result in metric_results[1:]:
        if type(result) is not result_type:
            raise TypeError(
                f"All metric results must be the same type. "
                f"Expected {result_type.__name__}, "
                f"got {type(result).__name__}."
            )

    if model_names is not None and len(model_names) != len(metric_results):
        raise ValueError(
            f"model_names length ({len(model_names)}) must match "
            f"metric_results length ({len(metric_results)})."
        )

    frames = [result.to_pandas() for result in metric_results]
    df = pd.concat(frames, ignore_index=True)

    if not include_object_sizes:
        size_prefixes = ("small_objects_", "medium_objects_", "large_objects_")
        cols_to_drop = [col for col in df.columns if col.startswith(size_prefixes)]
        df = df.drop(columns=cols_to_drop)

    if model_names is not None:
        df.index = pd.Index(model_names)

    return df


def plot_aggregate_metric_results(
    metric_results: list[MetricResult],
    *,
    model_names: list[str] | None = None,
    include_object_sizes: bool = False,
    show: bool = False,
) -> None:
    """Plot multiple :class:`~supervision.metrics.core.MetricResult` objects on a single
    grouped bar chart.

    Each group of bars corresponds to a metric label (e.g. ``"F1@50"``), and
    each bar within the group corresponds to one model.

    Args:
        metric_results: A list of metric results to plot.
        model_names: Optional display names for each result (used in the
            legend). When ``None``, results are labelled ``"Model 1"``,
            ``"Model 2"``, etc.
        include_object_sizes: When ``True``, include bars for
            small / medium / large object-size categories.
        show: When ``True``, display the completed plot with ``plt.show()``.

    Raises:
        ValueError: If the list is empty.
        ValueError: If *model_names* length does not match *metric_results*.
        ValueError: If results have mismatched plot details.
        TypeError: If the list contains mixed result types.
    """
    from matplotlib import pyplot as plt
    from matplotlib import rc_context

    if not metric_results:
        raise ValueError("metric_results must not be empty.")

    result_type = type(metric_results[0])
    for result in metric_results[1:]:
        if type(result) is not result_type:
            raise TypeError(
                f"All metric results must be the same type. "
                f"Expected {result_type.__name__}, "
                f"got {type(result).__name__}."
            )

    if model_names is not None and len(model_names) != len(metric_results):
        raise ValueError(
            f"model_names length ({len(model_names)}) must match "
            f"metric_results length ({len(metric_results)})."
        )

    if model_names is None:
        model_names = [f"Model {i + 1}" for i in range(len(metric_results))]

    all_details = [
        result._get_plot_details(include_object_sizes=include_object_sizes)
        for result in metric_results
    ]

    labels = all_details[0].labels
    title = all_details[0].title
    for i, details in enumerate(all_details[1:], 1):
        if details.labels != labels:
            raise ValueError(
                f"Label mismatch: result 0 has {labels}, "
                f"result {i} has {details.labels}."
            )
        if details.title != title:
            raise ValueError(
                f"Plot configuration mismatch: result 0 has title {title!r}, "
                f"result {i} has title {details.title!r}."
            )
    num_models = len(metric_results)
    num_labels = len(labels)

    x = np.arange(num_labels)
    bar_width = 0.8 / num_models

    with rc_context({"font.family": "monospace"}):
        _, ax = plt.subplots(figsize=(max(10, num_labels * 1.5), 6))
        ax.set_ylim(0, 1)
        ax.set_ylabel("Value", fontweight="bold")
        ax.set_title(title, fontweight="bold")

        for model_idx, (name, details) in enumerate(zip(model_names, all_details)):
            offset = (model_idx - num_models / 2 + 0.5) * bar_width
            color = LEGACY_COLOR_PALETTE[model_idx % len(LEGACY_COLOR_PALETTE)]
            bars = ax.bar(
                x + offset,
                details.values,
                bar_width,
                label=name,
                color=color,
            )
            has_sentinel = isinstance(metric_results[model_idx], _SENTINEL_RESULT_TYPES)
            for bar in bars:
                label, label_y = _score_bar_label(
                    bar.get_height(), has_sentinel=has_sentinel
                )
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    label_y,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=max(6, 8 - num_models),
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.legend()

    plt.tight_layout()
    if show:
        plt.show()
