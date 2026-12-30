"""Shared implementation behind the confusion-matrix detection metrics.

:class:`~supervision.metrics.precision.Precision`,
:class:`~supervision.metrics.recall.Recall` and
:class:`~supervision.metrics.f1_score.F1Score` reduce detections to the very same per-
class, per- IoU-threshold `(TP, FP, FN)` matrix. They differ only in the formula applied
to that matrix, in the result dataclass they fill, and in the labels used when a result
is rendered. This module owns everything they share.

The public classes stay in their own modules on purpose: the API reference does not
enable `inherited_members`, so a public method moved onto a shared base would silently
disappear from the rendered documentation.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar, cast

import numpy as np
import numpy.typing as npt

from supervision.config import ISCROWD_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import (
    _count_dtype,
    _has_coordinates_beyond_float64_exact_int,
    _large_integer_box_areas,
    box_iou_batch,
    mask_iou_batch,
    oriented_box_iou_batch,
)
from supervision.detection.overlap.matching import (
    _match_detection_batch_with_target_indices,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.draw.color import LEGACY_COLOR_PALETTE
from supervision.metrics.core import AveragingMethod, Metric, MetricTarget
from supervision.metrics.mean_average_precision import (
    _mask_iou_with_jaccard,
    _MaskRow,
    _oriented_box_iou_with_jaccard,
)
from supervision.metrics.utils.object_size import (
    ObjectSizeCategory,
    get_detection_size_category,
)
from supervision.metrics.utils.utils import ensure_pandas_installed

if TYPE_CHECKING:
    import pandas as pd

_ResultT = TypeVar("_ResultT")


def _split_confusion_matrix(
    confusion_matrix: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return true-positive, false-positive, and false-negative views.

    Args:
        confusion_matrix: Counts with shape `(..., 3)` in TP, FP, FN order.

    Returns:
        Three views, each with the last axis removed.

    Raises:
        ValueError:
            - The last axis does not have length three.
        IndexError:
            - The input is zero-dimensional.

    Example:
        ```pycon
        >>> tp, fp, fn = _split_confusion_matrix(np.array([2.0, 1.0, 3.0]))
        >>> tp.item(), fp.item(), fn.item()
        (2.0, 1.0, 3.0)

        ```
    """
    if not confusion_matrix.shape[-1] == 3:
        raise ValueError(
            f"Confusion matrix must have shape (..., 3), got {confusion_matrix.shape}"
        )
    return (
        confusion_matrix[..., 0],
        confusion_matrix[..., 1],
        confusion_matrix[..., 2],
    )


def _ignore_region_masks(
    targets: Detections,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Return which targets are COCO crowd regions and which are ignore regions.

    A target is an ignore region when ``data["iscrowd"]`` or ``data["ignore"]`` is
    set for it, the rule
    :class:`~supervision.metrics.mean_average_precision.MeanAveragePrecision` and
    :class:`~supervision.metrics.mean_average_recall.MeanAverageRecall` apply.
    Crowd regions are the subset that any number of predictions may match.

    Args:
        targets: The target detections of one image.

    Returns:
        Two boolean arrays of shape ``(N,)``: crowd regions and ignore regions.
    """
    crowd = np.zeros(len(targets), dtype=bool)
    if ISCROWD_DATA_FIELD in targets.data:
        flags = np.asarray(targets.data[ISCROWD_DATA_FIELD]).astype(bool)
        crowd |= flags.reshape(-1)
    ignored = crowd.copy()
    if "ignore" in targets.data:
        flags = np.asarray(targets.data["ignore"]).astype(bool)
        ignored |= flags.reshape(-1)
    return crowd, ignored


def _mask_rows(
    masks: npt.NDArray[Any] | CompactMask, indices: npt.NDArray[np.intp]
) -> list[_MaskRow]:
    """Return the selected masks as rows the COCO mask overlap helper accepts.

    Compact masks stay compact as ``(CompactMask, index)`` references, so no full-image
    array is decoded.
    """
    if isinstance(masks, CompactMask):
        return [(masks, int(index)) for index in indices]
    return [
        np.asarray(np.ma.filled(masks[index], False), dtype=bool) for index in indices
    ]


def _crowd_box_overlaps(
    crowd_boxes: npt.NDArray[np.number],
    prediction_boxes: npt.NDArray[np.number],
) -> npt.NDArray[np.float64]:
    """Divide each crowd intersection by the prediction's area.

    Compare the original corners so subtracting and reconstructing a side
    cannot accidentally turn touching boxes into an intersection.

    Examples:
        ```pycon
        >>> region = np.array([[0, 0, 4, 4]])
        >>> prediction = np.array([[2, 2, 3, 3]])
        >>> _crowd_box_overlaps(region, prediction).tolist()
        [[1.0]]

        ```
    """
    dtype = np.result_type(crowd_boxes.dtype, prediction_boxes.dtype, np.float64)
    # Exact comparisons preserve integer/float corners that a common float64
    # representation cannot distinguish.
    wide_integer = _has_coordinates_beyond_float64_exact_int(
        crowd_boxes
    ) or _has_coordinates_beyond_float64_exact_int(prediction_boxes)
    all_finite = np.isfinite(crowd_boxes).all() and np.isfinite(prediction_boxes).all()
    if wide_integer and all_finite:
        # as_integer_ratio also handles wider NumPy floats that Fraction cannot
        # construct directly on all supported Python versions.
        exact_float = np.vectorize(
            lambda value: Fraction(*value.as_integer_ratio()), otypes=[object]
        )
        if np.issubdtype(crowd_boxes.dtype, np.floating):
            crowd_boxes = exact_float(crowd_boxes.astype(object))
        if np.issubdtype(prediction_boxes.dtype, np.floating):
            prediction_boxes = exact_float(prediction_boxes.astype(object))
        intersection, _, prediction_area = _large_integer_box_areas(
            crowd_boxes, prediction_boxes
        )
    else:
        crowd = crowd_boxes.astype(dtype, copy=False)
        predictions = prediction_boxes.astype(dtype, copy=False)
        # Work with endpoints in the widest input precision before subtraction.
        lower = np.maximum(crowd[:, None, :2], predictions[None, :, :2])
        upper = np.minimum(crowd[:, None, 2:], predictions[None, :, 2:])
        intersection = np.prod(np.maximum(upper - lower, 0.0), axis=2)
        prediction_area = np.prod(predictions[:, 2:] - predictions[:, :2], axis=1)

    result = np.zeros(intersection.shape, dtype=np.float64)
    np.divide(
        intersection,
        prediction_area[None, :],
        out=result,
        where=prediction_area[None, :] > 0,
    )
    return result


def _match_unscored_targets(
    matched_target_indices: npt.NDArray[np.int32],
    prediction_class_ids: npt.NDArray[np.int32],
    prediction_confidence: npt.NDArray[np.floating],
    target_class_ids: npt.NDArray[np.int32],
    iou: npt.NDArray[np.floating],
    iou_thresholds: npt.NDArray[np.floating[Any]],
    target_scored: npt.NDArray[np.bool_],
    target_crowd: npt.NDArray[np.bool_],
) -> None:
    """Assign remaining predictions to unscored targets in confidence order.

    Non-crowd targets are consumed once per threshold; crowd targets remain available.
    Scored targets have already had priority in the first round.

    Thresholds do not affect each other, so each prediction is matched at all of them
    before the next one. This assumes a prediction can match few unscored targets, or
    none, in which case it is skipped. With many candidates per prediction the work
    grows accordingly. Predictions are taken 64 at a time, which bounds the Python
    objects; extra array memory is about one byte per target and prediction.
    """
    can_match = (
        ~target_scored[:, None]
        & (target_class_ids[:, None] == prediction_class_ids[None, :])
        & (iou >= np.min(iou_thresholds))
    )
    open_thresholds = matched_target_indices < 0
    needs_matching = can_match.any(axis=0) & open_thresholds.any(axis=1)
    prediction_order = np.argsort(-prediction_confidence, kind="stable")
    prediction_order = prediction_order[needs_matching[prediction_order]]
    thresholds = iou_thresholds.tolist()
    is_crowd = target_crowd.tolist()
    used_targets: list[set[int]] = [set() for _ in thresholds]
    # A block at a time keeps the Python lists small when nearly every pair matches.
    for block_start in range(0, len(prediction_order), 64):
        block = prediction_order[block_start : block_start + 64]
        rows, targets = np.nonzero(can_match[:, block].T)
        overlaps = iou[targets, block[rows]]
        # By prediction, then highest overlap first, then target order.
        best_first = np.lexsort((targets, -overlaps, rows))
        ranked = list(zip(targets[best_first].tolist(), overlaps[best_first].tolist()))
        ends = np.cumsum(np.bincount(rows, minlength=len(block))).tolist()
        start = 0
        for prediction_index, end in zip(block.tolist(), ends):
            candidates = ranked[start:end]
            start = end
            is_open = open_thresholds[prediction_index].tolist()
            for threshold_index, threshold in enumerate(thresholds):
                if not is_open[threshold_index]:
                    continue
                used = used_targets[threshold_index]
                for target_index, overlap in candidates:
                    if overlap < threshold:
                        break
                    if target_index in used:
                        continue
                    matched_target_indices[prediction_index, threshold_index] = (
                        target_index
                    )
                    if not is_crowd[target_index]:
                        used.add(target_index)
                    break


def _iou_matrix_for_target(
    metric_target: MetricTarget,
    target_contents: npt.NDArray[Any] | CompactMask,
    prediction_contents: npt.NDArray[Any] | CompactMask,
    *,
    box_iou: Callable[
        [npt.NDArray[np.number], npt.NDArray[np.number]], npt.NDArray[np.float32]
    ] = box_iou_batch,
) -> npt.NDArray[np.floating[Any]]:
    """Compute pairwise IoU for one image using the selected geometry.

    Args:
        metric_target: The geometry to compare.
        target_contents: Geometry of the ground-truth detections.
        prediction_contents: Geometry of the predicted detections.
        box_iou: Box overlap function, passed by each caller so its module-level
            function remains available for tracking invocations.

    Returns:
        A matrix with one row per target and one column per prediction, `float32`
        for boxes and oriented boxes, and the computation precision for masks.

    Raises:
        ValueError:
            - The metric target is unsupported.
            - The selected overlap function rejects the geometry shapes.

    Example:
        ```pycon
        >>> boxes = np.array([[0, 0, 2, 2]])
        >>> _iou_matrix_for_target(MetricTarget.BOXES, boxes, boxes).item()
        1.0

        ```
    """
    if metric_target == MetricTarget.BOXES:
        # BOXES target never yields CompactMask; narrow for mypy.
        return box_iou(
            cast(npt.NDArray[np.number], target_contents),
            cast(npt.NDArray[np.number], prediction_contents),
        )
    if metric_target == MetricTarget.MASKS:
        iou = mask_iou_batch(target_contents, prediction_contents)
        # Mask overlap can store float32 arithmetic in float64 output. Match
        # thresholds to the computation precision rather than the storage dtype.
        height, width = target_contents.shape[1:]
        return iou.astype(_count_dtype(height * width), copy=False)
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        # OBB target never yields CompactMask; narrow for mypy.
        # The float32 cast matches `box_iou_batch`: the thresholds
        # are float32, which rounds 0.55, 0.6, 0.8 and 0.85 up, so
        # a float64 IoU exactly on one of them would fall below it.
        return oriented_box_iou_batch(
            cast(npt.NDArray[np.number], target_contents),
            cast(npt.NDArray[np.number], prediction_contents),
        ).astype(np.float32)
    raise ValueError("Unsupported metric target for IoU calculation")


def _confusion_matrix_by_class(
    sorted_matches: npt.NDArray[np.bool_],
    sorted_ignored_matches: npt.NDArray[np.bool_],
    sorted_prediction_class_ids: npt.NDArray[np.int32],
    unique_classes: npt.NDArray[np.integer],
    class_counts: npt.NDArray[np.integer],
) -> npt.NDArray[np.float64]:
    """Count true positives, false positives, and false negatives by class.

    The match arrays and prediction class IDs are sorted by descending confidence.

    Args:
        sorted_matches: True-positive flags of shape `(predictions, thresholds)`.
        sorted_ignored_matches: Flags of the same shape for ignored predictions.
        sorted_prediction_class_ids: One class ID per prediction.
        unique_classes: Class IDs to include in the output.
        class_counts: Number of ground-truth instances for each included class.

    Returns:
        Counts of shape `(classes, thresholds, 3)` in TP, FP, FN order.

    Example:
        ```pycon
        >>> matches = np.array([[True]])
        >>> ignored = np.array([[False]])
        >>> classes = np.array([0], dtype=np.int32)
        >>> _confusion_matrix_by_class(
        ...     matches, ignored, classes, classes, np.array([2])
        ... ).tolist()
        [[[1.0, 0.0, 1.0]]]

        ```
    """
    num_thresholds = sorted_matches.shape[1]
    num_classes = unique_classes.shape[0]

    confusion_matrix: npt.NDArray[np.float64] = np.zeros(
        (num_classes, num_thresholds, 3), dtype=np.float64
    )
    for class_idx, class_id in enumerate(unique_classes):
        is_class = sorted_prediction_class_ids == class_id
        num_true = class_counts[class_idx]
        num_predictions = is_class.sum()

        if num_predictions == 0:
            true_positives = np.zeros(num_thresholds)
            false_positives = np.zeros(num_thresholds)
            false_negatives = np.full(num_thresholds, num_true)
        elif num_true == 0:
            true_positives = np.zeros(num_thresholds)
            false_positives = (~sorted_ignored_matches[is_class]).sum(0)
            false_negatives = np.zeros(num_thresholds)
        else:
            true_positives = sorted_matches[is_class].sum(0)
            false_positives = (
                ~sorted_matches[is_class] & ~sorted_ignored_matches[is_class]
            ).sum(0)
            false_negatives = num_true - true_positives
        confusion_matrix[class_idx] = np.stack(
            [true_positives, false_positives, false_negatives], axis=1
        )
    return confusion_matrix


def _detections_content_for_target(
    detections: Detections, metric_target: MetricTarget, metric_name: str
) -> npt.NDArray[Any] | CompactMask:
    """Select the detection geometry used by the metric.

    Masks retain their original representation. Oriented corners retain their
    precision until IoU translates them into a local frame. Float16 corners are
    promoted before subtracting potentially large extents.

    Args:
        detections: Detections supplying the geometry.
        metric_target: The geometry to select.
        metric_name: Display name of the metric in the missing-mask error.

    Returns:
        Boxes, masks, or oriented corners as an array or
        :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Raises:
        ValueError:
            - The mask target receives nonempty detections without masks.
            - The metric target is invalid.

    Example:
        ```pycon
        >>> detections = Detections(xyxy=np.array([[0, 0, 2, 2]]))
        >>> _detections_content_for_target(
        ...     detections, MetricTarget.BOXES, "Recall"
        ... ).tolist()
        [[0, 0, 2, 2]]

        ```
    """
    if metric_target == MetricTarget.BOXES:
        return cast(npt.NDArray[Any], detections.xyxy)
    if metric_target == MetricTarget.MASKS:
        if detections.mask is not None:
            return detections.mask
        if len(detections) > 0:
            raise ValueError(
                f"{metric_name} with `MetricTarget.MASKS` requires "
                "detections to include masks."
            )
        return _empty_content_for_target(metric_target)
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        obb = detections.data.get(ORIENTED_BOX_COORDINATES)
        if obb is not None and len(obb) > 0:
            result_obb: npt.NDArray[Any] = np.array(obb)
            # Widen half-precision corners to float32; float16 overflows above 65504.
            if np.issubdtype(result_obb.dtype, np.float16):
                result_obb = result_obb.astype(np.float32)
            return result_obb
        return _empty_content_for_target(metric_target)
    raise ValueError(f"Invalid metric target: {metric_target}")


def _empty_content_for_target(metric_target: MetricTarget) -> npt.NDArray[Any]:
    """Return an empty array with the selected geometry's shape and dtype.

    Args:
        metric_target: The geometry whose empty array to create.

    Returns:
        Float32 boxes or oriented corners, or boolean masks.

    Raises:
        ValueError:
            - The metric target is invalid.

    Example:
        ```pycon
        >>> _empty_content_for_target(MetricTarget.MASKS).shape
        (0, 0, 0)

        ```
    """
    if metric_target == MetricTarget.BOXES:
        empty_boxes: npt.NDArray[np.float32] = np.empty((0, 4), dtype=np.float32)
        return empty_boxes
    if metric_target == MetricTarget.MASKS:
        empty_masks: npt.NDArray[np.bool_] = np.empty((0, 0, 0), dtype=bool)
        return empty_masks
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        empty_obb: npt.NDArray[np.float32] = np.empty((0, 4, 2), dtype=np.float32)
        return empty_obb
    raise ValueError(f"Invalid metric target: {metric_target}")


class _ConfusionMatrixMetric(Metric[_ResultT]):
    """Shared machinery for metrics derived from a `(TP, FP, FN)` confusion matrix.

    Subclasses keep their own public constructors and implementations of
    :meth:`~supervision.metrics.core.Metric.reset`,
    :meth:`~supervision.metrics.core.Metric.update`, and
    :meth:`~supervision.metrics.core.Metric.compute` so the API reference keeps
    rendering them. They supply metric-specific parts through three hooks: the
    metric name used in error messages, a score formula, and a result factory.
    """

    #: Name of the metric as it appears in error messages, e.g. `"Precision"`.
    _metric_name: ClassVar[str]

    _metric_target: MetricTarget
    averaging_method: AveragingMethod
    _predictions_list: list[Detections]
    _targets_list: list[Detections]

    @abstractmethod
    def _score_from_confusion_matrix(
        self, confusion_matrix: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Return the metric value implied by each entry of the confusion matrix."""
        raise NotImplementedError

    @abstractmethod
    def _build_result(
        self,
        scores: npt.NDArray[np.float64],
        per_class_scores: npt.NDArray[np.float64],
        iou_thresholds: npt.NDArray[np.float32],
        matched_classes: npt.NDArray[np.int32],
    ) -> _ResultT:
        """Wrap computed scores in the metric-specific result dataclass."""
        raise NotImplementedError

    def _compute_iou_matrix(
        self,
        target_contents: npt.NDArray[Any] | CompactMask,
        prediction_contents: npt.NDArray[Any] | CompactMask,
    ) -> npt.NDArray[np.floating[Any]]:
        """Compute the pairwise target-by-prediction IoU matrix for one image."""
        return _iou_matrix_for_target(
            self._metric_target,
            target_contents,
            prediction_contents,
            box_iou=box_iou_batch,
        )

    def _collect_image_stats(
        self,
        predictions: Detections,
        targets: Detections,
        size_categories: tuple[ObjectSizeCategory, ...],
        iou_thresholds: npt.NDArray[np.floating[Any]],
        stats_by_size: dict[ObjectSizeCategory, list[Any]],
    ) -> None:
        """Validate one image, compute its IoU at most once, and append per-size stats.

        Computing all requested size buckets per image lets the IoU matrix be released
        immediately before advancing, keeping IoU scratch memory O(1 image) rather than
        O(dataset). The per-size match statistics appended here still grow with the
        dataset until the final accumulation.
        """
        # Always validate target/prediction contents before empty-side branches so
        # maskless detections under `MetricTarget.MASKS` still raise on background
        # or prediction-free images.
        prediction_contents = self._detections_content(predictions)
        target_contents = self._detections_content(targets)

        needs_size = any(cat != ObjectSizeCategory.ANY for cat in size_categories)
        pred_categories = (
            get_detection_size_category(predictions, self._metric_target)
            if needs_size and len(predictions) > 0
            else None
        )
        target_categories = (
            get_detection_size_category(targets, self._metric_target)
            if needs_size and len(targets) > 0
            else None
        )

        if len(targets) == 0 and len(predictions) > 0:
            # Only predictions are present (e.g. a background image); every
            # prediction is a false positive. Their classes are still tracked so
            # that `matched_classes` agrees across the three metrics.
            if predictions.class_id is None or predictions.confidence is None:
                raise ValueError(
                    f"{self._metric_name} metric requires `class_id` and "
                    "`confidence` on predictions."
                )
            base_pred_classes = np.asarray(predictions.class_id, dtype=np.int32)
            base_pred_conf = np.asarray(predictions.confidence, dtype=np.float32)
            for size_category in size_categories:
                if size_category == ObjectSizeCategory.ANY:
                    pred_classes = base_pred_classes
                    pred_conf = base_pred_conf
                else:
                    assert pred_categories is not None
                    mask = pred_categories == size_category.value
                    pred_classes = base_pred_classes[mask]
                    pred_conf = base_pred_conf[mask]
                if len(pred_classes) == 0:
                    continue
                stats_by_size[size_category].append(
                    (
                        np.zeros(
                            (len(pred_classes), iou_thresholds.size), dtype=np.bool_
                        ),
                        np.zeros(
                            (len(pred_classes), iou_thresholds.size), dtype=np.bool_
                        ),
                        pred_conf,
                        pred_classes,
                        np.zeros((0,), dtype=np.int32),
                    )
                )
            return

        if len(targets) == 0:
            return

        # An empty prediction, such as `Detections(xyxy=np.empty((0, 4)))`, misses
        # every target without needing class IDs of its own.
        # Reject missing class IDs the matching reads; non-empty targets need them.
        if targets.class_id is None or (
            # Predictions need them only when there are some.
            len(predictions) > 0 and predictions.class_id is None
        ):
            raise ValueError(
                f"{self._metric_name} metric requires `class_id` on both "
                "predictions and targets."
            )
        base_target_classes = np.asarray(targets.class_id, dtype=np.int32)
        target_crowd, target_ignored = _ignore_region_masks(targets)
        scored_targets = ~target_ignored
        has_ignored_targets = bool(target_ignored.any())
        if len(predictions) == 0:
            for size_category in size_categories:
                target_scored = scored_targets
                if size_category != ObjectSizeCategory.ANY:
                    assert target_categories is not None
                    target_scored = scored_targets & (
                        target_categories == size_category.value
                    )
                target_classes = base_target_classes[target_scored]
                if len(target_classes) == 0:
                    continue
                stats_by_size[size_category].append(
                    (
                        np.zeros((0, iou_thresholds.size), dtype=bool),
                        np.zeros((0, iou_thresholds.size), dtype=bool),
                        np.zeros((0,), dtype=np.float32),
                        np.zeros((0,), dtype=int),
                        target_classes,
                    )
                )
            return

        if predictions.confidence is None:
            raise ValueError(
                f"{self._metric_name} metric requires `confidence` on predictions."
            )
        base_pred_classes = np.asarray(predictions.class_id, dtype=np.int32)
        base_pred_conf = np.asarray(predictions.confidence, dtype=np.float32)
        iou = self._compute_iou_matrix(target_contents, prediction_contents)
        # Match threshold precision to the IoU matrix so float64 large-canvas
        # masks compare at full float64 precision while float32 boxes/OBBs/small
        # masks preserve exact float32 boundary matches without truncating
        # custom multi-decimal thresholds.
        match_thresholds = iou_thresholds.astype(iou.dtype, copy=False)
        if target_crowd.any():
            # Crowd overlap uses prediction area as the denominator. Cast it to
            # match the IoU matrix precision so exact boundary matches survive.
            iou[target_crowd] = self._crowd_overlaps(
                self._metric_target,
                target_contents,
                prediction_contents,
                target_crowd,
            ).astype(iou.dtype, copy=False)

        for size_category in size_categories:
            all_sizes = size_category == ObjectSizeCategory.ANY
            target_scored = scored_targets
            if not all_sizes:
                assert target_categories is not None
                target_scored = scored_targets & (
                    target_categories == size_category.value
                )

            has_unscored_targets = not all_sizes or has_ignored_targets
            scored_iou = (
                np.where(target_scored[:, None], iou, -1.0)
                if has_unscored_targets
                else iou
            )
            matches, matched_target_indices = (
                _match_detection_batch_with_target_indices(
                    base_pred_classes,
                    base_target_classes,
                    scored_iou,
                    match_thresholds,
                )
            )
            if not has_unscored_targets:
                stats_by_size[size_category].append(
                    (
                        matches,
                        np.zeros_like(matches, dtype=bool),
                        base_pred_conf,
                        base_pred_classes,
                        base_target_classes,
                    )
                )
                continue

            # Scored matches are true positives. Unscored matches absorb predictions
            # in stable confidence order without consuming reusable crowd regions.
            _match_unscored_targets(
                matched_target_indices,
                base_pred_classes,
                base_pred_conf,
                base_target_classes,
                iou,
                match_thresholds,
                target_scored,
                target_crowd,
            )
            prediction_size_mask = np.ones(len(predictions), dtype=bool)
            if not all_sizes:
                assert pred_categories is not None
                prediction_size_mask = pred_categories == size_category.value
            valid_target_match = matched_target_indices >= 0
            matched_scored_target = np.zeros_like(matches, dtype=bool)
            if np.any(valid_target_match):
                matched_scored_target[valid_target_match] = target_scored[
                    matched_target_indices[valid_target_match]
                ]
            prediction_scored = prediction_size_mask[:, None] | matched_scored_target
            ignored_matches = ~prediction_scored | (
                valid_target_match & ~matched_scored_target
            )
            prediction_keep = np.any(~ignored_matches, axis=1)
            filtered_matches = (
                matches[prediction_keep] & matched_scored_target[prediction_keep]
            )
            filtered_ignored = ignored_matches[prediction_keep]
            filtered_conf = base_pred_conf[prediction_keep]
            filtered_pred_classes = base_pred_classes[prediction_keep]
            filtered_target_classes = base_target_classes[target_scored]
            if len(filtered_pred_classes) == 0 and len(filtered_target_classes) == 0:
                continue
            stats_by_size[size_category].append(
                (
                    filtered_matches,
                    filtered_ignored,
                    filtered_conf,
                    filtered_pred_classes,
                    filtered_target_classes,
                )
            )

    def _finalize_result(
        self,
        stats: list[Any],
        iou_thresholds: npt.NDArray[np.float64],
    ) -> _ResultT:
        """Aggregate collected per-image stats into a final metric result."""
        # Publish the legacy grid dtype after matching at overlap precision.
        result_thresholds = iou_thresholds.astype(np.float32)
        if not stats:
            return self._build_result(
                scores=np.zeros(iou_thresholds.shape[0]),
                per_class_scores=np.zeros((0, iou_thresholds.shape[0])),
                iou_thresholds=result_thresholds,
                matched_classes=np.array([], dtype=int),
            )
        concatenated_stats = [np.concatenate(items, 0) for items in zip(*stats)]
        scores, per_class_scores, unique_classes = self._compute_scores_for_classes(
            *concatenated_stats
        )
        return self._build_result(
            scores=scores,
            per_class_scores=per_class_scores,
            iou_thresholds=result_thresholds,
            matched_classes=unique_classes,
        )

    def _compute_all_sizes(self) -> tuple[_ResultT, _ResultT, _ResultT, _ResultT]:
        """Compute ANY/SMALL/MEDIUM/LARGE in one pass, releasing each IoU per image."""
        categories = (
            ObjectSizeCategory.ANY,
            ObjectSizeCategory.SMALL,
            ObjectSizeCategory.MEDIUM,
            ObjectSizeCategory.LARGE,
        )
        iou_thresholds = np.linspace(0.5, 0.95, 10, dtype=np.float64)
        stats_by_size: dict[ObjectSizeCategory, list[Any]] = {
            cat: [] for cat in categories
        }
        for predictions, targets in zip(self._predictions_list, self._targets_list):
            self._collect_image_stats(
                predictions, targets, categories, iou_thresholds, stats_by_size
            )
        return (
            self._finalize_result(
                stats_by_size[ObjectSizeCategory.ANY], iou_thresholds
            ),
            self._finalize_result(
                stats_by_size[ObjectSizeCategory.SMALL], iou_thresholds
            ),
            self._finalize_result(
                stats_by_size[ObjectSizeCategory.MEDIUM], iou_thresholds
            ),
            self._finalize_result(
                stats_by_size[ObjectSizeCategory.LARGE], iou_thresholds
            ),
        )

    def _compute(
        self,
        predictions_list: list[Detections],
        targets_list: list[Detections],
        size_category: ObjectSizeCategory = ObjectSizeCategory.ANY,
    ) -> _ResultT:
        """Build per-image stats tuples and delegate to class-level computation."""
        iou_thresholds = np.linspace(0.5, 0.95, 10, dtype=np.float64)
        stats_by_size: dict[ObjectSizeCategory, list[Any]] = {size_category: []}
        for predictions, targets in zip(predictions_list, targets_list):
            self._collect_image_stats(
                predictions,
                targets,
                (size_category,),
                iou_thresholds,
                stats_by_size,
            )
        return self._finalize_result(stats_by_size[size_category], iou_thresholds)

    def _compute_scores_for_classes(
        self,
        matches: npt.NDArray[np.bool_],
        ignored_matches: npt.NDArray[np.bool_],
        prediction_confidence: npt.NDArray[np.float32],
        prediction_class_ids: npt.NDArray[np.int32],
        true_class_ids: npt.NDArray[np.int32],
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int32],
    ]:
        """Compute per-class and aggregated scores from stats of all images.

        ``unique_classes`` is the union of ground-truth and predicted classes, so a
        class that only ever appears in the predictions is tracked with a score of
        `0.0` rather than dropped. This keeps the tracked class set identical across
        the three metrics and matches sklearn, which infers labels from the union of
        ``y_true`` and ``y_pred``.
        """
        sorted_indices = np.argsort(-prediction_confidence)
        matches = matches[sorted_indices]
        ignored_matches = ignored_matches[sorted_indices]
        prediction_class_ids = prediction_class_ids[sorted_indices]
        true_classes, true_counts = np.unique(true_class_ids, return_counts=True)
        pred_classes = np.unique(prediction_class_ids)
        # Dedupe each side first, then union1d the already-unique arrays: this skips
        # union1d's internal re-sort/re-unique of the full concatenation and measured
        # ~1.4x faster than np.unique(np.concatenate(...)). Deduping after the union
        # (or union1d on the raw arrays) yields no speedup.
        unique_classes = np.union1d(true_classes, pred_classes)
        class_counts = np.zeros(unique_classes.shape[0], dtype=int)
        class_counts[np.searchsorted(unique_classes, true_classes)] = true_counts

        # Shape: PxTh,P,C,C -> CxThx3
        confusion_matrix = self._compute_confusion_matrix(
            matches, ignored_matches, prediction_class_ids, unique_classes, class_counts
        )

        # Shape: CxThx3 -> CxTh
        per_class_scores = self._score_from_confusion_matrix(confusion_matrix)

        # Shape: CxTh -> Th
        if self.averaging_method == AveragingMethod.MACRO:
            scores = np.mean(per_class_scores, axis=0)
        elif self.averaging_method == AveragingMethod.MICRO:
            confusion_matrix_merged = confusion_matrix.sum(0)
            scores = self._score_from_confusion_matrix(confusion_matrix_merged)
        elif self.averaging_method == AveragingMethod.WEIGHTED:
            class_counts = class_counts.astype(np.float32)
            if class_counts.sum() == 0:
                # No ground-truth support (e.g. only false-positive classes, or a
                # size bucket with predictions but no targets): weighting is
                # undefined, so report 0 as the empty case did before.
                scores = np.zeros(per_class_scores.shape[1])
            else:
                scores = np.average(per_class_scores, axis=0, weights=class_counts)

        return scores, per_class_scores, unique_classes

    @staticmethod
    def _compute_confusion_matrix(
        sorted_matches: npt.NDArray[np.bool_],
        sorted_ignored_matches: npt.NDArray[np.bool_],
        sorted_prediction_class_ids: npt.NDArray[np.int32],
        unique_classes: npt.NDArray[np.integer],
        class_counts: npt.NDArray[np.integer],
    ) -> npt.NDArray[np.float64]:
        """Compute the confusion matrix for each class and IoU threshold."""
        return _confusion_matrix_by_class(
            sorted_matches,
            sorted_ignored_matches,
            sorted_prediction_class_ids,
            unique_classes,
            class_counts,
        )

    def _detections_content(
        self, detections: Detections
    ) -> npt.NDArray[Any] | CompactMask:
        """Return the geometry selected by the configured metric target."""
        return _detections_content_for_target(
            detections, self._metric_target, self._metric_name
        )

    @staticmethod
    def _crowd_overlaps(
        metric_target: MetricTarget,
        target_contents: npt.NDArray[Any] | CompactMask,
        prediction_contents: npt.NDArray[Any] | CompactMask,
        target_crowd: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        """Return the COCO overlap of each crowd target with each prediction.

        For a crowd region COCO divides the intersection by the prediction's own
        area instead of the union. A contained prediction overlaps fully when the
        calculation preserves its corners and extents and its computed area is
        positive and finite.
        Masks and oriented boxes use the same helpers as
        :class:`~supervision.metrics.mean_average_precision.MeanAveragePrecision`.
        The oriented helper rounds corners to `float32`, so a contained box can
        score below `1.0`, and one far smaller than its region down to `0.0`.
        Axis-aligned boxes use
        :func:`~supervision.metrics._confusion_matrix._crowd_box_overlaps`,
        which compares their corners directly.

        Args:
            metric_target: The geometry to compare.
            target_contents: Boxes, masks or oriented boxes of all targets.
            prediction_contents: Boxes, masks or oriented boxes of all predictions.
            target_crowd: Which targets are crowd regions, shape ``(N,)``.

        Returns:
            Overlaps of shape ``(number of crowd targets, P)``.
        """
        crowd_count = int(np.count_nonzero(target_crowd))
        always_crowd = [True] * crowd_count
        if metric_target == MetricTarget.MASKS:
            crowd_indices = np.flatnonzero(target_crowd)
            target_rows = _mask_rows(target_contents, crowd_indices)
            prediction_rows = _mask_rows(
                prediction_contents, np.arange(len(prediction_contents))
            )
            overlaps = _mask_iou_with_jaccard(
                target_rows, prediction_rows, always_crowd
            )
        elif metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
            overlaps = _oriented_box_iou_with_jaccard(
                np.asarray(target_contents)[target_crowd],
                np.asarray(prediction_contents),
                always_crowd,
            )
        else:
            return _crowd_box_overlaps(
                np.asarray(target_contents)[target_crowd],
                np.asarray(prediction_contents),
            )
        # The helpers return `(predictions, targets)`.
        crowd_overlaps: npt.NDArray[np.float64] = np.asarray(
            overlaps, dtype=np.float64
        ).T
        return crowd_overlaps

    def _make_empty_content(self) -> npt.NDArray[Any]:
        """Return the empty content array matching the configured metric target."""
        return _empty_content_for_target(self._metric_target)


@dataclass(frozen=True)
class _ResultLabels:
    """Metric-specific wording used when a result is printed, tabulated or plotted.

    Attributes:
        short: compact label, e.g. `"P"`; used in score lines, DataFrame columns
            and object-size plot labels.
        long: full metric name, e.g. `"Precision"`; heads the per-class listing and
            the two headline plot labels.
        plot_title: metric name as it opens the plot title, e.g. `"F1 Score"`.
        metric_target_padding: spacing between `"Metric target:"` and its value.
    """

    short: str
    long: str
    plot_title: str
    metric_target_padding: str


@dataclass(frozen=True)
class _ResultView:
    """Field-name-agnostic snapshot of one metric result.

    The three result dataclasses expose the same values under different public field
    names (`precision_scores`, `recall_scores`, `f1_scores`, ...), so the shared
    renderers work on this view instead of on the results themselves.
    """

    class_name: str
    labels: _ResultLabels
    metric_target: MetricTarget
    averaging_method: AveragingMethod
    score_at_50: float
    score_at_75: float
    scores: npt.NDArray[np.float64]
    per_class_scores: npt.NDArray[np.float64]
    iou_thresholds: npt.NDArray[np.float32]
    matched_classes: npt.NDArray[np.int32]
    small_objects: _ResultView | None
    medium_objects: _ResultView | None
    large_objects: _ResultView | None


class _SupportsResultView(Protocol):
    """A metric result able to describe itself as a
    :class:`~supervision.metrics._confusion_matrix._ResultView`."""

    def _result_view(self) -> _ResultView:
        """Return the field-name-agnostic view of this result."""
        ...


def _optional_result_view(result: _SupportsResultView | None) -> _ResultView | None:
    """Return the view of an optional nested object-size result."""
    if result is None:
        return None
    return result._result_view()


def _format_result(view: _ResultView) -> str:
    """Render a metric result and its object-size breakdown as a pretty string.

    Every score line is padded to a column derived from the longest of them, so metric
    labels of differing width still line up under each other.
    """
    labels = view.labels
    value_column = len(f"{labels.short} @ thresh:") + 1
    score_at_50_label = f"{labels.short} @ 50:".ljust(value_column)
    score_at_75_label = f"{labels.short} @ 75:".ljust(value_column)
    scores_label = f"{labels.short} @ thresh:".ljust(value_column)
    iou_thresholds_label = "IoU thresh:".ljust(value_column)

    out_str = (
        f"{view.class_name}:\n"
        f"Metric target:{labels.metric_target_padding}{view.metric_target}\n"
        f"Averaging method: {view.averaging_method}\n"
        f"{score_at_50_label}{view.score_at_50:.4f}\n"
        f"{score_at_75_label}{view.score_at_75:.4f}\n"
        f"{scores_label}{view.scores}\n"
        f"{iou_thresholds_label}{view.iou_thresholds}\n"
        f"{labels.long} per class:\n"
    )
    if view.per_class_scores.size == 0:
        out_str += "  No results\n"
    for class_id, score_of_class in zip(view.matched_classes, view.per_class_scores):
        out_str += f"  {class_id}: {score_of_class}\n"

    indent = "  "
    for name, bucket in (
        ("Small", view.small_objects),
        ("Medium", view.medium_objects),
        ("Large", view.large_objects),
    ):
        if bucket is None:
            continue
        indented = indent + _format_result(bucket).replace("\n", f"\n{indent}")
        out_str += f"\n{name} objects:\n{indented}"

    return out_str


def _result_to_pandas(view: _ResultView) -> pd.DataFrame:
    """Convert a metric result and its object-size breakdown to a one-row DataFrame."""
    ensure_pandas_installed()
    import pandas as pd

    short = view.labels.short
    pandas_data: dict[str, Any] = {
        f"{short}@50": view.score_at_50,
        f"{short}@75": view.score_at_75,
    }

    for prefix, bucket in (
        ("small_objects", view.small_objects),
        ("medium_objects", view.medium_objects),
        ("large_objects", view.large_objects),
    ):
        if bucket is None:
            continue
        bucket_frame = _result_to_pandas(bucket)
        for key, value in bucket_frame.items():
            pandas_data[f"{prefix}_{key}"] = value

    return pd.DataFrame(pandas_data, index=[0])


def _plot_result(view: _ResultView) -> None:
    """Plot the metric value at IoU 0.5 and 0.75, split by object size."""
    from matplotlib import pyplot as plt
    from matplotlib import rc_context

    result_labels = view.labels
    labels = [f"{result_labels.long}@50", f"{result_labels.long}@75"]
    values = [view.score_at_50, view.score_at_75]
    colors = [LEGACY_COLOR_PALETTE[0]] * 2

    for name, palette_index, bucket in (
        ("Small", 3, view.small_objects),
        ("Medium", 2, view.medium_objects),
        ("Large", 4, view.large_objects),
    ):
        if bucket is None:
            continue
        labels += [
            f"{name}: {result_labels.short}@50",
            f"{name}: {result_labels.short}@75",
        ]
        values += [bucket.score_at_50, bucket.score_at_75]
        colors += [LEGACY_COLOR_PALETTE[palette_index]] * 2

    with rc_context({"font.family": "monospace"}):
        _, ax = plt.subplots(figsize=(10, 6))
        ax.set_ylim(0, 1)
        ax.set_ylabel("Value", fontweight="bold")
        title = (
            f"{result_labels.plot_title}, by Object Size"
            f"\n(target: {view.metric_target.value},"
            f" averaging: {view.averaging_method.value})"
        )
        ax.set_title(title, fontweight="bold")

        x_positions = range(len(labels))
        bars = ax.bar(x_positions, values, color=colors, align="center")

        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=45, ha="right")

        for bar in bars:
            y_value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_value + 0.02,
                f"{y_value:.2f}",
                ha="center",
                va="bottom",
            )

    plt.tight_layout()
    plt.show()
