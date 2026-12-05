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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar, cast

import numpy as np
import numpy.typing as npt

from supervision.config import ISCROWD_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import (
    _has_coordinates_beyond_float64_exact_int,
    _large_integer_box_areas,
    box_iou_batch,
    box_iou_batch_with_jaccard,
    mask_iou_batch,
    oriented_box_iou_batch,
)
from supervision.detection.overlap.matching import (
    _match_detection_batch_with_target_indices,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import xyxy_to_xywh
from supervision.draw.color import LEGACY_COLOR_PALETTE
from supervision.metrics.core import (
    AveragingMethod,
    ConfidenceThresholdResult,
    Metric,
    MetricTarget,
)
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

#: Largest gap below the best sweep score that still counts as a tie. Averaged
#: scores that are equal in exact arithmetic differ by floating-point rounding.
_SCORE_TIE_TOLERANCE = 1e-12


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
        crowd |= np.asarray(targets.data[ISCROWD_DATA_FIELD]).astype(bool)
    ignored = crowd.copy()
    if "ignore" in targets.data:
        ignored |= np.asarray(targets.data["ignore"]).astype(bool)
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
    return [np.asarray(masks[index], dtype=bool) for index in indices]


def _match_unscored_targets(
    matched_target_indices: npt.NDArray[np.int32],
    prediction_class_ids: npt.NDArray[np.int32],
    prediction_confidence: npt.NDArray[np.float32],
    target_class_ids: npt.NDArray[np.int32],
    iou: npt.NDArray[np.floating],
    iou_thresholds: npt.NDArray[np.float32],
    target_scored: npt.NDArray[np.bool_],
    target_crowd: npt.NDArray[np.bool_],
) -> None:
    """Assign remaining predictions to unscored targets in confidence order.

    Non-crowd targets are consumed once per threshold; crowd targets remain available.
    Scored targets have already had priority in the first round.
    """
    unscored = np.flatnonzero(~target_scored)
    prediction_order = np.argsort(-prediction_confidence, kind="stable")
    for threshold_index, threshold in enumerate(iou_thresholds):
        available = np.ones(len(unscored), dtype=bool)
        for prediction_index in prediction_order:
            if matched_target_indices[prediction_index, threshold_index] >= 0:
                continue
            overlaps = iou[unscored, prediction_index]
            eligible = (
                available
                & (target_class_ids[unscored] == prediction_class_ids[prediction_index])
                & (overlaps >= threshold)
            )
            if not np.any(eligible):
                continue
            best = int(np.argmax(np.where(eligible, overlaps, -1.0)))
            target_index = unscored[best]
            matched_target_indices[prediction_index, threshold_index] = target_index
            if not target_crowd[target_index]:
                available[best] = False


def _iou_matrix_for_target(
    metric_target: MetricTarget,
    target_contents: npt.NDArray[Any] | CompactMask,
    prediction_contents: npt.NDArray[Any] | CompactMask,
    *,
    box_iou: Callable[
        [npt.NDArray[np.number], npt.NDArray[np.number]], npt.NDArray[np.float32]
    ] = box_iou_batch,
) -> npt.NDArray[np.float32]:
    """Compute pairwise IoU for one image using the selected geometry.

    Args:
        metric_target: The geometry to compare.
        target_contents: Geometry of the ground-truth detections.
        prediction_contents: Geometry of the predicted detections.
        box_iou: Box overlap function, passed by each caller so its module-level
            function remains available for tracking invocations.

    Returns:
        A matrix with one row per target and one column per prediction.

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
        return cast(
            npt.NDArray[np.float32],
            mask_iou_batch(target_contents, prediction_contents),
        )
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
            if np.issubdtype(result_obb.dtype, np.float16):
                result_obb = result_obb.astype(np.float32)
            return result_obb
        return _empty_content_for_target(metric_target)
    raise ValueError(f"Invalid metric target: {metric_target}")


def _require_oriented_corners(
    metric_target: MetricTarget, *batches: Detections
) -> None:
    """Reject non-empty detections without usable corners for an oriented target.

    :meth:`~supervision.metrics.core.Metric.compute` rejects them while sizing the
    boxes. The confidence sweep skips sizing, so without this check missing or
    misshaped corners would reach overlap and matching.

    Args:
        metric_target: The geometry the metric evaluates.
        *batches: Detections that must carry oriented corners.

    Raises:
        ValueError:
            - The metric target is oriented and nonempty detections lack corners.
            - The metric target is oriented and the corners of nonempty
              detections are not shaped ``(N, 4, 2)``.

    Example:
        ```pycon
        >>> _require_oriented_corners(MetricTarget.BOXES, Detections.empty())

        ```
    """
    if metric_target != MetricTarget.ORIENTED_BOUNDING_BOXES:
        return
    for detections in batches:
        if len(detections) == 0:
            continue
        corners = detections.data.get(ORIENTED_BOX_COORDINATES)
        if corners is None:
            raise ValueError("Detections oriented bounding boxes are not available")
        if np.shape(corners)[1:] != (4, 2):
            raise ValueError("Oriented bounding boxes must be shaped (N, 4, 2)")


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


@dataclass
class _CachedImageOverlap:
    """Cached per-image arrays and pairwise IoU matrix for confidence sweeps.

    One instance holds everything matching needs for one image, so
    :meth:`~supervision.metrics.core.Metric.compute` and the confidence sweep
    compute IoU once per image. The predictions a cutoff keeps are selected with
    :meth:`~supervision.metrics._confusion_matrix._CachedImageOverlap.select_predictions`.

    Attributes:
        raw_confidence: Prediction confidences in their original dtype, shape
            ``(P,)``, so cutoffs compare as caller-side filtering does.
        pred_classes: Prediction class IDs, shape ``(P,)``.
        target_classes: Target class IDs, shape ``(T,)``.
        target_crowd: Which targets are COCO crowd regions, shape ``(T,)``.
        target_ignored: Which targets are ignore regions, crowd regions
            included, shape ``(T,)``.
        iou: Float32 overlap of each target with each prediction, shape
            ``(T, P)``; crowd rows hold the COCO crowd overlap. ``None`` when the
            cache was built for an image without targets or without predictions.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.7]),
        ...     pred_classes=np.array([2], dtype=np.int32),
        ...     target_classes=np.array([], dtype=np.int32),
        ...     target_crowd=np.array([], dtype=bool),
        ...     target_ignored=np.array([], dtype=bool),
        ...     iou=None,
        ... )
        >>> cache.select_predictions(np.array([False])).pred_classes.size
        0

        ```
    """

    raw_confidence: npt.NDArray[np.floating]
    pred_classes: npt.NDArray[np.int32]
    target_classes: npt.NDArray[np.int32]
    target_crowd: npt.NDArray[np.bool_]
    target_ignored: npt.NDArray[np.bool_]
    iou: npt.NDArray[np.float32] | None

    def select_predictions(self, keep: npt.NDArray[np.bool_]) -> _CachedImageOverlap:
        """Return the same image restricted to the predictions selected by ``keep``.

        Args:
            keep: Boolean mask over the cached predictions, shape ``(P,)``.

        Returns:
            A new cache sharing the target arrays, with the selected prediction
            confidences, classes and IoU columns.

        Example:
            ```pycon
            >>> cache = _CachedImageOverlap(
            ...     raw_confidence=np.array([0.9, 0.2]),
            ...     pred_classes=np.array([0, 1], dtype=np.int32),
            ...     target_classes=np.array([0], dtype=np.int32),
            ...     target_crowd=np.array([False]),
            ...     target_ignored=np.array([False]),
            ...     iou=np.array([[0.8, 0.1]], dtype=np.float32),
            ... )
            >>> cache.select_predictions(np.array([True, False])).iou.tolist()
            [[0.800000011920929]]

            ```
        """
        kept_iou = None if self.iou is None else self.iou[:, keep]
        return _CachedImageOverlap(
            raw_confidence=self.raw_confidence[keep],
            pred_classes=self.pred_classes[keep],
            target_classes=self.target_classes,
            target_crowd=self.target_crowd,
            target_ignored=self.target_ignored,
            iou=kept_iou,
        )


#: Per-image ``(matches, ignored_matches, confidence, prediction_classes,
#: target_classes)`` arrays; concatenated over images, they feed the per-class
#: confusion matrix.
_ImageMatchStats = tuple[
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
    npt.NDArray[np.float32],
    npt.NDArray[np.integer],
    npt.NDArray[np.int32],
]


def _one_sided_image_stats(
    image: _CachedImageOverlap,
    num_levels: int,
    prediction_size_mask: npt.NDArray[np.bool_] | None,
    target_scored: npt.NDArray[np.bool_],
) -> _ImageMatchStats | None:
    """Return the stats of an image that has no targets or no predictions.

    Args:
        image: Cached arrays of one image whose targets or predictions are empty.
        num_levels: Number of IoU levels, the column count of the match arrays.
        prediction_size_mask: Which predictions fall in the evaluated size bucket,
            shape ``(P,)``; ``None`` evaluates every prediction.
        target_scored: Which targets are scored in the evaluated size bucket,
            shape ``(T,)``.

    Returns:
        Stats in the layout of
        :func:`~supervision.metrics._confusion_matrix._match_image_predictions`,
        or ``None`` when no prediction or scored target remains.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.9]),
        ...     pred_classes=np.array([3], dtype=np.int32),
        ...     target_classes=np.array([], dtype=np.int32),
        ...     target_crowd=np.array([], dtype=bool),
        ...     target_ignored=np.array([], dtype=bool),
        ...     iou=None,
        ... )
        >>> _one_sided_image_stats(cache, 2, None, np.array([], dtype=bool))[0]
        array([[False, False]])

        ```
    """
    if image.target_classes.size == 0:
        # Only predictions are present (e.g. a background image); every
        # prediction is a false positive. Their classes are still tracked so
        # that `matched_classes` agrees across the three metrics.
        pred_classes = image.pred_classes
        pred_confidence = image.raw_confidence.astype(np.float32, copy=False)
        if prediction_size_mask is not None:
            pred_classes = pred_classes[prediction_size_mask]
            pred_confidence = pred_confidence[prediction_size_mask]
        if pred_classes.size == 0:
            return None
        return (
            np.zeros((pred_classes.size, num_levels), dtype=np.bool_),
            np.zeros((pred_classes.size, num_levels), dtype=np.bool_),
            pred_confidence,
            pred_classes,
            np.zeros((0,), dtype=np.int32),
        )
    scored_target_classes = image.target_classes[target_scored]
    if scored_target_classes.size == 0:
        return None
    return (
        np.zeros((0, num_levels), dtype=bool),
        np.zeros((0, num_levels), dtype=bool),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=int),
        scored_target_classes,
    )


def _assign_image_predictions(
    image: _CachedImageOverlap,
    iou_thresholds: npt.NDArray[np.float32],
    target_scored: npt.NDArray[np.bool_],
    *,
    absorb_unscored: bool,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int32]]:
    """Assign one image's predictions to targets at every IoU level.

    Scored targets take predictions first, highest IoU first. With
    ``absorb_unscored``, predictions left unmatched are then absorbed, in stable
    float32 confidence order, by unscored targets of their class; a crowd target
    absorbs any number of them, any other unscored target only one.

    Args:
        image: Cached arrays of one image with predictions, targets and IoU.
        iou_thresholds: IoU levels to match at, shape ``(L,)``.
        target_scored: Which targets are scored, shape ``(T,)``.
        absorb_unscored: Whether unscored targets are held back to absorb the
            leftovers; without it every target is matched as a scored one.

    Returns:
        ``(matches, matched_target_indices)`` of shape ``(P, L)``: whether each
        prediction matched a scored target, and the index of the target it was
        assigned to, or ``-1``.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.9, 0.6]),
        ...     pred_classes=np.array([0, 0], dtype=np.int32),
        ...     target_classes=np.array([0, 0], dtype=np.int32),
        ...     target_crowd=np.array([False, True]),
        ...     target_ignored=np.array([False, True]),
        ...     iou=np.array([[0.8, 0.0], [0.0, 0.9]], dtype=np.float32),
        ... )
        >>> matches, targets = _assign_image_predictions(
        ...     cache,
        ...     np.array([0.5], dtype=np.float32),
        ...     np.array([True, False]),
        ...     absorb_unscored=True,
        ... )
        >>> matches.tolist(), targets.tolist()
        ([[True], [False]], [[0], [1]])

        ```
    """
    assert image.iou is not None
    scored_iou = (
        np.where(target_scored[:, None], image.iou, -1.0)
        if absorb_unscored
        else image.iou
    )
    matches, matched_target_indices = _match_detection_batch_with_target_indices(
        image.pred_classes,
        image.target_classes,
        scored_iou,
        iou_thresholds,
    )
    if absorb_unscored:
        # Scored matches are true positives. Unscored matches absorb predictions
        # in stable confidence order without consuming reusable crowd regions.
        _match_unscored_targets(
            matched_target_indices,
            image.pred_classes,
            image.raw_confidence.astype(np.float32, copy=False),
            image.target_classes,
            image.iou,
            iou_thresholds,
            target_scored,
            image.target_crowd,
        )
    return matches, matched_target_indices


def _match_image_predictions(
    image: _CachedImageOverlap,
    iou_thresholds: npt.NDArray[np.float32],
    *,
    prediction_size_mask: npt.NDArray[np.bool_] | None = None,
    target_size_mask: npt.NDArray[np.bool_] | None = None,
) -> _ImageMatchStats | None:
    """Match one image's predictions to its targets and absorb ignored matches.

    Scored targets, those neither crowd nor ignore regions and inside the size
    bucket, are matched first at every IoU level. Predictions left unmatched are
    then absorbed, in confidence order, by unscored targets of their class; an
    absorbed match is neither a true nor a false positive. A prediction outside the
    size bucket counts only where it matches a scored target. A prediction is
    dropped only when it counts at none of the IoU levels.

    Args:
        image: Cached arrays and IoU matrix of one image.
        iou_thresholds: IoU levels to match at, shape ``(L,)``.
        prediction_size_mask: Which predictions fall in the evaluated size bucket,
            shape ``(P,)``; ``None`` evaluates every prediction.
        target_size_mask: Which targets fall in the evaluated size bucket, shape
            ``(T,)``; ``None`` evaluates every target.

    Returns:
        ``(matches, ignored_matches, confidence, prediction_classes,
        target_classes)``, with one row per kept prediction and one column per
        IoU level, or ``None`` when the image contributes neither a prediction nor
        a scored target.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.9]),
        ...     pred_classes=np.array([0], dtype=np.int32),
        ...     target_classes=np.array([0], dtype=np.int32),
        ...     target_crowd=np.array([False]),
        ...     target_ignored=np.array([False]),
        ...     iou=np.array([[0.6]], dtype=np.float32),
        ... )
        >>> matches = _match_image_predictions(
        ...     cache, np.array([0.5, 0.75], dtype=np.float32)
        ... )[0]
        >>> matches.tolist()
        [[True, False]]

        ```
    """
    target_scored = ~image.target_ignored
    if target_size_mask is not None:
        target_scored = target_scored & target_size_mask
    if image.target_classes.size == 0 or image.pred_classes.size == 0:
        return _one_sided_image_stats(
            image, iou_thresholds.size, prediction_size_mask, target_scored
        )

    pred_classes = image.pred_classes
    pred_confidence = image.raw_confidence.astype(np.float32, copy=False)
    has_unscored_targets = prediction_size_mask is not None or not bool(
        target_scored.all()
    )
    matches, matched_target_indices = _assign_image_predictions(
        image,
        iou_thresholds,
        target_scored,
        absorb_unscored=has_unscored_targets,
    )
    if not has_unscored_targets:
        return (
            matches,
            np.zeros_like(matches, dtype=bool),
            pred_confidence,
            pred_classes,
            image.target_classes,
        )

    valid_target_match = matched_target_indices >= 0
    matched_scored_target = np.zeros_like(matches, dtype=bool)
    if np.any(valid_target_match):
        matched_scored_target[valid_target_match] = target_scored[
            matched_target_indices[valid_target_match]
        ]
    ignored_matches = valid_target_match & ~matched_scored_target
    if prediction_size_mask is not None:
        ignored_matches |= ~(prediction_size_mask[:, None] | matched_scored_target)
    # Keep a prediction while it counts at any level, so every level sees the
    # same prediction set.
    prediction_keep = np.any(~ignored_matches, axis=1)
    kept_pred_classes = pred_classes[prediction_keep]
    scored_target_classes = image.target_classes[target_scored]
    if kept_pred_classes.size == 0 and scored_target_classes.size == 0:
        return None
    return (
        matches[prediction_keep] & matched_scored_target[prediction_keep],
        ignored_matches[prediction_keep],
        pred_confidence[prediction_keep],
        kept_pred_classes,
        scored_target_classes,
    )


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
    ) -> npt.NDArray[np.float32]:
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
        iou_thresholds: npt.NDArray[np.float32],
        stats_by_size: dict[ObjectSizeCategory, list[Any]],
    ) -> None:
        """Validate one image, compute its IoU at most once, and append per-size stats.

        Computing all requested size buckets per image lets the IoU matrix be released
        immediately before advancing, keeping memory O(1 image) rather than O(dataset).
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

        image = self._prepare_image_cache(
            predictions, targets, contents=(prediction_contents, target_contents)
        )
        if image is None:
            return
        for size_category in size_categories:
            prediction_size_mask = None
            target_size_mask = None
            if size_category != ObjectSizeCategory.ANY:
                if pred_categories is not None:
                    prediction_size_mask = pred_categories == size_category.value
                if target_categories is not None:
                    target_size_mask = target_categories == size_category.value
            stats = _match_image_predictions(
                image,
                iou_thresholds,
                prediction_size_mask=prediction_size_mask,
                target_size_mask=target_size_mask,
            )
            if stats is not None:
                stats_by_size[size_category].append(stats)

    def _finalize_result(
        self,
        stats: list[Any],
        iou_thresholds: npt.NDArray[np.float32],
    ) -> _ResultT:
        """Aggregate collected per-image stats into a final metric result."""
        iou_thresholds = iou_thresholds.copy()
        if not stats:
            return self._build_result(
                scores=np.zeros(iou_thresholds.shape[0]),
                per_class_scores=np.zeros((0, iou_thresholds.shape[0])),
                iou_thresholds=iou_thresholds,
                matched_classes=np.array([], dtype=int),
            )
        concatenated_stats = [np.concatenate(items, 0) for items in zip(*stats)]
        scores, per_class_scores, unique_classes = self._compute_scores_for_classes(
            *concatenated_stats
        )
        return self._build_result(
            scores=scores,
            per_class_scores=per_class_scores,
            iou_thresholds=iou_thresholds,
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
        iou_thresholds = np.linspace(0.5, 0.95, 10, dtype=np.float32)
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
        iou_thresholds = np.linspace(0.5, 0.95, 10, dtype=np.float32)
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
        scores = self._average_class_scores(
            per_class_scores, confusion_matrix, class_counts
        )

        return scores, per_class_scores, unique_classes

    def _average_class_scores(
        self,
        per_class_scores: npt.NDArray[np.float64],
        confusion_matrix: npt.NDArray[np.float64],
        class_counts: npt.NDArray[np.integer],
    ) -> npt.NDArray[np.float64]:
        """Combine per-class scores over the leading class axis.

        The caller chooses which classes to pass; the configured averaging method
        decides how they combine.

        Args:
            per_class_scores: Per-class scores, shape ``(C, ...)``.
            confusion_matrix: Matching ``(TP, FP, FN)`` counts, shape
                ``(C, ..., 3)``.
            class_counts: Ground-truth instances of each class, shape ``(C,)``.

        Returns:
            Averaged scores of shape ``per_class_scores.shape[1:]``.

        Example:
            ```pycon
            >>> from supervision.metrics import F1Score
            >>> metric = F1Score(averaging_method=AveragingMethod.MACRO)
            >>> metric._average_class_scores(
            ...     np.array([1.0, 0.5]), np.zeros((2, 3)), np.array([1, 2])
            ... ).item()
            0.75

            ```
        """
        if self.averaging_method == AveragingMethod.MACRO:
            macro: npt.NDArray[np.float64] = np.mean(per_class_scores, axis=0)
            return macro
        if self.averaging_method == AveragingMethod.MICRO:
            return self._score_from_confusion_matrix(confusion_matrix.sum(axis=0))
        weights = class_counts.astype(np.float32)
        if weights.sum() == 0:
            # No ground-truth support (e.g. only false-positive classes, or a
            # size bucket with predictions but no targets): weighting is
            # undefined, so report 0 as the empty case did before.
            return np.zeros(per_class_scores.shape[1:])
        weighted: npt.NDArray[np.float64] = np.average(
            per_class_scores, axis=0, weights=weights
        )
        return weighted

    def _prepare_image_cache(
        self,
        predictions: Detections,
        targets: Detections,
        contents: tuple[npt.NDArray[Any] | CompactMask, npt.NDArray[Any] | CompactMask]
        | None = None,
    ) -> _CachedImageOverlap | None:
        """Validate one image and compute its pairwise IoU matrix once.

        Preserves original confidence dtype so downstream cutoff comparisons
        match caller filtering without float32 rounding. Crowd rows of the IoU
        matrix hold the COCO crowd overlap instead.

        Args:
            predictions: Predicted detections for a single image.
            targets: Ground-truth detections for the same image.
            contents: ``(prediction, target)`` geometry already selected by
                :meth:`~supervision.metrics._confusion_matrix._ConfusionMatrixMetric._detections_content`;
                selected here when ``None``.

        Returns:
            Cached arrays and IoU matrix, or ``None`` if both sides are empty.

        Raises:
            ValueError:
                - ``contents`` is ``None``, the metric target is
                  :attr:`~supervision.metrics.core.MetricTarget.MASKS`, and
                  nonempty predictions or targets carry no masks.
                - ``contents`` is ``None``, the metric target is oriented boxes,
                  and nonempty predictions or targets carry no oriented corners
                  shaped ``(N, 4, 2)``.
                - Targets are empty and nonempty predictions lack ``class_id`` or
                  ``confidence``.
                - Targets are nonempty and predictions or targets lack
                  ``class_id``, even when predictions are empty.
                - Targets and predictions are nonempty and predictions lack
                  ``confidence``.

        Example:
            ```pycon
            >>> from supervision.metrics import F1Score
            >>> metric = F1Score()
            >>> cached = metric._prepare_image_cache(
            ...     Detections.empty(), Detections.empty()
            ... )
            >>> cached is None
            True

            ```
        """
        if contents is None:
            contents = (
                self._detections_content(predictions),
                self._detections_content(targets),
            )
            _require_oriented_corners(self._metric_target, predictions, targets)
        prediction_contents, target_contents = contents

        if len(targets) == 0:
            if len(predictions) == 0:
                return None
            if predictions.class_id is None or predictions.confidence is None:
                raise ValueError(
                    f"{self._metric_name} metric requires `class_id` and "
                    "`confidence` on predictions."
                )
            return _CachedImageOverlap(
                raw_confidence=np.asarray(predictions.confidence),
                pred_classes=np.asarray(predictions.class_id, dtype=np.int32),
                target_classes=np.zeros((0,), dtype=np.int32),
                target_crowd=np.zeros((0,), dtype=bool),
                target_ignored=np.zeros((0,), dtype=bool),
                iou=None,
            )

        if predictions.class_id is None or targets.class_id is None:
            raise ValueError(
                f"{self._metric_name} metric requires `class_id` on both "
                "predictions and targets."
            )
        target_classes = np.asarray(targets.class_id, dtype=np.int32)
        target_crowd, target_ignored = _ignore_region_masks(targets)
        if len(predictions) == 0:
            return _CachedImageOverlap(
                raw_confidence=np.zeros((0,), dtype=np.float64),
                pred_classes=np.zeros((0,), dtype=np.int32),
                target_classes=target_classes,
                target_crowd=target_crowd,
                target_ignored=target_ignored,
                iou=None,
            )

        if predictions.confidence is None:
            raise ValueError(
                f"{self._metric_name} metric requires `confidence` on predictions."
            )
        iou = self._compute_iou_matrix(target_contents, prediction_contents)
        if target_crowd.any():
            # Crowd overlap uses prediction area as the denominator. Round it like
            # the float32 thresholds so exact boundary matches survive assignment.
            iou[target_crowd] = self._crowd_overlaps(
                target_contents, prediction_contents, target_crowd
            ).astype(np.float32)

        return _CachedImageOverlap(
            raw_confidence=np.asarray(predictions.confidence),
            pred_classes=np.asarray(predictions.class_id, dtype=np.int32),
            target_classes=target_classes,
            target_crowd=target_crowd,
            target_ignored=target_ignored,
            iou=iou,
        )

    def _optimize_confidence_threshold(
        self,
        iou_threshold: float = 0.5,
        thresholds: Sequence[float] | npt.NDArray[np.floating] | None = None,
    ) -> ConfidenceThresholdResult:
        """Compute IoU once per image and match kept detections across cutoffs.

        Re-running highest-IoU-first matching on the cached IoU slice whenever a
        cutoff drops a prediction that held a target, even when competing
        predictions overlap the same target, makes
        ``WEIGHTED`` and ``MICRO`` scores match
        :meth:`~supervision.metrics.core.Metric.compute` at the same IoU level on
        predictions filtered to that cutoff. ``MACRO`` scores differ for a class
        with no scored targets whose kept predictions are all absorbed by crowd or
        ignore regions at ``iou_threshold``: the sweep leaves that class out of
        the mean, while :meth:`~supervision.metrics.core.Metric.compute` averages
        it in as ``0.0`` unless those predictions are absorbed at every one of its
        IoU levels.

        Args:
            iou_threshold: IoU matching threshold in ``(0, 1]``.
            thresholds: Optional candidate confidence cutoffs. When ``None``,
                every distinct finite confidence from the original predictions
                (including predictions absorbed by crowd/ignore regions) is used.

        Returns:
            :class:`~supervision.metrics.core.ConfidenceThresholdResult` holding
            the optimal cutoff, score curve, and per-class thresholds.

        Raises:
            ValueError:
                - ``iou_threshold`` is a boolean, or not a real number in
                  ``(0, 1]`` that stays positive in float32.
                - ``thresholds`` is empty, boolean, non-1-D, or non-finite.
                - A stored image fails a detection check listed under
                  :meth:`~supervision.metrics._confusion_matrix._ConfusionMatrixMetric._prepare_image_cache`.

        Example:
            ```pycon
            >>> from supervision.metrics import F1Score
            >>> res = F1Score()._optimize_confidence_threshold(iou_threshold=0.5)
            >>> res.threshold, res.score
            (0.0, 0.0)

            ```
        """
        iou_value, candidate_thresholds = _validate_threshold_sweep_inputs(
            iou_threshold=iou_threshold,
            thresholds=thresholds,
        )
        iou_arr = np.array([iou_value], dtype=np.float32)
        cached_images: list[_CachedImageOverlap] = []
        for predictions, targets in zip(self._predictions_list, self._targets_list):
            cached = self._prepare_image_cache(predictions, targets)
            if cached is not None:
                cached_images.append(cached)

        eval_thresholds = _resolve_candidate_thresholds(
            cached_images=cached_images,
            candidate_thresholds=candidate_thresholds,
        )
        if not cached_images:
            empty_scores = np.zeros(eval_thresholds.size, dtype=np.float64)
            return ConfidenceThresholdResult(
                metric_name=self._metric_name,
                metric_target=self._metric_target,
                averaging_method=self.averaging_method,
                iou_threshold=iou_value,
                threshold=float(np.max(eval_thresholds)),
                score=0.0,
                thresholds=eval_thresholds,
                scores=empty_scores,
                per_class_thresholds={},
                per_class_scores=np.zeros((0, eval_thresholds.size), dtype=np.float64),
                matched_classes=np.array([], dtype=np.int32),
            )

        return self._evaluate_confidence_sweep(
            cached_images=cached_images,
            iou_arr=iou_arr,
            iou_threshold=iou_value,
            eval_thresholds=eval_thresholds,
        )

    def _evaluate_confidence_sweep(
        self,
        *,
        cached_images: list[_CachedImageOverlap],
        iou_arr: npt.NDArray[np.float32],
        iou_threshold: float,
        eval_thresholds: npt.NDArray[np.float64],
    ) -> ConfidenceThresholdResult:
        """Score every cutoff in ``eval_thresholds`` over cached per-image overlaps.

        Time complexity is ``O(sum_t T_t * P_t)`` for the single IoU pass, plus
        per-image matching once at the lowest cutoff and again only at a cutoff
        that drops one of the image's true positives or a prediction absorbed by
        a non-crowd ignore region while other predictions stay kept (at most
        ``1 + min(K - 1, P_t)`` matches per image ``t``), plus ``O(K * C)``
        confusion-count scoring, where ``K = len(eval_thresholds)`` and
        ``C = len(matched_classes)``.

        Args:
            cached_images: Non-empty list of per-image cached overlaps.
            iou_arr: Single-element ``(1,)`` float32 IoU threshold array.
            iou_threshold: Scalar IoU matching cutoff.
            eval_thresholds: 1-D array of ``K`` candidate confidence cutoffs.

        Returns:
            :class:`~supervision.metrics.core.ConfidenceThresholdResult` containing
            the global optimum, score curve, and per-class thresholds.

        Example:
            ```pycon
            >>> from supervision.metrics import F1Score
            >>> metric = F1Score()
            >>> metric._optimize_confidence_threshold(thresholds=[0.4, 0.8]).score
            0.0

            ```
        """
        num_thresholds = eval_thresholds.size
        observed_classes: set[int] = set()
        for img in cached_images:
            # A class seen only on crowd or ignore targets has nothing to score.
            observed_classes.update(img.target_classes[~img.target_ignored].tolist())
            observed_classes.update(img.pred_classes.tolist())
        matched_classes = np.array(sorted(observed_classes), dtype=np.int32)
        class_to_index = {
            int(cls_id): idx for idx, cls_id in enumerate(matched_classes.tolist())
        }
        num_classes = matched_classes.size

        global_true = np.zeros(num_classes, dtype=np.int64)
        for img in cached_images:
            scored_targets = img.target_classes[~img.target_ignored]
            if scored_targets.size > 0:
                u_true, t_counts = np.unique(scored_targets, return_counts=True)
                for cls_id, cnt in zip(u_true.tolist(), t_counts.tolist()):
                    global_true[class_to_index[int(cls_id)]] += int(cnt)

        sort_order = np.argsort(eval_thresholds, kind="stable")
        sorted_thresholds = eval_thresholds[sort_order]
        counts = _IncrementalSweepCounts.start(
            images=cached_images,
            iou_arr=iou_arr,
            sorted_thresholds=sorted_thresholds,
            matched_classes=matched_classes,
        )

        per_cutoff_scores = np.zeros(num_thresholds, dtype=np.float64)
        per_class_scores = np.zeros((num_classes, num_thresholds), dtype=np.float64)

        for s_idx in range(num_thresholds):
            if s_idx > 0:
                counts.advance(s_idx)
            global_tp, global_fp = counts.tp, counts.fp

            orig_idx = int(sort_order[s_idx])
            active_mask = (global_true > 0) | ((global_tp + global_fp) > 0)
            if not np.any(active_mask):
                continue

            active_tp = global_tp[active_mask].astype(np.float64)
            active_fp = global_fp[active_mask].astype(np.float64)
            active_fn = (global_true[active_mask] - global_tp[active_mask]).astype(
                np.float64
            )
            class_confusion = np.stack([active_tp, active_fp, active_fn], axis=1)
            cls_scores = self._score_from_confusion_matrix(class_confusion)
            per_class_scores[active_mask, orig_idx] = cls_scores
            # Averaging only the active classes keeps classes without targets or
            # kept predictions at this cutoff out of the mean.
            per_cutoff_scores[orig_idx] = float(
                self._average_class_scores(
                    cls_scores, class_confusion, global_true[active_mask]
                )
            )

        best_threshold, best_score = _pick_best_threshold(
            eval_thresholds, per_cutoff_scores
        )
        per_class_thresholds = {
            int(cls_id): _pick_best_threshold(eval_thresholds, per_class_scores[c_idx])[
                0
            ]
            for c_idx, cls_id in enumerate(matched_classes.tolist())
        }
        return ConfidenceThresholdResult(
            metric_name=self._metric_name,
            metric_target=self._metric_target,
            averaging_method=self.averaging_method,
            iou_threshold=iou_threshold,
            threshold=best_threshold,
            score=best_score,
            thresholds=eval_thresholds,
            scores=per_cutoff_scores,
            per_class_thresholds=per_class_thresholds,
            per_class_scores=per_class_scores,
            matched_classes=matched_classes,
        )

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

    def _crowd_overlaps(
        self,
        target_contents: npt.NDArray[Any] | CompactMask,
        prediction_contents: npt.NDArray[Any] | CompactMask,
        target_crowd: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.float64]:
        """Return the COCO overlap of each crowd target with each prediction.

        For a crowd region COCO divides the intersection by the prediction's own
        area instead of the union, so a prediction inside the region overlaps it
        fully however large the region is. The same helpers as
        :class:`~supervision.metrics.mean_average_precision.MeanAveragePrecision`
        compute it.

        Args:
            target_contents: Boxes, masks or oriented boxes of all targets.
            prediction_contents: Boxes, masks or oriented boxes of all predictions.
            target_crowd: Which targets are crowd regions, shape ``(N,)``.

        Returns:
            Overlaps of shape ``(number of crowd targets, P)``.
        """
        crowd_count = int(np.count_nonzero(target_crowd))
        always_crowd = [True] * crowd_count
        if self._metric_target == MetricTarget.MASKS:
            crowd_indices = np.flatnonzero(target_crowd)
            target_rows = _mask_rows(target_contents, crowd_indices)
            prediction_rows = _mask_rows(
                prediction_contents, np.arange(len(prediction_contents))
            )
            overlaps = _mask_iou_with_jaccard(
                target_rows, prediction_rows, always_crowd
            )
        elif self._metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
            overlaps = _oriented_box_iou_with_jaccard(
                np.asarray(target_contents)[target_crowd],
                np.asarray(prediction_contents),
                always_crowd,
            )
        else:
            crowd_boxes = np.asarray(target_contents)[target_crowd]
            prediction_boxes = np.asarray(prediction_contents)
            if (
                (
                    _has_coordinates_beyond_float64_exact_int(crowd_boxes)
                    or _has_coordinates_beyond_float64_exact_int(prediction_boxes)
                )
                and np.isfinite(crowd_boxes).all()
                and np.isfinite(prediction_boxes).all()
            ):
                # Mixed integer/float inputs need exact comparisons too: casting the
                # large integer corner to float would erase a narrow intersection.
                if not np.issubdtype(crowd_boxes.dtype, np.integer):
                    crowd_boxes = np.vectorize(Fraction, otypes=[object])(crowd_boxes)
                if not np.issubdtype(prediction_boxes.dtype, np.integer):
                    prediction_boxes = np.vectorize(Fraction, otypes=[object])(
                        prediction_boxes
                    )
                intersection, _, prediction_area = _large_integer_box_areas(
                    crowd_boxes, prediction_boxes
                )
                return np.divide(
                    intersection,
                    prediction_area[None, :],
                    out=np.zeros_like(intersection),
                    where=prediction_area[None, :] > 0,
                )
            overlaps = box_iou_batch_with_jaccard(
                xyxy_to_xywh(crowd_boxes).tolist(),
                xyxy_to_xywh(prediction_boxes).tolist(),
                always_crowd,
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


def _validate_threshold_sweep_inputs(
    iou_threshold: float,
    thresholds: Sequence[float] | npt.NDArray[np.floating] | None,
) -> tuple[float, npt.NDArray[np.float64] | None]:
    """Validate IoU and optional confidence threshold arguments.

    Args:
        iou_threshold: Scalar IoU matching cutoff expected in ``(0, 1]``.
        thresholds: Optional 1-D finite sequence of candidate confidence cutoffs.

    Returns:
        Normalized ``(iou_threshold, candidate_thresholds)`` pair.

    Raises:
        ValueError:
            - ``iou_threshold`` is a boolean, not a real number, or outside
              ``(0, 1]``.
            - ``iou_threshold`` rounds to zero in float32, the dtype the matcher
              compares IoU in.
            - ``thresholds`` is empty, boolean, non-1-D, or non-finite.

    Example:
        ```pycon
        >>> _validate_threshold_sweep_inputs(0.5, [0.2, 0.8])[0]
        0.5

        ```
    """
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float, np.number))
        or not np.isfinite(iou_threshold)
        or not 0.0 < float(iou_threshold) <= 1.0
    ):
        raise ValueError(f"`iou_threshold` must be in (0, 1], got {iou_threshold!r}.")
    if np.float32(iou_threshold) <= 0:
        # A zero float32 level would let disjoint same-class boxes (IoU 0) match.
        raise ValueError(
            f"`iou_threshold` must stay positive in float32, got {iou_threshold!r}, "
            "which rounds to zero."
        )
    candidate_thresholds: npt.NDArray[np.float64] | None = None
    if thresholds is not None:
        raw_thresholds = np.asarray(thresholds)
        if (
            raw_thresholds.dtype == bool
            or raw_thresholds.ndim != 1
            or raw_thresholds.size == 0
        ):
            raise ValueError(
                "`thresholds` must be a non-empty 1-D sequence of confidence cutoffs."
            )
        candidate_thresholds = raw_thresholds.astype(np.float64, copy=False)
        if not np.isfinite(candidate_thresholds).all():
            raise ValueError("All candidate confidence thresholds must be finite.")
    return float(iou_threshold), candidate_thresholds


def _resolve_candidate_thresholds(
    *,
    cached_images: list[_CachedImageOverlap],
    candidate_thresholds: npt.NDArray[np.float64] | None,
) -> npt.NDArray[np.float64]:
    """Build candidate confidence cutoffs from raw predictions or explicit inputs.

    Args:
        cached_images: Per-image caches containing original prediction confidences.
        candidate_thresholds: Caller-supplied cutoffs, or ``None`` to extract
            every distinct finite confidence from ``cached_images``.

    Returns:
        1-D ``float64`` array of candidate confidence cutoffs.

    Example:
        ```pycon
        >>> _resolve_candidate_thresholds(
        ...     cached_images=[], candidate_thresholds=None
        ... ).tolist()
        [0.0]

        ```
    """
    if candidate_thresholds is not None:
        return np.array(candidate_thresholds, dtype=np.float64, copy=True)
    finite_parts = [
        img.raw_confidence[np.isfinite(img.raw_confidence)].astype(np.float64)
        for img in cached_images
        if img.raw_confidence.size > 0
    ]
    non_empty = [part for part in finite_parts if part.size > 0]
    if not non_empty:
        return np.array([0.0], dtype=np.float64)
    unique_values: npt.NDArray[np.float64] = np.unique(np.concatenate(non_empty))
    return unique_values


def _prediction_drop_steps(
    confidence: npt.NDArray[Any],
    sorted_thresholds: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    """Return the first sorted cutoff index at which each prediction is dropped.

    A prediction is kept at sorted cutoff index ``s`` exactly when ``s`` is below
    its drop step, so a single array drives both the kept mask and the drop events.
    Each comparison runs in the dtype that ``confidence >= cutoff`` uses for a
    Python float cutoff: the confidence's own floating dtype, or ``float64`` for
    non-floating confidences.

    Args:
        confidence: Raw confidences of one image's predictions, shape ``(P,)``.
        sorted_thresholds: Non-decreasing 1-D ``float64`` cutoffs.

    Returns:
        Integer drop steps of shape ``(P,)`` in ``[0, len(sorted_thresholds)]``.
        ``NaN`` confidences are never kept, so their drop step is ``0``.

    Example:
        ```pycon
        >>> _prediction_drop_steps(
        ...     np.array([0.7, 0.1, np.nan], dtype=np.float32),
        ...     np.array([0.2, 0.7, 0.9]),
        ... ).tolist()
        [2, 0, 0]

        ```
    """
    comparison_dtype = np.dtype(np.float64)
    if np.issubdtype(confidence.dtype, np.floating):
        comparison_dtype = confidence.dtype
    # Casting the cutoffs, instead of comparing against NumPy float64 scalars,
    # keeps the result identical on NumPy 1.x and 2.x. Rounding is monotonic, so
    # the cast cutoffs stay sorted; a cutoff beyond the dtype's range becomes inf.
    with np.errstate(over="ignore"):
        cutoffs = sorted_thresholds.astype(comparison_dtype)
    values = confidence.astype(comparison_dtype, copy=False)
    drop_steps = np.searchsorted(cutoffs, values, side="right")
    drop_steps[np.isnan(values)] = 0
    return drop_steps


def _build_threshold_drop_events(
    *,
    drop_steps: npt.NDArray[np.intp],
    num_thresholds: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Group predictions by the sorted cutoff index at which they are dropped.

    Args:
        drop_steps: Drop step of every prediction, concatenated over images, from
            :func:`~supervision.metrics._confusion_matrix._prediction_drop_steps`.
        num_thresholds: Number of sorted candidate cutoffs.

    Returns:
        ``(step_starts, dropped)`` in compressed sparse row form: the predictions
        first dropped at sorted cutoff index ``s`` are
        ``dropped[step_starts[s]:step_starts[s + 1]]``, in ascending order.
        ``step_starts`` has ``num_thresholds + 1`` entries; predictions never
        dropped come after its last entry.

    Example:
        ```pycon
        >>> step_starts, dropped = _build_threshold_drop_events(
        ...     drop_steps=np.array([1, 0, 2, 1]), num_thresholds=2
        ... )
        >>> dropped[step_starts[1] : step_starts[2]].tolist()
        [0, 3]

        ```
    """
    dropped = np.argsort(drop_steps, kind="stable")
    step_starts = np.searchsorted(
        drop_steps[dropped], np.arange(num_thresholds + 1), side="left"
    )
    return step_starts, dropped


def _image_prediction_outcomes(
    *,
    img: _CachedImageOverlap,
    keep: npt.NDArray[np.bool_],
    iou_arr: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Match one image's kept predictions and classify each of them.

    The assignment is the one
    :func:`~supervision.metrics._confusion_matrix._match_image_predictions` makes
    at a single IoU level with no size bucket.

    Args:
        img: Cached arrays and IoU matrix of one image.
        keep: Which predictions the current cutoff keeps, shape ``(P,)``.
        iou_arr: Single-element ``(1,)`` float32 IoU level.

    Returns:
        ``(is_tp, is_fp, consumes_region)``, each of shape ``(P,)`` and ``False``
        outside ``keep``: true positives, false positives, and predictions
        absorbed by a non-crowd ignore region, which no other prediction can
        then claim. A kept prediction in none of them is absorbed by a crowd
        region.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.9, 0.6, 0.3]),
        ...     pred_classes=np.array([0, 0, 0], dtype=np.int32),
        ...     target_classes=np.array([0, 0], dtype=np.int32),
        ...     target_crowd=np.array([False, False]),
        ...     target_ignored=np.array([False, True]),
        ...     iou=np.array([[0.8, 0.0, 0.0], [0.0, 0.9, 0.0]], dtype=np.float32),
        ... )
        >>> outcomes = _image_prediction_outcomes(
        ...     img=cache,
        ...     keep=np.array([True, True, True]),
        ...     iou_arr=np.array([0.5], dtype=np.float32),
        ... )
        >>> [flags.tolist() for flags in outcomes]
        [[True, False, False], [False, False, True], [False, True, False]]

        ```
    """
    is_tp = np.zeros(keep.shape, dtype=bool)
    is_fp = np.zeros(keep.shape, dtype=bool)
    consumes_region = np.zeros(keep.shape, dtype=bool)
    kept_indices = np.flatnonzero(keep)
    if img.target_classes.size == 0 or kept_indices.size == 0:
        is_fp[kept_indices] = True
        return is_tp, is_fp, consumes_region

    target_scored = ~img.target_ignored
    matches, matched_target_indices = _assign_image_predictions(
        img.select_predictions(keep),
        iou_arr,
        target_scored,
        absorb_unscored=not bool(target_scored.all()),
    )
    matched_target = matched_target_indices[:, 0]
    has_target = matched_target >= 0
    absorbed = np.zeros(kept_indices.size, dtype=bool)
    absorbed[has_target] = ~target_scored[matched_target[has_target]]
    consumes = np.zeros(kept_indices.size, dtype=bool)
    consumes[has_target] = (
        absorbed[has_target] & ~img.target_crowd[matched_target[has_target]]
    )
    is_tp[kept_indices] = matches[:, 0]
    is_fp[kept_indices] = ~matches[:, 0] & ~absorbed
    consumes_region[kept_indices] = consumes
    return is_tp, is_fp, consumes_region


@dataclass
class _IncrementalSweepCounts:
    """Per-class TP and FP counts of a confidence sweep, kept current as cutoffs rise.

    Every prediction of every image owns one slot of the flat per-prediction
    arrays. A slot adds to ``tp`` or ``fp`` while its flag is set, so dropping a
    prediction or matching an image again touches only that image's slots.

    Attributes:
        images: Cached arrays of every evaluated image.
        iou_arr: Single-element ``(1,)`` float32 IoU level.
        image_starts: First slot of each image, then the slot count, shape
            ``(I + 1,)``.
        drop_steps: Sorted cutoff index at which each slot is dropped, shape
            ``(N,)``.
        class_index: Position of each slot's class among the swept classes, shape
            ``(N,)``.
        step_starts: Offsets into ``dropped`` per sorted cutoff index, shape
            ``(K + 1,)``.
        dropped: Slots ordered by drop step, shape ``(N,)``.
        tp: True positives per swept class, shape ``(C,)``.
        fp: False positives per swept class, shape ``(C,)``.
        is_tp: Slots counted in ``tp``, shape ``(N,)``.
        is_fp: Slots counted in ``fp``, shape ``(N,)``.
        consumes_region: Kept slots absorbed by a non-crowd ignore region, shape
            ``(N,)``.

    Example:
        ```pycon
        >>> cache = _CachedImageOverlap(
        ...     raw_confidence=np.array([0.9, 0.4]),
        ...     pred_classes=np.array([0, 0], dtype=np.int32),
        ...     target_classes=np.array([0], dtype=np.int32),
        ...     target_crowd=np.array([False]),
        ...     target_ignored=np.array([False]),
        ...     iou=np.array([[0.8, 0.0]], dtype=np.float32),
        ... )
        >>> counts = _IncrementalSweepCounts.start(
        ...     images=[cache],
        ...     iou_arr=np.array([0.5], dtype=np.float32),
        ...     sorted_thresholds=np.array([0.4, 0.9]),
        ...     matched_classes=np.array([0], dtype=np.int32),
        ... )
        >>> counts.tp.tolist(), counts.fp.tolist()
        ([1], [1])
        >>> counts.advance(1)
        >>> counts.tp.tolist(), counts.fp.tolist()
        ([1], [0])

        ```
    """

    images: list[_CachedImageOverlap]
    iou_arr: npt.NDArray[np.float32]
    image_starts: npt.NDArray[np.intp]
    drop_steps: npt.NDArray[np.intp]
    class_index: npt.NDArray[np.intp]
    step_starts: npt.NDArray[np.intp]
    dropped: npt.NDArray[np.intp]
    tp: npt.NDArray[np.int64]
    fp: npt.NDArray[np.int64]
    is_tp: npt.NDArray[np.bool_]
    is_fp: npt.NDArray[np.bool_]
    consumes_region: npt.NDArray[np.bool_]

    @classmethod
    def start(
        cls,
        *,
        images: list[_CachedImageOverlap],
        iou_arr: npt.NDArray[np.float32],
        sorted_thresholds: npt.NDArray[np.float64],
        matched_classes: npt.NDArray[np.int32],
    ) -> _IncrementalSweepCounts:
        """Match every image at the lowest cutoff and return the counts there.

        Args:
            images: Non-empty list of cached images.
            iou_arr: Single-element ``(1,)`` float32 IoU level.
            sorted_thresholds: Non-decreasing ``(K,)`` candidate cutoffs.
            matched_classes: Sorted class IDs that include every prediction class.

        Returns:
            Counts at sorted cutoff index ``0``.
        """
        drop_steps = np.concatenate(
            [
                _prediction_drop_steps(image.raw_confidence, sorted_thresholds)
                for image in images
            ]
        )
        image_sizes = [image.pred_classes.size for image in images]
        image_starts = np.concatenate([[0], np.cumsum(image_sizes)]).astype(np.intp)
        prediction_classes = np.concatenate([image.pred_classes for image in images])
        step_starts, dropped = _build_threshold_drop_events(
            drop_steps=drop_steps, num_thresholds=sorted_thresholds.size
        )
        counts = cls(
            images=images,
            iou_arr=iou_arr,
            image_starts=image_starts,
            drop_steps=drop_steps,
            class_index=np.searchsorted(matched_classes, prediction_classes),
            step_starts=step_starts,
            dropped=dropped,
            tp=np.zeros(matched_classes.size, dtype=np.int64),
            fp=np.zeros(matched_classes.size, dtype=np.int64),
            is_tp=np.zeros(drop_steps.size, dtype=bool),
            is_fp=np.zeros(drop_steps.size, dtype=bool),
            consumes_region=np.zeros(drop_steps.size, dtype=bool),
        )
        for image_index in range(len(images)):
            counts._rematch(image_index, 0)
        return counts

    def advance(self, step: int) -> None:
        """Drop the predictions whose drop step is ``step`` and update the counts.

        Dropping a false positive, or a prediction a crowd region absorbed, leaves
        every other assignment unchanged: greedy matching rejected all of its
        pairs, and absorbing it used up nothing. Dropping a true positive, or a
        prediction that used up an ignore region, can hand that target to another
        prediction, so its image is matched again.

        Args:
            step: Sorted cutoff index, from ``1`` to ``K - 1``.
        """
        slots = self.dropped[self.step_starts[step] : self.step_starts[step + 1]]
        if slots.size == 0:
            return
        frees_target = slots[self.is_tp[slots] | self.consumes_region[slots]]
        self._withdraw(slots)
        image_indices = np.searchsorted(self.image_starts, frees_target, side="right")
        for image_index in np.unique(image_indices - 1).tolist():
            self._rematch(image_index, step)

    def _withdraw(self, slots: npt.NDArray[np.intp]) -> None:
        """Remove what the given slots add to the counts and clear their flags."""
        np.subtract.at(self.tp, self.class_index[slots[self.is_tp[slots]]], 1)
        np.subtract.at(self.fp, self.class_index[slots[self.is_fp[slots]]], 1)
        self.is_tp[slots] = False
        self.is_fp[slots] = False
        self.consumes_region[slots] = False

    def _rematch(self, image_index: int, step: int) -> None:
        """Match the predictions one image keeps at ``step`` and recount its slots."""
        slots = np.arange(
            self.image_starts[image_index], self.image_starts[image_index + 1]
        )
        keep = self.drop_steps[slots] > step
        if not keep.any():
            return
        self._withdraw(slots)
        is_tp, is_fp, consumes_region = _image_prediction_outcomes(
            img=self.images[image_index], keep=keep, iou_arr=self.iou_arr
        )
        self.is_tp[slots] = is_tp
        self.is_fp[slots] = is_fp
        self.consumes_region[slots] = consumes_region
        np.add.at(self.tp, self.class_index[slots[is_tp]], 1)
        np.add.at(self.fp, self.class_index[slots[is_fp]], 1)


def _pick_best_threshold(
    thresholds: npt.NDArray[np.float64],
    scores: npt.NDArray[np.float64],
) -> tuple[float, float]:
    """Return ``(best_threshold, best_score)``, breaking score ties upward.

    Scores within ``1e-12`` of the maximum count as tied, so averages that differ
    only by rounding resolve to the higher cutoff.

    Args:
        thresholds: 1-D array of evaluated candidate confidence cutoffs.
        scores: 1-D array of metric scores matching ``thresholds``.

    Returns:
        Tuple containing the highest cutoff whose score ties the maximum, and the
        score at that cutoff.

    Example:
        ```pycon
        >>> _pick_best_threshold(
        ...     np.array([0.2, 0.5, 0.8]), np.array([1.0, 1.0, 0.5])
        ... )
        (0.5, 1.0)

        ```
    """
    tied_indices = np.flatnonzero(scores >= np.max(scores) - _SCORE_TIE_TOLERANCE)
    best_idx = int(tied_indices[np.argmax(thresholds[tied_indices])])
    return float(thresholds[best_idx]), float(scores[best_idx])
