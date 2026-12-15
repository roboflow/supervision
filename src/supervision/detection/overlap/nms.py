"""Non-maximum suppression, merging and fusion of overlapping predictions."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import Enum
from typing import Any, TypeVar, cast

import numpy as np
import numpy.typing as npt
from deprecate import deprecated, void

from supervision.detection.overlap._fusion import _box_weighted_box_fusion
from supervision.detection.overlap.iou import (
    OverlapMetric,
    _count_dtype,
    _count_pixels,
    _is_mergeable_overlap,
    _is_suppressing_overlap,
    _overlap_from_areas,
    _pack_masks,
    _use_packed,
    _validate_iou_threshold,
    box_iou_batch,
    mask_iou_batch,
    oriented_box_iou_batch,
)
from supervision.detection.shapes.compact_mask import CompactMask, _compact_mask_union
from supervision.image.ops import _true_bounds
from supervision.utils.internal import (
    _DEPRECATION_TEMPLATE_KEYWORD,
    _DEPRECATION_WARNING_STREAM,
    warn_deprecated,
)

_Candidate = TypeVar("_Candidate")
#: Packed words, tight box and area of the union that a merge group has reached.
_PackedCandidate = tuple[
    npt.NDArray[np.uint64], npt.NDArray[np.int64], npt.NDArray[np.floating]
]
#: Largest image, in pixels, whose boolean masks are merged by comparing them whole.
#: On larger ones, finding the box of each mask costs less than comparing the pixels
#: outside it.
_PACK_WHOLE_MASK_MAX_PIXELS = 1 << 17


class FusionBoxWeights(Enum):
    """Enum specifying how members of a cluster are weighted when fusing them.

    Attributes:
        CONFIDENCE: Each member counts in proportion to its confidence, as in the
            Weighted Box Fusion paper. A cluster whose members all have zero
            confidence counts them equally.
        UNIFORM: Members have equal geometry weights before source weighting.
            The confidence formula for a fixed cluster is unchanged, but the
            geometry can change its membership.

    Example:
        ```pycon
        >>> FusionBoxWeights.from_value("UNIFORM")
        <FusionBoxWeights.UNIFORM: 'uniform'>

        ```
    """

    CONFIDENCE = "confidence"
    UNIFORM = "uniform"

    @classmethod
    def list(cls) -> list[str]:
        """Return the string values of all members."""
        return list(map(lambda member: member.value, cls))

    @classmethod
    def from_value(cls, value: FusionBoxWeights | str) -> FusionBoxWeights:
        """Return the member for an enum member or a case-insensitive string.

        Args:
            value: A member of this enum or its string value.

        Returns:
            The matching member.

        Raises:
            ValueError: If `value` is not a member, a known string or a string.
        """
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            value = value.lower()
            try:
                return cls(value)
            except ValueError:
                raise ValueError(f"Invalid value: {value}. Must be one of {cls.list()}")
        raise ValueError(
            f"Invalid value type: {type(value)}. Must be an instance of "
            f"{cls.__name__} or str."
        )


#: Arguments shared by every deprecated array-level NMS, soft-NMS and Weighted Box
#: Fusion kernel: the release that deprecates them in favour of the `Detections`
#: methods, the release that removes them (three minor releases after the next
#: minor), the warning stream, and the docstring notice pydeprecate injects.
_ARRAY_KERNEL_DEPRECATED_DETAILS: dict[str, Any] = {
    "deprecated_in": "0.33.0",
    "remove_in": "0.36.0",
    "stream": _DEPRECATION_WARNING_STREAM,
    "update_docstring": True,
    "docstring_style": "mkdocs",
}


#: Recipe appended to the NMS kernels' warning, which returned a keep mask that
#: callers used to recover the surviving row indices.
_KEEP_INDICES_NOTE = (
    "To keep row indices, set `detections.data['index'] = "
    "np.arange(len(detections))` before `with_nms` and read `data['index']` "
    "afterwards."
)

_CLASSLESS_ARRAY_NOTE = "For five-column predictions, pass class_agnostic=True."

#: Largest absolute float64 coordinate for which the sum of two box areas stays
#: finite: two areas are bounded by eight times the largest coordinate squared.
_MAX_AREA_SUM_COORDINATE = np.sqrt(np.finfo(np.float64).max / 8)


def _array_kernel_deprecation(replacement: str, note: str = "") -> str:
    """Build the warning template of a deprecated array-level kernel.

    Args:
        replacement: Markdown text naming the `Detections` call to use instead.
        note: Optional extra sentence appended to the warning.

    Returns:
        A template for pydeprecate's message keyword, with its `source_name`,
            `deprecated_in` and `remove_in` placeholders.
    """
    template = (
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        f"removed in `%(remove_in)s`. Use {replacement} instead."
    )
    return " ".join(part for part in (template, _CLASSLESS_ARRAY_NOTE, note) if part)


def _warn_on_nan_confidence(scores: npt.NDArray[np.number]) -> None:
    """Warn when confidence contains NaN before ranking detections.

    Args:
        scores: Confidence scores to check.

    Example:
        ```pycon
        >>> from warnings import catch_warnings, simplefilter
        >>> with catch_warnings(record=True) as caught:
        ...     simplefilter("always")
        ...     _warn_on_nan_confidence(np.array([0.9, np.nan]))
        >>> str(caught[0].message).startswith("NaN confidence")
        True

        ```
    """
    # Self-comparison handles object scores. A base array bypasses ufunc overrides.
    scores = np.asarray(scores)
    if np.not_equal(scores, scores).any():
        warn_deprecated(
            "NaN confidence in NMS, Soft-NMS and NMM is deprecated in `0.33.0` and "
            "will raise `ValueError` from `0.36.0`. Remove or replace NaN scores."
        )


def _mask_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform NMS on segmentation predictions and return the keep mask.

    IoU is computed exactly on the full-resolution masks for both dense and
    :class:`~supervision.detection.shapes.compact_mask.CompactMask` inputs. The
    behaviour of the deprecated public
    :func:`~supervision.detection.overlap.nms.mask_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`, shape
            `(N, 5)` or `(N, 6)`.
        masks: Binary masks aligned with `predictions`, shape `(N, H, W)`.
        iou_threshold: Overlap above which a lower-scoring mask is suppressed.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        A boolean array, `True` for each prediction that survives.
    """
    _validate_iou_threshold(iou_threshold)
    sort_index, _, categories = _prepare_predictions_for_nms(predictions)
    masks = masks[sort_index]

    ious = mask_iou_batch(masks, masks, overlap_metric)
    rows = len(predictions)

    keep = np.ones(rows, dtype=bool)
    for row_idx in range(rows):
        if keep[row_idx]:
            condition = _is_suppressing_overlap(ious[row_idx], iou_threshold) & (
                categories[row_idx] == categories
            )
            keep[row_idx + 1 :] = np.where(
                condition[row_idx + 1 :], False, keep[row_idx + 1 :]
            )

    return cast(npt.NDArray[np.bool_], keep[sort_index.argsort()])


@deprecated(  # type: ignore[untyped-decorator]
    target=_mask_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    args_mapping={"mask_dimension": None},
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(..., mask=masks).with_nms(threshold=..., "
            "overlap_metric=..., overlap_on='mask')`",
            _KEEP_INDICES_NOTE,
        )
    },
)
def mask_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
    mask_dimension: int = 640,
) -> npt.NDArray[np.bool_]:
    """Perform Non-Maximum Suppression (NMS) on segmentation predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(  # type: ignore[no-any-return]
        predictions, masks, iou_threshold, overlap_metric, mask_dimension
    )


def _mask_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft-NMS on segmentation predictions and return decayed scores.

    Each confidence is rescaled by `exp(-iou**2 / sigma)` for every same-category
    mask with positive overlap selected before it; masks are selected by highest
    current score, so of two equal scores the first decays the other. IoU is
    computed exactly on the full-resolution masks for both
    dense and :class:`~supervision.detection.shapes.compact_mask.CompactMask` inputs.
    The behaviour of the deprecated public
    :func:`~supervision.detection.overlap.nms.mask_soft_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`, shape
            `(N, 5)` or `(N, 6)`.
        masks: Binary masks aligned with `predictions`, shape `(N, H, W)`.
        sigma: Strength of the confidence decay; must be greater than `0`.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        The decayed confidence scores, in the order of `predictions`.
    """
    _validate_sigma(sigma)
    sort_index, predictions, categories = _prepare_predictions_for_nms(predictions)
    masks = masks[sort_index]

    ious = mask_iou_batch(masks, masks, overlap_metric)

    decayed = _soft_nms_decay_from_iou_matrix(
        ious, categories, predictions[:, 4], sigma
    )
    return decayed[sort_index.argsort()]


@deprecated(  # type: ignore[untyped-decorator]
    target=_mask_soft_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    args_mapping={"mask_dimension": None},
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(..., mask=masks).with_soft_nms(sigma=..., "
            "overlap_metric=..., overlap_on='mask')`"
        )
    },
)
def mask_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
    mask_dimension: int = 640,
) -> npt.NDArray[np.floating]:
    """Perform Soft Non-Maximum Suppression (Soft-NMS) on segmentation predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(  # type: ignore[no-any-return]
        predictions, masks, sigma, overlap_metric, mask_dimension
    )


def _sort_for_nms(
    scores: npt.NDArray[np.number],
    categories: npt.NDArray[np.number] | None,
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.number]]:
    """Sort indices by descending score and align category IDs for NMS."""
    _warn_on_nan_confidence(scores)
    sort_index = np.flip(scores.argsort())
    if categories is None:
        sorted_categories: npt.NDArray[np.number] = np.zeros(len(scores), dtype=np.intp)
    else:
        sorted_categories = categories[sort_index]
    return sort_index, sorted_categories


def _prepare_predictions_for_nms(
    predictions: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Add an agnostic class column when missing, sort by descending score.

    Returns the score-descending sort index, the reordered predictions, and the category
    vector for the loop callers to consume.
    """
    rows, columns = predictions.shape
    if columns == 5:
        predictions = np.c_[predictions, np.zeros(rows)]
    scores = predictions[:, 4]
    _warn_on_nan_confidence(scores)
    sort_index = np.flip(scores.argsort())
    predictions = predictions[sort_index]
    categories = predictions[:, 5]
    return sort_index, predictions, categories


def _nms_loop_from_iou_matrix(
    ious: npt.NDArray[np.floating],
    categories: npt.NDArray[np.number],
    iou_threshold: float,
) -> npt.NDArray[np.bool_]:
    """Greedy NMS suppression loop given a precomputed pairwise IoU matrix.

    Assumes `ious` is square with row/column order matching `categories`. Detections
    sharing a category whose IoU exceeds `iou_threshold` are dropped in favour of the
    higher-confidence entry.
    """
    rows = len(ious)
    ious = ious - np.eye(rows)
    keep: npt.NDArray[np.bool_] = np.ones(rows, dtype=bool)
    for index, (iou, category) in enumerate(zip(ious, categories)):
        if not keep[index]:
            continue
        condition = _is_suppressing_overlap(iou, iou_threshold) & (
            categories == category
        )
        keep = keep & ~condition
    return keep


def _validate_sigma(sigma: float) -> None:
    """Raise `ValueError` when a Soft-NMS `sigma` is not strictly positive."""
    if not sigma > 0:
        raise ValueError(f"Value of `sigma` must be greater than 0, {sigma} given.")


def _soft_nms_decay_from_iou_matrix(
    ious: npt.NDArray[np.floating],
    categories: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    sigma: float,
) -> npt.NDArray[np.floating]:
    """Gaussian Soft-NMS confidence decay given a precomputed IoU matrix.

    Implements the iterative greedy Soft-NMS loop (Bodla et al., ICCV 2017): at each
    step, selects the remaining detection with the highest current score and decays
    remaining same-category detections with positive overlap by ``exp(-(iou ** 2) /
    sigma)``. Because decayed scores are updated before each subsequent selection, a
    detection whose score falls below a neighbor's does not penalize that neighbor.

    Assumes ``ious`` is square with row and column order matching ``categories`` and
    ``scores``, and that ``scores`` are initially ordered descending so tie-breaking
    favors earlier entries. Infinite scores retain their values even when the Gaussian
    multiplier underflows to zero.
    """
    score_dtype = np.result_type(scores.dtype, ious.dtype)
    decayed: npt.NDArray[np.floating] = np.array(scores, dtype=score_dtype, copy=True)
    rows = len(decayed)
    if rows <= 1:
        return decayed

    remaining = np.ones(rows, dtype=bool)
    work_scores = decayed.copy()
    for _ in range(rows - 1):
        max_idx = int(np.argmax(work_scores))
        if not remaining[max_idx]:
            # Only reachable if remaining scores are -inf and tie the sentinel.
            active = np.flatnonzero(remaining)
            max_idx = int(active[int(np.argmax(decayed[active]))])
        remaining[max_idx] = False
        work_scores[max_idx] = -np.inf

        # Multiplying infinity by an underflowed factor would rank NaN first.
        decay_mask = (
            remaining
            & (categories == categories[max_idx])
            & (ious[max_idx] > 0)
            & ~np.isinf(decayed)
        )
        if np.any(decay_mask):
            updated = decayed[decay_mask] * np.exp(
                -(ious[max_idx, decay_mask] ** 2) / sigma
            )
            decayed[decay_mask] = updated
            work_scores[decay_mask] = updated

    return decayed


def _suppress_box_blocks(
    boxes: npt.NDArray[np.number],
    categories: npt.NDArray[np.number],
    iou_threshold: float,
    overlap_metric: OverlapMetric,
) -> npt.NDArray[np.bool_]:
    """Suppress lower scoring boxes in blocks, in descending score order.

    Args:
        boxes: Sorted box coordinates of shape (N, 4).
        categories: Class IDs in the same order, all zero for class-agnostic NMS.
        iou_threshold: Suppress only when same-class overlap exceeds this value.
        overlap_metric: Pairwise overlap measure.

    Returns:
        Boolean keep mask in sorted order.

    Example:
        ```pycon
        >>> boxes = np.array([[0, 0, 4, 4], [1, 0, 5, 4], [2, 0, 6, 4]])
        >>> _suppress_box_blocks(boxes, np.zeros(3), 0.5, OverlapMetric.IOU).tolist()
        [True, False, True]

        ```
    """
    remaining = np.arange(boxes.shape[0])
    keep = np.zeros(remaining.size, dtype=bool)
    while remaining.size:
        # Limit the overlap matrix to 256K entries, or one row for larger inputs.
        rows = min(64, remaining.size, max(1, 262144 // remaining.size))
        candidates = boxes[remaining]
        overlaps = box_iou_batch(candidates[:rows], candidates, overlap_metric)
        # Subtracting the identity in the square loop promoted float32 overlaps
        # to float64 before comparing against the caller's threshold.
        suppress = _is_suppressing_overlap(overlaps.astype(np.float64), iou_threshold)
        labels = categories[remaining]
        suppress &= labels[:rows, None] == labels[None, :]
        # Resolve dependencies within this block before applying its winners
        # to the tail. A discarded row must never remove a later candidate.
        live = np.ones(rows, dtype=bool)
        for row in range(rows):
            if live[row]:
                live[row + 1 :] &= ~suppress[row, row + 1 : rows]
        keep[remaining[:rows]] = live
        suppress[~live, rows:] = False
        remaining = remaining[rows:][~suppress[:, rows:].any(axis=0)]
    return keep


def _box_non_max_suppression_from_arrays(
    boxes: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    categories: npt.NDArray[np.number] | None,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform box NMS with at most 64 rows of pairwise overlap at a time."""
    _validate_iou_threshold(iou_threshold)
    sort_index, sorted_categories = _sort_for_nms(scores, categories)
    sorted_boxes = boxes[sort_index]
    rows = len(sorted_boxes)
    block_size = 64
    # Skipping comparisons must not hide a floating-point exception for a
    # discarded pair. Large coordinates can overflow even the sum of two areas.
    # Blocked path (drops suppressed rows) only if that hides no floating-point error.
    if (
        # Exact NumPy arrays; subclasses such as masked arrays keep the dispatch below.
        type(sorted_boxes) is np.ndarray
        and type(sorted_categories) is np.ndarray
        # More rows than one block; up to one block the dense overlap matrix is used.
        and rows > block_size
        # Underflow is ignored, so a skipped pair cannot hide an underflow error.
        and np.geterr()["under"] == "ignore"
        # Signed, unsigned or float coordinates; other dtypes take the loops below.
        and sorted_boxes.dtype.kind in "iuf"
        # The area sum stays finite; only floats of 8+ bytes need the size check.
        and (
            sorted_boxes.dtype.kind != "f"
            or sorted_boxes.itemsize < 8
            or np.all(np.abs(sorted_boxes) <= _MAX_AREA_SUM_COORDINATE)
        )
    ):
        keep = _suppress_box_blocks(
            sorted_boxes, sorted_categories, iou_threshold, overlap_metric
        )
    elif rows <= block_size:
        ious = box_iou_batch(sorted_boxes, sorted_boxes, overlap_metric)
        keep = _nms_loop_from_iou_matrix(ious, sorted_categories, iou_threshold)
    else:
        keep = np.ones(rows, dtype=bool)
        for start in range(0, rows, block_size):
            stop = min(start + block_size, rows)
            # Evaluate even suppressed rows here so floating-point errors stay visible.
            # The dense loop subtracts a float64 identity matrix before comparing.
            # Preserve that promotion at thresholds between adjacent float32 values.
            block_ious = box_iou_batch(
                sorted_boxes[start:stop], sorted_boxes, overlap_metric
            ).astype(np.float64)
            for offset, iou in enumerate(block_ious):
                index = start + offset
                if not keep[index]:
                    continue
                iou[index] -= 1
                condition = _is_suppressing_overlap(iou, iou_threshold) & (
                    sorted_categories == sorted_categories[index]
                )
                # Match the dense loop: in-place updates discard NumPy masks.
                keep = keep & ~condition
    result: npt.NDArray[np.bool_] = keep[sort_index.argsort()]
    return result


def _box_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform NMS on `(n, 5)` or `(n, 6)` box predictions and return a keep mask.

    The behaviour of the deprecated public
    :func:`~supervision.detection.overlap.nms.box_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`.
        iou_threshold: Overlap above which a lower-scoring box is suppressed.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        A boolean array, `True` for each prediction that survives.
    """
    categories = predictions[:, 5] if predictions.shape[1] > 5 else None
    return _box_non_max_suppression_from_arrays(
        boxes=predictions[:, :4],
        scores=predictions[:, 4],
        categories=categories,
        iou_threshold=iou_threshold,
        overlap_metric=overlap_metric,
    )


@deprecated(  # type: ignore[untyped-decorator]
    target=_box_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(xyxy=..., confidence=..., class_id=...)"
            ".with_nms(threshold=..., overlap_metric=...)`",
            _KEEP_INDICES_NOTE,
        )
    },
)
def box_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform Non-Maximum Suppression (NMS) on object detection predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(predictions, iou_threshold, overlap_metric)  # type: ignore[no-any-return]


def _box_soft_non_max_suppression_from_arrays(
    boxes: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    categories: npt.NDArray[np.number] | None,
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft-NMS directly on box, score, and optional category arrays."""
    _validate_sigma(sigma)
    sort_index, sorted_categories = _sort_for_nms(scores, categories)
    sorted_boxes = boxes[sort_index]
    ious = box_iou_batch(sorted_boxes, sorted_boxes, overlap_metric)
    score_dtype = (
        np.result_type(boxes.dtype, scores.dtype, np.float64)
        if categories is None
        else np.result_type(boxes.dtype, scores.dtype, categories.dtype)
    )
    decayed = _soft_nms_decay_from_iou_matrix(
        ious,
        sorted_categories,
        scores[sort_index].astype(score_dtype, copy=False),
        sigma,
    )
    result_scores: npt.NDArray[np.floating] = decayed[sort_index.argsort()]
    return result_scores


def _box_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft-NMS on `(n, 5)` or `(n, 6)` box predictions.

    The behaviour of the deprecated public
    :func:`~supervision.detection.overlap.nms.box_soft_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`.
        sigma: Strength of the confidence decay; must be greater than `0`.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        The decayed confidence scores, in the order of `predictions`.
    """
    categories = predictions[:, 5] if predictions.shape[1] > 5 else None
    return _box_soft_non_max_suppression_from_arrays(
        boxes=predictions[:, :4],
        scores=predictions[:, 4],
        categories=categories,
        sigma=sigma,
        overlap_metric=overlap_metric,
    )


@deprecated(  # type: ignore[untyped-decorator]
    target=_box_soft_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(xyxy=..., confidence=..., class_id=...)"
            ".with_soft_nms(sigma=..., overlap_metric=...)`"
        )
    },
)
def box_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft Non-Maximum Suppression (Soft-NMS) on object detection predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(predictions, sigma, overlap_metric)  # type: ignore[no-any-return]


def _group_overlapping_masks(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[np.bool_],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Apply greedy version of non-maximum merging to avoid detecting too many.

    Args:
        predictions: An array of shape `(n, 5)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
            and the confidence scores.
        masks: A 3D array of binary masks corresponding to
            the predictions.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum suppression. Defaults to 0.5.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of masks (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.
    """
    if _use_packed(masks):
        return _group_overlapping_packed_masks(
            predictions, masks, iou_threshold, overlap_metric
        )
    return _greedy_nmm_via_mask_candidate(
        predictions, masks, iou_threshold, overlap_metric
    )


def _greedy_merge_groups(
    scores: npt.NDArray[np.floating],
    iou_threshold: float,
    start: Callable[[int], _Candidate],
    overlap: Callable[[npt.NDArray[np.int_], _Candidate], npt.NDArray[np.floating]],
    union: Callable[[_Candidate, npt.NDArray[np.int_]], _Candidate],
) -> list[list[int]]:
    """Internal function.

    Greedy non-maximum merging shared by the dense and bit-packed mask
    representations: take the best remaining prediction, repeatedly absorb every
    remaining prediction that overlaps the growing union of the group, and start
    a new group when none does. Only how a candidate is built, compared and
    grown differs between them.
    :func:`~supervision.detection.overlap.nms._group_overlapping_compact_masks`
    applies the same rule to compact masks in a loop of its own, where it can
    rule a pair out before computing its overlap.

    Args:
        scores: Confidence of each prediction, shape `(n,)`.
        iou_threshold: Minimum overlap, in the closed range from 0 to 1, for a
            prediction to join the group.
        start: Builds the candidate for the best remaining prediction index.
        overlap: Returns the overlaps, shape `(len(order),)`, of the predictions
            at `order` against the candidate.
        union: Grows the candidate with the predictions at the given indices.

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.
    """
    merge_groups: list[list[int]] = []
    order = scores.argsort()
    while len(order) > 0:
        idx = int(order[-1])
        order = order[:-1]
        if len(order) == 0:
            merge_groups.append([idx])
            break
        candidate = start(idx)
        merge_group = [idx]
        while len(order) > 0:
            above_threshold = _is_mergeable_overlap(
                overlap(order, candidate), iou_threshold
            )
            if not above_threshold.any():
                break
            above_idx = order[above_threshold]
            candidate = union(candidate, above_idx)
            merge_group.extend(np.flip(above_idx).tolist())
            order = order[~above_threshold]
        merge_groups.append(merge_group)
    return merge_groups


def _pack_foreground_rows(
    masks: npt.NDArray[np.bool_], rows: npt.NDArray[np.int_]
) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.int64]]:
    """Pack the given masks into words, reading only the rows with foreground.

    Args:
        masks: Boolean masks of shape `(N, H, W)`.
        rows: Rows of `masks` to pack, in order.

    Returns:
        A tuple `(words, boxes)`. `words` holds one packed mask per row, as
            :func:`~supervision.detection.overlap.iou._pack_masks` returns it.
            `boxes` holds the tight `(x_min, y_min, x_max, y_max)` box of each mask
            with exclusive right and bottom edges, all zeros for an empty mask.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.overlap.nms import _pack_foreground_rows
        >>> masks = np.zeros((2, 8, 16), dtype=bool)
        >>> masks[1, 2:4, 3:5] = True
        >>> words, boxes = _pack_foreground_rows(masks, np.arange(2))
        >>> words.shape, boxes.tolist()
        ((2, 2), [[0, 0, 0, 0], [3, 2, 5, 4]])

        ```
    """
    height, width = masks.shape[1:]
    words = np.zeros((len(rows), -(-height * width // 64)), dtype=np.uint64)
    packed_bytes = words.view(np.uint8)
    boxes = np.zeros((len(rows), 4), dtype=np.int64)
    for index, row in enumerate(rows.tolist()):
        bounds = _true_bounds(masks[row])
        if bounds is None:
            continue
        boxes[index] = bounds
        # Start at a row whose first pixel opens a byte; every eighth row does.
        first_row = bounds[1] // 8 * 8
        packed = np.packbits(masks[row, first_row : bounds[3]])
        first_byte = first_row * width // 8
        packed_bytes[index, first_byte : first_byte + len(packed)] = packed
    return words, boxes


def _group_overlapping_packed_masks(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[np.bool_],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Internal function.

    Bit-packed equivalent of `_group_overlapping_masks` for boolean masks on
    NumPy >= 2.0. Every mask is packed once and the merge candidate stays packed,
    so each step is a popcount over words instead of a fresh float copy of the
    masks. Counts are cast to the same float dtype as `mask_iou_batch` uses, so
    the groups are identical.

    Args:
        predictions: An array of shape `(n, 5)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
            and the confidence scores.
        masks: A 3D array of binary masks corresponding to
            the predictions.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum suppression. Defaults to 0.5.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of masks (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.

    Raises:
        ValueError: If more than one mask is given and `masks` is not 3D.
    """
    if len(masks) > 1 and masks.ndim != 3:
        # The dense route validates this inside `mask_iou_batch`; keep the error.
        raise ValueError(
            f"masks must be 3D (N, H, W); got ndim={masks.ndim}. "
            "Dense masks are compared as (N, H, W) arrays."
        )

    words = _pack_masks(masks)
    count_dtype = _count_dtype(int(np.prod(masks.shape[1:])))
    areas = _count_pixels(words).astype(count_dtype)

    def start(idx: int) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.floating]]:
        """Return the packed words and area of the prediction at `idx`."""
        return words[idx : idx + 1], areas[idx : idx + 1]

    def overlap(
        order: npt.NDArray[np.int_],
        candidate: tuple[npt.NDArray[np.uint64], npt.NDArray[np.floating]],
    ) -> npt.NDArray[np.floating]:
        """Return the overlaps of the predictions at `order` with the candidate."""
        candidate_words, candidate_area = candidate
        intersection_area = _count_pixels(words[order] & candidate_words)
        return _overlap_from_areas(
            intersection_area.astype(count_dtype)[:, None],
            areas[order],
            candidate_area,
            overlap_metric,
        ).flatten()

    def union(
        candidate: tuple[npt.NDArray[np.uint64], npt.NDArray[np.floating]],
        above_idx: npt.NDArray[np.int_],
    ) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.floating]]:
        """Grow the candidate with the predictions at `above_idx`."""
        merged = candidate[0] | np.bitwise_or.reduce(
            words[above_idx], axis=0, keepdims=True
        )
        return merged, _count_pixels(merged).astype(count_dtype)

    return _greedy_merge_groups(predictions[:, 4], iou_threshold, start, overlap, union)


def _group_overlapping_cropped_masks(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[np.bool_],
    rows: npt.NDArray[np.int_],
    iou_threshold: float,
    overlap_metric: OverlapMetric,
) -> list[list[int]]:
    """Internal function.

    Equivalent of `_group_overlapping_packed_masks` for large images. Only the
    foreground rows of each mask are packed, and each step is a popcount over the rows
    of the merge candidate, for the masks whose boxes intersect its box. The masks are
    read in place. Counts and dtypes are the same, so the groups are identical.

    Args:
        predictions: An array of shape `(n, 5)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
            and the confidence scores.
        masks: A 3D array of binary masks holding those of the predictions.
        rows: Row of `masks` of each prediction, shape `(n,)`.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum suppression.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of masks (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.
    """
    height, width = masks.shape[1:]
    words, boxes = _pack_foreground_rows(masks, rows)
    count_dtype = _count_dtype(height * width)
    areas = _count_pixels(words).astype(count_dtype)

    def word_span(box: npt.NDArray[np.int64]) -> slice:
        """Return the words that hold the rows of `box`."""
        return slice(int(box[1]) * width // 64, -(-int(box[3]) * width // 64))

    def start(idx: int) -> _PackedCandidate:
        """Return the packed words, box and area of the prediction at `idx`."""
        return words[idx], boxes[idx], areas[idx : idx + 1]

    def overlap(
        order: npt.NDArray[np.int_], candidate: _PackedCandidate
    ) -> npt.NDArray[np.floating]:
        """Return the overlaps of the predictions at `order` with the candidate."""
        candidate_words, candidate_box, candidate_area = candidate
        order_boxes = boxes[order]
        near = np.flatnonzero(
            # Columns and rows start before the candidate's end.
            (order_boxes[:, :2] < candidate_box[2:]).all(axis=1)
            # Columns and rows end after the candidate's start.
            & (order_boxes[:, 2:] > candidate_box[:2]).all(axis=1)
        )
        span = word_span(candidate_box)
        intersection_area = np.zeros((len(order), 1), dtype=count_dtype)
        intersection_area[near, 0] = _count_pixels(
            words[order[near], span] & candidate_words[span]
        )
        return _overlap_from_areas(
            intersection_area, areas[order], candidate_area, overlap_metric
        ).flatten()

    def union(
        candidate: _PackedCandidate, above_idx: npt.NDArray[np.int_]
    ) -> _PackedCandidate:
        """Grow the candidate with the predictions at `above_idx`."""
        merged = candidate[0].copy()
        box = candidate[1].copy()
        for idx in above_idx[areas[above_idx] > 0]:
            span = word_span(boxes[idx])
            merged[span] |= words[idx, span]
            np.minimum(box[:2], boxes[idx, :2], out=box[:2])
            np.maximum(box[2:], boxes[idx, 2:], out=box[2:])
        area = _count_pixels(merged[None, word_span(box)]).astype(count_dtype)
        return merged, box, area

    return _greedy_merge_groups(predictions[:, 4], iou_threshold, start, overlap, union)


def mask_non_max_merge(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    iou_threshold: float = 0.5,
    *,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Perform Non-Maximum Merging (NMM) on segmentation predictions.

    Args:
        predictions: A 2D array of object detection predictions in
            the format of `(x_min, y_min, x_max, y_max, score)`
            or `(x_min, y_min, x_max, y_max, score, class)`. Shape: `(N, 5)` or
            `(N, 6)`, where N is the number of predictions.
        masks: A 3D array of binary masks corresponding to the predictions.
            Shape: `(N, H, W)`, where N is the number of predictions, and H, W are the
            dimensions of each mask.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum merging.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of masks (e.g., IoU, IoS). Keyword-only.

    Returns:
        A list of groups of prediction indices. Each inner list contains
            the indices of predictions whose masks have a positive overlap of at
            least `iou_threshold` according to the chosen `overlap_metric`, and
            should be merged or kept together as a single detection by
            non-maximum merging.

    Raises:
        ValueError: If `iou_threshold` is not within the closed range
            from `0` to `1`.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> predictions = np.array([
        ...     [0, 0, 4, 4, 0.9, 0],
        ...     [0, 0, 4, 4, 0.8, 0],
        ... ])
        >>> masks = np.zeros((2, 4, 4), dtype=bool)
        >>> masks[:, :2, :2] = True
        >>> sv.mask_non_max_merge(predictions, masks, iou_threshold=0.5)
        [[0, 1]]

        ```
    """

    _validate_iou_threshold(iou_threshold)
    if not isinstance(masks, CompactMask):
        # A masked array's reductions skip the pixels it hides; read its data instead.
        masks = np.asarray(masks)

    def group_within(global_indices: npt.NDArray[np.int_]) -> list[list[int]]:
        if isinstance(masks, CompactMask):
            return _group_overlapping_compact_masks(
                predictions[global_indices],
                cast(CompactMask, masks[global_indices]),
                iou_threshold,
                overlap_metric,
            )
        if (
            # One mask overlaps nothing.
            len(global_indices) > 1
            # The bit-packed route applies.
            and masks.ndim == 3
            and _use_packed(masks)
            # Finding the boxes pays off.
            and masks[0].size > _PACK_WHOLE_MASK_MAX_PIXELS
        ):
            return _group_overlapping_cropped_masks(
                predictions[global_indices],
                masks,
                global_indices,
                iou_threshold,
                overlap_metric,
            )
        return _group_overlapping_masks(
            predictions[global_indices],
            masks[global_indices],
            iou_threshold,
            overlap_metric,
        )

    return _non_max_merge_per_category(predictions, group_within)


def _borrow_compact_masks(
    masks: CompactMask, indices: npt.NDArray[np.int_]
) -> CompactMask:
    """Select compact masks for a caller that only reads them.

    The selection shares the run-length arrays of `masks`. Indexing `masks` with
    the same indices copies them, which doubles the storage of fragmented masks.

    Args:
        masks: The compact masks to select from.
        indices: Row indices of the masks to select, in output order.

    Returns:
        The selected masks, backed by the run-length arrays of `masks`.

    Example:
        ```pycon
        >>> dense = np.zeros((2, 4, 4), dtype=bool)
        >>> dense[0, :2, :2] = dense[1, 2:, 2:] = True
        >>> boxes = np.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=np.float32)
        >>> masks = CompactMask.from_dense(dense, boxes, image_shape=(4, 4))
        >>> borrowed = _borrow_compact_masks(masks, np.array([1]))
        >>> borrowed._rles[0] is masks._rles[1]
        True

        ```
    """
    return CompactMask(
        rles=[masks._rles[int(index)] for index in indices],
        crop_shapes=masks._crop_shapes[indices],
        offsets=masks._offsets[indices],
        image_shape=masks.image_shape,
    )


def _update_mask_candidate(
    masks: npt.NDArray[Any] | CompactMask,
    candidate: npt.NDArray[Any] | CompactMask,
    above_idx: npt.NDArray[np.int_],
) -> npt.NDArray[Any] | CompactMask:
    """Union newly matched masks into the candidate, retaining compact storage."""
    if isinstance(masks, CompactMask):
        compact_candidate = cast(CompactMask, candidate)
        matched = _borrow_compact_masks(masks, above_idx)
        return _compact_mask_union([matched, compact_candidate])
    dense_candidate = cast(npt.NDArray[Any], candidate)
    dense_union: npt.NDArray[Any] = np.logical_or.reduce(
        np.concatenate([masks[above_idx], dense_candidate]),
        axis=0,
        keepdims=True,
    )
    return dense_union


def _greedy_nmm_via_mask_candidate(
    predictions: npt.NDArray[np.floating],
    masks: npt.NDArray[Any] | CompactMask,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Group masks by exact overlap while updating the merged candidate union."""
    return _greedy_merge_groups(
        predictions[:, 4],
        iou_threshold,
        lambda idx: masks[[idx]],
        lambda order, candidate: mask_iou_batch(
            masks[order], candidate, overlap_metric
        ).flatten(),
        lambda candidate, above_idx: _update_mask_candidate(
            masks, candidate, above_idx
        ),
    )


#: Decoded crops of masks still waiting for a group are kept between rounds while
#: they total at most this many pixels (one byte each). A crop that does not fit
#: is decoded each time it is compared.
_COMPACT_NMM_CROP_CACHE_PIXELS = 16 * 1024 * 1024

#: A group keeps its union on a dense canvas while the box around its members
#: has at most this many pixels, the limit `_compact_mask_union` sets for its own
#: canvas. A group whose box is larger, from its first mask or after growing, is
#: finished on encoded masks.
_COMPACT_NMM_CANVAS_PIXELS = 16 * 1024 * 1024

#: Relative slack of the test that skips a pair whose crop boxes share too few
#: pixels to reach the threshold. Overlaps are computed in float32 at the least,
#: whose rounding stays below 1e-6 of the value, so the test never skips a pair
#: that the exact comparison would merge.
_COMPACT_NMM_BOUND_SLACK = 1e-5


class _CropCache:
    """Decoded crops of compact masks, kept while they fit a pixel budget.

    Non-maximum merging compares the crop of a mask in several rounds. A crop is
    decoded on first use and kept while the kept crops total at most `limit`
    pixels, one byte each. A crop that does not fit is decoded on every use.

    Example:
        ```pycon
        >>> dense = np.zeros((2, 4, 4), dtype=bool)
        >>> dense[0, :2, :2] = dense[1, 1:, 1:] = True
        >>> boxes = np.array([[0, 0, 1, 1], [1, 1, 3, 3]], dtype=np.float32)
        >>> masks = CompactMask.from_dense(dense, boxes, image_shape=(4, 4))
        >>> cache = _CropCache(masks, limit=4)
        >>> cache.borrow(0) is cache.borrow(0)
        True
        >>> cache.borrow(1) is cache.borrow(1)
        False
        >>> cache.take(0).shape, cache.pixels
        ((2, 2), 0)

        ```
    """

    def __init__(self, masks: CompactMask, limit: int) -> None:
        """Start with no crop kept.

        Args:
            masks: The compact masks whose crops are decoded.
            limit: Most pixels the kept crops may total.
        """
        self.masks = masks
        self.limit = limit
        self.crops: dict[int, npt.NDArray[np.bool_]] = {}
        self.pixels = 0

    def borrow(self, index: int) -> npt.NDArray[np.bool_]:
        """Return the crop of a mask that may be compared again, keeping it.

        Args:
            index: Row of the mask.

        Returns:
            The decoded crop, shared with the cache when it fits the budget.
        """
        crop = self.crops.get(index)
        if crop is None:
            crop = self.masks.crop(index)
            if self.pixels + crop.size <= self.limit:
                self.crops[index] = crop
                self.pixels += crop.size
        return crop

    def take(self, index: int) -> npt.NDArray[np.bool_]:
        """Hand over the crop of a mask that will not be compared again.

        Args:
            index: Row of the mask.

        Returns:
            The decoded crop, no longer kept by the cache.
        """
        crop = self.crops.pop(index, None)
        if crop is None:
            return self.masks.crop(index)
        self.pixels -= crop.size
        return crop

    def drop(self, index: int) -> None:
        """Forget the kept crop of a mask that will not be compared again.

        Args:
            index: Row of the mask.
        """
        crop = self.crops.pop(index, None)
        if crop is not None:
            self.pixels -= crop.size


def _ranks_near_box(
    joinable: npt.NDArray[np.bool_],
    edges: tuple[npt.NDArray[np.int32], ...],
    limit: int,
    box: tuple[int, int, int, int],
) -> list[int]:
    """Return the joinable ranks below `limit` whose crop box meets `box`.

    Args:
        joinable: For each mask, by rank, whether it can still join a group.
        edges: The left, top, right and bottom edges of the crop boxes, inclusive,
            one array each, by rank.
        limit: Only ranks below this one are considered.
        box: `(left, top, right, bottom)` of the box to meet, inclusive.

    Returns:
        The ranks found, in ascending order.

    Example:
        ```pycon
        >>> lefts = tops = np.array([0, 5, 2])
        >>> rights = bottoms = np.array([3, 8, 6])
        >>> edges = (lefts, tops, rights, bottoms)
        >>> joinable = np.array([True, True, True])
        >>> _ranks_near_box(joinable, edges, 3, (3, 3, 4, 4))
        [0, 2]
        >>> _ranks_near_box(joinable, edges, 2, (3, 3, 4, 4))
        [0]

        ```
    """
    lefts, tops, rights, bottoms = edges
    left, top, right, bottom = box
    # For each rank below `limit`: can it join, and does its crop box share a pixel
    # with `box`? Edges are inclusive, so boxes that only touch share one.
    near: list[int] = (
        (
            # A mask that has a group or an empty crop cannot join.
            joinable[:limit]
            # Columns: two ranges overlap when each starts no later than the other ends.
            & (lefts[:limit] <= right)
            & (rights[:limit] >= left)
            # Rows: the same test.
            & (tops[:limit] <= bottom)
            & (bottoms[:limit] >= top)
        )
        .nonzero()[0]
        .tolist()
    )
    return near


def _grow_group_on_encoded_masks(
    masks: CompactMask,
    order: npt.NDArray[np.intp],
    rank: int,
    group: list[int],
    grouped: npt.NDArray[np.bool_],
    joinable: npt.NDArray[np.bool_],
    edges: tuple[npt.NDArray[np.int32], ...],
    iou_threshold: float,
    overlap_metric: OverlapMetric,
) -> None:
    """Finish a merge group on encoded masks, without a dense canvas.

    Runs the remaining rounds of
    :func:`~supervision.detection.overlap.nms._group_overlapping_compact_masks`
    for a group whose box is over the canvas limit. The union of the group stays
    a compact mask, and each round compares it with the remaining masks near it.
    `group`, `grouped` and `joinable` are updated in place.

    Args:
        masks: The compact masks of the predictions.
        order: Mask index for each rank, lowest score first.
        rank: Rank of the best mask of the group; only lower ranks can join.
        group: Mask indices already in the group, the best mask first.
        grouped: For each rank, whether the mask has a group.
        joinable: For each rank, whether the mask can still join a group.
        edges: The left, top, right and bottom edges of the crop boxes, inclusive,
            one array each, by rank.
        iou_threshold: Minimum overlap for a mask to join the group.
        overlap_metric: Metric used to compute the overlap.

    Example:
        ```pycon
        >>> dense = np.zeros((3, 4, 8), dtype=bool)
        >>> dense[0, :, 0:4] = dense[1, :, 2:6] = dense[2, :, 5:8] = True
        >>> boxes = np.array([[0, 0, 3, 3], [2, 0, 5, 3], [5, 0, 7, 3]], dtype=float)
        >>> masks = CompactMask.from_dense(dense, boxes, image_shape=(4, 8))
        >>> order = np.array([2, 1, 0])
        >>> edges = tuple(masks.bbox_xyxy[order].T)
        >>> group, grouped, joinable = [0], np.zeros(3, bool), np.ones(3, bool)
        >>> _grow_group_on_encoded_masks(
        ...     masks, order, 2, group, grouped, joinable, edges, 0.1, OverlapMetric.IOU
        ... )
        >>> group
        [0, 1, 2]

        ```
    """
    candidate = _compact_mask_union(
        [_borrow_compact_masks(masks, np.array(group, dtype=np.intp))]
    )
    while True:
        left, top, right, bottom = candidate.bbox_xyxy[0].tolist()
        ranks = np.array(
            _ranks_near_box(joinable, edges, rank, (left, top, right, bottom)),
            dtype=np.intp,
        )
        # No mask is left near the union: the group is complete.
        if len(ranks) == 0:
            break
        overlaps = mask_iou_batch(
            _borrow_compact_masks(masks, order[ranks]), candidate, overlap_metric
        )[:, 0]
        matched = _is_mergeable_overlap(overlaps, iou_threshold)
        # None of them reaches the threshold: the group is complete.
        if not matched.any():
            break
        joined = ranks[matched]
        group.extend(order[joined][::-1].tolist())
        grouped[joined] = True
        joinable[joined] = False
        candidate = cast(
            CompactMask, _update_mask_candidate(masks, candidate, order[joined])
        )


def _mergeable_window(
    box: Sequence[int],
    pixels: int,
    other_box: Sequence[int],
    other_pixels: int,
    needed: float,
    is_iou: bool,
) -> tuple[int, int, int, int] | None:
    """Return the window two masks share, unless they cannot reach the threshold.

    The test reads only the crop boxes and the pixel counts, so a pair it rules out
    is never decoded. Two masks share at most the window of their boxes and at most
    the smaller of the two, which bounds their overlap from above.

    Args:
        box: `(left, top, right, bottom)` of the first mask, inclusive.
        pixels: Number of pixels of the first mask.
        other_box: The same edges of the second mask. The two boxes must share a
            pixel, as the ranks from
            :func:`~supervision.detection.overlap.nms._ranks_near_box` do.
        other_pixels: Number of pixels of the second mask.
        needed: Overlap below which the pair is ruled out.
        is_iou: True to bound the IoU, False to bound the IoS.

    Returns:
        `(x_start, x_stop, y_start, y_stop)` of the shared window in image
        coordinates, stops exclusive, or None when the pair is ruled out.

    Example:
        ```pycon
        >>> _mergeable_window((0, 0, 9, 9), 100, (5, 5, 14, 14), 100, 0.1, True)
        (5, 10, 5, 10)
        >>> _mergeable_window((0, 0, 9, 9), 100, (5, 5, 14, 14), 100, 0.5, True) is None
        True

        ```
    """
    left, top, right, bottom = box
    other_left, other_top, other_right, other_bottom = other_box
    # The window the two boxes share. Edges are inclusive, stops exclusive.
    x_start = max(other_left, left)
    x_stop = min(other_right, right) + 1
    y_start = max(other_top, top)
    y_stop = min(other_bottom, bottom) + 1
    # The most pixels the two can share: the window, or the smaller mask.
    most = min((x_stop - x_start) * (y_stop - y_start), other_pixels, pixels)
    # The least the overlap can be divided by when they share `most`.
    whole = (
        # IoU divides by the union of the two.
        other_pixels + pixels - most
        if is_iou
        # IoS divides by the smaller mask.
        else min(other_pixels, pixels)
    )
    # `most / whole` is the highest overlap the pair can have.
    if most <= 0 or most < needed * whole:
        return None
    return x_start, x_stop, y_start, y_stop


def _group_overlapping_compact_masks(
    predictions: npt.NDArray[np.floating],
    masks: CompactMask,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
) -> list[list[int]]:
    """Internal function.

    Greedy non-maximum merging for
    :class:`~supervision.detection.shapes.compact_mask.CompactMask`. The groups
    equal those of
    :func:`~supervision.detection.overlap.nms._greedy_nmm_via_mask_candidate`:
    the best remaining mask absorbs, round after round, every remaining mask
    whose overlap with the growing union of the group reaches the threshold.

    Only work that cannot change the answer is skipped. Areas and crop boxes are
    read once for all masks. A mask whose crop box does not touch the box of the
    group shares no pixel with it, and one whose shared window is too small could
    not reach the threshold even if every pixel of the window were common, so
    neither is decoded. The union of the group is one dense canvas over the boxes
    of its members, built when a remaining mask has to be compared with it, and
    a :class:`~supervision.detection.overlap.nms._CropCache` decodes each crop
    once while the decoded crops fit
    :data:`~supervision.detection.overlap.nms._COMPACT_NMM_CROP_CACHE_PIXELS`.
    A group whose box has more pixels than
    :data:`~supervision.detection.overlap.nms._COMPACT_NMM_CANVAS_PIXELS` is
    finished by
    :func:`~supervision.detection.overlap.nms._grow_group_on_encoded_masks`
    instead.

    Args:
        predictions: An array of shape `(n, 5)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
            and the confidence scores.
        masks: The `n` compact masks of the predictions.
        iou_threshold: Minimum overlap, in the closed range from 0 to 1, for a
            mask to join a group.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of masks (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.

    Example:
        ```pycon
        >>> dense = np.zeros((3, 8, 8), dtype=bool)
        >>> dense[0, 0:4, 0:4] = dense[1, 0:4, 1:5] = dense[2, 5:8, 5:8] = True
        >>> boxes = np.array([[0, 0, 3, 3], [1, 0, 4, 3], [5, 5, 7, 7]], dtype=float)
        >>> masks = CompactMask.from_dense(dense, boxes, image_shape=(8, 8))
        >>> predictions = np.column_stack([boxes, [0.9, 0.8, 0.7]])
        >>> _group_overlapping_compact_masks(predictions, masks, iou_threshold=0.5)
        [[0, 1], [2]]

        ```
    """
    order = np.asarray(predictions[:, 4].argsort())
    count = len(order)
    if count < 2:
        return [[int(index)] for index in order]
    overlap_metric = OverlapMetric.from_value(overlap_metric)
    is_iou = overlap_metric == OverlapMetric.IOU

    # Rows are in score order, lowest first: row `rank` is mask `order[rank]`.
    # The same count precision as `compact_mask_iou_batch` keeps overlaps equal.
    count_dtype = _count_dtype(masks.image_shape[0] * masks.image_shape[1])
    pixel_counts = masks.area[order]
    areas = pixel_counts.astype(count_dtype)
    area_rows: list[int] = pixel_counts.tolist()
    boxes = masks.bbox_xyxy[order]
    box_rows: list[list[int]] = boxes.tolist()
    edges = tuple(np.ascontiguousarray(boxes[:, column]) for column in range(4))
    lefts, tops, rights, bottoms = edges
    # A mask can join a group while it has none and its crop is not empty.
    joinable = (lefts <= rights) & (tops <= bottoms)
    grouped = np.zeros(count, dtype=bool)
    indices: list[int] = order.tolist()
    cache = _CropCache(masks, _COMPACT_NMM_CROP_CACHE_PIXELS)
    # A positive overlap below this cannot reach the threshold after rounding.
    needed = float(iou_threshold) * (1.0 - _COMPACT_NMM_BOUND_SLACK)

    merge_groups: list[list[int]] = []
    for rank in range(count - 1, -1, -1):
        if grouped[rank]:
            continue
        group = [indices[rank]]
        merge_groups.append(group)
        left, top, right, bottom = box_rows[rank]
        # The masks the best mask is compared with in the first round.
        near = (
            _ranks_near_box(joinable, edges, rank, (left, top, right, bottom))
            # A best mask with an empty crop overlaps nothing and stays alone.
            if joinable[rank]
            else []
        )
        # The canvas holds the union of the group over `left..right`, `top..bottom`;
        # for the first round it is the crop of the best mask, decoded when needed.
        canvas: npt.NDArray[np.bool_] | None = None
        candidate_pixels = area_rows[rank]
        candidate_area = areas[rank : rank + 1]
        while near:
            compared: list[int] = []
            pixels: list[int] = []
            box = (left, top, right, bottom)
            for other in near:
                other_box = box_rows[other]
                window = _mergeable_window(
                    box, candidate_pixels, other_box, area_rows[other], needed, is_iou
                )
                # The pair cannot reach the threshold: skip it without decoding.
                if window is None:
                    continue
                x_start, x_stop, y_start, y_stop = window
                other_left, other_top = other_box[0], other_box[1]
                if canvas is None:
                    canvas = cache.take(indices[rank])
                compared.append(other)
                # Count the pixels common to both inside the window. Each array is
                # indexed from the top-left corner of its own box.
                pixels.append(
                    int(
                        np.count_nonzero(
                            cache.borrow(indices[other])[
                                y_start - other_top : y_stop - other_top,
                                x_start - other_left : x_stop - other_left,
                            ]
                            & canvas[
                                y_start - top : y_stop - top,
                                x_start - left : x_stop - left,
                            ]
                        )
                    )
                )
            if not compared:
                break
            ranks = np.array(compared, dtype=np.intp)
            overlaps = _overlap_from_areas(
                np.array(pixels, dtype=np.int64).astype(count_dtype)[:, None],
                areas[ranks],
                candidate_area,
                overlap_metric,
                binary_counts=True,
            )[:, 0]
            matched = _is_mergeable_overlap(overlaps, iou_threshold)
            if not matched.any():
                break
            joined = ranks[matched]
            members: list[int] = joined.tolist()
            group.extend(order[joined][::-1].tolist())
            grouped[joined] = True
            joinable[joined] = False

            grown = (
                min(left, int(lefts[joined].min())),
                min(top, int(tops[joined].min())),
                max(right, int(rights[joined].max())),
                max(bottom, int(bottoms[joined].max())),
            )
            near = _ranks_near_box(joinable, edges, rank, grown)
            if not near:
                # Nothing is left to compare with the union, so it is not built.
                for member in members:
                    cache.drop(indices[member])
                break
            # The limit holds for the box of the best mask too, not only once it grows.
            grown_pixels = (grown[3] - grown[1] + 1) * (grown[2] - grown[0] + 1)
            if grown_pixels > _COMPACT_NMM_CANVAS_PIXELS:
                for member in members:
                    cache.drop(indices[member])
                canvas = None
                _grow_group_on_encoded_masks(
                    masks=masks,
                    order=order,
                    rank=rank,
                    group=group,
                    grouped=grouped,
                    joinable=joinable,
                    edges=edges,
                    iou_threshold=iou_threshold,
                    overlap_metric=overlap_metric,
                )
                break
            assert canvas is not None
            if grown != (left, top, right, bottom):
                wider = np.zeros(
                    (grown[3] - grown[1] + 1, grown[2] - grown[0] + 1),
                    dtype=bool,
                    order="F",
                )
                wider[
                    top - grown[1] : bottom - grown[1] + 1,
                    left - grown[0] : right - grown[0] + 1,
                ] = canvas
                canvas = wider
                left, top, right, bottom = grown
            for member in members:
                member_left, member_top, member_right, member_bottom = box_rows[member]
                canvas[
                    member_top - top : member_bottom - top + 1,
                    member_left - left : member_right - left + 1,
                ] |= cache.take(indices[member])
            candidate_pixels = int(np.count_nonzero(canvas))
            candidate_area = np.array([candidate_pixels]).astype(count_dtype)
        cache.drop(indices[rank])
    return merge_groups


def _non_max_merge_by_categories(
    scores: npt.NDArray[np.number],
    categories: npt.NDArray[np.number] | None,
    group_within: Callable[[npt.NDArray[np.int_]], list[list[int]]],
) -> list[list[int]]:
    """Map NMM groups from local to global indices after checking for NaN scores."""
    _warn_on_nan_confidence(scores)
    if categories is None:
        global_indices = np.arange(len(scores), dtype=int)
        return [
            global_indices[group].tolist() for group in group_within(global_indices)
        ]

    merge_groups: list[list[int]] = []
    for category_id in np.unique(categories):
        curr_indices = np.where(categories == category_id)[0]
        for local_group in group_within(curr_indices):
            merge_groups.append(curr_indices[local_group].tolist())

    for merge_group in merge_groups:
        if len(merge_group) == 0:
            raise ValueError(
                f"Empty group detected when non-max-merging detections: {merge_groups}"
            )
    return merge_groups


def _non_max_merge_per_category(
    predictions: npt.NDArray[np.floating],
    group_within: Callable[[npt.NDArray[np.int_]], list[list[int]]],
) -> list[list[int]]:
    """Dispatch NMM grouping per class, then translate local indices back to the global
    row positions of ``predictions``.

    ``group_within(global_indices)`` must return merge groups expressed in terms of
    *positions inside `global_indices`*, not absolute row positions. When
    ``predictions`` has no class column, a single pass over all rows is performed
    instead of per-category iteration.
    """
    categories = None if predictions.shape[1] == 5 else predictions[:, 5]
    return _non_max_merge_by_categories(predictions[:, 4], categories, group_within)


def _group_overlapping_box_arrays(
    boxes: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Apply greedy non-maximum merging directly on box and score arrays."""
    merge_groups: list[list[int]] = []
    # Array subclasses may expose a logical length unrelated to their row count.
    order = np.asarray(scores.argsort())[::-1]
    # Speculative pairs can have tiny intersections that greedy selection skips.
    # Only evaluate necessary pairs when the caller observes underflow.
    max_rows = 32 if np.geterr()["under"] == "ignore" else 1
    # A speculative self-comparison can overflow even when all distinct pairs
    # fit. Two box areas are bounded by eight times the largest coordinate squared.
    # For coordinates large enough to overflow, compare one winner at a time.
    if (
        # More than two boxes; with two, the block is one row, so batching is moot.
        len(order) > 2
        # Float or complex coordinates of 8+ bytes; others are far below overflow.
        and boxes.dtype.kind in ("f", "c")
        and boxes.itemsize >= 8
        # Match the real coordinates used by box_iou_batch after its float64 cast.
        and np.any(np.abs(np.asarray(boxes).real) > _MAX_AREA_SUM_COORDINATE)
    ):
        max_rows = 1
    # Try one winner before batching a large set of possible duplicates.
    rows = 1 if len(order) > max_rows else max_rows
    while len(order) > 1:
        # Cap temporary storage at about 16K pairs, or one row for larger inputs.
        block = min(rows, len(order) - 1, max(1, 16384 // len(order)))
        ordered_boxes = boxes[order]
        overlaps = box_iou_batch(
            ordered_boxes[:block], ordered_boxes[1:], overlap_metric
        )
        matches = _is_mergeable_overlap(overlaps, iou_threshold)
        remaining = np.ones(len(order), dtype=bool)
        candidates = order[1:]
        active = remaining[1:]
        for row in range(block):
            if not remaining[row]:
                continue
            # A consumed box cannot start a group or join a second winner.
            remaining[row] = False
            members = matches[row] & active
            merge_groups.append([int(order[row]), *candidates[members].tolist()])
            active[members] = False
        order = order[remaining]
        rows = 1 if len(order) <= len(remaining) // 2 else max_rows
    if len(order):
        merge_groups.append([int(order[0])])
    return merge_groups


def _group_overlapping_boxes(
    predictions: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Apply greedy version of non-maximum merging to avoid detecting too many
    overlapping bounding boxes for a given object.

    Args:
        predictions: An array of shape `(n, 5)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
            and the confidence scores.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum suppression. Defaults to 0.5.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of boxes (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged.
            Each group may have 1 or more elements.
    """
    return _group_overlapping_box_arrays(
        boxes=predictions[:, :4],
        scores=predictions[:, 4],
        iou_threshold=iou_threshold,
        overlap_metric=overlap_metric,
    )


def _box_non_max_merge_from_arrays(
    boxes: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    categories: npt.NDArray[np.number] | None,
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Perform greedy NMM per category directly on box, score, and category arrays."""
    _validate_iou_threshold(iou_threshold)

    def group_within(global_indices: npt.NDArray[np.int_]) -> list[list[int]]:
        return _group_overlapping_box_arrays(
            boxes=boxes[global_indices],
            scores=scores[global_indices],
            iou_threshold=iou_threshold,
            overlap_metric=overlap_metric,
        )

    return _non_max_merge_by_categories(scores, categories, group_within)


def box_non_max_merge(
    predictions: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Apply greedy version of non-maximum merging per category to avoid detecting too
    many overlapping bounding boxes for a given object.

    Args:
        predictions: An array of shape `(n, 5)` or `(n, 6)`
            containing the bounding boxes coordinates in format `[x1, y1, x2, y2]`,
            the confidence scores and class_ids. Omit class_id column to allow
            detections of different classes to be merged.
        iou_threshold: The intersection-over-union threshold
            to use for non-maximum suppression. Defaults to 0.5.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of boxes (e.g., IoU, IoS).

    Returns:
        list[list[int]]: Groups of prediction indices be merged.
            Each group may have 1 or more elements.

    Raises:
        ValueError: If `iou_threshold` is not within the closed range
            from `0` to `1`.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> predictions = np.array([
        ...     [0, 0, 4, 4, 0.9, 0],
        ...     [0, 0, 4, 4, 0.8, 0],
        ... ])
        >>> sv.box_non_max_merge(predictions, iou_threshold=0.5)
        [[0, 1]]

        ```
    """
    categories = predictions[:, 5] if predictions.shape[1] > 5 else None
    return _box_non_max_merge_from_arrays(
        boxes=predictions[:, :4],
        scores=predictions[:, 4],
        categories=categories,
        iou_threshold=iou_threshold,
        overlap_metric=overlap_metric,
    )


@deprecated(  # type: ignore[untyped-decorator]
    target=_box_weighted_box_fusion,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(xyxy=..., confidence=..., class_id=...)"
            ".with_fusion(threshold=..., overlap_metric=..., num_models=...)`"
        )
    },
)
def box_weighted_box_fusion(
    predictions: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
    num_models: int | None = None,
) -> npt.NDArray[np.floating]:
    """Fuse overlapping object detection predictions with Weighted Box Fusion."""
    return void(  # type: ignore[no-any-return]
        predictions, iou_threshold, overlap_metric, num_models
    )


def _validate_oriented_nms_inputs(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
) -> None:
    """Check that predictions and oriented boxes have valid, matching shapes."""
    for name, arr in (("predictions", predictions), ("oriented_boxes", oriented_boxes)):
        if name == "predictions":
            if arr.ndim != 2 or arr.shape[1] not in (5, 6):
                raise ValueError(
                    f"`{name}` has shape {arr.shape}; expected (N, 5) or (N, 6)."
                )
            continue
        if arr.ndim == 3 and arr.shape[1:] != (4, 2):
            raise ValueError(
                f"`{name}` has shape {arr.shape}; expected (N, 4, 2) "
                f"— each box must have exactly 4 corners with (x, y) coordinates."
            )
        elif arr.ndim == 2 and arr.shape[1] != 8:
            raise ValueError(
                f"`{name}` has shape {arr.shape}; expected (N, 8) for flat "
                f"YOLO format or (N, 4, 2) for corner format."
            )
        elif arr.ndim not in (2, 3):
            raise ValueError(
                f"`{name}` must be 2-D (N, 8) or 3-D (N, 4, 2), got shape {arr.shape}."
            )
    if len(predictions) != len(oriented_boxes):
        raise ValueError(
            f"`predictions` and `oriented_boxes` must have the same length, "
            f"got {len(predictions)} and {len(oriented_boxes)}."
        )


def _oriented_box_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform NMS on oriented bounding box predictions and return a keep mask.

    Overlap is computed on the four corners of each box. The behaviour of the
    deprecated public
    :func:`~supervision.detection.overlap.nms.oriented_box_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`; only the
            score and optional class are read.
        oriented_boxes: Corners of each box, shape `(N, 4, 2)`, aligned with
            `predictions`.
        iou_threshold: Overlap above which a lower-scoring box is suppressed.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        A boolean array, `True` for each prediction that survives.
    """
    _validate_iou_threshold(iou_threshold)
    _validate_oriented_nms_inputs(predictions, oriented_boxes)
    sort_index, _, categories = _prepare_predictions_for_nms(predictions)
    oriented_boxes = oriented_boxes[sort_index]
    # same object intentional — triggers upper-triangle optimization
    ious = oriented_box_iou_batch(oriented_boxes, oriented_boxes, overlap_metric)
    keep = _nms_loop_from_iou_matrix(ious, categories, iou_threshold)
    result: npt.NDArray[np.bool_] = keep[sort_index.argsort()]
    return result


@deprecated(  # type: ignore[untyped-decorator]
    target=_oriented_box_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(..., data={'xyxyxyxy': corners}).with_nms("
            "threshold=..., overlap_metric=..., overlap_on='box')`",
            _KEEP_INDICES_NOTE,
        )
    },
)
def oriented_box_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.bool_]:
    """Perform Non-Maximum Suppression on oriented bounding box predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(  # type: ignore[no-any-return]
        predictions, oriented_boxes, iou_threshold, overlap_metric
    )


def _oriented_box_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft-NMS on oriented bounding box predictions.

    Overlap is computed on the four corners of each box. The behaviour of the
    deprecated public
    :func:`~supervision.detection.overlap.nms.oriented_box_soft_non_max_suppression`.

    Args:
        predictions: Rows `(x_min, y_min, x_max, y_max, score[, class])`; only the
            score and optional class are read.
        oriented_boxes: Corners of each box, shape `(N, 4, 2)`, aligned with
            `predictions`.
        sigma: Strength of the confidence decay; must be greater than `0`.
        overlap_metric: Metric used to compute the overlap.

    Returns:
        The decayed confidence scores, in the order of `predictions`.
    """
    _validate_sigma(sigma)
    _validate_oriented_nms_inputs(predictions, oriented_boxes)
    sort_index, predictions, categories = _prepare_predictions_for_nms(predictions)
    oriented_boxes = oriented_boxes[sort_index]
    ious = oriented_box_iou_batch(oriented_boxes, oriented_boxes, overlap_metric)
    decayed = _soft_nms_decay_from_iou_matrix(
        ious, categories, predictions[:, 4], sigma
    )
    result_scores: npt.NDArray[np.floating] = decayed[sort_index.argsort()]
    return result_scores


@deprecated(  # type: ignore[untyped-decorator]
    target=_oriented_box_soft_non_max_suppression,
    **_ARRAY_KERNEL_DEPRECATED_DETAILS,
    **{
        _DEPRECATION_TEMPLATE_KEYWORD: _array_kernel_deprecation(
            "`sv.Detections(..., data={'xyxyxyxy': corners}).with_soft_nms("
            "sigma=..., overlap_metric=..., overlap_on='box')`"
        )
    },
)
def oriented_box_soft_non_max_suppression(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    sigma: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> npt.NDArray[np.floating]:
    """Perform Soft Non-Maximum Suppression on oriented bounding box predictions.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.
    """
    return void(  # type: ignore[no-any-return]
        predictions, oriented_boxes, sigma, overlap_metric
    )


def _group_overlapping_oriented_boxes(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Greedy non-maximum merging on oriented boxes.

    Mirrors
    :func:`~supervision.detection.overlap.nms._group_overlapping_boxes`
    but uses :func:`~supervision.detection.overlap.iou.oriented_box_iou_batch`.
    """
    merge_groups: list[list[int]] = []
    scores = predictions[:, 4]
    order = scores.argsort()
    while len(order) > 0:
        idx = int(order[-1])
        order = order[:-1]
        if len(order) == 0:
            merge_groups.append([idx])
            break
        ious = oriented_box_iou_batch(
            oriented_boxes[order],
            oriented_boxes[idx][None, ...],
            overlap_metric,
        ).flatten()
        above_threshold = _is_mergeable_overlap(ious, iou_threshold)
        merge_group = [idx, *np.flip(order[above_threshold]).tolist()]
        merge_groups.append(merge_group)
        order = order[~above_threshold]
    return merge_groups


def oriented_box_non_max_merge(
    predictions: npt.NDArray[np.floating],
    oriented_boxes: npt.NDArray[np.floating],
    iou_threshold: float = 0.5,
    overlap_metric: OverlapMetric = OverlapMetric.IOU,
) -> list[list[int]]:
    """Perform Non-Maximum Merging on oriented bounding box predictions, grouped per
    category.

    Mirrors :func:`~supervision.detection.overlap.nms.box_non_max_merge`
    but uses oriented-box IoU, so groups of rotated detections sharing the same
    body — rather than the same
    axis-aligned bounding box — are merged.

    Args:
        predictions: An array of shape ``(n, 5)`` or ``(n, 6)`` containing
            the axis-aligned coordinates ``[x1, y1, x2, y2]``, confidence
            scores, and optionally class ids. Only the score and optional
            class are used by the grouping logic; overlap is computed on
            ``oriented_boxes``.
        oriented_boxes: Array of shape ``(N, 4, 2)`` containing the four
            ``(x, y)`` corners of each oriented box.
        iou_threshold: The intersection-over-union threshold to use for
            non-maximum merging.
        overlap_metric: Metric used to compute the degree of overlap
            between pairs of oriented boxes (e.g., IoU, IoS).

    Returns:
        Groups of prediction indices to be merged. Each group may have 1
            or more elements.

    Raises:
        ValueError: If ``iou_threshold`` is not within the closed range
            from 0 to 1.
        ValueError: If ``predictions`` and ``oriented_boxes`` have
            mismatched lengths.
        ValueError: If ``predictions`` or ``oriented_boxes`` has an invalid shape.

    Warns:
        SupervisionWarnings: If any confidence score is NaN. Passing NaN scores
            is deprecated in `0.33.0` and will raise `ValueError` from
            `0.36.0`. Remove or replace NaN scores.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> oriented_boxes = np.array([
        ...     [[10, 10], [50, 10], [50, 30], [10, 30]],
        ...     [[11, 11], [51, 11], [51, 31], [11, 31]],
        ... ], dtype=np.float32)
        >>> predictions = np.array([
        ...     [10, 10, 50, 30, 0.9, 0],
        ...     [11, 11, 51, 31, 0.8, 0],
        ... ], dtype=np.float32)
        >>> groups = sv.oriented_box_non_max_merge(
        ...     predictions=predictions,
        ...     oriented_boxes=oriented_boxes,
        ...     iou_threshold=0.5,
        ... )
        >>> len(groups)
        1

        ```
    """
    for name, arr in (("predictions", predictions), ("oriented_boxes", oriented_boxes)):
        if name == "predictions":
            if arr.ndim != 2 or arr.shape[1] not in (5, 6):
                raise ValueError(
                    f"`{name}` has shape {arr.shape}; expected (N, 5) or (N, 6)."
                )
            continue
        if arr.ndim == 3 and arr.shape[1:] != (4, 2):
            raise ValueError(
                f"`{name}` has shape {arr.shape}; expected (N, 4, 2) "
                f"— each box must have exactly 4 corners with (x, y) coordinates."
            )
        elif arr.ndim == 2 and arr.shape[1] != 8:
            raise ValueError(
                f"`{name}` has shape {arr.shape}; expected (N, 8) for flat "
                f"YOLO format or (N, 4, 2) for corner format."
            )
        elif arr.ndim not in (2, 3):
            raise ValueError(
                f"`{name}` must be 2-D (N, 8) or 3-D (N, 4, 2), got shape {arr.shape}."
            )
    if len(predictions) != len(oriented_boxes):
        raise ValueError(
            f"`predictions` and `oriented_boxes` must have the same length, "
            f"got {len(predictions)} and {len(oriented_boxes)}."
        )
    _validate_iou_threshold(iou_threshold)

    def group_within(global_indices: npt.NDArray[np.int_]) -> list[list[int]]:
        return _group_overlapping_oriented_boxes(
            predictions[global_indices],
            oriented_boxes[global_indices],
            iou_threshold,
            overlap_metric,
        )

    return _non_max_merge_per_category(predictions, group_within)
