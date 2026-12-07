"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.overlap.iou import (
    OverlapFilter,
    OverlapMetric,
    OverlapOn,
    box_iou,
    box_iou_batch,
    box_iou_batch_with_jaccard,
    compact_mask_iou_batch,
    mask_iou_batch,
    oriented_box_iou_batch,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "OverlapFilter",
    "OverlapMetric",
    "OverlapOn",
    "box_iou",
    "box_iou_batch",
    "box_iou_batch_with_jaccard",
    "compact_mask_iou_batch",
    "mask_iou_batch",
    "oriented_box_iou_batch",
]

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from "
        "`supervision.detection.overlap.iou` instead."
    ),
)
