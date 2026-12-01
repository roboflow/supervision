"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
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

moved_module(
    __name__,
    {"supervision.detection.overlap.iou": __all__},
)
