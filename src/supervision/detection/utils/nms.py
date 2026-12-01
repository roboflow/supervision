"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.overlap.nms import (
        FusionBoxWeights,
        box_non_max_merge,
        box_non_max_suppression,
        box_soft_non_max_suppression,
        box_weighted_box_fusion,
        mask_non_max_merge,
        mask_non_max_suppression,
        mask_soft_non_max_suppression,
        oriented_box_non_max_merge,
        oriented_box_non_max_suppression,
        oriented_box_soft_non_max_suppression,
    )

__all__ = [
    "FusionBoxWeights",
    "box_non_max_merge",
    "box_non_max_suppression",
    "box_soft_non_max_suppression",
    "box_weighted_box_fusion",
    "mask_non_max_merge",
    "mask_non_max_suppression",
    "mask_soft_non_max_suppression",
    "oriented_box_non_max_merge",
    "oriented_box_non_max_suppression",
    "oriented_box_soft_non_max_suppression",
]

moved_module(
    __name__,
    {"supervision.detection.overlap.nms": __all__},
)
