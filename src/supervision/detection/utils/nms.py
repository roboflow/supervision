"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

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
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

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

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from "
        "`supervision.detection.overlap.nms` instead."
    ),
)
