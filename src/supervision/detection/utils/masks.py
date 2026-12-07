"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.shapes.masks import (
    calculate_masks_centroids,
    contains_holes,
    contains_multiple_segments,
    count_mask_pixels,
    filter_segments_by_distance,
    mask_to_roi,
    move_masks,
    resize_masks,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "calculate_masks_centroids",
    "contains_holes",
    "contains_multiple_segments",
    "count_mask_pixels",
    "filter_segments_by_distance",
    "mask_to_roi",
    "move_masks",
    "resize_masks",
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
        "`supervision.detection.shapes.masks` instead."
    ),
)
