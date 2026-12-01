"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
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

moved_module(
    __name__,
    {"supervision.detection.shapes.masks": __all__},
)
