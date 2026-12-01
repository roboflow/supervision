"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.shapes.boxes import (
        clip_boxes,
        denormalize_boxes,
        move_boxes,
        move_oriented_boxes,
        obb_polygon_area,
        pad_boxes,
        scale_boxes,
        spread_out_boxes,
        xyxyxyxy_to_xyxy,
    )

__all__ = [
    "clip_boxes",
    "denormalize_boxes",
    "move_boxes",
    "move_oriented_boxes",
    "obb_polygon_area",
    "pad_boxes",
    "scale_boxes",
    "spread_out_boxes",
    "xyxyxyxy_to_xyxy",
]

moved_module(
    __name__,
    {"supervision.detection.shapes.boxes": __all__},
)
