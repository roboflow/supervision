"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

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
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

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

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from "
        "`supervision.detection.shapes.boxes` instead."
    ),
)
