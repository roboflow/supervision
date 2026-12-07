"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.draw.primitives import (
    calculate_optimal_line_thickness,
    calculate_optimal_text_scale,
    draw_filled_polygon,
    draw_filled_rectangle,
    draw_image,
    draw_line,
    draw_polygon,
    draw_rectangle,
    draw_rounded_rectangle,
    draw_text,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "calculate_optimal_line_thickness",
    "calculate_optimal_text_scale",
    "draw_filled_polygon",
    "draw_filled_rectangle",
    "draw_image",
    "draw_line",
    "draw_polygon",
    "draw_rectangle",
    "draw_rounded_rectangle",
    "draw_text",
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
        "`supervision.draw.primitives` instead."
    ),
)
