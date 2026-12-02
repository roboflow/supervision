"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.utils.internal import _DEPRECATION_WARNING_STREAM
from supervision.visual.color import (
    DEFAULT_COLOR_PALETTE,
    LEGACY_COLOR_PALETTE,
    ROBOFLOW_COLOR_PALETTE,
    Color,
    ColorPalette,
    unify_to_bgr,
)

__all__ = [
    "DEFAULT_COLOR_PALETTE",
    "LEGACY_COLOR_PALETTE",
    "ROBOFLOW_COLOR_PALETTE",
    "Color",
    "ColorPalette",
    "unify_to_bgr",
]

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
)
