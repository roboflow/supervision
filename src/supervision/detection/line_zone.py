"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.zones import line_zone as _target
from supervision.detection.zones.line_zone import (
    TEXT_MARGIN,
    LineZone,
    LineZoneAnnotator,
    LineZoneAnnotatorMulticlass,
    cross_product,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "TEXT_MARGIN",
    "LineZone",
    "LineZoneAnnotator",
    "LineZoneAnnotatorMulticlass",
    "cross_product",
]

deprecated_module(
    __name__,
    target=_target,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
)
