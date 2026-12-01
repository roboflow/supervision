"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.zones.line_zone import (
        TEXT_MARGIN,
        LineZone,
        LineZoneAnnotator,
        LineZoneAnnotatorMulticlass,
    )

__all__ = [
    "TEXT_MARGIN",
    "LineZone",
    "LineZoneAnnotator",
    "LineZoneAnnotatorMulticlass",
]

moved_module(
    __name__,
    {"supervision.detection.zones.line_zone": __all__},
)
