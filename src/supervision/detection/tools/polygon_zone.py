"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.zones.polygon_zone import (
        PolygonZone,
        PolygonZoneAnnotator,
    )

__all__ = [
    "PolygonZone",
    "PolygonZoneAnnotator",
]

moved_module(
    __name__,
    {"supervision.detection.zones.polygon_zone": __all__},
)
