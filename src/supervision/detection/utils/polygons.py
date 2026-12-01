"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.shapes.polygons import (
        approximate_polygon,
        filter_polygons_by_area,
        merge_multi_segment,
    )

__all__ = [
    "approximate_polygon",
    "filter_polygons_by_area",
    "merge_multi_segment",
]

moved_module(
    __name__,
    {"supervision.detection.shapes.polygons": __all__},
)
