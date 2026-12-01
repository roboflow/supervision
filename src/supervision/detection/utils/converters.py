"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.shapes.converters import (
        MIN_POLYGON_POINT_COUNT,
        CoordinateConvention,
        is_compressed_rle,
        mask_to_polygons,
        mask_to_rle,
        mask_to_xyxy,
        polygon_to_mask,
        polygon_to_xyxy,
        rle_to_mask,
        xcycwh_to_xyxy,
        xywh_to_xyxy,
        xyxy_to_mask,
        xyxy_to_polygons,
        xyxy_to_xcycarh,
        xyxy_to_xywh,
    )

__all__ = [
    "MIN_POLYGON_POINT_COUNT",
    "CoordinateConvention",
    "is_compressed_rle",
    "mask_to_polygons",
    "mask_to_rle",
    "mask_to_xyxy",
    "polygon_to_mask",
    "polygon_to_xyxy",
    "rle_to_mask",
    "xcycwh_to_xyxy",
    "xywh_to_xyxy",
    "xyxy_to_mask",
    "xyxy_to_polygons",
    "xyxy_to_xcycarh",
    "xyxy_to_xywh",
]

moved_module(
    __name__,
    {"supervision.detection.shapes.converters": __all__},
)
