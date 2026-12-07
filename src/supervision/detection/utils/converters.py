"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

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
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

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

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from "
        "`supervision.detection.shapes.converters` instead."
    ),
)
