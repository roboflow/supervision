"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.image.ops import (
    crop_image,
    get_image_resolution_wh,
    grayscale_image,
    letterbox_image,
    resize_image,
    scale_image,
    tint_image,
)
from supervision.io.image import (
    DEFAULT_IMAGE_URL_CACHE_DIR,
    ImageSink,
    load_image_from_url,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "DEFAULT_IMAGE_URL_CACHE_DIR",
    "ImageSink",
    "crop_image",
    "get_image_resolution_wh",
    "grayscale_image",
    "letterbox_image",
    "load_image_from_url",
    "resize_image",
    "scale_image",
    "tint_image",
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
        "`supervision.image.ops` or `supervision.io.image` instead."
    ),
)
