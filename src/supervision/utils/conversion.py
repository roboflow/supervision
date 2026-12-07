"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.image.conversion import (
    cv2_to_pillow,
    ensure_cv2_image_for_class_method,
    ensure_cv2_image_for_standalone_function,
    ensure_pil_image_for_class_method,
    images_to_cv2,
    pillow_to_cv2,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "cv2_to_pillow",
    "ensure_cv2_image_for_class_method",
    "ensure_cv2_image_for_standalone_function",
    "ensure_pil_image_for_class_method",
    "images_to_cv2",
    "pillow_to_cv2",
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
        "`supervision.image.conversion` instead."
    ),
)
