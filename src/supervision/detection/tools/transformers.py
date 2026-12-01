"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.inference.transformers import (
    append_class_names_to_data,
    png_string_to_segmentation_array,
    process_transformers_detection_result,
    process_transformers_v4_panoptic_segmentation_result,
    process_transformers_v4_segmentation_result,
    process_transformers_v5_panoptic_segmentation_result,
    process_transformers_v5_segmentation_result,
    process_transformers_v5_semantic_or_instance_segmentation_result,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "append_class_names_to_data",
    "png_string_to_segmentation_array",
    "process_transformers_detection_result",
    "process_transformers_v4_panoptic_segmentation_result",
    "process_transformers_v4_segmentation_result",
    "process_transformers_v5_panoptic_segmentation_result",
    "process_transformers_v5_segmentation_result",
    "process_transformers_v5_semantic_or_instance_segmentation_result",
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
        "`supervision.detection.inference.transformers` instead."
    ),
)
