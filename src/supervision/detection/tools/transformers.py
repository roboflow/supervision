"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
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

moved_module(
    __name__,
    {"supervision.detection.inference.transformers": __all__},
)
