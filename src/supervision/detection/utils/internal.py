"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection._data import (
        get_data_item,
        is_data_equal,
        is_metadata_equal,
        merge_data,
        merge_metadata,
        merge_metadata_lenient,
        metadata_values_equal,
    )
    from supervision.detection.inference.adapters import (
        decode_semantic_label_map,
        extract_ultralytics_masks,
        extract_ultralytics_semantic_masks,
        process_roboflow_result,
        process_semantic_segmentation,
        read_semantic_result,
    )
    from supervision.detection.zones.line_zone import (
        cross_product,
    )

__all__ = [
    "cross_product",
    "decode_semantic_label_map",
    "extract_ultralytics_masks",
    "extract_ultralytics_semantic_masks",
    "get_data_item",
    "is_data_equal",
    "is_metadata_equal",
    "merge_data",
    "merge_metadata",
    "merge_metadata_lenient",
    "metadata_values_equal",
    "process_roboflow_result",
    "process_semantic_segmentation",
    "read_semantic_result",
]

moved_module(
    __name__,
    {
        "supervision.detection.inference.adapters": [
            "decode_semantic_label_map",
            "extract_ultralytics_masks",
            "extract_ultralytics_semantic_masks",
            "process_roboflow_result",
            "process_semantic_segmentation",
            "read_semantic_result",
        ],
        "supervision.detection._data": [
            "get_data_item",
            "is_data_equal",
            "is_metadata_equal",
            "merge_data",
            "merge_metadata",
            "merge_metadata_lenient",
            "metadata_values_equal",
        ],
        "supervision.detection.zones.line_zone": [
            "cross_product",
        ],
    },
)
