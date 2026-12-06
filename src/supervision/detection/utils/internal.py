"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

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
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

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

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. The merge and data helpers are internal "
        "and have no public replacement. The other names moved to "
        "`supervision.detection.inference.adapters` and "
        "`supervision.detection.zones.line_zone`."
    ),
)
