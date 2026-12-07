"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.io.file import (
    SUPERVISION_CACHE_DIR,
    NumpyJsonEncoder,
    list_files_with_extensions,
    read_json_file,
    read_txt_file,
    read_yaml_file,
    save_json_file,
    save_text_file,
    save_yaml_file,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "SUPERVISION_CACHE_DIR",
    "NumpyJsonEncoder",
    "list_files_with_extensions",
    "read_json_file",
    "read_txt_file",
    "read_yaml_file",
    "save_json_file",
    "save_text_file",
    "save_yaml_file",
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
        "`supervision.io.file` instead."
    ),
)
