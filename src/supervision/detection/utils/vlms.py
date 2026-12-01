"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.inference.vlms import (
        edit_distance,
        fuzzy_match_index,
    )

__all__ = [
    "edit_distance",
    "fuzzy_match_index",
]

moved_module(
    __name__,
    {"supervision.detection.inference.vlms": __all__},
)
