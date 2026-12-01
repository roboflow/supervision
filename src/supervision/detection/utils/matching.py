"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.overlap.matching import (
        match_detections,
    )

__all__ = [
    "match_detections",
]

moved_module(
    __name__,
    {"supervision.detection.overlap.matching": __all__},
)
