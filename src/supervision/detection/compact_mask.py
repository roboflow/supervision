"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.shapes.compact_mask import (
        CompactMask,
    )

__all__ = [
    "CompactMask",
]

moved_module(
    __name__,
    {"supervision.detection.shapes.compact_mask": __all__},
)
