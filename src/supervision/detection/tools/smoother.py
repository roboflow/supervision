"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.smoother import (
        DetectionsSmoother,
    )

__all__ = [
    "DetectionsSmoother",
]

moved_module(
    __name__,
    {"supervision.detection.smoother": __all__},
)
