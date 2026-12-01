"""Deprecated import path; use the module that now holds these names."""

from typing import TYPE_CHECKING

from supervision._moved import moved_module

if TYPE_CHECKING:
    from supervision.detection.inference.inference_slicer import (
        InferenceSlicer,
        WindowedRasterDataset,
        move_detections,
    )

__all__ = [
    "InferenceSlicer",
    "WindowedRasterDataset",
    "move_detections",
]

moved_module(
    __name__,
    {"supervision.detection.inference.inference_slicer": __all__},
)
