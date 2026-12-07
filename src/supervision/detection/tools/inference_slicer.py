"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.detection.inference import inference_slicer as _target
from supervision.detection.inference.inference_slicer import (
    InferenceSlicer,
    WindowedRasterDataset,
    move_detections,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "InferenceSlicer",
    "WindowedRasterDataset",
    "move_detections",
]

deprecated_module(
    __name__,
    target=_target,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
)
