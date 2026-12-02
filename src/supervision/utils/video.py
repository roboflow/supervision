"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.io.video import (
    FPSMonitor,
    VideoInfo,
    VideoSink,
    get_video_frames_generator,
    process_video,
)
from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

__all__ = [
    "FPSMonitor",
    "VideoInfo",
    "VideoSink",
    "get_video_frames_generator",
    "process_video",
]

deprecated_module(
    __name__,
    deprecated_in="0.33.0",
    remove_in="0.36.0",
    stream=_DEPRECATION_WARNING_STREAM,
    num_warns=1,
)
