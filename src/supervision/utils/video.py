"""Deprecated import path; use the module that now holds these names."""

from deprecate import deprecated_module

from supervision.utils.internal import _DEPRECATION_WARNING_STREAM
from supervision.video.fps import FPSMonitor
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo
from supervision.video.process import process_video
from supervision.video.sink import VideoSink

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
    message_template=(
        "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be "
        "removed in `%(remove_in)s`. Import from `supervision.video.fps`, "
        "`supervision.video.frames`, `supervision.video.info`, "
        "`supervision.video.process` or `supervision.video.sink` instead."
    ),
)
