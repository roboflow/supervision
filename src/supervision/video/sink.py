"""Write video frames to a file through a context manager.

Purpose: Provide :class:`~supervision.video.sink.VideoSink`.
Scope: Open a writer for a target path from :class:`~supervision.video.info.VideoInfo`
and append frames. Usage: Open a sink and call
:meth:`~supervision.video.sink.VideoSink.write_frame`. Outputs: A video file.
Failure: An unopened writer raises an error. Used by: The package-level video API
and :func:`~supervision.video.process.process_video`.
"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision.utils.logger import _get_logger
from supervision.video.info import VideoInfo

logger = _get_logger(__name__)


class VideoSink:
    """Save video frames to a file through a context manager.

    Uses OpenCV's `VideoWriter` when OpenCV is installed and a PyAV writer otherwise.

    Attributes:
        target_path: The path to the output file where the video will be saved.
        video_info: Information about the video resolution, fps,
            and total frame count.

    Args:
        target_path: Path of the output file.
        video_info: Resolution and frame rate of the output.
        codec: Four-character FOURCC code of the output codec, `"mp4v"` by default.
            If FOURCC conversion raises `TypeError`, the sink logs a warning and
            uses `"mp4v"`.
        pad_to_even: Add a black column on the right or row at the bottom for
            each odd dimension. Input frames still match `video_info`. Defaults
            to False. OpenCV's FFmpeg writer can crop odd dimensions without padding.

    Example:
        ```python
        import supervision as sv

        video_info = sv.VideoInfo.from_video_path("<SOURCE_VIDEO_PATH>")
        frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

        with sv.VideoSink(
            target_path="<TARGET_VIDEO_PATH>", video_info=video_info, pad_to_even=True
        ) as sink:
            for frame in frames_generator:
                sink.write_frame(frame=frame)
        ```
    """

    def __init__(
        self,
        target_path: str,
        video_info: VideoInfo,
        codec: str = "mp4v",
        *,
        pad_to_even: bool = False,
    ) -> None:
        self.target_path = target_path
        self.video_info = video_info
        self.__codec = codec
        self.__pad_to_even = pad_to_even
        self.__padding = (0, 0)
        self.__fourcc: int = 0
        self.__writer: cv2.VideoWriter | None = None
        self.__frame_shape: tuple[int, int, int] | None = None

    def __enter__(self) -> VideoSink:
        """Open the underlying video writer for context-managed frame output."""
        fourcc_fn = cast(
            Callable[[str, str, str, str], int], getattr(cv2, "VideoWriter_fourcc")
        )
        try:
            self.__fourcc = int(fourcc_fn(*self.__codec))
        except TypeError as e:
            logger.warning("%s. Defaulting to mp4v...", str(e))
            self.__fourcc = int(fourcc_fn(*"mp4v"))
        width, height = self.video_info.resolution_wh
        right, bottom = (width % 2, height % 2) if self.__pad_to_even else (0, 0)
        self.__padding = (right, bottom)
        self.__writer = cv2.VideoWriter(
            self.target_path,
            self.__fourcc,
            self.video_info.fps,
            (width + right, height + bottom),
        )
        # OpenCV can construct a writer object that is not usable for the target path.
        if not self.__writer.isOpened():
            self.__writer.release()
            self.__writer = None
            raise RuntimeError(f"Could not open video writer for {self.target_path}")
        odd_size = width % 2 != 0 or height % 2 != 0
        if odd_size and not self.__pad_to_even:
            backend = getattr(self.__writer, "getBackendName", None)
            if backend is not None and backend() == "FFMPEG":
                logger.warning(
                    "OpenCV FFmpeg may crop %dx%d frames to %dx%d. "
                    "Set pad_to_even=True to preserve the edges.",
                    width,
                    height,
                    width - width % 2,
                    height - height % 2,
                )
        self.__frame_shape = (height, width, 3)
        return self

    def write_frame(self, frame: npt.NDArray[np.uint8]) -> None:
        """Writes a single video frame to the target video file.

        Args:
            frame: The video frame to be written to the file. The frame
                must be in BGR color format, with the ``(height, width, 3)``
                shape given by ``video_info``.

        Raises:
            RuntimeError: If the sink is not open.
            ValueError: If the frame shape does not match the video.
        """
        # Preserve the context-manager invariant instead of silently dropping frames.
        if self.__writer is None:
            raise RuntimeError("write_frame requires an open VideoSink context.")
        # OpenCV's VideoWriter drops such frames with only a log warning, which
        # leaves an empty, unreadable file. Raise like the PyAV fallback does.
        if frame.shape != self.__frame_shape:
            raise ValueError(
                f"Video frame must have shape {self.__frame_shape}, got {frame.shape}"
            )
        right, bottom = self.__padding
        if right or bottom:
            frame = np.pad(frame, ((0, bottom), (0, right), (0, 0)))
        self.__writer.write(frame)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        """Release the writer without replacing an error from the managed block.

        A secondary release failure is logged; a cleanup-only failure propagates. The
        sink is marked closed in either case.
        """
        if self.__writer is not None:
            try:
                self.__writer.release()
            except Exception:
                # Context exit must preserve the exception already being propagated;
                # without a pending error, callers still need to see release failures.
                if exc_value is None:
                    raise
                logger.exception(
                    "Failed to release video writer while handling an error."
                )
            finally:
                self.__writer = None
