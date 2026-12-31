"""Write video frames to a file through a context manager.

Purpose: Provide :class:`~supervision.video.sink.VideoSink`.
Scope: Open a writer for a target path from :class:`~supervision.video.info.VideoInfo`
and append frames. Usage: Open a sink and call
:meth:`~supervision.video.sink.VideoSink.write_frame`. Outputs: A video file.
Failure: An unopened writer raises an error. An atomic sink leaves an existing target
unchanged when writing fails. Used by: The package-level video API and
:func:`~supervision.video.process.process_video`.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from types import TracebackType
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision._cv2._video import _best_effort_cleanup
from supervision.utils.logger import _get_logger
from supervision.video.info import VideoInfo

logger = _get_logger(__name__)


@contextmanager
def _atomic_output(target_path: str) -> Iterator[str]:
    """Yield a partial file path next to the target and move it there on success.

    If the block raises, the partial file is removed and the target stays unchanged.
    The writer creates the partial file itself, so a new video gets the usual
    permission bits, and a replaced one keeps the permission bits of the old file.

    Args:
        target_path: Path of the final video. Symbolic links are followed.

    Yields:
        The path to write to, in the same folder and with the same extension.

    Raises:
        ValueError: If `target_path` names a numbered image sequence.
        PermissionError: If `target_path` exists and is not a writable file.
        OSError: If the finished video cannot be moved to `target_path`. It is kept,
            and the message names its path.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     target = Path(directory, "video.mp4")
        ...     with _atomic_output(str(target)) as partial_path:
        ...         _ = Path(partial_path).write_bytes(b"frames")
        ...         target.exists()
        ...     target.read_bytes()
        False
        b'frames'

        ```
    """
    # Resolve now, because the working directory can change while frames are written.
    target = os.path.realpath(target_path)
    folder, name = os.path.split(target)
    if re.search(r"%\d*d", name):
        raise ValueError(
            f"An image sequence such as {target_path} cannot be written atomically."
        )
    is_writable_file = os.path.isfile(target) and os.access(target, os.W_OK)
    if os.path.exists(target) and not is_writable_file:
        raise PermissionError(f"The video target cannot be replaced: {target_path}")

    extension = os.path.splitext(name)[1]
    partial_path = os.path.join(folder, f".{secrets.token_hex(4)}.partial{extension}")
    try:
        yield partial_path
    except BaseException:
        _best_effort_cleanup(lambda: os.remove(partial_path), "removing partial video")
        raise

    if not os.path.exists(partial_path):
        return
    if os.path.exists(target):
        with suppress(OSError):
            shutil.copymode(target, partial_path)
    try:
        os.replace(partial_path, target)
    except OSError as exc:
        # The video is complete and may have taken hours, so do not delete it.
        raise OSError(
            f"Could not replace {target_path}. "
            f"The finished video is kept at {partial_path}"
        ) from exc


def _check_frames_stored(path: str, frame_count: int) -> None:
    """Raise if a closed video holds fewer frames than were written to it.

    OpenCV reports no error when a write fails, for example on a full disk. Packets are
    counted without decoding, so the check costs one read of the file.

    Args:
        path: Path of the closed video file.
        frame_count: Number of frames passed to the writer.

    Raises:
        OSError: If the file holds fewer frames or cannot be read.

    Example:
        ```pycon
        >>> import tempfile
        >>> with tempfile.NamedTemporaryFile(suffix=".mp4") as file:
        ...     _check_frames_stored(file.name, frame_count=2)
        Traceback (most recent call last):
        ...
        OSError: Only 0 of 2 frames reached the video file. The disk may be full.

        ```
    """
    import av

    stored = 0
    # A file cut short can lack the index it needs to be opened at all.
    with suppress(av.error.FFmpegError), av.open(path) as container:
        for stream in container.streams.video[:1]:
            stored = sum(1 for packet in container.demux(stream) if packet.size > 0)
    if stored < frame_count:
        raise OSError(
            f"Only {stored} of {frame_count} frames reached the video file. "
            "The disk may be full."
        )


class VideoSink:
    """Save video frames to a file through a context manager.

    Uses OpenCV's `VideoWriter` when OpenCV is installed and a PyAV writer otherwise.

    Attributes:
        target_path: The path to the output file where the video will be saved.
        video_info: Information about the video resolution, fps,
            and total frame count.
        atomic: Whether the target is replaced only by a finished video.

    Args:
        target_path: Path of the output file.
        video_info: Resolution and frame rate of the output.
        codec: Four-character FOURCC code of the output codec, `"mp4v"` by default.
            If FOURCC conversion raises `TypeError`, the sink logs a warning and
            uses `"mp4v"`.
        atomic: If `True`, write to a partial file in the target's folder and move it
            to `target_path` when the context exits without an error and the file
            holds every frame, which is checked by reading the file once. Otherwise
            the partial file is removed and an existing target stays unchanged, also
            when no frame was written. If the process is killed, the target stays
            unchanged too, but a file named like `.1a2b3c4d.partial.mp4` can remain.
            Defaults to `False`, which writes to `target_path` directly.

    Raises:
        ValueError: On entering the context, if `atomic` is `True` and `target_path`
            names a numbered image sequence, such as `frame_%03d.png`.
        PermissionError: On entering the context, if `atomic` is `True` and
            `target_path` exists but is not a writable file.
        OSError: On leaving the context, if `atomic` is `True` and the file holds
            fewer frames than were written, for example because the disk is full.
        OSError: On leaving the context, if `atomic` is `True` and the finished video
            cannot be moved to `target_path`, for example because another program has
            that file open on Windows. The video is kept, and the message names its
            path.

    Example:
        ```python
        import supervision as sv

        video_info = sv.VideoInfo.from_video_path("<SOURCE_VIDEO_PATH>")
        frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

        with sv.VideoSink(target_path="<TARGET_VIDEO_PATH>", video_info=video_info) as sink:
            for frame in frames_generator:
                sink.write_frame(frame=frame)
        ```
    """  # noqa: E501 // docs

    def __init__(
        self,
        target_path: str,
        video_info: VideoInfo,
        codec: str = "mp4v",
        *,
        atomic: bool = False,
    ) -> None:
        """Store the output settings; the file is opened on entering the context."""
        self.target_path = target_path
        self.video_info = video_info
        self.atomic = atomic
        self.__codec = codec
        self.__fourcc: int = 0
        self.__writer: cv2.VideoWriter | None = None
        self.__frame_shape: tuple[int, int, int] | None = None
        self.__frame_count = 0
        self.__output = ExitStack()
        #: Called with the partial file of an atomic sink before it is moved.
        self._before_replace: Callable[[str], None] | None = None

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
        with ExitStack() as output:
            output_path = self.target_path
            if self.atomic:
                output_path = output.enter_context(_atomic_output(self.target_path))
                output.push(partial(self.__complete, output_path))
            self.__writer = cv2.VideoWriter(
                output_path,
                self.__fourcc,
                self.video_info.fps,
                self.video_info.resolution_wh,
            )
            # OpenCV can construct a writer that is not usable for the target path.
            if not self.__writer.isOpened():
                self.__writer.release()
                self.__writer = None
                raise RuntimeError(
                    f"Could not open video writer for {self.target_path}"
                )
            # Exit runs in reverse: release the writer, complete its file, move it.
            output.push(self.__release_writer)
            self.__output = output.pop_all()
        width, height = self.video_info.resolution_wh
        self.__frame_shape = (height, width, 3)
        self.__frame_count = 0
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
        self.__writer.write(frame)
        self.__frame_count += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        """Release the writer, then move or remove the partial file of an atomic sink.

        An error from the managed block or from the release counts as a failed video.
        """
        self.__output.__exit__(exc_type, exc_value, exc_traceback)

    def __complete(
        self,
        partial_path: str,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        """Check the released partial file of an atomic sink and finish it."""
        if exc_type is not None:
            return
        if self.__frame_count == 0:
            # OpenCV creates an empty video, PyAV no file. Neither is worth a swap.
            with suppress(FileNotFoundError):
                os.remove(partial_path)
            return
        _check_frames_stored(partial_path, self.__frame_count)
        if self._before_replace is not None:
            self._before_replace(partial_path)

    def __release_writer(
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
