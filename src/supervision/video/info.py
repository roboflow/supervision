"""Read video metadata and measure frame rates.

Purpose: Provide :class:`~supervision.video.info.VideoInfo` and its timing probes.
Scope: Open a video and read its size, frame count and a plausible frame rate.
Usage: Call :meth:`~supervision.video.info.VideoInfo.from_video_path`.
Outputs: Video metadata. Failure: Unreadable files raise errors.
Used by: The package-level video API, :class:`~supervision.video.sink.VideoSink` and
:func:`~supervision.video.process.process_video`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from supervision import _cv2 as cv2
from supervision._cv2._video import _packet_timing, _timed_frame_rate
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

_MAX_PLAUSIBLE_FPS = 240.0
_FPS_SAMPLE_INTERVALS = 30
# Matroska, and WebM built on it, stores no frame count. FFmpeg then estimates the
# rate from about the first 30 frames, so a short browser WebM gets a plausible but
# wrong rate and a count derived from it. Twice that window leaves a margin for a
# count that the estimate pushes past it.
_MAX_SHORT_VIDEO_FRAMES = 2 * (_FPS_SAMPLE_INTERVALS + 2)
_UNCOUNTED_CONTAINER_FORMATS = frozenset({"matroska", "webm"})


def _measure_fps(video: cv2.VideoCapture) -> float | None:
    """Return the frame rate implied by the first frames' timestamps, or `None`.

    Grabs up to `_FPS_SAMPLE_INTERVALS + 2` frames and divides the intervals by the time
    they span. Returns `None` when fewer than two frames decode or the backend reports
    no increasing timestamps.
    """
    timestamps_ms: list[float] = []
    for _ in range(_FPS_SAMPLE_INTERVALS + 2):
        if not video.grab():
            break
        timestamps_ms.append(float(video.get(cv2.CAP_PROP_POS_MSEC)))
    # Browser recorders start the clock before the first frame arrives, so its
    # interval is longer than the rest; skip it when later frames are available.
    if len(timestamps_ms) > 2:
        timestamps_ms = timestamps_ms[1:]
    if len(timestamps_ms) < 2:
        return None
    span_ms = timestamps_ms[-1] - timestamps_ms[0]
    if span_ms <= 0:
        return None
    return (len(timestamps_ms) - 1) * 1000.0 / span_ms


def _video_timing(video_path: str) -> tuple[float, int] | None:
    """Measure average video frame rate and count from decoded frame timestamps."""
    import av

    try:
        with av.open(video_path) as container:
            count = 0
            timestamp_count = 0
            first_time = None
            last_time = None
            last_duration = 0.0
            last_interval = 0.0
            for frame in container.decode(video=0):
                count += 1
                # Without a time base, PyAV gives NaN as the time or divides by zero.
                if frame.time_base is not None and frame.time is not None:
                    timestamp_count += 1
                    if first_time is None:
                        first_time = frame.time
                    if last_time is not None:
                        last_interval = frame.time - last_time
                    last_time = frame.time
                    last_duration = (
                        float(frame.duration * frame.time_base)
                        if frame.duration is not None
                        else 0.0
                    )
    except (av.FFmpegError, OSError) as exc:
        logger.warning("Could not measure video timing for %s: %s", video_path, exc)
        return None
    # Give up unless every frame has a timestamp and enough exist to measure a span.
    if (
        # Some frames have no timestamp, so the span would not match the count.
        timestamp_count != count
        # One timestamp or none leaves no span to divide by.
        or timestamp_count < 2
        # Never true once the counts pass; they narrow both for the subtraction.
        or first_time is None
        or last_time is None
    ):
        return None
    span = last_time - first_time
    if span <= 0:
        return None
    return _timed_frame_rate(count, span, last_interval, last_duration), count


def _is_matroska_file(path: str) -> bool:
    """Tell whether a path is a local Matroska or WebM file, without loading PyAV.

    Both containers start with the four-byte EBML header ID. Checking it first keeps
    PyAV unloaded for other videos: next to OpenCV, it brings a second copy of the
    FFmpeg libraries into the process (GH-2505).

    Args:
        path: Path or URL of a video.

    Returns:
        `True` for a local file that starts with the EBML header ID.

    Example:
        ```pycon
        >>> from supervision.video.info import _is_matroska_file
        >>> _is_matroska_file("https://example.com/video.webm")
        False

        ```
    """
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as file:
            return file.read(4) == b"\x1a\x45\xdf\xa3"
    except OSError:
        # OpenCV has already read the metadata, so a file that is gone or locked by
        # now must not fail the call.
        return False


@dataclass
class VideoInfo:
    """A class to store video information, including width, height, fps and total number
    of frames.

    Attributes:
        width: width of the video in pixels
        height: height of the video in pixels
        fps: frames per second of the video as a float. Common values include
            23.976, 24.0, 25.0, 29.97, 30.0, 59.94, and 60.0.
        total_frames: total number of frames in the video,
            default is None. An estimate from container metadata that can be zero,
            negative, or lower than the number of frames the video holds.
            Without OpenCV, when the container stores no frame count,
            :meth:`~supervision.video.info.VideoInfo.from_video_path` decodes the
            whole video once to count its frames.

    Examples:
        ```python
        import supervision as sv

        video_info = sv.VideoInfo.from_video_path(video_path="<SOURCE_VIDEO_FILE>")

        video_info
        # VideoInfo(width=3840, height=2160, fps=25.0, total_frames=538)

        video_info.resolution_wh
        # (3840, 2160)
        ```
    """

    width: int
    height: int
    fps: float
    total_frames: int | None = None

    @classmethod
    def from_video_path(cls, video_path: str) -> VideoInfo:
        """Read video metadata from a file path.

        Args:
            video_path: Path to the video file.

        Returns:
            A :class:`~supervision.video.info.VideoInfo` instance with width,
                height, fps, and total_frames.

        Examples:
            ```python
            import supervision as sv

            video_info = sv.VideoInfo.from_video_path(video_path="<SOURCE_VIDEO_FILE>")
            # VideoInfo(width=3840, height=2160, fps=25.0, total_frames=538)
            ```
        """
        video = cv2.VideoCapture(video_path)
        if not video.isOpened():
            raise Exception(f"Could not open video at {video_path}")

        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(video.get(cv2.CAP_PROP_FPS))
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        # A browser WebM may expose its timebase as FPS; check a short sample before
        # decoding the video to avoid changing or slowing ordinary and high-speed files.
        if fps > _MAX_PLAUSIBLE_FPS:
            measured_fps = _measure_fps(video)
            if measured_fps is not None and measured_fps * 2 < fps:
                timing = _video_timing(video_path)
                # Decoded timestamps give both the real rate and the frame count.
                if timing is not None:
                    fps, total_frames = timing
                else:
                    # Rescale a positive count to the new rate; others are unusable.
                    if total_frames > 0:
                        total_frames = round(total_frames * measured_fps / fps)
                    fps = measured_fps
        elif 0 < total_frames <= _MAX_SHORT_VIDEO_FRAMES and _is_matroska_file(
            video_path
        ):
            # Only local files are reopened, so a stream or URL is not fetched twice.
            # A packet count that differs from the metadata means its rate was
            # estimated, so use the timestamps; otherwise keep the metadata exactly.
            import av

            try:
                timing = _packet_timing(
                    video_path,
                    max_packets=_MAX_SHORT_VIDEO_FRAMES,
                    container_formats=_UNCOUNTED_CONTAINER_FORMATS,
                )
            except (av.FFmpegError, OSError, IndexError) as exc:
                # PyAV may fail on a file OpenCV opened; keep the metadata then.
                logger.warning(
                    "Could not count video packets for %s: %s", video_path, exc
                )
                timing = None
            # A crafted file can space its packets 1 ms apart; such a rate is no
            # more plausible here than in the metadata check above.
            # Use packet timing only if it disagrees with the metadata and is plausible.
            if (
                # The packet count could be measured.
                timing is not None
                # A differing packet count means the metadata rate was estimated.
                and timing[1] != total_frames
                # The measured rate itself must be plausible.
                and timing[0] <= _MAX_PLAUSIBLE_FPS
            ):
                fps, total_frames = timing
        video.release()
        return VideoInfo(width, height, fps, total_frames)

    @property
    def resolution_wh(self) -> tuple[int, int]:
        return self.width, self.height
