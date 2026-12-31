"""Private PyAV-backed video and audio fallbacks."""

from __future__ import annotations

import logging
import math
import os
import tempfile
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt

from supervision._cv2._common import BackendUnavailableError
from supervision._cv2.constants import (
    _CAP_PROP_FPS,
    _CAP_PROP_FRAME_COUNT,
    _CAP_PROP_FRAME_HEIGHT,
    _CAP_PROP_FRAME_WIDTH,
    _CAP_PROP_POS_FRAMES,
    _CAP_PROP_POS_MSEC,
)

logger = logging.getLogger(__name__)

# PyAV is imported locally in each function below, not at module scope: it
# bundles its own `libavdevice`, which macOS's Objective-C runtime treats as
# a duplicate of the one OpenCV's wheel already bundles when both are loaded
# into the same process (GH-2505). Deferring the import until a PyAV-backed
# capture/writer/remux call or a timestamp seek outside macOS keeps OpenCV-only
# imports and macOS OpenCV seeks from loading PyAV's native libraries.

_CODECS = {
    "mp4v": ("mpeg4", "yuv420p"),
    "xvid": ("mpeg4", "yuv420p"),
    "avc1": ("libx264", "yuv420p"),
    "h264": ("libx264", "yuv420p"),
    "mjpg": ("mjpeg", "yuvj420p"),
    "vp09": ("libvpx-vp9", "yuv420p"),
}

# OpenCV caps the encoder bit rate at INT_MAX and copies it into the bit rate
# tolerance, a C `int` that PyAV refuses to set any higher.
_MAX_BIT_RATE = 2**31 - 1

# H.264 and HEVC store a frame at most 16 places away from its display order.
_MAX_REORDERED_FRAMES = 16
# Decoding a 720p frame costs roughly this many times as much as reading its packet.
_MAX_READ_AHEAD_RATIO = 8

# Bits per pixel per frame that OpenCV's FFmpeg writer targets, keyed by PyAV
# codec. libx264 is absent on purpose: OpenCV encodes it at CRF 23, libx264's
# own default, so it needs no options.
_BITS_PER_PIXEL = {"mpeg4": 2, "mjpeg": 6, "libvpx-vp9": 2}


def _video_writer_fourcc(*chars: str) -> int:
    """Encode four single-character strings using OpenCV's integer layout."""
    if len(chars) != 4 or any(len(char) != 1 for char in chars):
        raise TypeError("VideoWriter_fourcc requires exactly four characters")
    return sum(ord(char) << (8 * index) for index, char in enumerate(chars))


def _decode_fourcc(fourcc: int) -> str:
    """Decode a fourcc integer into its four-character representation."""
    return "".join(chr((fourcc >> (8 * index)) & 0xFF) for index in range(4))


def _codec_details(fourcc: int) -> tuple[str, str]:
    """Return the PyAV codec and pixel format for a supported fourcc."""
    code = _decode_fourcc(fourcc).lower()
    try:
        return _CODECS[code]
    except KeyError as exc:
        raise ValueError(f"Unsupported video codec: {code!r}") from exc


def _opencv_encoder_options(
    codec: str, fps: float, frame_size: tuple[int, int]
) -> dict[str, int]:
    """Return the encoder settings `cv2.VideoWriter` uses for a PyAV codec.

    OpenCV's FFmpeg writer sets the bit rate of every encoder except libx264 from
    the frame rate and size: two bits per pixel per frame, six for MJPEG. It uses
    the same value as the rate tolerance, a minimum quantizer of 3 and a keyframe
    every 12 frames. PyAV leaves the bit rate unset, which encodes the same frames
    at a lower rate and quality. libx264 needs no options, since OpenCV encodes it
    at CRF 23, libx264's own default. A frame rate or size that rounds the bit
    rate down to zero also needs none: a zero rate tolerance makes FFmpeg abort the
    process, so the encoder keeps PyAV's defaults instead.
    """
    bits_per_pixel = _BITS_PER_PIXEL.get(codec)
    if bits_per_pixel is None:
        return {}
    width, height = frame_size
    bit_rate = int(min(bits_per_pixel * fps * width * height, _MAX_BIT_RATE))
    if bit_rate < 1:
        return {}
    return {
        "bit_rate": bit_rate,
        "bit_rate_tolerance": bit_rate,
        "qmin": 3,
        "gop_size": 12,
    }


def _timed_frame_rate(
    count: int, span: float, last_interval: float, last_duration: float
) -> float:
    """Return the rate of `count` frames from the first frame's start to the last's end.

    `span` is the time from the first to the last frame's timestamp, in seconds. The
    last frame's duration is added to it, so `count` divided by the rate is the video's
    duration and every backend reports the same rate for one file. Returns 0 when fewer
    than two frames or no positive span are given.
    """
    if count < 2 or span <= 0:
        return 0.0
    # Some containers omit the last frame duration; use its preceding interval as an
    # estimate, which may be inaccurate when the final cadence changes abruptly.
    if last_duration <= 0:
        last_duration = last_interval if last_interval > 0 else span / (count - 1)
    return count / (span + last_duration)


def _is_hidden_vp8_packet(packet: Any) -> bool:
    """Return whether a VP8 packet holds a frame that is decoded but never displayed.

    Bit 4 of a VP8 frame tag is show_frame (RFC 6386, section 9.1); a hidden frame such
    as an alternate reference only updates the decoder.

    Args:
        packet: PyAV packet of a VP8 stream that holds at least one byte.

    Returns:
        `True` when the frame is never displayed.

    Example:
        ```python
        shown = [packet for packet in packets if not _is_hidden_vp8_packet(packet)]
        ```
    """
    return not memoryview(packet)[0] & 0x10


# Containers in which a timestamp identifies the frame that OpenCV returns. In others,
# such as MPEG program streams, it can name the neighbouring frame.
_SEEKABLE_FORMATS = frozenset(
    {"avi", "flv", "matroska", "mov", "mp4", "mpegts", "webm"}
)


def _leading_frame_times(
    path: str, count: int, min_count: int | None = None
) -> tuple[list[float], list[int]] | None:
    """Return the display times of a file's first `count` frames, and its keyframes.

    Times are in milliseconds from the first frame, as `CAP_PROP_POS_MSEC` reports
    them. Packets are demuxed without decoding, and only as far as needed. Formats whose
    timestamps can restart, such as MPEG-TS recordings joined into one file, are read to
    the end.

    Args:
        path: Path of the video file.
        count: Number of frames, at least one.
        min_count: Fewest frames to accept from a shorter file, or `None` for `count`.

    Returns:
        One time per frame in display order, and the indices of the keyframes among
        them, at which decoding can begin. `None` when the file cannot be demuxed,
        holds too few frames, or its timestamps do not identify each frame: one is
        missing, two frames share one, or they restart in the part read. Also
        `None` when they can restart and the file is so long that counting is faster.

    Example:
        ```python
        # A 25 fps video
        _leading_frame_times("video.mp4", count=3)  # ([0.0, 40.0, 80.0], [0])
        ```
    """
    import av

    timestamps: list[int] = []
    keyframe_timestamps: set[int] = set()
    previous_dts: int | None = None
    latest_pts: int | None = None
    try:
        # Tags are not needed, and one that is not UTF-8 must not raise.
        try:
            opened = av.open(path, mode="r", metadata_errors="replace")
        except TypeError:
            # PyAV 19 removed the option and reads such tags without raising.
            opened = av.open(path, mode="r")
        with opened as container:
            if not set(container.format.name.split(",")) & _SEEKABLE_FORMATS:
                return None
            restart_flag = av.format.Flags.ts_discont.value
            can_restart = bool(container.format.flags & restart_flag)
            stream = container.streams.video[0]
            time_base = stream.time_base
            is_vp8 = stream.codec_context.name == "vp8"
            for packet in container.demux(stream):
                # Skip the empty flush packet and frames an edit list trims away.
                if packet.size <= 0 or packet.is_discard:
                    continue
                if packet.dts is not None:
                    # Timestamps restarted, so a later frame can repeat an earlier time.
                    if previous_dts is not None and packet.dts < previous_dts:
                        return None
                    previous_dts = packet.dts
                # A frame without a timestamp cannot be placed among the others.
                if packet.pts is None:
                    return None
                # A hidden frame has a timestamp but is never returned by a reader.
                if is_vp8 and _is_hidden_vp8_packet(packet):
                    continue
                # Earlier frames are all shown before a keyframe, so one with an earlier
                # time belongs to another recording, joined to the first.
                if latest_pts is None or packet.pts > latest_pts:
                    latest_pts = packet.pts
                elif packet.is_keyframe:
                    return None
                timestamps.append(packet.pts)
                if packet.is_keyframe:
                    keyframe_timestamps.add(packet.pts)
                if can_restart:
                    # Counting frames is cheaper than reading a far longer file.
                    if len(timestamps) > _MAX_READ_AHEAD_RATIO * count:
                        return None
                # Packets are stored in decoding order, so read past `count` before
                # sorting: a later packet can hold an earlier frame.
                elif len(timestamps) >= count + _MAX_REORDERED_FRAMES:
                    break
    except (av.FFmpegError, OSError, IndexError) as exc:
        logger.debug("Could not read frame timestamps of %s: %s", path, exc)
        return None
    fewest = count if min_count is None else min_count
    if len(timestamps) < fewest or time_base is None:
        return None
    if len(set(timestamps)) != len(timestamps):
        return None
    timestamps.sort()
    leading = timestamps[:count]
    return (
        [float((pts - timestamps[0]) * time_base * 1000) for pts in leading],
        [index for index, pts in enumerate(leading) if pts in keyframe_timestamps],
    )


def _packet_timing(
    path: str,
    max_packets: int | None = None,
    container_formats: frozenset[str] | None = None,
) -> tuple[float, int] | None:
    """Return the frame rate and frame count of a file's video packet timestamps.

    Only the video stream is demuxed, without decoding, so a longer audio track or a
    missing container duration does not change the result and the cost does not grow
    with resolution. A VP8 packet whose frame header clears the show-frame bit
    (RFC 6386, section 9.1) is decoded but never displayed, so it is not counted;
    other codecs in these containers store one displayed frame per packet. The rate
    runs to the end of the last frame (see
    :func:`~supervision._cv2._video._timed_frame_rate`). Returns `None` when fewer than
    two displayed frames are found, when any data packet lacks a timestamp,
    when more than `max_packets` data packets are found, or when the container
    falls outside `container_formats`. The cap bounds the video packets read, not
    the file: packets of other streams before the end are still read and skipped.

    Args:
        path: Path of the video file.
        max_packets: Most video packets with data to read, or `None` for no cap.
        container_formats: FFmpeg demuxer names to scan, or `None` for any.

    Returns:
        The frame rate and the number of timed video packets, or `None`.

    Example:
        ```python
        from supervision._cv2._video import _packet_timing

        timing = _packet_timing(
            "recording.webm",
            max_packets=64,
            container_formats=frozenset({"matroska", "webm"}),
        )
        if timing is not None:
            fps, frame_count = timing
        ```
    """
    import av

    container = av.open(path, mode="r")
    try:
        names = set(container.format.name.split(","))
        if container_formats is not None and not names & container_formats:
            return None
        stream = container.streams.video[0]
        time_base = stream.time_base
        is_vp8 = stream.codec_context.name == "vp8"
        packets: list[tuple[int, int]] = []
        with_data = 0
        for packet in container.demux(stream):
            # PyAV's empty flush packet has no timestamp and carries no frame.
            if packet.size <= 0:
                continue
            if packet.pts is None:
                return None
            with_data += 1
            if max_packets is not None and with_data > max_packets:
                return None
            if is_vp8 and _is_hidden_vp8_packet(packet):
                continue
            packets.append((packet.pts, packet.duration or 0))
    finally:
        container.close()
    if len(packets) < 2 or time_base is None:
        return None
    # Sort by presentation time: the last frame shown is the one whose duration ends
    # the video, whatever order the packets are stored in.
    packets.sort()
    first_pts = packets[0][0]
    previous_pts = packets[-2][0]
    last_pts, last_duration = packets[-1]
    rate = _timed_frame_rate(
        count=len(packets),
        span=float((last_pts - first_pts) * time_base),
        last_interval=float((last_pts - previous_pts) * time_base),
        last_duration=float(last_duration * time_base),
    )
    return (rate, len(packets)) if rate > 0 else None


def _quarter_turns(rotation: int) -> int:
    """Return the counterclockwise quarter turns OpenCV applies for a display rotation.

    Phones store a portrait video as landscape frames plus a display matrix, and
    OpenCV's FFmpeg backend turns every frame upright by that matrix, but only for
    multiples of 90 degrees; any other angle is left alone.
    """
    quarter_turns, remainder = divmod(rotation, 90)
    return 0 if remainder else quarter_turns % 4


class _VideoCapture:
    """Expose OpenCV-shaped file capture backed by PyAV decoding."""

    def __init__(self, source: str | os.PathLike[str] | int) -> None:
        """Open a file source and retain a lazy iterator for its first video stream."""
        self._container: Any = None
        self._stream: Any = None
        self._frames: Iterator[Any] | None = None
        self._source = source
        self._position = 0
        self._frame_count_cache: int | None = None
        self._timestamp_fps_cache: float | None = None
        self._position_msec = 0.0
        self._rotation_cache: int | None = None
        self._opened = False
        self._error: Exception | None = None

        try:
            if isinstance(source, int):
                raise BackendUnavailableError(
                    "PyAV fallback supports file paths, not webcam device indexes."
                )
            import av

            self._container = av.open(str(source), mode="r")
            if not self._container.streams.video:
                raise ValueError(f"Video source has no video stream: {source}")
            self._stream = self._container.streams.video[0]
            # Decode several frames at once, as OpenCV does. PyAV's default splits
            # only single frames, which most videos do not allow.
            self._stream.codec_context.thread_type = "AUTO"
            # PyAV's video selector indexes video streams, not all container streams.
            self._frames = iter(self._container.decode(video=0))
            self._opened = True
        except Exception as exc:
            self._error = exc
            logger.warning("Failed to open video source %r: %s", source, exc)
            self.release()

    def isOpened(self) -> bool:
        """Return whether the underlying video file is open for reading."""
        return self._opened

    @property
    def error(self) -> Exception | None:
        """Return the exception recorded while opening or decoding the video.

        Returns:
            The recorded exception, or `None` if no error has been recorded.

        Example:
            ```python
            capture = _VideoCapture("video.mp4")
            error = capture.error
            capture.release()
            ```
        """
        return self._error

    def _frame_count(self) -> int:
        """Return the stream count, decoding a second handle if metadata lacks it."""
        if self._frame_count_cache is not None:
            return self._frame_count_cache

        count = int(getattr(self._stream, "frames", 0) or 0)
        if count <= 0 and not isinstance(self._source, int):
            import av

            container = av.open(str(self._source), mode="r")
            try:
                container.streams.video[0].codec_context.thread_type = "AUTO"
                count = sum(1 for _ in container.decode(video=0))
            finally:
                container.close()
        self._frame_count_cache = count
        return count

    def _fps(self) -> float:
        """Return the stream's average frame rate, else the rate of its timestamps.

        A browser-recorded WebM has no average rate, and its base rate is the
        container's 1 kHz timebase rather than a frame rate, so the video packets'
        timestamps are measured before falling back to the base rate.
        """
        rate = getattr(self._stream, "average_rate", None)
        if rate:
            return float(rate)
        if self._timestamp_fps_cache is None:
            self._timestamp_fps_cache = self._timestamp_fps()
        if self._timestamp_fps_cache > 0:
            return self._timestamp_fps_cache
        rate = getattr(self._stream, "base_rate", None)
        return float(rate) if rate is not None else 0.0

    def _timestamp_fps(self) -> float:
        """Return frames per second of the video stream's packet timestamps, or 0.

        The rate runs to the end of the last frame, as the decoded timing the OpenCV
        path uses for a browser WebM does, so both backends report the same rate and the
        frame count over it keeps the video's duration.
        """
        timing = _packet_timing(str(self._source))
        return timing[0] if timing is not None else 0.0

    def _rotation(self) -> int:
        """Return the stream's display rotation, decoding one frame on a second handle.

        PyAV only exposes the display matrix on decoded frames, so the first frame is
        decoded from a separate container to leave this capture's position untouched.
        """
        if self._rotation_cache is not None:
            return self._rotation_cache

        import av

        container = av.open(str(self._source), mode="r")
        try:
            frames = container.decode(video=0)
            rotation = next((int(frame.rotation) for frame in frames), 0)
        finally:
            container.close()
        self._rotation_cache = rotation
        return rotation

    def get(self, property_id: int) -> float:
        """Return the supported OpenCV capture property as a float.

        Width and height are those of the upright frames `read` returns, so they swap
        for a video whose display matrix turns it by a quarter, as in OpenCV.
        """
        if not self._opened:
            return 0.0
        if property_id in (_CAP_PROP_FRAME_WIDTH, _CAP_PROP_FRAME_HEIGHT):
            codec_context = self._stream.codec_context
            width, height = codec_context.width, codec_context.height
            if _quarter_turns(self._rotation()) % 2:
                width, height = height, width
            return float(width if property_id == _CAP_PROP_FRAME_WIDTH else height)
        if property_id == _CAP_PROP_FPS:
            return self._fps()
        if property_id == _CAP_PROP_FRAME_COUNT:
            return float(self._frame_count())
        if property_id == _CAP_PROP_POS_FRAMES:
            return float(self._position)
        if property_id == _CAP_PROP_POS_MSEC:
            return self._position_msec
        return 0.0

    def _reset(self) -> None:
        """Seek the decoder to the first frame and reset the logical position."""
        self._container.seek(0, stream=self._stream, backward=True)
        self._frames = iter(self._container.decode(video=0))
        self._position = 0
        self._position_msec = 0.0

    def set(self, property_id: int, value: float) -> bool:
        """Set the supported frame-position property using exact frame decoding."""
        if not self._opened or property_id != _CAP_PROP_POS_FRAMES:
            return False
        target = max(0, round(value))
        if target > self._frame_count():
            return False
        if target < self._position:
            self._reset()
        while self._position < target:
            success, _ = self.read()
            if not success:
                return False
        return True

    def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
        """Decode and return the next frame upright in OpenCV's BGR array format."""
        if not self._opened or self._frames is None:
            return False, None
        try:
            frame = next(self._frames)
        except StopIteration:
            return False, None
        except Exception as exc:
            self._error = exc
            return False, None

        self._position += 1
        if frame.time is not None:
            self._position_msec = frame.time * 1000.0
        image = frame.to_ndarray(format="bgr24")
        quarter_turns = _quarter_turns(int(frame.rotation))
        if quarter_turns:
            image = np.ascontiguousarray(np.rot90(image, quarter_turns))
        return True, image

    def grab(self) -> bool:
        """Decode and discard one frame."""
        success, _ = self.read()
        return success

    def release(self) -> None:
        """Close the PyAV container and make subsequent reads return false."""
        container = self._container
        self._container = None
        self._stream = None
        self._frames = None
        self._opened = False
        if container is not None:
            container.close()


class _VideoWriter:
    """Expose OpenCV-shaped video writing backed by PyAV encoding."""

    def __init__(
        self,
        filename: str | os.PathLike[str],
        fourcc: int,
        fps: float,
        frame_size: tuple[int, int],
        is_color: bool = True,
    ) -> None:
        """Open a PyAV writer for the requested codec and frame dimensions.

        The encoder runs with the rate control `cv2.VideoWriter` sets for the
        codec, so a video keeps its quality whichever backend writes it.

        The PyAV fallback always encodes 3-channel BGR frames, so grayscale
        output is unsupported. ``is_color=False`` is rejected up front rather
        than silently ignored, keeping the OpenCV-shaped contract honest for
        callers that would otherwise expect single-channel writes.

        A frame rate that is not a positive finite number leaves the writer
        closed, as `cv2.VideoWriter` does, so `isOpened()` returns ``False``.

        Raises:
            NotImplementedError: If ``is_color`` is ``False``; grayscale
                writing is not supported by the PyAV fallback.
        """
        if not is_color:
            raise NotImplementedError(
                "PyAV video fallback only supports color (3-channel BGR) frames; "
                "is_color=False is not implemented."
            )
        self._container: Any = None
        self._stream: Any = None
        self._width, self._height = frame_size
        self._opened = False
        self._error: Exception | None = None

        try:
            import av

            if not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Video frame rate must be positive, got {fps}")
            codec, pixel_format = _codec_details(fourcc)
            self._container = av.open(str(filename), mode="w")
            rate = Fraction(str(fps)).limit_denominator(100_000)
            # MPEG-4 limits the time-base denominator, which is the rate numerator.
            if codec == "mpeg4" and rate.numerator > 65_535 and fps <= 65_535:
                rate = rate.limit_denominator(max(1, int(65_535 / fps)))
            self._stream = self._container.add_stream(codec, rate=rate)
            codec_context = self._stream.codec_context
            codec_context.width = self._width
            codec_context.height = self._height
            codec_context.pix_fmt = pixel_format
            encoder_options = _opencv_encoder_options(codec, fps, frame_size)
            if encoder_options:
                codec_context.bit_rate = encoder_options["bit_rate"]
                codec_context.bit_rate_tolerance = encoder_options["bit_rate_tolerance"]
                codec_context.qmin = encoder_options["qmin"]
                codec_context.gop_size = encoder_options["gop_size"]
            self._opened = True
        except Exception as exc:
            self._error = exc
            self.release()

    def isOpened(self) -> bool:
        """Return whether the writer initialized successfully."""
        return self._opened

    def write(self, frame: npt.NDArray[np.uint8]) -> None:
        """Encode one BGR frame and mux all packets produced by the encoder."""
        if not self._opened or self._container is None or self._stream is None:
            raise RuntimeError("Video writer is not open") from self._error
        if frame.shape != (self._height, self._width, 3):
            raise ValueError(
                "Video frame must have shape "
                f"({self._height}, {self._width}, 3), got {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise ValueError("Video frames must use uint8 dtype")

        import av

        video_frame = av.VideoFrame.from_ndarray(
            np.ascontiguousarray(frame), format="bgr24"
        )
        for packet in self._stream.encode(video_frame):
            self._container.mux(packet)

    def release(self) -> None:
        """Flush delayed encoder packets and close the output container."""
        container = self._container
        stream = self._stream
        self._container = None
        self._stream = None
        self._opened = False
        if container is None:
            return
        try:
            if stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
        finally:
            container.close()


def _timestamp_seconds(timestamp: int | None, time_base: Any) -> float | None:
    """Convert a stream timestamp to seconds while preserving missing values."""
    return None if timestamp is None else float(timestamp * time_base)


def _best_effort_cleanup(action: Callable[[], None], description: str) -> None:
    """Run a cleanup action, logging and suppressing any failure.

    Cleanup steps in a ``finally`` block must never raise, otherwise a failing
    ``container.close()`` (or file removal) would mask or replace the primary result or
    the original exception that sent control into ``finally``.
    """
    try:
        action()
    except Exception as exc:
        logger.debug("Cleanup step failed (%s): %s", description, exc)


def _open_read_container(source: str | BinaryIO) -> Any:
    """Open a media container for reading, replacing malformed metadata.

    Args:
        source: Path or readable binary stream of the media file.

    Returns:
        An open PyAV input container.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> import av
        >>> import numpy as np
        >>> from supervision._cv2._video import _open_read_container
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     video_path = Path(tmp) / "clip.mp4"
        ...     with av.open(str(video_path), mode="w") as out:
        ...         stream = out.add_stream("mpeg4", rate=10)
        ...         stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        ...         frame = av.VideoFrame.from_ndarray(
        ...             np.zeros((16, 16, 3), dtype=np.uint8), format="bgr24"
        ...         )
        ...         for packet in stream.encode(frame):
        ...             out.mux(packet)
        ...         for packet in stream.encode():
        ...             out.mux(packet)
        ...     with _open_read_container(str(video_path)) as reader:
        ...         len(reader.streams.video)
        1

        ```
    """
    import av

    try:
        return av.open(source, mode="r", metadata_errors="replace")
    except TypeError:
        return av.open(source, mode="r")


def _packet_ranks(source: str | BinaryIO) -> list[int] | None:
    """Return display-order ranks for each encoded video packet in decode order.

    Args:
        source: Path or readable binary stream of the encoded video.

    Returns:
        A list mapping each non-flush packet index in demux order to its
        zero-based display index, or `None` when the file has no video stream,
        cannot be read, or any non-flush packet lacks size or a presentation
        timestamp.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> import av
        >>> import numpy as np
        >>> from supervision._cv2._video import _packet_ranks
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     video_path = Path(tmp) / "clip.mp4"
        ...     with av.open(str(video_path), mode="w") as container:
        ...         stream = container.add_stream("mpeg4", rate=10)
        ...         stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        ...         frame = av.VideoFrame.from_ndarray(
        ...             np.zeros((16, 16, 3), dtype=np.uint8), format="bgr24"
        ...         )
        ...         for _ in range(3):
        ...             for packet in stream.encode(frame):
        ...                 container.mux(packet)
        ...         for packet in stream.encode():
        ...             container.mux(packet)
        ...     _packet_ranks(str(video_path))
        [0, 1, 2]

        ```
    """
    import av

    pts_list: list[int] = []
    try:
        with _open_read_container(source) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            for packet in container.demux(stream):
                if packet.pts is None and packet.dts is None:
                    continue
                if packet.size <= 0 or packet.pts is None:
                    return None
                pts_list.append(int(packet.pts))
    except (av.FFmpegError, OSError):
        return None
    if not pts_list:
        return None
    order = sorted(range(len(pts_list)), key=lambda index: (pts_list[index], index))
    ranks = [0] * len(pts_list)
    for display_index, decode_index in enumerate(order):
        ranks[decode_index] = display_index
    return ranks


def _frame_timings(
    source: str | BinaryIO, count: int
) -> tuple[list[tuple[int, int]], Fraction, int] | None:
    """Return relative PTS and duration for the first `count` frames in display order.

    Args:
        source: Path or readable binary stream of the source video.
        count: Number of leading displayed frames to inspect.

    Returns:
        `(timings, time_base, origin)` where each entry in `timings` is
        `(relative_pts, duration)` using the span to the next strictly later
        display timestamp when available (or the packet duration, falling back
        to the previous display step, at the tail), `time_base` is the source
        video stream time base, and `origin` is the first displayed frame's raw
        timestamp; or `None` if the stream cannot be read or lacks `count`
        leading frames with distinct, uninterrupted timestamps and positive
        durations.

    Example:
        ```pycon
        >>> import tempfile
        >>> from fractions import Fraction
        >>> from pathlib import Path
        >>> import av
        >>> import numpy as np
        >>> from supervision._cv2._video import _frame_timings
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     video_path = Path(tmp) / "vfr.mp4"
        ...     with av.open(str(video_path), mode="w") as container:
        ...         stream = container.add_stream("mpeg4", rate=10)
        ...         stream.width, stream.height, stream.pix_fmt = 16, 16, "yuv420p"
        ...         stream.time_base = Fraction(1, 1000)
        ...         for pts_ms in (0, 200, 1000):
        ...             frame = av.VideoFrame.from_ndarray(
        ...                 np.zeros((16, 16, 3), dtype=np.uint8), format="bgr24"
        ...             )
        ...             frame.pts = pts_ms
        ...             frame.time_base = Fraction(1, 1000)
        ...             for packet in stream.encode(frame):
        ...                 container.mux(packet)
        ...         for packet in stream.encode():
        ...             container.mux(packet)
        ...     result = _frame_timings(str(video_path), count=3)
        ...     assert result is not None
        ...     timings, time_base, _ = result
        ...     [round(float(pts * time_base), 1) for pts, _ in timings]
        [0.0, 0.2, 1.0]

        ```
    """
    if count <= 0:
        return None
    import av

    entries: list[tuple[int, int]] = []
    previous_dts: int | None = None
    latest_pts: int | None = None
    time_base: Fraction | None = None
    max_entries = count + 1 + _MAX_REORDERED_FRAMES
    try:
        with _open_read_container(source) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            if stream.time_base is None:
                return None
            time_base = Fraction(stream.time_base)
            is_vp8 = stream.codec_context.name == "vp8"
            for packet in container.demux(stream):
                if packet.size <= 0 or packet.is_discard:
                    continue
                if packet.dts is not None:
                    # Reject DTS regressions inside the processed prefix; tail
                    # anomalies only affect unprocessed trailing frames.
                    if previous_dts is not None and packet.dts < previous_dts:
                        if len(entries) >= count:
                            break
                        return None
                    previous_dts = int(packet.dts)
                if packet.pts is None:
                    if len(entries) >= count:
                        break
                    return None
                if is_vp8 and _is_hidden_vp8_packet(packet):
                    continue
                if latest_pts is None or packet.pts > latest_pts:
                    latest_pts = int(packet.pts)
                elif packet.is_keyframe:
                    # Stop cleanly if a later recording restarts PTS after the prefix.
                    if len(entries) >= count:
                        break
                    return None
                entries.append((int(packet.pts), int(packet.duration or 0)))
                if len(entries) >= max_entries:
                    break
    except (av.FFmpegError, OSError):
        return None
    if len(entries) < count or time_base is None:
        return None
    entries.sort(key=lambda item: item[0])
    if len({pts for pts, _ in entries[:count]}) != count:
        return None

    origin = entries[0][0]
    timings: list[tuple[int, int]] = []
    for index in range(count):
        pts, packet_duration = entries[index]
        # B-frame streams store decode-step durations on packets and Matroska
        # can omit them, so prefer the span to the next strictly later display
        # PTS (including the first frame past a cut) before falling back.
        next_pts = next(
            (
                candidate_pts
                for candidate_pts, _ in entries[index + 1 :]
                if candidate_pts > pts
            ),
            None,
        )
        duration = packet_duration if next_pts is None else next_pts - pts
        if duration <= 0 and index > 0:
            duration = pts - entries[index - 1][0]
        if duration <= 0:
            return None
        timings.append((pts - origin, duration))
    return timings, time_base, origin


def _copy_video_packets(
    video_container: Any,
    target_video: Any,
    output_video: Any,
    output_container: Any,
) -> float | None:
    """Copy encoded video packets zero-shifted and return computed duration.

    Args:
        video_container: Open PyAV container reading the processed video.
        target_video: Video stream inside `video_container`.
        output_video: Output video stream created in `output_container`.
        output_container: Open PyAV container writing the muxed output.

    Returns:
        Duration of the muxed video stream in seconds, or `None` when
        timestamps are missing.

    Example:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> import av
        >>> import numpy as np
        >>> from supervision._cv2._video import _copy_video_packets
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     src = Path(tmp) / "in.mp4"
        ...     dst = Path(tmp) / "out.mp4"
        ...     with av.open(str(src), mode="w") as out:
        ...         vs = out.add_stream("mpeg4", rate=10)
        ...         vs.width, vs.height, vs.pix_fmt = 16, 16, "yuv420p"
        ...         fr = av.VideoFrame.from_ndarray(
        ...             np.zeros((16, 16, 3), dtype=np.uint8), format="bgr24"
        ...         )
        ...         for _ in range(2):
        ...             for p in vs.encode(fr):
        ...                 out.mux(p)
        ...         for p in vs.encode():
        ...             out.mux(p)
        ...     with (
        ...         av.open(str(src), mode="r") as vc,
        ...         av.open(str(dst), mode="w") as oc,
        ...     ):
        ...         tv = vc.streams.video[0]
        ...         ov = oc.add_stream_from_template(tv)
        ...         dur = _copy_video_packets(vc, tv, ov, oc)
        ...     round(dur or 0.0, 1)
        0.2

        ```
    """
    # PyAV 15.1's `add_stream_from_template` leaves `time_base` unset, which
    # makes fixed-rate containers such as AVI fall back to 1/600 and emit
    # hundreds of empty drop frames when packets keep the source time base.
    if target_video.time_base is not None:
        output_video.time_base = target_video.time_base
    video_base: int | None = None
    video_duration: float | None = None
    for packet in video_container.demux(target_video):
        first_ts = packet.pts if packet.pts is not None else packet.dts
        if first_ts is None:
            continue
        if video_base is None:
            video_base = int(first_ts)
        packet.pts = None if packet.pts is None else packet.pts - video_base
        packet.dts = None if packet.dts is None else packet.dts - video_base
        packet.stream = output_video
        output_container.mux(packet)
        packet_end = packet.pts
        if packet_end is not None:
            packet_end += packet.duration or 0
            packet_seconds = _timestamp_seconds(packet_end, target_video.time_base)
            if packet_seconds is not None:
                video_duration = max(video_duration or 0.0, packet_seconds)
    return video_duration


def _mux_retimed_video_packets(
    video_container: Any,
    target_video: Any,
    output_video: Any,
    output_container: Any,
    timings: list[tuple[int, int]],
    ranks: list[int],
    source_time_base: Fraction,
) -> float | None:
    """Stream encoded video packets with source display timings and decode order.

    Args:
        video_container: Open PyAV container reading the processed video.
        target_video: Video stream inside `video_container`.
        output_video: Output video stream created in `output_container`.
        output_container: Open PyAV container writing the muxed output.
        timings: Relative `(pts, duration)` pairs indexed by display rank.
        ranks: Display-order rank for each packet in demux order.
        source_time_base: Time base matching `timings`.

    Returns:
        End timestamp of the final frame in seconds, or `None` when no
        packet is written.

    Raises:
        RuntimeError: If the number of non-flush packets demuxed from
            `target_video` does not match `len(ranks)`.

    Example:
        ```pycon
        >>> import tempfile
        >>> from fractions import Fraction
        >>> from pathlib import Path
        >>> import av
        >>> import numpy as np
        >>> from supervision._cv2._video import _mux_retimed_video_packets
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     src = Path(tmp) / "in.mp4"
        ...     dst = Path(tmp) / "out.mp4"
        ...     with av.open(str(src), mode="w") as out:
        ...         vs = out.add_stream("mpeg4", rate=10)
        ...         vs.width, vs.height, vs.pix_fmt = 16, 16, "yuv420p"
        ...         fr = av.VideoFrame.from_ndarray(
        ...             np.zeros((16, 16, 3), dtype=np.uint8), format="bgr24"
        ...         )
        ...         for _ in range(2):
        ...             for p in vs.encode(fr):
        ...                 out.mux(p)
        ...         for p in vs.encode():
        ...             out.mux(p)
        ...     tb = Fraction(1, 1000)
        ...     with (
        ...         av.open(str(src), mode="r") as vc,
        ...         av.open(str(dst), mode="w") as oc,
        ...     ):
        ...         tv = vc.streams.video[0]
        ...         ov = oc.add_stream_from_template(tv)
        ...         ov.time_base = tb
        ...         dur = _mux_retimed_video_packets(
        ...             vc, tv, ov, oc, [(0, 200), (200, 800)], [0, 1], tb
        ...         )
        ...     round(dur or 0.0, 1)
        1.0

        ```
    """
    # Keep DTS non-decreasing and <= PTS even when B-frames span a variable pause.
    decode_delay = max(
        (max(0, timings[idx][0] - timings[ranks[idx]][0]) for idx in range(len(ranks))),
        default=0,
    )
    video_duration: float | None = None
    packet_index = 0
    for packet in video_container.demux(target_video):
        if packet.pts is None and packet.dts is None:
            continue
        if packet_index >= len(ranks):
            raise RuntimeError(
                "Target video packet count changed while remuxing audio."
            )
        pts, duration = timings[ranks[packet_index]]
        packet.pts = pts
        packet.dts = timings[packet_index][0] - decode_delay
        packet.duration = duration
        packet.time_base = source_time_base
        packet.stream = output_video
        output_container.mux(packet)
        end_seconds = _timestamp_seconds(pts + duration, source_time_base)
        if end_seconds is not None:
            video_duration = max(video_duration or 0.0, end_seconds)
        packet_index += 1
    if packet_index != len(ranks):
        raise RuntimeError("Target video packet count changed while remuxing audio.")
    return video_duration


def _mux_audio(source_path: str, video_path: str) -> None:
    """Remux audio relative to the source video start, preserving its delay."""
    source_file: BinaryIO | None = None
    video_file: BinaryIO | None = None
    source_container: Any = None
    video_container: Any = None
    output_container: Any = None
    temporary_path: str | None = None
    try:
        import av

        video_file = open(video_path, "rb")
        try:
            source_file = open(source_path, "rb")
        except OSError:
            source_file = None

        if source_file is not None and not source_file.seekable():
            source_file.close()
            source_file = None

        ranks: list[int] | None = None
        timing: tuple[list[tuple[int, int]], Fraction, int] | None = None
        if source_file is not None and video_file.seekable():
            ranks = _packet_ranks(video_file)
            video_file.seek(0)
            if ranks is not None:
                timing = _frame_timings(source_file, len(ranks))
                source_file.seek(0)

        source_input: str | BinaryIO = (
            source_file if source_file is not None else source_path
        )
        source_container = av.open(source_input, mode="r")
        video_container = av.open(video_file, mode="r")
        if not source_container.streams.audio or not video_container.streams.video:
            logger.info("No audio or video stream available; leaving output unchanged")
            return

        source_audio = source_container.streams.audio[0]
        target_video = video_container.streams.video[0]
        suffix = Path(video_path).suffix
        with tempfile.NamedTemporaryFile(
            suffix=suffix, dir=str(Path(video_path).absolute().parent), delete=False
        ) as temporary_file:
            temporary_path = temporary_file.name

        output_container = av.open(temporary_path, mode="w")
        output_video = output_container.add_stream_from_template(target_video)
        output_audio = output_container.add_stream_from_template(source_audio)
        if source_audio.time_base is not None:
            output_audio.time_base = source_audio.time_base

        supports_vfr = bool(
            output_container.format.flags & av.format.Flags.variable_fps.value
        )

        # Preserve source frame presentation times in VFR containers so variable
        # cadences stay synced with audio; otherwise keep constant-rate timings.
        if supports_vfr and ranks is not None and timing is not None:
            timings, source_time_base, origin_pts = timing
            output_video.time_base = source_time_base
            video_duration = _mux_retimed_video_packets(
                video_container=video_container,
                target_video=target_video,
                output_video=output_video,
                output_container=output_container,
                timings=timings,
                ranks=ranks,
                source_time_base=source_time_base,
            )
            audio_base: int | None = round(
                origin_pts * source_time_base / source_audio.time_base
            )
        else:
            video_duration = _copy_video_packets(
                video_container=video_container,
                target_video=target_video,
                output_video=output_video,
                output_container=output_container,
            )
            audio_base = None
            if source_container.streams.video:
                source_video = source_container.streams.video[0]
                audio_base = round(
                    (source_video.start_time or 0)
                    * source_video.time_base
                    / source_audio.time_base
                )
        for packet in source_container.demux(source_audio):
            if packet.pts is None and packet.dts is None:
                continue
            if audio_base is None:
                audio_base = packet.pts if packet.pts is not None else packet.dts
            if audio_base is None:
                continue
            relative_pts = None if packet.pts is None else packet.pts - audio_base
            relative_seconds = _timestamp_seconds(relative_pts, source_audio.time_base)
            # Stop copying audio at the video's end, like ffmpeg's `-shortest`.
            if (
                # Both times are known; a missing timestamp never stops the copy.
                video_duration is not None
                and relative_seconds is not None
                # The packet starts at or after the end of the video.
                and relative_seconds >= video_duration
            ):
                break
            packet.pts = relative_pts
            packet.dts = None if packet.dts is None else packet.dts - audio_base
            packet.stream = output_audio
            output_container.mux(packet)

        output_container.close()
        output_container = None
        video_container.close()
        video_container = None
        video_file.close()
        video_file = None
        source_container.close()
        source_container = None
        if source_file is not None:
            source_file.close()
            source_file = None
        os.replace(temporary_path, video_path)
        temporary_path = None
    except Exception as exc:
        logger.warning("Audio remuxing failed: %s. Output video has no audio.", exc)
    finally:
        # Cleanup runs best-effort: a failing close/remove here must not mask the
        # primary result or replace the original exception handled above.
        if output_container is not None:
            _best_effort_cleanup(output_container.close, "closing output container")
        if video_container is not None:
            _best_effort_cleanup(video_container.close, "closing video container")
        if video_file is not None:
            _best_effort_cleanup(video_file.close, "closing video file")
        if source_container is not None:
            _best_effort_cleanup(source_container.close, "closing source container")
        if source_file is not None:
            _best_effort_cleanup(source_file.close, "closing source file")
        if temporary_path is not None and os.path.exists(temporary_path):
            leftover_path = temporary_path
            _best_effort_cleanup(
                lambda: os.remove(leftover_path), "removing temporary file"
            )
