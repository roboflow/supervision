"""Iterate over the frames of a video file.

Purpose: Provide :func:`~supervision.video.frames.get_video_frames_generator`.
Scope: Validate the requested range, seek, decode frames and optionally prefetch
them on a reader thread. Usage: Iterate over the generator. Outputs: BGR frames as
NumPy arrays. Failure: Invalid ranges and unreadable files raise errors. Used by:
The package-level video API and :func:`~supervision.video.process.process_video`.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Generator
from queue import Empty, Full, Queue
from sys import platform
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision._cv2._video import _leading_frame_times, _VideoCapture
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

# Largest difference, in milliseconds, between two timestamps of the same frame.
_SAME_FRAME_TOLERANCE_MS = 1e-4
# Smallest time, in milliseconds, between two frames that a position can tell apart.
# Recent OpenCV versions round a position to a whole microsecond.
_MIN_FRAME_GAP_MS = 1e-3
# OpenCV searches for a keyframe 16 frames before the index it is given, then counts
# frames from there.
_FRAMES_BEHIND_KEYFRAME = 17
# Keyframes tried before counting frames from the start of the file instead.
_MAX_SEEK_ATTEMPTS = 3


def _raise_on_decode_error(video: cv2.VideoCapture, source_path: str) -> None:
    """Raise a stored fallback decoder error after a capture operation fails.

    Args:
        video: Capture whose last operation failed.
        source_path: Path used to identify the video in an error message.

    Raises:
        RuntimeError: If the fallback capture recorded an error.

    Example:
        ```python
        if not capture.grab():
            _raise_on_decode_error(capture, source_path)
        ```
    """
    if isinstance(video, _VideoCapture):
        error = video.error
        if error is not None:
            raise RuntimeError(f"Failed to decode video at {source_path}") from error


def _grab_frames(video: cv2.VideoCapture, source_path: str, count: int) -> None:
    """Skip `count` frames, or fewer when the stream ends first.

    Args:
        video: Open capture to advance.
        source_path: Path used to identify the video in an error message.
        count: Number of frames to skip.

    Raises:
        RuntimeError: If the fallback capture recorded a decoder error.

    Example:
        ```python
        capture = cv2.VideoCapture("video.mp4")
        _grab_frames(capture, "video.mp4", count=10)
        success, frame = capture.read()  # frame 10
        ```
    """
    for _ in range(count):
        if not video.grab():
            _raise_on_decode_error(video, source_path)
            break


def _seek_opencv_capture(video: cv2.VideoCapture, source_path: str, start: int) -> bool:
    """Move a newly opened OpenCV capture so that its next read returns frame `start`.

    OpenCV turns a frame index into a time with the average frame rate, so on a video
    with a variable frame rate `CAP_PROP_POS_FRAMES` selects another frame, and it can
    land a whole keyframe interval late in MPEG-TS. The capture is therefore moved just
    behind an earlier keyframe, then forward to the timestamp of the frame before
    `start`.

    Args:
        video: Capture from which no frame has been read yet.
        source_path: Path of the file that `video` reads.
        start: Index of the frame to read next, at least one.

    Returns:
        Whether the position is confirmed. If not, the capture is at an unknown frame
        and has to be reopened.

    Example:
        ```python
        capture = cv2.VideoCapture("video.mp4")
        if _seek_opencv_capture(capture, "video.mp4", start=100):
            success, frame = capture.read()  # frame 100
        ```
    """
    # The video has no frame `start` when `start` is its frame count.
    timing = _leading_frame_times(source_path, start + 1, min_count=start)
    if timing is None:
        return False
    times, keyframes = timing
    frame_times = times[:start]
    target = frame_times[-1]
    # A frame shown almost at the same time as the target would be taken for it.
    neighbors = [*frame_times[-2:-1], *times[start:]]
    if any(abs(time - target) < _MIN_FRAME_GAP_MS for time in neighbors):
        return False
    # The timestamps count packets. Leading packets that cannot be decoded, or two
    # packets per frame, show up as a mismatch in the first frames.
    for frame_time in frame_times[:2]:
        if not video.grab():
            return False
        position = video.get(cv2.CAP_PROP_POS_MSEC)
        if abs(position - frame_time) > _SAME_FRAME_TOLERANCE_MS:
            return False

    frames_per_ms = video.get(cv2.CAP_PROP_FPS) / 1000
    # Without a keyframe to seek to, the capture is already as close as it can get.
    last_usable = start - 1 - _FRAMES_BEHIND_KEYFRAME
    usable = [index for index in keyframes if 0 < index <= last_usable]
    # OpenCV can stop at a later keyframe, so go back one at a time.
    for keyframe in reversed(usable[-_MAX_SEEK_ATTEMPTS:]):
        index = round(frame_times[keyframe] * frames_per_ms) + _FRAMES_BEHIND_KEYFRAME
        if not video.set(cv2.CAP_PROP_POS_FRAMES, index) or not video.grab():
            return False
        if video.get(cv2.CAP_PROP_POS_MSEC) <= target + _SAME_FRAME_TOLERANCE_MS:
            break
    remaining = target - float(video.get(cv2.CAP_PROP_POS_MSEC))
    while remaining > _SAME_FRAME_TOLERANCE_MS and video.grab():
        remaining = target - float(video.get(cv2.CAP_PROP_POS_MSEC))
    return abs(remaining) <= _SAME_FRAME_TOLERANCE_MS


def _validate_and_setup_video(
    source_path: str, start: int, end: int | None, iterative_seek: bool = False
) -> tuple[cv2.VideoCapture, int, int | None]:
    """Open a video, position it at `start`, and return it with the frame range.

    An `end` of `None` is kept, so the caller reads until the stream runs out. Setup
    failures release the capture before propagating the original error.
    """
    video = cv2.VideoCapture(source_path)
    try:
        if not video.isOpened():
            raise Exception(f"Could not open video at {source_path}")
        # OpenCV estimates the frame count from container metadata. A WebM without a
        # duration, as browsers record it, reports a huge negative count, and a
        # variable frame rate video can report fewer frames than it holds, so the
        # count only rejects an `end` when it is positive and never bounds the read.
        # It is read only when needed: the PyAV fallback decodes the whole video a
        # second time when the container metadata lacks a count.
        start = max(start, 0)
        # Needed to check an `end` or to trust `set()` for a positive `start`.
        needs_frame_count = end is not None or (start > 0 and not iterative_seek)
        total_frames = (
            int(video.get(cv2.CAP_PROP_FRAME_COUNT)) if needs_frame_count else 0
        )
        if end is not None and 0 < total_frames < end:
            raise Exception("Requested frames are outbound")
        if end is not None and start >= end:
            return video, start, end
        # `set()` cannot be trusted past a positive frame count: the PyAV fallback
        # returns False without moving when `start` exceeds the count, and OpenCV
        # returns True without moving on a duration-less WebM. Grabbing frames lands
        # on `start` or runs out with the stream, so the first read is labelled right.
        seek_by_grabbing = iterative_seek or not 0 < start <= total_frames

        if seek_by_grabbing:
            _grab_frames(video, source_path, start)
        elif isinstance(video, _VideoCapture) or not os.path.isfile(source_path):
            # The PyAV fallback counts decoded frames, so its position is exact. Only
            # local files are reopened, so a URL is not fetched twice.
            if not video.set(cv2.CAP_PROP_POS_FRAMES, start):
                _raise_on_decode_error(video, source_path)
        elif platform == "darwin":
            # PyAV's timestamp reader would load a second libavdevice (GH-2505).
            _grab_frames(video, source_path, int(start))
        # `seconds * fps` is a float; its fraction is dropped, as `set()` does. The
        # capture is already at frame 0.
        elif start >= 1 and not _seek_opencv_capture(
            video, os.fsdecode(source_path), int(start)
        ):
            video.release()
            video = cv2.VideoCapture(source_path)
            # The file can be removed or replaced between the two opens.
            if not video.isOpened():
                raise Exception(f"Could not open video at {source_path}")
            _grab_frames(video, source_path, int(start))
    except BaseException:
        try:
            video.release()
        except Exception:
            logger.exception("Failed to release video capture after a setup error.")
        raise

    return video, start, end


def get_video_frames_generator(
    source_path: str,
    stride: int = 1,
    start: int = 0,
    end: int | None = None,
    iterative_seek: bool = False,
    prefetch: int = 0,
) -> Generator[npt.NDArray[np.uint8], None, None]:
    """Get a generator that yields the frames of the video.

    Args:
        source_path: The path of the video file.
        stride: Indicates the interval at which frames are returned,
            skipping stride - 1 frames between each.
        start: Indicates the starting position from which
            video should generate frames
        end: Indicates the ending position at which video
            should stop generating frames. If None, video will be read to the end.
            A zero or negative frame count reported by the container means the
            count is unknown: `end` is not checked against it, and reading stops
            at `end` or at the stream end, whichever comes first.
            Without OpenCV, when the container stores no frame count, setting `end`
            decodes the video once to count its frames, even for an empty range.
        iterative_seek: If True, the generator will seek to the
            `start` frame by grabbing each frame, which takes longer the further
            `start` is. This is a workaround for videos that don't open at all when
            you set the `start` value. If False, the generator jumps close to `start`
            where it can. It still goes through every earlier frame, and is no faster,
            for local files on macOS, without OpenCV, and when the position of `start`
            cannot be confirmed.
        prefetch: If > 0, decode frames in a background thread and buffer up to
            this many frames in a bounded queue. Useful when the consumer (e.g.
            CPU inference) is the bottleneck and can overlap with decode I/O.
            This works best when the consumer releases the GIL during frame
            processing (common for numpy/PyTorch/ONNX C-extension calls). Pure
            Python per-frame consumers that hold the GIL (for example, heavy
            Python loops, PIL usage, or pandas `apply`) usually see little
            speedup.
            Default 0 keeps the original synchronous behaviour unchanged. Note:
            each buffered frame occupies width x height x 3 bytes of uncompressed
            memory; use
            :meth:`~supervision.video.info.VideoInfo.from_video_path`
            to size appropriately.

    Returns:
        A generator that yields the frames of the video.

    Raises:
        Exception: If the video cannot be opened (raised on first iteration). Wrapped
            in `RuntimeError` when `prefetch` > 0.
        Exception: If `end` exceeds a positive frame count reported by the
            container (raised on first iteration). Wrapped in `RuntimeError` when
            `prefetch` > 0.
        Exception: If capture release fails without an earlier decoding error.
            Wrapped in `RuntimeError` when `prefetch` > 0.
        ValueError: If `stride` is less than 1, raised on first iteration.
        ValueError: If `prefetch` is negative, raised on first iteration.
        RuntimeError: If the PyAV fallback records a decoder error while
            seeking, reading, or skipping frames. The original error is retained
            in the exception cause chain.
        RuntimeError: If `prefetch` is greater than 0 and the background reader
            thread encounters a decode/open error, raised as
            `RuntimeError(f"Reader thread raised: {item!r}") from item`. Errors are
            drained after buffered frames, so when `prefetch` > 0 the consumer may
            yield up to `prefetch` additional good frames before the exception is
            raised. If capture release also fails after a decoding error, the
            cleanup failure is logged and the original decoding error is preserved.

    Note:
        If OpenCV reports a decode failure as end of stream, iteration ends
        silently.

        For live camera streams, use `cv2.VideoCapture` with an integer device
        index directly.
        :func:`~supervision.video.frames.get_video_frames_generator` is designed
        for file-based
        sources; `cv2.VideoCapture` must be released by the caller when done.
        This requires OpenCV to be installed — the PyAV-based fallback used
        when OpenCV is unavailable only supports file paths, not webcam device
        indexes; passing an integer source to it always leaves the capture
        closed (`isOpened()` returns `False`):

        ```python
        from supervision import _cv2 as cv2

        cap = cv2.VideoCapture(0)  # 0 = default webcam
        try:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    break
                ...  # process frame
        finally:
            cap.release()
        ```

    Examples:
        ```python
        import supervision as sv

        for frame in sv.get_video_frames_generator(source_path="<SOURCE_VIDEO_PATH>"):
            ...

        # Prefetch frames in a background thread to overlap I/O with CPU inference:
        for frame in sv.get_video_frames_generator(
            source_path="<SOURCE_VIDEO_PATH>", prefetch=8
        ):
            ...
        ```
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}")
    if prefetch < 0:
        raise ValueError(f"prefetch must be >= 0, got {prefetch!r}")
    if prefetch > 0:
        yield from _prefetched_frames_generator(
            source_path=source_path,
            stride=stride,
            start=start,
            end=end,
            iterative_seek=iterative_seek,
            prefetch=prefetch,
        )
        return

    video, start, end = _validate_and_setup_video(
        source_path, start, end, iterative_seek
    )
    frame_position = start
    decoding_failed = False
    try:
        while end is None or frame_position < end:
            success, frame = video.read()
            if not success:
                _raise_on_decode_error(video, source_path)
                break
            if frame is not None:
                yield cast(npt.NDArray[np.uint8], frame)
            skip_count = stride - 1
            if end is not None:
                skip_count = min(skip_count, end - frame_position - 1)
            for _ in range(skip_count):
                success = video.grab()
                if not success:
                    _raise_on_decode_error(video, source_path)
                    break
            frame_position += stride
    except Exception:
        decoding_failed = True
        raise
    finally:
        try:
            video.release()
        except Exception:
            # A secondary release error must not replace the pending decode error;
            # cleanup-only failures still propagate, including during generator close.
            if not decoding_failed:
                raise
            logger.exception("Failed to release video capture after a decoding error.")


def _prefetched_frames_generator(
    source_path: str,
    stride: int,
    start: int,
    end: int | None,
    iterative_seek: bool,
    prefetch: int,
) -> Generator[npt.NDArray[np.uint8], None, None]:
    """Read frames into a bounded queue on a daemon thread.

    Sentinel protocol: None = normal EOF, Exception instance = reader error.
    """
    frame_queue: Queue[npt.NDArray[np.uint8] | BaseException | None] = Queue(
        maxsize=prefetch
    )
    stop_event = threading.Event()

    def reader() -> None:
        sentinel: BaseException | None = None
        try:
            for frame in get_video_frames_generator(
                source_path=source_path,
                stride=stride,
                start=start,
                end=end,
                iterative_seek=iterative_seek,
                prefetch=0,
            ):
                if stop_event.is_set():
                    return
                while True:
                    try:
                        frame_queue.put(frame, timeout=0.1)
                        break
                    except Full:
                        if stop_event.is_set():
                            return
        except Exception as exc:
            sentinel = exc
        finally:
            while not stop_event.is_set():
                try:
                    frame_queue.put(sentinel, timeout=0.1)
                    return
                except Full:
                    pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = frame_queue.get(timeout=0.5)
            except Empty:
                if not thread.is_alive():
                    break
                continue
            if isinstance(item, BaseException):
                raise RuntimeError(f"Reader thread raised: {item!r}") from item
            if item is None:
                break
            yield item
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
