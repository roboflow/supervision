"""Tests for frame iteration, seeking and capture cleanup."""

import os
import sys
import threading
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from fractions import Fraction
from itertools import islice
from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import numpy.typing as npt
import pytest

from supervision import _cv2 as cv2
from supervision.video.frames import get_video_frames_generator
from tests.helpers import run_python_source

#: Skips tests that write an H.264 video, which some FFmpeg builds cannot encode.
_requires_libx264 = pytest.mark.skipif(
    "libx264" not in av.codecs_available,
    reason="Requires a PyAV build with the libx264 encoder",
)


@pytest.fixture
def timestamp_seek(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the non-macOS timestamp seek path on any OpenCV test host."""
    monkeypatch.setattr("supervision.video.frames.platform", "linux")


class TestVideoGeneratorSetupCleanup:
    @pytest.fixture
    def open_capture(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> Generator[Callable[[str], Mock], None, None]:
        """Retain real captures so garbage collection cannot hide a leak.

        Each is closed after the test, even when the test makes `release` fail.
        """
        real_captures: list[cv2.VideoCapture] = []

        def open_wrapped(path: str) -> Mock:
            """Open a video and hand the wrapped capture to the generator."""
            real_captures.append(cv2.VideoCapture(path))
            capture = Mock(wraps=real_captures[-1])
            monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)
            return capture

        yield open_wrapped
        for real_capture in real_captures:
            real_capture.release()

    @pytest.fixture
    def capture(
        self, dummy_video_path: str, open_capture: Callable[[str], Mock]
    ) -> Mock:
        """Wrap the real capture of the ten-frame video."""
        return open_capture(dummy_video_path)

    @pytest.mark.parametrize("prefetch", [0, 2])
    def test_releases_capture_when_end_is_outbound(
        self, dummy_video_path: str, capture: Mock, prefetch: int
    ) -> None:
        """Rejecting a range beyond the real video closes its capture."""
        frames = get_video_frames_generator(dummy_video_path, end=11, prefetch=prefetch)

        with pytest.raises(Exception, match="Requested frames are outbound"):
            next(frames)

        assert not capture.isOpened()
        capture.release.assert_called_once_with()

    @pytest.fixture
    def setup_video_path(
        self,
        operation: str,
        dummy_video_path: str,
        tmp_path: Path,
        request: pytest.FixtureRequest,
    ) -> str:
        """Return a video on which setup runs the capture operation under test.

        Only the timestamp seek calls `set`, and it needs an earlier keyframe.
        """
        if operation != "set":
            return dummy_video_path
        request.getfixturevalue("timestamp_seek")
        return _write_timed_video(
            tmp_path / "video.mp4", range(0, 1600, 40), keyframe_interval=5
        )

    @pytest.mark.parametrize("prefetch", [0, 2])
    @pytest.mark.parametrize(
        "operation",
        ["isOpened", "get", pytest.param("set", marks=_requires_libx264), "grab"],
    )
    @pytest.mark.parametrize("release_fails", [False, True])
    def test_preserves_setup_error_and_releases_capture(
        self,
        setup_video_path: str,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
        open_capture: Callable[[str], Mock],
        prefetch: int,
        operation: str,
        release_fails: bool,
    ) -> None:
        """Backend setup errors close the real capture and survive release errors."""
        capture = open_capture(setup_video_path)
        setup_error = OSError("backend setup failed")
        cleanup_error = OSError("backend release failed")
        getattr(capture, operation).side_effect = setup_error
        if release_fails:
            capture.release.side_effect = cleanup_error
        monkeypatch.setattr(
            "supervision.video.frames.logger.handlers", [caplog.handler]
        )
        frames = get_video_frames_generator(
            setup_video_path,
            start=30,
            iterative_seek=operation == "grab",
            prefetch=prefetch,
        )

        with pytest.raises((OSError, RuntimeError)) as exc_info:
            next(frames)

        error = exc_info.value.__cause__ if prefetch else exc_info.value
        assert error is setup_error
        capture.release.assert_called_once_with()
        if release_fails:
            assert any(
                record.exc_info is not None and record.exc_info[1] is cleanup_error
                for record in caplog.records
            )
        elif operation != "isOpened":
            assert not capture.isOpened()

    @pytest.mark.parametrize(
        "error_type",
        [
            pytest.param(KeyboardInterrupt, id="keyboard-interrupt"),
            pytest.param(SystemExit, id="system-exit"),
            pytest.param(GeneratorExit, id="generator-exit"),
        ],
    )
    def test_releases_capture_when_setup_is_interrupted(
        self, dummy_video_path: str, capture: Mock, error_type: type[BaseException]
    ) -> None:
        """Cancellation during synchronous setup releases the retained capture."""
        error = error_type()
        capture.get.side_effect = error
        frames = get_video_frames_generator(dummy_video_path, start=1)

        with pytest.raises(error_type) as exc_info:
            next(frames)

        assert exc_info.value is error
        assert not capture.isOpened()
        capture.release.assert_called_once_with()

    @pytest.mark.parametrize("prefetch", [0, 2])
    def test_transfers_capture_to_generator_after_successful_setup(
        self, dummy_video_path: str, capture: Mock, prefetch: int
    ) -> None:
        """Successful setup leaves the capture usable until iteration finishes."""
        frames = get_video_frames_generator(
            dummy_video_path, start=2, end=5, prefetch=prefetch
        )

        result = list(frames)

        assert len(result) == 3
        assert all(frame.shape == (480, 640, 3) for frame in result)
        assert not capture.isOpened()
        capture.release.assert_called_once_with()


@pytest.mark.parametrize(
    ("stride", "start", "end", "expected_count"),
    [
        pytest.param(1, 0, None, 10, id="whole-video"),
        # Stride skips frames, allowing faster processing of high-FPS videos.
        pytest.param(2, 0, None, 5, id="stride"),
        # Only frames within requested range are yielded.
        pytest.param(1, 2, 5, 3, id="start-end"),
    ],
)
def test_get_video_frames_generator_yields_requested_frames(
    dummy_video_path: str,
    stride: int,
    start: int,
    end: int | None,
    expected_count: int,
) -> None:
    """Requested frames are yielded as NumPy arrays of source shape."""
    generator = get_video_frames_generator(
        dummy_video_path, stride=stride, start=start, end=end
    )

    frames = list(generator)

    assert len(frames) == expected_count
    assert all(isinstance(frame, np.ndarray) for frame in frames)
    assert all(frame.shape == (480, 640, 3) for frame in frames)


def test_get_video_frames_generator_prefetch_propagates_decode_errors(
    tmp_path: Path,
) -> None:
    """Verify that reader-thread exceptions reach the consumer, not get swallowed.

    Scenario: Passing a non-existent file path to the prefetch path so the reader
        thread fails immediately on video open.
    Expected: The exception propagates to the consumer and is raised as a
        RuntimeError wrapping the original error; the consumer does not hang.
    """
    missing_path = str(tmp_path / "does_not_exist.mp4")
    with pytest.raises(RuntimeError) as exc_info:
        list(get_video_frames_generator(missing_path, prefetch=4))
    assert exc_info.value.__cause__ is not None


def test_get_video_frames_generator_prefetch_early_termination(
    dummy_video_path: str,
) -> None:
    """Verify that breaking out of the prefetched generator does not block reuse.

    Scenario: Consuming only 3 frames from a 10-frame video with prefetch=4, then
        creating a fresh generator on the same file.
    Expected: The break exits cleanly without hanging; a new generator on the same
        file yields all 10 frames normally.
    """
    taken = []
    for frame in get_video_frames_generator(dummy_video_path, prefetch=4):
        taken.append(frame)
        if len(taken) >= 3:
            break
    assert len(taken) == 3
    # A fresh generator on the same file must still work normally.
    assert len(list(get_video_frames_generator(dummy_video_path, prefetch=4))) == 10


@pytest.mark.parametrize(
    ("prefetch", "stride", "start", "end", "expected_count"),
    [
        pytest.param(4, 1, 0, None, 10, id="whole-video"),
        # prefetch=1 forces reader to block after every frame: maximum backpressure.
        pytest.param(1, 1, 0, None, 10, id="minimum-queue"),
        pytest.param(4, 2, 0, None, 5, id="stride2"),
        pytest.param(4, 1, 2, 7, 5, id="start2_end7"),
        pytest.param(4, 2, 2, 8, 3, id="stride2_start2_end8"),
    ],
)
def test_get_video_frames_generator_prefetch_matches_sync(
    numbered_video_path: str,
    prefetch: int,
    stride: int,
    start: int,
    end: int | None,
    expected_count: int,
) -> None:
    """Prefetched frames match the requested indices and the synchronous output."""
    sync_frames = list(
        get_video_frames_generator(
            numbered_video_path, stride=stride, start=start, end=end
        )
    )
    prefetched_frames = list(
        get_video_frames_generator(
            numbered_video_path, stride=stride, start=start, end=end, prefetch=prefetch
        )
    )

    assert len(prefetched_frames) == len(sync_frames) == expected_count
    np.testing.assert_array_equal(prefetched_frames, sync_frames)
    indices = [round(float(frame.mean()) / 25) for frame in prefetched_frames]
    assert indices == list(range(start, 10 if end is None else end, stride))


def test_get_video_frames_generator_releases_on_early_break(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that the capture is released when a consumer breaks out early.

    Scenario: A consumer iterates one frame then abandons the generator, raising
    GeneratorExit at the yield point.
    Expected: The `try/finally` guard still calls `release()`, avoiding a decoder
    leak.
    """

    class FakeCapture:
        """Yield frames until the consumer explicitly closes its generator."""

        def __init__(self) -> None:
            """Track whether the generator has released its capture."""
            self.released = False

        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Provide a frame on every read."""
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        def grab(self) -> bool:
            """Allow stride handling to skip a frame."""
            return True

        def release(self) -> None:
            """Record that the generator released its capture."""
            self.released = True

    fake_capture = FakeCapture()
    monkeypatch.setattr(
        "supervision.video.frames._validate_and_setup_video",
        lambda *args, **kwargs: (fake_capture, 0, 100),
    )

    generator = get_video_frames_generator("dummy")
    next(generator)
    generator.close()

    assert fake_capture.released


def test_get_video_frames_generator_prefetch_negative_raises(
    dummy_video_path: str,
) -> None:
    """Negative prefetch raises ValueError when the generator is first consumed.

    Scenario: Creating get_video_frames_generator with prefetch=-1 and pulling the
        first item; because the function is a generator, the guard fires on the first
        `next()`, not at call time.
    Expected: A ValueError naming the invalid prefetch value is raised.
    """
    generator = get_video_frames_generator(dummy_video_path, prefetch=-1)
    with pytest.raises(ValueError, match="prefetch must be >= 0"):
        next(generator)


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("stride", [0, -1])
def test_get_video_frames_generator_rejects_nonpositive_stride(
    dummy_video_path: str, stride: int, prefetch: int
) -> None:
    """Reject nonpositive stride before yielding frames in either reading mode."""
    generator = get_video_frames_generator(
        dummy_video_path, stride=stride, end=2, prefetch=prefetch
    )

    with pytest.raises(ValueError, match="stride must be >= 1"):
        next(generator)


def test_get_video_frames_generator_prefetch_stride_early_termination(
    dummy_video_path: str,
) -> None:
    """Breaking early with stride>1 and prefetch>0 exits cleanly without hanging.

    Scenario: Consuming only 2 frames from a 10-frame video with stride=2 and
        prefetch=4, then creating a fresh strided prefetch generator on the same file.
    Expected: The break exits cleanly (no hang); exactly 2 valid frames are taken, and
        a fresh strided prefetch generator still yields all 5 strided frames.
    """
    taken = []
    for frame in get_video_frames_generator(dummy_video_path, stride=2, prefetch=4):
        taken.append(frame)
        if len(taken) >= 2:
            break
    assert len(taken) == 2
    assert all(isinstance(f, np.ndarray) and f.shape == (480, 640, 3) for f in taken)
    # A fresh strided prefetch generator on the same file must still work fully.
    fresh = get_video_frames_generator(dummy_video_path, stride=2, prefetch=4)
    assert len(list(fresh)) == 5


def test_get_video_frames_generator_prefetch_consumer_exception_cleans_up_thread(
    dummy_video_path: str,
) -> None:
    """A consumer exception propagates and the prefetch reader thread is cleaned up.

    Scenario: Raising inside the for-loop body while iterating a prefetch=4 generator,
        so the anonymous generator is closed as the exception unwinds.
    Expected: The RuntimeError propagates to the caller, and the reader thread is
        joined by the generator's finally (active thread count returns to baseline).
    """

    def consume_then_raise() -> None:
        """Consume the prefetch generator and raise from inside the loop body."""
        for _frame in get_video_frames_generator(dummy_video_path, prefetch=4):
            raise RuntimeError("consumer boom")

    baseline_threads = threading.active_count()
    with pytest.raises(RuntimeError, match="consumer boom"):
        consume_then_raise()
    assert threading.active_count() == baseline_threads


def test_get_video_frames_generator_prefetch_reader_outlives_join(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reader stuck in a slow read must not make the outer generator hang on close.

    Scenario: The background reader blocks in a slow `read()` that outlives the
        generator's `finally: thread.join(timeout=2.0)`; the consumer closes the
        generator after one frame.
    Expected: `close()` returns without hanging or raising — the bounded join gives up
        and the daemon reader is left to exit on its own.
    """

    class SlowCapture:
        """Fake capture that serves one frame then blocks on the next read."""

        def __init__(self) -> None:
            self.released = False
            self.calls = 0
            self.block = threading.Event()

        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Return one frame, then block on subsequent reads to simulate a hang."""
            self.calls += 1
            if self.calls == 1:
                return True, np.zeros((2, 2, 3), dtype=np.uint8)
            self.block.wait(timeout=10.0)
            return False, None

        def grab(self) -> bool:
            """Report a successful grab so stride handling proceeds."""
            return True

        def release(self) -> None:
            """Record that the capture was released."""
            self.released = True

    slow_capture = SlowCapture()
    monkeypatch.setattr(
        "supervision.video.frames._validate_and_setup_video",
        lambda *args, **kwargs: (slow_capture, 0, 100),
    )

    generator = get_video_frames_generator("dummy", prefetch=4)
    first_frame = next(generator)
    start = time.monotonic()
    generator.close()
    elapsed = time.monotonic() - start
    # Release the daemon reader so it can exit cleanly after the test.
    slow_capture.block.set()

    assert isinstance(first_frame, np.ndarray)
    assert elapsed < 5.0


def test_get_video_frames_generator_prefetch_yields_buffered_frames_before_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Frames already decoded before a mid-stream failure are yielded, then raised.

    Scenario: A fake capture successfully reads 3 frames, then raises on the 4th
        `read()` call, with `prefetch=4` so all 3 good frames fit in the queue ahead
        of the sentinel.
    Expected: The consumer receives exactly the 3 good frames in order, then the
        wrapping `RuntimeError` — matching the documented "buffered frames before
        RuntimeError" ordering guarantee.
    """

    class FailAfterNCapture:
        """Fake capture that serves N frames then raises on the next read."""

        def __init__(self, good_reads: int) -> None:
            self.good_reads = good_reads
            self.calls = 0
            self.released = False

        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Return a frame for the first `good_reads` calls, then raise."""
            self.calls += 1
            if self.calls <= self.good_reads:
                return True, np.full((2, 2, 3), self.calls, dtype=np.uint8)
            raise OSError("simulated mid-stream decode failure")

        def grab(self) -> bool:
            """Report a successful grab so stride handling proceeds."""
            return True

        def release(self) -> None:
            """Record that the capture was released."""
            self.released = True

    fake_capture = FailAfterNCapture(good_reads=3)
    monkeypatch.setattr(
        "supervision.video.frames._validate_and_setup_video",
        lambda *args, **kwargs: (fake_capture, 0, 100),
    )

    collected = []

    def consume() -> None:
        """Drain the generator into `collected`, letting the error propagate."""
        for frame in get_video_frames_generator("dummy", prefetch=4):
            collected.append(frame)

    with pytest.raises(RuntimeError) as exc_info:
        consume()
    assert len(collected) == 3
    assert isinstance(exc_info.value.__cause__, OSError)


def test_get_video_frames_generator_prefetch_zero_frame_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The prefetch path yields nothing and returns cleanly for a zero-frame video.

    Scenario: A fake capture reports failure on the very first `read()`, simulating
        an empty video, with `prefetch=4`.
    Expected: The generator yields no frames and returns without hanging on the
        initial `frame_queue.get`/`thread.is_alive()` poll.
    """

    class EmptyCapture:
        """Fake capture that yields zero frames."""

        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Report immediate end-of-stream."""
            return False, None

        def grab(self) -> bool:
            """Report a successful grab so stride handling proceeds."""
            return True

        def release(self) -> None:
            """No-op release for the empty-video fake."""
            pass

    monkeypatch.setattr(
        "supervision.video.frames._validate_and_setup_video",
        lambda *args, **kwargs: (EmptyCapture(), 0, 100),
    )

    frames = list(get_video_frames_generator("dummy", prefetch=4))

    assert frames == []


@pytest.fixture
def numbered_video_path(tmp_path: Path) -> str:
    """Write a 10-frame video whose frame `i` is filled with intensity `25 * i`."""
    path = str(tmp_path / "numbered_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, 25, (64, 48))
    for frame_index in range(10):
        out.write(np.full((48, 64, 3), 25 * frame_index, dtype=np.uint8))
    out.release()
    return path


@pytest.mark.parametrize("iterative_seek", [False, True])
@pytest.mark.parametrize(
    ("start", "end", "stride", "expected_frame_indices"),
    [
        pytest.param(2, 5, 1, [2, 3, 4], id="range-longer-than-start"),
        pytest.param(4, 6, 1, [4, 5], id="range-shorter-than-start"),
        pytest.param(2, 8, 2, [2, 4, 6], id="with-stride"),
    ],
)
def test_get_video_frames_generator_stops_at_end_after_seeking_to_start(
    numbered_video_path: str,
    start: int,
    end: int,
    stride: int,
    iterative_seek: bool,
    expected_frame_indices: list[int],
) -> None:
    """Frames from `start` up to `end` are yielded whichever way `start` is sought."""
    frames = get_video_frames_generator(
        numbered_video_path,
        stride=stride,
        start=start,
        end=end,
        iterative_seek=iterative_seek,
    )

    frame_indices = [round(float(frame.mean()) / 25) for frame in frames]

    assert frame_indices == expected_frame_indices


class _UnreliableCountCapture:
    """Fake capture that decodes `frame_count` frames but reports `reported_count`.

    OpenCV estimates `CAP_PROP_FRAME_COUNT` from container metadata. A WebM with no
    duration, as written by a browser's `MediaRecorder`, reports a huge negative count,
    and a variable frame rate MKV or WebM can report fewer frames than it holds.
    """

    def __init__(self, frame_count: int, reported_count: float) -> None:
        """Set the decoded and reported frame counts."""
        self.frame_count = frame_count
        self.reported_count = reported_count
        self.position = 0

    def isOpened(self) -> bool:
        """Report the capture as open."""
        return True

    def get(self, property_id: int) -> float:
        """Return the unreliable frame count estimate."""
        assert property_id == cv2.CAP_PROP_FRAME_COUNT
        return self.reported_count

    def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
        """Decode the next frame, filled with its index, until the stream ends."""
        if self.position >= self.frame_count:
            return False, None
        frame = np.full((2, 2, 3), self.position, dtype=np.uint8)
        self.position += 1
        return True, frame

    def grab(self) -> bool:
        """Skip the next frame."""
        success, _ = self.read()
        return success

    def release(self) -> None:
        """No-op release for the fake capture."""
        pass


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize(
    ("reported_count", "end", "expected_frame_indices"),
    [
        pytest.param(-2.767e17, None, [0, 1, 2, 3, 4], id="negative-count"),
        pytest.param(0, None, [0, 1, 2, 3, 4], id="zero-count"),
        pytest.param(3, None, [0, 1, 2, 3, 4], id="underestimated-count"),
        pytest.param(-2.767e17, 2, [0, 1], id="negative-count-with-end"),
        pytest.param(0, 3, [0, 1, 2], id="zero-count-with-end"),
        pytest.param(5, 5, [0, 1, 2, 3, 4], id="end-at-positive-count"),
    ],
)
def test_get_video_frames_generator_reads_past_unreliable_frame_count(
    monkeypatch: pytest.MonkeyPatch,
    reported_count: float,
    end: int | None,
    prefetch: int,
    expected_frame_indices: list[int],
) -> None:
    """Frames are read until the stream ends, not until the estimated frame count."""
    monkeypatch.setattr(
        "supervision.video.frames.cv2.VideoCapture",
        lambda source_path: _UnreliableCountCapture(
            frame_count=5, reported_count=reported_count
        ),
    )

    frames = get_video_frames_generator("recording.webm", end=end, prefetch=prefetch)

    assert [int(frame[0, 0, 0]) for frame in frames] == expected_frame_indices


def test_get_video_frames_generator_rejects_end_past_positive_frame_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An `end` past a positive reported frame count raises on first iteration."""
    monkeypatch.setattr(
        "supervision.video.frames.cv2.VideoCapture",
        lambda source_path: _UnreliableCountCapture(frame_count=5, reported_count=5),
    )
    frames = get_video_frames_generator("recording.webm", end=6)

    with pytest.raises(Exception, match="outbound"):
        next(frames)


@pytest.mark.parametrize("iterative_seek", [False, True])
@pytest.mark.parametrize(
    ("reported_count", "start", "expected_frame_indices"),
    [
        pytest.param(-2.767e17, 2, [2, 3, 4], id="negative-count"),
        pytest.param(0, 2, [2, 3, 4], id="zero-count"),
        pytest.param(3, 4, [4], id="start-past-underestimated-count"),
        pytest.param(-2.767e17, 7, [], id="start-past-stream"),
        pytest.param(5, 7, [], id="start-past-positive-count"),
    ],
)
def test_get_video_frames_generator_seeks_to_start_past_unreliable_frame_count(
    monkeypatch: pytest.MonkeyPatch,
    reported_count: float,
    start: int,
    iterative_seek: bool,
    expected_frame_indices: list[int],
) -> None:
    """The first frame yielded is `start` even when the count cannot bound it."""
    monkeypatch.setattr(
        "supervision.video.frames.cv2.VideoCapture",
        lambda source_path: _UnreliableCountCapture(
            frame_count=5, reported_count=reported_count
        ),
    )

    frames = get_video_frames_generator(
        "recording.webm", start=start, iterative_seek=iterative_seek
    )

    assert [int(frame[0, 0, 0]) for frame in frames] == expected_frame_indices


@pytest.mark.parametrize("iterative_seek", [False, True])
def test_get_video_frames_generator_yields_nothing_when_start_is_past_video(
    numbered_video_path: str, iterative_seek: bool
) -> None:
    """A `start` past the last frame of a real video yields no frames."""
    frames = get_video_frames_generator(
        numbered_video_path, start=12, iterative_seek=iterative_seek
    )

    assert list(frames) == []


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("stride", [1, 3])
def test_video_range_does_not_decode_past_end(
    monkeypatch: pytest.MonkeyPatch, prefetch: int, stride: int
) -> None:
    """Frames outside the requested range cannot cause a decode error."""

    class Capture(_UnreliableCountCapture):
        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Fail when a caller attempts to decode the excluded frame."""
            if self.position >= 2:
                raise OSError("decode outside requested range")
            return super().read()

    monkeypatch.setattr(
        "supervision.video.frames.cv2.VideoCapture",
        lambda source_path: Capture(frame_count=5, reported_count=5),
    )

    frames = get_video_frames_generator(
        "recording.webm", end=2, stride=stride, prefetch=prefetch
    )

    assert [int(frame[0, 0, 0]) for frame in frames] == list(range(0, 2, stride))


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("iterative_seek", [False, True])
@pytest.mark.parametrize("reported_count", [0, 5])
@pytest.mark.parametrize("start", [2, 3])
def test_empty_video_frame_range_does_not_seek_or_decode(
    monkeypatch: pytest.MonkeyPatch,
    prefetch: int,
    iterative_seek: bool,
    reported_count: int,
    start: int,
) -> None:
    """An empty range reads the frame count, then returns without seek or decode."""

    class Capture(_UnreliableCountCapture):
        def __init__(self, frame_count: int, reported_count: float) -> None:
            """Set the frame counts and start with no capture property read."""
            super().__init__(frame_count=frame_count, reported_count=reported_count)
            self.read_properties: list[int] = []

        def get(self, property_id: int) -> float:
            """Record the property read, then return the frame count estimate."""
            self.read_properties.append(property_id)
            return super().get(property_id)

        def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
            """Reject decoding a frame."""
            raise OSError("unexpected read")

        def grab(self) -> bool:
            """Reject seeking by decoding frames."""
            raise OSError("unexpected grab")

        def set(self, property_id: int, value: float) -> bool:
            """Reject seeking through the capture API."""
            raise OSError("unexpected seek")

    capture = Capture(frame_count=5, reported_count=reported_count)
    monkeypatch.setattr(
        "supervision.video.frames.cv2.VideoCapture", lambda source_path: capture
    )

    frames = get_video_frames_generator(
        "recording.webm",
        start=start,
        end=2,
        iterative_seek=iterative_seek,
        prefetch=prefetch,
    )

    assert list(frames) == []
    assert capture.read_properties == [cv2.CAP_PROP_FRAME_COUNT]


def _write_timed_video(
    path: Path,
    times: Sequence[int],
    ticks_per_second: int = 1000,
    first_index: int = 0,
    max_b_frames: int = 3,
    keyframe_interval: int = 30,
) -> str:
    """Write an H.264 video whose frame `n` is shown at `times[n]` ticks.

    Each frame shows its index, counted from `first_index`, as eight black or white
    bars, one per bit, which survive compression. The default keyframe interval leaves
    room to land in the wrong place.
    """
    options = {"g": str(keyframe_interval), "bf": str(max_b_frames)}
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=30, options=options)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.time_base = Fraction(1, ticks_per_second)
        stream.time_base = Fraction(1, ticks_per_second)
        for index, time in enumerate(times, start=first_index):
            pixels = np.zeros((48, 64, 3), dtype=np.uint8)
            for bit in range(8):
                pixels[:, 8 * bit : 8 * bit + 8] = 255 * (index >> bit & 1)
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts, frame.time_base = time, Fraction(1, ticks_per_second)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return str(path)


def _frame_indices(frames: Iterable[npt.NDArray[np.uint8]]) -> list[int]:
    """Return the index that each frame of a timed test video shows as bars."""
    return [
        sum(int(frame[24, 8 * bit + 4, 0] > 127) << bit for bit in range(8))
        for frame in frames
    ]


_CONSTANT_RATE_MS = [index * 40 for index in range(60)]
# A phone lowers the frame rate when the scene gets dark.
_SLOWING_MS = [index * 33 if index < 30 else index * 80 - 1410 for index in range(60)]
# A screen recorder stores no frames while nothing moves.
_PAUSED_MS = [index * 33 + (4000 if index >= 20 else 0) for index in range(60)]


@_requires_libx264
class TestSeekToStart:
    @pytest.mark.parametrize("start", [1, 2, 5, 25, 31, 45, 59])
    @pytest.mark.parametrize(
        ("file_name", "times_ms"),
        [
            pytest.param("constant.mp4", _CONSTANT_RATE_MS, id="constant-rate-mp4"),
            pytest.param("constant.ts", _CONSTANT_RATE_MS, id="constant-rate-mpeg-ts"),
            pytest.param("slowing.mp4", _SLOWING_MS, id="slowing-mp4"),
            pytest.param("slowing.mkv", _SLOWING_MS, id="slowing-mkv"),
            pytest.param("paused.mp4", _PAUSED_MS, id="paused-mp4"),
        ],
    )
    def test_first_frame_is_start(
        self, tmp_path: Path, file_name: str, times_ms: list[int], start: int
    ) -> None:
        """Reading begins at frame `start` whatever the container and frame timing."""
        video_path = _write_timed_video(tmp_path / file_name, times_ms)

        frames = get_video_frames_generator(video_path, start=start)

        assert _frame_indices(frames) == list(range(start, 60))

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="Requires the OpenCV backend"
    )
    def test_local_seek_on_macos_avoids_pyav(self, tmp_path: Path) -> None:
        """A local macOS seek returns the requested frames without importing PyAV.

        Importing PyAV is enough to load its conflicting native library, and this module
        imports it, so the seek runs in a fresh interpreter.
        """
        video_path = _write_timed_video(tmp_path / "slowing.mp4", _SLOWING_MS)
        frames_path = tmp_path / "frames.npy"
        source = f"""
import sys

import numpy as np
from supervision.video import frames

frames.platform = "darwin"
read_frames = frames.get_video_frames_generator({video_path!r}, start=25)
np.save({str(frames_path)!r}, list(read_frames))
assert "av" not in sys.modules, "seeking imported PyAV"
"""

        completed = run_python_source(source, timeout=60)

        assert completed.returncode == 0, completed.stderr
        assert _frame_indices(np.load(frames_path)) == list(range(25, 60))

    @pytest.mark.parametrize("start", [2, 9, 45, 46])
    @pytest.mark.parametrize(
        ("times", "ticks_per_second"),
        [
            pytest.param(range(60), 2400, id="2400-fps"),
            pytest.param(
                [index * 40_000 - 39_995 * (index == 45) for index in range(60)],
                1_000_000,
                id="5-microseconds",
            ),
            # OpenCV can report the same position for frames this close together.
            pytest.param(
                [index * 400_000 + 399_996 * (index == 44) for index in range(60)],
                10_000_000,
                id="400-nanoseconds",
            ),
            pytest.param(
                [index * 400_000 + 399_999 * (index == 44) for index in range(60)],
                10_000_000,
                id="100-nanoseconds",
            ),
        ],
    )
    @pytest.mark.usefixtures("timestamp_seek")
    def test_tells_apart_frames_less_than_a_millisecond_apart(
        self, tmp_path: Path, times: Sequence[int], ticks_per_second: int, start: int
    ) -> None:
        """A neighboring frame that is shown almost at once is not taken for `start`."""
        video_path = _write_timed_video(
            tmp_path / "close.mp4", times, ticks_per_second=ticks_per_second
        )

        frames = get_video_frames_generator(video_path, start=start)

        assert _frame_indices(frames) == list(range(start, 60))

    @pytest.mark.usefixtures("timestamp_seek")
    def test_keeps_start_shown_almost_with_previous_frame(self, tmp_path: Path) -> None:
        """A seek that already reached `start` does not take it for the frame before.

        OpenCV counts from the last keyframe of a burst, frame 36, which is further on
        than the keyframe that the seek asked for.
        """
        times = [index * 400_000 for index in range(60)]
        times[31:37] = [times[30] + 10_000 * step for step in range(1, 7)]
        times[53] = times[52] + 4
        video_path = _write_timed_video(
            tmp_path / "burst.mp4",
            times,
            ticks_per_second=10_000_000,
            max_b_frames=0,
            keyframe_interval=4,
        )

        frames = get_video_frames_generator(video_path, start=53)

        assert _frame_indices(frames) == list(range(53, 60))

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback counts frames"
    )
    @pytest.mark.usefixtures("timestamp_seek")
    @pytest.mark.parametrize("start", [59, 60])
    def test_seeks_near_end_in_one_capture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: int
    ) -> None:
        """A start at the end decodes only from the last keyframe, in one capture."""
        video_path = _write_timed_video(tmp_path / "constant.mp4", _CONSTANT_RATE_MS)
        capture = Mock(wraps=cv2.VideoCapture(video_path))
        open_capture = Mock(return_value=capture)
        monkeypatch.setattr(cv2, "VideoCapture", open_capture)

        frames = get_video_frames_generator(video_path, start=start)

        assert _frame_indices(frames) == list(range(start, 60))
        assert open_capture.call_count == 1
        assert capture.grab.call_count + capture.read.call_count < 30

    @pytest.mark.parametrize("start", [45, 76, 119, 150])
    @pytest.mark.parametrize("restart_ms", [0, 1020])
    def test_joined_mpeg_ts_repeats_timestamps(
        self, tmp_path: Path, restart_ms: int, start: int
    ) -> None:
        """Recordings joined into one file show two frames at the same time."""
        times = range(0, 4800, 40)
        first = _write_timed_video(tmp_path / "first.ts", times)
        second = _write_timed_video(
            tmp_path / "second.ts",
            [restart_ms + time for time in times],
            first_index=120,
        )
        joined = tmp_path / "joined.ts"
        joined.write_bytes(Path(first).read_bytes() + Path(second).read_bytes())

        frames = get_video_frames_generator(str(joined), start=start)

        assert _frame_indices(frames) == list(range(start, 240))

    @pytest.mark.parametrize("start", [45, 60, 62, 80])
    def test_joined_mpeg_ts_overlaps_delayed_frames(
        self, tmp_path: Path, start: int
    ) -> None:
        """A recording can begin before the last B-frames of the previous one."""
        first = _write_timed_video(tmp_path / "first.ts", _CONSTANT_RATE_MS)
        second = _write_timed_video(
            tmp_path / "second.ts",
            [2380 + time for time in _CONSTANT_RATE_MS],
            first_index=60,
            max_b_frames=0,
        )
        joined = tmp_path / "joined.ts"
        joined.write_bytes(Path(first).read_bytes() + Path(second).read_bytes())

        frames = get_video_frames_generator(str(joined), start=start)

        assert _frame_indices(frames) == list(range(start, 120))

    @pytest.mark.parametrize("start", [45, 76.4, 99, 150])
    @pytest.mark.parametrize("keyframe_interval", [30, 250])
    def test_joined_matroska_repeats_timestamps(
        self, tmp_path: Path, keyframe_interval: int, start: float
    ) -> None:
        """The same time in a second recording is not taken for `start`."""
        first, second = (
            _write_timed_video(
                tmp_path / f"{first_index}.mkv",
                range(0, 4000, 40),
                first_index=first_index,
                keyframe_interval=keyframe_interval,
            )
            for first_index in (0, 100)
        )
        joined = tmp_path / "joined.mkv"
        joined.write_bytes(Path(first).read_bytes() + Path(second).read_bytes())

        frames = get_video_frames_generator(
            str(joined),
            start=start,  # type: ignore[arg-type]
        )

        assert _frame_indices(frames) == list(range(int(start), 200))

    @pytest.mark.parametrize("start", [0.4, 1.0, 30.0, 30.4])
    @pytest.mark.parametrize("suffix", [".mp4", ".ts"])
    def test_accepts_float_range(
        self, tmp_path: Path, suffix: str, start: float
    ) -> None:
        """A range computed as seconds times `VideoInfo.fps` has float limits."""
        video_path = _write_timed_video(
            tmp_path / f"constant{suffix}", _CONSTANT_RATE_MS
        )

        frames = get_video_frames_generator(
            video_path,
            start=start,  # type: ignore[arg-type]
            end=start + 10,  # type: ignore[arg-type]
        )

        assert _frame_indices(frames) == list(range(int(start), int(start) + 10))

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback opens only files"
    )
    def test_opens_url_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A URL is not fetched a second time to read its timestamps."""
        video_path = _write_timed_video(tmp_path / "constant.mp4", _CONSTANT_RATE_MS)
        read_timestamps = Mock(return_value=None)
        monkeypatch.setattr(
            "supervision.video.frames._leading_frame_times", read_timestamps
        )
        open_capture = Mock(wraps=cv2.VideoCapture)
        monkeypatch.setattr(cv2, "VideoCapture", open_capture)

        frames = get_video_frames_generator(f"file:{video_path}", start=45)

        assert _frame_indices(frames) == list(range(45, 60))
        assert (open_capture.call_count, read_timestamps.call_count) == (1, 0)

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback needs a str path"
    )
    def test_accepts_bytes_path(self, tmp_path: Path) -> None:
        """A local bytes path returns frames beginning at the requested index."""
        video_path = _write_timed_video(tmp_path / "slowing.mp4", _SLOWING_MS)

        frames = get_video_frames_generator(
            os.fsencode(video_path),  # type: ignore[arg-type]
            start=45,
        )

        assert _frame_indices(frames) == list(range(45, 60))

    def test_consecutive_ranges_cover_variable_rate_video_once(
        self, tmp_path: Path
    ) -> None:
        """Splitting a video into ranges neither repeats nor loses a frame."""
        video_path = _write_timed_video(tmp_path / "slowing.mp4", _SLOWING_MS)

        indices = [
            index
            for start in range(0, 60, 20)
            for index in _frame_indices(
                get_video_frames_generator(video_path, start=start, end=start + 20)
            )
        ]

        assert indices == list(range(60))

    @pytest.mark.parametrize(
        "frame_times",
        [
            pytest.param(None, id="no-timestamps"),
            pytest.param([40.0 * n for n in range(1, 47)], id="first-frame-differs"),
            pytest.param([20.0 * n for n in range(46)], id="two-packets-per-frame"),
            pytest.param(
                [*range(0, 1760, 40), 1770.0, 1800.0], id="no-frame-at-target"
            ),
        ],
    )
    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback counts frames"
    )
    @pytest.mark.usefixtures("timestamp_seek")
    def test_counts_frames_when_position_is_unconfirmed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        frame_times: list[float] | None,
    ) -> None:
        """Timestamps that do not match the decoded frames are not relied on."""
        video_path = _write_timed_video(tmp_path / "constant.mp4", _CONSTANT_RATE_MS)
        monkeypatch.setattr(
            "supervision.video.frames._leading_frame_times",
            lambda path, count, min_count: frame_times and (frame_times, [0]),
        )
        captures: list[cv2.VideoCapture] = []
        open_capture = cv2.VideoCapture

        def open_and_retain(path: str) -> cv2.VideoCapture:
            """Keep each capture so garbage collection cannot hide a leak."""
            captures.append(open_capture(path))
            return captures[-1]

        monkeypatch.setattr(cv2, "VideoCapture", open_and_retain)

        indices = _frame_indices(get_video_frames_generator(video_path, start=45))

        assert indices == list(range(45, 60))
        assert [capture.isOpened() for capture in captures] == [False, False]

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback counts frames"
    )
    @pytest.mark.skipif(
        sys.platform == "win32", reason="Windows cannot remove a file that is open"
    )
    @pytest.mark.usefixtures("timestamp_seek")
    def test_raises_when_file_disappears_before_it_is_reopened(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A file removed while its timestamps are read is not taken for an empty
        one."""
        video_path = _write_timed_video(tmp_path / "constant.mp4", _CONSTANT_RATE_MS)

        def remove_file(path: str, count: int, min_count: int) -> None:
            """Delete the video and report no timestamps."""
            Path(path).unlink()

        monkeypatch.setattr(
            "supervision.video.frames._leading_frame_times", remove_file
        )

        with pytest.raises(Exception, match="Could not open video"):
            next(get_video_frames_generator(video_path, start=45))

    @pytest.mark.skipif(
        cv2.BACKEND_NAME != "opencv", reason="The PyAV fallback counts frames"
    )
    @pytest.mark.parametrize(
        "times_ms",
        [
            pytest.param([index * 40 for index in range(200)], id="constant-rate"),
            pytest.param(
                [
                    index * 33 if index < 100 else index * 80 - 4700
                    for index in range(200)
                ],
                id="slowing",
            ),
            pytest.param(
                [
                    index * 1000 if index < 20 else index * 33 + 19340
                    for index in range(200)
                ],
                id="slow-start",
            ),
            pytest.param(
                [index * 33 + 20000 * (index > 100) for index in range(200)],
                id="long-pause",
            ),
        ],
    )
    @pytest.mark.parametrize("start", [60, 80, 110, 150, 199])
    @pytest.mark.usefixtures("timestamp_seek")
    def test_does_not_step_through_every_skipped_frame(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        times_ms: list[int],
        start: int,
    ) -> None:
        """A far `start` is reached by seeking, not by grabbing all earlier frames."""
        video_path = _write_timed_video(tmp_path / "video.mp4", times_ms)
        capture = Mock(wraps=cv2.VideoCapture(video_path))
        monkeypatch.setattr(cv2, "VideoCapture", lambda path: capture)

        indices = _frame_indices(
            islice(get_video_frames_generator(video_path, start=start), 1)
        )

        assert indices == [start]
        assert capture.grab.call_count < 60
