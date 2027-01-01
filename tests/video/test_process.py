"""Tests for video processing, pipeline shutdown and audio preservation."""

import logging
import os
import threading
from collections.abc import Callable, Generator
from fractions import Fraction
from pathlib import Path
from queue import Queue as StdQueue
from types import SimpleNamespace, TracebackType
from typing import NoReturn, cast
from unittest.mock import MagicMock, call, patch

import av
import numpy as np
import numpy.typing as npt
import pytest

from supervision import _cv2 as cv2
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo
from supervision.video.process import process_video
from supervision.video.sink import VideoSink
from tests.helpers import write_browser_recorded_webm


def test_process_video_exception_handling(
    dummy_video_path: str, tmp_path: Path
) -> None:
    """Verify that process_video correctly propagates exceptions from the callback.

    Scenario: Processing a video where the callback raises an exception.
    Expected: `process_video` should propagate the exception, allowing users to
    handle errors during video processing.
    """
    target_path = str(tmp_path / "target.mp4")

    def callback_with_exception(
        frame: npt.NDArray[np.uint8], index: int
    ) -> npt.NDArray[np.uint8]:
        """Raise after five frames to exercise callback error propagation."""
        if index == 5:
            raise ValueError("Test exception at frame 5")
        return frame

    with pytest.raises(ValueError, match="Test exception at frame 5"):
        process_video(
            source_path=dummy_video_path,
            target_path=target_path,
            callback=callback_with_exception,
        )


def test_process_video_success(dummy_video_path: str, tmp_path: Path) -> None:
    """Verify successful video processing with a pass-through callback.

    Scenario: Successfully processing a video with a simple pass-through callback.
    Expected: The video is processed without error and the target file is created,
    verifying the core functionality of `process_video`.
    """
    target_path = str(tmp_path / "target_success.mp4")

    def callback_success(
        frame: npt.NDArray[np.uint8], index: int
    ) -> npt.NDArray[np.uint8]:
        """Pass each decoded frame through unchanged."""
        return frame

    # This should complete without exception
    process_video(
        source_path=dummy_video_path, target_path=target_path, callback=callback_success
    )

    assert os.path.exists(target_path)


@pytest.mark.parametrize("alias", ["same-path", "symlink", "hard-link"])
def test_process_video_rejects_output_alias_of_source(
    dummy_video_path: str, tmp_path: Path, alias: str
) -> None:
    """Reject an output path that points to the input without changing the video."""
    source = Path(dummy_video_path)
    target = source if alias == "same-path" else tmp_path / "alias.mp4"
    try:
        if alias == "symlink":
            target.symlink_to(source)
        elif alias == "hard-link":
            target.hardlink_to(source)
    except OSError as exc:
        pytest.skip(f"Cannot create a {alias}: {exc}")
    original = source.read_bytes()

    with pytest.raises(ValueError, match="source_path and target_path"):
        process_video(str(source), str(target), lambda frame, _: frame)

    assert source.read_bytes() == original


def test_process_video_exception_with_small_buffer(
    dummy_video_path: str, tmp_path: Path
) -> None:
    """Verify that process_video handles exceptions correctly even with small buffers.

    Scenario: Processing a video with minimal buffering where an exception occurs.
    Expected: The exception is still correctly propagated even with low memory settings.
    """
    target_path = str(tmp_path / "target_exception_small_buffer.mp4")

    def callback_with_exception(
        frame: npt.NDArray[np.uint8], index: int
    ) -> npt.NDArray[np.uint8]:
        """Raise after five frames while the pipeline uses minimal buffers."""
        if index == 5:
            raise ValueError("Test exception at frame 5")
        return frame

    with pytest.raises(ValueError, match="Test exception at frame 5"):
        process_video(
            source_path=dummy_video_path,
            target_path=target_path,
            callback=callback_with_exception,
            prefetch=1,
            writer_buffer=1,
        )


class TestProcessVideoReaderCancellation:
    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(ValueError, id="value-error"),
            pytest.param(KeyboardInterrupt, id="keyboard-interrupt"),
            None,
        ],
    )
    def test_stops_decoding_and_releases_capture_after_callback_failure(
        self,
        dummy_video_path: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure: type[BaseException] | None,
    ) -> None:
        """A full reader queue is cancelled without decoding the remaining frames."""
        reader_blocked = threading.Event()
        decoded: list[int] = []
        released: list[object] = []
        reader_captures: list[object] = []
        original_capture = cv2.VideoCapture

        class RecordingCapture:
            """Wrap either video backend without patching native capture methods."""

            def __init__(self, path: str) -> None:
                """Open the real source capture."""
                self.capture = original_capture(path)

            def __getattr__(self, name: str) -> object:
                """Delegate metadata and seeking to the real capture."""
                return getattr(self.capture, name)

            def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
                """Signal when the reader has a frame beyond the one-slot queue."""
                result = cast(
                    tuple[bool, npt.NDArray[np.uint8] | None], self.capture.read()
                )
                if result[0]:
                    decoded.append(1)
                    if not reader_captures:
                        reader_captures.append(self)
                    if len(decoded) == 3:
                        reader_blocked.set()
                return result

            def release(self) -> None:
                """Record capture release so no reader retains the source."""
                released.append(self)
                self.capture.release()

        def callback(frame: npt.NDArray[np.uint8], index: int) -> None:
            """Fail only after the reader has filled the bounded queue."""
            assert reader_blocked.wait(timeout=5)
            if failure is not None:
                raise failure("callback failed")
            return None

        monkeypatch.setattr(cv2, "VideoCapture", RecordingCapture)
        expected_error = failure if failure is not None else TypeError

        with pytest.raises(expected_error):
            _run_process_video_with_deadline(
                deadline_seconds=10,
                source_path=dummy_video_path,
                target_path=str(tmp_path / "cancelled.mp4"),
                callback=cast(
                    Callable[[npt.NDArray[np.uint8], int], npt.NDArray[np.uint8]],
                    callback,
                ),
                prefetch=1,
                writer_buffer=1,
            )

        assert len(decoded) == 3
        assert reader_captures[0] in released

    @pytest.mark.parametrize("failure", ["cleanup", "callback", "interrupt", "reader"])
    def test_preserves_error_priority_when_generator_cleanup_fails(
        self,
        dummy_video_path: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        failure: str,
    ) -> None:
        """Preserve primary errors and log cleanup failures during cancellation."""
        cleanup_error = OSError("capture cleanup failed")
        callback_error = (
            KeyboardInterrupt("callback interrupted")
            if failure == "interrupt"
            else ValueError("callback failed")
        )
        reader_error = OSError("decode failed")
        reader_buffered = threading.Event()
        source_closed = threading.Event()
        original_generator = get_video_frames_generator

        class CloseFailingGenerator:
            """Read a real video and fail after closing its underlying generator."""

            def __init__(self, source_path: str, end: int | None = None) -> None:
                """Open the real frame generator and initialize its read count."""
                self.generator = original_generator(source_path=source_path, end=end)
                self.read_count = 0

            def __iter__(self) -> "CloseFailingGenerator":
                """Return the iterator used by the reader."""
                return self

            def __next__(self) -> npt.NDArray[np.uint8]:
                """Decode real frames, optionally failing before the second one."""
                if failure == "reader" and self.read_count == 1:
                    raise reader_error
                frame = next(self.generator)
                self.read_count += 1
                if self.read_count == 3:
                    reader_buffered.set()
                return frame

            def close(self) -> None:
                """Release the real source before reporting a cleanup failure."""
                self.generator.close()
                source_closed.set()
                raise cleanup_error

        def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
            """Fail after the reader fills its queue, or pass the frame through."""
            if failure in {"callback", "interrupt"}:
                assert reader_buffered.wait(timeout=5)
                raise callback_error
            return frame

        monkeypatch.setattr(
            "supervision.video.process.get_video_frames_generator",
            CloseFailingGenerator,
        )
        monkeypatch.setattr(
            "supervision.video.process.logger.handlers", [caplog.handler]
        )
        expected_error = {
            "cleanup": RuntimeError,
            "callback": ValueError,
            "interrupt": KeyboardInterrupt,
            "reader": RuntimeError,
        }[failure]

        with pytest.raises(expected_error) as exc_info:
            _run_process_video_with_deadline(
                deadline_seconds=10,
                source_path=dummy_video_path,
                target_path=str(tmp_path / "cleanup-error.mp4"),
                callback=callback,
                prefetch=1,
                writer_buffer=1,
            )

        if failure in {"callback", "interrupt"}:
            assert exc_info.value is callback_error
            # A log record carries `cleanup_error`, so the secondary error is not lost.
            assert any(
                record.getMessage()
                == "Reader thread failed while handling a processing error."
                and record.exc_info is not None
                and record.exc_info[1] is cleanup_error
                for record in caplog.records
            )
        else:
            expected_cause = reader_error if failure == "reader" else cleanup_error
            assert exc_info.value.__cause__ is expected_cause
        assert source_closed.is_set()

    @pytest.mark.parametrize("decode_fails", [True, False])
    def test_preserves_first_backend_error_when_capture_release_fails(
        self,
        dummy_video_path: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        decode_fails: bool,
    ) -> None:
        """Decode errors retain priority while cleanup-only errors still surface."""
        decode_error = OSError("backend decode failed")
        cleanup_error = OSError("backend release failed")
        source_released = threading.Event()
        original_capture = cv2.VideoCapture

        class FailingCapture:
            """Inject backend failures after real capture operations complete."""

            def __init__(self, path: str) -> None:
                """Open the real capture and track whether decoding began."""
                self.capture = original_capture(path)
                self.read_started = False

            def __getattr__(self, name: str) -> object:
                """Delegate metadata queries to the real capture."""
                return getattr(self.capture, name)

            def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
                """Decode a real frame before reporting a backend failure."""
                result = cast(
                    tuple[bool, npt.NDArray[np.uint8] | None], self.capture.read()
                )
                self.read_started = True
                if decode_fails:
                    raise decode_error
                return result

            def release(self) -> None:
                """Release the real reader capture before reporting cleanup failure."""
                self.capture.release()
                if self.read_started:
                    source_released.set()
                    raise cleanup_error

        monkeypatch.setattr(cv2, "VideoCapture", FailingCapture)
        monkeypatch.setattr(
            "supervision.video.frames.logger.handlers", [caplog.handler]
        )

        with pytest.raises(RuntimeError) as exc_info:
            _run_process_video_with_deadline(
                deadline_seconds=10,
                source_path=dummy_video_path,
                target_path=str(tmp_path / "backend-errors.mp4"),
                callback=lambda frame, index: frame,
                prefetch=1,
                writer_buffer=1,
            )

        expected_cause = decode_error if decode_fails else cleanup_error
        assert exc_info.value.__cause__ is expected_cause
        assert source_released.is_set()
        if decode_fails:
            # A log record carries `cleanup_error` from the failed capture release.
            assert any(
                record.getMessage()
                == "Failed to release video capture after a decoding error."
                and record.exc_info is not None
                and record.exc_info[1] is cleanup_error
                for record in caplog.records
            )
        else:
            assert not caplog.records

    @pytest.mark.parametrize("failure", ["callback", "interrupt", "reader", "none"])
    def test_preserves_primary_error_when_output_release_fails(
        self,
        dummy_video_path: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        failure: str,
    ) -> None:
        """Sink cleanup preserves pending errors and surfaces its own sole failure."""
        cleanup_error = OSError("writer release failed")
        callback_error = (
            KeyboardInterrupt("callback interrupted")
            if failure == "interrupt"
            else ValueError("callback failed")
        )
        reader_error = OSError("reader failed")
        output_released = threading.Event()
        original_writer = cv2.VideoWriter
        original_generator = get_video_frames_generator

        class ReleaseFailingWriter:
            """Inject a failure after releasing a real output writer."""

            def __init__(
                self, path: str, fourcc: int, fps: float, frame_size: tuple[int, int]
            ) -> None:
                """Open the real output writer."""
                self.writer = original_writer(path, fourcc, fps, frame_size)

            def __getattr__(self, name: str) -> object:
                """Delegate writes and status checks to the real writer."""
                return getattr(self.writer, name)

            def release(self) -> None:
                """Release real output resources before reporting failure."""
                self.writer.release()
                output_released.set()
                raise cleanup_error

        def frames(
            source_path: str, end: int | None = None
        ) -> Generator[npt.NDArray[np.uint8], None, None]:
            """Optionally fail after reading a real source frame."""
            generator = original_generator(source_path=source_path, end=end)
            try:
                first_frame = next(generator)
                if failure == "reader":
                    raise reader_error
                yield first_frame
                yield from generator
            finally:
                generator.close()

        def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
            """Raise the selected processing error or pass the frame through."""
            if failure in {"callback", "interrupt"}:
                raise callback_error
            return frame

        monkeypatch.setattr(cv2, "VideoWriter", ReleaseFailingWriter)
        monkeypatch.setattr(
            "supervision.video.process.get_video_frames_generator", frames
        )
        monkeypatch.setattr("supervision.video.sink.logger.handlers", [caplog.handler])
        expected_error = {
            "callback": ValueError,
            "interrupt": KeyboardInterrupt,
            "reader": RuntimeError,
            "none": OSError,
        }[failure]

        with pytest.raises(expected_error) as exc_info:
            _run_process_video_with_deadline(
                deadline_seconds=10,
                source_path=dummy_video_path,
                target_path=str(tmp_path / "writer-release-error.mp4"),
                callback=callback,
                prefetch=1,
                writer_buffer=1,
            )

        if failure == "reader":
            assert exc_info.value.__cause__ is reader_error
        elif failure == "none":
            assert exc_info.value is cleanup_error
        else:
            assert exc_info.value is callback_error
        assert output_released.is_set()
        if failure == "none":
            assert not caplog.records
        else:
            # A log record carries `cleanup_error` from the failed writer release.
            assert any(
                record.getMessage()
                == "Failed to release video writer while handling an error."
                and record.exc_info is not None
                and record.exc_info[1] is cleanup_error
                for record in caplog.records
            )

    @pytest.mark.parametrize("failure_path", ["writer", "eof"])
    def test_cancels_blocked_reader_put_and_preserves_error(
        self,
        dummy_video_path: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        failure_path: str,
    ) -> None:
        """Writer failure and a blocked EOF sentinel both allow reader cleanup."""
        reader_blocked = threading.Event()
        writer_error_captured = threading.Event()
        source_closed = threading.Event()
        decoded: list[int] = []
        writer_error = OSError("write failed")
        callback_error = ValueError("callback failed")
        frame_count = 50 if failure_path == "writer" else 2

        class ReadQueue(StdQueue[tuple[int, npt.NDArray[np.uint8]] | None]):
            """Signal a frame or EOF put blocked by the one-slot read queue."""

            def put(
                self,
                item: tuple[int, npt.NDArray[np.uint8]] | None,
                block: bool = True,
                timeout: float | None = None,
            ) -> None:
                """Keep real queue behavior while exposing the blocked put."""
                awaited_put = (
                    item is None
                    if failure_path == "eof"
                    else item is not None and item[0] == 2
                )
                if awaited_put and self.full():
                    reader_blocked.set()
                super().put(item, block=block, timeout=timeout)

        class WriteQueue(StdQueue[npt.NDArray[np.uint8] | None]):
            """Hold the processor until the writer has recorded its error."""

            def __init__(self) -> None:
                """Initialize a bounded queue and its receive count."""
                super().__init__(maxsize=1)
                self.get_count = 0

            def put(
                self,
                item: npt.NDArray[np.uint8] | None,
                block: bool = True,
                timeout: float | None = None,
            ) -> None:
                """Wait for error recording before returning the first frame put."""
                super().put(item, block=block, timeout=timeout)
                if item is not None:
                    assert writer_error_captured.wait(timeout=5)

            def get(
                self, block: bool = True, timeout: float | None = None
            ) -> npt.NDArray[np.uint8] | None:
                """The writer's second receive follows its exception handler."""
                self.get_count += 1
                if self.get_count == 2:
                    writer_error_captured.set()
                return super().get(block=block, timeout=timeout)

        def frames(
            source_path: str, end: int | None = None
        ) -> Generator[npt.NDArray[np.uint8], None, None]:
            """Record synthetic frame reads and source cleanup without slow I/O."""
            try:
                for index in range(frame_count):
                    decoded.append(index)
                    yield np.zeros((480, 640, 3), dtype=np.uint8)
            finally:
                source_closed.set()

        def fail_write(self: VideoSink, frame: npt.NDArray[np.uint8]) -> None:
            """Raise a stable error from the writer thread."""
            raise writer_error

        def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
            """Stop processing only after the producer has reached the blocked put."""
            assert index == 0
            assert reader_blocked.wait(timeout=5)
            if failure_path == "eof":
                raise callback_error
            return frame

        queues = iter([ReadQueue(maxsize=1), WriteQueue()])
        monkeypatch.setattr(
            "supervision.video.process.Queue", lambda maxsize: next(queues)
        )
        monkeypatch.setattr(
            "supervision.video.process.get_video_frames_generator", frames
        )
        monkeypatch.setattr(VideoSink, "write_frame", fail_write)
        expected_error = RuntimeError if failure_path == "writer" else ValueError

        with pytest.raises(expected_error) as exc_info:
            _run_process_video_with_deadline(
                deadline_seconds=10,
                source_path=dummy_video_path,
                target_path=str(tmp_path / "blocked-put.mp4"),
                callback=callback,
                prefetch=1,
                writer_buffer=1,
            )

        if failure_path == "writer":
            assert exc_info.value.__cause__ is writer_error
            assert len(decoded) == 3
        else:
            assert exc_info.value is callback_error
            assert decoded == [0, 1]
        assert source_closed.is_set()


def test_process_video_enqueues_writer_sentinel_and_waits_for_writer(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """process_video queues its sentinel and waits for the writer to exit."""
    read_queue: StdQueue[tuple[int, npt.NDArray[np.uint8]] | None] = StdQueue()
    read_queue.put((0, np.zeros((2, 2, 3), dtype=np.uint8)))
    read_queue.put((1, np.zeros((2, 2, 3), dtype=np.uint8)))
    read_queue.put(None)

    class RecordingWriteQueue:
        """Record writer queue puts so the shutdown path can be asserted."""

        def __init__(self) -> None:
            """Initialize the queue call log."""
            self.put_calls: list[tuple[object, object]] = []

        def put(self, item: object, timeout: object | None = None) -> None:
            """Record each put call and its timeout."""
            self.put_calls.append((item, timeout))

        def get(self, timeout: object | None = None) -> object:
            """The writer thread is disabled, so reads are not expected."""
            raise AssertionError("writer queue should not be read in this test")

    join_calls: list[object | None] = []

    class FakeThread:
        """Thread stand-in that keeps the test single-threaded."""

        def __init__(
            self,
            target: object,
            args: tuple[object, ...] = (),
            daemon: bool = False,
        ) -> None:
            """Store the thread target without starting it."""
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self) -> None:
            """Do nothing; the test preloads the queues instead."""

        def join(self, timeout: float | None = None) -> None:
            """Do nothing; the worker targets are intentionally never started."""
            join_calls.append(timeout)

    class FakeVideoSink:
        """Minimal sink context manager used to verify shutdown ordering."""

        def __init__(self, target_path: str, video_info: object) -> None:
            """Store constructor arguments for completeness."""
            self.target_path = target_path
            self.video_info = video_info

        def __enter__(self) -> "FakeVideoSink":
            """Return the sink context manager."""
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            """Propagate any exception without side effects."""
            return None

        def write_frame(self, frame: object) -> None:
            """The writer thread is disabled in this test."""
            pass

    write_queue = RecordingWriteQueue()
    queue_factory_calls = iter([read_queue, write_queue])

    monkeypatch.setattr(
        "supervision.video.process.Queue",
        lambda *args, **kwargs: next(queue_factory_calls),
    )
    monkeypatch.setattr("supervision.video.process.threading.Thread", FakeThread)
    monkeypatch.setattr("supervision.video.process.VideoSink", FakeVideoSink)
    monkeypatch.setattr(
        "supervision.video.process.VideoInfo.from_video_path",
        lambda video_path: SimpleNamespace(total_frames=2),
    )

    target_path = str(tmp_path / "target_sentinel.mp4")

    def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Fail on the second frame to trigger writer shutdown."""
        if index == 1:
            raise ValueError("Test exception at frame 1")
        return frame

    with pytest.raises(ValueError, match="Test exception at frame 1"):
        process_video(
            source_path=dummy_video_path,
            target_path=target_path,
            callback=callback,
            show_progress=False,
        )

    assert write_queue.put_calls[-1] == (None, None)
    assert all(timeout is None for _item, timeout in write_queue.put_calls[:-1])
    assert join_calls == [None, None]


def test_process_video_retries_full_queue_sentinel_after_writer_recovers(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A recovered writer drains a full queue and receives the shutdown sentinel."""
    target_path = str(tmp_path / "target_full_queue_recovered.mp4")
    write_started = threading.Event()
    release_write = threading.Event()
    callback_failed = threading.Event()
    queues: list[StdQueue[object]] = []
    writer_threads: list[threading.Thread] = []
    process_errors: list[BaseException] = []
    process_finished = threading.Event()

    def recording_queue(maxsize: int = 0) -> StdQueue[object]:
        """Retain the real queues so failure cleanup can be verified."""
        queue: StdQueue[object] = StdQueue(maxsize=maxsize)
        queues.append(queue)
        return queue

    def blocked_write_frame(self: VideoSink, frame: npt.NDArray[np.uint8]) -> None:
        """Hold the first backend write while the bounded queue fills."""
        if not write_started.is_set():
            writer_threads.append(threading.current_thread())
            write_started.set()
            if not release_write.wait(timeout=10):
                raise TimeoutError("test backend was not released")

    def recover_backend() -> None:
        """Release the blocked backend after the former sentinel deadline."""
        if write_started.wait(timeout=5) and callback_failed.wait(timeout=5):
            release_write.wait(timeout=1.1)
            release_write.set()

    def callback(
        frame: npt.NDArray[np.uint8], frame_index: int
    ) -> npt.NDArray[np.uint8]:
        """Fill the one-frame queue, then preserve a callback failure."""
        if frame_index == 1:
            assert write_started.wait(timeout=5)
        if frame_index == 2:
            assert len(queues) == 2
            assert queues[1].full()
            callback_failed.set()
            raise ValueError("Test callback failure after queue filled")
        return frame

    def run_process_video() -> None:
        """Capture the pipeline exception without blocking the test thread."""
        try:
            process_video(
                source_path=dummy_video_path,
                target_path=target_path,
                callback=callback,
                writer_buffer=1,
            )
        except BaseException as exc:
            process_errors.append(exc)
        finally:
            process_finished.set()

    monkeypatch.setattr("supervision.video.process.Queue", recording_queue)
    monkeypatch.setattr(
        "supervision.video.process.VideoSink.write_frame", blocked_write_frame
    )
    recovery_thread = threading.Thread(target=recover_backend, daemon=True)
    recovery_thread.start()
    process_thread = threading.Thread(target=run_process_video, daemon=True)
    process_thread.start()

    try:
        assert callback_failed.wait(timeout=5)
        assert process_finished.wait(timeout=5)
    finally:
        release_write.set()
        if len(queues) == 2 and writer_threads and writer_threads[0].is_alive():
            queues[1].put(None, timeout=1)
        process_thread.join(timeout=5)
        recovery_thread.join(timeout=5)
        for writer_thread in writer_threads:
            writer_thread.join(timeout=5)

    assert len(process_errors) == 1
    assert isinstance(process_errors[0], ValueError)
    assert str(process_errors[0]) == "Test callback failure after queue filled"
    assert len(writer_threads) == 1
    assert not writer_threads[0].is_alive()


def test_process_video_does_not_drain_reader_queue_after_callback_failure(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed callback waits for the cancelled reader without reading more frames."""

    class TimeoutReadQueue:
        """Record the first frame read and reject any read during shutdown."""

        def __init__(self) -> None:
            """Initialize the queue call log."""
            self.get_calls: list[object | None] = []

        def put(self, item: object, timeout: object | None = None) -> None:
            """The reader thread is disabled, so writes are not expected."""
            raise AssertionError("reader queue should not be written in this test")

        def get(self, timeout: object | None = None) -> object:
            """Yield one frame during processing and fail if cleanup drains it."""
            self.get_calls.append(timeout)
            if len(self.get_calls) == 1:
                return (0, np.zeros((2, 2, 3), dtype=np.uint8))
            raise AssertionError("shutdown must not drain the source")

    class RecordingWriteQueue:
        """Record writer queue puts so the shutdown path can be asserted."""

        def __init__(self) -> None:
            """Initialize the queue call log."""
            self.put_calls: list[tuple[object, object | None]] = []

        def put(self, item: object, timeout: object | None = None) -> None:
            """Record each put call and its timeout."""
            self.put_calls.append((item, timeout))

        def get(self, timeout: object | None = None) -> object:
            """The writer thread is disabled, so reads are not expected."""
            raise AssertionError("writer queue should not be read in this test")

    join_calls: list[object | None] = []

    class FakeThread:
        """Thread stand-in that keeps the test single-threaded."""

        def __init__(
            self,
            target: object,
            args: tuple[object, ...] = (),
            daemon: bool = False,
        ) -> None:
            """Store the thread target without starting it."""
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self) -> None:
            """Do nothing; the test preloads the queues instead."""

        def join(self, timeout: float | None = None) -> None:
            """Record join timeouts for shutdown verification."""
            join_calls.append(timeout)

    class FakeVideoSink:
        """Minimal sink context manager used to verify shutdown ordering."""

        def __init__(self, target_path: str, video_info: object) -> None:
            """Store constructor arguments for completeness."""
            self.target_path = target_path
            self.video_info = video_info

        def __enter__(self) -> "FakeVideoSink":
            """Return the sink context manager."""
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
            """Propagate any exception without side effects."""
            return None

        def write_frame(self, frame: object) -> None:
            """The writer thread is disabled in this test."""
            pass

    read_queue = TimeoutReadQueue()
    write_queue = RecordingWriteQueue()
    queue_factory_calls = iter([read_queue, write_queue])

    monkeypatch.setattr(
        "supervision.video.process.Queue",
        lambda *args, **kwargs: next(queue_factory_calls),
    )
    monkeypatch.setattr("supervision.video.process.threading.Thread", FakeThread)
    monkeypatch.setattr("supervision.video.process.VideoSink", FakeVideoSink)
    monkeypatch.setattr(
        "supervision.video.process.VideoInfo.from_video_path",
        lambda video_path: SimpleNamespace(total_frames=1),
    )

    target_path = str(tmp_path / "target_timeout.mp4")

    def callback(frame: npt.NDArray[np.uint8], index: int) -> NoReturn:
        """Fail on the first frame before the reader queue can be drained."""
        raise ValueError("Test exception at frame 0")

    with pytest.raises(ValueError, match="Test exception at frame 0"):
        process_video(
            source_path=dummy_video_path,
            target_path=target_path,
            callback=callback,
            show_progress=False,
        )

    assert read_queue.get_calls == [None]
    assert join_calls == [None, None]


def test_process_video_max_frames(dummy_video_path: str, tmp_path: Path) -> None:
    """Verify that process_video respects the max_frames parameter.

    Scenario: Processing only a limited number of frames using `max_frames`.
    Expected: Only the specified number of frames are processed, which is useful for
    quick testing or sampling.
    """
    target_path = str(tmp_path / "target_max_frames.mp4")
    processed_indices = []

    def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Record every processed frame index."""
        processed_indices.append(index)
        return frame

    process_video(
        source_path=dummy_video_path,
        target_path=target_path,
        callback=callback,
        max_frames=5,
    )

    assert len(processed_indices) == 5
    assert processed_indices == [0, 1, 2, 3, 4]


def _write_slow_start_video(path: Path) -> str:
    """Write a Matroska file whose OpenCV frame count is below its real one.

    FFmpeg estimates the rate from the slow first frames, so the count derived from the
    duration misses the fast frames after them.
    """
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        timestamp = 0
        for gap in [100] * 32 + [10] * 30:
            frame = av.VideoFrame.from_ndarray(
                np.zeros((64, 64, 3), np.uint8), format="bgr24"
            )
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            container.mux(stream.encode(frame))
            timestamp += gap
        container.mux(stream.encode())
    return str(path)


@pytest.mark.parametrize(
    ("max_frames", "expected"),
    [pytest.param(50, 50, id="stop-at-limit"), pytest.param(100, 62, id="stop-at-eof")],
)
def test_process_video_max_frames_above_opencv_count(
    tmp_path: Path, max_frames: int, expected: int
) -> None:
    """Process up to the limit or EOF even when OpenCV undercounts or has no count."""
    source = _write_slow_start_video(tmp_path / "slow_start.mkv")
    capture = cv2.VideoCapture(source)
    opencv_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    total_frames = VideoInfo.from_video_path(source).total_frames
    assert total_frames is not None
    # Only positive estimates trigger packet counting for this short video.
    undercounted = 0 < opencv_count < 50
    assert not undercounted or total_frames == 62
    processed: list[int] = []

    def record(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Record every processed frame index."""
        processed.append(index)
        return frame

    process_video(
        source_path=source,
        target_path=str(tmp_path / "target.mp4"),
        callback=record,
        max_frames=max_frames,
    )

    assert len(processed) == expected


def _run_process_video_with_deadline(
    deadline_seconds: float,
    *,
    source_path: str,
    target_path: str,
    callback: Callable[[npt.NDArray[np.uint8], int], npt.NDArray[np.uint8]],
    max_frames: int | None = None,
    prefetch: int = 32,
    writer_buffer: int = 32,
) -> None:
    """Run process_video in a daemon thread; fail on timeout, re-raise its error.

    A hang must not block the whole test session, so the call runs in a daemon thread
    with a deadline. Exceptions stay confined to that thread, so they are captured and
    re-raised here to keep a crash from passing as a clean return.
    """
    errors: list[BaseException] = []
    finished = threading.Event()

    def run() -> None:
        """Call process_video, keeping any exception for the calling thread."""
        try:
            process_video(
                source_path=source_path,
                target_path=target_path,
                callback=callback,
                max_frames=max_frames,
                prefetch=prefetch,
                writer_buffer=writer_buffer,
            )
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    threading.Thread(target=run, daemon=True).start()
    if not finished.wait(timeout=deadline_seconds):
        pytest.fail(f"process_video did not return within {deadline_seconds}s")
    if errors:
        raise errors[0]


def test_process_video_max_frames_larger_than_video_processes_whole_video(
    dummy_video_path: str, tmp_path: Path
) -> None:
    """A max_frames above the frame count processes every frame and returns."""
    target_path = str(tmp_path / "target_max_frames_overshoot.mp4")
    processed_indices: list[int] = []

    def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Record the index of every processed frame."""
        processed_indices.append(index)
        return frame

    _run_process_video_with_deadline(
        deadline_seconds=30,
        source_path=dummy_video_path,
        target_path=target_path,
        callback=callback,
        max_frames=10_000,
    )

    assert processed_indices == list(range(10))
    assert os.path.exists(target_path)


@pytest.mark.parametrize(
    ("max_frames", "expected"),
    [
        pytest.param(2.5, 3, id="float"),
        pytest.param(2**64, 10, id="beyond-platform-int"),
        pytest.param(-1, 0, id="negative"),
    ],
)
def test_process_video_max_frames_numeric_edge_cases(
    dummy_video_path: str, tmp_path: Path, max_frames: int, expected: int
) -> None:
    """Check fractional, oversized, and negative frame limits."""
    processed: list[int] = []

    def record(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Record every processed frame index."""
        processed.append(index)
        return frame

    _run_process_video_with_deadline(
        30,
        source_path=dummy_video_path,
        target_path=str(tmp_path / "target.mp4"),
        callback=record,
        max_frames=max_frames,
    )

    assert len(processed) == expected


def test_process_video_max_frames_caps_read_when_frame_count_is_unknown(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A non-positive frame count leaves max_frames as the only cap on the read."""
    monkeypatch.setattr(
        "supervision.video.process.VideoInfo.from_video_path",
        lambda video_path: VideoInfo(width=640, height=480, fps=25, total_frames=-1),
    )
    processed_indices: list[int] = []

    def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Record the index of every processed frame."""
        processed_indices.append(index)
        return frame

    process_video(
        source_path=dummy_video_path,
        target_path=str(tmp_path / "target_unknown_count.mp4"),
        callback=callback,
        max_frames=3,
    )

    assert processed_indices == [0, 1, 2]


def test_process_video_propagates_reader_thread_errors(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failing reader thread raises RuntimeError instead of hanging forever."""
    target_path = str(tmp_path / "target_reader_error.mp4")

    def failing_generator(*args: object, **kwargs: object) -> NoReturn:
        """Stand in for a reader that cannot open or decode the source."""
        raise OSError("decode failed")

    monkeypatch.setattr(
        "supervision.video.process.get_video_frames_generator", failing_generator
    )

    with pytest.raises(RuntimeError, match="Reader thread raised") as exc_info:
        _run_process_video_with_deadline(
            deadline_seconds=30,
            source_path=dummy_video_path,
            target_path=target_path,
            callback=lambda frame, index: frame,
        )

    assert isinstance(exc_info.value.__cause__, OSError)


def test_process_video_propagates_writer_thread_errors(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failing frame write raises RuntimeError instead of hanging forever."""
    target_path = str(tmp_path / "target_writer_error.mp4")

    def failing_write_frame(self: VideoSink, frame: npt.NDArray[np.uint8]) -> None:
        """Stand in for a sink that cannot write, e.g. on a full disk."""
        raise OSError("write failed")

    monkeypatch.setattr(
        "supervision.video.process.VideoSink.write_frame", failing_write_frame
    )

    with pytest.raises(RuntimeError, match="Writer thread raised") as exc_info:
        _run_process_video_with_deadline(
            deadline_seconds=30,
            source_path=dummy_video_path,
            target_path=target_path,
            callback=lambda frame, index: frame,
            writer_buffer=1,
        )

    assert isinstance(exc_info.value.__cause__, OSError)


def test_process_video_waits_for_delayed_writer_failure_before_releasing_sink(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A late write error is raised before the active sink is released."""
    target_path = str(tmp_path / "target_delayed_writer_error.mp4")
    write_started = threading.Event()
    release_write = threading.Event()
    write_active = threading.Event()
    process_finished = threading.Event()
    process_errors: list[BaseException] = []
    release_overlapped_write: list[bool] = []
    original_exit = VideoSink.__exit__

    def delayed_write_frame(self: VideoSink, frame: npt.NDArray[np.uint8]) -> None:
        """Hold the final write beyond the former ten-second join deadline."""
        write_active.set()
        write_started.set()
        try:
            if not release_write.wait(timeout=20):
                raise TimeoutError("test backend was not released")
            raise OSError("delayed write failed")
        finally:
            write_active.clear()

    def recording_exit(
        self: VideoSink,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        """Record whether the sink closes while a write remains active."""
        release_overlapped_write.append(write_active.is_set())
        original_exit(self, exc_type, exc_value, exc_traceback)

    def run_process_video() -> None:
        """Capture the pipeline error while the test controls the writer."""
        try:
            process_video(
                source_path=dummy_video_path,
                target_path=target_path,
                callback=lambda frame, index: frame,
                writer_buffer=32,
            )
        except BaseException as exc:
            process_errors.append(exc)
        finally:
            process_finished.set()

    monkeypatch.setattr(
        "supervision.video.process.VideoSink.write_frame", delayed_write_frame
    )
    monkeypatch.setattr("supervision.video.process.VideoSink.__exit__", recording_exit)
    process_thread = threading.Thread(target=run_process_video, daemon=True)
    process_thread.start()

    try:
        assert write_started.wait(timeout=5)
        assert not process_finished.wait(timeout=10.5)
    finally:
        release_write.set()
        process_thread.join(timeout=5)

    assert process_finished.is_set()
    assert len(process_errors) == 1
    assert isinstance(process_errors[0], RuntimeError)
    assert isinstance(process_errors[0].__cause__, OSError)
    assert not release_overlapped_write[0]


@pytest.mark.parametrize(
    ("callback", "error", "match"),
    [
        # used to hang forever
        pytest.param(
            lambda frame, index: None,
            TypeError,
            "returned None for frame 0",
            id="returns-none",
        ),
        # used to produce an empty file
        pytest.param(
            lambda frame, index: frame[:, :320],
            RuntimeError,
            r"must have shape \(480, 640, 3\)",
            id="returns-cropped-frame",
        ),
    ],
)
def test_process_video_rejects_unusable_callback_frame(
    dummy_video_path: str,
    tmp_path: Path,
    callback: Callable[[npt.NDArray[np.uint8], int], npt.NDArray[np.uint8]],
    error: type[Exception],
    match: str,
) -> None:
    """A callback returning no frame or a cropped one fails the run."""
    target_path = str(tmp_path / "target.mp4")

    with pytest.raises(error, match=match):
        _run_process_video_with_deadline(
            deadline_seconds=30,
            source_path=dummy_video_path,
            target_path=target_path,
            callback=callback,
            writer_buffer=1,
        )


def test_process_video_custom_params(dummy_video_path: str, tmp_path: Path) -> None:
    """Verify that process_video works correctly with custom performance parameters.

    Scenario: Processing video with custom prefetch and buffer parameters.
    Expected: Video is processed successfully, showing that these performance-tuning
    parameters are correctly handled.
    """
    target_path = str(tmp_path / "target_custom_params.mp4")

    def callback(frame: npt.NDArray[np.uint8], index: int) -> npt.NDArray[np.uint8]:
        """Pass each frame through to exercise the custom pipeline settings."""
        return frame

    # Test with very small prefetch and writer_buffer
    process_video(
        source_path=dummy_video_path,
        target_path=target_path,
        callback=callback,
        prefetch=1,
        writer_buffer=1,
    )

    assert os.path.exists(target_path)


class TestVideoInfoFrameRate:
    def test_variable_rate_preserves_duration_and_count(self, tmp_path: Path) -> None:
        """Use the whole video timing when the recording cadence changes."""
        source_path = str(tmp_path / "variable.webm")
        target_path = str(tmp_path / "processed.mp4")
        write_browser_recorded_webm(source_path, frame_count=152, slow_after=32)

        video_info = VideoInfo.from_video_path(source_path)
        process_video(source_path, target_path, callback=lambda frame, _: frame)
        with av.open(target_path) as output:
            frames = list(output.decode(video=0))
            output_duration = len(frames) / float(output.streams.video[0].average_rate)

        assert video_info.total_frames == 152
        assert len(frames) == 152
        assert output_duration == pytest.approx(12.9, abs=0.2)

    def test_process_video_keeps_browser_webm_duration(self, tmp_path: Path) -> None:
        """Processing a browser WebM writes the output at ~30 fps, not 1000 fps."""
        source_path = str(tmp_path / "browser.webm")
        target_path = str(tmp_path / "processed.mp4")
        write_browser_recorded_webm(source_path, frame_count=60)

        process_video(
            source_path=source_path,
            target_path=target_path,
            callback=lambda frame, _: frame,
        )

        assert VideoInfo.from_video_path(target_path).fps == pytest.approx(
            30.3, rel=0.03
        )


@patch("supervision.video.process._mux_audio")
def test_process_video_preserve_audio_calls_mux(
    mock_mux: MagicMock, dummy_video_path: str, tmp_path: Path
) -> None:
    """Call the muxer in best-effort mode after processing the frames."""
    target_path = str(tmp_path / "target_audio.mp4")

    process_video(
        source_path=dummy_video_path,
        target_path=target_path,
        callback=lambda frame, idx: frame,
        preserve_audio=True,
    )
    mock_mux.assert_called_once_with(
        source_path=dummy_video_path, video_path=target_path, raise_on_failure=False
    )


@pytest.mark.parametrize("strict_audio", [False, True])
@patch("supervision.video.process._mux_audio")
def test_process_video_skips_mux_when_audio_disabled(
    mock_mux: MagicMock, dummy_video_path: str, tmp_path: Path, strict_audio: bool
) -> None:
    """Skip audio remuxing when preservation is disabled in either strict setting."""
    target_path = str(tmp_path / "target_no_audio.mp4")

    process_video(
        source_path=dummy_video_path,
        target_path=target_path,
        callback=lambda frame, idx: frame,
        strict_audio=strict_audio,
    )
    mock_mux.assert_not_called()


@pytest.fixture
def source_with_audio(tmp_path: Path) -> str:
    """Write a short video with an Opus audio stream."""
    source_path = str(tmp_path / "source.webm")
    write_browser_recorded_webm(source_path, frame_count=12, audio_seconds=0.25)
    return source_path


class TestProcessVideoAudioRemuxFailure:
    """Check strict and default handling of a mux failure."""

    def test_raises_on_remux_failure(
        self, source_with_audio: str, tmp_path: Path
    ) -> None:
        """Raise with the original error and keep the processed video playable."""
        target_path = str(tmp_path / "target.mp4")
        failure = PermissionError("could not replace output video")

        with patch(
            "supervision._cv2._video.os.replace", autospec=True, side_effect=failure
        ):
            with pytest.raises(RuntimeError, match="Audio remuxing failed") as error:
                process_video(
                    source_path=source_with_audio,
                    target_path=target_path,
                    callback=lambda frame, idx: frame,
                    preserve_audio=True,
                    strict_audio=True,
                )

        assert error.value.__cause__ is failure
        with av.open(target_path) as output:
            assert sum(1 for _ in output.decode(video=0)) == 12
            assert not output.streams.audio
        assert {path.name for path in tmp_path.iterdir()} == {
            "source.webm",
            "target.mp4",
        }

    def test_falls_back_by_default_on_remux_failure(
        self,
        source_with_audio: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Warn and keep the video available when strict audio is omitted."""
        target_path = str(tmp_path / "target.mp4")
        failure = PermissionError("could not replace output video")
        mux_logger = logging.getLogger("supervision._cv2._video")
        # Capture here because the parent supervision logger can stop propagation.
        monkeypatch.setattr(
            mux_logger, "handlers", [*mux_logger.handlers, caplog.handler]
        )

        with patch(
            "supervision._cv2._video.os.replace", autospec=True, side_effect=failure
        ):
            process_video(
                source_path=source_with_audio,
                target_path=target_path,
                callback=lambda frame, idx: frame,
                preserve_audio=True,
            )

        assert (
            "supervision._cv2._video",
            logging.WARNING,
            "Audio remuxing failed: could not replace output video. "
            "Output video has no audio.",
        ) in caplog.record_tuples
        with av.open(target_path) as output:
            assert sum(1 for _ in output.decode(video=0)) == 12
            assert not output.streams.audio


def test_process_video_strict_audio_skips_silent_source(
    dummy_video_path: str, tmp_path: Path
) -> None:
    """Skip reading the processed target for a source with no audio stream."""
    target_path = str(tmp_path / "target.mp4")

    with patch("av.open", wraps=av.open) as open_container:
        process_video(
            source_path=dummy_video_path,
            target_path=target_path,
            callback=lambda frame, idx: frame,
            preserve_audio=True,
            strict_audio=True,
        )

    assert call(dummy_video_path, mode="r") in open_container.call_args_list
    assert call(target_path, mode="r") not in open_container.call_args_list
    with av.open(target_path) as output:
        assert sum(1 for _ in output.decode(video=0)) == 10
        assert not output.streams.audio
