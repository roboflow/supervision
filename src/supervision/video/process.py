"""Run a callback over video frames and write the result.

Purpose: Provide :func:`~supervision.video.process.process_video`. Scope: Read and write
frames on worker threads and apply the callback up to the requested frame limit. Usage:
Call with a source path, target path and callback. Outputs: A processed video with best-
effort audio remuxing when requested. Failure: Setup errors propagate before processing.
After worker shutdown, a callback error takes precedence over reader and writer errors,
which are reported as `RuntimeError` when raised. Failed audio remuxing logs a warning
and leaves the processed video without audio. An atomic run leaves an existing target
unchanged when it fails. Used by: The package-level video API.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from contextlib import suppress
from queue import Full, Queue

import numpy as np
import numpy.typing as npt
from tqdm.auto import tqdm

from supervision._cv2._video import _mux_audio
from supervision.utils.logger import _get_logger
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo
from supervision.video.sink import VideoSink

logger = _get_logger(__name__)


def process_video(
    source_path: str,
    target_path: str,
    callback: Callable[[npt.NDArray[np.uint8], int], npt.NDArray[np.uint8]],
    *,
    max_frames: int | None = None,
    prefetch: int = 32,
    writer_buffer: int = 32,
    show_progress: bool = False,
    progress_message: str = "Processing video",
    preserve_audio: bool = False,
    atomic: bool = False,
) -> None:
    """Process video frames asynchronously using a threaded pipeline.

    This function orchestrates a three-stage pipeline to optimize video processing
    throughput:

    1. Reader thread: Continuously reads frames from the source video file and
       enqueues them into a bounded queue (`frame_read_queue`). The queue size is
       limited by the `prefetch` parameter to control memory usage.
    2. Main thread (Processor): Dequeues frames from `frame_read_queue`, applies the
       user-defined `callback` function to process each frame, then enqueues the
       processed frames into another bounded queue (`frame_write_queue`) for writing.
       The processing happens in the main thread, simplifying use of stateful objects
       without synchronization.
    3. Writer thread: Dequeues processed frames from `frame_write_queue` and writes
       them sequentially to the output video file. Shutdown waits for any active
       write to finish before releasing the output sink.

    On a processing or writing failure, shutdown stops the reader instead of
    decoding the rest of the source. An active decode is allowed to finish before
    the capture is released; queued writes finish unless the writer itself fails.
    If a callback fails, a secondary reader failure is logged before the original
    callback exception is re-raised.

    Args:
        source_path: Path to the input video file.
        target_path: Path where the processed video will be saved. It must
            refer to a different file from `source_path`.
        callback: Function called for
            each frame, accepting the frame as a numpy array and its zero-based index,
            returning the processed frame.
        max_frames: Optional maximum number of frames to process.
            Processing stops at this cap or at the end of the stream, whichever
            comes first, even when the reported frame count is inaccurate.
            If None, processing continues to the end of the stream (default).
        prefetch: Maximum number of frames buffered by the reader thread.
            Controls memory use; default is 32.
        writer_buffer: Maximum number of frames buffered before writing.
            Controls output buffer size; default is 32.
        show_progress: Whether to display a tqdm progress bar during processing.
            Default is False.
        progress_message: Description shown in the progress bar.
        preserve_audio: If True, copy the audio stream from `source_path` into
            `target_path` after frame processing. Remuxing is done with PyAV;
            no external `ffmpeg` executable is required. If the mux step
            fails, a warning is logged and the output video is saved without
            audio — no exception is raised. When the processed video duration is
            known, audio packets with a presentation timestamp at or after the
            video's end are dropped. Packets are copied whole, so a packet that
            starts before the cutoff can extend past it by less than its duration.
            Default is False.
        atomic: If True, write to a partial file in the target's folder and move it to
            `target_path` once processing and any audio copy are done. If processing
            fails, the partial file is removed and an existing target stays unchanged.
            A failed audio copy still replaces it, with a video without audio. See
            :class:`~supervision.video.sink.VideoSink`. Default is False.

    Returns:
        None

    Raises:
        Exception: If `source_path` cannot be opened.
            :meth:`~supervision.video.info.VideoInfo.from_video_path` raises it as
            `Exception(f"Could not open video at {source_path}")` before any thread
            starts.
        ValueError: If `source_path` and `target_path` refer to the same file, or if
            `atomic` is True and `target_path` names a numbered image sequence.
        PermissionError: If `atomic` is True and `target_path` exists but is not a
            writable file.
        OSError: If `atomic` is True and the file holds fewer frames than were
            written, for example because the disk is full.
        OSError: If `atomic` is True and the finished video cannot be moved to
            `target_path`. It is kept, and the message names its path.
        RuntimeError: If the reader thread fails to open or decode the source
            video, raised as `RuntimeError(f"Reader thread raised: {exc!r}")`
            from the reader exception. A decoder error recorded by the PyAV
            fallback is retained in the exception cause chain.
        RuntimeError: If writing a processed frame to `target_path` fails, raised
            as `RuntimeError(f"Writer thread raised: {exc!r}")` from the original
            exception. Exceptions raised by `callback` are re-raised unchanged.
        TypeError: If `callback` returns `None` instead of the processed frame.

    Note:
        If OpenCV reports a decode failure as end of stream, processing ends
        silently.

    Example:
        ```python
        import supervision as sv
        from rfdetr import RFDETRMedium

        model = RFDETRMedium()
        box_annotator = sv.BoxAnnotator()

        def callback(frame, frame_index):
            # Frames are BGR; RF-DETR expects RGB. Return the annotated frame.
            detections = model.predict(frame[:, :, ::-1])
            return box_annotator.annotate(frame.copy(), detections)

        sv.process_video(
            source_path="source.mp4",
            target_path="target.mp4",
            callback=callback,
            preserve_audio=True,
        )
        ```
    """
    # A new output does not exist yet. Leave path errors to the reader or writer.
    with suppress(OSError):
        if os.path.samefile(source_path, target_path):
            raise ValueError(
                "source_path and target_path must refer to different files."
            )

    video_info = VideoInfo.from_video_path(video_path=source_path)
    video_total_frames = video_info.total_frames or 0
    total_frames = video_total_frames
    if max_frames is not None:
        total_frames = min(video_total_frames, max_frames)

    frame_read_queue: Queue[tuple[int, npt.NDArray[np.uint8]] | None] = Queue(
        maxsize=prefetch
    )
    frame_write_queue: Queue[npt.NDArray[np.uint8] | None] = Queue(
        maxsize=writer_buffer
    )

    reader_exception: Exception | None = None
    writer_exception: Exception | None = None
    stop_reader = threading.Event()

    def reader_thread() -> None:
        """Feed frames into the bounded queue until EOF, failure or cancellation."""
        nonlocal reader_exception
        frame_generator = None
        try:
            frame_generator = get_video_frames_generator(source_path=source_path)
            frame_index = 0
            # `max_frames` caps the read here. Passed as `end`, it would be checked
            # against OpenCV's frame count, which can be lower than what the video
            # holds.
            while not stop_reader.is_set() and (
                # No cap, or the cap is not reached yet.
                max_frames is None or frame_index < max_frames
            ):
                try:
                    frame = next(frame_generator)
                except StopIteration:
                    break
                while not stop_reader.is_set():
                    try:
                        frame_read_queue.put((frame_index, frame), timeout=0.1)
                        break
                    except Full:
                        pass
                frame_index += 1
        except Exception as exc:
            # The main loop blocks on `frame_read_queue.get()` with no timeout,
            # so a reader failure must still enqueue the sentinel or the call
            # never returns. Surface the error once the pipeline has shut down.
            reader_exception = exc
        finally:
            if frame_generator is not None:
                try:
                    frame_generator.close()
                except Exception as exc:
                    if reader_exception is None:
                        reader_exception = exc
            # A cancelled consumer no longer drains the queue. Both frame and EOF
            # puts must therefore be interruptible, even when the queue is full.
            while not stop_reader.is_set():
                try:
                    frame_read_queue.put(None, timeout=0.1)
                    break
                except Full:
                    pass

    def writer_thread(video_sink: VideoSink) -> None:
        """Write processed frames until the sentinel, keeping the first write error.

        The main loop puts frames into the bounded write queue without a timeout, so
        after a failed write this thread keeps taking frames off the queue and discards
        them; otherwise a full queue blocks the main loop forever. The error is raised
        once the pipeline has shut down.
        """
        nonlocal writer_exception
        while True:
            frame = frame_write_queue.get()
            if frame is None:
                break
            if writer_exception is not None:
                continue
            try:
                video_sink.write_frame(frame=frame)
            except Exception as exc:
                writer_exception = exc

    reader_worker = threading.Thread(target=reader_thread, daemon=True)
    with VideoSink(
        target_path=target_path, video_info=video_info, atomic=atomic
    ) as video_sink:
        if atomic and preserve_audio:
            # Add the audio before the swap, so the target never holds a silent video.
            video_sink._before_replace = lambda partial_path: _mux_audio(
                source_path=source_path, video_path=partial_path
            )
        writer_worker = threading.Thread(
            target=writer_thread,
            args=(video_sink,),
            daemon=True,
        )

        reader_worker.start()
        writer_worker.start()

        progress_bar = tqdm(
            total=total_frames,
            disable=not show_progress,
            desc=progress_message,
        )

        exception_in_worker: BaseException | None = None
        try:
            while True:
                read_item = frame_read_queue.get()
                if read_item is None:
                    break

                frame_index, frame = read_item
                try:
                    processed_frame = callback(frame, frame_index)
                    # `None` is the writer's end-of-stream sentinel; queueing it
                    # would stop the writer while frames keep arriving.
                    if processed_frame is None:
                        raise TypeError(
                            f"`callback` returned None for frame {frame_index}; "
                            "it must return the processed frame."
                        )
                    frame_write_queue.put(processed_frame)
                    progress_bar.update(1)
                except BaseException as exc:
                    exception_in_worker = exc
                    break
                if writer_exception is not None:
                    break
        finally:
            stop_reader.set()
            frame_write_queue.put(None)
            reader_worker.join()
            writer_worker.join()
            progress_bar.close()
            if exception_in_worker is not None:
                # Callback errors stay primary, but secondary reader failures
                # must remain visible after both worker threads have stopped.
                if reader_exception is not None:
                    logger.error(
                        "Reader thread failed while handling a processing error.",
                        exc_info=(
                            type(reader_exception),
                            reader_exception,
                            reader_exception.__traceback__,
                        ),
                    )
                raise exception_in_worker
            if reader_exception is not None:
                raise RuntimeError(
                    f"Reader thread raised: {reader_exception!r}"
                ) from reader_exception
            if writer_exception is not None:
                raise RuntimeError(
                    f"Writer thread raised: {writer_exception!r}"
                ) from writer_exception

    if preserve_audio and not atomic:
        _mux_audio(source_path=source_path, video_path=target_path)
