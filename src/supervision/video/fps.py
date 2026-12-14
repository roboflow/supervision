"""Measure frames per second while processing.

Purpose: Provide :class:`~supervision.video.fps.FPSMonitor`. Scope: Record tick times
and report the rolling rate. Usage: Call :meth:`~supervision.video.fps.FPSMonitor.tick`
per frame and read the `fps` property. Outputs: A float rate. Failure: The sample size
must be between zero and `sys.maxsize` inclusive. Used by: The package-level video API.
"""

from __future__ import annotations

import time
from collections import deque


class FPSMonitor:
    """A class for monitoring frames per second (FPS) to benchmark latency."""

    def __init__(self, sample_size: int = 30) -> None:
        """Create a rolling frame-rate monitor with a bounded sample window.

        Args:
            sample_size: The maximum number of observations for latency
                benchmarking, from zero to `sys.maxsize` inclusive.

        Raises:
            ValueError: If the sample size is negative and fits in a Python index.
            OverflowError: If the sample size is outside the Python index range.

        Examples:
            ```pycon
            >>> import supervision as sv
            >>> fps_monitor = sv.FPSMonitor()
            >>> # Tick once per processed frame, for example while iterating over
            >>> # `sv.get_video_frames_generator(source_path=...)`.
            >>> for _ in range(3):
            ...     fps_monitor.tick()
            >>> fps_monitor.fps >= 0.0
            True

            ```
        """
        self.all_timestamps: deque[float] = deque(maxlen=sample_size)

    @property
    def fps(self) -> float:
        """Computes and returns the average FPS based on the stored time stamps.

        Returns:
            The average FPS across the recorded intervals. Returns 0.0 if fewer
            than two time stamps are stored.
        """
        if len(self.all_timestamps) < 2:
            return 0.0
        taken_time = self.all_timestamps[-1] - self.all_timestamps[0]
        frame_intervals = len(self.all_timestamps) - 1
        return frame_intervals / taken_time if taken_time != 0 else 0.0

    def tick(self) -> None:
        """Adds a new time stamp to the deque for FPS calculation.

        Time stamps come from `time.perf_counter`, the highest-resolution clock
        available. On Windows before Python 3.13, `time.monotonic` advances in 15.6 ms
        steps, which is too coarse for timing some single frames.
        """
        self.all_timestamps.append(time.perf_counter())

    def reset(self) -> None:
        """Clears all the time stamps from the deque."""
        self.all_timestamps.clear()
