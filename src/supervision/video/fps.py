"""Measure frames per second while processing.

Purpose: Provide `FPSMonitor`. Scope: Record tick times and report the rolling rate.
Usage: Call `tick` per frame and read `fps`. Outputs: A float rate. Failure: None. Used
by: The package-level video API.
"""

from __future__ import annotations

import time
from collections import deque


class FPSMonitor:
    """A class for monitoring frames per second (FPS) to benchmark latency."""

    def __init__(self, sample_size: int = 30) -> None:
        """
        Args:
            sample_size: The maximum number of observations for latency
                benchmarking.

        Examples:
            ```python
            import supervision as sv

            frames_generator = sv.get_video_frames_generator(
                source_path="<SOURCE_FILE_PATH>")
            fps_monitor = sv.FPSMonitor()

            for frame in frames_generator:
                # your processing code here
                fps_monitor.tick()
                fps = fps_monitor.fps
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
        """Adds a new time stamp to the deque for FPS calculation."""
        self.all_timestamps.append(time.monotonic())

    def reset(self) -> None:
        """Clears all the time stamps from the deque."""
        self.all_timestamps.clear()
