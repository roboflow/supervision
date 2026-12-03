"""Tests for the rolling frames-per-second monitor."""

import pytest

from supervision.video.fps import FPSMonitor


class TestFPSMonitor:
    """Verify frame-rate calculation and the lifetime of stored observations."""

    def test_uses_frame_intervals(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Divide elapsed time by intervals to calculate the frame rate."""
        timestamps = iter([0.0, 0.5, 1.0])
        monkeypatch.setattr(
            "supervision.video.fps.time.monotonic", lambda: next(timestamps)
        )
        fps_monitor = FPSMonitor()

        fps_monitor.tick()
        fps_monitor.tick()
        fps_monitor.tick()

        assert fps_monitor.fps == pytest.approx(2.0)

    def test_reset_clears_observations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reset a populated monitor to its initial zero frame rate."""
        timestamps = iter([0.0, 0.5])
        monkeypatch.setattr(
            "supervision.video.fps.time.monotonic", lambda: next(timestamps)
        )
        fps_monitor = FPSMonitor()
        fps_monitor.tick()
        fps_monitor.tick()

        fps_monitor.reset()

        assert fps_monitor.fps == 0.0
        assert not fps_monitor.all_timestamps
