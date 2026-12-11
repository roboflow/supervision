"""Tests for the rolling frames-per-second monitor."""

import pytest

from supervision.video.fps import FPSMonitor


class TestFPSMonitor:
    """Verify frame-rate calculation and the lifetime of stored observations."""

    @pytest.mark.parametrize(
        ("interval", "expected_fps"),
        [
            pytest.param(0.5, 2.0, id="half-second-frames"),
            pytest.param(0.002, 500.0, id="frames-shorter-than-a-coarse-clock-step"),
        ],
    )
    def test_uses_frame_intervals(
        self, monkeypatch: pytest.MonkeyPatch, interval: float, expected_fps: float
    ) -> None:
        """Divide elapsed time by intervals to calculate the frame rate."""
        timestamps = iter([0.0, interval, 2 * interval])
        monkeypatch.setattr(
            "supervision.video.fps.time.perf_counter", lambda: next(timestamps)
        )
        fps_monitor = FPSMonitor()

        fps_monitor.tick()
        fps_monitor.tick()
        fps_monitor.tick()

        assert fps_monitor.fps == pytest.approx(expected_fps)

    def test_reset_clears_observations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reset a populated monitor to its initial zero frame rate."""
        timestamps = iter([0.0, 0.5])
        monkeypatch.setattr(
            "supervision.video.fps.time.perf_counter", lambda: next(timestamps)
        )
        fps_monitor = FPSMonitor()
        fps_monitor.tick()
        fps_monitor.tick()

        fps_monitor.reset()

        assert fps_monitor.fps == 0.0
        assert not fps_monitor.all_timestamps
