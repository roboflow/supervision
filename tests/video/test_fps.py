"""Tests for the rolling frames-per-second monitor."""

import pytest

from supervision.video.fps import FPSMonitor


def test_fps_monitor_uses_frame_intervals(monkeypatch: pytest.MonkeyPatch) -> None:
    """FPSMonitor must divide elapsed time by intervals, not sample count."""
    timestamps = iter([0.0, 0.5, 1.0])
    monkeypatch.setattr(
        "supervision.video.fps.time.monotonic", lambda: next(timestamps)
    )

    fps_monitor = FPSMonitor()
    fps_monitor.tick()
    fps_monitor.tick()
    fps_monitor.tick()

    assert fps_monitor.fps == pytest.approx(2.0)
