"""Round-trip tests for VideoSink."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.video.info import VideoInfo


class TestVideoSink:
    """VideoSink writes valid video frames to a file."""

    def test_write_frame_outside_context_raises(self, tmp_path: Path) -> None:
        """write_frame requires an open VideoSink context."""
        target = str(tmp_path / "out.avi")
        info = VideoInfo(width=64, height=64, fps=1, total_frames=None)
        sink = sv.VideoSink(target_path=target, video_info=info, codec="MJPG")

        with pytest.raises(RuntimeError, match="open VideoSink context"):
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))

    def test_enter_raises_when_writer_does_not_open(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """VideoSink surfaces VideoWriter open failures immediately."""

        class ClosedWriter:
            def isOpened(self) -> bool:
                return False

            def release(self) -> None:
                pass

        monkeypatch.setattr(cv2, "VideoWriter", lambda *args: ClosedWriter())
        target = str(tmp_path / "out.avi")
        info = VideoInfo(width=64, height=64, fps=1, total_frames=None)

        with pytest.raises(RuntimeError, match="Could not open video writer"):
            with sv.VideoSink(target_path=target, video_info=info, codec="MJPG"):
                pass

    def test_creates_output_file(self, tmp_path: Path) -> None:
        """VideoSink creates a non-empty file at target_path."""
        target = str(tmp_path / "out.avi")
        info = VideoInfo(width=64, height=64, fps=1, total_frames=None)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        with sv.VideoSink(target_path=target, video_info=info, codec="MJPG") as sink:
            sink.write_frame(frame=frame)

        assert Path(target).exists()
        assert Path(target).stat().st_size > 0

    def test_writes_multiple_frames(self, tmp_path: Path) -> None:
        """Writing N frames produces a strictly larger file than writing one frame."""
        info = VideoInfo(width=64, height=64, fps=5, total_frames=None)

        target_one = str(tmp_path / "one.avi")
        with sv.VideoSink(
            target_path=target_one, video_info=info, codec="MJPG"
        ) as sink:
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))

        target_many = str(tmp_path / "many.avi")
        with sv.VideoSink(
            target_path=target_many, video_info=info, codec="MJPG"
        ) as sink:
            for i in range(10):
                sink.write_frame(frame=np.full((64, 64, 3), i * 20, dtype=np.uint8))

        assert Path(target_many).stat().st_size > Path(target_one).stat().st_size
