"""Round-trip tests for VideoSink."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.video.info import VideoInfo


def _make_sink(target: Path, height: int = 64, fps: int = 1) -> sv.VideoSink:
    """Build an unopened MJPG sink for a 64 pixel wide video."""
    info = VideoInfo(width=64, height=height, fps=fps, total_frames=None)
    return sv.VideoSink(target_path=str(target), video_info=info, codec="MJPG")


class TestVideoSink:
    """VideoSink writes valid video frames to a file."""

    def test_write_frame_outside_context_raises(self, tmp_path: Path) -> None:
        """write_frame requires an open VideoSink context."""
        sink = _make_sink(tmp_path / "out.avi")

        with pytest.raises(RuntimeError, match="open VideoSink context"):
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))

    def test_write_frame_after_release_failure_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Reject further writes after the underlying writer fails to close."""
        writer = Mock()
        writer.isOpened.return_value = True
        writer.release.side_effect = OSError("writer release failed")
        monkeypatch.setattr(cv2, "VideoWriter", Mock(return_value=writer))
        sink = _make_sink(tmp_path / "out.avi")
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        with pytest.raises(OSError, match="writer release failed"):
            with sink:
                pass

        with pytest.raises(RuntimeError, match="open VideoSink context"):
            sink.write_frame(frame=frame)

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
        sink = _make_sink(tmp_path / "out.avi")

        with pytest.raises(RuntimeError, match="Could not open video writer"):
            with sink:
                pass

    def test_creates_output_file(self, tmp_path: Path) -> None:
        """VideoSink creates a non-empty file at target_path."""
        target = tmp_path / "out.avi"
        frame = np.zeros((64, 64, 3), dtype=np.uint8)

        with _make_sink(target) as sink:
            sink.write_frame(frame=frame)

        assert target.exists()
        assert target.stat().st_size > 0

    def test_writes_multiple_frames(self, tmp_path: Path) -> None:
        """Writing N frames produces a strictly larger file than writing one frame."""
        target_one = tmp_path / "one.avi"
        with _make_sink(target_one, fps=5) as sink:
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))

        target_many = tmp_path / "many.avi"
        with _make_sink(target_many, fps=5) as sink:
            for i in range(10):
                sink.write_frame(frame=np.full((64, 64, 3), i * 20, dtype=np.uint8))

        assert target_many.stat().st_size > target_one.stat().st_size

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((32, 64, 3), id="smaller-height"),
            pytest.param((48, 32, 3), id="smaller-width"),
            pytest.param((96, 128, 3), id="resized-up"),
            pytest.param((48, 64), id="grayscale"),
            pytest.param((48, 64, 4), id="bgra"),
        ],
    )
    def test_write_frame_of_another_shape_raises(
        self, tmp_path: Path, shape: tuple[int, ...]
    ) -> None:
        """A frame that does not match video_info raises instead of being dropped."""
        with _make_sink(tmp_path / "out.avi", height=48) as sink:
            with pytest.raises(ValueError, match=r"must have shape \(48, 64, 3\)"):
                sink.write_frame(frame=np.zeros(shape, dtype=np.uint8))

    def test_non_square_frames_round_trip(self, tmp_path: Path) -> None:
        """Frames matching a non-square video_info are all written and read back."""
        target = str(tmp_path / "out.avi")

        with _make_sink(Path(target), height=48, fps=5) as sink:
            for _ in range(5):
                sink.write_frame(frame=np.zeros((48, 64, 3), dtype=np.uint8))

        frames = list(sv.get_video_frames_generator(target))
        assert len(frames) == 5
        assert frames[0].shape == (48, 64, 3)

    @pytest.mark.parametrize(
        ("width", "height", "expected_shape"),
        [
            pytest.param(65, 48, (48, 66, 3), id="odd-width"),
            pytest.param(64, 49, (50, 64, 3), id="odd-height"),
            pytest.param(65, 49, (50, 66, 3), id="both-odd"),
            pytest.param(64, 48, (48, 64, 3), id="both-even"),
        ],
    )
    def test_padding_preserves_edge_markers(
        self, tmp_path: Path, width: int, height: int, expected_shape: tuple[int, ...]
    ) -> None:
        """Padding keeps edge markers at their original positions."""
        target = str(tmp_path / "edges.avi")
        info = VideoInfo(width=width, height=height, fps=5)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[-1, :] = 255
        frame[:, -1] = 255

        with sv.VideoSink(target, info, codec="MJPG", pad_to_even=True) as sink:
            sink.write_frame(frame)
        (decoded,) = sv.get_video_frames_generator(target)

        assert decoded.shape == expected_shape
        assert info.resolution_wh == (width, height)
        assert decoded[height - 1, :width].mean() > 200
        assert decoded[:height, width - 1].mean() > 200

    def test_padding_keeps_input_shape_validation(self, tmp_path: Path) -> None:
        """The padded output size is not a valid input frame shape."""
        info = VideoInfo(width=65, height=49, fps=5)
        target = str(tmp_path / "edges.avi")

        with sv.VideoSink(target, info, codec="MJPG", pad_to_even=True) as sink:
            with pytest.raises(ValueError, match=r"must have shape \(49, 65, 3\)"):
                sink.write_frame(np.zeros((50, 66, 3), dtype=np.uint8))

    def test_warns_before_ffmpeg_crops_odd_dimensions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unpadded odd frame size reports the FFmpeg cropping risk once."""
        writer = Mock()
        writer.getBackendName.return_value = "FFMPEG"
        monkeypatch.setattr(cv2, "VideoWriter", Mock(return_value=writer))
        sink = _make_sink(tmp_path / "edges.avi", height=49)
        warning = Mock()
        monkeypatch.setattr("supervision.video.sink.logger.warning", warning)

        with sink:
            sink.write_frame(np.zeros((49, 64, 3), dtype=np.uint8))

        warning.assert_called_once()
        assert "pad_to_even" in warning.call_args.args[0]
