"""Tests for video metadata and frame-rate estimation."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest

from supervision import _cv2 as cv2
from supervision._cv2._video import _packet_timing
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo, _video_timing
from tests.helpers import write_browser_recorded_webm


def test_video_info(dummy_video_path: str) -> None:
    """Verify that VideoInfo correctly retrieves metadata from a video file.

    Scenario: Retrieving metadata from a video file using `VideoInfo`.
    Expected: Correct width, height, fps, and frame count are returned, which is
    essential for initializing annotators or calculating statistics.
    """
    video_info = VideoInfo.from_video_path(dummy_video_path)
    assert video_info.width == 640
    assert video_info.height == 480
    assert video_info.fps == pytest.approx(25.0)
    assert isinstance(video_info.fps, float)
    assert video_info.total_frames == 10
    assert video_info.resolution_wh == (640, 480)


def test_video_info_float_fps(
    dummy_video_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that VideoInfo preserves non-integer FPS values as floats.

    Scenario: Retrieving metadata from a video while OpenCV reports 23.976 fps.
    Expected: fps is returned as the original float value, not truncated to an
    integer. This prevents frame-timing drift in long videos.
    """
    original_get = cv2.VideoCapture.get

    def mocked_get(self: cv2.VideoCapture, prop_id: int) -> float:
        """Override only FPS while preserving the capture's other metadata."""
        if prop_id == cv2.CAP_PROP_FPS:
            return 23.976
        return float(original_get(self, prop_id))

    monkeypatch.setattr(cv2.VideoCapture, "get", mocked_get)

    video_info = VideoInfo.from_video_path(dummy_video_path)
    assert isinstance(video_info.fps, float)
    assert video_info.fps == pytest.approx(23.976)
    assert video_info.fps != int(video_info.fps)


#: Skips tests that tag a display rotation, which PyAV offers from 17.1.
_requires_display_rotation = pytest.mark.skipif(
    not hasattr(av.video.stream.VideoStream, "set_display_rotation"),
    reason="Tagging a display rotation needs PyAV 17.1 or newer.",
)


@_requires_display_rotation
def test_video_info_and_frames_follow_display_rotation(tmp_path: Path) -> None:
    """Report and yield a phone-style portrait clip upright, not as it is stored."""
    video_path = str(tmp_path / "portrait.mp4")
    container = av.open(video_path, mode="w")
    stream = container.add_stream("mpeg4", rate=5)
    stream.width = 32
    stream.height = 16
    stream.pix_fmt = "yuv420p"
    stream.set_display_rotation(90)
    stored_frame = np.zeros((16, 32, 3), dtype=np.uint8)
    for _ in range(3):
        for packet in stream.encode(av.VideoFrame.from_ndarray(stored_frame)):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    video_info = VideoInfo.from_video_path(video_path)
    frames = list(get_video_frames_generator(video_path))

    assert video_info.resolution_wh == (16, 32)
    assert len(frames) == 3
    assert all(frame.shape == (32, 16, 3) for frame in frames)


class TestVideoInfoFrameRate:
    def test_reports_timestamp_rate_for_browser_recorded_webm(
        self, tmp_path: Path
    ) -> None:
        """A browser WebM reports its ~30 fps and 60 frames, not the 1 kHz timebase."""
        video_path = str(tmp_path / "browser.webm")
        write_browser_recorded_webm(video_path, frame_count=60)

        video_info = VideoInfo.from_video_path(video_path)

        assert video_info.fps == pytest.approx(30.3, rel=0.03)
        assert video_info.total_frames == pytest.approx(60, abs=2)

    def test_short_variable_rate_uses_last_frame_duration(self, tmp_path: Path) -> None:
        """A long interval does not become the final frame's duration."""
        source_path = str(tmp_path / "short-variable.webm")
        write_browser_recorded_webm(source_path, frame_count=4, gap_after=2)

        timing = _video_timing(source_path)

        assert timing is not None
        fps, count = timing
        assert count == 4
        assert count / fps == pytest.approx(1.132, abs=0.01)

    @pytest.mark.parametrize(
        ("frame_count", "gap_after", "slow_after", "fps"),
        [
            pytest.param(4, 2, None, 3.534, id="four-frames-with-pause"),
            pytest.param(4, None, None, 30.30, id="four-frames"),
            pytest.param(20, None, None, 29.85, id="twenty-frames"),
            pytest.param(64, None, 2, 10.32, id="sixty-four-frames-at-the-cap"),
        ],
    )
    def test_short_browser_webm_reports_its_frames(
        self,
        tmp_path: Path,
        frame_count: int,
        gap_after: int | None,
        slow_after: int | None,
        fps: float,
    ) -> None:
        """A short browser WebM reports its real frame count and timestamp rate."""
        source_path = str(tmp_path / "short.webm")
        write_browser_recorded_webm(
            source_path,
            frame_count=frame_count,
            gap_after=gap_after,
            slow_after=slow_after,
        )

        video_info = VideoInfo.from_video_path(source_path)

        assert video_info.total_frames == frame_count
        assert video_info.fps == pytest.approx(fps, rel=0.01)

    @pytest.mark.parametrize(
        ("frame_count", "counted"),
        [
            pytest.param(64, True, id="cap-counts-only-packets-with-data"),
            pytest.param(65, False, id="over-the-cap"),
        ],
    )
    def test_packet_cap_ignores_the_flush_packet(
        self, tmp_path: Path, frame_count: int, counted: bool
    ) -> None:
        """The packet cap counts real packets only, not PyAV's empty flush packet."""
        source_path = str(tmp_path / "capped.webm")
        write_browser_recorded_webm(source_path, frame_count=frame_count)

        timing = _packet_timing(source_path, max_packets=64)

        assert (timing is not None and timing[1] == frame_count) == counted

    def test_packet_timing_skips_other_containers(self, tmp_path: Path) -> None:
        """Containers other than the requested formats are not demuxed."""
        video_path = str(tmp_path / "short.mp4")
        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48)
        )
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()

        timing = _packet_timing(video_path, container_formats=frozenset({"webm"}))

        assert timing is None

    def test_short_constant_rate_video_keeps_metadata(self, tmp_path: Path) -> None:
        """A short video whose timestamps agree keeps the metadata values exactly."""
        video_path = str(tmp_path / "short.mp4")
        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48)
        )
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()

        video_info = VideoInfo.from_video_path(video_path)

        assert video_info.fps == 25.0
        assert video_info.total_frames == 10

    @pytest.mark.parametrize(
        "error",
        [av.FFmpegError(0, "demux failed"), OSError("gone"), IndexError("no stream")],
    )
    def test_short_video_keeps_metadata_when_packets_cannot_be_read(
        self, tmp_path: Path, error: Exception
    ) -> None:
        """A packet-count failure on a short video keeps the metadata values."""
        video_path = str(tmp_path / "short.mp4")
        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48)
        )
        for _ in range(10):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()

        with patch("supervision.video.info._packet_timing", side_effect=error):
            video_info = VideoInfo.from_video_path(video_path)

        assert (video_info.fps, video_info.total_frames) == (25.0, 10)

    def test_longer_audio_does_not_inflate_video_frame_count(
        self, tmp_path: Path
    ) -> None:
        """Count video frames independently of a longer audio track."""
        source_path = str(tmp_path / "audio.webm")
        write_browser_recorded_webm(source_path, frame_count=60, audio_seconds=4)

        video_info = VideoInfo.from_video_path(source_path)

        assert video_info.total_frames == 60

    def test_keeps_high_frame_rate_confirmed_by_timestamps(
        self, tmp_path: Path
    ) -> None:
        """A genuine 480 fps video keeps its rate after the timestamp check."""
        video_path = str(tmp_path / "high_speed.mp4")
        writer = cv2.VideoWriter(
            video_path, cv2.VideoWriter_fourcc(*"mp4v"), 480, (64, 48)
        )
        for _ in range(40):
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        writer.release()

        video_info = VideoInfo.from_video_path(video_path)

        assert video_info.fps == pytest.approx(480.0, rel=0.01)
        assert video_info.total_frames == 40

    @patch("supervision.video.info._measure_fps")
    def test_does_not_decode_frames_for_plausible_rate(
        self, measure_fps: MagicMock, dummy_video_path: str
    ) -> None:
        """Keep the 25 fps metadata rate without sampling frames to measure it."""
        VideoInfo.from_video_path(dummy_video_path)

        measure_fps.assert_not_called()
