"""Tests for video metadata and frame-rate estimation."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal
from unittest.mock import MagicMock, patch

import av
import numpy as np
import pytest

from supervision import _cv2 as cv2
from supervision._cv2._video import _leading_frame_times, _packet_timing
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


@pytest.mark.parametrize("release_fails", [False, True])
def test_video_info_releases_capture_on_metadata_error(release_fails: bool) -> None:
    """Release the capture once without masking the original metadata error."""
    capture = MagicMock()
    capture.get.side_effect = OSError("metadata unavailable")
    if release_fails:
        capture.release.side_effect = RuntimeError("release failed")

    with patch.object(cv2, "VideoCapture", return_value=capture):
        with pytest.raises(OSError, match="metadata unavailable"):
            VideoInfo.from_video_path("broken.mp4")

    capture.release.assert_called_once_with()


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
    stream.codec_context.width = 32
    stream.codec_context.height = 16
    stream.codec_context.pix_fmt = "yuv420p"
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


def _timed_frame(
    pts: int, duration: int, ticks_per_second: int | None
) -> av.VideoFrame:
    """Build a decoded frame, without a time base when `ticks_per_second` is `None`."""
    frame = av.VideoFrame(8, 8, "yuv420p")
    frame.pts, frame.duration = pts, duration
    if ticks_per_second is not None:
        frame.time_base = Fraction(1, ticks_per_second)
    return frame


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
        ("frame_specs", "expected"),
        [
            pytest.param(
                [(0, 0, 1000), (40, 0, 1000), (80, 0, 1000), (120, 0, 1000)],
                (25.0, 4),
                id="all-durations-unset",
            ),
            pytest.param(
                [(0, 100, 1000), (40, 100, 1000), (80, 0, 1000)],
                (25.0, 3),
                id="last-duration-unset-resets-previous",
            ),
            pytest.param(
                [(0, 40, None), (40, 40, None), (80, 40, None)],
                None,
                id="time-base-unset",
            ),
            pytest.param(
                [(0, 40, 1000), (40, 40, 1000), (80, 40, None)],
                None,
                id="last-time-base-unset",
            ),
        ],
    )
    def test_video_timing_handles_missing_frame_metadata(
        self,
        frame_specs: Sequence[tuple[int, int, int | None]],
        expected: tuple[float, int] | None,
    ) -> None:
        """An unset duration uses the frame interval; an unset time base gives none."""
        frames = [_timed_frame(*spec) for spec in frame_specs]
        container = MagicMock()
        container.__enter__.return_value = container
        container.decode.return_value = iter(frames)

        with patch("av.open", return_value=container):
            timing = _video_timing("missing-metadata.webm")

        assert timing == (None if expected is None else pytest.approx(expected))

    def test_video_timing_treats_zero_time_base_as_unset(self) -> None:
        """PyAV 19.1 reports an unset time base as zero, which gives no timing."""
        frames = [
            MagicMock(time_base=Fraction(0, 1), time=float("nan"), duration=40)
            for _ in range(3)
        ]
        container = MagicMock()
        container.__enter__.return_value = container
        container.decode.return_value = iter(frames)

        with patch("av.open", return_value=container):
            timing = _video_timing("zero-time-base.webm")

        assert timing is None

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
        ("frame_count", "expected"),
        [
            pytest.param(64, 64, id="at-the-cap-flush-packet-not-counted"),
            pytest.param(65, None, id="over-the-cap"),
        ],
    )
    def test_packet_cap_counts_packets_with_data(
        self, tmp_path: Path, frame_count: int, expected: int | None
    ) -> None:
        """The packet cap counts real packets only, not PyAV's empty flush packet."""
        source_path = str(tmp_path / "capped.webm")
        write_browser_recorded_webm(source_path, frame_count=frame_count)

        timing = _packet_timing(source_path, max_packets=64)

        assert (None if timing is None else timing[1]) == expected

    def test_short_mp4_skips_packet_scan(self, tmp_path: Path) -> None:
        """A short MP4 keeps its metadata without scanning video packets."""
        video_path = _write_constant_rate_video(tmp_path / "short.mp4", frames=10)

        with _mock_packet_scan() as scan:
            video_info = VideoInfo.from_video_path(video_path)

        scan.assert_not_called()
        assert (video_info.fps, video_info.total_frames) == (25.0, 10)

    @pytest.mark.parametrize(
        "timestamps",
        [
            pytest.param([0, 40, None, 120, 160], id="untimed-packet"),
            pytest.param(range(0, 65 * 40, 40), id="scan-truncated-at-cap"),
        ],
    )
    def test_incomplete_packet_scan_keeps_metadata(
        self, tmp_path: Path, timestamps: Sequence[int | None]
    ) -> None:
        """An incomplete scan cannot replace the reported count or rate."""
        video_path = _write_constant_rate_video(tmp_path / "short.mkv", frames=5)
        with _mock_packet_scan() as scan:
            scan.return_value = [
                MagicMock(spec=av.Packet, size=1, pts=pts, duration=40)
                for pts in timestamps
            ]

            video_info = VideoInfo.from_video_path(video_path)

        scan.assert_called_once()
        assert (video_info.fps, video_info.total_frames) == (25.0, 5)

    def test_packet_timing_counts_delayed_frames(self, tmp_path: Path) -> None:
        """Packets stored out of display order by B-frames are counted in time order."""
        video_path = _write_constant_rate_video(
            tmp_path / "delayed.mkv", frames=10, max_b_frames=2
        )

        timing = _packet_timing(video_path, max_packets=64)

        assert timing is not None
        assert timing[0] == pytest.approx(25.0)
        assert timing[1] == 10

    @pytest.mark.parametrize(
        ("file_name", "packet_timing"),
        [
            pytest.param("short.mkv", {}, id="matroska-count-matches"),
            pytest.param(
                "short.mkv",
                {"return_value": (20.0, 10)},
                id="matching-count-different-rate",
            ),
            pytest.param(
                "short.mkv",
                {"side_effect": av.FFmpegError(0, "demux failed")},
                id="ffmpeg-error",
            ),
            pytest.param("short.mkv", {"side_effect": OSError("gone")}, id="os-error"),
            pytest.param(
                "short.mkv", {"side_effect": IndexError("no stream")}, id="no-stream"
            ),
            pytest.param(
                "short.mkv", {"return_value": (1000.0, 7)}, id="implausible-rate"
            ),
        ],
    )
    def test_short_video_keeps_metadata(
        self, tmp_path: Path, file_name: str, packet_timing: dict[str, Any]
    ) -> None:
        """A short video keeps metadata unless packet timing gives a new count."""
        video_path = _write_constant_rate_video(tmp_path / file_name, frames=10)

        with patch(
            "supervision.video.info._packet_timing",
            wraps=None if packet_timing else _packet_timing,
            **packet_timing,
        ):
            video_info = VideoInfo.from_video_path(video_path)

        assert (video_info.fps, video_info.total_frames) == (25.0, 10)

    def test_short_webm_ignores_invisible_frames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An invisible VP8 packet does not replace the displayed frame count."""
        video_path = _write_webm_with_invisible_frame(tmp_path)
        original_get = cv2.VideoCapture.get

        def metadata_with_estimated_count(
            self: cv2.VideoCapture, prop_id: int
        ) -> float:
            """Simulate an inaccurate backend frame-count estimate."""
            if prop_id == cv2.CAP_PROP_FRAME_COUNT:
                return 8.0
            return float(original_get(self, prop_id))

        monkeypatch.setattr(cv2.VideoCapture, "get", metadata_with_estimated_count)

        video_info = VideoInfo.from_video_path(video_path)

        assert video_info.total_frames == 9
        assert video_info.fps == pytest.approx(22.5)

    def test_video_over_the_short_threshold_is_not_scanned(
        self, tmp_path: Path
    ) -> None:
        """Metadata above the short-video threshold is used without a packet scan."""
        video_path = _write_constant_rate_video(tmp_path / "long.mkv", frames=65)

        with patch("supervision.video.info._packet_timing") as packet_timing:
            video_info = VideoInfo.from_video_path(video_path)

        packet_timing.assert_not_called()
        assert video_info.total_frames == 65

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


@contextmanager
def _mock_packet_scan() -> Iterator[MagicMock]:
    """Intercept explicit packet scans while preserving PyAV metadata decoding."""
    open_video = av.open
    scan = MagicMock(spec=av.container.InputContainer.demux)

    def watch_demux(path: str, mode: Literal["r"] = "r") -> MagicMock:
        """Delegate decoding to the real container and intercept direct demux calls."""
        source = open_video(path, mode=mode)
        return MagicMock(
            wraps=source, format=source.format, streams=source.streams, demux=scan
        )

    with patch("av.open", side_effect=watch_demux, autospec=True):
        yield scan


def _patch_demuxed_packets(
    monkeypatch: pytest.MonkeyPatch,
    timestamps: list[int | None],
    discarded: int = 0,
    format_flags: int = 0,
    decoding_times: Sequence[int] | None = None,
    keyframes: Sequence[int] = (0,),
) -> Iterator[MagicMock]:
    """Make PyAV open a 25 fps stream whose first `discarded` packets are not shown.

    Returns the packets that demuxing has not read yet.
    """
    container = MagicMock()
    container.__enter__.return_value = container
    packets = iter(
        [
            MagicMock(
                size=1,
                is_discard=index < discarded,
                is_keyframe=index in keyframes,
                pts=pts,
                dts=dts,
            )
            for index, (pts, dts) in enumerate(
                zip(timestamps, decoding_times or range(len(timestamps)))
            )
        ]
    )
    container.demux.return_value = packets
    container.streams.video[0].time_base = Fraction(1, 25)
    container.format.name = "mpegts"
    container.format.flags = format_flags
    monkeypatch.setattr(av, "open", lambda path, **kwargs: container)
    return packets


class TestLeadingFrameTimes:
    def test_sorts_delayed_frames_by_display_time(self, tmp_path: Path) -> None:
        """B-frames stored out of order still give increasing times from zero."""
        video_path = _write_constant_rate_video(
            tmp_path / "delayed.mkv", frames=10, max_b_frames=2
        )

        timing = _leading_frame_times(video_path, count=4)

        assert timing is not None
        assert timing[0] == pytest.approx([0.0, 40.0, 80.0, 120.0])

    def test_reads_file_with_undecodable_title(self, tmp_path: Path) -> None:
        """A title that is not UTF-8 does not prevent reading the timestamps."""
        path = tmp_path / "titled.mkv"
        with av.open(str(path), mode="w") as container:
            container.metadata["title"] = "ascii"
            stream = container.add_stream("mpeg4", rate=25)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for _ in range(3):
                pixels = np.zeros((48, 64, 3), dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        path.write_bytes(path.read_bytes().replace(b"ascii", b"\xe9" * 5))

        timing = _leading_frame_times(str(path), count=3)

        assert timing is not None
        assert timing[0] == pytest.approx([0.0, 40.0, 80.0])

    def test_reads_file_when_pyav_rejects_metadata_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PyAV 19 removed the `metadata_errors` option that older versions accept."""
        video_path = _write_constant_rate_video(tmp_path / "video.mp4", frames=4)
        open_video = av.open
        requested: list[dict[str, str]] = []

        def open_like_pyav_19(file: str, **options: str) -> Any:
            """Record the options and refuse the one that PyAV 19 removed."""
            requested.append(options)
            if "metadata_errors" in options:
                raise TypeError("unexpected keyword argument 'metadata_errors'")
            return open_video(file, **options)

        monkeypatch.setattr(av, "open", open_like_pyav_19)

        timing = _leading_frame_times(video_path, count=3)

        assert requested == [{"mode": "r", "metadata_errors": "replace"}, {"mode": "r"}]
        assert timing is not None
        assert timing[0] == pytest.approx([0.0, 40.0, 80.0])

    def test_skips_invisible_vp8_frame(self, tmp_path: Path) -> None:
        """The fifth packet is never displayed, so its time belongs to no frame."""
        video_path = _write_webm_with_invisible_frame(tmp_path)

        timing = _leading_frame_times(video_path, count=6)

        assert timing is not None
        assert timing[0] == pytest.approx([0.0, 40.0, 80.0, 120.0, 200.0, 240.0])

    def test_skips_frames_trimmed_by_an_edit_list(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Frames cut from the start of a trimmed MP4 are stored but never displayed."""
        _patch_demuxed_packets(monkeypatch, timestamps=[-7, -3, 0, 1], discarded=2)

        assert _leading_frame_times("video.mp4", count=2) == ([0.0, 40.0], [])

    def test_finds_keyframes_in_display_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A keyframe stored before the frames it follows is indexed by its time."""
        _patch_demuxed_packets(
            monkeypatch, timestamps=[0, 2, 1, 5, 3, 4, 6], keyframes=(0, 3, 6)
        )

        assert _leading_frame_times("video.mp4", count=6) == (
            [0.0, 40.0, 80.0, 120.0, 160.0, 200.0],
            [0, 5],
        )

    @pytest.mark.parametrize("min_count", [None, 11])
    def test_returns_none_when_frames_run_out(
        self, tmp_path: Path, min_count: int | None
    ) -> None:
        """A file with fewer frames than accepted gives no times."""
        video_path = _write_constant_rate_video(tmp_path / "short.mp4", frames=10)

        assert _leading_frame_times(video_path, count=11, min_count=min_count) is None

    @pytest.mark.parametrize("min_count", [9, 10])
    def test_accepts_shorter_file_down_to_min_count(
        self, tmp_path: Path, min_count: int
    ) -> None:
        """A file with fewer frames than requested, but enough, gives them all."""
        video_path = _write_constant_rate_video(tmp_path / "short.mp4", frames=10)

        timing = _leading_frame_times(video_path, count=11, min_count=min_count)

        assert timing is not None
        assert timing[0] == pytest.approx([40.0 * index for index in range(10)])

    @pytest.mark.parametrize("name", ["video.mpg", "video.nut"])
    def test_returns_none_for_untrusted_containers(
        self, tmp_path: Path, name: str
    ) -> None:
        """In these containers a timestamp does not identify the decoded frame."""
        video_path = _write_constant_rate_video(tmp_path / name, frames=10)

        assert _leading_frame_times(video_path, count=4) is None

    def test_returns_none_for_unreadable_file(self, tmp_path: Path) -> None:
        """A source that PyAV cannot open gives no times instead of an error."""
        path = tmp_path / "broken.mp4"
        path.write_bytes(b"not a video")

        assert _leading_frame_times(str(path), count=1) is None

    @pytest.mark.parametrize(
        "timestamps",
        [
            pytest.param([0, 1, None, 3], id="missing"),
            pytest.param([0, 1, 1, 2], id="repeated"),
        ],
    )
    def test_returns_none_when_timestamps_do_not_identify_frames(
        self, monkeypatch: pytest.MonkeyPatch, timestamps: list[int | None]
    ) -> None:
        """A missing or repeated timestamp cannot be matched to one frame."""
        _patch_demuxed_packets(monkeypatch, timestamps=timestamps)

        assert _leading_frame_times("video.mp4", count=2) is None

    def test_returns_none_when_decoding_times_restart(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A joined recording that was cut between keyframes is recognized as well."""
        _patch_demuxed_packets(
            monkeypatch, timestamps=[0, 1, 3, 2], decoding_times=[0, 1, 0, 1]
        )

        assert _leading_frame_times("video.ts", count=2) is None

    @pytest.mark.parametrize(
        ("frames", "expected", "expected_read"),
        [
            pytest.param(16, ([0.0, 40.0], [0]), 16, id="read-to-end"),
            pytest.param(100, None, 17, id="too-long"),
        ],
    )
    def test_limits_reading_when_timestamps_can_restart(
        self,
        monkeypatch: pytest.MonkeyPatch,
        frames: int,
        expected: tuple[list[float], list[int]] | None,
        expected_read: int,
    ) -> None:
        """A long MPEG-TS file is not read to its end to find an early frame."""
        unread = _patch_demuxed_packets(
            monkeypatch,
            timestamps=list(range(frames)),
            format_flags=av.format.Flags.ts_discont.value,
        )

        timing = _leading_frame_times("video.ts", count=2)

        assert timing == expected
        assert frames - len(list(unread)) == expected_read


def _write_constant_rate_video(path: Path, frames: int, max_b_frames: int = 0) -> str:
    """Write a 25 fps MPEG-4 video, optionally delaying frames with B-frames."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = max_b_frames
        for _ in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.zeros((48, 64, 3), dtype=np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return str(path)


def _write_webm_with_invisible_frame(directory: Path) -> str:
    """Write ten VP8 packets, one marked invisible, to a WebM file."""
    original = directory / "visible.webm"
    result = directory / "invisible.webm"
    with av.open(str(original), mode="w") as container:
        stream = container.add_stream("libvpx", rate=25)
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(10):
            pixels = np.full((48, 64, 3), index * 20, dtype=np.uint8)
            for packet in stream.encode(
                av.VideoFrame.from_ndarray(pixels, format="rgb24")
            ):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(original)) as source, av.open(str(result), mode="w") as output:
        stream = source.streams.video[0]
        destination = output.add_stream_from_template(stream)
        for index, packet in enumerate(source.demux(stream)):
            if not packet.size:
                continue
            data = bytearray(bytes(packet))
            if index == 4:
                data[0] &= ~0x10
            replacement = av.Packet(bytes(data))
            replacement.pts = packet.pts
            replacement.dts = packet.dts
            replacement.duration = packet.duration
            replacement.time_base = packet.time_base
            replacement.stream = destination
            output.mux(replacement)
    return str(result)
