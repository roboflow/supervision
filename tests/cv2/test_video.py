"""Tests for the PyAV-backed video compatibility surface."""

from __future__ import annotations

import errno
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import av
import numpy as np
import pytest
from scipy import ndimage

from supervision import _cv2, get_video_frames_generator, process_video
from supervision._cv2._video import (
    _copy_video_packets,
    _frame_timings,
    _mux_audio,
    _mux_retimed_video_packets,
    _open_read_container,
    _opencv_encoder_options,
    _packet_ranks,
    _VideoCapture,
    _VideoWriter,
)
from supervision.video.info import VideoInfo, _video_timing
from tests.helpers import (
    run_python_source,
    run_without_opencv,
    write_browser_recorded_webm,
)


def _write_video(path: Path, values: list[int], fps: int = 5) -> None:
    """Write a small deterministic MPEG-4 video for fallback tests."""
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.codec_context.width = 16
    stream.codec_context.height = 16
    stream.codec_context.pix_fmt = "yuv420p"
    try:
        for value in values:
            frame = av.VideoFrame.from_ndarray(
                np.full((16, 16, 3), value, dtype=np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def _write_video_with_audio(
    path: Path,
    frame_count: int = 5,
    fps: int = 5,
    *,
    audio_first: bool = False,
    audio_delay: int = 0,
    video_start: int = 0,
    audio_codec: str = "aac",
) -> None:
    """Write a short video with audio and optional stream timing offsets."""
    container = av.open(str(path), mode="w")
    audio_stream = (
        container.add_stream(audio_codec, rate=8_000) if audio_first else None
    )
    video_stream = container.add_stream("mpeg4", rate=fps)
    video_stream.codec_context.width = 16
    video_stream.codec_context.height = 16
    video_stream.codec_context.pix_fmt = "yuv420p"
    if audio_stream is None:
        audio_stream = container.add_stream(audio_codec, rate=8_000)
    audio_stream.codec_context.layout = "mono"
    try:
        for value in range(frame_count):
            frame = av.VideoFrame.from_ndarray(
                np.full((16, 16, 3), value * 20, dtype=np.uint8), format="bgr24"
            )
            frame.pts = value + video_start * fps
            for packet in video_stream.encode(frame):
                container.mux(packet)

        samples = np.zeros((1, 8_000), dtype=np.int16)
        audio_frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        audio_frame.sample_rate = 8_000
        audio_frame.pts = (video_start + audio_delay) * 8_000
        for packet in audio_stream.encode(audio_frame):
            container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    finally:
        container.close()


@pytest.mark.parametrize("audio_first", [False, True])
@pytest.mark.parametrize("suffix", [".mp4", ".mkv"])
def test_fallback_capture_handles_audio_before_video(
    tmp_path: Path, audio_first: bool, suffix: str
) -> None:
    """Read metadata, count frames and seek independently of container stream order."""
    source_path = tmp_path / f"stream_order{suffix}"
    _write_video_with_audio(source_path, audio_first=audio_first)
    with av.open(str(source_path)) as container:
        assert container.streams.video[0].index == int(audio_first)

    capture = _VideoCapture(str(source_path))
    try:
        assert capture.isOpened()
        assert capture.get(_cv2.CAP_PROP_FRAME_WIDTH) == 16
        assert capture.get(_cv2.CAP_PROP_FRAME_HEIGHT) == 16
        assert capture.get(_cv2.CAP_PROP_FRAME_COUNT) == 5
        assert capture.get(_cv2.CAP_PROP_POS_FRAMES) == 0
        assert capture.grab()
        success, frame = capture.read()
        assert success
        assert frame is not None
        assert float(frame.mean()) == pytest.approx(20, abs=4)
        assert capture.set(_cv2.CAP_PROP_POS_FRAMES, 1)
        success, frame = capture.read()
        assert success
        assert frame is not None
        assert float(frame.mean()) == pytest.approx(20, abs=4)
    finally:
        capture.release()


@pytest.mark.parametrize("prefetch", [0, 2])
def test_public_video_reader_handles_audio_before_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefetch: int
) -> None:
    """Read an audio-first file through the public APIs using the fallback backend."""
    source_path = tmp_path / "audio_first.mp4"
    _write_video_with_audio(source_path, audio_first=True)
    monkeypatch.setattr(_cv2, "VideoCapture", _VideoCapture)

    info = VideoInfo.from_video_path(str(source_path))
    frames = list(
        get_video_frames_generator(
            str(source_path), start=1, end=4, stride=2, prefetch=prefetch
        )
    )

    assert info.total_frames == 5
    assert info.resolution_wh == (16, 16)
    assert len(frames) == 2
    assert [float(frame.mean()) for frame in frames] == pytest.approx([20, 60], abs=4)


@pytest.fixture
def failing_fallback_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, av.error.InvalidDataError]:
    """Make the fallback decoder fail after reading three real MPEG-4 frames."""
    source_path = tmp_path / "source.mp4"
    _write_video(source_path, list(range(10)))
    decode_error = av.error.InvalidDataError(errno.EINVAL, "test decode failure")

    def fail_on_fourth(frames: Iterator[av.VideoFrame]) -> Iterator[av.VideoFrame]:
        """Decode the first three frames, then raise the decoder error."""
        yield from islice(frames, 3)
        raise decode_error

    class FailingCapture(_VideoCapture):
        """Inject a failure at the PyAV iterator boundary."""

        def __init__(self, source: str) -> None:
            """Open the fallback capture and wrap its decoder iterator."""
            super().__init__(source)
            assert self._frames is not None
            self._frames = fail_on_fourth(self._frames)

    monkeypatch.setattr(_cv2, "VideoCapture", FailingCapture)
    return str(source_path), decode_error


class TestFallbackVideoDecodeError:
    """Verify that video consumers surface stored fallback decoder errors."""

    @pytest.mark.parametrize(
        ("start", "end", "stride", "iterative_seek", "prefetch"),
        [
            pytest.param(0, None, 1, False, 0, id="read"),
            pytest.param(0, 4, 4, False, 0, id="stride-grab-at-range-end"),
            pytest.param(4, None, 1, False, 0, id="position-seek"),
            pytest.param(4, None, 1, True, 0, id="iterative-seek"),
            pytest.param(12, None, 1, False, 0, id="seek-past-frame-count"),
            pytest.param(0, None, 1, False, 2, id="prefetch"),
        ],
    )
    def test_frame_generator_raises(
        self,
        failing_fallback_video: tuple[str, av.error.InvalidDataError],
        start: int,
        end: int | None,
        stride: int,
        iterative_seek: bool,
        prefetch: int,
    ) -> None:
        """Surface the original decoder error from each route through the generator."""
        source_path, decode_error = failing_fallback_video
        frames = get_video_frames_generator(
            source_path,
            start=start,
            end=end,
            stride=stride,
            iterative_seek=iterative_seek,
            prefetch=prefetch,
        )

        with patch.object(
            _VideoCapture, "read", autospec=True, side_effect=_VideoCapture.read
        ) as read:
            with pytest.raises(
                RuntimeError, match="Failed to decode video"
            ) as exc_info:
                list(frames)

        error = exc_info.value.__cause__ if prefetch else exc_info.value
        assert isinstance(error, RuntimeError)
        assert error.__cause__ is decode_error
        assert read.call_count == 4

    def test_capture_read_returns_failure(
        self, failing_fallback_video: tuple[str, av.error.InvalidDataError]
    ) -> None:
        """Return the OpenCV-shaped failure tuple on a direct fallback read."""
        source_path, _ = failing_fallback_video
        capture = _cv2.VideoCapture(source_path)
        try:
            assert capture.set(_cv2.CAP_PROP_POS_FRAMES, 3)

            result = capture.read()
        finally:
            capture.release()

        assert result == (False, None)

    def test_process_video_raises(
        self,
        failing_fallback_video: tuple[str, av.error.InvalidDataError],
        tmp_path: Path,
    ) -> None:
        """Surface the decoder error through the processing reader thread."""
        source_path, decode_error = failing_fallback_video
        target_path = str(tmp_path / "target.mp4")

        with pytest.raises(RuntimeError, match="Reader thread raised") as exc_info:
            process_video(source_path, target_path, callback=lambda frame, _: frame)

        error = exc_info.value.__cause__
        assert isinstance(error, RuntimeError)
        assert error.__cause__ is decode_error


def test_fallback_frame_generator_stops_at_normal_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return all frames and stop normally when the fallback decoder reaches EOF."""
    source_path = tmp_path / "source.mp4"
    _write_video(source_path, [0, 40, 80])
    monkeypatch.setattr(_cv2, "VideoCapture", _VideoCapture)

    frames = list(get_video_frames_generator(str(source_path)))

    assert len(frames) == 3


#: Skips tests that tag a display rotation, which PyAV offers from 17.1.
_requires_display_rotation = pytest.mark.skipif(
    not hasattr(av.video.stream.VideoStream, "set_display_rotation"),
    reason="Tagging a display rotation needs PyAV 17.1 or newer.",
)


def _write_rotated_video(path: Path, rotation: int) -> np.ndarray:
    """Write a landscape clip tagged with a display rotation and return its frame."""
    frame = np.zeros((16, 32, 3), dtype=np.uint8)
    frame[:8, :16] = 255
    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=5)
    stream.codec_context.width = 32
    stream.codec_context.height = 16
    stream.codec_context.pix_fmt = "yuv420p"
    stream.set_display_rotation(rotation)
    try:
        for _ in range(3):
            video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return frame


def _panning_texture_frames() -> list[np.ndarray]:
    """Return 30 frames of a seeded camera-like texture panning 2 pixels per frame."""
    rng = np.random.default_rng(0)
    texture = ndimage.gaussian_filter(rng.random((64, 96, 3)) * 255, (1.5, 1.5, 0))
    return [np.roll(texture.astype(np.uint8), 2 * i, axis=1) for i in range(30)]


def _mean_psnr(path: Path, frames: list[np.ndarray]) -> float:
    """Decode a video and return its mean PSNR against the frames written to it."""
    capture = _VideoCapture(str(path))
    psnr_values = []
    for expected in frames:
        success, frame = capture.read()
        assert success
        assert frame is not None
        mse = np.mean((frame.astype(np.float64) - expected) ** 2)
        psnr_values.append(10 * np.log10(255**2 / mse))
    capture.release()
    return float(np.mean(psnr_values))


def test_importing_supervision_does_not_eagerly_import_pyav() -> None:
    """A plain `import supervision` must not load PyAV's native libraries.

    Regression test for GH-2505: `_cv2/_video.py` used to `import av` at
    module scope, so `_cv2/__init__.py` loaded PyAV's native `libavdevice`
    on every import, regardless of which backend (`opencv` or the NumPy
    `fallback`) ended up selected. On macOS this triggers a duplicate
    Objective-C class warning (and, per PyAV-Org/PyAV#2215, risks a real
    crash) whenever OpenCV's own bundled `libavdevice` is also present.
    `av` should only load once a PyAV-backed capture/writer is actually used.
    """
    source = (
        "import sys\n"
        "import supervision\n"
        "assert 'av' not in sys.modules, sorted(sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_fallback_capture_reports_metadata_and_supports_exact_seek(
    tmp_path: Path,
) -> None:
    """Fallback capture exposes metadata and starts decoding at requested frames."""
    source_path = tmp_path / "source.mp4"
    _write_video(source_path, [0, 40, 80, 120, 160])

    capture = _VideoCapture(str(source_path))
    assert capture.isOpened()
    assert capture.get(_cv2.CAP_PROP_FRAME_WIDTH) == 16
    assert capture.get(_cv2.CAP_PROP_FRAME_HEIGHT) == 16
    assert capture.get(_cv2.CAP_PROP_FPS) == pytest.approx(5.0)
    assert capture.get(_cv2.CAP_PROP_FRAME_COUNT) == 5

    assert capture.set(_cv2.CAP_PROP_POS_FRAMES, 3)
    success, frame = capture.read()
    capture.release()

    assert success
    assert frame is not None
    assert frame.shape == (16, 16, 3)
    assert float(frame.mean()) == pytest.approx(120.0, abs=20.0)
    assert not capture.isOpened()


@pytest.mark.parametrize(
    "audio_seconds",
    [
        pytest.param(0.0, id="video-only"),
        pytest.param(4.0, id="audio-longer-than-video"),
    ],
)
def test_fallback_capture_reports_browser_webm_rate_from_timestamps(
    tmp_path: Path, audio_seconds: float
) -> None:
    """Fallback capture reports a browser WebM's ~30 fps, whatever its audio length."""
    source_path = str(tmp_path / "browser.webm")
    write_browser_recorded_webm(
        source_path, frame_count=60, audio_seconds=audio_seconds
    )

    capture = _VideoCapture(source_path)
    fps = capture.get(_cv2.CAP_PROP_FPS)
    capture.release()

    assert fps == pytest.approx(30.3, rel=0.03)


@pytest.mark.parametrize(
    ("frame_count", "slow_after", "gap_after"),
    [
        pytest.param(60, None, None, id="steady-cadence"),
        pytest.param(152, 32, None, id="slower-after-start"),
        pytest.param(4, None, 2, id="short-with-gap"),
    ],
)
def test_fallback_capture_browser_webm_rate_matches_decoded_timing(
    tmp_path: Path, frame_count: int, slow_after: int | None, gap_after: int | None
) -> None:
    """Fallback capture reports the rate OpenCV's browser WebM correction decodes."""
    source_path = str(tmp_path / "browser.webm")
    write_browser_recorded_webm(
        source_path, frame_count=frame_count, slow_after=slow_after, gap_after=gap_after
    )
    timing = _video_timing(source_path)

    capture = _VideoCapture(source_path)
    fps = capture.get(_cv2.CAP_PROP_FPS)
    capture.release()

    assert timing is not None
    assert fps == pytest.approx(timing[0])


def test_fallback_capture_reports_position_of_last_read_frame(tmp_path: Path) -> None:
    """Fallback capture reports the last read frame's timestamp in milliseconds."""
    source_path = str(tmp_path / "browser.webm")
    write_browser_recorded_webm(source_path, frame_count=10)
    capture = _VideoCapture(source_path)

    for _ in range(3):
        capture.read()
    position_msec = capture.get(_cv2.CAP_PROP_POS_MSEC)
    capture.release()

    assert position_msec == pytest.approx(66.0)


@pytest.mark.parametrize(
    ("rotation", "quarter_turns"),
    [
        pytest.param(90, 1, id="counterclockwise-quarter-turn"),
        pytest.param(-90, 3, id="clockwise-quarter-turn"),
        pytest.param(180, 2, id="half-turn"),
        pytest.param(0, 0, id="no-rotation"),
        pytest.param(45, 0, id="non-quarter-turn"),
    ],
)
@_requires_display_rotation
def test_fallback_capture_turns_rotated_video_upright(
    tmp_path: Path, rotation: int, quarter_turns: int
) -> None:
    """Fallback capture applies a display rotation to its frames and frame size."""
    source_path = tmp_path / "rotated.mp4"
    stored_frame = _write_rotated_video(source_path, rotation)
    expected = np.rot90(stored_frame, quarter_turns)

    capture = _VideoCapture(str(source_path))
    size = (
        capture.get(_cv2.CAP_PROP_FRAME_WIDTH),
        capture.get(_cv2.CAP_PROP_FRAME_HEIGHT),
    )
    success, frame = capture.read()
    capture.release()

    assert success
    assert frame is not None
    assert size == (expected.shape[1], expected.shape[0])
    assert frame.shape == expected.shape
    np.testing.assert_allclose(frame.astype(np.int16), expected, atol=16)


@pytest.mark.parametrize("rotation", [90, -90, 180])
@_requires_display_rotation
def test_fallback_capture_matches_opencv_display_rotation(
    tmp_path: Path, rotation: int
) -> None:
    """Fallback capture turns rotated videos upright the way OpenCV does."""
    cv2 = pytest.importorskip("cv2")
    source_path = tmp_path / "rotated.mp4"
    _write_rotated_video(source_path, rotation)

    reference = cv2.VideoCapture(str(source_path))
    expected_size = (
        reference.get(cv2.CAP_PROP_FRAME_WIDTH),
        reference.get(cv2.CAP_PROP_FRAME_HEIGHT),
    )
    _, expected_frame = reference.read()
    reference.release()
    capture = _VideoCapture(str(source_path))
    size = (
        capture.get(_cv2.CAP_PROP_FRAME_WIDTH),
        capture.get(_cv2.CAP_PROP_FRAME_HEIGHT),
    )
    _, frame = capture.read()
    capture.release()

    assert size == expected_size
    assert frame is not None
    assert frame.shape == expected_frame.shape
    np.testing.assert_allclose(
        frame.astype(np.int16), expected_frame.astype(np.int16), atol=16
    )


def test_fallback_capture_decodes_frames_in_parallel(tmp_path: Path) -> None:
    """Frame threads return the frames of one thread, in order and after a seek."""
    source_path = tmp_path / "panning.mp4"
    fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
    writer = _VideoWriter(str(source_path), fourcc, 30.0, (96, 64))
    for frame in _panning_texture_frames():
        writer.write(frame)
    writer.release()
    with av.open(str(source_path)) as container:
        container.streams.video[0].codec_context.thread_type = "NONE"
        expected = [
            frame.to_ndarray(format="bgr24") for frame in container.decode(video=0)
        ]

    capture = _VideoCapture(str(source_path))
    assert capture._stream.codec_context.thread_type.name == "AUTO"
    frames = [capture.read()[1] for _ in expected]
    at_end, _ = capture.read()
    assert capture.set(_cv2.CAP_PROP_POS_FRAMES, 7)
    _, after_seek = capture.read()
    capture.release()

    assert len(expected) == 30
    np.testing.assert_array_equal(frames, expected)
    assert not at_end
    np.testing.assert_array_equal(after_seek, expected[7])


def test_fallback_writer_default_codec_round_trips(tmp_path: Path) -> None:
    """The guaranteed mp4v fallback writer creates a readable video."""
    target_path = tmp_path / "target.mp4"
    fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
    writer = _VideoWriter(str(target_path), fourcc, 5.0, (16, 16))

    assert writer.isOpened()
    for value in [0, 40, 80]:
        writer.write(np.full((16, 16, 3), value, dtype=np.uint8))
    writer.release()

    capture = _VideoCapture(str(target_path))
    frames = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        assert frame is not None
        frames.append(frame)
    capture.release()

    assert len(frames) == 3
    assert target_path.stat().st_size > 0


@pytest.mark.parametrize(
    ("codec", "fps", "frame_size", "bit_rate"),
    [
        pytest.param("mpeg4", 30.0, (96, 64), 368_640, id="mpeg4"),
        pytest.param("mjpeg", 30.0, (96, 64), 1_105_920, id="mjpeg-triple-rate"),
        pytest.param("mjpeg", 60.0, (3840, 2160), 2**31 - 1, id="mjpeg-4k-int-max"),
    ],
)
def test_opencv_encoder_options_match_opencv_rate_control(
    codec: str, fps: float, frame_size: tuple[int, int], bit_rate: int
) -> None:
    """Encoders get the bit rate, minimum quantizer and GOP `cv2.VideoWriter` sets."""
    options = _opencv_encoder_options(codec, fps, frame_size)

    assert options == {
        "bit_rate": bit_rate,
        "bit_rate_tolerance": bit_rate,
        "qmin": 3,
        "gop_size": 12,
    }


@pytest.mark.parametrize(
    ("codec", "fps", "frame_size"),
    [
        # H.264 keeps libx264's own CRF 23 rate control, as `cv2.VideoWriter` does.
        pytest.param("libx264", 30.0, (96, 64), id="libx264-crf-default"),
        # A bit rate that truncates to zero must set nothing, as it aborts FFmpeg.
        pytest.param("mpeg4", 0.0, (96, 64), id="zero-fps"),
        pytest.param("mjpeg", 0.0, (96, 64), id="zero-fps-mjpeg"),
        pytest.param("mpeg4", 1e-4, (2, 2), id="rate-rounds-to-zero"),
    ],
)
def test_opencv_encoder_options_set_nothing(
    codec: str, fps: float, frame_size: tuple[int, int]
) -> None:
    """No rate control is set for libx264 or for a bit rate truncating to zero."""
    assert _opencv_encoder_options(codec, fps, frame_size) == {}


def test_fallback_writer_applies_opencv_encoder_options(tmp_path: Path) -> None:
    """The writer copies the OpenCV rate control onto the PyAV codec context."""
    fourcc = _cv2.VideoWriter_fourcc(*"mp4v")
    writer = _VideoWriter(str(tmp_path / "target.mp4"), fourcc, 30.0, (96, 64))

    assert writer.isOpened()
    codec_context = writer._stream.codec_context
    writer.release()

    # PyAV exposes `bit_rate_tolerance` write-only, so it reads back as None.
    assert codec_context.bit_rate == 368_640
    assert codec_context.qmin == 3
    assert codec_context.gop_size == 12


@pytest.mark.parametrize("fps", [0.0, -30.0, float("nan"), float("inf")])
def test_fallback_writer_rejects_frame_rate_is_not_positive(
    tmp_path: Path, fps: float
) -> None:
    """A writer refuses fps <= 0 or non-finite fps and stays closed, as OpenCV does.

    The check runs in a subprocess: a zero bit rate tolerance makes FFmpeg
    SIGABRT the whole interpreter, which would take the test run down with it.
    """
    target_path = tmp_path / "target.mp4"
    source = f"""
import numpy as np
from supervision._cv2 import VideoWriter_fourcc
from supervision._cv2._video import _VideoWriter

fourcc = VideoWriter_fourcc(*"mp4v")
writer = _VideoWriter({str(target_path)!r}, fourcc, float({str(fps)!r}), (96, 64))
assert not writer.isOpened()
try:
    writer.write(np.zeros((64, 96, 3), dtype=np.uint8))
except RuntimeError:
    pass
else:
    raise AssertionError("write() must fail on a closed writer")
writer.release()
"""
    completed = run_python_source(source, timeout=60)

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("codec", "extension"),
    [
        pytest.param("mp4v", ".mp4", id="mp4v"),
        pytest.param("MJPG", ".avi", id="mjpg"),
    ],
)
def test_fallback_writer_matches_opencv_video_quality(
    tmp_path: Path, codec: str, extension: str
) -> None:
    """Fallback writer matches `cv2.VideoWriter` in file size and within 1 dB PSNR."""
    cv2 = pytest.importorskip("cv2")
    frames = _panning_texture_frames()
    fourcc = cv2.VideoWriter_fourcc(*codec)
    reference_path = tmp_path / f"opencv{extension}"
    fallback_path = tmp_path / f"fallback{extension}"
    writers = [
        cv2.VideoWriter(str(reference_path), fourcc, 30, (96, 64)),
        _VideoWriter(str(fallback_path), fourcc, 30, (96, 64)),
    ]

    for writer in writers:
        for frame in frames:
            writer.write(frame)
        writer.release()

    # File size follows the encoder's bit rate, so it checks the rate control
    # without depending on how each build converts BGR to YUV.
    size_ratio = fallback_path.stat().st_size / reference_path.stat().st_size
    assert 0.5 < size_ratio < 2
    reference_psnr = _mean_psnr(reference_path, frames)
    assert _mean_psnr(fallback_path, frames) > reference_psnr - 1


def test_fallback_video_works_when_opencv_is_blocked(tmp_path: Path) -> None:
    """Production video APIs use PyAV when cv2 cannot be imported."""
    source_path = tmp_path / "source.mp4"
    target_path = tmp_path / "target.mp4"
    _write_video(source_path, [0, 40, 80])
    source = f"""
from supervision import _cv2
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo
from supervision.video.sink import VideoSink

assert _cv2._IS_CV2_AVAILABLE is False
info = VideoInfo.from_video_path({str(source_path)!r})
assert (info.width, info.height, info.total_frames) == (16, 16, 3)
frames = list(get_video_frames_generator({str(source_path)!r}, start=1, end=3))
assert len(frames) == 2
with VideoSink({str(target_path)!r}, info) as sink:
    for frame in frames:
        sink.write_frame(frame)
assert _cv2.VideoCapture({str(target_path)!r}).isOpened()
"""
    completed = run_without_opencv(source, timeout=60)

    assert completed.returncode == 0, completed.stderr


def test_mux_audio_remuxes_first_audio_stream_and_truncates_to_video(
    tmp_path: Path,
) -> None:
    """Audio remuxing uses PyAV and keeps the processed video duration."""
    source_path = tmp_path / "source_with_audio.mp4"
    target_path = tmp_path / "target.mp4"
    _write_video_with_audio(source_path, frame_count=5)
    _write_video(target_path, [0, 40, 80], fps=5)

    _mux_audio(str(source_path), str(target_path))

    output = av.open(str(target_path))
    try:
        assert len(output.streams.video) == 1
        assert len(output.streams.audio) == 1
        assert output.streams.video[0].frames == 3
    finally:
        output.close()


def test_mux_audio_leaves_target_unchanged_on_failure(tmp_path: Path) -> None:
    """A failed PyAV remux never replaces the existing target file."""
    target_path = tmp_path / "target.mp4"
    _write_video(target_path, [0, 40, 80])
    original = target_path.read_bytes()

    _mux_audio(str(tmp_path / "missing.mp4"), str(target_path))

    assert target_path.read_bytes() == original


@pytest.mark.parametrize("video_start", [0, 2])
@pytest.mark.parametrize("audio_delay", [0, 1])
def test_mux_audio_preserves_delayed_audio(
    tmp_path: Path, video_start: int, audio_delay: int
) -> None:
    """Preserve audio delay relative to the first source video frame."""
    source_path = tmp_path / "delayed.mp4"
    target_path = tmp_path / "target.mp4"
    _write_video_with_audio(
        source_path, frame_count=10, audio_delay=audio_delay, video_start=video_start
    )
    _write_video(target_path, list(range(10)))
    with av.open(str(source_path)) as source:
        video = source.streams.video[0]
        audio = source.streams.audio[0]
        expected = max(
            0.0,
            float(
                audio.start_time * audio.time_base - video.start_time * video.time_base
            ),
        )

    _mux_audio(str(source_path), str(target_path))

    with av.open(str(target_path)) as output:
        audio = output.streams.audio[0]
        actual = float(audio.start_time * audio.time_base)
        assert actual == pytest.approx(expected, abs=1 / 8_000)


def test_mux_audio_excludes_audio_starting_after_output(tmp_path: Path) -> None:
    """A video ending before delayed audio must not gain early audio packets."""
    source_path = tmp_path / "delayed.mp4"
    target_path = tmp_path / "short.mp4"
    _write_video_with_audio(source_path, frame_count=10, audio_delay=1)
    _write_video(target_path, [0, 40])

    _mux_audio(str(source_path), str(target_path))

    with av.open(str(target_path)) as output:
        assert output.streams.video[0].frames == 2
        assert len(output.streams.audio) == 0


def test_mux_audio_excludes_audio_starting_at_output_end(tmp_path: Path) -> None:
    """Omit audio packets starting exactly when the processed video ends."""
    source_path = tmp_path / "delayed.mkv"
    target_path = tmp_path / "short.mkv"
    _write_video_with_audio(
        source_path, frame_count=10, audio_delay=1, audio_codec="pcm_s16le"
    )
    _write_video(target_path, list(range(5)))
    with av.open(str(source_path)) as source:
        audio = source.streams.audio[0]
        assert float(audio.start_time * audio.time_base) == 1.0
    with av.open(str(target_path)) as target:
        video = target.streams.video[0]
        video_end = max(
            float((packet.pts + packet.duration) * packet.time_base)
            for packet in target.demux(video)
            if packet.pts is not None
        )
        assert video_end == 1.0

    _mux_audio(str(source_path), str(target_path))

    with av.open(str(target_path)) as output:
        assert len(output.streams.audio) == 1
        assert not any(packet.pts is not None for packet in output.demux(audio=0))


def _write_vfr_flash_beep_video(
    path: Path,
    frame_times_ms: list[int],
    flash_times_s: tuple[float, ...],
    *,
    video_codec: str = "mpeg4",
    audio_codec: str = "aac",
    audio_rate: int = 16_000,
    audio_duration_s: float | None = None,
) -> None:
    """Write a variable-rate video with bright flashes and matching audio tones."""
    duration_s = audio_duration_s or ((frame_times_ms[-1] / 1000.0) + 0.5)
    with av.open(str(path), mode="w") as container:
        video_stream = container.add_stream(video_codec, rate=30)
        video_stream.codec_context.width = 32
        video_stream.codec_context.height = 32
        video_stream.codec_context.pix_fmt = "yuv420p"
        video_stream.time_base = Fraction(1, 1000)
        audio_stream = container.add_stream(audio_codec, rate=audio_rate, layout="mono")

        for time_ms in frame_times_ms:
            time_s = time_ms / 1000.0
            active = any(start <= time_s < start + 0.2 for start in flash_times_s)
            image = np.full((32, 32, 3), 255 if active else 0, dtype=np.uint8)
            video_frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            video_frame.pts = time_ms
            video_frame.time_base = Fraction(1, 1000)
            for packet in video_stream.encode(video_frame):
                container.mux(packet)
        for packet in video_stream.encode():
            container.mux(packet)

        total_samples = int(duration_s * audio_rate)
        for start_sample in range(0, total_samples, 1024):
            sample_count = min(1024, total_samples - start_sample)
            times = np.arange(start_sample, start_sample + sample_count) / audio_rate
            active_mask = np.zeros(sample_count, dtype=bool)
            for start in flash_times_s:
                active_mask |= (times >= start) & (times < start + 0.2)
            tone = 0.5 * np.sin(2.0 * np.pi * 880.0 * times) * active_mask
            if audio_codec == "pcm_s16le":
                audio_frame = av.AudioFrame.from_ndarray(
                    (tone * 32767).astype(np.int16)[None],
                    format="s16",
                    layout="mono",
                )
            else:
                audio_frame = av.AudioFrame.from_ndarray(
                    tone.astype(np.float32)[None], format="fltp", layout="mono"
                )
            audio_frame.sample_rate = audio_rate
            audio_frame.pts = start_sample
            audio_frame.time_base = Fraction(1, audio_rate)
            for packet in audio_stream.encode(audio_frame):
                container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)


def _event_onset_times(path: Path, kind: str) -> list[float]:
    """Return onset times in seconds of visual flashes or audio tones."""
    onsets: list[float] = []
    was_active = False
    with av.open(str(path), mode="r") as container:
        for frame in container.decode(**{kind: 0}):
            if kind == "video":
                is_active = float(frame.to_ndarray(format="gray").mean()) > 128.0
            else:
                is_active = float(np.abs(frame.to_ndarray()).max()) > 0.1
            if is_active and not was_active and frame.time is not None:
                onsets.append(float(frame.time))
            was_active = is_active
    return onsets


class TestMuxAudioVariableFrameRate:
    """Verify VFR timestamp preservation and fallbacks during audio remuxing."""

    @pytest.mark.parametrize(
        ("suffix", "video_codec", "audio_codec"),
        [
            pytest.param(".mp4", "mpeg4", "aac", id="mp4"),
            pytest.param(".mkv", "mpeg4", "pcm_s16le", id="mkv"),
        ],
    )
    def test_preserves_flash_and_beep_sync(
        self, tmp_path: Path, suffix: str, video_codec: str, audio_codec: str
    ) -> None:
        """Keep visual flashes and audio beeps aligned after VFR process_video."""
        source_path = tmp_path / f"vfr_source{suffix}"
        target_path = tmp_path / f"vfr_target{suffix}"
        flash_times = (2.0, 9.0)
        # 30 fps outside 3..7 s and 1 fps inside 3..7 s to mimic a paused recording.
        frame_times_ms = [
            round(i * 1000 / 30)
            for i in range(12 * 30)
            if not (3.0 <= i / 30 < 7.0 and i % 30)
        ]
        _write_vfr_flash_beep_video(
            source_path,
            frame_times_ms=frame_times_ms,
            flash_times_s=flash_times,
            video_codec=video_codec,
            audio_codec=audio_codec,
            audio_rate=44_100,
        )

        process_video(
            source_path=str(source_path),
            target_path=str(target_path),
            callback=lambda frame, _: frame,
            preserve_audio=True,
        )

        assert _event_onset_times(target_path, "video") == pytest.approx(
            list(flash_times), abs=0.05
        )
        assert _event_onset_times(target_path, "audio") == pytest.approx(
            list(flash_times), abs=0.05
        )

    @pytest.mark.parametrize(
        ("video_codec", "max_frames", "cutoff_s", "expected_video_times"),
        [
            pytest.param("mpeg4", 4, 2.0, [0.0, 0.5, 1.0, 1.5], id="mpeg4-4-frames"),
            pytest.param(
                "mpeg4",
                7,
                2.1,
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.033, 2.067],
                id="mpeg4-7-frames",
            ),
            pytest.param(
                "libx264", 4, 2.0, [0.0, 0.5, 1.0, 1.5], id="libx264-4-frames"
            ),
            pytest.param(
                "libx264",
                7,
                2.1,
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.033, 2.067],
                id="libx264-7-frames",
            ),
        ],
    )
    def test_truncates_audio_at_variable_rate_max_frames_cutoff(
        self,
        tmp_path: Path,
        video_codec: str,
        max_frames: int,
        cutoff_s: float,
        expected_video_times: list[float],
    ) -> None:
        """Cut trailing audio at the next display timestamp even with B-frames."""
        source_path = tmp_path / "slow_then_fast.mp4"
        target_path = tmp_path / "trimmed.mp4"
        # First 4 frames span 0..2 s (0.5 s each), followed by 60 fast 30 fps frames.
        frame_times_ms = [0, 500, 1000, 1500] + [
            2000 + round(i * 1000 / 30) for i in range(60)
        ]
        _write_vfr_flash_beep_video(
            source_path,
            frame_times_ms=frame_times_ms,
            flash_times_s=(1.2, 1.75, 2.3),
            video_codec=video_codec,
            audio_rate=44_100,
            audio_duration_s=3.5,
        )

        process_video(
            source_path=str(source_path),
            target_path=str(target_path),
            callback=lambda frame, _: frame,
            max_frames=max_frames,
            preserve_audio=True,
        )

        with av.open(str(target_path), mode="r") as output:
            video_times = [
                float(frame.time)
                for frame in output.decode(video=0)
                if frame.time is not None
            ]
        with av.open(str(target_path), mode="r") as output:
            audio_stream = output.streams.audio[0]
            audio_starts = [
                float(packet.pts * audio_stream.time_base)
                for packet in output.demux(audio_stream)
                if packet.pts is not None
            ]
        assert video_times == pytest.approx(expected_video_times, abs=0.01)
        assert audio_starts
        assert max(audio_starts) < cutoff_s
        assert _event_onset_times(target_path, "audio") == pytest.approx(
            [1.2, 1.75], abs=0.05
        )

    def test_falls_back_to_constant_rate_on_fixed_rate_avi_container(
        self, tmp_path: Path
    ) -> None:
        """Keep constant-rate video packets when the container disallows VFR."""
        source_path = tmp_path / "vfr_source.mkv"
        target_path = tmp_path / "fixed_rate.avi"
        _write_vfr_flash_beep_video(
            source_path,
            frame_times_ms=[0, 100, 1500, 1600],
            flash_times_s=(0.1,),
            audio_codec="pcm_s16le",
            audio_rate=8_000,
            audio_duration_s=1.0,
        )
        writer = _VideoWriter(
            str(target_path), _cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (32, 32)
        )
        for index in range(4):
            writer.write(np.full((32, 32, 3), index * 50, dtype=np.uint8))
        writer.release()

        _mux_audio(str(source_path), str(target_path))

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 4
            assert len(output.streams.audio) == 1
            video_times = [
                float(frame.time)
                for frame in output.decode(video=0)
                if frame.time is not None
            ]
        assert video_times == pytest.approx([0.0, 0.5, 1.0, 1.5], abs=0.01)

    def test_leaves_video_unchanged_when_source_lacks_audio(
        self, tmp_path: Path
    ) -> None:
        """Leave target video untouched when the source carries no audio stream."""
        source_path = tmp_path / "silent_source.mp4"
        target_path = tmp_path / "target.mp4"
        _write_video(source_path, [10, 20, 30], fps=5)
        _write_video(target_path, [40, 50, 60], fps=5)

        _mux_audio(str(source_path), str(target_path))

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 3
            assert len(output.streams.audio) == 0

    def test_remuxes_constant_rate_when_source_handle_is_unseekable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fall back to path remuxing when the source handle cannot seek."""
        source_path = tmp_path / "vfr_source.mp4"
        target_path = tmp_path / "target.mp4"
        _write_vfr_flash_beep_video(
            source_path,
            frame_times_ms=[0, 100, 1500, 1600],
            flash_times_s=(0.1,),
            audio_rate=44_100,
            audio_duration_s=1.0,
        )
        _write_video(target_path, [0, 50, 100, 150], fps=2)
        real_open = open

        class _UnseekableReader:
            """File proxy reporting a non-seekable binary stream."""

            def __init__(self, inner: Any) -> None:
                """Wrap the opened binary file handle."""
                self._inner = inner

            def seekable(self) -> bool:
                """Report the handle as unseekable."""
                return False

            def __getattr__(self, name: str) -> Any:
                """Delegate remaining attributes to the wrapped file."""
                return getattr(self._inner, name)

        def fake_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            handle = real_open(file, mode, *args, **kwargs)
            if (
                isinstance(file, (str, Path))
                and Path(file) == source_path
                and mode == "rb"
            ):
                return _UnseekableReader(handle)
            return handle

        monkeypatch.setattr("builtins.open", fake_open)

        _mux_audio(str(source_path), str(target_path))

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 4
            assert len(output.streams.audio) == 1

    def test_remuxes_constant_rate_when_source_open_raises_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fall back to path remuxing when Python open raises OSError on source."""
        source_path = tmp_path / "vfr_source.mp4"
        target_path = tmp_path / "target.mp4"
        _write_vfr_flash_beep_video(
            source_path,
            frame_times_ms=[0, 100, 1500, 1600],
            flash_times_s=(0.1,),
            audio_rate=44_100,
            audio_duration_s=1.0,
        )
        _write_video(target_path, [0, 50, 100, 150], fps=2)
        real_open = open

        def fake_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if (
                isinstance(file, (str, Path))
                and Path(file) == source_path
                and mode == "rb"
            ):
                raise OSError("not a seekable local path")
            return real_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", fake_open)

        _mux_audio(str(source_path), str(target_path))

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 4
            assert len(output.streams.audio) == 1

    def test_remuxes_audio_only_source_without_source_video_stream(
        self, tmp_path: Path
    ) -> None:
        """Derive audio offset from audio PTS when source carries no video stream."""
        source_path = tmp_path / "audio_only.mp4"
        target_path = tmp_path / "target.mp4"
        _write_video(target_path, [0, 50, 100, 150], fps=2)
        sample_rate = 44_100
        with av.open(str(source_path), mode="w") as container:
            audio = container.add_stream("aac", rate=sample_rate)
            total_samples = sample_rate
            pcm = np.zeros(total_samples, dtype=np.float32)
            for offset in range(0, total_samples, 1024):
                chunk = pcm[offset : offset + 1024]
                frame = av.AudioFrame.from_ndarray(
                    chunk[np.newaxis, :], format="fltp", layout="mono"
                )
                frame.sample_rate = sample_rate
                frame.pts = offset
                for packet in audio.encode(frame):
                    container.mux(packet)
            for packet in audio.encode():
                container.mux(packet)

        _mux_audio(str(source_path), str(target_path))

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 4
            assert len(output.streams.audio) == 1


class _FakePacket(bytes):
    """Minimal demuxed packet stub carrying PyAV metadata and byte payload."""

    size: int
    is_discard: bool
    dts: int | None
    pts: int | None
    is_keyframe: bool
    duration: int | None

    def __new__(
        cls,
        pts: int | None,
        dts: int | None = None,
        duration: int | None = 500,
        *,
        is_keyframe: bool = False,
        is_discard: bool = False,
        payload: bytes = b"\x10",
    ) -> _FakePacket:
        """Allocate a bytes-backed packet stub with timing attributes."""
        packet = super().__new__(cls, payload)
        packet.size = len(payload)
        packet.is_discard = is_discard
        packet.dts = pts if dts is None else dts
        packet.pts = pts
        packet.is_keyframe = is_keyframe
        packet.duration = duration
        return packet


class _FakeTimingContainer:
    """Lightweight context manager mimicking PyAV container streams and demux."""

    def __init__(
        self,
        codec_name: str,
        packets: list[_FakePacket],
        *,
        has_video: bool = True,
        time_base: Fraction | None = Fraction(1, 1000),
    ) -> None:
        """Store fake stream metadata and packets for `_frame_timings` tests."""
        stream = SimpleNamespace(
            time_base=time_base,
            codec_context=SimpleNamespace(name=codec_name),
        )
        self.streams = SimpleNamespace(video=[stream] if has_video else [])
        self._packets = packets

    def demux(self, _stream: object) -> Iterator[_FakePacket]:
        """Yield synthetic video packets."""
        return iter(self._packets)

    def __enter__(self) -> _FakeTimingContainer:
        """Return self for context management."""
        return self

    def __exit__(self, *_: object) -> None:
        """Leave any exception un-suppressed."""


class TestVideoTimingHelpers:
    """Unit tests covering low-level VFR packet ranking and remux helpers."""

    def test_copy_video_packets_reads_via_open_read_container(
        self, tmp_path: Path
    ) -> None:
        """Copy video packets with `_open_read_container` and return duration."""
        source_path = tmp_path / "source.mp4"
        target_path = tmp_path / "copied.mp4"
        _write_video(source_path, [0, 40, 80], fps=5)

        with (
            _open_read_container(str(source_path)) as vc,
            av.open(str(target_path), mode="w") as oc,
        ):
            target_video = vc.streams.video[0]
            output_video = oc.add_stream_from_template(target_video)
            duration = _copy_video_packets(vc, target_video, output_video, oc)

        assert duration == pytest.approx(0.6)
        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 3

    def test_copy_video_packets_restores_template_time_base_on_avi(
        self, tmp_path: Path
    ) -> None:
        """Keep `target_video.time_base` on AVI even if template defaults to 1/600."""
        source_path = tmp_path / "in.avi"
        target_path = tmp_path / "out.avi"
        writer = _VideoWriter(
            str(source_path), _cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (32, 32)
        )
        for index in range(4):
            writer.write(np.full((32, 32, 3), index * 50, dtype=np.uint8))
        writer.release()

        with (
            av.open(str(source_path), mode="r") as vc,
            av.open(str(target_path), mode="w") as oc,
        ):
            target_video = vc.streams.video[0]
            output_video = oc.add_stream_from_template(target_video)
            # Simulate PyAV 15.1 leaving AVI stream time_base at 1/600 before copy.
            output_video.time_base = Fraction(1, 600)
            _copy_video_packets(vc, target_video, output_video, oc)

        with av.open(str(target_path), mode="r") as output:
            assert output.streams.video[0].frames == 4
            assert output.streams.video[0].time_base == Fraction(1, 2)

    def test_open_read_container_falls_back_without_metadata_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retry `av.open` without `metadata_errors` if PyAV raises TypeError."""
        calls: list[dict[str, Any]] = []
        sentinel = object()

        def fake_open(source: Any, **kwargs: Any) -> Any:
            calls.append({"source": source, **kwargs})
            if "metadata_errors" in kwargs:
                raise TypeError("unexpected keyword argument 'metadata_errors'")
            return sentinel

        monkeypatch.setattr("av.open", fake_open)

        result = _open_read_container("clip.mp4")

        assert result is sentinel
        assert calls == [
            {"source": "clip.mp4", "mode": "r", "metadata_errors": "replace"},
            {"source": "clip.mp4", "mode": "r"},
        ]

    @pytest.mark.parametrize(
        ("has_video", "packets", "open_error"),
        [
            pytest.param(False, [], None, id="missing-video"),
            pytest.param(True, [_FakePacket(None, dts=0)], None, id="missing-pts"),
            pytest.param(
                True,
                [_FakePacket(None, dts=None)],
                None,
                id="flush-only-packets",
            ),
            pytest.param(True, [], OSError("unreadable"), id="open-error"),
        ],
    )
    def test_packet_ranks_returns_none_for_unusable_streams(
        self,
        monkeypatch: pytest.MonkeyPatch,
        has_video: bool,
        packets: list[_FakePacket],
        open_error: OSError | None,
    ) -> None:
        """Return `None` when video stream cannot yield packet display ranks."""

        def fake_open(_source: object) -> _FakeTimingContainer:
            if open_error is not None:
                raise open_error
            return _FakeTimingContainer("mpeg4", packets, has_video=has_video)

        monkeypatch.setattr("supervision._cv2._video._open_read_container", fake_open)

        assert _packet_ranks("ignored.mp4") is None

    def test_frame_timings_derives_trailing_zero_duration_from_previous_pts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Derive trailing frame duration from the previous PTS when duration is 0."""
        packets = [_FakePacket(0, duration=0), _FakePacket(500, duration=0)]
        monkeypatch.setattr(
            "supervision._cv2._video._open_read_container",
            lambda _source: _FakeTimingContainer("mpeg4", packets),
        )

        assert _frame_timings("ignored.mp4", count=2) == (
            [(0, 500), (500, 500)],
            Fraction(1, 1000),
            0,
        )

    def test_frame_timings_prefers_next_display_pts_over_bframe_packet_duration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prefer strictly later display PTS span over B-frame decode durations."""
        packets = [
            _FakePacket(0, dts=-1000, duration=500),
            _FakePacket(2000, dts=-500, duration=500),
            _FakePacket(1000, dts=0, duration=500),
            _FakePacket(500, dts=500, duration=500),
            _FakePacket(1500, dts=1000, duration=33),
            _FakePacket(2033, dts=1500, duration=33),
        ]
        monkeypatch.setattr(
            "supervision._cv2._video._open_read_container",
            lambda _source: _FakeTimingContainer("libx264", packets),
        )

        assert _frame_timings("ignored.mp4", count=5) == (
            [(0, 500), (500, 500), (1000, 500), (1500, 500), (2000, 33)],
            Fraction(1, 1000),
            0,
        )

    def test_mux_retimed_video_packets_preserves_vfr_with_b_frames(
        self, tmp_path: Path
    ) -> None:
        """Preserve VFR timestamps while keeping B-frame decode order valid."""
        source_path = tmp_path / "bframe_cfr.mp4"
        target_path = tmp_path / "bframe_vfr.mp4"
        with av.open(str(source_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=10)
            stream.codec_context.width = 64
            stream.codec_context.height = 64
            stream.codec_context.pix_fmt = "yuv420p"
            stream.codec_context.max_b_frames = 2
            stream.codec_context.gop_size = 12
            for index in range(5):
                frame = av.VideoFrame.from_ndarray(
                    np.full((64, 64, 3), index * 50, dtype=np.uint8), format="bgr24"
                )
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

        ranks = _packet_ranks(str(source_path))
        assert ranks is not None
        assert ranks != list(range(len(ranks)))
        timings = [(0, 100), (100, 1400), (1500, 100), (1600, 1400), (3000, 100)]
        time_base = Fraction(1, 1000)

        with (
            av.open(str(source_path), mode="r") as vc,
            av.open(str(target_path), mode="w") as oc,
        ):
            target_video = vc.streams.video[0]
            output_video = oc.add_stream_from_template(target_video)
            output_video.time_base = time_base
            duration = _mux_retimed_video_packets(
                vc, target_video, output_video, oc, timings, ranks, time_base
            )

        assert duration == pytest.approx(3.1)
        with av.open(str(target_path), mode="r") as output:
            decoded_times = [
                float(frame.time)
                for frame in output.decode(video=0)
                if frame.time is not None
            ]
        assert decoded_times == pytest.approx([0.0, 0.1, 1.5, 1.6, 3.0], abs=0.01)

    @pytest.mark.parametrize(
        "ranks",
        [
            pytest.param([0], id="too-few"),
            pytest.param([0, 1, 2], id="too-many"),
        ],
    )
    def test_mux_retimed_video_packets_raises_on_count_mismatch(
        self, tmp_path: Path, ranks: list[int]
    ) -> None:
        """Raise RuntimeError if demuxed video packet count mismatches `ranks`."""
        source_path = tmp_path / "two_frames.mp4"
        target_path = tmp_path / "unused.mp4"
        _write_video(source_path, [0, 40], fps=5)
        timings = [(0, 200), (200, 200), (400, 200)]

        with (
            av.open(str(source_path), mode="r") as vc,
            av.open(str(target_path), mode="w") as oc,
        ):
            target_video = vc.streams.video[0]
            output_video = oc.add_stream_from_template(target_video)
            output_video.time_base = Fraction(1, 1000)
            with pytest.raises(RuntimeError, match="packet count changed"):
                _mux_retimed_video_packets(
                    vc,
                    target_video,
                    output_video,
                    oc,
                    timings,
                    ranks,
                    Fraction(1, 1000),
                )

    @pytest.mark.parametrize(
        "packets",
        [
            pytest.param(
                [_FakePacket(0), _FakePacket(500), _FakePacket(500)],
                id="repeated-tail-pts",
            ),
            pytest.param(
                [
                    _FakePacket(0, duration=0),
                    _FakePacket(500, duration=0),
                    _FakePacket(500, duration=0),
                ],
                id="repeated-tail-pts-zero-duration",
            ),
            pytest.param(
                [_FakePacket(0), _FakePacket(500), _FakePacket(1000, dts=100)],
                id="tail-dts-reset",
            ),
            pytest.param(
                [
                    _FakePacket(0),
                    _FakePacket(500),
                    _FakePacket(0, dts=1000, is_keyframe=True),
                ],
                id="tail-keyframe-reset",
            ),
            pytest.param(
                [_FakePacket(0), _FakePacket(500), _FakePacket(None, dts=1000)],
                id="tail-missing-pts",
            ),
        ],
    )
    def test_frame_timings_ignores_anomalies_past_processed_prefix(
        self, monkeypatch: pytest.MonkeyPatch, packets: list[_FakePacket]
    ) -> None:
        """Accept a valid `count` prefix even when trailing packets have anomalies."""
        monkeypatch.setattr(
            "supervision._cv2._video._open_read_container",
            lambda _source: _FakeTimingContainer("mpeg4", packets),
        )

        result = _frame_timings("ignored.mp4", count=2)

        assert result == ([(0, 500), (500, 500)], Fraction(1, 1000), 0)

    @pytest.mark.parametrize(
        ("count", "codec_name", "has_video", "time_base", "packets", "open_error"),
        [
            pytest.param(
                0,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0)],
                None,
                id="non-positive-count",
            ),
            pytest.param(
                1,
                "mpeg4",
                False,
                Fraction(1, 1000),
                [],
                None,
                id="missing-video-stream",
            ),
            pytest.param(
                1,
                "mpeg4",
                True,
                None,
                [_FakePacket(0)],
                None,
                id="missing-time-base",
            ),
            pytest.param(
                1,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0, duration=0)],
                None,
                id="unresolvable-zero-duration",
            ),
            pytest.param(
                1,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [],
                OSError("unreadable"),
                id="open-error",
            ),
            pytest.param(
                2,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0), _FakePacket(0)],
                None,
                id="duplicate-pts",
            ),
            pytest.param(
                2,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0, dts=100), _FakePacket(500, dts=50)],
                None,
                id="backwards-dts",
            ),
            pytest.param(
                2,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0), _FakePacket(None, dts=500)],
                None,
                id="missing-pts",
            ),
            pytest.param(
                2,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(500), _FakePacket(0, dts=600, is_keyframe=True)],
                None,
                id="keyframe-pts-regression",
            ),
            pytest.param(
                2,
                "vp8",
                True,
                Fraction(1, 1000),
                [_FakePacket(0), _FakePacket(500, payload=b"\x00")],
                None,
                id="hidden-vp8-frame",
            ),
            pytest.param(
                2,
                "mpeg4",
                True,
                Fraction(1, 1000),
                [_FakePacket(0, is_discard=True), _FakePacket(500)],
                None,
                id="discarded-frame",
            ),
        ],
    )
    def test_frame_timings_returns_none_for_invalid_prefix(
        self,
        monkeypatch: pytest.MonkeyPatch,
        count: int,
        codec_name: str,
        has_video: bool,
        time_base: Fraction | None,
        packets: list[_FakePacket],
        open_error: OSError | None,
    ) -> None:
        """Return `None` when the leading `count` frames violate timing invariants."""

        def fake_open(_source: object) -> _FakeTimingContainer:
            if open_error is not None:
                raise open_error
            return _FakeTimingContainer(
                codec_name, packets, has_video=has_video, time_base=time_base
            )

        monkeypatch.setattr("supervision._cv2._video._open_read_container", fake_open)

        assert _frame_timings("ignored.mp4", count=count) is None
