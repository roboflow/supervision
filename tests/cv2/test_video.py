"""Tests for the PyAV-backed video compatibility surface."""

from __future__ import annotations

import errno
import subprocess
import sys
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest
from scipy import ndimage

from supervision import _cv2, get_video_frames_generator, process_video
from supervision._cv2._video import (
    _mux_audio,
    _opencv_encoder_options,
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
    "frame_size",
    [
        pytest.param((65, 48), id="odd-width"),
        pytest.param((64, 49), id="odd-height"),
        pytest.param((65, 49), id="odd-width-and-height"),
    ],
)
def test_fallback_writer_crops_odd_h264_frames(
    tmp_path: Path, frame_size: tuple[int, int]
) -> None:
    """H.264 drops the last odd column and row, as `cv2.VideoWriter` does."""
    target_path = tmp_path / "target.mp4"
    width, height = frame_size
    frame = np.full((height, width, 3), 255, dtype=np.uint8)
    frame[:48, :64] = 60
    writer = _VideoWriter(
        str(target_path), _cv2.VideoWriter_fourcc(*"avc1"), 5.0, frame_size
    )

    writer.write(frame)
    writer.release()

    capture = _VideoCapture(str(target_path))
    _, decoded = capture.read()
    capture.release()
    assert decoded is not None
    assert decoded.shape == (48, 64, 3)
    # A rescaled frame would keep some of the white border. The tolerance covers the
    # color conversion, which rounds differently between PyAV versions.
    np.testing.assert_allclose(decoded, 60, rtol=0, atol=8)


@pytest.mark.parametrize(
    "frame_size",
    [
        pytest.param((1, 48), id="one-pixel-wide"),
        pytest.param((64, 1), id="one-pixel-high"),
    ],
)
def test_fallback_writer_stays_closed_for_one_pixel_h264_side(
    tmp_path: Path, frame_size: tuple[int, int]
) -> None:
    """H.264 has no even size to fall back to, so the writer does not open."""
    target_path = tmp_path / "target.mp4"

    writer = _VideoWriter(
        str(target_path), _cv2.VideoWriter_fourcc(*"avc1"), 5.0, frame_size
    )

    assert not writer.isOpened()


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
