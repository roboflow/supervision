"""Round-trip tests for VideoSink."""

from __future__ import annotations

import os
import stat
import sys
from collections.abc import Callable
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.video.info import VideoInfo


def _make_sink(
    target: Path | str, height: int = 64, fps: int = 1, atomic: bool = False
) -> sv.VideoSink:
    """Build an unopened MJPG sink for a 64 pixel wide video."""
    info = VideoInfo(width=64, height=height, fps=fps, total_frames=None)
    return sv.VideoSink(
        target_path=str(target), video_info=info, codec="MJPG", atomic=atomic
    )


def _write_video(
    sink: sv.VideoSink, frame_count: int, error: BaseException | None = None
) -> None:
    """Open the sink, write black frames, raise the error if given, and close it."""
    with sink:
        for _ in range(frame_count):
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))
        if error is not None:
            raise error


def _count_frames(path: Path) -> int:
    """Return how many frames of the video decode."""
    return sum(1 for _ in sv.get_video_frames_generator(str(path)))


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


class TestVideoSinkAtomic:
    """An atomic VideoSink replaces its target only with a finished video."""

    @pytest.fixture
    def target(self, tmp_path: Path) -> Path:
        """Provide a two-frame video, alone in its folder."""
        path = tmp_path / "out.avi"
        _write_video(_make_sink(path), frame_count=2)
        return path

    def test_replaces_target_after_success(self, target: Path) -> None:
        """The old video stays readable until the new one is complete."""
        with _make_sink(target, atomic=True) as sink:
            for _ in range(5):
                sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))
            frames_while_writing = _count_frames(target)

        assert frames_while_writing == 2
        assert _count_frames(target) == 5
        assert os.listdir(target.parent) == ["out.avi"]

    def test_creates_missing_target(self, tmp_path: Path) -> None:
        """A target that does not exist yet is created, with nothing beside it."""
        _write_video(_make_sink(tmp_path / "new.avi", atomic=True), frame_count=3)

        assert _count_frames(tmp_path / "new.avi") == 3
        assert os.listdir(tmp_path) == ["new.avi"]

    @pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
    def test_error_keeps_target(self, target: Path, error: type[BaseException]) -> None:
        """A failed or interrupted run leaves the old video and no partial file."""
        before = target.read_bytes()

        with pytest.raises(error):
            _write_video(_make_sink(target, atomic=True), frame_count=1, error=error())

        assert target.read_bytes() == before
        assert os.listdir(target.parent) == ["out.avi"]

    @pytest.mark.parametrize(
        ("opens", "error"),
        [
            pytest.param(True, "writer release failed", id="release-fails"),
            pytest.param(False, "Could not open video writer", id="never-opens"),
        ],
    )
    def test_writer_failure_keeps_target(
        self, monkeypatch: pytest.MonkeyPatch, target: Path, opens: bool, error: str
    ) -> None:
        """A writer that cannot open or close never replaces the old video."""
        before = target.read_bytes()
        writer = Mock()
        writer.isOpened.return_value = opens
        writer.release.side_effect = OSError("writer release failed") if opens else None

        def open_writer(path: str, *_: object) -> Mock:
            """Leave the partial file a real writer creates on opening."""
            Path(path).write_bytes(b"partial")
            return writer

        monkeypatch.setattr(cv2, "VideoWriter", open_writer)

        with pytest.raises((OSError, RuntimeError), match=error):
            _write_video(_make_sink(target, atomic=True), frame_count=1)

        assert target.read_bytes() == before
        assert os.listdir(target.parent) == ["out.avi"]

    def test_failed_replace_keeps_finished_video(
        self, monkeypatch: pytest.MonkeyPatch, target: Path
    ) -> None:
        """A finished video that cannot be moved is kept, and the error names it."""
        before = target.read_bytes()
        monkeypatch.setattr(os, "replace", Mock(side_effect=PermissionError("in use")))

        with pytest.raises(OSError, match="finished video is kept at") as raised:
            _write_video(_make_sink(target, atomic=True), frame_count=5)

        (kept,) = set(target.parent.iterdir()) - {target}
        assert target.read_bytes() == before
        assert str(kept) in str(raised.value)
        assert _count_frames(kept) == 5

    @pytest.mark.parametrize("creates_file", [True, False])
    def test_no_frames_keeps_target(
        self, monkeypatch: pytest.MonkeyPatch, target: Path, creates_file: bool
    ) -> None:
        """Without frames, OpenCV writes an empty video and PyAV none; both are moot."""
        before = target.read_bytes()

        def open_writer(path: str, *_: object) -> Mock:
            """Create the file on opening only if the backend does."""
            if creates_file:
                Path(path).write_bytes(b"empty")
            return Mock()

        monkeypatch.setattr(cv2, "VideoWriter", open_writer)

        _write_video(_make_sink(target, atomic=True), frame_count=0)

        assert target.read_bytes() == before
        assert os.listdir(target.parent) == ["out.avi"]

    @pytest.mark.parametrize("stored", [0, 2])
    def test_silently_lost_frames_keep_target(
        self, monkeypatch: pytest.MonkeyPatch, target: Path, stored: int
    ) -> None:
        """OpenCV reports no error on a full disk, so missing frames must be noticed."""
        before = target.read_bytes()
        shortened = target.read_bytes() if stored else b"no readable video"

        def open_writer(path: str, *_: object) -> Mock:
            """Accept every frame, but leave a file that holds fewer."""
            Path(path).write_bytes(shortened)
            return Mock()

        monkeypatch.setattr(cv2, "VideoWriter", open_writer)

        with pytest.raises(OSError, match=f"Only {stored} of 5 frames"):
            _write_video(_make_sink(target, atomic=True), frame_count=5)

        assert target.read_bytes() == before
        assert os.listdir(target.parent) == ["out.avi"]

    @pytest.mark.parametrize(
        "protect",
        [
            pytest.param(lambda path: path.chmod(stat.S_IREAD), id="read-only-file"),
            pytest.param(lambda path: (path.unlink(), path.mkdir()), id="folder"),
        ],
    )
    def test_rejects_unreplaceable_target_on_entry(
        self, target: Path, protect: Callable[[Path], object]
    ) -> None:
        """A target that cannot be replaced fails before any frame is written."""
        protect(target)

        with pytest.raises(PermissionError, match="cannot be replaced"):
            _make_sink(target, atomic=True).__enter__()

        assert os.listdir(target.parent) == ["out.avi"]

    def test_rejects_image_sequence(self, tmp_path: Path) -> None:
        """A numbered image pattern names many files, which cannot be swapped in."""
        sink = _make_sink(tmp_path / "frame_%03d.png", atomic=True)

        with pytest.raises(ValueError, match="image sequence"):
            sink.__enter__()

    def test_relative_target_survives_directory_change(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A relative path is resolved on entry, not when the video is moved."""
        (tmp_path / "elsewhere").mkdir()
        monkeypatch.chdir(tmp_path)

        with _make_sink("out.avi", atomic=True) as sink:
            sink.write_frame(frame=np.zeros((64, 64, 3), dtype=np.uint8))
            monkeypatch.chdir(tmp_path / "elsewhere")

        assert _count_frames(tmp_path / "out.avi") == 1

    def test_writes_through_symlink(self, tmp_path: Path, target: Path) -> None:
        """A link keeps pointing at the video, which gets the new content."""
        link = tmp_path / "link.avi"
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("Creating symbolic links is not permitted here")

        _write_video(_make_sink(link, atomic=True), frame_count=5)

        assert link.is_symlink()
        assert _count_frames(target) == 5

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
    def test_keeps_target_permissions(self, target: Path) -> None:
        """Replacing a video keeps who may read and write it."""
        target.chmod(0o664)

        _write_video(_make_sink(target, atomic=True), frame_count=1)

        assert stat.S_IMODE(target.stat().st_mode) == 0o664
