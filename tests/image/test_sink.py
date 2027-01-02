from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision as sv
from supervision import _cv2 as cv2
from supervision.image.sink import ImageSink


def _can_create_symlink() -> bool:
    """Probe whether the current process can create filesystem symlinks."""
    with TemporaryDirectory() as directory:
        link = Path(directory) / "link"
        try:
            link.symlink_to(Path(directory) / "missing")
        except OSError:
            return False
        return link.is_symlink()


class TestImageSink:
    """ImageSink saves images to disk using the configured name pattern."""

    def test_saves_single_image(self, tmp_path: Path) -> None:
        """A single saved frame produces exactly one file."""
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=True) as sink:
            sink.save_image(image=image)

        files = list(tmp_path.iterdir())
        assert len(files) == 1

    def test_saves_multiple_images(self, tmp_path: Path) -> None:
        """N consecutive save_image calls create N distinct files."""
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        n = 5
        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=True) as sink:
            for _ in range(n):
                sink.save_image(image=image)

        files = sorted(tmp_path.iterdir())
        assert len(files) == n

    def test_custom_name_pattern(self, tmp_path: Path) -> None:
        """Custom image_name_pattern is applied to each saved file."""
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with sv.ImageSink(
            target_dir_path=str(tmp_path),
            overwrite=True,
            image_name_pattern="frame_{:03d}.jpg",
        ) as sink:
            sink.save_image(image=image)

        names = [f.name for f in tmp_path.iterdir()]
        assert names == ["frame_000.jpg"]

    def test_saves_webp_images_losslessly(self, tmp_path: Path) -> None:
        """A WebP name pattern stores the frame's exact pixels, as OpenCV does."""
        rows, columns = np.mgrid[0:48, 0:64]
        channels = (columns * 4 % 256, rows * 5 % 256, (rows + columns) * 3 % 256)
        image = np.dstack(channels).astype(np.uint8)
        with sv.ImageSink(
            target_dir_path=str(tmp_path),
            overwrite=True,
            image_name_pattern="frame_{:03d}.webp",
        ) as sink:
            sink.save_image(image=image)

        with Image.open(tmp_path / "frame_000.webp") as saved:
            saved_bgr = np.asarray(saved.convert("RGB"))[..., ::-1]
        np.testing.assert_array_equal(saved_bgr, image)

    def test_overwrite_false_reuses_existing_dir(self, tmp_path: Path) -> None:
        """Overwrite=False keeps existing directory contents intact."""
        existing = tmp_path / "existing"
        existing.mkdir()
        sentinel = existing / "keep.txt"
        sentinel.write_text("keep")

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with sv.ImageSink(target_dir_path=str(existing), overwrite=False) as sink:
            sink.save_image(image=image)

        assert sentinel.exists(), "pre-existing file should not be deleted"
        assert len(list(existing.iterdir())) == 2

    @pytest.mark.parametrize("image_name", [None, "image_00000.png"])
    def test_overwrite_false_preserves_existing_image(
        self, tmp_path: Path, image_name: str | None
    ) -> None:
        """A numbered image already on disk cannot be silently replaced."""
        existing = tmp_path / "image_00000.png"
        Image.new("RGB", (8, 8), color="black").save(existing)
        original = existing.read_bytes()
        image = np.full((8, 8, 3), 255, dtype=np.uint8)

        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=False) as sink:
            with pytest.raises(FileExistsError, match=r"image_00000\.png"):
                sink.save_image(image=image, image_name=image_name)

        assert existing.read_bytes() == original
        assert sink.image_count == 0

    def test_overwrite_true_replaces_same_named_image(self, tmp_path: Path) -> None:
        """Overwrite=True still permits replacing a named image in one session."""
        image_name = "same.png"
        black = np.zeros((8, 8, 3), dtype=np.uint8)
        white = np.full((8, 8, 3), 255, dtype=np.uint8)

        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=True) as sink:
            sink.save_image(image=black, image_name=image_name)
            sink.save_image(image=white, image_name=image_name)

        with Image.open(tmp_path / image_name) as saved:
            assert saved.getpixel((0, 0)) == (255, 255, 255)
        assert sink.image_count == 2

    @pytest.mark.parametrize("overwrite", [False, True])
    @pytest.mark.parametrize("image_name", [None, "existing.png\0suffix"])
    def test_rejects_embedded_nul_without_replacing_image(
        self, tmp_path: Path, overwrite: bool, image_name: str | None
    ) -> None:
        """Invalid generated and explicit names cannot reach native path truncation."""
        image = np.full((8, 8, 3), 255, dtype=np.uint8)
        with sv.ImageSink(
            target_dir_path=str(tmp_path),
            overwrite=overwrite,
            image_name_pattern="existing.png\0{:d}",
        ) as sink:
            existing = tmp_path / "existing.png"
            Image.new("RGB", (8, 8), color="black").save(existing)
            original = existing.read_bytes()

            with pytest.raises(ValueError, match="embedded null"):
                sink.save_image(image=image, image_name=image_name)

            assert existing.read_bytes() == original
            assert sink.image_count == 0

    @pytest.mark.skipif(
        not _can_create_symlink(), reason="Symlink creation unavailable"
    )
    def test_overwrite_false_preserves_dangling_symlink(self, tmp_path: Path) -> None:
        """A dangling link cannot create its missing target through a write."""
        target = tmp_path / "missing.png"
        link = tmp_path / "link.png"
        link.symlink_to(target.name)
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=False) as sink:
            with pytest.raises(FileExistsError, match=r"link\.png"):
                sink.save_image(image=image, image_name=link.name)

        assert link.is_symlink()
        assert link.readlink().name == target.name
        assert not target.exists()
        assert sink.image_count == 0

    def test_overwrite_true_preserves_unrelated_files(self, tmp_path: Path) -> None:
        """Overwrite=True replaces matching images without clearing the directory."""
        target = tmp_path / "target"
        target.mkdir()
        sentinel = target / "old.txt"
        sentinel.write_text("old")
        existing = target / "image_00000.png"
        Image.new("RGB", (8, 8), color="white").save(existing)

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with sv.ImageSink(target_dir_path=str(target), overwrite=True) as sink:
            sink.save_image(image=image)

        assert sentinel.read_text() == "old"
        with Image.open(existing) as saved:
            assert saved.getpixel((0, 0)) == (0, 0, 0)

    @pytest.mark.parametrize(
        "make_link",
        [
            pytest.param(
                Path.symlink_to,
                marks=pytest.mark.skipif(
                    not _can_create_symlink(), reason="Symlink creation unavailable"
                ),
                id="symbolic-link",
            ),
            pytest.param(Path.hardlink_to, id="hard-link"),
        ],
    )
    def test_overwrite_replaces_link_without_changing_original(
        self, tmp_path: Path, make_link: Callable[[Path, Path], None]
    ) -> None:
        """Overwrite replaces the output entry and preserves the linked file."""
        original = tmp_path / "keep.png"
        Image.new("RGB", (8, 8), color="white").save(original)
        original_bytes = original.read_bytes()
        output = tmp_path / "image_00000.png"
        make_link(output, original)
        image = np.zeros((8, 8, 3), dtype=np.uint8)

        with sv.ImageSink(target_dir_path=str(tmp_path), overwrite=True) as sink:
            sink.save_image(image=image)

        assert original.read_bytes() == original_bytes
        assert not output.samefile(original)
        with Image.open(output) as saved:
            assert saved.getpixel((0, 0)) == (0, 0, 0)

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_existing_file_cannot_be_used_as_target_directory(
        self, tmp_path: Path, overwrite: bool
    ) -> None:
        """An existing regular file is rejected before any image is written."""
        target = tmp_path / "target"
        target.write_text("existing")

        with pytest.raises(NotADirectoryError, match="not a directory"):
            with sv.ImageSink(target_dir_path=str(target), overwrite=overwrite):
                pass

        assert target.read_text() == "existing"

    @pytest.mark.skipif(
        not _can_create_symlink(), reason="Symlink creation unavailable"
    )
    def test_dangling_symlink_cannot_be_used_as_target_directory(
        self, tmp_path: Path
    ) -> None:
        """Context entry rejects a dangling directory link and preserves it."""
        missing = tmp_path / "missing"
        target = tmp_path / "target"
        target.symlink_to(missing, target_is_directory=True)

        with pytest.raises(NotADirectoryError, match="not a directory"):
            with sv.ImageSink(target_dir_path=str(target), overwrite=True):
                pass

        assert target.is_symlink()
        assert target.resolve(strict=False) == missing.resolve(strict=False)
        assert not missing.exists()


def test_image_sink_raises_when_cv2_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ImageSink.save_image raises and keeps count stable when OpenCV write fails."""
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)

    with ImageSink(str(tmp_path)) as sink:
        with pytest.raises(OSError, match="Failed to save image"):
            sink.save_image(np.zeros((2, 2, 3), dtype=np.uint8))

        assert sink.image_count == 0


def test_image_sink_preserves_existing_image_when_encoding_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed overwrite preserves the existing image and removes temporary output."""
    existing = tmp_path / "image_00000.png"
    Image.new("RGB", (8, 8), color="white").save(existing)
    original = existing.read_bytes()

    def write_partial_image(filename: str, image: npt.NDArray[np.uint8]) -> bool:
        """Simulate an encoder that writes some bytes before returning failure."""
        Path(filename).write_bytes(b"partial image")
        return False

    monkeypatch.setattr(cv2, "imwrite", write_partial_image)
    with ImageSink(str(tmp_path), overwrite=True) as sink:
        with pytest.raises(OSError, match="Failed to save image"):
            sink.save_image(np.zeros((8, 8, 3), dtype=np.uint8))

    assert existing.read_bytes() == original
    assert list(tmp_path.iterdir()) == [existing]
    assert sink.image_count == 0
