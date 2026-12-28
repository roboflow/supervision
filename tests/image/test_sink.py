from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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

    def test_overwrite_true_clears_existing_dir(self, tmp_path: Path) -> None:
        """Overwrite=True removes pre-existing files before writing."""
        target = tmp_path / "target"
        target.mkdir()
        sentinel = target / "old.txt"
        sentinel.write_text("old")

        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with sv.ImageSink(target_dir_path=str(target), overwrite=True) as sink:
            sink.save_image(image=image)

        assert not sentinel.exists(), "overwrite=True must clear pre-existing files"


def _with_transparent_color(
    image: Image.Image, color: int | tuple[int, int, int]
) -> Image.Image:
    """Mark one color as transparent the way a PNG or GIF without alpha does."""
    image.info["transparency"] = color
    return image


class TestImageSinkPillowImages:
    """ImageSink saves Pillow images with the colors they show."""

    @pytest.mark.parametrize(
        ("image", "expected_mode"),
        [
            pytest.param(Image.new("RGB", (8, 8), (250, 100, 5)), "RGB", id="rgb"),
            pytest.param(
                Image.new("RGBA", (8, 8), (250, 100, 5, 128)), "RGBA", id="rgba"
            ),
            pytest.param(Image.new("LA", (8, 8), (90, 128)), "RGBA", id="gray-alpha"),
            pytest.param(Image.new("La", (8, 8), (45, 128)), "RGBA", id="gray-la"),
            pytest.param(Image.new("L", (8, 8), 90), "L", id="gray"),
            pytest.param(Image.new("1", (8, 8), 1), "L", id="one-bit"),
            pytest.param(
                Image.new("RGB", (8, 8), (255, 0, 0)).quantize(2), "RGB", id="palette"
            ),
            pytest.param(
                _with_transparent_color(
                    Image.new("RGB", (8, 8), (255, 0, 0)).quantize(2), 0
                ),
                "RGBA",
                id="palette-transparent-color",
            ),
            pytest.param(
                _with_transparent_color(Image.new("RGB", (8, 8), (1, 2, 3)), (1, 2, 3)),
                "RGBA",
                id="rgb-transparent-color",
            ),
            pytest.param(
                _with_transparent_color(Image.new("L", (8, 8), 9), 9),
                "RGBA",
                id="gray-transparent-color",
            ),
        ],
    )
    def test_keeps_colors_and_alpha(
        self, tmp_path: Path, image: Image.Image, expected_mode: str
    ) -> None:
        """The PNG shows the pixels of the Pillow image, transparency included."""
        straight = image.convert("LA") if image.mode == "La" else image

        with sv.ImageSink(target_dir_path=str(tmp_path)) as sink:
            sink.save_image(image=image)

        with Image.open(tmp_path / "image_00000.png") as saved:
            assert saved.mode == expected_mode
            np.testing.assert_array_equal(
                np.asarray(saved.convert("RGBA")), np.asarray(straight.convert("RGBA"))
            )

    def test_saves_transparent_image_as_jpeg(self, tmp_path: Path) -> None:
        """JPEG has no alpha channel, so only the colors are written."""
        image = Image.new("RGBA", (16, 16), (250, 100, 5, 128))

        with sv.ImageSink(target_dir_path=str(tmp_path)) as sink:
            sink.save_image(image=image, image_name="image.jpg")

        with Image.open(tmp_path / "image.jpg") as saved:
            assert saved.mode == "RGB"
            np.testing.assert_allclose(saved.getpixel((8, 8)), (250, 100, 5), atol=4)

    def test_does_not_change_input(self, tmp_path: Path) -> None:
        """Saving leaves the Pillow image as it was."""
        image = Image.new("RGB", (8, 8), (250, 100, 5))

        with sv.ImageSink(target_dir_path=str(tmp_path)) as sink:
            sink.save_image(image=image)

        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (250, 100, 5)


def test_image_sink_raises_when_cv2_write_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ImageSink.save_image raises and keeps count stable when OpenCV write fails."""
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)

    with ImageSink(str(tmp_path)) as sink:
        with pytest.raises(OSError, match="Failed to save image"):
            sink.save_image(np.zeros((2, 2, 3), dtype=np.uint8))

        assert sink.image_count == 0
