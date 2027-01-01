"""Tests for notebook display helpers."""

from collections.abc import Callable, Iterator
from io import BytesIO
from struct import pack
from typing import NoReturn
from zlib import compress

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image, WalImageFile
from PIL.PngImagePlugin import putchunk

from supervision.image.notebook import (
    _to_matplotlib_image,
    plot_image,
    plot_images_grid,
)
from supervision.image.types import ImageType
from tests.helpers import run_python_source


def test_notebook_import_does_not_import_matplotlib_pyplot() -> None:
    """A fresh import of the notebook helpers leaves pyplot unloaded."""
    source = (
        "import sys\n"
        "import supervision\n"
        "import supervision.image.notebook\n"
        'print("matplotlib.pyplot" in sys.modules)'
    )

    result = run_python_source(source, timeout=30)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


@pytest.mark.parametrize(
    ("grid_size", "count"),
    [
        pytest.param((1, 1), 1, id="one-cell"),
        pytest.param((1, 2), 2, id="full-row"),
        pytest.param((2, 2), 3, id="two-rows-with-empty-cell"),
    ],
)
def test_plot_images_grid_draws_each_image_in_its_own_cell(
    monkeypatch: pytest.MonkeyPatch, grid_size: tuple[int, int], count: int
) -> None:
    """Every image is drawn with its title, whatever the shape of the grid."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    images = [np.full((4, 4, 3), 10 * (i + 1), np.uint8) for i in range(count)]
    titles = [f"frame {i}" for i in range(count)]

    plot_images_grid(images=images, grid_size=grid_size, titles=titles)

    figure = plt.gcf()
    drawn = [
        [artist.get_array()[0, 0, 0] for artist in axes.get_images()]
        for axes in figure.axes
    ]
    drawn_titles = [axes.get_title() for axes in figure.axes[:count]]
    plt.close(figure)
    assert len(drawn) == grid_size[0] * grid_size[1]
    assert drawn[:count] == [[10 * (i + 1)] for i in range(count)]
    assert drawn_titles == titles
    assert all(not cell for cell in drawn[count:])


@pytest.mark.parametrize(
    ("image", "expected", "grid"),
    [
        pytest.param(
            np.array([[[0, 0, 255, 0], [0, 255, 0, 128]]], dtype=np.uint8),
            [[[255, 0, 0, 0], [0, 255, 0, 128]]],
            False,
            id="numpy-bgra-single",
        ),
        pytest.param(
            Image.fromarray(
                np.array([[[255, 0, 0, 0], [0, 255, 0, 128]]], dtype=np.uint8),
                mode="RGBA",
            ),
            [[[255, 0, 0, 0], [0, 255, 0, 128]]],
            True,
            id="pillow-rgba-grid",
        ),
        pytest.param(
            Image.new("LA", (1, 1), (64, 128)),
            [[[64, 64, 64, 128]]],
            False,
            id="pillow-la-single",
        ),
        pytest.param(
            Image.new("La", (1, 1), (64, 128)),
            [[[127, 127, 127, 128]]],
            True,
            id="pillow-premultiplied-la-grid",
        ),
        pytest.param(
            Image.new("RGBa", (1, 1), (64, 32, 0, 128)),
            [[[127, 63, 0, 128]]],
            False,
            id="pillow-premultiplied-rgba-single",
        ),
        pytest.param(
            Image.new("PA", (1, 1), (0, 128)),
            [[[0, 0, 0, 128]]],
            True,
            id="pillow-palette-alpha-grid",
        ),
    ],
)
def test_plot_preserves_alpha_channel(
    monkeypatch: pytest.MonkeyPatch,
    image: ImageType,
    expected: list[list[list[int]]],
    grid: bool,
) -> None:
    """RGBA plotting keeps channel order and alpha values for single and grid plots."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    if grid:
        plot_images_grid(images=[image], grid_size=(1, 1))
    else:
        plot_image(image=image)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    actual = np.asarray(drawn.get_array())
    plt.close(figure)

    np.testing.assert_array_equal(actual, expected)


def _plot_single_item_grid(image: Image.Image) -> None:
    """Plot a Pillow image through the single-cell grid entry point."""
    plot_images_grid([image], grid_size=(1, 1))


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(_plot_single_item_grid, id="grid"),
    ],
)
def test_plot_rgb_png_preserves_color_key(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[Image.Image], None],
) -> None:
    """Only the pixel matching the RGB transparency key becomes transparent."""
    import matplotlib.pyplot as plt

    red = (255, 0, 0)
    image = Image.new("RGB", (2, 1), red)
    image.putpixel((1, 0), (0, 0, 255))
    png = BytesIO()
    image.save(png, format="PNG", transparency=red)
    png.seek(0)
    monkeypatch.setattr(plt, "show", lambda: None)

    with Image.open(png) as source:
        plot(source)

        assert source.mode == "RGB"
        assert source.info["transparency"] == red
        assert source.tobytes() == image.tobytes()

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(
        drawn.get_array(), [[[255, 0, 0, 0], [0, 0, 255, 255]]]
    )


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(_plot_single_item_grid, id="grid"),
    ],
)
@pytest.mark.parametrize(
    ("key", "pixel"),
    [
        pytest.param((65535, 0, 0), (255, 0, 0), id="maximum"),
        pytest.param((0x1234, 0x5678, 0x9ABC), (18, 86, 154), id="mixed-bytes"),
    ],
)
def test_plot_rgb16_png_preserves_color_key(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[Image.Image], None],
    key: tuple[int, int, int],
    pixel: tuple[int, int, int],
) -> None:
    """Match the 16-bit PNG key to the RGB bytes Pillow actually decodes."""
    import matplotlib.pyplot as plt

    # Pillow writes RGB PNGs at 8 bits per channel, so encode a 16-bit row here.
    png = BytesIO()
    png.write(b"\x89PNG\r\n\x1a\n")
    putchunk(png, b"IHDR", pack(">IIBBBBB", 2, 1, 16, 2, 0, 0, 0))
    putchunk(png, b"tRNS", pack(">3H", *key))
    row = pack(">B6H", 0, *key, 0, 0, 65535)
    putchunk(png, b"IDAT", compress(row))
    putchunk(png, b"IEND")
    png.seek(0)
    monkeypatch.setattr(plt, "show", lambda: None)

    with Image.open(png) as source:
        source.load()
        plot(source)

        assert source.mode == "RGB"
        assert source.info["transparency"] == key
        assert source.tobytes() == bytes((*pixel, 0, 0, 255))

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), [[[*pixel, 0], [0, 0, 255, 255]]])


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(_plot_single_item_grid, id="grid"),
    ],
)
@pytest.mark.parametrize(
    "transparency",
    [
        pytest.param(0, id="transparent-index"),
        pytest.param(bytes([255, 96, 0]), id="alpha-table"),
        pytest.param(None, id="opaque"),
    ],
)
def test_plot_indexed_png_uses_palette_transparency(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[Image.Image], None],
    transparency: int | bytes | None,
) -> None:
    """Plot indexed PNG pixels with transparency and preserve the source palette."""
    import matplotlib.pyplot as plt

    palette_image = Image.new("P", (3, 1))
    palette_image.putpalette([240, 20, 10, 11, 204, 38, 27, 58, 176])
    palette_image.putdata([0, 1, 2])
    png = BytesIO()
    palette_image.save(png, format="PNG", transparency=transparency)
    png.seek(0)

    monkeypatch.setattr(plt, "show", lambda: None)
    reference_mode = "RGB" if transparency is None else "RGBA"
    with Image.open(BytesIO(png.getvalue())) as reference:
        original_palette = reference.getpalette("RGBA")
        expected = np.asarray(reference.convert(reference_mode))

    with Image.open(png) as source:
        plot(source)

        assert source.getpalette("RGBA") == original_palette

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), expected)


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(_plot_single_item_grid, id="grid"),
    ],
)
@pytest.mark.parametrize(
    "transparency",
    [pytest.param(None, id="absent"), pytest.param((17, 34, 51), id="rgb-color-key")],
)
def test_plot_indexed_image_accepts_none_and_rgb_transparency_metadata(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[Image.Image], None],
    transparency: tuple[int, int, int] | None,
) -> None:
    """Plot indexed images with absent or inherited RGB color-key metadata."""
    import matplotlib.pyplot as plt

    rgb_png = BytesIO()
    Image.new("RGB", (1, 1), color=(17, 34, 51)).save(
        rgb_png, format="PNG", transparency=transparency
    )
    rgb_png.seek(0)
    with Image.open(rgb_png) as rgb:
        indexed = rgb.quantize(colors=1)
    indexed.info.setdefault("transparency", None)
    monkeypatch.setattr(plt, "show", lambda: None)

    plot(indexed)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), [[[17, 34, 51]]])


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(_plot_single_item_grid, id="grid"),
    ],
)
@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param({}, id="missing"),
        pytest.param({"transparency": None}, id="none"),
        pytest.param({"transparency": (17, 34, 51)}, id="rgb-color-key"),
    ],
)
def test_plot_indexed_image_preserves_rgba_palette(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[Image.Image], None],
    metadata: dict[str, tuple[int, int, int] | None],
) -> None:
    """Render palette alpha when metadata has no valid indexed transparency override."""
    import matplotlib.pyplot as plt

    source = Image.new("P", (1, 1))
    source.putpalette([17, 34, 51, 96], rawmode="RGBA")
    source.info.update(metadata)
    monkeypatch.setattr(plt, "show", lambda: None)

    plot(source)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), [[[17, 34, 51, 96]]])
    assert source.info == metadata


@pytest.mark.parametrize(
    "grid", [pytest.param(False, id="single"), pytest.param(True, id="grid")]
)
def test_plot_lazy_indexed_wal(monkeypatch: pytest.MonkeyPatch, grid: bool) -> None:
    """Plot a lazy-loaded indexed texture whose palette arrives with its pixels."""
    import matplotlib.pyplot as plt

    # A valid 8x8 WAL texture with four mip levels. Pillow attaches the palette
    # when the first level is loaded, not when the header is opened.
    header = pack("<32s6I32s3I", b"test", 8, 8, 100, 164, 180, 184, b"", 0, 0, 0)
    wal = header + bytes(range(85))
    with WalImageFile.open(BytesIO(wal)) as reference:
        expected = np.asarray(reference.convert("RGB"))

    monkeypatch.setattr(plt, "show", lambda: None)
    with WalImageFile.open(BytesIO(wal)) as source:
        assert source.palette is None
        if grid:
            plot_images_grid([source], grid_size=(1, 1))
        else:
            plot_image(source)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), expected)


def test_plot_image_makes_noncontiguous_grayscale_input_contiguous(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The grayscale fast path honors Matplotlib's contiguous-array contract."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    source = np.arange(12, dtype=np.uint8).reshape(3, 4)
    image = source[:, ::2]
    assert not image.flags.c_contiguous

    plot_image(image=image)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    actual = np.asarray(drawn.get_array())
    plt.close(figure)
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, image)


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(
            lambda image: plot_images_grid(images=[image], grid_size=(1, 1)),
            id="grid",
        ),
    ],
)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((3, 4), id="two-dimensional"),
        pytest.param((3, 4, 1), id="trailing-channel-axis"),
    ],
)
def test_plot_preserves_strided_grayscale_mask(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[npt.NDArray[np.uint8]], None],
    shape: tuple[int, ...],
) -> None:
    """Single and grid plots retain masked pixels in strided grayscale views."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    source = np.arange(12, dtype=np.uint8).reshape(shape)
    image = np.ma.masked_equal(source, 6)[:, ::2]
    expected = image.reshape(3, 2).copy()

    plot(image)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    actual = drawn.get_array()
    plt.close(figure)
    assert actual.flags.c_contiguous
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), expected.mask)
    np.testing.assert_array_equal(np.ma.getdata(actual), expected.data)


def test_to_matplotlib_image_preserves_strided_mask() -> None:
    """Conversion retains grayscale values, dtype and mask in C order."""
    source = np.arange(12, dtype=np.uint8).reshape(3, 4)
    image = np.ma.masked_equal(source, 6)[:, ::2]

    actual = _to_matplotlib_image(image, rgb_order=False)

    assert actual.flags.c_contiguous
    assert np.ma.getmaskarray(actual).flags.c_contiguous
    assert actual.dtype == source.dtype
    np.testing.assert_array_equal(np.ma.getdata(actual), source[:, ::2])
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), source[:, ::2] == 6)


class _FixedFrame(np.ndarray):
    """Model a frame whose layout cannot change."""

    def reshape(self, *args: object, **kwargs: object) -> NoReturn:
        """Reject reshaping a frame with fixed axes."""
        raise ValueError("Frame axes are fixed")

    def copy(self, *args: object, **kwargs: object) -> NoReturn:
        """Reject copying, which can change the layout."""
        raise ValueError("Frame axes are fixed")


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(plot_image, id="single"),
        pytest.param(
            lambda image: plot_images_grid([image], grid_size=(1, 1)), id="grid"
        ),
    ],
)
@pytest.mark.parametrize(
    "image",
    [
        pytest.param(np.arange(12, dtype=np.uint8).reshape(3, 4).data, id="memoryview"),
        pytest.param(
            np.arange(12, dtype=np.uint8).reshape(3, 4, 1).view(_FixedFrame),
            id="fixed-frame",
        ),
        pytest.param(
            np.ma.masked_equal(
                np.arange(12, dtype=np.uint8).reshape(3, 4, 1).view(_FixedFrame), 6
            ),
            id="masked-fixed-frame",
        ),
        pytest.param(
            np.ma.floor_divide(
                np.arange(12, dtype=np.uint8).reshape(3, 4, 1).view(_FixedFrame),
                (np.arange(12).reshape(3, 4, 1) != 6).astype(np.uint8),
            ),
            id="fixed-frame-mask",
        ),
    ],
)
def test_plot_draws_array_like_grayscale_input(
    monkeypatch: pytest.MonkeyPatch,
    plot: Callable[[memoryview | npt.NDArray[np.uint8]], None],
    image: memoryview | npt.NDArray[np.uint8],
) -> None:
    """Both plots normalize buffers and fixed-axis frames and keep their masks."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    expected = np.arange(12, dtype=np.uint8).reshape(3, 4)
    hidden = np.array(np.ma.getmaskarray(np.asanyarray(image))).reshape(expected.shape)

    plot(image)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    actual = drawn.get_array()
    plt.close(figure)
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), hidden)
    np.testing.assert_array_equal(np.ma.getdata(actual), expected)


def test_plot_images_grid_rejects_excess_images_before_conversion() -> None:
    """Grid capacity takes precedence over conversion of an empty RGB image."""
    images = [Image.new("RGB", (0, 1)), Image.new("RGB", (1, 1))]

    with pytest.raises(ValueError, match="The number of images exceeds the grid size"):
        plot_images_grid(images=images, grid_size=(1, 1))


def test_plot_images_grid_snapshots_reused_pillow_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successive yields of a reusable Pillow frame show their own pixels."""
    import matplotlib.pyplot as plt

    class ReusableFrames(list[Image.Image]):
        def __iter__(self) -> Iterator[Image.Image]:
            """Yield one red frame, then reuse it for a green frame."""
            frame = Image.new("RGB", (1, 1), color=(255, 0, 0))
            yield frame
            frame.putpixel((0, 0), (0, 255, 0))
            yield frame

    monkeypatch.setattr(plt, "show", lambda: None)

    plot_images_grid(images=ReusableFrames(), grid_size=(1, 2))

    figure = plt.gcf()
    left, right = figure.axes
    plt.close(figure)
    np.testing.assert_array_equal(left.get_images()[0].get_array(), [[[255, 0, 0]]])
    np.testing.assert_array_equal(right.get_images()[0].get_array(), [[[0, 255, 0]]])


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((4, 4), id="two-dimensional"),
        pytest.param((4, 4, 1), id="trailing-channel-axis"),
    ],
)
def test_plot_image_draws_single_channel_image_with_colormap(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
) -> None:
    """A grayscale image is drawn with the colormap, with or without a channel axis."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    image = np.arange(16, dtype=np.uint8).reshape(shape)

    plot_image(image=image, cmap="gray")

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    assert np.array_equal(drawn.get_array(), image.reshape(4, 4))
    assert drawn.get_cmap().name == "gray"


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((4, 4), id="two-dimensional"),
        pytest.param((4, 4, 1), id="trailing-channel-axis"),
    ],
)
def test_plot_images_grid_draws_single_channel_image_with_colormap(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
) -> None:
    """A grayscale grid cell uses the colormap, with or without a channel axis."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    image = np.arange(16, dtype=np.uint8).reshape(shape)

    plot_images_grid(images=[image], grid_size=(1, 1), cmap="gray")

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    assert np.array_equal(drawn.get_array(), image.reshape(4, 4))
    assert drawn.get_cmap().name == "gray"
