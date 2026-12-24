"""Tests for notebook display helpers."""

from collections.abc import Iterator
from io import BytesIO
from struct import pack

import numpy as np
import pytest
from PIL import Image, WalImageFile

from supervision.image.notebook import plot_image, plot_images_grid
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


@pytest.mark.parametrize(
    "grid", [pytest.param(False, id="single"), pytest.param(True, id="grid")]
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
    grid: bool,
    transparency: int | bytes | None,
) -> None:
    """Indexed PNGs keep their original visible colors in single and grid plots."""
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
        expected = np.asarray(reference.convert(reference_mode))
    with Image.open(png) as source:
        if grid:
            plot_images_grid([source], grid_size=(1, 1))
        else:
            plot_image(source)

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    np.testing.assert_array_equal(drawn.get_array(), expected)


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
