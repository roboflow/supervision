"""Tests for notebook display helpers."""

from collections.abc import Callable, Iterator
from typing import NoReturn

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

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
