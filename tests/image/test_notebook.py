"""Tests for notebook display helpers."""

import numpy as np
import pytest
from PIL import Image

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
    ("image", "grid"),
    [
        pytest.param(
            np.array([[[0, 0, 255, 0], [0, 255, 0, 128]]], dtype=np.uint8),
            False,
            id="numpy-bgra-single",
        ),
        pytest.param(
            Image.fromarray(
                np.array([[[255, 0, 0, 0], [0, 255, 0, 128]]], dtype=np.uint8),
                mode="RGBA",
            ),
            True,
            id="pillow-rgba-grid",
        ),
    ],
)
def test_plot_preserves_alpha_channel(
    monkeypatch: pytest.MonkeyPatch, image: ImageType, grid: bool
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

    expected = np.array([[[255, 0, 0, 0], [0, 255, 0, 128]]], dtype=np.uint8)
    np.testing.assert_array_equal(actual, expected)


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
