"""Tests for notebook display helpers."""

import importlib
import sys

import numpy as np
import pytest


def test_notebook_import_does_not_import_matplotlib_pyplot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing notebook helpers keeps pyplot lazy until plotting is requested."""
    monkeypatch.delitem(sys.modules, "supervision.image.notebook", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.pyplot", raising=False)

    importlib.import_module("supervision.image.notebook")

    assert "matplotlib.pyplot" not in sys.modules


@pytest.mark.parametrize(
    "grid_size",
    [
        pytest.param((1, 1), id="one-cell"),
        pytest.param((1, 2), id="one-row"),
        pytest.param((2, 2), id="two-rows"),
    ],
)
def test_plot_images_grid_draws_each_image_in_its_own_cell(
    monkeypatch: pytest.MonkeyPatch, grid_size: tuple[int, int]
) -> None:
    """Every image is drawn with its title, whatever the shape of the grid."""
    import matplotlib.pyplot as plt

    from supervision.image.notebook import plot_images_grid

    monkeypatch.setattr(plt, "show", lambda: None)
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    plot_images_grid(images=[image], grid_size=grid_size, titles=["frame"])

    figure = plt.gcf()
    drawn = [(len(axes.get_images()), axes.get_title()) for axes in figure.axes]
    plt.close(figure)
    assert drawn[0] == (1, "frame")
    assert all(images == 0 for images, _ in drawn[1:])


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

    from supervision.image.notebook import plot_image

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

    from supervision.image.notebook import plot_images_grid

    monkeypatch.setattr(plt, "show", lambda: None)
    image = np.arange(16, dtype=np.uint8).reshape(shape)

    plot_images_grid(images=[image], grid_size=(1, 1), cmap="gray")

    figure = plt.gcf()
    (drawn,) = figure.axes[0].get_images()
    plt.close(figure)
    assert np.array_equal(drawn.get_array(), image.reshape(4, 4))
    assert drawn.get_cmap().name == "gray"
