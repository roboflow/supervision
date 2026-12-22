from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.image.conversion import pillow_to_cv2
from supervision.image.ops import _is_single_channel
from supervision.image.types import ImageType


def _to_matplotlib_image(image: ImageType) -> npt.NDArray[np.uint8]:
    """Convert an image to the RGB/RGBA layout Matplotlib expects.

    Args:
        image: A NumPy BGR/BGRA image or a Pillow image.

    Returns:
        A contiguous grayscale, RGB, or RGBA image with alpha preserved.

    Example:
        ```pycon
        >>> image = np.array([[[1, 2, 3, 4]]], dtype=np.uint8)
        >>> _to_matplotlib_image(image).tolist()
        [[[3, 2, 1, 4]]]

        ```
    """
    if isinstance(image, Image.Image):
        if "A" in image.getbands():
            return np.asarray(image.convert("RGBA"), dtype=np.uint8)
        image_np = pillow_to_cv2(image)
    else:
        image_np = image
    if _is_single_channel(image_np):
        return image_np
    if image_np.ndim == 3 and image_np.shape[2] == 4:
        return np.ascontiguousarray(image_np[..., [2, 1, 0, 3]])
    return cast(npt.NDArray[np.uint8], cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))


def plot_image(
    image: ImageType, size: tuple[int, int] = (12, 12), cmap: str | None = "gray"
) -> None:
    """Plots image using matplotlib.

    Args:
        image: The frame to be displayed ImageType
             is a flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
        size: The size of the plot in inches.
        cmap: the colormap to use for single channel images, shaped `(H, W)` or
            `(H, W, 1)`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import matplotlib
        >>> matplotlib.use('Agg')  # Prevents the GUI window from popping up
        >>> import supervision as sv
        >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> sv.plot_image(image=image, size=(16, 16))
        ...

        ```
    """
    image_np = _to_matplotlib_image(image)

    # Keep pyplot lazy so importing notebook helpers does not import matplotlib.
    import matplotlib.pyplot as plt

    plt.figure(figsize=size)

    if _is_single_channel(image_np):
        # An (H, W, 1) image is grayscale too; BGR to RGB conversion needs 3 or 4
        # channels, so drop the channel axis and draw it with the colormap.
        plt.imshow(image_np.reshape(image_np.shape[:2]), cmap=cmap)
    else:
        plt.imshow(image_np)

    plt.axis("off")
    plt.show()


def plot_images_grid(
    images: list[ImageType],
    grid_size: tuple[int, int],
    titles: list[str] | None = None,
    size: tuple[int, int] = (12, 12),
    cmap: str | None = "gray",
) -> None:
    """Plots images in a grid using matplotlib.

    Args:
       images: A list of images as ImageType
             is a flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
       grid_size: A tuple specifying the number
            of rows and columns for the grid.
       titles: A list of titles for each image.
            Defaults to None.
       size: A tuple specifying the width and
            height of the entire plot in inches.
       cmap: the colormap to use for single channel images, shaped `(H, W)`
            or `(H, W, 1)`.

    Raises:
       ValueError: If the number of images exceeds the grid size.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import matplotlib
        >>> matplotlib.use('Agg')  # Prevents the GUI window from popping up
        >>> import supervision as sv
        >>> from PIL import Image
        >>> image1 = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> image2 = Image.new('RGB', (100, 100))
        >>> image3 = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> images = [image1, image2, image3]
        >>> titles = ["Image 1", "Image 2", "Image 3"]
        >>> sv.plot_images_grid(images, grid_size=(2, 2), titles=titles, size=(16, 16))
        ...

        ```
    """
    nrows, ncols = grid_size

    images_np: list[npt.NDArray[np.uint8]] = [
        _to_matplotlib_image(img) for img in images
    ]

    if len(images_np) > nrows * ncols:
        raise ValueError(
            "The number of images exceeds the grid size. Please increase the grid size"
            " or reduce the number of images."
        )

    # Keep pyplot lazy so importing notebook helpers does not import matplotlib.
    import matplotlib.pyplot as plt

    # Without `squeeze=False`, a 1x1 grid returns a lone `Axes` that has no `.flat`.
    _fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=size, squeeze=False)

    for idx, ax in enumerate(axes.flat):
        if idx < len(images_np):
            if _is_single_channel(images_np[idx]):
                ax.imshow(images_np[idx].reshape(images_np[idx].shape[:2]), cmap=cmap)
            else:
                ax.imshow(images_np[idx])

            if titles is not None and idx < len(titles):
                ax.set_title(titles[idx])

        ax.axis("off")
    plt.show()
