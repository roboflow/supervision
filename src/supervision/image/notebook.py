from typing import cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.image.conversion import pillow_to_cv2
from supervision.image.ops import _is_single_channel
from supervision.image.types import ImageType


def _prepare_matplotlib_image(
    image: ImageType,
) -> tuple[npt.NDArray[np.uint8], bool]:
    """Snapshot Pillow pixels and identify images already in RGB channel order.

    Args:
        image: A NumPy BGR/BGRA image or a Pillow image.

    Returns:
        Pixel data and whether the array already uses RGBA channel order.
        Pillow images with alpha channels or an RGB transparency key retain alpha.
        Indexed (`P`) images retain alpha from an RGBA palette, a transparent
        index, or an alpha table.

    Example:
        ```pycon
        >>> pixels, rgb_order = _prepare_matplotlib_image(
        ...     Image.new("LA", (1, 1), (64, 128))
        ... )
        >>> pixels.tolist(), rgb_order
        ([[[64, 64, 64, 128]]], True)

        ```
    """
    if isinstance(image, Image.Image):
        # Pillow needs straight luminance before converting premultiplied La to RGBA.
        pillow_image = image.convert("LA") if image.mode == "La" else image
        if pillow_image.mode == "RGB":
            key = pillow_image.info.get("transparency")
            limit = 65535 if pillow_image.format == "PNG" else 255
            # Only pass a well-formed RGB key to Pillow.
            if (
                # RGB transparency needs one sample per channel.
                isinstance(key, tuple)
                and len(key) == 3
                # Reject booleans and samples outside the source range.
                and all(type(value) is int and 0 <= value <= limit for value in key)
            ):
                # Pillow keeps the full PNG key but decodes only the high bytes.
                if max(key) > 255:
                    pillow_image = pillow_image.copy()
                    pillow_image.info["transparency"] = tuple(v >> 8 for v in key)
                return np.asarray(pillow_image.convert("RGBA"), dtype=np.uint8), True
        if pillow_image.mode == "P":
            # Pillow's WAL loader attaches palettes when it loads pixels.
            if pillow_image.palette is None:
                pillow_image.load()
            palette = pillow_image.palette
            transparency = pillow_image.info.get("transparency")
            palette_has_alpha = palette is not None and palette.mode == "RGBA"
            has_indexed_transparency = isinstance(transparency, (int, bytes))
            if palette_has_alpha or has_indexed_transparency:
                # Pillow applies index and table metadata in place during conversion.
                indexed_image = pillow_image.copy()
                if not has_indexed_transparency:
                    # Keep palette alpha when metadata has no valid indexed override.
                    indexed_image.info.pop("transparency", None)
                return np.asarray(indexed_image.convert("RGBA"), dtype=np.uint8), True
        if pillow_image.mode in {"RGBA", "RGBa", "LA", "PA"}:
            return np.asarray(pillow_image.convert("RGBA"), dtype=np.uint8), True
        return pillow_to_cv2(pillow_image), False
    return image, False


def _to_matplotlib_image(
    image_np: npt.NDArray[np.uint8], rgb_order: bool
) -> npt.NDArray[np.uint8]:
    """Reorder color channels for Matplotlib, retaining grayscale and alpha.

    Args:
        image_np: A grayscale, BGR, BGRA, or already ordered RGBA array.
        rgb_order: Whether the array already uses RGBA channel order.

    Returns:
        Grayscale or already ordered pixels as supplied, or reordered RGB or RGBA.

    Example:
        ```pycon
        >>> image = np.array([[[1, 2, 3, 4]]], dtype=np.uint8)
        >>> _to_matplotlib_image(image, rgb_order=False).tolist()
        [[[3, 2, 1, 4]]]

        ```
    """
    if rgb_order or _is_single_channel(image_np):
        # Keep hidden pixels masked without passing subclass reshape overrides to plots.
        if isinstance(image_np, np.ma.MaskedArray):
            # A mask can keep the input's subclass too, so rebuild both as plain arrays.
            mask = np.array(np.ma.getmask(image_np), order="C")
            return np.ma.array(np.ascontiguousarray(image_np), mask=mask)
        return np.ascontiguousarray(image_np)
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
    image_np = _to_matplotlib_image(*_prepare_matplotlib_image(image))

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

    # Snapshot Pillow pixels as each frame arrives, before an iterator can reuse it.
    prepared_images = [_prepare_matplotlib_image(image) for image in images]
    if len(prepared_images) > nrows * ncols:
        raise ValueError(
            "The number of images exceeds the grid size. Please increase the grid size"
            " or reduce the number of images."
        )

    # Keep pyplot lazy so importing notebook helpers does not import matplotlib.
    import matplotlib.pyplot as plt

    # Without `squeeze=False`, a 1x1 grid returns a lone `Axes` that has no `.flat`.
    _fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=size, squeeze=False)

    for idx, ax in enumerate(axes.flat):
        if idx < len(prepared_images):
            image_np = _to_matplotlib_image(*prepared_images[idx])
            if _is_single_channel(image_np):
                ax.imshow(image_np.reshape(image_np.shape[:2]), cmap=cmap)
            else:
                ax.imshow(image_np)

            if titles is not None and idx < len(titles):
                ax.set_title(titles[idx])

        ax.axis("off")
    plt.show()
