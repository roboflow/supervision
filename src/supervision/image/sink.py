"""Save sequential images to a directory through a context manager.

Purpose: Provide :class:`~supervision.image.sink.ImageSink`. Scope: Create the
target directory and write each frame with the supplied filename or its configured
name pattern. Usage: Open a sink for a target directory and call
:meth:`~supervision.image.sink.ImageSink.save_image` for each frame. Outputs: Image
files on disk. Failure: Filesystem write failures can raise errors. Used by: The
package-level image sink API.
"""

from __future__ import annotations

import os
import shutil
from types import TracebackType

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.image.conversion import pillow_to_cv2
from supervision.image.types import ImageType


def _pillow_to_writable(image: Image.Image) -> npt.NDArray[np.uint8]:
    """Convert a Pillow image to the channel order that `cv2.imwrite` expects.

    :func:`~supervision.image.conversion.pillow_to_cv2` drops alpha, which a saved
    file can hold, so images with an alpha channel or a transparent color become BGRA
    here instead.

    Args:
        image: Pillow image in any mode.

    Returns:
        Grayscale, BGR or BGRA `uint8` array.

    Example:
        ```pycon
        >>> _pillow_to_writable(Image.new("RGBA", (1, 1), (1, 2, 3, 4))).tolist()
        [[[3, 2, 1, 4]]]

        ```
    """
    if image.mode == "La":
        # Pillow converts premultiplied `La` to other modes only through `LA`.
        image = image.convert("LA")
    # Deep modes such as `I;16` are left out: Pillow clips them on the way to `RGBA`.
    is_8_bit = image.mode in {"RGBA", "RGBa", "LA", "PA", "RGB", "P", "L", "1"}
    if is_8_bit and image.has_transparency_data:
        rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        return np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
    return pillow_to_cv2(image)


class ImageSink:
    """Save sequential images into a directory through a context manager.

    :class:`~supervision.image.sink.ImageSink` creates the target directory on
    entry and writes each image using
    :meth:`~supervision.image.sink.ImageSink.save_image`, incrementing the image
    name pattern after every save.
    """

    def __init__(
        self,
        target_dir_path: str,
        overwrite: bool = False,
        image_name_pattern: str = "image_{:05d}.png",
    ) -> None:
        """Initialize context manager for saving images to directory.

        Args:
            target_dir_path: Target directory path where images will be
                saved.
            overwrite: Whether to overwrite existing directory.
                Also permits replacing an existing image file. Defaults to `False`.
            image_name_pattern: File name pattern for saved images.
                Defaults to `"image_{:05d}.png"`.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> import tempfile
            >>> import os
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     image = np.zeros((100, 100, 3), dtype=np.uint8)
            ...     with sv.ImageSink(target_dir_path=tmpdir, overwrite=True) as sink:
            ...         sink.save_image(image=image)
            ...         sink.save_image(image=image)
            ...     files = sorted(os.listdir(tmpdir))
            ...     len(files)
            2

            ```
        """
        self.target_dir_path = target_dir_path
        self.overwrite = overwrite
        self.image_name_pattern = image_name_pattern
        self.image_count = 0

    def __enter__(self) -> ImageSink:
        if os.path.exists(self.target_dir_path):
            if self.overwrite:
                shutil.rmtree(self.target_dir_path)
                os.makedirs(self.target_dir_path)
        else:
            os.makedirs(self.target_dir_path)

        return self

    def save_image(self, image: ImageType, image_name: str | None = None) -> None:
        """Save image to target directory with optional custom filename.

        Without OpenCV, saving boolean images as 0 and 1 is deprecated in
        `0.34.0`. From `0.37.0`, they will be saved as 0 and 255. Pass
        `array.astype(np.uint8)` to keep 0 and 1 or `array.astype(np.uint8) * 255`
        to use 0 and 255 now.

        Args:
            image: Image to save, either an array with shape `(height, width, 3)`
                in BGR format or a Pillow image. A Pillow image keeps its colors
                and, if the file format has an alpha channel, its transparency.
            image_name: Custom filename for saved image. If
                `None`, generates name using `image_name_pattern`. Defaults to
                `None`.

        Raises:
            ValueError: If the target path contains an embedded null character.
            FileExistsError: If `overwrite` is `False` and the target file exists.
            OSError: If `cv2.imwrite` cannot write the image to disk.
        """
        if image_name is None:
            image_name = self.image_name_pattern.format(self.image_count)

        image_path = os.path.join(self.target_dir_path, image_name)
        # Native image writers can truncate at NUL, bypassing the existence guard.
        if "\0" in image_path:
            raise ValueError("Image path contains an embedded null character")
        if not self.overwrite and os.path.lexists(image_path):
            raise FileExistsError(f"Image already exists: {image_path}")
        if isinstance(image, Image.Image):
            image = _pillow_to_writable(image)
        if not cv2.imwrite(image_path, image):
            raise OSError(f"Failed to save image to path: {image_path}")
        self.image_count += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        pass
