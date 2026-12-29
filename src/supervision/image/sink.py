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
from tempfile import TemporaryDirectory
from types import TracebackType

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2


class ImageSink:
    """Save sequential images into a directory through a context manager.

    :class:`~supervision.image.sink.ImageSink` creates the target directory on
    entry and writes each image using
    :meth:`~supervision.image.sink.ImageSink.save_image`, incrementing the image
    name pattern after every save.

    Entering the context raises `NotADirectoryError` if the target path already
    exists and does not refer to a directory.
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
            overwrite: Whether to replace existing image files with the same
                names. Existing unrelated files and directories are preserved.
                Defaults to `False`.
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
        """Create or reuse the directory for subsequent image writes.

        Raises:
            NotADirectoryError: If the target path already exists and does not
                refer to a directory.
        """
        if os.path.lexists(self.target_dir_path) and not os.path.isdir(
            self.target_dir_path
        ):
            raise NotADirectoryError(
                f"Target path is not a directory: {self.target_dir_path}"
            )
        try:
            os.makedirs(self.target_dir_path, exist_ok=True)
        except FileExistsError as error:
            raise NotADirectoryError(
                f"Target path is not a directory: {self.target_dir_path}"
            ) from error

        return self

    def save_image(
        self, image: npt.NDArray[np.uint8], image_name: str | None = None
    ) -> None:
        """Save image to target directory with optional custom filename.

        Without OpenCV, saving boolean images as 0 and 1 is deprecated in
        `0.34.0`. From `0.37.0`, they will be saved as 0 and 255. Pass
        `array.astype(np.uint8)` to keep 0 and 1 or `array.astype(np.uint8) * 255`
        to use 0 and 255 now.

        Args:
            image: Image to save with shape `(height, width, 3)`
                in BGR format.
            image_name: Custom filename for saved image. If
                `None`, generates name using `image_name_pattern`. Defaults to
                `None`.

        Raises:
            ValueError: If the target path contains an embedded null character.
            FileExistsError: If `overwrite` is `False` and the target file exists.
            OSError: If the image cannot be written to the output path.
        """
        if image_name is None:
            image_name = self.image_name_pattern.format(self.image_count)

        image_path = os.path.join(self.target_dir_path, image_name)
        # Native image writers can truncate at NUL, bypassing the existence guard.
        if "\0" in image_path:
            raise ValueError("Image path contains an embedded null character")
        if not self.overwrite and os.path.lexists(image_path):
            raise FileExistsError(f"Image already exists: {image_path}")

        if self.overwrite:
            # Encode beside the output so replacing a link leaves its referent intact.
            with TemporaryDirectory(
                dir=os.path.dirname(image_path) or "."
            ) as directory:
                temporary_path = os.path.join(directory, os.path.basename(image_path))
                written = cv2.imwrite(temporary_path, image)
                if written:
                    os.replace(temporary_path, image_path)
        else:
            written = cv2.imwrite(image_path, image)
        if not written:
            raise OSError(f"Failed to save image to path: {image_path}")
        self.image_count += 1

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        pass
