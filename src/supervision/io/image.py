"""Load images from URLs and save image sequences to disk.

Purpose: Provide the file and network operations for image workflows. Scope: Normalize
HTTP(S) URLs, manage cached download bytes, decode through the     image backend and
write sequential images through a context manager. Usage: Call `load_image_from_url`
with an HTTP(S) URL or open an `ImageSink`     for a target directory and call
`save_image` for each frame. Outputs: The loader returns a NumPy image. The sink writes
image files, using     the supplied filename or its configured name pattern. Failure:
Invalid URLs and undecodable data raise errors. Downloads and disk     writes can also
fail at the underlying network or filesystem boundary. Used by: The package-level image
loader and image sink APIs.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import urllib.parse
from hashlib import md5
from pathlib import Path
from types import TracebackType
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision.io.file import (
    SUPERVISION_CACHE_DIR,
    _download_to_file,
    _normalize_http_url,
)

#: Default on-disk cache directory for downloaded image bytes.
DEFAULT_IMAGE_URL_CACHE_DIR = SUPERVISION_CACHE_DIR / "image-url"


def _get_image_url_cache_path(value: str, cache_dir: str | Path | None) -> Path:
    """Build the cache file path for a URL: `<cache root>/<md5(url)><suffix>`."""
    cache_root = (
        DEFAULT_IMAGE_URL_CACHE_DIR
        if cache_dir is None
        else Path(cache_dir).expanduser().resolve()
    )
    url_path = urllib.parse.urlparse(value).path
    suffix = Path(url_path).suffix or ".image"
    url_hash = md5(value.encode("utf-8"), usedforsecurity=False).hexdigest()
    return cache_root / f"{url_hash}{suffix}"


def _decode_image_from_bytes(
    value: bytes,
    cv_imread_flags: int,
) -> npt.NDArray[np.uint8]:
    """Decode raw image bytes into an OpenCV image, raising on undecodable data."""
    image = cv2.imdecode(
        np.frombuffer(value, dtype=np.uint8),
        cv_imread_flags,
    )
    if image is None:
        raise ValueError("Data pointed by URL could not be decoded into image.")

    return cast(npt.NDArray[np.uint8], image)


def load_image_from_url(
    value: str,
    cv_imread_flags: int = cv2.IMREAD_COLOR,
    timeout: float = 30.0,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    force_reload: bool = False,
) -> npt.NDArray[np.uint8]:
    """Load an image from a URL as an OpenCV image.

    Args:
        value: HTTP(S) URL of the image.
        cv_imread_flags: OpenCV image read flag passed to `cv2.imdecode`.
            Defaults to `cv2.IMREAD_COLOR`.
        timeout: Request timeout in seconds. Defaults to `30.0`.
        use_cache: If `True`, cache downloaded image bytes locally and reuse them
            on repeated calls. Defaults to `True`.
        cache_dir: Directory where downloaded image bytes are cached. If `None`,
            uses the system temporary directory. Defaults to `None`.
        force_reload: If `True`, re-download the image and refresh the cache.
            Defaults to `False`.

    Returns:
        Image as a NumPy array in the format selected by `cv_imread_flags`.

    Raises:
        ValueError: If the URL is invalid.
        ValueError: If the downloaded bytes cannot be decoded.
        requests.RequestException: If the request fails or returns an error status.

    Note:
        Without OpenCV, ``cv_imread_flags=0`` (``IMREAD_GRAYSCALE``) returns a
        two-dimensional ``uint8`` image. Pillow-backed grayscale conversions for
        other codecs or color modes can differ from OpenCV's decoder, even when
        their shape and dtype agree.

    Examples:
        ```python
        import supervision as sv

        image = sv.load_image_from_url(
            "https://media.roboflow.com/quickstart/dog.jpeg"
        )
        image.shape

        ```
    """
    prepared_url = _normalize_http_url(url=value)
    if not use_cache:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_target = Path(temp_dir) / "image"
            _download_to_file(prepared_url, temp_target, timeout=timeout)
            return _decode_image_from_bytes(
                value=temp_target.read_bytes(),
                cv_imread_flags=cv_imread_flags,
            )

    cache_path = _get_image_url_cache_path(
        value=prepared_url,
        cache_dir=cache_dir,
    )
    if cache_path.exists() and not force_reload:
        try:
            return _decode_image_from_bytes(
                value=cache_path.read_bytes(),
                cv_imread_flags=cv_imread_flags,
            )
        except ValueError:
            cache_path.unlink(missing_ok=True)

    _download_to_file(prepared_url, cache_path, timeout=timeout)
    try:
        return _decode_image_from_bytes(
            value=cache_path.read_bytes(),
            cv_imread_flags=cv_imread_flags,
        )
    except ValueError:
        cache_path.unlink(missing_ok=True)
        raise


class ImageSink:
    """Save sequential images into a directory through a context manager.

    :class:`~supervision.io.image.ImageSink` creates the target directory on
    entry and writes each image using
    :meth:`~supervision.io.image.ImageSink.save_image`, incrementing the image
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

    def save_image(
        self, image: npt.NDArray[np.uint8], image_name: str | None = None
    ) -> None:
        """Save image to target directory with optional custom filename.

        Args:
            image: Image to save with shape `(height, width, 3)`
                in BGR format.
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
