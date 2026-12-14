"""Load images from URLs with a local download cache.

Purpose: Provide :func:`~supervision.image.url.load_image_from_url`. Scope:
Normalize HTTP(S) URLs, manage cached download bytes and decode them through the image
backend. Usage: Pass an HTTP(S) URL. Outputs: A NumPy image.
Failure: Invalid URLs and undecodable data raise errors; downloads can also fail at the
underlying network or filesystem boundary. Used by: The package-level image loader API.
"""

from __future__ import annotations

import tempfile
import urllib.parse
from hashlib import md5
from pathlib import Path
from typing import Any, cast, overload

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
) -> npt.NDArray[Any]:
    """Decode raw image bytes into an OpenCV image, raising on undecodable data."""
    image = cv2.imdecode(
        np.frombuffer(value, dtype=np.uint8),
        cv_imread_flags,
    )
    if image is None:
        raise ValueError("Data pointed by URL could not be decoded into image.")

    return cast(npt.NDArray[Any], image)


@overload
def load_image_from_url(
    value: str,
    *,
    timeout: float = ...,
    use_cache: bool = ...,
    cache_dir: str | Path | None = ...,
    force_reload: bool = ...,
) -> npt.NDArray[np.uint8]: ...


@overload
def load_image_from_url(
    value: str,
    cv_imread_flags: int,
    timeout: float = ...,
    use_cache: bool = ...,
    cache_dir: str | Path | None = ...,
    force_reload: bool = ...,
) -> npt.NDArray[Any]: ...


def load_image_from_url(
    value: str,
    cv_imread_flags: int = cv2.IMREAD_COLOR,
    timeout: float = 30.0,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    force_reload: bool = False,
) -> npt.NDArray[Any]:
    """Load an image from a URL as an OpenCV image.

    Args:
        value: HTTP(S) URL of the image.
        cv_imread_flags: OpenCV image read flag passed to `cv2.imdecode`.
            Defaults to `cv2.IMREAD_COLOR`.
        timeout: Request timeout in seconds. Defaults to `30.0`.
        use_cache: If `True`, cache downloaded image bytes locally and reuse them
            on repeated calls. Defaults to `True`.
        cache_dir: Directory where downloaded image bytes are cached. If `None`,
            uses `supervision/image-url/` under the system temporary directory.
            Defaults to `None`.
        force_reload: If `True`, re-download the image and refresh the cache.
            Defaults to `False`.

    Returns:
        Image as a NumPy array in the format selected by `cv_imread_flags`.
        `cv2.IMREAD_COLOR` and `cv2.IMREAD_GRAYSCALE` return `uint8` arrays.
        `cv2.IMREAD_UNCHANGED` (`-1`) can preserve the source sample depth and
        alpha. A 16-bit PNG can return `uint16` with or without OpenCV.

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
