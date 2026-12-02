from __future__ import annotations

import math
import os
import shutil
import tempfile
import urllib.parse
from hashlib import md5
from pathlib import Path
from types import TracebackType
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.image.types import ImageType
from supervision.visual.color import Color, unify_to_bgr
from supervision.draw.utils import _composite_over_bgra
from supervision.image.conversion import (
    ensure_cv2_image_for_standalone_function,
)
from supervision.io.file import (
    SUPERVISION_CACHE_DIR,
    _download_to_file,
    _normalize_http_url,
)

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


@ensure_cv2_image_for_standalone_function
def crop_image(
    image: ImageType,
    xyxy: npt.NDArray[np.number] | list[int] | tuple[int, int, int, int],
) -> ImageType:
    """Crop image based on bounding box coordinates.

    Args:
        image: The image to crop.
        xyxy:
            Bounding box coordinates in `(x_min, y_min, x_max, y_max)` format.

    Returns:
        Cropped image matching input
            type.

    Note:
        Coordinates are rounded to integers and clipped to the image bounds
        before slicing. This keeps NumPy and Pillow inputs aligned and avoids
        negative-index wrap-around on NumPy arrays.
        A box with no pixels inside the image (outside it, or with no area)
        returns an empty image of the input type.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> xyxy = (400, 400, 800, 800)
        >>> cropped_image = sv.crop_image(image=image, xyxy=xyxy)
        >>> cropped_image.shape
        (400, 400, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> xyxy = (400, 400, 800, 800)
        >>> cropped_image = sv.crop_image(image=image, xyxy=xyxy)
        >>> cropped_image.shape
        (400, 400)

        ```

    ![crop-image](https://media.roboflow.com/supervision-docs/supervision-docs-crop-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    xyxy_arr = np.asarray(xyxy, dtype=np.float64).round()
    x_min, y_min, x_max, y_max = xyxy_arr.flatten()

    if isinstance(image, np.ndarray):
        height, width = image.shape[:2]
        x_min = int(np.clip(x_min, 0, width))
        y_min = int(np.clip(y_min, 0, height))
        x_max = int(np.clip(x_max, 0, width))
        y_max = int(np.clip(y_max, 0, height))
        return image[y_min:y_max, x_min:x_max]

    if isinstance(image, Image.Image):
        width, height = image.size
        x_min = int(np.clip(x_min, 0, width))
        y_min = int(np.clip(y_min, 0, height))
        x_max = int(np.clip(x_max, 0, width))
        y_max = int(np.clip(y_max, 0, height))
        return image.crop((float(x_min), float(y_min), float(x_max), float(y_max)))

    raise TypeError(
        f"`image` must be a numpy.ndarray or PIL.Image.Image. Received {type(image)}"
    )


def _keep_single_channel_axis(
    result: npt.NDArray[Any], image: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Give ``result`` back the channel axis of an ``(H, W, 1)`` ``image``.

    OpenCV's ``resize`` and ``copyMakeBorder`` return ``(H, W)`` for an ``(H, W, 1)``
    input, while the NumPy fallback keeps the axis, so the shape would otherwise depend
    on whether OpenCV is installed.
    """
    if image.ndim == 3 and image.shape[2] == 1 and result.ndim == 2:
        return result[..., np.newaxis]
    return result


def _is_single_channel(image: npt.NDArray[Any]) -> bool:
    """Return whether ``image`` is grayscale, shaped ``(H, W)`` or ``(H, W, 1)``."""
    return image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1)


def _resize_linear(
    image: npt.NDArray[Any], size_wh: tuple[int, int]
) -> npt.NDArray[Any]:
    """Resize ``image`` to ``size_wh`` with linear interpolation.

    A uint8 BGRA image whose alpha varies is interpolated with its colors weighted by
    alpha. Interpolating straight colors mixes the color hidden under a transparent
    pixel into its visible neighbors, which shows as a colored fringe along alpha edges.
    Fully transparent results keep the colors of a plain resize.
    """
    resized = cast(
        npt.NDArray[Any], cv2.resize(image, size_wh, interpolation=cv2.INTER_LINEAR)
    )
    is_bgra = image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 4
    if (
        not is_bgra
        or size_wh == (image.shape[1], image.shape[0])
        or image[..., 3].min() == image[..., 3].max()
    ):
        # Identity and uniform-alpha resizes preserve the plain result exactly.
        return resized
    alpha = image[..., 3:].astype(np.float32) / 255.0
    premultiplied = np.dstack([image[..., :3].astype(np.float32) * alpha, alpha])
    resized_premultiplied = cv2.resize(
        premultiplied, size_wh, interpolation=cv2.INTER_LINEAR
    )
    resized_alpha = resized_premultiplied[..., 3:]
    output_alpha = np.clip(np.rint(resized_alpha * 255.0), 0, 255).astype(np.uint8)
    # Restore straight colors in place, retaining the plain RGB wherever the
    # quantized output is transparent. This avoids another full float image.
    visible = output_alpha[..., 0] > 0
    np.divide(
        resized_premultiplied[..., :3],
        resized_alpha,
        out=resized_premultiplied[..., :3],
        where=visible[..., np.newaxis],
    )
    np.rint(resized_premultiplied[..., :3], out=resized_premultiplied[..., :3])
    np.clip(resized_premultiplied[..., :3], 0, 255, out=resized_premultiplied[..., :3])
    np.copyto(
        resized[..., :3],
        resized_premultiplied[..., :3],
        where=visible[..., np.newaxis],
        casting="unsafe",
    )
    resized[..., 3:] = output_alpha
    return resized


def _scaled_image_dimension(size: int, scale_factor: float) -> int:
    """Truncate the scaled dimension to at least one pixel."""
    scaled = size * scale_factor
    # Recover an integer one binary64 step above a fractional product.
    # Preserve multiplication and truncation for other NumPy scalar precisions.
    if isinstance(scaled, float) and not scaled.is_integer():
        scaled = math.nextafter(scaled, math.inf)
    return max(1, int(scaled))


@ensure_cv2_image_for_standalone_function
def scale_image(image: ImageType, scale_factor: float) -> ImageType:
    """Scale image by given factor. Scale factor > 1.0 zooms in, < 1.0 zooms out.

    Args:
        image: The image to scale.
        scale_factor: Factor by which to scale the image.

    Returns:
        Scaled image matching input
            type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If scale factor is non-positive.

    Note:
        Each axis is truncated to at least one pixel. A fractional binary64
        product immediately below an integer is corrected to that integer.
        A uint8 BGRA image whose alpha varies is interpolated with alpha-weighted
        colors, so the color hidden under a transparent pixel does not bleed into
        its visible neighbors.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> scaled_image = sv.scale_image(image=image, scale_factor=0.5)
        >>> scaled_image.shape
        (540, 960, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> scaled_image = sv.scale_image(image=image, scale_factor=0.5)
        >>> scaled_image.shape
        (960, 540)

        ```

    ![scale-image](https://media.roboflow.com/supervision-docs/supervision-docs-scale-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    if scale_factor <= 0:
        raise ValueError("Scale factor must be positive.")

    width_old, height_old = image.shape[1], image.shape[0]
    width_new = _scaled_image_dimension(width_old, scale_factor)
    height_new = _scaled_image_dimension(height_old, scale_factor)
    resized = _resize_linear(image, (width_new, height_new))
    return cast(npt.NDArray[np.uint8], _keep_single_channel_axis(resized, image))


@ensure_cv2_image_for_standalone_function
def resize_image(
    image: ImageType,
    resolution_wh: tuple[int, int],
    keep_aspect_ratio: bool = False,
) -> ImageType:
    """Resize image to specified resolution. Can optionally maintain aspect ratio.

    Args:
        image: The image to resize.
        resolution_wh: Target resolution as `(width, height)`. Dimensions may be
            Python integers or NumPy integer scalars.
        keep_aspect_ratio: Flag to maintain original aspect ratio.
            Defaults to `False`.

    Returns:
        Resized image matching input
            type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.

    Note:
        With `keep_aspect_ratio=True` the fitted axis is rounded down to a whole
        pixel and keeps at least one pixel, so an aspect ratio too extreme to fit
        the target box returns a one-pixel-wide or one-pixel-tall image rather
        than raising. A target with the same aspect ratio as the image returns
        exactly the target size. A uint8 BGRA image whose alpha varies is
        interpolated with alpha-weighted colors, so the color hidden under a
        transparent pixel does not bleed into its visible neighbors.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> resized_image = sv.resize_image(
        ...     image=image, resolution_wh=(1000, 1000), keep_aspect_ratio=True
        ... )
        >>> resized_image.shape
        (562, 1000, 3)

        ```

        ```pycon
        >>> image = np.zeros((1920, 1080), dtype=np.uint8)
        >>> image.shape
        (1920, 1080)
        >>> resized_image = sv.resize_image(
        ...     image=image, resolution_wh=(1000, 1000), keep_aspect_ratio=True
        ... )
        >>> resized_image.shape
        (1000, 562)

        ```

    ![resize-image](https://media.roboflow.com/supervision-docs/supervision-docs-resize-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    target_width, target_height = resolution_wh
    # NumPy integer scalars otherwise keep their narrow dtype during the aspect
    # ratio products, which can overflow even for ordinary image dimensions.
    if isinstance(target_width, np.integer):
        target_width = int(target_width)
    if isinstance(target_height, np.integer):
        target_height = int(target_height)

    if keep_aspect_ratio:
        height_old, width_old = image.shape[:2]
        # Compare and scale with integer products, not float ratios. A ratio such as
        # 640 / 427 is inexact, so `640 / (640 / 427)` gives 426.99999999999994 and
        # `int()` dropped a pixel from a fitted axis whose exact size is whole.
        # The fitted axis truncates to zero once the aspect ratio outgrows the target
        # box, and `cv2.resize` answers a zero-sized target with a bare assertion.
        # One pixel is the smallest image that still exists, so clamp there instead.
        if width_old * target_height >= target_width * height_old:
            width_new = target_width
            height_new = max(1, int(target_width * height_old // width_old))
        else:
            height_new = target_height
            width_new = max(1, int(target_height * width_old // height_old))
    else:
        width_new, height_new = target_width, target_height

    resized = _resize_linear(image, (width_new, height_new))
    return cast(npt.NDArray[np.uint8], _keep_single_channel_axis(resized, image))


@ensure_cv2_image_for_standalone_function
def letterbox_image(
    image: ImageType,
    resolution_wh: tuple[int, int],
    color: tuple[int, int, int] | Color = Color.BLACK,
) -> ImageType:
    """Resize image and pad with color to achieve desired resolution while maintaining
    aspect ratio.

    Args:
        image: The image to resize and pad. Accepts BGR arrays of shape
            ``(H, W, 3)``, BGRA arrays of shape ``(H, W, 4)``, grayscale
            arrays of shape ``(H, W)`` or ``(H, W, 1)``, or a PIL ``Image``.
        resolution_wh: Target resolution as `(width, height)`.
        color: Padding color. If tuple, should be in BGR format.
            Defaults to :attr:`~supervision.visual.color.Color.BLACK`.

    Returns:
        Letterboxed image matching input type.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.

    Note:
        For BGRA inputs, the alpha channel in the padding region is set to
        0 (fully transparent). Grayscale inputs receive scalar padding
        from ``color[0]``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> image.shape
        (1080, 1920, 3)
        >>> letterboxed_image = sv.letterbox_image(
        ...     image=image, resolution_wh=(1000, 1000)
        ... )
        >>> letterboxed_image.shape
        (1000, 1000, 3)
        >>> gray = np.zeros((4, 6), dtype=np.uint8)
        >>> sv.letterbox_image(image=gray, resolution_wh=(10, 10)).shape
        (10, 10)

        ```

    ![letterbox-image](https://media.roboflow.com/supervision-docs/supervision-docs-letterbox-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    color = unify_to_bgr(color=color)
    # NumPy integer sizes would keep their dtype through the padding arithmetic, and
    # NumPy 1.x promotes `np.uint64` minus a Python int to float64, which the border
    # backend rejects. `resize_image` converts them the same way.
    target_width, target_height = (
        int(size) if isinstance(size, np.integer) else size for size in resolution_wh
    )
    resized_image = resize_image(
        image=image, resolution_wh=resolution_wh, keep_aspect_ratio=True
    )
    height_new, width_new = resized_image.shape[:2]
    padding_top = (target_height - height_new) // 2
    padding_bottom = target_height - height_new - padding_top
    padding_left = (target_width - width_new) // 2
    padding_right = target_width - width_new - padding_left
    image_with_borders = cv2.copyMakeBorder(
        resized_image,
        padding_top,
        padding_bottom,
        padding_left,
        padding_right,
        cv2.BORDER_CONSTANT,
        value=color,
    )
    return cast(
        npt.NDArray[np.uint8], _keep_single_channel_axis(image_with_borders, image)
    )


def _match_overlay_to_scene_channels(
    overlay: npt.NDArray[np.uint8], roi: npt.NDArray[np.uint8]
) -> npt.NDArray[np.uint8]:
    """Return ``overlay`` in the channel layout of the scene region ``roi``.

    A grayscale scene, shaped ``(H, W)`` or ``(H, W, 1)``, takes a BGR overlay, such as
    an icon, as its gray luminance. A grayscale overlay is reshaped to the scene's
    layout, because ``cv2.resize`` drops the channel axis of a crop taken from an ``(H,
    W, 1)`` scene. A BGRA scene, shaped ``(H, W, 4)``, takes a BGR overlay with an
    opaque alpha, as :func:`~supervision.draw.utils.draw_image` does, and a grayscale
    overlay as opaque gray.
    """
    if roi.ndim == 3 and roi.shape[2] == 4:
        if _is_single_channel(overlay):
            # Gray fills every color channel, as it does when broadcast into BGR,
            # instead of landing in the alpha channel as well.
            gray = overlay.reshape(*overlay.shape[:2], 1)
            overlay = np.repeat(gray, 3, axis=2)
        if overlay.shape[2] == 3:
            opaque = np.full((*overlay.shape[:2], 1), 255, dtype=np.uint8)
            return np.concatenate((overlay, opaque), axis=2)
        return overlay
    if roi.ndim == 3 and roi.shape[2] != 1:
        return overlay
    if overlay.ndim == 3 and overlay.shape[2] == 3:
        overlay = cast(
            npt.NDArray[np.uint8],
            cv2.cvtColor(np.ascontiguousarray(overlay), cv2.COLOR_BGR2GRAY),
        )
    return overlay.reshape(roi.shape)


def _overlay_image(
    image: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    anchor: tuple[int, int],
) -> npt.NDArray[np.uint8]:
    """Overlay `overlay` onto `image` at `anchor`, clipping to scene bounds.

    Args:
        image: Background array, BGR of shape ``(H, W, 3)``, BGRA of shape
            ``(H, W, 4)``, or grayscale of shape ``(H, W)`` or ``(H, W, 1)``.
            Modified in place and returned.
        overlay: Overlay array of shape ``(H, W, 3)`` or ``(H, W, 4)``, or
            grayscale like ``image``; channel 4, when present, is treated as
            alpha. A BGR overlay is drawn as gray luminance on a grayscale
            ``image``, and a grayscale overlay as opaque gray on a BGRA ``image``.
            On a BGRA ``image``, an alpha overlay is composited over the scene's
            alpha, so hidden colors of transparent pixels do not darken it.
        anchor: ``(x, y)`` pixel position of the overlay top-left corner. May
            be negative (partial off-screen placement is clipped).

    Returns:
        The ``image`` array with the overlay applied.
    """
    scene_height, scene_width = image.shape[:2]
    image_height, image_width = overlay.shape[:2]
    anchor_x, anchor_y = anchor

    is_out_horizontally = anchor_x + image_width <= 0 or anchor_x >= scene_width
    is_out_vertically = anchor_y + image_height <= 0 or anchor_y >= scene_height

    if is_out_horizontally or is_out_vertically:
        return image

    x_min = max(anchor_x, 0)
    y_min = max(anchor_y, 0)
    x_max = min(scene_width, anchor_x + image_width)
    y_max = min(scene_height, anchor_y + image_height)

    crop_x_min = max(-anchor_x, 0)
    crop_y_min = max(-anchor_y, 0)
    crop_x_max = image_width - max((anchor_x + image_width) - scene_width, 0)
    crop_y_max = image_height - max((anchor_y + image_height) - scene_height, 0)

    overlay_crop = overlay[crop_y_min:crop_y_max, crop_x_min:crop_x_max]
    roi = image[y_min:y_max, x_min:x_max]
    alpha = None
    if overlay_crop.ndim == 3 and overlay_crop.shape[2] == 4:
        alpha = overlay_crop[:, :, 3]
        overlay_crop = overlay_crop[:, :, :3]
    if roi.ndim == 3 and roi.shape[2] == 4 and alpha is not None:
        alpha_f32 = alpha.astype(np.float32)[..., None] / 255.0
        image[y_min:y_max, x_min:x_max] = _composite_over_bgra(
            roi, overlay_crop, alpha_f32
        )
        return image
    overlay_crop = _match_overlay_to_scene_channels(overlay=overlay_crop, roi=roi)

    if alpha is not None:
        alpha_f32 = alpha.astype(np.float32) / 255.0
        if roi.ndim == 3:
            alpha_f32 = alpha_f32[:, :, None]
        overlay_color = overlay_crop.astype(np.float32)
        blended = roi.astype(np.float32) * (1 - alpha_f32) + overlay_color * alpha_f32
        image[y_min:y_max, x_min:x_max] = np.clip(blended, 0, 255).astype(np.uint8)
    else:
        image[y_min:y_max, x_min:x_max] = overlay_crop

    return image


@ensure_cv2_image_for_standalone_function
def tint_image(
    image: ImageType,
    color: Color = Color.BLACK,
    opacity: float = 0.5,
) -> ImageType:
    """Tint image with solid color overlay at specified opacity.

    Args:
        image: The image to tint. Accepts BGR arrays of shape ``(H, W, 3)``,
            uint8 BGRA arrays of shape ``(H, W, 4)``, grayscale arrays of shape
            ``(H, W)`` or ``(H, W, 1)``, or a PIL ``Image``.
        color: Overlay tint color. Defaults to :attr:`~supervision.visual.color.Color.BLACK`.
        opacity: Blend ratio between overlay and image (0.0-1.0).
            Defaults to `0.5`. For BGRA arrays, this is the tint's alpha;
            the alpha component of `color` is ignored.

    Returns:
        Tinted image matching input
            type. The input image is left unchanged. A grayscale input comes back
            as a BGR array (or an RGB ``Image``), since the tint has a color.
            A BGRA input is composited using straight alpha, so transparent
            pixels become visible in proportion to `opacity` and opaque pixels
            match their BGR counterparts within rounding.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If opacity is outside range [0.0, 1.0].

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> tinted_image = sv.tint_image(
        ...     image=image, color=sv.Color.ROBOFLOW, opacity=0.5
        ... )
        >>> tinted_image.shape
        (100, 100, 3)
        >>> int(image.max())
        0

        ```

    ![tint-image](https://media.roboflow.com/supervision-docs/supervision-docs-tint-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("opacity must be between 0.0 and 1.0")

    assert isinstance(image, np.ndarray)
    if _is_single_channel(image):
        # A three-channel overlay cannot be blended into a single-channel image.
        image = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    if image.ndim == 3 and image.shape[2] == 4:
        overlay = np.full_like(image[..., :3], fill_value=color.as_bgr())
        alpha = np.full((*image.shape[:2], 1), opacity, dtype=np.float32)
        return _composite_over_bgra(image, overlay, alpha)
    overlay = np.full_like(image, fill_value=color.as_bgr(), dtype=image.dtype)
    # No `dst`: let the blend allocate its own buffer. Passing `image` there wrote
    # the tint back into the caller's array for a NumPy input, while a Pillow input
    # was shielded by the ndarray conversion the decorator makes.
    return cast(
        npt.NDArray[np.uint8],
        cv2.addWeighted(
            src1=overlay, alpha=opacity, src2=image, beta=1 - opacity, gamma=0
        ),
    )


@ensure_cv2_image_for_standalone_function
def grayscale_image(image: ImageType) -> ImageType:
    """Convert image to 3-channel grayscale. Luminance channel is broadcast to all three
    channels for compatibility with color-based drawing helpers.

    Args:
        image: The image to convert to grayscale. Accepts BGR arrays of shape
            ``(H, W, 3)``, grayscale arrays of shape ``(H, W)`` or ``(H, W, 1)``,
            or a PIL ``Image``.

    Returns:
        3-channel grayscale image
            matching input type.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.ones((100, 100, 3), dtype=np.uint8) * 128
        >>> grayscale_image = sv.grayscale_image(image=image)
        >>> grayscale_image.shape
        (100, 100, 3)

        ```

    ![grayscale-image](https://media.roboflow.com/supervision-docs/supervision-docs-grayscale-image-2.png){ align=center width="1000" }
    """  # noqa E501 // docs
    assert isinstance(image, np.ndarray)
    if _is_single_channel(image):
        return cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    grayscaled = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    return cast(npt.NDArray[np.uint8], cv2.cvtColor(grayscaled, cv2.COLOR_GRAY2BGR))


def get_image_resolution_wh(image: ImageType) -> tuple[int, int]:
    """Get image width and height as a tuple `(width, height)` for various image
    formats.

    Supports both `numpy.ndarray` images (with shape `(H, W, ...)`) and
    `PIL.Image.Image` inputs.

    Args:
        image: Input image.

    Returns:
        Image resolution as `(width, height)`.

    Raises:
        ValueError: If a `numpy.ndarray` image has fewer than 2 dimensions.
        TypeError: If `image` is not a supported type (`numpy.ndarray` or
            `PIL.Image.Image`).

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        >>> sv.get_image_resolution_wh(image)
        (1920, 1080)

        ```
    """
    if isinstance(image, np.ndarray):
        if image.ndim < 2:
            raise ValueError(
                "NumPy image must have at least 2 dimensions (H, W, ...). "
                f"Received shape: {image.shape}"
            )
        height, width = image.shape[:2]
        return int(width), int(height)

    if isinstance(image, Image.Image):
        width, height = image.size
        return int(width), int(height)

    raise TypeError(
        "`image` must be a numpy.ndarray or PIL.Image.Image. "
        f"Received type: {type(image)}"
    )


class ImageSink:
    """Save sequential images into a directory through a context manager.

    :class:`~supervision.utils.image.ImageSink` creates the target directory on
    entry and writes each image using
    :meth:`~supervision.utils.image.ImageSink.save_image`, incrementing the image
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
