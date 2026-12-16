"""Private OpenCV compatibility surface used by Supervision."""

from __future__ import annotations

import os
import re
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from supervision._cv2._color import _cvt_color, _merge, _split
from supervision._cv2._common import BackendUnavailableError
from supervision._cv2._components import (
    _connected_components,
    _connected_components_with_stats,
)
from supervision._cv2._contours import _find_contours
from supervision._cv2._drawing import (
    _circle,
    _draw_contours,
    _ellipse,
    _fill_poly,
    _line,
    _polylines,
    _rectangle,
)
from supervision._cv2._geometry import (
    _approx_poly_dp,
    _contour_area,
    _intersect_convex_convex,
)
from supervision._cv2._image import (
    _add_weighted,
    _convert_scale_abs,
    _copy_make_border,
    _flip,
    _imdecode,
    _imencode,
    _imread,
    _imwrite,
    _mean,
    _resize,
)
from supervision._cv2._text import _get_text_size, _put_text
from supervision._cv2._transform import (
    _blur,
    _get_perspective_transform,
    _perspective_transform,
)
from supervision._cv2._video import (
    _video_writer_fourcc,
    _VideoCapture,
    _VideoWriter,
)
from supervision._cv2.constants import (
    _BORDER_CONSTANT,
    _CAP_PROP_FPS,
    _CAP_PROP_FRAME_COUNT,
    _CAP_PROP_FRAME_HEIGHT,
    _CAP_PROP_FRAME_WIDTH,
    _CAP_PROP_POS_FRAMES,
    _CAP_PROP_POS_MSEC,
    _CC_STAT_AREA,
    _CHAIN_APPROX_SIMPLE,
    _COLOR_BGR2GRAY,
    _COLOR_BGR2RGB,
    _COLOR_GRAY2BGR,
    _COLOR_HSV2BGR,
    _COLOR_RGB2BGR,
    _FONT_HERSHEY_COMPLEX,
    _FONT_HERSHEY_COMPLEX_SMALL,
    _FONT_HERSHEY_DUPLEX,
    _FONT_HERSHEY_PLAIN,
    _FONT_HERSHEY_SCRIPT_COMPLEX,
    _FONT_HERSHEY_SCRIPT_SIMPLEX,
    _FONT_HERSHEY_SIMPLEX,
    _FONT_HERSHEY_TRIPLEX,
    _FONT_ITALIC,
    _IMREAD_COLOR,
    _IMREAD_GRAYSCALE,
    _IMREAD_UNCHANGED,
    _INTER_LINEAR,
    _INTER_NEAREST,
    _LINE_4,
    _LINE_8,
    _LINE_AA,
    _RETR_TREE,
)

try:
    import cv2
except (ImportError, OSError):
    _IS_CV2_AVAILABLE = False
else:
    _IS_CV2_AVAILABLE = True

if _IS_CV2_AVAILABLE:
    from cv2 import (  # type: ignore[attr-defined]
        BORDER_CONSTANT,
        CAP_PROP_FPS,
        CAP_PROP_FRAME_COUNT,
        CAP_PROP_FRAME_HEIGHT,
        CAP_PROP_FRAME_WIDTH,
        CAP_PROP_POS_FRAMES,
        CAP_PROP_POS_MSEC,
        CC_STAT_AREA,
        COLOR_BGR2GRAY,
        COLOR_BGR2RGB,
        COLOR_GRAY2BGR,
        COLOR_HSV2BGR,
        COLOR_RGB2BGR,
        FONT_HERSHEY_COMPLEX,
        FONT_HERSHEY_COMPLEX_SMALL,
        FONT_HERSHEY_DUPLEX,
        FONT_HERSHEY_PLAIN,
        FONT_HERSHEY_SCRIPT_COMPLEX,
        FONT_HERSHEY_SCRIPT_SIMPLEX,
        FONT_HERSHEY_SIMPLEX,
        FONT_HERSHEY_TRIPLEX,
        FONT_ITALIC,
        IMREAD_COLOR,
        IMREAD_GRAYSCALE,
        IMREAD_UNCHANGED,
        INTER_LINEAR,
        INTER_NEAREST,
        LINE_4,
        LINE_8,
        LINE_AA,
        VideoCapture,
        VideoWriter,
        VideoWriter_fourcc,  # type: ignore[attr-defined]
        addWeighted,
        approxPolyDP,
        blur,
        circle,
        connectedComponents,
        connectedComponentsWithStats,
        contourArea,
        convertScaleAbs,
        copyMakeBorder,
        cvtColor,
        drawContours,
        ellipse,
        fillPoly,
        flip,
        getPerspectiveTransform,
        imdecode,
        imencode,
        intersectConvexConvex,
        line,
        mean,
        merge,
        perspectiveTransform,
        polylines,
        rectangle,
        resize,
        split,
    )
    from cv2 import (
        findContours as _find_contours_impl,
    )
    from cv2 import (
        getTextSize as _native_get_text_size,
    )
    from cv2 import (
        putText as _native_put_text,
    )

    BACKEND_NAME = "opencv"

    #: Older native Hershey fonts render the degree sign as question marks.
    _HERSHEY_SUPPORTS_DEGREE_SIGN = (
        int(getattr(cv2, "__version__", "0").partition(".")[0]) >= 5
    )

    #: Whether the installed OpenCV can abort the interpreter when it lays out text at
    #: a negative scale, as OpenCV 5.0 does for some strings in every Hershey font.
    _NEGATIVE_TEXT_SCALE_ABORTS = (
        re.match(r"5\.0(\.|$)", getattr(cv2, "__version__", "")) is not None
    )

    def _reject_aborting_text_scale(font_scale: float) -> None:
        """Raise before OpenCV 5.0 lays out text at a negative scale.

        The abort happens inside OpenCV, depends on the string and kills the whole
        process, so no input check can tell which negative scales are safe.

        Args:
            font_scale: Scale passed to OpenCV text layout.

        Raises:
            ValueError: If the scale is negative with OpenCV 5.0.

        Example:
            ```pycon
            >>> _reject_aborting_text_scale(1.0)

            ```
        """
        if _NEGATIVE_TEXT_SCALE_ABORTS and font_scale < 0:
            raise ValueError(
                f"A negative text scale ({font_scale}) can abort the process with "
                f"OpenCV {cv2.__version__}, so it is rejected. Pass a non-negative "
                "text scale, or use another OpenCV version."
            )

    def getTextSize(text: str, fontFace: int, fontScale: float, thickness: int) -> Any:
        """Measure text while rejecting scales that can abort OpenCV.

        Args:
            text: Text to measure.
            fontFace: OpenCV font identifier.
            fontScale: Font scale factor.
            thickness: Stroke thickness.

        Returns:
            OpenCV's text size and baseline.

        Raises:
            ValueError: If the scale is negative with OpenCV 5.0.

        Example:
            ```pycon
            >>> size, baseline = getTextSize("Hello", FONT_HERSHEY_SIMPLEX, 1.0, 1)
            >>> size[0] > 0
            True

            ```
        """
        _reject_aborting_text_scale(fontScale)
        return _native_get_text_size(text, fontFace, fontScale, thickness)

    def putText(
        img: Any,
        text: str,
        org: Any,
        fontFace: int,
        fontScale: float,
        color: Any,
        thickness: int = 1,
        lineType: int = LINE_8,
        bottomLeftOrigin: bool = False,
    ) -> Any:
        """Draw text in place while rejecting scales that can abort OpenCV.

        Args:
            img: Image to modify.
            text: Text to draw.
            org: Text origin in pixels.
            fontFace: OpenCV font identifier.
            fontScale: Font scale factor.
            color: Text color.
            thickness: Stroke thickness.
            lineType: OpenCV line type.
            bottomLeftOrigin: Whether the origin is at the image's bottom left.

        Returns:
            The image with text drawn in place.

        Raises:
            ValueError: If the scale is negative with OpenCV 5.0.

        Example:
            ```pycon
            >>> image = np.zeros((40, 100, 3), dtype=np.uint8)
            >>> result = putText(
            ...     image, "Hello", (0, 20), FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255)
            ... )
            >>> bool(image.any())
            True

            ```
        """
        _reject_aborting_text_scale(fontScale)
        return _native_put_text(
            img,
            text,
            org,
            fontFace,
            fontScale,
            color,
            thickness,
            lineType,
            bottomLeftOrigin,
        )

    def _is_non_ascii_windows_path(filename: str) -> bool:
        """Return whether OpenCV would read the path in the ANSI code page."""
        return os.name == "nt" and not str(filename).isascii()

    def imread(filename: str, flags: int = IMREAD_COLOR) -> Any:
        """Read an image like `cv2.imread`, also from non-ASCII paths on Windows.

        Returns the array, or `None` when the file cannot be read. The return type is
        left open, as OpenCV's own stubs do not mark the `None` either.
        """
        if not _is_non_ascii_windows_path(filename):
            return cv2.imread(filename, flags)
        # OpenCV opens Windows paths with the ANSI code page, so let NumPy map the
        # file and decode the bytes, which gives the same pixels as `cv2.imread`.
        # Mapping instead of reading loads only the pages OpenCV touches, so a large
        # non-image file is rejected after its signature bytes alone.
        buffer: npt.NDArray[np.uint8]
        try:
            buffer = np.memmap(filename, dtype=np.uint8, mode="r")
        except ValueError:
            # NumPy raises `ValueError` for an empty file, which cannot be mapped.
            return None
        except OSError:
            # A file system that cannot map the file still lets NumPy read it.
            try:
                buffer = np.fromfile(filename, dtype=np.uint8)
            except OSError:
                return None
            if buffer.size == 0:
                return None
        return cv2.imdecode(buffer, flags)

    def imwrite(
        filename: str, img: npt.NDArray[Any], params: Any | None = None
    ) -> bool:
        """Write an image like `cv2.imwrite`, also to non-ASCII paths on Windows."""
        encoder_params = [] if params is None else params
        if not _is_non_ascii_windows_path(filename):
            return bool(cv2.imwrite(filename, img, encoder_params))
        # `cv2.imwrite` would fail here or write a file with a garbled name, so
        # encode in memory and let NumPy write the bytes to the real path.
        success, buffer = cv2.imencode(
            os.path.splitext(filename)[1], img, encoder_params
        )
        if not success:
            return False
        try:
            buffer.tofile(filename)
        except OSError:
            return False
        return True
else:
    BACKEND_NAME = "fallback"
    _HERSHEY_SUPPORTS_DEGREE_SIGN = True

    warnings.warn(
        "OpenCV (`opencv-python`) is not installed; supervision is using its "
        "pure NumPy fallback backend instead. Some operations may be slower "
        "or behave slightly differently. Install `opencv-python` for full "
        "performance and compatibility.",
        stacklevel=2,
    )

    BORDER_CONSTANT = _BORDER_CONSTANT
    CAP_PROP_FPS = _CAP_PROP_FPS
    CAP_PROP_FRAME_COUNT = _CAP_PROP_FRAME_COUNT
    CAP_PROP_FRAME_HEIGHT = _CAP_PROP_FRAME_HEIGHT
    CAP_PROP_FRAME_WIDTH = _CAP_PROP_FRAME_WIDTH
    CAP_PROP_POS_FRAMES = _CAP_PROP_POS_FRAMES
    CAP_PROP_POS_MSEC = _CAP_PROP_POS_MSEC
    CC_STAT_AREA = _CC_STAT_AREA
    COLOR_BGR2GRAY = _COLOR_BGR2GRAY
    COLOR_BGR2RGB = _COLOR_BGR2RGB
    COLOR_GRAY2BGR = _COLOR_GRAY2BGR
    COLOR_HSV2BGR = _COLOR_HSV2BGR
    COLOR_RGB2BGR = _COLOR_RGB2BGR
    FONT_HERSHEY_COMPLEX = _FONT_HERSHEY_COMPLEX
    FONT_HERSHEY_COMPLEX_SMALL = _FONT_HERSHEY_COMPLEX_SMALL
    FONT_HERSHEY_DUPLEX = _FONT_HERSHEY_DUPLEX
    FONT_HERSHEY_PLAIN = _FONT_HERSHEY_PLAIN
    FONT_HERSHEY_SCRIPT_COMPLEX = _FONT_HERSHEY_SCRIPT_COMPLEX
    FONT_HERSHEY_SCRIPT_SIMPLEX = _FONT_HERSHEY_SCRIPT_SIMPLEX
    FONT_HERSHEY_SIMPLEX = _FONT_HERSHEY_SIMPLEX
    FONT_HERSHEY_TRIPLEX = _FONT_HERSHEY_TRIPLEX
    FONT_ITALIC = _FONT_ITALIC
    IMREAD_COLOR = _IMREAD_COLOR
    IMREAD_GRAYSCALE = _IMREAD_GRAYSCALE
    IMREAD_UNCHANGED = _IMREAD_UNCHANGED
    INTER_LINEAR = _INTER_LINEAR
    INTER_NEAREST = _INTER_NEAREST
    LINE_4 = _LINE_4
    LINE_8 = _LINE_8
    LINE_AA = _LINE_AA

    # Fallback implementations when cv2 is not available. Suppress type errors because
    # fallback types differ from cv2 types, but are functionally equivalent.
    VideoCapture = _VideoCapture  # type: ignore[assignment,misc]
    VideoWriter = _VideoWriter  # type: ignore[assignment,misc]
    VideoWriter_fourcc = _video_writer_fourcc  # type: ignore[assignment]
    addWeighted = _add_weighted  # type: ignore[assignment]
    approxPolyDP = _approx_poly_dp  # type: ignore[assignment]
    blur = _blur  # type: ignore[assignment]
    circle = _circle  # type: ignore[assignment]
    connectedComponents = _connected_components  # type: ignore[assignment]
    connectedComponentsWithStats = _connected_components_with_stats  # type: ignore[assignment]
    contourArea = _contour_area  # type: ignore[assignment]
    convertScaleAbs = _convert_scale_abs  # type: ignore[assignment]
    copyMakeBorder = _copy_make_border  # type: ignore[assignment]
    cvtColor = _cvt_color  # type: ignore[assignment]
    drawContours = _draw_contours  # type: ignore[assignment]
    ellipse = _ellipse  # type: ignore[assignment]
    fillPoly = _fill_poly  # type: ignore[assignment]
    _find_contours_impl = _find_contours
    flip = _flip  # type: ignore[assignment]
    getPerspectiveTransform = _get_perspective_transform  # type: ignore[assignment]
    getTextSize = _get_text_size  # type: ignore[assignment]
    imdecode = _imdecode  # type: ignore[assignment]
    imencode = _imencode  # type: ignore[assignment]
    imread = _imread  # type: ignore[assignment]
    imwrite = _imwrite  # type: ignore[assignment]
    intersectConvexConvex = _intersect_convex_convex  # type: ignore[assignment]
    line = _line  # type: ignore[assignment]
    mean = _mean  # type: ignore[assignment]
    merge = _merge  # type: ignore[assignment]
    perspectiveTransform = _perspective_transform  # type: ignore[assignment]
    polylines = _polylines  # type: ignore[assignment]
    putText = _put_text  # type: ignore[assignment]
    rectangle = _rectangle  # type: ignore[assignment]
    resize = _resize  # type: ignore[assignment]
    split = _split  # type: ignore[assignment]


def box_sum(
    src: npt.NDArray[np.float32], ksize: tuple[int, int], *, integral: bool
) -> npt.NDArray[np.float64]:
    """Sum each channel over a centered window with zero padding.

    Args:
        src: Image with shape `(height, width, channels)`.
        ksize: Window width and height in pixels.
        integral: Whether the input contains only whole numbers.

    Returns:
        Window sums with the same shape as the input.

    Example:
        ```pycon
        >>> pixels = np.array([[[3], [4]]], dtype=np.float32)
        >>> box_sum(pixels, (3, 2), integral=True).tolist()
        [[[7.0], [7.0]]]

        ```
    """
    if _IS_CV2_AVAILABLE:
        native_sums = cv2.boxFilter(
            src=src,
            ddepth=cv2.CV_64F,
            ksize=ksize,
            normalize=False,
            borderType=BORDER_CONSTANT,
        )
        # OpenCV drops singleton channel axes.
        return np.asarray(native_sums, dtype=np.float64).reshape(src.shape)

    from scipy import ndimage

    sums: npt.NDArray[np.float64] = ndimage.uniform_filter(
        src, size=(*ksize[::-1], 1), mode="constant", output=np.float64
    )
    sums *= ksize[0] * ksize[1]
    # Undo the filter's normalization error before dividing by the visible count.
    if integral:
        np.rint(sums, out=sums)
    return sums


def find_contours(image: npt.NDArray[Any]) -> list[npt.NDArray[Any]]:
    """Return the contour geometry required by mask-to-polygon conversion."""
    contours, _ = _find_contours_impl(image, _RETR_TREE, _CHAIN_APPROX_SIMPLE)
    return list(contours)


__all__ = [
    "BACKEND_NAME",
    "BORDER_CONSTANT",
    "CAP_PROP_FPS",
    "CAP_PROP_FRAME_COUNT",
    "CAP_PROP_FRAME_HEIGHT",
    "CAP_PROP_FRAME_WIDTH",
    "CAP_PROP_POS_FRAMES",
    "CAP_PROP_POS_MSEC",
    "CC_STAT_AREA",
    "COLOR_BGR2GRAY",
    "COLOR_BGR2RGB",
    "COLOR_GRAY2BGR",
    "COLOR_HSV2BGR",
    "COLOR_RGB2BGR",
    "FONT_HERSHEY_COMPLEX",
    "FONT_HERSHEY_COMPLEX_SMALL",
    "FONT_HERSHEY_DUPLEX",
    "FONT_HERSHEY_PLAIN",
    "FONT_HERSHEY_SCRIPT_COMPLEX",
    "FONT_HERSHEY_SCRIPT_SIMPLEX",
    "FONT_HERSHEY_SIMPLEX",
    "FONT_HERSHEY_TRIPLEX",
    "FONT_ITALIC",
    "IMREAD_COLOR",
    "IMREAD_GRAYSCALE",
    "IMREAD_UNCHANGED",
    "INTER_LINEAR",
    "INTER_NEAREST",
    "LINE_4",
    "LINE_8",
    "LINE_AA",
    "BackendUnavailableError",
    "VideoCapture",
    "VideoWriter",
    "VideoWriter_fourcc",
    "addWeighted",
    "approxPolyDP",
    "blur",
    "box_sum",
    "circle",
    "connectedComponents",
    "connectedComponentsWithStats",
    "contourArea",
    "convertScaleAbs",
    "copyMakeBorder",
    "cvtColor",
    "drawContours",
    "ellipse",
    "fillPoly",
    "find_contours",
    "flip",
    "getPerspectiveTransform",
    "getTextSize",
    "imdecode",
    "imencode",
    "imread",
    "imwrite",
    "intersectConvexConvex",
    "line",
    "mean",
    "merge",
    "perspectiveTransform",
    "polylines",
    "putText",
    "rectangle",
    "resize",
    "split",
]
