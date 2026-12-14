"""Private Pillow-based text fallback for the OpenCV compatibility facade.

OpenCV renders text with built-in Hershey stroke fonts. The fallback instead draws a
proportional TrueType face (DejaVu Sans, shipped with Matplotlib, an existing required
dependency), so glyph shapes and text metrics differ from OpenCV within the documented
visual-divergence tier. ``getTextSize`` derives its box from the same font ``putText``
renders with, so the reported rectangle always encloses the drawn text.

Line breaks follow OpenCV 5.0: ``"\\n"`` starts a new line and every other character
that :meth:`str.splitlines` treats as a line break is drawn as ``"?"``. Pillow cannot
lay out multi-line text at a baseline anchor, so each line is drawn on its own.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw

from supervision._cv2._drawing import _paint
from supervision._cv2.constants import _FONT_ITALIC, _LINE_8

_ImageArray = npt.NDArray[Any]
_TextSize = tuple[tuple[int, int], int]
_Raster = tuple[int, int, npt.NDArray[np.bool_]]
_SIZES: ContextVar[dict[tuple[str, int, float, int], _TextSize] | None] = ContextVar(
    "label_sizes", default=None
)
_RASTERS: ContextVar[dict[tuple[str, int, int], _Raster] | None] = ContextVar(
    "label_rasters", default=None
)


@contextmanager
def _label_frame() -> Iterator[None]:
    """Share text measurements and monochrome masks during one label draw.

    Example:
        ```pycon
        >>> with _label_frame():
        ...     first = _get_text_size("cat", 0, 1.0, 1)
        ...     second = _get_text_size("cat", 0, 1.0, 1)
        >>> first is second
        True

        ```
    """
    sizes = _SIZES.set({})
    rasters = _RASTERS.set({})
    try:
        yield
    finally:
        _RASTERS.reset(rasters)
        _SIZES.reset(sizes)


# OpenCV's font_scale is unit-relative rather than a pixel size. This factor
# maps it to a Pillow point size whose cap height lands near OpenCV's Hershey
# Simplex at the same scale; it is a readability choice, not an exact metric
# match (which no proportional TrueType face can provide).
_PIXELS_PER_SCALE = 32

# OpenCV 5.0 moves each extra line down by about 1.27 times the one-line text height
# (measured 1.25 to 1.29 for scales 0.5 to 3 with FONT_HERSHEY_SIMPLEX, independent of
# thickness). The fallback applies the same ratio to its own font ascent.
_LINE_ADVANCE_RATIO = 1.27

# Characters other than "\n" that str.splitlines treats as line breaks. Pillow treats
# them as line breaks too, and OpenCV 5.0 draws them as "?".
_BREAKS_AS_QUESTION_MARK = str.maketrans(
    dict.fromkeys("\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029", "?")
)


@cache
def _font_path(italic: bool) -> str:
    """Locate a bundled DejaVu Sans face without importing Matplotlib if possible."""
    if "matplotlib" not in sys.modules:
        font_name = "DejaVuSans-Oblique.ttf" if italic else "DejaVuSans.ttf"
        spec = find_spec("matplotlib")
        if spec is not None and spec.submodule_search_locations:
            for base in spec.submodule_search_locations:
                candidate = Path(base) / "mpl-data" / "fonts" / "ttf" / font_name
                # Case: Matplotlib's data directory holds the font, so return it
                # without importing Matplotlib.
                if candidate.is_file():
                    return str(candidate)

    from matplotlib import font_manager

    style = "italic" if italic else "normal"
    properties = font_manager.FontProperties(family="DejaVu Sans", style=style)
    return str(font_manager.findfont(properties))


@cache
def _load_font(font_face: int, font_scale: float) -> Any:
    """Return a cached Pillow font sized for an OpenCV font scale."""
    from PIL import ImageFont

    size = max(1, round(font_scale * _PIXELS_PER_SCALE))
    return ImageFont.truetype(_font_path(bool(font_face & _FONT_ITALIC)), size)


def _stroke_width(thickness: int) -> int:
    """Map an OpenCV stroke thickness to the Pillow stroke_width it renders with."""
    return max(0, thickness - 1)


def _split_lines(text: str) -> list[str]:
    """Split text into the lines OpenCV 5.0 draws.

    Only ``"\\n"`` separates lines; the other :meth:`str.splitlines` break characters
    become ``"?"``. Leading line breaks and one trailing ``"\\n"`` add no line, so
    ``"\\na"`` and ``"a\\n"`` both equal ``"a"``, while a blank line between two lines
    counts as a line.

    Args:
        text: Text containing newline and other line-break characters.

    Returns:
        Lines with non-newline break characters replaced by question marks.

    Examples:
        ```pycon
        >>> from supervision._cv2._text import _split_lines
        >>> _split_lines("\\na\\rb\\nc\\n")
        ['a?b', 'c']

        ```
    """
    text = text.lstrip("\n").removesuffix("\n")
    return text.translate(_BREAKS_AS_QUESTION_MARK).split("\n")


def _line_advance(font: Any) -> int:
    """Return how far each extra line sits below the previous one, in pixels.

    It is ``_LINE_ADVANCE_RATIO`` times the font ascent, and does not depend on the
    stroke thickness, as in OpenCV 5.0.

    Args:
        font: Pillow font providing ascent and descent metrics.

    Returns:
        Distance between consecutive baselines in pixels.

    Examples:
        ```pycon
        >>> from supervision._cv2._text import _line_advance, _load_font
        >>> font = _load_font(0, 1.0)
        >>> _line_advance(font) == round(1.27 * font.getmetrics()[0])
        True

        ```
    """
    ascent: int = font.getmetrics()[0]
    return round(_LINE_ADVANCE_RATIO * ascent)


def _get_text_size(
    text: str, fontFace: int, fontScale: float, thickness: int
) -> tuple[tuple[int, int], int]:
    """Return an OpenCV-shaped ``((width, height), baseline)`` for the face.

    Height is the string-independent font ascent; the single-line baseline is the
    descent. Padding uses the same stroke_width
    :func:`~supervision._cv2._text._put_text` renders with: Pillow's stroke dilates the
    glyph outline by stroke_width pixels on every side, so width grows by twice that
    (left and right) while height and baseline each grow by one stroke_width (top and
    bottom).

    Text with line breaks is measured as OpenCV 5.0 does (see
    :func:`~supervision._cv2._text._split_lines`). The width is that of the widest line
    and the height is one line's. The baseline grows by one line advance (about 1.27
    times the font ascent) for each line after the first, so ``baseline`` reaches below
    the last line.
    """
    # Use the size cache of the active `_label_frame` only for plain keys: an exact
    # int thickness and text that is exactly `str` or `np.str_`. Subclasses can have
    # their own hashing or equality, and `is` keeps their metaclass from running, so
    # they are measured without the cache.
    sizes = (
        _SIZES.get()
        if type(thickness) is int and (type(text) is str or type(text) is np.str_)
        else None
    )
    key = (text, fontFace, fontScale, thickness)
    if sizes is not None and key in sizes:
        return sizes[key]
    font = _load_font(fontFace, fontScale)
    ascent, descent = font.getmetrics()
    stroke_width = _stroke_width(thickness)
    lines = _split_lines(text)
    width = round(max(font.getlength(line) for line in lines)) + 2 * stroke_width
    height = ascent + stroke_width
    baseline = descent + stroke_width + (len(lines) - 1) * _line_advance(font)
    result = (width, height), baseline
    if sizes is not None and len(sizes) < 256 and len(text) <= 512:
        sizes[key] = result
    return result


def _put_text(
    img: _ImageArray,
    text: str,
    org: tuple[int, int],
    fontFace: int,
    fontScale: float,
    color: Any,
    thickness: int = 1,
    lineType: int = _LINE_8,
    bottomLeftOrigin: bool = False,
) -> _ImageArray:
    """Render text with a Pillow face, anchored at OpenCV's baseline origin.

    Thickness maps to a Pillow stroke width to emulate OpenCV's bolder strokes.
    ``bottomLeftOrigin`` (an inverted-axis mode no Supervision caller uses) is rejected
    rather than silently ignored. Each ``"\\n"`` starts a new line one line advance
    below the previous one, as in :func:`~supervision._cv2._text._get_text_size`.
    """
    del lineType
    if bottomLeftOrigin:
        raise ValueError("bottomLeftOrigin is not supported by the fallback")
    if not text:
        return img

    font = _load_font(fontFace, fontScale)
    stroke_width = _stroke_width(thickness)
    x, y = round(org[0]), round(org[1])
    advance = _line_advance(font)
    for index, line in enumerate(_split_lines(text)):
        if line:
            _put_line(img, line, x, y + index * advance, font, stroke_width, color)
    return img


def _put_line(
    img: _ImageArray,
    line: str,
    x: int,
    y: int,
    font: Any,
    stroke_width: int,
    color: Any,
) -> None:
    """Paint one line in place with its baseline origin at ``(x, y)``.

    Args:
        img: Image modified in place.
        line: Text without line breaks.
        x: Horizontal baseline origin in pixels.
        y: Vertical baseline origin in pixels.
        font: Pillow font used to draw the line.
        stroke_width: Width of the Pillow glyph stroke in pixels.
        color: Color passed to the image painter.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision._cv2._text import _load_font, _put_line
        >>> image = np.zeros((50, 50, 3), dtype=np.uint8)
        >>> _put_line(image, "A", 5, 35, _load_font(0, 1.0), 0, (255, 255, 255))
        >>> bool(image.any())
        True

        ```
    """
    rasters = (
        _RASTERS.get() if type(stroke_width) is int and type(line) is str else None
    )
    key = (line, id(font), stroke_width)
    cached = rasters.get(key) if rasters is not None else None
    if cached is None:
        cached = _render_line(line, font, stroke_width)
        if cached is None:
            return
        # Keep this mask for later lines of the same frame, but only while the
        # cache stays within its bounds.
        # Bound retained masks to 2 MiB even for long, unique labels.
        if (
            # A frame cache is active and the key types are plain (checked above).
            rasters is not None
            # Room for another entry: at most 128 masks are kept.
            and len(rasters) < 128
            # A small mask, so 128 of them (one byte per pixel) stay within 2 MiB.
            and cached[2].size <= 16384
            # A short line, so a long, unique label is not retained; the key holds
            # the line text itself.
            and len(line) <= 512
        ):
            rasters[key] = cached
    left, top, mask = cached
    height, width = mask.shape
    right, bottom = left + width, top + height
    image_height, image_width = img.shape[:2]
    x_start, y_start = max(0, x + left), max(0, y + top)
    x_stop, y_stop = min(image_width, x + right), min(image_height, y + bottom)
    if x_start >= x_stop or y_start >= y_stop:
        return
    mask_x = x_start - (x + left)
    mask_y = y_start - (y + top)
    clipped_mask = mask[
        mask_y : mask_y + (y_stop - y_start),
        mask_x : mask_x + (x_stop - x_start),
    ]
    _paint(img[y_start:y_stop, x_start:x_stop], clipped_mask, color)


def _render_line(line: str, font: Any, stroke_width: int) -> _Raster | None:
    """Rasterize a line with baseline offsets independent of position and color.

    Args:
        line: A single line of text.
        font: Loaded Pillow font.
        stroke_width: Width of the outline in pixels.

    Returns:
        Left and top offsets and the monochrome mask, or None if the bounding
        box has nonpositive width or height.

    Example:
        ```pycon
        >>> _render_line("cat", _load_font(0, 1.0), 0) is not None
        True

        ```
    """
    left, top, right, bottom = font.getbbox(
        line, anchor="ls", stroke_width=stroke_width
    )
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return None

    mask_image = Image.new("1", (width, height))
    ImageDraw.Draw(mask_image).text(
        (-left, -top),
        line,
        fill=1,
        font=font,
        anchor="ls",
        stroke_width=stroke_width,
    )
    return left, top, np.asarray(mask_image, dtype=bool)
