"""Private Pillow-based text fallback for the OpenCV compatibility facade.

OpenCV renders text with built-in Hershey stroke fonts. The fallback instead draws a
proportional TrueType face (DejaVu Sans, shipped with Matplotlib, an existing required
dependency), so glyph shapes and text metrics differ from OpenCV within the documented
visual-divergence tier. ``getTextSize`` derives its box from the same font ``putText``
renders with, so the reported rectangle always encloses the drawn text.
"""

from __future__ import annotations

import sys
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

# OpenCV's font_scale is unit-relative rather than a pixel size. This factor
# maps it to a Pillow point size whose cap height lands near OpenCV's Hershey
# Simplex at the same scale; it is a readability choice, not an exact metric
# match (which no proportional TrueType face can provide).
_PIXELS_PER_SCALE = 32

# Raqm rejects Unicode bidi paragraph separators in a single layout run.
_PARAGRAPH_BREAK_TRANSLATION = str.maketrans(
    dict.fromkeys("\n\r\x1c\x1d\x1e\x85\u2029", "?")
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


def _get_text_size(
    text: str, fontFace: int, fontScale: float, thickness: int
) -> tuple[tuple[int, int], int]:
    """Return an OpenCV-shaped ``((width, height), baseline)`` for the face.

    Height is the font ascent and baseline the descent, both string-independent
    like OpenCV's contract, so consumers get stable row heights. Padding uses
    the same stroke_width _put_text renders with: Pillow's stroke dilates the
    glyph outline by stroke_width pixels on every side, so width grows by
    twice that (left and right) while height and baseline each grow by one
    stroke_width (top and bottom). Paragraph breaks measure as question marks.
    """
    text = text.translate(_PARAGRAPH_BREAK_TRANSLATION)
    font = _load_font(fontFace, fontScale)
    ascent, descent = font.getmetrics()
    stroke_width = _stroke_width(thickness)
    width = round(font.getlength(text)) + 2 * stroke_width
    height = ascent + stroke_width
    baseline = descent + stroke_width
    return (width, height), baseline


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
    Paragraph breaks draw as question marks on the same line. ``bottomLeftOrigin`` (an
    inverted-axis mode no Supervision caller uses) is rejected rather than silently
    ignored.
    """
    del lineType
    if bottomLeftOrigin:
        raise ValueError("bottomLeftOrigin is not supported by the fallback")
    if not text:
        return img

    text = text.translate(_PARAGRAPH_BREAK_TRANSLATION)
    font = _load_font(fontFace, fontScale)
    stroke_width = _stroke_width(thickness)
    x, y = round(org[0]), round(org[1])
    left, top, right, bottom = font.getbbox(
        text, anchor="ls", stroke_width=stroke_width
    )
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return img

    mask_image = Image.new("1", (width, height))
    ImageDraw.Draw(mask_image).text(
        (-left, -top),
        text,
        fill=1,
        font=font,
        anchor="ls",
        stroke_width=stroke_width,
    )
    mask = np.asarray(mask_image, dtype=bool)

    image_height, image_width = img.shape[:2]
    x_start, y_start = max(0, x + left), max(0, y + top)
    x_stop, y_stop = min(image_width, x + right), min(image_height, y + bottom)
    if x_start >= x_stop or y_start >= y_stop:
        return img
    mask_x = x_start - (x + left)
    mask_y = y_start - (y + top)
    clipped_mask = mask[
        mask_y : mask_y + (y_stop - y_start),
        mask_x : mask_x + (x_stop - x_start),
    ]
    _paint(img[y_start:y_stop, x_start:x_stop], clipped_mask, color)
    return img
