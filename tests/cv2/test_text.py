"""Tests for the Pillow-based fallback OpenCV text implementation."""

from __future__ import annotations

import numpy as np
import pytest

from supervision._cv2._text import _get_text_size, _put_text
from supervision._cv2.constants import (
    _FONT_HERSHEY_COMPLEX,
    _FONT_HERSHEY_COMPLEX_SMALL,
    _FONT_HERSHEY_DUPLEX,
    _FONT_HERSHEY_PLAIN,
    _FONT_HERSHEY_SCRIPT_COMPLEX,
    _FONT_HERSHEY_SCRIPT_SIMPLEX,
    _FONT_HERSHEY_SIMPLEX,
    _FONT_HERSHEY_TRIPLEX,
    _FONT_ITALIC,
)
from tests.helpers import run_python_source, run_without_opencv

FONT_FACES = [
    pytest.param(_FONT_HERSHEY_SIMPLEX, id="simplex"),
    pytest.param(_FONT_HERSHEY_PLAIN, id="plain"),
    pytest.param(_FONT_HERSHEY_DUPLEX, id="duplex"),
    pytest.param(_FONT_HERSHEY_COMPLEX, id="complex"),
    pytest.param(_FONT_HERSHEY_TRIPLEX, id="triplex"),
    pytest.param(_FONT_HERSHEY_COMPLEX_SMALL, id="complex-small"),
    pytest.param(_FONT_HERSHEY_SCRIPT_SIMPLEX, id="script-simplex"),
    pytest.param(_FONT_HERSHEY_SCRIPT_COMPLEX, id="script-complex"),
]
PARAGRAPH_BREAKS = ["\n", "\r", "\x1c", "\x1d", "\x1e", "\x85", "\u2029"]


class TestGetTextSize:
    """Text-metric contract of the Pillow fallback getTextSize."""

    @pytest.mark.parametrize("font_face", FONT_FACES)
    @pytest.mark.parametrize("italic", [False, True])
    def test_returns_positive_metrics_for_every_face(
        self, font_face: int, italic: bool
    ) -> None:
        """Report positive width, height, and baseline for every accepted face."""
        actual_font_face = font_face | (_FONT_ITALIC if italic else 0)

        (width, height), baseline = _get_text_size(
            "Supervision", actual_font_face, 0.75, 2
        )

        assert width > 0
        assert height > 0
        assert baseline > 0

    def test_height_is_string_independent(self) -> None:
        """Match OpenCV's contract of a content-independent line height."""
        (_, short_height), _ = _get_text_size("i", _FONT_HERSHEY_SIMPLEX, 1.0, 1)
        (_, tall_height), _ = _get_text_size("Ag|", _FONT_HERSHEY_SIMPLEX, 1.0, 1)

        assert short_height == tall_height

    def test_width_grows_with_text_length(self) -> None:
        """Report a wider box for a longer string at the same scale."""
        (short_width, _), _ = _get_text_size("ab", _FONT_HERSHEY_SIMPLEX, 1.0, 1)
        (long_width, _), _ = _get_text_size("abcdef", _FONT_HERSHEY_SIMPLEX, 1.0, 1)

        assert long_width > short_width

    def test_metrics_grow_with_scale(self) -> None:
        """Report a larger box as the font scale increases."""
        (small_width, small_height), _ = _get_text_size(
            "text", _FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        (large_width, large_height), _ = _get_text_size(
            "text", _FONT_HERSHEY_SIMPLEX, 2.0, 1
        )

        assert large_width > small_width
        assert large_height > small_height

    @pytest.mark.parametrize("separator", PARAGRAPH_BREAKS)
    def test_measures_paragraph_break_as_question_mark(self, separator: str) -> None:
        """Measure a paragraph break as a visible glyph on the same line."""
        text = f"a{separator}b"
        expected = _get_text_size("a?b", _FONT_HERSHEY_SIMPLEX, 1.0, 1)

        size = _get_text_size(text, _FONT_HERSHEY_SIMPLEX, 1.0, 1)

        assert size == expected


class TestPutText:
    """Rendering behavior of the Pillow fallback putText."""

    @pytest.mark.parametrize("font_face", FONT_FACES)
    @pytest.mark.parametrize("italic", [False, True])
    def test_renders_every_font_face_in_place(
        self, font_face: int, italic: bool
    ) -> None:
        """Draw visible text in place for every accepted font and italic combo."""
        image = np.zeros((96, 256, 3), dtype=np.uint8)
        actual_font_face = font_face | (_FONT_ITALIC if italic else 0)

        result = _put_text(
            image, "Supervision", (8, 60), actual_font_face, 0.75, (255, 255, 255), 1
        )

        assert result is image
        assert np.any(image)

    def test_empty_text_leaves_image_untouched(self) -> None:
        """Leave the scene unchanged when the string is empty."""
        image = np.zeros((32, 64, 3), dtype=np.uint8)

        result = _put_text(image, "", (4, 20), _FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0))

        assert result is image
        assert not np.any(image)

    @pytest.mark.parametrize("separator", PARAGRAPH_BREAKS)
    def test_draws_paragraph_break_as_question_mark(self, separator: str) -> None:
        """Draw a question mark in place of a paragraph break on the same line."""
        image = np.zeros((64, 128, 3), dtype=np.uint8)
        expected = _put_text(
            image.copy(), "a?b", (4, 40), _FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0)
        )

        result = _put_text(
            image, f"a{separator}b", (4, 40), _FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0)
        )

        assert np.any(expected)
        np.testing.assert_array_equal(result, expected)

    def test_rendered_text_stays_within_reported_box(self) -> None:
        """Keep drawn pixels within the getTextSize rectangle above the baseline."""
        image = np.zeros((120, 320, 3), dtype=np.uint8)
        org = (20, 80)
        (width, height), baseline = _get_text_size(
            "person 0.87", _FONT_HERSHEY_SIMPLEX, 1.0, 2
        )

        _put_text(
            image, "person 0.87", org, _FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
        )

        rows, columns = np.nonzero(np.any(image, axis=2))
        assert columns.min() >= org[0]
        assert columns.max() <= org[0] + width
        assert rows.min() >= org[1] - height
        assert rows.max() <= org[1] + baseline

    def test_reported_baseline_encloses_thick_stroke_descent(self) -> None:
        """Keep the baseline padding matching the stroke_width putText renders.

        A thickness of 7 (stroke_width 6) is past the point where the old
        ``thickness // 2`` baseline formula under-padded relative to the
        ``thickness - 1`` stroke_width _put_text actually uses, letting
        descender pixels fall outside the reported box.
        """
        image = np.zeros((160, 320, 3), dtype=np.uint8)
        org = (20, 100)
        (_, height), baseline = _get_text_size(
            "person 0.87", _FONT_HERSHEY_SIMPLEX, 1.0, 7
        )

        _put_text(
            image, "person 0.87", org, _FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 7
        )

        rows, _ = np.nonzero(np.any(image, axis=2))
        assert rows.min() >= org[1] - height
        assert rows.max() <= org[1] + baseline

    def test_rejects_bottom_left_origin(self) -> None:
        """Reject the unsupported inverted-axis origin mode."""
        image = np.zeros((32, 64, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="bottomLeftOrigin"):
            _put_text(
                image,
                "x",
                (4, 20),
                _FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                bottomLeftOrigin=True,
            )

    def test_clips_text_at_image_boundaries(self) -> None:
        """Clip the cropped Pillow mask when the baseline starts off-canvas."""
        image = np.zeros((32, 64, 3), dtype=np.uint8)

        result = _put_text(
            image, "clip", (-8, 12), _FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255)
        )

        assert result is image
        assert np.any(image)


class TestFallbackWithoutOpenCV:
    """Production-shaped text calls with OpenCV imports blocked."""

    def test_facade_text_works_when_opencv_is_blocked(self) -> None:
        """Exercise the facade getTextSize and putText in a cv2-free subprocess."""
        completed = run_without_opencv(
            """

import numpy as np

from supervision import _cv2

assert _cv2.BACKEND_NAME == "fallback"
size, baseline = _cv2.getTextSize(
    "Fallback", _cv2.FONT_HERSHEY_COMPLEX | _cv2.FONT_ITALIC, 0.75, 2
)
assert size[0] > 0
assert baseline > 0
image = np.zeros((96, 256, 3), dtype=np.uint8)
result = _cv2.putText(
    image,
    "Fallback",
    (8, 60),
    _cv2.FONT_HERSHEY_COMPLEX | _cv2.FONT_ITALIC,
    0.75,
    (255, 255, 255),
    1,
)
assert result is image
assert np.any(image)
"""
        )

        assert completed.returncode == 0, completed.stderr

    def test_draw_text_consumer_uses_fallback_without_opencv(self) -> None:
        """Exercise the public draw_text consumer in a cv2-free subprocess."""
        completed = run_without_opencv(
            """

import numpy as np

from supervision.draw.color import Color
from supervision.draw.primitives import draw_text
from supervision.geometry.core import Point

image = np.zeros((96, 256, 3), dtype=np.uint8)
result = draw_text(
    image,
    "Fallback",
    Point(80, 40),
    text_font=7,
    text_scale=0.75,
    text_color=Color.WHITE,
)
assert result is image
assert np.any(image)
"""
        )

        assert completed.returncode == 0, completed.stderr

    def test_font_lookup_does_not_import_matplotlib(self) -> None:
        """Resolve fallback font paths without importing matplotlib at runtime."""
        completed = run_python_source(
            """
import sys
import numpy as np
from supervision._cv2._text import _put_text
from supervision._cv2.constants import _FONT_HERSHEY_SIMPLEX

image = np.zeros((48, 128, 3), dtype=np.uint8)
_put_text(image, "Hi", (4, 30), _FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
assert "matplotlib" not in sys.modules
assert np.any(image)
"""
        )

        assert completed.returncode == 0, completed.stderr

    def test_font_lookup_respects_configured_matplotlib_weight(self) -> None:
        """Use the configured Matplotlib font face on the first fallback lookup."""
        completed = run_python_source(
            """
import matplotlib
from matplotlib import font_manager

from supervision._cv2._text import _font_path

with matplotlib.rc_context({"font.weight": "bold"}):
    expected = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", style="normal")
    )
    assert _font_path(False) == expected
"""
        )

        assert completed.returncode == 0, completed.stderr
