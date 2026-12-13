"""Tests for the Pillow-based fallback OpenCV text implementation."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from supervision._cv2 import _text
from supervision._cv2._text import _get_text_size, _label_frame, _put_text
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
PARAGRAPH_BREAKS = ["\r", "\x1c", "\x1d", "\x1e", "\x85", "\u2029"]


LINE_BREAKS = [
    pytest.param("\r", id="carriage-return"),
    pytest.param("\x0b", id="vertical-tab"),
    pytest.param("\x0c", id="form-feed"),
    pytest.param("\x1c", id="file-separator"),
    pytest.param("\x1d", id="group-separator"),
    pytest.param("\x1e", id="record-separator"),
    pytest.param("\x85", id="next-line"),
    pytest.param("\u2028", id="line-separator"),
    pytest.param("\u2029", id="paragraph-separator"),
]


def _draw(text: str, org: tuple[int, int] = (10, 40)) -> np.ndarray:
    """Draw text in white on a black scene with the fallback and return the scene."""
    image = np.zeros((140, 120, 3), dtype=np.uint8)
    _put_text(image, text, org, _FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 1)
    return image


class TestGetTextSize:
    """Text-metric contract of the Pillow fallback getTextSize."""

    def test_reuses_measurement_within_frame(self) -> None:
        """Return the same measured size for repeated text in a frame."""
        expected = _get_text_size("person", 0, 0.8, 1)

        with _label_frame():
            first = _get_text_size("person", 0, 0.8, 1)
            second = _get_text_size("person", 0, 0.8, 1)

        assert first is second
        assert first == expected

    def test_unhashable_thickness(self) -> None:
        """Keep unhashable integer subclasses out of the measurement cache."""

        class Thickness(int):
            """Forbid hashing a value accepted by the uncached text path."""

            def __hash__(self) -> int:
                """Raise if code tries to use this value as a key."""
                raise TypeError("not hashable")

        expected = _get_text_size("person", 0, 0.8, 1)

        with _label_frame():
            actual = _get_text_size("person", 0, 0.8, Thickness(1))

        assert actual == expected

    def test_string_subclass_bypasses_cache_without_type_comparison(self) -> None:
        """Measure custom strings without invoking their metaclass equality."""

        class Meta(type):
            """Disallow equality checks between classes."""

            def __eq__(self, other: object) -> bool:
                """Fail if the cache guard compares classes by value."""
                raise RuntimeError("unexpected type comparison")

        class Label(str, metaclass=Meta):
            """A string whose class does not support equality."""

        expected = _get_text_size("cat", 0, 0.8, 1)

        with _label_frame():
            actual = _get_text_size(Label("cat"), 0, 0.8, 1)

        assert actual == expected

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

    def test_two_lines_report_widest_width_and_one_line_height(self) -> None:
        """Report the widest line's width and one line's height for two lines."""
        (wide_width, wide_height), _ = _get_text_size(
            "abc", _FONT_HERSHEY_SIMPLEX, 1.0, 2
        )

        (width, height), _ = _get_text_size("a\nabc", _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        assert width == wide_width
        assert height == wide_height

    def test_each_extra_line_grows_baseline_by_one_advance(self) -> None:
        """Grow the baseline by one equal step per extra line, more than a line high."""
        (_, height), one_line = _get_text_size("a", _FONT_HERSHEY_SIMPLEX, 1.0, 2)
        _, two_lines = _get_text_size("a\nb", _FONT_HERSHEY_SIMPLEX, 1.0, 2)
        _, three_lines = _get_text_size("a\nb\nc", _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        assert two_lines - one_line > height
        assert three_lines - one_line == 2 * (two_lines - one_line)

    def test_line_advance_is_independent_of_thickness(self) -> None:
        """Keep the extra baseline per line the same for thin and thick strokes."""
        _, thin_one = _get_text_size("a", _FONT_HERSHEY_SIMPLEX, 1.0, 1)
        _, thin_two = _get_text_size("a\nb", _FONT_HERSHEY_SIMPLEX, 1.0, 1)
        _, thick_one = _get_text_size("a", _FONT_HERSHEY_SIMPLEX, 1.0, 5)
        _, thick_two = _get_text_size("a\nb", _FONT_HERSHEY_SIMPLEX, 1.0, 5)

        assert thin_two - thin_one == thick_two - thick_one

    @pytest.mark.parametrize(
        ("with_newline", "without_newline"),
        [
            pytest.param("a\n", "a", id="trailing-one-line"),
            pytest.param("a\nb\n", "a\nb", id="trailing-two-lines"),
            pytest.param("\na", "a", id="leading-newline"),
            pytest.param("\n\na\nb", "a\nb", id="leading-newlines"),
            pytest.param("\n" * 80_000 + "a\n\nb\n", "a\n\nb", id="long-prefix"),
        ],
    )
    def test_leading_and_trailing_newlines_add_nothing(
        self, with_newline: str, without_newline: str
    ) -> None:
        """Measure text without its leading newlines or one trailing newline."""
        expected = _get_text_size(without_newline, _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        actual = _get_text_size(with_newline, _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        assert actual == expected

    def test_blank_line_between_lines_counts_as_line(self) -> None:
        """Add one more line advance for each blank line between two lines."""
        _, two_lines = _get_text_size("a\nb", _FONT_HERSHEY_SIMPLEX, 1.0, 2)
        _, three_lines = _get_text_size("a\n\nb", _FONT_HERSHEY_SIMPLEX, 1.0, 2)
        _, one_line = _get_text_size("a", _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        assert three_lines - one_line == 2 * (two_lines - one_line)

    @pytest.mark.parametrize("line_break", LINE_BREAKS)
    def test_other_breaks_measure_like_question_mark(self, line_break: str) -> None:
        """Measure every other splitlines break character like a question mark."""
        expected = _get_text_size("a?b", _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        actual = _get_text_size(f"a{line_break}b", _FONT_HERSHEY_SIMPLEX, 1.0, 2)

        assert actual == expected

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

    def test_newline_draws_ink_on_two_separate_row_bands(self) -> None:
        """Draw the second line below the first, with blank rows between them."""
        image = np.zeros((140, 120, 3), dtype=np.uint8)

        _put_text(image, "a\nb", (10, 40), _FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255))

        rows = np.flatnonzero(np.any(image, axis=(1, 2)))
        assert np.count_nonzero(np.diff(rows) > 1) == 1
        assert rows.max() > 40

    def test_lines_stay_within_reported_baseline(self) -> None:
        """Draw all three lines inside the reported bounds."""
        org = (10, 40)
        (width, height), baseline = _get_text_size(
            "ab\ncd\nef", _FONT_HERSHEY_SIMPLEX, 1.0, 1
        )

        image = _draw("ab\ncd\nef", org)

        rows, columns = np.nonzero(np.any(image, axis=2))
        assert np.count_nonzero(np.diff(rows) > 1) == 2
        assert columns.max() <= org[0] + width
        assert rows.min() >= org[1] - height
        assert rows.max() <= org[1] + baseline

    @pytest.mark.parametrize(
        ("with_newline", "without_newline"),
        [
            pytest.param("a\n", "a", id="trailing-one-line"),
            pytest.param("a\nb\n", "a\nb", id="trailing-two-lines"),
            pytest.param("\na", "a", id="leading-newline"),
            pytest.param("\n\na\nb", "a\nb", id="leading-newlines"),
        ],
    )
    def test_leading_and_trailing_newlines_draw_same_pixels(
        self, with_newline: str, without_newline: str
    ) -> None:
        """Draw text as if its leading newlines and one trailing newline were absent."""
        expected = _draw(without_newline)

        actual = _draw(with_newline)

        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize("line_break", LINE_BREAKS)
    def test_other_line_breaks_draw_like_question_mark(self, line_break: str) -> None:
        """Draw every other splitlines break character as a question mark."""
        expected = _draw("a?b")

        actual = _draw(f"a{line_break}b")

        assert np.array_equal(actual, expected)
        assert np.any(actual)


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
        """Draw separate lines through the public API without OpenCV."""
        completed = run_without_opencv(
            """

import numpy as np

from supervision.draw.color import Color
from supervision.draw.primitives import draw_text
from supervision.geometry.core import Point

image = np.zeros((96, 256, 3), dtype=np.uint8)
result = draw_text(
    image,
    "Fallback\\nFallback",
    Point(80, 40),
    text_font=7,
    text_scale=0.75,
    text_color=Color.WHITE,
)
assert result is image
rows = np.flatnonzero(image.any(axis=(1, 2)))
assert np.count_nonzero(np.diff(rows) > 1) == 1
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


def test_repeated_text_respects_clip_color_and_frame_lifetime() -> None:
    """Reuse a line within one call and render it again in the next frame."""
    original = np.zeros((80, 120, 3), dtype=np.uint8)
    expected = original.copy()
    actual = original.copy()
    points = [((-4, 30), (255, 0, 0)), ((85, 73), (0, 150, 30))]
    for point, color in points:
        _put_text(expected, "person", point, 0, 0.8, color)

    with patch.object(_text, "_render_line", wraps=_text._render_line) as render:
        with _label_frame():
            for point, color in points:
                _put_text(actual, "person", point, 0, 0.8, color)
        with _label_frame():
            _put_text(original, "person", points[0][0], 0, 0.8, points[0][1])

    assert render.call_count == 2
    np.testing.assert_array_equal(actual, expected)


def test_put_line_skips_empty_glyphs() -> None:
    """Leave the image unchanged for a line with no drawable pixels."""
    image = np.zeros((40, 100, 3), dtype=np.uint8)
    font = _text._load_font(0, 1.0)

    with patch.object(_text, "_paint") as paint:
        _text._put_line(image, " ", 10, 25, font, 0, (255, 255, 255))

    paint.assert_not_called()
    assert not image.any()
