"""Tests for the private OpenCV facade."""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from supervision import _cv2
from supervision._cv2 import _image
from supervision._cv2._image import _copy_make_border, _resize, _resize_linear_uint8
from supervision._cv2.constants import _BORDER_CONSTANT
from supervision.draw.primitives import draw_text
from supervision.geometry.core import Point
from supervision.image.ops import resize_image
from tests.helpers import requires_opencv

cv2: Any
try:
    cv2 = importlib.import_module("cv2")
except (ImportError, OSError):
    cv2 = None

REQUIRED_SYMBOLS = {
    "IMREAD_GRAYSCALE",
    "VideoCapture",
    "VideoWriter",
    "VideoWriter_fourcc",
    "addWeighted",
    "approxPolyDP",
    "blur",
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
}


@pytest.mark.parametrize(
    "symbol",
    [
        pytest.param(symbol, id=symbol.lower().replace("_", "-"))
        for symbol in sorted(REQUIRED_SYMBOLS)
    ],
)
def test_facade_exports_required_opencv_symbol(symbol: str) -> None:
    """Expose each OpenCV symbol used by production call sites."""
    assert symbol in _cv2.__all__
    assert hasattr(_cv2, symbol)


@pytest.mark.parametrize(
    ("pixels", "ksize", "integral", "expected"),
    [
        pytest.param(
            [[[1], [2]], [[5], [6]]],
            (2, 3),
            True,
            [[[6], [14]], [[6], [14]]],
            id="exact-integer-sums-single-channel",
        ),
        pytest.param(
            [[[1.25, -2.5], [2, 3]]],
            (2, 1),
            False,
            [[[1.25, -2.5], [3.25, 0.5]]],
            id="fractional-sums-per-channel",
        ),
    ],
)
def test_box_sum_uses_zero_padding(
    pixels: list[list[list[float]]],
    ksize: tuple[int, int],
    integral: bool,
    expected: list[list[list[float]]],
) -> None:
    """Sum zero-padded windows without dropping channels or rounding fractions."""
    source = np.array(pixels, dtype=np.float32)

    sums = _cv2.box_sum(source, ksize, integral=integral)

    assert sums.dtype == np.float64
    np.testing.assert_array_equal(sums, expected)


@requires_opencv
def test_facade_reports_opencv_backend() -> None:
    """Report OpenCV when the native backend is available."""
    assert _cv2.BACKEND_NAME == "opencv"


@requires_opencv
def test_facade_routes_color_calls_to_opencv() -> None:
    """Route color conversion calls through the Supervision facade."""
    image = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)

    np.testing.assert_array_equal(
        _cv2.cvtColor(image, _cv2.COLOR_BGR2RGB),
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
    )


@requires_opencv
def test_facade_routes_resize_calls_to_opencv() -> None:
    """Route resize calls through the Supervision facade."""
    image = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)

    np.testing.assert_array_equal(
        _cv2.resize(image, (4, 2), interpolation=_cv2.INTER_NEAREST),
        cv2.resize(image, (4, 2), interpolation=cv2.INTER_NEAREST),
    )


TEXT_CALLS = [
    pytest.param(
        "getTextSize", "_native_get_text_size", ("5Vm", 0, -1.0, 2), id="size"
    ),
    pytest.param(
        "putText",
        "_native_put_text",
        (np.zeros((8, 8, 3), np.uint8), "5Vm", (1, 6), 0, -1.0, (255, 255, 255), 2),
        id="put",
    ),
]


@requires_opencv
class TestNegativeTextScaleGuard:
    """Text calls keep negative scales away from OpenCV builds that abort on them."""

    @pytest.mark.parametrize(("name", "native_name", "args"), TEXT_CALLS)
    def test_rejects_negative_scale_where_opencv_aborts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        native_name: str,
        args: tuple[Any, ...],
    ) -> None:
        """A negative scale raises before it reaches an OpenCV that aborts on it."""
        # given
        native_calls: list[tuple[Any, ...]] = []
        monkeypatch.setattr(_cv2, "_NEGATIVE_TEXT_SCALE_ABORTS", True)
        monkeypatch.setattr(_cv2, native_name, lambda *call: native_calls.append(call))

        # when / then
        with pytest.raises(ValueError, match="negative text scale"):
            getattr(_cv2, name)(*args)
        assert native_calls == []

    @pytest.mark.parametrize(("name", "native_name", "args"), TEXT_CALLS)
    def test_forwards_negative_scale_where_opencv_is_safe(
        self,
        monkeypatch: pytest.MonkeyPatch,
        name: str,
        native_name: str,
        args: tuple[Any, ...],
    ) -> None:
        """Other OpenCV versions still receive the negative scale unchanged."""
        # given
        native_calls: list[tuple[Any, ...]] = []
        monkeypatch.setattr(_cv2, "_NEGATIVE_TEXT_SCALE_ABORTS", False)
        monkeypatch.setattr(_cv2, native_name, lambda *call: native_calls.append(call))

        # when
        getattr(_cv2, name)(*args)

        # then
        assert len(native_calls) == 1
        assert all(
            forwarded is given
            for forwarded, given in zip(native_calls[0], args, strict=False)
        )

    def test_draw_text_rejects_negative_scale_where_opencv_aborts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`draw_text` passes its scale by keyword and still reaches the guard."""
        # given
        monkeypatch.setattr(_cv2, "_NEGATIVE_TEXT_SCALE_ABORTS", True)
        scene = np.zeros((20, 40, 3), dtype=np.uint8)

        # when / then
        with pytest.raises(ValueError, match="negative text scale"):
            draw_text(scene, "Aj _", Point(20, 10), text_scale=-5.0, text_font=1)


def test_facade_does_not_hide_breaking_opencv_import() -> None:
    """Raise when cv2 imports but no longer exposes a required symbol."""
    code = """
import sys
import types

sys.modules["cv2"] = types.ModuleType("cv2")
from supervision import _cv2
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "cannot import name" in result.stderr


def test_resize_preserves_integer_subclass_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the general fallback without multiplying a custom target height."""

    class Height(int):
        """A dimension that only supports use as a size."""

        def __mul__(self, other: int) -> int:
            """Fail if the fast path multiplies a custom dimension."""
            raise RuntimeError("unexpected multiplication")

    monkeypatch.setattr(_cv2, "resize", _resize)
    image = np.arange(9, dtype=np.uint8).reshape(3, 3)

    result = resize_image(image, (1, Height(1)))

    np.testing.assert_array_equal(result, [[4]])


@pytest.mark.parametrize(
    ("size", "expected_calls"),
    [
        pytest.param((2, 2), 1, id="equal-factors"),
        pytest.param((2, 3), 0, id="unequal-factors"),
    ],
)
def test_integer_grid_dispatch(size: tuple[int, int], expected_calls: int) -> None:
    """Use the integer grid only when both axes have the same reduction."""
    image = np.arange(36, dtype=np.uint8).reshape(6, 6)

    with patch.object(
        _image, "_resize_integer_grid", wraps=_image._resize_integer_grid
    ) as grid:
        result = _resize(image, size)

    assert grid.call_count == expected_calls
    assert result.shape == size[::-1]


@pytest.mark.parametrize("factor", [2, 3, 4, 5, 6])
@pytest.mark.parametrize(
    "channels",
    [
        pytest.param(0, id="gray"),
        pytest.param(1, id="one-channel"),
        pytest.param(3, id="bgr"),
        pytest.param(4, id="bgra"),
    ],
)
def test_integer_grid_matches_fixed_point_interpolation(
    factor: int, channels: int
) -> None:
    """Keep exact pixel centers, rounding and output ownership for reversed views."""
    shape = (11 * factor, 17 * factor)
    full_shape = (*shape, channels) if channels else shape
    image = np.random.default_rng(42).integers(0, 256, full_shape, dtype=np.uint8)[
        ::-1, ::-1
    ]
    expected = _resize_linear_uint8(image, 17, 11, float(factor), float(factor))

    result = _resize(image, (17, 11))

    np.testing.assert_array_equal(result, expected)
    assert not np.shares_memory(result, image)
    assert result.flags.c_contiguous


@pytest.mark.parametrize(
    ("color", "pixel"),
    [
        pytest.param((114, 114, 114), (114, 114, 114), id="uniform-triplet"),
        pytest.param(114, (114, 0, 0), id="scalar-blue-only"),
        pytest.param((23, 45, 67), (23, 45, 67), id="mixed-channels"),
    ],
)
def test_byte_padding_preserves_channel_semantics(
    color: int | tuple[int, int, int], pixel: tuple[int, int, int]
) -> None:
    """Apply the scalar fill only after resolving all border channels."""
    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    expected = np.full((5, 6, 3), pixel, dtype=np.uint8)
    expected[1:3, 2:5] = image

    result = _copy_make_border(image, 1, 2, 2, 1, _BORDER_CONSTANT, value=color)

    np.testing.assert_array_equal(result, expected)
