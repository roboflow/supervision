from collections.abc import Callable
from enum import IntEnum
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from supervision.geometry.core import (
    Point,
    Position,
    Rect,
    Vector,
    _add_padding,
    _unbox_coordinate,
)


def test_position_list_returns_enum_values_in_definition_order() -> None:
    """Position.list returns stable string values for public option lists."""
    assert Position.list() == [position.value for position in Position]


def test_unbox_coordinate_preserves_timedelta64() -> None:
    """Leave np.timedelta64 scalars intact even though they subclass np.integer."""
    delta: Any = np.timedelta64(5, "s")
    assert _unbox_coordinate(delta) is delta


@pytest.mark.parametrize(
    ("vector", "point", "expected_result"),
    [
        (Vector(start=Point(x=0, y=0), end=Point(x=5, y=5)), Point(x=-1, y=1), 10.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=5, y=5)), Point(x=6, y=6), 0.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=5, y=5)), Point(x=3, y=6), 15.0),
        (Vector(start=Point(x=5, y=5), end=Point(x=0, y=0)), Point(x=-1, y=1), -10.0),
        (Vector(start=Point(x=5, y=5), end=Point(x=0, y=0)), Point(x=6, y=6), 0.0),
        (Vector(start=Point(x=5, y=5), end=Point(x=0, y=0)), Point(x=3, y=6), -15.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=1, y=0)), Point(x=0, y=0), 0.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=1, y=0)), Point(x=0, y=-1), -1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=1, y=0)), Point(x=0, y=1), 1.0),
        (Vector(start=Point(x=1, y=0), end=Point(x=0, y=0)), Point(x=0, y=0), 0.0),
        (Vector(start=Point(x=1, y=0), end=Point(x=0, y=0)), Point(x=0, y=-1), 1.0),
        (Vector(start=Point(x=1, y=0), end=Point(x=0, y=0)), Point(x=0, y=1), -1.0),
        (Vector(start=Point(x=1, y=1), end=Point(x=1, y=3)), Point(x=0, y=0), 2.0),
        (Vector(start=Point(x=1, y=1), end=Point(x=1, y=3)), Point(x=1, y=4), 0.0),
        (Vector(start=Point(x=1, y=1), end=Point(x=1, y=3)), Point(x=2, y=4), -2.0),
        (Vector(start=Point(x=1, y=3), end=Point(x=1, y=1)), Point(x=0, y=0), -2.0),
        (Vector(start=Point(x=1, y=3), end=Point(x=1, y=1)), Point(x=1, y=4), 0.0),
        (Vector(start=Point(x=1, y=3), end=Point(x=1, y=1)), Point(x=2, y=4), 2.0),
    ],
)
def test_vector_cross_product(
    vector: Vector, point: Point, expected_result: float
) -> None:
    """Verify that Vector.cross_product correctly calculates the scalar value.

    Scenario: Computing the cross product between a vector and a point.
    Expected: Correct scalar value is returned, which is used to determine which side
    of a line a point lies on (essential for line crossing counting).
    """
    result = vector.cross_product(point=point)
    assert result == expected_result


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("dtype", "points", "expected_result", "expected_type"),
    [
        *(
            pytest.param(dtype, ((0, 0), (2, 0), (0, 3)), 6, dtype, id=dtype.__name__)
            for dtype in (
                np.int8,
                np.uint8,
                np.int16,
                np.int64,
                np.uint64,
                np.float16,
                np.float32,
            )
        ),
        pytest.param(
            object,
            ((0, 0), (np.int16(2), 0), (0, 3)),
            6,
            type(np.int16(2) - 0),
            id="int16-python-int",
        ),
        pytest.param(
            object,
            ((0.0, 0.0), (np.float32(2), 0.0), (0.0, 3.0)),
            6.0,
            type(np.float32(2) - 0.0),
            id="float32-python-float",
        ),
        pytest.param(
            object,
            ((0.0, 0.0), (np.int16(2), 0.0), (0.0, 3.0)),
            6.0,
            np.float64,
            id="int16-python-float",
        ),
        pytest.param(
            object,
            ((np.uint64(0), 0), (np.uint64(1), 2**63), (np.uint64(0), 2**63)),
            2**63,
            type(np.uint64(1) * 2**63),
            id="uint64-large-python-int",
        ),
        pytest.param(
            object,
            ((np.int8(100), 0), (200, 0), (100, 1)),
            100,
            type(np.int8(1) - 0),
            id="int8-python-coordinate-out-of-range",
        ),
        pytest.param(
            object,
            ((np.int64(0), 0), (Fraction(1, 2), 0), (0, 3)),
            Fraction(3, 2),
            Fraction,
            id="numpy-int-with-fraction",
        ),
        pytest.param(
            np.uint8,
            ((100, 100), (10, 100), (10, 50)),
            4500,
            np.int64,
            id="uint8-subtract-and-multiply-wrap",
        ),
        pytest.param(
            np.int8,
            ((100, 100), (10, 100), (10, 50)),
            4500,
            np.int64,
            id="int8-sign-flip-wrap",
        ),
        pytest.param(
            np.int16,
            ((0, 0), (300, 0), (0, 200)),
            60000,
            np.int64,
            id="int16-product-sign-flip",
        ),
        pytest.param(
            np.uint16,
            ((400, 100), (100, 100), (100, 200)),
            -30000,
            np.int64,
            id="uint16-negative-displacement",
        ),
        pytest.param(
            np.int32,
            ((0, 0), (50000, 0), (0, 50000)),
            2_500_000_000,
            np.int64,
            id="int32-product-overflow",
        ),
        pytest.param(
            np.uint32,
            ((0, 0), (70000, 0), (0, 70000)),
            4_900_000_000,
            np.int64,
            id="uint32-product-overflow",
        ),
        pytest.param(
            np.int64,
            ((0, 0), (2**32, 0), (0, 2**31)),
            2**63,
            np.uint64,
            id="int64-widens-to-uint64",
        ),
        pytest.param(
            np.int64,
            ((0, 0), (2**40, 0), (0, 2**40)),
            2**80,
            int,
            id="int64-product-overflow",
        ),
        pytest.param(
            np.uint64,
            (
                (2**63 + 400, 2**63 + 500),
                (2**63 + 100, 2**63 + 100),
                (2**63 + 100, 2**63 + 200),
            ),
            -30000,
            np.int64,
            id="uint64-large-origin",
        ),
        pytest.param(
            object,
            ((np.uint64(0), 0), (np.int64(2**53 + 1), 0), (0, 1)),
            2**53 + 1,
            np.int64,
            id="signed-unsigned-promotion-loses-unit",
        ),
        pytest.param(
            object,
            ((np.int8(0), 0), (256, 0), (0, float("inf"))),
            np.inf,
            np.float64,
            id="nonfinite-out-of-range-python-int",
        ),
        pytest.param(
            np.float16,
            ((0, 0), (65504, -1), (1, 1)),
            65505.0,
            np.float64,
            id="float16-above-maximum-rounds-to-finite",
        ),
        pytest.param(
            np.float16,
            ((0, 0), (300, 0), (0, 300)),
            90000.0,
            np.float64,
            id="float16-product-overflow",
        ),
        pytest.param(
            np.float32,
            ((0, 0), (1e20, 0), (0, 1e20)),
            float(np.float32(1e20)) ** 2,
            np.float64,
            id="float32-product-overflow",
        ),
        pytest.param(
            np.float16,
            ((0, 0), (2**-13, 0), (0, 2**-13)),
            2**-26,
            np.float64,
            id="float16-product-underflow",
        ),
        pytest.param(
            np.float32,
            ((0, 0), (2**-80, 0), (0, 2**-80)),
            2**-160,
            np.float64,
            id="float32-product-underflow",
        ),
    ],
)
def test_vector_cross_product_numpy_coordinates(
    dtype: type,
    points: tuple[tuple[int | float, int | float], ...],
    expected_result: int | float,
    expected_type: type,
) -> None:
    """Check scalar types from _cross_product and _box_exact_integer."""
    start, end, point = np.array(points, dtype=dtype)
    vector = Vector(Point(*start), Point(*end))

    with np.errstate(over="raise", under="raise"):
        result = vector.cross_product(Point(*point))

    assert type(result) is expected_type
    assert result == expected_result


def test_vector_cross_product_keeps_float64_error_settings() -> None:
    """A float64 overflow still follows the caller's NumPy error settings."""
    zero, large = np.float64(0), np.float64(1e200)
    vector = Vector(Point(zero, zero), Point(large, zero))

    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        vector.cross_product(Point(zero, large))


@pytest.mark.parametrize(
    "large",
    [
        pytest.param(1e200, id="int-with-float-overflow"),
        pytest.param(np.float32(np.inf), id="float32-infinity"),
    ],
)
def test_vector_cross_product_reports_non_finite_results(large: float) -> None:
    """A non-finite narrow or mixed result still follows NumPy error settings."""
    zero = np.int64(0)
    vector = Vector(Point(zero, zero), Point(large, large))

    with np.errstate(all="raise"), pytest.raises(FloatingPointError):
        vector.cross_product(Point(large, large))


def test_vector_cross_product_preserves_float64_result() -> None:
    """Preserve the NumPy scalar type of a float64 determinant."""
    start, end, point = np.array([[0, 0], [2, 0], [0, 3]], dtype=np.float64)
    vector = Vector(Point(*start), Point(*end))

    result = vector.cross_product(Point(*point))

    assert isinstance(result, np.float64)
    assert result == 6.0


@pytest.mark.skipif(
    np.finfo(np.longdouble).minexp >= -1100,
    reason="longdouble must represent a value below float64 range",
)
def test_vector_cross_product_preserves_longdouble_precision() -> None:
    """Preserve extended-precision floating coordinates in Vector.cross_product."""
    delta = np.ldexp(np.longdouble(1), -1100)
    vector = Vector(Point(np.longdouble(0), np.longdouble(1)), Point(delta, 0))

    result = vector.cross_product(Point(np.longdouble(0), np.longdouble(0)))

    assert result == -delta


@pytest.mark.parametrize(
    ("vector", "expected_result"),
    [
        (Vector(start=Point(x=0, y=0), end=Point(x=0, y=0)), 0.0),
        (Vector(start=Point(x=1, y=0), end=Point(x=0, y=0)), 1.0),
        (Vector(start=Point(x=0, y=1), end=Point(x=0, y=0)), 1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=1, y=0)), 1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=0, y=1)), 1.0),
        (Vector(start=Point(x=-1, y=0), end=Point(x=0, y=0)), 1.0),
        (Vector(start=Point(x=0, y=-1), end=Point(x=0, y=0)), 1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=-1, y=0)), 1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=0, y=-1)), 1.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=3, y=4)), 5.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=-3, y=4)), 5.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=3, y=-4)), 5.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=-3, y=-4)), 5.0),
        (Vector(start=Point(x=0, y=0), end=Point(x=4, y=3)), 5.0),
        (Vector(start=Point(x=3, y=4), end=Point(x=0, y=0)), 5.0),
        (Vector(start=Point(x=4, y=3), end=Point(x=0, y=0)), 5.0),
        pytest.param(Vector(Point(0, 0), Point(1e200, 0)), 1e200, id="large-float"),
        pytest.param(Vector(Point(0, 0), Point(0, 1e-200)), 1e-200, id="tiny-float"),
        pytest.param(
            Vector(Point(np.uint64(2**63 + 1), 0), Point(np.float64(2**63), 0)),
            1.0,
            id="unit-step-from-large-unsigned-to-float",
        ),
        pytest.param(
            Vector(Point(np.longdouble(2**63), 0), Point(np.uint64(2**63 + 1), 0)),
            1.0,
            id="unit-step-from-longdouble-to-large-unsigned",
        ),
        pytest.param(
            Vector(Point(np.uint64(2**63 + 1), 0), Point(np.longdouble(2**63), 0)),
            1.0,
            id="unit-step-from-large-unsigned-to-longdouble",
        ),
    ],
)
def test_vector_magnitude(vector: Vector, expected_result: float) -> None:
    """Verify that Vector.magnitude correctly calculates Euclidean distance.

    Scenario: Calculating the magnitude (length) of a vector.
    Expected: Correct Euclidean distance between start and end points is returned,
    fundamental for various spatial calculations.
    """
    result = vector.magnitude
    assert result == expected_result


@pytest.mark.parametrize(
    ("dtype", "offset"),
    [
        pytest.param(np.float16, 0, id="float16"),
        pytest.param(np.int16, 0, id="int16"),
        pytest.param(np.uint16, 0, id="uint16"),
        pytest.param(np.uint64, 2**63, id="large-uint64-origin"),
    ],
)
def test_vector_magnitude_numpy_coordinates(dtype: type, offset: int) -> None:
    """Compute a negative displacement without wrapping or overflowing."""
    start, end = np.array([[400, 500], [100, 100]], dtype=dtype) + offset
    vector = Vector(Point(*start), Point(*end))

    with np.errstate(over="raise"):
        result = vector.magnitude

    assert result == 500.0


@pytest.mark.parametrize(
    ("fields", "dtype", "padding", "expected"),
    [
        pytest.param(
            (3, 5, 116, 97), np.uint16, 10, (-7, -5, 136, 117), id="below-zero"
        ),
        pytest.param(
            (3, 5, 116, 97),
            np.uint16,
            np.uint8(10),
            (-7, -5, 136, 117),
            id="below-zero-unsigned-padding",
        ),
        pytest.param(
            (3, 5, 116, 97),
            int,
            np.uint8(10),
            (-7, -5, 136, 117),
            id="below-zero-python-fields-unsigned-padding",
        ),
        pytest.param(
            (3, 5, 65530, 65520),
            np.uint16,
            10,
            (-7, -5, 65550, 65540),
            id="extent-above-uint16",
        ),
        pytest.param(
            (300, 300, 300, 300),
            np.uint16,
            np.uint8(2),
            (298, 298, 304, 304),
            id="fields-above-padding-dtype",
        ),
        pytest.param(
            (300, 300, 300, 300),
            np.uint16,
            np.int8(2),
            (298, 298, 304, 304),
            id="fields-above-signed-padding-dtype",
        ),
        pytest.param(
            (3, 5, 300, 300),
            np.int16,
            np.int8(100),
            (-97, -95, 500, 500),
            id="signed-fields-doubled-padding-above-int8",
        ),
        pytest.param(
            (3, 5, 300, 300),
            np.uint16,
            np.uint8(200),
            (-197, -195, 700, 700),
            id="doubled-padding-above-uint8",
        ),
        pytest.param(
            (3, 5, 300, 300),
            np.float32,
            np.uint8(200),
            (-197, -195, 700, 700),
            id="float-fields-doubled-padding-above-uint8",
        ),
        pytest.param(
            (52, 53, 100, 110),
            np.uint8,
            -2,
            (54, 55, 96, 106),
            id="unsigned-fields-negative-padding",
        ),
    ],
)
def test_rect_pad_does_not_wrap_integers(
    fields: tuple[int, int, int, int],
    dtype: type,
    padding: int,
    expected: tuple[int, int, int, int],
) -> None:
    """Padding is exact when an edge, extent or padding leaves its integer range."""
    rect = Rect(*(dtype(value) for value in fields))

    padded = rect.pad(padding)

    assert (padded.x, padded.y, padded.width, padded.height) == expected


@pytest.mark.parametrize(
    ("dtype", "padding"),
    [
        pytest.param(np.uint8, 2, id="uint8-python-int"),
        pytest.param(np.uint8, 2.5, id="uint8-python-float"),
        pytest.param(np.uint8, np.uint8(2), id="uint8-uint8"),
        pytest.param(np.uint8, np.int8(2), id="uint8-int8"),
        pytest.param(np.uint16, np.uint8(2), id="uint16-uint8"),
        pytest.param(np.uint16, np.float16(2.5), id="uint16-float16"),
        pytest.param(np.uint32, 2, id="uint32-python-int"),
        pytest.param(np.uint64, np.int64(2), id="uint64-int64"),
        pytest.param(int, np.uint8(2), id="python-int-uint8"),
        pytest.param(int, np.int8(2), id="python-int-int8"),
        pytest.param(int, np.int32(2), id="python-int-int32"),
        pytest.param(int, np.uint64(2), id="python-int-uint64"),
        pytest.param(np.int8, np.int8(2), id="int8-int8"),
        pytest.param(np.int32, np.int8(2), id="int32-int8"),
        pytest.param(np.int32, np.uint8(2), id="int32-uint8"),
        pytest.param(np.int64, np.uint64(2), id="int64-uint64"),
        pytest.param(np.int32, np.float32(2.5), id="int32-float32"),
        pytest.param(np.float16, np.int8(2), id="float16-int8"),
        pytest.param(np.float32, np.uint8(2), id="float32-uint8"),
        pytest.param(np.float32, np.int32(2), id="float32-int32"),
        pytest.param(np.float32, np.float32(2.5), id="float32-float32"),
        pytest.param(np.float64, np.float32(2.5), id="float64-float32"),
    ],
)
def test_rect_pad_keeps_type_of_numpy_arithmetic(dtype: type, padding: Any) -> None:
    """A padded value that fits is what NumPy's own arithmetic gives."""
    # NumPy 1 doubles a small NumPy integer as `int64`, so extents are wider there.
    origin, extent = dtype(50), dtype(100)
    expected_origin, expected_extent = origin - padding, extent + 2 * padding

    padded = Rect(x=origin, y=origin, width=extent, height=extent).pad(padding)

    assert (padded.x, padded.y) == (expected_origin, expected_origin)
    assert (padded.width, padded.height) == (expected_extent, expected_extent)
    assert type(padded.x) is type(padded.y) is type(expected_origin)
    assert type(padded.width) is type(padded.height) is type(expected_extent)


@pytest.mark.parametrize(
    ("value", "padding"),
    [
        pytest.param(np.uint64(2**63), np.int64(3), id="rounded-float64"),
        pytest.param(2**60, 1, id="python-int-above-float64-precision"),
        pytest.param(np.float32(np.inf), np.float32(3), id="infinite-float32"),
    ],
)
def test_rect_pad_keeps_large_values_of_numpy_arithmetic(
    value: Any, padding: Any
) -> None:
    """A sum that is exact, correctly rounded or infinite is not replaced."""
    expected_origin, expected_extent = value - padding, value + 2 * padding

    padded = Rect(x=value, y=value, width=value, height=value).pad(padding)

    assert (padded.x, padded.height) == (expected_origin, expected_extent)
    assert type(padded.x) is type(expected_origin)
    assert type(padded.height) is type(expected_extent)


@pytest.mark.parametrize(
    ("origin", "extent", "padding", "expected"),
    [
        pytest.param(
            np.uint8(1),
            np.uint8(254),
            2,
            (np.int64(-1), np.int64(258)),
            id="python-padding",
        ),
        pytest.param(
            np.uint8(0),
            np.uint8(0),
            np.uint8(200),
            (np.int64(-200), np.int64(400)),
            id="numpy-padding",
        ),
        pytest.param(
            np.uint8(1),
            np.uint8(1),
            2**70,
            (1 - 2**70, 1 + 2**71),
            id="beyond-int64",
        ),
        pytest.param(
            0,
            300,
            np.uint8(200),
            (np.int64(-200), np.int64(700)),
            id="python-fields",
        ),
        pytest.param(
            -(2**70),
            2**70,
            np.int32(2),
            (-(2**70) - 2, 2**70 + 4),
            id="python-fields-beyond-int64",
        ),
        pytest.param(
            np.int8(-100),
            np.int8(100),
            np.int8(100),
            (np.int64(-200), np.int64(300)),
            id="signed-fields",
        ),
        pytest.param(
            np.uint8(0),
            np.uint8(0),
            np.True_,
            (np.int64(-1), np.int64(2)),
            id="boolean-padding",
        ),
        pytest.param(
            np.float16(-60000),
            np.float16(60000),
            np.float16(10000),
            (np.float64(-70000), np.float64(80000)),
            id="float16-overflow",
        ),
    ],
)
def test_rect_pad_widens_fields_outside_range_of_numpy_type(
    origin: Any, extent: Any, padding: Any, expected: tuple[Any, Any]
) -> None:
    """A value too large for its type is an int64, a Python int, or a float64."""
    padded = Rect(x=origin, y=origin, width=extent, height=extent).pad(padding)

    actual = (padded.x, padded.y, padded.width, padded.height)
    expected_origin, expected_extent = expected
    expected_fields = (*[expected_origin] * 2, *[expected_extent] * 2)
    assert actual == expected_fields
    assert tuple(map(type, actual)) == tuple(map(type, expected_fields))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int32, np.float32])
@pytest.mark.parametrize(
    "padding",
    [
        pytest.param(3, id="python-int"),
        pytest.param(np.uint8(3), id="uint8"),
        pytest.param(np.int64(3), id="int64"),
        pytest.param(np.int8(100), id="int8-doubled-above-its-range"),
    ],
)
def test_rect_pad_of_arrays_follows_numpy_arithmetic(dtype: type, padding: Any) -> None:
    """Array fields get the values and dtype of the plain expression, also wrapped."""
    values: Any = np.array([1, 50], dtype=dtype)
    with np.errstate(over="ignore"):
        expected_origin, expected_extent = values - padding, values + 2 * padding

        padded = Rect(x=values, y=values, width=values, height=values).pad(padding)

    np.testing.assert_array_equal(padded.x, expected_origin)
    np.testing.assert_array_equal(padded.height, expected_extent)
    actual_dtypes = (padded.x.dtype, padded.height.dtype)  # type: ignore[attr-defined]
    assert actual_dtypes == (expected_origin.dtype, expected_extent.dtype)


@pytest.mark.parametrize(
    ("extent", "expected"),
    [
        (np.float16(2048), 2250),
        (np.float32(16777216), 16777418),
        (np.float64(0.5), 202.5),
    ],
)
def test_rect_pad_adds_wrapped_double_padding_in_one_step(
    extent: Any, expected: float
) -> None:
    """Padding whose double exceeds its dtype is not rounded once for each side."""
    padding: Any = np.int8(101)

    padded = Rect(x=extent, y=extent, width=extent, height=extent).pad(padding)

    assert padded.width == padded.height == expected
    with np.errstate(over="ignore"):
        assert type(padded.width) is type(extent + 2 * padding)


@pytest.mark.parametrize(
    "field",
    [
        pytest.param(np.timedelta64(5, "s"), id="duration"),
        pytest.param(np.datetime64("2024-01-01T00:00:05"), id="date"),
    ],
)
def test_rect_pad_accepts_durations(field: Any) -> None:
    """Durations are not integers, so padding with one follows NumPy arithmetic."""
    padding: Any = np.timedelta64(2, "s")

    padded = Rect(x=field, y=field, width=field, height=field).pad(padding)

    assert padded.x == field - padding
    assert padded.width == field + 2 * padding


@pytest.mark.parametrize(
    ("field", "padding"),
    [
        pytest.param(np.int8(100), np.array(100, np.int8), id="int8"),
        pytest.param(np.uint8(250), np.array(200, np.uint8), id="uint8"),
        pytest.param(3.5, np.array(100, np.int8), id="python-float-field"),
    ],
)
def test_rect_pad_with_zero_dimensional_array_follows_numpy(
    field: Any, padding: Any
) -> None:
    """Padding held in an array of no dimensions is not treated as a scalar."""
    with np.errstate(over="ignore"):
        expected = (field - padding, field + 2 * padding)

        padded = Rect(x=field, y=field, width=field, height=field).pad(padding)

    assert (padded.x, padded.width) == expected
    assert (padded.y, padded.height) == expected
    assert type(padded.width) is type(expected[1])


def test_vector_center_of_zero_dimensional_arrays_follows_numpy() -> None:
    """A midpoint of arrays overflows where NumPy overflows."""
    coordinate: Any = np.array(60000, dtype=np.float16)
    point = Point(coordinate, coordinate)

    with np.errstate(over="ignore"):
        center = Vector(point, point).center

    assert center == Point(np.inf, np.inf)


@pytest.mark.parametrize(
    "compute",
    [
        pytest.param(
            lambda: Vector(*[Point(*np.full((2, 1), 3e38, np.float32))] * 2).center,
            id="center-of-float32-arrays",
        ),
        pytest.param(
            lambda: Rect(*np.full((4, 1), 3e38, np.float32)).pad(np.float32(1e38)),
            id="padded-float32-arrays",
        ),
        pytest.param(
            lambda: Rect(*np.full(4, 1.7e308)).pad(np.float64(1e308)),
            id="padded-float64-scalars",
        ),
    ],
)
def test_unrecovered_overflow_follows_numpy_error_settings(
    compute: Callable[[], object],
) -> None:
    """Overflow of arrays, and of scalars without a wider type, is still reported."""
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        compute()


@pytest.mark.parametrize(
    ("corners", "dtype", "expected_width"),
    [
        pytest.param((-100, 0, 100, 10), np.int8, np.int64(200), id="int8"),
        pytest.param((-20000, 0, 20000, 10), np.int16, np.int64(40000), id="int16"),
        pytest.param((250, 0, 200, 10), np.uint8, np.int64(-50), id="reversed-uint8"),
        pytest.param(
            (-(2**63), 0, 2**63 - 1, 10), np.int64, 2**64 - 1, id="beyond-int64"
        ),
    ],
)
def test_rect_from_xyxy_does_not_wrap_integers(
    corners: tuple[int, int, int, int], dtype: type, expected_width: Any
) -> None:
    """An extent outside the range of the corner type is exact and keeps the corners."""
    rect = Rect.from_xyxy(tuple(np.array(corners, dtype=dtype)))

    assert (rect.width, type(rect.width)) == (expected_width, type(expected_width))
    assert (rect.height, type(rect.height)) == (10, dtype)
    assert rect.as_xyxy_int_tuple() == corners


@pytest.mark.parametrize(
    ("near", "far"),
    [
        pytest.param(2**53 + 1, 2**53 + 2, id="rounded-near"),
        pytest.param(2**53 + 2, 2**53 + 3, id="rounded-far"),
        pytest.param(0, 2**53 + 1, id="nonrepresentable-extent"),
        pytest.param(-(2**63), 2**64 - 1, id="extent-beyond-int64"),
    ],
)
def test_rect_from_mixed_integer_corners_keeps_far_corner(near: int, far: int) -> None:
    """Mixed integer corners preserve the exact extent and reconstructed far edge."""
    corners = (np.int64(near), 0, np.uint64(far), 1)

    rect = Rect.from_xyxy(corners)

    assert rect.width == far - near
    assert rect.as_xyxy_int_tuple() == (near, 0, far, 1)


def test_padding_recovers_representable_scalar_extent() -> None:
    """Opposite-sign padding can cancel before a doubled term would overflow."""
    extent = np.float64(1e308)

    with np.errstate(over="raise"):
        result = _add_padding(extent, -extent, sides=2)

    assert result == -extent
    assert type(result) is np.float64


def test_rect_pad_recovers_finite_extent_from_large_integer_padding() -> None:
    """An integer padding term can fit on each side even when its double cannot."""
    extent = np.float64(1e308)
    rect = Rect(0, 0, extent, extent)

    with np.errstate(over="raise"):
        result = rect.pad(-(10**308))

    assert (result.width, result.height) == (-extent, -extent)


def test_rect_pad_of_unsigned_corners_gives_padded_corners() -> None:
    """Padding a box near the origin moves its integer corners below zero."""
    corners = np.array([3, 5, 119, 102], dtype=np.uint16)

    padded = Rect.from_xyxy(tuple(corners)).pad(np.uint8(10))

    assert padded.as_xyxy_int_tuple() == (-7, -5, 129, 112)


def test_padded_unsigned_rect_keeps_exact_integer_corners() -> None:
    """Padded fields follow NumPy promotion and preserve the exact corner."""
    origin, extent, padding = np.uint8(250), np.uint8(10), 1
    expected_origin, expected_extent = origin - padding, extent + 2 * padding

    padded = Rect(x=origin, y=origin, width=extent, height=extent).pad(padding)

    assert padded.as_xyxy_int_tuple() == (249, 249, 261, 261)
    assert type(padded.x) is type(padded.y) is type(expected_origin)
    assert type(padded.width) is type(padded.height) is type(expected_extent)


def test_unsigned_rect_keeps_exact_bottom_right() -> None:
    """The bottom-right corner can exceed the unsigned dtype of the stored fields."""
    rect = Rect(*(np.uint8(value) for value in (249, 249, 12, 12)))

    corner = rect.bottom_right

    assert corner == Point(x=261, y=261)


def test_rect_pad_preserves_numpy_float_fields() -> None:
    """Padding preserves NumPy floating-point fields."""
    rect = Rect(
        x=np.float64(3.5),
        y=np.float64(5.5),
        width=np.float64(116),
        height=np.float64(97),
    )

    padded = rect.pad(10)

    fields = (padded.x, padded.y, padded.width, padded.height)
    assert tuple(map(type, fields)) == (np.float64,) * 4
    assert fields == (-6.5, -4.5, 136.0, 117.0)


@pytest.mark.parametrize(
    ("vector", "expected_result"),
    [
        (Vector(Point(0, 0), Point(4, 6)), Point(2.0, 3.0)),
        (Vector(Point(-2.0, 3.0), Point(4.0, -5.0)), Point(1.0, -1.0)),
        pytest.param(
            Vector(Point(1e308, -1e308), Point(1e308, -1e308)),
            Point(1e308, -1e308),
            id="float-same-sign-extreme",
        ),
        pytest.param(
            Vector(Point(-1e308, 1e308), Point(1e308, -1e308)),
            Point(0.0, 0.0),
            id="float-opposite-sign-extreme",
        ),
        pytest.param(
            Vector(Point(5e-324, -5e-324), Point(5e-324, -5e-324)),
            Point(5e-324, -5e-324),
            id="float-subnormal-exact",
        ),
        pytest.param(
            Vector(Point(np.inf, -np.inf), Point(np.inf, -np.inf)),
            Point(np.inf, -np.inf),
            id="same-sign-infinities",
        ),
        pytest.param(
            Vector(
                Point(np.timedelta64(2, "s"), np.timedelta64(10, "s")),  # type: ignore[arg-type]
                Point(np.timedelta64(4, "s"), np.timedelta64(20, "s")),  # type: ignore[arg-type]
            ),
            Point(np.timedelta64(3, "s"), np.timedelta64(15, "s")),  # type: ignore[arg-type]
            id="timedelta64-preserved",
        ),
        pytest.param(
            Vector(
                Point(Fraction(1, 2), 1.0),  # type: ignore[arg-type]
                Point(1.0, Fraction(1, 2)),  # type: ignore[arg-type]
            ),
            Point(0.75, 0.75),
            id="fraction-with-float",
        ),
    ],
)
def test_vector_center(vector: Vector, expected_result: Point) -> None:
    """Compute vector center accurately across normal, extreme, and special values."""
    with np.errstate(over="raise", under="raise"):
        result = vector.center

    assert result == expected_result


@pytest.mark.parametrize(
    ("dtype", "start", "end", "expected"),
    [
        pytest.param(np.uint8, (200, 250), (200, 100), (200.0, 175.0), id="uint8"),
        pytest.param(np.int8, (100, -100), (100, -100), (100.0, -100.0), id="int8"),
        pytest.param(
            np.int16, (25000, -25000), (25000, -25000), (25000.0, -25000.0), id="int16"
        ),
        pytest.param(
            np.uint16, (50000, 60000), (50000, 40000), (50000.0, 50000.0), id="uint16"
        ),
        pytest.param(
            np.int32,
            (2_000_000_000, -2_000_000_000),
            (2_000_000_000, -2_000_000_000),
            (2_000_000_000.0, -2_000_000_000.0),
            id="int32",
        ),
        pytest.param(
            np.uint32,
            (3_000_000_000, 4_000_000_000),
            (3_000_000_000, 2_000_000_000),
            (3_000_000_000.0, 3_000_000_000.0),
            id="uint32",
        ),
        pytest.param(
            np.int64,
            (2**62, -(2**62)),
            (2**62, -(2**62)),
            (float(2**62), -float(2**62)),
            id="int64",
        ),
        pytest.param(
            np.uint64,
            (2**63 + 100, 2**63 + 200),
            (2**63 + 100, 2**63 + 200),
            (float(2**63 + 100), float(2**63 + 200)),
            id="uint64",
        ),
        pytest.param(
            np.float16,
            (49152.0, -49152.0),
            (49152.0, -49152.0),
            (49152.0, -49152.0),
            id="float16",
        ),
        pytest.param(
            np.float32, (3e38, -3e38), (3e38, -3e38), (3e38, -3e38), id="float32"
        ),
        pytest.param(
            np.float64, (1e308, -1e308), (1e308, -1e308), (1e308, -1e308), id="float64"
        ),
        pytest.param(
            np.longdouble,
            (1e308, -1e308),
            (1e308, -1e308),
            (1e308, -1e308),
            id="longdouble",
        ),
    ],
)
def test_vector_center_numpy_coordinates(
    dtype: type,
    start: tuple[int | float, int | float],
    end: tuple[int | float, int | float],
    expected: tuple[float, float],
) -> None:
    """Compute vector center without wrapping or overflowing NumPy scalars."""
    start_arr, end_arr = np.array([start, end], dtype=dtype)
    vector = Vector(Point(*start_arr), Point(*end_arr))

    with np.errstate(over="raise", under="raise"):
        result = vector.center

    if np.issubdtype(dtype, np.floating):
        assert result.x == pytest.approx(expected[0])
        assert result.y == pytest.approx(expected[1])
    else:
        assert result.x == expected[0]
        assert result.y == expected[1]
    expected_type = type((dtype(0) + dtype(0)) / 2)
    assert type(result.x) is expected_type
    assert type(result.y) is expected_type


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(np.uint8(200), 3, id="uint8-python-int"),
        pytest.param(np.int16(3), 2.5, id="int16-python-float"),
        pytest.param(np.float32(3), 2.5, id="float32-python-float"),
        pytest.param(np.float16(3), np.float32(4), id="float16-float32"),
        pytest.param(np.float32(3), np.int64(4), id="float32-int64"),
        pytest.param(np.float16(3), np.uint8(4), id="float16-uint8"),
        pytest.param(np.float16(3), np.True_, id="float16-boolean"),
        pytest.param(np.float32(np.inf), np.float32(1), id="infinite-float32"),
        pytest.param(np.inf, 1.0, id="infinite-python-float"),
        # The sum is rounded to float32, also where NumPy 1 returns a float64.
        pytest.param(np.int8(-3), np.float32(2**25), id="int8-rounded-float32"),
    ],
)
def test_vector_center_keeps_promoted_type(start: Any, end: Any) -> None:
    """A mixed midpoint keeps the type of NumPy's own arithmetic."""
    expected = (start + end) / 2

    result = Vector(Point(start, end), Point(end, start)).center

    assert result == Point(expected, expected)
    assert type(result.x) is type(result.y) is type(expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.float16])
def test_vector_center_accepts_enum_coordinate(dtype: type) -> None:
    """An integer enum without a zero member keeps the type of NumPy's arithmetic."""
    level = IntEnum("level", {"ONE": 1})
    expected_type = type((dtype(20) + level.ONE) / 2)

    result = Vector(Point(dtype(20), 0), Point(level.ONE, 0)).center

    assert type(result.x) is expected_type
    assert result == Point(10.5, 0)


@pytest.mark.parametrize("large", [300, 2**70])
def test_vector_center_accepts_integer_outside_range_of_numpy_operand(
    large: int,
) -> None:
    """A Python integer that NumPy 2 cannot convert to `uint8` still has a midpoint."""
    vector = Vector(Point(np.uint8(200), 0), Point(large, 0))

    result = vector.center

    assert result == Point((200 + large) / 2, 0)


def test_vector_center_widens_when_promoted_type_would_overflow() -> None:
    """A midpoint too large for the narrow NumPy operand is kept as float64."""
    vector = Vector(Point(np.float32(0), 0), Point(1e300, 0))

    with np.errstate(over="raise"):
        result = vector.center

    assert type(result.x) is np.float64
    assert result.x == 5e299


def test_vector_center_preserves_float64_result() -> None:
    """Preserve the NumPy scalar type for float64 center coordinates."""
    start, end = np.array([[1e308, -1e308], [1e308, -1e308]], dtype=np.float64)
    vector = Vector(Point(*start), Point(*end))

    with np.errstate(over="raise", under="raise"):
        result = vector.center

    assert isinstance(result.x, np.float64)
    assert isinstance(result.y, np.float64)
    assert result == Point(np.float64(1e308), np.float64(-1e308))


@pytest.mark.parametrize(
    "floating_type",
    [
        pytest.param(float, id="python-float"),
        pytest.param(np.float64, id="numpy-float64"),
    ],
)
def test_vector_center_preserves_large_mixed_coordinates(
    floating_type: type[float],
) -> None:
    """Compute mixed midpoints with integers outside NumPy's native integer range."""
    large = 2**64
    zero = floating_type(0)
    # NumPy 1 adds such an integer to a `float64` as Python numbers.
    expected_type = type((large + zero) / 2)
    vector = Vector(Point(large, zero), Point(zero, -large))

    result = vector.center

    assert result == Point(floating_type(2**63), floating_type(-(2**63)))
    assert type(result.x) is expected_type
    assert type(result.y) is expected_type


def test_vector_center_propagates_non_finite_coordinates() -> None:
    """Preserve NaN and infinity in the midpoint."""
    vector = Vector(Point(np.nan, 0.0), Point(1.0, np.inf))

    result = vector.center

    assert np.isnan(result.x)
    assert result.y == np.inf


def test_vector_center_preserves_mixed_numpy_float64() -> None:
    """Preserve float64 results for mixed integers and extreme floating values."""
    large_uint: Any = np.uint64(2**63 + 1)
    vector = Vector(
        Point(large_uint, np.float64(np.finfo(np.float64).max)),
        Point(np.float64(2**63), np.float64(5e-324)),
    )

    result = vector.center

    assert isinstance(result.x, np.float64)
    assert isinstance(result.y, np.float64)
    assert result.x == np.float64(2**63)
    assert result.y == np.float64(np.finfo(np.float64).max / 2)


def test_vector_center_preserves_longdouble_extreme_range() -> None:
    """Avoid overflow at the finite limits of the platform's longdouble type."""
    value = np.longdouble(np.finfo(np.longdouble).max)
    vector = Vector(Point(value, -value), Point(value, -value))

    with np.errstate(over="raise", under="raise"):
        result = vector.center

    assert isinstance(result.x, np.longdouble)
    assert result == Point(value, -value)


@pytest.mark.parametrize("other", [5e-324, np.float64(5e-324)])
@pytest.mark.parametrize("reverse", [False, True])
def test_vector_center_mixed_longdouble_subnormal(other: float, reverse: bool) -> None:
    """Keep a subnormal midpoint in the type that NumPy gives the mixed sum."""
    ld = np.longdouble(5e-324)
    a, b = (ld, other) if reverse else (other, ld)
    # This is `float64` on some platforms where `longdouble` has its precision.
    expected_type = type((a + b) / 2)
    with np.errstate(over="raise", under="raise"):
        result = Vector(Point(a, -a), Point(b, -b)).center
    assert type(result.x) is expected_type
    assert result == Point(ld, -ld)
