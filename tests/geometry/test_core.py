from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from supervision.geometry.core import Point, Position, Rect, Vector, _unbox_coordinate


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
    """Check scalar types from _cross_product and _box_integer_product."""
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


def test_rect_pad_avoids_unsigned_integer_underflow() -> None:
    """Padding unsigned coordinates near the origin produces negative coordinates."""
    coords = np.array([3, 5, 119, 102], dtype=np.uint16)

    padded = Rect.from_xyxy(tuple(coords)).pad(10)

    assert padded.as_xyxy_int_tuple() == (-7, -5, 129, 112)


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
