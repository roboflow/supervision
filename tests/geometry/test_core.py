from typing import Any

import numpy as np
import pytest

from supervision.geometry.core import Point, Position, Vector, _unbox_coordinate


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


@pytest.mark.parametrize(
    ("dtype", "points", "expected_result"),
    [
        pytest.param(
            np.uint8,
            ((100, 100), (10, 100), (10, 50)),
            4500,
            id="uint8-subtract-and-multiply-wrap",
        ),
        pytest.param(
            np.int8,
            ((100, 100), (10, 100), (10, 50)),
            4500,
            id="int8-sign-flip-wrap",
        ),
        pytest.param(
            np.int16,
            ((0, 0), (300, 0), (0, 200)),
            60000,
            id="int16-product-sign-flip",
        ),
        pytest.param(
            np.uint16,
            ((400, 100), (100, 100), (100, 200)),
            -30000,
            id="uint16-negative-displacement",
        ),
        pytest.param(
            np.int32,
            ((0, 0), (50000, 0), (0, 50000)),
            2_500_000_000,
            id="int32-product-overflow",
        ),
        pytest.param(
            np.uint32,
            ((0, 0), (70000, 0), (0, 70000)),
            4_900_000_000,
            id="uint32-product-overflow",
        ),
        pytest.param(
            np.int64,
            ((0, 0), (2**40, 0), (0, 2**40)),
            2**80,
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
            id="uint64-large-origin",
        ),
        pytest.param(
            np.float16,
            ((0, 0), (300, 0), (0, 300)),
            90000.0,
            id="float16-product-overflow",
        ),
        pytest.param(
            np.float32,
            ((0, 0), (1e20, 0), (0, 1e20)),
            1e40,
            id="float32-product-overflow",
        ),
    ],
)
def test_vector_cross_product_numpy_coordinates(
    dtype: type,
    points: tuple[tuple[int | float, int | float], ...],
    expected_result: int | float,
) -> None:
    """Compute cross product without wrapping or overflowing NumPy scalars."""
    start, end, point = np.array(points, dtype=dtype)
    vector = Vector(Point(*start), Point(*end))

    with np.errstate(over="raise"):
        result = vector.cross_product(Point(*point))

    if np.issubdtype(dtype, np.floating):
        assert result == pytest.approx(expected_result)
    else:
        assert result == expected_result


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
    vector = Vector(Point(large, zero), Point(zero, -large))

    result = vector.center

    assert result == Point(floating_type(2**63), floating_type(-(2**63)))
    assert type(result.x) is floating_type
    assert type(result.y) is floating_type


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
    """Promote mixed float/float64 and longdouble operands before halving."""
    ld = np.longdouble(5e-324)
    a, b = (ld, other) if reverse else (other, ld)
    with np.errstate(over="raise", under="raise"):
        result = Vector(Point(a, -a), Point(b, -b)).center
    assert isinstance(result.x, np.longdouble)
    assert result == Point(ld, -ld)
