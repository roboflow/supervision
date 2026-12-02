"""Characterize coordinate conversions and oriented areas at numeric limits."""

from collections.abc import Callable
from fractions import Fraction
from itertools import product
from math import inf, isfinite, nan
from typing import Any, TypeAlias, cast

import numpy as np
import numpy.typing as npt
import pytest
from _pytest.mark.structures import ParameterSet

from supervision.detection.shapes.boxes import obb_polygon_area
from supervision.detection.shapes.converters import (
    xcycwh_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_xcycarh,
    xyxy_to_xywh,
)

_Array: TypeAlias = npt.NDArray[Any]
_Dtype: TypeAlias = np.dtype[Any]
_Value: TypeAlias = int | float
_Exact: TypeAlias = int | float | Fraction
_Box: TypeAlias = tuple[_Value, _Value, _Value, _Value]
_Point: TypeAlias = tuple[_Value, _Value]
_Pin: TypeAlias = tuple[int, int, float]
_Pins: TypeAlias = dict[tuple[str, str], tuple[_Pin, ...]]

#: Integer input dtypes, including signed and unsigned boundaries.
_INTEGER_DTYPES = (np.int8, np.uint8, np.int16, np.int32, np.int64, np.uint64)
#: Floating input dtypes supported by the matrix.
_FLOAT_DTYPES = (np.float16, np.float32, np.float64)
#: Floating probes whose treatment is still open.
_NONFINITE_PROBES = ("inf", "neg-inf", "nan")
#: Finite and non-finite floating boundary probes.
_FLOAT_PROBES = ("max", "tiny", *_NONFINITE_PROBES, "neg-zero")


def _integer_values(dtype: _Dtype) -> dict[str, tuple[int, ...]]:
    """Group the three half-limit probes and omit unrepresentable integers."""
    limits = np.iinfo(dtype)
    minimum, maximum = int(limits.min), int(limits.max)
    half = maximum // 2
    cases = {
        "min": (minimum,),
        "max": (maximum,),
        "half-neighbors": (half - 1, half, half + 1),
        "exact-limit-minus-one": (2**53 - 1,),
        "exact-limit-plus-one": (2**53 + 1,),
    }
    return {
        name: values
        for name, values in cases.items()
        if all(minimum <= value <= maximum for value in values)
    }


def _float_values(dtype: _Dtype) -> dict[str, tuple[float, ...]]:
    """Return floating boundaries as Python scalars before constructing arrays."""
    limits = np.finfo(dtype)
    return {
        "max": (float(limits.max),),
        "tiny": (float(limits.tiny),),
        "inf": (inf,),
        "neg-inf": (-inf,),
        "nan": (nan,),
        "neg-zero": (-0.0,),
    }


def _cases(function: str, pins: _Pins) -> list[ParameterSet]:
    """Cross input dtypes with representable probes and label pinned outputs."""
    params = []
    integers: list[_Dtype] = [np.dtype(dtype) for dtype in _INTEGER_DTYPES]
    floats: list[_Dtype] = [np.dtype(dtype) for dtype in _FLOAT_DTYPES]
    groups: list[tuple[list[_Dtype], tuple[str, ...]]] = [
        (integers, tuple(_integer_values(np.dtype(np.int64)))),
        (floats, _FLOAT_PROBES),
    ]
    for dtypes, labels in groups:
        for dtype, name in product(dtypes, labels):
            if np.issubdtype(dtype, np.integer):
                values: tuple[_Value, ...] | None = _integer_values(dtype).get(name)
            else:
                values = _float_values(dtype).get(name)
            if values is None:
                continue
            overrides = pins.get((dtype.name, name), ())
            prefix = f"contract-pending-{function}-" if overrides else ""
            params.append(
                pytest.param(dtype, values, overrides, id=f"{prefix}{dtype}-{name}")
            )
    return params


def _float_pins(pins: dict[str, tuple[_Pin, ...]]) -> _Pins:
    """Apply the same current floating outcomes across all input precisions."""
    return {
        (np.dtype(dtype).name, name): pins[name]
        for dtype, name in product(_FLOAT_DTYPES, pins)
    }


def _call(function: Callable[[_Array], _Array], boxes: _Array) -> _Array:
    """Run the entry point with NumPy warnings suppressed for extreme inputs."""
    with np.errstate(all="ignore"):
        return function(boxes)


def _exact(value: _Value) -> _Exact:
    """Retain integers and signed zeros and recover finite floats exactly."""
    if isinstance(value, int) or value == 0.0 or not isfinite(value):
        return value
    return Fraction(value)


def _ratio(numerator: _Exact, denominator: _Exact) -> _Exact:
    """Divide finite values exactly while retaining IEEE operations on non-finites."""
    if isinstance(numerator, float) or isinstance(denominator, float):
        return numerator / denominator
    return Fraction(numerator, denominator)


def _as_float(value: _Exact) -> float:
    """Round to binary64, using signed infinity for an overflowing fraction."""
    try:
        return float(value)
    except OverflowError:
        return -inf if value < 0 else inf


def _result_dtype(dtype: _Dtype, rows: list[list[_Exact]]) -> _Dtype:
    """Select the documented dtype for integer corner and extent conversions."""
    if not np.issubdtype(dtype, np.integer):
        return dtype
    limits = np.iinfo(np.int64)
    fits = all(limits.min <= value <= limits.max for row in rows for value in row)
    return np.dtype(np.int64 if fits else np.float64)


def _expected(
    rows: list[list[_Exact]], dtype: _Dtype, pins: tuple[_Pin, ...]
) -> _Array:
    """Round the scalar oracle to output dtype and apply explicit contract pins."""
    for row, column, value in pins:
        rows[row][column] = value
    if np.issubdtype(dtype, np.integer):
        return np.asarray(rows, dtype=dtype)
    # Finite results destined for narrower dtypes are exactly representable in
    # binary64 for these input rows, so the final cast is their only rounding.
    rounded = [[_as_float(value) for value in row] for row in rows]
    with np.errstate(all="ignore"):
        return np.asarray(rounded, dtype=dtype)


def _assert_result(actual: _Array, expected: _Array) -> None:
    """Compare values, shape, dtype, and the sign of any zero result."""
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)
    zeros = expected == 0
    np.testing.assert_array_equal(
        np.signbit(actual[zeros]), np.signbit(expected[zeros])
    )


def _low_high(value: _Value, dtype: _Dtype) -> tuple[_Value, _Value]:
    """Pair a probe with its opposite where representable and with zero otherwise."""
    if np.issubdtype(dtype, np.unsignedinteger):
        return 0, value
    if np.issubdtype(dtype, np.signedinteger) and value == np.iinfo(dtype).min:
        return value, int(np.iinfo(dtype).max)
    return (-value, value) if value >= 0 else (value, -value)


def _extent_boxes(value: _Value, dtype: _Dtype) -> list[_Box]:
    """Build a point box and a box spanning the boundary in both axes."""
    low, high = _low_high(value, dtype)
    return [(value, value, value, value), (low, low, high, high)]


class TestXyxyToXywhNumerics:
    """Characterize top-left anchors and extents from NumPy box arrays."""

    @pytest.mark.parametrize(
        ("dtype", "values", "pins"),
        _cases(
            "xyxy_to_xywh",
            _float_pins(
                {
                    "max": ((1, 2, inf), (1, 3, inf)),
                    **dict.fromkeys(_NONFINITE_PROBES, ((0, 2, nan),)),
                }
            ),
        ),
    )
    def test_extreme_coordinates(
        self, dtype: _Dtype, values: tuple[_Value, ...], pins: tuple[_Pin, ...]
    ) -> None:
        """Check exact extents and pin current outputs for pending contracts."""
        boxes = [box for value in values for box in _extent_boxes(value, dtype)]
        rows = [
            [x, y, right - x, bottom - y]
            for x, y, right, bottom in (tuple(map(_exact, box)) for box in boxes)
        ]
        expected = _expected(rows, _result_dtype(dtype, rows), pins)

        actual = _call(xyxy_to_xywh, np.asarray(boxes, dtype=dtype))

        _assert_result(actual, expected)


class TestXywhToXyxyNumerics:
    """Characterize translated corners from NumPy box arrays."""

    @pytest.mark.parametrize(
        ("dtype", "values", "pins"),
        _cases(
            "xywh_to_xyxy",
            _float_pins(
                {
                    "max": ((0, 2, inf), (0, 3, inf)),
                    "inf": ((0, 2, inf),),
                    "neg-inf": ((0, 2, -inf),),
                    "nan": ((0, 2, nan),),
                }
            ),
        ),
    )
    def test_extreme_coordinates(
        self, dtype: _Dtype, values: tuple[_Value, ...], pins: tuple[_Pin, ...]
    ) -> None:
        """Check exact corner sums and pin current outputs for pending contracts."""
        offset = 1 if np.issubdtype(dtype, np.integer) else 0
        boxes = [box for v in values for box in ((v, v, v, v), (v, 0, offset, 2))]
        rows = [
            [x, y, x + width, y + height]
            for x, y, width, height in (tuple(map(_exact, box)) for box in boxes)
        ]
        expected = _expected(rows, _result_dtype(dtype, rows), pins)

        actual = _call(xywh_to_xyxy, np.asarray(boxes, dtype=dtype))

        _assert_result(actual, expected)


def _centered_corners(box: _Box) -> list[_Exact]:
    """Compute each corner from its center and exact half-extent."""
    x, y, width, height = map(_exact, box)
    half_width, half_height = _ratio(width, 2), _ratio(height, 2)
    return [x - half_width, y - half_height, x + half_width, y + half_height]


class TestXcycwhToXyxyNumerics:
    """Characterize centered corners from NumPy box arrays."""

    @pytest.mark.parametrize(
        ("dtype", "values", "pins"),
        _cases(
            "xcycwh_to_xyxy",
            _float_pins(
                {
                    "max": ((0, 2, inf), (0, 3, inf)),
                    **dict.fromkeys(_NONFINITE_PROBES, ((0, 0, nan),)),
                }
            )
            | dict.fromkeys(
                (("int64", "exact-limit-plus-one"), ("uint64", "exact-limit-plus-one")),
                ((0, 2, 3 * 2**52), (0, 3, 3 * 2**52), (1, 0, 2**53 - 2)),
            ),
        ),
    )
    def test_extreme_coordinates(
        self, dtype: _Dtype, values: tuple[_Value, ...], pins: tuple[_Pin, ...]
    ) -> None:
        """Check exact half-extents and pin current outputs for pending contracts."""
        integer_input = np.issubdtype(dtype, np.integer)
        width = 3 if integer_input else 0
        boxes = [box for v in values for box in ((v, v, v, v), (v, 0, width, 1))]
        rows = [_centered_corners(box) for box in boxes]
        output_dtype = np.dtype(np.float64) if integer_input else dtype
        expected = _expected(rows, output_dtype, pins)

        actual = _call(xcycwh_to_xyxy, np.asarray(boxes, dtype=dtype))

        _assert_result(actual, expected)


def _measurement_boxes(value: _Value, dtype: _Dtype) -> list[_Box]:
    """Add local integer spans and an asymmetric, tiny floating aspect ratio."""
    boxes = _extent_boxes(value, dtype)
    if isinstance(value, int):
        neighbor = value - 1 if value > 0 else value + 1
        boxes.append((min(value, neighbor), 0, max(value, neighbor), 2))
    elif value == np.finfo(dtype).tiny:
        boxes.append((0, 0, 3 * value, 7 * value))
    return boxes


def _measurement(box: _Box) -> list[_Exact]:
    """Calculate centers and aspect from exact coordinates and extents."""
    x, y, right, bottom = map(_exact, box)
    width, height = right - x, bottom - y
    aspect = _ratio(width, height) if height != 0 else 0
    return [_ratio(x + right, 2), _ratio(y + bottom, 2), aspect, height]


class TestXyxyToXcycarhNumerics:
    """Characterize measurement-space geometry from NumPy box arrays."""

    @pytest.mark.parametrize(
        ("dtype", "values", "pins"),
        _cases(
            "xyxy_to_xcycarh",
            _float_pins(
                {
                    "max": ((1, 0, inf), (1, 1, inf), (1, 2, nan), (1, 3, inf)),
                    "inf": ((0, 0, nan), (0, 1, nan)),
                    "neg-inf": ((0, 0, nan), (0, 1, nan)),
                    "nan": ((0, 0, nan),),
                    "neg-zero": ((0, 0, 0.0), (0, 1, 0.0)),
                }
            )
            | {
                ("float16", "tiny"): ((2, 2, 0.428466796875),),
                ("float32", "tiny"): ((2, 2, 0.4285714328289032),),
            },
        ),
    )
    def test_extreme_coordinates(
        self, dtype: _Dtype, values: tuple[_Value, ...], pins: tuple[_Pin, ...]
    ) -> None:
        """Check exact measurements and pin current outputs for pending contracts."""
        boxes = [box for value in values for box in _measurement_boxes(value, dtype)]
        rows = [_measurement(box) for box in boxes]
        expected = _expected(rows, np.dtype(np.float64), pins)

        actual = _call(xyxy_to_xcycarh, np.asarray(boxes, dtype=dtype))

        _assert_result(actual, expected)


def _rectangles(
    values: tuple[_Value, ...], dtype: _Dtype
) -> tuple[list[tuple[_Point, _Point, _Point, _Point]], list[list[_Exact]]]:
    """Build point polygons and translated rectangles with exact area oracles."""
    corners = []
    areas: list[list[_Exact]] = []
    for value in values:
        low, high = _low_high(value, dtype)
        corners.extend(
            [((value, value),) * 4, ((high, 0), (low, 0), (low, 1), (high, 1))]
        )
        width = cast(_Exact, abs(_exact(high) - _exact(low)))
        areas.extend([[0], [width]])
        if isinstance(value, int):
            neighbor = value - 1 if value > 0 else value + 1
            corners.append(
                (
                    (value, value),
                    (neighbor, value),
                    (neighbor, neighbor),
                    (value, neighbor),
                )
            )
            areas.append([1])
        elif value == np.finfo(dtype).max:
            corners.append(((0, 0), (value, 0), (value, 1), (0, 1)))
            areas.append([_exact(value)])
    return corners, areas


class TestObbPolygonAreaNumerics:
    """Characterize float64 areas from arrays and nested Python integers."""

    @pytest.mark.parametrize(
        ("dtype", "values", "pins"),
        _cases(
            "obb_polygon_area",
            _float_pins(dict.fromkeys(_NONFINITE_PROBES, ((0, 0, nan), (1, 0, nan))))
            | {("float64", "max"): ((1, 0, nan), (2, 0, inf))},
        ),
    )
    def test_extreme_coordinates(
        self, dtype: _Dtype, values: tuple[_Value, ...], pins: tuple[_Pin, ...]
    ) -> None:
        """Check exact rectangle areas and pin current outputs for pending contracts."""
        corners, areas = _rectangles(values, dtype)
        expected = _expected(areas, np.dtype(np.float64), pins)[:, 0]

        actual = _call(obb_polygon_area, np.asarray(corners, dtype=dtype))

        _assert_result(actual, expected)

    def test_python_int_list_preserves_local_area(self) -> None:
        """Nested Python integers retain unit areas at large translated origins."""
        dtype = np.dtype(np.int64)
        groups = _integer_values(dtype).values()
        values = tuple(value for group in groups for value in group)
        corners, areas = _rectangles(values, dtype)
        corner_lists = [[list(point) for point in box] for box in corners]
        expected = _expected(areas, np.dtype(np.float64), ())[:, 0]

        actual = _call(obb_polygon_area, cast(_Array, corner_lists))

        _assert_result(actual, expected)
