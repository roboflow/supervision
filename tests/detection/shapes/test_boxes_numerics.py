"""Characterize axis-aligned box arithmetic at dtype boundaries."""

from collections.abc import Callable, Iterable
from fractions import Fraction
from itertools import product
from math import inf, nan
from typing import ParamSpec, TypeVar, cast

import numpy as np
import numpy.typing as npt
import pytest
from _pytest.mark.structures import ParameterSet

from supervision.detection.overlap.iou import box_iou_batch
from supervision.detection.shapes.boxes import (
    _shrink_exactly,
    clip_boxes,
    move_boxes,
    pad_boxes,
    scale_boxes,
)

#: Integer coordinate dtypes shared across operations.
_INTEGER_DTYPES = ("int8", "uint8", "int16", "int32", "int64", "uint64")
#: Floating coordinate dtypes covered by the matrix.
_FLOAT_DTYPES = ("float16", "float32", "float64")
#: Integer boundaries available in every integer dtype.
_INTEGER_VALUES = ("min", "max", "half-minus-one", "half", "half-plus-one")
#: Non-finite coordinate values with an open numeric contract.
_NONFINITE = {"inf": inf, "neg-inf": -inf, "nan": nan}
#: Floating boundary labels, including non-finite probes.
_FLOAT_VALUES = ("max", "tiny", "negative-zero", *_NONFINITE)

#: Argument and result types shared with the operation called by the warning guard.
_P = ParamSpec("_P")
#: Return type preserved by the warning guard.
_T = TypeVar("_T")


def _call(operation: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Run the box operation without warnings from the boundary probes."""
    with np.errstate(all="ignore"):
        return operation(*args, **kwargs)


def _matrix(
    pending: set[tuple[str, str]], *, combine_half_neighbors: bool = False
) -> list[ParameterSet]:
    """Build only supported dtype and boundary pairs with an exact oracle."""
    integer_values: tuple[str, ...] = _INTEGER_VALUES
    if combine_half_neighbors:
        integer_values = ("min", "max", "half")
    wide_values = ("two-to-53-minus-one", "two-to-53-plus-one")
    return [
        pytest.param(dtype, label, id=f"{dtype}-{label}")
        for dtypes, labels in (
            (_INTEGER_DTYPES, integer_values),
            (("int64", "uint64"), wide_values),
            (_FLOAT_DTYPES, _FLOAT_VALUES),
        )
        for dtype, label in product(dtypes, labels)
        if (dtype, label) not in pending
    ]


def _pending_matrix(
    operation: str, cases: Iterable[tuple[str, str]]
) -> list[ParameterSet]:
    """Identify cases that pin behavior pending a numeric contract decision."""
    return [
        pytest.param(dtype, label, id=f"contract-pending-{operation}-{dtype}-{label}")
        for dtype, label in cases
    ]


def _value(dtype: str, label: str) -> int | float:
    """Return a boundary as a Python scalar before creating the input array."""
    if dtype in _INTEGER_DTYPES:
        limits = np.iinfo(dtype)
        half = limits.max // 2
        return {
            "min": limits.min,
            "max": limits.max,
            "half-minus-one": half - 1,
            "half": half,
            "half-plus-one": half + 1,
            "two-to-53-minus-one": 2**53 - 1,
            "two-to-53-plus-one": 2**53 + 1,
        }[label]
    limits_float = np.finfo(dtype)
    return {
        "max": float(limits_float.max),
        "tiny": float(limits_float.tiny),
        "negative-zero": -0.0,
        **_NONFINITE,
    }[label]


def _integer_result(rows: list[list[int]]) -> npt.NDArray[np.number]:
    """Convert exact integer coordinates to the documented output dtype."""
    limits = np.iinfo(np.int64)
    fits = all(limits.min <= value <= limits.max for row in rows for value in row)
    return np.asarray(rows, dtype="int64" if fits else "float64")


def _round_float(value: Fraction) -> float:
    """Convert an exact result to float, retaining the sign on overflow."""
    try:
        return float(value)
    except OverflowError:
        return -inf if value < 0 else inf


def _float_result(values: list[Fraction], dtype: str) -> npt.NDArray[np.number]:
    """Round exact coordinates to the target dtype without overflow warnings."""
    with np.errstate(all="ignore"):
        return np.array([[_round_float(value) for value in values]], dtype=dtype)


#: Float cases that characterize propagation of non-finite coordinates.
_FLOAT_NONFINITE = list(product(_FLOAT_DTYPES, _NONFINITE))
#: Padding probes whose scalar operands force object arithmetic.
_PAD_CAST_FAILURES = list(product(("float32", "float64"), ("max",)))
#: Float64 IoU probes whose spans overflow or whose area underflows.
_IOU_FLOAT64_EXTREMES = list(product(("float64",), ("max", "tiny")))
#: Largest finite float64, whose full spans overflow.
_FLOAT64_MAX = float(np.finfo(np.float64).max)
#: Largest float64 below 1, where `1 - factor` is one float step.
_BELOW_ONE = float(np.nextafter(1.0, 0.0))


def _padding(value: int | float, label: str) -> tuple[int, int]:
    """Use asymmetric padding and hit the scalar boundary at maximum coordinates."""
    return (int(value) - 1 if label == "max" else 1, 2)


def _pad_expected(
    value: int | float, padding: tuple[int, int], dtype: str
) -> npt.NDArray[np.number]:
    """Apply padding in exact arithmetic and round to the documented dtype."""
    px, py = padding
    offsets = (-px, -py, px, py)
    if isinstance(value, int):
        return _integer_result([[value + offset for offset in offsets]])
    return _float_result([Fraction(value) + offset for offset in offsets], dtype)


class TestPadBoxes:
    """Cover NumPy arrays of integers and floats, as required by the API."""

    @pytest.mark.parametrize(
        ("dtype", "label"),
        _matrix(set(_FLOAT_NONFINITE + _PAD_CAST_FAILURES) | {("float16", "max")}),
    )
    def test_pads_in_documented_dtype(self, dtype: str, label: str) -> None:
        """Pad opposite corners across coordinate and padding limits."""
        value = _value(dtype, label)
        padding = _padding(value, label)
        boxes = np.full((1, 4), value, dtype=dtype)
        expected = _pad_expected(value, padding, dtype)

        result = _call(pad_boxes, boxes, *padding)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("pad_boxes", _FLOAT_NONFINITE)
    )
    def test_propagates_nonfinite_coordinates(self, dtype: str, label: str) -> None:
        """Pin current propagation of non-finite coordinates pending a contract."""
        boxes = np.full((1, 4), _NONFINITE[label], dtype=dtype)

        result = _call(pad_boxes, boxes, 1, 2)

        assert result.dtype == boxes.dtype
        assert result.shape == boxes.shape
        np.testing.assert_array_equal(result, boxes)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("pad_boxes", [("float16", "max")])
    )
    def test_returns_infinity_for_float16_padding(self, dtype: str, label: str) -> None:
        """Pin current float16 padding overflow pending a contract."""
        value = _value(dtype, label)
        boxes = np.full((1, 4), value, dtype=dtype)
        padding = _padding(value, label)
        expected = np.array([[1, 65504, inf, 65504]], dtype=dtype)

        result = _call(pad_boxes, boxes, *padding)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("pad_boxes", _PAD_CAST_FAILURES)
    )
    def test_rejects_padding_above_uint64_range(self, dtype: str, label: str) -> None:
        """Pin the current casting error for huge integer padding pending a contract."""
        value = _value(dtype, label)
        boxes = np.full((1, 4), value, dtype=dtype)
        padding = _padding(value, label)

        with pytest.raises(TypeError, match="ufunc 'subtract' output"):
            _call(pad_boxes, boxes, *padding)

    def test_raises_beyond_float64_range(self) -> None:
        """Padding integer coordinates beyond float64 range raises OverflowError."""
        boxes = np.array([[10, 20, 30, 40]])

        with pytest.raises(OverflowError):
            pad_boxes(boxes, 10**400)

    def test_cuts_off_halfway_above_largest_float64(self) -> None:
        """The last integer that rounds to a finite float64 pads; the next raises."""
        boxes = np.array([[0, 0, 0, 0]])
        cutoff = 2**1024 - 2**970
        largest = np.finfo(np.float64).max

        result = pad_boxes(boxes, cutoff - 1)

        np.testing.assert_array_equal(result, [[-largest, -largest, largest, largest]])
        with pytest.raises(OverflowError):
            pad_boxes(boxes, cutoff)


def _move_offset(dtype: str, label: str) -> npt.NDArray[np.integer]:
    """Choose asymmetric offsets, reaching a compatible integer limit for maxima."""
    if label != "max":
        return np.array([-1, 2], dtype=np.int8)
    offset_dtype = {
        "float16": "int8",
        "float32": "int16",
        "float64": "int64",
    }.get(dtype, dtype)
    return np.array([np.iinfo(offset_dtype).max - 1, 1], dtype=offset_dtype)


def _move_expected(
    value: int | float, offset: npt.NDArray[np.integer], dtype: str
) -> npt.NDArray[np.number]:
    """Add offsets exactly and use NumPy promotion for floating coordinates."""
    dx, dy = (int(component) for component in offset)
    offsets = (dx, dy, dx, dy)
    if isinstance(value, int):
        return _integer_result([[value + component for component in offsets]])
    output_dtype = np.result_type(dtype, offset.dtype).name
    exact = [Fraction(value) + component for component in offsets]
    return _float_result(exact, output_dtype)


class TestMoveBoxes:
    """Cover both array and Python-int list coordinates accepted by translation."""

    @pytest.mark.parametrize(
        ("dtype", "label"), _matrix(set(_FLOAT_NONFINITE) | {("float16", "max")})
    )
    def test_translates_in_documented_dtype(self, dtype: str, label: str) -> None:
        """Translate at coordinate limits with signed and near-limit offsets."""
        value = _value(dtype, label)
        boxes = np.full((1, 4), value, dtype=dtype)
        offset = _move_offset(dtype, label)
        expected = _move_expected(value, offset, dtype)

        result = _call(move_boxes, boxes, offset)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    def test_accepts_python_int_list_coordinates(self) -> None:
        """Preserve list coordinates on both sides of the float64 exactness limit."""
        boxes = [[2**53 - 1, 2**53 + 1, 2**53 + 1, 2**53 + 3]]
        offset = np.array([1, -1], dtype=np.int64)
        expected = np.array([[2**53, 2**53, 2**53 + 2, 2**53 + 2]], dtype=np.int64)

        result = _call(move_boxes, cast(npt.NDArray[np.number], boxes), offset)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("move_boxes", _FLOAT_NONFINITE)
    )
    def test_propagates_nonfinite_coordinates(self, dtype: str, label: str) -> None:
        """Pin current propagation of non-finite coordinates pending a contract."""
        value = _NONFINITE[label]
        boxes = np.full((1, 4), value, dtype=dtype)
        offset = np.array([-1, 2], dtype=np.int8)
        expected = np.full((1, 4), value, dtype=np.result_type(dtype, offset.dtype))

        result = _call(move_boxes, boxes, offset)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("move_boxes", [("float16", "max")])
    )
    def test_returns_infinity_for_float16_offset(self, dtype: str, label: str) -> None:
        """Pin current float16 translation overflow pending a contract."""
        boxes = np.full((1, 4), _value(dtype, label), dtype=dtype)
        offset = _move_offset(dtype, label)
        expected = np.array([[inf, 65504, inf, 65504]], dtype=dtype)

        result = _call(move_boxes, boxes, offset)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)


def _scale_inputs(
    value: int | float, dtype: str, label: str
) -> tuple[list[int | float], float]:
    """Build an ordered box and select a factor that exercises its boundary."""
    if dtype in _FLOAT_DTYPES and label == "max":
        return [-value, 0, value, 4], 0.5
    if label == "tiny":
        return [0, 0, value, 0], float(np.finfo(dtype).max)
    if dtype in _INTEGER_DTYPES and label == "max":
        return [0, 0, value, 4], float(value - 1)
    return [min(value, 0), 0, max(value, 0), 4], 1.5


def _scale_expected(
    coords: list[int | float], factor: float, dtype: str, label: str
) -> npt.NDArray[np.number]:
    """Scale exact spans, retaining the IEEE signs when scaling zero corners."""
    if label == "negative-zero":
        return np.array([[-0.0, -1.0, 0.0, 5.0]], dtype=dtype)
    x1, y1, x2, y2 = (Fraction(value) for value in coords)
    ratio = Fraction(factor)
    x_shift = (x2 - x1) * (ratio - 1) / 2
    y_shift = (y2 - y1) * (ratio - 1) / 2
    scaled = [x1 - x_shift, y1 - y_shift, x2 + x_shift, y2 + y_shift]
    return _float_result(scaled, dtype)


class TestScaleBoxes:
    """Cover NumPy arrays of integers and floats, as required by the API."""

    @pytest.mark.parametrize(("dtype", "label"), _matrix(set(_FLOAT_NONFINITE)))
    def test_scales_in_documented_dtype(self, dtype: str, label: str) -> None:
        """Scale exact corners around their midpoint before rounding the result."""
        coords, factor = _scale_inputs(_value(dtype, label), dtype, label)
        boxes = np.array([coords], dtype=dtype)
        output_dtype = (
            "float64"
            if dtype in _INTEGER_DTYPES
            else np.result_type(boxes, factor).name
        )
        expected = _scale_expected(coords, factor, output_dtype, label)

        result = _call(scale_boxes, boxes, factor)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))

    @pytest.mark.parametrize(
        ("coords", "factor"),
        [
            pytest.param(
                [-0.9 * _FLOAT64_MAX, 0, 0.9 * _FLOAT64_MAX, 1],
                2.0**-60,
                id="factor-below-epsilon",
            ),
            pytest.param(
                [-0.9 * _FLOAT64_MAX, 0, 0.9 * _FLOAT64_MAX, 1],
                1e-300,
                id="factor-near-underflow",
            ),
            pytest.param(
                [-3 * 2.0**969, 0, _FLOAT64_MAX, 1],
                _BELOW_ONE,
                id="factor-below-one-with-small-lower-corner",
            ),
            pytest.param(
                [-_FLOAT64_MAX, 0, 3 * 2.0**969, 1],
                -_BELOW_ONE,
                id="factor-above-minus-one-with-small-upper-corner",
            ),
            pytest.param(
                [-0.3 * _FLOAT64_MAX, 0, 0.9 * _FLOAT64_MAX, 1],
                0.5,
                id="half-factor-with-corner-near-zero",
            ),
            pytest.param([-1e300, 0, 1e300, 1], 1e-300, id="finite-span-control"),
        ],
    )
    def test_shrinks_overflowing_float64_span_to_exact_corners(
        self, coords: list[float], factor: float
    ) -> None:
        """A factor below 1 in magnitude rounds each corner of a float64 span once."""
        boxes = np.array([coords], dtype=np.float64)
        expected = _scale_expected(coords, factor, "float64", label="finite")

        result = _call(scale_boxes, boxes, factor)

        np.testing.assert_array_equal(result, expected)

    def test_exact_shrink_preserves_factor_below_float64_range(self) -> None:
        """A tiny exact factor still produces representable float64 corners."""
        extent = np.array([2.0**1023])
        factor = Fraction(1, 2**1100)

        lower, upper = _shrink_exactly(-extent, extent, factor)

        np.testing.assert_array_equal(lower, [-(2.0**-77)])
        np.testing.assert_array_equal(upper, [2.0**-77])

    @pytest.mark.skipif(
        np.finfo(np.longdouble).minexp >= np.finfo(np.float64).minexp,
        reason="longdouble has no wider exponent range than float64",
    )
    def test_longdouble_factor_preserves_nonzero_width(self) -> None:
        """A longdouble factor below float64 range scales an overflowing span."""
        extent = 2.0**1023
        boxes = np.array([[-extent, 0, extent, 0]])
        factor = np.ldexp(np.longdouble(1), -1100)

        result = scale_boxes(boxes, factor)

        np.testing.assert_array_equal(result, [[-(2.0**-77), 0, 2.0**-77, 0]])

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("scale_boxes", _FLOAT_NONFINITE)
    )
    def test_propagates_nonfinite_corners(self, dtype: str, label: str) -> None:
        """Pin current infinities and NaNs from scaling pending a contract."""
        coords, factor = _scale_inputs(_NONFINITE[label], dtype, label)
        boxes = np.array([coords], dtype=dtype)
        x_corners = {
            "inf": (nan, inf),
            "neg-inf": (-inf, nan),
            "nan": (nan, nan),
        }
        lower, upper = x_corners[label]
        expected = np.array([[lower, -1, upper, 5]], dtype=dtype)

        result = _call(scale_boxes, boxes, factor)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)


def _clip_inputs(
    value: int | float, dtype: str, label: str
) -> tuple[list[int | float], tuple[int, int]]:
    """Keep clip bounds observable along both axes, including near dtype limits."""
    if dtype in _INTEGER_DTYPES and label == "half":
        half = int(value)
        return [half - 1, half, half + 1, half + 1], (half + 2, half)
    if label == "max":
        width = {"int8": 128, "uint8": 320}.get(dtype, int(value) - 1)
        height = 240 if dtype == "uint8" else 2
        return [value] * 4, (width, height)
    return [value] * 4, (3, 2)


class TestClipBoxes:
    """Cover both array and Python-int list coordinates accepted by clipping."""

    @pytest.mark.parametrize(
        ("dtype", "label"),
        _matrix(set(product(_FLOAT_DTYPES, ("nan",))), combine_half_neighbors=True),
    )
    def test_clips_in_coordinate_dtype(self, dtype: str, label: str) -> None:
        """Clamp each axis, combining three integer half-limit values in one box."""
        coords, resolution = _clip_inputs(_value(dtype, label), dtype, label)
        boxes = np.array([coords], dtype=dtype)
        bounds = zip(coords, resolution * 2, strict=True)
        expected_coords = [min(max(value, 0), bound) for value, bound in bounds]
        expected = np.array([expected_coords], dtype=dtype)
        if label == "negative-zero":
            expected[:] = np.clip(np.array([-0.0], dtype=dtype), 0, 1)

        result = _call(clip_boxes, boxes, resolution)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(np.signbit(result), np.signbit(expected))

    def test_accepts_python_int_list_coordinates(self) -> None:
        """Clip list input with the same integer width and height bounds."""
        boxes = [[-1, 0, 8, 11]]
        expected = np.array([[0, 0, 7, 9]], dtype=np.asarray(boxes).dtype)

        result = _call(clip_boxes, cast(npt.NDArray[np.number], boxes), (7, 9))

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"),
        _pending_matrix("clip_boxes", product(_FLOAT_DTYPES, ("nan",))),
    )
    def test_keeps_nan_coordinates(self, dtype: str, label: str) -> None:
        """Pin current NaN propagation during clipping pending a contract."""
        boxes = np.array([[0, 0, _NONFINITE[label], 4]], dtype=dtype)
        expected = np.array([[0, 0, nan, 2]], dtype=dtype)

        result = _call(clip_boxes, boxes, (3, 2))

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)


def _iou_boxes(value: int | float, dtype: str, label: str) -> list[list[int | float]]:
    """Keep the intersection nontrivial at tiny spans and at large origins."""
    if isinstance(value, int):
        limits = np.iinfo(dtype)
        origin = value if label == "min" else value - 3
        y1, y2 = (limits.min, limits.max) if label == "min" else (0, 2)
        return [
            [origin, y1, origin + 2, y2],
            [origin + 1, y1, origin + 3, y2],
        ]
    if label == "max":
        return [[-value, 0, value, 0.5], [0, 0, value, 0.5]]
    if label == "tiny":
        return [[0, 0, value, value], [0, 0, value / 2, value]]
    return [[value, 0, 2, 2], [1, 0, 3, 2]]


def _exact_iou(boxes: list[list[int | float]]) -> Fraction:
    """Calculate intersection and union without intermediate dtype rounding."""
    first, second = boxes
    ax1, ay1, ax2, ay2 = (Fraction(value) for value in first)
    bx1, by1, bx2, by2 = (Fraction(value) for value in second)
    width = max(Fraction(0), min(ax2, bx2) - max(ax1, bx1))
    height = max(Fraction(0), min(ay2, by2) - max(ay1, by1))
    intersection = width * height
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union


class TestBoxIouBatch:
    """Cover NumPy arrays of integers and floats, as required by the API."""

    @pytest.mark.parametrize(
        ("dtype", "label"), _matrix(set(_FLOAT_NONFINITE + _IOU_FLOAT64_EXTREMES))
    )
    def test_rounds_exact_overlap_to_float32(self, dtype: str, label: str) -> None:
        """Check nonzero overlaps across coordinate origins and span limits."""
        coords = _iou_boxes(_value(dtype, label), dtype, label)
        boxes = np.array(coords, dtype=dtype)
        expected = np.array([[float(_exact_iou(coords))]], dtype=np.float32)

        result = _call(box_iou_batch, boxes[:1], boxes[1:])

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("box_iou_batch", _FLOAT_NONFINITE)
    )
    def test_reports_zero_for_nonfinite_corners(self, dtype: str, label: str) -> None:
        """Pin current zero IoU for non-finite coordinates pending a contract."""
        value = _NONFINITE[label]
        x1, x2 = (value, 3) if label == "neg-inf" else (0, value)
        boxes = np.array([[x1, 0, x2, 2], [1, 0, 2, 2]], dtype=dtype)
        expected = np.array([[0.0]], dtype=np.float32)

        result = _call(box_iou_batch, boxes[:1], boxes[1:])

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "label"), _pending_matrix("box_iou_batch", _IOU_FLOAT64_EXTREMES)
    )
    def test_reports_zero_at_float64_span_and_area_limits(
        self, dtype: str, label: str
    ) -> None:
        """Pin current zero IoU where the exact geometric overlap is one half."""
        coords = _iou_boxes(_value(dtype, label), dtype, label)
        boxes = np.array(coords, dtype=dtype)
        expected = np.array([[0.0]], dtype=np.float32)

        result = _call(box_iou_batch, boxes[:1], boxes[1:])

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)
