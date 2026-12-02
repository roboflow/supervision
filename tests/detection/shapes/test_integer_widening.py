"""Verify exact integer coordinate widening and final output dtype selection."""

import numpy as np
import pytest

from supervision.detection.shapes.boxes import (
    _exact_integers_to_array,
    _widen_integer_coordinates,
)

#: Signed 64-bit headroom for a sum or difference of two integers.
_HALF_LIMIT = (1 << 62) - 1
#: Inclusive signed 64-bit bounds.
_INT64_BOUNDS = (-(1 << 63), (1 << 63) - 1)


class TestWidenIntegerCoordinates:
    """Cover the operand bounds for exact int64 arithmetic."""

    @pytest.mark.parametrize(
        "dtype", ["int8", "uint8", "int16", "int32", "int64", "uint64"]
    )
    def test_widens_small_coordinates_to_int64(self, dtype: str) -> None:
        """Small positive coordinates fit from every supported integer dtype."""
        values = np.array([[2, 7]], dtype=dtype)
        expected = np.array([[2, 7]], dtype="int64")

        result = _widen_integer_coordinates(values)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("coordinate", "dtype", "output_dtype"),
        [
            pytest.param(-_HALF_LIMIT, "int64", "int64", id="signed-lower-bound"),
            pytest.param(_HALF_LIMIT, "int64", "int64", id="signed-upper-bound"),
            pytest.param(_HALF_LIMIT, "uint64", "int64", id="unsigned-upper-bound"),
            pytest.param(-_HALF_LIMIT - 1, "int64", "object", id="below-lower-bound"),
            pytest.param(_HALF_LIMIT + 1, "int64", "object", id="above-upper-bound"),
            pytest.param(_HALF_LIMIT + 1, "uint64", "object", id="unsigned-outside"),
            pytest.param((1 << 64) - 1, "uint64", "object", id="unsigned-maximum"),
        ],
    )
    def test_selects_arithmetic_dtype_at_coordinate_bounds(
        self, coordinate: int, dtype: str, output_dtype: str
    ) -> None:
        """Crossing either headroom bound requires an exact Python integer."""
        values = np.array([[0, coordinate]], dtype=dtype)
        expected = np.array([[0, coordinate]], dtype=output_dtype)

        result = _widen_integer_coordinates(values)

        assert result.dtype == expected.dtype
        assert isinstance(result[0, 1], type(expected[0, 1]))
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("offsets", "output_dtype"),
        [
            pytest.param((-_HALF_LIMIT, _HALF_LIMIT), "int64", id="both-offsets-fit"),
            pytest.param((0, _HALF_LIMIT + 1), "object", id="second-offset-too-high"),
            pytest.param((-_HALF_LIMIT - 1, 0), "object", id="first-offset-too-low"),
        ],
    )
    def test_selects_arithmetic_dtype_at_offset_bounds(
        self, offsets: tuple[int, int], output_dtype: str
    ) -> None:
        """Every offset must fit even when the coordinates have ample headroom."""
        values = np.array([[2, 7]], dtype="uint8")
        expected = np.array([[2, 7]], dtype=output_dtype)

        result = _widen_integer_coordinates(values, *offsets)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("offset", "output_dtype"),
        [
            pytest.param(0, "int64", id="empty-with-small-offset"),
            pytest.param(_HALF_LIMIT + 1, "object", id="empty-with-large-offset"),
        ],
    )
    def test_empty_coordinates_keep_shape_and_follow_offset_bound(
        self, offset: int, output_dtype: str
    ) -> None:
        """An empty batch preserves its shape and still checks scalar offsets."""
        values = np.empty((0, 4), dtype="uint64")
        expected = np.empty((0, 4), dtype=output_dtype)

        result = _widen_integer_coordinates(values, offset)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)


class TestExactIntegersToArray:
    """Cover exact integer outputs and the float64 overflow fallback."""

    @pytest.mark.parametrize("dtype", ["int64", "object"])
    def test_keeps_int64_bounds_and_values_beyond_float_precision(
        self, dtype: str
    ) -> None:
        """All in-range integers stay exact even above float64's exact range."""
        coordinates = [[_INT64_BOUNDS[0], (1 << 53) + 1, _INT64_BOUNDS[1]]]
        values = np.array(coordinates, dtype=dtype)
        expected = np.array(coordinates, dtype="int64")

        result = _exact_integers_to_array(values)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("overflow", [_INT64_BOUNDS[0] - 1, _INT64_BOUNDS[1] + 1])
    def test_out_of_range_value_converts_the_whole_array_to_float64(
        self, overflow: int
    ) -> None:
        """Overflow on either side rounds all results to float64 once."""
        values = np.array([[overflow, (1 << 53) + 1]], dtype="object")
        expected = np.array([[float(overflow), float(1 << 53)]], dtype="float64")

        result = _exact_integers_to_array(values)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)

    def test_exact_scalar_overflow_returns_a_zero_dimensional_array(self) -> None:
        """A scalar sum outside int64 still returns an array with float64 dtype."""
        value = _INT64_BOUNDS[1] + 1

        result = _exact_integers_to_array(value)

        assert result.shape == ()
        assert result.dtype == np.dtype("float64")
        assert result.item() == float(value)

    def test_empty_exact_result_uses_int64(self) -> None:
        """An empty result needs no overflow fallback and keeps its shape."""
        values = np.empty((0, 4), dtype="object")
        expected = np.empty((0, 4), dtype="int64")

        result = _exact_integers_to_array(values)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)
