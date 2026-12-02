"""Tests for the shared row-index predicates."""

import numpy as np
import pytest

from supervision.detection.shapes._typing import _is_bool_list, _is_scalar_row_index


class TestIsScalarRowIndex:
    """Distinguish integer scalar indices from masks and collections."""

    @pytest.mark.parametrize(
        "index",
        [
            1,
            -1,
            True,
            pytest.param(np.int64(1), id="numpy-signed-scalar"),
            pytest.param(np.uint8(1), id="numpy-unsigned-scalar"),
            pytest.param(np.array(1), id="zero-dimensional-integer-array"),
        ],
    )
    def test_accepts_integer_scalars(self, index: object) -> None:
        """Recognize integer scalars and zero-dimensional integer arrays."""
        result = _is_scalar_row_index(index)

        assert result is True

    @pytest.mark.parametrize(
        "index",
        [
            pytest.param(np.bool_(True), id="numpy-bool-scalar"),
            pytest.param(np.array(True), id="zero-dimensional-bool-array"),
            pytest.param(np.array([1]), id="one-dimensional-integer-array"),
            pytest.param([1], id="integer-list"),
            pytest.param([True], id="boolean-list"),
            pytest.param([np.bool_(True)], id="numpy-boolean-list"),
            pytest.param([True, 1], id="mixed-list"),
            pytest.param([], id="empty-list"),
            pytest.param(slice(None), id="slice"),
            pytest.param((1,), id="tuple"),
            None,
        ],
    )
    def test_rejects_other_index_forms(self, index: object) -> None:
        """Keep masks, collections, and other selectors out of the scalar path."""
        result = _is_scalar_row_index(index)

        assert result is False


class TestIsBoolList:
    """Recognize non-empty lists made entirely of Boolean values."""

    @pytest.mark.parametrize(
        "index",
        [
            pytest.param([True, False], id="python-booleans"),
            pytest.param([np.bool_(True), np.bool_(False)], id="numpy-booleans"),
            pytest.param([True, np.bool_(False)], id="python-and-numpy-booleans"),
        ],
    )
    def test_accepts_boolean_lists(self, index: object) -> None:
        """Accept Python and NumPy booleans in any combination."""
        result = _is_bool_list(index)

        assert result is True

    @pytest.mark.parametrize(
        "index",
        [
            True,
            pytest.param(np.bool_(True), id="numpy-bool-scalar"),
            pytest.param(np.int64(1), id="numpy-signed-scalar"),
            pytest.param(np.uint8(1), id="numpy-unsigned-scalar"),
            pytest.param(np.array(1), id="zero-dimensional-integer-array"),
            pytest.param(np.array([1]), id="one-dimensional-integer-array"),
            pytest.param(np.array(True), id="zero-dimensional-bool-array"),
            pytest.param(np.array([True]), id="one-dimensional-bool-array"),
            pytest.param([1], id="integer-list"),
            pytest.param([True, 1], id="mixed-list"),
            pytest.param([], id="empty-list"),
            pytest.param(slice(None), id="slice"),
            pytest.param((True,), id="boolean-tuple"),
            None,
        ],
    )
    def test_requires_nonempty_boolean_list(self, index: object) -> None:
        """Require a list with at least one item and only Boolean values."""
        result = _is_bool_list(index)

        assert result is False
