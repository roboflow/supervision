import dataclasses
import tracemalloc
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from typing import Any, cast

import numpy as np
import pytest

from supervision import Detections, KeyPoints
from supervision.detection._data import (
    array_equal_or_none,
    get_data_item,
    is_metadata_equal,
    merge_data,
    merge_metadata,
    merge_metadata_lenient,
    metadata_values_equal,
    set_data_item,
    stack_optional,
)


@pytest.mark.parametrize(
    ("data_list", "expected_result", "exception"),
    [
        (
            [],
            {},
            DoesNotRaise(),
        ),  # empty data list
        (
            [{}],
            {},
            DoesNotRaise(),
        ),  # single empty data dict
        (
            [{}, {}],
            {},
            DoesNotRaise(),
        ),  # two empty data dicts
        (
            [
                {"test_1": []},
            ],
            {"test_1": []},
            DoesNotRaise(),
        ),  # single data dict with a single field name and empty list values
        (
            [
                {"test_1": []},
                {"test_1": []},
            ],
            {"test_1": []},
            DoesNotRaise(),
        ),  # two data dicts with the same field name and empty list values
        (
            [
                {"test_1": np.array([])},
            ],
            {"test_1": np.array([])},
            DoesNotRaise(),
        ),  # single data dict with a single field name and empty np.array values
        (
            [
                {"test_1": np.array([])},
                {"test_1": np.array([])},
            ],
            {"test_1": np.array([])},
            DoesNotRaise(),
        ),  # two data dicts with the same field name and empty np.array values
        (
            [
                {"test_1": [1, 2, 3]},
            ],
            {"test_1": [1, 2, 3]},
            DoesNotRaise(),
        ),  # single data dict with a single field name and list values
        (
            [
                {"test_1": []},
                {"test_1": [3, 2, 1]},
            ],
            {"test_1": [3, 2, 1]},
            DoesNotRaise(),
        ),  # two data dicts with the same field name; one of with empty list as value
        (
            [
                {"test_1": [1, 2, 3]},
                {"test_1": [3, 2, 1]},
            ],
            {"test_1": [1, 2, 3, 3, 2, 1]},
            DoesNotRaise(),
        ),  # two data dicts with the same field name and list values
        (
            [
                {"test_1": [1, 2, 3]},
                {"test_1": [3, 2, 1]},
                {"test_1": [1, 2, 3]},
            ],
            {"test_1": [1, 2, 3, 3, 2, 1, 1, 2, 3]},
            DoesNotRaise(),
        ),  # three data dicts with the same field name and list values
        (
            [
                {"test_1": [1, 2, 3]},
                {"test_2": [3, 2, 1]},
            ],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),  # two data dicts with different field names
        (
            [
                {"test_1": np.array([1, 2, 3])},
                {"test_1": np.array([3, 2, 1])},
            ],
            {"test_1": np.array([1, 2, 3, 3, 2, 1])},
            DoesNotRaise(),
        ),  # two data dicts with the same field name and np.array values as 1D arrays
        (
            [
                {"test_1": np.array([[1, 2, 3]])},
                {"test_1": np.array([[3, 2, 1]])},
            ],
            {"test_1": np.array([[1, 2, 3], [3, 2, 1]])},
            DoesNotRaise(),
        ),  # two data dicts with the same field name and np.array values as 2D arrays
        (
            [
                {"test_1": np.array([1, 2, 3]), "test_2": np.array(["a", "b", "c"])},
                {"test_1": np.array([3, 2, 1]), "test_2": np.array(["c", "b", "a"])},
            ],
            {
                "test_1": np.array([1, 2, 3, 3, 2, 1]),
                "test_2": np.array(["a", "b", "c", "c", "b", "a"]),
            },
            DoesNotRaise(),
        ),  # two data dicts with the same field names and np.array values
        (
            [
                {"test_1": [1, 2, 3], "test_2": np.array(["a", "b", "c"])},
                {"test_1": [3, 2, 1], "test_2": np.array(["c", "b", "a"])},
            ],
            {
                "test_1": [1, 2, 3, 3, 2, 1],
                "test_2": np.array(["a", "b", "c", "c", "b", "a"]),
            },
            DoesNotRaise(),
        ),  # two data dicts with the same field names and mixed values
        (
            [
                {"test_1": np.array([1, 2, 3])},
                {"test_1": np.array([[3, 2, 1]])},
            ],
            None,
            pytest.raises(ValueError, match="same number of dimensions"),
        ),  # two data dicts with the same field name and 1D and 2D arrays values
        (
            [
                {"test_1": np.array([1, 2, 3]), "test_2": np.array(["a", "b"])},
                {"test_1": np.array([3, 2, 1]), "test_2": np.array(["c", "b", "a"])},
            ],
            None,
            pytest.raises(ValueError, match="equal length"),
        ),  # two data dicts with the same field name and different length arrays values
        (
            [{}, {"test_1": [1, 2, 3]}],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),  # two data dicts; one empty and one non-empty dict
        (
            [{"test_1": [], "test_2": []}, {"test_1": [1, 2, 3], "test_2": [1, 2, 3]}],
            {"test_1": [1, 2, 3], "test_2": [1, 2, 3]},
            DoesNotRaise(),
        ),  # two data dicts; one empty and one non-empty dict; same keys
        (
            [{"test_1": []}, {"test_1": [1, 2, 3], "test_2": [4, 5, 6]}],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),  # two data dicts; one empty and one non-empty dict; different keys
        (
            [
                {
                    "test_1": [1, 2, 3],
                    "test_2": [4, 5, 6],
                    "test_3": [7, 8, 9],
                },
                {"test_1": [1, 2, 3], "test_2": [4, 5, 6]},
            ],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),  # two data dicts; one with three keys, one with two keys
        (
            [
                {"test_1": [1, 2, 3]},
                {"test_1": [1, 2, 3], "test_2": [1, 2, 3]},
            ],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),  # some keys missing in one dict
        (
            [
                {"test_1": [1, 2, 3], "test_2": ["a", "b"]},
                {"test_1": [4, 5], "test_2": ["c", "d", "e"]},
            ],
            None,
            pytest.raises(ValueError, match="equal length"),
        ),  # different value lengths for the same key
    ],
)
def test_merge_data(
    data_list: list[dict[str, Any]],
    expected_result: dict[str, Any] | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = merge_data(data_list=data_list)
        if expected_result is None:
            pytest.fail(f"Expected an error, but got result {result}")

        for key in result:
            if isinstance(result[key], np.ndarray):
                assert np.array_equal(result[key], expected_result[key]), (
                    f"Mismatch in arrays for key {key}"
                )
            else:
                assert result[key] == expected_result[key], (
                    f"Mismatch in non-array data for key {key}"
                )


def test_merge_data_mixed_array_rows_do_not_alias_input() -> None:
    """Mixed metadata merge keeps array rows independent of the source."""
    source = np.array([[4], [5]])

    merged = merge_data([{"tags": [[1], [2, 3]]}, {"tags": source}])
    merged["tags"][2][0] = 42

    np.testing.assert_array_equal(source, [[4], [5]])


@pytest.mark.parametrize(
    ("data", "index", "expected_result", "exception"),
    [
        ({}, 0, {}, DoesNotRaise()),  # empty data dict
        (
            {
                "test_1": [1, 2, 3],
            },
            0,
            {
                "test_1": [1],
            },
            DoesNotRaise(),
        ),  # data dict with a single list field and integer index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            0,
            {
                "test_1": np.array([1]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and integer index
        (
            {
                "test_1": [1, 2, 3],
            },
            slice(0, 2),
            {
                "test_1": [1, 2],
            },
            DoesNotRaise(),
        ),  # data dict with a single list field and slice index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            slice(0, 2),
            {
                "test_1": np.array([1, 2]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and slice index
        (
            {
                "test_1": [1, 2, 3],
            },
            -1,
            {
                "test_1": [3],
            },
            DoesNotRaise(),
        ),  # data dict with a single list field and negative integer index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            -1,
            {
                "test_1": np.array([3]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and negative integer index
        (
            {
                "test_1": [1, 2, 3],
            },
            [0, 2],
            {
                "test_1": [1, 3],
            },
            DoesNotRaise(),
        ),  # data dict with a single list field and integer list index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            [0, 2],
            {
                "test_1": np.array([1, 3]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and integer list index
        (
            {
                "test_1": [1, 2, 3],
            },
            np.array([0, 2]),
            {
                "test_1": [1, 3],
            },
            DoesNotRaise(),
        ),  # data dict with a single list field and integer np.array index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            np.array([0, 2]),
            {
                "test_1": np.array([1, 3]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and integer np.array index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            np.array([True, True, True]),
            {
                "test_1": np.array([1, 2, 3]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and all-true bool np.array index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            np.array([False, False, False]),
            {
                "test_1": np.array([]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and all-false bool np.array index
        (
            {
                "test_1": np.array([1, 2, 3]),
            },
            np.array([False, True, False]),
            {
                "test_1": np.array([2]),
            },
            DoesNotRaise(),
        ),  # data dict with a single np.array field and mixed bool np.array index
        (
            {"test_1": np.array([1, 2, 3]), "test_2": ["a", "b", "c"]},
            0,
            {"test_1": np.array([1]), "test_2": ["a"]},
            DoesNotRaise(),
        ),  # data dict with two fields and integer index
        (
            {"test_1": np.array([1, 2, 3]), "test_2": ["a", "b", "c"]},
            -1,
            {"test_1": np.array([3]), "test_2": ["c"]},
            DoesNotRaise(),
        ),  # data dict with two fields and negative integer index
        (
            {"test_1": np.array([1, 2, 3]), "test_2": ["a", "b", "c"]},
            np.array([False, True, False]),
            {"test_1": np.array([2]), "test_2": ["b"]},
            DoesNotRaise(),
        ),  # data dict with two fields and mixed bool np.array index
    ],
)
def test_get_data_item(
    data: dict[str, Any],
    index: Any,
    expected_result: dict[str, Any] | None,
    exception: AbstractContextManager[object],
) -> None:
    """Data dict fields are sliced consistently for every supported index type."""
    with exception:
        result = get_data_item(data=data, index=index)
        assert expected_result is not None
        for key in result:
            if isinstance(result[key], np.ndarray):
                assert np.array_equal(result[key], expected_result[key]), (
                    f"Mismatch in arrays for key {key}"
                )
            else:
                assert result[key] == expected_result[key], (
                    f"Mismatch in non-array data for key {key}"
                )


class TestGetDataItemListSelection:
    def test_small_integer_selection_uses_bounded_memory(self) -> None:
        """Selecting a few list rows avoids allocation for unselected rows."""
        values = list(range(100_000))
        data: dict[str, Any] = {"label": values}
        tracemalloc.start()
        try:
            result = get_data_item(data, [0, -1, 0])
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        assert result == {"label": [0, 99_999, 0]}
        # A full int64 positions array requires 800 KB for this real input.
        assert peak_bytes < 64_000

    @pytest.mark.parametrize(
        ("index", "expected"),
        [
            pytest.param([True, False, True], [0, 2], id="mixed-mask"),
            pytest.param([True, True, True], [0, 1, 2], id="all-true-mask"),
            pytest.param([False, False, False], [], id="all-false-mask"),
            pytest.param([np.True_, np.False_, np.True_], [0, 2], id="numpy-bools"),
            pytest.param([2, -3, 2], [2, 0, 2], id="reordered-repeated-integers"),
            pytest.param([np.True_, 0], [1, 0], id="mixed-bool-integer"),
            pytest.param([], [], id="empty-index"),
        ],
    )
    def test_matches_numpy_rows(
        self, index: list[int | bool | np.bool_], expected: list[int]
    ) -> None:
        """Python-list metadata follows NumPy mask and positional semantics."""
        data: dict[str, Any] = {"label": [0, 1, 2], "score": np.arange(3)}

        result = get_data_item(data, cast(list[int], index))

        assert result["label"] == expected
        np.testing.assert_array_equal(result["score"], expected)

    @pytest.mark.parametrize(
        "index",
        [
            pytest.param([3], id="past-end"),
            pytest.param([-4], id="before-start"),
            pytest.param([True, False], id="short-mask"),
        ],
    )
    def test_rejects_out_of_bounds_rows(self, index: list[int | bool]) -> None:
        """Invalid positions and mask lengths remain indexing errors."""
        data: dict[str, Any] = {"label": [0, 1, 2]}

        with pytest.raises(IndexError):
            get_data_item(data, index)


@pytest.mark.parametrize(
    ("metadata_list", "expected_result", "exception"),
    [
        # Identical metadata with a single key
        ([{"key1": "value1"}, {"key1": "value1"}], {"key1": "value1"}, DoesNotRaise()),
        # Identical metadata with multiple keys
        (
            [
                {"key1": "value1", "key2": "value2"},
                {"key1": "value1", "key2": "value2"},
            ],
            {"key1": "value1", "key2": "value2"},
            DoesNotRaise(),
        ),
        # Conflicting values for the same key
        (
            [{"key1": "value1"}, {"key1": "value2"}],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1'\\."),
        ),
        # Different sets of keys across dictionaries
        (
            [{"key1": "value1"}, {"key2": "value2"}],
            None,
            pytest.raises(ValueError, match="same keys to merge"),
        ),
        # Empty metadata list
        ([], {}, DoesNotRaise()),
        # Empty metadata dictionaries
        ([{}, {}], {}, DoesNotRaise()),
        # Different declaration order for keys
        (
            [
                {"key1": "value1", "key2": "value2"},
                {"key2": "value2", "key1": "value1"},
            ],
            {"key1": "value1", "key2": "value2"},
            DoesNotRaise(),
        ),
        # Nested metadata dictionaries
        (
            [{"key1": {"sub_key": "sub_value"}}, {"key1": {"sub_key": "sub_value"}}],
            {"key1": {"sub_key": "sub_value"}},
            DoesNotRaise(),
        ),
        # Large metadata dictionaries with many keys
        (
            [
                {f"key{i}": f"value{i}" for i in range(100)},
                {f"key{i}": f"value{i}" for i in range(100)},
            ],
            {f"key{i}": f"value{i}" for i in range(100)},
            DoesNotRaise(),
        ),
        # Mixed types in list metadata values
        (
            [{"key1": ["value1", 2, True]}, {"key1": ["value1", 2, True]}],
            {"key1": ["value1", 2, True]},
            DoesNotRaise(),
        ),
        # Identical lists across metadata dictionaries
        (
            [{"key1": [1, 2, 3]}, {"key1": [1, 2, 3]}],
            {"key1": [1, 2, 3]},
            DoesNotRaise(),
        ),
        # Identical numpy arrays across metadata dictionaries
        (
            [{"key1": np.array([1, 2, 3])}, {"key1": np.array([1, 2, 3])}],
            {"key1": np.array([1, 2, 3])},
            DoesNotRaise(),
        ),
        # Identical numpy arrays across metadata dictionaries, different datatype
        (
            [
                {"key1": np.array([1, 2, 3], dtype=np.int32)},
                {"key1": np.array([1, 2, 3], dtype=np.int64)},
            ],
            {"key1": np.array([1, 2, 3])},
            DoesNotRaise(),
        ),
        # Conflicting lists for the same key
        (
            [{"key1": [1, 2, 3]}, {"key1": [4, 5, 6]}],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1'\\."),
        ),
        # Conflicting numpy arrays for the same key
        (
            [{"key1": np.array([1, 2, 3])}, {"key1": np.array([4, 5, 6])}],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1':"),
        ),
        # Mixed data types: list and numpy array for the same key
        (
            [{"key1": [1, 2, 3]}, {"key1": np.array([1, 2, 3])}],
            None,
            pytest.raises(
                ValueError,
                match=(
                    r"Conflicting metadata for key: 'key1': "
                    r"(?:<class 'list'>, <class 'numpy\.ndarray'>|"
                    r"<class 'numpy\.ndarray'>, <class 'list'>)\."
                ),
            ),
        ),
        # Empty lists and numpy arrays for the same key
        (
            [{"key1": []}, {"key1": np.array([])}],
            None,
            pytest.raises(
                ValueError,
                match=(
                    r"Conflicting metadata for key: 'key1': "
                    r"(?:<class 'list'>, <class 'numpy\.ndarray'>|"
                    r"<class 'numpy\.ndarray'>, <class 'list'>)\."
                ),
            ),
        ),
        # Identical multi-dimensional lists across metadata dictionaries
        (
            [{"key1": [[1, 2], [3, 4]]}, {"key1": [[1, 2], [3, 4]]}],
            {"key1": [[1, 2], [3, 4]]},
            DoesNotRaise(),
        ),
        # Identical multi-dimensional numpy arrays across metadata dictionaries
        (
            [
                {"key1": np.arange(4).reshape(2, 2)},
                {"key1": np.arange(4).reshape(2, 2)},
            ],
            {"key1": np.arange(4).reshape(2, 2)},
            DoesNotRaise(),
        ),
        # Conflicting multi-dimensional lists for the same key
        (
            [{"key1": [[1, 2], [3, 4]]}, {"key1": [[5, 6], [7, 8]]}],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1'\\."),
        ),
        # Conflicting multi-dimensional numpy arrays for the same key
        (
            [
                {"key1": np.arange(4).reshape(2, 2)},
                {"key1": np.arange(4, 8).reshape(2, 2)},
            ],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1':"),
        ),
        # Mixed types with multi-dimensional list and array for the same key
        (
            [{"key1": [[1, 2], [3, 4]]}, {"key1": np.arange(4).reshape(2, 2)}],
            None,
            pytest.raises(
                ValueError,
                match=(
                    r"Conflicting metadata for key: 'key1': "
                    r"(?:<class 'list'>, <class 'numpy\.ndarray'>|"
                    r"<class 'numpy\.ndarray'>, <class 'list'>)\."
                ),
            ),
        ),
        # Identical higher-dimensional (3D) numpy arrays across
        # metadata dictionaries
        (
            [
                {"key1": np.arange(8).reshape(2, 2, 2)},
                {"key1": np.arange(8).reshape(2, 2, 2)},
            ],
            {"key1": np.arange(8).reshape(2, 2, 2)},
            DoesNotRaise(),
        ),
        # Differently-shaped higher-dimensional (3D) numpy arrays
        # across metadata dictionaries
        (
            [
                {"key1": np.arange(8).reshape(2, 2, 2)},
                {"key1": np.arange(8).reshape(4, 1, 2)},
            ],
            None,
            pytest.raises(ValueError, match="Conflicting metadata for key: 'key1':"),
        ),
    ],
)
def test_merge_metadata(
    metadata_list: list[dict[str, Any]],
    expected_result: dict[str, Any] | None,
    exception: AbstractContextManager[object],
) -> None:
    """Metadata dicts merge when values agree and raise on conflicting values."""
    with exception:
        result = merge_metadata(metadata_list)
        assert expected_result is not None, (
            f"Expected an error, but got a result {result}"
        )
        for key, value in result.items():
            assert key in expected_result
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, expected_result[key])
            else:
                assert value == expected_result[key]


class _RaisesOnCompare:
    """Object whose equality comparison raises, mimicking strict third-party types."""

    def __init__(self, error: type[Exception] = TypeError) -> None:
        """Remember the exception type that every comparison raises."""
        self._error = error

    def __eq__(self, other: object) -> bool:
        """Always raise the configured error instead of returning a verdict."""
        raise self._error("comparison is not supported")


@pytest.mark.parametrize(
    ("value_a", "value_b", "expected"),
    [
        pytest.param(
            np.array([1, 2, 3]), np.array([1, 2, 3]), True, id="ndarray-equal"
        ),
        pytest.param(
            np.array([1, 2, 3]), np.array([4, 5, 6]), False, id="ndarray-differing"
        ),
        pytest.param(np.array([1, 2]), [1, 2], False, id="ndarray-vs-list-asymmetric"),
        pytest.param([1, 2], np.array([1, 2]), False, id="list-vs-ndarray-asymmetric"),
        pytest.param(
            np.array([1.0, np.nan, 3.0]),
            np.array([1.0, np.nan, 3.0]),
            True,
            id="float-ndarray-with-nan-equal",
        ),
        pytest.param(
            np.array([1.0, np.nan]),
            np.array([1.0, 2.0]),
            False,
            id="float-ndarray-nan-vs-value",
        ),
        pytest.param(
            np.array(["a", "b"]),
            np.array(["a", "b"]),
            True,
            id="non-float-dtype-equal",
        ),
        pytest.param(
            [np.array([1, 2])],
            [np.array([1, 2])],
            False,
            id="list-of-ndarray-ambiguous",
        ),
        pytest.param(
            {"k": np.array([1, 2])},
            {"k": np.array([1, 2])},
            False,
            id="dict-of-ndarray-ambiguous",
        ),
        pytest.param(
            (np.array([1, 2]),),
            (np.array([1, 2]),),
            False,
            id="tuple-of-ndarray-ambiguous",
        ),
        pytest.param(
            _RaisesOnCompare(), "anything", False, id="comparison-raises-typeerror"
        ),
        pytest.param(
            _RaisesOnCompare(RuntimeError),
            "anything",
            False,
            id="comparison-raises-runtimeerror",
        ),
        pytest.param("source.png", "source.png", True, id="scalar-equal"),
        pytest.param("source.png", "other.png", False, id="scalar-differing"),
    ],
)
def test_metadata_values_equal_returns_verdict_without_raising(
    value_a: Any, value_b: Any, expected: bool
) -> None:
    """Return a boolean verdict even on TypeError, ValueError or RuntimeError."""
    assert metadata_values_equal(value_a, value_b) is expected


@pytest.mark.parametrize(
    ("metadata_a", "metadata_b", "expected"),
    [
        # List value compared against array value returns False, never raises.
        pytest.param(
            {"key1": [1, 2]},
            {"key1": np.array([1, 2])},
            False,
            id="mixed-list-and-ndarray-unequal",
        ),
        pytest.param(
            {"calib": np.array([1.0, np.nan, 3.0])},
            {"calib": np.array([1.0, np.nan, 3.0])},
            True,
            id="identical-nan-arrays-equal",
        ),
        # Different key sets are unequal regardless of values.
        pytest.param({"key1": 1}, {"key2": 1}, False, id="differing-key-sets"),
    ],
)
def test_is_metadata_equal_returns_boolean_verdict(
    metadata_a: dict[str, Any], metadata_b: dict[str, Any], expected: bool
) -> None:
    """Metadata-dict comparison used by `Detections.__eq__` yields exact boolean."""
    assert is_metadata_equal(metadata_a, metadata_b) is expected


def test_merge_metadata_preserves_nan_array_values() -> None:
    """A float metadata array holding NaN survives a merge across identical slices."""
    calibration = np.array([1.0, np.nan, 3.0])

    result = merge_metadata([{"calib": calibration}, {"calib": calibration.copy()}])

    np.testing.assert_array_equal(result["calib"], calibration)


class TestMergeMetadataLenient:
    @pytest.mark.parametrize(
        ("metadata_list", "expected_merged", "expected_dropped"),
        [
            pytest.param([], {}, set(), id="empty-list"),
            # Lone dict is returned as-is, since no key can conflict.
            pytest.param(
                [{"key1": 1, "key2": "a"}],
                {"key1": 1, "key2": "a"},
                set(),
                id="single-dictionary",
            ),
            pytest.param(
                [{"key1": 1}, {"key1": 1}, {"key1": 1}],
                {"key1": 1},
                set(),
                id="uniform-keys",
            ),
            # Conflicts drop the key instead of raising ValueError.
            pytest.param(
                [{"key1": 1, "key2": "same"}, {"key1": 2, "key2": "same"}],
                {"key2": "same"},
                {"key1"},
                id="conflicting-scalar",
            ),
            pytest.param(
                [{"key1": np.array([1, 2])}, {"key1": np.array([3, 4])}],
                {},
                {"key1"},
                id="conflicting-array",
            ),
            # Key missing from any dict is dropped even though it never conflicts.
            pytest.param(
                [{"shared": 1, "only_first": True}, {"shared": 1}],
                {"shared": 1},
                {"only_first"},
                id="key-only-in-first-dictionary",
            ),
            pytest.param(
                [{"shared": 1}, {"shared": 1, "only_second": True}],
                {"shared": 1},
                {"only_second"},
                id="key-only-in-later-dictionary",
            ),
        ],
    )
    def test_keeps_agreeing_keys_and_reports_dropped(
        self,
        metadata_list: list[dict[str, Any]],
        expected_merged: dict[str, Any],
        expected_dropped: set[str],
    ) -> None:
        """Keys agreeing across every dict survive; all others are reported dropped."""
        result = merge_metadata_lenient(metadata_list)

        assert result == (expected_merged, expected_dropped)

    def test_identical_nan_arrays_survive(self) -> None:
        """A float array holding NaN is uniform across slices and is not dropped."""
        calibration = np.array([1.0, np.nan, 3.0])

        merged, dropped = merge_metadata_lenient(
            [{"calib": calibration}, {"calib": calibration.copy()}]
        )

        np.testing.assert_array_equal(merged["calib"], calibration)
        assert dropped == set()

    def test_surviving_value_comes_from_first_dictionary(self) -> None:
        """The merged value is the first-seen one, matching the comparison anchor."""
        first = np.array([1, 2])

        merged, _ = merge_metadata_lenient([{"key1": first}, {"key1": first.copy()}])

        assert merged["key1"] is first


class TestStackOptional:
    """Tests for :func:`~supervision.detection._data.stack_optional`."""

    def test_arrays_are_concatenated_along_the_first_axis(self) -> None:
        """Arrays of several objects join into one array."""
        result = stack_optional([np.array([1, 2]), np.array([3])], "class_id")

        np.testing.assert_array_equal(result, [1, 2, 3])

    def test_all_none_gives_none(self) -> None:
        """A field that no object has stays `None`."""
        assert stack_optional([None, None], "class_id") is None

    def test_mixed_none_raises(self) -> None:
        """A field that only some objects have names itself in the error."""
        with pytest.raises(ValueError, match="'class_id' fields must be None"):
            stack_optional([np.array([1]), None], "class_id")


class TestArrayEqualOrNone:
    """Tests for :func:`~supervision.detection._data.array_equal_or_none`."""

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            pytest.param(np.array([1, 2]), np.array([1, 2]), True, id="equal"),
            pytest.param(np.array([1, 2]), np.array([1, 3]), False, id="different"),
            pytest.param(np.array([1, 2]), None, False, id="array-and-none"),
            pytest.param(None, np.array([1, 2]), False, id="none-and-array"),
            pytest.param(None, None, True, id="both-none"),
        ],
    )
    def test_compares_arrays_and_none(
        self,
        first: np.ndarray | None,
        second: np.ndarray | None,
        expected: bool,
    ) -> None:
        """`None` equals only `None`; arrays compare by value."""
        assert array_equal_or_none(first, second) is expected


class TestSetDataItem:
    """Tests for :func:`~supervision.detection._data.set_data_item`."""

    def test_list_is_stored_as_array(self) -> None:
        """A list with one entry per object becomes an array."""
        data: dict[str, Any] = {}

        set_data_item(data, "name", ["a", "b"], 2)

        np.testing.assert_array_equal(data["name"], ["a", "b"])

    def test_ragged_list_is_stored_as_given(self) -> None:
        """Entries of different shapes are kept as a list."""
        data: dict[str, Any] = {}

        set_data_item(data, "polygons", [[[0, 0]], [[0, 0], [1, 1]]], 2)

        assert isinstance(data["polygons"], list)

    def test_wrong_type_raises(self) -> None:
        """Anything but an array or a list is rejected."""
        with pytest.raises(TypeError, match=r"np\.ndarray or a list"):
            set_data_item({}, "name", "ab", 2)  # type: ignore[arg-type]

    def test_wrong_length_raises_and_leaves_data_unchanged(self) -> None:
        """A value that does not match the object count is not stored."""
        data: dict[str, Any] = {}

        with pytest.raises(ValueError, match=r"must be \(2,\)"):
            set_data_item(data, "name", ["a"], 2)

        assert data == {}


def _detections_with(payload: dict[str, Any]) -> Detections:
    """Build one :class:`Detections` holding ``payload``, via the current keyword."""
    return Detections(xyxy=np.array([[0.0, 0.0, 1.0, 1.0]]), payload=payload)


def _key_points_with(payload: dict[str, Any]) -> KeyPoints:
    """Build one :class:`KeyPoints` holding ``payload``, via the current keyword."""
    return KeyPoints(xy=np.zeros((1, 2, 2)), payload=payload)


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize(
    ("owner", "make"),
    [
        pytest.param(Detections, _detections_with, id="detections"),
        pytest.param(KeyPoints, _key_points_with, id="key-points"),
    ],
)
class TestDeprecatedDataName:
    """The names `data=`, `.data` and `get_data` still reach `payload`."""

    @staticmethod
    def _bare(owner: type[Any]) -> dict[str, Any]:
        """Return the required `xy`/`xyxy` keyword of ``owner``."""
        if owner is Detections:
            return {"xyxy": np.array([[0.0, 0.0, 1.0, 1.0]])}
        return {"xy": np.zeros((1, 2, 2))}

    def test_data_keyword_fills_payload(self, owner: type[Any], make: Any) -> None:
        """`data=` given to the constructor is stored as `payload`."""
        value = {"tag": np.array(["x"])}

        obj = owner(**self._bare(owner), data=value)

        assert obj.payload is value

    def test_data_attribute_reads_and_writes_payload(
        self, owner: type[Any], make: Any
    ) -> None:
        """Reading `.data` returns `payload`; assigning it replaces `payload`."""
        obj = make({"tag": np.array(["x"])})
        replacement = {"other": np.array([1])}

        assert obj.data is obj.payload
        obj.data = replacement

        assert obj.payload is replacement

    def test_get_data_matches_get_payload(self, owner: type[Any], make: Any) -> None:
        """`get_data` returns what `get_payload` returns."""
        obj = make({"tag": np.array(["x"])})

        assert obj.get_data("tag") is obj.get_payload("tag")
        assert obj.get_data("missing") is None

    def test_state_saved_with_data_restores_payload(
        self, owner: type[Any], make: Any
    ) -> None:
        """An instance state written before the rename restores into `payload`."""
        obj = make({"tag": np.array(["x"])})
        old_state = {
            ("data" if key == "payload" else key): value
            for key, value in vars(obj).items()
        }
        restored = object.__new__(owner)

        restored.__setstate__(old_state)

        assert restored.payload is obj.payload


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
def test_dataclass_subclass_still_accepts_data_keyword() -> None:
    """A subclass decorated with `@dataclasses.dataclass` still takes `data=`."""

    @dataclasses.dataclass
    class Tagged(Detections):
        """A `Detections` with one extra field."""

        tag: int = 0

    value = {"name": np.array(["x"])}

    tagged = Tagged(xyxy=np.zeros((1, 4)), data=value, tag=3)  # type: ignore[call-arg]

    assert tagged.payload is value
    assert tagged.tag == 3


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
def test_replace_with_data_keyword_swaps_payload() -> None:
    """`dataclasses.replace(..., data=...)` replaces `payload`, as it did before."""
    detections = _detections_with({"old": np.array([1])})
    value = {"new": np.array([2])}

    replaced = dataclasses.replace(detections, data=value)  # type: ignore[call-arg]

    assert replaced.payload is value
