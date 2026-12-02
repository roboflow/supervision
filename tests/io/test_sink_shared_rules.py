"""Characterize validation, slicing, and serialization across detection sinks."""

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import supervision as sv
from supervision.io.csv_sink import BASE_HEADER, CSVSink
from supervision.io.json_sink import _RESERVED_FIELDS, JSONSink


class TestSinkReservedNames:
    """Cover reserved names across sink entry points."""

    @pytest.mark.parametrize(
        ("sink_type", "reserved_label", "empty_output"),
        [
            pytest.param(CSVSink, "CSV column", b"", id="csv"),
            pytest.param(JSONSink, "JSON field", b"[]", id="json"),
        ],
    )
    @pytest.mark.parametrize(
        "field",
        ["x_min", "y_min", "x_max", "y_max", "class_id", "confidence", "tracker_id"],
    )
    @pytest.mark.parametrize("source", ["detections.data", "custom_data"])
    @pytest.mark.parametrize("count", [0, 2])
    def test_rejects_reserved_name_without_writing_batch(
        self,
        tmp_path: Path,
        sink_type: type[CSVSink] | type[JSONSink],
        reserved_label: str,
        empty_output: bytes,
        field: str,
        source: str,
        count: int,
    ) -> None:
        """A reserved name leaves only the sink's normal empty output."""
        path = tmp_path / "detections"
        values = np.full(count, 42)
        detections = sv.Detections(
            xyxy=np.tile([1, 2, 3, 4], (count, 1)),
            data={field: values} if source == "detections.data" else {},
        )
        custom_data = {field: values} if source == "custom_data" else None
        message = f"Additional data uses reserved {reserved_label} names {field}."

        with (
            sink_type(str(path)) as sink,
            pytest.raises(ValueError, match=rf"\A{re.escape(message)}\Z"),
        ):
            sink.append(detections, custom_data=custom_data)

        assert path.read_bytes() == empty_output

    @pytest.mark.parametrize(
        ("parse", "reserved_label"),
        [
            pytest.param(CSVSink.parse_detection_data, "CSV column", id="csv-rows"),
            pytest.param(CSVSink.parse_field_names, "CSV column", id="csv-header"),
            pytest.param(JSONSink.parse_detection_data, "JSON field", id="json-rows"),
        ],
    )
    @pytest.mark.parametrize("count", [0, 2])
    def test_reports_all_conflicts_once_in_sorted_order(
        self,
        parse: Callable[[sv.Detections, dict[str, int]], object],
        reserved_label: str,
        count: int,
    ) -> None:
        """Conflicts from both data sources appear once in alphabetical order."""
        detections = sv.Detections(
            xyxy=np.tile([1, 2, 3, 4], (count, 1)),
            data={"x_min": np.full(count, 42), "tracker_id": np.full(count, 7)},
        )
        custom_data = {"x_min": 99, "confidence": 1, "note": 2}
        message = (
            f"Additional data uses reserved {reserved_label} names "
            "confidence, tracker_id, x_min."
        )

        with pytest.raises(ValueError, match=rf"\A{re.escape(message)}\Z"):
            parse(detections, custom_data)

    def test_reserves_the_same_names_in_both_formats(self) -> None:
        """The CSV base header and JSON reserved fields contain the same names."""
        assert frozenset(BASE_HEADER) == _RESERVED_FIELDS


class TestSinkValueSlicing:
    """Cover per-row selection and broadcasting of extra data."""

    @pytest.mark.parametrize(
        "sink_type",
        [pytest.param(CSVSink, id="csv"), pytest.param(JSONSink, id="json")],
    )
    @pytest.mark.parametrize(
        ("count", "value", "expected"),
        [
            pytest.param(1, np.array(7), np.array(7), id="singleton-zero-d-array"),
            pytest.param(
                1,
                np.array([4], dtype=np.int64),
                np.int64(4),
                id="singleton-matching-array",
            ),
            pytest.param(
                1, np.array([4, 5]), np.array([4, 5]), id="singleton-mismatched-array"
            ),
            pytest.param(1, ["a"], "a", id="singleton-matching-list"),
            pytest.param(1, ["a", "b"], ["a", "b"], id="singleton-mismatched-list"),
            pytest.param(1, ("a",), "a", id="singleton-matching-tuple"),
            pytest.param(1, "a", "a", id="singleton-string"),
            pytest.param(1, {"a": 1}, {"a": 1}, id="singleton-dict"),
            pytest.param(1, 7, 7, id="singleton-scalar"),
            pytest.param(1, None, None, id="singleton-none"),
            pytest.param(3, np.array(7), np.array(7), id="batch-zero-d-array"),
            pytest.param(
                3,
                np.array([[4, 5], [6, 7], [8, 9]]),
                np.array([6, 7]),
                id="batch-matching-array",
            ),
            pytest.param(
                3,
                np.array([4, 5, 6, 7]),
                np.array([4, 5, 6, 7]),
                id="batch-mismatched-array",
            ),
            pytest.param(
                3, [["a"], ["b", "c"], ["d"]], ["b", "c"], id="batch-matching-list"
            ),
            pytest.param(
                3,
                ["a", "b", "c", "d"],
                ["a", "b", "c", "d"],
                id="batch-mismatched-list",
            ),
            pytest.param(3, ("a", "b", "c"), "b", id="batch-matching-tuple"),
            pytest.param(3, "abc", "abc", id="batch-string"),
            pytest.param(
                3, {"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 2, "c": 3}, id="batch-dict"
            ),
            pytest.param(3, 7, 7, id="batch-scalar"),
            pytest.param(3, None, None, id="batch-none"),
        ],
    )
    def test_selects_per_row_values_or_broadcasts(
        self,
        sink_type: type[CSVSink] | type[JSONSink],
        count: int,
        value: Any,
        expected: Any,
    ) -> None:
        """Matching sequences yield one item and other values keep their shape."""
        index = 0 if count == 1 else 1

        result = sink_type._slice_value(value, index, count)

        assert type(result) is type(expected)
        np.testing.assert_equal(result, expected)


class TestSinkNonFiniteArrayCells:
    """Cover each format's on-disk representation of non-finite array values."""

    @pytest.mark.parametrize(
        ("value", "token"),
        [
            pytest.param(np.nan, "NaN", id="nan"),
            pytest.param(np.inf, "Infinity", id="positive-infinity"),
            pytest.param(-np.inf, "-Infinity", id="negative-infinity"),
        ],
    )
    def test_csv_retains_non_finite_tokens(
        self, tmp_path: Path, value: float, token: str
    ) -> None:
        """CSV retains the non-finite token alongside a finite array value."""
        path = tmp_path / "detections.csv"
        detections = sv.Detections(
            xyxy=np.array([[1, 2, 3, 4]]),
            data={"values": np.array([[value, 1.5]])},
        )

        with CSVSink(str(path)) as sink:
            sink.append(detections)

        with path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        assert [row["values"] for row in rows] == [f"[{token}, 1.5]"]

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_json_writes_null_for_non_finite_values(
        self, tmp_path: Path, value: float
    ) -> None:
        """JSON writes null alongside the finite value in the same array."""
        path = tmp_path / "detections.json"
        detections = sv.Detections(
            xyxy=np.array([[1, 2, 3, 4]]),
            data={"values": np.array([[value, 1.5]])},
        )

        with JSONSink(str(path)) as sink:
            sink.append(detections)

        rows = json.loads(path.read_text(encoding="utf-8"))
        assert [row["values"] for row in rows] == [[None, 1.5]]
