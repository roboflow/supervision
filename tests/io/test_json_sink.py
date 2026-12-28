"""Tests for writing detection data to JSON."""

import datetime
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, SupportsIndex

import numpy as np
import pytest

import supervision as sv
from supervision.io import json_sink as json_sink_module
from tests.helpers import _create_detections, peak_traced_bytes


@pytest.mark.parametrize(
    (
        "detections",
        "custom_data",
        "second_detections",
        "second_custom_data",
        "file_name",
        "expected_result",
    ),
    [
        (
            _create_detections(
                xyxy=[[10, 20, 30, 40], [50, 60, 70, 80]],
                confidence=[0.7, 0.8],
                class_id=[0, 0],
                tracker_id=[0, 1],
                data={"class_name": ["person", "person"]},
            ),
            {"frame_number": 42},
            _create_detections(
                xyxy=[[15, 25, 35, 45], [55, 65, 75, 85]],
                confidence=[0.6, 0.9],
                class_id=[1, 1],
                tracker_id=[2, 3],
                data={"class_name": ["car", "car"]},
            ),
            {"frame_number": 43},
            "test_detections.json",
            [
                {
                    "x_min": 10,
                    "y_min": 20,
                    "x_max": 30,
                    "y_max": 40,
                    "class_id": 0,
                    "confidence": 0.699999988079071,
                    "tracker_id": 0,
                    "class_name": "person",
                    "frame_number": 42,
                },
                {
                    "x_min": 50,
                    "y_min": 60,
                    "x_max": 70,
                    "y_max": 80,
                    "class_id": 0,
                    "confidence": 0.800000011920929,
                    "tracker_id": 1,
                    "class_name": "person",
                    "frame_number": 42,
                },
                {
                    "x_min": 15,
                    "y_min": 25,
                    "x_max": 35,
                    "y_max": 45,
                    "class_id": 1,
                    "confidence": 0.6000000238418579,
                    "tracker_id": 2,
                    "class_name": "car",
                    "frame_number": 43,
                },
                {
                    "x_min": 55,
                    "y_min": 65,
                    "x_max": 75,
                    "y_max": 85,
                    "class_id": 1,
                    "confidence": 0.8999999761581421,
                    "tracker_id": 3,
                    "class_name": "car",
                    "frame_number": 43,
                },
            ],
        ),  # Multiple detections
        (
            _create_detections(
                xyxy=[[60, 70, 80, 90], [100, 110, 120, 130]],
                tracker_id=[4, 5],
                data={"class_name": ["bike", "dog"]},
            ),
            {"frame_number": 44},
            _create_detections(
                xyxy=[[65, 75, 85, 95], [105, 115, 125, 135]],
                confidence=[0.5, 0.4],
                data={"class_name": ["tree", "cat"]},
            ),
            {"frame_number": 45},
            "test_detections_missing_fields.json",
            [
                {
                    "x_min": 60,
                    "y_min": 70,
                    "x_max": 80,
                    "y_max": 90,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": 4,
                    "class_name": "bike",
                    "frame_number": 44,
                },
                {
                    "x_min": 100,
                    "y_min": 110,
                    "x_max": 120,
                    "y_max": 130,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": 5,
                    "class_name": "dog",
                    "frame_number": 44,
                },
                {
                    "x_min": 65,
                    "y_min": 75,
                    "x_max": 85,
                    "y_max": 95,
                    "class_id": "",
                    "confidence": 0.5,
                    "tracker_id": "",
                    "class_name": "tree",
                    "frame_number": 45,
                },
                {
                    "x_min": 105,
                    "y_min": 115,
                    "x_max": 125,
                    "y_max": 135,
                    "class_id": "",
                    "confidence": 0.4000000059604645,
                    "tracker_id": "",
                    "class_name": "cat",
                    "frame_number": 45,
                },
            ],
        ),  # Missing fields
        (
            _create_detections(
                xyxy=[[10, 11, 12, 13]],
                confidence=[0.95],
                data={"class_name": "unknown", "is_detected": True, "score": 1},
            ),
            {"frame_number": 46},
            _create_detections(
                xyxy=[[14, 15, 16, 17]],
                data={"class_name": "artifact", "is_detected": False, "score": 0.85},
            ),
            {"frame_number": 47},
            "test_detections_varied_data.json",
            [
                {
                    "x_min": 10,
                    "y_min": 11,
                    "x_max": 12,
                    "y_max": 13,
                    "class_id": "",
                    "confidence": 0.949999988079071,
                    "tracker_id": "",
                    "class_name": "unknown",
                    "is_detected": True,
                    "score": 1,
                    "frame_number": 46,
                },
                {
                    "x_min": 14,
                    "y_min": 15,
                    "x_max": 16,
                    "y_max": 17,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "class_name": "artifact",
                    "is_detected": False,
                    "score": 0.85,
                    "frame_number": 47,
                },
            ],
        ),  # Inconsistent Data Types
        (
            _create_detections(
                xyxy=[[20, 21, 22, 23]],
            ),
            {
                "metadata": {"sensor_id": 101, "location": "north"},
                "tags": ["urgent", "review"],
            },
            _create_detections(
                xyxy=[[14, 15, 16, 17]],
            ),
            {
                "metadata": {"sensor_id": 104, "location": "west"},
                "tags": ["not-urgent", "done"],
            },
            "test_detections_complex_data.json",
            [
                {
                    "x_min": 20,
                    "y_min": 21,
                    "x_max": 22,
                    "y_max": 23,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "metadata": {"sensor_id": 101, "location": "north"},
                    "tags": ["urgent", "review"],
                },
                {
                    "x_min": 14,
                    "y_min": 15,
                    "x_max": 16,
                    "y_max": 17,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "metadata": {"sensor_id": 104, "location": "west"},
                    "tags": ["not-urgent", "done"],
                },
            ],
        ),  # Complex Data
        (
            _create_detections(
                xyxy=[[10, 20, 30, 40], [50, 60, 70, 80]],
                confidence=[0.9, 0.8],
                class_id=[0, 1],
            ),
            {"area": np.array([400.0, 400.0])},
            _create_detections(
                xyxy=[[15, 25, 35, 45]],
                confidence=[0.7],
                class_id=[2],
            ),
            {"area": np.array([400.0])},
            "test_detections_array_custom_data.json",
            [
                {
                    "x_min": 10,
                    "y_min": 20,
                    "x_max": 30,
                    "y_max": 40,
                    "class_id": 0,
                    "confidence": 0.8999999761581421,
                    "tracker_id": "",
                    "area": 400.0,
                },
                {
                    "x_min": 50,
                    "y_min": 60,
                    "x_max": 70,
                    "y_max": 80,
                    "class_id": 1,
                    "confidence": 0.800000011920929,
                    "tracker_id": "",
                    "area": 400.0,
                },
                {
                    "x_min": 15,
                    "y_min": 25,
                    "x_max": 35,
                    "y_max": 45,
                    "class_id": 2,
                    "confidence": 0.699999988079071,
                    "tracker_id": "",
                    "area": 400.0,
                },
            ],
        ),  # numpy array in custom_data sliced per detection row
        (
            _create_detections(
                xyxy=[[10, 20, 30, 40], [50, 60, 70, 80]],
                confidence=[0.9, 0.8],
                class_id=[0, 1],
            ),
            {"ids": ["a", "b"], "tags": ("x", "y")},
            _create_detections(
                xyxy=[[15, 25, 35, 45]],
                confidence=[0.7],
                class_id=[2],
            ),
            {"ids": ["c"], "tags": ("z",)},
            "test_detections_list_custom_data.json",
            [
                {
                    "x_min": 10,
                    "y_min": 20,
                    "x_max": 30,
                    "y_max": 40,
                    "class_id": 0,
                    "confidence": 0.8999999761581421,
                    "tracker_id": "",
                    "ids": "a",
                    "tags": "x",
                },
                {
                    "x_min": 50,
                    "y_min": 60,
                    "x_max": 70,
                    "y_max": 80,
                    "class_id": 1,
                    "confidence": 0.800000011920929,
                    "tracker_id": "",
                    "ids": "b",
                    "tags": "y",
                },
                {
                    "x_min": 15,
                    "y_min": 25,
                    "x_max": 35,
                    "y_max": 45,
                    "class_id": 2,
                    "confidence": 0.699999988079071,
                    "tracker_id": "",
                    "ids": "c",
                    "tags": "z",
                },
            ],
        ),  # list/tuple custom_data matching detection count is sliced per row
        (
            sv.Detections(
                xyxy=np.array([[10, 20, 30, 40], [50, 60, 70, 80]]),
                data={"labels": ["person", "car"]},
            ),
            None,
            sv.Detections(
                xyxy=np.array([[15, 25, 35, 45]]),
                data={"labels": ["bus"]},
            ),
            None,
            "test_detections_plain_list_data.json",
            [
                {
                    "x_min": 10.0,
                    "y_min": 20.0,
                    "x_max": 30.0,
                    "y_max": 40.0,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "labels": "person",
                },
                {
                    "x_min": 50.0,
                    "y_min": 60.0,
                    "x_max": 70.0,
                    "y_max": 80.0,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "labels": "car",
                },
                {
                    "x_min": 15.0,
                    "y_min": 25.0,
                    "x_max": 35.0,
                    "y_max": 45.0,
                    "class_id": "",
                    "confidence": "",
                    "tracker_id": "",
                    "labels": "bus",
                },
            ],
        ),  # plain Python list in detections.data is sliced per row without custom_data
    ],
)
def test_json_sink(
    detections: sv.Detections,
    custom_data: dict[str, Any] | None,
    second_detections: sv.Detections,
    second_custom_data: dict[str, Any] | None,
    file_name: str,
    expected_result: list[dict[str, Any]],
) -> None:
    """JSON sink rows hold detection fields plus any custom data."""
    with sv.JSONSink(file_name) as sink:
        if custom_data is None:
            sink.append(detections)
        else:
            sink.append(detections, custom_data)
        if second_custom_data is None:
            sink.append(second_detections)
        else:
            sink.append(second_detections, second_custom_data)

    assert_json_equal(file_name, expected_result)


@pytest.mark.parametrize(
    ("scalar", "expected", "expected_key"),
    [
        pytest.param(np.int64(7), 7, "7", id="np_int64"),
        pytest.param(np.float32(0.5), pytest.approx(0.5), "0.5", id="np_float32"),
        pytest.param(np.float64(1.5), pytest.approx(1.5), "1.5", id="np_float64"),
        pytest.param(np.int32(3), 3, "3", id="np_int32"),
        pytest.param(np.bool_(True), True, "true", id="np_bool"),
    ],
)
def test_json_sink_serializes_numpy_scalar_custom_data(
    tmp_path: Any, scalar: Any, expected: Any, expected_key: str
) -> None:
    """NumPy scalar in custom_data serializes as a JSON value and as a dict key."""
    file_name = str(tmp_path / "test_numpy_scalar.json")
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        class_id=np.array([0]),
        confidence=np.array([0.9]),
    )
    with sv.JSONSink(file_name) as sink:
        sink.append(detections, custom_data={"value": scalar, "counts": {scalar: 2}})
    with open(file_name) as f:
        data = json.load(f)
    assert data[0]["value"] == expected
    assert data[0]["counts"] == {expected_key: 2}


def test_json_sink_serializes_nested_numpy_array_custom_data(tmp_path: Any) -> None:
    """NumPy array nested inside a custom_data dict value serializes as a JSON array."""
    file_name = str(tmp_path / "test_nested_array.json")
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        class_id=np.array([0]),
    )
    with sv.JSONSink(file_name) as sink:
        sink.append(detections, custom_data={"meta": {"arr": np.array([1, 2, 3])}})
    with open(file_name) as f:
        data = json.load(f)
    assert data[0]["meta"]["arr"] == [1, 2, 3]


@pytest.mark.parametrize(
    ("custom_data", "expected_value"),
    [
        pytest.param(
            {"embedding": np.array([1, 2, 3])},
            [1, 2, 3],
            id="custom_data_ndarray_length_mismatch",
        )
    ],
)
def test_json_sink_broadcasts_ndarray_when_length_mismatches_detection_count(
    tmp_path: Any, custom_data: dict[str, Any] | None, expected_value: list[float]
) -> None:
    """Mismatched ndarray data is broadcast and serialized as a JSON array."""
    file_name = str(tmp_path / "test_mismatched_array.json")
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
    )

    with sv.JSONSink(file_name) as sink:
        sink.append(detections, custom_data=custom_data)
    with open(file_name) as f:
        data = json.load(f)

    assert data[0]["embedding"] == expected_value
    assert data[1]["embedding"] == expected_value


def test_json_sink_serializes_matching_ndarray_rows_as_json_arrays(
    tmp_path: Any,
) -> None:
    """Matching 2D ndarray row data serializes as JSON arrays, not strings."""
    file_name = str(tmp_path / "test_matching_array_rows.json")
    detections = sv.Detections(
        xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
        data={"embedding": np.array([[1, 2], [3, 4]])},
    )

    with sv.JSONSink(file_name) as sink:
        sink.append(detections, custom_data={"score": np.array([0.5, 0.75])})
    with open(file_name) as f:
        data = json.load(f)

    assert data[0]["embedding"] == [1, 2]
    assert data[1]["embedding"] == [3, 4]
    assert data[0]["score"] == 0.5
    assert data[1]["score"] == 0.75


def test_json_default_raises_for_unserializable_type() -> None:
    """_json_default raises TypeError for non-numpy objects."""
    with pytest.raises(TypeError, match="is not JSON serializable"):
        sv.JSONSink._json_default(object())


class TestJSONSinkLifecycle:
    """Tests for opening and reopening a JSON sink."""

    def test_body_exception_survives_serialization_failure(
        self,
        tmp_path: Any,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Preserve the body error while logging a failure to serialize on exit."""
        sink = sv.JSONSink(str(tmp_path / "output.json"))
        detections = sv.Detections(xyxy=np.array([[0, 0, 1, 1]]))

        monkeypatch.setattr(json_sink_module.logger, "handlers", [caplog.handler])
        caplog.set_level("ERROR", logger=json_sink_module.logger.name)

        with pytest.raises(RuntimeError, match="processing failed"):  # noqa: PT012
            with sink:
                sink.append(detections, custom_data={"invalid": object()})
                raise RuntimeError("processing failed")

        assert sink.file is not None
        assert sink.file.closed
        assert len(caplog.records) == 1
        assert caplog.records[0].exc_info is not None
        assert isinstance(caplog.records[0].exc_info[1], TypeError)

    def test_serialization_failure_without_body_error_propagates(
        self, tmp_path: Any
    ) -> None:
        """Report serialization failures when no body error is active."""
        sink = sv.JSONSink(str(tmp_path / "output.json"))
        detections = sv.Detections(xyxy=np.array([[0, 0, 1, 1]]))

        with pytest.raises(TypeError, match="not JSON serializable"):
            with sink:
                sink.append(detections, custom_data={"invalid": object()})

        assert sink.file is not None
        assert sink.file.closed

    def test_reopening_starts_fresh_output_session(self, tmp_path: Any) -> None:
        """Reopening a sink excludes rows from the prior output session."""
        first_path = tmp_path / "first.json"
        second_path = tmp_path / "second.json"
        first_detections = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10]]),
            class_id=np.array([1]),
        )
        second_detections = sv.Detections(
            xyxy=np.array([[20, 20, 30, 30]]),
            class_id=np.array([2]),
        )
        sink = sv.JSONSink(str(first_path))

        with sink:
            sink.append(first_detections)
        sink.file_name = str(second_path)
        with sink:
            sink.append(second_detections)

        with open(second_path) as file:
            rows = json.load(file)

        assert rows == [
            {
                "x_min": 20.0,
                "y_min": 20.0,
                "x_max": 30.0,
                "y_max": 30.0,
                "class_id": 2,
                "confidence": "",
                "tracker_id": "",
            }
        ]

    def test_write_and_close_inside_with_block_keeps_output(
        self, tmp_path: Any
    ) -> None:
        """Closing explicitly inside `with` does not fail or rewrite on exit."""
        path = tmp_path / "closed_early.json"
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10]]),
            class_id=np.array([1]),
        )

        with sv.JSONSink(str(path)) as sink:
            sink.append(detections)
            sink.write_and_close()
            sink.write_and_close()

        with open(path) as file:
            rows = json.load(file)

        assert rows == [
            {
                "x_min": 0.0,
                "y_min": 0.0,
                "x_max": 10.0,
                "y_max": 10.0,
                "class_id": 1,
                "confidence": "",
                "tracker_id": "",
            }
        ]


class TestJSONSinkReservedFields:
    """Tests protecting detection fields from additional data collisions."""

    @pytest.mark.parametrize(
        "field",
        ["x_min", "y_min", "x_max", "y_max", "class_id", "confidence", "tracker_id"],
    )
    @pytest.mark.parametrize("source", ["detections", "custom"])
    @pytest.mark.parametrize("empty", [False, True])
    def test_rejects_collision_without_changing_saved_rows(
        self, tmp_path: Any, field: str, source: str, empty: bool
    ) -> None:
        """A rejected batch cannot replace previously buffered detection data."""
        path = tmp_path / "output.json"
        valid = sv.Detections(xyxy=np.array([[10.0, 20.0, 30.0, 40.0]]))
        incoming = sv.Detections.empty() if empty else valid
        values = np.full(len(incoming), 999)
        extra = {field: values}
        if source == "detections":
            incoming = sv.Detections(xyxy=incoming.xyxy.copy(), data={field: values})
        custom_data = extra if source == "custom" else None

        with sv.JSONSink(str(path)) as sink:
            sink.append(valid, custom_data={"frame_id": 42})
            with pytest.raises(ValueError, match=field):
                sink.append(incoming, custom_data=custom_data)

        assert json.loads(path.read_text()) == [
            {
                "x_min": 10.0,
                "y_min": 20.0,
                "x_max": 30.0,
                "y_max": 40.0,
                "class_id": "",
                "confidence": "",
                "tracker_id": "",
                "frame_id": 42,
            }
        ]

    @pytest.mark.parametrize("empty", [False, True])
    def test_parser_reports_all_conflicting_names(self, empty: bool) -> None:
        """The public parser rejects collisions across both extra-data sources."""
        xyxy = np.zeros((0 if empty else 1, 4))
        detections = sv.Detections(xyxy=xyxy, data={"confidence": np.zeros(len(xyxy))})

        with pytest.raises(ValueError, match="confidence, x_min"):
            sv.JSONSink.parse_detection_data(detections, {"x_min": 999})

    def test_custom_data_can_override_ordinary_extra_field(self, tmp_path: Any) -> None:
        """Custom values retain precedence for non-reserved metadata fields."""
        path = tmp_path / "metadata.json"
        detections = sv.Detections(
            xyxy=np.array([[10.0, 20.0, 30.0, 40.0]]), data={"frame_id": [1]}
        )

        with sv.JSONSink(str(path)) as sink:
            sink.append(detections, custom_data={"frame_id": 42})

        rows = json.loads(path.read_text())
        assert rows[0]["frame_id"] == 42
        assert [rows[0][key] for key in ("x_min", "y_min", "x_max", "y_max")] == [
            10.0,
            20.0,
            30.0,
            40.0,
        ]


def _reject_constant(token: str) -> None:
    """Raise for the non-standard NaN and Infinity tokens a strict parser rejects."""
    raise ValueError(f"non-standard JSON token {token}")


def _load_strict(file_name: str) -> Any:
    """Load a JSON file, failing on NaN, Infinity or -Infinity tokens."""
    with open(file_name) as file:
        return json.load(file, parse_constant=_reject_constant)


class _EmptySliceList(list[Any]):
    """Keep normal iteration while returning an empty list for slices."""

    def __getitem__(self, index: SupportsIndex | slice, /) -> Any:
        """Return an empty slice while preserving ordinary item access."""
        if isinstance(index, slice):
            return []
        return super().__getitem__(index)


class _SharedCursorList(list[Any]):
    """A list whose iterators share one cursor until it is exhausted."""

    _cursor: Iterator[Any] | None = None

    def __iter__(self) -> Iterator[Any]:
        """Return the shared iterator, creating it when none is running."""
        if self._cursor is None:
            self._cursor = self._walk()
        return self._cursor

    def _walk(self) -> Iterator[Any]:
        """Yield the stored items once, then drop the cursor."""
        yield from list.__iter__(self)
        self._cursor = None


class _OneShotList(list[Any]):
    """A list whose stored items can be iterated only once."""

    _used = False

    def __iter__(self) -> Iterator[Any]:
        """Iterate the stored items the first time, then nothing."""
        if self._used:
            return iter(())
        self._used = True
        return list.__iter__(self)


class _ReusedBufferList(list[Any]):
    """A list whose iterator yields one dictionary, updated in place for each item."""

    def __iter__(self) -> Iterator[Any]:
        """Yield the same dictionary, holding each stored item in turn."""
        buffer: dict[str, Any] = {}
        for item in list.__iter__(self):
            buffer["value"] = item
            yield buffer


class _NewItemList(list[Any]):
    """A list whose iterator yields each stored item inside a new one-shot list."""

    def __iter__(self) -> Iterator[Any]:
        """Yield a new one-shot list holding each stored item in turn."""
        for item in list.__iter__(self):
            yield _OneShotList([item])


class _OverflowingLengthList(list[Any]):
    """A list whose reported length does not fit an index-sized integer."""

    def __len__(self) -> int:
        """Return a length that `len()` and length hints reject with OverflowError."""
        return sys.maxsize + 1


class _LongerLengthList(list[Any]):
    """Report one more item than the iterator yields."""

    def __len__(self) -> int:
        """Return a nonmatching length for a matching iterator."""
        return super().__len__() + 1


class _LengthCursorList(list[Any]):
    """A list whose length and iteration share one cursor that never restarts."""

    _cursor: Iterator[Any] | None = None

    def __iter__(self) -> Iterator[Any]:
        """Return the one cursor, creating it on first use."""
        if self._cursor is None:
            self._cursor = list.__iter__(self)
        return self._cursor

    def __len__(self) -> int:
        """Count the items by advancing the shared cursor."""
        return sum(1 for _ in self)


class _ZeroLengthList(list[Any]):
    """A list that reports no length while its iterator still yields items."""

    def __len__(self) -> int:
        """Report an empty list."""
        return 0


def _append_row(sink: sv.JSONSink, value: Any) -> None:
    """Append one detection whose row holds `value`, sliced from custom data."""
    detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
    sink.append(detections, custom_data={"v": [value]})


def _buffer_row(sink: sv.JSONSink, value: Any) -> None:
    """Add a row holding `value` straight to the rows the sink writes."""
    sink.data.append({"v": value})


def _as_is(value: Any) -> Any:
    """Return `value` itself, held in no container."""
    return value


def _in_zero_dim_object_array(value: Any) -> np.ndarray:
    """Hold `value` in a zero-dimensional object array, written as its one value."""
    held = np.empty(1, dtype=object)
    held[0] = value
    return held.reshape(())


def _one_shot_list_held_twice() -> _OneShotList:
    """Build a one-shot list holding one other one-shot list twice."""
    shared = _OneShotList([1, 2])
    return _OneShotList([shared, shared])


def _one_shot_list_held_twice_in_containers() -> _OneShotList:
    """Build a one-shot list whose list and dictionary hold one one-shot list."""
    shared = _OneShotList([1, 2])
    return _OneShotList([[shared], {"k": shared}])


def _reused_buffer_held_twice_in_object_array() -> np.ndarray:
    """Build an object array holding one reused-buffer list in both items."""
    held = np.empty(2, dtype=object)
    held[0] = held[1] = _ReusedBufferList([1, 2])
    return held


def _reused_buffer_with_shared_list() -> _ReusedBufferList:
    """Yield a shared list before and after a different list in one buffer."""
    shared = _OneShotList([1])
    return _ReusedBufferList([shared, _OneShotList([2]), shared])


class TestJSONSinkListSubclasses:
    """List subclasses are written as their iterator yields each item, once."""

    @pytest.mark.parametrize(
        "add_row",
        [
            pytest.param(_append_row, id="append"),
            pytest.param(_buffer_row, id="buffered-row"),
        ],
    )
    @pytest.mark.parametrize(
        "list_type",
        [
            pytest.param(_EmptySliceList, id="slicing-differs-from-iteration"),
            pytest.param(_SharedCursorList, id="shared-cursor"),
            pytest.param(_OneShotList, id="one-shot"),
            pytest.param(_OverflowingLengthList, id="length-overflows"),
            pytest.param(_LengthCursorList, id="length-advances-cursor"),
        ],
    )
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param([1, float("nan"), 2], [1, None, 2], id="nan-becomes-null"),
            pytest.param([1, 2, 3], [1, 2, 3], id="all-finite"),
        ],
    )
    def test_writes_every_item(
        self,
        tmp_path: Path,
        add_row: Callable[[sv.JSONSink, Any], None],
        list_type: type[list[float]],
        values: list[float],
        expected: list[float | None],
    ) -> None:
        """Every item of a list subclass is written, a NaN as null."""
        file_name = str(tmp_path / "output.json")

        with sv.JSONSink(file_name) as sink:
            add_row(sink, list_type(values))

        assert _load_strict(file_name)[0]["v"] == expected

    @pytest.mark.parametrize(
        "add_row",
        [
            pytest.param(_append_row, id="append"),
            pytest.param(_buffer_row, id="buffered-row"),
        ],
    )
    @pytest.mark.parametrize(
        "hold",
        [
            pytest.param(_as_is, id="as-is"),
            pytest.param(_in_zero_dim_object_array, id="in-zero-dim-object-array"),
        ],
    )
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], id="all-finite"),
            pytest.param([1.0, 2.0, float("nan")], [1.0, 2.0, None], id="nan-last"),
            pytest.param([float("nan"), 2.0, 3.0], [None, 2.0, 3.0], id="nan-first"),
        ],
    )
    def test_writes_each_state_of_reused_buffer(
        self,
        tmp_path: Path,
        add_row: Callable[[sv.JSONSink, Any], None],
        hold: Callable[[Any], Any],
        values: list[float],
        expected: list[float | None],
    ) -> None:
        """An iterator reusing one buffer is written with the state of every item."""
        file_name = str(tmp_path / "output.json")

        with sv.JSONSink(file_name) as sink:
            add_row(sink, hold(_ReusedBufferList(values)))

        assert _load_strict(file_name)[0]["v"] == [{"value": x} for x in expected]

    @pytest.mark.parametrize(
        "add_row",
        [
            pytest.param(_append_row, id="append"),
            pytest.param(_buffer_row, id="buffered-row"),
        ],
    )
    @pytest.mark.parametrize(
        ("build_value", "expected"),
        [
            pytest.param(
                _one_shot_list_held_twice,
                [[1, 2], [1, 2]],
                id="by-list-subclass",
            ),
            pytest.param(
                _one_shot_list_held_twice_in_containers,
                [[[1, 2]], {"k": [1, 2]}],
                id="in-containers-of-list-subclass",
            ),
            pytest.param(
                _reused_buffer_held_twice_in_object_array,
                [[{"value": 1}, {"value": 2}]] * 2,
                id="in-object-array",
            ),
            pytest.param(
                _reused_buffer_with_shared_list,
                [{"value": [1]}, {"value": [2]}, {"value": [1]}],
                id="in-changing-buffer",
            ),
        ],
    )
    def test_writes_list_subclass_held_twice(
        self,
        tmp_path: Path,
        add_row: Callable[[sv.JSONSink, Any], None],
        build_value: Callable[[], Any],
        expected: list[Any],
    ) -> None:
        """A list subclass held twice in one row is written whole both times."""
        file_name = str(tmp_path / "output.json")

        with sv.JSONSink(file_name) as sink:
            add_row(sink, build_value())

        assert _load_strict(file_name)[0]["v"] == expected

    @pytest.mark.parametrize(
        "add_row",
        [
            pytest.param(_append_row, id="append"),
            pytest.param(_buffer_row, id="buffered-row"),
        ],
    )
    def test_writes_new_list_subclass_yielded_for_each_item(
        self, tmp_path: Path, add_row: Callable[[sv.JSONSink, Any], None]
    ) -> None:
        """A new list subclass yielded for each item is written with its own item."""
        file_name = str(tmp_path / "output.json")

        with sv.JSONSink(file_name) as sink:
            add_row(sink, _NewItemList(range(8)))

        assert _load_strict(file_name)[0]["v"] == [[x] for x in range(8)]

    @pytest.mark.parametrize(
        ("list_type", "values"),
        [
            pytest.param(_SharedCursorList, [1, 2, 3], id="shared-cursor"),
            pytest.param(_OneShotList, [1, 2, 3], id="one-shot"),
            pytest.param(_OverflowingLengthList, [1, 2, 3], id="length-overflows"),
            pytest.param(_OverflowingLengthList, [1, 2], id="overflow-matching-items"),
            pytest.param(_LongerLengthList, [1, 2], id="longer-than-iterator"),
            pytest.param(_LengthCursorList, [1, 2, 3], id="length-advances-cursor"),
            pytest.param(_ZeroLengthList, [1, 2], id="zero-length-yielding-items"),
        ],
    )
    def test_append_broadcasts_list_to_every_row(
        self, tmp_path: Path, list_type: type[list[int]], values: list[int]
    ) -> None:
        """A list broadcast to several detections is written whole in every row."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        )

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"v": list_type(values)})

        assert [row["v"] for row in _load_strict(file_name)] == [values] * 2

    @pytest.mark.parametrize("count", [1, 2])
    def test_append_preserves_object_fields_in_structured_arrays(
        self, tmp_path: Path, count: int
    ) -> None:
        """Sliced records and broadcast arrays keep each yielded buffer state."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.zeros((count, 4)))
        records = np.empty(1, dtype=[("label", "i4"), ("items", object)])
        records["label"][0] = 7
        records["items"][0] = _ReusedBufferList([1, 2, 3])
        record = [7, [{"value": 1}, {"value": 2}, {"value": 3}]]
        expected = [record] if count == 1 else [[record], [record]]

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"v": records})

        assert [row["v"] for row in _load_strict(file_name)] == expected

    def test_append_shares_broadcast_snapshot_across_rows(self, tmp_path: Path) -> None:
        """All rows retain one isolated copy of the broadcast parent list."""
        file_name = str(tmp_path / "output.json")
        detections = _many_detections()
        parent = [_OneShotList([1, 2, 3])]

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"v": parent})
            parent.clear()

        assert len({id(row["v"]) for row in sink.data}) == 1
        values = [row["v"] for row in _load_strict(file_name)]
        assert values == [[[1, 2, 3]]] * len(detections)

    def test_writes_one_shot_list_shared_by_buffered_rows(self, tmp_path: Path) -> None:
        """A one-shot list held by two buffered rows is written whole in both."""
        file_name = str(tmp_path / "output.json")
        shared = _OneShotList([1, 2, 3])

        with sv.JSONSink(file_name) as sink:
            _buffer_row(sink, shared)
            _buffer_row(sink, shared)

        assert [row["v"] for row in _load_strict(file_name)] == [[1, 2, 3]] * 2


class TestJSONSinkDates:
    """Date metadata retains its supported JSON representations."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(datetime.date(2026, 1, 2), "2026-01-02", id="date"),
            pytest.param(datetime.time(3, 4, 5), "03:04:05", id="time"),
            pytest.param(
                datetime.datetime(2026, 1, 2, 3, 4, 5),
                "2026-01-02T03:04:05",
                id="datetime",
            ),
            pytest.param(
                datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc),
                "2026-01-02T03:04:05+00:00",
                id="aware-datetime",
            ),
            pytest.param(
                np.datetime64("2026-01-02", "D"), "2026-01-02", id="numpy-days"
            ),
            pytest.param(
                np.datetime64("2026-01-02T03:04:05", "s"),
                "2026-01-02T03:04:05",
                id="numpy-seconds",
            ),
            pytest.param(
                np.datetime64("1970-01-01T00:00:00.123456789", "ns"),
                123456789,
                id="numpy-nanoseconds",
            ),
            pytest.param(np.datetime64(1, "ps"), 1, id="numpy-picoseconds"),
            pytest.param(np.datetime64(1, "fs"), 1, id="numpy-femtoseconds"),
            pytest.param(np.datetime64(1, "as"), 1, id="numpy-attoseconds"),
            pytest.param(np.datetime64("NaT", "D"), None, id="numpy-nat"),
            pytest.param(np.datetime64("NaT", "ns"), None, id="numpy-nanosecond-nat"),
            pytest.param(
                np.array("2026-01-02", dtype="datetime64[D]"),
                "2026-01-02",
                id="numpy-zero-dimensional",
            ),
            pytest.param(
                {"seen": [datetime.date(2026, 1, 2)]},
                {"seen": ["2026-01-02"]},
                id="nested",
            ),
            pytest.param(
                {datetime.date(2026, 1, 2): 5}, {"2026-01-02": 5}, id="date-key"
            ),
            pytest.param(
                {np.datetime64("2026-01-02T03", "ns"): 5},
                {"1767322800000000000": 5},
                id="numpy-nanosecond-key",
            ),
            pytest.param(
                {np.datetime64("2026", "Y"): 1, 2026.0: 2},
                {"2026": 1, "2026.0": 2},
                id="distinct-year-and-float-names",
            ),
            pytest.param(
                {"seen": np.array(["2026-01-02", "10000-01-01", "NaT"], "M8[D]")},
                {"seen": ["2026-01-02", 2932897, None]},
                id="out-of-range-date",
            ),
            pytest.param(
                np.array([("2026-01-02", 1.0)], dtype=[("t", "M8[ns]"), ("v", "f8")]),
                [1767312000000000000, 1.0],
                id="numpy-nanosecond-record-field",
            ),
            pytest.param(
                np.array([("NaT", np.nan)], dtype=[("t", "M8[ns]"), ("v", "f8")]),
                [None, None],
                id="numpy-record-nat-and-nan",
            ),
            pytest.param(
                {"seen": np.array(["2026-01-02", "NaT"], dtype=">M8[D]")},
                {"seen": ["2026-01-02", None]},
                id="numpy-big-endian",
            ),
            pytest.param(
                {"seen": np.ma.array(["2026-01-02"] * 2, "M8[D]", mask=[False, True])},
                {"seen": ["2026-01-02", None]},
                id="numpy-masked",
            ),
            pytest.param(
                {
                    "seen": np.ma.array(
                        np.array(
                            [("2026-01-02", 1)], dtype=[("t", "M8[D]"), ("v", "i4")]
                        ),
                        mask=[(False, True)],
                    )
                },
                {"seen": [["2026-01-02", None]]},
                id="numpy-masked-records",
            ),
            pytest.param(
                np.ma.array(
                    np.array([("2026-01-02", 1)], dtype=[("t", "M8[D]"), ("v", "i4")]),
                    mask=[(False, True)],
                ),
                ["2026-01-02", None],
                id="numpy-masked-record",
                marks=pytest.mark.skipif(
                    np.lib.NumpyVersion(np.__version__) < "1.25.0",
                    reason="older NumPy cannot deepcopy a masked record",
                ),
            ),
            pytest.param(
                {"seen": np.array([[("NaT", 1)], [("2026-01-02", 2)]], "M8[ns],i4")},
                {"seen": [[[None, 1]], [[1767312000000000000, 2]]]},
                id="numpy-two-dimensional-records",
            ),
        ],
    )
    def test_custom_data_dates_are_serialized(
        self, tmp_path: Path, value: Any, expected: Any
    ) -> None:
        """Write custom date values and missing timestamps in their JSON forms."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"captured": value})

        assert _load_strict(file_name)[0]["captured"] == expected

    @pytest.mark.parametrize(
        ("unit", "first"),
        [
            pytest.param("D", "2026-01-02", id="day-iso-text"),
            pytest.param("ns", 1767312000123456789, id="nanosecond-ticks"),
        ],
    )
    def test_array_rows_preserve_dates(
        self, tmp_path: Path, unit: str, first: str | int
    ) -> None:
        """Per-detection and nested date arrays keep each date, with NaT as null."""
        file_name = str(tmp_path / "output.json")
        dates = np.array(
            ["2026-01-02T00:00:00.123456789", "NaT"], dtype=f"datetime64[{unit}]"
        )
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10], [0, 0, 20, 20]], dtype=np.float32),
            data={"captured": dates, "span": np.stack([dates, dates])},
        )
        with sv.JSONSink(file_name) as sink:
            sink.append(detections)

        rows = _load_strict(file_name)
        assert [row["captured"] for row in rows] == [first, None]
        assert [row["span"] for row in rows] == [[first, None], [first, None]]

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param(
                {datetime.date(2026, 1, 2): 1, "2026-01-02": 2}, id="date-key-first"
            ),
            pytest.param(
                {"2026-01-02": 2, np.datetime64("2026-01-02"): 1},
                id="string-key-first",
            ),
            pytest.param({np.datetime64("2026", "Y"): 1, 2026: 2}, id="year-key-first"),
            pytest.param(
                {2026: 2, np.datetime64("2026", "Y"): 1}, id="integer-key-first"
            ),
        ],
    )
    def test_colliding_date_keys_raise(
        self, tmp_path: Path, counts: dict[Any, int]
    ) -> None:
        """Reject date keys that share an encoded name with another key."""
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        sink = sv.JSONSink(str(tmp_path / "output.json"))
        sink.open()
        sink.append(detections, custom_data={"counts": counts})

        with pytest.raises(ValueError, match="collision"):
            sink.write_and_close()

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(np.int64(7), 7, id="integer"),
            pytest.param(np.datetime64("2026-01-02"), "2026-01-02", id="date"),
        ],
    )
    def test_boxed_numpy_scalar_is_serialized(
        self, tmp_path: Path, value: Any, expected: Any
    ) -> None:
        """Write a NumPy scalar held in a zero-dimensional object array."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]]))
        boxed = np.empty((), dtype=object)
        boxed[()] = value

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"value": boxed})

        assert _load_strict(file_name)[0]["value"] == expected


class TestJSONSinkPaths:
    """Paths in custom data are written as the strings they stand for."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(PurePosixPath("clips/a.mp4"), "clips/a.mp4", id="posix"),
            pytest.param(PureWindowsPath("clips/a.mp4"), "clips\\a.mp4", id="windows"),
            pytest.param(Path("a.mp4"), "a.mp4", id="concrete"),
            pytest.param(
                {"sources": [PurePosixPath("clips/a.mp4")]},
                {"sources": ["clips/a.mp4"]},
                id="nested",
            ),
            pytest.param(
                {PurePosixPath("clips/a.mp4"): 5}, {"clips/a.mp4": 5}, id="key"
            ),
            pytest.param(
                {"sources": np.array([PurePosixPath("a.mp4"), None], dtype=object)},
                {"sources": ["a.mp4", None]},
                id="object-array",
            ),
        ],
    )
    def test_custom_data_paths_are_serialized(
        self, tmp_path: Path, value: Any, expected: Any
    ) -> None:
        """Write a path as a string instead of failing when the sink closes."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"source": value})

        assert _load_strict(file_name)[0]["source"] == expected

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param({PurePosixPath("a"): 1, "a": 2}, id="path-key-first"),
            pytest.param({"a": 2, PurePosixPath("a"): 1}, id="string-key-first"),
            pytest.param({PurePosixPath("7"): 1, 7: 2}, id="integer-key"),
            pytest.param({PurePosixPath("null"): 1, None: 2}, id="none-key"),
            pytest.param(
                {np.datetime64("NaT"): 2, PurePosixPath("null"): 1}, id="nat-key"
            ),
        ],
    )
    def test_colliding_path_keys_raise(
        self, tmp_path: Path, counts: dict[Any, int]
    ) -> None:
        """Reject path keys that share an encoded name with another key."""
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        sink = sv.JSONSink(str(tmp_path / "output.json"))
        sink.open()
        sink.append(detections, custom_data={"counts": counts})

        with pytest.raises(ValueError, match="collision"):
            sink.write_and_close()


class TestJSONSinkNonFiniteValues:
    """Non-finite floats are written as null so the file stays valid JSON."""

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param({np.float32("nan"): 1, "NaN": 2}, id="numpy-key-first"),
            pytest.param({"NaN": 2, np.float32("nan"): 1}, id="string-key-first"),
            pytest.param({np.int64(2): 1, "2": 2}, id="integer-key-first"),
            pytest.param({"2": 2, np.int64(2): 1}, id="integer-string-first"),
        ],
    )
    def test_colliding_keys_raise(self, tmp_path: Path, counts: dict[Any, int]) -> None:
        """Reject distinct keys that normalize to the same dictionary key."""
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with pytest.raises(ValueError, match=r"dictionary keys.*collision"):
            with sv.JSONSink(str(tmp_path / "output.json")) as sink:
                sink.append(detections, custom_data={"counts": counts})

    def test_python_key_names_keep_json_behavior(self, tmp_path: Path) -> None:
        """Python integer and string keys retain the standard JSON behavior."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"counts": {2: 1, "2": 2}})

        assert _load_strict(file_name)[0]["counts"] == {"2": 2}

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(float("nan"), id="python-nan"),
            pytest.param(float("inf"), id="python-inf"),
            pytest.param(float("-inf"), id="python-negative-inf"),
            pytest.param(np.float32("nan"), id="numpy-float32-nan"),
            pytest.param(np.float64("-inf"), id="numpy-float64-negative-inf"),
        ],
    )
    def test_scalar_custom_data_becomes_null(self, tmp_path: Any, value: Any) -> None:
        """A non-finite scalar in custom_data is written as null."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"angle": value})

        assert _load_strict(file_name)[0]["angle"] is None

    def test_per_detection_data_keeps_finite_rows(self, tmp_path: Any) -> None:
        """Only the non-finite entries of a per-detection array become null."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
            data={"angle": np.array([np.nan, 87.5])},
        )

        with sv.JSONSink(file_name) as sink:
            sink.append(detections)

        rows = _load_strict(file_name)
        assert rows[0]["angle"] is None
        assert rows[1]["angle"] == 87.5

    def test_nested_values_become_null(self, tmp_path: Any) -> None:
        """Non-finite values inside nested arrays, lists and dicts become null."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        custom_data = {
            "joints": np.array([[1.5, np.nan], [np.inf, 2.0]]),
            "meta": {"scores": [0.25, float("nan")], "pair": (float("-inf"), 3)},
        }

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data=custom_data)

        row = _load_strict(file_name)[0]
        assert row["joints"] == [[1.5, None], [None, 2.0]]
        assert row["meta"] == {"scores": [0.25, None], "pair": [None, 3]}

    def test_non_finite_box_coordinate_becomes_null(self, tmp_path: Any) -> None:
        """A non-finite box coordinate is written as null, not as a NaN token."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        detections.xyxy[0, 2] = np.nan

        with sv.JSONSink(file_name) as sink:
            sink.append(detections)

        assert _load_strict(file_name)[0]["x_max"] is None

    @pytest.mark.parametrize(
        ("key", "value", "expected"),
        [
            # Non-finite float keys are written as string keys json always used.
            pytest.param(
                "meta",
                {float("nan"): 1.5, float("inf"): 2, float("-inf"): 3, 2.5: 4},
                {"NaN": 1.5, "Infinity": 2, "-Infinity": 3, "2.5": 4},
                id="non-finite-dict-keys-stay-string-keys",
            ),
            pytest.param(
                "value",
                np.array([{"scores": [1.0, np.nan]}, "label"], dtype=object),
                [{"scores": [1.0, None]}, "label"],
                id="nan-nested-in-object-array-becomes-null",
            ),
            pytest.param(
                "record",
                np.array([(1.0, np.nan)], dtype=[("a", "f8"), ("b", "f8")])[0],
                [1.0, None],
                id="nan-field-of-structured-scalar-becomes-null",
            ),
        ],
    )
    def test_non_finite_parts_of_containers_keep_json_strict(
        self, tmp_path: Any, key: str, value: Any, expected: Any
    ) -> None:
        """Non-finite keys, nested items and record fields yield strict JSON."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={key: value})

        assert _load_strict(file_name)[0][key] == expected

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(2.5, 2.5, id="finite"),
            pytest.param(np.nan, None, id="nan-becomes-null"),
        ],
    )
    def test_writes_arrays_without_ufuncs(
        self, tmp_path: Path, value: float, expected: float | None
    ) -> None:
        """Float array subclasses without ufuncs are written as strict JSON."""

        class NoUfuncArray(np.ndarray):
            """Represent an array subclass that disables NumPy ufuncs."""

            __array_ufunc__ = None  # type: ignore[assignment]

        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        array = np.array([1.5, value]).view(NoUfuncArray)

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data={"scores": array})

        assert _load_strict(file_name)[0]["scores"] == [1.5, expected]

    def test_finite_values_unchanged(self, tmp_path: Any) -> None:
        """Finite numbers, booleans, strings and None are written as before."""
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        custom_data = {
            "score": np.float32(0.5),
            "flag": np.bool_(True),
            "name": "runner",
            "missing": None,
            "count": np.int64(3),
        }

        with sv.JSONSink(file_name) as sink:
            sink.append(detections, custom_data=custom_data)

        row = _load_strict(file_name)[0]
        assert row["score"] == 0.5
        assert row["flag"] is True
        assert row["name"] == "runner"
        assert row["missing"] is None
        assert row["count"] == 3

    def test_finite_rows_write_with_bounded_extra_memory(self, tmp_path: Any) -> None:
        """Writing finite rows allocates far less memory than the file size."""
        # given
        file_name = str(tmp_path / "output.json")
        detections = _many_detections()
        with sv.JSONSink(file_name) as sink:
            for frame in range(50):
                sink.append(detections, custom_data={"frame": frame})

            # when
            _, write_bytes = peak_traced_bytes(sink.write_and_close)

        # then
        # A sanitized copy of every row would take more memory than the file text.
        assert write_bytes < os.path.getsize(file_name) // 10
        assert len(_load_strict(file_name)) == 50 * len(detections)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(np.array(["one", "two"]), id="string-array"),
            pytest.param(
                np.array([1.0, {"label": "one"}], dtype=object), id="object-array"
            ),
            pytest.param(
                np.array([(1.0, 2)], dtype=[("score", "f8"), ("id", "i4")]),
                id="structured-array",
            ),
        ],
    )
    def test_finite_nonnumeric_arrays_are_returned_unchanged(
        self, value: np.ndarray
    ) -> None:
        """Return the same non-numeric arrays and rows when values are finite."""
        rows = [{"value": value}]

        sanitized = sv.JSONSink._replace_non_finite(rows)

        assert sanitized is rows
        assert sanitized[0]["value"] is value

    def test_late_non_finite_value_leaves_one_valid_document(
        self, tmp_path: Any
    ) -> None:
        """A non-finite value in the last row still leaves one strict JSON document."""
        # given
        file_name = str(tmp_path / "output.json")
        detections = _many_detections()

        # when
        with sv.JSONSink(file_name) as sink:
            for frame in range(20):
                sink.append(detections, custom_data={"frame": frame, "angle": 1.5})
            sink.append(detections, custom_data={"frame": 20, "angle": float("nan")})

        # then
        rows = _load_strict(file_name)
        assert len(rows) == 21 * len(detections)
        assert rows[0]["angle"] == 1.5
        assert rows[-1]["angle"] is None

    def test_long_double_raises_type_error(self, tmp_path: Any) -> None:
        """A NumPy long double, which has no JSON form, raises TypeError on write."""
        # given
        file_name = str(tmp_path / "output.json")
        detections = sv.Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))
        sink = sv.JSONSink(file_name)
        sink.open()
        sink.append(detections, custom_data={"value": np.longdouble(1.5)})

        # when / then
        with pytest.raises(TypeError, match="not JSON serializable"):
            sink.write_and_close()


def _many_detections() -> sv.Detections:
    """Build 100 seeded detections with confidences and tracker ids."""
    rng = np.random.default_rng(0)
    corners = rng.uniform(0, 1000, size=(100, 2))
    return sv.Detections(
        xyxy=np.hstack([corners, corners + 50]),
        confidence=rng.uniform(0.3, 1.0, size=100),
        class_id=rng.integers(0, 3, size=100),
        tracker_id=np.arange(100),
    )


def assert_json_equal(file_name: str, expected_rows: list[dict[str, Any]]) -> None:
    """Assert a JSON sink file holds the expected rows, then delete it."""
    with open(file_name) as file:
        data = json.load(file)
        assert data == expected_rows, (
            f"Data in JSON file didn't match expected output: {data} != {expected_rows}"
        )

    os.remove(file_name)
