from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Iterable
from types import TracebackType
from typing import Any, Protocol

import numpy as np

from supervision.detection.core import Detections
from supervision.io.json_sink import _extra_field_names, _slice_value
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

BASE_HEADER = [
    "x_min",
    "y_min",
    "x_max",
    "y_max",
    "class_id",
    "confidence",
    "tracker_id",
]


class WriterProtocol(Protocol):
    def writerow(self, row: Iterable[Any]) -> Any: ...


class CSVSink:
    """A utility class for saving detection data to a CSV file. This class is designed
    to efficiently serialize detection objects into a CSV format, allowing for the
    inclusion of bounding box coordinates and additional attributes like `confidence`,
    `class_id`, and `tracker_id`.

    !!! tip

        CSVSink allows passing custom data alongside detection fields, providing
        flexibility for logging various types of information.
        When a NumPy array, list, or tuple value in custom_data (or
        detections.data) has the same length as the detection count, each
        element is written to the corresponding detection row; any other value
        is broadcast to all rows. A NumPy array that remains in a cell (for
        example an embedding or the corners of an oriented box) is written as a
        JSON list, as :class:`~supervision.io.json_sink.JSONSink` does,
        so it can be read back with
        ``json.loads``. An array JSON cannot represent, such as one of complex
        numbers or a circular object array, is written as NumPy's text form
        instead.
        A dictionary, list or tuple in a cell is written as Python's text form, with
        the NumPy numbers, strings and arrays inside it as plain Python values, so
        ``{"car": np.int64(4)}`` is written as ``{'car': 4}``. NumPy dates and time
        spans, NumPy numbers without a Python equivalent such as ``np.longdouble``,
        subclasses of the three containers, and containers that hold themselves keep
        their own text form.

        Built-in columns (`x_min`, `y_min`, `x_max`, `y_max`, `class_id`,
        `confidence`, and `tracker_id`) are reserved. Rename additional fields
        that use these names. For other names, `custom_data` takes precedence
        over `detections.data` when both define the same field.

    Args:
        file_name: The name of the CSV file where the detections will be stored.
            Defaults to 'output.csv'.

    Example:
        ```pycon
        >>> import supervision as sv
        >>> import numpy as np
        >>> import tempfile
        >>> import os
        >>> # Create synthetic detections
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[10, 20, 30, 40], [50, 60, 70, 80]]),
        ...     confidence=np.array([0.9, 0.8]),
        ...     class_id=np.array([0, 1])
        ... )
        >>> # Use temporary file
        >>> temp_file = tempfile.NamedTemporaryFile(
        ...     mode='w', suffix='.csv', delete=False
        ... )
        >>> temp_file.close()
        >>> csv_sink = sv.CSVSink(temp_file.name)
        >>> with csv_sink as sink:
        ...     sink.append(detections, custom_data={'frame': 0})
        >>> os.unlink(temp_file.name)  # Clean up

        ```
    """

    def __init__(self, file_name: str = "output.csv") -> None:
        """Initialize the CSVSink instance.

        Args:
            file_name: The name of the CSV file.
        """
        self.file_name = file_name
        self.file: io.TextIOWrapper | None = None
        self.writer: WriterProtocol | None = None
        self.header_written = False
        self.field_names: list[str] = []
        self.deferred_field_names: list[str] = []

    def __enter__(self) -> CSVSink:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the CSV while preserving an exception from the managed block."""
        try:
            self.close()
        except Exception:
            if exc_val is None:
                raise
            logger.exception("Failed to close CSV sink while handling an error.")

    def open(self) -> None:
        """Open the CSV file for writing as UTF-8, independent of the system locale."""
        parent_directory = os.path.dirname(self.file_name)
        if parent_directory and not os.path.exists(parent_directory):
            os.makedirs(parent_directory)

        self.file = open(self.file_name, "w", encoding="utf-8", newline="")
        self.writer = csv.writer(self.file)
        self.header_written = False
        self.field_names = []
        self.deferred_field_names = []

    def close(self) -> None:
        """Close the CSV file.

        When every appended batch was empty no header has been written yet, so the
        schema remembered from the first such batch is emitted here. This keeps a run
        that never detected anything readable as an empty table rather than as a zero-
        byte file.
        """
        if self.file is None or self.file.closed:
            return

        # A deferred-header write failure must still release the file handle.
        try:
            if not self.header_written and self.deferred_field_names and self.writer:
                self.field_names = self.deferred_field_names
                self.writer.writerow(self.field_names)
                self.header_written = True
        finally:
            self.file.close()

    @staticmethod
    def _format_cell(value: Any) -> Any:
        """Return a CSV cell value, with arrays and containers as plain values.

        ``csv.writer`` calls ``str()``, which abbreviates arrays of more than 1000
        elements with ``...`` and uses a space-separated, multi-line layout.
        Arrays with at least one dimension are written as ``json.dumps`` of
        ``tolist()``, the list layout
        :class:`~supervision.io.json_sink.JSONSink` uses, except that
        non-finite values stay ``NaN``, ``Infinity`` or ``-Infinity`` where
        :class:`~supervision.io.json_sink.JSONSink` writes ``null``.
        Dictionaries, lists and tuples keep Python's text layout, with nested NumPy
        values replaced by
        :meth:`~supervision.io.csv_sink.CSVSink._to_plain_container`, which lists the
        values it leaves as they are.
        Other values pass through unchanged, as do arrays JSON cannot represent
        (e.g. object arrays).

        Args:
            value: Value of one cell in a detection row.

        Returns:
            A JSON string for an ``np.ndarray`` with ``ndim > 0`` that JSON can
            represent, a copy with plain values for a dictionary, list or tuple,
            otherwise ``value`` unchanged.
        """
        if isinstance(value, np.ndarray) and value.ndim > 0:
            try:
                return json.dumps(value.tolist())
            except (TypeError, ValueError):
                return value
        if type(value) in (dict, list, tuple):
            try:
                return CSVSink._to_plain_container(value)
            except RecursionError:
                # Holds itself, or is nested beyond the recursion limit: `str()`
                # writes it as it did before, abbreviating a cycle.
                return value
        return value

    @staticmethod
    def _to_plain_container(value: Any) -> Any:
        """Replace NumPy values nested in dictionaries, lists and tuples.

        ``str()`` of a container uses the ``repr`` of its items, which is
        ``np.int64(4)`` for a NumPy 2 scalar and is abbreviated with ``...`` for an
        array of more than 1000 elements. Dates and time spans are left as they are,
        because their Python equivalents depend on the unit. So are subclasses of the
        three containers, whose own ``repr`` can name the type.

        Args:
            value: Container, or an item found in one.

        Returns:
            ``value`` with nested NumPy scalars and arrays as Python scalars and lists.

        Example:
            ```pycon
            >>> CSVSink._to_plain_container({"car": np.int64(4), "ids": np.arange(3)})
            {'car': 4, 'ids': [0, 1, 2]}

            ```
        """
        if isinstance(value, (np.ndarray, np.generic)):
            if value.dtype.kind in "mM":
                return value
            plain = value.tolist()
            if isinstance(value, np.generic) and isinstance(plain, np.generic):
                # A type with no Python equivalent, such as `np.longdouble`.
                return value
            # An object array can hold more NumPy values.
            return CSVSink._to_plain_container(plain)
        if type(value) is dict:
            return {
                CSVSink._to_plain_container(key): CSVSink._to_plain_container(item)
                for key, item in value.items()
            }
        if type(value) is list:
            return [CSVSink._to_plain_container(item) for item in value]
        if type(value) is tuple:
            return tuple(CSVSink._to_plain_container(item) for item in value)
        return value

    @staticmethod
    def parse_detection_data(
        detections: Detections, custom_data: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Convert detections and optional custom data into per-detection rows.

        Builds one dictionary per detection containing bounding box coordinates,
        detection attributes, and any values from ``detections.data`` or
        ``custom_data``. NumPy array, list, and tuple values in
        ``custom_data`` with length equal to ``len(detections.xyxy)`` are
        sliced one element per row; all other values are broadcast to every row.

        Args:
            detections: Detection data to serialize into row dictionaries.
            custom_data: Optional extra fields to include in each row.

        Returns:
            A list of dictionaries, one per detection, containing ``xyxy``
            coordinates, ``class_id``, ``confidence``, ``tracker_id``, and any
            values from ``detections.data`` or ``custom_data``.

        Raises:
            ValueError: If additional data uses a built-in column name.
        """
        _extra_field_names(
            detections,
            custom_data,
            reserved_label="CSV column",
            reserved_fields=BASE_HEADER,
        )
        parsed_rows = []
        n = len(detections.xyxy)
        for i in range(n):
            row = {
                "x_min": detections.xyxy[i][0],
                "y_min": detections.xyxy[i][1],
                "x_max": detections.xyxy[i][2],
                "y_max": detections.xyxy[i][3],
                "class_id": ""
                if detections.class_id is None
                else str(detections.class_id[i]),
                "confidence": ""
                if detections.confidence is None
                else str(detections.confidence[i]),
                "tracker_id": ""
                if detections.tracker_id is None
                else str(detections.tracker_id[i]),
            }

            if hasattr(detections, "data"):
                for key, value in detections.data.items():
                    row[key] = _slice_value(value, i, n)

            if custom_data:
                for key, value in custom_data.items():
                    row[key] = _slice_value(value, i, n)

            parsed_rows.append(row)
        return parsed_rows

    def append(
        self, detections: Detections, custom_data: dict[str, Any] | None = None
    ) -> None:
        """Append detection data to the CSV file.

        The CSV header is fixed by the first batch that actually contains
        detections; batches with no detections write nothing and leave the
        header undecided, so an empty first frame does not strip the columns
        of the frames that follow. While no populated batch has appeared, the
        schema of the first empty batch is the one ``close()`` falls back to.

        Args:
            detections: The detection data.
            custom_data: Custom data to include. Scalars, dictionaries, and
                other non-sequence values are broadcast to every detection in
                this batch. NumPy arrays, lists, and tuples with length equal
                to ``len(detections)`` are sliced per detection; other lists
                and tuples are broadcast unchanged.

        Raises:
            ValueError: If additional data uses a built-in column name. The
                batch is rejected before writing a header or any rows.
        """
        if not self.writer:
            raise Exception(
                f"Cannot append to CSV: The file '{self.file_name}' is not open."
            )
        field_names = CSVSink.parse_field_names(detections, custom_data)

        # An empty batch produces no rows, so letting it fix the header would
        # pin the file to a schema no detection ever contributed to and drop
        # every extra column of the batches that follow. Remember the first
        # such schema for close() instead, in case no batch ever carries
        # detections; later empty batches must not redefine it, mirroring the
        # first-populated-batch rule for the header itself.
        if len(detections) == 0:
            if not self.header_written and not self.deferred_field_names:
                self.deferred_field_names = field_names
            return

        if not self.header_written:
            self.field_names = field_names
            self.writer.writerow(field_names)
            self.header_written = True

        if field_names != self.field_names:
            logger.warning(
                "Field names do not match the header. Expected: %s, given: %s",
                self.field_names,
                field_names,
            )

        parsed_rows = CSVSink.parse_detection_data(detections, custom_data)
        for row in parsed_rows:
            self.writer.writerow(
                [
                    CSVSink._format_cell(row.get(field_name, ""))
                    for field_name in self.field_names
                ]
            )

    @staticmethod
    def parse_field_names(
        detections: Detections, custom_data: dict[str, Any] | None = None
    ) -> list[str]:
        """Return the built-in columns followed by sorted additional columns.

        Args:
            detections: Detections whose per-row data supplies extra columns.
            custom_data: Optional extra columns supplied by the caller.

        Returns:
            The CSV column names in header order.

        Raises:
            ValueError: If additional data uses a built-in column name.
        """
        return BASE_HEADER + sorted(
            _extra_field_names(
                detections,
                custom_data,
                reserved_label="CSV column",
                reserved_fields=BASE_HEADER,
            )
        )
