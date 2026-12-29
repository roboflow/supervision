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
from supervision.io.json_sink import (
    _datetime_to_python,
    _extra_field_names,
    _slice_value,
)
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


def _prints_every_timestamp(dates: np.ndarray) -> bool:
    """Tell whether `str` of a `datetime64` array shows each timestamp correctly.

    Args:
        dates: A `datetime64` array, possibly masked.

    Returns:
        `False` when NumPy shortens the array, applies a custom timestamp
        formatter, or wraps an unmasked count during date conversion.

    Example:
        ```pycon
        >>> _prints_every_timestamp(np.arange(3).astype("M8[D]"))
        True
        >>> _prints_every_timestamp(np.arange(2000).astype("M8[D]"))
        False

        ```
    """
    longest_axis = max(dates.shape)
    options = np.get_printoptions()
    formatters = options["formatter"] or {}
    if "all" in formatters or "datetime" in formatters:
        return False
    is_shortened = dates.size > options["threshold"]
    if is_shortened and longest_axis > 2 * options["edgeitems"]:
        return False
    # NumPy silently drops the middle of an axis when it prints a masked array.
    longest_masked_axis = 1500 if dates.ndim == 1 else 100
    has_mask = np.ma.getmask(dates) is not np.ma.nomask
    # Masked arrays display via an object array, so its formatter can replace dates.
    if has_mask and "object" in formatters:
        return False
    if has_mask and longest_axis > longest_masked_axis:
        return False

    unit, step = np.datetime_data(dates.dtype)
    # NumPy prints weeks as days, and cannot print a zero step at all.
    scale = step * 7 if unit == "W" else step
    if scale == 0:
        return False
    largest = np.iinfo(np.int64).max
    lowest = -largest
    if unit == "Y":
        # NumPy adds the year of the epoch.
        largest -= 1970
    elif unit in ("W", "D"):
        # NumPy counts days from the year 2000, which is 10957 days later.
        lowest += 10957
    values = np.asarray(dates)
    is_shown = ~(np.isnat(values) | np.ma.getmaskarray(dates))
    counts = values[is_shown].astype(np.int64)
    # Round both limits towards zero, so that a count within them never wraps.
    fits = (counts >= -(-lowest // scale)) & (counts <= largest // scale)
    return bool(np.all(fits))


def _without_masked_counts(dates: np.ndarray) -> np.ndarray:
    """Clear the hidden values of a masked `datetime64` array, which `str` converts too.

    NumPy 2.6 raises `OverflowError` when a hidden count does not fit the printed unit.

    Args:
        dates: A `datetime64` array, possibly masked.

    Returns:
        A copy with the same text and `NaT` under the mask, or `dates` itself when
        nothing is masked.

    Example:
        ```pycon
        >>> days = np.ma.array(np.arange(2).astype("M8[D]"), mask=[False, True])
        >>> print(_without_masked_counts(days))
        [datetime.date(1970, 1, 1) --]
        >>> print(_without_masked_counts(days).data)
        ['1970-01-01'        'NaT']

        ```
    """
    if not np.ma.is_masked(dates):
        return dates
    cleared: np.ndarray = dates.copy()
    np.asarray(cleared)[np.ma.getmaskarray(dates)] = "NaT"
    return cleared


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
        so it can be read back with ``json.loads``. If array serialization raises
        ``TypeError`` or ``ValueError``, the sink writes NumPy's text form instead.
        This can happen with complex numbers, circular object arrays, or
        structured and object arrays containing dates.

        Built-in columns (`x_min`, `y_min`, `x_max`, `y_max`, `class_id`,
        `confidence`, and `tracker_id`) are reserved. Rename additional fields
        that use these names. For other names, `custom_data` takes precedence
        over `detections.data` when both define the same field.

        A ``datetime64`` array cell holds NumPy's text form, such as
        ``['2020-01-01' '2020-01-02']``. When that text would leave out or misstate
        values, the cell is a JSON list instead. By default, NumPy leaves out values
        of an array with more than 1000 timestamps and an axis longer than six. The
        list also replaces the text when no entry is a Python date or datetime. In
        the list, Python dates and datetimes are ISO 8601 strings, nanosecond and
        finer units and dates outside that range are integer counts, and missing
        (``NaT``) and masked entries are ``null``. Scalar timestamps and
        zero-dimensional arrays keep their plain text form.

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
        """Return a CSV cell value, writing NumPy arrays as parseable JSON lists.

        ``csv.writer`` calls ``str()``, which abbreviates arrays of more than 1000
        elements with ``...`` and uses a space-separated, multi-line layout.
        Arrays with at least one dimension use ``tolist()`` or, for ``datetime64``,
        the shared timestamp conversion. The resulting JSON lists match the layout
        :class:`~supervision.io.json_sink.JSONSink` uses, except that
        non-finite values stay ``NaN``, ``Infinity`` or ``-Infinity`` where
        :class:`~supervision.io.json_sink.JSONSink` writes ``null``.
        Other values pass through unchanged, as do arrays whose serialization
        raises ``TypeError`` or ``ValueError``, and ``datetime64`` arrays that
        ``str()`` shows in full. Of those, a masked array is returned as a copy
        without its hidden values, which has the same text.

        Args:
            value: Value of one cell in a detection row.

        Returns:
            A JSON string for an ``np.ndarray`` with ``ndim > 0`` when serialization
            succeeds. Otherwise, ``value`` or its copy for the pass-through cases
            above.
        """
        if isinstance(value, np.ndarray) and value.ndim > 0:
            try:
                if value.dtype.kind != "M":
                    return json.dumps(value.tolist())
                text = json.dumps(_datetime_to_python(value))
                # Dates are the only quoted entries, and an array without them has
                # always been written as a list of integer counts and nulls.
                if '"' in text and _prints_every_timestamp(value):
                    return _without_masked_counts(value)
                return text
            except (TypeError, ValueError):
                return value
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
