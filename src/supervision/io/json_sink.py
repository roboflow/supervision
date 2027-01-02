from __future__ import annotations

import datetime
import io
import itertools
import json
import math
import operator
import os
from collections.abc import Iterable, Sequence
from copy import deepcopy
from types import TracebackType
from typing import Any, TypeAlias

import numpy as np

from supervision.detection.core import Detections
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

_RESERVED_FIELDS = frozenset(
    ("x_min", "y_min", "x_max", "y_max", "class_id", "confidence", "tracker_id")
)

#: Keep each source alongside its snapshot so its id cannot be reused mid-walk.
_SnapshotCache: TypeAlias = dict[int, tuple[Any, Any]]
#: Marks a subclass whose iterator yielded nothing when probed once more.
_MISSING_ITEM = object()


def _slice_value(value: Any, i: int, n: int) -> Any:
    """Return the i-th element when the value stores per-detection data.

    Dispatch rules:
        - np.ndarray with ndim == 0: return as-is for broadcasting
        - np.ndarray with len equal to n: return value[i]
        - list or tuple with len equal to n: return value[i]
        - list or tuple whose len does not fit an index: return as-is for
          broadcasting
        - any other type: return as-is for broadcasting

    Args:
        value: Custom-data field value.
        i: Zero-based detection index.
        n: Total number of detections.

    Returns:
        Element at position i if value is a per-detection sequence,
        otherwise value unchanged.

    Example:
        ```pycon
        >>> _slice_value(["first", "second"], i=1, n=2)
        'second'

        ```
    """
    if isinstance(value, np.ndarray):
        return value[i] if value.ndim > 0 and len(value) == n else value
    if isinstance(value, (list, tuple)):
        try:
            length = len(value)
        except OverflowError:
            # A subclass reporting a length beyond the index range cannot hold one
            # item per detection.
            return value
        if length == n:
            return value[i]
    return value


def _extra_field_names(
    detections: Detections,
    custom_data: dict[str, Any] | None,
    *,
    reserved_label: str,
    reserved_fields: Iterable[str],
) -> set[str]:
    """Collect extra names and reject collisions before either sink writes rows.

    Args:
        detections: Detections whose per-row data supplies extra fields.
        custom_data: Optional extra fields supplied by the caller.
        reserved_label: Format-specific noun for the collision message.
        reserved_fields: Names the sink reserves for its built-in fields.

    Returns:
        The union of the names supplied by detection and custom data.

    Raises:
        ValueError:
            - An extra field name is reserved by the sink.

    Example:
        ```pycon
        >>> _extra_field_names(
        ...     Detections.empty(),
        ...     {"frame": 0},
        ...     reserved_label="JSON field",
        ...     reserved_fields=_RESERVED_FIELDS,
        ... )
        {'frame'}

        ```
    """
    extra_fields = set(getattr(detections, "data", {}))
    if custom_data is not None:
        extra_fields.update(custom_data)
    conflicts = extra_fields.intersection(reserved_fields)
    if conflicts:
        names = ", ".join(sorted(conflicts))
        raise ValueError(
            f"Additional data uses reserved {reserved_label} names {names}."
        )
    return extra_fields


def _datetime_to_python(value: np.generic | np.ndarray) -> Any:
    """Convert NumPy timestamps for JSON output and array-valued CSV cells.

    Args:
        value: A NumPy datetime64 scalar or array.

    Returns:
        A Python scalar or nested list following NumPy's ``tolist()`` conventions,
        with ISO strings for Python dates, integer counts for other timestamps,
        and None for missing values.

    Example:
        ```pycon
        >>> _datetime_to_python(np.array(["2026-01-02", "NaT"], dtype="M8[D]"))
        ['2026-01-02', None]

        ```
    """
    dates = np.asarray(value)
    # Native byte order is required for NumPy's date formatter.
    dates = dates.astype(dates.dtype.newbyteorder("="), copy=False)
    unit, step = np.datetime_data(dates.dtype)
    # NumPy converts weeks to days before building Python dates.
    scale = step * 7 if unit == "W" else step
    # A zero-step dtype can be converted directly, just like a unit-step dtype.
    if scale <= 1:
        result = dates.astype(object)
    else:
        # Avoid wrapping into a plausible date or the reserved int64 minimum (NaT).
        counts = dates.view(np.int64)
        limit = np.iinfo(np.int64).max // scale
        safe = (counts >= -limit) & (counts <= limit)
        result = counts.astype(object)
        result[safe] = dates[safe].astype(object)
        result[np.isnat(dates)] = None
    masked = np.ma.getmaskarray(value)
    # Keep integer equivalents that were already valid JSON; only Python
    # dates need the newly supported text representation.
    is_date = np.frompyfunc(lambda item: isinstance(item, datetime.date), 1, 1)
    format_as_iso = np.asarray(is_date(result), dtype=bool) & ~masked
    result[format_as_iso] = np.datetime_as_string(dates[format_as_iso])
    result[masked] = None
    return result.tolist()


class JSONSink:
    """A utility class for saving detection data to a JSON file. This class is designed
    to efficiently serialize detection objects into a JSON format, allowing for the
    inclusion of bounding box coordinates and additional attributes like `confidence`,
    `class_id`, and `tracker_id`.

    !!! tip

        JSONSink allows passing custom data alongside detection fields, providing
        flexibility for logging various types of information.
        When a NumPy array, list, or tuple value in custom_data (or
        detections.data) has the same length as the detection count, each
        element is written to the corresponding detection row; any other value
        is broadcast to all rows.
        NumPy scalars such as ``np.int64`` and ``np.float32`` are serialized as
        JSON numbers, and as their Python values when used as dictionary keys,
        so ``{np.int64(2): 5}`` is written as ``{"2": 5}``. Scalars with no Python
        equivalent, such as ``np.longdouble``, raise ``TypeError``, and so do keys
        whose Python value is not a valid JSON key, such as a complex number.
        NumPy arrays are serialized as JSON arrays. A zero-dimensional array such
        as ``np.array(7)`` has no length, so it is broadcast to every row and
        written as its single value.
        Python dates and times and NumPy timestamps with Python date or datetime
        equivalents are written as ISO 8601 strings. NumPy timestamps whose Python
        equivalents are integers, including nanosecond timestamps, keep those integer
        values. Dictionary keys use the same conversions. A NumPy ``NaT`` value is
        ``null``; as a key it is the JSON name ``"null"``.
        Non-finite floats (``NaN``, ``inf``, ``-inf``) are written as ``null``,
        so the file stays valid JSON for strict parsers.
        If key normalization makes distinct dictionary keys equal or gives a NumPy
        key the same JSON name as a string key, closing the sink raises
        ``ValueError`` instead of silently discarding an entry.

    Args:
        file_name: The name of the JSON file where the detections will be stored.
            Defaults to 'output.json'.

    Example:
        ```python
        import supervision as sv
        from rfdetr import RFDETRMedium

        model = RFDETRMedium()
        json_sink = sv.JSONSink("<RESULT_JSON_FILE_PATH>")
        frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

        with json_sink as sink:
            for frame in frames_generator:
                detections = model.predict(frame[:, :, ::-1])
                sink.append(detections, custom_data={"<CUSTOM_LABEL>":"<CUSTOM_DATA>"})
        ```
    """

    def __init__(self, file_name: str = "output.json") -> None:
        """Initialize the JSONSink instance.

        Args:
            file_name: The name of the JSON file.
        """
        self.file_name = file_name
        self.file: io.TextIOWrapper | None = None
        self.data: list[dict[str, Any]] = []

    def __enter__(self) -> JSONSink:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the JSON sink while preserving an exception from the managed block."""
        try:
            self.write_and_close()
        except Exception:
            if exc_val is None:
                raise
            logger.exception("Failed to close JSON sink while handling an error.")

    def open(self) -> None:
        """Open the JSON file for writing."""
        parent_directory = os.path.dirname(self.file_name)
        if parent_directory and not os.path.exists(parent_directory):
            os.makedirs(parent_directory)

        self.file = open(self.file_name, "w")
        self.data = []

    @staticmethod
    def _json_default(value: Any) -> Any:
        """Return a JSON-serializable equivalent of a NumPy value, date or time.

        Used as the ``default`` hook of :func:`json.dump`. Converts
        :class:`numpy.generic` scalars and :class:`numpy.ndarray` instances to their
        Python equivalents. Python dates and times become ISO 8601 strings. NumPy
        timestamps retain integer equivalents when NumPy supplies them, and a NumPy
        ``NaT`` becomes ``None``.

        Args:
            value: NumPy scalar, NumPy array, date or time to convert.

        Returns:
            A Python scalar, ISO 8601 string or nested list equivalent of ``value``.

        Raises:
            TypeError: If ``value`` has none of these types.
        """
        if isinstance(value, (datetime.date, datetime.time)):
            return value.isoformat()
        if isinstance(value, np.ndarray):
            return JSONSink._to_python(value)
        if isinstance(value, np.generic):
            # A scalar without a Python equivalent would otherwise loop in the hook.
            # An object array can instead hold a different scalar for the next call.
            item = JSONSink._to_python(value)
            if not isinstance(item, np.generic):
                return item
        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable"
        )

    @staticmethod
    def _to_python(value: np.generic | np.ndarray) -> Any:
        """Convert NumPy values, formatting dates where needed.

        ``tolist()`` returns a date, a datetime or, for nanoseconds, a bare integer,
        depending on the unit, also in the fields of a structured array.

        Args:
            value: NumPy scalar or array to convert.

        Returns:
            A Python scalar, string, or nested list, with a tuple per record of a
            structured array and ``None`` for ``NaT`` and masked dates.

        Example:
            ```pycon
            >>> JSONSink._to_python(np.array(["2026-01-02", "NaT"], dtype="M8[D]"))
            ['2026-01-02', None]

            ```
        """
        if value.dtype.kind == "M":
            return _datetime_to_python(value)
        if not value.dtype.names:
            return value.tolist()
        if not isinstance(value, np.ndarray) or not value.ndim:
            # A lone record, read through an array so masked fields keep their mask.
            return JSONSink._to_python(value.reshape(1))[0]
        fields = [JSONSink._to_python(value[name]) for name in value.dtype.names]
        return JSONSink._zip_records(fields, value.ndim)

    @staticmethod
    def _zip_records(fields: Sequence[Any], depth: int) -> Any:
        """Regroup the per-field nested lists of a structured array into records.

        Example:
            ```pycon
            >>> JSONSink._zip_records([[1, 2], ["a", "b"]], 1)
            [(1, 'a'), (2, 'b')]

            ```
        """
        if depth == 0:
            return tuple(fields)
        return [
            JSONSink._zip_records(record, depth - 1)
            for record in zip(*fields, strict=True)
        ]

    @staticmethod
    def _replace_non_finite(value: Any, snapshots: _SnapshotCache | None = None) -> Any:
        """Return ``value`` with every non-finite float replaced by ``None``.

        :func:`json.dump` writes Python floats itself, so its ``default`` hook never
        sees them and ``NaN`` or ``Infinity`` would reach the file as tokens that
        strict JSON parsers reject. Containers are rebuilt only where something
        changes, so rows with finite values are written without being copied, and
        finite NumPy values are left for the ``default`` hook to convert. A ``list``
        or ``tuple`` subclass is always replaced by the plain list that
        :meth:`~supervision.io.json_sink.JSONSink._snapshot_sequences` makes of it,
        so :func:`json.dump` never iterates it again.

        Args:
            value: Row data, possibly nested in dictionaries, lists or tuples.
            snapshots: Subclasses already iterated in this walk, with the plain
                lists made of them. ``None`` starts a new walk.

        Returns:
            ``value`` itself when it holds no non-finite float, non-finite key or
            ``list`` or ``tuple`` subclass, otherwise a copy of the changed parts with
            those floats as ``None`` and those subclasses as plain lists. Other
            objects are returned unchanged.
        """
        if snapshots is None:
            snapshots = {}
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, np.generic):
            item = JSONSink._to_python(value)
            if isinstance(item, float):
                return value if math.isfinite(item) else None
            if isinstance(item, tuple):
                # A structured scalar (`np.void`) holds a record of fields.
                replaced = JSONSink._replace_in_sequence(item, snapshots)
                return value if replaced is item else replaced
            return value
        if isinstance(value, np.ndarray):
            # Array subclasses may opt out of ufuncs but still support tolist().
            # Return the array itself when it cannot hold a non-finite value.
            if value.dtype.kind in "biu" or (
                # Bool and integer values are always finite; floats need a full scan.
                # Scanned via `np.asarray`: a subclass may opt out of ufuncs.
                value.dtype.kind == "f" and np.isfinite(np.asarray(value)).all()
            ):
                return value
            converted = JSONSink._to_python(value)
            replaced = JSONSink._replace_non_finite(converted, snapshots)
            return value if replaced is converted else replaced
        if isinstance(value, dict):
            return JSONSink._replace_in_dict(value, snapshots)
        if isinstance(value, (list, tuple)):
            return JSONSink._replace_in_sequence(value, snapshots)
        return value

    @staticmethod
    def _replace_in_dict(
        value: dict[Any, Any], snapshots: _SnapshotCache
    ) -> dict[Any, Any]:
        """Replace nested values and reject collisions between normalized keys."""
        replaced: dict[Any, Any] | None = None
        datetime_names: set[str] = set()
        for index, (key, item) in enumerate(value.items()):
            new_key = JSONSink._json_key(key)
            new_item = JSONSink._replace_non_finite(item, snapshots)
            # JSON renders numeric, boolean and null keys as strings; a newly
            # supported NumPy key must not silently duplicate an existing name.
            # Check a NumPy scalar key that now renders as a different JSON string.
            if isinstance(key, np.generic) and (
                # Now a null, number or bool, written as a string another key may hold.
                new_key is None or isinstance(new_key, (int, float, bool))
            ):
                if json.dumps(new_key) in value:
                    raise ValueError("Normalized dictionary keys have a collision.")
            # The first changed entry starts the copy; none means return the dict as is.
            if replaced is None and (new_key is not key or new_item is not item):
                # First change: copy the entries already visited, unchanged.
                replaced = dict(itertools.islice(value.items(), index))
            if replaced is not None:
                # A normalized key can match a different key already copied.
                if new_key in replaced:
                    raise ValueError("Normalized dictionary keys have a collision.")
                replaced[new_key] = new_item
            if isinstance(key, np.datetime64) and isinstance(new_key, str):
                datetime_names.add(new_key)
        result = value if replaced is None else replaced
        # A year-only date and a number can have the same encoded name even though
        # they are distinct Python keys. Preserve existing non-date key behavior.
        if datetime_names:
            for key in result:
                if isinstance(key, (int, float)) and json.dumps(key) in datetime_names:
                    raise ValueError("Normalized dictionary keys have a collision.")
        return result

    @staticmethod
    def _replace_in_sequence(
        value: list[Any] | tuple[Any, ...], snapshots: _SnapshotCache
    ) -> list[Any] | tuple[Any, ...]:
        """Return ``value``, or a plain list when it is a subclass or an item changed.

        Args:
            value: List or tuple of row data.
            snapshots: Subclasses already iterated in this walk, with the plain
                lists made of them.

        Returns:
            ``value`` itself when it is an exact ``list`` or ``tuple`` whose items
            need no replacement, otherwise a plain ``list``.
        """
        if type(value) not in (list, tuple):
            # A subclass can alter slicing or share one iterator, so walk it only
            # once, into a plain list that `json.dump` writes without iterating or
            # measuring the subclass again.
            value = JSONSink._snapshot_sequences(value, snapshots)
        replaced: list[Any] | None = None
        for index, item in enumerate(value):
            new_item = JSONSink._replace_non_finite(item, snapshots)
            if replaced is None and new_item is not item:
                replaced = list(value[:index])
            if replaced is not None:
                replaced.append(new_item)
        return value if replaced is None else replaced

    @staticmethod
    def _snapshot_sequences(
        value: Any, snapshots: _SnapshotCache, parents: _SnapshotCache | None = None
    ) -> Any:
        """Return ``value`` with every ``list`` or ``tuple`` subclass in it as a list.

        A subclass may share one iterator, iterate only once, reuse one buffer for
        every item or report a length that does not fit an index. It is iterated
        once per walk, even when the walk reaches it again, and each item is copied
        as it is yielded, before the next one is requested. :func:`copy.deepcopy`
        alone would rebuild the subclass from that iterator and keep one copy of an
        item yielded twice, so a reused buffer would repeat its first state. A
        buffer that is itself a ``list`` or ``tuple`` subclass is one subclass
        reached again, so it keeps its first state. Dictionaries, lists, tuples and
        NumPy object arrays are rebuilt only where a nested subclass changed, an
        object array as nested lists; other values are returned unchanged.

        Args:
            value: Row data, possibly nested in dictionaries, lists, tuples or NumPy
                object arrays.
            snapshots: Subclasses already iterated in this walk, with the plain
                lists made of them, so a subclass reached again is not iterated
                again.
            parents: Rebuilt containers shared by rows in one append. Omitted
                inside iterators whose buffers may change between yields.

        Returns:
            ``value`` itself when it holds no subclass, otherwise a copy with each
            subclass as a plain list of copied items.

        Example:
            ```pycon
            >>> class ReusedBufferList(list):
            ...     def __iter__(self):
            ...         buffer = {}
            ...         for item in list.__iter__(self):
            ...             buffer["value"] = item
            ...             yield buffer
            >>> JSONSink._snapshot_sequences({"v": ReusedBufferList([1, 2])}, {})
            {'v': [{'value': 1}, {'value': 2}]}

            ```
        """
        if not isinstance(value, (dict, list, tuple, np.ndarray, np.void)):
            return value
        subclass = isinstance(value, (list, tuple)) and type(value) not in (list, tuple)
        cache = snapshots if subclass else parents
        if cache is not None and (cached := cache.get(id(value))) is not None:
            return cached[1]

        if isinstance(value, dict):
            copied: Any = {
                key: JSONSink._snapshot_sequences(item, snapshots, parents)
                for key, item in value.items()
            }
            if all(map(operator.is_, copied.values(), value.values())):
                return value
        elif isinstance(value, (np.ndarray, np.void)):
            # Slicing a structured array can leave a single record in a row.
            if not value.dtype.hasobject:
                return value
            converted = JSONSink._to_python(value)
            copied = JSONSink._snapshot_sequences(converted, snapshots, parents)
            if copied is converted:
                return value
        elif not subclass:
            copied = [
                JSONSink._snapshot_sequences(item, snapshots, parents) for item in value
            ]
            if all(map(operator.is_, copied, value)):
                return value
        else:
            # A comprehension, unlike `list(value)`, never asks the subclass for its
            # `__len__`, which may raise or advance that iterator. Each item gets
            # its own `deepcopy` memo, as an iterator may yield one buffer again in
            # a new state, while `snapshots` is shared, so a subclass held twice is
            # iterated once.
            copied = [
                deepcopy(JSONSink._snapshot_sequences(item, snapshots))
                for item in value
            ]
        if cache is not None:
            cache[id(value)] = (value, copied)
        return copied

    @staticmethod
    def _json_key(key: Any) -> Any:
        """Return a dictionary key in a form :func:`json.dump` writes as a string.

        :func:`json.dump` never passes keys to its ``default`` hook and raises on a
        NumPy scalar key, such as the ``np.int64`` class IDs from ``np.unique``, so
        such a key is converted to its Python value here, as
        :meth:`~supervision.io.json_sink.JSONSink._json_default` converts NumPy
        values. JSON object keys are strings, so a ``NaN`` key was always written
        as the valid key ``"NaN"``; ``allow_nan=False`` would now reject it, so it
        is converted here to keep that output.

        Args:
            key: Dictionary key from row data.

        Returns:
            ``"NaN"``, ``"Infinity"`` or ``"-Infinity"`` for a non-finite float key,
            an ISO 8601 string for a date or time key, the Python value of any other
            NumPy scalar key that has one, otherwise ``key`` unchanged.
        """
        if isinstance(key, (np.datetime64, datetime.date, datetime.time)):
            return JSONSink._json_default(key)
        # `.item()` returns the NumPy scalar itself for types with no Python
        # equivalent, such as `np.longdouble`, which `json.dump` still rejects.
        # Swap a NumPy scalar key for its Python value unless it has none.
        if isinstance(key, np.generic) and not isinstance(
            item := key.item(), np.generic
        ):
            key = item
        if isinstance(key, float) and not math.isfinite(key):
            if math.isnan(key):
                return "NaN"
            return "Infinity" if key > 0 else "-Infinity"
        return key

    def write_and_close(self) -> None:
        """Write and close the JSON file.

        Does nothing once the file is closed, so calling it inside a `with` block does
        not make the block's exit fail on the closed file.
        """
        if self.file is None or self.file.closed:
            return
        try:
            json.dump(
                JSONSink._replace_non_finite(self.data),
                self.file,
                indent=4,
                default=JSONSink._json_default,
                allow_nan=False,
            )
        finally:
            self.file.close()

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
            ValueError: If additional data uses a built-in detection field name.
        """
        return JSONSink._parse_rows(detections, custom_data, snapshots=None)

    @staticmethod
    def _reported_length(
        value: list[Any] | tuple[Any, ...], items: list[Any]
    ) -> int | None:
        """Return the length ``value`` reports once ``items`` were taken from it.

        A subclass whose length and iteration share one cursor reports ``0`` after
        the snapshot exhausted it, so its length is taken from ``items``. A
        subclass that still yields items while reporting ``0`` keeps that length.

        Args:
            value: The ``list`` or ``tuple`` subclass that was snapshotted.
            items: The plain list its iterator yielded.

        Returns:
            The length used to decide between slicing and broadcasting, or ``None``
            when the subclass reports a length beyond the index range.

        Example:
            ```pycon
            >>> class ZeroLength(list):
            ...     def __len__(self):
            ...         return 0
            >>> JSONSink._reported_length(ZeroLength([1, 2]), [1, 2])
            0

            ```
        """
        try:
            length = len(value)
            if length == 0 and next(iter(value), _MISSING_ITEM) is _MISSING_ITEM:
                return len(items)
        except OverflowError:
            return None
        return length

    @staticmethod
    def _parse_rows(
        detections: Detections,
        custom_data: dict[str, Any] | None,
        snapshots: _SnapshotCache | None,
    ) -> list[dict[str, Any]]:
        """Build one row per detection from its fields and the custom data.

        Args:
            detections: The detections, one row each.
            custom_data: Extra fields, validated against reserved names.
            snapshots: Subclasses already iterated, shared across the append, or
                ``None`` when no row is buffered. With a cache, a ``list`` or
                ``tuple`` subclass is captured before slicing and then sliced or
                broadcast by the number of items it yielded; without one, rows
                are sliced from the values as given.

        Returns:
            The rows, each a dictionary of the box, ids and extra fields.

        Raises:
            ValueError: If additional data uses a built-in detection field name.

        Example:
            ```pycon
            >>> detections = Detections(xyxy=np.array([[0, 0, 1, 1], [2, 2, 3, 3]]))
            >>> rows = JSONSink._parse_rows(detections, {"tag": ["a", "b"]}, {})
            >>> [row["tag"] for row in rows]
            ['a', 'b']

            ```
        """
        _extra_field_names(
            detections,
            custom_data,
            reserved_label="JSON field",
            reserved_fields=_RESERVED_FIELDS,
        )

        parsed_rows = []
        n = len(detections.xyxy)
        if not n:
            return []
        fields = {**getattr(detections, "data", {}), **(custom_data or {})}
        if snapshots is not None:
            columns: dict[int, list[Any]] = {}
            for key, value in fields.items():
                if not isinstance(value, (list, tuple)) or type(value) in (list, tuple):
                    continue
                if id(value) in columns:
                    fields[key] = columns[id(value)]
                    continue
                # Measuring a subclass can exhaust its iterator. After capture a
                # shared cursor reports zero, so use the captured count in that case.
                items = JSONSink._snapshot_sequences(value, snapshots)
                if len(items) == n and JSONSink._reported_length(value, items) != n:
                    items = [items] * n
                fields[key] = columns[id(value)] = items

        for i in range(n):
            row = {
                "x_min": float(detections.xyxy[i][0]),
                "y_min": float(detections.xyxy[i][1]),
                "x_max": float(detections.xyxy[i][2]),
                "y_max": float(detections.xyxy[i][3]),
                "class_id": ""
                if detections.class_id is None
                else int(detections.class_id[i]),
                "confidence": ""
                if detections.confidence is None
                else float(detections.confidence[i]),
                "tracker_id": ""
                if detections.tracker_id is None
                else int(detections.tracker_id[i]),
            }

            for key, value in fields.items():
                row[key] = _slice_value(value, i, n)

            parsed_rows.append(row)
        return parsed_rows

    def append(
        self, detections: Detections, custom_data: dict[str, Any] | None = None
    ) -> None:
        """Append detection data to the JSON file.

        The appended rows are deep-copied so later changes to arrays or nested
        containers in ``detections.data`` or ``custom_data`` do not change the
        saved values. A ``list`` or ``tuple`` subclass, also one held in a NumPy
        object array, is saved as a plain list of the items its iterator yields,
        each copied as it is yielded, and is iterated once even when it is
        broadcast to several rows or held more than once. An object array holding
        such a subclass is saved as nested lists. JSON serialization still happens
        when the sink is closed.

        Args:
            detections: The detection data.
            custom_data: Custom data to include. Scalars, dictionaries, and
                other non-sequence values are broadcast to every detection in
                this batch. NumPy arrays, lists, and tuples with length equal
                to ``len(detections)`` are sliced per detection; other lists
                and tuples are broadcast unchanged.

        Raises:
            ValueError: If the sink is not open or additional data uses a
                built-in detection field name. The batch is rejected before any buffered
                rows are changed, even for an empty batch.
        """
        if self.file is None:
            raise ValueError("Cannot append before opening the JSONSink.")
        if self.file.closed:
            raise ValueError("Cannot append to a closed JSONSink.")
        snapshots: _SnapshotCache = {}
        parsed_rows = JSONSink._parse_rows(detections, custom_data, snapshots)
        rows = JSONSink._snapshot_sequences(parsed_rows, snapshots, parents={})
        self.data.extend(deepcopy(rows))
