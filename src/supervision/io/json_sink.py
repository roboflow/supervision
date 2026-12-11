from __future__ import annotations

import io
import itertools
import json
import math
import os
from collections.abc import Iterable
from copy import deepcopy
from types import TracebackType
from typing import Any

import numpy as np

from supervision.detection.core import Detections
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

_RESERVED_FIELDS = frozenset(
    ("x_min", "y_min", "x_max", "y_max", "class_id", "confidence", "tracker_id")
)


def _slice_value(value: Any, i: int, n: int) -> Any:
    """Return the i-th element when the value stores per-detection data.

    Dispatch rules:
        - np.ndarray with ndim == 0: return as-is for broadcasting
        - np.ndarray with len equal to n: return value[i]
        - list or tuple with len equal to n: return value[i]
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
    if isinstance(value, (list, tuple)) and len(value) == n:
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
        """Return a JSON-serializable equivalent of a NumPy scalar or array.

        Used as the ``default`` hook of :func:`json.dump`. Converts
        :class:`numpy.generic` scalars via ``.item()`` and
        :class:`numpy.ndarray` instances via ``.tolist()``.

        Args:
            value: NumPy scalar or array to convert.

        Returns:
            A Python scalar or nested list equivalent of ``value``.

        Raises:
            TypeError: If ``value`` is neither a NumPy scalar nor an ndarray.
        """
        # `.item()` returns the NumPy scalar itself for types with no Python
        # equivalent, such as `np.longdouble`, which would loop in the hook.
        if isinstance(value, np.generic) and not isinstance(
            item := value.item(), np.generic
        ):
            return item
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(
            f"Object of type {type(value).__name__} is not JSON serializable"
        )

    @staticmethod
    def _replace_non_finite(value: Any) -> Any:
        """Return ``value`` with every non-finite float replaced by ``None``.

        :func:`json.dump` writes Python floats itself, so its ``default`` hook never
        sees them and ``NaN`` or ``Infinity`` would reach the file as tokens that
        strict JSON parsers reject. Containers are rebuilt only where something
        changes, so rows with finite values are written without being copied, and
        finite NumPy values are left for the ``default`` hook to convert.

        Args:
            value: Row data, possibly nested in dictionaries, lists or tuples.

        Returns:
            ``value`` itself when it holds no non-finite float or non-finite key,
            otherwise a copy of the changed parts with those floats as ``None``.
            Other objects are returned unchanged.
        """
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, np.generic):
            item = value.item()
            if isinstance(item, float):
                return value if math.isfinite(item) else None
            if isinstance(item, tuple):
                # A structured scalar (`np.void`) holds a record of fields.
                replaced = JSONSink._replace_in_sequence(item)
                return value if replaced is item else replaced
            return value
        if isinstance(value, np.ndarray):
            # Array subclasses may opt out of ufuncs but still support tolist().
            if value.dtype.kind in "biu" or (
                value.dtype.kind == "f" and np.isfinite(np.asarray(value)).all()
            ):
                return value
            converted = value.tolist()
            replaced = JSONSink._replace_non_finite(converted)
            return value if replaced is converted else replaced
        if isinstance(value, dict):
            return JSONSink._replace_in_dict(value)
        if isinstance(value, (list, tuple)):
            return JSONSink._replace_in_sequence(value)
        return value

    @staticmethod
    def _replace_in_dict(value: dict[Any, Any]) -> dict[Any, Any]:
        """Replace nested values and reject collisions between normalized keys."""
        replaced: dict[Any, Any] | None = None
        for index, (key, item) in enumerate(value.items()):
            new_key = JSONSink._json_key(key)
            new_item = JSONSink._replace_non_finite(item)
            # JSON renders numeric, boolean and null keys as strings; a newly
            # supported NumPy key must not silently duplicate an existing name.
            if isinstance(key, np.generic) and (
                new_key is None or isinstance(new_key, (int, float, bool))
            ):
                if json.dumps(new_key) in value:
                    raise ValueError("Normalized dictionary keys have a collision.")
            if replaced is None and (new_key is not key or new_item is not item):
                # First change: copy the entries already visited, unchanged.
                replaced = dict(itertools.islice(value.items(), index))
            if replaced is not None:
                # A normalized key can match a different key already copied.
                if new_key in replaced:
                    raise ValueError("Normalized dictionary keys have a collision.")
                replaced[new_key] = new_item
        return value if replaced is None else replaced

    @staticmethod
    def _replace_in_sequence(
        value: list[Any] | tuple[Any, ...],
    ) -> list[Any] | tuple[Any, ...]:
        """Return ``value``, or a list copy when an item had to be replaced."""
        # A subclass can alter slicing or share one iterator, so walk it only once.
        # A comprehension, unlike `list(value)`, never asks the subclass for its
        # `__len__`, which may raise or advance that iterator.
        items = value if type(value) in (list, tuple) else [item for item in value]
        replaced: list[Any] | None = None
        for index, item in enumerate(items):
            new_item = JSONSink._replace_non_finite(item)
            if replaced is None and new_item is not item:
                replaced = list(items[:index])
            if replaced is not None:
                replaced.append(new_item)
        return value if replaced is None else replaced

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
            the Python value of any other NumPy scalar key that has one, otherwise
            ``key`` unchanged.
        """
        # `.item()` returns the NumPy scalar itself for types with no Python
        # equivalent, such as `np.longdouble`, which `json.dump` still rejects.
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
        _extra_field_names(
            detections,
            custom_data,
            reserved_label="JSON field",
            reserved_fields=_RESERVED_FIELDS,
        )

        parsed_rows = []
        n = len(detections.xyxy)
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
        """Append detection data to the JSON file.

        The appended rows are deep-copied so later changes to arrays or nested
        containers in ``detections.data`` or ``custom_data`` do not change the
        saved values. JSON serialization still happens when the sink is closed.

        Args:
            detections: The detection data.
            custom_data: Custom data to include. Scalars, dictionaries, and
                other non-sequence values are broadcast to every detection in
                this batch. NumPy arrays, lists, and tuples with length equal
                to ``len(detections)`` are sliced per detection; other lists
                and tuples are broadcast unchanged.

        Raises:
            ValueError: If additional data uses a built-in detection field name.
                The batch is rejected before any buffered rows are changed,
                including when the batch contains no detections.
        """
        parsed_rows = JSONSink.parse_detection_data(detections, custom_data)
        self.data.extend(deepcopy(parsed_rows))
