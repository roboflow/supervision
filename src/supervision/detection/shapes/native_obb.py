"""Parse native Inference OBB tuples without altering ordered sides or front."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from supervision.config import (
    CLASS_HEADING_METADATA_FIELD,
    CLASS_NAME_DATA_FIELD,
    DETECTION_ID_DATA_FIELD,
    HEADING_DATA_FIELD,
    IMAGE_DIMENSIONS_METADATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.detection.inference.adapters import _all_present_or_none
from supervision.detection.shapes._typing import _DetectionDataType, _MetadataType
from supervision.utils.internal import warn_deprecated

_NativeOBBResult = tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64] | None,
    _DetectionDataType,
    _MetadataType,
]

#: Centre-box keys the ordinary Inference parser reads from every prediction.
_ORDINARY_BOX_FIELDS = ("x", "y", "width", "height")


def _is_native_obb_result(result: Mapping[str, Any]) -> bool:
    """Tell whether to attempt native oriented-box parsing.

    An `oriented-object-detection` response without a `class_heading` key keeps the
    ordinary parser it used before native parsing existed, with a warning.

    Args:
        result: Inference response to classify.

    Returns:
        Whether to validate and parse the response as native oriented boxes.

    Example:
        ```pycon
        >>> _is_native_obb_result({"task_type": "object-detection"})
        False
        >>> _is_native_obb_result(
        ...     {"task_type": "oriented-object-detection", "class_heading": {}}
        ... )
        True

        ```
    """
    if result.get("task_type") != "oriented-object-detection":
        return False
    if CLASS_HEADING_METADATA_FIELD in result:
        return True
    warn_deprecated(
        "Parsing an `oriented-object-detection` response without `class_heading` "
        "is deprecated in `0.33.0` and will be removed in `0.36.0`. It is parsed "
        "as ordinary detections, without ordered corners or headings. Send "
        "`class_heading` to parse native oriented boxes."
    )
    return False


def _native_rows(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return native prediction rows; absent or `None` predictions are empty."""
    rows = result.get("predictions")
    if rows is None:
        return []
    if not isinstance(rows, (list, tuple)) or not all(
        isinstance(row, Mapping) for row in rows
    ):
        raise ValueError(
            "Native OBB 'predictions' must be a list of prediction objects"
        )
    return list(rows)


def _required_values(rows: Sequence[Mapping[str, Any]], field: str) -> list[Any]:
    """Read one required field from every native row, naming it when absent."""
    try:
        return [row[field] for row in rows]
    except KeyError as error:
        raise ValueError(
            f"Native OBB predictions require '{field}' on every row"
        ) from error


def _is_real_number(value: Any) -> bool:
    """Check whether a Python or NumPy scalar is a real number.

    Example:
        ```pycon
        >>> _is_real_number(np.float32(0.6))
        True
        >>> _is_real_number(True)
        False
        >>> _is_real_number(np.timedelta64(1, "ns"))
        False

        ```
    """
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_, np.timedelta64)
    )


def _integer(value: Any, field: str) -> int:
    """Return an integral number as `int`, checking it at its original precision."""
    if _is_real_number(value):
        if isinstance(value, (int, np.integer)):
            return int(value)
        if np.isfinite(value) and value == np.trunc(value):
            return int(value)
    raise ValueError(f"Native OBB {field} must be an integer, got {value!r}")


def _frozen_class_heading(result: Mapping[str, Any]) -> dict[Any, bool]:
    """Return the frozen map of string class names to boolean front capabilities."""
    class_heading = result.get(CLASS_HEADING_METADATA_FIELD)
    if not isinstance(class_heading, dict) or any(
        not isinstance(k, str) or type(v) is not bool for k, v in class_heading.items()
    ):
        raise ValueError(
            "Native OBB responses require frozen class_heading capabilities"
        )
    return dict(class_heading)


def _native_names(rows: Sequence[Mapping[str, Any]]) -> npt.NDArray[np.str_]:
    """Return the required string `class` name of every native row."""
    values = _required_values(rows, "class")
    if any(not isinstance(value, str) for value in values):
        raise ValueError("Native OBB 'class' must be a string on every row")
    return np.asarray(values, dtype=str)


def _native_headings(
    rows: Sequence[Mapping[str, Any]],
    names: npt.NDArray[np.str_],
    class_heading: dict[Any, bool],
) -> npt.NDArray[np.bool_]:
    """Return row fronts after checking each against its frozen class capability."""
    headings = [row.get(HEADING_DATA_FIELD) for row in rows]
    if any(
        type(h) is not bool or class_heading.get(n) is not h
        for n, h in zip(names, headings)
    ):
        raise ValueError(
            "Each native OBB heading must match its frozen class capability"
        )
    return np.asarray(headings, dtype=bool)


def _native_detection_ids(rows: Sequence[Mapping[str, Any]]) -> npt.NDArray[np.str_]:
    """Return the required non-empty string `detection_id` of every row."""
    values = [row.get(DETECTION_ID_DATA_FIELD) for row in rows]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Native OBB responses require stable detection_id values")
    return np.asarray(values, dtype=str)


def _native_corners(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return axis-aligned bounds and ordered float corners of native `obb` rows."""
    if not rows:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, 4, 2), dtype=np.float64)

    message = "Native OBB predictions require [cx,cy,width,height,theta] in 'obb'"
    try:
        payloads = [row["obb"] for row in rows]
    except KeyError as error:
        raise ValueError(message) from error
    if any(
        not isinstance(payload, (list, tuple, np.ndarray))
        or (isinstance(payload, np.ndarray) and payload.ndim != 1)
        or len(payload) != 5
        or any(not _is_real_number(value) for value in payload)
        for payload in payloads
    ):
        raise ValueError(message)
    try:
        obb = np.asarray(payloads, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not np.isfinite(obb).all() or np.any(obb[:, 2:4] <= 0):
        raise ValueError(
            "Native OBB 'obb' geometry must be finite with positive ordered sides"
        )
    corners = _obb_corners(obb)
    bounds = np.concatenate((corners.min(1), corners.max(1)), axis=1)
    return bounds, corners


def _obb_corners(obb: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the ordered `(N, 4, 2)` corners of `(N, 5)` `[cx,cy,w,h,theta]` rows.

    Args:
        obb: Oriented boxes as `[cx, cy, width, height, theta]` rows, with `theta`
            in radians.

    Returns:
        Corners of each box, starting at its rotated `(-width/2, -height/2)` offset
        from the centre, so the first edge has length `width`.

    Example:
        ```pycon
        >>> _obb_corners(np.array([[10.0, 20.0, 4.0, 2.0, 0.0]])).tolist()
        [[[8.0, 19.0], [12.0, 19.0], [12.0, 21.0], [8.0, 21.0]]]

        ```
    """
    local = obb[:, None, 2:4] * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2
    c, s = np.cos(obb[:, 4, None]), np.sin(obb[:, 4, None])
    corners: npt.NDArray[np.float64] = (
        np.stack(
            (
                local[:, :, 0] * c - local[:, :, 1] * s,
                local[:, :, 0] * s + local[:, :, 1] * c,
            ),
            axis=-1,
        )
        + obb[:, None, :2]
    )
    return corners


def _native_confidence(
    rows: Sequence[Mapping[str, Any]],
) -> npt.NDArray[np.float64]:
    """Return one finite `confidence` in `[0, 1]` per native row."""
    values = _required_values(rows, "confidence")
    if any(not _is_real_number(value) for value in values):
        raise ValueError("Native OBB confidence must be a number per row")
    try:
        confidence = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Native OBB confidence must be a number per row") from error
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Native OBB confidence must be finite and in [0,1]")
    return confidence


def _native_class_ids(
    rows: Sequence[Mapping[str, Any]],
    names: npt.NDArray[np.str_],
) -> npt.NDArray[np.int64]:
    """Return one integral int64 `class_id` per row, each naming a single class."""
    class_ids = [
        _integer(value, "class_id") for value in _required_values(rows, "class_id")
    ]
    # Headings are already tied to class names through `class_heading`, so one
    # name per class_id also guarantees one heading capability per class_id.
    class_names: dict[int, str] = {}
    for class_id, name in zip(class_ids, names.tolist()):
        known = class_names.setdefault(class_id, name)
        if known != name:
            raise ValueError(
                f"Native OBB class_id {class_id} names conflicting classes "
                f"{known!r} and {name!r}"
            )
    try:
        return np.asarray(class_ids, dtype=np.int64)
    except OverflowError as error:
        raise ValueError("Native OBB class_id must fit in int64") from error


def _native_tracker_ids(
    rows: Sequence[Mapping[str, Any]],
) -> npt.NDArray[np.int64] | None:
    """Return integral tracker IDs only when every row has one."""
    values = [row.get("tracker_id") for row in rows]
    if not values or any(value is None for value in values):
        return _all_present_or_none(values, "tracker_id", dtype=np.int64)
    tracker_ids = [_integer(value, "tracker_id") for value in values]
    try:
        return np.asarray(tracker_ids, dtype=np.int64)
    except OverflowError as error:
        raise ValueError("Native OBB tracker_id must fit in int64") from error


def _native_image_dimensions(image: Any) -> list[int]:
    """Return native `[height, width]` as positive integers, naming bad fields."""
    if not isinstance(image, Mapping):
        raise ValueError("Native OBB 'image' must be an object with height and width")
    dimensions: list[int] = []
    for field in ("height", "width"):
        try:
            value = _integer(image[field], f"image {field}")
        except KeyError as error:
            raise ValueError(f"Native OBB 'image' requires '{field}'") from error
        if value <= 0:
            raise ValueError(f"Native OBB image {field} must be positive, got {value}")
        dimensions.append(value)
    return dimensions


def _parse_native_obb_result(result: dict[str, Any]) -> _NativeOBBResult:
    """Validate frozen semantics and derive float corners from native image tuples.

    Every malformed field raises `ValueError` naming that field. Tracker ids are kept
    only when every row carries one, matching the ordinary parser.
    """
    class_heading = _frozen_class_heading(result)
    rows = _native_rows(result)
    names = _native_names(rows)
    headings = _native_headings(rows, names, class_heading)
    detection_ids = _native_detection_ids(rows)
    bounds, corners = _native_corners(rows)
    confidence = _native_confidence(rows)
    class_id = _native_class_ids(rows, names)
    tracker_id = _native_tracker_ids(rows)
    data: _DetectionDataType = {
        CLASS_NAME_DATA_FIELD: names,
        ORIENTED_BOX_COORDINATES: corners,
        HEADING_DATA_FIELD: headings,
        NATIVE_OBB_DATA_FIELD: np.ones(len(rows), dtype=bool),
        DETECTION_ID_DATA_FIELD: detection_ids,
    }
    metadata: _MetadataType = {
        CLASS_HEADING_METADATA_FIELD: class_heading,
        NATIVE_OBB_DATA_FIELD: True,
    }
    if "image" in result:
        metadata[IMAGE_DIMENSIONS_METADATA_FIELD] = _native_image_dimensions(
            result["image"]
        )
    return bounds, confidence, class_id, tracker_id, data, metadata


def _ordinary_box_from_obb(payload: Any) -> dict[str, float] | None:
    """Return the ordinary centre box enclosing one `obb`, or `None` if unreadable.

    The `obb` is converted as leniently as `0.33.0` did, so numeric strings,
    `decimal.Decimal`, booleans and a single nested tuple still give a box. A box
    whose corners or enclosing width or height exceed the `float` range is
    unreadable too.

    Args:
        payload: The `obb` value of one prediction, `[cx, cy, width, height, theta]`.

    Returns:
        The `x`, `y`, `width` and `height` the ordinary parser reads, centred on
        the `obb` centre, or `None` when the `obb` gives no finite box.

    Example:
        ```pycon
        >>> box = _ordinary_box_from_obb(["40", "30", "12", "20", "0"])
        >>> box["x"], box["y"], box["width"], box["height"]
        (40.0, 30.0, 12.0, 20.0)
        >>> _ordinary_box_from_obb([40, 30, 0, 20, 0]) is None
        True

        ```
    """
    try:
        obb = np.asarray(payload, dtype=np.float64).reshape(-1, 5)
    except (TypeError, ValueError, OverflowError):
        return None
    if obb.shape != (1, 5) or not np.isfinite(obb).all() or np.any(obb[:, 2:4] <= 0):
        return None
    # Huge but finite boxes can overflow their corners or extents. An overflowed
    # corner makes its extent infinite or NaN, so checking the extents rejects both
    # and the overflow itself need not be reported.
    with np.errstate(over="ignore", invalid="ignore"):
        corners = _obb_corners(obb)[0]
        width, height = corners.max(0) - corners.min(0)
    if not np.isfinite((width, height)).all():
        return None
    # The centre comes from `obb` itself: halving the sum of the extrema would
    # overflow for huge boxes whose extrema are finite.
    return {
        "x": float(obb[0, 0]),
        "y": float(obb[0, 1]),
        "width": float(width),
        "height": float(height),
    }


def _with_ordinary_box(row: Any) -> Any:
    """Return a row copy boxed by its `obb` bounds when it lacks an ordinary box.

    Args:
        row: One prediction of an Inference response.

    Returns:
        A copy of `row` with the `x`, `y`, `width` and `height` of the box enclosing
        its `obb`, or `row` itself when it is not a mapping, has no `obb`, already
        has all four keys, or its `obb` gives no finite box.

    Example:
        ```pycon
        >>> row = {"obb": [40, 30, 12, 20, 0]}
        >>> boxed = _with_ordinary_box(row)
        >>> boxed["x"], boxed["y"], boxed["width"], boxed["height"]
        (40.0, 30.0, 12.0, 20.0)
        >>> row == {"obb": [40, 30, 12, 20, 0]}
        True
        >>> _with_ordinary_box(boxed) is boxed
        True

        ```
    """
    if (
        not isinstance(row, Mapping)
        or "obb" not in row
        or all(field in row for field in _ORDINARY_BOX_FIELDS)
    ):
        return row
    box = _ordinary_box_from_obb(row["obb"])
    return row if box is None else {**row, **box}


def _ordinary_fallback_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return a response copy whose box-less rows carry the box enclosing their `obb`.

    Rows that already carry `x`, `y`, `width` and `height` keep them. The caller's
    response is never modified.

    Args:
        result: Inference response that failed native oriented-box validation.

    Returns:
        A shallow copy of `result` with new prediction rows, or `result` itself when
        its `predictions` is not a list or tuple.

    Example:
        ```pycon
        >>> response = {"predictions": [{"obb": [40, 30, 12, 20, 0]}]}
        >>> fallback = _ordinary_fallback_result(response)
        >>> fallback["predictions"][0]["width"], fallback["predictions"][0]["height"]
        (12.0, 20.0)
        >>> response == {"predictions": [{"obb": [40, 30, 12, 20, 0]}]}
        True

        ```
    """
    rows = result.get("predictions")
    if not isinstance(rows, (list, tuple)):
        return result
    return {**result, "predictions": [_with_ordinary_box(row) for row in rows]}


def _try_parse_native_obb_result(
    result: dict[str, Any],
) -> tuple[_NativeOBBResult | None, dict[str, Any]]:
    """Return native arrays, or `None` with the response for the ordinary parser.

    A response that fails native validation warns before the fallback. Its rows
    without an ordinary box take the box enclosing their `obb`, so payloads that
    `0.33.0` parsed natively still load.

    Example:
        ```pycon
        >>> native, ordinary = _try_parse_native_obb_result(
        ...     {"task_type": "object-detection"}
        ... )
        >>> native is None, ordinary
        (True, {'task_type': 'object-detection'})

        ```
    """
    if not _is_native_obb_result(result):
        return None, result
    try:
        return _parse_native_obb_result(result), result
    except ValueError as error:
        warn_deprecated(
            "The `oriented-object-detection` response failed native oriented-box "
            "validation and is parsed as ordinary detections without ordered "
            "corners or headings. This fallback is deprecated in `0.33.0` and "
            f"will raise `ValueError` from `0.36.0`. Original error: {error}"
        )
    return None, _ordinary_fallback_result(result)
