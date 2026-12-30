"""Parse native Inference OBB geometry without altering ordered sides or front."""

from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal
from itertools import compress
from typing import Any, Literal, TypeGuard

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
from supervision.detection.inference.adapters import (
    _all_present_or_none,
    _BoundedPrediction,
    _log_partial_values,
    _prediction_xyxy,
    process_roboflow_result,
)
from supervision.detection.shapes._typing import _DetectionDataType, _MetadataType
from supervision.utils.internal import warn_deprecated
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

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

#: Prediction keys with a mask, which the ordinary parser decodes at the `image` size.
_MASK_FIELDS = ("points", "rle", "rle_mask")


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


def _is_mapping_rows(
    rows: object,
) -> TypeGuard[list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...]]:
    """Return whether `rows` is a list or tuple whose every item is a mapping.

    The type check runs first, so the row scan never iterates another type.

    Args:
        rows: The `predictions` value of a native OBB response, of any type.

    Returns:
        True for a list or tuple of mappings, including an empty one; False for
        any other container or for a sequence holding a non-mapping item.

    Example:
        ```pycon
        >>> _is_mapping_rows([{"x": 1.0}, {"x": 2.0}])
        True
        >>> _is_mapping_rows([{"x": 1.0}, 2.0])
        False
        >>> _is_mapping_rows({"x": 1.0})
        False

        ```
    """
    # A list or tuple first, so the row scan never iterates a mapping or a string.
    return isinstance(rows, (list, tuple)) and all(
        isinstance(row, Mapping) for row in rows
    )


def _native_rows(result: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return native prediction rows; absent or `None` predictions are empty."""
    rows = result.get("predictions")
    if rows is None:
        return []
    # Accept only a list or tuple of prediction objects.
    if _is_mapping_rows(rows):
        return list(rows)
    raise ValueError("Native OBB 'predictions' must be a list of prediction objects")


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
    # Int or float, minus `bool` (an `int`) and `np.timedelta64` (a `np.integer`).
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_, np.timedelta64)
    )


def _integer(value: Any, field: str, lenient: bool = False) -> int:
    """Return an integral number as `int`, checking it at its original precision.

    With `lenient`, the value is checked as `0.33.0` checked it: a float through its
    `float` conversion, and `np.timedelta64` as an integer. Without it, a `float`,
    subclasses included, is checked as a plain `float`, so its NumPy ufunc hook is
    never called.

    Example:
        ```pycon
        >>> _integer(7.0, "class_id")
        7
        >>> _integer(np.timedelta64(7, "ns"), "class_id", lenient=True)
        7

        ```
    """
    if lenient:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            return int(value)
    elif _is_real_number(value):
        if isinstance(value, (int, np.integer)):
            return int(value)
        # A `float` subclass can refuse NumPy ufuncs, which `0.33.0` never called on
        # it; other NumPy floats keep their own precision, such as `np.longdouble`.
        number = float(value) if isinstance(value, float) else value
        if np.isfinite(number) and number == np.trunc(number):
            return int(number)
    raise ValueError(f"Native OBB {field} must be an integer, got {value!r}")


def _frozen_class_heading(result: Mapping[str, Any]) -> dict[Any, bool]:
    """Return the frozen map of string class names to boolean front capabilities."""
    class_heading = result.get(CLASS_HEADING_METADATA_FIELD)
    # Reject a capability map that is not a dict of str to bool; type check first.
    if not isinstance(class_heading, dict) or any(
        # One bad entry rejects the map; `type(v) is bool` also refuses 0 and 1.
        not isinstance(k, str) or type(v) is not bool
        for k, v in class_heading.items()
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


def _is_strict_obb(payload: Any) -> bool:
    """Tell whether one `obb` is a flat list, tuple or array of five real numbers.

    An array is judged by its `dtype` and `shape` alone, never through `len()` or
    iteration, which `0.33.0` never called on it either: it converted each `obb`
    with NumPy.

    Example:
        ```pycon
        >>> _is_strict_obb([40, 30, 12, 20, 0.5]), _is_strict_obb(np.zeros(5))
        (True, True)
        >>> _is_strict_obb(["40", 30, 12, 20, 0]), _is_strict_obb(np.zeros((1, 5)))
        (False, False)

        ```
    """
    if isinstance(payload, np.ndarray):
        return payload.dtype.kind in "iuf" and payload.shape == (5,)
    # A list or tuple of exactly five real numbers (the array case returned above).
    return (
        # A plain sequence, so `len()` and iteration below are safe.
        isinstance(payload, (list, tuple))
        # Five values: cx, cy, width, height and theta.
        and len(payload) == 5
        # Each a real number, which rules out strings, booleans and time deltas.
        and all(_is_real_number(value) for value in payload)
    )


def _quadrilateral_corners(
    rows: Sequence[Mapping[str, Any]],
) -> npt.NDArray[np.float64]:
    """Read explicit Workflows footprints without fitting a rectangle.

    Args:
        rows: Native predictions without an `obb` tuple.

    Returns:
        Ordered pixel corners of shape `(N, 4, 2)`, with the front edge first.

    Raises:
        ValueError: If a row is not an explicit, strictly convex quadrilateral.

    Example:
        ```pycon
        >>> points = [[0, 0], [4, 1], [3, 3], [1, 3]]
        >>> row = {"geometry_type": "quadrilateral", "corners": points}
        >>> _quadrilateral_corners([row])[0, 1].tolist()
        [4.0, 1.0]

        ```
    """
    tags = _required_values(rows, "geometry_type")
    if any(not isinstance(tag, str) or tag != "quadrilateral" for tag in tags):
        raise ValueError("Native OBB predictions require 'obb' or a quadrilateral")
    message = "Native quadrilaterals require four ordered pairs of finite numbers"
    try:
        # Keep booleans and strings distinct from the numbers beside them.
        raw = np.asarray(_required_values(rows, "corners"), dtype=object)
        if raw.shape != (len(rows), 4, 2) or not all(map(_is_real_number, raw.flat)):
            raise ValueError(message)
        corners = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if not np.isfinite(corners).all():
        raise ValueError(message)

    # Each footprint must turn strictly the same way at all four vertices.
    edges = np.roll(corners, -1, axis=1) - corners
    following = np.roll(edges, -1, axis=1)
    turns = edges[..., 0] * following[..., 1] - edges[..., 1] * following[..., 0]
    if not np.all((turns > 0).all(axis=1) | (turns < 0).all(axis=1)):
        raise ValueError("Native quadrilaterals must be strictly convex")
    return corners


def _native_corners(
    rows: Sequence[Mapping[str, Any]], lenient: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return axis-aligned bounds and ordered float corners of native predictions.

    With `lenient`, each `obb` is converted as `0.33.0` converted it: any five values
    NumPy reads as floats, such as numeric strings, even in a nested list. Corners
    beyond the `float` range give infinite bounds without a NumPy warning, unless the
    caller's NumPy error settings raise on overflow.
    """
    if not rows:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, 4, 2), dtype=np.float64)

    message = "Native OBB predictions require [cx,cy,width,height,theta] in 'obb'"
    box_mask = None
    try:
        payloads = [row["obb"] for row in rows]
    except KeyError as error:
        # The legacy pass must not coerce fields on newly supported responses.
        if lenient:
            raise ValueError(message) from error
        box_mask = np.array(["obb" in row for row in rows])
        payloads = [row["obb"] for row in compress(rows, box_mask)]
    try:
        malformed = not lenient and not all(map(_is_strict_obb, payloads))
    except TypeError as error:
        # A list or tuple subclass that refuses inspection fails validation instead
        # of escaping it; the lenient conversion then decides, as `0.33.0` did.
        raise ValueError(message) from error
    if malformed:
        raise ValueError(message)
    try:
        obb = np.asarray(payloads, dtype=np.float64).reshape(-1, 5)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    # Only a lenient conversion can give rows of other sizes, such as two rows of
    # ten values that reshape into four.
    if obb.shape != (len(payloads), 5):
        raise ValueError(message)
    if not np.isfinite(obb).all() or np.any(obb[:, 2:4] <= 0):
        raise ValueError(
            "Native OBB 'obb' geometry must be finite with positive ordered sides"
        )
    # Infinite bounds are rejected later, by the lenient pass or by `Detections`,
    # so an overflow warning adds nothing; a caller's `raise` setting still raises,
    # as in `0.33.0`.
    overflow: Literal["ignore", "raise"] = "ignore"
    if np.geterr()["over"] == "raise":
        overflow = "raise"
    with np.errstate(over=overflow):
        corners = _obb_corners(obb)
    if box_mask is not None:
        # Workflows can warp some boxes and leave others rectangular in one image.
        ordered = np.empty((len(rows), 4, 2), dtype=np.float64)
        ordered[box_mask] = corners
        ordered[~box_mask] = _quadrilateral_corners(list(compress(rows, ~box_mask)))
        corners = ordered
    bounds = np.concatenate((corners.min(1), corners.max(1)), axis=1)
    return bounds, corners


def _obb_corners(obb: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the ordered `(N, 4, 2)` corners of `(N, 5)` `[cx,cy,w,h,theta]` rows.

    Args:
        obb: Oriented boxes as `[cx, cy, width, height, theta]` rows, with `theta`
            in radians.

    Returns:
        Corners of each box, starting at its rotated `(-width/2, -height/2)` offset
        from the centre, so the first edge has length `width` up to floating-point
        rounding.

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
    rows: Sequence[Mapping[str, Any]], lenient: bool = False
) -> npt.NDArray[np.float64]:
    """Return one finite `confidence` in `[0, 1]` per native row.

    With `lenient`, any value NumPy reads as one float is accepted, as in `0.33.0`.
    """
    values = _required_values(rows, "confidence")
    message = "Native OBB confidence must be a number per row"
    if not lenient and any(not _is_real_number(value) for value in values):
        raise ValueError(message)
    try:
        confidence = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if confidence.shape != (len(rows),):
        raise ValueError(message)
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Native OBB confidence must be finite and in [0,1]")
    return confidence


def _native_class_ids(
    rows: Sequence[Mapping[str, Any]],
    names: npt.NDArray[np.str_],
    lenient: bool = False,
) -> npt.NDArray[np.int64]:
    """Return one integral int64 `class_id` per row, each naming a single class.

    With `lenient`, each `class_id` is checked as `0.33.0` checked it.
    """
    class_ids = [
        _integer(value, "class_id", lenient)
        for value in _required_values(rows, "class_id")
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
    rows: Sequence[Mapping[str, Any]], lenient: bool = False
) -> npt.NDArray[np.int64] | None:
    """Return integral tracker IDs only when every row has one.

    With `lenient`, the IDs are converted as `0.33.0` converted them: by NumPy, which
    reads numeric strings and booleans and truncates fractions. IDs on only some
    rows are dropped without a log; see
    :func:`~supervision.detection.shapes.native_obb._try_parse_native_obb_result`.
    """
    values = [row.get("tracker_id") for row in rows]
    if not values or any(value is None for value in values):
        return None
    if lenient:
        message = "Native OBB tracker_id must be an integer per row"
        try:
            tracker_id = _all_present_or_none(values, "tracker_id", dtype=np.int64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(message) from error
        # `0.33.0` passed nested IDs on, and `Detections` then rejected them.
        if tracker_id is None or tracker_id.shape != (len(values),):
            raise ValueError(message)
        return tracker_id
    tracker_ids = [_integer(value, "tracker_id") for value in values]
    try:
        return np.asarray(tracker_ids, dtype=np.int64)
    except OverflowError as error:
        raise ValueError("Native OBB tracker_id must fit in int64") from error


def _native_image_dimensions(image: Any, lenient: bool = False) -> list[int]:
    """Return native `[height, width]` as positive integers, naming bad fields.

    With `lenient`, each size is checked as `0.33.0` checked it.
    """
    if not isinstance(image, Mapping):
        raise ValueError("Native OBB 'image' must be an object with height and width")
    dimensions: list[int] = []
    for field in ("height", "width"):
        try:
            value = _integer(image[field], f"image {field}", lenient)
        except KeyError as error:
            raise ValueError(f"Native OBB 'image' requires '{field}'") from error
        if value <= 0:
            raise ValueError(f"Native OBB image {field} must be positive, got {value}")
        dimensions.append(value)
    return dimensions


def _parse_native_obb_result(
    result: dict[str, Any], lenient: bool = False
) -> _NativeOBBResult:
    """Validate frozen semantics and read ordered corners from native predictions.

    Every malformed field raises `ValueError` naming that field. Tracker ids are kept
    only when every row carries one, matching the ordinary parser.

    Args:
        result: Inference response with `class_heading`.
        lenient: Whether to convert `obb`, `confidence`, `class_id`, `tracker_id`
            and the `image` size as leniently as `0.33.0` did. As in that version,
            lenient parsing requires an `obb` on every row.

    Returns:
        Bounds, confidence, class IDs, tracker IDs, data and metadata of the native
        oriented boxes.
    """
    class_heading = _frozen_class_heading(result)
    rows = _native_rows(result)
    names = _native_names(rows)
    headings = _native_headings(rows, names, class_heading)
    detection_ids = _native_detection_ids(rows)
    bounds, corners = _native_corners(rows, lenient)
    confidence = _native_confidence(rows, lenient)
    class_id = _native_class_ids(rows, names, lenient)
    tracker_id = _native_tracker_ids(rows, lenient)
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
            result["image"], lenient
        )
    return bounds, confidence, class_id, tracker_id, data, metadata


def _parse_deprecated_native_obb_result(
    result: dict[str, Any], error: ValueError
) -> _NativeOBBResult | None:
    """Parse a response that failed native validation as leniently as `0.33.0` did.

    `0.33.0` converted the numeric fields with NumPy, so it parsed numeric strings,
    booleans, `decimal.Decimal` values, a nested `obb` and fractional tracker IDs as
    native oriented boxes. Such a response still parses natively, to the same
    values, with a deprecation warning that quotes the native validation error.

    Args:
        result: Inference response that failed native oriented-box validation.
        error: The native validation error.

    Returns:
        The native arrays and metadata, or `None` when `0.33.0` could not load the
        response natively either, including when its bounds are not finite.

    Raises:
        FloatingPointError: When the caller's NumPy error settings raise on the
            conversion, as they did in `0.33.0`.

    Example:
        ```pycon
        >>> response = {"task_type": "oriented-object-detection", "class_heading": []}
        >>> _parse_deprecated_native_obb_result(response, ValueError("invalid")) is None
        True

        ```
    """
    try:
        native_obb = _parse_native_obb_result(result, lenient=True)
    except (TypeError, ValueError, OverflowError):
        # `0.33.0` rejected these values, not always with `ValueError`; they keep
        # the ordinary fallback. A `FloatingPointError` from the caller's NumPy
        # error settings propagates, as it did in `0.33.0`.
        return None
    if not np.isfinite(native_obb[0]).all():
        # `0.33.0` passed such bounds on and `Detections` rejected them; the
        # fallback can still load a finite ordinary box instead.
        return None
    warn_deprecated(
        "The `oriented-object-detection` response holds values that native "
        "oriented-box validation rejects, such as numeric strings, booleans, "
        "`decimal.Decimal` values, a nested `obb` or fractional tracker IDs. It is "
        "parsed natively, as in `0.33.0`, but such values are deprecated in "
        "`0.33.1` and will raise `ValueError` from `0.36.0`. Send plain numbers, a "
        "flat `[cx, cy, width, height, theta]` `obb` and integral IDs. Native "
        f"validation error: {error}"
    )
    return native_obb


def _obb_bounds(payload: Any) -> npt.NDArray[np.float64] | None:
    """Return the `[x_min, y_min, x_max, y_max]` bounds of one `obb`, or `None`.

    The `obb` is converted as leniently as `0.33.0` did, so numeric strings,
    `decimal.Decimal`, booleans and a single nested tuple still give bounds, and the
    bounds are the ones `0.33.0` computed. A box whose corners exceed the `float`
    range gives no bounds, so a row without a finite ordinary box then fails in the
    ordinary parser, as it did in `0.33.0`, for example with `KeyError: 'x'`.

    Args:
        payload: The `obb` value of one prediction, `[cx, cy, width, height, theta]`.

    Returns:
        The bounds enclosing the corners of the `obb`, or `None` when the `obb` is
        not five finite numbers with positive sides or its corners exceed the
        `float` range.

    Example:
        ```pycon
        >>> _obb_bounds(["40", "30", "12", "20", "0"]).tolist()
        [34.0, 20.0, 46.0, 40.0]
        >>> _obb_bounds([40, 30, 0, 20, 0]) is None
        True
        >>> _obb_bounds([1.7e308, 0, 1.7e308, 1, 0]) is None
        True

        ```
    """
    try:
        obb = np.asarray(payload, dtype=np.float64).reshape(-1, 5)
    except (TypeError, ValueError, OverflowError):
        return None
    if obb.shape != (1, 5) or not np.isfinite(obb).all() or np.any(obb[:, 2:4] <= 0):
        return None
    # Corners of a huge box can overflow to infinity; such bounds are discarded
    # below, so the overflow itself need not be reported.
    with np.errstate(over="ignore"):
        corners = _obb_corners(obb)[0]
    bounds: npt.NDArray[np.float64] = np.concatenate((corners.min(0), corners.max(0)))
    if not np.isfinite(bounds).all():
        return None
    return bounds


def _has_ordinary_box(row: Mapping[str, Any]) -> bool:
    """Tell whether `x`, `y`, `width` and `height` give a finite box.

    All four must be real numbers or `decimal.Decimal` values, which the ordinary
    parser reads as `0.33.0` did, and the edges derived from them must be finite.

    Example:
        ```pycon
        >>> _has_ordinary_box({"x": 40, "y": 30, "width": 12, "height": 20.5})
        True
        >>> box = {"x": Decimal(40), "y": Decimal(30), "width": Decimal(12)}
        >>> _has_ordinary_box({**box, "height": Decimal("20.5")})
        True
        >>> _has_ordinary_box({"x": None, "y": 30, "width": 12, "height": 20})
        False
        >>> _has_ordinary_box({"x": "40", "y": 30, "width": 12, "height": 20})
        False
        >>> _has_ordinary_box({"x": 1.7e308, "y": 30, "width": 1.7e308, "height": 20})
        False

        ```
    """
    values = [row.get(field) for field in _ORDINARY_BOX_FIELDS]
    if not all(
        _is_real_number(value) or isinstance(value, Decimal) for value in values
    ):
        return False
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            # The ordinary parser's own arithmetic decides: finite inputs can still
            # give an edge beyond the `float` range.
            edges = np.asarray(_prediction_xyxy(row), dtype=np.float64)
    except (ArithmeticError, TypeError, ValueError):
        # Besides an overflow, `decimal.Decimal` arithmetic refuses `float` operands
        # and signalling NaNs, which the ordinary parser cannot read either.
        return False
    return bool(np.isfinite(edges).all())


def _has_readable_points(points: Any) -> bool:
    """Tell whether the ordinary parser can turn `points` into finite vertices.

    Example:
        ```pycon
        >>> _has_readable_points([{"x": "1", "y": 2}])
        True
        >>> _has_readable_points(None), _has_readable_points([{"x": 1}])
        (False, False)
        >>> _has_readable_points(memoryview(np.zeros((3, 2))))
        False

        ```
    """
    try:
        len(points)
        vertices = np.array(
            [[point["x"], point["y"]] for point in points], dtype=np.float64
        )
    except Exception:
        # Any failure, such as a multi-dimensional `memoryview` or a list subclass
        # that refuses iteration, means unreadable points, which the copy drops.
        return False
    # List coordinates, even empty ones, would add a third dimension.
    return vertices.ndim == 2 and bool(np.isfinite(vertices).all())


def _ordinary_fallback_row(row: Any, keep_masks: bool) -> Any:
    """Return a copy of one row that the ordinary parser can load from its `obb`.

    A row whose `x`, `y`, `width` and `height` give no finite box takes the exact
    bounds of a readable `obb`. The copy drops `points` the ordinary parser cannot
    read, which native parsing never looked at. Without `keep_masks` it drops every
    mask field, since the ordinary parser needs the response `image` to decode them.
    A row copied before keeps its bounds, so a copy can be copied again.

    Args:
        row: One prediction of an Inference response, or a copy of one.
        keep_masks: Whether the copy keeps `points`, `rle` and `rle_mask`.

    Returns:
        The adjusted copy, or `row` itself when it is not a mapping.

    Example:
        ```pycon
        >>> row = {"obb": [40, 30, 12, 20, 0], "points": []}
        >>> fallback = _ordinary_fallback_row(row, keep_masks=False)
        >>> sorted(fallback), fallback.bounds.tolist()
        (['obb'], [34.0, 20.0, 46.0, 40.0])
        >>> row == {"obb": [40, 30, 12, 20, 0], "points": []}
        True
        >>> _ordinary_fallback_row(fallback, keep_masks=False).bounds.tolist()
        [34.0, 20.0, 46.0, 40.0]

        ```
    """
    if not isinstance(row, Mapping):
        return row
    fallback = {
        key: value
        for key, value in row.items()
        if keep_masks or key not in _MASK_FIELDS
    }
    if "points" in fallback and not _has_readable_points(fallback["points"]):
        del fallback["points"]
    if isinstance(row, _BoundedPrediction):
        # `_has_ordinary_box` would read the bounds as the row's centre box, so a
        # centre box that gave no finite bounds would replace them.
        return _BoundedPrediction(fallback, row.bounds)
    if "obb" in row and not _has_ordinary_box(row):
        bounds = _obb_bounds(row["obb"])
        if bounds is not None:
            # A centre box cannot represent every bound in floating point: the
            # extent of a huge box can overflow, and the half extent of a small
            # box far from the origin can round away.
            return _BoundedPrediction(fallback, bounds)
    return fallback


def _ordinary_fallback_result(
    result: dict[str, Any], keep_masks: bool = True
) -> dict[str, Any]:
    """Return a response copy that the ordinary parser can load from `obb` bounds.

    Rows without a finite ordinary box take the bounds of their `obb`, and rows of a
    response without `image` drop their masks; see
    :func:`~supervision.detection.shapes.native_obb._ordinary_fallback_row`. The
    caller's response is never modified.

    Args:
        result: Inference response that failed native oriented-box validation, or a
            copy that this function returned for one.
        keep_masks: Whether rows of a response with `image` keep their mask fields.

    Returns:
        A shallow copy of `result` with new prediction rows, or `result` itself when
        its `predictions` is not a list or tuple.

    Example:
        ```pycon
        >>> response = {"predictions": [{"obb": [40, 30, 12, 20, 0]}]}
        >>> fallback = _ordinary_fallback_result(response)
        >>> fallback["predictions"][0].bounds.tolist()
        [34.0, 20.0, 46.0, 40.0]
        >>> response == {"predictions": [{"obb": [40, 30, 12, 20, 0]}]}
        True

        ```
    """
    rows = result.get("predictions")
    if not isinstance(rows, (list, tuple)):
        return result
    keep_masks = keep_masks and "image" in result
    # Preparing the copy must not fail on values native parsing never read.
    with np.errstate(all="ignore"):
        fallback_rows = [_ordinary_fallback_row(row, keep_masks) for row in rows]
    return {**result, "predictions": fallback_rows}


def _parse_ordinary_fallback(
    fallback: dict[str, Any], compact_masks: bool
) -> tuple[Any, ...]:
    """Parse a fallback copy, retrying without masks when its parsing fails.

    Native parsing reads no mask data, so mask data must not stop the load of a
    response that only failed native validation: any error of the first parse
    retries the same copy without its masks, so the retry reads no prediction
    again. An error that the retry also raises propagates, so a row the ordinary
    parser cannot read even without masks still fails. NumPy error settings are
    ignored for this fallback parse only.

    Args:
        fallback: Copy of an Inference response that failed native oriented-box
            validation, prepared for the ordinary parser by
            :func:`~supervision.detection.shapes.native_obb._ordinary_fallback_result`.
        compact_masks: Whether masks are returned as
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Returns:
        The result of
        :func:`~supervision.detection.inference.adapters.process_roboflow_result`.

    Raises:
        KeyError: When a row lacks a field the ordinary parser reads even without
            masks, such as `class_id`.
        ValueError: When the ordinary parser cannot convert a value it reads even
            without masks, such as a `tracker_id` of `"7.0"`.

    Example:
        ```pycon
        >>> parsed = _parse_ordinary_fallback({"predictions": []}, compact_masks=False)
        >>> parsed[0].shape
        (0, 4)

        ```
    """
    with np.errstate(all="ignore"):
        try:
            return process_roboflow_result(
                roboflow_result=fallback, compact_masks=compact_masks
            )
        except Exception as error:
            # Any mask decoder can fail here, `cv2.error` included.
            parsed = process_roboflow_result(
                roboflow_result=_ordinary_fallback_result(fallback, keep_masks=False),
                compact_masks=compact_masks,
            )
            # Warn only now: a retry that also raised was not a mask failure.
            logger.warning("Loaded oriented-box fallback without masks: %s", error)
            return parsed


class _ReadOncePrediction(Mapping[str, Any]):
    """Prediction that reads each value of its source once, when first looked up.

    Native parsing can look a value up twice, strictly and then leniently, and a
    fallback copies it again, so a mapping whose values change between reads would
    parse differently from `0.33.0`, which read each value once. Values are read
    only on lookup, so a prediction that refuses iteration or holds an unreadable
    extra field still parses natively, as `0.33.0` looked up only known fields.

    Args:
        prediction: One prediction of a native oriented-box response.

    Example:
        ```pycon
        >>> row = _ReadOncePrediction({"class": "plane", "heading": True})
        >>> row["class"], row.get("confidence"), sorted(row)
        ('plane', None, ['class', 'heading'])

        ```
    """

    _MISSING = object()

    def __init__(self, prediction: Mapping[str, Any]) -> None:
        """Wrap `prediction` without reading any of its values."""
        self._prediction = prediction
        self._values: dict[str, Any] = {}

    def __getitem__(self, key: str) -> Any:
        """Read a required field once and preserve missing-key errors."""
        if key not in self._values:
            try:
                self._values[key] = self._prediction[key]
            except KeyError:
                self._values[key] = self._MISSING
                raise
        value = self._values[key]
        if value is self._MISSING:
            raise KeyError(key)
        return value

    def get(self, key: str, default: Any = None) -> Any:
        """Cache optional fields without triggering a default factory on a miss.

        Only the missing status is cached, never the caller's `default`, so
        repeated misses with different defaults each return their own default.

        Args:
            key: The field to read.
            default: The value returned when the prediction has no `key`.

        Returns:
            The field's value, or `default` when it is missing.

        Example:
            ```pycon
            >>> row = _ReadOncePrediction({"class": "plane"})
            >>> row.get("confidence", 0.5), row.get("confidence", 0.9)
            (0.5, 0.9)

            ```
        """
        if key not in self._values:
            self._values[key] = self._prediction.get(key, self._MISSING)
        value = self._values[key]
        return default if value is self._MISSING else value

    def __iter__(self) -> Iterator[str]:
        """Iterate the source's keys, which only a fallback copy needs."""
        return iter(self._prediction)

    def __len__(self) -> int:
        """Return the source's key count."""
        return len(self._prediction)


def _read_rows_once(result: dict[str, Any]) -> dict[str, Any]:
    """Return a response copy whose prediction rows read each value once.

    See :class:`~supervision.detection.shapes.native_obb._ReadOncePrediction`.
    Predictions that are not a list or tuple of mappings are left as they are, for
    native validation to reject.

    Args:
        result: Native oriented-box response.

    Returns:
        A shallow copy of `result` whose rows read their source once, or `result`
        itself when its `predictions` are not a list or tuple of mappings.

    Example:
        ```pycon
        >>> response = {"predictions": [{"class": "plane"}]}
        >>> row = _read_rows_once(response)["predictions"][0]
        >>> row["class"], row is response["predictions"][0]
        ('plane', False)
        >>> response = {"predictions": None}
        >>> _read_rows_once(response) is response
        True

        ```
    """
    rows = result.get("predictions")
    # Wrap only a list or tuple of mappings; native validation handles the rest.
    if _is_mapping_rows(rows):
        return {**result, "predictions": [_ReadOncePrediction(row) for row in rows]}
    return result


def _try_parse_native_obb_result(
    result: dict[str, Any],
) -> tuple[_NativeOBBResult | None, dict[str, Any]]:
    """Return native arrays, or `None` with the response for the ordinary parser.

    A response that fails native validation still parses natively, with a
    deprecation warning, when `0.33.0` parsed it natively; see
    :func:`~supervision.detection.shapes.native_obb._parse_deprecated_native_obb_result`.
    Any other such response warns before the fallback. Its rows without a finite
    ordinary box take the bounds of their `obb`, and without `image` its rows load
    without masks. Each row is read once, and a native result whose `tracker_id`
    is on only some rows logs that once.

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
    rows_read_once = _read_rows_once(result)
    native_obb: _NativeOBBResult | None
    native_error: ValueError | None = None
    try:
        native_obb = _parse_native_obb_result(rows_read_once)
    except ValueError as error:
        native_error = error
    if native_error is not None:
        native_obb = _parse_deprecated_native_obb_result(rows_read_once, native_error)
    if native_obb is None:
        warn_deprecated(
            "The `oriented-object-detection` response failed native oriented-box "
            "validation and is parsed as ordinary detections without ordered "
            "corners or headings. This fallback is deprecated in `0.33.0` and "
            f"will raise `ValueError` from `0.36.0`. Original error: {native_error}"
        )
        return None, _ordinary_fallback_result(rows_read_once)
    # Neither pass logs a partial `tracker_id`, so a native result logs it here,
    # once; the ordinary parser of the fallback logs it itself.
    _log_partial_values(
        [row.get("tracker_id") for row in _native_rows(rows_read_once)], "tracker_id"
    )
    return native_obb, result
