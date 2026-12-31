"""Convert key point arrays between the skeleton-slot and the packed layout.

:class:`~supervision.key_points.core.KeyPoints` is skeleton-slot aligned: column ``j``
is joint ``j``, and a missing joint is ``[0, 0]``.
:class:`~supervision.detection.core.Detections` keeps the key points of each box packed
in ``data``: the present joints lead each row in skeleton order, padding trails,
``keypoints_class_id`` holds the skeleton slot of every joint, and only padding has the
class name ``""``. Code reading that layout counts the non-empty names to find where the
joints of a row end.

This module works on arrays and ``data`` dictionaries only, so both container modules
can import it without a cycle.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import numpy.typing as npt

from supervision.config import (
    KEYPOINT_ALIGNED_DATA_FIELDS,
    KEYPOINT_COVARIANCE_DATA_FIELD,
    KEYPOINT_PRECISION_CHOLESKY_DATA_FIELD,
    KEYPOINTS_CLASS_ID_DATA_FIELD,
    KEYPOINTS_CLASS_NAME_DATA_FIELD,
    KEYPOINTS_CONFIDENCE_DATA_FIELD,
    KEYPOINTS_VISIBLE_DATA_FIELD,
    KEYPOINTS_XY_DATA_FIELD,
)
from supervision.detection.shapes._typing import (
    _DetectionDataType,
    _DetectionDataValueType,
)

#: Largest skeleton width built from ``keypoints_class_id``. The ids come from model
#: responses, so the width must not follow them without a limit.
_MAX_KEYPOINT_SLOTS = 1024

#: Key point names of the COCO skeleton, in slot order.
_COCO_KEYPOINT_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

#: Class name that marks a padding slot in the packed layout.
_PADDING_CLASS_NAME = ""

#: Keys rebuilt from the key point container, never carried over as per-object data.
_PACKED_KEYS = (
    KEYPOINTS_XY_DATA_FIELD,
    KEYPOINTS_CONFIDENCE_DATA_FIELD,
    KEYPOINTS_CLASS_ID_DATA_FIELD,
    KEYPOINTS_VISIBLE_DATA_FIELD,
)


def _is_joint_aligned_covariance(
    value: _DetectionDataValueType, shape: tuple[int, int]
) -> bool:
    """Recognize per-joint covariance without reinterpreting per-object metadata.

    Examples:
        ```pycon
        >>> _is_joint_aligned_covariance(np.zeros((2, 3, 2, 2)), (2, 3))
        True
        >>> _is_joint_aligned_covariance(np.zeros((2, 2, 2)), (2, 3))
        False

        ```
    """
    try:
        return np.asarray(value).shape == (*shape, 2, 2)
    except ValueError:
        return False


def _has_joint_axis(
    key: str, value: _DetectionDataValueType, shape: tuple[int, int]
) -> bool:
    """Check whether joint selection may index an aligned `data` entry by joint.

    Entries without the `(n, m)` joint grid remain per-object metadata.

    Examples:
        ```pycon
        >>> grid = np.array([["a", "b", "c"], ["d", "e", "f"]], dtype=object)
        >>> _has_joint_axis("keypoints_class_name", grid, (2, 3))
        True
        >>> _has_joint_axis("keypoints_class_name", np.array(["a", "d"]), (2, 3))
        False

        ```
    """
    if key == KEYPOINT_COVARIANCE_DATA_FIELD:
        return _is_joint_aligned_covariance(value, shape)
    if key == KEYPOINTS_CLASS_NAME_DATA_FIELD:
        return np.asarray(value, dtype=object).shape == shape
    try:
        value_shape = np.asarray(value).shape
    except ValueError:
        # Ragged lists have no rectangular joint grid.
        return False
    if key == KEYPOINT_PRECISION_CHOLESKY_DATA_FIELD:
        return value_shape == (*shape, 3)
    return value_shape[:2] == shape


def _joint_aligned_keys(data: _DetectionDataType, shape: tuple[int, int]) -> list[str]:
    """List the optional `data` keys whose values follow the `(n, m)` joint grid.

    Key point names are left out: they are handled on their own.

    Examples:
        ```pycon
        >>> data = {"keypoint_visibility": np.zeros((2, 3)), "area": np.zeros(2)}
        >>> _joint_aligned_keys(data, (2, 3))
        ['keypoint_visibility']

        ```
    """
    keys = []
    for key in sorted(KEYPOINT_ALIGNED_DATA_FIELDS & data.keys()):
        if key == KEYPOINTS_CLASS_NAME_DATA_FIELD:
            continue
        if _has_joint_axis(key, data[key], shape):
            keys.append(key)
    return keys


def _joint_array(
    data: _DetectionDataType, key: str, shape: tuple[int, int], dtype: Any
) -> npt.NDArray[Any] | None:
    """Read an optional `(n, m)` entry of `data`, rejecting any other shape.

    Examples:
        ```pycon
        >>> data = {"keypoints_confidence": [[0.5, 0.25]]}
        >>> _joint_array(data, "keypoints_confidence", (1, 2), np.float32).tolist()
        [[0.5, 0.25]]
        >>> _joint_array(data, "keypoints_visible", (1, 2), bool) is None
        True

        ```
    """
    if key not in data:
        return None
    array = np.asarray(data[key], dtype=dtype)
    if array.shape != shape:
        raise ValueError(f"data['{key}'] must have shape {shape}, got {array.shape}.")
    return array


def _float_coordinates(values: npt.ArrayLike) -> npt.NDArray[np.floating[Any]]:
    """Read coordinates as floats, keeping a floating dtype and widening integers.

    Narrowing would turn a tiny coordinate into `[0, 0]`, which means missing, and
    would round integers above `2**24`.

    Examples:
        ```pycon
        >>> _float_coordinates([[1, 2]]).dtype
        dtype('float64')
        >>> _float_coordinates(np.array([[1e-50]], dtype=np.float32)).dtype
        dtype('float32')

        ```
    """
    array = np.asarray(values)
    if array.dtype.kind == "f":
        return array
    return array.astype(np.float64)


def _copy_object_data(
    data: _DetectionDataType, exclude: list[str]
) -> _DetectionDataType:
    """Copy the entries of `data`, leaving out the keys in `exclude`.

    List entries and object arrays can hold arrays, which a shallow copy would leave
    shared between the two containers, so entries are deep copied. An entry that
    cannot be deep copied, such as a list holding a lock, is copied one level deep
    instead, and its items stay shared.

    Examples:
        ```pycon
        >>> source = {"area": [np.zeros(1)], "keypoints_xy": 0}
        >>> copied = _copy_object_data(source, exclude=["keypoints_xy"])
        >>> sorted(copied), copied["area"][0] is source["area"][0]
        (['area'], False)
        >>> import threading
        >>> lock = threading.Lock()
        >>> _copy_object_data({"state": [lock]}, exclude=[])["state"][0] is lock
        True

        ```
    """
    copied = {}
    for key, value in data.items():
        if key in exclude:
            continue
        try:
            copied[key] = copy.deepcopy(value)
        except (TypeError, RuntimeError):
            if not isinstance(value, list | np.ndarray):
                copied[key] = value
                continue
            # The copy protocol preserves subclass attributes that list.copy drops.
            try:
                copied[key] = copy.copy(value)
            except (AttributeError, TypeError, RuntimeError, copy.Error):
                copied[key] = value.copy()
    return copied


def _keypoint_boxes(
    xy: npt.NDArray[Any], usable: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float32]:
    """Bound the usable joints of each skeleton, `[0, 0, 0, 0]` when it has none.

    Examples:
        ```pycon
        >>> xy = np.array([[[10, 20], [30, 40]], [[5, 5], [6, 6]]], dtype=np.float32)
        >>> usable = np.array([[True, True], [False, False]])
        >>> _keypoint_boxes(xy, usable).tolist()
        [[10.0, 20.0, 30.0, 40.0], [0.0, 0.0, 0.0, 0.0]]

        ```
    """
    x, y = xy[..., 0], xy[..., 1]
    x_min = np.min(np.where(usable, x, np.inf), axis=1, initial=np.inf)
    y_min = np.min(np.where(usable, y, np.inf), axis=1, initial=np.inf)
    x_max = np.max(np.where(usable, x, -np.inf), axis=1, initial=-np.inf)
    y_max = np.max(np.where(usable, y, -np.inf), axis=1, initial=-np.inf)
    boxes = np.stack((x_min, y_min, x_max, y_max), axis=1).astype(np.float32)
    boxes[~usable.any(axis=1)] = 0.0
    return boxes


def _take_joints(
    values: npt.NDArray[Any],
    columns: npt.NDArray[np.intp],
    valid: npt.NDArray[np.bool_],
    fill: Any = 0,
) -> npt.NDArray[Any]:
    """Reorder the joints of each row and overwrite the padding slots with `fill`.

    Examples:
        ```pycon
        >>> values = np.array([[1.0, 2.0, 3.0]])
        >>> columns = np.array([[0, 2, 1]])
        >>> valid = np.array([[True, True, False]])
        >>> _take_joints(values, columns, valid).tolist()
        [[1.0, 3.0, 0.0]]

        ```
    """
    index = columns.reshape(columns.shape + (1,) * (values.ndim - 2))
    packed = np.take_along_axis(values, index, axis=1)
    packed[~valid] = fill
    return packed


def _named_joints(names: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
    """Distinguish joint names from text or byte padding without decoding bytes.

    Examples:
        ```pycon
        >>> _named_joints(np.array(["", b"", b"tip"], dtype=object)).tolist()
        [False, False, True]

        ```
    """
    named: npt.NDArray[np.bool_] = (names != _PADDING_CLASS_NAME) & (names != b"")
    return named


def _pack_keypoints(
    xy: npt.NDArray[Any],
    confidence: npt.NDArray[np.float32] | None,
    visible: npt.NDArray[np.bool_] | None,
    data: _DetectionDataType,
) -> _DetectionDataType:
    """Build `Detections.data` from skeleton-slot key point arrays.

    A joint is missing when its x/y is `[0, 0]` or not finite; missing joints are
    left out and the others move to the front of their row.

    Args:
        xy: `(n, m, 2)` or `(n, m, 3)` coordinates; only x/y are kept.
        confidence: `(n, m)` scores, or `None`, which gives every present joint `1.0`.
        visible: `(n, m)` flags, or `None`, which writes no visibility entry.
        data: Per-object and joint-aligned entries of the key points.

    Returns:
        Joint-aligned visibility and uncertainty move with the coordinates. Per-object
        entries are copied unchanged. The five `keypoints_*` keys are rebuilt, with
        slot numbers replacing empty text or byte names on present joints.

    Examples:
        ```pycon
        >>> xy = np.array([[[10, 20], [0, 0], [30, 40]]], dtype=np.float32)
        >>> packed = _pack_keypoints(xy, None, None, {})
        >>> packed["keypoints_xy"].tolist()
        [[[10.0, 20.0], [30.0, 40.0], [0.0, 0.0]]]
        >>> packed["keypoints_class_id"].tolist()
        [[0, 2, 0]]

        ```
    """
    count, width = xy.shape[:2]
    shape = (count, width)
    present = np.isfinite(xy[..., :2]).all(axis=-1) & ~(xy[..., :2] == 0).all(axis=-1)
    columns = np.argsort(~present, axis=1, kind="stable")
    valid = np.arange(width) < present.sum(axis=1, keepdims=True)

    aligned = _joint_aligned_keys(data, shape)
    exclude = [*aligned, *_PACKED_KEYS, KEYPOINTS_CLASS_NAME_DATA_FIELD]
    packed = _copy_object_data(data, exclude=exclude)
    for key in aligned:
        packed[key] = _take_joints(np.asarray(data[key]), columns, valid)

    # A present joint needs a non-empty name, or readers would take it for padding.
    names = columns.astype(str).astype(object)
    source_names = _joint_array(data, KEYPOINTS_CLASS_NAME_DATA_FIELD, shape, object)
    if source_names is not None:
        source_names = _take_joints(source_names, columns, valid, _PADDING_CLASS_NAME)
        names = np.where(_named_joints(source_names), source_names, names)
    names[~valid] = _PADDING_CLASS_NAME

    scores = valid.astype(np.float32)
    if confidence is not None:
        scores = _take_joints(confidence, columns, valid).astype(np.float32)
    if visible is not None:
        packed[KEYPOINTS_VISIBLE_DATA_FIELD] = _take_joints(visible, columns, valid)

    points = _take_joints(xy[..., :2], columns, valid)
    packed[KEYPOINTS_XY_DATA_FIELD] = _float_coordinates(points)
    packed[KEYPOINTS_CONFIDENCE_DATA_FIELD] = scores
    packed[KEYPOINTS_CLASS_ID_DATA_FIELD] = np.where(valid, columns, 0).astype(int)
    packed[KEYPOINTS_CLASS_NAME_DATA_FIELD] = names
    return packed


def _skeleton_slots(
    ids: npt.NDArray[Any] | None, real: npt.NDArray[np.bool_]
) -> tuple[npt.NDArray[np.intp], int]:
    """Resolve the skeleton column of every cell and the width that holds them.

    Without ids the cells stay in their columns.

    Raises:
        ValueError: If a real joint has an id that is not a finite whole number of
            at least 0, one row repeats an id, or the ids widen the rows beyond
            `_MAX_KEYPOINT_SLOTS` columns.

    Examples:
        ```pycon
        >>> real = np.array([[True, True, False]])
        >>> columns, slots = _skeleton_slots(np.array([[0, 2, 0]]), real)
        >>> columns.tolist(), slots
        ([[0, 2, 0]], 3)
        >>> _skeleton_slots(None, real)[1]
        3

        ```
    """
    width = real.shape[1]
    if ids is None:
        return np.broadcast_to(np.arange(width), real.shape), width

    whole_numbers = f"data['{KEYPOINTS_CLASS_ID_DATA_FIELD}'] must hold whole numbers."
    # An object array is read as plain numbers first: casting it to float could
    # overflow, or round a fractional id to a whole one.
    if ids.dtype.kind == "O":
        for value in ids.flat:
            # Unwrap scalar arrays before NumPy can promote a boolean to an integer.
            if isinstance(value, np.ndarray) and value.ndim == 0:
                value = value[()]
            # Boolean ids are invalid even in padding, as for a boolean array.
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(whole_numbers)
        numbers = np.array(ids[real].tolist())
        if numbers.dtype.kind not in "iuf":
            raise ValueError(whole_numbers)
        ids = np.zeros(real.shape, dtype=numbers.dtype)
        ids[real] = numbers
    # Boolean, complex, text and time ids would lose information or meaning in a
    # cast: a boolean array is a mask, not a list of ids.
    if ids.dtype.kind not in "iuf":
        raise ValueError(whole_numbers)
    # Numeric ids are checked in their own dtype: converting first could round a
    # fractional id to a whole one.
    real_ids = ids[real]
    if not (np.isfinite(real_ids).all() and (real_ids % 1 == 0).all()):
        raise ValueError(whole_numbers)
    if (real_ids < 0).any():
        raise ValueError(f"data['{KEYPOINTS_CLASS_ID_DATA_FIELD}'] must not be < 0.")
    # `max(initial=-1)` would overflow on unsigned ids.
    needed = int(real_ids.max()) + 1 if real_ids.size else 0
    slots = max(width, needed)
    # The stored width is already allocated, so only ids that widen it are limited.
    if slots > max(width, _MAX_KEYPOINT_SLOTS):
        raise ValueError(
            f"data['{KEYPOINTS_CLASS_ID_DATA_FIELD}'] needs {slots} key points per "
            f"object, more than the limit of {_MAX_KEYPOINT_SLOTS}."
        )
    columns = np.where(real, ids, 0).astype(np.intp)
    cells = np.nonzero(real)[0] * slots + columns[real]
    if np.unique(cells).size != cells.size:
        raise ValueError(
            f"data['{KEYPOINTS_CLASS_ID_DATA_FIELD}'] repeats an id within one object."
        )
    return columns, slots


def _is_coco_skeleton(ids: npt.NDArray[np.intp], names: npt.NDArray[Any]) -> bool:
    """Check that there are joints and each sits at its COCO slot under its name.

    Names alone are not enough: a custom skeleton may reuse COCO names in another
    order, and widening it would draw COCO edges between the wrong joints.

    Examples:
        ```pycon
        >>> _is_coco_skeleton(np.array([0, 2]), np.array(["nose", "right_eye"]))
        True
        >>> _is_coco_skeleton(np.array([0, 2]), np.array(["nose", "left_eye"]))
        False

        ```
    """
    if ids.size == 0 or ids.max() >= len(_COCO_KEYPOINT_NAMES):
        return False
    expected = np.array(_COCO_KEYPOINT_NAMES)[ids]
    # COCO names are ASCII, so compare their bytes without decoding custom names.
    return bool(((expected == names) | (expected.astype("S") == names)).all())


def _scatter_joints(
    values: npt.NDArray[Any],
    real: npt.NDArray[np.bool_],
    columns: npt.NDArray[np.intp],
    slots: int,
    fill: Any = 0,
) -> npt.NDArray[Any]:
    """Write the real joints of each row into their skeleton columns.

    Examples:
        ```pycon
        >>> values = np.array([[1.0, 2.0, 0.0]])
        >>> real = np.array([[True, True, False]])
        >>> columns = np.array([[0, 2, 0]])
        >>> _scatter_joints(values, real, columns, 3).tolist()
        [[1.0, 0.0, 2.0]]

        ```
    """
    shape = (len(values), slots, *values.shape[2:])
    scattered = np.full(shape, fill, dtype=values.dtype)
    rows, cells = np.nonzero(real)
    scattered[rows, columns[rows, cells]] = values[rows, cells]
    return scattered


def _unpack_keypoints(
    data: _DetectionDataType,
) -> tuple[
    npt.NDArray[np.floating[Any]],
    npt.NDArray[np.float32] | None,
    npt.NDArray[np.bool_] | None,
    _DetectionDataType,
]:
    """Rebuild skeleton-slot key point arrays from packed `Detections.data`.

    A cell is a joint when its class name is not `""`; without names, when its x/y
    is not `[0, 0]`.

    Args:
        data: Data of the detections, holding at least `keypoints_xy`.

    Returns:
        The `(n, m, 2)` coordinates, the `(n, m)` confidence and visibility arrays
        when stored, and the data of the key points.

    Raises:
        ValueError: If `keypoints_xy` is missing, an entry has the wrong shape, or
            the class ids cannot be placed in a skeleton.

    Examples:
        ```pycon
        >>> data = {
        ...     "keypoints_xy": np.array([[[10, 20], [30, 40]]]),
        ...     "keypoints_class_id": np.array([[0, 2]]),
        ... }
        >>> xy, confidence, visible, rest = _unpack_keypoints(data)
        >>> xy.tolist()
        [[[10.0, 20.0], [0.0, 0.0], [30.0, 40.0]]]
        >>> confidence is None, visible is None, rest
        (True, True, {})

        ```
    """
    if KEYPOINTS_XY_DATA_FIELD not in data:
        raise ValueError(
            f"Detections hold no key points: data['{KEYPOINTS_XY_DATA_FIELD}'] "
            "is missing."
        )
    xy = _float_coordinates(data[KEYPOINTS_XY_DATA_FIELD])
    if xy.ndim != 3 or xy.shape[2] != 2:
        raise ValueError(
            f"data['{KEYPOINTS_XY_DATA_FIELD}'] must have shape (n, m, 2), "
            f"got {xy.shape}."
        )
    shape = (xy.shape[0], xy.shape[1])
    names = _joint_array(data, KEYPOINTS_CLASS_NAME_DATA_FIELD, shape, object)
    real = ~(xy == 0).all(axis=-1)
    if names is not None:
        real = _named_joints(names)
    # Preserve booleans in mixed lists until validation, keeping numeric arrays native.
    raw_ids = data.get(KEYPOINTS_CLASS_ID_DATA_FIELD)
    id_dtype = object if isinstance(raw_ids, list) else None
    ids = _joint_array(data, KEYPOINTS_CLASS_ID_DATA_FIELD, shape, id_dtype)
    columns, slots = _skeleton_slots(ids, real)
    # Trailing joints missing from every object would hide that the pose is COCO,
    # whose default skeleton is looked up by the key point count.
    if ids is not None and names is not None:
        if _is_coco_skeleton(columns[real], names[real]):
            slots = max(slots, len(_COCO_KEYPOINT_NAMES))

    aligned = _joint_aligned_keys(data, shape)
    exclude = [*aligned, *_PACKED_KEYS, KEYPOINTS_CLASS_NAME_DATA_FIELD]
    unpacked = _copy_object_data(data, exclude=exclude)
    for key in aligned:
        value = np.asarray(data[key])
        unpacked[key] = _scatter_joints(value, real, columns, slots)
    if names is not None:
        unpacked[KEYPOINTS_CLASS_NAME_DATA_FIELD] = _scatter_joints(
            names, real, columns, slots, _PADDING_CLASS_NAME
        )

    confidence = _joint_array(data, KEYPOINTS_CONFIDENCE_DATA_FIELD, shape, np.float32)
    if confidence is not None:
        confidence = _scatter_joints(confidence, real, columns, slots)
    visible = _joint_array(data, KEYPOINTS_VISIBLE_DATA_FIELD, shape, bool)
    if visible is not None:
        visible = _scatter_joints(visible, real, columns, slots)
    return _scatter_joints(xy, real, columns, slots), confidence, visible, unpacked
