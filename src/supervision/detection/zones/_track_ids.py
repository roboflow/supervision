"""Validate state keys and select first observations within a frame.

Purpose: Give zones and traces a shared rule for converting IDs into state keys.
Scope: Operate on one frame of IDs using NumPy. Zones manage crossing history.
Usage: Call :func:`~supervision.detection.zones._track_ids._integral_keys` with
    per-detection IDs. For first-copy selection, pass the resulting keys and the
    inverse of the usable mask to
    :func:`~supervision.detection.zones._track_ids._first_confirmed_rows`.
Outputs: Integer keys and a usable-ID mask, or first-copy row indices in frame
    order and the exclusion mask. The input IDs are left intact.
Failure: Unusable IDs have a false usable flag. NumPy comparison and sorting
    errors in first-copy selection propagate to the caller.
Used by: :class:`~supervision.detection.zones.line_zone.LineZone`,
    :class:`~supervision.detection.zones.polygon_zone.PolygonZone`,
    :class:`~supervision.annotators.core.TraceAnnotator`, and
    :class:`~supervision.annotators.utils.Trace`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

_INT64_LIMITS = np.iinfo(np.int64)


def _object_integral_key(value: object) -> int | None:
    """Convert one id held in an object array into an `int64` key, or `None`.

    Accepts the values a numeric id array would hold: integers and finite
    integral floats, NumPy scalars included, that fit `int64`. Booleans, temporal
    scalars, strings, `None` and any other object are unusable.

    Args:
        value: One element of an object-dtype id array.

    Returns:
        The integer key, or `None` when the value cannot name one object.
    """
    # NumPy classifies timedelta64 as an integer scalar, but it is never an ID.
    if isinstance(value, (bool, np.bool_, np.timedelta64)):
        return None
    if isinstance(value, (int, np.integer)):
        key = int(value)
    elif isinstance(value, (float, np.floating)) and np.isfinite(value):
        if value != np.trunc(value):
            return None
        key = int(value)
    else:
        return None
    return key if _INT64_LIMITS.min <= key <= _INT64_LIMITS.max else None


def _integral_keys(
    values: npt.ArrayLike | None, count: int, allow_negative: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Convert per-detection ids into integer dictionary keys without ever raising.

    Integer ids are used as they are and integral floats such as `3.0` become
    `3`. Float validation retains the input precision. Ids that cannot name one
    object reliably are marked unusable instead:
    non-numeric or boolean arrays, masked, non-finite or fractional values,
    values that do not fit `int64`, and negative values unless `allow_negative`
    is set.
    Object arrays are judged value by value, so a placeholder such as `None`
    marks only its own detection unusable.

    Args:
        values: Per-detection ids, or `None` when the detections carry none.
        count: Number of detections, used when `values` is `None`.
        allow_negative: Whether negative ids are usable keys.

    Returns:
        A pair of arrays of length `count`: the `int64` keys, `0` where unusable,
        and a mask marking which keys are usable.
    """
    if values is None:
        return np.zeros(count, dtype=np.int64), np.zeros(count, dtype=bool)
    # `asarray` drops a masked array's mask, so read it first: masked ids are unusable.
    masked = np.ma.getmaskarray(values) if np.ma.isMaskedArray(values) else None
    ids = np.asarray(values)
    kind = ids.dtype.kind
    if kind == "O":
        # Object arrays can mix ids with placeholders such as `None`, and NumPy
        # cannot type-check their elements in bulk; numeric arrays stay vectorized.
        object_keys = [_object_integral_key(value) for value in ids.tolist()]
        usable = np.array([key is not None for key in object_keys], dtype=bool)
        ids = np.array(
            [0 if key is None else key for key in object_keys], dtype=np.int64
        )
    elif kind not in "iuf":
        return np.zeros(len(ids), dtype=np.int64), np.zeros(len(ids), dtype=bool)
    elif kind == "i":
        usable = np.ones(len(ids), dtype=bool)
    elif kind == "u":
        usable = ids <= np.iinfo(np.int64).max
    else:
        # Fractional ids would collapse onto one key when truncated, and values
        # outside int64 cannot be cast to it, so both are unusable. Compare in
        # at least float64 so the bounds never narrow to a small float type.
        # Widening a signaling NaN can itself raise, so mask it before the cast.
        usable = np.isfinite(ids)
        finite = np.where(usable, ids, 0).astype(
            np.result_type(ids.dtype, np.float64), copy=False
        )
        usable &= (
            (finite == np.trunc(finite)) & (finite >= -(2.0**63)) & (finite < 2.0**63)
        )
        ids = np.where(usable, finite, 0.0)
    if not allow_negative:
        usable &= ids >= 0
    if masked is not None:
        usable &= ~masked
    keys = np.where(usable, ids, 0).astype(np.int64)
    return keys, usable


def _first_confirmed_rows(
    tracker_id: npt.NDArray[np.number[Any]],
    *,
    unconfirmed: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """Return the first occurrence of each eligible ID in frame order.

    Args:
        tracker_id: One-dimensional array of tracker IDs or validated keys.
        unconfirmed: Mask of rows to exclude. Defaults to masking negative IDs.

    Returns:
        Ascending row indices for the first copy of each ID outside the
        exclusion mask, and the mask itself.

    Example:
        ```pycon
        >>> rows, unconfirmed = _first_confirmed_rows(np.array([8, -1, 3, 8]))
        >>> rows.tolist(), unconfirmed.tolist()
        ([0, 2], [False, True, False, False])

        ```
    """
    if unconfirmed is None:
        unconfirmed = tracker_id < 0
    confirmed_rows = np.flatnonzero(~unconfirmed)
    _, first_copies = np.unique(tracker_id[confirmed_rows], return_index=True)
    # NumPy returns first-copy offsets in ID order. Sort them back into frame order.
    first_copies.sort()
    return confirmed_rows[first_copies], unconfirmed
