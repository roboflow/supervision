"""Select first observations of raw tracker IDs within a frame.

Purpose: Keep the first row for each tracker ID eligible for line counting.
Scope: Operate on one frame of IDs using NumPy. The caller owns integer state
    keys, history eviction, and crossing counts.
Usage: Call :func:`~supervision.detection.zones._track_ids._first_confirmed_rows`
    with a one-dimensional array of IDs. A caller that already has the mask of
    negative IDs for history eviction can pass it to reuse that comparison.
Outputs: Ascending indices into the original frame and a boolean mask marking
    negative IDs. The input IDs are left intact.
Failure: NumPy comparison and sorting errors propagate to the caller.
Used by: :meth:`~supervision.detection.zones.line_zone.LineZone.trigger` when
    marking the first copy of each raw ID before checking anchor geometry.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def _first_confirmed_rows(
    tracker_id: npt.NDArray[np.number[Any]],
    *,
    unconfirmed: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
    """Return the first occurrence of each raw ID in frame order.

    Args:
        tracker_id: One-dimensional array of tracker IDs.
        unconfirmed: Precomputed mask of negative IDs, when the caller uses it
            to update track history before deduplicating rows.

    Returns:
        Ascending row indices for the first copy of each ID outside the
        negative-ID mask, and the mask itself.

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
