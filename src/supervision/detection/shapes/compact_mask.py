"""Crop-RLE compact mask storage for memory-efficient instance segmentation.

Dense ``(N, H, W)`` boolean masks use O(N·H·W) memory, which becomes
prohibitive for aerial imagery (e.g. 1000 objects x 4K image ~ 8.3 GB).
:class:`~supervision.detection.shapes.compact_mask.CompactMask` stores each mask as a
run-length encoding of its crop, reducing typical usage to tens of
MB.

Each mask stores its own crop offset and shape.
:meth:`~supervision.detection.shapes.compact_mask.CompactMask.from_dense` uses
caller-supplied boxes to select crops, while
:meth:`~supervision.detection.core.Detections.to_compact_masks` uses the bounds
of each dense mask's foreground.

CompactMask reduces memory footprint but does not improve computational speed. The
ingestion path (base48 decode, column split, RLE trim) is Python-level and is typically
slower than the dense NumPy path. The primary benefit is memory savings for large images
with many sparse masks.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import pairwise
from typing import Any, cast, overload

import numpy as np
import numpy.typing as npt

from supervision.detection.shapes._typing import _is_bool_list, _is_scalar_row_index

# _base48_decode and _delta_decode are private to the COCO RLE codec. They
# live in converters.py and are shared by public conversion helpers here and
# in that module.
from supervision.detection.shapes.converters import (
    _base48_decode,
    _base48_encode,
    _delta_decode,
    _delta_encode,
    _mask_to_rle_counts,
    _require_whole_rle_counts,
    _rle_counts_to_mask,
    polygon_to_mask,
    polygon_to_xyxy,
)
from supervision.image.ops import _true_bounds
from supervision.utils.internal import warn_deprecated

#: Foreground runs summed per ``np.add.reduceat`` call in ``CompactMask.area``.
#: Keeps its int64 copy near 512 KiB (more only for a single mask with more runs)
#: instead of the whole collection's RLE payload; on fragmented masks, chunks
#: this size also beat one large copy.
_AREA_CHUNK_RUNS = 1 << 16


def _rle_area(rle: npt.NDArray[np.int32]) -> int:
    """Return the number of ``True`` pixels in a run-length encoded mask.

    Args:
        rle: int32 array of run lengths as produced by
            :func:`~supervision.detection.shapes.converters._mask_to_rle_counts`.

    Returns:
        Total number of ``True`` pixels.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _rle_area
        >>> rle = np.array([1, 2, 1, 1, 1], dtype=np.int32)
        >>> _rle_area(rle)
        3

        ```
    """
    return int(np.sum(rle[1::2]))


def _foreground_column_spans(
    rle: npt.NDArray[np.int32], crop_height: int, *, crop_width: int | None = None
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
]:
    """Return each non-empty foreground run with the columns it spans.

    Args:
        rle: F-order run lengths of a crop, starting with background.
        crop_height: Height of the crop.
        crop_width: If provided, truncate overlong runs at the crop boundary.

    Returns:
        Flat start, exclusive flat stop, first column and number of columns of
        every non-empty foreground run.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     _foreground_column_spans,
        ... )
        >>> spans = _foreground_column_spans(np.array([1, 4, 1], dtype=np.int32), 3)
        >>> [span.tolist() for span in spans]
        [[1], [5], [0], [2]]

        ```
    """
    ends = np.cumsum(rle, dtype=np.int64)
    if crop_width is not None:
        np.minimum(ends, crop_height * crop_width, out=ends)
    starts, stops = ends[:-1:2], ends[1::2]
    nonempty = stops > starts
    starts, stops = starts[nonempty], stops[nonempty]
    first_columns = starts // crop_height
    counts = (stops - 1) // crop_height - first_columns + 1
    return starts, stops, first_columns, counts


def _rle_to_column_intervals(
    rle: npt.NDArray[np.int32],
    crop_height: int,
    offset: npt.NDArray[np.int32],
) -> npt.NDArray[np.int64]:
    """Extract foreground `(x, y_start, y_stop)` intervals in image coordinates.

    Split foreground runs only at column boundaries. Background runs, including entire
    empty columns, are skipped without allocating pixels or per-column lists. Work and
    storage scale with foreground runs plus the columns they cross.

    Use :func:`~supervision.detection.shapes.compact_mask._rle_split_cols` for crop work
    that needs per-column run lists; use this helper when vectorized ``(K, 3)``
    foreground intervals are needed.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     _rle_to_column_intervals,
        ... )
        >>> rle = np.array([1, 2, 2, 1], dtype=np.int32)
        >>> offset = np.array([10, 20], dtype=np.int32)
        >>> _rle_to_column_intervals(rle, crop_height=3, offset=offset)
        array([[10, 21, 23],
               [11, 22, 23]])

        ```
    """
    starts, stops, first_columns, counts = _foreground_column_spans(rle, crop_height)
    if len(starts) == 0:
        return np.empty((0, 3), dtype=np.int64)

    run_indices = np.repeat(np.arange(len(starts)), counts)
    within_run = np.arange(int(counts.sum())) - np.repeat(
        np.cumsum(counts) - counts, counts
    )
    columns = first_columns[run_indices] + within_run
    column_origins = columns * crop_height
    row_starts = np.maximum(starts[run_indices] - column_origins, 0)
    row_stops = np.minimum(stops[run_indices] - column_origins, crop_height)
    return np.column_stack(
        (
            columns + int(offset[0]),
            row_starts + int(offset[1]),
            row_stops + int(offset[1]),
        )
    )


def _rle_counts_int32(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.int32]:
    """Split oversized runs with zero opposite runs to preserve int32 RLE storage.

    A sparse union crop can exceed 2**31 pixels even when its input crops are tiny.
    Zero-length runs keep the foreground/background parity across each split. Only
    the (typically zero or one) oversized runs are visited in Python; the runs
    between them are copied in bulk through NumPy slicing.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _rle_counts_int32
        >>> limit = np.iinfo(np.int32).max
        >>> _rle_counts_int32(np.array([1, limit + 5], dtype=np.int64)).tolist()
        [1, 2147483647, 0, 5]

        ```
    """
    limit = np.iinfo(np.int32).max
    oversized = np.flatnonzero(counts > limit)
    if len(oversized) == 0:
        return counts.astype(np.int32)

    split_counts: list[int] = []
    previous_end = 0
    for index in oversized.tolist():
        split_counts.extend(counts[previous_end:index].tolist())
        count = int(counts[index])
        while count > limit:
            split_counts.extend((limit, 0))
            count -= limit
        split_counts.append(count)
        previous_end = index + 1
    split_counts.extend(counts[previous_end:].tolist())
    return np.array(split_counts, dtype=np.int32)


def _run_bounds(
    starts: npt.NDArray[np.integer],
    stops: npt.NDArray[np.integer],
    apart: npt.NDArray[np.bool_] | None = None,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Flag the sorted intervals that open and close each run of abutting intervals.

    An interval continues the previous run when it starts exactly where that one
    stops, unless ``apart`` flags it; a merged run keeps the start of its first
    interval and the stop of its last.

    Args:
        starts: Start of each interval, sorted ascending.
        stops: Exclusive stop of each interval.
        apart: Optional flags, one per interval after the first, that force the
            interval to open a new run.

    Returns:
        Masks selecting the run starts from ``starts`` and the run stops from
        ``stops``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _run_bounds
        >>> opens, closes = _run_bounds(np.array([0, 2, 5]), np.array([2, 4, 6]))
        >>> opens.tolist(), closes.tolist()
        ([True, False, True], [False, True, True])

        ```
    """
    opens = np.ones(len(starts), dtype=bool)
    opens[1:] = starts[1:] != stops[:-1]
    if apart is not None:
        opens[1:] |= apart
    closes = np.ones(len(starts), dtype=bool)
    closes[:-1] = opens[1:]
    return opens, closes


def _intervals_to_rle_counts(
    starts: npt.NDArray[np.int64],
    stops: npt.NDArray[np.int64],
    total: int,
) -> npt.NDArray[np.int32]:
    """Encode foreground pixel intervals as canonical F-order RLE counts.

    Abutting intervals are merged first, so no zero-length run separates two
    foreground runs; the counts then equal what a dense encoder emits for the same
    pixels. Oversized runs are split last by
    :func:`~supervision.detection.shapes.compact_mask._rle_counts_int32`.

    Args:
        starts: Flat start index of each non-empty foreground interval, sorted
            ascending.
        stops: Exclusive flat stop index of each interval. Intervals must not
            overlap, but one may start where the previous one stops.
        total: Number of pixels the counts must cover.

    Returns:
        int32 run lengths starting with a background run.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     _intervals_to_rle_counts,
        ... )
        >>> starts = np.array([1, 4], dtype=np.int64)
        >>> stops = np.array([4, 6], dtype=np.int64)
        >>> _intervals_to_rle_counts(starts, stops, total=8).tolist()
        [1, 5, 2]

        ```
    """
    opens_run, closes_run = _run_bounds(starts, stops)
    starts, stops = starts[opens_run], stops[closes_run]

    counts = np.empty(2 * len(starts) + 1, dtype=np.int64)
    counts[::2] = np.concatenate((starts, [total])) - np.concatenate(([0], stops))
    counts[1::2] = stops - starts
    if counts[-1] == 0:
        counts = counts[:-1]
    return _rle_counts_int32(counts)


def _validate_uniform_image_shape(
    masks_list: list[CompactMask], action: str
) -> tuple[int, int]:
    """Ensure every mask in a list shares one image shape before a collection op.

    Shared by :meth:`~supervision.detection.shapes.compact_mask.CompactMask.merge`
    and :func:`~supervision.detection.shapes.compact_mask._compact_mask_union` so both
    raise the same error for an empty list or mismatched shapes.

    Args:
        masks_list: List of
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` objects to
            validate.
        action: Present-tense verb naming the caller's operation, used in the
            raised error message (e.g. ``"merge"`` or ``"union"``).

    Returns:
        The ``image_shape`` shared by every mask in ``masks_list``.

    Raises:
        ValueError: If ``masks_list`` is empty.
        ValueError: If image shapes differ.
    """
    if not masks_list:
        raise ValueError(f"Cannot {action} an empty list of CompactMask objects.")

    image_shape = masks_list[0]._image_shape
    for cm in masks_list[1:]:
        if cm._image_shape != image_shape:
            raise ValueError(
                f"Cannot {action} CompactMask objects with different image "
                f"shapes: {image_shape} vs {cm._image_shape}"
            )
    return image_shape


#: Interval extraction holds several int64 arrays per foreground column interval.
#: Estimate work from RLE runs plus crop widths, including column-crossing runs,
#: then count each mask's exact intervals when that estimate trips.
#: Interval work allowed per union-bbox pixel before the dense fallback is used.
#: The value was chosen conservatively from a cost estimate, not a measured
#: crossover. Compare against the union canvas, so simple overlapping masks cannot
#: dilute it.
_DENSE_FALLBACK_WORK_PER_BBOX_PIXEL = 1 / 16

#: Cap on the union's bounding-box area (pixels) for the dense fallback. Above
#: this, the interval path avoids allocating a canvas spanning distant crops.
#: Within the cap, even an image-sized bbox can use the cheaper dense path.
_DENSE_FALLBACK_MAX_PIXELS = 16 * 1024 * 1024


def _union_bbox(masks_list: list[CompactMask]) -> tuple[int, int, int, int]:
    """Return the loose ``(x_min, y_min, width, height)`` spanning every input crop.

    Reads only ``_offsets`` and ``_crop_shapes`` — no RLE decode, no interval
    extraction — so it is cheap enough to call before choosing a union
    strategy. Unlike the tight foreground bbox the union itself produces,
    this may include background padding from loose input boxes.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     CompactMask,
        ...     _union_bbox,
        ... )
        >>> masks = np.zeros((1, 10, 10), dtype=bool)
        >>> masks[0, 3:7, 2:6] = True
        >>> xyxy = np.array([[2, 3, 5, 6]], dtype=np.float32)
        >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
        >>> _union_bbox([cm])
        (2, 3, 4, 4)

        ```
    """
    nonempty = [cm for cm in masks_list if len(cm._rles) > 0]
    if not nonempty:
        return 0, 0, 1, 1
    x1 = np.concatenate([cm._offsets[:, 0] for cm in nonempty]).astype(
        np.int64, copy=False
    )
    y1 = np.concatenate([cm._offsets[:, 1] for cm in nonempty]).astype(
        np.int64, copy=False
    )
    widths = np.concatenate([cm._crop_shapes[:, 1] for cm in nonempty]).astype(
        np.int64, copy=False
    )
    heights = np.concatenate([cm._crop_shapes[:, 0] for cm in nonempty]).astype(
        np.int64, copy=False
    )
    x_min, y_min = int(x1.min()), int(y1.min())
    width = int((x1 + widths).max()) - x_min
    height = int((y1 + heights).max()) - y_min
    return x_min, y_min, width, height


def _should_union_densely(
    masks_list: list[CompactMask],
    bbox_width: int,
    bbox_height: int,
) -> bool:
    """Flag mask sets whose estimated interval work favors bounded dense union.

    Compare interval work with the union canvas, not summed input areas. Adding
    simple overlapping masks must not hide a fragmented member's interval cost.
    Crop widths bound the additional splits when a foreground run crosses columns.
    The first pass reads only RLE lengths and crop shapes, so it costs O(number of
    masks). Only when that estimate reaches the threshold does a second pass count
    each mask's exact foreground column intervals from its run boundaries, without
    decoding any pixels, so a loose crop with few intervals, such as one line
    inside a wide box, is not mistaken for fragmentation.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     CompactMask, _should_union_densely)
        >>> solid = np.ones((1, 20, 20), dtype=bool)
        >>> xyxy = np.array([[0, 0, 19, 19]], dtype=np.float32)
        >>> cm = CompactMask.from_dense(solid, xyxy, image_shape=(22, 22))
        >>> _should_union_densely([cm], 20, 20)
        False
        >>> checkerboard = np.indices((20, 20)).sum(axis=0) % 2 == 0
        >>> cm = CompactMask.from_dense(checkerboard[None], xyxy, image_shape=(22, 22))
        >>> _should_union_densely([cm], 20, 20)
        True

        ```
    """
    bbox_area = bbox_width * bbox_height
    if bbox_area > _DENSE_FALLBACK_MAX_PIXELS:
        return False
    threshold = _DENSE_FALLBACK_WORK_PER_BBOX_PIXEL * bbox_area
    total_runs = sum(len(rle) for cm in masks_list for rle in cm._rles)
    # int64 because the platform integer is int32 on Windows with NumPy 1.x.
    column_splits = sum(
        int(cm._crop_shapes[:, 1].sum(dtype=np.int64)) for cm in masks_list
    )
    if total_runs + column_splits < threshold:
        return False

    # The cheap estimate tripped: count the exact intervals before going dense.
    interval_work = 0
    for cm in masks_list:
        for rle, shape in zip(cm._rles, cm._crop_shapes):
            spans = _foreground_column_spans(rle, int(shape[0]))[3]
            interval_work += int(spans.sum())
        if interval_work >= threshold:
            return True
    return False


def _empty_union(image_shape: tuple[int, int]) -> CompactMask:
    """Return the canonical all-background union: a 1x1 crop at the image origin.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.compact_mask import _empty_union
        >>> _empty_union((10, 20)).shape
        (1, 10, 20)

        ```
    """
    return CompactMask(
        [np.array([1], dtype=np.int32)],
        np.ones((1, 2), dtype=np.int32),
        np.zeros((1, 2), dtype=np.int32),
        image_shape,
    )


def _dense_union(
    masks_list: list[CompactMask],
    x_min: int,
    y_min: int,
    bbox_width: int,
    bbox_height: int,
    image_shape: tuple[int, int],
) -> CompactMask:
    """Union fragmented masks via a bbox-local dense OR, retightened afterward.

    Decodes each input crop and ORs it into a canvas sized to the loose union
    bbox (bounded by :data:`_DENSE_FALLBACK_MAX_PIXELS`), then trims to the
    actual foreground extent so the result has the
    same tight-crop convention as the interval path.

    Example:
        ```pycon
        >>> mask = np.ones((1, 2, 2), dtype=bool)
        >>> xyxy = np.array([[0, 0, 1, 1]], dtype=np.float32)
        >>> compact = CompactMask.from_dense(mask, xyxy, image_shape=(4, 4))
        >>> _dense_union([compact], 0, 0, 2, 2, (4, 4))._crop_shapes.tolist()
        [[2, 2]]

        ```
    """
    canvas = np.zeros((bbox_height, bbox_width), dtype=np.bool_)
    for cm in masks_list:
        for rle, shape, offset in zip(cm._rles, cm._crop_shapes, cm._offsets):
            crop_h, crop_w = int(shape[0]), int(shape[1])
            local = _rle_counts_to_mask(rle, crop_h, crop_w)
            ox, oy = int(offset[0]) - x_min, int(offset[1]) - y_min
            canvas[oy : oy + crop_h, ox : ox + crop_w] |= local
            del local

    bounds = _true_bounds(canvas)
    if bounds is None:
        return _empty_union(image_shape)
    x0, y0, x1, y1 = bounds
    tight = canvas[y0:y1, x0:x1]
    return CompactMask(
        [_mask_to_rle_counts(tight)],
        np.array([[tight.shape[0], tight.shape[1]]], dtype=np.int32),
        np.array([[x_min + x0, y_min + y0]], dtype=np.int32),
        image_shape,
    )


def _compact_mask_union(masks_list: list[CompactMask]) -> CompactMask:
    """Reduce a list of :class:`~supervision.detection.shapes.compact_mask.CompactMask`
    objects to one tight union mask.

    Used by NMM for both its evolving candidate and its final output, and by
    detection-group merging for the final per-group mask. Works directly on
    ``masks_list`` instead of first allocating an intermediate merged
    :class:`~supervision.detection.shapes.compact_mask.CompactMask`, since only the
    union is ever needed. All stored
    foreground is retained regardless of the detection boxes. A list whose
    masks are all all-background produces one all-background
    mask with a 1x1 crop at the image origin.

    Interval union scales with the number of foreground column intervals
    (O(K log K) to sort them), rather than the image or union crop area, so it
    wins for the sparse, mostly-contiguous masks real segmentation models
    produce. When the input is fragmented enough that a dense pass would be
    cheaper — an O(masks) check of RLE lengths and crop widths, refined by
    foreground pixel counts only when that check trips, decides this without
    decoding anything — the union instead ORs bbox-local dense crops (bounded by
    :data:`_DENSE_FALLBACK_MAX_PIXELS`, including image-sized crops within
    that budget). Neither path constructs an N-mask dense stack.

    Args:
        masks_list: Non-empty list of
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` objects.
            All must share the same ``image_shape``.

    Returns:
        A new :class:`~supervision.detection.shapes.compact_mask.CompactMask`
        containing a single tight union mask.

    Raises:
        ValueError: If ``masks_list`` is empty.
        ValueError: If image shapes differ.
    """
    image_shape = _validate_uniform_image_shape(masks_list, action="union")

    bbox_x_min, bbox_y_min, bbox_width, bbox_height = _union_bbox(masks_list)
    if _should_union_densely(masks_list, bbox_width, bbox_height):
        return _dense_union(
            masks_list, bbox_x_min, bbox_y_min, bbox_width, bbox_height, image_shape
        )

    intervals = [
        _rle_to_column_intervals(rle, int(shape[0]), offset)
        for cm in masks_list
        for rle, shape, offset in zip(cm._rles, cm._crop_shapes, cm._offsets)
    ]
    intervals = [part for part in intervals if len(part)]
    if not intervals:
        return _empty_union(image_shape)

    foreground = np.concatenate(intervals)
    x_min, y_min = foreground[:, :2].min(axis=0)
    crop_width = int(foreground[:, 0].max() - x_min + 1)
    crop_height = int(foreground[:, 2].max() - y_min)
    column_origins = (foreground[:, 0] - x_min) * crop_height
    starts = column_origins + foreground[:, 1] - y_min
    stops = column_origins + foreground[:, 2] - y_min
    order = np.argsort(starts)
    starts = starts[order]
    stops = np.maximum.accumulate(stops[order])
    # Merge both overlapping and touching intervals, including across columns.
    boundaries = np.concatenate(([True], starts[1:] > stops[:-1]))
    starts = starts[boundaries]
    stops = stops[np.concatenate((boundaries[1:], [True]))]

    counts: npt.NDArray[np.int64] = np.empty(2 * len(starts) + 1, dtype=np.int64)
    counts[::2] = np.concatenate((starts, [crop_height * crop_width])) - np.concatenate(
        ([0], stops)
    )
    counts[1::2] = stops - starts
    if counts[-1] == 0:
        counts = counts[:-1]
    return CompactMask(
        [_rle_counts_int32(counts)],
        np.array([[crop_height, crop_width]], dtype=np.int32),
        np.array([[x_min, y_min]], dtype=np.int32),
        image_shape,
    )


def _rle_split_cols(
    rle: npt.NDArray[np.int32],
    crop_h: int,
    crop_w: int,
    x_start: int = 0,
    x_stop: int | None = None,
) -> list[list[int]]:
    """Split a flat F-order RLE into per-column run lists.

    With F-order (column-major) RLE the flat pixel sequence visits all rows
    of column 0, then all rows of column 1, etc.  Each column therefore
    contains ``crop_h`` contiguous pixels.

    Runs that cross column boundaries are split at the boundary.  Each
    returned list starts with a ``False``-run count (possibly 0), matching
    the convention of
    :func:`~supervision.detection.shapes.converters._mask_to_rle_counts`.

    When ``x_start`` and ``x_stop`` are provided, only columns in the closed
    range ``[x_start, x_stop]`` are collected.  Pixels in skipped columns
    are consumed without being stored, which avoids O(W) allocation when
    only a small crop of a wide image is needed.

    Use :func:`~supervision.detection.shapes.compact_mask._rle_to_column_intervals`
    when vectorized ``(K, 3)`` foreground intervals are sufficient; use this
    helper for resize or crop work on run lists.

    Note:
        ``x_start`` uses ``np.cumsum`` + ``np.searchsorted`` to jump directly
        to the first relevant run in O(log R) time, avoiding the O(pixel_prefix)
        walk that previously made right-edge crops on wide images expensive.

    Args:
        rle: int32 run-length array as produced by
            :func:`~supervision.detection.shapes.converters._mask_to_rle_counts`.
        crop_h: Number of rows (pixels per column).
        crop_w: Number of columns.
        x_start: First column to collect (0-indexed, inclusive).  Columns
            before ``x_start`` are skipped.  Defaults to ``0``.
        x_stop: Last column to collect (0-indexed, inclusive).  Processing
            stops after column ``x_stop`` is complete.  Defaults to
            ``crop_w - 1`` (collect all columns).

    Returns:
        List of ``x_stop - x_start + 1`` run lists.  Index ``i`` in the
        returned list corresponds to column ``x_start + i``.  Each list
        sums to ``crop_h``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _rle_split_cols
        >>> from supervision.detection.shapes.converters import _mask_to_rle_counts
        >>> mask = np.array([[True, False], [True, True]], dtype=bool)
        >>> rle = _mask_to_rle_counts(mask)
        >>> rle.tolist()
        [0, 2, 1, 1]
        >>> _rle_split_cols(rle, 2, 2)
        [[0, 2], [1, 1]]
        >>> _rle_split_cols(rle, 2, 2, x_start=1)
        [[1, 1]]

        ```
    """
    if x_stop is None:
        x_stop = crop_w - 1

    # Convert numpy int32 array to Python ints to avoid scalar boxing overhead
    # in the inner loop (np.int32 boxing/unboxing slows pure-Python loops).
    rle_list: list[int] = rle.tolist()

    n_cols = x_stop - x_start + 1
    per_col: list[list[int]] = [[] for _ in range(n_cols)]

    # Fast-forward to the first run that overlaps column x_start using O(log R)
    # searchsorted instead of an O(pixel_prefix) sequential walk.
    start_pixel = x_start * crop_h
    if start_pixel > 0 and len(rle_list) > 0:
        cumsum_ends = np.cumsum(rle, dtype=np.int64)
        first_run = int(np.searchsorted(cumsum_ends, start_pixel, side="right"))
        if first_run >= len(rle_list):
            for c in range(n_cols):
                per_col[c] = [crop_h]
            return per_col
        prefix = int(cumsum_ends[first_run - 1]) if first_run > 0 else 0
    else:
        first_run = 0
        prefix = 0

    col = prefix // crop_h
    row = prefix % crop_h

    for run_idx in range(first_run, len(rle_list)):
        run_len = rle_list[run_idx]
        is_true = run_idx % 2 == 1
        remaining = run_len
        while remaining > 0:
            # Past the requested range — stop early.
            if col > x_stop:
                remaining = 0
                break
            space_in_col = crop_h - row
            take = min(remaining, space_in_col)
            if col >= x_start:
                local_col = col - x_start
                if len(per_col[local_col]) == 0:
                    # First chunk of this column is foreground: runs start with a
                    # background count, so record an empty one first.
                    if is_true:
                        per_col[local_col].append(0)  # leading False count = 0
                # Check if last run has same parity (True/False) as current chunk.
                # Last element's parity: index (len-1) odd → True, even → False.
                elif is_true == ((len(per_col[local_col]) - 1) % 2 == 1):
                    per_col[local_col][-1] += take
                    remaining -= take
                    row += take
                    # Chunk filled the column to its last row: continue at the top
                    # of the next column.
                    if row >= crop_h:
                        row = 0
                        col += 1
                    continue
                per_col[local_col].append(take)
            remaining -= take
            row += take
            if row >= crop_h:
                row = 0
                col += 1
        if col > x_stop:
            break

    # Fill any empty columns (all-False).
    for c in range(n_cols):
        if not per_col[c]:
            per_col[c] = [crop_h]

    return per_col


def _rle_join_cols(
    scaled_cols: list[list[int]],
    new_total: int,
) -> npt.NDArray[np.int32]:
    """Concatenate per-column run lists into a flat RLE, merging junctions.

    Each column run list starts with a ``False``-run count. Two junction types
    can be merged across column boundaries:

    * ``False``/``False``: the trailing False run merges with the leading False
      run of the next column (leading count may be zero).
    * ``True``/``True``: when the accumulated output ends on a True run and the
      next column's leading False count is zero (column starts with True), the
      two True runs are merged to avoid inserting a zero-length False run.

    Args:
        scaled_cols: List of per-column run lists, each starting with a
            ``False``-run count.
        new_total: Total pixel count of the output (fallback for empty input).

    Returns:
        Flat int32 RLE array starting with a ``False``-run count.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _rle_join_cols
        >>> cols = [[1, 2], [1, 2]]  # each col: F=1, T=2
        >>> _rle_join_cols(cols, 6).tolist()
        [1, 2, 1, 2]

        ```
    """
    output_runs: list[int] = []
    for col_runs in scaled_cols:
        if not output_runs:
            output_runs.extend(col_runs)
        else:
            last_is_true = (len(output_runs) - 1) % 2 == 1
            # col_runs always starts with a False count → first_is_true=False
            if not last_is_true:  # last == False == first → merge
                output_runs[-1] += col_runs[0]
                output_runs.extend(col_runs[1:])
            elif col_runs[0] == 0 and len(col_runs) > 1:
                # last run = True; column also starts True (leading False = 0)
                # → merge to avoid a zero-length False run at the junction.
                output_runs[-1] += col_runs[1]
                output_runs.extend(col_runs[2:])
            else:
                output_runs.extend(col_runs)

    return np.array(output_runs if output_runs else [new_total], dtype=np.int32)


def _rle_trim_col_runs(col_runs: Sequence[int], y1: int, y2: int) -> list[int]:
    """Restrict one full-height column RLE to inclusive rows ``[y1, y2]``.

    Args:
        col_runs: Run lengths for one full-height column, starting with a
            ``False`` run.
        y1: Inclusive top row of the crop.
        y2: Inclusive bottom row of the crop.

    Returns:
        Run lengths for the cropped column, also starting with a ``False`` run.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.compact_mask import _rle_trim_col_runs
        >>> # Full column F=2, T=2, F=2 (height 6); crop to rows 1..4 inclusive
        >>> # yields rows [F, T, T, F] → F=1, T=2, F=1.
        >>> _rle_trim_col_runs([2, 2, 2], y1=1, y2=4)
        [1, 2, 1]

        ```
    """
    target_height = y2 - y1 + 1
    # Sum invariant: returned list sums to target_height.  Correctness depends
    # on the caller (from_coco_rle) having already validated that counts sum
    # equals img_h * img_w; no re-validation here.
    collected: list[tuple[bool, int]] = []
    row = 0
    for run_idx, run_len in enumerate(col_runs):
        is_true = run_idx % 2 == 1
        start = row
        end = row + int(run_len)
        row = end

        crop_start = max(start, y1)
        crop_end = min(end, y2 + 1)
        if crop_end > crop_start:
            collected.append((is_true, crop_end - crop_start))
        if row > y2:
            break

    if not collected:
        return [target_height]

    result: list[int] = []
    if collected[0][0]:
        result.append(0)
    for is_true, length in collected:
        last_is_true = bool(result) and (len(result) - 1) % 2 == 1
        if result and last_is_true == is_true:
            result[-1] += length
        else:
            result.append(length)
    return result


def _coco_rle_counts_to_array(counts: Any) -> npt.NDArray[np.int32]:
    """Decode COCO RLE counts into absolute F-order run lengths.

    Args:
        counts: COCO compressed counts (``str`` or ``bytes``), or uncompressed
            whole run lengths.

    Returns:
        One-dimensional ``int32`` run-length array.

    Raises:
        ValueError: If counts cannot be decoded into non-negative whole run lengths.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.compact_mask import (
        ...     _coco_rle_counts_to_array,
        ... )
        >>> _coco_rle_counts_to_array([0, 2, 2, 2, 10])
        array([ 0,  2,  2,  2, 10], dtype=int32)

        ```
    """
    try:
        if isinstance(counts, bytes):
            counts = counts.decode("utf-8")
        if isinstance(counts, str):
            decoded_counts = _delta_decode(_base48_decode(counts))
            counts_arr = np.array(decoded_counts, dtype=np.int32)
        else:
            # Validate floats before an integer cast can truncate them.
            _require_whole_rle_counts(counts)

            # Convert to int64, then range-check against int32 bounds before
            # narrowing. A direct int32 cast wraps silently on some numpy versions
            # and raises on others; this makes overflow detection deterministic.
            counts_arr64 = np.asarray(counts, dtype=np.int64)
            int32_info = np.iinfo(np.int32)
            # Reject counts that do not fit int32. An empty array skips the check,
            # since `.max()` and `.min()` need an element; the empty-counts error
            # below reports it.
            if counts_arr64.size and (
                # Some count lies above the int32 maximum or below its minimum.
                counts_arr64.max() > int32_info.max
                or counts_arr64.min() < int32_info.min
            ):
                raise ValueError("COCO RLE counts exceed int32 range.")
            counts_arr = counts_arr64.astype(np.int32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid COCO RLE counts.") from exc

    if counts_arr.ndim != 1:
        raise ValueError("COCO RLE counts must be one-dimensional.")
    if counts_arr.size == 0:
        raise ValueError("COCO RLE counts cannot be empty.")
    if np.any(counts_arr < 0):
        raise ValueError("COCO RLE counts must be non-negative.")
    return counts_arr


# Thread overhead outweighs gains below this mask count.
_PARALLEL_THRESHOLD: int = 8
# Hard ceiling on each image dimension accepted by from_coco_rle, guarding
# against crafted payloads that allocate O(H x W) column lists.
_MAX_IMAGE_DIMENSION: int = 32768
# Images at or below this pixel count use a fully-vectorised numpy dense-decode
# path inside from_coco_rle instead of the pure-Python column-split loop.
# Crossover measured at ~8-16 K px (128x128); threshold set at 128x128 = 16 384.
_SMALL_IMAGE_DENSE_THRESHOLD: int = 128 * 128
#: Foreground intervals one block of a run-space resize expands at once. Each
#: interval holds about ten int64 temporaries, so a block stays near 5 MiB beside
#: the int32 output, however fragmented the resized mask is.
_RESIZE_BLOCK_INTERVALS: int = 1 << 16


def _nearest_source_index(src_size: int, dst_size: int) -> npt.NDArray[np.int32]:
    """Return the source index each output index samples in a nearest resize.

    Resizes an index ramp with the active ``supervision._cv2`` backend, so the map
    equals ``INTER_NEAREST`` exactly, including its floating-point rounding.

    Args:
        src_size: Length of the source axis.
        dst_size: Length of the resized axis.

    Returns:
        Non-decreasing int32 array of length ``dst_size``.
    """
    from supervision import _cv2 as cv2

    ramp = np.arange(src_size, dtype=np.int32).reshape(1, -1)
    resized = cv2.resize(ramp, (dst_size, 1), interpolation=cv2.INTER_NEAREST)
    return cast(npt.NDArray[np.int32], resized[0])


def _resize_rle_counts(
    counts: npt.NDArray[np.int32],
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> npt.NDArray[np.int32]:
    """Nearest-resize full-frame F-order RLE counts without decoding pixels.

    Maps foreground column intervals through the row and column maps of
    :func:`~supervision.detection.shapes.compact_mask._nearest_source_index`, so
    the result equals the backend's ``INTER_NEAREST`` resize pixel for pixel, as
    in :meth:`~supervision.detection.shapes.compact_mask.CompactMask.resize`.
    Source foreground runs are expanded into column intervals before sampling, so
    work and temporary memory also depend on source fragmentation. Neither image
    is allocated. Target columns are expanded in blocks of about
    :data:`~supervision.detection.shapes.compact_mask._RESIZE_BLOCK_INTERVALS`
    intervals and written into one int32 buffer, bounding target-expansion
    temporaries even when every output pixel starts a run.

    Args:
        counts: F-order run lengths covering the whole source image.
        source_shape: ``(height, width)`` of the source image.
        target_shape: ``(height, width)`` of the target image. Its area must fit
            int32, which the
            :data:`~supervision.detection.shapes.compact_mask._MAX_IMAGE_DIMENSION`
            side limit guarantees.

    Returns:
        Canonical int32 F-order run lengths covering the whole target image.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _resize_rle_counts
        >>> top_left = np.array([0, 1, 3], dtype=np.int32)
        >>> _resize_rle_counts(top_left, (2, 2), (4, 4)).tolist()
        [0, 2, 2, 2, 10]

        ```
    """
    source_h, source_w = source_shape
    target_h, target_w = target_shape
    row_src = _nearest_source_index(source_h, target_h)
    col_src = _nearest_source_index(source_w, target_w)
    intervals = _rle_to_column_intervals(counts, source_h, np.zeros(2, np.int32))

    # The row map is non-decreasing, so the target rows sampling the source rows
    # [y_start, y_stop) are the contiguous range between these two positions.
    row_starts = np.searchsorted(row_src, intervals[:, 1], side="left")
    row_stops = np.searchsorted(row_src, intervals[:, 2], side="left")
    sampled = row_stops > row_starts
    columns = intervals[sampled, 0]
    row_starts, row_stops = row_starts[sampled], row_stops[sampled]

    # A downscale can skip the background rows between two intervals of one source
    # column. Merge the ranges that then abut, so each target column copies only
    # the runs it really has instead of one interval per sampled source run.
    opens, closes = _run_bounds(row_starts, row_stops, columns[1:] != columns[:-1])
    columns = columns[opens]
    row_starts, row_stops = row_starts[opens], row_stops[closes]

    # Intervals stay sorted by source column, so each target column copies the
    # contiguous block of intervals from the source column it samples, in order.
    first = np.searchsorted(columns, col_src, side="left")
    sizes = np.searchsorted(columns, col_src, side="right") - first
    ends = np.cumsum(sizes)
    resized = _RleCountsWriter(2 * int(ends[-1]) + target_w + 1)
    block_start = 0
    while block_start < target_w:
        done = int(ends[block_start - 1]) if block_start else 0
        block_stop = int(
            np.searchsorted(ends, done + _RESIZE_BLOCK_INTERVALS, side="right")
        )
        # A column with more intervals than the budget still forms a block.
        block_stop = max(block_stop, block_start + 1)
        block_sizes = sizes[block_start:block_stop]
        picks = np.repeat(
            first[block_start:block_stop] - np.cumsum(block_sizes) + block_sizes,
            block_sizes,
        ) + np.arange(int(block_sizes.sum()))
        origins = np.repeat(
            np.arange(block_stop - block_start, dtype=np.int64) * target_h,
            block_sizes,
        )
        resized.append(
            _intervals_to_rle_counts(
                origins + row_starts[picks],
                origins + row_stops[picks],
                (block_stop - block_start) * target_h,
            )
        )
        block_start = block_stop
    return resized.finish()


class _RleCountsWriter:
    """Join the counts of consecutive pixel ranges into one canonical RLE buffer.

    Every appended part starts with a background run, possibly empty, and covers the
    pixels right after the previous part. A run that continues across the seam is
    held open in :attr:`last` until the next part shows whether it grows, so the
    result has no empty interior run. Each run must fit int32.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import _RleCountsWriter
        >>> writer = _RleCountsWriter(capacity=6)
        >>> writer.append(np.array([1, 2], dtype=np.int32))
        >>> writer.append(np.array([0, 3, 4], dtype=np.int32))
        >>> writer.finish().tolist()
        [1, 5, 4]

        ```
    """

    def __init__(self, capacity: int) -> None:
        """Allocate room for at most ``capacity`` counts.

        Args:
            capacity: Upper bound on the joined counts; the sum over parts of their
                lengths, plus one, always suffices.
        """
        self.counts = np.empty(capacity, dtype=np.int32)
        self.size = 0
        self.last = 0
        self.last_is_foreground = False

    def append(self, part: npt.NDArray[np.int32]) -> None:
        """Add the canonical counts of the next pixel range, merging at the seam.

        Args:
            part: Non-empty counts starting with a background run.
        """
        head, body = int(part[0]), part[1:]
        if self.last_is_foreground and head == 0:
            # The part opens with foreground, which extends the held run.
            head, body = int(body[0]), body[1:]
        elif self.last_is_foreground:
            self._write_last()
            self.last, self.last_is_foreground = 0, False
        self.last += head
        if len(body) == 0:
            return
        self._write_last()
        self.counts[self.size : self.size + len(body) - 1] = body[:-1]
        self.size += len(body) - 1
        # Runs alternate, so the held run switches type after an odd body.
        self.last = int(body[-1])
        self.last_is_foreground ^= len(body) % 2 == 1

    def finish(self) -> npt.NDArray[np.int32]:
        """Write the held run and return the joined counts.

        Returns:
            int32 counts; a copy when most of the buffer went unused, so a short
            result does not keep the whole buffer alive.
        """
        self._write_last()
        joined = self.counts[: self.size]
        return joined if 2 * self.size >= len(self.counts) else joined.copy()

    def _write_last(self) -> None:
        """Write the held run to the buffer."""
        self.counts[self.size] = self.last
        self.size += 1


def _resize_crop(
    rle: npt.NDArray[np.int32],
    crop_h: int,
    crop_w: int,
    row_idx: npt.NDArray[np.int32],
    col_idx: npt.NDArray[np.int32],
) -> npt.NDArray[np.int32]:
    """Resample one RLE crop by gathering source rows and columns.

    Decodes the crop, indexes it with ``row_idx`` and ``col_idx`` (crop-local source
    indices, one per output row and column), and re-encodes. All-``False`` crops skip
    the decode.

    Args:
        rle: int32 run-length array for the source crop.
        crop_h: Height of the source crop.
        crop_w: Width of the source crop.
        row_idx: Source row for each output row.
        col_idx: Source column for each output column.

    Returns:
        int32 RLE array for the resampled crop.
    """
    if _rle_area(rle) == 0:
        return np.array([len(row_idx) * len(col_idx)], dtype=np.int32)

    crop = _rle_counts_to_mask(rle, crop_h, crop_w)
    return _mask_to_rle_counts(crop[row_idx[:, np.newaxis], col_idx])


def _validate_rle_image_shape(shape: Sequence[int]) -> tuple[int, int]:
    """Validate dimensions before allocating RLE resize tables."""
    try:
        # Valid when the shape has exactly two dimensions (height, width), each a
        # positive integer within the allocation cap.
        valid = len(shape) == 2 and all(
            # A real integer: `bool` is an `int` subclass, so `True` would otherwise
            # pass as a dimension of 1.
            isinstance(value, (int, np.integer))
            and not isinstance(value, (bool, np.bool_))
            # Positive and capped, so resize tables cannot be over-allocated. It
            # relies on the type checks above, so a non-number never reaches it.
            and 0 < value <= _MAX_IMAGE_DIMENSION
            for value in shape
        )
    except TypeError as exc:
        raise ValueError("Expected (height, width) integer dimensions.") from exc
    if not valid:
        raise ValueError(
            f"Image dimensions must be positive integers <= {_MAX_IMAGE_DIMENSION}."
        )
    return int(shape[0]), int(shape[1])


def _coco_rle_to_image_counts(
    rle: Mapping[str, Any], image_shape: tuple[int, int], *, resize: bool
) -> npt.NDArray[np.int32]:
    """Validate one full-frame COCO RLE and return its counts on the image grid.

    Args:
        rle: COCO RLE dictionary with ``"size"`` and ``"counts"``.
        image_shape: ``(height, width)`` of the image.
        resize: Whether a ``"size"`` other than ``image_shape`` is resized
            instead of rejected.

    Returns:
        int32 F-order run lengths covering the whole image.

    Raises:
        ValueError: The payload is malformed, or its size differs from
            ``image_shape`` while ``resize`` is false.
    """
    if not isinstance(rle, Mapping):
        raise ValueError("Each RLE payload must be a mapping.")
    if "size" not in rle or "counts" not in rle:
        raise ValueError("Each RLE payload must contain 'size' and 'counts'.")

    if resize:
        # A foreign grid sizes the resize tables, so check it strictly first.
        source_shape = _validate_rle_image_shape(rle["size"])
    else:
        try:
            # COCO standard: size=[height, width] (h,w order per pycocotools spec)
            rle_h, rle_w = rle["size"]
            source_shape = (int(rle_h), int(rle_w))
        except (TypeError, ValueError) as exc:
            raise ValueError("RLE size must be [height, width].") from exc
        if source_shape != image_shape:
            raise ValueError(
                f"RLE size {source_shape} must match image_shape {image_shape}."
            )

    counts = _coco_rle_counts_to_array(rle["counts"])
    if int(np.sum(counts, dtype=np.int64)) != source_shape[0] * source_shape[1]:
        raise ValueError("The sum of COCO RLE counts must match the image area.")
    if source_shape != image_shape:
        counts = _resize_rle_counts(counts, source_shape, image_shape)
    return counts


def _crop_coco_rle_counts(
    counts: npt.NDArray[np.int32],
    box: npt.NDArray[Any],
    image_shape: tuple[int, int],
) -> tuple[npt.NDArray[np.int32], tuple[int, int], tuple[int, int]]:
    """Crop full-image F-order COCO counts to one box without a full-mask stack.

    Args:
        counts: F-order run lengths covering the whole image.
        box: ``[x1, y1, x2, y2]`` with inclusive max coordinates.
        image_shape: ``(height, width)`` of the image.

    Returns:
        Crop run lengths, crop ``(height, width)`` and ``(x1, y1)`` offset. A box
        outside the image yields an empty ``1x1`` crop.
    """
    img_h, img_w = image_shape
    x1, y1, x2, y2 = box
    x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
    x1c = max(0, min(x1i, img_w - 1))
    y1c = max(0, min(y1i, img_h - 1))

    # Box covers no pixel of the image: inverted (max before min), ending before
    # the origin, or starting past the right or bottom edge. Return the empty crop.
    if x2i < x1i or y2i < y1i or x2i < 0 or y2i < 0 or x1i >= img_w or y1i >= img_h:
        return np.array([1], dtype=np.int32), (1, 1), (x1c, y1c)

    x2c = max(0, min(x2i, img_w - 1))
    y2c = max(0, min(y2i, img_h - 1))
    crop_h = y2c - y1c + 1
    crop_w = x2c - x1c + 1

    if img_h * img_w <= _SMALL_IMAGE_DENSE_THRESHOLD:
        # Small image: vectorised numpy decode avoids the O(img_w)-column
        # Python loop. Decode RLE to flat F-order bool, extract crop, and
        # re-encode directly.
        ends = np.cumsum(counts, dtype=np.int64)
        starts = ends - counts.astype(np.int64)
        # Mark True runs (odd-indexed) via difference-array decode (O(R)).
        true_starts = starts[1::2]
        true_ends = ends[1::2]
        if true_starts.size > 0:
            indicator = np.zeros(img_h * img_w + 1, dtype=np.int32)
            np.add.at(indicator, true_starts, 1)
            np.add.at(indicator, true_ends, -1)
            # cumsum in int32 avoids int8 overflow; cast to uint8 (0/1).
            flat = np.cumsum(indicator[:-1], dtype=np.int32).astype(np.uint8)
        else:
            flat = np.zeros(img_h * img_w, dtype=np.uint8)
        # Extract crop: reshape to (img_w, img_h) F-order view, slice.
        flat_crop = flat.reshape(img_w, img_h)[x1c : x2c + 1, y1c : y2c + 1].ravel()
        # RLE-encode the flat crop: find value-change positions.
        change_pos = np.where(np.diff(flat_crop.view(np.int8)))[0] + 1
        boundaries = np.concatenate([[0], change_pos, [len(flat_crop)]])
        run_lens = np.diff(boundaries)
        if flat_crop[0]:
            run_lens = np.concatenate([[0], run_lens])
        crop_rle_arr = run_lens.astype(np.int32)
    else:
        cols = _rle_split_cols(counts, img_h, img_w, x_start=x1c, x_stop=x2c)
        selected_columns = [_rle_trim_col_runs(col, y1c, y2c) for col in cols]
        crop_rle_arr = _rle_join_cols(selected_columns, crop_h * crop_w)

    return crop_rle_arr, (crop_h, crop_w), (x1c, y1c)


class CompactMask:
    """Memory-efficient crop-RLE mask storage for instance segmentation.

    Instead of storing N full ``(H, W)`` boolean arrays,
    :class:`~supervision.detection.shapes.compact_mask.CompactMask` encodes each mask as
    a run-length sequence of its bounding-box crop. This
    reduces memory from O(N·H·W) to roughly O(N·bbox_area), which is orders of
    magnitude smaller for sparse masks on high-resolution images.

    The class exposes a duck-typed interface compatible with ``np.ndarray``
    masks used elsewhere in ``supervision``:

    * ``mask[int]`` → dense ``(H, W)`` bool array (annotators, converters).
    * ``mask[slice | list | ndarray]`` → new
      :class:`~supervision.detection.shapes.compact_mask.CompactMask` (filtering).
    * ``np.asarray(mask)`` → dense ``(N, H, W)`` bool array (numpy interop).
    * ``mask.shape``, ``mask.dtype``, ``mask.area`` — match the dense API.

    :class:`~supervision.detection.shapes.compact_mask.CompactMask` is **not** a drop-in
    ``np.ndarray`` replacement. When you need to call arbitrary ndarray methods
    (``astype``, ``reshape``, ``ravel``, ``any``, ``all``, …) call
    :meth:`~supervision.detection.shapes.compact_mask.CompactMask.to_dense` first:
    ``cm.to_dense().astype(np.uint8)``.
    :meth:`~supervision.detection.shapes.compact_mask.CompactMask.to_dense` is the
    single explicit materialisation boundary.

    .. note:: **RLE encoding — COCO / pycocotools pixel-scan order**

        :class:`~supervision.detection.shapes.compact_mask.CompactMask` uses
        **column-major
        (Fortran-order, F-order)** run-lengths scoped to each mask's bounding-box crop,
        matching the pixel-scan order used by the COCO API (pycocotools). The crop scope
        still differs from the full-image scope used by pycocotools, so a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` RLE cannot be
        passed directly to ``maskUtils.iou()`` or ``maskUtils.decode()`` without
        re-scoping to the full canvas. Use
        :meth:`~supervision.detection.shapes.compact_mask.CompactMask.to_dense` to
        obtain a standard boolean array for pycocotools interop.

        This scan order is part of CompactMask's internal RLE representation.
        Switching from row-major (C-order) to column-major (F-order) is a
        backward-incompatible format change for any persisted or serialized
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` state, including
        pickled objects and any
        external storage of ``._rles``.  Older stored RLE arrays will decode
        incorrectly under the new convention.

        Migration note: load or decode legacy masks with the older version, materialize
        them to dense boolean arrays, and then re-encode them with the current version
        (for example via
        :meth:`~supervision.detection.shapes.compact_mask.CompactMask.to_dense` followed
        by :meth:`~supervision.detection.shapes.compact_mask.CompactMask.from_dense`)
        before persisting them again.

    Args:
        rles: List of N int32 run-length arrays.
        crop_shapes: Array of shape ``(N, 2)`` — ``(crop_h, crop_w)`` per mask.
        offsets: Array of shape ``(N, 2)`` — ``(x1, y1)`` bounding-box origins.
        image_shape: ``(H, W)`` of the full image.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import CompactMask
        >>> masks = np.zeros((2, 100, 100), dtype=bool)
        >>> masks[0, 10:20, 10:20] = True
        >>> masks[1, 50:70, 50:80] = True
        >>> xyxy = np.array([[10, 10, 19, 19], [50, 50, 79, 69]], dtype=np.float32)
        >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(100, 100))
        >>> len(cm)
        2
        >>> cm.shape
        (2, 100, 100)

        ```
    """

    __slots__ = ("_cached_crops", "_crop_shapes", "_image_shape", "_offsets", "_rles")

    def __init__(
        self,
        rles: list[npt.NDArray[np.int32]],
        crop_shapes: npt.NDArray[np.int32],
        offsets: npt.NDArray[np.int32],
        image_shape: tuple[int, int],
    ) -> None:
        self._cached_crops: list[npt.NDArray[np.bool_]] | None = None
        self._rles: list[npt.NDArray[np.int32]] = rles
        self._crop_shapes: npt.NDArray[np.int32] = crop_shapes  # (N,2): (h,w)
        self._offsets: npt.NDArray[np.int32] = offsets  # (N,2): (x1,y1)
        self._image_shape: tuple[int, int] = image_shape  # (H, W)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_crops(
        cls,
        crops: Sequence[npt.NDArray[np.bool_]],
        offsets: npt.NDArray[np.integer[Any]],
        image_shape: tuple[int, int],
        *,
        cache_crops: bool = False,
    ) -> CompactMask:
        """Build masks from individual boolean crops and their image origins.

        Each crop keeps its full rectangle, including any background padding.
        The inputs can be reused or modified after construction.

        Args:
            crops: Sequence of nonempty two-dimensional boolean arrays. Shapes
                may differ and the rectangles may overlap.
            offsets: Integer array of shape ``(N, 2)`` giving the top-left
                ``(x, y)`` pixel of each crop.
            image_shape: Image ``(height, width)`` in pixels, each from 1 to 32768.
            cache_crops: Keep a private copy of each crop alongside its RLE.
                This costs an extra byte per crop pixel and avoids decoding
                on repeated calls to
                :meth:`~supervision.detection.shapes.compact_mask.CompactMask.crop`.
                Slices retain only the RLE and geometry.

        Returns:
            A :class:`~supervision.detection.shapes.compact_mask.CompactMask`
            containing one mask per input crop, in input order.

        Raises:
            ValueError: If the shapes, dtypes or offsets are invalid, or a
                crop falls outside the image.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> crops = [np.ones((2, 3), dtype=bool), np.eye(2, dtype=bool)]
            >>> masks = sv.CompactMask.from_crops(
            ...     crops, np.array([[4, 1], [5, 2]]), (8, 10), cache_crops=True
            ... )
            >>> masks.area.tolist()
            [6, 2]
            >>> masks.crop(1).tolist()
            [[True, False], [False, True]]

            ```
        """
        height, width = _validate_rle_image_shape(image_shape)
        origins = np.asarray(offsets)
        num_masks = len(crops)
        if origins.shape != (num_masks, 2) or origins.dtype.kind not in "iu":
            raise ValueError("offsets must be an integer array of shape (N, 2).")
        shapes = np.empty((num_masks, 2), dtype=np.int32)
        rles: list[npt.NDArray[np.int32]] = []
        cached: list[npt.NDArray[np.bool_]] | None = [] if cache_crops else None
        for i in range(num_masks):
            pixels = np.asarray(crops[i])
            if pixels.ndim != 2 or not pixels.size or pixels.dtype != np.bool_:
                raise ValueError("Each crop must be a nonempty 2D boolean array.")
            # Check bounds in Python integers before narrowing unsigned offsets.
            x, y = map(int, origins[i])
            h, w = pixels.shape
            # Crop starts before the image origin or ends past its width or height.
            if x < 0 or y < 0 or x + w > width or y + h > height:
                raise ValueError(f"Crop {i} must fit inside the image.")
            # A bool view can use different nonzero bytes for adjacent True
            # pixels. Store a canonical, owned crop in the encoder's scan order.
            pixels = np.not_equal(pixels.view(np.uint8), 0, order="F")
            if cached is not None:
                cached.append(pixels)
            rles.append(_mask_to_rle_counts(pixels))
            shapes[i] = (h, w)
        result = cls(rles, shapes, origins.astype(np.int32), (height, width))
        result._cached_crops = cached
        return result

    @classmethod
    def from_dense(
        cls,
        masks: npt.NDArray[np.bool_],
        xyxy: npt.NDArray[np.number],
        image_shape: tuple[int, int],
    ) -> CompactMask:
        """Create a :class:`~supervision.detection.shapes.compact_mask.CompactMask` from
        a dense ``(N, H, W)`` bool array.

        Bounding boxes are clipped to image bounds and interpreted in the
        supervision ``xyxy`` convention (inclusive max coordinates). A
        box with invalid ordering (``x2 < x1`` or ``y2 < y1``) is replaced by
        a ``1x1`` all-False crop to avoid degenerate RLE.

        Args:
            masks: Dense boolean mask array of shape ``(N, H, W)``.
            xyxy: Bounding boxes of shape ``(N, 4)`` in ``[x1, y1, x2, y2]``
                format.
            image_shape: ``(H, W)`` of the full image.

        Returns:
            A new :class:`~supervision.detection.shapes.compact_mask.CompactMask`
            instance.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 100, 100), dtype=bool)
            >>> masks[0, 10:20, 10:20] = True
            >>> xyxy = np.array([[10, 10, 19, 19]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(100, 100))
            >>> cm.shape
            (1, 100, 100)

            ```
        """
        img_h, img_w = image_shape
        num_masks = len(masks)

        if num_masks == 0:
            return cls(
                [],
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                image_shape,
            )

        rles: list[npt.NDArray[np.int32]] = []
        crop_shapes_list: list[tuple[int, int]] = []
        offsets_list: list[tuple[int, int]] = []

        for mask_idx in range(num_masks):
            x1, y1, x2, y2 = xyxy[mask_idx]
            x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
            x1c = int(max(0, min(x1i, img_w - 1)))
            y1c = int(max(0, min(y1i, img_h - 1)))
            crop: npt.NDArray[np.bool_]

            # supervision xyxy uses inclusive max coords, so slicing must add +1.
            # Box covers no pixel of the image, so store an empty 1x1 crop.
            if (
                # Inverted box: max before min leaves no pixels between them.
                x2i < x1i
                or y2i < y1i
                # Box ends before the image origin, wholly left of or above it.
                or x2i < 0
                or y2i < 0
                # Box starts at or past the right or bottom edge.
                or x1i >= img_w
                or y1i >= img_h
            ):
                crop = np.zeros((1, 1), dtype=bool)
                crop_h = 1
                crop_w = 1
            else:
                x2c = int(max(0, min(x2i, img_w - 1)))
                y2c = int(max(0, min(y2i, img_h - 1)))
                crop = masks[mask_idx, y1c : y2c + 1, x1c : x2c + 1]
                crop_h = y2c - y1c + 1
                crop_w = x2c - x1c + 1
            rles.append(_mask_to_rle_counts(crop))
            crop_shapes_list.append((crop_h, crop_w))
            offsets_list.append((x1c, y1c))

        crop_shapes = np.array(crop_shapes_list, dtype=np.int32)
        offsets = np.array(offsets_list, dtype=np.int32)
        return cls(rles, crop_shapes, offsets, image_shape)

    @classmethod
    def _from_dense_tight(
        cls,
        masks: npt.NDArray[np.bool_],
        image_shape: tuple[int, int],
    ) -> CompactMask:
        """Create a lossless CompactMask cropped tightly to each mask's foreground.

        Scans each mask's actual True pixels to derive tight inclusive crop bounds
        instead of relying on declared detection boxes or tiling the full image. All
        foreground pixels are preserved while keeping downstream crop decodes
        O(object_area) rather than O(image_area).
        """
        img_h, img_w = image_shape
        num_masks = len(masks)
        if num_masks == 0:
            return cls(
                [],
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                image_shape,
            )

        rles: list[npt.NDArray[np.int32]] = []
        crop_shapes_list: list[tuple[int, int]] = []
        offsets_list: list[tuple[int, int]] = []
        empty_rle = np.array([1], dtype=np.int32)

        for mask_idx in range(num_masks):
            # Clip padded masks to the requested canvas before scanning bounds.
            mask = np.asarray(masks[mask_idx, :img_h, :img_w], dtype=np.bool_)
            bounds = _true_bounds(mask)
            if bounds is None:
                rles.append(empty_rle.copy())
                crop_shapes_list.append((1, 1))
                offsets_list.append((0, 0))
                continue
            x1, y1, x2, y2 = bounds
            crop = mask[y1:y2, x1:x2]
            rles.append(_mask_to_rle_counts(crop))
            crop_shapes_list.append((y2 - y1, x2 - x1))
            offsets_list.append((x1, y1))

        return cls(
            rles,
            np.array(crop_shapes_list, dtype=np.int32),
            np.array(offsets_list, dtype=np.int32),
            image_shape,
        )

    @classmethod
    def from_coco_rle(
        cls,
        rles: Sequence[Mapping[str, Any]],
        xyxy: npt.NDArray[np.floating] | None = None,
        image_shape: tuple[int, int] | None = None,
        *,
        resize: bool = False,
    ) -> CompactMask:
        """Create a :class:`~supervision.detection.shapes.compact_mask.CompactMask` from
        full-frame COCO RLE masks.

        Transcodes full-image COCO RLE payloads into the crop-scoped RLE format
        used by :class:`~supervision.detection.shapes.compact_mask.CompactMask`. The
        conversion uses run-length arithmetic and does not materialise a dense
        ``(N, H, W)`` mask stack. With ``xyxy`` each mask is cropped to its box;
        without it the full canvas is kept, including foreground outside detector
        boxes.

        With ``resize=True``, source grids that differ from ``image_shape`` are
        sampled at the source indices that
        ``cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)`` reads on the
        active backend, so the pixels equal the dense resize, and downsampling can
        drop foreground. Each source grid must represent the same complete image;
        crop-local masks must first be placed on their source image canvas. The
        Python RLE processing does not guarantee lower latency for fragmented
        masks.

        Args:
            rles: Sequence of COCO RLE dictionaries. Each dictionary must contain
                ``"size"`` as ``[height, width]`` and ``"counts"`` as compressed
                counts (``str`` or ``bytes``) or uncompressed whole run lengths.
            xyxy: Bounding boxes of shape ``(N, 4)`` in ``[x1, y1, x2, y2]``
                format, in ``image_shape`` coordinates. Max coordinates follow
                supervision's inclusive convention. ``None`` keeps full-frame masks
                with zero offsets.
            image_shape: ``(H, W)`` of the full image, required, at most 32768 per
                side. Without ``resize`` it must match every RLE ``"size"`` value.
            resize: Resize each RLE from its own ``"size"`` to ``image_shape`` before
                cropping. Source and target dimensions must then be integers no
                larger than 32768.

        Returns:
            A new :class:`~supervision.detection.shapes.compact_mask.CompactMask`
            instance.

        Raises:
            TypeError: If ``image_shape`` is omitted.
            ValueError: If the dimensions or RLE payloads are invalid.
            ValueError: If the RLE payloads are not aligned with ``xyxy``.
            ValueError: If an RLE size differs from ``image_shape`` while
                ``resize`` is false.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> # 4x4 image with a 2x2 True block at the top-left corner.
            >>> # Uncompressed F-order COCO counts: F=0, T=2, F=2, T=2, F=10
            >>> # (column-major: col0=[T,T,F,F], col1=[T,T,F,F], cols2-3 all F).
            >>> rles = [{"size": [4, 4], "counts": [0, 2, 2, 2, 10]}]
            >>> xyxy = np.array([[0, 0, 3, 3]], dtype=np.float32)
            >>> cm = CompactMask.from_coco_rle(rles, xyxy, image_shape=(4, 4))
            >>> cm.shape
            (1, 4, 4)
            >>> cm.area.tolist()
            [4]
            >>> # Resize a 2x2 grid to a 4x6 image, keeping the full canvas.
            >>> resized = CompactMask.from_coco_rle(
            ...     [{"size": [2, 2], "counts": [0, 4]}],
            ...     image_shape=(4, 6),
            ...     resize=True,
            ... )
            >>> resized.area.tolist()
            [24]

            ```
        """
        if image_shape is None:
            raise TypeError("from_coco_rle() missing required argument: 'image_shape'")
        if resize:
            _validate_rle_image_shape(image_shape)
        img_h, img_w = (int(image_shape[0]), int(image_shape[1]))
        if img_h <= 0 or img_w <= 0:
            raise ValueError("image_shape must contain positive height and width.")
        if img_h > _MAX_IMAGE_DIMENSION or img_w > _MAX_IMAGE_DIMENSION:
            raise ValueError(
                f"image_shape {(img_h, img_w)} exceeds the maximum allowed dimension "
                f"of {_MAX_IMAGE_DIMENSION} pixels per side."
            )

        xyxy_arr = None if xyxy is None else np.asarray(xyxy)
        if xyxy_arr is not None and xyxy_arr.shape != (len(rles), 4):
            raise ValueError(
                "xyxy must have shape (N, 4), where N matches the number of RLEs."
            )

        if len(rles) == 0:
            return cls(
                [],
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                (img_h, img_w),
            )

        crop_rles: list[npt.NDArray[np.int32]] = []
        crop_shapes_list: list[tuple[int, int]] = []
        offsets_list: list[tuple[int, int]] = []

        for mask_idx, rle in enumerate(rles):
            counts = _coco_rle_to_image_counts(rle, (img_h, img_w), resize=resize)
            if xyxy_arr is None:
                # Stored verbatim: a full-frame crop needs no re-encoding.
                crop_rle, crop_shape, offset = counts, (img_h, img_w), (0, 0)
            else:
                crop_rle, crop_shape, offset = _crop_coco_rle_counts(
                    counts, xyxy_arr[mask_idx], (img_h, img_w)
                )
            crop_rles.append(crop_rle)
            crop_shapes_list.append(crop_shape)
            offsets_list.append(offset)

        crop_shapes = np.array(crop_shapes_list, dtype=np.int32)
        offsets = np.array(offsets_list, dtype=np.int32)
        return cls(crop_rles, crop_shapes, offsets, (img_h, img_w))

    def to_coco_rle(self, *, compressed: bool = True) -> list[dict[str, Any]]:
        """Export full-image COCO RLE masks without materializing dense pixels.

        Restore crop offsets as background runs. Export preserves the foreground
        stored in this object; it cannot recover pixels discarded when constructing
        a box-cropped compact mask. Work scales with runs and foreground columns,
        rather than allocating a full image mask. Touching foreground runs are
        merged, so on images below ``2**31`` pixels the counts equal those
        ``pycocotools`` encodes from the same pixels.

        Args:
            compressed: Return COCO compressed strings when True, or integer run
                lists when False.

        Returns:
            One independent ``size``/``counts`` dictionary per mask. ``size`` is
            the full image size, not the stored crop size.

        Raises:
            ValueError: A stored crop lies outside the image canvas.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> masks = sv.CompactMask.from_coco_rle(
            ...     [{"size": [2, 2], "counts": [0, 4]}],
            ...     image_shape=(4, 6),
            ...     resize=True,
            ... )
            >>> masks.to_coco_rle(compressed=False)
            [{'size': [4, 6], 'counts': [0, 24]}]

            ```
        """
        height, width = self._image_shape
        output: list[dict[str, Any]] = []
        for index, runs in enumerate(self._rles):
            crop_h, crop_w = map(int, self._crop_shapes[index])
            x, y = map(int, self._offsets[index])
            # Reject a stored crop that is empty or not wholly on the canvas, since
            # the full-canvas run encoding below needs every crop pixel to land on it.
            if (
                # Empty crop, with no pixels.
                crop_h <= 0
                or crop_w <= 0
                # Origin before the canvas top or left edge.
                or x < 0
                or y < 0
                # Far edge past the canvas right or bottom edge.
                or x + crop_w > width
                or y + crop_h > height
            ):
                raise ValueError("Mask crop must fit inside the image canvas.")

            # Full-frame crops take this path too, so stored zero-length runs and
            # runs split at column boundaries are merged back into canonical counts.
            intervals = _rle_to_column_intervals(runs, crop_h, self._offsets[index])
            column_origins = intervals[:, 0] * height
            counts = _intervals_to_rle_counts(
                column_origins + intervals[:, 1],
                column_origins + intervals[:, 2],
                height * width,
            ).tolist()

            payload = _base48_encode(_delta_encode(counts)) if compressed else counts
            output.append({"size": [height, width], "counts": payload})
        return output

    # ------------------------------------------------------------------
    # Materialisation
    # ------------------------------------------------------------------

    def to_dense(self) -> npt.NDArray[np.bool_]:
        """Materialise all masks as a dense ``(N, H, W)`` boolean array.

        Returns:
            Boolean array of shape ``(N, H, W)``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 50, 50), dtype=bool)
            >>> masks[0, 10:20, 10:30] = True
            >>> xyxy = np.array([[10, 10, 29, 19]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(50, 50))
            >>> cm.to_dense().shape
            (1, 50, 50)

            ```
        """
        num_masks = len(self._rles)
        img_h, img_w = self._image_shape
        result: npt.NDArray[np.bool_] = np.zeros((num_masks, img_h, img_w), dtype=bool)
        for mask_idx in range(num_masks):
            crop_h, crop_w = (
                int(self._crop_shapes[mask_idx, 0]),
                int(self._crop_shapes[mask_idx, 1]),
            )
            x1, y1 = int(self._offsets[mask_idx, 0]), int(self._offsets[mask_idx, 1])
            crop = _rle_counts_to_mask(self._rles[mask_idx], crop_h, crop_w)
            result[mask_idx, y1 : y1 + crop_h, x1 : x1 + crop_w] = crop
        return result

    def crop(self, index: int) -> npt.NDArray[np.bool_]:
        """Return an independent, writable array the size of the stored crop.

        This takes O(crop area) time. For crops cached by
        :meth:`~supervision.detection.shapes.compact_mask.CompactMask.from_crops`,
        copy the stored pixels to avoid decoding the RLE.

        Args:
            index: Index of the mask to decode.

        Returns:
            Boolean array of shape ``(crop_h, crop_w)``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 100, 100), dtype=bool)
            >>> masks[0, 20:30, 10:40] = True
            >>> xyxy = np.array([[10, 20, 39, 29]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(100, 100))
            >>> cm.crop(0).shape
            (10, 30)

            ```
        """
        cached = getattr(self, "_cached_crops", None)
        if cached is not None:
            return cast(npt.NDArray[np.bool_], cached[index].copy(order="F"))
        crop_h = int(self._crop_shapes[index, 0])
        crop_w = int(self._crop_shapes[index, 1])
        return _rle_counts_to_mask(self._rles[index], crop_h, crop_w)

    # ------------------------------------------------------------------
    # Sequence / array protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of masks.

        Returns:
            Number of masks N.

        Examples:
            ```pycon
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> import numpy as np
            >>> cm = CompactMask(
            ...     [], np.empty((0, 2), dtype=np.int32),
            ...     np.empty((0, 2), dtype=np.int32), (100, 100))
            >>> len(cm)
            0

            ```
        """
        return len(self._rles)

    def __iter__(self) -> Iterator[npt.NDArray[np.bool_]]:
        """Iterate over masks as dense ``(H, W)`` boolean arrays."""
        for mask_idx in range(len(self)):
            yield self[mask_idx]

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return ``(N, H, W)`` matching the dense mask convention.

        Returns:
            Tuple ``(N, H, W)``.

        Examples:
            ```pycon
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> import numpy as np
            >>> cm = CompactMask(
            ...     [], np.empty((0, 2), dtype=np.int32),
            ...     np.empty((0, 2), dtype=np.int32), (480, 640))
            >>> cm.shape
            (0, 480, 640)

            ```
        """
        img_h, img_w = self._image_shape
        return (len(self), img_h, img_w)

    @property
    def image_shape(self) -> tuple[int, int]:
        """Return ``(H, W)`` of the full image this mask is scoped to.

        Returns:
            Tuple ``(H, W)``.

        Examples:
            ```pycon
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> import numpy as np
            >>> cm = CompactMask(
            ...     [], np.empty((0, 2), dtype=np.int32),
            ...     np.empty((0, 2), dtype=np.int32), (480, 640))
            >>> cm.image_shape
            (480, 640)

            ```
        """
        return self._image_shape

    @property
    def offsets(self) -> npt.NDArray[np.int32]:
        """Return per-mask crop origins as ``(x1, y1)`` integer offsets.

        Returns:
            Array of shape ``(N, 2)`` with ``int32`` offsets.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> masks[0, 2:4, 3:5] = True
            >>> xyxy = np.array([[3, 2, 4, 3]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> cm.offsets.tolist()
            [[3, 2]]

            ```
        """
        return self._offsets

    @property
    def bbox_xyxy(self) -> npt.NDArray[np.int32]:
        """Return per-mask inclusive bounding boxes in ``xyxy`` format.

        Boxes are derived from crop metadata:
        ``x2 = x1 + crop_w - 1``, ``y2 = y1 + crop_h - 1``.

        Returns:
            Array of shape ``(N, 4)`` with ``int32`` boxes
            ``[x1, y1, x2, y2]``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> masks[0, 2:5, 3:7] = True
            >>> xyxy = np.array([[3, 2, 6, 4]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> cm.bbox_xyxy.tolist()
            [[3, 2, 6, 4]]

            ```
        """
        if len(self) == 0:
            return np.empty((0, 4), dtype=np.int32)

        x1: npt.NDArray[np.int32] = self._offsets[:, 0]
        y1: npt.NDArray[np.int32] = self._offsets[:, 1]
        x2: npt.NDArray[np.int32] = x1 + self._crop_shapes[:, 1] - 1
        y2: npt.NDArray[np.int32] = y1 + self._crop_shapes[:, 0] - 1
        return np.column_stack((x1, y1, x2, y2)).astype(np.int32, copy=False)

    @property
    def dtype(self) -> np.dtype[np.bool_]:
        """Return ``np.dtype(bool)`` — always.

        Returns:
            ``np.dtype(bool)``.

        Examples:
            ```pycon
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> import numpy as np
            >>> cm = CompactMask(
            ...     [], np.empty((0, 2), dtype=np.int32),
            ...     np.empty((0, 2), dtype=np.int32), (100, 100))
            >>> cm.dtype
            dtype('bool')

            ```
        """
        return np.dtype(bool)

    @property
    def area(self) -> npt.NDArray[np.int64]:
        """Compute the area (``True`` pixel count) of each mask.

        Note:
            Counts are read from the RLE runs without decoding any crop. The
            foreground runs of consecutive masks are concatenated and summed per
            mask with one NumPy reduction per chunk of about 65,536 runs, instead
            of one :func:`~supervision.detection.shapes.compact_mask._rle_area` call per
            mask. Accumulation uses int64, avoiding the overflow that could occur
            for areas above the int32 limit with NumPy 1.x on Windows.

        Returns:
            int64 array of shape ``(N,)`` with per-mask pixel counts.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((2, 100, 100), dtype=bool)
            >>> masks[0, 0:10, 0:10] = True  # 100 pixels
            >>> masks[1, 0:5, 0:5] = True    # 25 pixels
            >>> xyxy = np.array([[0, 0, 9, 9], [0, 0, 4, 4]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(100, 100))
            >>> cm.area.tolist()
            [100, 25]

            ```
        """
        # RLEs alternate background and foreground runs, starting with background,
        # so each mask's area is the sum of its odd-indexed runs; concatenating
        # only those views skips the background runs. Casting to int64 during the
        # copy keeps sums exact (split runs let one crop exceed the int32 range,
        # and NumPy 1.x on Windows sums int32 in int32) and spares reduceat a
        # much slower buffered cast.
        foreground_runs = [rle[1::2] for rle in self._rles]
        run_counts = np.fromiter(
            map(len, foreground_runs), dtype=np.int64, count=len(foreground_runs)
        )
        areas = np.zeros(len(run_counts), dtype=np.int64)
        # Consecutive masks are reduced in chunks of about _AREA_CHUNK_RUNS runs,
        # so the copy does not grow with the collection. Any split gives the same
        # areas; a mask with more runs than one chunk is reduced on its own.
        chunk_ids = np.cumsum(run_counts) // _AREA_CHUNK_RUNS
        bounds = [0, *(np.flatnonzero(np.diff(chunk_ids)) + 1).tolist(), len(areas)]
        for start, stop in pairwise(bounds):
            counts = run_counts[start:stop]
            # reduceat sums each start up to the next one and cannot express an
            # empty segment, so all-False masks are left out and keep zero area.
            has_foreground = counts > 0
            if has_foreground.any():
                areas[start:stop][has_foreground] = np.add.reduceat(
                    np.concatenate(foreground_runs[start:stop], dtype=np.int64),
                    (np.cumsum(counts) - counts)[has_foreground],
                )
        return areas

    def sum(
        self,
        axis: int | tuple[int, ...] | None = None,
        dtype: npt.DTypeLike | None = None,
        out: Any = None,
        **kwargs: Any,
    ) -> npt.NDArray[Any] | np.generic:
        """NumPy-compatible sum with a fast path for per-mask area.

        When ``axis=(1, 2)`` and no other argument is set, returns the per-mask
        True-pixel count via
        :attr:`~supervision.detection.shapes.compact_mask.CompactMask.area` without
        materialising the full dense array. Any other call materialises the dense
        array, so ``np.sum(compact_mask, ...)`` matches ``np.sum`` on the dense mask.

        Args:
            axis: Axis or axes to sum over.
            dtype: Data type of the result, as in ``numpy.sum``.
            out: Array to write the result into, as in ``numpy.sum``.
            **kwargs: Other ``numpy.sum`` keywords: ``keepdims``, ``initial``
                and ``where``.

        Returns:
            Sum result matching NumPy semantics.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> masks[0, 0:3, 0:3] = True
            >>> xyxy = np.array([[0, 0, 2, 2]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> cm.sum(axis=(1, 2)).tolist()
            [9]

            ```
        """
        # Only integer axes can use the shortcut; NumPy validates all other forms.
        # The shortcut is the per-mask area: a plain `axis=(1, 2)` sum with no other
        # reduction argument.
        if (
            # An actual tuple, so a NumPy scalar or array axis never reaches the `==`
            # below, which would broadcast and fail on its truth value.
            isinstance(axis, tuple)
            # Integer axes only: `(1.0, 2.0)` and `(True, 2)` compare equal to
            # `(1, 2)`, but NumPy rejects them, so they must reach the dense path.
            and all(
                # Any integer type except `bool`, which is an `int` subclass.
                isinstance(value, (int, np.integer)) and not isinstance(value, bool)
                for value in axis
            )
            # Sums over rows and columns, the reduction that `area` computes.
            and axis == (1, 2)
            # No `dtype`, `out` or other keyword, which `area` cannot honour.
            and dtype is None
            and out is None
            and not kwargs
        ):
            return self.area
        return cast(
            npt.NDArray[Any] | np.generic,
            self.to_dense().sum(axis=axis, dtype=dtype, out=out, **kwargs),
        )

    @overload
    def __getitem__(self, index: int | np.integer) -> npt.NDArray[np.bool_]: ...

    @overload
    def __getitem__(
        self,
        index: slice | list[int] | list[bool] | npt.NDArray[np.bool_],
    ) -> CompactMask: ...

    @overload
    def __getitem__(
        self, index: npt.NDArray[np.int_]
    ) -> npt.NDArray[np.bool_] | CompactMask: ...

    def __getitem__(
        self,
        index: (
            int
            | np.integer
            | slice
            | list[int]
            | list[bool]
            | npt.NDArray[np.int_]
            | npt.NDArray[np.bool_]
        ),
    ) -> npt.NDArray[np.bool_] | CompactMask:
        """Index into the mask collection.

        * ``int`` or 0-d integer ``ndarray`` → dense ``(H, W)`` bool array (for
          annotators, iterators).
        * A slice, one-dimensional list, or one-dimensional array → new
          :class:`~supervision.detection.shapes.compact_mask.CompactMask` (for
          filtering).

        Indexing with a Python boolean scalar is deprecated in 0.34.0 and will
        raise `TypeError` in 0.37.0. Use an integer row index instead.
        A one-dimensional boolean mask whose length differs from the mask count is
        deprecated in 0.34.0 and will raise `IndexError` in 0.37.0. Supply one
        boolean per mask or use integer row indices.

        Args:
            index: An integer or 0-d integer array returns a dense ``(H, W)``
                mask.  Any other supported index type returns a new
                :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

        Returns:
            Dense ``(H, W)`` ``np.ndarray`` for an integer or 0-d integer array
            index, or a new
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` for all
            other index types.

        Raises:
            IndexError: If a row index array or list has more than one dimension.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((3, 20, 20), dtype=bool)
            >>> xyxy = np.array(
            ...     [[0,0,5,5],[5,5,10,10],[10,10,15,15]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(20, 20))
            >>> cm[0].shape        # int → dense (H, W)
            (20, 20)
            >>> len(cm[[0, 2]])    # list → CompactMask
            2

            ```
        """
        if _is_scalar_row_index(index):
            idx = int(index)
            img_h, img_w = self._image_shape
            result: npt.NDArray[np.bool_] = np.zeros((img_h, img_w), dtype=bool)
            crop_h = int(self._crop_shapes[idx, 0])
            crop_w = int(self._crop_shapes[idx, 1])
            x1 = int(self._offsets[idx, 0])
            y1 = int(self._offsets[idx, 1])
            crop = _rle_counts_to_mask(self._rles[idx], crop_h, crop_w)
            result[y1 : y1 + crop_h, x1 : x1 + crop_w] = crop
            if isinstance(index, bool):
                warn_deprecated(
                    "Boolean scalar indexing on CompactMask is deprecated in 0.34.0 "
                    "and will raise TypeError in 0.37.0. "
                    "Use an integer row index instead."
                )
            return result

        if isinstance(index, slice):
            selected_rles = [rle.copy() for rle in self._rles[index]]
            return CompactMask(
                selected_rles,
                self._crop_shapes[index].copy(),
                self._offsets[index].copy(),
                self._image_shape,
            )

        # Reject nested selectors before boolean conversion can discard dimensions.
        # An array with several dimensions, or a list holding sequences, is nested.
        if (isinstance(index, np.ndarray) and index.ndim > 1) or (
            # A list whose items are themselves sequences (list-of-lists style);
            # only lists are scanned for nested items.
            isinstance(index, list)
            and any(
                # A plain sequence item.
                isinstance(item, (list, tuple, range))
                # Or an array item with at least one dimension; a 0-d array is a
                # scalar, not a nested selector.
                or (isinstance(item, np.ndarray) and item.ndim > 0)
                for item in index
            )
        ):
            raise IndexError("CompactMask row index arrays must be one-dimensional.")

        # Boolean selectors and fancy index → convert to integer positions first.
        bool_length: int | None = None
        if isinstance(index, np.ndarray) and index.dtype == bool:
            idx_arr = np.where(index)[0]
            if index.ndim == 1:
                bool_length = index.shape[0]
        elif _is_bool_list(index):
            idx_arr = np.flatnonzero(np.asarray(index, dtype=bool))
            bool_length = len(index)
        else:
            idx_arr = np.asarray(list(cast(Iterable[object], index)), dtype=np.intp)

        new_rles = [self._rles[int(mask_idx)].copy() for mask_idx in idx_arr]
        new_crop_shapes: npt.NDArray[np.int32] = self._crop_shapes[idx_arr].copy()
        new_offsets: npt.NDArray[np.int32] = self._offsets[idx_arr].copy()
        result_mask = CompactMask(
            new_rles, new_crop_shapes, new_offsets, self._image_shape
        )
        # NumPy accepts an empty boolean selector on any length, as dense masks do.
        if bool_length and bool_length != len(self):
            warn_deprecated(
                f"Boolean mask length {bool_length} differs from the CompactMask row "
                f"count {len(self)}. This is deprecated in 0.34.0 and will raise "
                "IndexError in 0.37.0. Supply one boolean per mask or use integer "
                "row indices."
            )
        return result_mask

    def __array__(
        self, dtype: np.dtype[np.generic] | None = None, copy: bool | None = None
    ) -> npt.NDArray[np.generic]:
        """NumPy interop: materialise as a dense ``(N, H, W)`` array.

        Called by ``np.asarray(compact_mask)`` and similar NumPy functions.

        Args:
            dtype: Optional dtype to cast the result to.
            copy: ``None`` and ``True`` materialise a fresh dense array.
                ``False`` raises because RLE storage cannot be shared as a dense array.

        Returns:
            Dense boolean array of shape ``(N, H, W)``.

        Raises:
            ValueError: If ``copy`` is ``False``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> xyxy = np.array([[0, 0, 5, 5]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> np.asarray(cm).shape
            (1, 10, 10)

            ```
        """
        if copy is False:
            raise ValueError("Cannot convert CompactMask to an array with copy=False.")
        result = self.to_dense()
        if dtype is not None:
            return result.astype(dtype)
        return result

    def __eq__(self, other: object) -> bool:
        """Element-wise equality with another
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` or ndarray.

        Args:
            other: Another
                :class:`~supervision.detection.shapes.compact_mask.CompactMask` or
                ``np.ndarray``.

        Returns:
            ``True`` if all masks are pixel-identical.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> xyxy = np.array([[0, 0, 5, 5]], dtype=np.float32)
            >>> cm1 = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> cm2 = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> cm1 == cm2
            True

            ```
        """
        if isinstance(other, CompactMask):
            return bool(np.array_equal(self.to_dense(), other.to_dense()))
        if isinstance(other, np.ndarray):
            return bool(np.array_equal(self.to_dense(), other))
        return NotImplemented

    # ------------------------------------------------------------------
    # Collection utilities
    # ------------------------------------------------------------------

    @staticmethod
    def merge(masks_list: list[CompactMask]) -> CompactMask:
        """Concatenate multiple
        :class:`~supervision.detection.shapes.compact_mask.CompactMask`
        objects into one.

        All inputs must have the same ``image_shape``.

        Args:
            masks_list: Non-empty list of
                :class:`~supervision.detection.shapes.compact_mask.CompactMask`
                objects.

        Returns:
            A new :class:`~supervision.detection.shapes.compact_mask.CompactMask`
            containing every mask from the inputs, in order.

        Raises:
            ValueError: If ``masks_list`` is empty.
            ValueError: If image shapes differ.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks1 = np.zeros((2, 50, 50), dtype=bool)
            >>> masks2 = np.zeros((3, 50, 50), dtype=bool)
            >>> xyxy1 = np.array([[0,0,10,10],[10,10,20,20]], dtype=np.float32)
            >>> xyxy2 = np.array(
            ...     [[0,0,5,5],[5,5,10,10],[10,10,15,15]], dtype=np.float32)
            >>> cm1 = CompactMask.from_dense(masks1, xyxy1, image_shape=(50, 50))
            >>> cm2 = CompactMask.from_dense(masks2, xyxy2, image_shape=(50, 50))
            >>> len(CompactMask.merge([cm1, cm2]))
            5

            ```
        """
        image_shape = _validate_uniform_image_shape(masks_list, action="merge")

        # list.extend is a C-level call and avoids the per-element Python
        # bytecode overhead of a flat list comprehension.  This matters under
        # GIL contention when multiple threads call merge concurrently.
        new_rles: list[npt.NDArray[np.int32]] = []
        for cm in masks_list:
            new_rles.extend(cm._rles)

        # np.concatenate handles (0, 2) arrays correctly.
        # No .astype() needed — _crop_shapes and _offsets are already int32.
        new_crop_shapes: npt.NDArray[np.int32] = np.concatenate(
            [cm._crop_shapes for cm in masks_list], axis=0
        )
        new_offsets: npt.NDArray[np.int32] = np.concatenate(
            [cm._offsets for cm in masks_list], axis=0
        )

        return CompactMask(new_rles, new_crop_shapes, new_offsets, image_shape)

    def repack(self) -> CompactMask:
        """Re-encode all masks using tight bounding boxes.

        When the original ``xyxy`` boxes are padded or loose — common with
        object-detector outputs and full-image boxes used in tests — each RLE
        crop encodes more background (``False``) pixels than necessary. This
        method trims each crop to its foreground bounds. All-``False`` masks
        keep their origin and use a ``1x1`` all-``False`` crop.

        Work scales with the number of runs. Highly fragmented crops use a
        dense scan to limit the memory needed for intermediate intervals.

        Returns:
            A new :class:`~supervision.detection.shapes.compact_mask.CompactMask` with
            minimal-area crops and updated offsets.

        Raises:
            ValueError: If any run has a negative length.
            OverflowError: If a new offset exceeds the int32 range.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 10, 10), dtype=bool)
            >>> masks[0, 3:7, 3:7] = True
            >>> # Deliberately loose bbox: covers the full image.
            >>> xyxy = np.array([[0, 0, 9, 9]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
            >>> repacked = cm.repack()
            >>> repacked.offsets.tolist()  # tight origin: x1=3, y1=3
            [[3, 3]]

            ```
        """
        crop_shapes = np.asarray(self._crop_shapes)
        shapes = np.ones((len(self), 2), dtype=np.int32)
        offsets = np.asarray(self._offsets, dtype=np.int64).copy()
        rles: list[npt.NDArray[np.int32]] = []

        for i in range(len(self)):
            counts = np.asarray(self._rles[i])
            height, width = map(int, crop_shapes[i])
            if counts.min(initial=0) < 0:
                raise ValueError("Run lengths must be non-negative.")
            # A handful of int64 arrays per foreground interval can exceed the
            # cost of the bool crop for noisy inputs, such as a checkerboard.
            if len(counts) > max(64, height * width // 16):
                crop = self.crop(i)
                bounds = _true_bounds(crop)
                if bounds is None:
                    rles.append(np.array([1], dtype=np.int32))
                    continue
                x, y, right, bottom = bounds
                tight = crop[y:bottom, x:right]
                rles.append(_mask_to_rle_counts(tight))
                shapes[i] = tight.shape
                offsets[i] += (x, y)
                continue

            starts, stops, columns, spans = _foreground_column_spans(
                rle=counts, crop_height=height, crop_width=width
            )
            if not len(starts):
                rles.append(np.array([1], dtype=np.int32))
                continue

            x = int(columns[0])
            new_width = int(columns[-1] + spans[-1]) - x
            if (spans > 1).any():
                # Crossing a column boundary visits both the last and first
                # row, so the tight crop retains the full height.
                y = 0
                new_height = height
                shifted = starts - x * height
            else:
                rows = starts % height
                y = int(rows.min())
                new_height = int(((stops - 1) % height).max()) + 1 - y
                shifted = (columns - x) * new_height + (rows - y)

            # Removing padding may join runs across adjacent columns.
            rles.append(
                _intervals_to_rle_counts(
                    starts=shifted,
                    stops=shifted + (stops - starts),
                    total=new_height * new_width,
                )
            )
            shapes[i] = (new_height, new_width)
            offsets[i] += (x, y)

        if offsets.max(initial=0) > np.iinfo(np.int32).max:
            raise OverflowError("Repacked crop offset exceeds int32 range.")
        return CompactMask(rles, shapes, offsets.astype(np.int32), self._image_shape)

    # ------------------------------------------------------------------
    # Slicer support
    # ------------------------------------------------------------------

    def with_offset(
        self,
        dx: int,
        dy: int,
        new_image_shape: tuple[int, int],
    ) -> CompactMask:
        """Return a new :class:`~supervision.detection.shapes.compact_mask.CompactMask`
        with adjusted offsets and image shape.

        Used by
        :class:`~supervision.detection.inference.inference_slicer.InferenceSlicer` to
        relocate tile-local masks into full-image coordinates without materialising the
        dense ``(N, H, W)`` array.

        Args:
            dx: Pixels to add to every mask's ``x1`` offset.
            dy: Pixels to add to every mask's ``y1`` offset.
            new_image_shape: ``(H, W)`` of the full (destination) image.

        Returns:
            New :class:`~supervision.detection.shapes.compact_mask.CompactMask` with
            updated offsets and image shape.
            Crops are clipped to stay inside ``new_image_shape``; masks fully
            outside are represented as ``1x1`` all-False crops.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 20, 20), dtype=bool)
            >>> xyxy = np.array([[5, 5, 15, 15]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(20, 20))
            >>> cm2 = cm.with_offset(100, 200, new_image_shape=(400, 400))
            >>> cm2.offsets[0].tolist()
            [105, 205]

            ```
        """
        new_h, new_w = new_image_shape
        if new_h <= 0 or new_w <= 0:
            raise ValueError("new_image_shape must contain positive dimensions")

        num_masks = len(self)
        if num_masks == 0:
            return CompactMask(
                [],
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                new_image_shape,
            )

        # Vectorised bounds check: compute every new [x1,y1,x2,y2] at once.
        # For the common case (InferenceSlicer tiles that fit fully inside the
        # new canvas) this catches the "no clipping needed" path in O(N) numpy
        # without touching any RLE data.
        new_offsets: npt.NDArray[np.int32] = self._offsets + np.array(
            [dx, dy], dtype=np.int32
        )
        x1s = new_offsets[:, 0]
        y1s = new_offsets[:, 1]
        x2s = x1s + self._crop_shapes[:, 1] - 1
        y2s = y1s + self._crop_shapes[:, 0] - 1

        needs_clip: npt.NDArray[np.bool_] = (
            (x1s < 0) | (y1s < 0) | (x2s >= new_w) | (y2s >= new_h)
        )

        if not needs_clip.any():
            # Fast path: pure offset arithmetic, no decode/re-encode needed.
            return CompactMask(
                list(self._rles),
                self._crop_shapes.copy(),
                new_offsets,
                new_image_shape,
            )

        # Slow path: only decode+clip+re-encode the masks that actually overflow.
        out_rles: list[npt.NDArray[np.int32]] = []
        out_crop_shapes: list[tuple[int, int]] = []
        out_offsets_list: list[tuple[int, int]] = []

        for mask_idx in range(num_masks):
            x1 = int(x1s[mask_idx])
            y1 = int(y1s[mask_idx])
            x2 = int(x2s[mask_idx])
            y2 = int(y2s[mask_idx])

            if not needs_clip[mask_idx]:
                out_rles.append(self._rles[mask_idx])
                out_crop_shapes.append(
                    (
                        int(self._crop_shapes[mask_idx, 0]),
                        int(self._crop_shapes[mask_idx, 1]),
                    )
                )
                out_offsets_list.append((x1, y1))
                continue

            ix1 = max(0, x1)
            iy1 = max(0, y1)
            ix2 = min(new_w - 1, x2)
            iy2 = min(new_h - 1, y2)

            if ix1 > ix2 or iy1 > iy2:
                anchor_x = min(max(x1, 0), new_w - 1)
                anchor_y = min(max(y1, 0), new_h - 1)
                out_rles.append(_mask_to_rle_counts(np.zeros((1, 1), dtype=bool)))
                out_crop_shapes.append((1, 1))
                out_offsets_list.append((anchor_x, anchor_y))
                continue

            crop = self.crop(mask_idx)
            clipped = crop[iy1 - y1 : iy2 - y1 + 1, ix1 - x1 : ix2 - x1 + 1]
            out_rles.append(_mask_to_rle_counts(clipped))
            out_crop_shapes.append((iy2 - iy1 + 1, ix2 - ix1 + 1))
            out_offsets_list.append((ix1, iy1))

        return CompactMask(
            out_rles,
            np.array(out_crop_shapes, dtype=np.int32),
            np.array(out_offsets_list, dtype=np.int32),
            new_image_shape,
        )

    # ------------------------------------------------------------------
    # Resize
    # ------------------------------------------------------------------

    def resize(self, new_image_shape: tuple[int, int]) -> CompactMask:
        """Return a new CompactMask scaled to a different image resolution.

        The result equals resizing each dense mask with
        ``cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)``, pixel for
        pixel. Each new crop spans the output pixels that sample the old crop, so
        crops stay tight under any scale factor, including non-uniform ones. A crop
        that no output pixel samples (a small mask on a large downscale) becomes a
        ``1x1`` all-``False`` crop.

        Performance notes:

        * Crop boxes are computed for all masks at once with ``searchsorted``.
        * Each crop is resampled by indexing its decoded pixels; the full image
          mask is never materialised.
        * All-``False`` crops skip decode entirely.
        * For N >= 8, resize runs in a thread pool.

        Args:
            new_image_shape: ``(H, W)`` of the target image.

        Returns:
            New :class:`~supervision.detection.shapes.compact_mask.CompactMask` with
            updated ``image_shape``, offsets, crop shapes, and re-encoded RLE crops.

        Raises:
            ValueError: If any dimension in *new_image_shape* is ``<= 0``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> from supervision.detection.shapes.compact_mask import CompactMask
            >>> masks = np.zeros((1, 100, 100), dtype=bool)
            >>> masks[0, 20:40, 30:60] = True
            >>> xyxy = np.array([[30, 20, 59, 39]], dtype=np.float32)
            >>> cm = CompactMask.from_dense(masks, xyxy, image_shape=(100, 100))
            >>> small = cm.resize((50, 50))
            >>> small.shape
            (1, 50, 50)
            >>> small.offsets[0].tolist()
            [15, 10]
            >>> small.crop(0).shape
            (10, 15)

            ```
        """
        from concurrent.futures import ThreadPoolExecutor

        new_h, new_w = new_image_shape
        if new_h <= 0 or new_w <= 0:
            raise ValueError("new_image_shape must contain positive dimensions")

        # fast path — identity resize; list() creates a new container but the
        # individual RLE numpy arrays are shared (shallow copy).  Callers must
        # not mutate returned RLE arrays in-place.
        if (new_h, new_w) == self._image_shape:
            return CompactMask(
                list(self._rles),
                self._crop_shapes.copy(),
                self._offsets.copy(),
                new_image_shape,
            )

        # empty guard
        if len(self) == 0:
            return CompactMask(
                [],
                np.empty((0, 2), dtype=np.int32),
                np.empty((0, 2), dtype=np.int32),
                new_image_shape,
            )

        img_h, img_w = self._image_shape
        row_src = _nearest_source_index(img_h, new_h)
        col_src = _nearest_source_index(img_w, new_w)

        # The source index is non-decreasing in the output index, so the outputs
        # sampling the source range [x1, x2) are the contiguous range
        # [first j with src[j] >= x1, first j with src[j] >= x2).
        x1s = self._offsets[:, 0]
        y1s = self._offsets[:, 1]
        x2s = x1s + self._crop_shapes[:, 1]
        y2s = y1s + self._crop_shapes[:, 0]
        new_x1s = np.searchsorted(col_src, x1s, side="left")
        new_y1s = np.searchsorted(row_src, y1s, side="left")
        new_x2s = np.searchsorted(col_src, x2s, side="left")
        new_y2s = np.searchsorted(row_src, y2s, side="left")
        new_crop_ws = new_x2s - new_x1s
        new_crop_hs = new_y2s - new_y1s

        n = len(self)
        vanished = (new_crop_ws == 0) | (new_crop_hs == 0)

        def resize_one(i: int) -> npt.NDArray[np.int32]:
            """Resample crop ``i``, or return a 1x1 all-False RLE if it vanished."""
            if vanished[i]:
                return np.array([1], dtype=np.int32)
            # Crop-local source indices of the output rows and columns.
            row_idx = row_src[new_y1s[i] : new_y2s[i]] - y1s[i]
            col_idx = col_src[new_x1s[i] : new_x2s[i]] - x1s[i]
            return _resize_crop(
                self._rles[i],
                int(self._crop_shapes[i, 0]),
                int(self._crop_shapes[i, 1]),
                row_idx,
                col_idx,
            )

        if n >= _PARALLEL_THRESHOLD:
            with ThreadPoolExecutor(max_workers=min(n, os.cpu_count() or 4)) as pool:
                new_rles: list[npt.NDArray[np.int32]] = list(
                    pool.map(resize_one, range(n))
                )
        else:
            new_rles = [resize_one(i) for i in range(n)]

        # A vanished crop keeps a valid 1x1 shape at an in-bounds offset.
        new_crop_ws = np.where(vanished, 1, new_crop_ws)
        new_crop_hs = np.where(vanished, 1, new_crop_hs)
        new_x1s = np.minimum(new_x1s, new_w - 1)
        new_y1s = np.minimum(new_y1s, new_h - 1)

        new_crop_shapes = np.column_stack((new_crop_hs, new_crop_ws)).astype(np.int32)
        new_offsets = np.column_stack((new_x1s, new_y1s)).astype(np.int32)
        return CompactMask(new_rles, new_crop_shapes, new_offsets, new_image_shape)


def _polygon_to_compact_mask(
    vertices: npt.NDArray[np.number], resolution_wh: tuple[int, int]
) -> CompactMask:
    """Rasterize one polygon and encode only its rounded vertex bounds.

    The vertices are rounded to whole pixels and the polygon is rasterized on the
    full frame with :func:`~supervision.detection.shapes.converters.polygon_to_mask`,
    which keeps the clipping and boundary pixels of the dense loaders on every
    drawing backend. Every filled pixel lies within the rounded vertex bounds, so
    encoding only that crop is lossless. No reference to the frame survives the call.

    Args:
        vertices: Polygon vertices of shape ``(N, 2)`` in pixel coordinates, possibly
            sub-pixel floats.
        resolution_wh: Image width and height in pixels.

    Returns:
        A :class:`~supervision.detection.shapes.compact_mask.CompactMask` holding one
        mask of shape ``(1, height, width)``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.compact_mask import (
        ...     _polygon_to_compact_mask,
        ... )
        >>> vertices = np.array([[2.4, 1.6], [6.6, 1.6], [6.6, 5.4], [2.4, 5.4]])
        >>> mask = _polygon_to_compact_mask(vertices, resolution_wh=(10, 8))
        >>> mask.shape
        (1, 8, 10)
        >>> mask.bbox_xyxy.tolist()
        [[2, 2, 7, 5]]

        ```
    """
    width, height = resolution_wh
    polygon = np.round(vertices).astype(np.int32)
    # The raster holds only 0 and 1, so a bool view is exact and skips a second
    # frame-sized copy.
    mask = polygon_to_mask(polygon=polygon, resolution_wh=resolution_wh).view(np.bool_)
    # Round before deriving the crop: truncating the floating-point bounds would
    # drop foreground pixels at the right or bottom polygon edge.
    bounds = polygon_to_xyxy(polygon)
    return CompactMask.from_dense(
        masks=mask[np.newaxis, ...],
        xyxy=bounds[np.newaxis, :],
        image_shape=(height, width),
    )
