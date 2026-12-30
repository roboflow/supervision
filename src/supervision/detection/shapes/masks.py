from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision._cv2._components import _contains_holes
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.image.ops import _true_bounds


def count_mask_pixels(masks: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
    """Count the number of True pixels in each mask.

    Uses ``np.count_nonzero`` (no axis), which dispatches to a SIMD popcount
    over the raw bool buffer and is ~6x faster than ``np.sum(mask, axis=(1, 2))``.

    Args:
        masks: Boolean mask array of shape ``(N, H, W)``.

    Returns:
        Int64 array of shape ``(N,)`` with the True-pixel count per mask.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.masks import count_mask_pixels
        >>> m = np.zeros((2, 4, 4), dtype=bool)
        >>> m[0, :2, :2] = True  # 4 pixels
        >>> m[1, :3, :3] = True  # 9 pixels
        >>> count_mask_pixels(m)
        array([4, 9])

        ```
    """
    return np.fromiter(
        (np.count_nonzero(m) for m in masks), dtype=np.int64, count=len(masks)
    )


def move_masks(
    masks: npt.NDArray[np.bool_],
    offset: npt.NDArray[np.integer],
    resolution_wh: tuple[int, int],
) -> npt.NDArray[np.bool_]:
    """Offset the masks in an array by the specified (x, y) amount.

    Args:
        masks: A 3D array of binary masks corresponding to the
            predictions. Shape: `(N, H, W)`, where N is the number of predictions, and
            H, W are the dimensions of each mask.
        offset: An array of shape `(2,)` containing int values
            `[dx, dy]`. Supports both positive and negative values for bidirectional
            movement. Any integer dtype works; slice bounds are computed without
            integer overflow.
        resolution_wh: The width and height of the desired mask
            resolution.

    Returns:
        Repositioned masks, optionally padded to the specified shape. A shift that
            moves the masks entirely outside the target resolution returns
            all-`False` masks.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([[[False, False, False, False],
        ...                   [False, True,  True,  False],
        ...                   [False, True,  True,  False],
        ...                   [False, False, False, False]]], dtype=bool)
        >>> offset = np.array([1, 1])
        >>> sv.move_masks(mask, offset, resolution_wh=(4, 4))
        array([[[False, False, False, False],
                [False, False, False, False],
                [False, False,  True,  True],
                [False, False,  True,  True]]])
        >>> offset = np.array([-2, 2])
        >>> sv.move_masks(mask, offset, resolution_wh=(4, 4))
        array([[[False, False, False, False],
                [False, False, False, False],
                [False, False, False, False],
                [ True, False, False, False]]])

        ```
    """
    # Slice bounds must not overflow an integer offset or frame dimension's dtype.
    dx, dy, width, height = (
        value.item() if isinstance(value, np.integer) else value
        for value in (offset[0], offset[1], resolution_wh[0], resolution_wh[1])
    )
    mask_array = np.full((masks.shape[0], height, width), False)

    if dx < 0:
        source_x_start = -dx
        source_x_end = min(masks.shape[2], width - dx)
        destination_x_start = 0
        destination_x_end = min(width, masks.shape[2] + dx)
    else:
        source_x_start = 0
        source_x_end = min(masks.shape[2], width - dx)
        destination_x_start = dx
        destination_x_end = dx + source_x_end - source_x_start

    if dy < 0:
        source_y_start = -dy
        source_y_end = min(masks.shape[1], height - dy)
        destination_y_start = 0
        destination_y_end = min(height, masks.shape[1] + dy)
    else:
        source_y_start = 0
        source_y_end = min(masks.shape[1], height - dy)
        destination_y_start = dy
        destination_y_end = dy + source_y_end - source_y_start

    if source_x_end > source_x_start and source_y_end > source_y_start:
        mask_array[
            :,
            destination_y_start:destination_y_end,
            destination_x_start:destination_x_end,
        ] = masks[:, source_y_start:source_y_end, source_x_start:source_x_end]

    return mask_array


def _rle_centroid(
    counts: npt.NDArray[np.int32],
    height: int,
    width: int,
    offset: npt.NDArray[np.int32],
) -> tuple[int, int]:
    """Compute an integer centroid from prefix sums at foreground run boundaries.

    Args:
        counts: Column-major run lengths, starting with background.
        height: Crop height.
        width: Crop width.
        offset: Crop origin in image coordinates, in (x, y) order.

    Returns:
        Mean pixel center rounded down in image coordinates, or (0, 0) if empty.

    Raises:
        ValueError: If any run has a negative length.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.masks import _rle_centroid
        >>> counts = np.array([1, 4, 1], dtype=np.int32)
        >>> _rle_centroid(counts, 3, 2, np.array([4, 5], dtype=np.int32))
        (5, 6)

        ```
    """
    if counts.min(initial=0) < 0:
        raise ValueError("Run lengths must be non-negative.")
    if height == 0 or width == 0:
        return 0, 0
    size = height * width
    wide = size * max(height, width) > np.iinfo(np.int64).max
    area = x_sum = y_sum = position = 0

    # Process whole background/foreground pairs in bounded blocks. A trailing
    # background run cannot contribute to either moment.
    paired = len(counts) - len(counts) % 2
    block_size = 1 << 16
    for start in range(0, paired, block_size):
        block = counts[start : min(start + block_size, paired)]
        ends = np.cumsum(block, dtype=np.int64)
        ends += position
        if ends[-1] > size:
            # Like crop(), truncate overlong runs at the edge of the crop.
            np.minimum(ends, size, out=ends)
        position = int(ends[-1])
        area += int((ends[1::2] - ends[::2]).sum())

        # A prefix covers q complete columns and r pixels of the next one.
        # Double the coordinates so that pixel centers are odd integers.
        q, r = np.divmod(ends, height)
        if wide:
            # A large virtual crop can overflow int64 even for a single run.
            q, r = q.astype(object), r.astype(object)
        x = height * q * q + r * (2 * q + 1)
        y = q * height * height + r * r
        x_sum += int((x[1::2] - x[::2]).sum())
        y_sum += int((y[1::2] - y[::2]).sum())

    if not area:
        return 0, 0
    # Float division can round a center just below a pixel boundary up to it.
    return x_sum // (2 * area) + int(offset[0]), y_sum // (2 * area) + int(offset[1])


def calculate_masks_centroids(
    masks: npt.NDArray[np.bool_] | CompactMask,
) -> npt.NDArray[np.int_]:
    """Calculate the centroids of binary masks in a tensor.

    Args:
        masks: A 3D NumPy array of shape (num_masks, height, width).
            Each 2D array in the tensor represents a binary mask. Also accepts a
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Returns:
        A 2D NumPy array of shape (num_masks, 2), where each row contains the x and y
            coordinates (in that order) of the centroid of the corresponding mask.

    Raises:
        ValueError: If a compact mask contains a negative run length.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> masks = np.zeros((1, 10, 10), dtype=bool)
        >>> masks[0, 2:6, 2:6] = True
        >>> sv.calculate_masks_centroids(masks)
        array([[4, 4]])

        ```
    """
    if isinstance(masks, CompactMask):
        centroids = np.empty((len(masks), 2), dtype=np.int_)
        shapes = np.asarray(masks._crop_shapes)
        offsets = np.asarray(masks.offsets)
        for i in range(len(masks)):
            height, width = shapes[i]
            centroids[i] = _rle_centroid(
                counts=np.asarray(masks._rles[i]),
                height=int(height),
                width=int(width),
                offset=offsets[i],
            )

        return centroids

    # Use the underlying pixels for ndarray subclasses such as masked arrays.
    masks = np.asarray(masks)
    n, height, width = masks.shape
    if not n or not height or not width:
        return np.zeros((n, 2), dtype=int)
    # Boolean counts can be accumulated as integers. Keep fractional weights
    # when callers supply numeric masks.
    is_bool = masks.dtype == np.bool_
    dtype = np.int64 if is_bool else np.float64
    # Padding-invariant tolerance scaled to input float precision so signed
    # decimal cancellation snaps to (0, 0) without suppressing resolvable mass.
    tol_factor = (
        min(
            8.0 * float(np.finfo(cast("np.dtype[np.floating[Any]]", masks.dtype)).eps),
            1e-3,
        )
        if masks.dtype.kind == "f"
        else 0.0
    )
    if height * width <= 96 * 96:
        # A single reduction per axis costs less than finding a crop per small mask.
        col_sums = masks.sum(axis=1, dtype=dtype)
        row_sums = masks.sum(axis=2, dtype=dtype)
        xs = col_sums @ (np.arange(width) + 0.5)
        ys = row_sums @ (np.arange(height) + 0.5)
        # Boolean masks use the SIMD nonzero count; numeric masks divide by
        # total weight so 0/255 and soft masks stay in image coordinates.
        if is_bool:
            counts = np.maximum(count_mask_pixels(masks), 1)
            return np.column_stack((xs / counts, ys / counts)).astype(int)
        totals = col_sums.sum(axis=1, dtype=dtype)
        finite_totals = np.isfinite(totals)
        if tol_factor:
            zero_mask = ~finite_totals
            if np.any(finite_totals):
                finite_masks = masks[finite_totals].astype(dtype, copy=False)
                peaks = np.max(np.abs(finite_masks), axis=(1, 2))
                nonzero = peaks > 0
                cancelled = ~nonzero
                if np.any(nonzero):
                    nz_peaks = peaks[nonzero]
                    scaled_mass = np.abs(
                        finite_masks[nonzero] / nz_peaks[:, None, None]
                    ).sum(axis=(1, 2), dtype=dtype)
                    cancelled[nonzero] = (
                        np.abs(totals[finite_totals][nonzero]) / nz_peaks
                        <= scaled_mass * tol_factor
                    )
                zero_mask[finite_totals] = cancelled
        else:
            zero_mask = (~finite_totals) | (totals == 0)
        safe_totals = np.where(zero_mask, 1.0, totals)
        centers = np.column_stack((xs / safe_totals, ys / safe_totals))
        centers[zero_mask | ~np.isfinite(centers).all(axis=1)] = 0.0
        return centers.astype(int)

    centers = np.zeros((n, 2), dtype=np.float64)
    for i, mask in enumerate(masks):
        bounds = _true_bounds(mask)
        if bounds is None:
            continue
        x, y, right, bottom = bounds
        crop = mask[y:bottom, x:right]
        # The x moment only needs column totals and the y moment only row totals.
        # Use the original pixel centers so an offset crop keeps frame coordinates.
        columns = crop.sum(axis=0, dtype=dtype)
        rows = crop.sum(axis=1, dtype=dtype)
        total: int | float
        if is_bool:
            total = int(np.count_nonzero(crop))
            if total == 0:
                continue
        else:
            total = float(columns.sum(dtype=dtype))
            if not np.isfinite(total) or total == 0:
                continue
            if tol_factor:
                crop_f = crop.astype(dtype, copy=False)
                peak = float(np.max(np.abs(crop_f)))
                if peak == 0:
                    continue
                scaled_crop_mass = float(np.abs(crop_f / peak).sum(dtype=dtype))
                if abs(total) / peak <= scaled_crop_mass * tol_factor:
                    continue
        cx = (columns @ (np.arange(len(columns)) + (x + 0.5))) / total
        cy = (rows @ (np.arange(len(rows)) + (y + 0.5))) / total
        if np.isfinite(cx) and np.isfinite(cy):
            centers[i, 0] = cx
            centers[i, 1] = cy
    return centers.astype(int)


def contains_holes(mask: npt.NDArray[np.bool_]) -> bool:
    """Checks if the binary mask contains holes (background pixels fully enclosed by
    foreground pixels).

    Args:
        mask: 2D binary mask where `True` indicates foreground
            object and `False` indicates background.

    Returns:
        True if holes are detected, False otherwise.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([
        ...     [0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0],
        ...     [0, 1, 0, 1, 0],
        ...     [0, 1, 1, 1, 0],
        ...     [0, 0, 0, 0, 0]
        ... ]).astype(bool)
        >>> sv.contains_holes(mask=mask)
        True
        >>> mask = np.array([
        ...     [0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0],
        ...     [0, 1, 1, 1, 0],
        ...     [0, 1, 1, 1, 0],
        ...     [0, 0, 0, 0, 0]
        ... ]).astype(bool)
        >>> sv.contains_holes(mask=mask)
        False

        ```

    ![contains_holes](https://media.roboflow.com/supervision-docs/contains-holes.png){ align=center width="800" }
    """  # noqa E501 // docs
    return _contains_holes(mask)


def contains_multiple_segments(
    mask: npt.NDArray[np.bool_], connectivity: int = 4
) -> bool:
    """Checks if the binary mask contains multiple unconnected foreground segments.

    Args:
        mask: 2D binary mask where `True` indicates foreground
            object and `False` indicates background.
        connectivity: Default: 4 is 4-way connectivity, which means that
            foreground pixels are the part of the same segment/component
            if their edges touch.
            Alternatively: 8 for 8-way connectivity, when foreground pixels are
            connected by their edges or corners touch.

    Returns:
        True when the mask contains multiple not connected components, False otherwise.

    Raises:
        ValueError: If connectivity(int) parameter value is not 4 or 8.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([
        ...     [0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 0, 1, 1],
        ...     [0, 1, 1, 0, 1, 1],
        ...     [0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0, 0],
        ...     [0, 1, 1, 1, 0, 0]
        ... ]).astype(bool)
        >>> sv.contains_multiple_segments(mask=mask, connectivity=4)
        True
        >>> mask = np.array([
        ...     [0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 1, 1],
        ...     [0, 1, 1, 1, 1, 1],
        ...     [0, 1, 1, 1, 1, 1],
        ...     [0, 1, 1, 1, 1, 1],
        ...     [0, 0, 0, 0, 0, 0]
        ... ]).astype(bool)
        >>> sv.contains_multiple_segments(mask=mask, connectivity=4)
        False

        ```

    ![contains_multiple_segments](https://media.roboflow.com/supervision-docs/contains-multiple-segments.png){ align=center width="800" }
    """  # noqa E501 // docs
    if connectivity != 4 and connectivity != 8:
        raise ValueError(
            "Incorrect connectivity value. Possible connectivity values: 4 or 8."
        )
    mask_uint8 = mask.astype(np.uint8)
    labels = np.zeros_like(mask_uint8, dtype=np.int32)
    number_of_labels, _ = cv2.connectedComponents(
        mask_uint8, labels, connectivity=connectivity
    )
    return bool(number_of_labels > 2)


def resize_masks(
    masks: npt.NDArray[np.bool_], max_dimension: int = 640
) -> npt.NDArray[np.bool_]:
    """Resize all masks in the array to have a maximum dimension of max_dimension,
    maintaining aspect ratio.

    Args:
        masks: 3D array of binary masks with shape (N, H, W).
        max_dimension: The maximum dimension for the resized masks. Each spatial
            axis retains at least one pixel.

    Returns:
        Array of resized masks.

    Raises:
        ValueError: If either spatial dimension is zero.
    """
    height, width = masks.shape[1:]
    if height == 0 or width == 0:
        raise ValueError("Mask spatial dimensions must be positive.")
    longest = max(height, width)
    if max_dimension >= longest:
        return masks

    # Scale with integer products, not a float ratio. `480 / 704 * 704` is
    # 479.99999999999994, so `int()` dropped a pixel from an axis whose exact
    # size is whole, including the longest axis that should reach the limit.
    limit = int(max_dimension)
    new_height = max(1, height * limit // longest)
    new_width = max(1, width * limit // longest)

    x = np.linspace(0, width - 1, new_width).astype(int)
    y = np.linspace(0, height - 1, new_height).astype(int)
    xv, yv = np.meshgrid(x, y)

    resized_masks = masks[:, yv, xv]

    return resized_masks.reshape(masks.shape[0], new_height, new_width)


def _within_edge_distance(
    main_mask: npt.NDArray[np.bool_], threshold: float
) -> npt.NDArray[np.bool_]:
    """Mark the pixels within `threshold` of the nearest pixel of `main_mask`.

    Euclidean distances between pixel centres are computed in float64. A pixel
    `d` pixels away along an axis is `d` away, and one `d` pixels away along a
    diagonal is `d * sqrt(2)` away. The transform is limited to the main mask's
    bounding box, expanded by the threshold rounded up to a whole pixel and
    clipped to the mask.

    Args:
        main_mask: Boolean `(H, W)` mask with at least one `True` pixel.
        threshold: Largest distance to mark; finite and not negative.

    Returns:
        Boolean `(H, W)` mask, `True` where the computed distance is at most
        `threshold`.

    Example:
        ```pycon
        >>> main_mask = np.zeros((3, 3), dtype=bool)
        >>> main_mask[0, 0] = True
        >>> _within_edge_distance(main_mask, 2.8).astype(int).tolist()
        [[1, 1, 1], [1, 1, 1], [1, 1, 0]]

        ```
    """
    from scipy import ndimage

    roi = mask_to_roi(main_mask)
    assert roi is not None
    x1, y1, x2, y2 = roi
    reach = int(np.ceil(threshold))
    window = (
        slice(max(y1 - reach, 0), y2 + reach),
        slice(max(x1 - reach, 0), x2 + reach),
    )
    nearby = np.zeros_like(main_mask)
    nearby[window] = ndimage.distance_transform_edt(~main_mask[window]) <= threshold
    return nearby


def filter_segments_by_distance(
    mask: npt.NDArray[np.bool_],
    absolute_distance: float | None = 100.0,
    relative_distance: float | None = None,
    connectivity: int = 8,
    mode: Literal["edge", "centroid"] = "edge",
) -> npt.NDArray[np.bool_]:
    """Keep the largest connected component and any other components within a distance
    threshold.

    Distance can be absolute in pixels or relative to the image diagonal.
    A component is kept if its computed distance is at most the threshold.

    Args:
        mask: Boolean mask HxW.
        absolute_distance: Max allowed distance in pixels to the main component.
            Ignored if `relative_distance` is provided.
        relative_distance: Fraction of the diagonal. If set, threshold = fraction * sqrt(H^2 + W^2).
        connectivity: Defines which neighboring pixels are considered connected.
            - 4-connectedness: Only orthogonal neighbors.
              ```
              [ ][X][ ]
              [X][O][X]
              [ ][X][ ]
              ```
            - 8-connectedness: Includes diagonal neighbors.
              ```
              [X][X][X]
              [X][O][X]
              [X][X][X]
              ```
            Default is 8.
        mode: Defines how distance between components is measured.
            - "edge": Uses the Euclidean distance between the centres of the two
              nearest pixels of the components, computed in float64. With one
              empty pixel between two pixels in the same row or column, their
              centres are 2 pixels apart.
            - "centroid": Uses distance between component centroids.

    Returns:
        Boolean mask after filtering.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ... ], dtype=bool)
        >>> sv.filter_segments_by_distance(
        ...     mask,
        ...     absolute_distance=3,
        ...     mode="edge",
        ...     connectivity=8
        ... ).astype(int)
        array([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
               [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])

        ```

        The nearby 2x2 block at columns 6-7 is kept because its edge distance
        is within 3 pixels. The distant block at columns 9-10 is removed.
    """  # noqa E501 // docs
    if mask.dtype != bool:
        raise TypeError("mask must be boolean")

    height, width = mask.shape
    if not np.any(mask):
        return cast(npt.NDArray[np.bool_], mask.copy())

    image = cast(npt.NDArray[np.uint8], mask.astype(np.uint8))
    components = cv2.connectedComponentsWithStats(image, connectivity=connectivity)
    num_labels = int(components[0])
    labels = cast(npt.NDArray[np.int32], components[1])
    stats = cast(npt.NDArray[np.int32], components[2])
    centroids = cast(npt.NDArray[np.float64], components[3])

    if num_labels <= 1:
        return cast(npt.NDArray[np.bool_], mask.copy())

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    candidates = 1 + np.flatnonzero(areas == max_area)
    # Use coordinates for equal-area ties so native and fallback labels agree.
    main_label = min(
        (int(label) for label in candidates),
        key=lambda label: (int(stats[label, 0]), int(stats[label, 1]), label),
    )

    if relative_distance is not None:
        diagonal = float(np.hypot(height, width))
        threshold = float(relative_distance) * diagonal
    elif absolute_distance is not None:
        threshold = float(absolute_distance)
    else:
        raise ValueError("Either absolute_distance or relative_distance must be set.")

    keep_labels: npt.NDArray[np.bool_] = np.zeros(num_labels, dtype=bool)
    keep_labels[main_label] = True

    if mode == "centroid":
        differences = centroids[1:] - centroids[main_label]
        distances = np.sqrt(np.sum(differences**2, axis=1))
        nearby = 1 + np.where(distances <= threshold)[0]
        keep_labels[nearby] = True
    elif mode == "edge":
        main_mask = labels == main_label
        if np.isnan(threshold) or threshold < 0:
            nearby_main = np.zeros_like(main_mask)
        elif np.isposinf(threshold):
            nearby_main = np.ones_like(main_mask)
        else:
            nearby_main = _within_edge_distance(main_mask, threshold)
        for label in range(1, num_labels):
            if label == main_label:
                continue
            component = labels == label
            if not np.any(component):
                continue
            if np.any(nearby_main & component):
                keep_labels[label] = True
    else:
        raise ValueError("mode must be 'edge' or 'centroid'")

    return keep_labels[labels]


def mask_to_roi(mask: npt.NDArray[np.bool_]) -> tuple[int, int, int, int] | None:
    """Return exclusive ``(x1, y1, x2, y2)`` bounds for true mask pixels.

    Use this helper when you need NumPy slice semantics. Unlike
    :func:`~supervision.detection.shapes.converters.mask_to_xyxy`, this
    function uses exclusive upper bounds (``+1``) and returns ``None`` for
    empty masks instead of zeros. The inclusive ``mask_to_xyxy`` convention
    stays in place for compatibility with CompactMask and box-based adapters.

    Args:
        mask: 2D boolean array of shape ``(H, W)``.

    Returns:
        Exclusive ``(x1, y1, x2, y2)`` bounds, or ``None`` when the mask
        has no true pixels.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.masks import mask_to_roi
        >>> mask = np.zeros((10, 10), dtype=bool)
        >>> mask[2:5, 3:6] = True
        >>> mask_to_roi(mask)
        (3, 2, 6, 5)

        ```
    """
    rows = np.flatnonzero(np.any(mask, axis=1))
    if len(rows) == 0:
        return None
    cols = np.flatnonzero(np.any(mask, axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


_mask_to_roi = mask_to_roi


def _compact_masks_to_roi(
    masks: CompactMask,
    image_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Return exclusive bounding-box union for compact masks.

    Uses crop metadata (offsets + shapes) and RLE foreground counts to exclude
    all-False masks without decoding crops.

    Args:
        masks: Compact mask collection.
        image_shape: Image dimensions as ``(height, width)``.

    Returns:
        Exclusive ``(x1, y1, x2, y2)`` union of the stored crop boxes of non-empty
        masks, clipped to the image, or ``None`` when no mask has foreground or the
        clipped union is empty. A loose crop can yield bounds even when its true
        pixels lie outside the image.
    """
    bboxes = masks.bbox_xyxy[masks.area > 0]
    if len(bboxes) == 0:
        return None
    image_h, image_w = image_shape
    x_min = max(0, int(bboxes[:, 0].min()))
    y_min = max(0, int(bboxes[:, 1].min()))
    # Convert inclusive maxima to exclusive bounds before clipping.
    x_max = min(image_w, int(bboxes[:, 2].max()) + 1)
    y_max = min(image_h, int(bboxes[:, 3].max()) + 1)
    if x_min >= x_max or y_min >= y_max:
        return None
    return x_min, y_min, x_max, y_max


def _masks_to_roi(
    masks: CompactMask | npt.NDArray[Any],
    image_shape: tuple[int, int],
    xyxy: npt.NDArray[np.number] | None = None,
) -> tuple[int, int, int, int] | None:
    """Return exclusive true-pixel bounds for dense or compact masks.

    Args:
        masks: Dense boolean mask array of shape ``(N, H, W)`` or ``(H, W)``,
            or a :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
        image_shape: Image dimensions as ``(height, width)``.
        xyxy: Optional detection boxes of shape ``(N, 4)`` in
            ``[x1, y1, x2, y2]`` format. When provided, the dense path
            first checks whether all true pixels fall within the union of
            boxes whose masks have true pixels; if so the box bounds are
            returned without a full pixel scan.

    Returns:
        Exclusive ``(x1, y1, x2, y2)`` bounds, or ``None`` when no true
        pixels exist.
    """
    if isinstance(masks, CompactMask):
        return _compact_masks_to_roi(masks=masks, image_shape=image_shape)
    mask_array = np.asarray(masks, dtype=bool)
    if mask_array.size == 0 or not mask_array.any():
        return None
    # Fast path: union of detection boxes (O(N)) avoids a full N·H·W pixel scan
    # when boxes are mask-derived. Guard it with an `any()` check over the ROI so
    # loose boxes cannot clip true pixels that lie outside the box union.
    if xyxy is not None and len(xyxy) > 0:
        if mask_array.ndim == 3 and len(xyxy) == len(mask_array):
            # All-False masks cover no pixels, so their boxes must not widen
            # the union; at least one box remains because some pixel is true.
            xyxy = xyxy[mask_array.any(axis=(1, 2))]
        image_h, image_w = image_shape
        box_roi = (
            max(0, int(np.floor(xyxy[:, 0].min()))),
            max(0, int(np.floor(xyxy[:, 1].min()))),
            min(image_w, int(np.floor(xyxy[:, 2].max())) + 1),
            min(image_h, int(np.floor(xyxy[:, 3].max())) + 1),
        )
        x1, y1, x2, y2 = box_roi
        if x1 < x2 and y1 < y2:
            union = mask_array if mask_array.ndim == 2 else np.any(mask_array, axis=0)
            # Return box bounds only when all true pixels fall within the box.
            # Slice-based checks avoid allocating a full-frame copy.
            if (
                # Some foreground inside the box, so the crop is not empty.
                union[y1:y2, x1:x2].any()
                # None in the rows above or below, so cropping to the box loses nothing.
                and not union[:y1].any()
                and not union[y2:].any()
                # None left or right either; the box may still be looser than the mask.
                and not union[y1:y2, :x1].any()
                and not union[y1:y2, x2:].any()
            ):
                return box_roi
            return mask_to_roi(union)
    if mask_array.ndim == 2:
        union = mask_array
    else:
        union = np.any(mask_array, axis=0)
    return mask_to_roi(union)
