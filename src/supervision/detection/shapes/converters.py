from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision._cv2._drawing import _fill_poly
from supervision.image.ops import _true_bounds
from supervision.utils.internal import warn_deprecated

MIN_POLYGON_POINT_COUNT = 3
#: Masks smaller than this many pixels are searched whole: cropping them saves
#: less than finding the crop costs.
_CONTOUR_CROP_MIN_PIXELS = 1 << 16
#: The crop is used only when its box covers at most this fraction of the mask.
_CONTOUR_CROP_MAX_FRACTION = 0.5
CoordinateConvention = Literal["inclusive", "exclusive"]
_NUMERIC_DTYPE_KINDS = "iuf"
#: Shortest compressed RLE text decoded with array operations. The scalar loop
#: decodes shorter texts faster than the fixed cost of the array calls.
_BASE48_ARRAY_MIN_CHARS = 80
#: Most characters of one value the array decoder accepts: twelve carry 60 bits,
#: which still fit int64 beside the sign.
_BASE48_ARRAY_MAX_VALUE_CHARS = 12
#: Image pixels a full-image decode must exceed, plus
#: :data:`~supervision.detection.shapes.converters._RLE_BOX_DECODE_PIXELS_PER_RUN`
#: per run, before it locates the foreground first. Smaller or more fragmented
#: images expand every run directly, which then costs less.
_RLE_BOX_DECODE_MIN_PIXELS = 1 << 15
#: Pixels of direct expansion that locating one run costs.
_RLE_BOX_DECODE_PIXELS_PER_RUN = 32
#: Limit separate column fills so Python overhead stays bounded on fragmented masks.
_RLE_MAX_SLICE_FILLS = 8
#: Columns copied at a time when column-ordered pixels are written into a
#: row-ordered mask, so the columns being read stay in the processor cache.
_COLUMN_ORDER_COPY_COLUMNS = 64
#: Fewest run lengths written to compressed RLE text with array operations. The
#: scalar loop writes shorter lists faster than the fixed cost of the array calls.
_BASE48_ARRAY_MIN_VALUES = 96
_INT32_LIMITS = np.iinfo(np.int32)


def _polygon_vertices_to_int32(
    vertices: npt.NDArray[np.number],
) -> npt.NDArray[np.int32]:
    """Clip and truncate finite vertices to signed 32-bit coordinates.

    Args:
        vertices: Finite numeric polygon vertices.

    Returns:
        Vertices clipped to the signed 32-bit range and truncated toward zero.

    Examples:
        ```pycon
        >>> _polygon_vertices_to_int32(np.array([[1.5, 2**40]])).tolist()
        [[1, 2147483647]]

        ```
    """
    # Float32 cannot represent the upper bound. Widen it without narrowing
    # extended-precision floats or changing any integer within int32 range.
    working = vertices.astype(np.result_type(vertices.dtype, np.int32), copy=False)
    clipped = working.clip(_INT32_LIMITS.min, _INT32_LIMITS.max)
    return clipped.astype(np.int32, copy=False)


def _finite_vertices_to_int32(
    vertices: npt.NDArray[Any],
) -> npt.NDArray[np.int32] | None:
    """Clip finite real-number vertices to int32, or return `None` for any other kind.

    Args:
        vertices: Polygon vertices of numeric or object dtype.

    Returns:
        Clipped `int32` vertices of the same shape, or `None` when a vertex is
        non-finite or not a real number, so the caller keeps its legacy handling.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> _finite_vertices_to_int32(np.array([[1.5, 2**40]])).tolist()
        [[1, 2147483647]]
        >>> _finite_vertices_to_int32(np.array([[1.0, np.nan]])) is None
        True

        ```
    """
    if vertices.dtype.kind in _NUMERIC_DTYPE_KINDS:
        if np.isfinite(vertices).all():
            return _polygon_vertices_to_int32(vertices)
        return None
    if vertices.dtype.kind != "O":
        return None
    # Python integers beyond the uint64 range stay objects, so clip them exactly.
    values = vertices.ravel().tolist()
    # Return None unless every vertex is a finite real; the caller handles the rest.
    if not all(
        # A real number that is not a boolean, which would pass as 0 or 1.
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        # Rationals are finite even when conversion to float would overflow.
        and (isinstance(value, numbers.Rational) or math.isfinite(value))
        for value in values
    ):
        return None
    clipped = [
        min(max(int(value), _INT32_LIMITS.min), _INT32_LIMITS.max) for value in values
    ]
    return np.array(clipped, dtype=np.int32).reshape(vertices.shape)


def xyxy_to_polygons(box: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Convert an array of boxes to an array of polygons. Retains the input datatype.

    Args:
        box: An array of boxes (N, 4), where each box is represented as a
            list of four coordinates in the format `(x_min, y_min, x_max, y_max)`.

    Returns:
        An array of polygons (N, 4, 2), where each polygon is
            represented as a list of four coordinates in the format `(x, y)`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> box = np.array([[10, 20, 30, 40]])
        >>> sv.xyxy_to_polygons(box)
        array([[[10, 20],
                [30, 20],
                [30, 40],
                [10, 40]]])

        ```
    """
    polygon = np.zeros((box.shape[0], 4, 2), dtype=box.dtype)
    polygon[:, :, 0] = box[:, [0, 2, 2, 0]]
    polygon[:, :, 1] = box[:, [1, 1, 3, 3]]
    return polygon


def polygon_to_mask(
    polygon: npt.NDArray[np.number] | Sequence[Sequence[float]],
    resolution_wh: tuple[int, int],
) -> npt.NDArray[np.uint8]:
    """Generate a mask from a polygon.

    Finite polygons have their coordinates clipped to the signed 32-bit integer
    range and truncated toward zero. A finite polygon lying wholly left of or
    above the image paints nothing. Numeric objects can reject ordering with
    `TypeError` or `ValueError` if they support numeric conversion.
    Non-finite vertices retain their legacy rasterization and emit a deprecation
    warning as of `0.34.0`. They will raise `ValueError` in `0.37.0`.

    Args:
        polygon: The polygon for which the mask should be generated, given as
            an `(N, 2)` array or a list of `[x, y]` numeric vertices. An empty
            polygon, or one with fewer than `MIN_POLYGON_POINT_COUNT` vertices,
            produces an all-zero mask.
        resolution_wh: The width and height of the desired resolution.

    Returns:
        The generated 2D mask, where the polygon is marked with
            `1`s and the rest is filled with `0`s.

    Raises:
        ValueError: If `polygon` does not have shape `(N, 2)` with numeric
            coordinates.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> polygon = np.array([[2, 2], [6, 2], [6, 6], [2, 6]])
        >>> mask = sv.polygon_to_mask(polygon, resolution_wh=(10, 10))
        >>> int(mask.sum())
        25

        >>> vertices = [[2, 2], [6, 2], [6, 6], [2, 6]]
        >>> int(sv.polygon_to_mask(vertices, resolution_wh=(10, 10)).sum())
        25

        >>> int(sv.polygon_to_mask([], resolution_wh=(4, 4)).sum())
        0

        ```
    """
    polygon_arr = np.asarray(polygon)
    width, height = map(int, resolution_wh)
    mask = np.zeros((height, width), dtype=np.uint8)
    if polygon_arr.size == 0:
        return mask
    if polygon_arr.ndim != 2 or polygon_arr.shape[1] != 2:
        raise ValueError(
            "Polygon must have shape (N, 2) with numeric coordinates; got "
            f"shape {polygon_arr.shape} and dtype {polygon_arr.dtype}."
        )
    vertices = _finite_vertices_to_int32(polygon_arr)
    if vertices is None:
        if polygon_arr.dtype.kind not in _NUMERIC_DTYPE_KINDS:
            raise ValueError(
                "Polygon must have shape (N, 2) with numeric coordinates; got "
                f"shape {polygon_arr.shape} and dtype {polygon_arr.dtype}."
            )
        warn_deprecated(
            "Non-finite vertices in polygon_to_mask are deprecated in `0.34.0` "
            "and will raise ValueError in `0.37.0`."
        )
    if len(polygon_arr) < MIN_POLYGON_POINT_COUNT:
        return mask
    if vertices is None:
        # Non-finite vertices keep the unclipped cast until they raise in 0.37.0.
        vertices = polygon_arr.astype(np.int32)
    else:
        if polygon_arr.dtype.kind == "O":
            negative = vertices < 0
            # Only truncation to zero can erase a sign. Use the converted coordinates
            # elsewhere, so large numeric objects need no extra conversion or ordering.
            for row, column in np.argwhere(vertices == 0):
                coordinate = polygon_arr[row, column]
                try:
                    negative[row, column] = coordinate < 0
                except (TypeError, ValueError):
                    # An unsupported comparison must not make a convertible object
                    # fail. Preserve exact rational signs and NumPy float precision.
                    if isinstance(coordinate, numbers.Rational):
                        coordinate = int(coordinate.numerator)
                    elif isinstance(coordinate, np.floating):
                        coordinate = np.asarray(coordinate)
                    else:
                        coordinate = float(coordinate)
                    negative[row, column] = coordinate < 0
        else:
            negative = polygon_arr < 0
        # A polygon wholly left of or above the image must not move onto its border.
        if bool(negative.all(axis=0).any()):
            return mask
    # OpenCV scans from the top vertex. Bound the offscreen rows it visits
    # to one canvas height, as in the detection footprint rasterizer.
    fill = _fill_poly if vertices[:, 1].min() < -height else cv2.fillPoly
    fill(mask, [vertices], color=(1,))
    return mask


def xywh_to_xyxy(xywh: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Converts bounding box coordinates from `(x, y, width, height)` format to `(x_min,
    y_min, x_max, y_max)` format.

    Args:
        xywh: A numpy array of shape `(N, 4)` where each row
            corresponds to a bounding box in the format `(x, y, width, height)`.

    Returns:
        A numpy array of shape `(N, 4)` where each row corresponds
            to a bounding box in the format `(x_min, y_min, x_max, y_max)`.
            Integer inputs produce `int64` output, or `float64` if a corner exceeds
            the `int64` range; the latter may round integer values. Floating-point
            inputs preserve their dtype.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xywh = np.array([
        ...     [10, 20, 30, 40],
        ...     [15, 25, 35, 45]
        ... ])
        >>> sv.xywh_to_xyxy(xywh=xywh)
        array([[10, 20, 40, 60],
               [15, 25, 50, 70]])

        ```
    """
    # Import at call time: boxes imports converters through compact_mask.
    from supervision.detection.shapes.boxes import _add_integer_offset

    bottom_right = _add_integer_offset(xywh[:, :2], xywh[:, 2:])
    output_dtype = (
        xywh.dtype if np.issubdtype(xywh.dtype, np.floating) else bottom_right.dtype
    )
    xyxy = np.empty_like(xywh, dtype=output_dtype)
    xyxy[:, :2] = xywh[:, :2]
    xyxy[:, 2:] = bottom_right
    return cast(npt.NDArray[np.number], np.asarray(xyxy))


def xyxy_to_xywh(xyxy: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Converts bounding box coordinates from `(x_min, y_min, x_max, y_max)` format to
    `(x, y, width, height)` format.

    Args:
        xyxy: A numpy array of shape `(N, 4)` where each row
            corresponds to a bounding box in the format `(x_min, y_min, x_max,
            y_max)`.

    Returns:
        A numpy array of shape `(N, 4)` where each row corresponds
            to a bounding box in the format `(x, y, width, height)`.

        Integer inputs produce `int64` output, or `float64` if any output value
        exceeds the `int64` range; the latter may round integer values.
        Floating-point inputs preserve their dtype.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 20, 40, 60],
        ...     [15, 25, 50, 70]
        ... ])
        >>> sv.xyxy_to_xywh(xyxy=xyxy)
        array([[10, 20, 30, 40],
               [15, 25, 35, 45]])

        ```
    """
    # Import at call time: boxes imports converters through compact_mask.
    from supervision.detection.shapes.boxes import (
        _exact_integers_to_array,
        _widen_integer_coordinates,
    )

    integer_input = np.issubdtype(xyxy.dtype, np.integer)
    xywh: npt.NDArray[Any]
    if integer_input:
        xywh = _widen_integer_coordinates(cast(npt.NDArray[np.integer], xyxy))
    else:
        xywh = xyxy.copy()
    xywh[:, 2:] = xywh[:, 2:] - xywh[:, :2]
    if integer_input and xywh.dtype == object:
        return _exact_integers_to_array(xywh)
    return cast(npt.NDArray[np.number], np.asarray(xywh))


def xcycwh_to_xyxy(xcycwh: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Converts bounding box coordinates from `(center_x, center_y, width, height)`
    format to `(x_min, y_min, x_max, y_max)` format.

    Args:
        xcycwh: A numpy array of shape `(N, 4)` where each row
            corresponds to a bounding box in the format `(center_x, center_y, width,
            height)`.

    Returns:
        A numpy array of shape `(N, 4)` where each row corresponds
            to a bounding box in the format `(x_min, y_min, x_max, y_max)`.

    Note:
        Integer center coordinates with magnitude above `2**53` can round to
        float64 before the half-width or half-height is added or subtracted.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xcycwh = np.array([
        ...     [50.0, 50.0, 20.0, 30.0],
        ...     [30.0, 40.0, 10.0, 15.0]
        ... ])
        >>> sv.xcycwh_to_xyxy(xcycwh=xcycwh)
        array([[40. , 35. , 60. , 65. ],
               [25. , 32.5, 35. , 47.5]])

        ```
    """
    # Build the result from the half-extent arithmetic instead of writing into a
    # copy of the input. Half of an odd width or height is fractional, so an
    # integer input array would silently truncate those coordinates; letting the
    # division set the output dtype keeps them exact.
    center_x = xcycwh[:, 0]
    center_y = xcycwh[:, 1]
    half_width = xcycwh[:, 2] / 2
    half_height = xcycwh[:, 3] / 2
    xyxy = np.column_stack(
        (
            center_x - half_width,
            center_y - half_height,
            center_x + half_width,
            center_y + half_height,
        )
    )
    return cast(npt.NDArray[np.number], xyxy)


def xyxy_to_xcycarh(xyxy: npt.NDArray[np.number]) -> npt.NDArray[np.floating]:
    """Converts bounding box coordinates from `(x_min, y_min, x_max, y_max)` into
    measurement space to format `(center x, center y, aspect ratio, height)`, where the
    aspect ratio is `width / height`.

    Args:
        xyxy: Bounding box in format `(x1, y1, x2, y2)`.
            Expected shape is `(N, 4)`.
    Returns:
        Bounding box in format
            `(center x, center y, aspect ratio, height)`. Shape `(N, 4)`.
            Integer coordinates are calculated without integer overflow and the
            result is float64. Very large values may be rounded to float64.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 20, 40, 60],
        ...     [15, 25, 50, 70]
        ... ])
        >>> sv.xyxy_to_xcycarh(xyxy=xyxy)  # doctest: +ELLIPSIS
        array([[25.        , 40.        ,  0.75      , 40.        ],
               [32.5       , 47.5       ,  0.77..., 45.        ]])

        ```
    """
    if xyxy.size == 0:
        return np.empty((0, 4), dtype=float)

    x1, y1, x2, y2 = xyxy.T
    if np.issubdtype(xyxy.dtype, np.integer):
        # Compute integer differences before float conversion to retain small
        # extents at origins beyond float64's exact integer range.
        from supervision.detection.shapes.boxes import _box_midpoint

        extents = xyxy_to_xywh(xyxy)
        width, height = extents[:, 2], extents[:, 3]
        center_x = _box_midpoint(x1, x2)
        center_y = _box_midpoint(y1, y2)
    else:
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width / 2
        center_y = y1 + height / 2

    aspect_ratio = np.divide(
        width,
        height,
        out=np.zeros_like(width, dtype=float),
        where=height != 0,
    )
    result = np.column_stack((center_x, center_y, aspect_ratio, height))
    return result.astype(float)


def mask_to_xyxy(
    masks: npt.NDArray[np.bool_],
    coordinate_convention: CoordinateConvention = "inclusive",
) -> npt.NDArray[np.int_]:
    """Converts a 3D `np.array` of 2D bool masks into a 2D `np.array` of bounding boxes.

    Args:
        masks: A 3D `np.array` of shape `(N, H, W)` containing 2D bool masks.
        coordinate_convention: How to interpret the returned max corner.
            Use `"inclusive"` to preserve the legacy Supervision behavior,
            where `x_max` and `y_max` are the last covered pixel. Use
            `"exclusive"` for half-open boxes that match area and IoU arithmetic.

    Returns:
        A 2D `np.array` of shape `(N, 4)` containing the bounding boxes
            `(x_min, y_min, x_max, y_max)` for each mask.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> masks = np.array([
        ...     [[False, False, False],
        ...      [False,  True,  True],
        ...      [False,  True,  True]],
        ... ])
        >>> sv.mask_to_xyxy(masks)
        array([[1, 1, 2, 2]])

        ```
    """
    n, height, width = masks.shape
    if masks.size == 0:
        return np.zeros((n, 4), dtype=int)

    # Reduce the mask stack to per-row / per-column occupancy, then read the
    # tight bounds straight off those 1D profiles instead of scanning every
    # pixel of every mask with `np.where`.
    rows_any = cast(npt.NDArray[np.bool_], masks.any(axis=2))  # (N, H)
    cols_any = cast(npt.NDArray[np.bool_], masks.any(axis=1))  # (N, W)

    x_min = cols_any.argmax(axis=1)
    y_min = rows_any.argmax(axis=1)

    if coordinate_convention == "inclusive":
        x_max = width - 1 - cols_any[:, ::-1].argmax(axis=1)
        y_max = height - 1 - rows_any[:, ::-1].argmax(axis=1)
    elif coordinate_convention == "exclusive":
        x_max = width - cols_any[:, ::-1].argmax(axis=1)
        y_max = height - rows_any[:, ::-1].argmax(axis=1)
    else:
        raise ValueError(
            "coordinate_convention must be 'inclusive' or 'exclusive', "
            f"got {coordinate_convention!r}."
        )

    xyxy = np.stack((x_min, y_min, x_max, y_max), axis=1).astype(int)
    # Empty masks have no bounds; keep the original all-zeros box for them.
    xyxy[~rows_any.any(axis=1)] = 0
    return xyxy


def xyxy_to_mask(
    boxes: npt.NDArray[np.number],
    resolution_wh: tuple[int, int],
    coordinate_convention: CoordinateConvention = "inclusive",
) -> npt.NDArray[np.bool_]:
    """Converts a 2D `np.ndarray` of bounding boxes into a 3D `np.ndarray` of bool
    masks.

    Args:
        boxes: A 2D `np.ndarray` of shape `(N, 4)` containing bounding boxes
            `(x_min, y_min, x_max, y_max)`.
        resolution_wh: A tuple `(width, height)` specifying the resolution of
            the output masks.
        coordinate_convention: How to interpret `x_max` and `y_max`.
            Use `"inclusive"` for closed boxes with the legacy Supervision
            convention. Use `"exclusive"` for half-open boxes that align with
            box area and IoU calculations.

    Returns:
        A 3D `np.ndarray` of shape `(N, height, width)` containing 2D bool masks
            for each bounding box. Inclusive boxes ending left of or above the image
            produce empty masks, even with fractional coordinates.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> boxes = np.array([[0, 0, 2, 2]])
        >>> sv.xyxy_to_mask(boxes, (5, 5))
        array([[[ True,  True,  True, False, False],
                [ True,  True,  True, False, False],
                [ True,  True,  True, False, False],
                [False, False, False, False, False],
                [False, False, False, False, False]]])
        >>> boxes = np.array([[0, 0, 1, 1], [3, 3, 4, 4]])
        >>> sv.xyxy_to_mask(boxes, (5, 5))
        array([[[ True,  True, False, False, False],
                [ True,  True, False, False, False],
                [False, False, False, False, False],
                [False, False, False, False, False],
                [False, False, False, False, False]],
        <BLANKLINE>
               [[False, False, False, False, False],
                [False, False, False, False, False],
                [False, False, False, False, False],
                [False, False, False,  True,  True],
                [False, False, False,  True,  True]]])

        ```
    """
    width, height = resolution_wh
    n = boxes.shape[0]
    masks = np.zeros((n, height, width), dtype=bool)

    for i, (x_min, y_min, x_max, y_max) in enumerate(boxes):
        x_min = max(0, int(x_min))
        y_min = max(0, int(y_min))
        if coordinate_convention == "inclusive":
            # Check before int() truncates negative fractions toward zero.
            if x_max < 0 or y_max < 0:
                continue
            x_max = min(width - 1, int(x_max))
            y_max = min(height - 1, int(y_max))
            if x_max >= x_min and y_max >= y_min:
                masks[i, y_min : y_max + 1, x_min : x_max + 1] = True
        elif coordinate_convention == "exclusive":
            x_max = min(width, int(x_max))
            y_max = min(height, int(y_max))
            if x_max > x_min and y_max > y_min:
                masks[i, y_min:y_max, x_min:x_max] = True
        else:
            raise ValueError(
                "coordinate_convention must be 'inclusive' or 'exclusive', "
                f"got {coordinate_convention!r}."
            )

    return masks


def mask_to_polygons(mask: npt.NDArray[np.bool_]) -> list[npt.NDArray[np.int32]]:
    """Converts a binary mask to a list of polygons.

    Args:
        mask: A binary mask represented as a 2D NumPy array of shape `(H, W)`,
            where H and W are the height and width of the mask, respectively.

    Returns:
        A list of polygons, where each polygon is represented by a NumPy array
            of shape `(N, 2)`, containing the `x`, `y` coordinates of the
            points. Polygons with fewer points than `MIN_POLYGON_POINT_COUNT = 3`
            are excluded from the output. Polygons follow OpenCV's `RETR_TREE`
            order with and without OpenCV installed: each outline is followed by
            its holes, and sibling outlines come last-found first.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.zeros((10, 10), dtype=bool)
        >>> mask[2:6, 2:6] = True
        >>> sv.mask_to_polygons(mask)
        [array([[2, 2],
               [2, 5],
               [5, 5],
               [5, 2]], dtype=int32)]

        ```
    """

    region, offset = mask, None
    # Only plain 2-D arrays are cropped: subclasses such as masked arrays and
    # other shapes keep the whole-frame search and its existing behavior.
    if type(mask) is np.ndarray and mask.ndim == 2:
        box = _contour_search_box(mask)
        if box is None:
            return []
        x0, y0, x1, y1 = box
        region = mask[y0:y1, x0:x1]
        if x0 or y0:
            offset = np.array([x0, y0], dtype=np.int32)
    contours = cv2.find_contours(region.astype(np.uint8))
    polygons = [
        np.squeeze(contour, axis=1)
        for contour in contours
        if contour.shape[0] >= MIN_POLYGON_POINT_COUNT
    ]
    if offset is not None:
        polygons = [polygon + offset for polygon in polygons]
    return polygons


def _contour_search_box(
    mask: npt.NDArray[Any],
) -> tuple[int, int, int, int] | None:
    """Return the contour search box, or `None` for a large mask without foreground.

    The tight box around the set pixels, grown by a 1 px empty border, has the same
    contours as the whole frame; a box at a frame edge keeps that edge. The whole
    frame is returned for masks under `_CONTOUR_CROP_MIN_PIXELS`, when set pixels touch
    all four edges, or when the box covers more than `_CONTOUR_CROP_MAX_FRACTION` of
    the frame, since the crop would not repay finding it.

    Args:
        mask: A 2-D array; non-zero pixels are foreground.

    Returns:
        The `(x0, y0, x1, y1)` box with exclusive right and bottom edges. Masks
        smaller than `_CONTOUR_CROP_MIN_PIXELS` pixels always get the whole frame.
        At or above that size, return `None` when no pixel is set.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _contour_search_box
        >>> mask = np.zeros((300, 400), dtype=bool)
        >>> mask[80:120, 200:250] = True
        >>> _contour_search_box(mask)
        (199, 79, 251, 121)
        >>> mask[0:250, 0:300] = True
        >>> _contour_search_box(mask)
        (0, 0, 400, 300)
        >>> _contour_search_box(np.zeros((300, 400), dtype=bool)) is None
        True

        ```
    """
    height, width = mask.shape
    if mask.size < _CONTOUR_CROP_MIN_PIXELS:
        return 0, 0, width, height
    # Set pixels on all four edges make the box the whole frame; checking the
    # edges is far cheaper than the full bounds scan.
    if (
        # Non-empty in both dimensions, so the edge slices below exist.
        height
        and width
        # Set pixels touch the top and bottom rows.
        and mask[0].any()
        and mask[-1].any()
        # Set pixels touch the left and right columns.
        and mask[:, 0].any()
        and mask[:, -1].any()
    ):
        return 0, 0, width, height
    bounds = _true_bounds(mask)
    if bounds is None:
        return None
    x0, y0 = max(0, bounds[0] - 1), max(0, bounds[1] - 1)
    x1, y1 = min(width, bounds[2] + 1), min(height, bounds[3] + 1)
    if (x1 - x0) * (y1 - y0) > _CONTOUR_CROP_MAX_FRACTION * mask.size:
        return 0, 0, width, height
    return x0, y0, x1, y1


def _base48_decode(s: str) -> list[int]:
    """Decode a COCO base-48 string to raw (delta-encoded) integers.

    Implements the variable-length base-48 codec from the COCO API
    (pycocotools). Each integer is encoded across one or more 6-bit
    characters: bits 0-4 carry data; bit 5 signals continuation; bit 4
    of the final character signals a negative value.

    This is the pure codec layer — call
    :func:`~supervision.detection.shapes.converters._delta_decode` on the result
    to obtain absolute run-length counts.

    Args:
        s: COCO compressed RLE string.

    Returns:
        Raw delta-encoded integers, one per run.

    Raises:
        ValueError: If the string is truncated mid-integer.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import _base48_decode
        >>> _base48_decode("52203")
        [5, 2, 2, 0, 3]

        ```
    """
    values: list[int] = []
    i = 0
    while i < len(s):
        x = 0
        k = 0
        more = True
        while more:
            if i >= len(s):
                raise ValueError(
                    f"Malformed compressed RLE string: unexpected end at position {i}"
                )
            c = ord(s[i]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            i += 1
            k += 1
            if not more and (c & 0x10):
                x |= ~0 << (5 * k)
        values.append(x)
    return values


def _base48_decode_array(s: str) -> npt.NDArray[np.int64]:
    """Decode a COCO base-48 string to an int64 array of raw integers.

    Returns the values of
    :func:`~supervision.detection.shapes.converters._base48_decode`, decoding all
    characters at once. Short texts, and texts with a value longer than
    :data:`~supervision.detection.shapes.converters._BASE48_ARRAY_MAX_VALUE_CHARS`
    characters, go through that scalar decoder.

    Args:
        s: COCO compressed RLE string.

    Returns:
        Raw delta-encoded integers, one per run.

    Raises:
        ValueError: If the string is truncated mid-integer.
        OverflowError: If a value does not fit int64.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import _base48_decode_array
        >>> _base48_decode_array("52203").tolist()
        [5, 2, 2, 0, 3]

        ```
    """
    if len(s) < _BASE48_ARRAY_MIN_CHARS:
        return np.asarray(_base48_decode(s), dtype=np.int64)

    # UTF-32 gives one code point per character, whatever the text holds.
    codes = np.frombuffer(s.encode("utf-32-le", "surrogatepass"), dtype="<u4")
    chars = codes.astype(np.int64) - 48
    # A character without the continuation bit ends its value.
    stops = np.flatnonzero((chars & 0x20) == 0) + 1
    if len(stops) == 0 or stops[-1] != len(chars):
        raise ValueError(
            f"Malformed compressed RLE string: unexpected end at position {len(s)}"
        )
    starts = np.empty_like(stops)
    starts[0] = 0
    starts[1:] = stops[:-1]
    lengths = stops - starts
    if int(lengths.max()) > _BASE48_ARRAY_MAX_VALUE_CHARS:
        return np.asarray(_base48_decode(s), dtype=np.int64)

    # Each character holds five bits, placed by its position inside its value.
    position = np.arange(len(chars)) - np.repeat(starts, lengths)
    values: npt.NDArray[np.int64] = np.add.reduceat(
        (chars & 0x1F) << (5 * position), starts
    )
    # Bit 4 of the last character marks a negative value: fill the bits above it.
    negative = (chars[stops - 1] & 0x10) != 0
    values[negative] |= -1 << (5 * lengths[negative])
    return values


def _base48_encode(values: list[int]) -> str:
    """Encode raw (delta-encoded) integers to a COCO base-48 string.

    The inverse of
    :func:`~supervision.detection.shapes.converters._base48_decode`. Applies the
    same variable-length base-48 codec used by pycocotools.

    Apply :func:`~supervision.detection.shapes.converters._delta_encode` to
    absolute run-length counts before calling this function to produce a valid
    COCO compressed RLE string.

    Args:
        values: Raw (delta-encoded) integers to encode.

    Returns:
        COCO base-48 encoded string.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import _base48_encode
        >>> _base48_encode([5, 2, 2, 0, 3])
        '52203'

        ```
    """
    chars: list[str] = []
    for x in values:
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            chars.append(chr(c + 48))
    return "".join(chars)


def _base48_encode_array(values: npt.NDArray[np.int64]) -> str:
    """Encode an int64 array of raw integers to a COCO base-48 string.

    Returns the text of
    :func:`~supervision.detection.shapes.converters._base48_encode`, writing all
    characters at once.

    Args:
        values: Raw (delta-encoded) integers to encode, at least one.

    Returns:
        COCO base-48 encoded string.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _base48_encode_array
        >>> _base48_encode_array(np.array([5, 2, 2, 0, 3], dtype=np.int64))
        '52203'

        ```
    """
    # A value takes as many five-bit characters as its bits and its sign need. Folding
    # negative values onto non-negative ones leaves one limit to compare with: a
    # character more from 16 on, then from 16 * 32 on, and so forth.
    folded = values ^ (values >> 63)
    largest = int(folded.max())
    lengths = np.ones(len(values), dtype=np.int64)
    limit = 16
    while largest >= limit:
        lengths += folded >= limit
        limit <<= 5

    ends = np.cumsum(lengths)
    position = np.arange(int(ends[-1])) - np.repeat(ends - lengths, lengths)
    chars = (np.repeat(values, lengths) >> (5 * position)) & 0x1F
    # Every character but the last of a value carries the continuation bit.
    chars |= 0x20
    chars[ends - 1] &= 0x1F
    return (chars + 48).astype(np.uint8).tobytes().decode("ascii")


def _delta_decode(values: list[int]) -> list[int]:
    """Undo COCO delta encoding: ``counts[i] += counts[i - 2]`` for ``i > 2``.

    The COCO compressed RLE format stores run lengths as deltas relative to
    the count two positions earlier (starting at index 3). This function
    converts those relative values back to absolute run lengths.

    Args:
        values: Raw delta-encoded integers from
            :func:`~supervision.detection.shapes.converters._base48_decode`.

    Returns:
        Absolute run-length counts (alternating background / foreground).

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import _delta_decode
        >>> _delta_decode([5, 2, 2, 0, 3])
        [5, 2, 2, 2, 5]

        ```
    """
    # ``tolist`` returns native Python ints.
    counts = _delta_decode_array(np.asarray(values, dtype=np.int64))
    return cast("list[int]", counts.tolist())


def _delta_decode_array(values: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Undo COCO delta encoding on an int64 array, in place.

    Args:
        values: Raw delta-encoded integers; overwritten with the result.

    Returns:
        ``values``, now holding absolute run-length counts.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _delta_decode_array
        >>> _delta_decode_array(np.array([5, 2, 2, 0, 3], dtype=np.int64)).tolist()
        [5, 2, 2, 2, 5]

        ```
    """
    # The recurrence ``counts[i] += counts[i - 2]`` for ``i >= 3`` decomposes
    # into two independent stride-2 chains: the odd indices (1, 3, 5, ...) and
    # the even indices from 2 onward (2, 4, 6, ...). A cumulative sum over each
    # chain recovers the absolute counts. Index 0 is absolute and untouched.
    # int64 accumulation avoids overflow.
    values[1::2] = np.cumsum(values[1::2])
    values[2::2] = np.cumsum(values[2::2])
    return values


def _compressed_rle_to_counts(rle: str) -> npt.NDArray[np.int32]:
    """Decode a COCO compressed RLE string to absolute int32 run lengths.

    Args:
        rle: COCO compressed RLE string.

    Returns:
        int32 run lengths, alternating background and foreground.

    Raises:
        ValueError: If the string is truncated mid-integer.
        OverflowError: If a run length does not fit int32.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import (
        ...     _compressed_rle_to_counts,
        ... )
        >>> _compressed_rle_to_counts("52203").tolist()
        [5, 2, 2, 2, 5]

        ```
    """
    counts = _delta_decode_array(_base48_decode_array(rle))
    int32_info = np.iinfo(np.int32)
    # An empty array skips the check (`.max()` needs an element).
    if counts.size and (
        # Either bound breaks the `astype(np.int32)` below, which would wrap.
        counts.max() > int32_info.max or counts.min() < int32_info.min
    ):
        raise OverflowError("COCO RLE counts exceed int32 range.")
    return counts.astype(np.int32)


def _delta_encode(counts: list[int]) -> list[int]:
    """Apply COCO delta encoding: ``d[i] = counts[i] - counts[i - 2]`` for ``i > 2``.

    The inverse of
    :func:`~supervision.detection.shapes.converters._delta_decode`. Converts
    absolute run lengths to the relative representation required by the COCO
    compressed RLE format.

    Args:
        counts: Absolute run-length counts (alternating background / foreground).

    Returns:
        Delta-encoded integers ready for
        :func:`~supervision.detection.shapes.converters._base48_encode`.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import _delta_encode
        >>> _delta_encode([5, 2, 2, 2, 5])
        [5, 2, 2, 0, 3]

        ```
    """
    deltas = list(counts)
    for i in range(3, len(deltas)):
        deltas[i] = counts[i] - counts[i - 2]
    return deltas


def _counts_to_compressed_rle(counts: npt.NDArray[np.integer[Any]]) -> str:
    """Encode absolute run lengths as a COCO compressed RLE string.

    Args:
        counts: Run lengths, alternating background and foreground.

    Returns:
        COCO compressed RLE string.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import (
        ...     _counts_to_compressed_rle,
        ... )
        >>> _counts_to_compressed_rle(np.array([5, 2, 2, 2, 5]))
        '52203'

        ```
    """
    if len(counts) < _BASE48_ARRAY_MIN_VALUES:
        return _base48_encode(_delta_encode(counts.tolist()))

    # From index 3 on, a run length is stored relative to the one two places before.
    absolute = counts.astype(np.int64)
    deltas = absolute.copy()
    deltas[3:] -= absolute[1:-2]
    return _base48_encode_array(deltas)


def is_compressed_rle(rle: object) -> bool:
    """Return ``True`` if ``rle`` is a COCO compressed RLE (``str`` or ``bytes``).

    Use this to tell compressed counts from an uncompressed integer list or array.
    :func:`~supervision.detection.shapes.converters.rle_to_mask` accepts both
    forms, and decodes ``bytes`` to text before reading compressed counts, so pass
    either form to it directly.

    Args:
        rle: Candidate RLE value to inspect.

    Returns:
        ``True`` for ``str`` or ``bytes`` inputs; ``False`` otherwise.

    Examples:
        ```pycon
        >>> from supervision.detection.shapes.converters import is_compressed_rle
        >>> is_compressed_rle("52203")
        True
        >>> is_compressed_rle([5, 2, 2, 2, 5])
        False

        ```
    """
    return isinstance(rle, (str, bytes))


def _require_whole_rle_counts(counts: Any) -> None:
    """Reject non-finite or fractional run lengths before integer conversion.

    Check float arrays as a whole and mixed sequences in their original precision.

    Args:
        counts: Uncompressed COCO RLE counts, as a sequence or array of run lengths.

    Raises:
        ValueError: If a count is non-finite or fractional.

    Examples:
        ```pycon
        >>> _require_whole_rle_counts([5, 2.0, np.float32(2)])
        >>> _require_whole_rle_counts(np.array([0.5, 4], dtype=object))
        Traceback (most recent call last):
        ...
        ValueError: COCO RLE counts must be finite whole numbers.

        ```
    """
    uncast_counts = np.asarray(counts)
    error = "COCO RLE counts must be finite whole numbers."
    if uncast_counts.dtype.kind == "f":
        if not np.all(
            np.isfinite(uncast_counts) & (uncast_counts == np.trunc(uncast_counts))
        ):
            raise ValueError(error)
    elif uncast_counts.dtype.kind == "c":
        raise ValueError(error)
    elif uncast_counts.dtype.kind in "OSU":
        # A float conversion can round a Decimal or Fraction to a whole number.
        for count in np.asarray(counts, dtype=object).flat:
            if isinstance(count, (str, bytes)):
                # The integer decoder already rejects fractional text.
                continue
            if isinstance(count, (complex, np.complexfloating)):
                raise ValueError(error)
            try:
                whole = int(count)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(error) from exc
            if count != whole:
                raise ValueError(error)


def _rle_counts_int32(counts: npt.NDArray[np.int64]) -> npt.NDArray[np.int32]:
    """Split oversized runs with zero opposite runs to preserve int32 RLE storage.

    A single foreground or background run can span more than 2**31 - 1 pixels.
    Zero-length runs keep the foreground/background parity across each split. Only
    the (typically zero or one) oversized runs are visited in Python; the runs
    between them are copied in bulk through NumPy slicing.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _rle_counts_int32
        >>> limit = np.iinfo(np.int32).max
        >>> _rle_counts_int32(np.array([1, limit + 5], dtype=np.int64)).tolist()
        [1, 2147483647, 0, 5]

        ```
    """
    limit = _INT32_LIMITS.max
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


def _mask_to_rle_counts(mask_2d: npt.NDArray[Any]) -> npt.NDArray[np.int32]:
    """Encode a 2D boolean mask as COCO F-order run lengths (int32 array).

    Pixels are scanned column-by-column (Fortran order), matching the COCO /
    pycocotools RLE convention. Counts alternate between background and
    foreground, starting with zero if the first pixel is foreground. Runs
    longer than the int32 maximum are split into shorter runs separated by
    a zero-length run of the opposite value.

    This is the shared low-level encoder used by both
    :func:`~supervision.detection.shapes.converters.mask_to_rle` and
    :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Args:
        mask_2d: 2D boolean array of shape ``(H, W)``.

    Returns:
        int32 array of run lengths starting with a background run.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _mask_to_rle_counts
        >>> mask = np.array([[False, True], [True, False]])
        >>> _mask_to_rle_counts(mask).tolist()
        [1, 2, 1]

        ```
    """
    flat = np.asarray(mask_2d, dtype=np.bool_).ravel(order="F")
    if len(flat) == 0:
        return np.array([0], dtype=np.int32)

    # Different nonzero bytes in a bool view still form one foreground run.
    boundaries = np.flatnonzero(np.diff(flat)) + 1
    positions = np.concatenate(([0], boundaries, [len(flat)]))
    lengths = np.diff(positions)
    # Only large masks can produce a run that wraps when narrowed to int32.
    if flat.size > _INT32_LIMITS.max:
        run_lengths = _rle_counts_int32(lengths.astype(np.int64, copy=False))
    else:
        run_lengths = lengths.astype(np.int32)

    if flat[0]:
        run_lengths = np.concatenate(([np.int32(0)], run_lengths))

    return run_lengths


def _image_mask_to_rle_counts(mask: npt.NDArray[Any]) -> npt.NDArray[np.int64]:
    """Encode a full-image mask as COCO F-order run lengths.

    Returns the counts of
    :func:`~supervision.detection.shapes.converters._mask_to_rle_counts`, scanning
    only the columns from the first to the last one with foreground. The columns
    outside are background, which only lengthens the first and the last run.

    Args:
        mask: Non-empty 2D array; non-zero values are foreground.

    Returns:
        int64 array of run lengths starting with the background count.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import (
        ...     _image_mask_to_rle_counts,
        ... )
        >>> mask = np.zeros((2, 4), dtype=bool)
        >>> mask[1, 1:3] = True
        >>> _image_mask_to_rle_counts(mask).tolist()
        [3, 1, 1, 1, 2]

        ```
    """
    # A masked array's reductions skip the pixels it hides; read its data instead.
    mask = np.asarray(mask)
    height, width = mask.shape
    bounds = _true_bounds(mask)
    if bounds is None:
        return np.array([height * width], dtype=np.int64)
    x_min, _, x_max, _ = bounds
    counts = _mask_to_rle_counts(mask[:, x_min:x_max]).astype(np.int64)
    counts[0] += x_min * height
    trailing = (width - x_max) * height
    if len(counts) % 2 == 1:
        # The scanned columns end in background, which continues to the right.
        counts[-1] += trailing
    elif trailing:
        counts = np.append(counts, trailing)
    return counts


def _rle_counts_to_mask(
    rle: npt.NDArray[np.integer[Any]], height: int, width: int
) -> npt.NDArray[np.bool_]:
    """Decode COCO F-order run lengths back to a 2D boolean mask.

    This is the shared low-level decoder used by both
    :func:`~supervision.detection.shapes.converters.rle_to_mask` and
    :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Args:
        rle: Integer array of run lengths as produced by
            :func:`~supervision.detection.shapes.converters._mask_to_rle_counts`.
        height: Height of the output mask.
        width: Width of the output mask.

    Returns:
        2D boolean array of shape ``(height, width)``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _rle_counts_to_mask
        >>> rle = np.array([0, 1, 2, 1], dtype=np.int32)
        >>> _rle_counts_to_mask(rle, 2, 2)
        array([[ True, False],
               [False,  True]])

        ```
    """
    is_true = np.arange(len(rle)) % 2 == 1
    flat: npt.NDArray[np.bool_] = np.repeat(is_true, rle)
    num_pixels = height * width
    if len(flat) < num_pixels:
        flat = np.pad(flat, (0, num_pixels - len(flat)))
    return cast(
        npt.NDArray[np.bool_], flat[:num_pixels].reshape(height, width, order="F")
    )


def _copy_column_ordered(
    target: npt.NDArray[np.bool_], source: npt.NDArray[np.bool_]
) -> None:
    """Copy column-ordered pixels into a row-ordered array of the same shape.

    Copies
    :data:`~supervision.detection.shapes.converters._COLUMN_ORDER_COPY_COLUMNS`
    columns at a time instead of whole rows, which would read every column of
    ``source`` for each row written.

    Args:
        target: Row-ordered array, or a view of one, written in place.
        source: Array of the same shape whose memory is laid out by columns.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import _copy_column_ordered
        >>> source = np.asfortranarray([[True, False], [False, True]])
        >>> target = np.zeros((2, 2), dtype=bool)
        >>> _copy_column_ordered(target, source)
        >>> target
        array([[ True, False],
               [False,  True]])

        ```
    """
    for start in range(0, source.shape[1], _COLUMN_ORDER_COPY_COLUMNS):
        stop = start + _COLUMN_ORDER_COPY_COLUMNS
        target[:, start:stop] = source[:, start:stop]


def _rle_counts_to_image_mask(
    counts: npt.NDArray[np.int32], height: int, width: int
) -> npt.NDArray[np.bool_]:
    """Decode full-image COCO F-order run lengths to a row-ordered boolean mask.

    Fill whole columns between run endpoints together and expand only the
    columns containing the endpoints. Small images and fragmented masks, as bounded by
    :data:`~supervision.detection.shapes.converters._RLE_BOX_DECODE_MIN_PIXELS` and
    :data:`~supervision.detection.shapes.converters._RLE_BOX_DECODE_PIXELS_PER_RUN`,
    are expanded run by run instead.

    Args:
        counts: Non-negative int32 run lengths that sum to ``height * width``.
        height: Height of the image.
        width: Width of the image.

    Returns:
        C-contiguous boolean array of shape ``(height, width)``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.converters import (
        ...     _rle_counts_to_image_mask,
        ... )
        >>> counts = np.array([5, 2, 2, 2, 5], dtype=np.int32)
        >>> _rle_counts_to_image_mask(counts, 4, 4)
        array([[False, False, False, False],
               [False,  True,  True, False],
               [False,  True,  True, False],
               [False, False, False, False]])

        ```
    """
    from supervision.detection.shapes.compact_mask import _foreground_column_spans

    mask = np.zeros((height, width), dtype=np.bool_)
    runs_cost = _RLE_BOX_DECODE_PIXELS_PER_RUN * len(counts)
    if height * width <= _RLE_BOX_DECODE_MIN_PIXELS + runs_cost:
        _copy_column_ordered(mask, _rle_counts_to_mask(counts, height, width))
        return mask

    starts, stops, columns, spans = _foreground_column_spans(counts, height)
    if len(starts) == 0:
        return mask

    # Each run covers every row strictly between its first and last columns.
    wide = spans > 2
    if wide.any():
        left = columns[wide] + 1
        right = columns[wide] + spans[wide] - 1
        if len(left) <= _RLE_MAX_SLICE_FILLS:
            # Skip the gaps between distant strips on every row.
            for start, stop in zip(left, right, strict=True):
                mask[:, start:stop] = True
        else:
            # Mark disjoint ranges in the first row and copy them down together.
            row = mask[0].view(np.uint8)
            row[left] = 1
            row[right] = 1
            middle = slice(left[0], right[-1] + 1)
            np.bitwise_xor.accumulate(row[middle], out=row[middle])
            np.copyto(mask[1:, middle], True, where=mask[0, middle])

    # Only the two edge columns can be partial. Keep a single interval for
    # runs wholly inside one column, preserving the original column order.
    crosses = spans > 1
    if crosses.any():
        repeats = 1 + crosses
        starts = np.repeat(starts, repeats)
        stops = np.repeat(stops, repeats)
        columns = np.repeat(columns, repeats)
        last = np.cumsum(repeats)[crosses] - 1
        columns[last] = (stops[last] - 1) // height
    origins = columns * height
    row_starts = np.maximum(starts - origins, 0)
    row_stops = np.minimum(stops - origins, height)
    y_min, y_max = int(row_starts.min()), int(row_stops.max())
    box_h = y_max - y_min

    # Number the occupied columns consecutively, so empty columns between two
    # parts of the foreground are not expanded.
    opens_column = np.ones(len(columns), dtype=np.bool_)
    opens_column[1:] = columns[1:] != columns[:-1]
    occupied = columns[opens_column]
    box_columns = np.cumsum(opens_column) - 1
    x_min, x_max = int(occupied[0]), int(occupied[-1]) + 1
    contiguous = x_max - x_min == len(occupied)

    # Foreground that fills every occupied column between the two rows, such as a
    # rectangle or a whole image, needs no expansion.
    if int((row_stops - row_starts).sum()) == box_h * len(occupied):
        mask[y_min:y_max, slice(x_min, x_max) if contiguous else occupied] = True
        return mask

    # Rewrite the intervals as F-order runs of the occupied columns. Two intervals
    # that abut leave an empty background run between them, which expands to nothing.
    starts = box_columns * box_h + (row_starts - y_min)
    stops = starts + (row_stops - row_starts)
    box_counts = np.empty(2 * len(starts) + 1, dtype=np.int64)
    box_counts[0] = starts[0]
    box_counts[2:-1:2] = starts[1:] - stops[:-1]
    box_counts[1::2] = stops - starts
    box_counts[-1] = box_h * len(occupied) - stops[-1]
    box = _rle_counts_to_mask(box_counts, box_h, len(occupied))

    if contiguous:
        _copy_column_ordered(mask[y_min:y_max, x_min:x_max], box)
    else:
        mask[y_min:y_max, occupied] = box
    return mask


def rle_to_mask(
    rle: npt.NDArray[np.integer[Any]] | list[int] | str | bytes,
    resolution_wh: tuple[int, int],
) -> npt.NDArray[np.bool_]:
    """Converts a COCO run-length encoding (RLE) to a binary mask.

    Implements the COCO RLE format used by ``pycocotools``: pixels are counted
    in **column-major (Fortran) order** — top-to-bottom within each column,
    left-to-right across columns. This is the opposite of the row-major order
    used by NumPy's default ``'C'`` layout. Passing RLE data produced by a
    different row-major convention will yield an incorrect mask.

    Args:
        rle: The COCO RLE data in one of the following formats:

            - A 1D array or list of integers (uncompressed COCO RLE, where
              values at even indices are background run-lengths and values at
              odd indices are foreground run-lengths, both counted column-major).
            - A compressed COCO RLE string or bytes, as produced by
              ``pycocotools.mask.encode``.
        resolution_wh: The width (w) and height (h)
            of the desired binary mask.

    Returns:
        The generated 2D Boolean mask of shape `(h, w)`, where the foreground object is
            marked with `True`'s and the rest is filled with `False`'s.

    Raises:
        ValueError: If uncompressed counts are not a one-dimensional sequence of
            finite whole numbers in the int32 range, a count is negative, or the
            total pixel count differs from the expected mask size.
        OverflowError: If a count in a compressed string is outside the int32 range.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = sv.rle_to_mask([5, 2, 2, 2, 5], (4, 4))
        >>> mask  # doctest: +NORMALIZE_WHITESPACE
        array([[False, False, False, False],
               [False,  True,  True, False],
               [False,  True,  True, False],
               [False, False, False, False]])

        >>> mask = sv.rle_to_mask("52203", (4, 4))
        >>> mask  # doctest: +NORMALIZE_WHITESPACE
        array([[False, False, False, False],
               [False,  True,  True, False],
               [False,  True,  True, False],
               [False, False, False, False]])

        ```
    """
    if isinstance(rle, bytes):
        rle = rle.decode("utf-8")
    if isinstance(rle, str):
        values = _compressed_rle_to_counts(rle)
    else:
        values = np.asarray(rle)
        if values.ndim != 1:
            raise ValueError("COCO RLE counts must be one-dimensional.")
        _require_whole_rle_counts(values)
        # Object and text arrays need numeric comparisons. Keep native integer
        # arrays in their original dtype so even unsigned counts cannot wrap.
        if values.dtype.kind in "OSU":
            try:
                values = values.astype(np.int64)
            except OverflowError as exc:
                raise ValueError("COCO RLE counts exceed int32 range.") from exc

    width, height = resolution_wh

    if values.size and values.min() < 0:
        raise ValueError("COCO RLE counts must be non-negative.")
    if values.size and int(values.max()) > _INT32_LIMITS.max:
        raise ValueError("COCO RLE counts exceed int32 range.")
    counts = values.astype(np.int32, copy=False)
    if int(width) * int(height) != np.sum(counts, dtype=np.int64):
        raise ValueError(
            "the sum of the number of pixels in the RLE must be the same "
            "as the number of pixels in the expected mask"
        )
    return _rle_counts_to_image_mask(counts, height, width)


def mask_to_rle(
    mask: npt.NDArray[np.bool_], compressed: bool = False
) -> list[int] | str:
    """Converts a binary mask into a COCO run-length encoding (RLE).

    Produces RLE in the COCO format used by ``pycocotools``: pixels are counted
    in **column-major (Fortran) order** — top-to-bottom within each column,
    left-to-right across columns. The output is the ``counts`` value of a COCO
    RLE, not a complete RLE object. To decode it with ``pycocotools``, wrap it as
    ``{"size": [height, width], "counts": counts}``. Pass that dictionary to
    ``pycocotools.mask.decode`` when ``compressed=True``; convert uncompressed
    counts first with ``pycocotools.mask.frPyObjects(rle, height, width)``.

    Args:
        mask: 2D binary mask where `True` indicates foreground
            object and `False` indicates background.
        compressed: If ``True``, return a compressed COCO RLE string
            compatible with ``pycocotools``. If ``False`` (default),
            return a list of integers.

    Returns:
        The COCO run-length encoded mask. When ``compressed`` is ``False``,
            values of a list with even indices represent the number of pixels
            assigned as background (`False`), values of a list with odd indices
            represent the number of pixels assigned as foreground object (`True`),
            both counted in column-major order.
            When ``compressed`` is ``True``, a COCO compressed RLE string.

    Raises:
        ValueError: If input mask is not 2D.
        ValueError: If input mask is empty.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([
        ...     [True, True, True, True],
        ...     [True, True, True, True],
        ...     [True, True, True, True],
        ...     [True, True, True, True],
        ... ])
        >>> rle = sv.mask_to_rle(mask)
        >>> [int(x) for x in rle]
        [0, 16]

        ```

        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> mask = np.array([
        ...     [False, False, False, False],
        ...     [False, True,  True,  False],
        ...     [False, True,  True,  False],
        ...     [False, False, False, False],
        ... ])
        >>> rle = sv.mask_to_rle(mask)
        >>> [int(x) for x in rle]
        [5, 2, 2, 2, 5]

        >>> sv.mask_to_rle(mask, compressed=True)
        '52203'

        ```

    ![mask_to_rle](https://media.roboflow.com/supervision-docs/
    mask-to-rle.png){ align=center width="800" }
    """
    if mask.ndim != 2:
        raise ValueError("Input mask must be 2D")
    if mask.size == 0:
        raise ValueError("Input mask cannot be empty")

    counts = _image_mask_to_rle_counts(mask)
    # Padding the cropped columns can extend a background run beyond int32.
    output_counts: npt.NDArray[np.integer[Any]] = counts
    if mask.size > _INT32_LIMITS.max and counts.max() > _INT32_LIMITS.max:
        output_counts = _rle_counts_int32(counts)
    if compressed:
        return _counts_to_compressed_rle(output_counts)
    return cast("list[int]", output_counts.tolist())


def polygon_to_xyxy(polygon: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
    """Converts a polygon represented by a NumPy array into a bounding box.

    Args:
        polygon: A polygon represented by a NumPy array of shape `(N, 2)`,
            containing the `x`, `y` coordinates of the points.

    Returns:
        A 1D NumPy array containing the bounding box
            `(x_min, y_min, x_max, y_max)` of the input polygon.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> polygon = np.array([[10, 20], [30, 20], [30, 40], [10, 40]])
        >>> sv.polygon_to_xyxy(polygon)
        array([10, 20, 30, 40])

        ```
    """
    if len(polygon) == 0:
        output_dtype = polygon.dtype if isinstance(polygon, np.ndarray) else np.int_
        return np.zeros(4, dtype=output_dtype)

    polygon = np.asarray(polygon)

    x_min, y_min = np.min(polygon, axis=0)
    x_max, y_max = np.max(polygon, axis=0)
    return np.array([x_min, y_min, x_max, y_max])
