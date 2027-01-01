import numbers
from fractions import Fraction
from math import isfinite
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from supervision.detection.overlap.iou import _polygon_areas, box_iou_batch
from supervision.geometry.core import Position
from supervision.utils.internal import warn_deprecated

#: Largest operand magnitude that leaves room for one int64 sum or difference.
_INT64_HALF_LIMIT = np.iinfo(np.int64).max // 2

# Built once: subscripting `npt.NDArray[...]` inside `cast` costs ~1.5 µs per call.
_IntegerArray = npt.NDArray[np.integer]


def _widen_integer_coordinates(
    values: npt.NDArray[np.integer], *scalars: int
) -> npt.NDArray[np.int64] | npt.NDArray[np.object_]:
    """Copy coordinates into a dtype with headroom for one exact sum or difference.

    Args:
        values: Integer coordinates to copy.
        *scalars: Additional operands that must also fit within half the int64 range.

    Returns:
        An int64 array if all operands fit, otherwise an array of Python integers.

    Example:
        ```pycon
        >>> values = np.array([3, 5], dtype=np.uint8)
        >>> _widen_integer_coordinates(values, 2).dtype.name
        'int64'

        ```
    """
    scalars_fit = all(
        -_INT64_HALF_LIMIT <= scalar <= _INT64_HALF_LIMIT for scalar in scalars
    )
    # Use int64 only within half its range, so one sum or difference cannot overflow.
    if scalars_fit and np.all(
        # Unsigned values cannot be negative, so only the upper bound needs a check.
        values <= _INT64_HALF_LIMIT
        if np.issubdtype(values.dtype, np.unsignedinteger)
        else (values >= -_INT64_HALF_LIMIT) & (values <= _INT64_HALF_LIMIT)
    ):
        return values.astype(np.int64)
    return values.astype(object)


def _exact_integers_to_array(
    values: npt.NDArray[np.object_] | npt.NDArray[np.int64] | int,
) -> npt.NDArray[np.int64] | npt.NDArray[np.float64]:
    """Return exact integer results as int64 or fall back to float64 on overflow.

    Args:
        values: The results of exact arithmetic, including a scalar if zero-dimensional.

    Returns:
        An int64 array when every value fits, otherwise a float64 array that may round.

    Raises:
        OverflowError: If the magnitude of a value is at least `2**1024 - 2**970`,
            which rounds to infinity in float64.

    Example:
        ```pycon
        >>> values = np.array([2**63], dtype=object)
        >>> _exact_integers_to_array(values).dtype.name
        'float64'

        ```
    """
    limits = np.iinfo(np.int64)
    if np.all((values >= limits.min) & (values <= limits.max)):
        return np.asarray(values, dtype=np.int64)
    return np.asarray(values, dtype=np.float64)


def clip_boxes(
    xyxy: npt.NDArray[np.number],
    resolution_wh: tuple[int, int],
) -> npt.NDArray[np.number]:
    """Clips bounding boxes coordinates to fit within the frame resolution.

    Args:
        xyxy: A numpy array of shape `(N, 4)` where each
            row corresponds to a bounding box in
            the format `(x_min, y_min, x_max, y_max)`.
        resolution_wh: A tuple of the form
            `(width, height)` representing the resolution of the frame.

    Returns:
        A numpy array of shape `(N, 4)` where each row
            corresponds to a bounding box with coordinates clipped to fit
            within the frame resolution.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 20, 300, 200],
        ...     [15, 25, 350, 450],
        ...     [-10, -20, 30, 40]
        ... ])
        >>> sv.clip_boxes(xyxy=xyxy, resolution_wh=(320, 240))
        array([[ 10,  20, 300, 200],
               [ 15,  25, 320, 240],
               [  0,   0,  30,  40]])

        ```
    """
    result: npt.NDArray[np.number] = np.copy(xyxy)
    width, height = resolution_wh
    result[:, [0, 2]] = result[:, [0, 2]].clip(0, width)
    result[:, [1, 3]] = result[:, [1, 3]].clip(0, height)
    return result


def _prepare_padding_value(
    value: int, name: str, *, integer_coordinates: bool
) -> tuple[int, bool]:
    """Prepare a padding scalar and flag successful legacy inputs for deprecation.

    Args:
        value: Padding value supplied by the caller.
        name: Argument name included in error messages.
        integer_coordinates: Whether padding uses Python integer arithmetic.

    Returns:
        The padding value for the original arithmetic and whether it is deprecated.

    Raises:
        ValueError: If a legacy value cannot convert to an integer for integer
            coordinates.

    Examples:
        ```pycon
        >>> _prepare_padding_value(1 + 2j, "px", integer_coordinates=True)
        Traceback (most recent call last):
        ...
        ValueError: px must be a finite real number, got (1+2j).

        ```
    """
    # NumPy registers durations as integers, but a duration is not a real padding.
    legacy_type = isinstance(value, (bool, np.bool_, np.timedelta64))
    legacy = legacy_type or not isinstance(value, numbers.Real)
    if isinstance(value, np.floating):
        legacy = not np.isfinite(value)
    elif isinstance(value, float):
        legacy = not isfinite(value)

    if not integer_coordinates:
        return value, legacy

    # Keep the original conversion for values that used to work, including
    # integer-convertible durations and arbitrary-precision Python integers.
    try:
        return int(value), legacy
    except (TypeError, ValueError, OverflowError) as exc:
        if not legacy:
            raise
        raise ValueError(
            f"{name} must be a finite real number, got {value!r}."
        ) from exc


def pad_boxes(
    xyxy: npt.NDArray[np.number],
    px: int,
    py: int | None = None,
) -> npt.NDArray[np.number]:
    """Pads bounding boxes coordinates with a constant padding.

    Args:
        xyxy: A numpy array of shape `(N, 4)` where each
            row corresponds to a bounding box in the format
            `(x_min, y_min, x_max, y_max)`.
        px: The padding value to be added to both the left and right sides of
            each bounding box.
        py: The padding value to be added to both the top and bottom
            sides of each bounding box. If omitted or set to `None`, `px` is used
            for both dimensions.

    Notes:
        Boolean, non-real, and non-finite padding values that previously produced
        a result retain that result during deprecation. These inputs are deprecated
        in `0.34.3` and will raise `ValueError` from `0.37.0`. Use finite real
        padding values instead.

    Returns:
        A numpy array of shape `(N, 4)` where each row corresponds to a
            bounding box with coordinates padded according to the provided padding
            values. Integer inputs produce `int64` output, or `float64` if a padded
            coordinate exceeds the `int64` range. Floating-point inputs preserve
            their dtype.

    Raises:
        OverflowError: If `xyxy` has an integer dtype and the magnitude of a
            padded coordinate is at least `2**1024 - 2**970`, halfway between the
            largest finite float64 and `2**1024`. Any smaller magnitude rounds to a
            finite float64.
        TypeError: If `xyxy` has a floating dtype and `px` or `py` is an integer
            outside `[-2**63, 2**64)`.
        ValueError: If a boolean, non-real, or non-finite `px` or non-`None` `py`
            cannot be used with the coordinates and the other padding value.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 20, 30, 40],
        ...     [15, 25, 35, 45]
        ... ])
        >>> sv.pad_boxes(xyxy=xyxy, px=5, py=10)
        array([[ 5, 10, 35, 50],
               [10, 15, 40, 55]])

        ```
    """
    integer_input = np.issubdtype(xyxy.dtype, np.integer)
    py_name = "px" if py is None else "py"
    if py is None:
        py = px
    px, legacy_x = _prepare_padding_value(px, "px", integer_coordinates=integer_input)
    py, legacy_y = _prepare_padding_value(
        py, py_name, integer_coordinates=integer_input
    )
    legacy_arguments = ["px"] if legacy_x else []
    if py_name == "py" and legacy_y:
        legacy_arguments.append("py")

    padding: list[int] | npt.NDArray[Any] = [px, py]
    result: npt.NDArray[Any]
    if integer_input:
        result = _widen_integer_coordinates(cast(_IntegerArray, xyxy), px, py)
        padding = np.asarray([px, py], dtype=result.dtype)
    else:
        result = xyxy.copy()
    # NumPy resolves both axes together for non-integer coordinates. Keep its
    # original arithmetic so legacy inputs that worked still produce the same result.
    try:
        result[:, [0, 1]] -= padding
        result[:, [2, 3]] += padding
    except (TypeError, ValueError, OverflowError) as exc:
        if not legacy_arguments:
            raise
        # An oversized Python integer independently causes a casting error.
        # Preserve that error when the other padding argument is a legacy value.
        outside_scalar_range = any(
            isinstance(value, int) and not -(2**63) <= value < 2**64
            for value in (px, py)
        )
        if outside_scalar_range:
            raise
        names = " and ".join(legacy_arguments)
        raise ValueError(
            f"{names} must be a finite real number for these boxes."
        ) from exc

    if integer_input and result.dtype == object:
        result = _exact_integers_to_array(result)
    if legacy_arguments:
        names = " and ".join(legacy_arguments)
        warn_deprecated(
            f"Passing boolean, non-real, or non-finite padding as {names} to "
            "`pad_boxes` is deprecated in `0.34.3` and will raise `ValueError` "
            "from `0.37.0`. Pass finite real padding values instead."
        )
    return cast(npt.NDArray[np.number], result)


def denormalize_boxes(
    xyxy: npt.NDArray[np.number],
    resolution_wh: tuple[int, int],
    normalization_factor: float = 1.0,
) -> npt.NDArray[np.number]:
    """Convert normalized bounding box coordinates to absolute pixel coordinates.

    Multiplies each bounding box coordinate by image size and divides by
    `normalization_factor`, mapping values from normalized `[0, normalization_factor]`
    to absolute pixel values for a given resolution.

    Args:
        xyxy: Normalized bounding boxes of shape `(N, 4)`,
            where each row is `(x_min, y_min, x_max, y_max)`, values in
            `[0, normalization_factor]`.
        resolution_wh: Target image resolution as `(width, height)`.
        normalization_factor: Maximum value of input coordinate range.
            Defaults to `1.0`.

    Returns:
        Array of shape `(N, 4)` with absolute coordinates in
            `(x_min, y_min, x_max, y_max)` format. `float16` inputs return
            `float32`, other floating-point and complex inputs keep their
            precision and return native byte order, and integer inputs return
            `float64`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [0.1, 0.2, 0.5, 0.6],
        ...     [0.3, 0.4, 0.7, 0.8],
        ...     [0.2, 0.1, 0.6, 0.5]
        ... ])
        >>> sv.denormalize_boxes(xyxy, (1280, 720))
        array([[128., 144., 640., 432.],
               [384., 288., 896., 576.],
               [256.,  72., 768., 360.]])

        ```

        ```pycon
        >>> xyxy = np.array([
        ...     [256., 128., 768., 640.]
        ... ])
        >>> sv.denormalize_boxes(xyxy, (1280, 720), normalization_factor=1024.0)
        array([[320.,  90., 960., 450.]])

        ```
    """
    width, height = resolution_wh

    # float16 cannot hold large dimensions, and scaling in float32 can move an exact
    # pixel by an ulp; scale in float64 and store the result as float32.
    is_float16 = np.issubdtype(xyxy.dtype, np.float16)
    scale_dtype: np.dtype[Any]
    if is_float16:
        scale_dtype = np.dtype(np.float64)
    elif np.issubdtype(xyxy.dtype, np.inexact):
        scale_dtype = xyxy.dtype
    else:
        scale_dtype = np.dtype(np.float64)
    scale = np.array([width, height, width, height], dtype=scale_dtype)
    scale /= normalization_factor

    result: npt.NDArray[np.number] = xyxy * scale
    if is_float16:
        result = result.astype(np.float32)
    return result


def _sort_box_corners(
    xyxy: npt.NDArray[np.number],
) -> npt.NDArray[np.number]:
    """Order each box's corners so that `x_min <= x_max` and `y_min <= y_max`.

    `Detections.xyxy` is defined as `(x_min, y_min, x_max, y_max)`, and every
    box operation in the library relies on that ordering:
    :func:`~supervision.detection.overlap.iou.box_iou_batch`
    clamps its intersection widths at zero, so a box whose corners arrive
    swapped scores an IoU of `0` even against itself. The box area calculation
    hides the problem rather than surfacing it, because negating both sides leaves
    their product positive. Sorting the corner pairs restores the invariant without
    moving the region a box describes; a correctly ordered box is unchanged.

    Args:
        xyxy: Boxes of shape `(N, 4)`, each row `(x_min, y_min, x_max, y_max)`,
            possibly with either corner pair transposed.

    Returns:
        Boxes of shape `(N, 4)` with both corner pairs in ascending order.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _sort_box_corners
        >>> _sort_box_corners(np.array([[300.0, 320.0, 200.0, 80.0]]))
        array([[200.,  80., 300., 320.]])

        ```
    """
    xyxy = np.asarray(xyxy)
    if xyxy.size == 0:
        return xyxy
    x_min = np.minimum(xyxy[:, 0], xyxy[:, 2])
    x_max = np.maximum(xyxy[:, 0], xyxy[:, 2])
    y_min = np.minimum(xyxy[:, 1], xyxy[:, 3])
    y_max = np.maximum(xyxy[:, 1], xyxy[:, 3])
    return cast(npt.NDArray[np.number], np.stack([x_min, y_min, x_max, y_max], axis=-1))


def _add_integer_offset(
    coordinates: npt.NDArray[np.number], offset: npt.NDArray[np.number]
) -> npt.NDArray[np.number]:
    """Add an offset to coordinates without wrapping integer values.

    Integer inputs are added without integer wraparound. The result uses
    `int64` when all translated values fit; otherwise, it uses `float64`, which
    may round values outside the exact integer range. If either input is
    non-integer, addition follows NumPy's usual behavior.

    Args:
        coordinates: Coordinate array to translate.
        offset: Numeric offset, broadcastable to the shape of `coordinates`.

    Returns:
        Translated coordinates.

    Example:
        ```pycon
        >>> import numpy as np
        >>> coordinates = np.array([[1, 2], [3, 4]])
        >>> _add_integer_offset(coordinates, np.array([5, 6]))
        array([[ 6,  8],
               [ 8, 10]])

        ```
    """
    coordinates = np.asarray(coordinates)
    offset = np.asarray(offset)
    # Non-integer input adds plainly; integer pairs need the wraparound-safe path.
    if not (
        # Both inputs are integer-typed.
        np.issubdtype(coordinates.dtype, np.integer)
        and np.issubdtype(offset.dtype, np.integer)
    ):
        return coordinates + offset

    limits = np.iinfo(np.int64)
    # Fits int64: a signed dtype, else unsigned with no value above the int64 max.
    coordinates_fit_int64 = np.issubdtype(
        coordinates.dtype, np.signedinteger
    ) or np.all(coordinates <= limits.max)
    # Same test for the offset.
    offset_fit_int64 = np.issubdtype(offset.dtype, np.signedinteger) or np.all(
        offset <= limits.max
    )
    if coordinates_fit_int64 and offset_fit_int64:
        integer_coordinates = coordinates.astype(np.int64)
        integer_offset = offset.astype(np.int64)
        with np.errstate(over="ignore"):
            translated = integer_coordinates + integer_offset
        overflow = (
            (integer_coordinates ^ translated) & (integer_offset ^ translated)
        ) < 0
        if not np.any(overflow):
            return cast(npt.NDArray[np.number], translated)

    exact_translation = coordinates.astype(object) + offset.astype(object)
    return _exact_integers_to_array(exact_translation)


def move_boxes(
    xyxy: npt.NDArray[np.number], offset: npt.NDArray[np.integer]
) -> npt.NDArray[np.number]:
    """Move axis-aligned boxes by an `(x, y)` offset.

    Args:
        xyxy: An array of shape `(n, 4)` containing the
            bounding boxes coordinates in format `[x1, y1, x2, y2]`
        offset: An array of shape `(2,)` containing offset values in format
            is `[dx, dy]`.

    Returns:
        Repositioned bounding boxes. Integer inputs produce `int64` output when
        the translated coordinates fit; otherwise, they produce `float64` output.
        Floating-point inputs preserve NumPy's existing addition behavior.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 10, 20, 20],
        ...     [30, 30, 40, 40]
        ... ])
        >>> offset = np.array([5, 5])
        >>> sv.move_boxes(xyxy=xyxy, offset=offset)
        array([[15, 15, 25, 25],
               [35, 35, 45, 45]])

        ```
    """
    offset = np.asarray(offset)
    return _add_integer_offset(xyxy, np.hstack([offset, offset]))


def move_oriented_boxes(
    xyxyxyxy: npt.NDArray[np.number], offset: npt.NDArray[np.integer]
) -> npt.NDArray[np.number]:
    """Move oriented boxes by an `(x, y)` offset.

    Args:
        xyxyxyxy: An array of shape `(n, 4, 2)` or flat `(n, 8)` containing
            oriented bounding box coordinates in format
            `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]` or
            `[x1, y1, x2, y2, x3, y3, x4, y4]`.
        offset: An array of shape `(2,)` containing offset values in format
            `[dx, dy]`.

    Returns:
        Repositioned bounding boxes in the same shape as `xyxyxyxy`. Integer
        inputs produce `int64` output when the translated coordinates fit;
        otherwise, they produce `float64` output. Floating-point inputs
        preserve NumPy's existing addition behavior.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import move_oriented_boxes
        >>> xyxyxyxy = np.array([
        ...     [
        ...         [20, 10],
        ...         [10, 20],
        ...         [20, 30],
        ...         [30, 20]
        ...     ],
        ...     [
        ...         [30, 30],
        ...         [20, 40],
        ...         [30, 50],
        ...         [40, 40]
        ...     ]
        ... ])
        >>> offset = np.array([5, 5])
        >>> move_oriented_boxes(xyxyxyxy=xyxyxyxy, offset=offset)
        array([[[25, 15],
                [15, 25],
                [25, 35],
                [35, 25]],
        <BLANKLINE>
               [[35, 35],
                [25, 45],
                [35, 55],
                [45, 45]]])

        ```
    """
    corners = np.asarray(xyxyxyxy)
    offset_array = np.asarray(offset)
    if corners.ndim == 2 and corners.shape[1] == 8:
        moved = _add_integer_offset(corners.reshape(-1, 4, 2), offset_array)
        return moved.reshape(-1, 8)
    return _add_integer_offset(corners, offset_array)


def obb_polygon_area(corners: npt.NDArray[np.number]) -> npt.NDArray[np.float64]:
    """Compute the area of N oriented bounding boxes using the shoelace formula.

    Args:
        corners: OBB corner coordinates with shape `(N, 4, 2)` or flat `(N, 8)`.

    Returns:
        Area of each box as a 1-D float64 array of shape `(N,)`.

    Note:
        Areas within a factor of two of the float64 maximum can return `inf`
        because the shoelace sum can overflow before it is halved.

    Raises:
        ValueError:
            - If `corners` does not have shape `(N, 4, 2)` or `(N, 8)`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import obb_polygon_area
        >>> corners = np.array([[[0, 5], [5, 10], [10, 5], [5, 0]]], dtype=np.float32)
        >>> obb_polygon_area(corners)
        array([50.])

        ```
    """
    corners = cast(npt.NDArray[np.number], np.asarray(corners))
    if corners.ndim == 2 and corners.shape[1] == 8:
        corners = corners.reshape(-1, 4, 2)
    elif corners.ndim != 3 or corners.shape[-2:] != (4, 2):
        raise ValueError(
            f"corners must have shape (N, 4, 2) or (N, 8); got {corners.shape}"
        )
    return _polygon_areas(corners)


def xyxyxyxy_to_xyxy(
    xyxyxyxy: npt.NDArray[np.number],
) -> npt.NDArray[np.number]:
    """Convert oriented bounding box corners to axis-aligned bounding boxes.

    Args:
        xyxyxyxy: OBB corner coordinates with shape `(N, 4, 2)` where each
            box is represented as `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]`.

    Returns:
        Axis-aligned bounding boxes as an array of shape `(N, 4)`
            in `(x_min, y_min, x_max, y_max)` format.

    Raises:
        ValueError: If `xyxyxyxy` does not have shape `(N, 4, 2)`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> corners = np.array([
        ...     [[0, 0], [10, 0], [10, 5], [0, 5]],
        ...     [[5, 5], [15, 5], [15, 10], [5, 10]],
        ... ], dtype=np.float32)
        >>> sv.xyxyxyxy_to_xyxy(corners)
        array([[ 0.,  0., 10.,  5.],
               [ 5.,  5., 15., 10.]], dtype=float32)

        ```
    """
    xyxyxyxy = cast(npt.NDArray[np.number], np.asarray(xyxyxyxy))
    if xyxyxyxy.ndim != 3 or xyxyxyxy.shape[-2:] != (4, 2):
        raise ValueError(f"xyxyxyxy must have shape (N, 4, 2); got {xyxyxyxy.shape}")
    x_min = xyxyxyxy[..., 0].min(axis=-1)
    y_min = xyxyxyxy[..., 1].min(axis=-1)
    x_max = xyxyxyxy[..., 0].max(axis=-1)
    y_max = xyxyxyxy[..., 1].max(axis=-1)
    return cast(npt.NDArray[np.number], np.stack([x_min, y_min, x_max, y_max], axis=-1))


# Anchor position -> (sx, sy) offset from the box center, in units of the box
# half-width and half-height. Image coordinates, so +y points down.
_ANCHOR_OFFSETS: dict[Position, tuple[float, float]] = {
    Position.CENTER: (0.0, 0.0),
    Position.CENTER_LEFT: (-1.0, 0.0),
    Position.CENTER_RIGHT: (1.0, 0.0),
    Position.TOP_CENTER: (0.0, -1.0),
    Position.BOTTOM_CENTER: (0.0, 1.0),
    Position.TOP_LEFT: (-1.0, -1.0),
    Position.TOP_RIGHT: (1.0, -1.0),
    Position.BOTTOM_LEFT: (-1.0, 1.0),
    Position.BOTTOM_RIGHT: (1.0, 1.0),
}


def _oriented_box_anchors(
    xyxyxyxy: npt.NDArray[np.number], anchor: Position
) -> npt.NDArray[np.float64]:
    """Locate anchors by bilinear interpolation of consecutive quadrilateral corners.

    Corner anchors are vertices, side anchors are edge midpoints, and
    `CENTER` is the mean of the four vertices. These anchors lie on or
    inside any convex quadrilateral, including a rotated rectangle. For an
    axis-aligned rectangle, they match the anchors of its envelope.

    Args:
        xyxyxyxy: Quadrilateral corner coordinates with shape `(N, 4, 2)`
            in consecutive clockwise or counter-clockwise order.
        anchor: The anchor position to locate. `Position.CENTER_OF_MASS`
            requires a mask and is unsupported here.

    Returns:
        Float64 anchor coordinates as an array of shape `(N, 2)`.

    Raises:
        ValueError: If `xyxyxyxy` does not have shape `(N, 4, 2)`.
        ValueError: If the anchor is not supported.

    Note:
        The width axis has the larger absolute horizontal projection of
        the two averaged opposite-edge directions. When projections tie,
        the right-pointing candidate with the greater downward component
        is the width axis. The chosen axis can change as a box rotates.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _oriented_box_anchors
        >>> from supervision.geometry.core import Position
        >>> corners = np.array(
        ...     [[[0, 0], [10, 0], [8, 4], [4, 4]]], dtype=np.float32
        ... )
        >>> _oriented_box_anchors(corners, Position.BOTTOM_CENTER)
        array([[6., 4.]])

        ```
    """
    corners = cast(npt.NDArray[np.number], np.asarray(xyxyxyxy))
    # Float64 merges neighboring values beyond 2**53, which would hide a side of a
    # narrow box from the axis comparisons, so types that hold them are kept.
    if corners.dtype.kind not in "iu" and corners.dtype.type is not np.longdouble:
        corners = corners.astype(np.float64, copy=False)
    if corners.ndim != 3 or corners.shape[-2:] != (4, 2):
        raise ValueError(f"xyxyxyxy must have shape (N, 4, 2); got {corners.shape}")
    if anchor not in _ANCHOR_OFFSETS:
        raise ValueError(f"{anchor} is not supported.")
    sx, sy = _ANCHOR_OFFSETS[anchor]

    p0, p1, p2, p3 = corners.transpose(1, 0, 2)
    if anchor == Position.CENTER:
        return _quadrilateral_center(corners.astype(np.float64, copy=False))

    # The sum and difference of the two edge directions are proportional to
    # the diagonals. Their x signs order the edge projections without rounding
    # the edge lengths first: equal signs give u the larger absolute x value.
    x02_increases = p2[:, 0] > p0[:, 0]
    x13_increases = p1[:, 0] > p3[:, 0]
    x02_ties = p2[:, 0] == p0[:, 0]
    x13_ties = p1[:, 0] == p3[:, 0]
    # At equal x projections, orient both candidates toward +x. Their
    # difference in y is one of the diagonals, with sign set by the other.
    u_points_down_on_tie = np.where(
        x02_ties,
        np.where(x13_increases, p2[:, 1] > p0[:, 1], p2[:, 1] < p0[:, 1]),
        np.where(x02_increases, p1[:, 1] > p3[:, 1], p1[:, 1] < p3[:, 1]),
    )
    u_is_width = np.where(
        x02_ties | x13_ties, u_points_down_on_tie, x02_increases == x13_increases
    )

    # Compare opposing edge centers to orient each axis without subtracting
    # large coordinates or rounding away a small nonzero projection.
    axis_u = _opposite_edge_direction(p1, p2, p0, p3)
    axis_v = _opposite_edge_direction(p3, p2, p0, p1)
    width = np.where(u_is_width[:, None], axis_u, axis_v)
    height = np.where(u_is_width[:, None], axis_v, axis_u)
    # A zero primary projection uses the other coordinate to orient the axis.
    width_direction = np.where(width[:, 0] == 0, width[:, 1], width[:, 0])
    height_direction = np.where(height[:, 1] == 0, height[:, 0], height[:, 1])
    width_sign = np.where(width_direction < 0, -1.0, 1.0)
    height_sign = np.where(height_direction < 0, -1.0, 1.0)

    u = np.where(u_is_width, sx * width_sign, sy * height_sign)
    v = np.where(u_is_width, sy * height_sign, sx * width_sign)
    rows = np.arange(len(corners))
    first_u = (u > 0).astype(np.intp)
    first = corners[rows, np.where(v > 0, 3 - first_u, first_u)]
    if abs(sx) + abs(sy) == 2:
        return first.astype(np.float64, copy=False)

    # An edge anchor spans its zero-offset axis. Average its endpoints
    # directly so neither coordinate is prematurely rounded at half weight.
    second_u = (u >= 0).astype(np.intp)
    second = corners[rows, np.where(v >= 0, 3 - second_u, second_u)]
    return _box_midpoint(first, second).astype(np.float64, copy=False)


def _opposite_edge_direction(
    start_a: npt.NDArray[np.number],
    start_b: npt.NDArray[np.number],
    end_a: npt.NDArray[np.number],
    end_b: npt.NDArray[np.number],
) -> npt.NDArray[np.int8]:
    """Compare edge midpoint coordinates, resolving rounded ties exactly.

    For example, edges with y coordinates (0, 4) and (-2**-54, 4)
    have different vertical projections even though both midpoints round to 2.

    Args:
        start_a: First endpoint of the starting edge.
        start_b: Second endpoint of the starting edge.
        end_a: First endpoint of the ending edge.
        end_b: Second endpoint of the ending edge.

    Returns:
        Per-coordinate directions from the ending edge to the starting edge,
        encoded as -1, 0, or 1.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _opposite_edge_direction
        >>> start = np.array([[0.0, 0.0], [1.0, 2.0]])
        >>> end = np.array([[0.0, -1.0], [1.0, 1.0]])
        >>> _opposite_edge_direction(start[:1], start[1:], end[:1], end[1:]).tolist()
        [[0, 1]]

        ```
    """
    with np.errstate(under="ignore"):
        start = _box_midpoint(start_a, start_b)
        end = _box_midpoint(end_a, end_b)
    direction = (start > end).astype(np.int8) - (start < end).astype(np.int8)

    # Identical unordered pairs have no residual. Check exact arithmetic only
    # for different pairs whose rounded, finite midpoints coincide.
    different_pairs = (np.minimum(start_a, start_b) != np.minimum(end_a, end_b)) | (
        np.maximum(start_a, start_b) != np.maximum(end_a, end_b)
    )
    rounded_tie = (
        (direction == 0) & different_pairs & np.isfinite(start) & np.isfinite(end)
    )
    if np.any(rounded_tie):
        # `Fraction(np.longdouble)` raises `TypeError` on Python 3.12.
        exact = np.frompyfunc(lambda value: Fraction(*value.as_integer_ratio()), 1, 1)
        start_sum = exact(start_a[rounded_tie]) + exact(start_b[rounded_tie])
        end_sum = exact(end_a[rounded_tie]) + exact(end_b[rounded_tie])
        direction[rounded_tie] = (start_sum > end_sum).astype(np.int8) - (
            start_sum < end_sum
        ).astype(np.int8)
    return direction


def _quadrilateral_center(
    corners: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Average four vertices in a fixed order without rounding each pair midpoint.

    Pairing the coordinate extremes retains the smaller pair when large
    opposing coordinates cancel. The parts rounded off by each addition are
    added back, so a small center survives when the pair sums cancel as well.
    Divide only after summing, unless the sum would overflow.

    Args:
        corners: Float64 quadrilateral corners of shape `(N, 4, 2)`.

    Returns:
        Centers of shape `(N, 2)`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _quadrilateral_center
        >>> _quadrilateral_center(np.array([[[0., 0.], [4., 0.], [3., 2.], [1., 2.]]]))
        array([[2., 1.]])

        ```
    """
    ordered = np.sort(corners, axis=1)
    low, inner_low, inner_high, high = ordered.transpose(1, 0, 2)
    with np.errstate(over="ignore", invalid="ignore"):
        outer, outer_error = _add_with_error(low, high)
        inner, inner_error = _add_with_error(inner_low, inner_high)
        summed, summed_error = _add_with_error(outer, inner)
        error = outer_error + inner_error + summed_error
        # An infinite sum has no rounding error, only a NaN that would replace it.
        summed = np.where(np.isfinite(error), summed + error, summed)
    center: npt.NDArray[np.float64] = summed / 4
    overflow = ~np.isfinite(center) & np.isfinite(ordered).all(axis=1)
    if np.any(overflow):
        scaled = ordered.transpose(0, 2, 1)[overflow] / 4
        center[overflow] = scaled.sum(axis=1)
    return center


def _add_with_error(
    first: npt.NDArray[np.float64], second: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Add two arrays and recover the part that rounding removed from each sum.

    This is Knuth's two-sum: for a finite sum, the returned pair adds up to the
    exact result, whichever operand is larger.

    Args:
        first: Float64 addends.
        second: Float64 addends of the same shape.

    Returns:
        Tuple of the rounded sums and their rounding errors, which are NaN where
        a sum is not finite.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _add_with_error
        >>> total, error = _add_with_error(np.array([2.0**53]), np.array([1.0]))
        >>> total.tolist(), error.tolist()
        ([9007199254740992.0], [1.0])

        ```
    """
    total = first + second
    second_part = total - first
    error = (first - (total - second_part)) + (second - second_part)
    return total, error


def _box_midpoint(
    first: npt.NDArray[np.number], second: npt.NDArray[np.number]
) -> npt.NDArray[np.number]:
    """Average two arrays of box corner coordinates without wrapping integers.

    Integer inputs produce `float64` midpoints; floating-point inputs keep their
    dtype. Integers of 32 bits or fewer are widened to `float64`, which is exact.
    For 64-bit integers a corner sum that overflows is recomputed exactly and
    rounded once to `float64`. Floating-point midpoints sum the corners before
    dividing, so a subnormal result keeps its exact value; a sum that overflows
    the coordinate dtype falls back to halving each corner, so a finite midpoint
    stays finite.

    Args:
        first: Lower corner coordinates, an integer or floating-point array.
        second: Upper corner coordinates, with the same dtype and shape as `first`.

    Returns:
        Array with the midpoint of each `first`/`second` pair.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _box_midpoint
        >>> _box_midpoint(
        ...     np.array([20000], dtype=np.int16), np.array([22000], dtype=np.int16)
        ... )
        array([21000.])

        ```
    """
    if not np.issubdtype(first.dtype, np.integer):
        # Sum before dividing so a subnormal midpoint keeps its exact value; halve
        # each corner only when the sum overflows, which keeps it finite.
        with np.errstate(over="ignore"):
            summed = first + second
        midpoints = summed / 2
        overflow = ~np.isfinite(midpoints)
        if np.any(overflow):
            midpoints = np.where(overflow, first / 2 + second / 2, midpoints)
        return midpoints
    if first.dtype.itemsize <= 4:
        return (first.astype(np.float64) + second.astype(np.float64)) / 2

    integer_first = cast(_IntegerArray, first)
    integer_second = cast(_IntegerArray, second)
    summed = integer_first + integer_second
    if np.issubdtype(first.dtype, np.signedinteger):
        # Signed addition wrapped when both operands differ in sign from the sum.
        overflow = ((integer_first ^ summed) & (integer_second ^ summed)) < 0
    else:
        # Unsigned addition wrapped when the sum fell below an operand.
        overflow = summed < integer_first
    midpoints = summed.astype(np.float64) / 2
    if np.any(overflow):
        # Exact sums avoid rounding each corner before averaging.
        exact_sums = integer_first[overflow].astype(object) + integer_second[
            overflow
        ].astype(object)
        midpoints[overflow] = np.asarray(exact_sums, dtype=np.float64) / 2
    return midpoints


def _shrink_exactly(
    first: npt.NDArray[np.float64],
    second: npt.NDArray[np.float64],
    factor: float | Fraction,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Scale float64 spans by a factor below 1 in magnitude, rounding each corner once.

    Floating-point forms of the scaled corners cancel for some inputs: the center
    and scaled half-span nearly cancel when one corner is much smaller than the
    other, and the weighted corners drop the width when `1 + factor` rounds to 1.
    Rational arithmetic is exact, and with such a factor both corners stay within
    the span, so rounding them to float64 cannot overflow.

    Args:
        first: Lower corners, shape `(n,)`.
        second: Upper corners aligned with `first`, shape `(n,)`.
        factor: Scale factor of magnitude below 1.

    Returns:
        The correctly rounded scaled `first` and `second` corners.

    Example:
        ```pycon
        >>> limit = np.finfo(np.float64).max
        >>> lower, upper = _shrink_exactly(
        ...     np.array([-3 * 2.0**969]), np.array([limit]), np.nextafter(1.0, 0.0)
        ... )
        >>> lower.tolist(), bool(upper[0] == limit)
        ([-4.9896007738368e+291], True)

        ```
    """
    to_fraction = np.frompyfunc(Fraction, 1, 1)
    starts = np.asarray(to_fraction(first), dtype=object)
    stops = np.asarray(to_fraction(second), dtype=object)
    centers = (starts + stops) / 2
    # A longdouble factor can underflow to zero before scaling a large span.
    ratio = Fraction(*factor.as_integer_ratio()) if factor else 0
    half_spans = (stops - starts) / 2 * ratio
    # `float(Fraction)` divides two integers, which Python rounds correctly.
    return (
        (centers - half_spans).astype(np.float64),
        (centers + half_spans).astype(np.float64),
    )


def scale_boxes(
    xyxy: npt.NDArray[np.number], factor: float
) -> npt.NDArray[np.floating]:
    """Scale the dimensions of bounding boxes.

    Args:
        xyxy: An integer or floating-point array of shape `(n, 4)` containing
            bounding box coordinates in format `[x1, y1, x2, y2]`.
        factor: A float value representing the factor by which the box
            dimensions are scaled. A factor greater than 1 enlarges the boxes, while a
            factor less than 1 shrinks them.

    Returns:
        Scaled bounding boxes. Integer input arrays produce `float64` output.
        Floating-point inputs follow NumPy type promotion with `factor`. With
        NumPy 2, a Python `float` factor keeps the input dtype, while a NumPy
        floating scalar can widen it, as when scaling a `float32` array by
        `np.float64(1.5)` to produce `float64` output.

    Note:
        Finite corners whose full span overflows the coordinate dtype are scaled
        from their halves in float64, which keeps representable corners finite
        unless the scaling also overflows float64. With a factor of magnitude
        below 1, such corners of a float64 or narrower array are computed exactly
        and rounded once to float64.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> xyxy = np.array([
        ...     [10, 10, 20, 20],
        ...     [30, 30, 40, 40]
        ... ])
        >>> sv.scale_boxes(xyxy=xyxy, factor=1.5)
        array([[ 7.5,  7.5, 22.5, 22.5],
               [27.5, 27.5, 42.5, 42.5]])

        ```
    """
    if np.issubdtype(xyxy.dtype, np.integer):
        exact_integer_limit = 2**52
        is_safe_to_cast = np.all(
            xyxy <= exact_integer_limit
            if np.issubdtype(xyxy.dtype, np.unsignedinteger)
            else (xyxy >= -exact_integer_limit) & (xyxy <= exact_integer_limit)
        )
        if is_safe_to_cast:
            xyxy = xyxy.astype(np.float64)
        elif np.isfinite(factor):
            # Preserve 64-bit integer precision through both final-corner
            # expressions. Converting the center first can change the final
            # float64 rounding near 2**53.
            factor_numerator, factor_denominator = factor.as_integer_ratio()
            integer_coordinates = xyxy.astype(object)
            coordinate_sum = integer_coordinates[:, :2] + integer_coordinates[:, 2:]
            coordinate_size = integer_coordinates[:, 2:] - integer_coordinates[:, :2]
            denominator = 2 * factor_denominator
            lower = np.asarray(
                (
                    coordinate_sum * factor_denominator
                    - coordinate_size * factor_numerator
                )
                / denominator,
                dtype=np.float64,
            )
            upper = np.asarray(
                (
                    coordinate_sum * factor_denominator
                    + coordinate_size * factor_numerator
                )
                / denominator,
                dtype=np.float64,
            )
            return cast(
                npt.NDArray[np.floating], np.concatenate((lower, upper), axis=1)
            )
        else:
            xyxy = xyxy.astype(np.float64)

    centers = cast(npt.NDArray[np.floating], _box_midpoint(xyxy[:, :2], xyxy[:, 2:]))
    with np.errstate(over="ignore", invalid="ignore"):
        new_sizes = cast(npt.NDArray[np.floating], (xyxy[:, 2:] - xyxy[:, :2]) * factor)
    lower = centers - new_sizes / 2
    upper = centers + new_sizes / 2
    overflow = (
        ~np.isfinite(new_sizes) & np.isfinite(xyxy[:, :2]) & np.isfinite(xyxy[:, 2:])
    )
    if np.any(overflow) and np.isfinite(factor):
        # Subtracting or scaling the full span can overflow while the final
        # corners still fit the input dtype. Narrower dtypes are computed in
        # float64. A shrinking factor keeps both corners inside the span, so they
        # can be computed exactly. Otherwise each corner is weighted directly, so a
        # separately rounded midpoint and half-span cannot push a representable
        # corner past the dtype limit.
        wide_dtype = np.promote_types(xyxy.dtype, np.float64)
        first = xyxy[:, :2][overflow].astype(wide_dtype)
        second = xyxy[:, 2:][overflow].astype(wide_dtype)
        if abs(factor) < 1 and wide_dtype == np.float64:
            new_lower, new_upper = _shrink_exactly(first, second, factor)
        else:
            first, second = first / 2, second / 2
            with np.errstate(over="ignore", invalid="ignore"):
                if abs(factor) < 1:
                    # Extended precision has no exact path. Below its epsilon,
                    # `1 +/- factor` rounds to 1 and the weighted form drops the
                    # width, so the corners come from the center and half-span.
                    half_spans = (second - first) * factor
                    new_lower = (first + second) - half_spans
                    new_upper = (first + second) + half_spans
                else:
                    new_lower = first * (1 + factor) + second * (1 - factor)
                    new_upper = second * (1 + factor) + first * (1 - factor)
            # A large factor can overflow both weighted terms with opposite signs.
            # Scaling the half-span still gives the right corner or infinity there.
            for corners, sign in ((new_lower, -1), (new_upper, 1)):
                unresolved = ~np.isfinite(corners)
                # Corners that came out infinite or NaN are redone via the half-span.
                if np.any(unresolved):
                    half_spans = (second - first)[unresolved] * factor
                    corners[unresolved] = (first + second)[unresolved] + (
                        sign * half_spans
                    )
        # Silence only the default warning, so a caller's `np.seterr` choice of
        # raising or calling keeps seeing the overflow as in 0.34.1.
        error_policy = np.geterr()
        with np.errstate(
            over="ignore" if error_policy["over"] == "warn" else None,
            invalid="ignore" if error_policy["invalid"] == "warn" else None,
        ):
            lower[overflow] = new_lower
            upper[overflow] = new_upper
    return cast(npt.NDArray[np.floating], np.concatenate((lower, upper), axis=1))


def spread_out_boxes(
    xyxy: npt.NDArray[np.number],
    max_iterations: int = 100,
    resolution_wh: tuple[int, int] | None = None,
) -> npt.NDArray[np.number]:
    """Spread out boxes that overlap with each other.

    Overlapping boxes are pushed away from each other's centers. Boxes that share
    a center are pushed apart vertically, the earlier box upward.
    Without frame bounds, float16 boxes keep their dtype unless rounding would
    erase a positive width or height or overflow a corner. In those cases the
    result is float64.

    Args:
        xyxy: Numpy array of shape (N, 4) where N is the number of boxes.
        max_iterations: Maximum number of iterations to run the algorithm for.
        resolution_wh: Optional `(width, height)` of the frame. When given, each
            push is limited by the frame, subject to coordinate precision. Boxes
            entirely outside the frame do not participate in spreading. Boxes can
            remain overlapping when their calculated pushes are blocked by frame edges.
            During a push, an oversized box is aligned to the left or top edge.
            Non-empty floating-point inputs narrower than float64 are promoted to
            float64.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import spread_out_boxes
        >>> xyxy = np.array([
        ...     [10, 10, 20, 20],
        ...     [12, 12, 22, 22]
        ... ])
        >>> spread_out = spread_out_boxes(xyxy=xyxy, max_iterations=10)
        >>> # The boxes should be moved apart
        >>> bool(spread_out[0, 0] < 10 and spread_out[0, 1] < 10)
        True
        >>> bool(spread_out[1, 0] > 12 and spread_out[1, 1] > 12)
        True

        ```
    """
    if len(xyxy) == 0:
        return xyxy

    if resolution_wh is not None and np.issubdtype(xyxy.dtype, np.floating):
        # Keep padding and movement precise enough for ordinary frame coordinates.
        xyxy = xyxy.astype(np.result_type(xyxy.dtype, np.float64), copy=False)

    # Keep the original float16 force calculation. Record its pushes separately
    # so we can recover the corners if independent rounding erases an extent.
    displacement = None
    if xyxy.dtype.type is np.float16:
        displacement = np.zeros((len(xyxy), 2), dtype=np.float64)

    if resolution_wh is not None:
        # Test visibility before padding so a gap of one pixel cannot bring a
        # hidden label into contact with a visible one.
        outside = np.any((xyxy[:, 2:] <= 0) | (xyxy[:, :2] >= resolution_wh), axis=1)

    xyxy_padded = cast(npt.NDArray[Any], pad_boxes(xyxy, px=1))
    for _ in range(max_iterations):
        # NxN
        iou = box_iou_batch(xyxy_padded, xyxy_padded)
        np.fill_diagonal(iou, 0)
        if resolution_wh is not None:
            iou[outside, :] = 0
            iou[:, outside] = 0
        if np.all(iou == 0):
            break

        overlap_mask = iou > 0

        # Nx2
        centers = _box_midpoint(xyxy_padded[:, :2], xyxy_padded[:, 2:])

        # NxNx2
        # Subtract only overlapping pairs. Distant float16 centers can overflow
        # even though they exert no force on each other.
        delta_centers = np.zeros((*overlap_mask.shape, 2), dtype=centers.dtype)
        np.subtract(
            centers[:, np.newaxis, :],
            centers[np.newaxis, :, :],
            out=delta_centers,
            where=overlap_mask[:, :, np.newaxis],
        )
        # Boxes that share a center give no direction to push along, so they would
        # never move apart. Push them apart vertically, in index order, instead.
        shared_center = overlap_mask & np.all(delta_centers == 0, axis=2)
        indices = np.arange(len(centers))
        index_order = np.sign(indices[:, np.newaxis] - indices[np.newaxis, :])
        delta_centers[..., 1] = np.where(
            shared_center, index_order, delta_centers[..., 1]
        )

        # Preserve half-precision rounding except where the sum or its squared
        # length overflows. Those rows would otherwise get a zero or NaN push.
        with np.errstate(over="ignore" if displacement is not None else None):
            delta_sum = np.sum(delta_centers, axis=1)
            delta_magnitude = np.linalg.norm(delta_sum, axis=1, keepdims=True)
        if displacement is not None and np.isinf(delta_magnitude).any():
            overflow = np.isinf(delta_magnitude[:, 0])
            delta_sum = delta_sum.astype(np.float64)
            delta_sum[overflow] = np.sum(
                delta_centers[overflow], axis=1, dtype=np.float64
            )
            delta_magnitude = delta_magnitude.astype(np.float64)
            delta_magnitude[overflow, 0] = np.linalg.norm(delta_sum[overflow], axis=1)
        direction_vectors = np.divide(
            delta_sum,
            delta_magnitude,
            out=np.zeros_like(centers),
            where=delta_magnitude != 0,
        )

        force_vectors = np.sum(iou, axis=1)
        force_vectors = force_vectors[:, np.newaxis] * direction_vectors

        force_vectors *= 10
        force_vectors[(force_vectors > 0) & (force_vectors < 2)] = 2
        force_vectors[(force_vectors < 0) & (force_vectors > -2)] = -2

        force_vectors = force_vectors.astype(int)

        if resolution_wh is not None:
            # Clamp each push to the frame, widened by the 1 px padding. The lower
            # bound wins, so a box larger than the frame is held at its left or top
            # edge.
            force_vectors = np.maximum(
                np.minimum(
                    force_vectors, np.add(resolution_wh, 1) - xyxy_padded[:, 2:]
                ),
                -1 - xyxy_padded[:, :2],
            )
            # Clamping a zero push would snap unrelated boxes into the frame.
            force_vectors[~overlap_mask.any(axis=1)] = 0

        with np.errstate(over="ignore" if displacement is not None else None):
            xyxy_padded[:, [0, 1]] += force_vectors
            xyxy_padded[:, [2, 3]] += force_vectors
        if displacement is not None:
            displacement += force_vectors
            # Once a push exceeds float16, continue from the exact moved corners.
            if not np.isfinite(xyxy_padded).all():
                xyxy_padded = pad_boxes(xyxy + np.tile(displacement, (1, 2)), px=1)
                displacement = None

    result = pad_boxes(xyxy_padded, px=-1)
    if displacement is not None:
        positive = xyxy[:, 2:] > xyxy[:, :2]
        if np.any(positive & (result[:, 2:] <= result[:, :2])):
            return xyxy + np.tile(displacement, (1, 2))
    return result
