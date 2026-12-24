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
        in `0.35.0` and will raise `ValueError` from `0.38.0`. Use finite real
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
            "`pad_boxes` is deprecated in `0.35.0` and will raise `ValueError` "
            "from `0.38.0`. Pass finite real padding values instead."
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
        corners: OBB corner coordinates with shape `(N, 4, 2)`.

    Returns:
        Area of each box as a 1-D float64 array of shape `(N,)`.

    Note:
        Areas within a factor of two of the float64 maximum can return `inf`
        because the shoelace sum can overflow before it is halved.

    Raises:
        ValueError:
            - If `corners` does not have shape `(N, 4, 2)`.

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
    if corners.ndim != 3 or corners.shape[-2:] != (4, 2):
        raise ValueError(f"corners must have shape (N, 4, 2); got {corners.shape}")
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
    """Locate an anchor point on each oriented quadrilateral via bilinear interpolation.

    Corners are interpolated bilinearly across the four consecutive quadrilateral
    vertices (with oriented rectangles as the special case): corner anchors map
    to vertices, side anchors to edge midpoints, and `CENTER` to the average of
    the four corners. For an axis-aligned rectangle the result matches the anchor
    derived from the envelope, so this is a drop-in replacement that keeps
    anchors on both rotated rectangles and perspective quadrilaterals.

    Args:
        xyxyxyxy: Quadrilateral corner coordinates with shape `(N, 4, 2)` in
            consecutive winding order, each box as
            `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]`.
        anchor: The anchor position to locate. `Position.CENTER_OF_MASS` is not
            supported here, as it is defined on a mask rather than a box.

    Returns:
        Anchor coordinates as an array of shape `(N, 2)`.

    Raises:
        ValueError: If `xyxyxyxy` does not have shape `(N, 4, 2)`.
        ValueError: If the anchor is not supported.

    Note:
        Corners must be in consecutive winding order (clockwise or
        counter-clockwise). Non-sequential ordering (e.g. diagonal pairs)
        silently produces incorrect results.

        Width and height are determined by x-axis projection of each half-side
        vector. When a box rotates past ``arctan(w/h)`` (approx. 68 deg for a
        10 x 4 box) the assigned *width* side flips discontinuously, producing
        a jump in anchor position (~``|w - h|`` pixels for ``BOTTOM_CENTER``).
        The anchor always lies on the box; the effect is cosmetic for static
        images but visible on rotating objects in video.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.shapes.boxes import _oriented_box_anchors
        >>> from supervision.geometry.core import Position
        >>> corners = np.array(
        ...     [[[0, 0], [10, 0], [10, 4], [0, 4]]], dtype=np.float32
        ... )
        >>> _oriented_box_anchors(corners, Position.BOTTOM_CENTER)
        array([[5., 4.]])

        ```
    """
    corners = np.asarray(xyxyxyxy, dtype=np.float64)
    if corners.ndim != 3 or corners.shape[-2:] != (4, 2):
        raise ValueError(f"xyxyxyxy must have shape (N, 4, 2); got {corners.shape}")
    if anchor not in _ANCHOR_OFFSETS:
        raise ValueError(f"{anchor} is not supported.")
    sx, sy = _ANCHOR_OFFSETS[anchor]

    p0 = corners[:, 0]
    p1 = corners[:, 1]
    p2 = corners[:, 2]
    p3 = corners[:, 3]

    # Average opposite edges so axis assignment is invariant to cyclic shifts and
    # winding reversal on non-rectangular quadrilaterals (e.g. EasyOCR perspective boxes),
    # while remaining identical to half-side vectors on rectangles.
    half_u = ((p1 - p0) + (p2 - p3)) / 4
    half_v = ((p3 - p0) + (p2 - p1)) / 4

    # Map each box's own sides onto the image axes: the side more aligned with
    # the x-axis plays the role of width, the other of height. This makes the
    # offsets collapse to the axis-aligned frame when the box is not rotated.
    u_is_width = np.abs(half_u[:, 0]) >= np.abs(half_v[:, 0])
    width = np.where(u_is_width[:, None], half_u, half_v)
    height = np.where(u_is_width[:, None], half_v, half_u)
    # Point width toward +x and height toward +y so the offset signs are stable.
    width_sign = np.where(width[:, 0] < 0, -1.0, 1.0)
    height_sign = np.where(height[:, 1] < 0, -1.0, 1.0)

    u_signed = np.where(u_is_width, sx * width_sign, sy * height_sign)
    v_signed = np.where(u_is_width, sy * height_sign, sx * width_sign)
    u = ((1.0 + u_signed) / 2.0)[:, None]
    v = ((1.0 + v_signed) / 2.0)[:, None]

    return cast(
        npt.NDArray[np.float64],
        (1.0 - v) * ((1.0 - u) * p0 + u * p1) + v * ((1.0 - u) * p3 + u * p2),
    )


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
