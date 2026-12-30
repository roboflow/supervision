from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from math import hypot, isfinite
from sys import float_info
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt


class Position(Enum):
    """Enum representing the position of an anchor point."""

    CENTER = "CENTER"
    CENTER_LEFT = "CENTER_LEFT"
    CENTER_RIGHT = "CENTER_RIGHT"
    TOP_CENTER = "TOP_CENTER"
    TOP_LEFT = "TOP_LEFT"
    TOP_RIGHT = "TOP_RIGHT"
    BOTTOM_LEFT = "BOTTOM_LEFT"
    BOTTOM_CENTER = "BOTTOM_CENTER"
    BOTTOM_RIGHT = "BOTTOM_RIGHT"
    CENTER_OF_MASS = "CENTER_OF_MASS"

    @classmethod
    def list(cls) -> list[str]:
        """Return all position values in their definition order."""
        return [position.value for position in cls]


@dataclass
class Point:
    """Represents a point in 2D space.

    Attributes:
        x: The x-coordinate of the point.
        y: The y-coordinate of the point.

    Example:
        ```pycon
        >>> from supervision.geometry.core import Point
        >>> point = Point(x=10.0, y=20.0)
        >>> point.as_xy_int_tuple()
        (10, 20)
        >>> point.as_xy_float_tuple()
        (10.0, 20.0)

        ```
    """

    x: float
    y: float

    def as_xy_int_tuple(self) -> tuple[int, int]:
        """Returns the point as a tuple of integers.

        Returns:
            The point as (x, y) integers.
        """
        return int(self.x), int(self.y)

    def as_xy_float_tuple(self) -> tuple[float, float]:
        """Returns the point as a tuple of floats.

        Returns:
            The point as (x, y) floats.
        """
        return self.x, self.y


def _unbox_coordinate(value: float) -> float:
    """Unbox NumPy integers and narrow floating-point scalars to Python numbers.

    Float64 and wider floats, booleans, and temporal scalars are left intact.

    Example:
        ```pycon
        >>> import numpy as np
        >>> type(_unbox_coordinate(np.int16(300))).__name__
        'int'

        ```
    """
    # Exclude timedelta64 explicitly because it subclasses np.integer.
    if isinstance(value, np.timedelta64):
        return value
    if isinstance(value, np.integer):
        return int(value)
    # Keep NumPy arithmetic for double precision and wider input types.
    if isinstance(value, np.floating) and value.dtype.itemsize < 8:
        return float(value)
    return value


def _cross_product(
    start_x: float, start_y: float, end_x: float, end_y: float, x: float, y: float
) -> float:
    """Evaluate the determinant in the arithmetic of the supplied coordinates.

    Example:
        ```pycon
        >>> _cross_product(0, 0, 2, 0, 0, 3)
        6

        ```
    """
    dx_vector = end_x - start_x
    dy_vector = end_y - start_y
    dx_point = x - start_x
    dy_point = y - start_y
    return (dx_vector * dy_point) - (dy_vector * dx_point)


def _box_exact_integer(
    value: int,
    promoted: float,
    wider: tuple[type[np.integer[Any]], ...] = (np.int64, np.uint64),
) -> float:
    """Restore NumPy promotion without rounding or wrapping an exact integer.

    A value that the type of `promoted` cannot hold takes the first of the `wider`
    types that can, or stays a Python integer.

    Example:
        ```pycon
        >>> type(_box_exact_integer(-1, np.uint8(0))).__name__
        'int64'

        ```
    """
    if isinstance(promoted, np.integer):
        bounds = np.iinfo(promoted.dtype)
        if bounds.min <= value <= bounds.max:
            return cast(float, type(promoted)(value))
    # Mixed signed and unsigned integers can promote to an inexact float64.
    elif abs(value) <= float_info.max and float(value) == value:
        return type(promoted)(value)

    for scalar in wider:
        bounds = np.iinfo(scalar)
        if bounds.min <= value <= bounds.max:
            return cast(float, scalar(value))
    return value


def _is_integer_scalar(value: object) -> bool:
    """Tell whether a value is an integer scalar, including booleans.

    Example:
        ```pycon
        >>> import numpy as np
        >>> [_is_integer_scalar(value) for value in (np.uint8(3), np.True_, 3.0)]
        [True, True, False]

        ```
    """
    # NumPy counts durations as signed integers, but they have no integer range.
    return isinstance(value, (int, np.integer, np.bool_)) and not isinstance(
        value, np.timedelta64
    )


def _recover_overflow(result: float, wide: float) -> float:
    """Replace a result that overflowed by the same value from wider arithmetic.

    Args:
        result: Infinite or NaN result, which decides the type.
        wide: The value computed without overflow. It is infinite or NaN itself when
            an operand is.

    Returns:
        `wide` in the type of `result`, or as `float64` when that type cannot hold it.
        `result` itself when `wide` is not finite either.

    Example:
        ```pycon
        >>> import numpy as np
        >>> float(_recover_overflow(np.float16(np.inf), 49152.0))
        49152.0

        ```
    """
    if not np.isfinite(wide):
        return result
    with np.errstate(over="ignore"):
        rounded = type(result)(wide)
    return rounded if np.isfinite(rounded) else np.float64(wide)


def _midpoint(start: float, end: float) -> float:
    """Calculate `(start + end) / 2`, unless the sum wraps, overflows or raises.

    A wrong midpoint is replaced by the exact one, in the type of the wrong one or as
    `float64` when that type cannot hold it. The midpoint of an array is returned as
    NumPy computes it under the caller's error settings.

    Example:
        ```pycon
        >>> import numpy as np
        >>> float(_midpoint(np.uint8(200), np.uint8(200)))
        200.0

        ```
    """
    # Arrays keep the caller's NumPy error settings. NumPy turns zero-dimensional
    # arrays into scalars, so check the operands.
    if isinstance(start, np.ndarray) or isinstance(end, np.ndarray):
        return (start + end) / 2
    is_integer = _is_integer_scalar(start) and _is_integer_scalar(end)
    try:
        with np.errstate(over="ignore"):
            midpoint = (start + end) / 2
    except OverflowError:
        if not is_integer:
            raise
        # NumPy 2 rejects a Python integer outside the range of the other type.
        midpoint = np.float64(np.inf)
    if is_integer:
        exact = (int(start) + int(end)) / 2
        return midpoint if midpoint == exact else np.float64(exact)
    if isinstance(midpoint, (float, np.floating)) and not np.isfinite(midpoint):
        with np.errstate(all="ignore"):
            # Halving before adding keeps the sum of two large coordinates finite.
            halves = _unbox_coordinate(start) / 2 + _unbox_coordinate(end) / 2
        return _recover_overflow(midpoint, halves)
    return midpoint


def _add_padding(value: float, padding: float, sides: int) -> float:
    """Calculate `value + sides * padding`, unless it wraps, overflows or raises.

    A wrong integer result is replaced by the exact one, in the type of the wrong one
    when it fits, otherwise as `int64`, or as a Python integer beyond that range.
    With an array operand the result is returned as NumPy computes it. That overflow,
    and one of a scalar that no wider type can hold, follows the caller's NumPy error
    settings.

    Args:
        value: One field of a rectangle.
        padding: Padding of one side.
        sides: `-1` for an origin, which moves back, or `2` for an extent.

    Returns:
        The padded value.

    Example:
        ```pycon
        >>> import numpy as np
        >>> int(_add_padding(np.uint8(3), np.uint8(10), sides=-1))
        -7

        ```
    """
    # NumPy turns zero-dimensional arrays into scalars, so check the operands.
    if isinstance(value, np.ndarray) or isinstance(padding, np.ndarray):
        return value - padding if sides < 0 else value + sides * padding
    is_integer = _is_integer_scalar(value) and _is_integer_scalar(padding)
    try:
        with np.errstate(over="ignore"):
            # Unsigned padding cannot be negated, so an origin subtracts it.
            scaled = padding if sides < 0 else sides * padding
            padded = value - scaled if sides < 0 else value + scaled
    except OverflowError:
        if not is_integer:
            # A doubled Python integer can be too large to coerce even when
            # applying each side separately leaves a finite floating-point extent.
            if (
                # Only a twice-applied integer has a narrower one-side term.
                sides == 2
                and isinstance(padding, int)
                # The mixed scalar operation is where NumPy coerces the doubled term.
                and isinstance(value, (float, np.floating))
            ):
                with np.errstate(over="ignore"):
                    recovered = (value + padding) + padding
                # Preserve the original conversion failure if recovery cannot fit.
                if np.isfinite(recovered):
                    return recovered
            raise
        # NumPy 2 rejects a Python integer outside the range of the other type.
        padded = 0 * value + 0 * padding
    if is_integer:
        exact = int(value) + sides * int(padding)
        # Some 64-bit types add up to a float, which is right when correctly rounded.
        is_float = isinstance(padded, (float, np.floating))
        if padded == (float(exact) if is_float else exact):
            return padded
        return _box_exact_integer(exact, padded, wider=(np.int64,))
    if _is_integer_scalar(scaled) and int(scaled) != abs(sides) * int(padding):
        # The doubled padding wrapped. Adding its exact value once rounds only once,
        # and adding each side in NumPy arithmetic gives the promoted type.
        with np.errstate(over="ignore"):
            promoted = type(value + padding + padding)
            padded = promoted(_unbox_coordinate(value) + sides * int(padding))
    if isinstance(padded, (float, np.floating)) and not np.isfinite(padded):
        wide_value = _unbox_coordinate(value)
        wide_padding = _unbox_coordinate(padding)
        # The first sum already reported an invalid operand.
        with np.errstate(invalid="ignore"):
            # A doubled floating-point term can overflow before it cancels the value.
            if (
                # Only a twice-applied floating-point term can use this retry.
                sides == 2
                and isinstance(scaled, (float, np.floating))
                # Finite terms retain the original arithmetic and rounding.
                and not np.isfinite(scaled)
            ):
                with np.errstate(over="ignore"):
                    recovered = (wide_value + wide_padding) + wide_padding
                # A non-finite intermediate still needs the regular overflow policy.
                if np.isfinite(recovered):
                    return _recover_overflow(padded, recovered)
            wide = wide_value + sides * wide_padding
        return _recover_overflow(padded, wide)
    return padded


def _rect_extent(near: float, far: float) -> float:
    """Subtract integer rectangle corners exactly, preserving their type when it fits.

    Example:
        ```pycon
        >>> import numpy as np
        >>> int(_rect_extent(np.int8(-100), np.int8(100)))
        200

        ```
    """
    if _is_integer_scalar(near) and _is_integer_scalar(far):
        # Moving the far corner back by the near one is what padding does to an origin.
        extent = _add_padding(far, near, sides=-1)
        if not isinstance(extent, np.floating):
            return extent
        exact = int(far) - int(near)
        # Keep float promotion only when both the extent and the reconstructed edge fit.
        if float(extent) == exact and float(near + extent) == int(far):
            return extent
        return _box_exact_integer(exact, np.int64(0), wider=())
    return far - near


def _rect_far_edge(origin: float, extent: float) -> float:
    """Add integer rectangle fields exactly, preserving their type when it fits.

    Example:
        ```pycon
        >>> int(_rect_far_edge(np.uint8(249), np.uint8(12)))
        261

        ```
    """
    if not isinstance(origin, np.integer) and not isinstance(extent, np.integer):
        return origin + extent
    start, size = _unbox_coordinate(origin), _unbox_coordinate(extent)
    if not isinstance(start, int) or not isinstance(size, int):
        return origin + extent

    exact = start + size
    try:
        # Use the scalar operation only to identify the promoted type.
        with np.errstate(over="ignore"):
            promoted = origin + extent
    except OverflowError:
        # Use zero NumPy scalars without constructing a Python integer subclass.
        origin_zero = origin.dtype.type(0) if isinstance(origin, np.integer) else 0
        extent_zero = extent.dtype.type(0) if isinstance(extent, np.integer) else 0
        promoted = origin_zero + extent_zero
    if isinstance(promoted, np.generic):
        return _box_exact_integer(exact, promoted)
    return exact


def _is_integral(value: float) -> bool:
    """Check that a float or NumPy longdouble is finite with no fractional part.

    Example:
        ```pycon
        >>> import numpy as np
        >>> _is_integral(np.longdouble(2)), _is_integral(2.5), _is_integral(np.inf)
        (True, False, False)

        ```
    """
    return bool(np.isfinite(value) and value == np.floor(value))


def _coordinate_delta(end: float, start: float) -> float:
    """Subtract unboxed coordinates before rounding mixed integral values.

    Example:
        ```pycon
        >>> import numpy as np
        >>> _coordinate_delta(np.uint16(100), np.uint16(400))
        -300

        ```
    """
    if isinstance(end, np.generic):
        end = end.item()
    if isinstance(start, np.generic):
        start = start.item()
    # item() leaves longdouble boxed. Subtract integral values exactly before
    # converting back to the original floating type to preserve unit steps.
    float_types = (float, np.longdouble)
    try:
        # np.longdouble.is_integer needs NumPy 1.22, so test integrality directly.
        if type(end) is int and type(start) in float_types and _is_integral(start):
            return type(start)(end - int(start))
        if type(start) is int and type(end) in float_types and _is_integral(end):
            return type(end)(int(end) - start)
    except OverflowError:
        # Opposite extremes can subtract to infinity in floating-point arithmetic.
        pass
    return end - start


@dataclass
class Vector:
    """Represents a vector in 2D space, defined by a start and an end point.

    Attributes:
        start: The starting point of the vector.
        end: The end point of the vector.

    Example:
        ```pycon
        >>> from supervision.geometry.core import Point, Vector
        >>> start_point = Point(x=0.0, y=0.0)
        >>> end_point = Point(x=3.0, y=4.0)
        >>> vector = Vector(start=start_point, end=end_point)
        >>> vector.magnitude
        5.0
        >>> vector.center
        Point(x=1.5, y=2.0)

        ```
    """

    start: Point
    end: Point

    @property
    def magnitude(self) -> float:
        """Calculate the vector length, preserving small integral displacements.

        Returns:
            The magnitude of the vector.
        """
        dx = _coordinate_delta(self.end.x, self.start.x)
        dy = _coordinate_delta(self.end.y, self.start.y)
        return hypot(dx, dy)

    @property
    def center(self) -> Point:
        """Calculate the center point of the vector.

        Returns:
            The center point of the vector.
        """
        return Point(
            x=_midpoint(self.start.x, self.end.x),
            y=_midpoint(self.start.y, self.end.y),
        )

    def cross_product(self, point: Point) -> float:
        """Calculate the 2D cross product (also known as the vector product or outer
        product) of the vector and a point, treated as vectors in 2D space.

        Args:
            point: The point to be evaluated, treated as the endpoint of a
                vector originating from the 'start' of the main vector.

        Returns:
            The scalar value of the cross product. It is positive if 'point'
                lies to the left of the vector (when moving from 'start' to 'end'),
                negative if it lies to the right, and 0 if it is collinear with the
                vector. Python coordinates produce an int or float. NumPy scalars
                retain their promoted type when possible. Integer results that
                would lose precision widen to NumPy int64, then uint64, then
                Python int. Narrow floats widen to float64 if the computed
                finite value exceeds their range or would round to zero.
                This protects the final cast only. Earlier subtraction or
                multiplication can still lose precision.

        Example:
            For a vector from ``start`` to ``end``, the cross product is positive
            for a point to its left, negative for a point to its right, and zero
            for a point on the same line.

            ```pycon
            >>> from supervision.geometry.core import Point, Vector
            >>> start = Point(x=10.0, y=10.0)
            >>> end = Point(x=12.0, y=10.0)
            >>> vector = Vector(start=start, end=end)
            >>> vector.cross_product(Point(x=11.0, y=11.0))
            2.0
            >>> vector.cross_product(Point(x=11.0, y=9.0))
            -2.0
            >>> vector.cross_product(Point(x=11.0, y=10.0))
            0.0

            ```
        """
        coords = (self.start.x, self.start.y, self.end.x, self.end.y, point.x, point.y)
        if not any(isinstance(v, np.generic) for v in coords):
            return _cross_product(*coords)

        result = _cross_product(*map(_unbox_coordinate, coords))
        # float64 and wider inputs keep NumPy's own warning and error settings.
        if isinstance(result, np.floating):
            return result
        # Replay non-finite results under the caller's NumPy error settings.
        try:
            if isinstance(result, float) and not isfinite(result):
                promoted = _cross_product(*coords)
            else:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    promoted = _cross_product(*coords)
        except OverflowError:
            # NumPy 2 can reject a Python integer before doing the arithmetic.
            promoted = _cross_product(*(type(v)(0) for v in coords))

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # Fraction and other non-NumPy results have no scalar type to restore.
            if not isinstance(promoted, np.generic):
                return result
            if isinstance(result, int):
                return _box_exact_integer(result, promoted)

            narrowed = cast(float, type(promoted)(result))
            # A value just above the maximum can round back to a finite scalar.
            max_value = float(np.finfo(promoted.dtype).max)
            overflow = isfinite(result) and abs(result) > max_value
            lost_nonzero = narrowed == 0 and result != 0
            if overflow or lost_nonzero:
                return cast(float, np.float64(result))
            return narrowed


@dataclass
class Rect:
    """Represents a rectangle in 2D space.

    Attributes:
        x: The x-coordinate of the top-left corner of the rectangle.
        y: The y-coordinate of the top-left corner of the rectangle.
        width: The width of the rectangle.
        height: The height of the rectangle.

    Example:
        ```pycon
        >>> from supervision.geometry.core import Rect
        >>> rect = Rect(x=10.0, y=20.0, width=30.0, height=40.0)
        >>> rect.top_left
        Point(x=10.0, y=20.0)
        >>> rect.bottom_right
        Point(x=40.0, y=60.0)
        >>> rect.as_xyxy_int_tuple()
        (10, 20, 40, 60)

        ```
    """

    x: float
    y: float
    width: float
    height: float

    @classmethod
    def from_xyxy(cls, xyxy: tuple[float, float, float, float]) -> Rect:
        """Create a rectangle from `(x_min, y_min, x_max, y_max)` coordinates.

        An integer width or height that requires a wider type is an `int64` or
        a Python integer. Mixed integer corners retain a promoted float only when
        it preserves both the exact extent and the far corner.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision.geometry.core import Rect
            >>> corners = np.array([-100, 0, 100, 10], dtype=np.int8)
            >>> Rect.from_xyxy(corners).as_xyxy_int_tuple()
            (-100, 0, 100, 10)

            ```
        """
        x1, y1, x2, y2 = xyxy
        return cls(
            x=x1,
            y=y1,
            width=_rect_extent(x1, x2),
            height=_rect_extent(y1, y2),
        )

    @property
    def top_left(self) -> Point:
        """Return the top-left corner as a :class:`~supervision.geometry.core.Point`."""
        return Point(x=self.x, y=self.y)

    @property
    def bottom_right(self) -> Point:
        """Return the bottom-right corner as a
        :class:`~supervision.geometry.core.Point`."""
        return Point(
            x=_rect_far_edge(self.x, self.width),
            y=_rect_far_edge(self.y, self.height),
        )

    def pad(self, padding: int) -> Rect:
        """Return a rectangle expanded by `padding` pixels on every side.

        Each value has the type of `x - padding` or `width + 2 * padding`. An integer
        that this type cannot hold is an `int64`, or a Python integer beyond that
        range, and a floating-point value too large for it is a `float64`. Arrays
        follow NumPy's own arithmetic.
        """
        return Rect(
            x=_add_padding(self.x, padding, sides=-1),
            y=_add_padding(self.y, padding, sides=-1),
            width=_add_padding(self.width, padding, sides=2),
            height=_add_padding(self.height, padding, sides=2),
        )

    def as_xyxy_int_tuple(self) -> tuple[int, int, int, int]:
        """Return `(x_min, y_min, x_max, y_max)` coordinates as integers."""
        return (
            int(self.x),
            int(self.y),
            int(_rect_far_edge(self.x, self.width)),
            int(_rect_far_edge(self.y, self.height)),
        )


class CoordinatesTransformation(Protocol):
    """Map points between a reference frame and the current frame.

    Zones and lines are defined in the coordinates of a reference frame, the
    "absolute" frame.
    :meth:`~supervision.geometry.core.CoordinatesTransformation.rel_to_abs` maps
    current-frame points into it, and
    :meth:`~supervision.geometry.core.CoordinatesTransformation.abs_to_rel` maps
    them back. Any object with these two methods satisfies the protocol.

    Example:
        ```pycon
        >>> import numpy as np
        >>> class Shift:
        ...     def abs_to_rel(self, points): return points + [100, 0]
        ...     def rel_to_abs(self, points): return points - [100, 0]
        >>> Shift().rel_to_abs(np.array([[150.0, 50.0]]))
        array([[50., 50.]])

        ```
    """

    def abs_to_rel(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map points from reference-frame to current-frame coordinates.

        Args:
            points: Points of shape `(N, 2)` in reference-frame coordinates.

        Returns:
            Points of shape `(N, 2)` in current-frame coordinates.
        """
        ...

    def rel_to_abs(self, points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Map points from current-frame to reference-frame coordinates.

        Args:
            points: Points of shape `(N, 2)` in current-frame coordinates.

        Returns:
            Points of shape `(N, 2)` in reference-frame coordinates.
        """
        ...


def _transform_points(
    points: npt.NDArray[np.number],
    transform: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """Apply a transform method to `(..., 2)` points via `(N, 2)`, checking shape."""
    flat_points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    mapped = np.asarray(transform(flat_points), dtype=np.float64)
    if mapped.shape != flat_points.shape:
        raise ValueError(
            f"coord_transform must return points of shape {flat_points.shape}; "
            f"got {mapped.shape}."
        )
    return mapped.reshape(np.shape(points))
