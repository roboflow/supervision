from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from math import hypot, isfinite
from sys import float_info
from typing import Protocol, cast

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


def _box_integer_product(value: int, promoted: float) -> float:
    """Restore NumPy promotion without rounding or wrapping an exact integer.

    Example:
        ```pycon
        >>> type(_box_integer_product(-1, np.uint8(0))).__name__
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

    for scalar in (np.int64, np.uint64):
        bounds = np.iinfo(scalar)
        if bounds.min <= value <= bounds.max:
            return cast(float, scalar(value))
    return value


def _midpoint(start: float, end: float) -> float:
    """Calculate the midpoint of two coordinates without wraparound or overflow.

    NumPy integers and narrow floating-point scalars (`float16`, `float32`)
    are unboxed to Python numbers. For mixed integers and floats, the integer
    is converted to the floating-point type before arithmetic. A NumPy
    `float64` operand produces a `float64` result unless either operand is
    `longdouble`, in which case both operands are promoted to `longdouble`.

    Example:
        ```pycon
        >>> import numpy as np
        >>> _midpoint(np.uint8(200), np.uint8(200))
        200.0

        ```
    """
    start = _unbox_coordinate(start)
    end = _unbox_coordinate(end)
    if not isinstance(start, (float, np.floating)) and not isinstance(
        end, (float, np.floating)
    ):
        return (start + end) / 2
    is_longdouble = isinstance(start, np.longdouble) or isinstance(end, np.longdouble)
    if is_longdouble:
        start = np.longdouble(start)
        end = np.longdouble(end)
    # Give a mixed integer the other operand's precision before NumPy inspects it.
    elif isinstance(start, int):
        start = np.float64(start) if isinstance(end, np.float64) else float(start)
    elif isinstance(end, int):
        end = np.float64(end) if isinstance(start, np.float64) else float(end)
    if not (np.isfinite(start) and np.isfinite(end)):
        return (start + end) / 2
    # Halving before adding avoids overflow when finite coordinates share a sign.
    same_sign = (
        # Both coordinates strictly positive.
        (start > 0 and end > 0)
        # Both coordinates strictly negative.
        or (start < 0 and end < 0)
    )
    if same_sign:
        finfo = np.finfo(np.longdouble) if is_longdouble else np.finfo(np.float64)
        two_tiny = 2 * finfo.tiny
        if abs(start) >= two_tiny and abs(end) >= two_tiny:
            return start / 2 + end / 2
    return (start + end) / 2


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


def _midpoint(start: float, end: float) -> float:
    """Average coordinates while avoiding wraparound or overflow of their sum.

    Converting a Python integer outside the floating-point range can still raise
    before addition. Preserve the usual NumPy scalar type when it can represent
    the result without overflow.

    Example:
        ```pycon
        >>> import numpy as np
        >>> float(_midpoint(np.uint8(200), np.uint8(200)))
        200.0

        ```
    """
    a = _unbox_coordinate(start)
    b = _unbox_coordinate(end)
    # Sum before dividing so subnormal midpoints stay exact; halve each operand
    # only when a finite sum overflows.
    with np.errstate(over="ignore"):
        total = a + b
    midpoint = total / 2
    if not np.isfinite(midpoint):
        # Python integers are finite even when NumPy cannot classify them.
        a_is_finite = isinstance(a, int) or np.isfinite(a)
        b_is_finite = isinstance(b, int) or np.isfinite(b)
        if a_is_finite and b_is_finite:
            midpoint = a / 2 + b / 2

    numpy_number = (np.integer, np.floating)
    if isinstance(start, numpy_number) or isinstance(end, numpy_number):
        # Ask NumPy which scalar type ordinary addition and division produce.
        # Probe division with zero to avoid redoing the potentially overflowing sum.
        dtype = np.result_type(start, end)
        if dtype.kind in "iuf":
            result_type = type(dtype.type(0) / 2)
            # Unbox narrow limits so the range comparison itself cannot overflow.
            # item() leaves a genuinely wider longdouble boxed.
            maximum = np.finfo(result_type).max.item()
            if not np.isfinite(midpoint) or abs(midpoint) <= maximum:
                return result_type(midpoint)
    return midpoint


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
                return _box_integer_product(result, promoted)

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
        """Create a rectangle from `(x_min, y_min, x_max, y_max)` coordinates."""
        x1, y1, x2, y2 = xyxy
        return cls(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    @property
    def top_left(self) -> Point:
        """Return the top-left corner as a :class:`~supervision.geometry.core.Point`."""
        return Point(x=self.x, y=self.y)

    @property
    def bottom_right(self) -> Point:
        """Return the bottom-right corner as a
        :class:`~supervision.geometry.core.Point`."""
        return Point(x=self.x + self.width, y=self.y + self.height)

    def pad(self, padding: int) -> Rect:
        """Return a rectangle expanded by `padding` pixels on every side."""
        x, y, width, height = self.x, self.y, self.width, self.height
        # Unsigned arithmetic can wrap as padding moves an edge past the dtype range.
        x = int(x) if isinstance(x, np.unsignedinteger) else x
        y = int(y) if isinstance(y, np.unsignedinteger) else y
        width = int(width) if isinstance(width, np.unsignedinteger) else width
        height = int(height) if isinstance(height, np.unsignedinteger) else height
        return Rect(
            x=x - padding,
            y=y - padding,
            width=width + 2 * padding,
            height=height + 2 * padding,
        )

    def as_xyxy_int_tuple(self) -> tuple[int, int, int, int]:
        """Return `(x_min, y_min, x_max, y_max)` coordinates as integers."""
        return (
            int(self.x),
            int(self.y),
            int(self.x + self.width),
            int(self.y + self.height),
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
