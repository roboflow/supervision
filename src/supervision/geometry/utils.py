from fractions import Fraction

import numpy as np
import numpy.typing as npt

from supervision.geometry.core import Point


def get_polygon_center(polygon: npt.NDArray[np.number]) -> Point:
    """Calculate the center of a polygon. The center is calculated as the center of the
    solid figure formed by the points of the polygon.

    Args:
        polygon: A 2-dimensional numpy ndarray representing the vertices of the
            polygon.

    Returns:
        The center of the polygon, represented as a Point object with x and y
            attributes.

    Raises:
        ValueError: If the polygon has no vertices.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> polygon = np.array([[0, 0], [0, 2], [2, 2], [2, 0]])
        >>> center = sv.get_polygon_center(polygon=polygon)
        >>> float(center.x)
        1.0
        >>> float(center.y)
        1.0

        ```
    """

    # This is one of the 3 candidate algorithms considered for centroid calculation.
    # For a more detailed discussion, see PR #1084 and commit eb33176

    if len(polygon) == 0:
        raise ValueError("Polygon must have at least one vertex.")

    coords = polygon.astype(np.float64, copy=False)
    if not np.isfinite(coords).all():
        center = _float_polygon_center(coords)
    # At this magnitude float64 loses half-unit resolution, even without overflow.
    elif np.max(np.abs(coords)) >= 2**52:
        center = _exact_polygon_center(coords)
    else:
        try:
            with np.errstate(over="raise", under="raise"):
                center = _float_polygon_center(coords)
        except FloatingPointError:
            # float64 cannot hold the intermediate sums of this polygon.
            center = _exact_polygon_center(coords)

    return Point(x=center[0], y=center[1])


def _float_polygon_center(
    coords: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute the rounded centroid in float64, shifted to the first vertex.

    Args:
        coords: Polygon vertices with shape `(n, 2)`.

    Returns:
        The rounded centroid or, for zero signed area, the mean of the vertices.

    Example:
        ```pycon
        >>> import numpy as np
        >>> square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        >>> _float_polygon_center(square)
        array([1., 1.])

        ```
    """
    origin = coords[0]
    local = coords - origin
    shift_polygon = np.roll(local, -1, axis=0)
    signed_areas = (
        local[..., 0] * shift_polygon[..., 1] - local[..., 1] * shift_polygon[..., 0]
    ) / 2
    if signed_areas.sum() == 0:
        return np.asarray((np.mean(local, axis=0) + origin).round(), dtype=np.float64)
    centroids = (local + shift_polygon) / 3.0
    center = np.average(centroids, axis=0, weights=signed_areas) + origin
    return np.asarray(center.round(), dtype=np.float64)


def _exact_polygon_center(coords: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Round the exact centroid before converting it to float64.

    Args:
        coords: Finite polygon vertices before shifting, with shape `(n, 2)`.

    Returns:
        The rounded centroid or, for zero signed area, the rounded vertex mean.

    Example:
        ```pycon
        >>> import numpy as np
        >>> triangle = np.array([[0.0, 0.0], [3e200, 0.0], [0.0, 3e200]])
        >>> _exact_polygon_center(triangle)
        array([1.e+200, 1.e+200])

        ```
    """
    vertices = [(Fraction(x), Fraction(y)) for x, y in coords[:, :2].tolist()]
    twice_area = moment_x = moment_y = Fraction()
    # Start with the closing edge so every vertex contributes exactly once.
    x0, y0 = vertices[-1]
    for x1, y1 in vertices:
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        moment_x += (x0 + x1) * cross
        moment_y += (y0 + y1) * cross
        x0, y0 = x1, y1

    if twice_area:
        center_x = moment_x / (3 * twice_area)
        center_y = moment_y / (3 * twice_area)
    else:
        center_x = sum((x for x, _ in vertices), Fraction()) / len(vertices)
        center_y = sum((y for _, y in vertices), Fraction()) / len(vertices)

    center = np.empty(2, dtype=np.float64)
    for axis, value in enumerate((center_x, center_y)):
        try:
            center[axis] = float(round(value))
        except OverflowError:
            # Crossing edges can place the signed centroid outside the float64 range.
            center[axis] = np.inf if value > 0 else -np.inf
    return center
