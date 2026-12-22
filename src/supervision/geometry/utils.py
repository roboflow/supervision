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
    origin = coords[0]
    with np.errstate(over="ignore"):
        local = coords - origin

    if not np.isfinite(local).all() and np.isfinite(coords).all():
        # Subtraction overflowed near opposite float64 extremes; scale each axis
        # independently before shifting so unequal spans are preserved.
        raw_scale = np.max(np.abs(coords), axis=0)
        safe_raw_scale = np.where(raw_scale > 0, raw_scale, 1.0)
        with np.errstate(under="ignore"):
            scaled_coords = coords / safe_raw_scale
        scaled_origin = scaled_coords[0]
        local = scaled_coords - scaled_origin
        local_center = _centroid_offset(local)
        # Back-scaling a subnormal axis may underflow before the final rounding.
        with np.errstate(under="ignore"):
            center = ((local_center + scaled_origin) * safe_raw_scale).round()
        return Point(x=center[0], y=center[1])

    local_scale = np.max(np.abs(local), axis=0)
    # Rescale extreme finite spans per axis so shoelace products neither
    # overflow nor underflow while keeping unequal axes accurate.
    extreme_axis = (local_scale > 1e100) | ((local_scale > 0) & (local_scale < 1e-100))
    if np.isfinite(local_scale).all() and np.any(extreme_axis):
        safe_scale = np.where(local_scale > 0, local_scale, 1.0)
        with np.errstate(under="ignore"):
            scaled_local = local / safe_scale
            local_center = _centroid_offset(scaled_local) * safe_scale
    else:
        local_center = _centroid_offset(local)
    center = (local_center + origin).round()

    return Point(x=center[0], y=center[1])


def _centroid_offset(local: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Compute the centroid of a polygon already shifted to a local origin.

    Args:
        local: Polygon vertices with shape `(n, 2)` shifted relative to an origin.

    Returns:
        The `(x, y)` centroid offset as a `float64` ndarray of shape `(2,)`.

    Example:
        ```pycon
        >>> import numpy as np
        >>> local = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
        >>> _centroid_offset(local)
        array([1., 1.])

        ```
    """
    shift_polygon = np.roll(local, -1, axis=0)
    signed_areas = (
        local[..., 0] * shift_polygon[..., 1] - local[..., 1] * shift_polygon[..., 0]
    ) / 2
    if signed_areas.sum() == 0:
        return np.asarray(np.mean(local, axis=0), dtype=np.float64)
    centroids = (local + shift_polygon) / 3.0
    return np.asarray(
        np.average(centroids, axis=0, weights=signed_areas), dtype=np.float64
    )
