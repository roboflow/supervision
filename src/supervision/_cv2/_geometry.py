"""Private polygon geometry fallbacks."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def _as_points(contour: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    """Normalize an OpenCV contour to an ``(N, 2)`` float64 array."""
    points = np.asarray(contour)
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if points.ndim not in (2, 3) or points.shape[-1] != 2:
        raise ValueError("Contours must have shape (N, 2) or (N, 1, 2)")
    return points.reshape(-1, 2).astype(np.float64, copy=False)


def _farthest_from_segment(
    xs: list[float], ys: list[float], start: int, end: int, count: int
) -> tuple[float, int, float]:
    """Find the contour point farthest from the finite segment ``start`` to ``end``.

    Points strictly between ``start`` and ``end`` (wrapping at ``count``) are
    scanned. Distances stay in OpenCV's division-free scaled domain, so every
    value is the squared distance multiplied by the returned scale; callers
    compare the maximum with ``epsilon**2 * scale``.

    Args:
        xs: X coordinates of the contour points.
        ys: Y coordinates of the contour points.
        start: Index of the segment's first point.
        end: Index of the segment's last point.
        count: Number of contour points, used for index wrap-around.

    Returns:
        The scaled maximum distance, the index of the farthest point (``start``
        when no point lies between the ends), and the scale.
    """
    start_x, start_y = xs[start], ys[start]
    end_x, end_y = xs[end], ys[end]
    segment_x, segment_y = end_x - start_x, end_y - start_y
    length_squared = segment_x * segment_x + segment_y * segment_y
    # OpenCV asserts that a slice never has equal ends; keep a plain point
    # distance with unit scale so a broken invariant cannot divide by zero.
    scale = length_squared if length_squared > 0.0 else 1.0
    maximum = 0.0
    split = start
    position = (start + 1) % count
    while position != end:
        offset_x = xs[position] - start_x
        offset_y = ys[position] - start_y
        # A negative or too-long projection means the nearest point of the
        # segment is an end point, not the infinite line through the segment.
        projection = offset_x * segment_x + offset_y * segment_y
        if length_squared == 0.0 or projection < 0.0:
            distance = (offset_x * offset_x + offset_y * offset_y) * scale
        elif projection > length_squared:
            beyond_x = xs[position] - end_x
            beyond_y = ys[position] - end_y
            distance = (beyond_x * beyond_x + beyond_y * beyond_y) * length_squared
        else:
            cross = offset_x * segment_y - offset_y * segment_x
            distance = cross * cross
        if distance > maximum:
            maximum = distance
            split = position
        position = (position + 1) % count
    return maximum, split, scale


def _contour_area(contour: npt.NDArray[Any], oriented: bool = False) -> float:
    """Compute a contour's signed or absolute shoelace area.

    The sum follows `cv2.contourArea` term by term, so the result is bit-identical:
    integer points are read as float32, as OpenCV does, each term is
    `prev.x * y - prev.y * x` in float64 starting from the last point, and the terms
    are added left to right (`np.cumsum`, not the pairwise `np.sum`).
    """
    raw = np.asarray(contour)
    if np.issubdtype(raw.dtype, np.integer):
        raw = raw.astype(np.float32)
    points = _as_points(raw)
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    previous_x = np.roll(x, 1)
    previous_y = np.roll(y, 1)
    terms = previous_x * y - previous_y * x
    area = float(np.cumsum(terms)[-1]) * 0.5
    return area if oriented else abs(area)


def _simplify_slices(
    points: npt.NDArray[np.float64], epsilon_squared: float, closed: bool
) -> npt.NDArray[np.float64]:
    """Run OpenCV's stack-based Douglas-Peucker slice traversal."""
    count = len(points)
    stack: list[tuple[int, int]] = []
    output: list[npt.NDArray[np.float64]] = []
    # Plain Python floats keep the per-point inner loop out of NumPy indexing.
    xs = points[:, 0].tolist()
    ys = points[:, 1].tolist()
    # OpenCV seeds an explicitly closed contour with three passes, but an open
    # one that only closes because its first and last points match with one.
    seed_iterations = 3 if closed else 1

    if closed or np.array_equal(points[0], points[-1]):
        closed = True
        position = 0
        right_start = 0
        start_point = points[0]
        within_epsilon = False
        for _ in range(seed_iterations):
            position = (position + right_start) % count
            start_point = points[position]
            maximum_distance = 0.0
            right_start = 0
            for offset in range(1, count):
                point = points[(position + offset) % count]
                difference = point - start_point
                distance = float(np.dot(difference, difference))
                if distance > maximum_distance:
                    maximum_distance = distance
                    right_start = offset
            within_epsilon = maximum_distance <= epsilon_squared

        if within_epsilon:
            output.append(start_point)
        else:
            split = (position + right_start) % count
            stack.extend(((split, position), (position, split)))
    else:
        stack.append((0, count - 1))

    while stack:
        start, end = stack.pop()
        maximum_distance, split, scale = _farthest_from_segment(
            xs, ys, start, end, count
        )

        # No point between the ends gives a maximum of 0.0, always within epsilon.
        if maximum_distance <= epsilon_squared * scale:
            output.append(points[start])
        else:
            stack.extend(((split, end), (start, split)))

    if not closed:
        output.append(points[-1])
    return np.asarray(output, dtype=np.float64)


def _cleanup_approximation(
    points: npt.NDArray[np.float64], epsilon_squared: float, closed: bool
) -> npt.NDArray[np.float64]:
    """Remove OpenCV's final near-collinear points from an approximation."""
    count = len(points)
    if count <= 2:
        return points

    destination = points.copy()
    new_count = count
    position = count - 1 if closed else 0
    start_point = destination[position]
    position = (position + 1) % count
    write_position = position
    point = destination[position]
    position = (position + 1) % count
    index = 0 if closed else 1
    stop = count if closed else count - 1

    while index < stop and new_count > 2:
        end_point = destination[position]
        position = (position + 1) % count
        segment = end_point - start_point
        offset = point - start_point
        distance = abs(float(offset[0] * segment[1] - offset[1] * segment[0]))
        inner_product = float(np.dot(offset, end_point - point))
        # Whether the middle `point` can be dropped: it is nearly collinear with its
        # neighbours `start_point` and `end_point`, as in OpenCV's final cleanup.
        removable = (
            # Close to the line through the neighbours. Both sides are scaled by the
            # squared segment length, so no division or square root is needed.
            distance * distance
            <= 0.5 * epsilon_squared * float(np.dot(segment, segment))
            # The neighbours differ in both x and y, so the middle point of a
            # horizontal or vertical stretch is kept.
            and segment[0] != 0
            and segment[1] != 0
            # The two steps differ in direction by at most a right angle, so a spike
            # that doubles back along the line is kept.
            and inner_product >= 0
        )
        if removable:
            new_count -= 1
            destination[write_position] = end_point
            start_point = end_point
            write_position = (write_position + 1) % count
            point = destination[position]
            position = (position + 1) % count
            index += 2
            continue

        destination[write_position] = point
        start_point = point
        write_position = (write_position + 1) % count
        point = end_point
        index += 1

    if not closed:
        destination[write_position] = point
    return np.asarray(destination[:new_count], dtype=np.float64)


def _approx_poly_dp(
    curve: npt.NDArray[Any], epsilon: float, closed: bool
) -> npt.NDArray[Any]:
    """Approximate a contour with the supported OpenCV polygon contract.

    Parameter names mirror `cv2.approxPolyDP(curve, epsilon, closed)` so keyword calls
    bind on both backends; keep them when editing.
    """
    # Written as a negated range so NaN fails it too; OpenCV rejects the same set.
    if not 0 <= epsilon < 1e30:
        raise ValueError("epsilon must be non-negative and below 1e30")
    points = _as_points(curve)
    if len(points) == 0:
        dtype = np.asarray(curve).dtype
        return np.empty((0, 1, 2), dtype=dtype)

    epsilon_squared = float(epsilon) ** 2
    simplified = _simplify_slices(points, epsilon_squared, closed)
    simplified = _cleanup_approximation(simplified, epsilon_squared, closed)

    dtype = np.asarray(curve).dtype
    return simplified.astype(dtype, copy=False).reshape(-1, 1, 2)


def _cross(edge: npt.NDArray[np.float64], point: npt.NDArray[np.float64]) -> float:
    """Return the two-dimensional cross product of two vectors."""
    return float(edge[0] * point[1] - edge[1] * point[0])


def _strictly_inside_convex(
    points: npt.NDArray[np.float64], polygon: npt.NDArray[np.float64]
) -> bool:
    """Check whether every point lies strictly inside a convex polygon."""
    signed_area = _contour_area(polygon, oriented=True)
    if signed_area == 0:
        return False
    orientation = 1.0 if signed_area > 0 else -1.0
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = end - start
        if np.all(edge == 0):
            continue
        offsets = points - start
        cross = edge[0] * offsets[:, 1] - edge[1] * offsets[:, 0]
        if not np.all(orientation * cross > 0):
            return False
    return True


def _intersect_convex_convex(
    p1: npt.NDArray[Any],
    p2: npt.NDArray[Any],
    handleNested: bool = True,
) -> tuple[float, npt.NDArray[Any]]:
    """Clip two convex polygons and return their intersection area and vertices.

    Parameter names mirror `cv2.intersectConvexConvex(p1, p2, handleNested=...)` so
    keyword calls bind on both backends; keep them when editing.
    """
    subject = _as_points(p1)
    clip = _as_points(p2)
    output = subject
    if len(subject) < 3 or len(clip) < 3:
        return 0.0, np.empty((0, 1, 2), dtype=np.float32)

    # With nesting disabled, a polygon wholly inside the other has no intersection.
    # Boundary contact is an intersection even when strict nesting is disabled.
    if not handleNested and (
        # Either polygon lies strictly inside the other, with no vertex or edge on
        # the other's boundary; the helper is run in both directions because
        # containment is not symmetric.
        _strictly_inside_convex(subject, clip) or _strictly_inside_convex(clip, subject)
    ):
        dtype = np.asarray(p1).dtype
        result_dtype = dtype if np.issubdtype(dtype, np.floating) else np.float32
        return 0.0, np.empty((0, 1, 2), dtype=result_dtype)

    orientation = 1.0 if _contour_area(clip, oriented=True) >= 0 else -1.0
    for index, clip_start in enumerate(clip):
        clip_end = clip[(index + 1) % len(clip)]
        edge = clip_end - clip_start
        input_points = output
        if len(input_points) == 0:
            break
        output_points: list[npt.NDArray[np.float64]] = []
        previous = input_points[-1]
        previous_inside = orientation * _cross(edge, previous - clip_start) >= 0
        for current in input_points:
            current_inside = orientation * _cross(edge, current - clip_start) >= 0
            if current_inside != previous_inside:
                direction = current - previous
                denominator = _cross(edge, direction)
                if denominator != 0:
                    factor = _cross(edge, clip_start - previous) / denominator
                    output_points.append(previous + factor * direction)
            if current_inside:
                output_points.append(current)
            previous = current
            previous_inside = current_inside
        output = np.asarray(output_points, dtype=np.float64)

    if len(output) == 0:
        dtype = np.asarray(p1).dtype
        result_dtype = dtype if np.issubdtype(dtype, np.floating) else np.float32
        return 0.0, np.empty((0, 1, 2), dtype=result_dtype)

    output = output[np.r_[True, np.any(np.diff(output, axis=0) != 0, axis=1)]]
    if len(output) > 1 and np.array_equal(output[0], output[-1]):
        output = output[:-1]
    area = _contour_area(output)
    dtype = np.asarray(p1).dtype
    result_dtype = dtype if np.issubdtype(dtype, np.floating) else np.float32
    return area, output.astype(result_dtype, copy=False).reshape(-1, 1, 2)
