import math
import warnings
from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from fractions import Fraction
from functools import lru_cache
from itertools import islice
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.core import Detections
from supervision.detection.zones._track_ids import _first_confirmed_rows, _integral_keys
from supervision.draw.color import Color
from supervision.draw.primitives import (
    _draw_antialiased,
    _map_to_drawing_coordinates,
    draw_rectangle,
    draw_text,
)
from supervision.geometry.core import (
    CoordinatesTransformation,
    Point,
    Position,
    Rect,
    Vector,
    _coordinate_delta,
    _transform_points,
)
from supervision.image.conversion import _ensure_cv2_drawable_scene
from supervision.image.ops import _overlay_image
from supervision.utils.internal import SupervisionWarnings

TEXT_MARGIN = 10


def cross_product(
    anchors: npt.NDArray[np.number], vector: Vector
) -> npt.NDArray[np.number]:
    """Get signed z-component of cross product (2-D determinant) per anchor.

    Replaces the deprecated `np.cross` 2-D path (NumPy 2.0) with an explicit
    determinant: ``a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]``.

    Args:
        anchors: Array of anchors of shape (number of anchors, detections, 2).
        vector: Vector to calculate cross product with.

    Returns:
        Array of signed cross-product values, shape (number of anchors,
        detections). Positive = anchor is to the left of the vector direction;
        negative = to the right; zero = on the line. For integer inputs with
        `uint64` anchors or endpoints, NumPy's `float64` promotion is preserved when
        every determinant is exactly representable. Otherwise, determinants
        keep an integer dtype when they fit to avoid rounding.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.geometry.core import Point, Vector
        >>> anchors = np.array([[[10.0, 5.0]], [[20.0, 5.0]]])
        >>> vector = Vector(start=Point(0, 0), end=Point(1, 0))
        >>> cross_product(anchors, vector)
        array([[5.],
               [5.]])

        ```
    """
    dx = _coordinate_delta(vector.end.x, vector.start.x)
    dy = _coordinate_delta(vector.end.y, vector.start.y)
    return _cross_product_from_origin(anchors, vector.start, vector.end, dx, dy)


def _cross_product_from_origin(
    anchors: npt.NDArray[np.number],
    origin: Point,
    other_endpoint: Point,
    dx: float,
    dy: float,
) -> npt.NDArray[np.number]:
    """Evaluate the determinant with a direction that has not been translated.

    Args:
        anchors: Anchor coordinates with x and y along the final axis.
        origin: Point to subtract from the anchors.
        other_endpoint: Opposite endpoint of the original segment, retained
            for coordinate dtype checks.
        dx: Horizontal component of the determinant direction.
        dy: Vertical component of the determinant direction.

    Returns:
        Signed determinant for each anchor. Integer inputs are evaluated
        exactly before choosing whether to return promoted `float64` values.

    Example:
        ```pycon
        >>> anchors = np.array([[[3, 5]]])
        >>> _cross_product_from_origin(anchors, Point(1, 1), Point(4, 1), 0, 3)
        array([[-6]])

        ```
    """
    start = (origin.x, origin.y)
    endpoints = (*start, other_endpoint.x, other_endpoint.y)
    integer_anchors = anchors.dtype.kind in "iu"
    integer_line = all(isinstance(value, (int, np.integer)) for value in endpoints)
    wide_anchors = anchors.dtype.kind == "u" and anchors.dtype.itemsize >= 4
    wide_line = any(
        isinstance(value, np.unsignedinteger) and value.dtype.itemsize >= 4
        for value in endpoints
    )
    wide_unsigned = wide_anchors or wide_line
    requires_exact_integer = wide_unsigned
    if integer_anchors and integer_line and not wide_unsigned:
        # Bound offsets, products and their difference before doing fixed-width
        # arithmetic. An overflow can otherwise turn a nonzero side into a touch.
        anchor_bound = max(
            abs(int(anchors.min(initial=0))), int(anchors.max(initial=0))
        )
        offset_bound = anchor_bound + max(abs(int(start[0])), abs(int(start[1])))
        direction_bound = abs(int(dx)) + abs(int(dy))
        requires_exact_integer = (
            offset_bound * max(1, direction_bound) > np.iinfo(np.int64).max
        )

    if requires_exact_integer and integer_anchors:
        # Subtract integer origins exactly even for a floating endpoint.
        exact_origin = [
            int(value) if isinstance(value, np.integer) else value for value in start
        ]
        offsets = np.subtract(
            anchors, np.array(exact_origin, dtype=object), dtype=object
        )
        if integer_line:
            # Choose a numeric dtype after computing exact determinants.
            determinant = np.asarray(dx * offsets[..., 1] - dy * offsets[..., 0])
            minimum = determinant.min(initial=0)
            maximum = determinant.max(initial=0)
            magnitude = max(abs(minimum), maximum)
            # Preserve Python integers outside the range of float64.
            if magnitude > int(np.finfo(np.float64).max):
                return cast(npt.NDArray[np.number], determinant)
            # Preserve NumPy promotion only when every exact determinant survives.
            if (
                # Only wide unsigned inputs can promote integer arithmetic to float.
                wide_unsigned
                # All-unsigned inputs can instead have an integer result.
                and _uint64_cross_product_promotes_to_float(
                    anchors.dtype.type, origin, other_endpoint
                )
            ):
                promoted = np.asarray(determinant, dtype=np.float64)
                # Object comparisons use Python's exact integer-to-float equality.
                if np.array_equal(determinant, promoted):
                    return promoted
            signed = np.iinfo(np.int64)
            if signed.min <= minimum and maximum <= signed.max:
                return np.asarray(determinant, dtype=np.int64)
            if 0 <= minimum and maximum <= np.iinfo(np.uint64).max:
                return np.asarray(determinant, dtype=np.uint64)
            return np.asarray(determinant, dtype=np.float64)

        dtype = np.result_type(anchors.dtype, type(dx), type(dy), np.float64)
        diff = np.asarray(offsets, dtype=dtype)
    else:
        vector_start = np.array(start)
        # Narrow integer anchors can wrap when they precede the line origin.
        if vector_start.dtype.kind in "iu" and vector_start.dtype.itemsize < 8:
            vector_start = vector_start.astype(np.int64)
        if "f" in (anchors.dtype.kind, vector_start.dtype.kind):
            # Offsets of narrow floats must share the precision of the direction,
            # or an anchor exactly on the line gets a small nonzero determinant.
            wide_dtype = np.result_type(anchors.dtype, vector_start.dtype, np.float64)
            diff = anchors.astype(wide_dtype, copy=False) - vector_start.astype(
                wide_dtype, copy=False
            )
        else:
            diff = anchors - vector_start
    vector_at_zero = np.array([dx, dy])
    if "f" in (diff.dtype.kind, vector_at_zero.dtype.kind):
        # NumPy 1.x value-based promotion can keep float32 or float16 endpoints
        # narrow, while NumPy 2 widens them. Evaluate both in float64 or wider.
        wide_dtype = np.result_type(diff.dtype, vector_at_zero.dtype, np.float64)
        diff = diff.astype(wide_dtype, copy=False)
        vector_at_zero = vector_at_zero.astype(wide_dtype, copy=False)
    return cast(
        npt.NDArray[np.number],
        vector_at_zero[0] * diff[..., 1] - vector_at_zero[1] * diff[..., 0],
    )


def _exact_fraction(value: object) -> Fraction:
    """Convert a finite real scalar to the exact rational it stores.

    Example:
        ```pycon
        >>> _exact_fraction(0.75), _exact_fraction(np.float32(0.5)), _exact_fraction(3)
        (Fraction(3, 4), Fraction(1, 2), Fraction(3, 1))

        ```
    """
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    ratio = getattr(value, "as_integer_ratio", None)
    if ratio is not None:
        return Fraction(*ratio())
    return Fraction(float(cast(float, value)))


def _exact_anchor_signs(
    anchors: npt.NDArray[np.number],
    start: Point,
    end: Point,
    *,
    project: bool = False,
) -> npt.NDArray[np.float64] | None:
    """Recover exact determinant or projection signs after floating-point overflow.

    Floating-point coordinates are exact dyadic rationals, so the determinant of
    the original values has a definite sign. Rounding offsets or the direction
    first can turn an anchor that lies exactly on the line into a crossing.

    Args:
        anchors: Anchors with shape `(n, 2)`.
        start: Start of the line.
        end: End of the line.
        project: Use the dot product along the line instead of the determinant.

    Returns:
        `1.0`, `-1.0` or `0.0` per anchor, or `None` when any coordinate is not
        finite or has no exact rational value.

    Example:
        ```pycon
        >>> anchors = np.array([[1.0, 1.0], [1.0, -1.0], [2.0, 0.0]])
        >>> _exact_anchor_signs(anchors, Point(0.0, 0.0), Point(1.0, 0.0))
        array([ 1., -1.,  0.])

        ```
    """
    values = (start.x, start.y, end.x, end.y, *anchors.ravel().tolist())
    try:
        for value in values:
            # Converting a finite longdouble to a Python float can overflow.
            if isinstance(value, np.floating):
                finite = bool(np.isfinite(value))
            else:
                finite = math.isfinite(float(cast(float, value)))
            if not finite:
                return None
        origin_x, origin_y = _exact_fraction(start.x), _exact_fraction(start.y)
        dx = _exact_fraction(end.x) - origin_x
        dy = _exact_fraction(end.y) - origin_y
        signs = []
        for anchor in anchors:
            offset_x = _exact_fraction(anchor[0]) - origin_x
            offset_y = _exact_fraction(anchor[1]) - origin_y
            if project:
                value = dx * offset_x + dy * offset_y
            else:
                value = dx * offset_y - dy * offset_x
            signs.append((value > 0) - (value < 0))
    except (OverflowError, TypeError, ValueError):
        return None
    return np.asarray(signs, dtype=np.float64)


def _uint64_cross_product_promotes_to_float(
    anchor_dtype: type[np.number], origin: Point, end: Point
) -> bool:
    """Check NumPy's float promotion for unsigned anchors or endpoints.

    NumPy 1.x considers scalar values during promotion, so the array
    subtraction and the scalar products must be checked separately.

    Example:
        ```pycon
        >>> start = Point(np.uint64(0), np.uint64(0))
        >>> _uint64_cross_product_promotes_to_float(np.uint64, start, start)
        False
        >>> end = Point(np.int64(1), np.int64(0))
        >>> _uint64_cross_product_promotes_to_float(np.uint64, start, end)
        True

        ```
    """
    offset_dtype = np.result_type(anchor_dtype, np.asarray([origin.x, origin.y]).dtype)
    if offset_dtype == np.float64:
        return True

    # Only the promotion matters here. Wrapped deltas never enter the determinant.
    try:
        with np.errstate(over="ignore"):
            direction = np.asarray([end.x - origin.x, end.y - origin.y])
    except OverflowError:
        # A Python integer outside the unsigned dtype had no promoted result.
        return False
    return bool(np.result_type(offset_dtype, *direction) == np.float64)


class LineZone:
    """This class is responsible for counting the number of objects that cross a
    predefined line.

    <video controls>
        <source
            src="https://media.roboflow.com/supervision/cookbooks/count-objects-crossing-the-line-result-1280x720.mp4"
            type="video/mp4">
    </video>

    !!! warning

        LineZone uses the `tracker_id`. Read
        [here](https://trackers.roboflow.com/latest/) to learn how to plug
        tracking into your inference pipeline. Detections with a negative
        `tracker_id`, which trackers report for tracks they have not confirmed
        yet, are ignored and never counted.

    Attributes:
        in_count: The number of objects that have crossed the line from outside
            to inside.
        out_count: The number of objects that have crossed the line from inside
            to outside.
        in_count_per_class: Number of objects of each class that have
            crossed the line from outside to inside, keyed by `class_id`
            (`int`, or `None` for detections without a `class_id`). All detections
            without a `class_id` share the `None` key, even when `data` gives them
            different class names.
        out_count_per_class: Number of objects of each class that have
            crossed the line from inside to outside, keyed by `class_id`
            (`int`, or `None` for detections without a `class_id`). All detections
            without a `class_id` share the `None` key, even when `data` gives them
            different class names.

    Example:
        For a horizontal line drawn from left to right, a confirmed upward
        crossing counts as "in". Reversing the endpoints swaps the directions
        when floating-point rounding does not change the side tests. An anchor
        classified as on the line is on neither side, so that detection adds no
        count. For a track with a reference side, observations wholly past the
        same endpoint on opposite sides adopt the new side without counting if
        no in-limit observation intervenes and no crossing is already under way.
        An in-limit touch clears the pending endpoint observations. If the tracker
        assigns a new ID above the line, the two observations no longer form a
        crossing.

        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> start, end = sv.Point(0, 100), sv.Point(200, 100)
        >>> below = sv.Detections(
        ...     xyxy=np.array([[10, 110, 20, 150]]), tracker_id=np.array([1])
        ... )
        >>> above = sv.Detections(
        ...     xyxy=np.array([[10, 50, 20, 90]]), tracker_id=np.array([1])
        ... )
        >>> line = sv.LineZone(start=start, end=end)
        >>> _ = line.trigger(below)
        >>> line.in_count, line.out_count
        (0, 0)
        >>> crossed_in, crossed_out = line.trigger(above)
        >>> above.tracker_id[crossed_in].tolist()
        [1]
        >>> line.in_count, line.out_count
        (1, 0)
        >>> reversed_line = sv.LineZone(start=end, end=start)
        >>> _ = reversed_line.trigger(below)
        >>> _ = reversed_line.trigger(above)
        >>> reversed_line.in_count, reversed_line.out_count
        (0, 1)
        >>> new_track = sv.Detections(xyxy=above.xyxy, tracker_id=np.array([2]))
        >>> fresh_line = sv.LineZone(start=start, end=end)
        >>> _ = fresh_line.trigger(below)
        >>> _ = fresh_line.trigger(new_track)
        >>> fresh_line.in_count, fresh_line.out_count
        (0, 0)

        ```
    """

    def __init__(
        self,
        start: Point,
        end: Point,
        triggering_anchors: Iterable[Position] = (
            Position.TOP_LEFT,
            Position.TOP_RIGHT,
            Position.BOTTOM_LEFT,
            Position.BOTTOM_RIGHT,
        ),
        minimum_crossing_threshold: int = 1,
        max_absent_frames: int | None = None,
    ) -> None:
        """
        Args:
            start: The starting point of the line.
            end: The ending point of the line.
            triggering_anchors: Any iterable of positions specifying which anchors
                of the detections bounding box to consider when deciding on whether
                the detection has passed the line counter or not. By default,
                this contains the four corners of the detection's bounding box.
            minimum_crossing_threshold: Detection needs to be seen on the other
                side of the line for this many consecutive observations to be
                considered as having crossed the line. Only frames that place the
                detection on one side of the line count: a frame in which it is
                temporarily missing, falls outside the line's limits, or straddles
                the line is skipped, and neither extends the run nor resets it.
                A detection wholly past an endpoint is skipped too, but a track
                already seen within the limits and then past one endpoint on both
                sides of the line, with no observation within the limits in between,
                takes the new side without counting. A crossing already under way
                within the limits still counts.
                This is useful when dealing with unstable bounding boxes or when
                detections may linger on the line. Excursions shorter than this
                are treated as noise: they neither count as a crossing nor as a
                return crossing once the detection settles back on the side it
                started from. This holds only for excursions from a side the
                detection is already established on — the first side it is seen
                on, at the start of its life and again after it has been absent
                long enough for its state to be dropped, becomes its reference
                immediately, with no confirmation.
            max_absent_frames: Number of consecutive missing frames at which a
                tracker's crossing state is dropped. A tracker that returns sooner
                keeps its side, so an object occluded while it crosses the line is
                still counted. If `None`, the limit is the larger of 30 and
                `minimum_crossing_threshold + 1`, preserving previous retention for
                high crossing thresholds. Set it explicitly to match the tracker's
                lost-track buffer when needed.

        Raises:
            ValueError: If `max_absent_frames` is less than 1.
        """
        if max_absent_frames is None:
            max_absent_frames = max(30, minimum_crossing_threshold + 1)
        if max_absent_frames < 1:
            raise ValueError("max_absent_frames must be at least 1.")
        self.max_absent_frames = max_absent_frames
        self.vector = Vector(start=start, end=end)
        self.limits = self._calculate_region_of_interest_limits(vector=self.vector)
        self.crossing_history_length = max(2, minimum_crossing_threshold + 1)
        self.crossing_state_history: dict[int, deque[bool]] = defaultdict(
            lambda: deque(maxlen=self.crossing_history_length)
        )
        # Last side of the line a tracker was *confirmed* on. Crossings are counted
        # against this rather than against the oldest history entry, so a
        # sub-threshold excursion never becomes the reference side once a reference
        # exists, and cannot be mistaken for a crossing back to the side the tracker
        # never left. The reference itself is seeded by the first observation with no
        # confirmation, so a noisy first frame — at the start of a tracker's life or
        # on its first frame back after eviction — still decides where it starts.
        self._confirmed_crossing_side: dict[int, bool] = {}
        # Endpoint a tracker was last seen wholly past, and its side of the line
        # there, until its next observation within the limits.
        self._seen_past_endpoint: dict[int, dict[int, bool]] = {}
        # Tracks consecutive frames a tracker key has been absent; eviction
        # requires max_absent_frames absent frames so that a tracker keeping an ID
        # through an occlusion doesn't lose its mid-crossing state.
        self._tracker_frames_absent: dict[int, int] = {}
        self._in_count_per_class: Counter[int | None] = Counter()
        self._out_count_per_class: Counter[int | None] = Counter()
        # Materialize once so we can safely accept generators without exhausting them.
        self.triggering_anchors = list(triggering_anchors)
        if not self.triggering_anchors:
            raise ValueError("Triggering anchors cannot be empty.")
        self.class_id_to_name: dict[int, str] = {}

    @property
    def in_count(self) -> int:
        return sum(self._in_count_per_class.values())

    @property
    def out_count(self) -> int:
        return sum(self._out_count_per_class.values())

    @property
    def in_count_per_class(self) -> dict[int | None, int]:
        return dict(self._in_count_per_class)

    @property
    def out_count_per_class(self) -> dict[int | None, int]:
        return dict(self._out_count_per_class)

    def trigger(
        self,
        detections: Detections,
        coord_transform: CoordinatesTransformation | None = None,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Update the `in_count` and `out_count` based on the objects that cross the
        line.

        Tracker IDs must be non-negative integers or integral floats that fit
        in `int64`. Detections with unusable IDs, including fractional,
        non-finite, non-numeric, and boolean IDs, leave no crossing state and
        have `False` entries in both returned arrays.
        Frames without tracker IDs are skipped for counting but age existing
        crossing history like empty frames.

        When a usable tracker ID appears more than once in a frame, only
        its first detection is considered. Later copies have `False` entries in
        both returned arrays, even if the first detection is outside the line
        limits, straddles the line, or has a non-finite mapped anchor.

        Args:
            detections: A Detections object for which to update the counts.
            coord_transform: Optional per-frame camera motion. Anchors are mapped
                into the line's reference frame with
                :meth:`~supervision.geometry.core.CoordinatesTransformation.rel_to_abs`
                before the side test; detections with a non-finite mapped anchor
                are skipped. The crossing history is kept in reference
                coordinates, so pass a transform on every call.

        Returns:
            A tuple of two boolean NumPy arrays. The first array indicates which
                detections have crossed the line from outside to inside. The second
                array indicates which detections have crossed the line from inside to
                outside.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> class CameraShift:
            ...     def abs_to_rel(self, points): return points + [0, 60]
            ...     def rel_to_abs(self, points): return points - [0, 60]
            >>> line = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(200, 100))
            >>> track_id = np.array([1])
            >>> frame_1 = sv.Detections(
            ...     xyxy=np.array([[10.0, 50.0, 20.0, 90.0]]), tracker_id=track_id
            ... )
            >>> # The camera tilts: the same parked object now appears 60 px lower.
            >>> frame_2 = sv.Detections(
            ...     xyxy=np.array([[10.0, 110.0, 20.0, 150.0]]), tracker_id=track_id
            ... )
            >>> _ = line.trigger(frame_1)  # frame 1 is the line's reference frame
            >>> _ = line.trigger(frame_2, coord_transform=CameraShift())
            >>> line.in_count + line.out_count
            0

            ```
        """
        crossed_in = np.full(len(detections), False)
        crossed_out = np.full(len(detections), False)

        if len(detections) == 0:
            self._evict_stale_crossing_history(set())
            return crossed_in, crossed_out

        if detections.tracker_id is None:
            self._evict_stale_crossing_history(set())
            warnings.warn(
                "Line zone counting skipped. LineZone requires tracker_id. Refer to "
                "https://trackers.roboflow.com/latest/ for more "
                "information.",
                category=SupervisionWarnings,
            )
            return crossed_in, crossed_out

        # `tolist()` yields plain `int` keys for the per-class counters, as in
        # PolygonZone; NumPy scalars would leak into the public dicts and break
        # `json.dumps`.
        class_ids: list[int | None] = (
            detections.class_id.tolist()
            if detections.class_id is not None
            else [None] * len(detections)
        )
        tracker_keys, usable = _integral_keys(
            detections.tracker_id, len(detections), allow_negative=False
        )
        current_keys = set(tracker_keys[usable].tolist())
        self._evict_stale_crossing_history(current_keys)
        self._update_class_id_to_name(detections)

        # An id repeated within one frame, for example after merging overlapping
        # sources, is one observation, as in PolygonZone; counting each copy would
        # let a single frame satisfy minimum_crossing_threshold. The first copy is
        # kept.
        first_rows, _ = _first_confirmed_rows(tracker_keys, unconfirmed=~usable)
        is_first_copy = np.zeros(len(detections), dtype=bool)
        is_first_copy[first_rows] = True

        in_limits, has_any_left_trigger, has_any_right_trigger, past_endpoint = (
            self._compute_anchor_sides(detections, coord_transform)
        )

        for i, (class_id, tracker_key) in enumerate(zip(class_ids, tracker_keys)):
            if not is_first_copy[i]:
                continue

            key = int(tracker_key)
            straddles = has_any_left_trigger[i] and has_any_right_trigger[i]
            if not in_limits[i]:
                if past_endpoint[i] and not straddles:
                    side = bool(has_any_left_trigger[i])
                    self._observe_past_endpoint(key, int(past_endpoint[i]), side)
                continue

            self._seen_past_endpoint.pop(key, None)
            if straddles:
                continue

            tracker_state = bool(has_any_left_trigger[i])
            crossing_history = self.crossing_state_history[key]
            crossing_history.append(tracker_state)
            # The first observed side seeds the reference; there is nothing to have
            # crossed from before it.
            confirmed_side = self._confirmed_crossing_side.setdefault(
                key, tracker_state
            )

            # Subsumed by the confirmed-side check that follows, but not removable:
            # this is what guarantees the deque is full — exactly
            # crossing_history_length entries — by the time the sustained-run check
            # below reads it. Without it a partial window would satisfy that check
            # after a single frame on the new side.
            if len(crossing_history) < self.crossing_history_length:
                continue

            if tracker_state == confirmed_side:
                continue

            # Only promote the new side once it has been held for the full threshold,
            # so a flicker that reverts before the threshold elapses is discarded.
            # The gate above leaves exactly crossing_history_length entries, so
            # skipping the oldest one leaves precisely the minimum_crossing_threshold
            # frames that must all be on the new side.
            sustained_run = islice(crossing_history, 1, None)
            if any(state != tracker_state for state in sustained_run):
                continue

            self._confirmed_crossing_side[key] = tracker_state

            if tracker_state:
                self._in_count_per_class[class_id] += 1
                crossed_in[i] = True
            else:
                self._out_count_per_class[class_id] += 1
                crossed_out[i] = True

        return crossed_in, crossed_out

    def _observe_past_endpoint(self, key: int, endpoint: int, side: bool) -> None:
        """Adopt, without counting, a side that a track reached around an endpoint.

        A track seen wholly past one endpoint on one side of the line and then on the
        other, with no observation within the limits in between, went around the
        segment. Needing both observations keeps a single stray detection past an
        endpoint from changing the reference side.

        Example:
            A tracked box goes around the end of a horizontal segment, then
            crosses back through the segment.

            ```pycon
            >>> zone = LineZone(Point(0, 100), Point(200, 100))
            >>> for x, y in [(100, 150), (300, 150), (300, 50), (100, 50), (100, 150)]:
            ...     detections = Detections(
            ...         xyxy=np.array([[x, y, x + 5, y + 5]]),
            ...         tracker_id=np.array([1]),
            ...     )
            ...     _ = zone.trigger(detections)
            >>> zone.in_count, zone.out_count
            (0, 1)

            ```
        """
        confirmed_side = self._confirmed_crossing_side.get(key)
        # A track never seen within the limits has no reference side to replace.
        if confirmed_side is None:
            return
        # Kept per endpoint, so a visit past the far one does not erase this one.
        seen_sides = self._seen_past_endpoint.setdefault(key, {})
        previous = seen_sides.get(endpoint)
        seen_sides[endpoint] = side
        if previous != (not side):
            return
        history = self.crossing_state_history[key]
        # Nothing to take over, or a crossing already under way within the limits
        # that still has to count.
        if side == confirmed_side or history[-1] != confirmed_side:
            return
        self._confirmed_crossing_side[key] = side
        # One entry on the new side: the next crossing then needs the usual run.
        history.clear()
        history.append(side)

    def _evict_stale_crossing_history(self, current_keys: set[int]) -> None:
        """Drop crossing state of trackers absent for `max_absent_frames` frames."""
        for key in list(self.crossing_state_history):
            if key in current_keys:
                self._tracker_frames_absent.pop(key, None)
            else:
                absent = self._tracker_frames_absent.get(key, 0) + 1
                if absent >= self.max_absent_frames:
                    del self.crossing_state_history[key]
                    self._confirmed_crossing_side.pop(key, None)
                    self._seen_past_endpoint.pop(key, None)
                    self._tracker_frames_absent.pop(key, None)
                else:
                    self._tracker_frames_absent[key] = absent

    @staticmethod
    def _calculate_region_of_interest_limits(vector: Vector) -> tuple[Vector, Vector]:
        """Compute the region boundaries from the normalized line direction."""
        magnitude = vector.magnitude

        if magnitude == 0:
            raise ValueError("The magnitude of the vector cannot be zero.")

        delta_x = _coordinate_delta(vector.end.x, vector.start.x)
        delta_y = _coordinate_delta(vector.end.y, vector.start.y)

        unit_vector_x = delta_x / magnitude
        unit_vector_y = delta_y / magnitude

        perpendicular_vector_x = -unit_vector_y
        perpendicular_vector_y = unit_vector_x

        start_region_limit = Vector(
            start=vector.start,
            end=Point(
                x=vector.start.x + perpendicular_vector_x,
                y=vector.start.y + perpendicular_vector_y,
            ),
        )
        end_region_limit = Vector(
            start=vector.end,
            end=Point(
                x=vector.end.x - perpendicular_vector_x,
                y=vector.end.y - perpendicular_vector_y,
            ),
        )
        return start_region_limit, end_region_limit

    def _compute_anchor_sides(
        self,
        detections: Detections,
        coord_transform: CoordinatesTransformation | None = None,
    ) -> tuple[
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        npt.NDArray[np.int8],
    ]:
        """Classify anchors against the segment limits and each side of the line.

        Decide floating-point determinants that overflow to NaN from the exact
        values of the original coordinates, so an anchor on the line stays on it.

        Assumes:
            * At least 1 detection is provided
            * Detections have `tracker_id`

        The limit is defined as the region between the two lines,
        perpendicular to the line zone, and passing through its start
        and end points, as shown below:

        Limits:
        ```
                |    IN    ↑
                |          |
          OUT   o---LINE---o   OUT
                |          |
                ↓    IN    |
        ```

        Args:
            detections: The detections to check.
            coord_transform: Optional transform whose
                :meth:`~supervision.geometry.core.CoordinatesTransformation.rel_to_abs`
                maps the anchors into the line's reference frame before the
                tests. A detection with any non-finite mapped anchor is not in
                limits.

        Returns:
            4 arrays of shape (N, ) where N is the number of detections, the first
                3 of them boolean. The first array, `in_limits`, indicates
                if the detection's anchor is within the line zone limits.
                The second array, `has_any_left_trigger`, indicates if the
                detection's anchor is on the left side of the line zone.
                The third array, `has_any_right_trigger`, indicates if the
                detection's anchor is on the right side of the line zone. An
                anchor on the line sets both side arrays. The fourth array,
                `past_endpoint`, is an integer array: `-1` where every anchor is
                before `start`, `1` where every anchor is past `end`, else `0`.
        """
        assert len(detections) > 0
        assert detections.tracker_id is not None

        all_anchors = np.array(
            [
                detections.get_anchors_coordinates(anchor)
                for anchor in self.triggering_anchors
            ]
        )
        is_mapped_finite = None
        if coord_transform is not None:
            all_anchors = _transform_points(all_anchors, coord_transform.rel_to_abs)
            # NaN compares False on both limit tests, which would read as "in
            # limits", so non-finite rows are excluded explicitly below. Zeroing
            # them only gives the side test placeholders; their triggers are
            # ignored because those rows are never in limits.
            is_mapped_finite = np.all(np.isfinite(all_anchors), axis=(0, 2))
            all_anchors = np.nan_to_num(all_anchors, nan=0.0, posinf=0.0, neginf=0.0)

        start, end = self.vector.start, self.vector.end
        dx = _coordinate_delta(end.x, start.x)
        dy = _coordinate_delta(end.y, start.y)
        limit_dx, limit_dy = dx, dy
        if all_anchors.dtype.kind == "f" or not all(
            isinstance(value, (int, np.integer)) for value in (dx, dy)
        ):
            # Scale the direction by a power of two to avoid multiplying by the
            # full segment length while preserving its slope.
            magnitude = max(abs(dx), abs(dy))
            # Python's frexp narrows the direction to float64 before scaling it.
            if isinstance(magnitude, np.longdouble):
                _, exponent = np.frexp(magnitude)
                scale = np.ldexp(np.longdouble(1), exponent - 1)
            else:
                _, exponent = math.frexp(magnitude)
                scale = math.ldexp(1.0, exponent - 1)
            limit_dx, limit_dy = dx / scale, dy / scale

        # Use the original perpendicular direction. Adding it to a large
        # endpoint can round away its components before the determinant runs.
        # Scaling every projection further would erase tiny slopes near an endpoint.
        with np.errstate(over="ignore", invalid="ignore"):
            start_limit = _cross_product_from_origin(
                all_anchors, start, end, -limit_dy, limit_dx
            )
            end_limit = _cross_product_from_origin(
                all_anchors, end, start, limit_dy, -limit_dx
            )
        # Even with a normalized direction, wide offsets or opposing products
        # can overflow. Recover the sign before deciding which anchors are eligible.
        for limit, origin, inward in (
            (start_limit, start, end),
            (end_limit, end, start),
        ):
            if limit.dtype != np.dtype(np.longdouble):
                continue
            overflowed = ~np.isfinite(limit)
            if overflowed.any():
                exact_signs = _exact_anchor_signs(
                    all_anchors[overflowed], origin, inward, project=True
                )
                if exact_signs is not None:
                    # An inward projection is negative beyond this endpoint.
                    limit[overflowed] = -exact_signs
        before_start = start_limit > 0
        after_end = end_limit > 0

        # An eligible detection has no anchor beyond either perpendicular limit.
        in_limits = ~np.any(before_start | after_end, axis=0)
        if is_mapped_finite is not None:
            in_limits &= is_mapped_finite

        # Scaling every direction can erase a tiny slope. Retry only inf - inf.
        with np.errstate(over="ignore", invalid="ignore"):
            sides = _cross_product_from_origin(all_anchors, start, end, dx, dy)
            if sides.dtype.kind == "f":
                indeterminate = np.isnan(sides)
                if indeterminate.any():
                    exact_signs = _exact_anchor_signs(
                        all_anchors[indeterminate], start, end
                    )
                    if exact_signs is not None:
                        sides[indeterminate] = exact_signs
                    else:
                        # Non-finite coordinates have no exact value. The
                        # normalized components are below two in magnitude, so
                        # quarter them to fit even two maximal finite offsets.
                        sides[indeterminate] = _cross_product_from_origin(
                            all_anchors[indeterminate],
                            start,
                            end,
                            limit_dx / 4,
                            limit_dy / 4,
                        )

        # Treat touches and any remaining indeterminate sides as straddling.
        has_any_left_trigger = np.any(~(sides > 0), axis=0)
        has_any_right_trigger = np.any(~(sides < 0), axis=0)

        # Reuse the limit tests so rounding cannot disagree about the same endpoint.
        past_start = np.all(before_start, axis=0).astype(np.int8)
        past_end = np.all(after_end, axis=0).astype(np.int8)
        past_endpoint = past_end - past_start
        if is_mapped_finite is not None:
            past_endpoint[~is_mapped_finite] = 0

        return in_limits, has_any_left_trigger, has_any_right_trigger, past_endpoint

    def _update_class_id_to_name(self, detections: Detections) -> None:
        """Update the attribute keeping track of which class IDs correspond to which
        class names.

        Detections without `class_id`, such as VLM results parsed without `classes`, are
        counted under `None` and leave the mapping unchanged, even when they carry class
        names. Class IDs are stored as plain `int` keys, matching the per-class counts.
        """
        class_names = detections.data.get(CLASS_NAME_DATA_FIELD)

        if detections.class_id is None:
            return

        class_ids = detections.class_id.tolist()
        if class_names is None:
            new_names = {class_id: str(class_id) for class_id in class_ids}
        else:
            new_names = {
                class_id: class_name
                for class_id, class_name in zip(class_ids, class_names)
            }
        self.class_id_to_name.update(new_names)


class LineZoneAnnotator:
    """Draw a :class:`~supervision.detection.zones.line_zone.LineZone` and its in/out
    counts on a video frame.

    Use this annotator after calling
    :meth:`~supervision.detection.zones.line_zone.LineZone.trigger` so the rendered
    counts reflect the latest tracked detections.
    """

    def __init__(
        self,
        thickness: int = 2,
        color: Color = Color.WHITE,
        text_thickness: int = 2,
        text_color: Color = Color.BLACK,
        text_scale: float = 0.5,
        text_offset: float = 1.5,
        text_padding: int = 10,
        custom_in_text: str | None = None,
        custom_out_text: str | None = None,
        display_in_count: bool = True,
        display_out_count: bool = True,
        display_text_box: bool = True,
        text_orient_to_line: bool = False,
        text_centered: bool = True,
    ) -> None:
        """A class for drawing the
        :class:`~supervision.detection.zones.line_zone.LineZone`
        and its detected object count on an image.

        Args:
            thickness: Line thickness.
            color: Line color.
            text_thickness: Text thickness.
            text_color: Text color.
            text_scale: Text scale.
            text_offset: How far the text will be from the line.
            text_padding: The empty space in the text box, surrounding the text.
            custom_in_text: Write something else instead of "in".
            custom_out_text: Write something else instead of "out".
            display_in_count: Pass `False` to hide the "in" count.
            display_out_count: Pass `False` to hide the "out" count.
            display_text_box: Pass `False` to hide the text background box.
            text_orient_to_line: Match text orientation to the line.
                Recommended to set to `True`.
            text_centered: Pass `False` to disable text centering. Useful
                when the label overlaps something important.
        """
        self.thickness: int = thickness
        self.color: Color = color
        self.text_thickness: int = text_thickness
        self.text_color: Color = text_color
        self.text_scale: float = text_scale
        self.text_offset: float = text_offset
        self.text_padding: int = text_padding
        self.in_text: str = custom_in_text if custom_in_text else "in"
        self.out_text: str = custom_out_text if custom_out_text else "out"
        self.display_in_count: bool = display_in_count
        self.display_out_count: bool = display_out_count
        self.display_text_box: bool = display_text_box
        self.text_orient_to_line: bool = text_orient_to_line
        self.text_centered: bool = text_centered

    @_ensure_cv2_drawable_scene
    def annotate(
        self,
        frame: npt.NDArray[np.uint8],
        line_counter: LineZone,
        coord_transform: CoordinatesTransformation | None = None,
    ) -> npt.NDArray[np.uint8]:
        """Draws the line on the frame using the line zone provided.

        Args:
            frame: The image on which the line will be drawn.
            line_counter: The line zone that will be used to draw the line.
            coord_transform: Optional per-frame camera motion, the same one passed
                to :meth:`~supervision.detection.zones.line_zone.LineZone.trigger`. The
                line's endpoints are mapped into the current frame with
                :meth:`~supervision.geometry.core.CoordinatesTransformation.abs_to_rel`
                and rounded to the nearest pixel, where drawing without a transform
                truncates. The count labels follow the mapped line. An oriented
                label (`text_orient_to_line=True`) beyond the left or top edge is
                pulled back only as far as the line point it is anchored on, so
                the labels of a line that leaves the frame leave with it; without a
                transform they are always pulled back onto the frame. If either
                endpoint maps to a non-finite coordinate or one beyond `2**20`
                pixels, the line is not drawn on this frame and `frame` is returned
                unchanged.

        Returns:
            The image with the line drawn on it.

        Raises:
            ValueError: If `coord_transform` does not return one point per input
                point.
            ValueError: If OpenCV needs a copy of the frame view and its strides
                cannot establish that its pixels occupy disjoint memory.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> class CameraShift:
            ...     def abs_to_rel(self, points): return points + [0, 60]
            ...     def rel_to_abs(self, points): return points - [0, 60]
            >>> line = sv.LineZone(start=sv.Point(10, 20), end=sv.Point(190, 20))
            >>> line_annotator = sv.LineZoneAnnotator(
            ...     display_in_count=False, display_out_count=False
            ... )
            >>> frame = np.zeros((120, 200, 3), dtype=np.uint8)
            >>> annotated_frame = line_annotator.annotate(
            ...     frame, line, coord_transform=CameraShift()
            ... )
            >>> annotated_frame[80, 100].tolist()
            [255, 255, 255]
            >>> annotated_frame[20, 100].tolist()
            [0, 0, 0]

            ```
        """
        vector = line_counter.vector
        if coord_transform is not None:
            endpoints = np.array(
                [vector.start.as_xy_float_tuple(), vector.end.as_xy_float_tuple()]
            )
            mapped = _map_to_drawing_coordinates(endpoints, coord_transform)
            if mapped is None:
                return frame
            (start_x, start_y), (end_x, end_y) = np.rint(mapped).tolist()
            vector = Vector(
                start=Point(x=start_x, y=start_y), end=Point(x=end_x, y=end_y)
            )
        # The rounded endpoints keep a vertical line at exactly 90 degrees: jitter
        # that rounds away cannot flip its labels, only a shift across a pixel can.
        line_angle_degrees = self._get_line_angle(vector)

        line_start = vector.start.as_xy_int_tuple()
        line_end = vector.end.as_xy_int_tuple()
        _draw_antialiased(
            frame,
            self.color.as_bgr(),
            lambda image, color: cv2.line(
                image, line_start, line_end, color, self.thickness, lineType=cv2.LINE_AA
            ),
        )
        for endpoint in (line_start, line_end):
            _draw_antialiased(
                frame,
                self.text_color.as_bgr(),
                lambda image, color: cv2.circle(
                    image, endpoint, 5, color, -1, lineType=cv2.LINE_AA
                ),
            )

        is_mapped = coord_transform is not None

        in_text = f"{self.in_text}: {line_counter.in_count}"
        out_text = f"{self.out_text}: {line_counter.out_count}"

        for text, is_shown, is_in_count in [
            (in_text, self.display_in_count, True),
            (out_text, self.display_out_count, False),
        ]:
            if not is_shown:
                continue

            # A centered label of a horizontal line keeps the plain path. A label
            # anchored near the end takes the oriented path even when the line is
            # level, so it does not jump to the center when the line levels out.
            # Plain label: text not oriented to the line, or centered on a 0° line.
            if not self.text_orient_to_line or (
                # A left-to-right 0° line; 180° or an end-anchored label is oriented.
                line_angle_degrees == 0 and self.text_centered
            ):
                self._draw_basic_label(
                    frame=frame,
                    line_center=vector.center,
                    text=text,
                    is_in_count=is_in_count,
                )
            else:
                self._draw_oriented_label(
                    frame=frame,
                    vector=vector,
                    line_angle_degrees=line_angle_degrees,
                    text=text,
                    is_in_count=is_in_count,
                    is_mapped=is_mapped,
                )

        return frame

    def _get_line_angle(self, vector: Vector) -> float:
        """Calculate the angle of the line as drawn, in degrees.

        Args:
            vector: The line as drawn on the frame.

        Returns:
            Line angle, in degrees.
        """
        start_point = vector.start.as_xy_int_tuple()
        end_point = vector.end.as_xy_int_tuple()

        delta_x = end_point[0] - start_point[0]
        delta_y = end_point[1] - start_point[1]

        if delta_x == 0:
            line_angle = 90.0
            line_angle += 180 if delta_y < 0 else 0
        else:
            line_angle = math.degrees(math.atan(delta_y / delta_x))
            line_angle += 180 if delta_x < 0 else 0

        return line_angle

    def _calculate_anchor_in_frame(
        self,
        vector: Vector,
        line_angle_degrees: float,
        text_width: int,
        text_height: int,
        is_in_count: bool,
        label_dimension: int,
        visible_origin: tuple[int, int],
        is_mapped: bool = False,
    ) -> tuple[int, int]:
        """Calculate insertion anchor in frame to position the center of the count
        image.

        Args:
            vector: The line as drawn on the frame.
            line_angle_degrees: The line angle the label is oriented to.
            text_width: Text width.
            text_height: Text height.
            is_in_count: Whether the count should be placed over or below line.
            label_dimension: Side length of the square label image.
            visible_origin: Left and top margins to exclude when clamping the label.
            is_mapped: Whether the line was mapped into the current frame by a
                `coord_transform`, so it may lie off-frame. A label beyond the left
                or top edge is then pulled back only as far as the line point it is
                anchored on, so labels of a line that leaves the frame leave with
                it and move continuously across the edge. If `False`, it is always
                pulled back onto the frame.

        Returns:
            xy, point in an image where the label will be placed.
        """
        if self.text_centered:
            line_point = vector.center
            mid_point = line_point.as_xy_int_tuple()
            anchor = list(mid_point)
        else:
            line_point = vector.end
            end_point = line_point.as_xy_int_tuple()
            anchor = list(end_point)

            move_along_x = int(
                math.cos(math.radians(line_angle_degrees))
                * (text_width / 2 + self.text_padding)
            )
            move_along_y = int(
                math.sin(math.radians(line_angle_degrees))
                * (text_width / 2 + self.text_padding)
            )

            anchor[0] -= move_along_x
            anchor[1] -= move_along_y

        move_perpendicular_x = int(
            math.sin(math.radians(line_angle_degrees))
            * (self.text_offset * text_height)
        )
        move_perpendicular_y = int(
            math.cos(math.radians(line_angle_degrees))
            * (self.text_offset * text_height)
        )

        if is_in_count:
            anchor[0] += move_perpendicular_x
            anchor[1] -= move_perpendicular_y
        else:
            anchor[0] -= move_perpendicular_x
            anchor[1] += move_perpendicular_y

        x1 = anchor[0] - label_dimension // 2
        y1 = anchor[1] - label_dimension // 2
        min_x, min_y = 0, 0
        if is_mapped:
            # The bound falls with an off-frame line point instead of switching off,
            # so a sub-pixel camera move across the edge shifts the label by about
            # one pixel, never by a label width. It is taken on the float point,
            # so a midpoint at x = -0.5 is already outside.
            x, y = line_point.as_xy_float_tuple()
            min_x, min_y = min(0, math.floor(x)), min(0, math.floor(y))

        return max(x1, min_x - visible_origin[0]), max(y1, min_y - visible_origin[1])

    def _draw_basic_label(
        self,
        frame: npt.NDArray[np.uint8],
        line_center: Point,
        text: str,
        is_in_count: bool,
    ) -> npt.NDArray[np.uint8]:
        """Draw the count label on the frame.

        For example: "out: 7". The label contains horizontal text and is not rotated.

        Args:
            frame: The entire scene, on which the label will be placed.
            line_center: The center of the line zone.
            text: The text that will be drawn.
            is_in_count: Whether to display the in count (above line)
                or out count (below line).

        Returns:
            The scene with the label drawn on it.
        """
        _, text_height = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
        )[0]

        if is_in_count:
            line_center.y -= int(self.text_offset * text_height)
        else:
            line_center.y += int(self.text_offset * text_height)

        draw_text(
            scene=frame,
            text=text,
            text_anchor=line_center,
            text_color=self.text_color,
            text_scale=self.text_scale,
            text_thickness=self.text_thickness,
            text_padding=self.text_padding,
            background_color=self.color if self.display_text_box else None,
        )

        return frame

    def _draw_oriented_label(
        self,
        frame: npt.NDArray[np.uint8],
        vector: Vector,
        line_angle_degrees: float,
        text: str,
        is_in_count: bool,
        is_mapped: bool = False,
    ) -> npt.NDArray[np.uint8]:
        """Draw the count label on the frame.

        For example: "out: 7". The label is oriented to match the line angle.

        Args:
            frame: The entire scene, on which the label will be placed.
            vector: The line as drawn on the frame.
            line_angle_degrees: The line angle the label is oriented to.
            text: The text that will be drawn.
            is_in_count: Whether to display the in count (above line)
                or out count (below line).
            is_mapped: Whether the line was mapped into the current frame by a
                `coord_transform`. A label beyond the left or top edge is then
                pulled back only as far as the line point it is anchored on. If
                `False`, it is always pulled back onto the frame.

        Returns:
            The scene with the label drawn on it.
        """
        label_image = self._make_label_image(
            text,
            text_scale=self.text_scale,
            text_thickness=self.text_thickness,
            text_padding=self.text_padding,
            text_color=self.text_color,
            text_box_show=self.display_text_box,
            text_box_color=self.color,
            line_angle_degrees=line_angle_degrees,
        )
        assert label_image.shape[0] == label_image.shape[1]

        text_width, text_height = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
        )[0]

        visible_origin = (0, 0)
        if "\n" in text:
            # Clamp the first line's center and visible ink, ignoring rotation padding.
            rows, columns = np.nonzero(label_image[..., 3])
            half = label_image.shape[0] // 2
            if rows.size:
                visible_origin = (
                    min(half, int(columns.min())),
                    min(half, int(rows.min())),
                )

        label_anchor = self._calculate_anchor_in_frame(
            vector=vector,
            line_angle_degrees=line_angle_degrees,
            text_width=text_width,
            text_height=text_height,
            is_in_count=is_in_count,
            label_dimension=label_image.shape[0],
            visible_origin=visible_origin,
            is_mapped=is_mapped,
        )

        frame = _overlay_image(frame, label_image, label_anchor)

        return frame

    @staticmethod
    @lru_cache(maxsize=32)
    def _make_label_image(
        text: str,
        *,
        text_scale: float,
        text_thickness: int,
        text_padding: int,
        text_color: Color,
        text_box_show: bool,
        text_box_color: Color,
        line_angle_degrees: float,
    ) -> npt.NDArray[np.uint8]:
        """Create the small text box displaying line zone count, E.g.

        "out: 7".
                Args:
                    text: The text to display.
                    text_scale: The scale of the text.
                    text_thickness: The thickness of the text.
                    text_padding: The padding around the text.
                    text_color: The color of the text.
                    text_box_show: Whether to display the text box.
                    text_box_color: The color of the text box.
                    line_angle_degrees: The angle of the line in degrees.

                Returns:
                    The label of shape (H, W, 4), in BGRA format.
        """
        (text_width, text_height), text_baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, text_scale, text_thickness
        )

        annotation_dim = int((max(text_width, text_height) + text_padding * 2) * 1.5)
        if "\n" in text:
            # The first line is centered; the last baseline can reach a rotated corner.
            half_width = text_width / 2 + text_padding
            half_height = text_height / 2 + text_baseline + text_padding
            annotation_dim = max(
                annotation_dim, 2 * math.ceil(math.hypot(half_width, half_height)) + 4
            )
        annotation_shape = (annotation_dim, annotation_dim)
        annotation_center = Point(annotation_dim // 2, annotation_dim // 2)

        # The alpha channel alone fades the antialiased glyph edges, so the color under
        # them must be the text color: black here would leave a dark outline.
        annotation: npt.NDArray[np.uint8] = np.full(
            (*annotation_shape, 3), text_color.as_bgr(), dtype=np.uint8
        )
        annotation_alpha: npt.NDArray[np.uint8] = np.zeros(
            (*annotation_shape, 1), dtype=np.uint8
        )
        draw_text(
            scene=annotation,
            text=text,
            text_anchor=annotation_center,
            text_scale=text_scale,
            text_thickness=text_thickness,
            text_padding=text_padding,
            text_color=text_color,
            background_color=text_box_color if text_box_show else None,
        )
        draw_text(
            scene=annotation_alpha,
            text=text,
            text_anchor=annotation_center,
            text_scale=text_scale,
            text_thickness=text_thickness,
            text_padding=text_padding,
            text_color=Color.WHITE,
            background_color=Color.WHITE if text_box_show else None,
        )
        annotation = np.dstack((annotation, annotation_alpha)).astype(np.uint8)

        # Make sure text is displayed upright
        if 90 < line_angle_degrees % 360 < 270:
            annotation = cv2.flip(annotation, flipCode=-1).astype(np.uint8)

        from PIL import Image

        annotation = np.asarray(
            Image.fromarray(annotation).rotate(
                -line_angle_degrees,
                resample=Image.Resampling.BILINEAR,
                center=annotation_center.as_xy_float_tuple(),
            )
        ).astype(np.uint8)

        return annotation


class LineZoneAnnotatorMulticlass:
    """Draw per-class crossing counts for one or more
    :class:`~supervision.detection.zones.line_zone.LineZone` instances.

    The annotator draws one text table that stacks the line zones vertically. Each zone
    label is followed by `In:` and `Out:` sections with one `class: count` line per
    class. A direction with no crossings is omitted. Counts under the `None` key are
    labelled `None`.
    """

    def __init__(
        self,
        *,
        table_position: Literal[
            Position.TOP_LEFT,
            Position.TOP_RIGHT,
            Position.BOTTOM_LEFT,
            Position.BOTTOM_RIGHT,
        ] = Position.TOP_RIGHT,
        table_color: Color = Color.WHITE,
        table_margin: int = 10,
        table_padding: int = 10,
        table_max_width: int = 400,
        text_color: Color = Color.BLACK,
        text_scale: float = 0.75,
        text_thickness: int = 1,
        force_draw_class_ids: bool = False,
    ) -> None:
        """Draw a table showing how many items of each class crossed each line.

        Args:
            table_position: The position of the table.
            table_color: The color of the table.
            table_margin: The margin of the table from the image border.
            table_padding: The padding of the table.
            table_max_width: The maximum width of the table.
            text_color: The color of the text.
            text_scale: The scale of the text.
            text_thickness: The thickness of the text.
            force_draw_class_ids: Instead of writing the class names,
                on the table, write the class IDs. E.g. instead of `person: 6`,
                write `0: 6`.
        """
        if table_position not in {
            Position.TOP_LEFT,
            Position.TOP_RIGHT,
            Position.BOTTOM_LEFT,
            Position.BOTTOM_RIGHT,
        }:
            raise ValueError(
                "Invalid table position. Supported values are:"
                " TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT."
            )

        self.table_position = table_position
        self.table_color = table_color
        self.table_margin = table_margin
        self.table_padding = table_padding
        self.table_max_width = table_max_width
        self.text_color = text_color
        self.text_scale = text_scale
        self.text_thickness = text_thickness
        self.force_draw_class_ids = force_draw_class_ids

    @_ensure_cv2_drawable_scene
    def annotate(
        self,
        frame: npt.NDArray[np.uint8],
        line_zones: list[LineZone],
        line_zone_labels: list[str] | None = None,
    ) -> npt.NDArray[np.uint8]:
        """Draws a table with the number of objects of each class that crossed each
        line.

        Args:
            frame: The image on which the table will be drawn.
            line_zones: The line zones to be annotated.
            line_zone_labels: The labels, one for each line zone. If not
                provided, the default labels will be used.

        Returns:
            The image with the table drawn on it.

        Raises:
            ValueError: If OpenCV needs a copy of the frame view and its strides
                cannot establish that its pixels occupy disjoint memory.
        """
        if line_zone_labels is None:
            line_zone_labels = [f"Line {i + 1}:" for i in range(len(line_zones))]
        if len(line_zones) != len(line_zone_labels):
            raise ValueError("The number of line zones and their labels must match.")

        text_lines = ["Line Crossings:"]
        for line_zone, line_zone_label in zip(line_zones, line_zone_labels):
            text_lines.append(line_zone_label)
            class_id_to_name = line_zone.class_id_to_name

            for direction, count_per_class in [
                ("In", line_zone.in_count_per_class),
                ("Out", line_zone.out_count_per_class),
            ]:
                if not count_per_class:
                    continue

                text_lines.append(f" {direction}:")
                for class_id, count in count_per_class.items():
                    if self.force_draw_class_ids:
                        class_name = str(class_id)
                    elif class_id is None:
                        class_name = "None"
                    else:
                        class_name = class_id_to_name.get(class_id, str(class_id))
                    text_lines.append(f"  {class_name}: {count}")

        table_width, table_height = 0, 0
        for line in text_lines:
            text_width, text_height = cv2.getTextSize(
                line, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
            )[0]
            text_height += TEXT_MARGIN
            table_width = max(table_width, text_width)
            table_height += text_height

        table_width += 2 * self.table_padding
        table_height += 2 * self.table_padding
        table_max_height = frame.shape[0] - 2 * self.table_margin
        table_height = min(table_height, table_max_height)
        table_width = min(table_width, self.table_max_width)

        position_map = {
            Position.TOP_LEFT: (self.table_margin, self.table_margin),
            Position.TOP_RIGHT: (
                frame.shape[1] - table_width - self.table_margin,
                self.table_margin,
            ),
            Position.BOTTOM_LEFT: (
                self.table_margin,
                frame.shape[0] - table_height - self.table_margin,
            ),
            Position.BOTTOM_RIGHT: (
                frame.shape[1] - table_width - self.table_margin,
                frame.shape[0] - table_height - self.table_margin,
            ),
        }
        table_x1, table_y1 = position_map[self.table_position]

        table_rect = Rect(
            x=table_x1, y=table_y1, width=table_width, height=table_height
        )
        frame = draw_rectangle(
            scene=frame, rect=table_rect, color=self.table_color, thickness=-1
        )

        for i, line in enumerate(text_lines):
            _, text_height = cv2.getTextSize(
                line, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
            )[0]
            text_height += TEXT_MARGIN
            anchor_x = table_x1 + self.table_padding
            anchor_y = table_y1 + self.table_padding + (i + 1) * text_height

            _draw_antialiased(
                frame,
                self.text_color.as_bgr(),
                lambda image, color: cv2.putText(
                    image,
                    line,
                    (anchor_x, anchor_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    self.text_scale,
                    color,
                    self.text_thickness,
                    lineType=cv2.LINE_AA,
                ),
            )

        return frame
