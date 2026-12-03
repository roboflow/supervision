import math
import os
from collections.abc import Callable, Iterable
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision.draw.color import Color
from supervision.geometry.core import (
    CoordinatesTransformation,
    Point,
    Rect,
    _transform_points,
)
from supervision.utils.conversion import (
    _draw_into_region,
    _draw_into_scene,
    _needs_contiguous_copy,
    _opencv_can_draw_into,
    _reject_overlapping_pixels,
)

#: Annotation for the nested drawing callbacks, built once: an inline
#: `npt.NDArray[np.uint8]` would be evaluated on every call that defines them.
_UInt8Image = npt.NDArray[np.uint8]

#: Largest absolute pixel coordinate a mapped point may have and still be drawn: it
#: fits int32 for OpenCV and bounds OpenCV `fillPoly` work, which grows with the
#: coordinate magnitude; the NumPy fallback clips shapes to the canvas.
_MAX_DRAWING_COORDINATE = 2**20


def _map_to_drawing_coordinates(
    points: npt.NDArray[np.number],
    coord_transform: CoordinatesTransformation,
) -> npt.NDArray[np.float64] | None:
    """Map reference-frame `(N, 2)` points into the current frame for drawing.

    Returns the mapped points unrounded, or `None` when any of them is non-finite
    or beyond `_MAX_DRAWING_COORDINATE`, so the caller skips the whole shape
    instead of distorting it by dropping vertices. `points` is copied first, so a
    transform that edits its input in place cannot change the zone.

    Only those points are skipped. A homography can map points behind the camera
    to finite but mirrored coordinates, for example when it clamps a tiny `w`
    instead of returning NaN; this protocol cannot detect that, so a zone crossing
    the horizon may be drawn folded.

    Raises:
        ValueError: If `coord_transform` does not return one point per input point.
    """
    points_copy = np.array(points, dtype=np.float64)
    mapped = _transform_points(points_copy, coord_transform.abs_to_rel)
    # Checked unrounded so rounding cannot pull an out-of-range point inside.
    if not np.isfinite(mapped).all():
        return None
    if (np.abs(mapped) > _MAX_DRAWING_COORDINATE).any():
        return None
    return mapped


def _color_for_canvas(
    color_bgr: tuple[int, int, int], canvas: npt.NDArray[np.uint8]
) -> tuple[int, ...]:
    """Return the color as the pixel value OpenCV drawing writes to `canvas`.

    A grayscale canvas, shaped ``(H, W)`` or ``(H, W, 1)``, takes the first (blue)
    channel, as ``cv2.rectangle`` and ``cv2.fillPoly`` do, so masks match the boxes and
    polygons other annotators draw on the same scene. A BGRA canvas gets an opaque
    alpha, because OpenCV pads a 3-value color with 0 and would leave the drawn pixels
    fully transparent.
    """
    if canvas.ndim == 2 or canvas.shape[2] == 1:
        return color_bgr[:1]
    if canvas.shape[2] == 4:
        return (*color_bgr, 255)
    return color_bgr


def _color_for_scene(color: Color, scene: npt.NDArray[np.uint8]) -> tuple[int, ...]:
    """Return `color` as the value OpenCV should draw on `scene`.

    Delegates to :func:`_color_for_canvas`: a BGRA scene, shaped ``(H, W, 4)``, takes
    the color with an opaque alpha, because OpenCV fills the alpha a BGR color lacks
    with 0 and would make whatever it draws transparent.
    """
    return _color_for_canvas(color.as_bgr(), scene)


def _has_transparency(scene: npt.NDArray[np.uint8]) -> bool:
    """Return whether `scene` is BGRA with at least one pixel that is not opaque."""
    return scene.ndim == 3 and scene.shape[2] == 4 and bool(scene[..., 3].min() < 255)


def _fill_over_bgra(
    scene: npt.NDArray[np.uint8],
    coverage: npt.NDArray[np.uint8],
    color: Color,
    opacity: float,
) -> None:
    """Blend `color` into the pixels of a BGRA `scene` that `coverage` marks.

    Blending the four channels like colors darkens a fill on a transparent pixel,
    because the hidden color under it is mixed in. The fill is composited over the
    scene's alpha instead, in place, and only inside the box the shape covers.

    Args:
        scene: BGRA scene of shape `(H, W, 4)`.
        coverage: Mask of shape `(H, W)`, non-zero where the shape is.
        color: The fill color.
        opacity: The fill opacity in `[0, 1]`.
    """
    rows = np.flatnonzero(coverage.any(axis=1))
    columns = np.flatnonzero(coverage.any(axis=0))
    if rows.size == 0:
        return
    box = np.s_[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    region = scene[box]
    covered = coverage[box] > 0
    composited = _composite_over_bgra(
        region,
        np.full((*covered.shape, 3), color.as_bgr(), dtype=np.float32),
        np.where(covered[..., np.newaxis], np.float32(opacity), np.float32(0)),
    )
    region[covered] = composited[covered]


def _touched_region(
    xs: Iterable[float], ys: Iterable[float], margin: int
) -> tuple[int, int, int, int] | None:
    """Return the integer box around the points, grown by `margin` on every side.

    The margin covers line thickness and anti-aliasing, so it must be at least as wide
    as anything the drawing can paint outside the points. None, for the whole scene,
    is returned when a coordinate is NaN or outside the int32 range: OpenCV must
    validate the original coordinates, because shifting them into the region could
    turn a coordinate it rejects into one it draws.
    """
    x_values, y_values = list(xs), list(ys)
    int32_range = np.iinfo(np.int32)
    if not all(
        int32_range.min <= value <= int32_range.max for value in x_values + y_values
    ):
        return None
    return (
        math.floor(min(x_values)) - margin,
        math.floor(min(y_values)) - margin,
        math.ceil(max(x_values)) + margin + 1,
        math.ceil(max(y_values)) + margin + 1,
    )


def _polygon_region(
    polygon: npt.NDArray[np.int_], margin: int
) -> tuple[int, int, int, int] | None:
    """Return the box around `polygon` grown by `margin`, or None for the whole scene.

    None is returned when the box is uncertain: no vertices, a last axis that is not
    two coordinates, vertices that are not native integers, or coordinates outside
    the int32 range, which OpenCV narrows or rejects.
    """
    points = np.asarray(polygon)
    int32_range = np.iinfo(np.int32)
    if (
        points.size == 0
        or points.shape[-1] != 2
        or points.dtype.kind not in "iu"
        or not points.dtype.isnative
        or points.min() < int32_range.min
        or points.max() > int32_range.max
    ):
        return None
    points = points.reshape(-1, 2)
    # Only the extremes matter, and converting every vertex to Python would cost more
    # than the region copy saves for a dense polygon.
    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)
    return _touched_region((int(x_min), int(x_max)), (int(y_min), int(y_max)), margin)


def _shift_polygon(
    polygon: npt.NDArray[np.int_], offset: tuple[int, int]
) -> npt.NDArray[np.int_]:
    """Return `polygon` moved by `-offset`, or `polygon` itself for a zero offset."""
    if offset == (0, 0):
        return polygon
    return polygon - np.asarray(offset, dtype=polygon.dtype)


def _pixels_may_overlap(scene: npt.NDArray[np.uint8]) -> bool:
    """Check whether pixels of `scene` may share memory, as in broadcast views."""
    if scene.flags.c_contiguous:
        return False
    try:
        _reject_overlapping_pixels(scene)
    except ValueError:
        return True
    return False


def _covers_half_of_scene(
    scene: npt.NDArray[np.uint8], region: tuple[int, int, int, int] | None
) -> bool:
    """Check whether `region`, clipped to `scene`, covers at least half of it.

    The region blend keeps two region-sized copies, so above half the scene it would
    allocate more than the whole-scene blend's single copy.
    """
    if region is None:
        return True
    height, width = scene.shape[:2]
    region_width = min(region[2], width) - max(region[0], 0)
    region_height = min(region[3], height) - max(region[1], 0)
    if region_width <= 0 or region_height <= 0:
        return True
    return bool(2 * region_width * region_height >= width * height)


def _blends_in_place_with_strided_rows(scene: npt.NDArray[np.uint8]) -> bool:
    """Check whether OpenCV would blend into `scene` in place across strided rows.

    OpenCV draws directly into crops and row steps, but its blend rounds a few pixels of
    such rows differently from a contiguous copy, so they keep the whole-scene blend.
    """
    return (
        cv2.BACKEND_NAME == "opencv"
        and not scene.flags.c_contiguous
        and _opencv_can_draw_into(scene)
    )


def _blend_filled_region(
    scene: npt.NDArray[np.uint8],
    region: tuple[int, int, int, int] | None,
    fill: Callable[[npt.NDArray[np.uint8], tuple[int, int]], object],
    opacity: float,
) -> None:
    """Blend a filled shape into `scene`, working only on the shape's region.

    Raises:
        ValueError: If OpenCV is the backend and pixels of `scene` may share memory,
            such as rows that overlap. OpenCV's `addWeighted` corrupts memory when its
            destination has overlapping rows, so such scenes are rejected before any
            blending. The NumPy backend blends them over the whole scene as before.
    """
    may_overlap = isinstance(scene, np.ndarray) and _pixels_may_overlap(scene)
    if may_overlap and cv2.BACKEND_NAME == "opencv" and scene.flags.writeable:
        _reject_overlapping_pixels(scene)
    if (
        may_overlap
        or type(scene) is not np.ndarray
        or scene.dtype != np.uint8
        or scene.ndim not in (2, 3)
        or not scene.flags.writeable
        or _covers_half_of_scene(scene, region)
        or not 0 <= opacity <= 1
        or _blends_in_place_with_strided_rows(scene)
    ):
        # Keep the whole-scene blend for array subclasses, other dtypes and ranks,
        # read-only inputs, large shapes, opacity outside [0, 1] and crops OpenCV
        # blends in place: masked arrays keep their mask, float images round as
        # before, read-only inputs fail as before, a large region would copy more
        # than this, such an opacity changes pixels outside the shape too, and
        # OpenCV rounds the rows of a crop slightly differently from a copy.
        filled_scene = scene.copy()
        fill(filled_scene, (0, 0))
        _draw_into_scene(
            lambda drawable: cv2.addWeighted(
                filled_scene, opacity, drawable, 1 - opacity, gamma=0, dst=drawable
            ),
            scene,
        )
        return

    def blend(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Fill a scratch copy of the region and blend it back at `opacity`."""
        # Blend contiguous copies: OpenCV rounds the end of each row of a strided
        # crop differently, which would change pixels by one against the full frame.
        original = np.ascontiguousarray(destination)
        filled = original.copy()
        fill(filled, offset)
        blended = cv2.addWeighted(
            filled, opacity, original, 1 - opacity, gamma=0, dst=filled
        )
        # OpenCV returns (H, W) for a single-channel (H, W, 1) input.
        destination[...] = blended.reshape(destination.shape)

    _draw_into_region(scene, region, blend, crop=True)


_Region = tuple[int, int, int, int]
#: Points, a margin around their box and whether only the box outline is drawn.
_ShapeExtent = tuple[Iterable[float], Iterable[float], int, bool]
_Shape = tuple[_ShapeExtent | None, Callable[[_UInt8Image, tuple[int, int]], object]]


class _RegionsUnusable(Exception):
    """Raised when :func:`~supervision.draw.utils._draw_shapes` must use a scene copy.

    Its shapes are then drawn on a copy of the whole scene, which is written back.

    Example:
        ```pycon
        >>> isinstance(_RegionsUnusable("unknown region"), Exception)
        True

        ```
    """


def _shape_regions(
    xs: Iterable[float], ys: Iterable[float], margin: int, outline: bool
) -> list[_Region] | None:
    """Return the box around the points grown by `margin`, or for an `outline` of that
    box, its border strips reaching `margin` inside and outside each edge.

    Returns `None` when the box is unknown, such as for NaN coordinates.

    Example:
        ```pycon
        >>> _shape_regions((1, 3), (2, 4), margin=1, outline=False)
        [(0, 1, 5, 6)]

        ```
    """
    box = _touched_region(xs, ys, margin)
    if box is None:
        return None
    x_min, y_min, x_max, y_max = box
    depth = 2 * margin + 1
    if not outline or x_max - x_min <= 2 * depth or y_max - y_min <= 2 * depth:
        return [(x_min, y_min, x_max, y_max)]
    return [
        (x_min, y_min, x_max, y_min + depth),
        (x_min, y_max - depth, x_max, y_max),
        (x_min, y_min + depth, x_min + depth, y_max - depth),
        (x_max - depth, y_min + depth, x_max, y_max - depth),
    ]


def _draw_all(
    scene: npt.NDArray[np.uint8], shapes: Callable[[], Iterable[_Shape]]
) -> npt.NDArray[np.uint8]:
    """Draw every shape `shapes()` yields directly on `scene`.

    Example:
        ```pycon
        >>> scene = np.zeros((2, 2), dtype=np.uint8)
        >>> def shapes():
        ...     yield None, lambda image, offset: image.fill(7)
        >>> _draw_all(scene, shapes).tolist()
        [[7, 7], [7, 7]]

        ```
    """
    for _, draw in shapes():
        draw(scene, (0, 0))
    return scene


def _draw_shapes(
    scene: npt.NDArray[np.uint8], shapes: Callable[[], Iterable[_Shape]]
) -> npt.NDArray[np.uint8]:
    """Draw the shapes `shapes()` yields on `scene`, copying only what they touch.

    Each shape is ``(extent, draw)``. `draw` is called with a destination and the
    ``(x, y)`` offset of its top-left pixel in the scene, and shifts its coordinates by
    it. The regions :func:`~supervision.draw.utils._shape_regions` builds from `extent`
    hold every pixel `draw` can change; None means the whole scene. Scenes OpenCV can
    draw into get each shape as it is yielded, and empty views are drawn on a copy. On
    other views, every shape is yielded and its regions are checked before anything is
    written. If a region is unknown or the regions cover half of the scene, `shapes()`
    is called again and drawn on a copy of the whole scene as before; the annotators'
    generators have no side effects. Otherwise each shape is drawn on a copy of its
    region that is written back, and if a draw raises, the regions already written are
    restored, so an error leaves the view unchanged.

    Raises:
        ValueError: If `scene` is a view whose pixels may share memory.

    Example:
        ```pycon
        >>> scene = np.zeros((32, 32, 3), dtype=np.uint8)[..., ::-1]
        >>> offsets = []
        >>> def draw(image, offset):
        ...     offsets.append(offset)
        ...     image[10 - offset[1], 10 - offset[0]] = 255
        >>> def shapes():
        ...     yield ((10,), (10,), 1, False), draw
        >>> _ = _draw_shapes(scene, shapes)
        >>> offsets == ([(9, 9)] if cv2._IS_CV2_AVAILABLE else [(0, 0)])
        True
        >>> scene[10, 10].tolist()
        [255, 255, 255]

        ```
    """
    if not isinstance(scene, np.ndarray) or not _needs_contiguous_copy(scene):
        return _draw_all(scene, shapes)
    if scene.size == 0:
        # Every shape is outside an empty scene, so planning would skip them all
        # instead of letting OpenCV accept or reject the scene.
        return cast(
            npt.NDArray[np.uint8],
            _draw_into_scene(lambda copy: _draw_all(copy, shapes), scene),
        )
    _reject_overlapping_pixels(scene)
    height, width = scene.shape[:2]
    patches: list[tuple[_Region, Callable[[_UInt8Image, tuple[int, int]], object]]]
    patches = []
    # Each region is copied and written back, so once the copied area reaches half
    # of the scene, one copy of the whole scene is cheaper.
    budget = width * height
    # Shapes entirely outside the scene are drawn on a one-pixel scratch image, so
    # OpenCV still validates their arguments before anything is written.
    scratch = np.zeros((1, 1, *scene.shape[2:]), dtype=scene.dtype)
    try:
        for extent, draw in shapes():
            regions = None if extent is None else _shape_regions(*extent)
            if regions is None or any(
                abs(value) > _MAX_DRAWING_COORDINATE
                for region in regions
                for value in region
            ):
                raise _RegionsUnusable("the region is unknown")
            for x_min, y_min, x_max, y_max in regions:
                clipped: _Region = (
                    max(x_min, 0),
                    max(y_min, 0),
                    min(x_max, width),
                    min(y_max, height),
                )
                if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
                    budget -= 2 * (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
                    if budget <= 0:
                        raise _RegionsUnusable("the regions cover half of the scene")
                    patches.append((clipped, draw))
                else:
                    draw(scratch, (x_min, y_min))
    except Exception:
        # Unusable regions, or an error while preparing a shape: nothing is written
        # yet, so the whole-scene path replays the shapes in draw order and raises
        # the same error, in the same order, as drawing on a contiguous copy.
        return cast(
            npt.NDArray[np.uint8],
            _draw_into_scene(lambda copy: _draw_all(copy, shapes), scene),
        )
    written: list[tuple[_UInt8Image, _UInt8Image]] = []
    try:
        for (x_min, y_min, x_max, y_max), draw in patches:
            destination = scene[y_min:y_max, x_min:x_max]
            original = destination.copy()
            patch = original.copy()
            draw(patch, (x_min, y_min))
            # Recorded before the write, so a failure during it is also undone.
            written.append((destination, original))
            destination[...] = patch
    except BaseException:
        # Regions may overlap, so they are restored in reverse order.
        for destination, original in reversed(written):
            destination[...] = original
        raise
    return scene


def draw_line(
    scene: npt.NDArray[np.uint8],
    start: Point,
    end: Point,
    color: Color = Color.ROBOFLOW,
    thickness: int = 2,
) -> npt.NDArray[np.uint8]:
    """Draws a line on a given scene.

    Args:
        scene: The scene on which the line will be drawn
        start: The starting point of the line
        end: The end point of the line
        color: The color of the line, defaults to Color.ROBOFLOW
        thickness: The thickness of the line

    Returns:
        The scene with the line drawn on it

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_line
        >>> from supervision.draw.color import Color
        >>> from supervision.geometry.core import Point
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> scene = draw_line(
        ...     scene, start=Point(x=10, y=10), end=Point(x=90, y=90), color=Color.RED
        ... )
        >>> scene.shape
        (100, 100, 3)

        ```
    """
    (x_start, y_start), (x_end, y_end) = start.as_xy_int_tuple(), end.as_xy_int_tuple()

    def draw(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the line on `destination`, whose top-left pixel is at `offset`."""
        x_offset, y_offset = offset
        cv2.line(
            destination,
            (x_start - x_offset, y_start - y_offset),
            (x_end - x_offset, y_end - y_offset),
            _color_for_scene(color, destination),
            thickness=thickness,
        )

    _draw_into_region(
        scene,
        lambda: _touched_region((x_start, x_end), (y_start, y_end), abs(thickness) + 2),
        draw,
    )
    return scene


def draw_rectangle(
    scene: npt.NDArray[np.uint8],
    rect: Rect,
    color: Color = Color.ROBOFLOW,
    thickness: int = 2,
) -> npt.NDArray[np.uint8]:
    """Draws a rectangle on an image.

    Args:
        scene: The scene on which the rectangle will be drawn
        rect: The rectangle to be drawn
        color: The color of the rectangle
        thickness: The thickness of the rectangle border

    Returns:
        The scene with the rectangle drawn on it

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_rectangle
        >>> from supervision.draw.color import Color
        >>> from supervision.geometry.core import Rect
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> rect = Rect(x=10, y=10, width=50, height=30)
        >>> scene = draw_rectangle(scene, rect, color=Color.RED)
        >>> scene.shape
        (100, 100, 3)

        ```
    """
    (x_min, y_min), (x_max, y_max) = (
        rect.top_left.as_xy_int_tuple(),
        rect.bottom_right.as_xy_int_tuple(),
    )

    def draw(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the rectangle on `destination`, whose top-left pixel is at `offset`."""
        x_offset, y_offset = offset
        cv2.rectangle(
            destination,
            (x_min - x_offset, y_min - y_offset),
            (x_max - x_offset, y_max - y_offset),
            _color_for_scene(color, destination),
            thickness=thickness,
        )

    _draw_into_region(
        scene,
        lambda: _touched_region((x_min, x_max), (y_min, y_max), abs(thickness) + 2),
        draw,
    )
    return scene


def draw_filled_rectangle(
    scene: npt.NDArray[np.uint8],
    rect: Rect,
    color: Color = Color.ROBOFLOW,
    opacity: float = 1,
) -> npt.NDArray[np.uint8]:
    """Draws a filled rectangle on an image.

    Args:
        scene: The scene on which the rectangle will be drawn
        rect: The rectangle to be drawn
        color: The color of the rectangle
        opacity: The opacity of rectangle when drawn on the scene.

    Returns:
        The scene with the rectangle drawn on it

    Raises:
        ValueError: If OpenCV is the backend, `opacity` is below 1 and the pixels of
            a writable `scene` may share memory, such as rows that overlap. Scenes
            with transparent BGRA pixels use NumPy compositing and are not rejected
            by this check.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_filled_rectangle
        >>> from supervision.draw.color import Color
        >>> from supervision.geometry.core import Rect
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> rect = Rect(x=10, y=10, width=50, height=30)
        >>> scene = draw_filled_rectangle(scene, rect, color=Color.RED, opacity=0.5)
        >>> scene.shape
        (100, 100, 3)

        ```
    """
    if scene.size == 0:
        # A zero-size scene has no pixel to fill, and the transparency check
        # below cannot reduce its empty alpha plane, so return it as it is.
        return scene
    if opacity == 1:
        draw_rectangle(scene, rect, color, thickness=-1)
    elif _has_transparency(scene):
        # OpenCV draws only the mask. Write covered pixels directly to the view.
        coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
        cv2.rectangle(
            coverage,
            rect.top_left.as_xy_int_tuple(),
            rect.bottom_right.as_xy_int_tuple(),
            (255,),
            -1,
        )
        _fill_over_bgra(scene, coverage, color, opacity)
    else:
        (x_min, y_min), (x_max, y_max) = (
            rect.top_left.as_xy_int_tuple(),
            rect.bottom_right.as_xy_int_tuple(),
        )

        def fill(destination: _UInt8Image, offset: tuple[int, int]) -> None:
            """Fill the rectangle on `destination`, whose top-left is at `offset`."""
            x_offset, y_offset = offset
            cv2.rectangle(
                destination,
                (x_min - x_offset, y_min - y_offset),
                (x_max - x_offset, y_max - y_offset),
                _color_for_scene(color, destination),
                -1,
            )

        region = _touched_region((x_min, x_max), (y_min, y_max), 2)
        _blend_filled_region(scene, region, fill, opacity)

    return scene


def draw_rounded_rectangle(
    scene: npt.NDArray[np.uint8],
    rect: Rect,
    color: Color,
    border_radius: int,
) -> npt.NDArray[np.uint8]:
    """Draws a rounded rectangle on an image.

    Args:
        scene: The image on which the rounded rectangle will be drawn.
        rect: The rectangle to be drawn.
        color: The color of the rounded rectangle.
        border_radius: The radius of the corner rounding in pixels. Values <= 0
            (or values clamped to 0 when the rectangle is too small) draw a
            plain filled rectangle with square corners. Note: previously,
            a negative value that remained negative after clamping would raise
            ``cv2.error``; it now draws square corners silently.

    Returns:
        The image with the rounded rectangle drawn on it.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_rounded_rectangle
        >>> from supervision.draw.color import Color
        >>> from supervision.geometry.core import Rect
        >>> scene = np.zeros((200, 300, 3), dtype=np.uint8)
        >>> rect = Rect(x=20, y=30, width=120, height=80)
        >>> scene = draw_rounded_rectangle(scene, rect, Color.RED, border_radius=0)
        >>> scene.shape
        (200, 300, 3)

        ```
    """
    x1, y1, x2, y2 = rect.as_xyxy_int_tuple()
    width, height = x2 - x1, y2 - y1
    border_radius = min(border_radius, min(width, height) // 2)

    def draw(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the shape on `destination`, whose top-left pixel is at `offset`."""
        x_offset, y_offset = offset
        left, top = x1 - x_offset, y1 - y_offset
        right, bottom = x2 - x_offset, y2 - y_offset
        fill_color = _color_for_scene(color, destination)
        if border_radius <= 0:
            # square corners: a single fill rectangle (the common default), rather
            # than two rectangles plus four zero-radius corner circles
            cv2.rectangle(
                img=destination,
                pt1=(left, top),
                pt2=(right, bottom),
                color=fill_color,
                thickness=-1,
            )
            return
        rectangle_coordinates = [
            ((left + border_radius, top), (right - border_radius, bottom)),
            ((left, top + border_radius), (right, bottom - border_radius)),
        ]
        circle_centers = [
            (left + border_radius, top + border_radius),
            (right - border_radius, top + border_radius),
            (left + border_radius, bottom - border_radius),
            (right - border_radius, bottom - border_radius),
        ]
        for coordinates in rectangle_coordinates:
            cv2.rectangle(
                img=destination,
                pt1=coordinates[0],
                pt2=coordinates[1],
                color=fill_color,
                thickness=-1,
            )
        for center in circle_centers:
            cv2.circle(
                img=destination,
                center=center,
                radius=border_radius,
                color=fill_color,
                thickness=-1,
            )

    _draw_into_region(scene, lambda: _touched_region((x1, x2), (y1, y2), 2), draw)
    return scene


def draw_polygon(
    scene: npt.NDArray[np.uint8],
    polygon: npt.NDArray[np.int_],
    color: Color = Color.ROBOFLOW,
    thickness: int = 2,
) -> npt.NDArray[np.uint8]:
    """Draw a polygon on a scene.

    Args:
        scene: The scene to draw the polygon on.
        polygon: The polygon to be drawn, given as a list of vertices.
        color: The color of the polygon. Defaults to Color.ROBOFLOW.
        thickness: The thickness of the polygon lines, by default 2.

    Returns:
        The scene with the polygon drawn on it.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_polygon
        >>> from supervision.draw.color import Color
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> polygon = np.array([[10, 10], [90, 10], [90, 90], [10, 90]])
        >>> scene = draw_polygon(scene, polygon, color=Color.RED)
        >>> scene.shape
        (100, 100, 3)

        ```
    """

    def draw(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the outline on `destination`, whose top-left pixel is at `offset`."""
        cv2.polylines(
            destination,
            [_shift_polygon(polygon, offset)],
            isClosed=True,
            color=_color_for_scene(color, destination),
            thickness=thickness,
        )

    _draw_into_region(scene, lambda: _polygon_region(polygon, abs(thickness) + 2), draw)
    return scene


def draw_filled_polygon(
    scene: npt.NDArray[np.uint8],
    polygon: npt.NDArray[np.int_],
    color: Color = Color.ROBOFLOW,
    opacity: float = 1,
) -> npt.NDArray[np.uint8]:
    """Draw a filled polygon on a scene.

    Args:
        scene: The scene to draw the polygon on.
        polygon: The polygon to be drawn, given as a list of vertices.
        color: The color of the polygon. Defaults to Color.ROBOFLOW.
        opacity: The opacity of polygon when drawn on the scene.

    Returns:
        The scene with the polygon drawn on it.

    Raises:
        ValueError: If OpenCV is the backend, `opacity` is below 1 and the pixels of
            a writable `scene` may share memory, such as rows that overlap. Scenes
            with transparent BGRA pixels use NumPy compositing and are not rejected
            by this check.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_filled_polygon
        >>> from supervision.draw.color import Color
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> polygon = np.array([[10, 10], [90, 10], [90, 90], [10, 90]])
        >>> scene = draw_filled_polygon(scene, polygon, color=Color.RED, opacity=0.5)
        >>> scene.shape
        (100, 100, 3)

        ```
    """
    if scene.size == 0:
        # A zero-size scene has no pixel to fill, and the transparency check
        # below cannot reduce its empty alpha plane, so return it as it is.
        return scene

    def fill(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Fill the polygon on `destination`, whose top-left pixel is at `offset`."""
        cv2.fillPoly(
            destination,
            [_shift_polygon(polygon, offset)],
            color=_color_for_scene(color, destination),
        )

    if opacity == 1:
        _draw_into_region(scene, lambda: _polygon_region(polygon, 2), fill)
    elif _has_transparency(scene):
        coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
        cv2.fillPoly(coverage, [polygon], color=(255,))
        _fill_over_bgra(scene, coverage, color, opacity)
    else:
        _blend_filled_region(scene, _polygon_region(polygon, 2), fill, opacity)

    return scene


def draw_text(
    scene: npt.NDArray[np.uint8],
    text: str,
    text_anchor: Point,
    text_color: Color = Color.BLACK,
    text_scale: float = 0.5,
    text_thickness: int = 1,
    text_padding: int = 10,
    text_font: int = cv2.FONT_HERSHEY_SIMPLEX,
    background_color: Color | None = None,
) -> npt.NDArray[np.uint8]:
    """Draw text with background on a scene.

    Args:
        scene: A numpy ndarray representing the image, typically of shape
            (H, W, 3) for a color BGR image or (H, W) for grayscale,
            with dtype uint8.
        text: The text to be drawn.
        text_anchor: The anchor point for the text, represented as a
            Point object with x and y attributes.
        text_color: The color of the text. Defaults to black.
        text_scale: The scale of the text. Defaults to 0.5.
        text_thickness: The thickness of the text. Defaults to 1.
        text_padding: The amount of padding to add around the text
            when drawing a rectangle in the background. Defaults to 10.
        text_font: The font to use for the text.
            Defaults to cv2.FONT_HERSHEY_SIMPLEX.
        background_color: The color of the background rectangle,
            if one is to be drawn. Defaults to None.

    Returns:
        The input scene with the text drawn on it.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.geometry.core import Point
        >>> from supervision.draw.utils import draw_text
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> text_anchor = Point(x=50, y=50)
        >>> scene = draw_text(
        ...     scene=scene, text="Hello, world!", text_anchor=text_anchor
        ... )
        >>> scene.shape
        (100, 100, 3)

        ```
    """
    (text_width, text_height), text_baseline = cv2.getTextSize(
        text=text,
        fontFace=text_font,
        fontScale=text_scale,
        thickness=text_thickness,
    )

    text_anchor_x, text_anchor_y = text_anchor.as_xy_int_tuple()

    text_rect = Rect(
        x=text_anchor_x - text_width // 2,
        y=text_anchor_y - text_height // 2,
        width=text_width,
        height=text_height,
    ).pad(text_padding)

    text_origin = (text_anchor_x - text_width // 2, text_anchor_y + text_height // 2)
    if scene.ndim == 3 and scene.shape[2] == 4:
        if background_color is not None:
            draw_filled_rectangle(scene, text_rect, background_color)
        # OpenCV 5 writes glyph coverage into the alpha channel even for an opaque
        # color, so draw the colors and the coverage separately, and only on the
        # part of the scene the glyphs can reach.
        # Glyphs also reach below the baseline, by more than the text height when
        # the text has a newline, so the margin includes the baseline.
        margin = abs(text_height) + abs(text_baseline) + text_thickness + 2
        if text_scale < 0:
            # Negative scales mirror the glyphs around the origin, but OpenCV's
            # size for a negative scale can lose the text height. Bound the mirror
            # image of the positive-scale box on both sides of the origin instead.
            (width, height), baseline = cv2.getTextSize(
                text=text,
                fontFace=text_font,
                fontScale=-text_scale,
                thickness=text_thickness,
            )
            reach = height + baseline + text_thickness + 2
            x_start = text_origin[0] - width - reach
            x_end = text_origin[0] + width + reach
            y_start = text_origin[1] - height - reach
            y_end = text_origin[1] + height + reach
        else:
            x_start, x_end = sorted((text_origin[0], text_origin[0] + text_width))
            y_start, y_end = sorted((text_origin[1], text_origin[1] - text_height))
            x_start, y_start = x_start - margin, y_start - margin
            x_end, y_end = x_end + margin, y_end + margin
        x_min = max(x_start, 0)
        y_min = max(y_start, 0)
        x_max = min(x_end, scene.shape[1])
        y_max = min(y_end, scene.shape[0])
        if x_min >= x_max or y_min >= y_max:
            return scene
        region = scene[y_min:y_max, x_min:x_max]
        bgr = np.ascontiguousarray(region[..., :3])
        coverage = np.zeros(region.shape[:2], dtype=np.uint8)
        for target, target_color in ((bgr, text_color.as_bgr()), (coverage, (255,))):
            cv2.putText(
                img=target,
                text=text,
                org=(text_origin[0] - x_min, text_origin[1] - y_min),
                fontFace=text_font,
                fontScale=text_scale,
                color=target_color,
                thickness=text_thickness,
                lineType=cv2.LINE_AA,
            )
        # An opaque pixel takes the color it has on the BGR copy. A pixel that
        # lets the background through is composited, so the glyph edges keep the
        # text color instead of fading toward the scene's hidden one.
        opaque = region[..., 3] == 255
        see_through = (coverage > 0) & ~opaque
        if see_through.any():
            composited = _composite_over_bgra(
                region,
                np.full(bgr.shape, text_color.as_bgr(), dtype=np.float32),
                coverage[..., np.newaxis].astype(np.float32) / 255.0,
            )
            region[see_through] = composited[see_through]
        region[opaque, :3] = bgr[opaque]
        return scene

    def draw_on_scene(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the background and glyphs, with `destination` starting at `offset`."""
        x_offset, y_offset = offset
        if background_color is not None:
            draw_filled_rectangle(
                destination,
                Rect(
                    x=text_rect.x - x_offset,
                    y=text_rect.y - y_offset,
                    width=text_rect.width,
                    height=text_rect.height,
                ),
                background_color,
            )
        cv2.putText(
            img=destination,
            text=text,
            org=(text_origin[0] - x_offset, text_origin[1] - y_offset),
            fontFace=text_font,
            fontScale=text_scale,
            color=text_color.as_bgr(),
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

    def text_region() -> tuple[int, int, int, int] | None:
        """Return the box the background and glyphs can touch, or `None` for all.

        Glyphs reach beyond their text box, and below the baseline by more than the text
        height when the text has a newline, so the margin covers the height, the
        baseline and the stroke. Both ends of each dimension are used because the height
        can be signed.
        """
        glyph_margin = abs(text_height) + abs(text_baseline) + text_thickness + 2
        return _touched_region(
            (
                text_origin[0],
                text_origin[0] + text_width,
                text_rect.x,
                text_rect.x + text_rect.width,
            ),
            (
                text_origin[1],
                text_origin[1] - text_height,
                text_rect.y,
                text_rect.y + text_rect.height,
            ),
            glyph_margin,
        )

    # Negative scales mirror the glyphs around the origin, and OpenCV 5.1 draws
    # non-ASCII text, such as stacked combining marks, beyond its reported size, so
    # the box above bounds neither; they keep drawing on the whole scene.
    bounded = text_scale >= 0 and text.isascii()
    _draw_into_region(scene, text_region if bounded else None, draw_on_scene)
    return scene


def _overlay_in_scene_channels(
    bgr: npt.NDArray[np.uint8], channels: int
) -> npt.NDArray[np.uint8]:
    """Return a BGR overlay with the channel count of the scene it is drawn on.

    One channel takes the overlay's gray luminance. Four channels append an opaque
    alpha, so blending makes the drawn pixels of a BGRA scene opaque in proportion to
    the overlay's alpha.
    """
    if channels == 1:
        gray = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2GRAY)
        return cast(npt.NDArray[np.uint8], gray)[..., np.newaxis]
    if channels == 4:
        opaque = np.full((*bgr.shape[:2], 1), 255, dtype=np.uint8)
        return np.concatenate((bgr, opaque), axis=2)
    return bgr


def _composite_over_bgra(
    scene: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    alpha: npt.NDArray[np.float32],
) -> npt.NDArray[np.uint8]:
    """Composite `overlay` over a straight-alpha BGRA region.

    Colors are weighted by how much each layer shows and divided by the result's
    alpha, so a translucent draw on a transparent scene keeps its color instead of
    fading toward the scene's hidden one. Where the result has no alpha at all the
    scene's color is kept.

    Args:
        scene: BGRA region of shape `(H, W, 4)`.
        overlay: BGR pixels of shape `(H, W, 3)`.
        alpha: Overlay coverage in `[0, 1]`, of shape `(H, W, 1)`.

    Returns:
        The composited BGRA region of shape `(H, W, 4)`.
    """
    scene_colors = scene[..., :3].astype(np.float32)
    scene_weight = (1 - alpha) * (scene[..., 3:].astype(np.float32) / 255.0)
    output_alpha = alpha + scene_weight
    colors = np.divide(
        alpha * overlay + scene_weight * scene_colors,
        output_alpha,
        out=scene_colors.copy(),
        where=np.broadcast_to(output_alpha > 0, scene_colors.shape),
    )
    return cast(
        npt.NDArray[np.uint8],
        cv2.convertScaleAbs(np.dstack([colors, output_alpha * 255.0])),
    )


def _composite_coverage_over_bgra(
    scene: npt.NDArray[np.uint8],
    colors: npt.NDArray[np.uint8] | npt.NDArray[np.float32] | tuple[int, int, int],
    coverage: npt.NDArray[np.uint8] | npt.NDArray[np.float32],
    opacity: float,
) -> npt.NDArray[np.uint8]:
    """Composite drawn colors over a BGRA scene in place, by coverage times opacity.

    Only the bounding box of the covered pixels is composited, so pixels outside the
    drawn shapes are left untouched. Unlike `_fill_over_bgra`, colors may vary per
    pixel and coverage may be fractional (anti-aliased edges).

    Args:
        scene: BGRA scene of shape `(H, W, 4)`, modified in place.
        colors: BGR colors of shape `(H, W, 3)`, or one BGR color for every pixel.
        coverage: Shape coverage of shape `(H, W)`, in `[0, 255]` for `uint8` or
            `[0, 1]` for floats.
        opacity: Opacity applied on top of the coverage, in `[0, 1]`.

    Returns:
        The composited scene.
    """
    rows = np.flatnonzero(coverage.any(axis=1))
    if rows.size == 0:
        return scene
    cols = np.flatnonzero(coverage.any(axis=0))
    region = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    scale = opacity / 255.0 if coverage.dtype == np.uint8 else opacity
    alpha = coverage[region][..., None].astype(np.float32) * scale
    overlay = np.asarray(colors)
    if overlay.ndim == 3:
        overlay = overlay[region]
    scene[region] = _composite_over_bgra(scene[region], overlay, alpha)
    return scene


def _draw_antialiased(
    scene: npt.NDArray[np.uint8],
    color: tuple[int, int, int],
    draw: Callable[[npt.NDArray[np.uint8], tuple[int, ...]], object],
) -> None:
    """Draw antialiased coverage over a straight-alpha canvas."""
    if scene.ndim != 3 or scene.shape[2] != 4:
        draw(scene, _color_for_canvas(color, scene))
        return

    # Draw coverage separately so hidden RGB does not tint partially covered pixels.
    coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
    draw(coverage, (255,))
    _composite_coverage_over_bgra(scene, color, coverage, 1.0)


def draw_image(
    scene: npt.NDArray[np.uint8],
    image: str | npt.NDArray[np.uint8],
    opacity: float,
    rect: Rect,
) -> npt.NDArray[np.uint8]:
    """Draws an image onto a given scene with specified opacity and dimensions.

    Args:
        scene: Background image where the new image will be drawn: BGR shaped
            ``(H, W, 3)``, BGRA shaped ``(H, W, 4)``, or grayscale shaped
            ``(H, W)`` or ``(H, W, 1)``. A grayscale scene receives the gray
            luminance of the image. On a BGRA scene, drawn pixels also become
            opaque in proportion to the image's alpha and `opacity`.
        image: Image to draw, either a file path or an already-loaded image array.
            A 2-D grayscale image is not accepted, whether it is passed as an array
            or read from a path; convert it to BGR first, for example with
            `cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)`. A 16-bit image read from a
            path is scaled down to the 8 bits of the scene.
        opacity: Opacity of the image to be drawn.
        rect: Rectangle specifying where to draw the image.

    Returns:
        The updated scene.

    Raises:
        FileNotFoundError: If the image path does not exist.
        OSError: If the image path exists but cannot be decoded.
        ValueError: If the image is not 3-D with 3 (BGR) or 4 (BGRA) channels.
        ValueError: If the opacity is invalid.
        ValueError: If the rectangle dimensions are invalid.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.utils import draw_image
        >>> from supervision.geometry.core import Rect
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> image = np.full((40, 40, 3), 255, dtype=np.uint8)
        >>> rect = Rect(x=10, y=10, width=40, height=40)
        >>> scene = draw_image(scene, image, opacity=0.8, rect=rect)
        >>> scene.shape
        (100, 100, 3)

        ```
    """

    # Validate and load image
    if isinstance(image, str):
        if not os.path.exists(image):
            raise FileNotFoundError(f"Image path ('{image}') does not exist.")
        loaded_image = cv2.imread(image, cv2.IMREAD_UNCHANGED)
        if loaded_image is None:
            raise OSError(f"Could not decode image path ('{image}').")
        if loaded_image.dtype == np.uint16:
            # IMREAD_UNCHANGED keeps a 16-bit PNG at 16 bits, which the blend into
            # the 8-bit scene saturates to 255; keep the high byte instead.
            loaded_image = np.clip(np.rint(loaded_image / 256), 0, 255).astype(np.uint8)
        image_np = cast(npt.NDArray[np.uint8], loaded_image)
    else:
        image_np = image

    if image_np.ndim != 3 or image_np.shape[2] not in (3, 4):
        raise ValueError("Image must have 3 or 4 channels.")

    # Validate opacity
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Opacity must be between 0.0 and 1.0.")

    rect_x = int(rect.x)
    rect_y = int(rect.y)
    rect_width = int(rect.width)
    rect_height = int(rect.height)
    # Validate rectangle dimensions
    if (
        rect_x < 0
        or rect_y < 0
        or rect_x + rect_width > scene.shape[1]
        or rect_y + rect_height > scene.shape[0]
    ):
        raise ValueError("Invalid rectangle dimensions.")

    # Resize and isolate alpha channel
    image_np = cast(
        npt.NDArray[np.uint8], cv2.resize(image_np, (rect_width, rect_height))
    )
    alpha_channel = (
        image_np[:, :, 3]
        if image_np.shape[2] == 4
        else np.ones((rect_height, rect_width), dtype=image_np.dtype) * 255
    )
    alpha_scaled = cv2.convertScaleAbs(alpha_channel * opacity)

    # Perform blending
    scene_roi = scene[rect_y : rect_y + rect_height, rect_x : rect_x + rect_width]
    scene_channels = scene_roi.reshape(rect_height, rect_width, -1)
    overlay = _overlay_in_scene_channels(image_np[:, :, :3], scene_channels.shape[2])
    alpha_float = alpha_scaled.astype(np.float32) / 255.0
    if scene_channels.shape[2] == 4:
        blended_roi = _composite_over_bgra(
            scene_channels, overlay[..., :3], alpha_float[..., np.newaxis]
        )
    else:
        blended_roi = cv2.convertScaleAbs(
            (1 - alpha_float[..., np.newaxis]) * scene_channels
            + alpha_float[..., np.newaxis] * overlay
        )

    # Update the scene; OpenCV drops the axis of a one-channel result.
    scene[rect_y : rect_y + rect_height, rect_x : rect_x + rect_width] = (
        blended_roi.reshape(scene_roi.shape)
    )

    return scene


def calculate_optimal_text_scale(resolution_wh: tuple[int, int]) -> float:
    """Calculate optimal font scale based on image resolution.

    Adjusts font scale proportionally to the smallest dimension of the given image
    resolution for consistent readability.

    Args:
        resolution_wh: A tuple of `(width, height)` of the image in pixels.

    Returns:
        Recommended font scale factor.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> sv.calculate_optimal_text_scale((1920, 1080))
        1.08
        >>> sv.calculate_optimal_text_scale((640, 480))
        0.48

        ```
    """
    return min(resolution_wh) * 1e-3


def calculate_optimal_line_thickness(resolution_wh: tuple[int, int]) -> int:
    """Calculate optimal line thickness based on image resolution.

    Adjusts the line thickness for readability depending on the smallest dimension of
    the provided image resolution.

    Args:
        resolution_wh: A tuple of `(width, height)` of the image in pixels.

    Returns:
        Recommended line thickness in pixels.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> sv.calculate_optimal_line_thickness((1920, 1080))
        4
        >>> sv.calculate_optimal_line_thickness((640, 480))
        2

        ```
    """
    if min(resolution_wh) < 1080:
        return 2
    return 4
