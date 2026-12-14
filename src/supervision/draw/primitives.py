"""Draw shapes, text and overlays onto image arrays.

Purpose: Provide primitive drawing operations with shared handling for image     channel
layouts and non-contiguous NumPy views. Scope: Transform drawing coordinates, compute
affected regions and render     shapes, labels and overlays through the image backend.
Usage: Pass a NumPy scene with geometry and drawing parameters such as color, thickness
or opacity. The sizing helpers take the image resolution. Outputs: Drawing functions
write into the scene and return it. The sizing     helpers return a font scale or line
thickness. Failure: Bad overlay inputs and unsupported drawing layouts raise as
documented     by the individual operations. Used by: The package API, annotators,
keypoint annotators and detection zones.
"""

import math
import os
from collections.abc import Callable, Iterable
from functools import partial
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
from supervision.image.conversion import (
    _annotation_coverage_for,
    _annotation_coverage_for_copy,
    _draw_into_region,
    _draw_into_scene,
    _mark_annotation_coverage,
    _needs_contiguous_copy,
    _opencv_can_draw_into,
    _reject_overlapping_pixels,
)
from supervision.image.ops import (
    _color_for_canvas,
    _composite_coverage_over_bgra,
    _composite_over_bgra,
    _match_overlay_to_scene_channels,
    _resize_linear,
    _true_bounds,
    _uint16_to_uint8_high_byte,
)
from supervision.image.types import _is_bgra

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


def _color_for_scene(color: Color, scene: npt.NDArray[np.uint8]) -> tuple[int, ...]:
    """Return `color` as the value OpenCV should draw on `scene`.

    Delegates to :func:`~supervision.image.ops._color_for_canvas`. A BGRA scene, shaped
    ``(H, W, 4)``, takes the color with an opaque alpha because OpenCV fills the alpha a
    BGR color lacks with 0 and would make whatever it draws transparent.
    """
    return _color_for_canvas(color.as_bgr(), scene)


def _has_transparency(scene: npt.NDArray[np.uint8]) -> bool:
    """Return whether `scene` is BGRA with at least one pixel that is not opaque."""
    return _is_bgra(scene) and bool(scene[..., 3].min() < 255)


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
    bounds = _true_bounds(coverage)
    if bounds is None:
        return
    x_min, y_min, x_max, y_max = bounds
    box = np.s_[y_min:y_max, x_min:x_max]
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
    # Any doubt about the vertices means no region, so the caller uses the whole scene.
    if (
        # No vertices, or a last axis that is not an (x, y) pair. The empty check
        # also keeps `min()` and `max()` below from raising on an empty array.
        points.size == 0
        or points.shape[-1] != 2
        # Vertices that are not native integers leave the region uncertain.
        or points.dtype.kind not in "iu"
        or not points.dtype.isnative
        # Coordinates outside int32, which OpenCV narrows or rejects. These scan
        # the whole array, so they come after the cheap checks.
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
    # True when OpenCV would blend straight into a strided scene, which rounds a few
    # pixels differently from a contiguous copy.
    return (
        # The rounding difference comes from OpenCV's blend, so it matters only on
        # that backend.
        cv2.BACKEND_NAME == "opencv"
        # Contiguous scenes have no strided rows to round differently.
        and not scene.flags.c_contiguous
        # OpenCV can draw into this crop or row step without copying it, which is
        # what makes it blend in place.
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
    # Whole-scene blend or region blend: any operand that holds below keeps the
    # whole-scene blend, and only a scene that passes all of them blends by region.
    if (
        # Pixels that may share memory, as in broadcast views, are not blended by
        # region.
        may_overlap
        # Only plain uint8 arrays: subclasses such as masked arrays keep their mask
        # and other dtypes round as before. `type(...) is` comes first so that the
        # dtype and ndim reads below only see real NumPy arrays.
        or type(scene) is not np.ndarray
        or scene.dtype != np.uint8
        or scene.ndim not in (2, 3)
        # Read-only inputs fail as before.
        or not scene.flags.writeable
        # From half the scene up, the region blend's two region-sized copies exceed
        # the whole-scene blend's single copy.
        or _covers_half_of_scene(scene, region)
        # Opacity outside [0, 1] changes pixels outside the shape too.
        or not 0 <= opacity <= 1
        # OpenCV blends crops in place and rounds their rows slightly differently
        # from a copy.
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
    """Signal that drawing must use a copy of the scene.

    :func:`~supervision.draw.primitives._draw_shapes` draws its shapes on a copy of
    the whole scene, which is then written back.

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
    it. The regions :func:`~supervision.draw.primitives._shape_regions` builds from
    `extent` hold every pixel `draw` can change. None means the whole scene. Scenes
    OpenCV can draw into get each shape as it is yielded, and empty views are drawn on a
    copy. On other views, every shape is yielded and its regions are checked before
    anything is written. If a region is unknown or the regions cover half of the scene,
    `shapes()` is called again and drawn on a copy of the whole scene. The annotators'
    generators have no side effects. Otherwise each shape is drawn on a copy of its
    region that is written back, and if a draw raises, the regions already written are
    restored, so an error leaves the view unchanged.

    Raises:
        ValueError: If `scene` is a view OpenCV cannot draw into whose pixels may
            share memory. A view OpenCV draws into directly, such as rows that
            overlap while pixels and channels within each row stay in order, is
            drawn in place and not rejected.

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
            # Regions are unusable when a shape's box is unknown (for example NaN
            # coordinates) or has a corner too far out to draw in regions.
            if regions is None or any(
                # A corner beyond `_MAX_DRAWING_COORDINATE`, which bounds OpenCV
                # `fillPoly` work and keeps coordinates inside int32.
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
    written: list[
        tuple[
            _UInt8Image,
            _UInt8Image,
            _UInt8Image | None,
            _UInt8Image | None,
        ]
    ] = []
    try:
        for (x_min, y_min, x_max, y_max), draw in patches:
            destination = scene[y_min:y_max, x_min:x_max]
            original = destination.copy()
            patch = original.copy()
            coverage = _annotation_coverage_for(destination)
            old_coverage = coverage.copy() if coverage is not None else None
            with _annotation_coverage_for_copy(destination, patch):
                draw(patch, (x_min, y_min))
                # Recorded before the write, so a failure during it is also undone.
                written.append((destination, original, coverage, old_coverage))
                destination[...] = patch
    except BaseException:
        # Regions may overlap, so they are restored in reverse order.
        for destination, original, coverage, old_coverage in reversed(written):
            destination[...] = original
            if coverage is not None and old_coverage is not None:
                coverage[...] = old_coverage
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
        >>> from supervision.draw.primitives import draw_line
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
        coverage = _annotation_coverage_for(destination)
        if coverage is not None:
            cv2.line(
                coverage,
                (x_start - x_offset, y_start - y_offset),
                (x_end - x_offset, y_end - y_offset),
                255,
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
        >>> from supervision.draw.primitives import draw_rectangle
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
        coverage = _annotation_coverage_for(destination)
        if coverage is not None:
            cv2.rectangle(
                coverage,
                (x_min - x_offset, y_min - y_offset),
                (x_max - x_offset, y_max - y_offset),
                255,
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
        >>> from supervision.draw.primitives import draw_filled_rectangle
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
        paint_coverage = _annotation_coverage_for(scene)
        if paint_coverage is not None:
            footprint = np.zeros_like(paint_coverage)
            cv2.rectangle(footprint, (x_min, y_min), (x_max, y_max), 255, -1)
            _mark_annotation_coverage(
                paint_coverage, (footprint > 0) & (scene == color.as_bgr()[0]), opacity
            )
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
        >>> from supervision.draw.primitives import draw_rounded_rectangle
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
    coverage = _annotation_coverage_for(scene)
    if coverage is not None:
        draw_rounded_rectangle(coverage, rect, Color.WHITE, border_radius)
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
        >>> from supervision.draw.primitives import draw_polygon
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
        coverage = _annotation_coverage_for(destination)
        if coverage is not None:
            cv2.polylines(
                coverage,
                [_shift_polygon(polygon, offset)],
                isClosed=True,
                color=255,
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
        >>> from supervision.draw.primitives import draw_filled_polygon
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
        coverage = _annotation_coverage_for(destination)
        if coverage is not None:
            cv2.fillPoly(coverage, [_shift_polygon(polygon, offset)], color=(255,))

    if opacity == 1:
        _draw_into_region(scene, lambda: _polygon_region(polygon, 2), fill)
    elif _has_transparency(scene):
        coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
        cv2.fillPoly(coverage, [polygon], color=(255,))
        _fill_over_bgra(scene, coverage, color, opacity)
    else:
        paint_coverage = _annotation_coverage_for(scene)
        if paint_coverage is not None:
            footprint = np.zeros_like(paint_coverage)
            cv2.fillPoly(footprint, [polygon], color=(255,))
            _mark_annotation_coverage(
                paint_coverage, (footprint > 0) & (scene == color.as_bgr()[0]), opacity
            )
        _blend_filled_region(scene, _polygon_region(polygon, 2), fill, opacity)

    return scene


def _text_placement(
    text_anchor: Point, text_size: tuple[int, int], text_padding: int
) -> tuple[Rect, tuple[int, int]]:
    """Center the padded text box on the anchor and find its glyph origin.

    Example:
        ```pycon
        >>> rect, origin = _text_placement(Point(5, 5), (4, 2), 1)
        >>> (rect.x, rect.y, rect.width, rect.height), origin
        ((2, 3, 6, 4), (3, 6))

        ```
    """
    text_width, text_height = text_size
    text_anchor_x, text_anchor_y = text_anchor.as_xy_int_tuple()
    text_rect = Rect(
        x=text_anchor_x - text_width // 2,
        y=text_anchor_y - text_height // 2,
        width=text_width,
        height=text_height,
    ).pad(text_padding)
    text_origin = (text_anchor_x - text_width // 2, text_anchor_y + text_height // 2)
    return text_rect, text_origin


def _text_layout(
    text: str,
    text_anchor: Point,
    text_font: int,
    text_scale: float,
    text_thickness: int,
    text_padding: int,
) -> tuple[Rect, tuple[int, int], tuple[int, int], int]:
    """Lay out text centered on its anchor, measured by the active backend.

    It is the layout :func:`~supervision.draw.primitives.draw_text` draws, so code that
    bounds that paint with :func:`~supervision.draw.primitives._text_region` works on
    the same boxes.

    Args:
        text: Text to lay out, with newlines separating lines.
        text_anchor: Point the text box is centered on.
        text_font: OpenCV font face.
        text_scale: Font scale.
        text_thickness: Stroke thickness.
        text_padding: Padding between the text and its background box.

    Returns:
        The padded background box, the glyph origin of the first line, the one-line
            text size and the baseline reported by the backend's ``getTextSize``.

    Example:
        ```pycon
        >>> rect, origin, size, baseline = _text_layout(
        ...     "A", Point(50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1, 2
        ... )
        >>> rect.x < origin[0] < 50 < origin[1] < rect.y + rect.height
        True

        ```
    """
    text_size, text_baseline = cv2.getTextSize(
        text=text,
        fontFace=text_font,
        fontScale=text_scale,
        thickness=text_thickness,
    )
    # Multiline baseline includes both line advances and the last line's descent.
    extra_height = _extra_lines_height(text, text_font, text_scale, text_thickness)
    text_rect, text_origin = _text_placement(
        text_anchor, (text_size[0], text_size[1] + extra_height), text_padding
    )
    text_origin = (text_origin[0], text_origin[1] - extra_height)
    return text_rect, text_origin, text_size, text_baseline


def _extra_lines_height(
    text: str, text_font: int, text_scale: float, text_thickness: int
) -> int:
    """Return the extra background height needed for multiline text.

    `cv2.getTextSize` reports one line's height for text with line breaks and adds
    the extra lines to the baseline. For multiple lines, include the final line's
    descent as well. It is `0` for text without a second line.

    Args:
        text: Text to measure, with newlines separating lines.
        text_font: OpenCV font face.
        text_scale: Font scale.
        text_thickness: Stroke thickness.

    Returns:
        For multiline text, the distance from the first baseline to the bottom of the
            text; otherwise, `0`.

    Example:
        ```pycon
        >>> _extra_lines_height("A", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
        0
        >>> _extra_lines_height("A\\nB", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1) > 0
        True

        ```
    """
    if "\n" not in text:
        return 0
    baseline = cv2.getTextSize(text, text_font, text_scale, text_thickness)[1]
    one_line_baseline = cv2.getTextSize("A", text_font, text_scale, text_thickness)[1]
    return int(baseline) if baseline > one_line_baseline else 0


def _mirrored_text_bounds(
    text: str,
    text_origin: tuple[int, int],
    text_font: int,
    text_scale: float,
    text_thickness: int,
) -> _Region:
    """Bound glyphs drawn at a negative scale using their positive-scale size.

    Example:
        ```pycon
        >>> bounds = _mirrored_text_bounds(
        ...     "A", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, -1.0, 1
        ... )
        >>> bounds[0] < 50 < bounds[2] and bounds[1] < 50 < bounds[3]
        True

        ```
    """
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
    return x_start, y_start, x_end, y_end


def _draw_text_over_bgra(
    scene: _UInt8Image,
    bounds: _Region,
    text_origin: tuple[int, int],
    text_color: Color,
    put_glyphs: Callable[[_UInt8Image, tuple[int, int], tuple[int, ...]], None],
) -> None:
    """Rasterize and composite antialiased glyphs inside the clipped BGRA bounds.

    Example:
        ```pycon
        >>> def put_pixel(
        ...     destination: _UInt8Image,
        ...     origin: tuple[int, int],
        ...     color: tuple[int, ...],
        ... ) -> None:
        ...     '''Paint one pixel at the supplied glyph origin.'''
        ...     x, y = origin
        ...     destination[y : y + 1, x : x + 1] = color
        >>> scene = np.zeros((1, 1, 4), dtype=np.uint8)
        >>> _draw_text_over_bgra(
        ...     scene, (0, 0, 1, 1), (0, 0), Color.RED, put_pixel
        ... )
        >>> scene.tolist()
        [[[0, 0, 255, 255]]]

        ```
    """
    x_start, y_start, x_end, y_end = bounds
    x_min = max(x_start, 0)
    y_min = max(y_start, 0)
    x_max = min(x_end, scene.shape[1])
    y_max = min(y_end, scene.shape[0])
    if x_min >= x_max or y_min >= y_max:
        return
    region = scene[y_min:y_max, x_min:x_max]
    # OpenCV 5 writes glyph coverage into the alpha channel even for an opaque
    # color, so draw the colors and the coverage separately, and only on the
    # part of the scene the glyphs can reach.
    bgr = np.ascontiguousarray(region[..., :3])
    coverage = np.zeros(region.shape[:2], dtype=np.uint8)
    for target, target_color in ((bgr, text_color.as_bgr()), (coverage, (255,))):
        put_glyphs(
            target, (text_origin[0] - x_min, text_origin[1] - y_min), target_color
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


def _text_region(
    text_rect: Rect,
    text_origin: tuple[int, int],
    text_size: tuple[int, int],
    text_baseline: int,
    text_thickness: int,
) -> _Region | None:
    """Return the box the background and glyphs can touch, or `None` for all.

    Glyphs reach beyond their text box, and below the baseline by more than the text
    height when the text has a newline, so the margin covers the height, the baseline
    and the stroke. Both ends of each dimension are used because the height can be
    signed.

    Example:
        ```pycon
        >>> _text_region(Rect(0, 0, 4, 2), (0, 2), (4, 2), 1, 1)
        (-6, -6, 11, 9)

        ```
    """
    text_width, text_height = text_size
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
        text: The text to be drawn. Newlines separate lines; leading newlines and
            one trailing newline add no line on the multiline backends.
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

    Raises:
        ValueError: If `text_scale` is negative and OpenCV 5.0 is installed, since
            its text layout can abort the process at a negative scale.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.geometry.core import Point
        >>> from supervision.draw.primitives import draw_text
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> text_anchor = Point(x=50, y=50)
        >>> scene = draw_text(
        ...     scene=scene, text="Hello, world!", text_anchor=text_anchor
        ... )
        >>> scene.shape
        (100, 100, 3)
        >>> transparent = np.zeros((100, 100, 4), dtype=np.uint8)
        >>> result = draw_text(transparent, "A", Point(50, 50))
        >>> bool(result[..., 3].any())
        True

        ```
    """
    text_rect, text_origin, text_size, text_baseline = _text_layout(
        text=text,
        text_anchor=text_anchor,
        text_font=text_font,
        text_scale=text_scale,
        text_thickness=text_thickness,
        text_padding=text_padding,
    )

    def put_glyphs(
        destination: _UInt8Image, origin: tuple[int, int], color: tuple[int, ...]
    ) -> None:
        """Rasterize configured glyphs on a scene or coverage mask.

        See the BGRA example in :func:`~supervision.draw.primitives.draw_text`.
        """
        cv2.putText(
            img=destination,
            text=text,
            org=origin,
            fontFace=text_font,
            fontScale=text_scale,
            color=color,
            thickness=text_thickness,
            lineType=cv2.LINE_AA,
        )

    if _is_bgra(scene):
        if background_color is not None:
            draw_filled_rectangle(scene, text_rect, background_color)
        text_width, text_height = text_size
        # Glyphs also reach below the baseline, by more than the text height when
        # the text has a newline, so the margin includes the baseline.
        margin = abs(text_height) + abs(text_baseline) + text_thickness + 2
        if text_scale < 0:
            bounds = _mirrored_text_bounds(
                text, text_origin, text_font, text_scale, text_thickness
            )
        else:
            x_start, x_end = sorted((text_origin[0], text_origin[0] + text_width))
            y_start, y_end = sorted((text_origin[1], text_origin[1] - text_height))
            x_start, y_start = x_start - margin, y_start - margin
            x_end, y_end = x_end + margin, y_end + margin
            bounds = x_start, y_start, x_end, y_end
        _draw_text_over_bgra(scene, bounds, text_origin, text_color, put_glyphs)
        return scene

    def draw_on_scene(destination: _UInt8Image, offset: tuple[int, int]) -> None:
        """Draw the background and glyphs, with `destination` starting at `offset`.

        The glyphs are also drawn on the active annotation coverage, as
        :func:`~supervision.draw.primitives._draw_antialiased` does for its shapes.
        """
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
        origin = (text_origin[0] - x_offset, text_origin[1] - y_offset)
        put_glyphs(destination, origin, text_color.as_bgr())
        # Glyphs of the scene's own luminance change no pixel, so on an `La`
        # scene only their recorded coverage makes them visible.
        coverage = _annotation_coverage_for(destination)
        if coverage is not None:
            put_glyphs(coverage, origin, (255,))

    # Negative scales mirror the glyphs around the origin, and OpenCV 5.1 draws
    # non-ASCII text, such as stacked combining marks, beyond its reported size, so
    # the box above bounds neither; they keep drawing on the whole scene.
    bounded = text_scale >= 0 and text.isascii()
    region = None
    if bounded:
        region = partial(
            _text_region,
            text_rect,
            text_origin,
            text_size,
            text_baseline,
            text_thickness,
        )
    _draw_into_region(scene, region, draw_on_scene)
    return scene


def _draw_antialiased(
    scene: npt.NDArray[np.uint8],
    color: tuple[int, int, int],
    draw: Callable[[npt.NDArray[np.uint8], tuple[int, ...]], object],
) -> None:
    """Draw antialiased coverage over a straight-alpha canvas."""
    if not _is_bgra(scene):
        draw(scene, _color_for_canvas(color, scene))
        coverage = _annotation_coverage_for(scene)
        if coverage is not None:
            draw(coverage, (255,))
        return

    # Draw coverage separately so hidden RGB does not tint partially covered pixels.
    coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
    draw(coverage, (255,))
    _composite_coverage_over_bgra(scene, color, coverage, 1.0)


def _load_overlay(image: str | _UInt8Image) -> _UInt8Image:
    """Resolve and validate a BGR or BGRA overlay for the 8-bit scene.

    Raises:
        FileNotFoundError: If the image path does not exist.
        OSError: If the image path cannot be decoded.
        ValueError: If the image is not 3-D with 3 or 4 channels.

    Example:
        ```pycon
        >>> image = np.zeros((1, 1, 3), dtype=np.uint8)
        >>> _load_overlay(image) is image
        True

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
            loaded_image = _uint16_to_uint8_high_byte(loaded_image)
        image_np = cast(npt.NDArray[np.uint8], loaded_image)
    else:
        image_np = image

    if image_np.ndim != 3 or image_np.shape[2] not in (3, 4):
        raise ValueError("Image must have 3 or 4 channels.")
    return image_np


def _resize_overlay(
    image: _UInt8Image, rect_width: int, rect_height: int, opacity: float
) -> tuple[_UInt8Image, _UInt8Image]:
    """Fit the overlay to the destination and quantize its opacity-scaled alpha.

    Example:
        ```pycon
        >>> image = np.full((1, 1, 3), 255, dtype=np.uint8)
        >>> resized, alpha = _resize_overlay(image, 1, 1, opacity=0.0)
        >>> resized.shape, alpha.tolist()
        ((1, 1, 3), [[0]])

        ```
    """
    # Weight colors by alpha while resizing, so the color hidden under transparent
    # pixels does not fringe the visible edge, then isolate the alpha channel.
    image_np = cast(
        npt.NDArray[np.uint8], _resize_linear(image, (rect_width, rect_height))
    )
    alpha_channel = (
        image_np[:, :, 3]
        if _is_bgra(image_np)
        else np.ones((rect_height, rect_width), dtype=image_np.dtype) * 255
    )
    alpha_scaled = cv2.convertScaleAbs(alpha_channel * opacity)
    return image_np, alpha_scaled


def _blend_overlay(
    scene_roi: _UInt8Image,
    image: _UInt8Image,
    alpha_scaled: _UInt8Image,
    rect_width: int,
    rect_height: int,
) -> _UInt8Image:
    """Blend the resized overlay into the destination region's channel layout.

    Example:
        ```pycon
        >>> scene = np.zeros((1, 1, 3), dtype=np.uint8)
        >>> image = np.full((1, 1, 3), 255, dtype=np.uint8)
        >>> alpha = np.full((1, 1), 255, dtype=np.uint8)
        >>> _blend_overlay(scene, image, alpha, 1, 1).tolist()
        [[[255, 255, 255]]]

        ```
    """
    scene_channels = scene_roi.reshape(rect_height, rect_width, -1)
    overlay = _match_overlay_to_scene_channels(image[:, :, :3], roi=scene_channels)
    alpha_float = alpha_scaled.astype(np.float32) / 255.0
    if _is_bgra(scene_channels):
        blended_roi = _composite_over_bgra(
            scene_channels, overlay[..., :3], alpha_float[..., np.newaxis]
        )
    else:
        blended_roi = cv2.convertScaleAbs(
            (1 - alpha_float[..., np.newaxis]) * scene_channels
            + alpha_float[..., np.newaxis] * overlay
        )
    return blended_roi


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
            `np.repeat(image[..., None], 3, axis=2)`. A 16-bit image read from a
            path is scaled down to the 8 bits of the scene.
        opacity: Opacity of the image to be drawn.
        rect: Rectangle specifying where to draw the image.

    Returns:
        The updated scene.

    Raises:
        FileNotFoundError: If the image path does not exist.
        OSError: If the image path exists but cannot be decoded.
        ValueError:
            - If the image is not 3-D with 3 (BGR) or 4 (BGRA) channels.
            - If the opacity is invalid.
            - If the rectangle dimensions are invalid.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.draw.primitives import draw_image
        >>> from supervision.geometry.core import Rect
        >>> scene = np.zeros((100, 100, 3), dtype=np.uint8)
        >>> image = np.full((40, 40, 3), 255, dtype=np.uint8)
        >>> rect = Rect(x=10, y=10, width=40, height=40)
        >>> scene = draw_image(scene, image, opacity=0.8, rect=rect)
        >>> scene.shape
        (100, 100, 3)

        ```
    """

    image_np = _load_overlay(image)

    # Validate opacity
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Opacity must be between 0.0 and 1.0.")

    rect_x = int(rect.x)
    rect_y = int(rect.y)
    rect_width = int(rect.width)
    rect_height = int(rect.height)
    # Validate rectangle dimensions
    # The rectangle must lie entirely inside the scene.
    if (
        # Starts left of or above the scene.
        rect_x < 0
        or rect_y < 0
        # Ends past the right or bottom edge; scene.shape is (height, width, ...).
        or rect_x + rect_width > scene.shape[1]
        or rect_y + rect_height > scene.shape[0]
    ):
        raise ValueError("Invalid rectangle dimensions.")

    image_np, alpha_scaled = _resize_overlay(image_np, rect_width, rect_height, opacity)

    # Perform blending
    scene_roi = scene[rect_y : rect_y + rect_height, rect_x : rect_x + rect_width]
    coverage = _annotation_coverage_for(scene_roi)
    if coverage is not None:
        overlay_gray = _match_overlay_to_scene_channels(image_np[:, :, :3], scene_roi)
        _mark_annotation_coverage(
            coverage, overlay_gray == scene_roi, alpha_scaled / 255
        )
    blended_roi = _blend_overlay(
        scene_roi, image_np, alpha_scaled, rect_width, rect_height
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
