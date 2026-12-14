from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import numpy.typing as npt

from supervision import _cv2 as cv2
from supervision.annotators.utils import (
    ColorLookup,
    _get_color_by_index,
    _resolve_color_idx,
)
from supervision.config import KEYPOINT_COVARIANCE_DATA_FIELD
from supervision.detection.shapes.boxes import pad_boxes, spread_out_boxes
from supervision.draw.color import Color, ColorPalette
from supervision.draw.primitives import (
    _draw_antialiased,
    _extra_lines_height,
    _mirrored_text_bounds,
    _text_layout,
    _text_region,
    draw_rounded_rectangle,
    draw_text,
)
from supervision.geometry.core import Point, Rect
from supervision.image.conversion import (
    _annotation_coverage_for,
    _gray_plane,
    _mark_annotation_coverage,
    ensure_cv2_image_for_class_method,
)
from supervision.image.ops import (
    _color_for_canvas,
    _composite_coverage_over_bgra,
    _composite_over_bgra,
)
from supervision.image.types import ImageType, _is_bgra
from supervision.key_points.angles import JointAngle, joint_angles
from supervision.key_points.core import KeyPoints
from supervision.key_points.skeletons import SKELETONS_BY_VERTEX_COUNT
from supervision.utils.internal import warn_deprecated
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)

_DEGREE_SUFFIX = "\N{DEGREE SIGN}" if cv2._HERSHEY_SUPPORTS_DEGREE_SIGN else ""

#: Color lookups keypoint annotators can resolve; ``KeyPoints`` carry no ``tracker_id``.
_SUPPORTED_KEYPOINT_COLOR_LOOKUPS: frozenset[ColorLookup] = frozenset(
    {ColorLookup.INDEX, ColorLookup.CLASS, ColorLookup.KEYPOINT}
)


def _validate_keypoint_color_lookup(color_lookup: ColorLookup) -> ColorLookup:
    """Reject color lookups that keypoint annotators can never resolve.

    Runs at construction for every color type, so a plain
    :class:`~supervision.draw.color.Color` fails the same way as a
    :class:`~supervision.draw.color.ColorPalette`. Data-dependent checks, such
    as ``CLASS`` without ``class_id``, stay at annotate time.

    Args:
        color_lookup: The requested color lookup strategy.

    Returns:
        The validated color lookup, unchanged.

    Raises:
        ValueError: If ``color_lookup`` is not ``INDEX``, ``CLASS`` or
            ``KEYPOINT``.
    """
    if color_lookup not in _SUPPORTED_KEYPOINT_COLOR_LOOKUPS:
        raise ValueError(
            f"color_lookup={color_lookup} is not supported for keypoint "
            "annotators; supported lookups: INDEX, CLASS, KEYPOINT. "
            "KeyPoints carry no tracker_id."
        )
    return color_lookup


def _resolve_keypoint_color(
    color: Color | ColorPalette,
    color_lookup: ColorLookup,
    key_points: KeyPoints,
    instance_idx: int,
    keypoint_idx: int = 0,
) -> Color:
    """Resolve a single color for a keypoint annotation.

    Fast path: when *color* is a plain ``Color``, returns it directly.
    """
    if isinstance(color, Color):
        return color

    idx = _resolve_color_idx(
        instance_idx=instance_idx,
        color_lookup=color_lookup,
        count=len(key_points),
        class_id=key_points.class_id,
        keypoint_idx=keypoint_idx,
    )
    return _get_color_by_index(color=color, idx=idx)


def _validate_edge_indices(edge: tuple[int, int], vertex_count: int) -> tuple[int, int]:
    """Validate 1-based skeleton edges and return zero-based vertex indexes."""
    vertex_a, vertex_b = edge
    if not (1 <= vertex_a <= vertex_count and 1 <= vertex_b <= vertex_count):
        raise ValueError(
            "Edge indices must use the 1-based convention and be within the "
            f"available keypoint range [1, {vertex_count}], got {edge}."
        )
    # Public skeleton definitions are 1-based; keypoint arrays are zero-based.
    return vertex_a - 1, vertex_b - 1


def _has_finite_coordinates(point: npt.ArrayLike) -> bool:
    """Report whether a keypoint carries coordinates that can be rasterized.

    Pose estimators mark an undetected or occluded keypoint with `NaN` rather than
    dropping it, and :class:`~supervision.key_points.core.KeyPoints` accepts
    those values, so annotators receive them routinely. Every drawing helper
    below converts a coordinate to `int`, which raises
    on `NaN` and on an infinity, and `np.allclose(point, 0)` does not catch either.
    :meth:`~supervision.key_points.core.KeyPoints.as_detections` already
    excludes non-finite coordinates; this keeps the annotators on the same rule
    instead of aborting the whole frame.
    """
    return bool(np.isfinite(point).all())


def _ellipse_footprint(
    center: tuple[int, int],
    axis_lengths: tuple[int, int],
    angle: float,
    shape: tuple[int, int],
) -> tuple[tuple[slice, slice], npt.NDArray[np.uint8]] | None:
    """Rasterize a filled anti-aliased ellipse inside its box on a frame.

    The mask covers only the ellipse's box clipped to the frame, so it costs that
    box's area, and holds the values the same ellipse drawn on the whole frame would
    have. The saving over a frame-sized mask shrinks as the box grows: an ellipse
    whose box covers the frame still gets a frame-sized mask.

    Args:
        center: Center of the ellipse in pixels, as ``(x, y)``.
        axis_lengths: Semi-axis lengths of the ellipse in pixels.
        angle: Rotation of the ellipse in degrees.
        shape: Height and width of the frame.

    Returns:
        The region of the frame the ellipse can touch and its ``0`` to ``255``
        coverage there, or ``None`` when the ellipse lies outside the frame.

    Example:
        ```pycon
        >>> region, mask = _ellipse_footprint((0, 0), (3, 2), 0.0, (10, 10))
        >>> region, mask.shape
        ((slice(0, 5, None), slice(0, 5, None)), (5, 5))
        >>> _ellipse_footprint((-20, 5), (3, 2), 0.0, (10, 10)) is None
        True
        >>> _ellipse_footprint((15, 15), (20, 20), 0.0, (30, 30))[1].shape
        (30, 30)

        ```
    """
    height, width = shape
    # One pixel of margin keeps the anti-aliased edge inside the region.
    reach = max(axis_lengths) + 1
    x0, y0 = max(center[0] - reach, 0), max(center[1] - reach, 0)
    x1 = min(center[0] + reach + 1, width)
    y1 = min(center[1] + reach + 1, height)
    if x0 >= x1 or y0 >= y1:
        return None
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.ellipse(
        img=mask,
        center=(center[0] - x0, center[1] - y0),
        axes=axis_lengths,
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=255,
        thickness=-1,
        lineType=cv2.LINE_AA,
    )
    return (slice(y0, y1), slice(x0, x1)), mask


def _draw_with_opaque_bgr(
    scene: npt.NDArray[np.uint8],
    key_points: KeyPoints,
    draw: Callable[[npt.NDArray[np.uint8], KeyPoints], None],
    draw_bgra: Callable[[npt.NDArray[np.uint8], KeyPoints], None] | None = None,
) -> None:
    """Keep native BGR antialiasing on pixels that were originally opaque.

    Draw on a contiguous BGR copy for opaque pixels, and use coverage compositing on the
    original BGRA scene when any pixels are translucent.
    """
    if not _is_bgra(scene):
        draw(scene, key_points)
        return

    opaque = scene[..., 3] == 255
    bgr = scene[..., :3].copy() if opaque.any() else None
    if bgr is not None:
        draw(bgr, key_points)
    if bgr is None or not opaque.all():
        composite = draw if draw_bgra is None else draw_bgra
        composite(scene, key_points)
    if bgr is not None:
        np.copyto(scene[..., :3], bgr, where=opaque[..., None])
        scene[..., 3][opaque] = 255


class BaseKeyPointAnnotator(ABC):
    @abstractmethod
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        pass


class VertexAnnotator(BaseKeyPointAnnotator):
    """A class that specializes in drawing skeleton vertices on images.

    It uses specified key points to determine the locations where the vertices should be
    drawn.
    """

    def __init__(
        self,
        color: Color | ColorPalette = Color.ROBOFLOW,
        radius: int = 4,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ) -> None:
        """
        Args:
            color: The :class:`~supervision.draw.color.Color` or
                :class:`~supervision.draw.color.ColorPalette` to use for
                annotating key points.
            radius: Radius of the drawn key point circles.
            color_lookup: :class:`~supervision.annotators.utils.ColorLookup`
                strategy for mapping palette colors to key points. Options are
                ``INDEX`` (per-skeleton index), ``CLASS`` (per ``class_id``),
                and ``KEYPOINT`` (per keypoint index within each skeleton).

        Raises:
            ValueError: If ``color_lookup`` is ``TRACK``;
                :class:`~supervision.key_points.core.KeyPoints` carry no
                ``tracker_id``.
        """
        self.color = color
        self.radius = radius
        self.color_lookup = _validate_keypoint_color_lookup(color_lookup)

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Annotates the given scene with skeleton vertices based on the provided key
        points. It draws circles at each key point location. Anchors marked as not
        visible via ``key_points.visible``, and anchors whose coordinates are not
        finite, are skipped.

        Args:
            scene: The image where skeleton vertices will be drawn. `ImageType` is a
                flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
            key_points: A collection of key points. Only the first two coordinate
                channels, x and y, determine pixel positions.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ... )
            >>> annotator = sv.VertexAnnotator(
            ...     color=sv.Color.ROBOFLOW, radius=10
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```

            Per-keypoint palette example:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ... )
            >>> annotator = sv.VertexAnnotator(
            ...     color=sv.ColorPalette.DEFAULT,
            ...     radius=10,
            ...     color_lookup=sv.ColorLookup.KEYPOINT,
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0:
            return scene

        for detection_index, xy in enumerate(key_points.xy):
            for point_index, (x, y) in enumerate(xy[:, :2]):
                if np.allclose((x, y), 0) or not _has_finite_coordinates((x, y)):
                    continue
                # Skip a keypoint the caller marked as not visible.
                if (
                    # Without a `visible` array every keypoint counts as visible, and
                    # the lookup below needs the array to exist.
                    key_points.visible is not None
                    and not key_points.visible[detection_index, point_index]
                ):
                    continue
                color = _resolve_keypoint_color(
                    color=self.color,
                    color_lookup=self.color_lookup,
                    key_points=key_points,
                    instance_idx=detection_index,
                    keypoint_idx=point_index,
                )
                cv2.circle(
                    img=scene,
                    center=(int(x), int(y)),
                    radius=self.radius,
                    color=_color_for_canvas(color.as_bgr(), scene),
                    thickness=-1,
                )
                coverage = _annotation_coverage_for(scene)
                if coverage is not None:
                    cv2.circle(coverage, (int(x), int(y)), self.radius, 255, -1)

        return scene


class EdgeAnnotator(BaseKeyPointAnnotator):
    """A class that specializes in drawing skeleton edges on images using specified key
    points.

    It connects key points with lines to form the skeleton structure.
    """

    def __init__(
        self,
        color: Color | ColorPalette = Color.ROBOFLOW,
        thickness: int = 2,
        edges: (
            Sequence[tuple[int, int]] | dict[int, Sequence[tuple[int, int]]] | None
        ) = None,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ) -> None:
        """
        Args:
            color: The :class:`~supervision.draw.color.Color` or
                :class:`~supervision.draw.color.ColorPalette` to use for
                annotating edges.
            thickness: Thickness of the edge lines.
            edges: The edges to draw. If set to ``None``, will attempt to
                auto-detect the skeleton by vertex count. A
                ``Sequence[tuple[int, int]]`` applies a single skeleton to
                every instance. A ``dict[int, Sequence[tuple[int, int]]]``
                maps ``class_id`` to skeleton edges, enabling correct
                rendering for datasets with multiple skeleton types.
            color_lookup: :class:`~supervision.annotators.utils.ColorLookup`
                strategy for mapping palette colors to edges. Options are
                ``INDEX`` (per-skeleton index), ``CLASS`` (per ``class_id``),
                and ``KEYPOINT`` (per keypoint index; an edge inherits the
                color of its first endpoint).

        Raises:
            ValueError: If ``color_lookup`` is ``TRACK``;
                :class:`~supervision.key_points.core.KeyPoints` carry no
                ``tracker_id``.
        """
        self.color = color
        self.thickness = thickness
        self.edges = edges
        self.color_lookup = _validate_keypoint_color_lookup(color_lookup)

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Annotates the given scene by drawing lines between specified key points to
        form edges. Edges where either endpoint is marked as not visible via
        ``key_points.visible``, or where either endpoint has a non-finite x/y
        coordinate, are skipped. An extra coordinate does not affect drawing.

        Args:
            scene: The image where skeleton edges will be drawn. `ImageType` is a
                flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
            key_points: A collection of key points where each key point consists of x
                and y coordinates.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            Single-skeleton example:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ... )
            >>> annotator = sv.EdgeAnnotator(
            ...     color=sv.Color.ROBOFLOW,
            ...     thickness=3,
            ...     edges=[(1, 2), (1, 3)],
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```

            Multi-skeleton example with per-class edges:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]],
            ...          [[700, 300], [650, 500], [0, 0]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0, 1]),
            ...     visible=np.array(
            ...         [[True, True, True],
            ...          [True, True, False]],
            ...     ),
            ... )
            >>> annotator = sv.EdgeAnnotator(
            ...     color=sv.Color.ROBOFLOW,
            ...     thickness=3,
            ...     edges={0: [(1, 2), (1, 3)], 1: [(1, 2)]},
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```

            Per-keypoint palette example:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ... )
            >>> annotator = sv.EdgeAnnotator(
            ...     color=sv.ColorPalette.DEFAULT,
            ...     thickness=3,
            ...     edges=[(1, 2), (1, 3)],
            ...     color_lookup=sv.ColorLookup.KEYPOINT,
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0:
            return scene

        for detection_index, xy in enumerate(key_points.xy):
            if isinstance(self.edges, dict):
                class_id = (
                    int(key_points.class_id[detection_index])
                    if key_points.class_id is not None
                    else None
                )
                if class_id is None:
                    raise ValueError(
                        "edges is a dict but class_id is None; "
                        "KeyPoints must have class_id set."
                    )
                if class_id not in self.edges:
                    raise ValueError(f"No edges defined for class_id={class_id}.")
                edges = self.edges[class_id]
            elif self.edges is not None:
                # Only `None` asks for auto-detection; an explicit empty sequence
                # means "draw no edges", as an empty list in the dict form does.
                edges = self.edges
            else:
                _looked_up = SKELETONS_BY_VERTEX_COUNT.get(len(xy))
                if not _looked_up:
                    logger.warning("No skeleton found with %d vertices", len(xy))
                    continue
                edges = _looked_up

            for edge in edges:
                idx_a, idx_b = _validate_edge_indices(edge=edge, vertex_count=len(xy))
                xy_a = xy[idx_a, :2]
                xy_b = xy[idx_b, :2]
                if np.allclose(xy_a, 0) or np.allclose(xy_b, 0):
                    continue
                # Skip an edge with an undetected endpoint (NaN or infinite
                # coordinates), because the `int()` conversions below would raise.
                if not _has_finite_coordinates(xy_a) or not _has_finite_coordinates(
                    xy_b
                ):
                    continue
                # Skip an edge unless both of its endpoints are visible.
                if (
                    # Without a `visible` array every key point counts as visible.
                    key_points.visible is not None
                    # Either endpoint marked hidden hides the whole edge.
                    and (
                        not key_points.visible[detection_index, idx_a]
                        or not key_points.visible[detection_index, idx_b]
                    )
                ):
                    continue

                color = _resolve_keypoint_color(
                    color=self.color,
                    color_lookup=self.color_lookup,
                    key_points=key_points,
                    instance_idx=detection_index,
                    keypoint_idx=idx_a,
                )
                cv2.line(
                    img=scene,
                    pt1=(int(xy_a[0]), int(xy_a[1])),
                    pt2=(int(xy_b[0]), int(xy_b[1])),
                    color=_color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )
                coverage = _annotation_coverage_for(scene)
                if coverage is not None:
                    cv2.line(
                        coverage,
                        (int(xy_a[0]), int(xy_a[1])),
                        (int(xy_b[0]), int(xy_b[1])),
                        255,
                        self.thickness,
                    )

        return scene


class _BaseVertexEllipseAnnotator(BaseKeyPointAnnotator):
    """Private base for ellipse-based keypoint annotators.

    Handles sigma/color validation, sorting, covariance extraction and
    eigendecomposition shared by all VertexEllipse* variants.
    """

    def __init__(
        self,
        sigma: float | Sequence[float] = (1.0, 2.0, 3.0),
        color: Color | Sequence[Color] = (Color.GREEN, Color.YELLOW, Color.RED),
        max_axis: float | None = None,
    ) -> None:
        sigma_seq: Sequence[float] = (
            (sigma,) if isinstance(sigma, (int, float)) else sigma
        )
        color_seq: Sequence[Color] = (color,) if isinstance(color, Color) else color

        if len(sigma_seq) == 0:
            raise ValueError("sigma must contain at least one value")
        if any(s <= 0 for s in sigma_seq):
            raise ValueError("All sigma values must be positive")
        if max_axis is not None and max_axis <= 0:
            raise ValueError("max_axis must be positive when provided")
        if len(color_seq) != len(sigma_seq):
            raise ValueError(
                f"color length ({len(color_seq)}) must match "
                f"sigma length ({len(sigma_seq)})"
            )

        sorted_indices = sorted(
            range(len(sigma_seq)), key=lambda i: sigma_seq[i], reverse=True
        )
        self.sigma = [sigma_seq[i] for i in sorted_indices]
        self.color = [color_seq[i] for i in sorted_indices]
        self.max_axis = max_axis

    def _get_covariances(self, key_points: KeyPoints) -> npt.NDArray[np.float32]:
        covariances = key_points.data.get(KEYPOINT_COVARIANCE_DATA_FIELD)
        if covariances is None:
            raise ValueError(
                "key_points.data must contain 'covariance' with shape (N, K, 2, 2)."
            )
        covariances_array = cast(
            npt.NDArray[np.float32], np.asarray(covariances, dtype=np.float32)
        )
        expected_shape = (*key_points.xy.shape[:2], 2, 2)
        if covariances_array.shape != expected_shape:
            raise ValueError(
                f"Expected covariance shape {expected_shape}, "
                f"got {covariances_array.shape}."
            )
        return covariances_array

    def _decompose_covariance(
        self, covariance: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
        """Eigendecompose a 2x2 covariance, returning sorted (eigenvalues, vectors)."""
        if not np.isfinite(covariance).all():
            return None
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance.astype(np.float64))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
            return None
        order = np.argsort(eigenvalues)[::-1]
        return eigenvalues[order], eigenvectors[:, order]

    def _iter_ellipse_params(
        self, key_points: KeyPoints
    ) -> list[list[tuple[tuple[int, int], tuple[int, int], float, float, Color]]]:
        """Return image-space ellipse params, using x/y, outermost level first."""
        covariances = self._get_covariances(key_points)
        levels: list[
            list[tuple[tuple[int, int], tuple[int, int], float, float, Color]]
        ] = [[] for _ in self.sigma]
        for detection_index, xy in enumerate(key_points.xy):
            for point_index, (x, y) in enumerate(xy[:, :2]):
                if np.allclose((x, y), 0) or not _has_finite_coordinates((x, y)):
                    continue
                # Skip a keypoint the caller marked as not visible.
                if (
                    # Without a `visible` array every keypoint counts as visible, and
                    # the lookup below needs the array to exist.
                    key_points.visible is not None
                    and not key_points.visible[detection_index, point_index]
                ):
                    continue
                covariance = covariances[detection_index, point_index]
                decomposition = self._decompose_covariance(covariance)
                if decomposition is None:
                    continue
                eigenvalues, eigenvectors = decomposition
                angle = float(
                    np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
                )
                center = (round(x), round(y))
                for level_idx, (sigma, color) in enumerate(zip(self.sigma, self.color)):
                    axes = sigma * np.sqrt(eigenvalues)
                    if self.max_axis is not None:
                        axes = np.minimum(axes, self.max_axis)
                    axis_lengths = (
                        max(1, round(axes[0])),
                        max(1, round(axes[1])),
                    )
                    levels[level_idx].append(
                        (center, axis_lengths, angle, sigma, color)
                    )
        return levels


class VertexEllipseAreaAnnotator(_BaseVertexEllipseAnnotator):
    """Draws filled semi-transparent covariance ellipses at multiple sigma levels around
    each keypoint, each ring in a different color.  This produces a bullseye-like
    uncertainty visualization where inner rings represent higher probability density.

    !!! warning

    This annotator uses `key_points.data["covariance"]` with shape `(N, K, 2, 2)` in
    pixel coordinates.
    """

    def __init__(
        self,
        sigma: float | Sequence[float] = (1.0, 2.0, 3.0),
        color: Color | Sequence[Color] = (Color.GREEN, Color.YELLOW, Color.RED),
        opacity: float = 0.4,
        max_axis: float | None = None,
    ) -> None:
        """
        Args:
            sigma: Sigma multipliers for each ring, drawn from outermost to
                innermost.  Accepts a single float or a sequence of floats.
                Defaults to ``(1.0, 2.0, 3.0)``.
            color: The color for each sigma level.  Accepts a single
                :class:`~supervision.draw.color.Color` or a sequence of colors
                (one per sigma level).
                Defaults to ``(Color.GREEN, Color.YELLOW, Color.RED)``.
            opacity: Opacity of the overlay mask. Must be between ``0`` and
                ``1``.
            max_axis: Optional cap for ellipse semi-axis lengths in pixels.
        """
        super().__init__(sigma=sigma, color=color, max_axis=max_axis)
        self.opacity = opacity

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Draws filled semi-transparent covariance ellipses around each keypoint.
        Keypoints marked as not visible via ``key_points.visible``, and keypoints whose
        coordinates are not finite, are skipped.

        Args:
            scene: The image to annotate. ``ImageType`` accepts either
                ``numpy.ndarray`` or ``PIL.Image.Image``.
            key_points: Key points with covariance data in
                ``key_points.data["covariance"]``.

        Returns:
            The annotated image, matching the type of ``scene``.

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ...     data={
            ...         "covariance": np.array(
            ...             [[[[800, 0], [0, 400]],
            ...               [[400, 0], [0, 800]],
            ...               [[600, 0], [0, 600]]]],
            ...             dtype=np.float32,
            ...         )
            ...     },
            ... )
            >>> annotator = sv.VertexEllipseAreaAnnotator(
            ...     sigma=[1.0, 2.0],
            ...     color=[sv.Color.GREEN, sv.Color.RED],
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0:
            return scene
        _draw_with_opaque_bgr(
            scene,
            key_points,
            self._draw_overlay,
            self._annotate_bgra,
        )
        return scene

    def _draw_overlay(
        self, scene: npt.NDArray[np.uint8], key_points: KeyPoints
    ) -> None:
        """Draw filled ellipses with native antialiasing, then blend their overlay."""
        overlay = scene.copy()
        coverage = _annotation_coverage_for(scene)
        # All ellipses share the one blend below, so their paint fraction collects in
        # one layer, recorded once at the blend's opacity after the loop.
        layer = None if coverage is None else np.zeros(coverage.shape)
        for level in self._iter_ellipse_params(key_points):
            for center, axis_lengths, angle, _sigma, color in level:
                cv2.ellipse(
                    img=overlay,
                    center=center,
                    axes=axis_lengths,
                    angle=angle,
                    startAngle=0,
                    endAngle=360,
                    color=_color_for_canvas(color.as_bgr(), overlay),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                if layer is None:
                    continue
                footprint = _ellipse_footprint(
                    center, axis_lengths, angle, scene.shape[:2]
                )
                if footprint is None:
                    continue
                region, mask = footprint
                # Only the ellipse's box clipped to the frame is touched, so each
                # ellipse's temporaries are that box's size, at most the frame's.
                layer_region = _gray_plane(layer)[region]
                # Each antialiased ellipse blends into the overlay drawn so far,
                # so its edge covers its share of what earlier ellipses left open;
                # a fully covered pixel stays fully covered, counted once.
                paint = mask / 255
                np.add(
                    layer_region,
                    paint * (1 - layer_region),
                    out=layer_region,
                    where=_gray_plane(scene)[region] == color.as_bgr()[0],
                )
        if coverage is not None and layer is not None:
            _mark_annotation_coverage(coverage, layer > 0, layer * self.opacity)

        cv2.addWeighted(overlay, self.opacity, scene, 1 - self.opacity, 0, dst=scene)

    def _annotate_bgra(
        self, scene: npt.NDArray[np.uint8], key_points: KeyPoints
    ) -> None:
        """Composite the filled ellipses over a BGRA scene by coverage and opacity.

        Each anti-aliased ellipse is rendered into its own coverage mask and layered
        over the earlier ones in premultiplied color, so neither the scene's hidden
        colors nor transparent black at the edges tint the result.
        """
        height, width = scene.shape[:2]
        premultiplied = np.zeros((height, width, 3), dtype=np.float32)
        coverage = np.zeros((height, width, 1), dtype=np.float32)
        for level in self._iter_ellipse_params(key_points):
            for center, axis_lengths, angle, _sigma, color in level:
                footprint = _ellipse_footprint(
                    center, axis_lengths, angle, (height, width)
                )
                if footprint is None:
                    continue
                region, mask = footprint
                weight = mask[..., None].astype(np.float32) / 255.0
                premultiplied[region] = premultiplied[region] * (
                    1 - weight
                ) + weight * np.array(color.as_bgr(), dtype=np.float32)
                coverage[region] = coverage[region] * (1 - weight) + weight

        colors = np.divide(
            premultiplied,
            coverage,
            out=np.zeros_like(premultiplied),
            where=np.broadcast_to(coverage > 0, premultiplied.shape),
        )
        _composite_coverage_over_bgra(scene, colors, coverage[..., 0], self.opacity)


class VertexEllipseOutlineAnnotator(_BaseVertexEllipseAnnotator):
    """Draws stroke-only concentric covariance ellipse rings at multiple sigma levels
    around each keypoint.

    !!! warning

    This annotator uses `key_points.data["covariance"]` with shape `(N, K, 2, 2)` in
    pixel coordinates.
    """

    def __init__(
        self,
        sigma: float | Sequence[float] = (1.0, 2.0, 3.0),
        color: Color | Sequence[Color] = (Color.GREEN, Color.YELLOW, Color.RED),
        thickness: int = 2,
        max_axis: float | None = None,
    ) -> None:
        """
        Args:
            sigma: Sigma multipliers for each ring, drawn from outermost to
                innermost.  Accepts a single float or a sequence of floats.
                Defaults to ``(1.0, 2.0, 3.0)``.
            color: The color for each sigma level.  Accepts a single
                :class:`~supervision.draw.color.Color` or a sequence of colors
                (one per sigma level).
                Defaults to ``(Color.GREEN, Color.YELLOW, Color.RED)``.
            thickness: Line thickness of the ellipse outlines.
            max_axis: Optional cap for ellipse semi-axis lengths in pixels.
        """
        super().__init__(sigma=sigma, color=color, max_axis=max_axis)
        self.thickness = thickness

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Draws stroke-only covariance ellipse outlines around each keypoint. Keypoints
        marked as not visible via ``key_points.visible``, and keypoints whose
        coordinates are not finite, are skipped.

        Args:
            scene: The image to annotate. ``ImageType`` accepts either
                ``numpy.ndarray`` or ``PIL.Image.Image``.
            key_points: Key points with covariance data in
                ``key_points.data["covariance"]``.

        Returns:
            The annotated image, matching the type of ``scene``.

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ...     data={
            ...         "covariance": np.array(
            ...             [[[[800, 0], [0, 400]],
            ...               [[400, 0], [0, 800]],
            ...               [[600, 0], [0, 600]]]],
            ...             dtype=np.float32,
            ...         )
            ...     },
            ... )
            >>> annotator = sv.VertexEllipseOutlineAnnotator(
            ...     sigma=[1.0, 2.0],
            ...     color=[sv.Color.GREEN, sv.Color.RED],
            ...     thickness=2,
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0:
            return scene

        _draw_with_opaque_bgr(scene, key_points, self._draw)
        return scene

    def _draw(self, scene: npt.NDArray[np.uint8], key_points: KeyPoints) -> None:
        """Draw the ellipse outlines in sigma order using the scene's layout."""
        for level in self._iter_ellipse_params(key_points):
            for center, axis_lengths, angle, _sigma, color in level:
                _draw_antialiased(
                    scene,
                    color.as_bgr(),
                    lambda image, draw_color: cv2.ellipse(
                        image,
                        center,
                        axis_lengths,
                        angle,
                        0,
                        360,
                        draw_color,
                        self.thickness,
                        lineType=cv2.LINE_AA,
                    ),
                )


def _blend_ellipse_halo(
    color_canvas: npt.NDArray[np.uint8],
    composite: npt.NDArray[np.float32],
    bgra: npt.NDArray[np.uint8] | None,
    region_alpha: tuple[tuple[slice, slice], npt.NDArray[np.float32]],
    color: Color,
) -> None:
    """Blend a halo's regional alpha into the color and optional BGRA canvases.

    Example:
        ```pycon
        >>> canvas = np.zeros((1, 1, 3), dtype=np.uint8)
        >>> composite = canvas.astype(np.float32)
        >>> region_alpha = (np.s_[:, :], np.full((1, 1), 0.5, dtype=np.float32))
        >>> _blend_ellipse_halo(canvas, composite, None, region_alpha, Color.RED)
        >>> composite.tolist()
        [[[0.0, 0.0, 127.5]]]

        ```
    """
    region, scaled_alpha = region_alpha
    color_bgr = color.as_bgr()
    pixel = np.array(_color_for_canvas(color_bgr, color_canvas), dtype=np.float32)
    roi = composite[region]
    alpha_3 = scaled_alpha[:, :, np.newaxis]
    roi[:] = roi * (1 - alpha_3) + pixel * alpha_3
    if bgra is not None:
        # Preserve the old floor so sub-byte coverage has no effect.
        alpha = np.where(alpha_3 * 255 >= 1, alpha_3, 0)
        if alpha.any():
            bgra[region] = _composite_over_bgra(
                bgra[region], np.array(color_bgr, dtype=np.uint8), alpha
            )


def _write_ellipse_halo(
    canvas: npt.NDArray[np.uint8],
    color_canvas: npt.NDArray[np.uint8],
    composite: npt.NDArray[np.float32],
    opaque: npt.NDArray[np.bool_] | None,
    bgra: npt.NDArray[np.uint8] | None,
) -> None:
    """Write the color blend and any touched translucent pixels to the scene.

    Example:
        ```pycon
        >>> canvas = np.zeros((1, 1), dtype=np.uint8)
        >>> composite = np.full((1, 1, 1), 127.5, dtype=np.float32)
        >>> _write_ellipse_halo(canvas, canvas, composite, None, None)
        >>> canvas.tolist()
        [[127]]

        ```
    """
    blended = composite.astype(np.uint8).reshape(color_canvas.shape)
    if opaque is None:
        np.copyto(color_canvas, blended)
        return
    if bgra is not None:
        # Hidden RGB cannot decide whether a fully transparent pixel is drawn.
        changed = np.any(blended != color_canvas, axis=-1)
        transparent = canvas[..., 3] == 0
        alpha_changed = bgra[..., 3] != canvas[..., 3]
        touched = ~opaque & np.where(
            transparent, bgra[..., 3] > 0, changed | alpha_changed
        )
        np.copyto(canvas, bgra, where=touched[..., None])
    np.copyto(color_canvas, blended, where=opaque[..., None])


class VertexEllipseHaloAnnotator(_BaseVertexEllipseAnnotator):
    """Draws filled covariance ellipses with a radial fade: full opacity at the center,
    smoothly falling off to zero at the ellipse boundary.  The falloff follows a power
    curve controlled by ``decay``, producing a soft glow that is strongest near the
    keypoint.

    !!! warning

    This annotator uses `key_points.data["covariance"]` with shape `(N, K, 2, 2)` in
    pixel coordinates.
    """

    _DECAY: float = 2.0

    def __init__(
        self,
        sigma: float | Sequence[float] = (1.0, 2.0, 3.0),
        color: Color | Sequence[Color] = (Color.GREEN, Color.YELLOW, Color.RED),
        opacity: float = 0.6,
        max_axis: float | None = None,
    ) -> None:
        """
        Args:
            sigma: Sigma multipliers for each ring, drawn from outermost to
                innermost.  Accepts a single float or a sequence of floats.
                Defaults to ``(1.0, 2.0, 3.0)``.
            color: The color for each sigma level.  Accepts a single
                :class:`~supervision.draw.color.Color` or a sequence of colors
                (one per sigma level).
                Defaults to ``(Color.GREEN, Color.YELLOW, Color.RED)``.
            opacity: Peak opacity at the ellipse center. Must be between ``0``
                and ``1``.
            max_axis: Optional cap for ellipse semi-axis lengths in pixels.
        """
        super().__init__(sigma=sigma, color=color, max_axis=max_axis)
        self.opacity = opacity

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Draws radially-fading covariance ellipses around each keypoint. Keypoints
        marked as not visible via ``key_points.visible``, and keypoints whose
        coordinates are not finite, are skipped. The halo uses straight-alpha
        compositing on translucent pixels and the BGR blend on opaque pixels.

        Args:
            scene: The image to annotate. ``ImageType`` accepts either
                ``numpy.ndarray`` or ``PIL.Image.Image``.
            key_points: Key points with covariance data in
                ``key_points.data["covariance"]``.

        Returns:
            The annotated image, matching the type of ``scene``.

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ...     data={
            ...         "covariance": np.array(
            ...             [[[[800, 0], [0, 400]],
            ...               [[400, 0], [0, 800]],
            ...               [[600, 0], [0, 600]]]],
            ...             dtype=np.float32,
            ...         )
            ...     },
            ... )
            >>> annotator = sv.VertexEllipseHaloAnnotator(
            ...     sigma=[1.0, 2.0],
            ...     color=[sv.Color.GREEN, sv.Color.RED],
            ... )
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0:
            return scene

        canvas = scene
        h, w = canvas.shape[:2]
        is_bgra = _is_bgra(canvas)
        color_canvas = canvas[..., :3] if is_bgra else canvas
        opaque = canvas[..., 3] == 255 if is_bgra else None
        bgra = canvas.copy() if opaque is not None and not opaque.all() else None
        # Blend in an (H, W, C) view so a grayscale scene broadcasts like a BGR one.
        composite = np.atleast_3d(color_canvas).astype(np.float32)
        coverage = _annotation_coverage_for(scene)

        for level in self._iter_ellipse_params(key_points):
            for center, axis_lengths, angle, _sigma, color in level:
                region_alpha = self._ellipse_halo_alpha(
                    center, axis_lengths, angle, (h, w)
                )
                if region_alpha is not None:
                    if coverage is not None:
                        region, alpha = region_alpha
                        same_color = scene[region] == color.as_bgr()[0]
                        _mark_annotation_coverage(coverage[region], same_color, alpha)
                    _blend_ellipse_halo(
                        color_canvas, composite, bgra, region_alpha, color
                    )

        _write_ellipse_halo(canvas, color_canvas, composite, opaque, bgra)
        return scene

    def _ellipse_halo_alpha(
        self,
        center: tuple[int, int],
        axis_lengths: tuple[int, int],
        angle: float,
        canvas_hw: tuple[int, int],
    ) -> tuple[tuple[slice, slice], npt.NDArray[np.float32]] | None:
        """Return the clipped region and radial alpha for a drawable ellipse.

        Example:
            ```pycon
            >>> annotator = VertexEllipseHaloAnnotator(opacity=0.5)
            >>> region, alpha = annotator._ellipse_halo_alpha(
            ...     (5, 5), (2, 1), 0, (10, 10)
            ... )
            >>> float(alpha.max())
            0.5

            ```
        """
        ax, ay = axis_lengths
        if ax == 0 or ay == 0:
            return None

        # `ax` runs along `angle`, not along the image x axis, so the region
        # must cover the rotated ellipse's bounding box or a vertical or
        # diagonal ellipse is cut off.
        pad = 2
        cos_t, sin_t = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        roi_half_w = int(np.ceil(np.hypot(ax * cos_t, ay * sin_t))) + pad
        roi_half_h = int(np.ceil(np.hypot(ax * sin_t, ay * cos_t))) + pad
        cx, cy = center
        h, w = canvas_hw

        x_min = max(cx - roi_half_w, 0)
        x_max = min(cx + roi_half_w, w)
        y_min = max(cy - roi_half_h, 0)
        y_max = min(cy + roi_half_h, h)
        if x_min >= x_max or y_min >= y_max:
            return None

        ys = np.arange(y_min, y_max, dtype=np.float32) - cy
        xs = np.arange(x_min, x_max, dtype=np.float32) - cx
        grid_x, grid_y = np.meshgrid(xs, ys)

        angle_rad = np.radians(-angle)
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        rx = grid_x * cos_a - grid_y * sin_a
        ry = grid_x * sin_a + grid_y * cos_a

        dist_sq = (rx / ax) ** 2 + (ry / ay) ** 2
        inside = dist_sq <= 1.0

        falloff = np.zeros_like(dist_sq)
        falloff[inside] = (1.0 - dist_sq[inside]) ** self._DECAY

        scaled_alpha = falloff * self.opacity

        region = (slice(y_min, y_max), slice(x_min, x_max))
        return region, scaled_alpha


VertexEllipseAnnotator = VertexEllipseAreaAnnotator


class VertexLabelAnnotator:
    """A class that draws labels of skeleton vertices on images.

    It uses specified key points to determine the locations where the vertices should be
    drawn.
    """

    def __init__(
        self,
        color: Color | list[Color] | ColorPalette = Color.ROBOFLOW,
        text_color: Color | list[Color] | ColorPalette = Color.WHITE,
        text_scale: float = 0.5,
        text_thickness: int = 1,
        text_padding: int = 10,
        border_radius: int = 0,
        smart_position: bool = False,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ) -> None:
        """
        Args:
            color: The color to use for each keypoint label. A single
                :class:`~supervision.draw.color.Color` applies uniformly. A
                :class:`~supervision.draw.color.ColorPalette` selects colors
                via the ``color_lookup`` strategy. Passing a ``list[Color]``
                is **deprecated in** ``0.32.0`` (removed in ``0.35.0``); use a
                :class:`~supervision.draw.color.ColorPalette` with
                ``ColorLookup.KEYPOINT`` instead.
            text_color: The color to use for the label text. Accepts the
                same types as ``color``. Passing a ``list[Color]`` is
                **deprecated in** ``0.32.0`` (removed in ``0.35.0``).
            text_scale: Font scale for the text.
            text_thickness: Thickness of the text characters.
            text_padding: Padding around the text within its
                background box.
            border_radius: The radius to apply round edges. If the
                selected value is higher than the lower dimension,
                width or height, is clipped.
            smart_position: Spread out the labels to avoid overlapping.
            color_lookup: :class:`~supervision.annotators.utils.ColorLookup`
                strategy for mapping palette colors to labels. Options are
                ``INDEX`` (per-skeleton index), ``CLASS`` (per ``class_id``),
                and ``KEYPOINT`` (per keypoint index within each skeleton).

        Raises:
            ValueError: If ``color_lookup`` is ``TRACK``;
                :class:`~supervision.key_points.core.KeyPoints` carry no
                ``tracker_id``.
        """
        self.color_lookup = _validate_keypoint_color_lookup(color_lookup)
        if isinstance(color, list):
            warn_deprecated(
                "Passing a list[Color] as 'color' to VertexLabelAnnotator "
                "deprecated in `0.32.0`, removed in `0.35.0`. "
                "Use 'ColorPalette' with 'ColorLookup.KEYPOINT'."
            )
        if isinstance(text_color, list):
            warn_deprecated(
                "Passing a list[Color] as 'text_color' to VertexLabelAnnotator "
                "deprecated in `0.32.0`, removed in `0.35.0`. "
                "Use 'ColorPalette' with 'ColorLookup.KEYPOINT'."
            )
        self.border_radius: int = border_radius
        self.color: Color | list[Color] | ColorPalette = color
        self.text_color: Color | list[Color] | ColorPalette = text_color
        self.text_scale: float = text_scale
        self.text_thickness: int = text_thickness
        self.text_padding: int = text_padding
        self.smart_position = smart_position

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        key_points: KeyPoints,
        labels: list[str] | dict[int, list[str]] | None = None,
    ) -> ImageType:
        """Draws labels at skeleton vertex positions on the image. Vertices marked not
        visible via ``key_points.visible``, vertices at ``[0, 0]``, and vertices whose
        coordinates are not finite, are skipped. Without a visibility mask, coordinates
        close to ``[0, 0]`` are also skipped.

        Args:
            scene: The image where vertex labels will be drawn. `ImageType` is a
                flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
            key_points: A collection of key points where each key point consists of x
                and y coordinates.
            labels: Labels to display at each keypoint. If ``None``, keypoint
                indices are used. A ``list[str]`` applies the same labels to
                every instance. A ``dict[int, list[str]]`` maps ``class_id``
                to per-class label lists, enabling correct labeling for
                datasets with multiple skeleton types.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.

        Example:
            Single-skeleton example:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0]),
            ...     visible=np.array([[True, True, True]]),
            ... )
            >>> annotator = sv.VertexLabelAnnotator(
            ...     color=sv.Color.ROBOFLOW,
            ...     text_color=sv.Color.WHITE,
            ...     border_radius=5,
            ... )
            >>> result = annotator.annotate(
            ...     scene=image.copy(),
            ...     key_points=key_points,
            ...     labels=["head", "L-foot", "R-foot"],
            ... )

            ```

            Multi-skeleton example with per-class labels:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]],
            ...          [[700, 300], [650, 500], [0, 0]]],
            ...         dtype=np.float32,
            ...     ),
            ...     class_id=np.array([0, 1]),
            ...     visible=np.array(
            ...         [[True, True, True],
            ...          [True, True, False]],
            ...     ),
            ... )
            >>> annotator = sv.VertexLabelAnnotator(
            ...     color=sv.Color.ROBOFLOW,
            ...     text_color=sv.Color.WHITE,
            ...     border_radius=5,
            ... )
            >>> result = annotator.annotate(
            ...     scene=image.copy(),
            ...     key_points=key_points,
            ...     labels={
            ...         0: ["head", "L-foot", "R-foot"],
            ...         1: ["top", "bottom", "pad"],
            ...     },
            ... )

            ```

            Per-keypoint palette example:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((800, 800, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[400, 200], [300, 500], [500, 500]]],
            ...         dtype=np.float32,
            ...     ),
            ... )
            >>> annotator = sv.VertexLabelAnnotator(
            ...     color=sv.ColorPalette.DEFAULT,
            ...     text_color=sv.Color.BLACK,
            ...     color_lookup=sv.ColorLookup.KEYPOINT,
            ... )
            >>> result = annotator.annotate(
            ...     scene=image.copy(),
            ...     key_points=key_points,
            ...     labels=["head", "L-foot", "R-foot"],
            ... )

            ```
        """
        font = cv2.FONT_HERSHEY_SIMPLEX

        if not isinstance(scene, np.ndarray):
            return scene
        skeletons_count, points_count, _ = key_points.xy.shape
        if skeletons_count == 0:
            return scene
        self._validate_legacy_color_lists(points_count)

        all_anchors: list[tuple[int, int]] = []
        all_labels: list[str] = []
        all_colors: list[Color] = []
        all_text_colors: list[Color] = []

        for i in range(skeletons_count):
            xy = key_points.xy[i, :, :2]

            class_id = (
                int(key_points.class_id[i]) if key_points.class_id is not None else None
            )
            instance_labels = self._resolve_labels(labels, points_count, class_id)

            for j in range(points_count):
                if not _has_finite_coordinates(xy[j]):
                    continue
                # Preserve the existing tolerance without visibility, but do not
                # discard explicitly visible nonzero coordinates near the origin.
                if key_points.visible is None:
                    if np.allclose(xy[j], 0):
                        continue
                elif not key_points.visible[i, j] or np.all(xy[j] == 0):
                    continue

                anchor = (int(xy[j][0]), int(xy[j][1]))
                all_anchors.append(anchor)
                all_labels.append(instance_labels[j])
                all_colors.append(
                    self._resolve_label_color_legacy(self.color, key_points, i, j)
                )
                all_text_colors.append(
                    self._resolve_label_color_legacy(self.text_color, key_points, i, j)
                )

        if not all_anchors:
            return scene

        xyxy = np.array(
            [
                self.get_text_bounding_box(
                    text=label,
                    font=font,
                    text_scale=self.text_scale,
                    text_thickness=self.text_thickness,
                    center_coordinates=anchor,
                )
                for anchor, label in zip(all_anchors, all_labels)
            ]
        )
        xyxy_padded = pad_boxes(xyxy=xyxy, px=self.text_padding)

        if self.smart_position:
            # Spread the labels within the frame: without the frame size, a push
            # can move a vertex label off the image, where it is not drawn.
            xyxy_padded = spread_out_boxes(
                xyxy_padded, resolution_wh=(scene.shape[1], scene.shape[0])
            )
            xyxy = pad_boxes(xyxy=xyxy_padded, px=-self.text_padding)

        for text, color, text_color, box, box_padded in zip(
            all_labels, all_colors, all_text_colors, xyxy, xyxy_padded
        ):
            draw_rounded_rectangle(
                scene=scene,
                rect=Rect.from_xyxy(box_padded),
                color=color,
                border_radius=self.border_radius,
            )
            # Keep the last line's descent inside the expanded background.
            text_origin = (
                box[0],
                box[3]
                - _extra_lines_height(text, font, self.text_scale, self.text_thickness),
            )
            _draw_antialiased(
                scene,
                text_color.as_bgr(),
                lambda image, draw_color: cv2.putText(
                    image,
                    text,
                    text_origin,
                    font,
                    self.text_scale,
                    draw_color,
                    self.text_thickness,
                    lineType=cv2.LINE_AA,
                ),
            )

        return scene

    @staticmethod
    def get_text_bounding_box(
        text: str,
        font: int,
        text_scale: float,
        text_thickness: int,
        center_coordinates: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        text_w, text_h = cv2.getTextSize(
            text=text,
            fontFace=font,
            fontScale=text_scale,
            thickness=text_thickness,
        )[0]
        # getTextSize reports one line's height; include extra lines and descent.
        text_h += _extra_lines_height(text, font, text_scale, text_thickness)
        center_x, center_y = center_coordinates
        return (
            center_x - text_w // 2,
            center_y - text_h // 2,
            center_x + text_w // 2,
            center_y + text_h // 2,
        )

    @staticmethod
    def _resolve_labels(
        labels: list[str] | dict[int, list[str]] | None,
        points_count: int,
        class_id: int | None = None,
    ) -> list[str]:
        """Return the label list for a single instance."""
        if labels is None:
            return [str(j) for j in range(points_count)]

        resolved: list[str]
        if isinstance(labels, dict):
            if class_id is None:
                raise ValueError(
                    "labels is a dict but class_id is None; "
                    "KeyPoints must have class_id set."
                )
            if class_id not in labels:
                raise ValueError(f"No labels defined for class_id={class_id}.")
            resolved = labels[class_id]
        else:
            resolved = labels

        if len(resolved) != points_count:
            raise ValueError(
                f"Number of labels ({len(resolved)}) must match "
                f"number of key points ({points_count})."
            )
        return resolved

    def _validate_legacy_color_lists(self, points_count: int) -> None:
        """Check deprecated ``list[Color]`` inputs hold one color per keypoint.

        Runs once per ``annotate()`` call, before any visibility filtering, so a
        wrong-length list fails on every frame, not only when a point is drawn.
        Covers both ``color`` and ``text_color``.

        Args:
            points_count: Number of keypoints per skeleton.

        Raises:
            ValueError: If a ``list[Color]`` length differs from ``points_count``.
        """
        for color_input in (self.color, self.text_color):
            if isinstance(color_input, list) and len(color_input) != points_count:
                raise ValueError(
                    f"Number of colors ({len(color_input)}) must match "
                    f"number of key points ({points_count})."
                )

    def _resolve_label_color_legacy(
        self,
        color_input: Color | list[Color] | ColorPalette,
        key_points: KeyPoints,
        instance_idx: int,
        keypoint_idx: int,
    ) -> Color:
        """Backward-compatibility shim for resolving a label color.

        Handles the deprecated ``list[Color]`` input type by indexing
        directly into the list. For :class:`~supervision.draw.color.Color`
        and :class:`~supervision.draw.color.ColorPalette` inputs, delegates to
        :func:`~supervision.key_points.annotators._resolve_keypoint_color`.

        .. deprecated:: 0.32.0
            When ``list[Color]`` support is removed in ``0.35.0``, delete this
            method and call ``_resolve_keypoint_color`` directly. The call
            sites in ``annotate()`` should change from::

                self._resolve_label_color_legacy(self.color, ...)

            to::

                _resolve_keypoint_color(
                    color=self.color,
                    color_lookup=self.color_lookup,
                    key_points=key_points,
                    instance_idx=i,
                    keypoint_idx=keypoint_idx,
                )
        """
        if isinstance(color_input, list):
            # Length already checked once per annotate() call.
            return color_input[keypoint_idx]
        return _resolve_keypoint_color(
            color=color_input,
            color_lookup=self.color_lookup,
            key_points=key_points,
            instance_idx=instance_idx,
            keypoint_idx=keypoint_idx,
        )


class JointAngleAnnotator(BaseKeyPointAnnotator):
    """Draws an arc at each joint, between its two rays, labelled with the angle.

    The angles come from :func:`~supervision.key_points.angles.joint_angles`, so a
    joint is skipped whenever its angle is ``NaN``: one of its points is hidden via
    ``key_points.visible``, has a non-finite x/y coordinate or sits at ``[0, 0]``.
    The annotator applies no confidence threshold of its own; filter or hide
    unreliable points before annotating. Joints narrower than one degree get no
    arc, only their label when ``show_value`` is set. Because the interior angle
    never exceeds 180 degrees, the arc of a joint that bends through straight moves
    to the other side. On a BGRA scene, arcs and labels are composited according
    to their coverage and other pixels keep their alpha.
    """

    def __init__(
        self,
        angles: Sequence[JointAngle],
        color: Color | ColorPalette = Color.ROBOFLOW,
        thickness: int = 2,
        radius: int = 20,
        show_value: bool = True,
        text_color: Color | ColorPalette = Color.WHITE,
        text_scale: float = 0.5,
        text_thickness: int = 1,
        text_padding: int = 4,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ) -> None:
        """
        Args:
            angles: The joints to draw, see
                :class:`~supervision.key_points.angles.JointAngle`.
            color: The :class:`~supervision.draw.color.Color` or
                :class:`~supervision.draw.color.ColorPalette` of the arcs and of the
                label backgrounds.
            thickness: The line thickness of the arcs.
            radius: The radius of the arcs, in pixels.
            show_value: Whether to label each arc with its angle in whole degrees,
                such as ``90°``. OpenCV versions below 5 draw the plain number.
            text_color: The :class:`~supervision.draw.color.Color` or
                :class:`~supervision.draw.color.ColorPalette` of the label text.
            text_scale: The font scale of the label text.
            text_thickness: The thickness of the label text.
            text_padding: The padding between the label text and its background.
            color_lookup: :class:`~supervision.annotators.utils.ColorLookup`
                strategy for mapping palette colors to joints. Options are
                ``INDEX`` (per-skeleton index), ``CLASS`` (per ``class_id``),
                and ``KEYPOINT`` (per keypoint index; a joint takes the color of
                its ``joint`` point).

        Raises:
            ValueError: If ``radius`` or ``thickness`` is not positive, or if
                ``color_lookup`` is ``TRACK``;
                :class:`~supervision.key_points.core.KeyPoints` carry no
                ``tracker_id``.
        """
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}.")
        if thickness <= 0:
            raise ValueError(f"thickness must be positive, got {thickness}.")
        self.angles = tuple(angles)
        self.color = color
        self.thickness = thickness
        self.radius = radius
        self.show_value = show_value
        self.text_color = text_color
        self.text_scale = text_scale
        self.text_thickness = text_thickness
        self.text_padding = text_padding
        self.color_lookup = _validate_keypoint_color_lookup(color_lookup)

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, key_points: KeyPoints) -> ImageType:
        """Annotates the given scene with an arc, and optionally the angle in
        degrees, at every measurable joint of every skeleton.

        Args:
            scene: The image where the joint angles will be drawn. `ImageType` is a
                flexible type, accepting either `numpy.ndarray` or `PIL.Image.Image`.
            key_points: A collection of key points. Only the first two coordinate
                channels, x and y, determine angles and pixel positions.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.
            ValueError: If a joint refers to a position outside the key points.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((200, 200, 3), dtype=np.uint8)
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array(
            ...         [[[100, 50], [100, 100], [150, 100]]],
            ...         dtype=np.float32,
            ...     )
            ... )
            >>> from supervision.key_points.angles import JointAngle
            >>> knee = JointAngle(name="knee", start=0, joint=1, end=2)
            >>> annotator = sv.JointAngleAnnotator(angles=[knee])
            >>> result = annotator.annotate(image.copy(), key_points)

            ```
        """
        if len(key_points) == 0 or not self.angles:
            return scene

        _draw_with_opaque_bgr(scene, key_points, self._draw)
        return scene

    def _draw(self, scene: npt.NDArray[np.uint8], key_points: KeyPoints) -> None:
        """Resolve the measured joints and draw their arcs and optional labels."""
        values = joint_angles(key_points, self.angles)
        xy = key_points.xy[..., :2].astype(np.float64)
        skeleton_indices, angle_indices = np.nonzero(np.isfinite(values))
        # An explicit dtype: mixed NumPy integer types would promote to float.
        joint_indices = np.array(
            [self.angles[index].joint for index in angle_indices], dtype=np.intp
        )
        centers = xy[skeleton_indices, joint_indices]
        # A measurable joint may lie outside the drawing backend's pixel range.
        pixel_limits = np.iinfo(np.int32)
        drawable = ((centers >= pixel_limits.min) & (centers <= pixel_limits.max)).all(
            axis=1
        )
        measured = list(zip(skeleton_indices[drawable], angle_indices[drawable]))
        # Resolve every color before the first draw, as VertexLabelAnnotator does,
        # so a lookup that raises leaves the caller's scene untouched.
        joint_colors = [
            self._resolve_joint_colors(
                key_points, int(skeleton_index), self.angles[angle_index].joint
            )
            for skeleton_index, angle_index in measured
        ]
        for (skeleton_index, angle_index), (color, text_color) in zip(
            measured, joint_colors
        ):
            angle = self.angles[angle_index]
            joint_xy = xy[skeleton_index, angle.joint]
            heading_start = self._heading(xy[skeleton_index, angle.start] - joint_xy)
            heading_end = self._heading(xy[skeleton_index, angle.end] - joint_xy)
            # The interior angle never exceeds 180 degrees, so the arc follows the
            # shorter way round from ray start to ray end. Both backends draw an arc
            # clockwise from the smaller to the larger angle in image coordinates.
            sweep = (heading_end - heading_start + 180.0) % 360.0 - 180.0
            start_angle, end_angle = sorted((heading_start, heading_start + sweep))
            bisector = float(np.radians(heading_start + sweep / 2.0))
            text = f"{values[skeleton_index, angle_index]:.0f}{_DEGREE_SUFFIX}"
            label_text = None if text_color is None else text
            if not self._reaches_scene(scene.shape, joint_xy, bisector, label_text):
                continue
            # Both backends draw whole degrees, so a sub-degree arc would collapse
            # into a dot on the joint; such joints keep only their label.
            if end_angle - start_angle >= 1.0:
                _draw_antialiased(
                    scene,
                    color.as_bgr(),
                    lambda image, draw_color: cv2.ellipse(
                        image,
                        (int(joint_xy[0]), int(joint_xy[1])),
                        (self.radius, self.radius),
                        0.0,
                        start_angle,
                        end_angle,
                        draw_color,
                        self.thickness,
                        cv2.LINE_AA,
                    ),
                )
            if text_color is not None:
                self._draw_value(
                    scene=scene,
                    text=text,
                    color=color,
                    text_color=text_color,
                    joint_xy=joint_xy,
                    bisector=bisector,
                )

    def _resolve_joint_colors(
        self, key_points: KeyPoints, skeleton_index: int, joint_index: int
    ) -> tuple[Color, Color | None]:
        """Return the arc color of a joint and its text color, or ``None`` for the text
        color when no label is shown.

        Both follow ``color_lookup``; under ``KEYPOINT`` a joint takes the colors of its
        joint. A label that is not shown never resolves its text color, so an unused
        ``text_color`` palette cannot raise.
        """
        color = _resolve_keypoint_color(
            color=self.color,
            color_lookup=self.color_lookup,
            key_points=key_points,
            instance_idx=skeleton_index,
            keypoint_idx=joint_index,
        )
        if not self.show_value:
            return color, None
        text_color = _resolve_keypoint_color(
            color=self.text_color,
            color_lookup=self.color_lookup,
            key_points=key_points,
            instance_idx=skeleton_index,
            keypoint_idx=joint_index,
        )
        return color, text_color

    @staticmethod
    def _heading(ray: npt.NDArray[np.float64]) -> float:
        """Return the direction of a ray in degrees, clockwise from +x in the image."""
        return float(np.degrees(np.arctan2(ray[1], ray[0])))

    def _reaches_scene(
        self,
        scene_shape: tuple[int, ...],
        joint_xy: npt.NDArray[np.float64],
        bisector: float,
        text: str | None,
    ) -> bool:
        """Report whether a joint's arc or label can paint a pixel of the scene.

        A joint far off the scene must not be drawn at all: its pixel coordinates can
        leave the drawing backend's range, where the label background raises and the
        arc wraps round onto the scene as a stray stripe. The arc fits in a square of
        half-size ``radius + thickness`` around the joint, and the label in the box of
        :meth:`~supervision.key_points.annotators.JointAngleAnnotator._label_region`,
        which includes a thick glyph stroke reaching past the label's background.

        Args:
            scene_shape: Shape of the scene, starting with its height and width.
            joint_xy: Pixel position of the joint, as ``(x, y)``.
            bisector: Direction from the joint to its label, in radians, clockwise
                from +x in image coordinates.
            text: Label text, or ``None`` when no label is drawn.

        Returns:
            ``True`` when the arc or the label can paint a pixel of the scene, and
                ``False`` when the joint can be skipped.

        Example:
            ```pycon
            >>> knee = JointAngle(name="knee", start=0, joint=1, end=2)
            >>> annotator = JointAngleAnnotator(angles=[knee])
            >>> annotator._reaches_scene((100, 100), np.array([50.0, 50.0]), 0.0, "90")
            True
            >>> # Far left of the scene, with the label on the far side of the joint.
            >>> annotator._reaches_scene(
            ...     (100, 100), np.array([-500.0, 50.0]), np.pi, "90"
            ... )
            False

            ```
        """
        height, width = scene_shape[:2]
        # One pixel for the anti-aliased edge and one for truncating the float
        # position to whole pixels, so no pixel the backend would paint is lost.
        reach = self.radius + self.thickness + 2.0
        # A joint near enough to the scene paints it with its arc, so only joints
        # outside that margin need the costlier label-box check below.
        if (
            # The joint lies within `reach` of the scene on both axes, so the arc
            # around it can touch a scene pixel.
            -reach <= joint_xy[0] <= width - 1 + reach
            and -reach <= joint_xy[1] <= height - 1 + reach
        ):
            return True
        if text is None:
            return False
        region = self._label_region(text, joint_xy, bisector)
        # A label with no region lies beyond the int32 pixel range, far from any scene.
        if region is None:
            return False
        x_min, y_min, x_max, y_max = region
        # The label box overlaps the scene when it is not wholly past any of its four
        # edges.
        return x_min < width and y_min < height and x_max > 0 and y_max > 0

    def _label_region(
        self, text: str, joint_xy: npt.NDArray[np.float64], bisector: float
    ) -> tuple[int, int, int, int] | None:
        """Return the box a joint's label can paint, as its renderer bounds it.

        The box holds the padded background and the glyphs with their whole stroke,
        laid out and bounded as :func:`~supervision.draw.primitives.draw_text` does,
        so a thick stroke reaching past the background is included. Glyphs drawn at a
        negative scale are mirrored around their origin, so their mirrored bounds are
        added.

        Args:
            text: Label text.
            joint_xy: Pixel position of the joint, as ``(x, y)``.
            bisector: Direction from the joint to its label, in radians, clockwise
                from +x in image coordinates.

        Returns:
            The box as ``(x_min, y_min, x_max, y_max)`` in scene pixels, with exclusive
                maximums, or ``None`` when the label lies beyond the int32 pixel range.

        Example:
            ```pycon
            >>> knee = JointAngle(name="knee", start=0, joint=1, end=2)
            >>> annotator = JointAngleAnnotator(angles=[knee])
            >>> joint = np.array([50.0, 50.0])
            >>> x_min, y_min, x_max, y_max = annotator._label_region("90", joint, 0.0)
            >>> center = annotator._label_placement("90", joint, 0.0)
            >>> bool(x_min < center[0] < x_max and y_min < center[1] < y_max)
            True
            >>> annotator._label_region("90", np.array([3e9, 50.0]), 0.0) is None
            True

            ```
        """
        center = self._label_placement(text, joint_xy, bisector)
        text_rect, text_origin, text_size, text_baseline = _text_layout(
            text=text,
            text_anchor=Point(x=float(center[0]), y=float(center[1])),
            text_font=cv2.FONT_HERSHEY_SIMPLEX,
            text_scale=self.text_scale,
            text_thickness=self.text_thickness,
            text_padding=self.text_padding,
        )
        region = _text_region(
            text_rect, text_origin, text_size, text_baseline, self.text_thickness
        )
        if region is None or self.text_scale >= 0:
            return region
        mirrored = _mirrored_text_bounds(
            text=text,
            text_origin=text_origin,
            text_font=cv2.FONT_HERSHEY_SIMPLEX,
            text_scale=self.text_scale,
            text_thickness=self.text_thickness,
        )
        return (
            min(region[0], mirrored[0]),
            min(region[1], mirrored[1]),
            max(region[2], mirrored[2]),
            max(region[3], mirrored[3]),
        )

    def _label_placement(
        self, text: str, joint_xy: npt.NDArray[np.float64], bisector: float
    ) -> npt.NDArray[np.float64]:
        """Return the centre of a joint's label, on its bisector just outside the arc.

        The centre sits ``radius + thickness`` plus half the diagonal of the padded
        text box from the joint, so the label never covers the arc or the joint itself.

        Args:
            text: Label text, measured with the annotator's text settings.
            joint_xy: Pixel position of the joint, as ``(x, y)``.
            bisector: Direction from the joint to its label, in radians, clockwise
                from +x in image coordinates. The arc's start and end angles are in
                degrees instead.

        Returns:
            The centre of the label, as ``(x, y)`` in pixels.

        Example:
            ```pycon
            >>> knee = JointAngle(name="knee", start=0, joint=1, end=2)
            >>> annotator = JointAngleAnnotator(angles=[knee], radius=20, thickness=2)
            >>> center = annotator._label_placement("90", np.array([50.0, 50.0]), 0.0)
            >>> bool(center[0] > 50.0 + 20 + 2), float(center[1])
            (True, 50.0)

            ```
        """
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, self.text_scale, self.text_thickness
        )
        half_diagonal = 0.5 * float(
            np.hypot(
                text_width + 2 * self.text_padding, text_height + 2 * self.text_padding
            )
        )
        distance = self.radius + self.thickness + half_diagonal
        return joint_xy + distance * np.array([np.cos(bisector), np.sin(bisector)])

    def _draw_value(
        self,
        scene: npt.NDArray[np.uint8],
        text: str,
        color: Color,
        text_color: Color,
        joint_xy: npt.NDArray[np.float64],
        bisector: float,
    ) -> None:
        """Draw the label on the bisector, just outside the arc so it never covers the
        arc or the joint itself."""
        center = self._label_placement(text, joint_xy, bisector)
        draw_text(
            scene=scene,
            text=text,
            text_anchor=Point(x=float(center[0]), y=float(center[1])),
            text_color=text_color,
            text_scale=self.text_scale,
            text_thickness=self.text_thickness,
            text_padding=self.text_padding,
            background_color=color,
        )
