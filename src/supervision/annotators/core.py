import importlib
import math
import numbers
import re
from collections.abc import Iterable, Iterator
from fractions import Fraction
from functools import lru_cache, partial
from math import sqrt
from types import ModuleType
from typing import Any, ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt
from deprecate import deprecated, void
from PIL import Image, ImageDraw, ImageFont, features
from scipy.interpolate import splev, splprep

from supervision import _cv2 as cv2
from supervision._cv2._text import _label_frame
from supervision.annotators._masked_regions import (
    blur_inside_mask,
    pixelate_inside_mask,
)
from supervision.annotators.base import BaseAnnotator
from supervision.annotators.utils import (
    _DETECTION_COLOR_HELPER_DEPRECATION,
    ColorLookup,
    Trace,
    _iter_resolved_colors,
    _resolve_annotator_color,
    _resolve_detection_color,
    _validate_labels,
    calculate_dynamic_kernel_size,
    calculate_dynamic_pixel_size,
    get_labels_text,
    hex_to_rgba,
    resolve_text_background_xyxy,
    snap_boxes,
    wrap_text,
)
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes._footprints import (
    _detections_to_union_mask,
    _oriented_box_corners,
)
from supervision.detection.shapes.boxes import (
    _sort_box_corners,
    clip_boxes,
    spread_out_boxes,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import (
    mask_to_polygons,
    polygon_to_mask,
    xyxy_to_polygons,
)
from supervision.detection.shapes.masks import _masks_to_roi
from supervision.draw.color import Color, ColorPalette
from supervision.draw.primitives import (
    _draw_antialiased,
    _draw_shapes,
    _Shape,
    _touched_region,
    draw_polygon,
    draw_rounded_rectangle,
    draw_text,
)
from supervision.geometry.core import Point, Position, Rect
from supervision.image.conversion import (
    _annotation_coverage_for,
    _ensure_cv2_image_for_numpy_writes,
    _gray_plane,
    _mark_annotation_coverage,
    _reject_overlapping_pixels,
    ensure_cv2_image_for_class_method,
    ensure_pil_image_for_class_method,
)
from supervision.image.ops import (
    _color_for_canvas,
    _composite_bands_over_bgra,
    _composite_coverage_over_bgra,
    _composite_masked_over_bgra,
    _composite_over_bgra,
    _composites_pixel_by_pixel,
    _is_single_channel,
    _keep_single_channel_axis,
    _match_overlay_to_scene_channels,
    _opacity_alpha,
    _overlay_image,
    _true_bounds,
    _uint16_to_uint8_high_byte,
    crop_image,
    letterbox_image,
    scale_image,
)
from supervision.image.types import ImageType, _is_bgra
from supervision.utils.internal import (
    _DEPRECATION_TEMPLATE_KEYWORD,
    _DEPRECATION_WARNING_STREAM,
    warn_deprecated,
)
from supervision.utils.logger import _get_logger

logger = _get_logger(__name__)


@deprecated(  # type: ignore[untyped-decorator]
    target=_resolve_detection_color,
    deprecated_in="0.32.0",
    remove_in="0.35.0",
    stream=_DEPRECATION_WARNING_STREAM,
    **{_DEPRECATION_TEMPLATE_KEYWORD: _DETECTION_COLOR_HELPER_DEPRECATION},
)
def resolve_color(
    color: Color | ColorPalette,
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | npt.NDArray[np.int_] = ColorLookup.CLASS,
) -> Color:
    """Deprecated: resolve the color used to draw a single detection.

    Releases before `0.32.0` exposed this helper from this module as a side effect of
    the annotators importing it, so the name stays importable here until `0.35.0`.
    """
    return void(color, detections, detection_idx, color_lookup)  # type: ignore[no-any-return]


# Hebrew, Arabic, Syriac, Thaana, NKo and their presentation forms
_RTL_TEXT = re.compile("[֐-ࣿיִ-﷿ﹰ-ﻼ]")


@lru_cache(maxsize=2)
def _warn_unshaped_rtl_text(unsupported_mode: bool = False) -> None:
    """Warn once when Pillow cannot shape right-to-left text."""
    # Pillow joins Arabic letters and orders right-to-left text only with Raqm
    if not features.check("raqm"):
        if unsupported_mode:
            logger.warning(
                "The `rtl` extra requires RGB or RGBA images. Pillow needs Raqm "
                "to shape right-to-left labels. Convert the image to RGB or RGBA "
                "to use the extra."
            )
        else:
            logger.warning(
                "Right-to-left labels (Arabic, Hebrew) need Pillow with Raqm or the "
                "`rtl` extra to render correctly. Run `uv pip install "
                "'supervision[rtl]'` or `uv add supervision --extra rtl`."
            )


@lru_cache
def _load_icon_from_path(
    icon_path: str, icon_resolution_wh: tuple[int, int]
) -> npt.NDArray[np.uint8]:
    """Load and resize an icon image through a cache shared by annotators.

    Icons are read unchanged to keep their alpha channel, which also keeps a grayscale
    PNG as a 2-D array and a 16-bit PNG at 16 bits. A 16-bit icon is scaled down to 8
    bits and a grayscale icon is expanded to BGR, the depth and layout the icon overlay
    draws; an icon of any other pixel type is rejected. An icon without alpha gets an
    opaque one, so the padding that keeps its aspect ratio is transparent.
    """
    icon = cv2.imread(icon_path, cv2.IMREAD_UNCHANGED)
    if icon is None:
        raise FileNotFoundError(f"Error: Couldn't load the icon image from {icon_path}")
    icon_array: npt.NDArray[np.uint8]
    if icon.dtype == np.uint8:
        icon_array = cast(npt.NDArray[np.uint8], icon)
    elif icon.dtype == np.uint16:
        # The overlay writes the icon into an 8-bit scene, where a 16-bit value wraps
        # modulo 256 and redraws a bright icon as a dark one; keep the high byte.
        icon_array = _uint16_to_uint8_high_byte(icon)
    else:
        raise ValueError(
            f"Icon image ('{icon_path}') has an unsupported pixel type "
            f"('{icon.dtype}'); an icon must be 8-bit or 16-bit."
        )
    if icon_array.ndim == 2:
        icon_array = cast(
            npt.NDArray[np.uint8], cv2.cvtColor(icon_array, cv2.COLOR_GRAY2BGR)
        )
    if icon_array.shape[2] == 3:
        # Letterboxing pads BGR with opaque black but BGRA with transparent pixels,
        # so give an opaque icon an alpha channel to keep the scene around it.
        opaque = np.full((*icon_array.shape[:2], 1), 255, dtype=np.uint8)
        icon_array = np.concatenate([icon_array, opaque], axis=2)
    result: npt.NDArray[np.uint8] = letterbox_image(
        image=icon_array, resolution_wh=icon_resolution_wh
    )
    return result


def _normalize_color_input(color: Color | ColorPalette | str) -> Color | ColorPalette:
    """Normalize accepted color inputs to internal color objects.

    Accepts :class:`~supervision.draw.color.Color`,
    :class:`~supervision.draw.color.ColorPalette`, or hex string input. Hex strings are
    parsed via :func:`~supervision.annotators.utils.hex_to_rgba` and converted to
    :class:`~supervision.draw.color.Color` (alpha channel is ignored because annotator
    drawing uses RGB/BGR colors).
    """
    if isinstance(color, str):
        r, g, b, _ = hex_to_rgba(color)
        return Color.from_rgb_tuple((r, g, b))
    return color


CV2_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _draw_circle(
    center: tuple[int, int],
    radius: int,
    color: Color,
    thickness: int,
    image: npt.NDArray[np.uint8],
    offset: tuple[int, int],
) -> None:
    """Draw a circle on `image`, whose top-left pixel is at `offset`.

    Example:
        ```pycon
        >>> image = np.zeros((8, 8, 3), dtype=np.uint8)
        >>> _draw_circle((3, 3), 1, Color.RED, -1, image, (0, 0))
        >>> image[3, 3].tolist()
        [0, 0, 255]

        ```
    """
    cv2.circle(
        image,
        (center[0] - offset[0], center[1] - offset[1]),
        radius,
        _color_for_canvas(color.as_bgr(), image),
        thickness,
    )
    coverage = _annotation_coverage_for(image)
    if coverage is not None:
        cv2.circle(
            coverage,
            (center[0] - offset[0], center[1] - offset[1]),
            radius,
            255,
            thickness,
        )


def _drawable_box_corners(detections: Detections) -> npt.NDArray[np.int_]:
    """Read oriented boxes as one integer contour per detection.

    Args:
        detections: :class:`~supervision.detection.core.Detections` with corners in
            `data[ORIENTED_BOX_COORDINATES]`.

    Returns:
        Integer points of shape `(N, K, 2)`, where `K` is the number of corners.

    Raises:
        ValueError: If the corners are neither flat, contours nor grids of points, or
            have fewer rows than detections.

    Examples:
        ```pycon
        >>> detections = Detections(
        ...     xyxy=np.array([[1, 0, 3, 2]]),
        ...     data={ORIENTED_BOX_COORDINATES: np.array([[1, 0, 3, 0, 3, 2, 1, 2]])},
        ... )
        >>> _drawable_box_corners(detections).tolist()
        [[[1, 0], [3, 0], [3, 2], [1, 2]]]

        ```
    """
    corners = np.asarray(detections.data[ORIENTED_BOX_COORDINATES])
    layout = corners.shape[1:]
    corner_count = math.prod(layout) // 2
    # OpenCV reads a point list with an extra axis of one in any place as a contour.
    contour_layouts = (
        (corner_count, 2),
        (corner_count, 1, 2),
        (1, corner_count, 2),
        (corner_count, 2, 1),
    )
    # OpenCV also reads two bare numbers as one point, and draws nothing without any.
    is_contour = layout in contour_layouts or layout == (2,) or corners.size == 0
    # Drawing without OpenCV also joined a grid of points, such as two by two corners.
    is_grid = not is_contour and len(layout) == 3 and layout[-1] == 2
    count = len(detections)
    if not (is_contour or is_grid) or len(corners) < count:
        return _oriented_box_corners(detections).astype(int)
    if len(corners) > count:
        warn_deprecated(
            "Drawing oriented boxes with more rows of corners than detections is "
            "deprecated in `0.34.4` and raises `ValueError` from `0.37.0`. Pass one "
            "row per detection."
        )
    if corner_count != 4:
        warn_deprecated(
            f"Drawing oriented boxes with a corner count of {corner_count} is "
            "deprecated in `0.34.4` and raises `ValueError` from `0.37.0`. Pass four "
            "corners per detection."
        )
    if is_grid:
        warn_deprecated(
            f"Drawing oriented boxes from corners of shape `{corners.shape}` is "
            "deprecated in `0.34.4` and raises `ValueError` from `0.37.0`. Pass "
            "corners of shape `(N, 4, 2)`."
        )
    return corners[:count].reshape(count, corner_count, 2).astype(int)


def _has_custom_anchors(detections: Detections) -> bool:
    """Tell whether a subclass or the instance itself replaces the anchor method.

    Args:
        detections: :class:`~supervision.detection.core.Detections` to inspect.

    Returns:
        `True` when anchors do not come from the built-in method.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> from supervision.annotators.core import _has_custom_anchors
        >>> _has_custom_anchors(sv.Detections.empty())
        False

        ```
    """
    # Whether calling the method would run anything but the built-in implementation.
    return (
        # An attribute set on the instance shadows the method of its class.
        "get_anchors_coordinates" in vars(detections)
        # A subclass overrides the method for all its instances.
        or type(detections).get_anchors_coordinates
        is not Detections.get_anchors_coordinates
    )


def _order_box_corners(
    detections: Detections, *, preserve_anchors: bool = False
) -> Detections:
    """Provide ordered visible box corners for rendering without changing the input.

    Args:
        detections: :class:`~supervision.detection.core.Detections` whose boxes
            may have swapped corners.
        preserve_anchors: Leave detections with a custom anchor method unchanged.

    Returns:
        The original detections when their geometry already suits the renderer,
        or detections with ordered coordinates and the original metadata.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> from supervision.annotators.core import _order_box_corners
        >>> detections = sv.Detections(xyxy=np.array([[40, 40, 10, 10]]))
        >>> _order_box_corners(detections).xyxy
        array([[10, 10, 40, 40]])

        ```
    """
    if preserve_anchors and _has_custom_anchors(detections):
        return detections

    original = detections.xyxy
    xyxy = (
        np.ma.asarray(original)
        if np.ma.isMaskedArray(original)
        else np.asarray(original)
    )
    reversed_axes = np.ma.filled(xyxy[:, :2] > xyxy[:, 2:], False)
    if not reversed_axes.any():
        if type(original) in (np.ndarray, np.ma.MaskedArray):
            return detections
        ordered = xyxy
    elif isinstance(xyxy, np.ma.MaskedArray):
        # Swap only fully visible pairs, so a hidden endpoint cannot change its
        # visible partner and an independent axis can still be ordered.
        ordered = xyxy.copy()
        rows, axes = np.nonzero(reversed_axes)
        ordered[rows, axes] = xyxy[rows, axes + 2]
        ordered[rows, axes + 2] = xyxy[rows, axes]
    else:
        ordered = _sort_box_corners(xyxy)

    return Detections(
        xyxy=ordered,
        mask=detections.mask,
        confidence=detections.confidence,
        class_id=detections.class_id,
        tracker_id=detections.tracker_id,
        data=detections.data,
        metadata=detections.metadata,
    )


class _BaseLabelAnnotator(BaseAnnotator):
    """Base class for annotators that add labels to detections.

    Attributes:
        color: The color to use for the label background.
        color_lookup: The method used to determine the color of the label.
        text_color: The color to use for the label text.
        text_padding: The padding around the label text, in pixels.
        text_anchor: The position of the text relative to the detection
            bounding box.
        text_offset: A tuple of 2D coordinates `(x, y)` to
            offset the text position from the anchor point, in pixels.
        border_radius: The radius of the label background corners, in pixels.
        smart_position: Whether to intelligently adjust the label position to
            avoid overlapping with other elements.
        max_line_length: Maximum number of characters per line before
            wrapping the text. None means no wrapping.
    """

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        text_color: Color | ColorPalette | str = Color.WHITE,
        text_padding: int = 10,
        text_position: Position = Position.TOP_LEFT,
        text_offset: tuple[int, int] = (0, 0),
        border_radius: int = 0,
        smart_position: bool = False,
        max_line_length: int | None = None,
    ):
        """Initializes the _BaseLabelAnnotator.

        Args:
            color: The color to use for the label
                background.
            color_lookup: The method used to determine the color
                of the label
            text_color: The color to use for the
                label text.
            text_padding: The padding around the label text, in pixels.
            text_position: The position of the text relative to the
                detection bounding box.
            text_offset: A tuple of 2D coordinates
                `(x, y)` to offset the text position from the anchor point, in pixels.
            border_radius: The radius of the label background corners,
                in pixels.
            smart_position: Whether to intelligently adjust the label
                position to avoid overlapping with other elements.
            max_line_length: Maximum number of characters per
                line before wrapping the text. None means no wrapping.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.color_lookup: ColorLookup = color_lookup
        self.text_color: Color | ColorPalette = _normalize_color_input(text_color)
        self.text_padding: int = text_padding
        self.text_anchor: Position = text_position
        self.text_offset: tuple[int, int] = text_offset
        self.border_radius: int = border_radius
        self.smart_position = smart_position
        self.max_line_length: int | None = max_line_length

    def _adjust_labels_in_frame(
        self,
        resolution_wh: tuple[int, int],
        labels: list[str],
        label_properties: npt.NDArray[np.float32],
    ) -> npt.NDArray[np.float32]:
        """Adjusts the position of labels to ensure they stay within the frame
        boundaries.

        Args:
            resolution_wh: The width and height of the frame.
            labels: The list of text labels.
            label_properties: An array of label properties, where each row
                            contains [x1, y1, x2, y2, text_height, ...].

        Returns:
            The adjusted label properties.
        """
        adjusted_properties = label_properties.copy()

        # First, make sure the boxes don't go outside the frame
        adjusted_properties[:, :4] = snap_boxes(
            adjusted_properties[:, :4],
            resolution_wh,
        )

        # Apply the spread out algorithm to avoid box overlaps
        if len(labels) > 1:
            # Extract the box coordinates
            boxes = adjusted_properties[:, :4]
            # Spread the labels within the frame: snapping a label that was pushed
            # off-frame back afterwards would put it on top of its neighbor again.
            spread_boxes = spread_out_boxes(boxes, resolution_wh=resolution_wh)
            # Update the properties with the spread out boxes
            adjusted_properties[:, :4] = spread_boxes

            # Additional check to ensure boxes are still within frame after spreading
            adjusted_properties[:, :4] = snap_boxes(
                adjusted_properties[:, :4], resolution_wh
            )

        return cast(
            npt.NDArray[np.float32],
            np.asarray(adjusted_properties, dtype=np.float32),
        )


class BoxAnnotator(BaseAnnotator):
    """A class for drawing bounding boxes on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the bounding box lines.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.color_lookup: ColorLookup = color_lookup

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with bounding boxes based on the provided
        detections.

        Args:
            scene: The image where bounding boxes will be drawn. `ImageType`
                is a flexible type, accepting either `numpy.ndarray` or
                `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> box_annotator = sv.BoxAnnotator()
            >>> annotated_frame = box_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![bounding-box-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/bounding-box-annotator-example-purple.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        return _draw_shapes(
            scene, partial(self._shapes, detections, custom_color_lookup)
        )

    def _shapes(
        self,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
    ) -> Iterator[_Shape]:
        """Yield the regions each box touches, with how to draw it.

        Example:
            ```pycon
            >>> detections = Detections(
            ...     xyxy=np.array([[8, 8, 16, 16]]), class_id=np.array([0])
            ... )
            >>> annotator = BoxAnnotator(color=Color.RED)
            >>> extent, draw = next(annotator._shapes(detections, None))
            >>> image = np.zeros((32, 32, 3), dtype=np.uint8)
            >>> draw(image, (0, 0))
            >>> extent is not None and bool(image.any())
            True

            ```
        """
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
            margin = abs(self.thickness) + 2
            region = ((x1, x2), (y1, y2), margin, self.thickness > 0)
            yield region, partial(self._draw, (x1, y1, x2, y2), color)

    def _draw(
        self,
        xyxy: tuple[int, int, int, int],
        color: Color,
        image: npt.NDArray[np.uint8],
        offset: tuple[int, int],
    ) -> None:
        """Draw one box on `image`, whose top-left pixel is at `offset`.

        Example:
            ```pycon
            >>> image = np.zeros((8, 8, 3), dtype=np.uint8)
            >>> BoxAnnotator()._draw((1, 1, 5, 5), Color.RED, image, (0, 0))
            >>> image[1, 1].tolist()
            [0, 0, 255]

            ```
        """
        (x1, y1, x2, y2), (dx, dy) = xyxy, offset
        cv2.rectangle(
            img=image,
            pt1=(x1 - dx, y1 - dy),
            pt2=(x2 - dx, y2 - dy),
            color=_color_for_canvas(color.as_bgr(), image),
            thickness=self.thickness,
        )
        coverage = _annotation_coverage_for(image)
        if coverage is not None:
            # A same-value stroke is invisible to the grayscale difference mask.
            cv2.rectangle(
                coverage, (x1 - dx, y1 - dy), (x2 - dx, y2 - dy), 255, self.thickness
            )


class OrientedBoxAnnotator(BaseAnnotator):
    """A class for drawing oriented bounding boxes on an image using provided
    detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the bounding box lines.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.color_lookup: ColorLookup = color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with oriented bounding boxes based on the provided
        detections.

        Args:
            scene: The image where bounding boxes will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate. Oriented corners may have
                shape `(N, 4, 2)` or `(N, 8)`, or be OpenCV contours of shape
                `(N, 4, 1, 2)`, `(N, 1, 4, 2)` or `(N, 4, 2, 1)`. Nested corners
                and contours with another number of points, including one point per
                box of shape `(N, 2)`, are deprecated in `0.34.4` and raise
                `ValueError` from `0.37.0`. So are grids of points, such as
                `(N, 2, 2, 2)`, and more rows than detections, of which the first
                ones are drawn.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from ultralytics import YOLO

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = YOLO("yolov8n-obb.pt")

            result = model(image)[0]
            detections = sv.Detections.from_ultralytics(result)

            oriented_box_annotator = sv.OrientedBoxAnnotator()
            annotated_frame = oriented_box_annotator.annotate(
                scene=image.copy(),
                detections=detections
            )
            ```

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from supervision.config import ORIENTED_BOX_COORDINATES
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> obb = np.array([[[20, 20], [80, 20], [80, 80], [20, 80]]])
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0]),
            ...     data={ORIENTED_BOX_COORDINATES: obb},
            ... )
            >>> oriented_box_annotator = sv.OrientedBoxAnnotator()
            >>> annotated_frame = oriented_box_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```
        """
        if not isinstance(scene, np.ndarray) or detections.is_empty():
            return scene
        if detections.data is None or ORIENTED_BOX_COORDINATES not in detections.data:
            return scene
        obb_boxes = _drawable_box_corners(detections)

        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            obb = obb_boxes[detection_idx]

            cv2.drawContours(
                scene,
                [obb],
                0,
                _color_for_canvas(color.as_bgr(), scene),
                self.thickness,
            )
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                cv2.drawContours(coverage, [obb], 0, 255, self.thickness)

        return scene


# --- Shared mask-painting utilities ---
def _iter_mask_crops(
    detections: Detections,
) -> Iterator[tuple[int, npt.NDArray[np.bool_], npt.NDArray[np.int32] | None]]:
    """Yield ``(detection_idx, mask_or_crop, offset_or_None)`` for each mask.

    Encapsulates the :class:`~supervision.detection.shapes.compact_mask.CompactMask` vs
    dense dispatch so individual annotators do not need inline ``isinstance``
    checks. For
    :class:`~supervision.detection.shapes.compact_mask.CompactMask` inputs yields
    the bbox crop and its ``(x1, y1)`` image-space origin; for dense masks
    yields the full-frame boolean slice with ``offset=None``.

    Args:
        detections: Object detections whose masks to iterate.

    Yields:
        Tuple of ``(detection_idx, mask_or_crop, offset_or_None)``.
        ``mask_or_crop`` is boolean (crop-sized for
        :class:`~supervision.detection.shapes.compact_mask.CompactMask`, full-frame
        for dense). ``offset_or_None`` is an int32 ``(x1, y1)`` array for
        crop→image translation, or ``None`` for dense masks.
    """
    masks = detections.mask
    if masks is None:
        return
    # TODO: replace isinstance dispatch with a MaskLike Protocol (separate PR)
    compact_mask = masks if isinstance(masks, CompactMask) else None
    for detection_idx in range(len(detections)):
        if compact_mask is None:
            yield (
                detection_idx,
                cast(npt.NDArray[np.bool_], masks[detection_idx]),
                None,
            )
        else:
            yield (
                detection_idx,
                compact_mask.crop(detection_idx),
                compact_mask.offsets[detection_idx],
            )


def _pillow_fill(color: Color, mode: str) -> float | tuple[int, ...]:
    """Return `color` as the fill Pillow's `ImageDraw` accepts for a scene of `mode`.

    Pillow rejects an RGB tuple on grayscale modes. Those take the first (blue) BGR
    channel, as :func:`~supervision.image.ops._color_for_canvas` does, so rich
    labels match what the other annotators draw on the same scene. Integer modes
    deeper than 8 bits scale it by 257, the mapping of 0-255 onto 0-65535 that
    :func:`~supervision.image.conversion.ensure_cv2_image_for_class_method` applies.
    Pillow reads a fill tuple in the scene's own color space, so CMYK, YCbCr, LAB
    and HSV scenes get the color converted the way Pillow converts RGB pixels, as
    the other annotators' RGB drawing is converted back to those modes.

    Args:
        color: Color to draw.
        mode: Pillow mode of the scene.

    Returns:
        Fill value for `ImageDraw` on an image of that mode.
    """
    if mode == "1":
        return 255 if color.b >= 128 else 0
    if mode in ("L", "F"):
        return color.b
    if mode in ("LA", "La"):
        # The fill is opaque, so the premultiplied `La` value equals the `LA` one.
        return (color.b, 255)
    if mode == "I" or mode.startswith("I;16"):
        return color.b * 257
    if mode in ("CMYK", "YCbCr", "LAB", "HSV"):
        pixel = Image.new("RGB", (1, 1), color.as_rgb()).convert(mode).getpixel((0, 0))
        return cast(tuple[int, ...], pixel)
    return color.as_rgb()


def _paint_crop(
    canvas: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_],
    color: tuple[int, ...],
) -> None:
    """Paint the foreground of a crop in place.

    For three-channel crops of at least 256 pixels, copy each channel through
    the mask to avoid allocating coordinate arrays. Other crops use indexing.

    Args:
        canvas: Image view to update in place.
        mask: Boolean foreground inside the view.
        color: Channel values in canvas order.

    Example:
        ```pycon
        >>> image = np.zeros((1, 2, 3), dtype=np.uint8)
        >>> _paint_crop(image, np.array([[True, False]]), (10, 20, 30))
        >>> image.tolist()
        [[[10, 20, 30], [0, 0, 0]]]

        ```
    """
    if canvas.ndim == 3 and canvas.shape[2] == 3 and mask.size >= 256:
        for channel, value in enumerate(np.asarray(color, dtype=canvas.dtype)):
            np.copyto(canvas[..., channel], value, where=mask)
    else:
        canvas[mask] = color


#: Most masks :class:`~supervision.annotators.core.HaloAnnotator` draws region by
#: region; with more, it blurs the whole frame. The cap also bounds the Python
#: loops in :func:`~supervision.annotators.core._halo_regions`.
_HALO_MAX_REGION_MASKS = 64

#: A region box and the masks it paints, in order; `None` paints every mask.
_HaloRegion = tuple[tuple[int, int, int, int], npt.NDArray[np.intp] | None]


def _mask_boxes(
    masks: CompactMask | npt.NDArray[Any], image_shape: tuple[int, int]
) -> list[tuple[int, int, int, int] | None]:
    """Return the box of every mask, with exclusive right and bottom edges.

    Dense masks get their tight box, or `None` when empty. Compact masks get their
    stored crop, clipped to the image, or `None` when it has no foreground or no
    part of it is inside.

    Example:
        ```pycon
        >>> masks = np.zeros((2, 4, 6), dtype=bool)
        >>> masks[0, 1:3, 2:5] = True
        >>> _mask_boxes(masks, (4, 6))
        [(2, 1, 5, 3), None]

        ```
    """
    height, width = image_shape
    if isinstance(masks, CompactMask):
        boxes: list[tuple[int, int, int, int] | None] = []
        # The area is read from the run lengths, without decoding any crop.
        areas = masks.area.tolist()
        for (x1, y1, x2, y2), area in zip(masks.bbox_xyxy.tolist(), areas):
            box = (max(x1, 0), max(y1, 0), min(x2 + 1, width), min(y2 + 1, height))
            # A crop with no foreground, or outside the image, counts as an empty
            # mask, so its color is still looked up on the whole-frame path.
            inside = box[0] < box[2] and box[1] < box[3]
            boxes.append(box if area > 0 and inside else None)
        return boxes
    return [_true_bounds(np.asarray(mask, dtype=bool)) for mask in masks]


def _box_in_canvas(
    box: tuple[int, int, int, int] | None,
    canvas_origin: tuple[int, int],
    canvas_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Return the part of an image box inside a canvas, in canvas coordinates.

    Example:
        ```pycon
        >>> _box_in_canvas((2, 1, 5, 3), (3, 0), (4, 4))
        (0, 1, 2, 3)
        >>> _box_in_canvas((2, 1, 5, 3), (5, 0), (4, 4)) is None
        True

        ```
    """
    if box is None:
        return None
    origin_x, origin_y = canvas_origin
    canvas_h, canvas_w = canvas_shape
    x1, y1 = max(box[0] - origin_x, 0), max(box[1] - origin_y, 0)
    x2, y2 = min(box[2] - origin_x, canvas_w), min(box[3] - origin_y, canvas_h)
    if x1 >= x2 or y1 >= y2:
        return None
    return x1, y1, x2, y2


def _halo_regions(
    boxes: list[tuple[int, int, int, int] | None],
    image_shape: tuple[int, int],
    margin: int,
) -> list[tuple[tuple[int, int, int, int], list[int]]]:
    """Return disjoint regions holding every box grown by `margin`, with their boxes.

    Grown boxes that overlap are merged, again and again, so that halos which may
    blur into each other are drawn together. Each region comes with the indices of
    the boxes it holds.

    Example:
        ```pycon
        >>> boxes = [(2, 2, 4, 4), (5, 2, 7, 4), None, (20, 20, 22, 22)]
        >>> _halo_regions(boxes, (30, 30), 1)
        [((1, 1, 8, 5), [0, 1]), ((19, 19, 23, 23), [3])]

        A merged region can reach a region it was checked against before:

        >>> boxes = [(27, 5, 32, 10), (10, 10, 20, 20), (22, 22, 32, 32)]
        >>> _halo_regions(boxes, (40, 40), 3)
        [((7, 2, 35, 35), [0, 1, 2])]

        ```
    """
    height, width = image_shape
    regions: list[tuple[tuple[int, int, int, int], list[int]]] = []
    for index, box in enumerate(boxes):
        if box is None:
            continue
        x1, y1 = max(box[0] - margin, 0), max(box[1] - margin, 0)
        x2, y2 = min(box[2] + margin, width), min(box[3] + margin, height)
        if x1 >= x2 or y1 >= y2:
            continue
        members = [index]
        # A grown region can reach regions it did not touch before, so merge
        # until nothing overlaps.
        merged = True
        while merged:
            merged = False
            kept = []
            for (hx1, hy1, hx2, hy2), hit_members in regions:
                # Overlap on both axes; half-open boxes that only touch stay separate.
                if x1 < hx2 and hx1 < x2 and y1 < hy2 and hy1 < y2:
                    x1, y1 = min(x1, hx1), min(y1, hy1)
                    x2, y2 = max(x2, hx2), max(y2, hy2)
                    members += hit_members
                    merged = True
                else:
                    kept.append(((hx1, hy1, hx2, hy2), hit_members))
            regions = kept
        regions.append(((x1, y1, x2, y2), sorted(members)))
    return regions


def _is_builtin_color(color: Color | ColorPalette) -> bool:
    """Return whether `color` is a built-in color, or a built-in palette of them.

    Example:
        ```pycon
        >>> _is_builtin_color(ColorPalette.DEFAULT), _is_builtin_color(Color.RED)
        (True, True)

        ```
    """
    if type(color) is Color:
        return True
    # Built in: exact library palette and entries; custom colors keep the whole frame.
    # Only an exact list is iterated: a list subclass may support only indexing,
    # which the whole-frame path keeps using.
    return (
        # The exact palette class; a subclass counts as a custom color.
        type(color) is ColorPalette
        # The exact list, so the scan below can iterate it.
        and type(color.colors) is list
        # Every entry is a plain `Color`; one custom entry makes the palette custom.
        and all(type(entry) is Color for entry in color.colors)
    )


def _plan_halo_regions(
    detections: Detections, image_shape: tuple[int, int], kernel_size: int
) -> tuple[list[_HaloRegion], list[tuple[int, int, int, int] | None] | None]:
    """Return the regions to blur, each with its masks, and the mask boxes.

    A region with masks `None` is the whole frame with every mask. The whole frame
    is used when there are more than
    :data:`~supervision.annotators.core._HALO_MAX_REGION_MASKS` masks, when the
    masks do not match the image, when a mask is empty, when `kernel_size` is not
    a positive integer, or when the regions would cover half of it.

    Example:
        ```pycon
        >>> import supervision as sv
        >>> masks = np.zeros((2, 40, 40), dtype=bool)
        >>> masks[0, 2:4, 2:4] = masks[1, 30:32, 30:32] = True
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[2, 2, 3, 3], [30, 30, 31, 31]], dtype=float), mask=masks
        ... )
        >>> regions, _ = _plan_halo_regions(detections, (40, 40), 3)
        >>> [(box, members.tolist()) for box, members in regions]
        [((0, 0, 9, 9), [0]), ((25, 25, 37, 37), [1])]

        ```
    """
    height, width = image_shape
    whole_frame: list[_HaloRegion] = [((0, 0, width, height), None)]
    masks = detections.mask
    # Blur the whole frame, skipping planning, when masks or kernel size are unusable.
    # A kernel_size that is not a positive integer reaches the blur as before, which
    # rejects it only after every color was looked up.
    if (
        # No masks or too many to scan; tested first as the shape read needs masks.
        masks is None
        or len(detections) > _HALO_MAX_REGION_MASKS
        # Masks whose size differs from the image cannot be boxed against it.
        or masks.shape[1:] != (height, width)
        # Invalid kernel size, left to the blur; the type check guards the comparison.
        or not isinstance(kernel_size, (int, np.integer))
        or kernel_size < 1
    ):
        return whole_frame, None
    mask_boxes = _mask_boxes(masks, (height, width))
    # Regions skip empty masks, so their colors would not be looked up, and an
    # invalid color would no longer raise.
    if None in mask_boxes:
        return whole_frame, mask_boxes
    # The blur reaches kernel_size // 2 pixels, so with this wider margin every
    # pixel it reads near a region's edge, including the ones OpenCV mirrors
    # there, is zero, as it is in the whole frame.
    margin = max(int(kernel_size), 0) + 2
    separate = _halo_regions(mask_boxes, (height, width), margin)
    area = sum((x2 - x1) * (y2 - y1) for (x1, y1, x2, y2), _ in separate)
    # Regions covering half the frame or more cost more than one whole blur.
    if not 0 < 2 * area < width * height:
        return whole_frame, mask_boxes
    order = np.flip(np.argsort(detections.area))
    # Each region paints only its own masks, in the frame's area order.
    regions: list[_HaloRegion] = [
        (box, order[np.isin(order, members)]) for box, members in separate
    ]
    return regions, mask_boxes


def _paint_masks_by_area(
    canvas: npt.NDArray[np.uint8],
    detections: Detections,
    color: Color | ColorPalette,
    color_lookup: ColorLookup | npt.NDArray[np.int_],
    collect_union: bool = False,
    canvas_origin: tuple[int, int] = (0, 0),
    mask_boxes: list[tuple[int, int, int, int] | None] | None = None,
    order: npt.NDArray[np.intp] | None = None,
) -> npt.NDArray[np.bool_] | None:
    """Paint each detection's mask into `canvas` in descending-area order.

    Smaller masks are drawn on top of larger ones.
    :class:`~supervision.detection.shapes.compact_mask.CompactMask` detections are
    painted into their bounding-box crop only, avoiding a full `(H, W)` allocation per
    mask. Dense masks use their actual foreground bounds.

    Args:
        canvas: Image array painted in place: BGR of shape ``(H, W, 3)``, or
            grayscale of shape ``(H, W)`` or ``(H, W, 1)``.
        detections: Detections whose masks to paint. Returns immediately
            without modifying `canvas` when ``detections.mask`` is ``None``.
        color: Single color or palette used to resolve each detection's color.
        color_lookup: Strategy for mapping colors to detection indices.
        collect_union: When ``True``, allocate and return a ``(H, W)``
            boolean array that accumulates the union of all painted masks
            (useful for callers like
            :class:`~supervision.annotators.core.HaloAnnotator` that need the
            combined mask footprint). When ``False`` (default), returns ``None``.
        canvas_origin: Absolute ``(x, y)`` origin of `canvas` within the source
            image. Use the default for full-frame painting.
        mask_boxes: Optional box of each dense mask from
            :func:`~supervision.annotators.core._mask_boxes`, so masks are not
            scanned again; ``None`` marks an empty mask.
        order: Optional detections to paint, in order. By default all of them, by
            descending area.

    Returns:
        A boolean array matching the canvas dimensions when
        ``collect_union=True``, otherwise ``None``. When called with an
        ROI sub-canvas, dimensions are the ROI size, not the full image.
    """
    masks = detections.mask
    if masks is None:
        return None
    union: npt.NDArray[np.bool_] | None = (
        np.zeros(canvas.shape[:2], dtype=bool) if collect_union else None
    )
    compact_mask = masks if isinstance(masks, CompactMask) else None
    origin_x, origin_y = canvas_origin
    canvas_h, canvas_w = canvas.shape[:2]
    if order is None:
        order = np.flip(np.argsort(detections.area))
    for detection_idx in order:
        pixel_value = _color_for_canvas(
            _resolve_detection_color(
                color=color,
                detections=detections,
                detection_idx=detection_idx,
                color_lookup=color_lookup,
            ).as_bgr(),
            canvas,
        )
        if compact_mask is not None:
            x1 = int(compact_mask.offsets[detection_idx, 0])
            y1 = int(compact_mask.offsets[detection_idx, 1])
            crop_m = compact_mask.crop(detection_idx)
            crop_h, crop_w = crop_m.shape
            crop_x1 = max(0, origin_x - x1)
            crop_y1 = max(0, origin_y - y1)
            canvas_x1 = max(0, x1 - origin_x)
            canvas_y1 = max(0, y1 - origin_y)
            paint_w = min(crop_w - crop_x1, canvas_w - canvas_x1)
            paint_h = min(crop_h - crop_y1, canvas_h - canvas_y1)
            if paint_w <= 0 or paint_h <= 0:
                continue
            crop_slice = crop_m[
                crop_y1 : crop_y1 + paint_h, crop_x1 : crop_x1 + paint_w
            ]
            canvas_slice = canvas[
                canvas_y1 : canvas_y1 + paint_h,
                canvas_x1 : canvas_x1 + paint_w,
            ]
            _paint_crop(canvas_slice, crop_slice, pixel_value)
            if union is not None:
                union[
                    canvas_y1 : canvas_y1 + paint_h,
                    canvas_x1 : canvas_x1 + paint_w,
                ] |= crop_slice
        else:
            mask = np.asarray(masks[detection_idx], dtype=bool)
            mask = mask[origin_y : origin_y + canvas_h, origin_x : origin_x + canvas_w]
            # Restrict indexing to the mask's tight foreground bbox so dense masks
            # avoid scanning the entire canvas per detection.
            if mask_boxes is None:
                bounds = _true_bounds(mask)
            else:
                bounds = _box_in_canvas(
                    mask_boxes[detection_idx], canvas_origin, (canvas_h, canvas_w)
                )
            if bounds is None:
                continue
            mx1, my1, mx2, my2 = bounds
            crop = mask[my1:my2, mx1:mx2]
            _paint_crop(canvas[my1:my2, mx1:mx2], crop, pixel_value)
            if union is not None:
                union[my1:my2, mx1:mx2] |= crop
    return union


def _blend_sparse_masks(
    scene: npt.NDArray[np.uint8],
    detections: Detections,
    color: Color | ColorPalette,
    color_lookup: ColorLookup | npt.NDArray[np.int_],
    opacity: float,
) -> bool:
    """Blend separated BGR crops against the original pixels on the NumPy backend.

    Args:
        scene: Original uint8 BGR frame, updated only after all masks succeed.
        detections: Masks in scene coordinates.
        color: Overlay color or palette.
        color_lookup: Per-detection color selection.
        opacity: Weight of the overlay.

    Returns:
        True if the overlay was applied. False leaves the scene untouched for
        the general path, including clipped crops and small or crowded regions.

    Example:
        ```pycon
        >>> frame = np.zeros((256, 256, 3), dtype=np.uint8)
        >>> masks = np.zeros((2, 256, 256), dtype=bool)
        >>> masks[0, :4, :4] = masks[1, -4:, -4:] = True
        >>> boxes = np.array([[0, 0, 3, 3], [252, 252, 255, 255]])
        >>> objects = Detections(xyxy=boxes, mask=masks)
        >>> _blend_sparse_masks(frame, objects, Color.RED, ColorLookup.INDEX, 0.5)
        True
        >>> frame[0, 0].tolist()
        [0, 0, 128]

        ```
    """
    from supervision._cv2._image import _uint8_add_weighted_lut

    masks = detections.mask
    if masks is None or type(masks) not in (np.ndarray, CompactMask):
        return False
    if masks.shape[1:] != scene.shape[:2] or len(masks) < 2:
        return False

    # Detection boxes may be loose or miss foreground. Use the actual crops.
    if isinstance(masks, CompactMask):
        # Keep the original bounds so clipped crops fall back to the region path.
        bounds = masks.bbox_xyxy.astype(np.int64)
        bounds[:, 2:] += 1
        areas = masks.area
        active = bounds[areas > 0]
    else:
        if masks.dtype != np.bool_:
            return False
        boxes = _mask_boxes(masks, scene.shape[:2])
        bounds = np.asarray([box or (0, 0, 0, 0) for box in boxes], dtype=np.int64)
        active = bounds[bounds[:, 2] > 0]

    if len(active) < 2:
        return False
    left, top = active[:, :2].min(axis=0)
    right, bottom = active[:, 2:].max(axis=0)
    # A crop reaching past a scene edge is clipped, which the general path handles.
    if left < 0 or top < 0 or right > scene.shape[1] or bottom > scene.shape[0]:
        return False
    sizes = active[:, 2:] - active[:, :2]
    region = scene[top:bottom, left:right]
    # Leave small, degenerate or crowded regions to the general path.
    if (
        # A small region, where the crop blend is not worth taking.
        region.size < 256**2
        # A crop box with no extent along an axis.
        or np.any(sizes <= 0)
        # Crowded: summed crop areas, overlaps counted twice, exceed half the region.
        or np.sum(sizes[:, 0] * sizes[:, 1]) * 2 > region.shape[0] * region.shape[1]
    ):
        return False

    table = _uint8_add_weighted_lut(
        float(np.float32(opacity)), float(np.float32(1 - opacity)), 0.0
    )
    # Outside the masks the ordinary blend combines identical values.
    if not np.array_equal(table.diagonal(), np.arange(256)):
        return False
    if not isinstance(masks, CompactMask):
        # Only count accepted crops. A full-frame scan for each area is costly
        # on sparse masks, and the fallback already computes its own ordering.
        areas = np.asarray(
            [
                np.count_nonzero(mask[y1:y2, x1:x2])
                for mask, (x1, y1, x2, y2) in zip(masks, bounds)
            ],
            dtype=np.int64,
        )
    output = region.copy()
    for index in np.flip(np.argsort(areas)):
        ink = _resolve_detection_color(
            color=color,
            detections=detections,
            detection_idx=index,
            color_lookup=color_lookup,
        )
        if not areas[index]:
            continue
        x1, y1, x2, y2 = bounds[index]
        crop = (
            masks.crop(index)
            if isinstance(masks, CompactMask)
            else masks[index, y1:y2, x1:x2]
        )
        # An overlap takes the top color once, always over the unmodified scene.
        original = scene[y1:y2, x1:x2]
        dest = output[y1 - top : y2 - top, x1 - left : x2 - left]
        for channel, value in enumerate(np.asarray(ink.as_bgr(), dtype=np.uint8)):
            np.copyto(
                dest[..., channel], table[value][original[..., channel]], where=crop
            )
    region[...] = output
    return True


class MaskAnnotator(BaseAnnotator):
    """A class for drawing masks on an image using provided detections.

    !!! warning

    This annotator uses
    :class:`~supervision.detection.core.Detections`.mask.
    """

    requires_mask = True

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        opacity: float = 0.5,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.opacity = opacity
        self.color_lookup: ColorLookup = color_lookup

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with masks based on the provided detections.

        Args:
            scene: The image where masks will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale arrays may have shape `(H, W)`
                or `(H, W, 1)`; masks are drawn in the first (blue) channel of
                their color, as OpenCV draws boxes and polygons.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> mask = np.zeros((1, 100, 100), dtype=bool)
            >>> mask[0, 20:81, 20:81] = True
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     mask=mask,
            ...     class_id=np.array([0])
            ... )
            >>> mask_annotator = sv.MaskAnnotator()
            >>> annotated_frame = mask_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![mask-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/mask-annotator-example-purple.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        if detections.mask is None:
            return scene

        image_shape = (int(scene.shape[0]), int(scene.shape[1]))
        effective_lookup = (
            self.color_lookup if custom_color_lookup is None else custom_color_lookup
        )
        if len(detections) > 0:
            _resolve_detection_color(
                color=self.color,
                detections=detections,
                detection_idx=0,
                color_lookup=effective_lookup,
            )
        # NumPy crop blend; False means scene untouched, so the ROI blend runs instead.
        if (
            # Crop blend matches the NumPy backend only; OpenCV takes the ROI blend.
            not cv2._IS_CV2_AVAILABLE
            # A large plain uint8 BGR frame, where skipping the empty ROI pays off.
            and type(scene) is np.ndarray
            and scene.ndim == 3
            and scene.shape[2] == 3
            and scene.dtype == np.uint8
            and scene.size >= 256**2
            # No coverage recording, as the crop blend does not track changed pixels.
            and _annotation_coverage_for(scene) is None
            # The table also evaluates absent value pairs; underflow errors would raise.
            and np.geterr()["under"] == "ignore"
            # A plain numeric opacity within the range the lookup table covers.
            and type(self.opacity) in (float, int)
            and 0 <= self.opacity <= 1
            # Does the work: True only when every crop was blended.
            and _blend_sparse_masks(
                scene=scene,
                detections=detections,
                color=self.color,
                color_lookup=effective_lookup,
                opacity=self.opacity,
            )
        ):
            return scene

        roi = _masks_to_roi(detections.mask, image_shape, detections.xyxy)
        if roi is None:
            return scene

        x1, y1, x2, y2 = roi
        scene_roi: npt.NDArray[Any] = scene[y1:y2, x1:x2]
        is_bgra = _is_bgra(scene)
        colored_mask: npt.NDArray[np.uint8]
        if is_bgra and scene.dtype == np.uint8:
            # Alpha comes from the mask union, so only BGR colors need painting.
            colored_mask = np.zeros((*scene_roi.shape[:2], 3), dtype=np.uint8)
        else:
            # Preserve conversion errors for other dtypes and the background for BGR.
            colored_mask = np.array(scene_roi, copy=True, dtype=np.uint8)
        coverage = _annotation_coverage_for(scene)
        mask_union = _paint_masks_by_area(
            colored_mask,
            detections,
            self.color,
            effective_lookup,
            collect_union=is_bgra or coverage is not None,
            canvas_origin=(x1, y1),
        )
        if is_bgra:
            assert mask_union is not None
            _composite_masked_over_bgra(
                scene_roi, colored_mask[..., :3], mask_union, self.opacity
            )
        else:
            tmp = cv2.addWeighted(
                colored_mask, self.opacity, scene_roi, 1 - self.opacity, 0
            )
            scene_roi[:] = _keep_single_channel_axis(tmp, scene_roi)
        if coverage is not None:
            assert mask_union is not None
            unchanged_color = _gray_plane(colored_mask == scene_roi)
            _mark_annotation_coverage(
                coverage[y1:y2, x1:x2], mask_union & unchanged_color, self.opacity
            )
        return scene


class PolygonAnnotator(BaseAnnotator):
    """A class for drawing polygons on an image using provided detections.

    !!! warning

    This annotator uses
    :class:`~supervision.detection.core.Detections`.mask.
    """

    requires_mask = True

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the polygon lines.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.color_lookup: ColorLookup = color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with polygons based on the provided detections.

        Args:
            scene: The image where polygons will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> mask = np.zeros((1, 100, 100), dtype=bool)
            >>> mask[0, 20:81, 20:81] = True
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     mask=mask,
            ...     class_id=np.array([0])
            ... )
            >>> polygon_annotator = sv.PolygonAnnotator()
            >>> annotated_frame = polygon_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        Note:
            When `detections.mask` is a
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`, the
            annotator decodes only the stored mask crop (O(crop_area)), avoiding
            a full-frame ``(H, W)`` allocation. It finds polygons in that crop
            with :func:`~supervision.detection.shapes.converters.mask_to_polygons`
            and shifts their coordinates into image space using the stored
            ``(x1, y1)`` offset. The crop can extend beyond the detection's
            ``xyxy`` box.

        ![polygon-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/polygon-annotator-example-purple.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        if detections.mask is None:
            return scene

        for detection_idx, mask, offset in _iter_mask_crops(detections):
            color = _resolve_annotator_color(
                color=self.color,
                detections=detections,
                detection_idx=detection_idx,
                color_lookup=self.color_lookup,
                custom_color_lookup=custom_color_lookup,
            )
            for polygon in mask_to_polygons(mask=mask):
                if offset is not None:
                    # translate crop-local polygon to image space via (x1, y1) origin
                    polygon = polygon + offset
                scene = draw_polygon(
                    scene=scene,
                    polygon=cast(npt.NDArray[np.int_], polygon),
                    color=color,
                    thickness=self.thickness,
                )

        return scene


class ColorAnnotator(BaseAnnotator):
    """A class for drawing box masks on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        opacity: float = 0.5,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.color_lookup: ColorLookup = color_lookup
        self.opacity = opacity

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with box masks based on the provided detections.

        Args:
            scene: The image where bounding boxes will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> color_annotator = sv.ColorAnnotator()
            >>> annotated_frame = color_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![box-mask-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/box-mask-annotator-example-purple.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        if _is_bgra(scene):
            # Boxes are drawn on a separate color layer and coverage mask so the
            # scene's hidden colors under transparent pixels cannot tint them.
            box_colors = np.zeros((*scene.shape[:2], 3), dtype=np.uint8)
            coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
            for detection_idx, color in _iter_resolved_colors(
                detections, self.color, self.color_lookup, custom_color_lookup
            ):
                x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
                cv2.rectangle(box_colors, (x1, y1), (x2, y2), color.as_bgr(), -1)
                # Draw 0/1 for a bool view. Only the fallback needs 0/255.
                cv2.rectangle(coverage, (x1, y1), (x2, y2), 1, -1)
            if not coverage.any():
                return scene
            # Use bands only when leaving uncovered pixels untouched is safe.
            if (
                # Other dtypes can change when converted through uint8.
                scene.dtype == np.uint8
                # A later underflow must not leave earlier bands painted.
                and np.geterr()["under"] == "ignore"
                # Exclude shared pixels, array subclasses and unsafe opacities.
                and _composites_pixel_by_pixel(scene, self.opacity)
            ):
                # _opacity_alpha skips the rounding in 255 * (opacity / 255).
                alpha = np.full((1, 1, 1), 255, dtype=np.float32) * (
                    self.opacity / 255.0
                )
                # NumPy float64 opacity can promote alpha to float64, keeping one pass.
                if alpha.dtype == np.float32:
                    _composite_bands_over_bgra(
                        scene=scene,
                        overlay=box_colors,
                        mask=coverage.view(bool),
                        alpha=alpha,
                    )
                    return scene
            coverage *= 255
            return _composite_coverage_over_bgra(
                scene=scene, colors=box_colors, coverage=coverage, opacity=self.opacity
            )

        resolved = list(
            _iter_resolved_colors(
                detections, self.color, self.color_lookup, custom_color_lookup
            )
        )
        if not resolved:
            return scene

        height, width = scene.shape[:2]
        boxes_to_draw: list[tuple[int, int, int, int, Color]] = []
        rx1, ry1 = width, height
        rx2, ry2 = -1, -1
        for detection_idx, color in resolved:
            x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
            bx1, bx2 = (int(x1), int(x2)) if x1 <= x2 else (int(x2), int(x1))
            by1, by2 = (int(y1), int(y2)) if y1 <= y2 else (int(y2), int(y1))
            cx1, cy1 = max(bx1, 0), max(by1, 0)
            cx2, cy2 = min(bx2, width - 1), min(by2, height - 1)
            if cx1 <= cx2 and cy1 <= cy2:
                boxes_to_draw.append((cx1, cy1, cx2, cy2, color))
                if cx1 < rx1:
                    rx1 = cx1
                if cy1 < ry1:
                    ry1 = cy1
                if cx2 > rx2:
                    rx2 = cx2
                if cy2 > ry2:
                    ry2 = cy2

        if not boxes_to_draw:
            return scene

        # Copy and blend only the bounding ROI of drawn boxes instead of the full frame.
        scene_roi = scene[ry1 : ry2 + 1, rx1 : rx2 + 1]
        roi_with_boxes = scene_roi.copy()
        paint_coverage = _annotation_coverage_for(scene)
        painted = (
            np.zeros(scene_roi.shape[:2], dtype=bool)
            if paint_coverage is not None
            else None
        )
        for bx1, by1, bx2, by2, color in boxes_to_draw:
            cv2.rectangle(
                img=roi_with_boxes,
                pt1=(bx1 - rx1, by1 - ry1),
                pt2=(bx2 - rx1, by2 - ry1),
                color=_color_for_canvas(color.as_bgr(), roi_with_boxes),
                thickness=-1,
            )
            if painted is not None:
                painted[by1 - ry1 : by2 - ry1 + 1, bx1 - rx1 : bx2 - rx1 + 1] = True
        if paint_coverage is not None and painted is not None:
            unchanged_color = _gray_plane(roi_with_boxes == scene_roi)
            _mark_annotation_coverage(
                paint_coverage[ry1 : ry2 + 1, rx1 : rx2 + 1],
                painted & unchanged_color,
                self.opacity,
            )

        blended_roi = cv2.addWeighted(
            roi_with_boxes, self.opacity, scene_roi, 1 - self.opacity, gamma=0
        )
        scene_roi[:] = _keep_single_channel_axis(blended_roi, scene_roi)
        return scene


def _blend_weighted(
    scene: npt.NDArray[np.uint8],
    color: npt.NDArray[np.uint8],
    weight: "npt.NDArray[np.floating[Any]]",
) -> npt.NDArray[np.uint8]:
    """Return `scene` blended toward `color` by `weight`, clipped to 0-255.

    `weight` broadcasts against the two images, which have the same shape. Results are
    truncated, not rounded.

    Example:
        ```pycon
        >>> scene = np.array([[100, 0, 255]], dtype=np.uint8)
        >>> color = np.array([[200, 255, 0]], dtype=np.uint8)
        >>> _blend_weighted(scene, color, np.array([[0.5]])).tolist()
        [[150, 127, 127]]

        ```
    """
    blended: npt.NDArray[np.uint8] = np.clip(
        scene.astype(np.float32) * (1 - weight) + color.astype(np.float32) * weight,
        0,
        255,
    ).astype(np.uint8)
    return blended


def _blend_halo_pixels(
    scene: npt.NDArray[Any],
    color: npt.NDArray[np.uint8],
    alpha: "npt.NDArray[np.floating[Any]]",
) -> None:
    """Blend a halo into a scene that is not uint8, in its own dtype.

    Only pixels with a positive halo weight are written, so the rest of the
    scene keeps its values. Colors are blended as 0-255 values, as on 8-bit
    scenes. Integer results are clipped to the dtype's range and truncated
    toward zero. For 64-bit integers, if either the original or blended value
    has magnitude above 2**53, truncate the exact change toward zero, add it
    to the original, and clip the sum. An infinite weight saturates channels
    whose value differs from the halo color. The alpha channel of a 4-channel
    scene is left unchanged.

    Example:
        ```pycon
        >>> scene = np.array([[1000, 1000]], dtype=np.uint16)
        >>> color = np.array([[0, 0]], dtype=np.uint8)
        >>> _blend_halo_pixels(scene, color, np.array([[0.5, 0.0]]))
        >>> scene.tolist()
        [[500, 1000]]

        ```
    """
    # Views with a channel axis, so gray and color scenes share one code path;
    # writing through them updates the scene in place.
    channels = scene[..., np.newaxis] if scene.ndim == 2 else scene[..., :3]
    colors = color[..., np.newaxis] if color.ndim == 2 else color[..., :3]
    halo = alpha > 0
    weight = alpha[halo][:, np.newaxis]
    blended = channels[halo] * (1 - weight) + colors[halo] * weight
    if not np.issubdtype(scene.dtype, np.integer):
        channels[halo] = blended
        return
    limits = np.iinfo(scene.dtype)
    if scene.dtype.itemsize < 8:
        # float64 holds every value of these dtypes, so clipping is exact.
        channels[halo] = np.clip(blended, limits.min, limits.max)
        return
    # float64 holds 64-bit integers only up to 2**53. Where both the pixel and
    # its blend are within that, the float result is exact and matches the
    # smaller integer dtypes; elsewhere the change toward the color is computed
    # exactly from each weight's integer ratio and truncated toward zero.
    pixels = channels[halo]
    # Compare in the integer dtype: casting first would round 2**53 + 1 into range.
    low = np.asarray(-(2**53) if pixels.dtype.kind == "i" else 0, dtype=pixels.dtype)
    high = np.asarray(2**53, dtype=pixels.dtype)
    float_exact = (pixels >= low) & (pixels <= high) & (np.abs(blended) <= 2**53)
    values = np.clip(
        blended, limits.min, limits.max, where=float_exact, out=np.zeros_like(blended)
    ).astype(scene.dtype)
    rows = ~float_exact.all(axis=1)
    if rows.any():
        values[rows] = np.where(
            float_exact[rows],
            values[rows],
            _blend_64_bit_exactly(
                pixels[rows], colors[halo][rows], weight[rows], limits
            ),
        )
    channels[halo] = values


def _blend_64_bit_exactly(
    pixels: npt.NDArray[Any],
    colors: npt.NDArray[Any],
    weight: "npt.NDArray[np.floating[Any]]",
    limits: np.iinfo,
) -> npt.NDArray[Any]:
    """Blend 64-bit integer pixels toward colors exactly, truncating the change.

    Float64-precision weights up to 1 use
    :func:`~supervision.annotators.core._shift_64_bit_toward`. Wider weights
    and weights above 1 use exact scalar ratios and clip to the dtype limits.

    Example:
        ```pycon
        >>> pixels = np.array([[2**64 - 1]], dtype=np.uint64)
        >>> colors = np.array([[16]], dtype=np.uint8)
        >>> weights = np.array([[2.0]])
        >>> limits = np.iinfo(pixels.dtype)
        >>> _blend_64_bit_exactly(pixels, colors, weights, limits).tolist()
        [[0]]

        ```
    """
    fits_float64 = np.finfo(weight.dtype).nmant <= np.finfo(np.float64).nmant
    if fits_float64 and np.all(weight <= 1):
        weight_64 = weight.astype(np.float64, copy=False)
        return _shift_64_bit_toward(pixels, colors, weight_64)

    # Wider weights and overshoot need the exact scalar ratio. Infinity
    # saturates only if the channel can move toward its halo color.
    result: npt.NDArray[Any] = pixels.copy()
    for row, channel in np.ndindex(pixels.shape):
        pixel = int(pixels[row, channel])
        target = int(colors[row, channel])
        halo_weight = weight[row, 0]
        if halo_weight == np.inf:
            if target != pixel:
                result[row, channel] = limits.max if target > pixel else limits.min
            continue
        exact_weight = Fraction(*halo_weight.as_integer_ratio())
        blended = pixel + int(exact_weight * (target - pixel))
        result[row, channel] = min(max(blended, limits.min), limits.max)
    return result


def _shift_64_bit_toward(
    pixels: npt.NDArray[Any],
    colors: npt.NDArray[Any],
    weight: npt.NDArray[np.float64],
) -> npt.NDArray[Any]:
    """Move 64-bit integer pixels toward colors by `weight`, exactly, in NumPy.

    Each float64 weight in `[0, 1]` has a 53-bit numerator and a power-of-two
    denominator. To get `floor(distance * weight)`, shift the 117-bit product
    right by the denominator's exponent. The product is
    built from 32-bit halves in `uint64`, so no Python integer is created per pixel.

    Example:
        ```pycon
        >>> pixels = np.array([[2**63 - 1], [2**53 + 3]], dtype=np.int64)
        >>> colors = np.array([[16], [0]], dtype=np.uint8)
        >>> _shift_64_bit_toward(pixels, colors, np.array([[1.0], [1e-20]])).tolist()
        [[16], [9007199254740995]]

        ```
    """
    signed = pixels.dtype.kind == "i"
    # Flipping the sign bit maps signed values onto uint64 in the same order.
    sign_bit = np.uint64(1 << 63) if signed else np.uint64(0)
    source = pixels.astype(np.uint64) ^ sign_bit
    target = colors.astype(np.int64).astype(np.uint64) ^ sign_bit
    up = target >= source
    distance = np.where(up, target - source, source - target)
    mantissa, exponent = np.frexp(weight)
    numerator = np.ldexp(mantissa, 53).astype(np.uint64)
    # The product is below 2**117, so any shift of 117 or more gives 0. Clipping
    # at 127 keeps every shift count below 64: NumPy shifts by 64 or more differ
    # between platforms.
    shift = np.clip(53 - exponent, 0, 127).astype(np.uint64)
    low_half = np.uint64(0xFFFFFFFF)
    a0, a1 = distance & low_half, distance >> np.uint64(32)
    b0, b1 = numerator & low_half, numerator >> np.uint64(32)
    product0 = a0 * b0
    carry = a1 * b0 + (product0 >> np.uint64(32))
    middle = a0 * b1 + (carry & low_half)
    high = a1 * b1 + (carry >> np.uint64(32)) + (middle >> np.uint64(32))
    low = (middle << np.uint64(32)) + (product0 & low_half)
    below_64 = shift < 64
    low_shift = np.where(below_64, shift, np.uint64(0))
    high_shift = np.where(below_64, np.uint64(0), shift - np.uint64(64))
    # A weight of at most 1 has an exponent of at most 1, so a shift below 64 is
    # at least 52 and the left shift stays between 1 and 12.
    left = np.where(below_64, np.uint64(64) - low_shift, np.uint64(1))
    delta = np.where(below_64, (high << left) | (low >> low_shift), high >> high_shift)
    moved: npt.NDArray[np.uint64] = np.where(up, source + delta, source - delta)
    moved ^= sign_bit
    return moved.view(np.int64) if signed else moved


class HaloAnnotator(BaseAnnotator):
    """A class for drawing Halos on an image using provided detections.

    !!! warning

    This annotator uses
    :class:`~supervision.detection.core.Detections`.mask.
    """

    requires_mask = True

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        opacity: float = 0.8,
        kernel_size: int = 40,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            kernel_size: The size of the average pooling kernel used for creating
                the halo.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.opacity = opacity
        self.color_lookup: ColorLookup = color_lookup
        self.kernel_size: int = kernel_size

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with halos based on the provided detections.

        Args:
            scene: The image where the halo effect will be applied.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale arrays may have shape `(H, W)`
                or `(H, W, 1)`; halos use the BGR mask's luminance for coverage
                and its blue channel for color.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> mask = np.zeros((1, 100, 100), dtype=bool)
            >>> mask[0, 20:81, 20:81] = True
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     mask=mask,
            ...     class_id=np.array([0])
            ... )
            >>> halo_annotator = sv.HaloAnnotator()
            >>> annotated_frame = halo_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![halo-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/halo-annotator-example-purple.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        if detections.mask is None:
            return scene

        height, width = scene.shape[:2]
        regions: list[_HaloRegion] = [((0, 0, width, height), None)]
        mask_boxes = None
        # Regions change when and in which order colors are looked up, so custom
        # colors and lookup arrays, which may depend on that, keep the whole frame.
        lookups = (custom_color_lookup, detections.class_id, detections.tracker_id)
        # Plan regions only for built-in colors and absent or exact-ndarray lookups.
        if _is_builtin_color(self.color) and all(
            lookup is None or type(lookup) is np.ndarray for lookup in lookups
        ):
            regions, mask_boxes = _plan_halo_regions(
                detections, (height, width), self.kernel_size
            )
        layers = []
        for (x1, y1, x2, y2), region_order in regions:
            region = scene[y1:y2, x1:x2]
            colored_mask, gray = self._blur_masks(
                region,
                detections,
                custom_color_lookup,
                (x1, y1),
                mask_boxes,
                region_order,
            )
            layers.append((region, colored_mask, gray))
        # The brightest halo in the scene sets the opacity of every halo.
        gray_max = max(int(gray.max()) for _, _, gray in layers)
        # Extreme opacity can yield infinite weights and invalid products like 0 * inf.
        with np.errstate(over="ignore", invalid="ignore"):
            for region, colored_mask, gray in layers:
                self._blend_strips(region, colored_mask, gray, gray_max)
        return scene

    def _blur_masks(
        self,
        scene: npt.NDArray[np.uint8],
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
        origin: tuple[int, int] = (0, 0),
        mask_boxes: list[tuple[int, int, int, int] | None] | None = None,
        order: npt.NDArray[np.intp] | None = None,
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """Return the halo colors and luminance outside the detection masks.

        `scene` may be a region of the image whose top-left pixel is at `origin`.

        Compute luminance from all three color channels before taking the blue channel
        as the halo color on grayscale scenes.

        Example:
            ```pycon
            >>> scene = np.zeros((3, 4, 3), dtype=np.uint8)
            >>> detections = Detections(
            ...     xyxy=np.array([[1, 1, 2, 2]]),
            ...     mask=np.zeros((1, 3, 4), dtype=bool),
            ...     class_id=np.array([0]),
            ... )
            >>> colors, luminance = HaloAnnotator()._blur_masks(scene, detections, None)
            >>> colors.shape, luminance.shape
            ((3, 4, 3), (3, 4))

            ```
        """
        is_gray = _is_single_channel(scene)
        mask_shape = (*scene.shape[:2], 3) if is_gray else scene.shape
        colored_mask = np.zeros(mask_shape, dtype=np.uint8)
        fmask = _paint_masks_by_area(
            colored_mask,
            detections,
            self.color,
            self.color_lookup if custom_color_lookup is None else custom_color_lookup,
            collect_union=True,
            canvas_origin=origin,
            mask_boxes=mask_boxes,
            order=order,
        )
        assert fmask is not None  # collect_union=True always returns an array

        colored_mask = cv2.blur(colored_mask, (self.kernel_size, self.kernel_size))
        colored_mask[fmask] = 0
        gray = cv2.cvtColor(colored_mask, cv2.COLOR_BGR2GRAY)
        if is_gray:
            colored_mask = colored_mask[..., :1].reshape(scene.shape)
        return colored_mask, gray

    def _blend_strips(
        self,
        scene: npt.NDArray[Any],
        colored_mask: npt.NDArray[np.uint8],
        gray: npt.NDArray[np.uint8],
        gray_max: int | None = None,
    ) -> None:
        """Blend the halo in place using luminance for coverage in each strip.

        `gray_max` is the brightest luminance of all halos in the image, and defaults
        to the brightest in `gray`.

        Example:
            ```pycon
            >>> scene = np.full((1, 1, 3), 12, dtype=np.uint8)
            >>> colored_mask = np.zeros_like(scene)
            >>> gray = np.zeros((1, 1), dtype=np.uint8)
            >>> HaloAnnotator()._blend_strips(scene, colored_mask, gray)
            >>> scene.tolist()
            [[[12, 12, 12]]]

            ```
        """
        if gray_max is None:
            gray_max = int(gray.max())
        if gray_max == 0:
            # no halo to draw (e.g. empty masks); leave the scene untouched
            return
        # Blend in horizontal row strips to avoid allocating full-frame float64
        # 3-channel temporaries while preserving exact arithmetic and skipping
        # rows with zero halo intensity.
        is_bgra = _is_bgra(scene)
        # Only ordinary 8-bit color scenes can blend their halo pixels alone.
        is_plain_bgr = (
            # Masked arrays keep the full-strip path, which also updates their mask.
            type(scene) is np.ndarray
            # Other dtypes are blended by `_blend_halo_pixels`.
            and scene.dtype == np.uint8
            # Grayscale and BGRA scenes also record coverage or transparency.
            and scene.shape[2:] == (3,)
        )
        strip_rows = 64
        height = scene.shape[0]
        for start in range(0, height, strip_rows):
            stop = min(start + strip_rows, height)
            gray_strip = gray[start:stop]
            halo_pixels = np.count_nonzero(gray_strip)
            if halo_pixels == 0:
                continue
            scene_strip = scene[start:stop]
            color_strip = colored_mask[start:stop]
            # Gathering pixels costs more than it saves once the halo fills the strip.
            if is_plain_bgr and 2 * halo_pixels < gray_strip.size:
                halo = gray_strip > 0
                weight = self.opacity * gray_strip[halo] / gray_max
                scene_strip[halo] = _blend_weighted(
                    scene_strip[halo], color_strip[halo], weight[:, np.newaxis]
                )
                continue
            # Retain the original operation order before uint8 truncation.
            alpha = self.opacity * gray_strip / gray_max
            alpha_mask = alpha if scene.ndim == 2 else alpha[:, :, np.newaxis]
            if scene.dtype != np.uint8:
                _blend_halo_pixels(scene_strip, color_strip, alpha)
                continue
            blended_strip = _blend_weighted(scene_strip, color_strip, alpha_mask)
            if is_bgra:
                translucent = scene_strip[..., 3] < 255
                if translucent.any():
                    composited = _composite_over_bgra(
                        scene_strip, color_strip[..., :3], alpha[..., np.newaxis]
                    )
                    blended_strip[translucent] = composited[translucent]
                blended_strip[..., 3][~translucent] = 255
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                same_color = color_strip == scene_strip
                _mark_annotation_coverage(coverage[start:stop], same_color, alpha)
            scene[start:stop] = blended_strip


class EllipseAnnotator(BaseAnnotator):
    """A class for drawing ellipses on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        start_angle: int = -45,
        end_angle: int = 235,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the ellipse lines.
            start_angle: Starting angle of the ellipse.
            end_angle: Ending angle of the ellipse.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.start_angle: int = start_angle
        self.end_angle: int = end_angle
        self.color_lookup: ColorLookup = color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with ellipses based on the provided detections.

        Args:
            scene: The image where ellipses will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> ellipse_annotator = sv.EllipseAnnotator()
            >>> annotated_frame = ellipse_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![ellipse-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/ellipse-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            x1, _y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
            center = (int((x1 + x2) / 2), y2)
            width = x2 - x1
            cv2.ellipse(
                scene,
                center=center,
                axes=(int(width), int(0.35 * width)),
                angle=0.0,
                startAngle=self.start_angle,
                endAngle=self.end_angle,
                color=_color_for_canvas(color.as_bgr(), scene),
                thickness=self.thickness,
                lineType=cv2.LINE_4,
            )
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                cv2.ellipse(
                    coverage,
                    center=center,
                    axes=(int(width), int(0.35 * width)),
                    angle=0.0,
                    startAngle=self.start_angle,
                    endAngle=self.end_angle,
                    color=255,
                    thickness=self.thickness,
                    lineType=cv2.LINE_4,
                )
        return scene


class BoxCornerAnnotator(BaseAnnotator):
    """A class for drawing box corners on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 4,
        corner_length: int = 15,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the corner lines.
            corner_length: Length of each corner line. For a shorter box edge,
                line endpoints stop at the opposite corner. The stroke can extend
                beyond the box edges.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.corner_length: int = corner_length
        self.color_lookup: ColorLookup = color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with box corners based on the provided detections.

        Args:
            scene: The image where box corners will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> corner_annotator = sv.BoxCornerAnnotator()
            >>> annotated_frame = corner_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![box-corner-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/box-corner-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
            # A line longer than its edge would run past the opposite corner and
            # draw outside a small box, so it stops at that corner instead.
            corner_length_x = min(self.corner_length, x2 - x1)
            corner_length_y = min(self.corner_length, y2 - y1)
            corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]

            for x, y in corners:
                x_end = x + corner_length_x if x == x1 else x - corner_length_x
                cv2.line(
                    scene,
                    (x, y),
                    (x_end, y),
                    _color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )

                y_end = y + corner_length_y if y == y1 else y - corner_length_y
                cv2.line(
                    scene,
                    (x, y),
                    (x, y_end),
                    _color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )
                coverage = _annotation_coverage_for(scene)
                if coverage is not None:
                    cv2.line(coverage, (x, y), (x_end, y), 255, self.thickness)
                    cv2.line(coverage, (x, y), (x, y_end), 255, self.thickness)
        return scene


class CircleAnnotator(BaseAnnotator):
    """A class for drawing circle on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the circle line.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.color_lookup: ColorLookup = color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with circles based on the provided detections.

        Args:
            scene: The image where box corners will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> circle_annotator = sv.CircleAnnotator()
            >>> annotated_frame = circle_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```


        ![circle-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/circle-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            distance = sqrt((x1 - center[0]) ** 2 + (y1 - center[1]) ** 2)
            cv2.circle(
                img=scene,
                center=center,
                radius=int(distance),
                color=_color_for_canvas(color.as_bgr(), scene),
                thickness=self.thickness,
            )
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                cv2.circle(coverage, center, int(distance), 255, self.thickness)

        return scene


class DotAnnotator(BaseAnnotator):
    """A class for drawing dots on an image at specific coordinates based on provided
    detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        radius: int = 4,
        position: Position = Position.CENTER,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        outline_thickness: int = 0,
        outline_color: Color | ColorPalette | str = Color.BLACK,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            radius: Radius of the drawn dots.
            position: The anchor position for placing the dot.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            outline_thickness: Thickness of the outline of the dot.
            outline_color: The color or color palette to
                use for outline. It is activated by setting outline_thickness to a value
                greater than 0.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.radius: int = radius
        self.position: Position = position
        self.color_lookup: ColorLookup = color_lookup
        self.outline_thickness = outline_thickness
        self.outline_color: Color | ColorPalette = _normalize_color_input(outline_color)

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with dots based on the provided detections.

        Args:
            scene: The image where dots will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> dot_annotator = sv.DotAnnotator()
            >>> annotated_frame = dot_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![dot-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/dot-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        return _draw_shapes(
            scene, partial(self._shapes, detections, custom_color_lookup)
        )

    def _shapes(
        self,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
    ) -> Iterator[_Shape]:
        """Yield the regions each dot touches, with how to draw it.

        Example:
            ```pycon
            >>> detections = Detections(
            ...     xyxy=np.array([[8, 8, 16, 16]]), class_id=np.array([0])
            ... )
            >>> annotator = DotAnnotator(color=Color.RED)
            >>> extent, draw = next(annotator._shapes(detections, None))
            >>> image = np.zeros((32, 32, 3), dtype=np.uint8)
            >>> draw(image, (0, 0))
            >>> extent is not None and bool(image.any())
            True

            ```
        """
        xy = detections.get_anchors_coordinates(anchor=self.position)
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            center = (int(xy[detection_idx, 0]), int(xy[detection_idx, 1]))
            margin = abs(self.radius) + abs(self.outline_thickness) + 2
            region = ((center[0],), (center[1],), margin, False)
            yield region, partial(_draw_circle, center, self.radius, color, -1)
            if self.outline_thickness:
                outline_color = _resolve_annotator_color(
                    color=self.outline_color,
                    detections=detections,
                    detection_idx=detection_idx,
                    color_lookup=self.color_lookup,
                    custom_color_lookup=custom_color_lookup,
                    grey_pending_track=False,
                )
                yield (
                    region,
                    partial(
                        _draw_circle,
                        center,
                        self.radius,
                        outline_color,
                        self.outline_thickness,
                    ),
                )


class LabelAnnotator(_BaseLabelAnnotator):
    """A class for annotating labels on an image using provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        text_color: Color | ColorPalette | str = Color.WHITE,
        text_scale: float = 0.5,
        text_thickness: int = 1,
        text_padding: int = 10,
        text_position: Position = Position.TOP_LEFT,
        text_offset: tuple[int, int] = (0, 0),
        border_radius: int = 0,
        smart_position: bool = False,
        max_line_length: int | None = None,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating the text background.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            text_color: The color or color palette to use
                for the text.
            text_scale: Font scale for the text.
            text_thickness: Thickness of the text characters.
            text_padding: Padding around the text within its background box.
            text_position: Position of the text relative to the detection.
                Possible values are defined in the
                :class:`~supervision.geometry.core.Position` enum.
            text_offset: A tuple of 2D coordinates `(x, y)` to
                offset the text position from the anchor point, in pixels.
            border_radius: The radius to apply round edges. If the selected
                value is higher than the lower dimension, width or height, is clipped.
            smart_position: Spread out the labels to avoid overlapping.
            max_line_length: Maximum number of characters per line
                before wrapping the text. None means no wrapping.
        """
        self.text_scale: float = text_scale
        self.text_thickness: int = text_thickness
        super().__init__(
            color=color,
            color_lookup=color_lookup,
            text_color=text_color,
            text_padding=text_padding,
            text_position=text_position,
            text_offset=text_offset,
            border_radius=border_radius,
            smart_position=smart_position,
            max_line_length=max_line_length,
        )

    @_ensure_cv2_image_for_numpy_writes
    @_label_frame()
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        labels: list[str] | None = None,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with labels based on the provided detections.

        Args:
            scene: The image where labels will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            labels: Custom labels for each detection.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     confidence=np.array([0.9]),
            ...     class_id=np.array([0]),
            ...     data={'class_name': np.array(['person'])}
            ... )
            >>> labels = [
            ...     f"{class_name} {confidence:.2f}"
            ...     for class_name, confidence
            ...     in zip(detections['class_name'], detections.confidence)
            ... ]
            >>> label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)
            >>> annotated_frame = label_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections,
            ...     labels=labels
            ... )

            ```

        ![label-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/label-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        _validate_labels(labels, detections)

        labels = get_labels_text(detections, labels)
        label_properties: npt.NDArray[np.float32] = self._get_label_properties(
            detections, labels
        )

        if self.smart_position:
            label_properties = self._adjust_labels_in_frame(
                (scene.shape[1], scene.shape[0]),
                labels,
                label_properties,
            )

        self._draw_labels(
            scene=scene,
            labels=labels,
            label_properties=label_properties,
            detections=detections,
            custom_color_lookup=custom_color_lookup,
        )

        return scene

    def _get_label_properties(
        self,
        detections: Detections,
        labels: list[str],
    ) -> Any:
        label_properties = []
        anchors_coordinates: npt.NDArray[np.int32] = detections.get_anchors_coordinates(
            anchor=self.text_anchor
        ).astype(int)

        for label, center_coordinates in zip(labels, anchors_coordinates):
            center_coordinates = (
                center_coordinates[0] + self.text_offset[0],
                center_coordinates[1] + self.text_offset[1],
            )

            wrapped_lines = wrap_text(label, self.max_line_length)
            line_heights = []
            line_widths = []

            for line in wrapped_lines:
                (text_w, text_h) = cv2.getTextSize(
                    text=line,
                    fontFace=CV2_FONT,
                    fontScale=self.text_scale,
                    thickness=self.text_thickness,
                )[0]
                if not line:
                    # Reserve the same height `_draw_labels` skips for a blank line
                    text_h = cv2.getTextSize(
                        text="Tg",
                        fontFace=CV2_FONT,
                        fontScale=self.text_scale,
                        thickness=self.text_thickness,
                    )[0][1]
                line_heights.append(text_h)
                line_widths.append(text_w)

            # Get the maximum width and total height
            max_width = max(line_widths) if line_widths else 0
            total_height = (
                sum(line_heights) + (len(line_heights) - 1) * self.text_padding
            )

            # Add padding around all sides
            width_padded = max_width + 2 * self.text_padding
            height_padded = total_height + 2 * self.text_padding

            text_background_xyxy = resolve_text_background_xyxy(
                center_coordinates=center_coordinates,
                text_wh=(width_padded, height_padded),
                position=self.text_anchor,
            )

            label_properties.append(
                [
                    *text_background_xyxy,
                    total_height,
                ]
            )
        return np.array(label_properties, dtype=np.float32).reshape(-1, 5)

    def _draw_labels(
        self,
        scene: npt.NDArray[np.uint8],
        labels: list[str],
        label_properties: npt.NDArray[np.float32],
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
    ) -> None:
        assert len(labels) == len(label_properties) == len(detections), (
            f"Number of label properties ({len(label_properties)}), "
            f"labels ({len(labels)}) and detections ({len(detections)}) "
            "do not match."
        )

        color_lookup = (
            custom_color_lookup
            if custom_color_lookup is not None
            else self.color_lookup
        )
        # `scene` is always drawn in place, including on the fallback copy, which is
        # written back, so the returned scene is not needed here.
        _draw_shapes(
            scene,
            partial(
                self._label_shapes, labels, label_properties, detections, color_lookup
            ),
        )

    def _label_shapes(
        self,
        labels: list[str],
        label_properties: npt.NDArray[np.float32],
        detections: Detections,
        color_lookup: ColorLookup | npt.NDArray[np.int_],
    ) -> Iterator[_Shape]:
        """Yield the region each label background and text line touches, with how to
        draw it.

        Example:
            ```pycon
            >>> detections = Detections(
            ...     xyxy=np.array([[8, 8, 16, 16]]), class_id=np.array([0])
            ... )
            >>> properties = np.array([[1, 1, 16, 16]], dtype=np.float32)
            >>> extent, draw = next(LabelAnnotator(color=Color.RED)._label_shapes(
            ...     ["A"], properties, detections, ColorLookup.INDEX
            ... ))
            >>> image = np.zeros((32, 32, 3), dtype=np.uint8)
            >>> draw(image, (0, 0))
            >>> extent is not None and bool(image.any())
            True

            ```
        """
        # A subclass may draw anything as background; a negative scale mirrors
        # glyphs around their origin. Both are drawn on the whole scene.
        known = (
            type(self).draw_rounded_rectangle is LabelAnnotator.draw_rounded_rectangle
        )
        for idx, label_property in enumerate(label_properties):
            background_color = _resolve_detection_color(
                color=self.color,
                detections=detections,
                detection_idx=idx,
                color_lookup=color_lookup,
            )
            text_color = _resolve_detection_color(
                color=self.text_color,
                detections=detections,
                detection_idx=idx,
                color_lookup=color_lookup,
                grey_pending_track=False,
            )

            box_xyxy = label_property[:4].astype(int)
            x1, y1, x2, y2 = box_xyxy
            yield (
                ((x1, x2), (y1, y2), 2, False) if known else None,
                partial(self._draw_background, box_xyxy, background_color),
            )

            # Handle multiline text
            wrapped_lines = wrap_text(labels[idx], self.max_line_length)
            current_y = box_xyxy[1] + self.text_padding  # Start y position

            for line in wrapped_lines:
                if not line:
                    # Use a character with ascenders and descenders as height reference
                    (_, text_h) = cv2.getTextSize(
                        text="Tg",
                        fontFace=CV2_FONT,
                        fontScale=self.text_scale,
                        thickness=self.text_thickness,
                    )[0]
                    current_y += text_h + self.text_padding
                    continue

                (text_w, text_h), baseline = cv2.getTextSize(
                    text=line,
                    fontFace=CV2_FONT,
                    fontScale=self.text_scale,
                    thickness=self.text_thickness,
                )

                text_x = box_xyxy[0] + self.text_padding
                text_y = current_y + text_h  # Add height to get to text baseline
                # Glyphs reach their height and baseline past the origin, plus the
                # stroke and anti-aliasing.
                margin = text_h + baseline + abs(self.text_thickness) + 2
                region = ((text_x, text_x + text_w), (text_y - text_h, text_y))
                # OpenCV 5.1 draws non-ASCII text, such as stacked combining marks,
                # beyond its reported size, so like mirrored text it is not bounded.
                bounded = self.text_scale >= 0 and line.isascii()
                extent = (*region, margin) if bounded else None
                yield (
                    (*extent, False) if extent is not None else None,
                    partial(
                        self._draw_text_line,
                        line,
                        (text_x, text_y),
                        text_color,
                        extent=extent,
                    ),
                )

                current_y += text_h + self.text_padding  # Move to next line position

    def _draw_background(
        self,
        xyxy: npt.NDArray[np.int_],
        color: Color,
        image: npt.NDArray[np.uint8],
        offset: tuple[int, int],
    ) -> None:
        """Draw one label background on `image`, whose top-left is at `offset`.

        Example:
            ```pycon
            >>> image = np.zeros((8, 8, 3), dtype=np.uint8)
            >>> LabelAnnotator()._draw_background(
            ...     np.array([1, 1, 5, 5]), Color.RED, image, (0, 0)
            ... )
            >>> image[2, 2].tolist()
            [0, 0, 255]

            ```
        """
        x1, y1, x2, y2 = (int(value) for value in xyxy)
        x_offset, y_offset = offset
        self.draw_rounded_rectangle(
            scene=image,
            xyxy=(x1 - x_offset, y1 - y_offset, x2 - x_offset, y2 - y_offset),
            color=_color_for_canvas(color.as_bgr(), image),
            border_radius=self.border_radius,
        )

    def _draw_text_line(
        self,
        line: str,
        origin: tuple[int, int],
        color: Color,
        image: npt.NDArray[np.uint8],
        offset: tuple[int, int],
        extent: tuple[Iterable[float], Iterable[float], int] | None = None,
    ) -> None:
        """Draw one text line on `image`, whose top-left pixel is at `offset`.

        On a BGRA image the text is composited through a coverage buffer. `extent`,
        the scene x and y coordinates the glyphs span and the margin around them,
        keeps that buffer to the part of the image they can touch, and nothing is
        drawn if that part lies outside the image. None means the whole image, as
        does an extent too large for 32-bit coordinates.

        Example:
            ```pycon
            >>> image = np.zeros((32, 32, 3), dtype=np.uint8)
            >>> LabelAnnotator()._draw_text_line("A", (1, 20), Color.RED, image, (0, 0))
            >>> bool(image.any())
            True
            >>> bgra = np.zeros((32, 32, 4), dtype=np.uint8)
            >>> extent = ((1, 12), (8, 20), 1)
            >>> LabelAnnotator()._draw_text_line(
            ...     "A", (1, 20), Color.RED, bgra, (0, 0), extent=extent
            ... )
            >>> bool(bgra[..., 3].any()), bool(bgra[22:, :, 3].any())
            (True, False)

            ```
        """
        x_offset, y_offset = offset
        touched = None
        if extent is not None and _is_bgra(image):
            touched = _touched_region(*extent)
        if touched is not None:
            height, width = image.shape[:2]
            x_min = max(touched[0] - x_offset, 0)
            y_min = max(touched[1] - y_offset, 0)
            x_max = min(touched[2] - x_offset, width)
            y_max = min(touched[3] - y_offset, height)
            if x_min >= x_max or y_min >= y_max:
                return
            image = image[y_min:y_max, x_min:x_max]
            x_offset, y_offset = x_offset + x_min, y_offset + y_min
        _draw_antialiased(
            image,
            color.as_bgr(),
            lambda canvas, bgr: cv2.putText(
                canvas,
                line,
                (origin[0] - x_offset, origin[1] - y_offset),
                CV2_FONT,
                self.text_scale,
                bgr,
                self.text_thickness,
                lineType=cv2.LINE_AA,
            ),
        )

    @staticmethod
    def draw_rounded_rectangle(
        scene: npt.NDArray[np.uint8],
        xyxy: tuple[int, int, int, int],
        color: tuple[int, ...],
        border_radius: int,
    ) -> npt.NDArray[np.uint8]:
        """Draw a filled rectangle with optional rounded corners on an image.

        Args:
            scene: BGR image array to draw on; modified in-place and returned.
            xyxy: Bounding box as (x1, y1, x2, y2) pixel coordinates.
            color: Fill color as a BGR tuple (e.g. ``(0, 0, 255)`` for red), or a
                BGRA tuple for a BGRA ``scene``.
            border_radius: Corner rounding radius in pixels. Values <= 0
                (including values clamped to 0 by a degenerate box) draw a
                plain filled rectangle with square corners.

        Returns:
            The annotated ``scene`` array.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> scene = np.zeros((200, 200, 3), dtype=np.uint8)
            >>> scene = sv.LabelAnnotator.draw_rounded_rectangle(
            ...     scene=scene,
            ...     xyxy=(10, 10, 100, 50),
            ...     color=(0, 255, 0),
            ...     border_radius=0,
            ... )
            >>> bool(scene[30, 50].tolist() == [0, 255, 0])
            True

            ```
        """
        x1, y1, x2, y2 = xyxy
        width = x2 - x1
        height = y2 - y1

        border_radius = min(border_radius, min(width, height) // 2)
        coverage = _annotation_coverage_for(scene)

        if border_radius <= 0:
            # square corners: a single fill rectangle (the common default), rather
            # than two rectangles plus four zero-radius corner circles
            cv2.rectangle(
                img=scene,
                pt1=(x1, y1),
                pt2=(x2, y2),
                color=color,
                thickness=-1,
            )
            if coverage is not None:
                cv2.rectangle(coverage, (x1, y1), (x2, y2), 255, -1)
            return scene

        rectangle_coordinates = [
            ((x1 + border_radius, y1), (x2 - border_radius, y2)),
            ((x1, y1 + border_radius), (x2, y2 - border_radius)),
        ]
        circle_centers = [
            (x1 + border_radius, y1 + border_radius),
            (x2 - border_radius, y1 + border_radius),
            (x1 + border_radius, y2 - border_radius),
            (x2 - border_radius, y2 - border_radius),
        ]

        for coordinates in rectangle_coordinates:
            cv2.rectangle(
                img=scene,
                pt1=coordinates[0],
                pt2=coordinates[1],
                color=color,
                thickness=-1,
            )
            if coverage is not None:
                cv2.rectangle(coverage, coordinates[0], coordinates[1], 255, -1)
        for center in circle_centers:
            cv2.circle(
                img=scene,
                center=center,
                radius=border_radius,
                color=color,
                thickness=-1,
            )
            if coverage is not None:
                cv2.circle(coverage, center, border_radius, 255, -1)
        return scene


class RichLabelAnnotator(_BaseLabelAnnotator):
    """A class for annotating labels on an image using provided detections, with support
    for Unicode characters by using a custom font."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        text_color: Color | ColorPalette | str = Color.WHITE,
        font_path: str | None = None,
        font_size: int = 10,
        text_padding: int = 10,
        text_position: Position = Position.TOP_LEFT,
        text_offset: tuple[int, int] = (0, 0),
        border_radius: int = 0,
        smart_position: bool = False,
        max_line_length: int | None = None,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating the text background.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            text_color: The color to use for the text.
            font_path: Path to the font file (e.g., ".ttf" or ".otf")
                to use for rendering text. If `None`, the default PIL font will be used.
                With the `rtl` extra installed, Arabic and Hebrew lines in RGB,
                RGBA or palette (`P`, `PA`) images are drawn with `khatt`, using
                this font when supplied.
                Missing glyphs use Noto Naskh Arabic or Rubik (Hebrew). Other image
                modes fall back to Pillow, which requires Raqm for shaping and may
                not support every image mode.
            font_size: Font size for the text.
            text_padding: Padding around the text within its background box.
            text_position: Position of the text relative to the detection.
                Possible values are defined in the
                :class:`~supervision.geometry.core.Position` enum.
            text_offset: A tuple of 2D coordinates `(x, y)` to
                offset the text position from the anchor point, in pixels.
            border_radius: The radius to apply round edges. If the selected
                value is higher than the lower dimension, width or height, is clipped.
            smart_position: Spread out the labels to avoid overlapping.
            max_line_length: Maximum number of characters per line
                before wrapping the text. None means no wrapping.
        """
        self.font_path = font_path
        self.font_size = font_size
        self.font = self._load_font(font_size, font_path)
        # khatt draws in the font file Pillow loaded (which may be resolved from a
        # system font directory), or its bundled Arabic font when the default PIL
        # font (no Arabic glyphs, loaded from memory) is in use
        loaded_path = getattr(self.font, "path", None)
        self._rtl_font = loaded_path if isinstance(loaded_path, str) else None
        super().__init__(
            color=color,
            color_lookup=color_lookup,
            text_color=text_color,
            text_padding=text_padding,
            text_position=text_position,
            text_offset=text_offset,
            border_radius=border_radius,
            smart_position=smart_position,
            max_line_length=max_line_length,
        )

    @ensure_pil_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        labels: list[str] | None = None,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with labels based on the provided detections, with
        support for Unicode characters.

        Args:
            scene: The image where labels will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale scenes, shaped `(H, W)` or
                `(H, W, 1)` or given as a Pillow grayscale image (`1`, `L`, `LA`,
                `La`, `I`, `F` or `I;16`), are supported. Palette images (`P`,
                `PA`) are drawn on a color copy whose painted pixels are written
                back as palette indices. RGB and RGBA palettes can add opaque
                entries in undefined slots or reuse entries unused by untouched
                pixels, excluding the background and transparency indices. The
                most frequent drawn colors get the available slots, and other
                colors use the nearest opaque entry.
            detections: Object detections to annotate.
            labels: Custom labels for each detection.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from PIL import Image
            >>> image = Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8))
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     confidence=np.array([0.9]),
            ...     class_id=np.array([0]),
            ...     data={'class_name': np.array(['person'])}
            ... )
            >>> labels = [
            ...     f"{class_name} {confidence:.2f}"
            ...     for class_name, confidence
            ...     in zip(detections['class_name'], detections.confidence)
            ... ]
            >>> rich_label_annotator = sv.RichLabelAnnotator()
            >>> annotated_frame = rich_label_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections,
            ...     labels=labels
            ... )

            ```
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        _validate_labels(labels, detections)

        draw = ImageDraw.Draw(scene)
        labels = get_labels_text(detections, labels)
        label_properties: npt.NDArray[np.float32] = self._get_label_properties(
            draw, detections, labels
        )

        if self.smart_position:
            scene_pil = cast(Image.Image, scene)
            label_properties = self._adjust_labels_in_frame(
                (scene_pil.width, scene_pil.height),
                labels,
                label_properties,
            )

        self._draw_labels(
            scene=cast(Image.Image, scene),
            draw=draw,
            labels=labels,
            label_properties=label_properties,
            detections=detections,
            custom_color_lookup=custom_color_lookup,
        )

        return scene

    def _rtl_engine(self, draw: ImageDraw.ImageDraw, line: str) -> ModuleType | None:
        """The `khatt` module when `line` holds right-to-left text, the scene is RGB or
        RGBA and the `rtl` extra is installed, else `None` (the line is measured and
        drawn by Pillow)."""
        if not _RTL_TEXT.search(line):
            return None
        if draw.mode not in ("RGB", "RGBA"):
            _warn_unshaped_rtl_text(unsupported_mode=True)
            return None
        try:
            return importlib.import_module("khatt")
        except ModuleNotFoundError as exc:
            if exc.name != "khatt":
                raise
            _warn_unshaped_rtl_text()
            return None

    def _rtl_options(self) -> dict[str, Any]:
        # khatt's bundled Noto Naskh Arabic and Rubik (Hebrew) cover characters
        # the label font lacks
        if self._rtl_font is None:
            return {
                "font": "noto-naskh",
                "size_px": self.font_size,
                "fallback_fonts": ("rubik",),
            }
        return {
            "font": self._rtl_font,
            "size_px": self.font_size,
            "fallback_fonts": ("noto-naskh", "rubik"),
        }

    def _text_bbox(
        self, draw: ImageDraw.ImageDraw, line: str
    ) -> tuple[float, float, float, float]:
        khatt = self._rtl_engine(draw, line)
        if khatt is not None:
            left, top, right, bottom = khatt.text_bbox(line, **self._rtl_options())
        else:
            left, top, right, bottom = draw.textbbox((0, 0), line, font=self.font)
        return left, top, right, bottom

    def _get_label_properties(
        self, draw: ImageDraw.ImageDraw, detections: Detections, labels: list[str]
    ) -> Any:
        label_properties = []

        anchor_coordinates: npt.NDArray[np.int32] = detections.get_anchors_coordinates(
            anchor=self.text_anchor
        ).astype(int)

        for label, center_coordinates in zip(labels, anchor_coordinates):
            center_coordinates = (
                center_coordinates[0] + self.text_offset[0],
                center_coordinates[1] + self.text_offset[1],
            )

            wrapped_lines = wrap_text(label, self.max_line_length)

            # Calculate the total text height and maximum width
            max_width = 0.0
            total_height = 0.0

            for line in wrapped_lines:
                left, top, right, bottom = self._text_bbox(draw, line)
                line_width = right - left
                line_height = bottom - top

                max_width = max(max_width, line_width)
                total_height += line_height

            # Add inter-line spacing
            if len(wrapped_lines) > 1:
                total_height += (len(wrapped_lines) - 1) * self.text_padding

            width_padded = int(max_width + 2 * self.text_padding)
            height_padded = int(total_height + 2 * self.text_padding)

            text_background_xyxy = resolve_text_background_xyxy(
                center_coordinates=center_coordinates,
                text_wh=(width_padded, height_padded),
                position=self.text_anchor,
            )

            # Get the text origin offsets
            text_left, text_top, _, _ = draw.textbbox((0, 0), "Tg", font=self.font)

            label_properties.append([*text_background_xyxy, text_left, text_top])

        result: npt.NDArray[np.float32] = np.array(
            label_properties, dtype=np.float32
        ).reshape(-1, 6)
        return result

    def _draw_labels(
        self,
        scene: Image.Image,
        draw: ImageDraw.ImageDraw,
        labels: list[str],
        label_properties: npt.NDArray[np.float32],
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
    ) -> None:
        """Draw each label's background and text in a fill valid for `scene.mode`."""
        assert len(labels) == len(label_properties) == len(detections), (
            f"Number of label properties ({len(label_properties)}), "
            f"labels ({len(labels)}) and detections ({len(detections)}) "
            "do not match."
        )
        color_lookup = (
            custom_color_lookup
            if custom_color_lookup is not None
            else self.color_lookup
        )

        for idx, label_property in enumerate(label_properties):
            background_color = _resolve_detection_color(
                color=self.color,
                detections=detections,
                detection_idx=idx,
                color_lookup=color_lookup,
            )
            text_color = _resolve_detection_color(
                color=self.text_color,
                detections=detections,
                detection_idx=idx,
                color_lookup=color_lookup,
                grey_pending_track=False,
            )

            box_xyxy = label_property[:4].astype(int)

            # Draw the rounded rectangle background
            draw.rounded_rectangle(
                tuple(box_xyxy),
                radius=self.border_radius,
                fill=_pillow_fill(background_color, scene.mode),
                outline=None,
            )

            # Draw each line of text
            wrapped_lines = wrap_text(labels[idx], self.max_line_length)
            # The box is sized from each line's measured ink, so each line is placed
            # by its own bounds too. A shared "Tg" origin put a low glyph, such as a
            # period, below a tightly padded box.
            ink_top = box_xyxy[1] + self.text_padding

            for line in wrapped_lines:
                left, top, right, bottom = self._text_bbox(draw, line)
                khatt = self._rtl_engine(draw, line)
                if khatt is not None:
                    # Right-aligned in the box. Oversized boxes extend beyond the
                    # frame, so align shaped RTL text to the visible right edge
                    # instead.
                    right_edge = box_xyxy[2]
                    if self.smart_position and box_xyxy[2] - box_xyxy[0] > scene.width:
                        right_edge = min(right_edge, scene.width)
                    khatt.draw_text(
                        scene,
                        (right_edge - self.text_padding - right, ink_top - top),
                        line,
                        fill=text_color.as_rgb(),
                        **self._rtl_options(),
                    )
                else:
                    draw.text(
                        xy=(box_xyxy[0] + self.text_padding - left, ink_top - top),
                        text=line,
                        font=self.font,
                        fill=_pillow_fill(text_color, scene.mode),
                    )

                # Move to the next line position
                ink_top += bottom - top + self.text_padding

    @staticmethod
    def _load_font(
        font_size: int, font_path: str | None
    ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        def load_default_font(
            size: int,
        ) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
            try:
                return ImageFont.load_default(size)
            except TypeError:
                return ImageFont.load_default()

        if font_path is None:
            return load_default_font(font_size)

        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            logger.warning(
                "Font path '%s' not found. Using PIL's default font.", font_path
            )
            return load_default_font(font_size)


class IconAnnotator(BaseAnnotator):
    """A class for drawing an icon on an image, using provided detections."""

    def __init__(
        self,
        icon_resolution_wh: tuple[int, int] = (64, 64),
        icon_position: Position = Position.TOP_CENTER,
        offset_xy: tuple[int, int] = (0, 0),
    ):
        """
        Args:
            icon_resolution_wh: The size of drawn icons.
                All icons will be resized to this resolution, keeping the aspect ratio.
            icon_position: The position of the icon.
            offset_xy: The offset to apply to the icon position,
                in pixels. Can be both positive and negative.
        """
        self.icon_resolution_wh = icon_resolution_wh
        self.position = icon_position
        self.offset_xy = offset_xy

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        icon_path: str | list[str] = "",
    ) -> ImageType:
        """Annotates the given scene with given icons.

        Args:
            scene: The image where labels will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            icon_path: The path to the PNG image to use as an
                icon. Must be a single path or a list of paths, one for each detection.
                Pass an empty string `""` to draw nothing.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Example:
            ```python
            import numpy as np
            import supervision as sv

            image = ...
            detections = sv.Detections(...)

            available_icons = ["roboflow.png", "lenny.png"]
            icon_paths = [np.random.choice(available_icons) for _ in detections]

            icon_annotator = sv.IconAnnotator()
            annotated_frame = icon_annotator.annotate(
                scene=image.copy(),
                detections=detections,
                icon_path=icon_paths
            )
            ```

        ![icon-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/icon-annotator-example.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        if isinstance(icon_path, list) and len(icon_path) != len(detections):
            raise ValueError(
                f"The number of icon paths provided ({len(icon_path)}) does not match "
                f"the number of detections ({len(detections)}). Either provide a single"
                f" icon path or one for each detection."
            )

        xy: npt.NDArray[np.int32] = detections.get_anchors_coordinates(
            anchor=self.position
        ).astype(int)

        for detection_idx in range(len(detections)):
            current_path = (
                icon_path if isinstance(icon_path, str) else icon_path[detection_idx]
            )
            if current_path == "":
                continue
            icon = self._load_icon(current_path)
            icon_h, icon_w = icon.shape[:2]

            x = int(xy[detection_idx, 0] - icon_w / 2 + self.offset_xy[0])
            y = int(xy[detection_idx, 1] - icon_h / 2 + self.offset_xy[1])

            scene[:] = _overlay_image(scene, icon, (x, y))
        return scene

    def _load_icon(self, icon_path: str) -> npt.NDArray[np.uint8]:
        """Load an icon through the module-level cache shared by annotators."""
        return _load_icon_from_path(
            icon_path=icon_path, icon_resolution_wh=self.icon_resolution_wh
        )


class BlurAnnotator(BaseAnnotator):
    """A class for blurring regions in an image using provided detections."""

    def __init__(self, kernel_size: int | None = None, use_mask: bool = False):
        """
        Args:
            kernel_size: The size of the average pooling kernel used for blurring.
                If not set, a dynamic size is computed as one-third of the shorter
                bounding-box dimension. Must be >= 1 when provided, and is required
                when `use_mask` is `True`.
            use_mask: If `True`, blur the pixels inside
                :attr:`~supervision.detection.core.Detections.mask` instead of the
                bounding boxes. Each pixel becomes the mean of the masked pixels
                around it, so nothing outside the mask leaks in, and pixels outside
                the mask are not changed. Detections without a mask are blurred by
                box as usual.

        Raises:
            ValueError: If `kernel_size` is below 1, or if `use_mask` is `True` and
                `kernel_size` is not set.
        """
        if kernel_size is not None and kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}.")
        if use_mask and kernel_size is None:
            raise ValueError(
                "kernel_size is required when use_mask=True: the dynamic size is "
                "derived from a bounding box, which a mask does not have."
            )
        self.kernel_size: int | None = kernel_size
        self.use_mask: bool = use_mask

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
    ) -> ImageType:
        """Annotates the given scene by blurring regions based on the provided
        detections.

        Args:
            scene: The image where blurring will be applied.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale arrays may have shape `(H, W)`
                or `(H, W, 1)`.
            detections: Object detections to annotate.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> blur_annotator = sv.BlurAnnotator()
            >>> annotated_frame = blur_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

            Blur everything outside the detections by blurring their complement. The
            box stays sharp and the striped background changes:

            ```pycon
            >>> striped = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> striped[::2] = 255
            >>> outside = detections.complement(resolution_wh=(100, 100))
            >>> background_blur = sv.BlurAnnotator(kernel_size=9, use_mask=True)
            >>> blurred = background_blur.annotate(
            ...     scene=striped.copy(),
            ...     detections=outside
            ... )
            >>> bool(np.array_equal(blurred[20:80, 20:80], striped[20:80, 20:80]))
            True
            >>> bool(np.array_equal(blurred[:20], striped[:20]))
            False

            ```

        ![blur-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/blur-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        image_height, image_width = scene.shape[:2]
        # Blur inside the masks in one pass over their union, not box by box.
        if (
            # Mask blurring was requested.
            self.use_mask
            # Fixed size: the dynamic size needs a box, so the constructor requires one.
            and self.kernel_size is not None
            # The detections carry masks; those without are blurred by box as usual.
            and detections.mask is not None
        ):
            _reject_overlapping_pixels(scene)
            blur_inside_mask(
                scene,
                _detections_to_union_mask(detections, (image_width, image_height)),
                self.kernel_size,
            )
            return scene
        clipped_xyxy: npt.NDArray[np.int32] = clip_boxes(
            xyxy=detections.xyxy,
            resolution_wh=(image_width, image_height),
        ).astype(int)

        for x1, y1, x2, y2 in clipped_xyxy:
            if x2 <= x1 or y2 <= y1:
                continue
            roi = scene[y1:y2, x1:x2]
            kernel_size = (
                self.kernel_size
                if self.kernel_size is not None
                else calculate_dynamic_kernel_size(x1, y1, x2, y2)
            )
            blurred_roi = cast(
                npt.NDArray[np.uint8], cv2.blur(roi, (kernel_size, kernel_size))
            )
            scene[y1:y2, x1:x2] = _keep_single_channel_axis(blurred_roi, roi)

        return scene


def _is_negative_id(value: object) -> bool:
    """Return whether a tracker ID marks an unconfirmed track.

    Args:
        value: One element of a tracker ID array, possibly `None` or a string.

    Returns:
        `True` for a real number below zero; booleans, `NaN` and non-numbers are
        never negative.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False
    return bool(value < 0)


class TraceAnnotator(BaseAnnotator):
    """A class for drawing trace paths on an image based on detection coordinates.

    !!! warning

    This annotator uses the
    :class:`~supervision.detection.core.Detections`.tracker_id. Read [here](
    https://trackers.roboflow.com/latest/)
    to learn how to plug
    tracking into your inference pipeline.
    """

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        position: Position = Position.CENTER,
        trace_length: int = 30,
        thickness: int = 2,
        smooth: bool = False,
        color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            color: The color to draw the trace, can be
                a single color or a color palette.
            position: The position of the trace.
                Defaults to `CENTER`.
            trace_length: The maximum length of the trace in terms of historical
                points. Defaults to `30`.
            thickness: The thickness of the trace lines. Defaults to `2`.
            smooth: If `True`, applies spline smoothing to trace lines using
                consecutive unique anchor points. Falls back to a raw polyline
                when fewer than 4 unique points are available (e.g. when a
                tracker is stationary).
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.trace = Trace(max_size=trace_length, anchor=position)
        self.thickness = thickness
        self.smooth = smooth
        self.color_lookup: ColorLookup = color_lookup

    def reset(self) -> None:
        """Clears the accumulated trace history so the annotator can be reused across
        independent streams without carrying over points from a previous stream.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((20, 20, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[1, 1, 10, 10]]),
            ...     class_id=np.array([0]),
            ...     tracker_id=np.array([1])
            ... )
            >>> trace_annotator = sv.TraceAnnotator()
            >>> _ = trace_annotator.annotate(scene=image.copy(), detections=detections)
            >>> trace_annotator.trace.xy.shape
            (1, 2)
            >>> trace_annotator.reset()
            >>> trace_annotator.trace.current_frame_id
            0
            >>> trace_annotator.trace.xy.shape
            (0, 2)

            ```
        """
        self.trace.reset()
        spline_cache = getattr(self, "_spline_cache", None)
        if spline_cache is not None:
            spline_cache.clear()

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Draws trace paths on the frame based on the detection coordinates provided.

        Detections with negative tracker IDs are unconfirmed: they are neither
        stored in the trace nor drawn. If a tracker ID repeats in one frame,
        its first detection supplies both the anchor and the color.

        Args:
            scene: The image on which the traces will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: The detections which include coordinates for
                which the traces will be drawn. An empty
                :class:`~supervision.detection.core.Detections` batch is a no-op:
                `scene` is returned unmodified.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Raises:
            ValueError: If `detections` is non-empty and its `tracker_id` field is
                missing.

        Examples:
            ```python
            import supervision as sv
            from rfdetr import RFDETRMedium
            from trackers import ByteTrackTracker

            model = RFDETRMedium()
            trace_annotator = sv.TraceAnnotator()

            video_info = sv.VideoInfo.from_video_path(video_path='...')
            frames_generator = sv.get_video_frames_generator(source_path='...')
            tracker = ByteTrackTracker(
                track_activation_threshold=0.25, minimum_consecutive_frames=1
            )

            with sv.VideoSink(target_path='...', video_info=video_info) as sink:
               for frame in frames_generator:
                   detections = model.predict(frame[:, :, ::-1])
                   detections = tracker.update(detections)
                   detections = detections[detections.tracker_id != -1]
                   annotated_frame = trace_annotator.annotate(
                       scene=frame.copy(),
                       detections=detections)
                   sink.write_frame(frame=annotated_frame)
            ```

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> trace_annotator = sv.TraceAnnotator()
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[10, 10, 30, 30]]),
            ...     class_id=np.array([0]),
            ...     tracker_id=np.array([1]),
            ... )
            >>> _ = trace_annotator.annotate(scene=image.copy(), detections=detections)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[70, 70, 90, 90]]),
            ...     class_id=np.array([0]),
            ...     tracker_id=np.array([1]),
            ... )
            >>> annotated_frame = trace_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )
            >>> bool(annotated_frame.any())
            True
            >>> annotated_frame = trace_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=sv.Detections.empty()
            ... )
            >>> np.array_equal(annotated_frame, image)
            True

            ```

        ![trace-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/trace-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene

        # A frame in which nothing was detected carries no `tracker_id` and is
        # not a missing-tracker mistake, so it must not raise. It still reaches
        # the trace: advancing the frame counter there keeps `trace_length` a
        # window over elapsed frames, so a track whose stored history had
        # already filled that window is not joined to its pre-gap trail when it
        # reappears after a longer gap.
        if len(detections) == 0:
            self.trace.put(detections)
            existing_cache: dict[int, tuple[bytes, npt.NDArray[np.int32]]] | None = (
                getattr(self, "_spline_cache", None)
            )
            if existing_cache:
                active_ids = set(self.trace.tracker_id.tolist())
                for stale_id in list(existing_cache):
                    # A track the trace no longer holds: drop its cached spline.
                    if stale_id not in active_ids:
                        del existing_cache[stale_id]
            return scene

        tracker_ids = detections.tracker_id
        if tracker_ids is None:
            raise ValueError(
                "The `tracker_id` field is missing in the provided detections."
                " See more: https://supervision.roboflow.com/latest/how_to/track_objects"
            )
        if tracker_ids.dtype.kind in "iuf":
            # Negating `<` keeps NaN on its previous path.
            is_confirmed = ~(tracker_ids < 0)
        else:
            # Object arrays may hold `None` or booleans, which are never negative
            # IDs; only real numbers below zero are unconfirmed.
            is_confirmed = np.array(
                [not _is_negative_id(value) for value in tracker_ids.tolist()],
                dtype=bool,
            )
        # Validate before filtering so an invalid lookup cannot happen to match only
        # the confirmed tracks. The matching lookup then drops pending-track entries.
        if custom_color_lookup is not None:
            if len(custom_color_lookup) != len(detections):
                raise ValueError(
                    f"Length of color lookup {len(custom_color_lookup)} "
                    f"does not match length of detections {len(detections)}"
                )
            custom_color_lookup = custom_color_lookup[is_confirmed]
        # Filtering compacts the rows, so an index lookup must keep each surviving
        # track's row in the input, or its color would shift when a pending track
        # sits before it.
        active_lookup = (
            self.color_lookup if custom_color_lookup is None else custom_color_lookup
        )
        # Only INDEX depends on row positions, so only it needs the confirmed rows.
        if (
            # A strategy, not an array, whose element-wise `==` cannot be a condition.
            isinstance(active_lookup, ColorLookup)
            and active_lookup == ColorLookup.INDEX
        ):
            custom_color_lookup = np.flatnonzero(is_confirmed)

        # Avoid slicing/copying dense masks that TraceAnnotator does not read
        # (only CENTER_OF_MASS anchors inspect `detections.mask`), while preserving
        # oriented-box coordinates so OBB anchors stay consistent with pending tracks.
        if is_confirmed.all():
            filtered_detections = detections
        elif self.trace.anchor == Position.CENTER_OF_MASS:
            filtered_detections = detections[is_confirmed]  # type: ignore
        else:
            confirmed_data: dict[str, npt.NDArray[Any] | list[Any]] = {}
            if ORIENTED_BOX_COORDINATES in detections.data:
                obb_raw = detections.data[ORIENTED_BOX_COORDINATES]
                # Arrays take the boolean mask directly; lists need a per-item filter.
                if isinstance(obb_raw, np.ndarray):
                    confirmed_data[ORIENTED_BOX_COORDINATES] = obb_raw[is_confirmed]
                else:
                    confirmed_data[ORIENTED_BOX_COORDINATES] = [
                        item for item, keep in zip(obb_raw, is_confirmed) if keep
                    ]
            filtered_detections = Detections(
                xyxy=detections.xyxy[is_confirmed],
                mask=None,
                confidence=(
                    detections.confidence[is_confirmed]
                    if detections.confidence is not None
                    else None
                ),
                class_id=(
                    detections.class_id[is_confirmed]
                    if detections.class_id is not None
                    else None
                ),
                tracker_id=tracker_ids[is_confirmed],
                data=confirmed_data,
            )

        self.trace.put(filtered_detections)
        spline_cache: dict[int, tuple[bytes, npt.NDArray[np.int32]]] | None = None
        if self.smooth:
            spline_cache = getattr(self, "_spline_cache", None)
            if spline_cache is None:
                spline_cache = {}
                self._spline_cache = spline_cache
            elif spline_cache:
                active_ids = set(self.trace.tracker_id.tolist())
                for stale_id in list(spline_cache):
                    # A track the trace no longer holds: drop its cached spline.
                    if stale_id not in active_ids:
                        del spline_cache[stale_id]

        drawn_ids: set[int] = set()
        for detection_idx in range(len(filtered_detections)):
            tracker_id_val = filtered_detections.tracker_id[detection_idx]  # type: ignore
            if tracker_id_val is None:
                continue
            tracker_id = int(tracker_id_val)
            # Trace.get keeps the first anchor per frame, so use that row's color.
            if tracker_id in drawn_ids:
                continue
            drawn_ids.add(tracker_id)
            color = _resolve_annotator_color(
                color=self.color,
                detections=filtered_detections,
                detection_idx=detection_idx,
                color_lookup=self.color_lookup,
                custom_color_lookup=custom_color_lookup,
            )
            xy = self.trace.get(tracker_id=tracker_id)
            spline_points: npt.NDArray[np.int32] = xy.astype(np.int32)

            if self.smooth and spline_cache is not None:
                xy_key = xy.tobytes()
                cached = spline_cache.get(tracker_id)
                if cached is not None and cached[0] == xy_key:
                    spline_points = cached[1]
                else:
                    unique_xy = xy[
                        np.concatenate(
                            ([True], np.any(np.diff(xy, axis=0) != 0, axis=1))
                        )
                    ]
                    # A cubic spline needs 4+ points after consecutive repeats drop.
                    if len(unique_xy) > 3:
                        try:
                            x, y = unique_xy[:, 0], unique_xy[:, 1]
                            tck, _u = splprep([x, y], s=20)
                            x_new, y_new = splev(
                                np.linspace(0, 1, 100),
                                cast(
                                    tuple[
                                        npt.NDArray[np.float64],
                                        npt.NDArray[np.float64],
                                        int,
                                    ],
                                    tck,
                                ),
                            )
                            spline_points = np.stack((x_new, y_new), axis=1).astype(
                                np.int32
                            )
                        except ValueError:
                            spline_points = unique_xy.astype(np.int32)
                    else:
                        spline_points = unique_xy.astype(np.int32)
                    spline_cache[tracker_id] = (xy_key, spline_points)

            if len(xy) > 1:
                cv2.polylines(
                    scene,
                    [spline_points],
                    False,
                    color=_color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )
                coverage = _annotation_coverage_for(scene)
                if coverage is not None:
                    cv2.polylines(
                        coverage, [spline_points], False, 255, thickness=self.thickness
                    )
        return scene


# The NumPy HSV fallback processes 32-pixel blocks before its scalar tail.
_HEATMAP_HSV_VECTOR_BLOCK = 32


@lru_cache(maxsize=1)
def _heatmap_hsv_to_bgr_luts() -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Build the HSV-to-BGR tables used by the NumPy fallback heatmap.

    A wide row and a single-column image capture the block and scalar rounding used when
    converting HSV colors with full saturation and value.
    """
    hues = np.arange(256, dtype=np.uint8)
    hsv_block = np.full((1, 256, 3), 255, dtype=np.uint8)
    hsv_block[0, :, 0] = hues
    block_bgr = cast(npt.NDArray[np.uint8], cv2.cvtColor(hsv_block, cv2.COLOR_HSV2BGR))
    block_lut = cast(npt.NDArray[np.uint8], block_bgr[0])
    hsv_tail = np.full((256, 1, 3), 255, dtype=np.uint8)
    hsv_tail[:, 0, 0] = hues
    tail_bgr = cast(npt.NDArray[np.uint8], cv2.cvtColor(hsv_tail, cv2.COLOR_HSV2BGR))
    tail_lut: npt.NDArray[np.uint8] = tail_bgr[:, 0]
    return block_lut, tail_lut


class HeatMapAnnotator(BaseAnnotator):
    """A class for drawing heatmaps on an image based on provided detections.

    Heat accumulates over time and is drawn as a semi-transparent overlay of blurred
    circles.
    """

    def __init__(
        self,
        position: Position = Position.BOTTOM_CENTER,
        opacity: float = 0.2,
        radius: int = 40,
        kernel_size: int | None = 25,
        top_hue: int = 0,
        low_hue: int = 125,
    ):
        """
        Args:
            position: The position of the heatmap. Defaults to
                `BOTTOM_CENTER`.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            radius: Radius of the heat circle.
            kernel_size: Kernel size for blurring the heatmap. Pass `None`
                to disable blurring entirely.
            top_hue: Hue at the top of the heatmap. Defaults to 0 (red).
            low_hue: Hue at the bottom of the heatmap. Defaults to 125 (blue).
        """
        self.position = position
        self.opacity = opacity
        self.radius = radius
        self.kernel_size = kernel_size
        self.top_hue = top_hue
        self.low_hue = low_hue
        self.heat_mask: npt.NDArray[np.float32] | None = None

    def reset(self) -> None:
        """Clears the accumulated heat so the annotator can be reused across independent
        streams. :meth:`~supervision.annotators.core.HeatMapAnnotator.annotate` already
        reinitializes the heat mask when the scene resolution changes; call this to
        discard heat from a previous stream that shares the same resolution.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((40, 40, 3), dtype=np.uint8)
            >>> detections = sv.Detections(xyxy=np.array([[10, 10, 20, 20]]))
            >>> heat_map_annotator = sv.HeatMapAnnotator()
            >>> _ = heat_map_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )
            >>> bool(heat_map_annotator.heat_mask.sum() > 0)
            True
            >>> heat_map_annotator.reset()
            >>> heat_map_annotator.heat_mask is None
            True

            ```
        """
        self.heat_mask = None

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, detections: Detections) -> ImageType:
        """Annotates the scene with a heatmap based on the provided detections.

        Args:
            scene: The image where the heatmap will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Note:
            When no heat has accumulated at the scene's resolution, the scene is
            returned unchanged without raising a ``RuntimeWarning``. An empty
            `detections` adds no heat but still blends the heat accumulated from
            earlier frames of the same resolution. Call
            :meth:`~supervision.annotators.core.HeatMapAnnotator.reset` first to
            discard it.

        Examples:
            ```python
            import supervision as sv
            from rfdetr import RFDETRMedium

            model = RFDETRMedium()

            heat_map_annotator = sv.HeatMapAnnotator()

            video_info = sv.VideoInfo.from_video_path(video_path='...')
            frames_generator = sv.get_video_frames_generator(source_path='...')

            with sv.VideoSink(target_path='...', video_info=video_info) as sink:
               for frame in frames_generator:
                   detections = model.predict(frame[:, :, ::-1])
                   annotated_frame = heat_map_annotator.annotate(
                       scene=frame.copy(),
                       detections=detections)
                   sink.write_frame(frame=annotated_frame)
            ```

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0]),
            ... )
            >>> heat_map_annotator = sv.HeatMapAnnotator()
            >>> annotated_frame = heat_map_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )
            >>> bool(heat_map_annotator.heat_mask.sum() > 0)
            True

            ```

        ![heatmap-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/heat-map-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        height, width = scene.shape[:2]
        shape = (height, width)
        heat_mask = self._accumulate_heat(shape, detections)
        mask2d = heat_mask > 0
        bounds = _true_bounds(mask2d)
        if bounds is None:
            return scene

        max_val = heat_mask.max()
        heat_bgr_roi = self._colorize_heat(heat_mask, max_val, shape, bounds)
        self._blend_heat(scene, heat_bgr_roi, mask2d, bounds)
        return scene

    def _accumulate_heat(
        self, shape: tuple[int, int], detections: Detections
    ) -> npt.NDArray[np.float32]:
        """Add the union of discs at the detection anchors to the running heat."""
        height, width = shape
        if self.heat_mask is None or self.heat_mask.shape != shape:
            self.heat_mask = np.zeros(shape, dtype=np.float32)

        anchors = detections.get_anchors_coordinates(self.position)
        if len(anchors) > 0:
            xs = anchors[:, 0].astype(np.int64)
            ys = anchors[:, 1].astype(np.int64)
            rx1 = max(int(xs.min()) - self.radius, 0)
            ry1 = max(int(ys.min()) - self.radius, 0)
            rx2 = min(int(xs.max()) + self.radius + 1, width)
            ry2 = min(int(ys.max()) + self.radius + 1, height)
            if rx1 < rx2 and ry1 < ry2:
                # Accumulate into a uint8 ROI mask (4x smaller than full float32)
                # and add in place to `self.heat_mask`.
                mask_roi = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                for x, y in zip(xs.tolist(), ys.tolist()):
                    cv2.circle(
                        img=mask_roi,
                        center=(x - rx1, y - ry1),
                        radius=self.radius,
                        color=(1,),
                        thickness=-1,
                    )
                self.heat_mask[ry1:ry2, rx1:rx2] += mask_roi
        return self.heat_mask

    def _colorize_heat(
        self,
        heat_mask: npt.NDArray[np.float32],
        max_val: np.float32,
        shape: tuple[int, int],
        bounds: tuple[int, int, int, int],
    ) -> npt.NDArray[np.uint8]:
        """Color the active heat with HSV rounding based on the full frame width."""
        height, width = shape
        hx1, hy1, hx2, hy2 = bounds
        # Keep float32 division before multiplication to preserve exact hue rounding.
        heat_hue = (
            self.low_hue - heat_mask / max_val * (self.low_hue - self.top_hue)
        ).astype(np.uint8)
        if self.kernel_size is not None:
            heat_hue = cast(
                npt.NDArray[np.uint8],
                cv2.blur(heat_hue, (self.kernel_size, self.kernel_size)),
            )

        if cv2.BACKEND_NAME == "fallback":
            block_lut, tail_lut = _heatmap_hsv_to_bgr_luts()
            heat_hue_roi = heat_hue[hy1:hy2, hx1:hx2]
            heat_bgr_roi = block_lut[heat_hue_roi]
            tail_start = width - (width % _HEATMAP_HSV_VECTOR_BLOCK)
            if hx2 > tail_start and not np.array_equal(block_lut, tail_lut):
                local_tail = max(0, tail_start - hx1)
                heat_bgr_roi[:, local_tail:] = tail_lut[heat_hue_roi[:, local_tail:]]
        else:
            # Native OpenCV can round HSV colors differently by SIMD width and
            # column position. Convert at the original frame width before cropping.
            hsv = np.full((height, width, 3), 255, dtype=np.uint8)
            hsv[..., 0] = heat_hue
            heat_bgr = cast(npt.NDArray[np.uint8], cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            heat_bgr_roi = heat_bgr[hy1:hy2, hx1:hx2]
        return heat_bgr_roi

    def _blend_heat(
        self,
        scene: npt.NDArray[np.uint8],
        heat_bgr_roi: npt.NDArray[np.uint8],
        mask2d: npt.NDArray[np.bool_],
        bounds: tuple[int, int, int, int],
    ) -> None:
        """Blend active heat in place using the scene's channel layout."""
        hx1, hy1, hx2, hy2 = bounds
        scene_roi: npt.NDArray[np.uint8] = scene[hy1:hy2, hx1:hx2]
        mask2d_roi = mask2d[hy1:hy2, hx1:hx2]

        if _is_bgra(scene):
            _composite_bands_over_bgra(
                scene_roi,
                heat_bgr_roi,
                mask2d_roi,
                _opacity_alpha((1, 1), self.opacity),
            )
            return

        heat_overlay_roi = _match_overlay_to_scene_channels(
            overlay=heat_bgr_roi, roi=scene_roi
        )
        coverage = _annotation_coverage_for(scene)
        if coverage is not None:
            same_color = _gray_plane(heat_overlay_roi == scene_roi)
            _mark_annotation_coverage(
                coverage[hy1:hy2, hx1:hx2], mask2d_roi & same_color, self.opacity
            )
        # Blend only the active pixels, avoiding full-frame temporaries. The scene
        # pixels are gathered once and reused as the shape of the scatter target.
        scene_pixels = scene_roi[mask2d_roi]
        blended_pixels = cv2.addWeighted(
            heat_overlay_roi[mask2d_roi],
            self.opacity,
            scene_pixels,
            1 - self.opacity,
            0,
        )
        scene_roi[mask2d_roi] = blended_pixels.reshape(scene_pixels.shape)


class PixelateAnnotator(BaseAnnotator):
    """A class for pixelating regions in an image using provided detections."""

    def __init__(self, pixel_size: int | None = None, use_mask: bool = False):
        """
        Args:
            pixel_size: The size of the pixelation. If not set, a dynamic size is
                computed as one-half of the shorter bounding-box dimension. When set
                and the shorter box side is smaller than `pixel_size`, the region is
                filled with its average colour instead to avoid an OpenCV crash.
                Box sides are measured after clipping the box to the image.
                Must be >= 1 when provided, and is required when `use_mask` is
                `True`.
            use_mask: If `True`, pixelate the pixels inside
                :attr:`~supervision.detection.core.Detections.mask` instead of the
                bounding boxes. Blocks are aligned to the top-left corner of the
                image and each takes the mean of its masked pixels only, so nothing
                outside the mask leaks in, and pixels outside the mask are not
                changed. Detections without a mask are pixelated by box as usual.

        Raises:
            ValueError: If `pixel_size` is below 1, or if `use_mask` is `True` and
                `pixel_size` is not set.
        """
        if pixel_size is not None and pixel_size < 1:
            raise ValueError(f"pixel_size must be >= 1, got {pixel_size}.")
        if use_mask and pixel_size is None:
            raise ValueError(
                "pixel_size is required when use_mask=True: the dynamic size is "
                "derived from a bounding box, which a mask does not have."
            )
        self.pixel_size: int | None = pixel_size
        self.use_mask: bool = use_mask

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
    ) -> ImageType:
        """Annotates the given scene by pixelating regions based on the provided
        detections.

        Args:
            scene: The image where pixelating will be applied.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale arrays may have shape `(H, W)`
                or `(H, W, 1)`.
            detections: Object detections to annotate.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0]),
            ... )
            >>> pixelate_annotator = sv.PixelateAnnotator()
            >>> annotated_frame = pixelate_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

            Pixelate everything outside the detections by pixelating their
            complement. The box stays sharp and the striped background changes:

            ```pycon
            >>> striped = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> striped[::2] = 255
            >>> outside = detections.complement(resolution_wh=(100, 100))
            >>> background_pixelate = sv.PixelateAnnotator(pixel_size=10, use_mask=True)
            >>> pixelated = background_pixelate.annotate(
            ...     scene=striped.copy(),
            ...     detections=outside
            ... )
            >>> bool(np.array_equal(pixelated[20:80, 20:80], striped[20:80, 20:80]))
            True
            >>> bool(np.array_equal(pixelated[:20], striped[:20]))
            False

            ```

        ![pixelate-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/pixelate-annotator-example-10.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        image_height, image_width = scene.shape[:2]
        # Pixelate inside the masks in one pass over their union, not box by box.
        if (
            # Mask pixelation was requested.
            self.use_mask
            # Fixed size: the dynamic size needs a box, so the constructor requires one.
            and self.pixel_size is not None
            # The detections carry masks; those without are pixelated by box as usual.
            and detections.mask is not None
        ):
            _reject_overlapping_pixels(scene)
            pixelate_inside_mask(
                scene,
                _detections_to_union_mask(detections, (image_width, image_height)),
                self.pixel_size,
            )
            return scene
        clipped_xyxy: npt.NDArray[np.int32] = clip_boxes(
            xyxy=detections.xyxy,
            resolution_wh=(image_width, image_height),
        ).astype(int)

        for x1, y1, x2, y2 in clipped_xyxy:
            if x2 <= x1 or y2 <= y1:
                continue
            roi = scene[y1:y2, x1:x2]

            pixel_size = (
                self.pixel_size
                if self.pixel_size is not None
                else calculate_dynamic_pixel_size(x1, y1, x2, y2)
            )
            if min(y2 - y1, x2 - x1) < pixel_size:
                if _is_single_channel(roi):
                    scene[y1:y2, x1:x2] = cv2.mean(roi)[0]
                else:
                    num_channels = scene.shape[2]
                    scene[y1:y2, x1:x2] = cv2.mean(roi)[:num_channels]
                continue

            scaled_up_roi = cv2.resize(
                src=roi, dsize=None, fx=1 / pixel_size, fy=1 / pixel_size
            )
            scaled_down_roi = cv2.resize(
                src=scaled_up_roi,
                dsize=(roi.shape[1], roi.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

            scene[y1:y2, x1:x2] = _keep_single_channel_axis(scaled_down_roi, roi)

        return scene


class TriangleAnnotator(BaseAnnotator):
    """A class for drawing triangle markers on an image at specific coordinates based on
    provided detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        base: int = 10,
        height: int = 10,
        position: Position = Position.TOP_CENTER,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        outline_thickness: int = 0,
        outline_color: Color | ColorPalette | str = Color.BLACK,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            base: The base width of the triangle.
            height: The height of the triangle.
            position: The anchor position for placing the triangle.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            outline_thickness: Thickness of the outline of the triangle.
            outline_color: The color or color palette to
                use for outline. It is activated by setting outline_thickness to a value
                greater than 0.
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.base: int = base
        self.height: int = height
        self.position: Position = position
        self.color_lookup: ColorLookup = color_lookup
        self.outline_thickness: int = outline_thickness
        self.outline_color: Color | ColorPalette = _normalize_color_input(outline_color)

    @_ensure_cv2_image_for_numpy_writes
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with triangles based on the provided detections.

        Args:
            scene: The image where triangles will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> triangle_annotator = sv.TriangleAnnotator()
            >>> annotated_frame = triangle_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![triangle-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/triangle-annotator-example.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        return _draw_shapes(
            scene, partial(self._shapes, detections, custom_color_lookup)
        )

    def _shapes(
        self,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None,
    ) -> Iterator[_Shape]:
        """Yield the regions each triangle touches, with how to draw it.

        Example:
            ```pycon
            >>> detections = Detections(
            ...     xyxy=np.array([[8, 8, 16, 16]]), class_id=np.array([0])
            ... )
            >>> annotator = TriangleAnnotator(color=Color.RED)
            >>> extent, draw = next(annotator._shapes(detections, None))
            >>> image = np.zeros((32, 32, 3), dtype=np.uint8)
            >>> draw(image, (0, 0))
            >>> extent is not None and bool(image.any())
            True

            ```
        """
        xy = detections.get_anchors_coordinates(anchor=self.position)
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            tip_x, tip_y = int(xy[detection_idx, 0]), int(xy[detection_idx, 1])
            vertices = np.array(
                [
                    [tip_x - self.base // 2, tip_y - self.height],
                    [tip_x + self.base // 2, tip_y - self.height],
                    [tip_x, tip_y],
                ],
                np.int32,
            )

            margin = abs(self.outline_thickness) + 2
            xs, ys = (tip_x - self.base // 2, tip_x + self.base // 2), (tip_y,)
            region = (xs, (*ys, tip_y - self.height), margin, False)
            yield region, partial(self._draw, vertices, color, None)
            if self.outline_thickness:
                outline_color = _resolve_annotator_color(
                    color=self.outline_color,
                    detections=detections,
                    detection_idx=detection_idx,
                    color_lookup=self.color_lookup,
                    custom_color_lookup=custom_color_lookup,
                    grey_pending_track=False,
                )
                yield (
                    region,
                    partial(
                        self._draw, vertices, outline_color, self.outline_thickness
                    ),
                )

    @staticmethod
    def _draw(
        vertices: npt.NDArray[np.int32],
        color: Color,
        thickness: int | None,
        image: npt.NDArray[np.uint8],
        offset: tuple[int, int],
    ) -> None:
        """Fill one triangle, or outline it with `thickness`, on `image`.

        Example:
            ```pycon
            >>> image = np.zeros((8, 8, 3), dtype=np.uint8)
            >>> vertices = np.array([[1, 1], [5, 1], [3, 5]], dtype=np.int32)
            >>> TriangleAnnotator._draw(vertices, Color.RED, None, image, (0, 0))
            >>> image[2, 3].tolist()
            [0, 0, 255]

            ```
        """
        # OpenCV needs int32 points, so the shift keeps the vertices' dtype.
        shifted = vertices
        if offset != (0, 0):
            shifted = vertices - np.asarray(offset, dtype=vertices.dtype)
        bgr = _color_for_canvas(color.as_bgr(), image)
        if thickness is None:
            cv2.fillPoly(image, [shifted], bgr)
        else:
            cv2.polylines(image, [shifted], True, bgr, thickness=thickness)
        coverage = _annotation_coverage_for(image)
        if coverage is not None:
            if thickness is None:
                cv2.fillPoly(coverage, [shifted], 255)
            else:
                cv2.polylines(coverage, [shifted], True, 255, thickness=thickness)


class RoundBoxAnnotator(BaseAnnotator):
    """A class for drawing bounding boxes with round edges on an image using provided
    detections."""

    def __init__(
        self,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        thickness: int = 2,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        roundness: float = 0.6,
    ):
        """
        Args:
            color: The color or color palette to use for
                annotating detections.
            thickness: Thickness of the bounding box lines.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            roundness: Percent of roundness for edges of bounding box.
                Value must be float 0 < roundness <= 1.0
                By default roundness percent is calculated based on smaller side
                length (width or height).
        """
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.thickness: int = thickness
        self.color_lookup: ColorLookup = color_lookup
        if not 0 < roundness <= 1.0:
            raise ValueError("roundness attribute must be float between (0, 1.0]")
        self.roundness: float = roundness

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the given scene with bounding boxes with rounded edges based on the
        provided detections.

        Args:
            scene: The image where rounded bounding boxes will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> round_box_annotator = sv.RoundBoxAnnotator()
            >>> annotated_frame = round_box_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![round-box-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/round-box-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        for detection_idx, color in _iter_resolved_colors(
            detections, self.color, self.color_lookup, custom_color_lookup
        ):
            x1, y1, x2, y2 = detections.xyxy[detection_idx].astype(int)

            radius = (
                int((x2 - x1) // 2 * self.roundness)
                if abs(x1 - x2) < abs(y1 - y2)
                else int((y2 - y1) // 2 * self.roundness)
            )

            circle_coordinates = [
                ((x1 + radius), (y1 + radius)),
                ((x2 - radius), (y1 + radius)),
                ((x2 - radius), (y2 - radius)),
                ((x1 + radius), (y2 - radius)),
            ]

            line_coordinates = [
                ((x1 + radius, y1), (x2 - radius, y1)),
                ((x2, y1 + radius), (x2, y2 - radius)),
                ((x1 + radius, y2), (x2 - radius, y2)),
                ((x1, y1 + radius), (x1, y2 - radius)),
            ]

            start_angles = (180, 270, 0, 90)
            end_angles = (270, 360, 90, 180)

            for center_coordinates, line, start_angle, end_angle in zip(
                circle_coordinates, line_coordinates, start_angles, end_angles
            ):
                cv2.ellipse(
                    img=scene,
                    center=center_coordinates,
                    axes=(radius, radius),
                    angle=0,
                    startAngle=start_angle,
                    endAngle=end_angle,
                    color=_color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )

                cv2.line(
                    img=scene,
                    pt1=line[0],
                    pt2=line[1],
                    color=_color_for_canvas(color.as_bgr(), scene),
                    thickness=self.thickness,
                )
                coverage = _annotation_coverage_for(scene)
                if coverage is not None:
                    cv2.ellipse(
                        img=coverage,
                        center=center_coordinates,
                        axes=(radius, radius),
                        angle=0,
                        startAngle=start_angle,
                        endAngle=end_angle,
                        color=255,
                        thickness=self.thickness,
                    )
                    cv2.line(coverage, line[0], line[1], 255, self.thickness)

        return scene


class PercentageBarAnnotator(BaseAnnotator):
    """A class for drawing percentage bars on an image using provided detections."""

    def __init__(
        self,
        height: int = 16,
        width: int = 80,
        color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        border_color: Color | str = Color.BLACK,
        position: Position = Position.TOP_CENTER,
        color_lookup: ColorLookup = ColorLookup.CLASS,
        border_thickness: int | None = None,
    ):
        """
        Args:
            height: The height in pixels of the percentage bar.
            width: The width in pixels of the percentage bar.
            color: The color or color palette to use for
                annotating detections.
            border_color: The color of the border lines.
            position: The anchor position of drawing the percentage bar.
            color_lookup: Strategy for mapping colors to annotations.
                Options are `INDEX`, `CLASS`, `TRACK`.
            border_thickness: The thickness of the border lines.
        """
        self.height: int = height
        self.width: int = width
        self.color: Color | ColorPalette = _normalize_color_input(color)
        self.border_color = cast(Color, _normalize_color_input(border_color))
        self.position: Position = position
        self.color_lookup: ColorLookup = color_lookup

        self.border_thickness = (
            border_thickness
            if border_thickness is not None
            else int(0.15 * self.height)
        )

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
        custom_values: npt.NDArray[np.float64] | None = None,
    ) -> ImageType:
        """Annotates the given scene with percentage bars based on the provided
        detections. The percentage bars visually represent the confidence or custom
        values associated with each detection.

        Args:
            scene: The image where percentage bars will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.
            custom_values: Custom values array to use instead
                of the default detection confidences. This array should have the
                same length as the number of detections and contain a value between
                0 and 1 (inclusive) for each detection, representing the percentage
                to be displayed.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     confidence=np.array([0.9]),
            ...     class_id=np.array([0])
            ... )
            >>> percentage_bar_annotator = sv.PercentageBarAnnotator()
            >>> annotated_frame = percentage_bar_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![percentage-bar-example](https://media.roboflow.com/
        supervision-annotator-examples/percentage-bar-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections, preserve_anchors=True)
        if not isinstance(scene, np.ndarray):
            return scene
        self._validate_custom_values(custom_values=custom_values, detections=detections)

        anchors = detections.get_anchors_coordinates(anchor=self.position)
        for detection_idx in range(len(detections)):
            anchor = anchors[detection_idx]
            border_coordinates = self.calculate_border_coordinates(
                anchor_xy=(int(anchor[0]), int(anchor[1])),
                border_wh=(self.width, self.height),
                position=self.position,
            )
            border_width = border_coordinates[1][0] - border_coordinates[0][0]

            if custom_values is not None:
                value = custom_values[detection_idx]
            else:
                assert detections.confidence is not None  # MyPy type hint
                value = detections.confidence[detection_idx]

            color = _resolve_annotator_color(
                color=self.color,
                detections=detections,
                detection_idx=detection_idx,
                color_lookup=self.color_lookup,
                custom_color_lookup=custom_color_lookup,
            )
            cv2.rectangle(
                img=scene,
                pt1=border_coordinates[0],
                pt2=(
                    border_coordinates[0][0] + int(border_width * value),
                    border_coordinates[1][1],
                ),
                color=_color_for_canvas(color.as_bgr(), scene),
                thickness=-1,
            )
            cv2.rectangle(
                img=scene,
                pt1=border_coordinates[0],
                pt2=border_coordinates[1],
                color=_color_for_canvas(self.border_color.as_bgr(), scene),
                thickness=self.border_thickness,
            )
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                cv2.rectangle(
                    coverage,
                    border_coordinates[0],
                    (
                        border_coordinates[0][0] + int(border_width * value),
                        border_coordinates[1][1],
                    ),
                    255,
                    -1,
                )
                cv2.rectangle(coverage, *border_coordinates, 255, self.border_thickness)
        return scene

    @staticmethod
    def calculate_border_coordinates(
        anchor_xy: tuple[int, int], border_wh: tuple[int, int], position: Position
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Compute the border corner coordinates for a given anchor position."""
        cx, cy = anchor_xy
        width, height = border_wh

        if position == Position.TOP_LEFT:
            return (cx - width, cy - height), (cx, cy)
        elif position == Position.TOP_CENTER:
            return (cx - width // 2, cy), (cx + width // 2, cy - height)
        elif position == Position.TOP_RIGHT:
            return (cx, cy), (cx + width, cy - height)
        elif position == Position.CENTER_LEFT:
            return (cx - width, cy - height // 2), (cx, cy + height // 2)
        elif position == Position.CENTER or position == Position.CENTER_OF_MASS:
            return (
                (cx - width // 2, cy - height // 2),
                (cx + width // 2, cy + height // 2),
            )
        elif position == Position.CENTER_RIGHT:
            return (cx, cy - height // 2), (cx + width, cy + height // 2)
        elif position == Position.BOTTOM_LEFT:
            return (cx - width, cy), (cx, cy + height)
        elif position == Position.BOTTOM_CENTER:
            return (cx - width // 2, cy), (cx + width // 2, cy + height)
        elif position == Position.BOTTOM_RIGHT:
            return (cx, cy), (cx + width, cy + height)
        raise ValueError(f"Unsupported position: {position}")

    @staticmethod
    def _validate_custom_values(
        custom_values: npt.NDArray[np.float64] | list[float] | None,
        detections: Detections,
    ) -> None:
        if custom_values is None:
            if detections.confidence is None:
                raise ValueError(
                    "The provided detections do not contain confidence values. "
                    "Please provide `custom_values` or ensure that the detections "
                    "contain confidence values (e.g. by using a different model)."
                )

        else:
            if not isinstance(custom_values, (np.ndarray, list)):
                raise TypeError(
                    "custom_values must be either a numpy array or a list of floats."
                )

            if len(custom_values) != len(detections):
                raise ValueError(
                    "The length of custom_values must match the number of detections."
                )

            if not all(0 <= value <= 1 for value in custom_values):
                raise ValueError("All values in custom_values must be between 0 and 1.")


class CropAnnotator(BaseAnnotator):
    """A class for drawing scaled up crops of detections on the scene."""

    def __init__(
        self,
        position: Position = Position.TOP_CENTER,
        scale_factor: float = 2.0,
        border_color: Color | ColorPalette | str = ColorPalette.DEFAULT,
        border_thickness: int = 2,
        border_color_lookup: ColorLookup = ColorLookup.CLASS,
    ):
        """
        Args:
            position: The anchor position for placing the cropped and scaled
                part of the detection in the scene.
            scale_factor: The factor by which to scale the cropped image part. A
                factor of 2, for example, would double the size of the cropped area,
                allowing for a closer view of the detection.
            border_color: The color or color palette to
                use for annotating border around the cropped area.
            border_thickness: The thickness of the border around the cropped area.
            border_color_lookup: Strategy for mapping colors to
                annotations. Options are `INDEX`, `CLASS`, `TRACK`.
        """
        self.position: Position = position
        self.scale_factor: float = scale_factor
        self.border_color: Color | ColorPalette = _normalize_color_input(border_color)
        self.border_thickness: int = border_thickness
        self.border_color_lookup: ColorLookup = border_color_lookup

    @ensure_cv2_image_for_class_method
    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        custom_color_lookup: npt.NDArray[np.int_] | None = None,
    ) -> ImageType:
        """Annotates the provided scene with scaled and cropped parts of the image based
        on the provided detections. Each detection is cropped from the original scene
        and scaled according to the annotator's scale factor before being placed back
        onto the scene at the specified position.

        Args:
            scene: The image where cropped detection will be placed.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.
            custom_color_lookup: Custom color lookup array.
                Allows to override the default color mapping strategy.

        Returns:
            The annotated image.

        Note:
            Detections whose bounding boxes extend partially outside `scene` are
            clipped to scene bounds before cropping. Detections fully outside the
            scene collapse to zero area after clipping and are skipped without
            raising an error.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> crop_annotator = sv.CropAnnotator()
            >>> annotated_frame = crop_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![crop-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/crop-annotator-example.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        ordered = _order_box_corners(detections)
        image_height, image_width = scene.shape[:2]
        clipped_xyxy: npt.NDArray[np.int32] = clip_boxes(
            xyxy=ordered.xyxy,
            resolution_wh=(image_width, image_height),
        ).astype(np.int32)
        # Cropping still needs ordered corners even when placement uses a custom anchor.
        if not _has_custom_anchors(detections):
            detections = ordered
        anchors: npt.NDArray[np.int32] = detections.get_anchors_coordinates(
            anchor=self.position
        ).astype(np.int32)
        # Snapshot before the loop so later crops are taken from the original image,
        # not a scene already annotated by earlier iterations (overlapping-box case).
        # Copying only the crops is cheaper unless together they are large.
        box_sizes = np.maximum(clipped_xyxy[:, 2:] - clipped_xyxy[:, :2], 0)
        crops_area = int(np.prod(box_sizes, axis=1, dtype=np.int64).sum())
        copy_crops = 2 * crops_area < image_height * image_width
        source_scene = None if copy_crops else scene.copy()
        crops = (
            {
                idx: crop_image(image=scene, xyxy=clipped_xyxy[idx]).copy()
                for idx in np.flatnonzero(box_sizes.all(axis=1)).tolist()
            }
            if copy_crops
            else {}
        )

        for idx, (xyxy, anchor) in enumerate(zip(clipped_xyxy, anchors)):
            crop_x1, crop_y1, crop_x2, crop_y2 = xyxy
            if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
                continue
            crop = (
                crops[idx]
                if source_scene is None
                else crop_image(image=source_scene, xyxy=xyxy)
            )
            resized_crop = scale_image(image=crop, scale_factor=self.scale_factor)
            crop_wh = resized_crop.shape[1], resized_crop.shape[0]
            (x1, y1), (x2, y2) = self.calculate_crop_coordinates(
                anchor=anchor, crop_wh=crop_wh, position=self.position
            )
            scene = _overlay_image(image=scene, overlay=resized_crop, anchor=(x1, y1))
            color = _resolve_annotator_color(
                color=self.border_color,
                detections=detections,
                detection_idx=idx,
                color_lookup=self.border_color_lookup,
                custom_color_lookup=custom_color_lookup,
            )
            border_color: tuple[int, ...] = color.as_bgr()
            if _is_bgra(scene):
                border_color = (*border_color, 255)
            cv2.rectangle(
                img=scene,
                pt1=(x1, y1),
                pt2=(x2, y2),
                color=border_color,
                thickness=self.border_thickness,
            )
            coverage = _annotation_coverage_for(scene)
            if coverage is not None:
                cv2.rectangle(coverage, (x1, y1), (x2, y2), 255, self.border_thickness)

        return scene

    @staticmethod
    def calculate_crop_coordinates(
        anchor: tuple[int, int], crop_wh: tuple[int, int], position: Position
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Compute the crop coordinates for a given anchor position."""
        anchor_x, anchor_y = anchor
        width, height = crop_wh

        if position == Position.TOP_LEFT:
            return (anchor_x - width, anchor_y - height), (anchor_x, anchor_y)
        elif position == Position.TOP_CENTER:
            return (
                (anchor_x - width // 2, anchor_y - height),
                (anchor_x + width // 2, anchor_y),
            )
        elif position == Position.TOP_RIGHT:
            return (anchor_x, anchor_y - height), (anchor_x + width, anchor_y)
        elif position == Position.CENTER_LEFT:
            return (
                (anchor_x - width, anchor_y - height // 2),
                (anchor_x, anchor_y + height // 2),
            )
        elif position == Position.CENTER or position == Position.CENTER_OF_MASS:
            return (
                (anchor_x - width // 2, anchor_y - height // 2),
                (anchor_x + width // 2, anchor_y + height // 2),
            )
        elif position == Position.CENTER_RIGHT:
            return (
                (anchor_x, anchor_y - height // 2),
                (anchor_x + width, anchor_y + height // 2),
            )
        elif position == Position.BOTTOM_LEFT:
            return (anchor_x - width, anchor_y), (anchor_x, anchor_y + height)
        elif position == Position.BOTTOM_CENTER:
            return (
                (anchor_x - width // 2, anchor_y),
                (anchor_x + width // 2, anchor_y + height),
            )
        elif position == Position.BOTTOM_RIGHT:
            return (anchor_x, anchor_y), (anchor_x + width, anchor_y + height)
        raise ValueError(f"Unsupported position: {position}")


class BackgroundOverlayAnnotator(BaseAnnotator):
    """A class for drawing a colored overlay on the background of an image outside the
    region of detections.

    If masks are provided, the background is colored outside the masks. If masks are not
    provided, the background is colored outside the bounding boxes.

    You can use the `force_box` parameter to force the annotator to use bounding boxes.

    To apply another mask-based annotator to the background, pass it the result of
    :meth:`~supervision.detection.core.Detections.complement`.

    !!! warning

    This annotator uses
    :class:`~supervision.detection.core.Detections`.mask.
    """

    def __init__(
        self,
        color: Color = Color.BLACK,
        opacity: float = 0.5,
        force_box: bool = False,
    ):
        """
        Args:
            color: The color to use for annotating detections.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            force_box: If `True`, forces the annotator to use bounding boxes when
                masks are provided in the supplied
                :class:`~supervision.detection.core.Detections`.
        """
        self.color: Color = color
        self.opacity = opacity
        self.force_box = force_box

    @_ensure_cv2_image_for_numpy_writes
    def annotate(self, scene: ImageType, detections: Detections) -> ImageType:
        """Applies a colored overlay to the scene outside of the detected regions.

        Args:
            scene: The image where masks will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`.
            detections: Object detections to annotate.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray`
                or `PIL.Image.Image`)

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[20, 20, 80, 80]]),
            ...     class_id=np.array([0])
            ... )
            >>> background_overlay_annotator = sv.BackgroundOverlayAnnotator()
            >>> annotated_frame = background_overlay_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections=detections
            ... )

            ```

        ![background-overlay-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/background-color-annotator-example-purple.png)
        """
        detections = _order_box_corners(detections)
        if not isinstance(scene, np.ndarray):
            return scene
        coverage = _annotation_coverage_for(scene)
        painted = scene == self.color.b if coverage is not None else None
        # OpenCV's `addWeighted` can only write into a C-ordered overlay, so use C
        # order with OpenCV even for a transposed or Fortran-ordered scene. The NumPy
        # backend blends faster when the overlay keeps the scene's own layout.
        mask_order: Literal["C", "K"] = "C" if cv2._IS_CV2_AVAILABLE else "K"
        colored_mask = np.full_like(
            scene,
            _color_for_canvas(self.color.as_bgr(), scene),
            dtype=np.uint8,
            order=mask_order,
        )

        if _is_bgra(scene):
            alpha = _opacity_alpha(scene.shape[:2], self.opacity)
            colored_mask = _composite_over_bgra(scene, colored_mask[..., :3], alpha)
        else:
            cv2.addWeighted(
                scene, 1 - self.opacity, colored_mask, self.opacity, 0, dst=colored_mask
            )

        if detections.mask is None or self.force_box:
            image_height, image_width = scene.shape[:2]
            clipped_xyxy: npt.NDArray[np.int32] = clip_boxes(
                xyxy=detections.xyxy,
                resolution_wh=(image_width, image_height),
            ).astype(np.int32)
            for x1, y1, x2, y2 in clipped_xyxy:
                colored_mask[y1:y2, x1:x2] = scene[y1:y2, x1:x2]
                if painted is not None:
                    painted[y1:y2, x1:x2] = False
        else:
            for mask in detections.mask:
                mask_bool = np.asarray(mask, dtype=bool)
                colored_mask[mask_bool] = scene[mask_bool]
                if painted is not None:
                    painted[mask_bool] = False

        np.copyto(scene, colored_mask)
        if coverage is not None and painted is not None:
            _mark_annotation_coverage(coverage, painted, self.opacity)
        return scene


class ComparisonAnnotator:
    """Highlights the differences between two sets of detections.

    Useful for comparing results from two different models, or the difference between a
    ground truth and a prediction.

    If present, uses the oriented bounding box data, with corners of shape `(N, 4, 2)`
    or `(N, 8)`. Otherwise, if present, uses a mask. Otherwise, uses the bounding box
    data.
    """

    # Not a BaseAnnotator subclass — duck-typing callers can still check requires_mask
    requires_mask: ClassVar[bool] = False

    def __init__(
        self,
        color_1: Color = Color.RED,
        color_2: Color = Color.GREEN,
        color_overlap: Color = Color.BLUE,
        *,
        opacity: float = 0.75,
        label_1: str = "",
        label_2: str = "",
        label_overlap: str = "",
        label_scale: float = 1.0,
    ):
        """
        Args:
            color_1: Color of areas only present in the first set of
                detections.
            color_2: Color of areas only present in the second set of
                detections.
            color_overlap: Color of areas present in both sets of detections.
            opacity: Opacity of the overlay mask. Must be between `0` and `1`.
            label_1: Label for the first set of detections.
            label_2: Label for the second set of detections.
            label_overlap: Label for areas present in both sets of detections.
            label_scale: Controls how large the labels are.
        """
        self.color_1 = color_1
        self.color_2 = color_2
        self.color_overlap = color_overlap

        self.opacity = opacity
        self.label_1 = label_1
        self.label_2 = label_2
        self.label_overlap = label_overlap
        self.label_scale = label_scale
        self.text_thickness = int(self.label_scale + 1.2)

    @ensure_cv2_image_for_class_method
    def annotate(
        self, scene: ImageType, detections_1: Detections, detections_2: Detections
    ) -> ImageType:
        """Highlights the differences between two sets of detections.

        Args:
            scene: The image where detections will be drawn.
                `ImageType` is a flexible type, accepting either `numpy.ndarray`
                or `PIL.Image.Image`. Grayscale arrays may have shape `(H, W)`
                or `(H, W, 1)`; regions are blended with the first (blue) channel
                of their color, as OpenCV draws boxes and polygons.
            detections_1: The first set of detections or predictions.
            detections_2: The second set of detections to compare or
                ground truth.

        Returns:
            The annotated image.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> image = np.zeros((100, 100, 3), dtype=np.uint8)
            >>> detections_1 = sv.Detections(
            ...     xyxy=np.array([[10, 10, 50, 50]]),
            ...     class_id=np.array([0]),
            ... )
            >>> detections_2 = sv.Detections(
            ...     xyxy=np.array([[40, 40, 90, 90]]),
            ...     class_id=np.array([0]),
            ... )
            >>> comparison_annotator = sv.ComparisonAnnotator()
            >>> annotated_frame = comparison_annotator.annotate(
            ...     scene=image.copy(),
            ...     detections_1=detections_1,
            ...     detections_2=detections_2
            ... )

            ```

        ![comparison-annotator-example](https://media.roboflow.com/
        supervision-annotator-examples/comparison-annotator-example.png)
        """
        if not isinstance(scene, np.ndarray):
            return scene
        if detections_1.is_empty() and detections_2.is_empty():
            # Nothing to compare, but the legend stays, so it does not drop out of
            # video frames where neither set has a detection.
            self._draw_labels(scene)
            return scene

        use_obb = self._use_obb(detections_1, detections_2)
        use_mask = self._use_mask(detections_1, detections_2)

        if use_obb:
            mask_1 = self._mask_from_obb(scene, detections_1)
            mask_2 = self._mask_from_obb(scene, detections_2)

        elif use_mask:
            mask_1 = self._mask_from_mask(scene, detections_1)
            mask_2 = self._mask_from_mask(scene, detections_2)

        else:
            mask_1 = self._mask_from_xyxy(scene, detections_1)
            mask_2 = self._mask_from_xyxy(scene, detections_2)

        mask_overlap = mask_1 & mask_2
        mask_1 = mask_1 & ~mask_overlap
        mask_2 = mask_2 & ~mask_overlap

        color_layer = np.zeros_like(scene, dtype=np.uint8)
        color_layer[mask_overlap] = _color_for_canvas(
            self.color_overlap.as_bgr(), scene
        )
        color_layer[mask_1] = _color_for_canvas(self.color_1.as_bgr(), scene)
        color_layer[mask_2] = _color_for_canvas(self.color_2.as_bgr(), scene)

        coverage = _annotation_coverage_for(scene)
        if coverage is not None:
            union = mask_overlap | mask_1 | mask_2
            _mark_annotation_coverage(
                coverage, union & _gray_plane(color_layer == scene), self.opacity
            )

        if _is_bgra(scene):
            union = mask_overlap | mask_1 | mask_2
            alpha = _opacity_alpha(scene.shape[:2], self.opacity, where=union)
            blended = _composite_over_bgra(scene, color_layer[..., :3], alpha)
            # Match the original integer truncation for fully opaque scenes.
            opaque = union & (scene[..., 3] == 255)
            blended[opaque, :3] = (1 - self.opacity) * scene[
                opaque, :3
            ] + self.opacity * color_layer[opaque, :3]
            scene[:] = blended
        else:
            scene[mask_overlap] = (1 - self.opacity) * scene[
                mask_overlap
            ] + self.opacity * color_layer[mask_overlap]
            scene[mask_1] = (1 - self.opacity) * scene[
                mask_1
            ] + self.opacity * color_layer[mask_1]
            scene[mask_2] = (1 - self.opacity) * scene[
                mask_2
            ] + self.opacity * color_layer[mask_2]

        self._draw_labels(scene)

        return scene

    @staticmethod
    def _use_obb(detections_1: Detections, detections_2: Detections) -> bool:
        assert not detections_1.is_empty() or not detections_2.is_empty()
        is_obb_1 = ORIENTED_BOX_COORDINATES in detections_1.data
        is_obb_2 = ORIENTED_BOX_COORDINATES in detections_2.data
        # Draw oriented boxes when every non-empty set has them; empty sets don't count.
        return (
            # Both sets non-empty: each must carry oriented boxes.
            (is_obb_1 and is_obb_2)
            # Second set empty: the first alone decides.
            or (is_obb_1 and detections_2.is_empty())
            # First set empty: the second alone decides.
            or (detections_1.is_empty() and is_obb_2)
        )

    @staticmethod
    def _use_mask(detections_1: Detections, detections_2: Detections) -> bool:
        assert not detections_1.is_empty() or not detections_2.is_empty()
        is_mask_1 = detections_1.mask is not None
        is_mask_2 = detections_2.mask is not None
        # Draw masks when every non-empty set has them; empty sets don't count.
        return (
            # Both sets non-empty: each must carry masks.
            (is_mask_1 and is_mask_2)
            # Second set empty: the first alone decides.
            or (is_mask_1 and detections_2.is_empty())
            # First set empty: the second alone decides.
            or (detections_1.is_empty() and is_mask_2)
        )

    @staticmethod
    def _mask_from_xyxy(
        scene: npt.NDArray[np.uint8], detections: Detections
    ) -> npt.NDArray[np.bool_]:
        mask = np.zeros(scene.shape[:2], dtype=np.bool_)
        if detections.is_empty():
            return mask

        resolution_wh = scene.shape[1], scene.shape[0]
        polygons = xyxy_to_polygons(detections.xyxy)

        for polygon in polygons:
            polygon_mask = polygon_to_mask(polygon, resolution_wh=resolution_wh)
            mask |= polygon_mask.astype(np.bool_)
        return mask

    @staticmethod
    def _mask_from_obb(
        scene: npt.NDArray[np.uint8], detections: Detections
    ) -> npt.NDArray[np.bool_]:
        """Rasterize the union of oriented polygons in either corner layout."""
        mask = np.zeros(scene.shape[:2], dtype=np.bool_)
        if detections.is_empty():
            return mask

        resolution_wh = scene.shape[1], scene.shape[0]

        for polygon in detections.data[ORIENTED_BOX_COORDINATES]:
            # Convert one row at a time so mixed polygon dtypes stay independent.
            corners = np.asarray(polygon)
            if corners.shape == (8,):
                corners = corners.reshape(4, 2)
            polygon_mask = polygon_to_mask(corners, resolution_wh=resolution_wh)
            mask |= polygon_mask.astype(np.bool_)
        return mask

    @staticmethod
    def _mask_from_mask(
        scene: npt.NDArray[np.uint8], detections: Detections
    ) -> npt.NDArray[np.bool_]:
        """Return the union of detection masks without materializing CompactMask."""
        if detections.is_empty():
            return np.zeros(scene.shape[:2], dtype=np.bool_)
        assert detections.mask is not None

        if isinstance(detections.mask, CompactMask):
            mask = np.zeros(scene.shape[:2], dtype=np.bool_)
            scene_height, scene_width = scene.shape[:2]
            # Decode each CompactMask crop so this union never allocates (N, H, W).
            for detection_idx, (x1, y1) in enumerate(detections.mask.offsets):
                crop = detections.mask.crop(detection_idx)
                crop_height, crop_width = crop.shape
                x1_int, y1_int = int(x1), int(y1)
                x2 = min(x1_int + crop_width, scene_width)
                y2 = min(y1_int + crop_height, scene_height)
                if x2 > x1_int and y2 > y1_int:
                    mask[y1_int:y2, x1_int:x2] |= crop[: y2 - y1_int, : x2 - x1_int]
            return mask

        return cast(npt.NDArray[np.bool_], np.any(detections.mask, axis=0))

    def _draw_labels(self, scene: npt.NDArray[np.uint8]) -> None:
        """Draw the labels, explaining what each color represents, with automatically
        computed positions.

        Args:
            scene: The image where the labels will be drawn.
        """
        margin = int(50 * self.label_scale)
        gap = int(40 * self.label_scale)
        y0 = int(50 * self.label_scale)
        height = int(50 * self.label_scale)

        marker_size = int(20 * self.label_scale)
        padding = int(10 * self.label_scale)
        text_box_corner_radius = int(10 * self.label_scale)
        marker_corner_radius = int(4 * self.label_scale)
        text_scale = self.label_scale

        label_color_pairs = [
            (self.label_1, self.color_1),
            (self.label_2, self.color_2),
            (self.label_overlap, self.color_overlap),
        ]

        x0 = margin
        for text, color in label_color_pairs:
            if not text:
                continue

            (text_w, _) = cv2.getTextSize(
                text=text,
                fontFace=CV2_FONT,
                fontScale=self.label_scale,
                thickness=self.text_thickness,
            )[0]

            width = text_w + marker_size + padding * 4
            center_x = x0 + width // 2
            center_y = y0 + height // 2

            draw_rounded_rectangle(
                scene=scene,
                rect=Rect(x=x0, y=y0, width=width, height=height),
                color=Color.WHITE,
                border_radius=text_box_corner_radius,
            )

            draw_rounded_rectangle(
                scene=scene,
                rect=Rect(
                    x=x0 + padding,
                    y=center_y - marker_size / 2,
                    width=marker_size,
                    height=marker_size,
                ),
                color=color,
                border_radius=marker_corner_radius,
            )

            draw_text(
                scene,
                text,
                text_anchor=Point(x=center_x + marker_size, y=center_y),
                text_scale=text_scale,
                text_thickness=self.text_thickness,
            )

            x0 += width + gap
