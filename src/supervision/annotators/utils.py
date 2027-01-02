import re
import string
import textwrap
from collections.abc import Iterator
from enum import Enum
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from deprecate import deprecated, void

from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.core import Detections
from supervision.detection.zones._track_ids import _integral_keys
from supervision.draw.color import Color, ColorPalette
from supervision.geometry.core import Position
from supervision.utils.internal import (
    _DEPRECATION_TEMPLATE_KEYWORD,
    _DEPRECATION_WARNING_STREAM,
)

PENDING_TRACK_COLOR = Color.GREY
PENDING_TRACK_ID = -1

#: Warning text for the deprecated detection color helpers. It names the supported
#: annotator options rather than the private helpers the decorators forward to.
_DETECTION_COLOR_HELPER_DEPRECATION = (
    "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be removed in "
    "`%(remove_in)s`. Pass a `sv.ColorPalette` as `color` together with "
    "`color_lookup` to the annotators instead."
)
#: Warning text for the deprecated palette lookup helper, whose direct public
#: replacement is :meth:`~supervision.draw.color.ColorPalette.by_idx`.
_PALETTE_COLOR_HELPER_DEPRECATION = (
    "`%(source_name)s` is deprecated in `%(deprecated_in)s` and will be removed in "
    "`%(remove_in)s`. Use `sv.ColorPalette.by_idx` instead, or pass a "
    "`sv.ColorPalette` as `color` together with `color_lookup` to the annotators."
)


class ColorLookup(Enum):
    """Enumeration class to define strategies for mapping colors to annotations.

    This enum supports four different lookup strategies:
        - `INDEX`: Colors are determined by the index of the detection within the scene.
        - `CLASS`: Colors are determined by the class label of the detected object.
        - `TRACK`: Colors are determined by the tracking identifier of the object.
        - `KEYPOINT`: Colors are determined by the keypoint index within each skeleton.
            Only valid for keypoint annotators.
    """

    INDEX = "index"
    CLASS = "class"
    TRACK = "track"
    KEYPOINT = "keypoint"

    @classmethod
    def list(cls) -> list[str]:
        return list(map(lambda c: c.value, cls))


def _resolve_color_idx(
    instance_idx: int,
    color_lookup: ColorLookup,
    count: int,
    class_id: npt.NDArray[np.generic] | None = None,
    tracker_id: npt.NDArray[np.generic] | None = None,
    keypoint_idx: int | None = None,
) -> int:
    """Resolve a palette index from raw field arrays.

    Low-level helper used by both detection and keypoint annotators.

    Args:
        instance_idx: Index of the current detection or skeleton.
        color_lookup: Strategy for mapping colors.
        count: Total number of detections or skeletons.
        class_id: Per-instance class IDs, required for ``CLASS``.
        tracker_id: Per-instance tracker IDs, required for ``TRACK``.
        keypoint_idx: Index of a keypoint within a skeleton, required for
            ``KEYPOINT``.

    Returns:
        An integer index suitable for
        :meth:`~supervision.draw.color.ColorPalette.by_idx`.

    Raises:
        ValueError: If ``instance_idx`` is out of bounds for the given ``count``.
        ValueError: If ``color_lookup`` is ``CLASS`` and ``class_id`` is ``None``.
        ValueError: If ``color_lookup`` is ``TRACK`` and ``tracker_id`` is ``None``.
        ValueError: If ``color_lookup`` is ``KEYPOINT`` and ``keypoint_idx`` is
            ``None``.
        ValueError: If ``color_lookup`` is an unsupported strategy.
    """
    if instance_idx >= count:
        raise ValueError(
            f"Instance index {instance_idx} is out of bounds for length {count}"
        )

    if color_lookup == ColorLookup.INDEX:
        return instance_idx
    elif color_lookup == ColorLookup.CLASS:
        if class_id is None:
            raise ValueError(
                "Could not resolve color by class because class_id is not available. "
                "Try setting color_lookup to sv.ColorLookup.INDEX."
            )
        return int(class_id[instance_idx])
    elif color_lookup == ColorLookup.TRACK:
        if tracker_id is None:
            raise ValueError(
                "Could not resolve color by track because tracker_id is not available. "
                "Make sure tracker_id is set on the input object."
            )
        return int(tracker_id[instance_idx])
    elif color_lookup == ColorLookup.KEYPOINT:
        if keypoint_idx is None:
            raise ValueError(
                "ColorLookup.KEYPOINT is only valid for keypoint annotators."
            )
        return keypoint_idx
    raise ValueError(f"Unsupported color lookup strategy: {color_lookup}")


def _resolve_detection_color_idx(
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | npt.NDArray[np.int_] = ColorLookup.CLASS,
) -> int:
    """Resolve a palette index for a single detection.

    Args:
        detections: The :class:`~supervision.detection.core.Detections` being
            annotated.
        detection_idx: Index of the current detection.
        color_lookup: Strategy for mapping colors. Also accepts a custom
            ``np.ndarray`` of integer indices.

    Returns:
        An integer index suitable for
        :meth:`~supervision.draw.color.ColorPalette.by_idx`.

    Raises:
        ValueError: If class colors are requested without detection class IDs.
        ValueError: If tracking colors are requested without detection tracker IDs.
        ValueError: If ``color_lookup`` is ``KEYPOINT``, which only keypoint
            annotators support.
    """
    if detection_idx >= len(detections):
        raise ValueError(
            f"Detection index {detection_idx} "
            f"is out of bounds for detections of length {len(detections)}"
        )

    if isinstance(color_lookup, np.ndarray):
        if len(color_lookup) != len(detections):
            raise ValueError(
                f"Length of color lookup {len(color_lookup)} "
                f"does not match length of detections {len(detections)}"
            )
        return int(color_lookup[detection_idx])

    # KEYPOINT shares the enum with the detection lookups but has no meaning for a
    # detection, so name the lookups this family does support.
    if color_lookup == ColorLookup.KEYPOINT:
        raise ValueError(
            "ColorLookup.KEYPOINT is only valid for keypoint annotators; "
            "supported lookups for detection annotators: INDEX, CLASS, TRACK."
        )

    # Detection-specific hints live here: the shared resolver also serves keypoint
    # annotators, for which suggesting a tracker or a TRACK lookup would be wrong.
    if color_lookup == ColorLookup.CLASS and detections.class_id is None:
        raise ValueError(
            "Could not resolve color by class because "
            "Detections do not have class_id. If using an annotator, "
            "try setting color_lookup to sv.ColorLookup.INDEX or "
            "sv.ColorLookup.TRACK."
        )

    if color_lookup == ColorLookup.TRACK and detections.tracker_id is None:
        raise ValueError(
            "Could not resolve color by track because "
            "Detections do not have tracker_id. Did you run a tracker's "
            "update(...) method (e.g. ByteTrackTracker) before annotating?"
        )

    return _resolve_color_idx(
        instance_idx=detection_idx,
        color_lookup=color_lookup,
        count=len(detections),
        class_id=detections.class_id,
        tracker_id=detections.tracker_id,
    )


@deprecated(  # type: ignore[untyped-decorator]
    target=_resolve_detection_color_idx,
    deprecated_in="0.32.0",
    remove_in="0.35.0",
    stream=_DEPRECATION_WARNING_STREAM,
    **{_DEPRECATION_TEMPLATE_KEYWORD: _DETECTION_COLOR_HELPER_DEPRECATION},
)
def resolve_color_idx(
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | npt.NDArray[np.int_] = ColorLookup.CLASS,
) -> int:
    """Deprecated: resolve the palette index used to color a single detection."""
    return void(detections, detection_idx, color_lookup)  # type: ignore[no-any-return]


def resolve_text_background_xyxy(
    center_coordinates: tuple[int, int],
    text_wh: tuple[int, int],
    position: Position,
) -> tuple[int, int, int, int]:
    """Compute the background box for text anchored at `position`."""
    center_x, center_y = center_coordinates
    text_w, text_h = text_wh

    if position == Position.TOP_LEFT:
        return center_x, center_y - text_h, center_x + text_w, center_y
    elif position == Position.TOP_RIGHT:
        return center_x - text_w, center_y - text_h, center_x, center_y
    elif position == Position.TOP_CENTER:
        return (
            center_x - text_w // 2,
            center_y - text_h,
            center_x + text_w // 2,
            center_y,
        )
    elif position == Position.CENTER or position == Position.CENTER_OF_MASS:
        return (
            center_x - text_w // 2,
            center_y - text_h // 2,
            center_x + text_w // 2,
            center_y + text_h // 2,
        )
    elif position == Position.BOTTOM_LEFT:
        return center_x, center_y, center_x + text_w, center_y + text_h
    elif position == Position.BOTTOM_RIGHT:
        return center_x - text_w, center_y, center_x, center_y + text_h
    elif position == Position.BOTTOM_CENTER:
        return (
            center_x - text_w // 2,
            center_y,
            center_x + text_w // 2,
            center_y + text_h,
        )
    elif position == Position.CENTER_LEFT:
        return (
            center_x - text_w,
            center_y - text_h // 2,
            center_x,
            center_y + text_h // 2,
        )
    elif position == Position.CENTER_RIGHT:
        return (
            center_x,
            center_y - text_h // 2,
            center_x + text_w,
            center_y + text_h // 2,
        )
    raise ValueError(f"Unsupported position: {position}")


def _get_color_by_index(color: Color | ColorPalette, idx: int) -> Color:
    """Resolve a color-like object to a concrete :class:`~supervision.draw.color.Color`
    for an index."""
    color_like = cast(Any, color)
    # Accept ColorPalette-like objects without depending on their exact concrete class.
    if callable(getattr(color_like, "by_idx", None)):
        color_like = color_like.by_idx(idx)
    if isinstance(color_like, Color):
        return color_like
    return Color(
        r=int(color_like.r),
        g=int(color_like.g),
        b=int(color_like.b),
        a=int(getattr(color_like, "a", 255)),
    )


@deprecated(  # type: ignore[untyped-decorator]
    target=_get_color_by_index,
    deprecated_in="0.32.0",
    remove_in="0.35.0",
    stream=_DEPRECATION_WARNING_STREAM,
    **{_DEPRECATION_TEMPLATE_KEYWORD: _PALETTE_COLOR_HELPER_DEPRECATION},
)
def get_color_by_index(color: Color | ColorPalette, idx: int) -> Color:
    """Deprecated: pick the color drawn for a palette index."""
    return void(color, idx)  # type: ignore[no-any-return]


def _resolve_detection_color(
    color: Color | ColorPalette,
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | npt.NDArray[np.int_] = ColorLookup.CLASS,
    *,
    grey_pending_track: bool = True,
) -> Color:
    """Resolve the color for a single detection.

    Args:
        color: A single color or a palette to pick from.
        detections: The :class:`~supervision.detection.core.Detections` being
            annotated.
        detection_idx: Index of the current detection.
        color_lookup: Strategy for mapping colors. Also accepts a custom
            ``np.ndarray`` of integer indices.
        grey_pending_track: Draw a pending track (``tracker_id == -1``) in
            ``PENDING_TRACK_COLOR`` under ``ColorLookup.TRACK``. Colors drawn on
            top of that fill, such as label text and outlines, pass `False` to
            retain their configured colors. Empty palettes still use grey.

    Returns:
        The resolved :class:`~supervision.draw.color.Color`.
    """
    idx = _resolve_detection_color_idx(
        detections=detections,
        detection_idx=detection_idx,
        color_lookup=color_lookup,
    )
    # Draw a pending track in grey instead of looking its color up in the palette.
    if (
        # A TRACK strategy; custom arrays are excluded first, as `==` is element-wise.
        isinstance(color_lookup, ColorLookup)
        and color_lookup == ColorLookup.TRACK
        # The detection's track id is the marker of a track not yet confirmed.
        and idx == PENDING_TRACK_ID
        # Grey when this layer asks for it or the palette has no color to retain.
        and (
            # The default; layers drawn over that fill pass False to keep their colors.
            grey_pending_track
            # Empty palette: nothing to keep; the isinstance check guards `.colors`.
            or (isinstance(color, ColorPalette) and not color.colors)
        )
    ):
        return PENDING_TRACK_COLOR
    return _get_color_by_index(color=color, idx=idx)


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
    """Deprecated: resolve the color used to draw a single detection."""
    return void(color, detections, detection_idx, color_lookup)  # type: ignore[no-any-return]


def _resolve_annotator_color(
    color: Color | ColorPalette,
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | npt.NDArray[np.int_],
    custom_color_lookup: ColorLookup | npt.NDArray[np.int_] | None,
    *,
    grey_pending_track: bool = True,
) -> Color:
    """Resolve a detection's color, letting a per-call lookup override the default.

    Every annotator accepts an optional `custom_color_lookup` on `annotate()` that
    takes precedence over the lookup it was constructed with. Holding that precedence
    rule here gives it one definition instead of restating the same conditional at
    each of the annotators' color-resolution call sites.

    Args:
        color: The annotator's color or palette.
        detections: The detections being annotated.
        detection_idx: Index of the detection whose color to resolve.
        color_lookup: The lookup the annotator was constructed with, used when
            `custom_color_lookup` is `None`.
        custom_color_lookup: Per-call lookup override, or `None` to keep
            `color_lookup`.
        grey_pending_track: Draw a pending track in ``PENDING_TRACK_COLOR``, as
            :func:`~supervision.annotators.utils._resolve_detection_color` does.

    Returns:
        The resolved color for `detection_idx`.
    """
    return _resolve_detection_color(
        color=color,
        detections=detections,
        detection_idx=detection_idx,
        color_lookup=color_lookup
        if custom_color_lookup is None
        else custom_color_lookup,
        grey_pending_track=grey_pending_track,
    )


def _iter_resolved_colors(
    detections: Detections,
    color: Color | ColorPalette,
    color_lookup: ColorLookup | npt.NDArray[np.int_],
    custom_color_lookup: ColorLookup | npt.NDArray[np.int_] | None,
) -> Iterator[tuple[int, Color]]:
    """Iterate detections paired with the color each should be drawn in.

    Annotators that draw one shape per detection all open with the same loop: walk
    `range(len(detections))` and resolve that index's color. Yielding both together
    keeps the color-precedence arguments, which do not vary across iterations, at the
    loop header instead of restating them inside every iteration.

    Args:
        detections: The detections being annotated.
        color: The annotator's color or palette.
        color_lookup: The lookup the annotator was constructed with, used when
            `custom_color_lookup` is `None`.
        custom_color_lookup: Per-call lookup override, or `None` to keep
            `color_lookup`.

    Yields:
        Tuples of `(detection_idx, color)`, in detection order.
    """
    for detection_idx in range(len(detections)):
        yield (
            detection_idx,
            _resolve_annotator_color(
                color=color,
                detections=detections,
                detection_idx=detection_idx,
                color_lookup=color_lookup,
                custom_color_lookup=custom_color_lookup,
            ),
        )


def wrap_text(text: object, max_line_length: int | None = None) -> list[str]:
    """Wrap `text` to the specified maximum line length, respecting existing newlines.
    Falls back to str() if `text` is not already a string, so falsy values such as `0`
    are kept as text. `None` and empty text give a single empty line.

    The text is split into lines at the same line boundaries as `str.splitlines`,
    whether or not `max_line_length` is set. A single trailing line break therefore
    adds no empty line, while empty lines between other lines are kept.

    Args:
        text: The text (or object) to wrap.
        max_line_length: Maximum width for each wrapped line.

    Returns:
        Wrapped lines.
    """
    if text is None:
        return [""]

    if not isinstance(text, str):
        text = str(text)

    if not text:
        return [""]

    if max_line_length is None:
        return text.splitlines() or [""]

    if max_line_length <= 0:
        raise ValueError("max_line_length must be a positive integer")

    paragraphs = text.splitlines()
    all_lines: list[str] = []

    for paragraph in paragraphs:
        if paragraph == "":
            all_lines.append("")
            continue

        wrapped = textwrap.wrap(
            paragraph,
            width=max_line_length,
            break_long_words=True,
            replace_whitespace=False,
            drop_whitespace=True,
        )

        all_lines.extend(wrapped or [""])

    return all_lines or [""]


def _validate_labels(labels: list[str] | None, detections: Detections) -> None:
    """Validates that the number of provided labels matches the number of detections.

    Args:
        labels: A list of labels, one for each detection. Can
            be None.
        detections: The detections to be labeled.

    Raises:
        ValueError: If `labels` is not None and its length does not match the number
            of detections.
    """
    if labels is not None and len(labels) != len(detections):
        raise ValueError(
            f"The number of labels ({len(labels)}) does not match the "
            f"number of detections ({len(detections)}). Each detection "
            f"should have exactly 1 label."
        )


def get_labels_text(
    detections: Detections, custom_labels: list[str] | None
) -> list[str]:
    """Retrieves the text labels for the detections.

    If `custom_labels` are provided, they are used. Otherwise, the labels are
    extracted from the `detections` object, prioritizing the 'class_name' field,
    then the `class_id`, and finally using the detection index as a string.

    Args:
        detections: The detections to get labels for.
        custom_labels: An optional list of custom labels.

    Returns:
        A list of text labels for each detection.

    Raises:
        ValueError: If `class_name` or `class_id` is present but its length
            does not match the number of detections (e.g. `detections.data`
            was mutated directly, bypassing
            :class:`~supervision.detection.core.Detections` alignment checks).
    """
    if custom_labels is not None:
        return custom_labels

    if CLASS_NAME_DATA_FIELD in detections.data:
        class_names = detections.data[CLASS_NAME_DATA_FIELD]
        # `Detections.data` is normally kept aligned with `xyxy` by the
        # dataclass's own validation, but a caller can bypass it by mutating
        # `detections.data` directly. Fail loudly rather than silently
        # dropping or duplicating labels.
        if len(class_names) != len(detections):
            raise ValueError(
                f"'{CLASS_NAME_DATA_FIELD}' has {len(class_names)} entries "
                f"but detections has {len(detections)} - the two must stay "
                "aligned."
            )
        return [str(v) for v in class_names]
    if detections.class_id is not None:
        if len(detections.class_id) != len(detections):
            raise ValueError(
                f"'class_id' has {len(detections.class_id)} entries but "
                f"detections has {len(detections)} - the two must stay "
                "aligned."
            )
        return [str(v) for v in detections.class_id]
    return [str(i) for i in range(len(detections))]


def snap_boxes(
    xyxy: npt.NDArray[np.float32],
    resolution_wh: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """Shifts `label` bounding boxes into the frame, prioritizing the top/left edge.
    A box that fits the frame ends up fully contained within the given resolution.
    A box wider or taller than the frame stops at the left or top edge and overflows
    on the right or bottom. Unlike
    :func:`~supervision.detection.shapes.boxes.clip_boxes`, this function does not crop
    boxes. It moves them entirely if they exceed the frame boundaries.

    Args:
        xyxy: A numpy array of shape `(N, 4)` where each
            row corresponds to a bounding box in the format
            `(x_min, y_min, x_max, y_max)`.
        resolution_wh: A tuple `(width, height)`
            representing the resolution of the frame.

    Returns:
        A numpy array of shape `(N, 4)` with boxes shifted into frame.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.annotators.utils import snap_boxes
        >>> xyxy = np.array([
        ...     [-10, 10, 30, 50],     # Off left edge
        ...     [310, 200, 350, 250],  # Off right edge
        ...     [100, -20, 150, 30],   # Off top edge
        ...     [200, 220, 250, 270],  # Off bottom edge
        ...     [-20, 10, 350, 50],    # Wider than frame (370 vs 320)
        ...     [10, -20, 30, 260]     # Taller than frame (280 vs 240)
        ... ])
        >>> resolution_wh = (320, 240)
        >>> snapped_boxes = snap_boxes(xyxy=xyxy, resolution_wh=resolution_wh)
        >>> snapped_boxes
        array([[  0.,  10.,  40.,  50.],
               [280., 190., 320., 240.],
               [100.,   0., 150.,  50.],
               [200., 190., 250., 240.],
               [  0.,  10., 370.,  50.],
               [ 10.,   0.,  30., 280.]], dtype=float32)

        ```
    """
    result: npt.NDArray[np.float32] = np.array(xyxy, dtype=np.float32, copy=True)
    width, height = resolution_wh

    # X-axis (prioritize left edge)
    left_overflow = result[:, 0] < 0
    result[left_overflow, 0:3:2] -= result[left_overflow, 0:1]

    right_overflow = (~left_overflow) & (result[:, 2] > width)
    # A box wider than the frame stops at the left edge instead of crossing it.
    right_shift = np.maximum(
        width - result[right_overflow, 2], -result[right_overflow, 0]
    )
    result[right_overflow, 0:3:2] += right_shift[:, np.newaxis]

    # Y-axis (prioritize top edge)
    top_overflow = result[:, 1] < 0
    result[top_overflow, 1:4:2] -= result[top_overflow, 1:2]

    bottom_overflow = (~top_overflow) & (result[:, 3] > height)
    # A box taller than the frame stops at the top edge instead of crossing it.
    bottom_shift = np.maximum(
        height - result[bottom_overflow, 3], -result[bottom_overflow, 1]
    )
    result[bottom_overflow, 1:4:2] += bottom_shift[:, np.newaxis]

    return cast(npt.NDArray[np.float32], result.astype(np.float32, copy=False))


class Trace:
    def __init__(
        self,
        max_size: int | None = None,
        start_frame_id: int = 0,
        anchor: Position = Position.CENTER,
    ) -> None:
        self.current_frame_id = start_frame_id
        self.max_size = max_size
        self.anchor = anchor

        self.frame_id: npt.NDArray[np.int_] = np.array([], dtype=int)
        self.xy: npt.NDArray[np.float32] = np.empty((0, 2), dtype=np.float32)
        self.tracker_id: npt.NDArray[np.int64] = np.array([], dtype=np.int64)

    def put(self, detections: Detections) -> None:
        """Append a frame of detections to the trace history.

        A frame that detected nothing contributes no points but still advances
        the frame counter, keeping `max_size` a window over elapsed frames
        rather than over populated ones. An empty frame has no anchors and no
        `tracker_id`, so only frames that carry detections require one.

        Pruning runs on the next frame that does carry detections, measures
        the window from the advanced counter, and only fires once the distinct
        frames held in the history — counting the frame that triggers it —
        outnumber `max_size`. A track that had filled the window before a long
        gap therefore starts a fresh trail, while a track whose stored history
        stayed shorter than the window is still joined to its pre-gap points.

        History is normalised on the way in: anchor points are stored as
        `float32` and tracker ids are validated as `int64` keys via
        :func:`~supervision.detection.zones._track_ids._integral_keys` with
        negative IDs (integers and finite integral floats within the `int64`
        range) allowed. Only unmasked integers and finite integral floats
        within the `int64` range are accepted; all other values (such as
        `None`, `NaN`, non-finite, fractional, boolean, complex, masked,
        non-numeric, or out-of-range values) are skipped without raising,
        emitting cast warnings, or corrupting history. A frame whose tracker
        ids are all skipped advances the frame counter like an empty frame.
        """
        if len(detections) == 0:
            xy: npt.NDArray[np.float32] = np.empty((0, 2), dtype=np.float32)
            tracker_id: npt.NDArray[np.int64] = np.array([], dtype=np.int64)
        else:
            if detections.tracker_id is None:
                raise ValueError(
                    "Could not put detections into Trace because "
                    "Detections do not have tracker_id."
                )
            keys, usable = _integral_keys(
                detections.tracker_id, len(detections), allow_negative=True
            )
            # Extract anchors only when usable rows exist so history is untouched
            # if anchor lookup raises, while all-unusable frames act as empty.
            if usable.any():
                xy = np.asarray(
                    detections.get_anchors_coordinates(self.anchor), dtype=np.float32
                )[usable]
                tracker_id = keys[usable]
            else:
                xy = np.empty((0, 2), dtype=np.float32)
                tracker_id = np.array([], dtype=np.int64)

        frame_id: npt.NDArray[np.int_] = np.full(
            len(tracker_id), self.current_frame_id, dtype=int
        )
        self.frame_id = np.concatenate([self.frame_id, frame_id])
        self.xy = np.concatenate([self.xy, xy])
        self.tracker_id = np.concatenate([self.tracker_id, tracker_id])

        unique_frame_id = np.unique(self.frame_id)

        if self.max_size is not None and 0 < self.max_size < len(unique_frame_id):
            max_allowed_frame_id = self.current_frame_id - self.max_size + 1
            filtering_mask = self.frame_id >= max_allowed_frame_id
            self.frame_id = self.frame_id[filtering_mask]
            self.xy = self.xy[filtering_mask]
            self.tracker_id = self.tracker_id[filtering_mask]

        self.current_frame_id += 1

    def get(self, tracker_id: int) -> npt.NDArray[np.float32]:
        rows = np.flatnonzero(self.tracker_id == tracker_id)
        # One point per frame, the first one: two boxes sharing an id in a frame
        # are not two positions in time, so no line joins them.
        _, first = np.unique(self.frame_id[rows], return_index=True)
        xy: npt.NDArray[np.float32] = np.asarray(self.xy[rows[first]], dtype=np.float32)
        return xy

    def reset(self) -> None:
        """Restore the trace buffers to their initial empty state.

        Clears the accumulated `frame_id`, `xy`, and `tracker_id` history and rewinds
        `current_frame_id` to `0`, so the trace can be reused across independent streams
        without carrying over points from a previous run.
        """
        self.current_frame_id = 0
        self.frame_id = np.array([], dtype=int)
        self.xy = np.empty((0, 2), dtype=np.float32)
        self.tracker_id = np.array([], dtype=np.int64)


def _strip_hex(hex_color: str) -> str:
    """Strip whitespace without calling a `str` subclass override of `strip`.

    A value that is not a `str` goes through its own `strip`, so `None` still
    raises `AttributeError` as in 0.34.1.

    Examples:
        ```pycon
        >>> _strip_hex(" #FF00FF ")
        '#FF00FF'

        ```
    """
    try:
        return str.strip(hex_color)
    except TypeError:
        return hex_color.strip()


def hex_to_rgba(hex_color: str) -> tuple[int, int, int, int]:
    """Converts a hex color string (e.g. "#FF00FF" or "#FF00FF80") to an RGBA tuple.

    Args:
        hex_color: A 3-, 4-, 6- or 8-digit hex color string, with an optional
            leading "#". Surrounding whitespace in the stored text is ignored.

    Returns:
        RGBA values in range 0-255.

    Raises:
        ValueError: If the format is invalid.

    Examples:
        ```pycon
        >>> from supervision.annotators.utils import hex_to_rgba
        >>> hex_to_rgba("#FF00FF")
        (255, 0, 255, 255)
        >>> hex_to_rgba("#FF00FF80")
        (255, 0, 255, 128)
        >>> hex_to_rgba("#F0F8")
        (255, 0, 255, 136)

        ```
    """
    hex_color = _strip_hex(hex_color).removeprefix("#")
    if len(hex_color) in (3, 4):
        hex_color = "".join(digit * 2 for digit in hex_color)
    if len(hex_color) == 6:
        hex_color += "FF"  # default full opacity
    if len(hex_color) != 8:
        raise ValueError(f"Invalid hex color format: {hex_color}")
    if not all(digit in string.hexdigits for digit in hex_color):
        raise ValueError(f"Invalid hex digits in {hex_color}")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    a = int(hex_color[6:8], 16)
    return (r, g, b, a)


def rgba_to_hex(rgba: tuple[int, int, int, int]) -> str:
    """Converts an RGBA tuple (0-255 each) to a hex color string.

    Args:
        rgba: RGBA values in range 0-255.

    Returns:
        Hex color string in the format "#RRGGBBAA".

    Raises:
        ValueError: If `rgba` is not a 4-tuple.
        ValueError: If `rgba` contains values outside 0-255.

    Examples:
        ```pycon
        >>> from supervision.annotators.utils import rgba_to_hex
        >>> rgba_to_hex((255, 0, 255, 128))
        '#FF00FF80'

        ```
    """
    if len(rgba) != 4 or not all(0 <= c <= 255 for c in rgba):
        raise ValueError("RGBA must be a 4-tuple with values between 0-255.")
    return "#{:02X}{:02X}{:02X}{:02X}".format(*rgba)


def is_valid_hex(hex_color: str) -> bool:
    """Checks if a given string is a valid hex color.

    Args:
        hex_color: A hex color string with an optional leading "#". Supports
            6-digit (RGB) or 8-digit (RGBA) formats. Surrounding whitespace
            in the stored text is ignored.

    Returns:
        True if the string is a valid 6- or 8-digit hex color, otherwise False.

    Examples:
        ```pycon
        >>> from supervision.annotators.utils import is_valid_hex
        >>> is_valid_hex("#FF00FF")
        True
        >>> is_valid_hex("not-a-color")
        False

        ```
    """
    hex_color = _strip_hex(hex_color)
    return bool(re.fullmatch(r"#?[0-9A-Fa-f]{6}([0-9A-Fa-f]{2})?", hex_color))


def calculate_dynamic_kernel_size(x1: int, y1: int, x2: int, y2: int) -> int:
    """Computes a blur kernel size proportional to the shorter side of a bounding box.

    Args:
        x1: Left edge of the bounding box.
        y1: Top edge of the bounding box.
        x2: Right edge of the bounding box.
        y2: Bottom edge of the bounding box.

    Returns:
        Kernel size as one-third of the shorter dimension, minimum 1.

    Examples:
        ```pycon
        >>> calculate_dynamic_kernel_size(0, 0, 90, 60)
        20

        ```
    """
    return max(1, min(y2 - y1, x2 - x1) // 3)


def calculate_dynamic_pixel_size(x1: int, y1: int, x2: int, y2: int) -> int:
    """Computes a pixelation size proportional to the shorter side of a bounding box.

    Args:
        x1: Left edge of the bounding box.
        y1: Top edge of the bounding box.
        x2: Right edge of the bounding box.
        y2: Bottom edge of the bounding box.

    Returns:
        Pixel size as one-half of the shorter dimension, minimum 1.

    Examples:
        ```pycon
        >>> calculate_dynamic_pixel_size(0, 0, 90, 60)
        30

        ```
    """
    return max(1, min(y2 - y1, x2 - x1) // 2)
