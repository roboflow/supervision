from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from supervision.depth.colormaps import DepthColormap, _colorize
from supervision.depth.core import (
    DepthKind,
    DepthMap,
    DepthScale,
    _Conversion,
    _holds_depth,
    _index_map,
    _resolve_conversion,
)
from supervision.image.conversion import ensure_cv2_image_for_class_method
from supervision.image.ops import _blend_colors_inside_mask
from supervision.image.types import ImageType

#: Colour range, in the coloured scale's unit, for a map that holds no depth.
_FALLBACK_RANGE = (0.0, 1.0)
#: Percentile of the valid values at a computed colour range's low end, shared by
#: `display_range="auto"` and `DepthClipRange.from_depth_maps`.
_DEFAULT_LOW_PERCENTILE = 2.0
#: Percentile of the valid values at a computed colour range's high end.
_DEFAULT_HIGH_PERCENTILE = 98.0
#: A frame adds about this many samples, or fewer, to a clip-wide percentile estimate.
_CLIP_SAMPLES_PER_FRAME = 65536
#: A clip-wide percentile estimate keeps at most about this many float32 samples.
_CLIP_SAMPLE_BUDGET = 1 << 22
#: A clip-wide percentile estimate merges its per-frame sample arrays into one when
#: it holds more than this many, so a long, sparse clip does not pile up arrays.
_CLIP_SAMPLE_ARRAYS = 4096


class DepthAnnotator:
    """Colours a :class:`~supervision.depth.core.DepthMap` over an image, near objects
    warm and far ones cool.

    Pixels without depth are left unpainted, so the scene shows through.

    === "Image"

        ```python
        import supervision as sv
        from inference import get_model
        from PIL import Image

        image = Image.open("<SOURCE_IMAGE_PATH>")
        model = get_model(model_id="depth-anything-v3/small")
        depth_map = sv.DepthMap.from_inference(model.infer(image)[0])

        depth_annotator = sv.DepthAnnotator(display_range="auto", opacity=0.6)
        annotated_image = depth_annotator.annotate(image.copy(), depth_map)
        ```
    """

    def __init__(
        self,
        colormap: DepthColormap | str = DepthColormap.TURBO,
        display_range: str | tuple[float, float] | DepthClipRange = "auto",
        opacity: float = 1.0,
        scale: DepthScale | str = DepthScale.INVERSE,
    ) -> None:
        """
        Args:
            colormap: Colour table: `"turbo"` (default), `"viridis"`, `"cividis"`,
                `"inferno"`, `"magma"` or `"grayscale"`. The near end is always the
                warm or bright end.
            display_range: The values the colour table spans; values outside clamp
                to its ends.
                `"auto"` (default) uses this map's 2nd to 98th percentile. When
                they coincide, as on a flat map, every pixel takes the far-end
                colour.
                A `(low, high)` tuple fixes the range in the map's own unit,
                whatever the `scale`: metres for `depth_m`, pixels for
                `disparity_px` and the raw values for `relative_inverse`. Whatever
                the unit, the near end of the range takes the warm colour.
                Pixels of a `disparity_px` range belong to the map's resolution:
                disparity scales with width, so the same tuple means another
                depth after :meth:`~supervision.depth.core.DepthMap.resize`.
                A :class:`~supervision.depth.annotators.DepthClipRange` uses one
                range, in the maps' own unit like a tuple, for every frame of a
                clip.
            opacity: Opacity of the colours over the scene, from 0 to 1. Values
                outside are clamped: `<= 0` draws nothing and `>= 1` fully replaces
                the pixels that have depth. On a Pillow scene with alpha, only
                pixels whose colour changes are made opaque.
            scale: `"inverse"` (default) colours disparity, or inverse depth for a
                metric map, which spends colour on near detail the way stereo
                measures it. `"metric"` colours metres; it needs a `depth_m` map or a
                disparity map with a camera.

        Raises:
            ValueError: If `colormap` is invalid.
            ValueError: If `scale` is invalid.
            ValueError: If `display_range` is invalid.
        """
        self.colormap = DepthColormap.from_value(colormap)
        self.scale = DepthScale.from_value(scale)
        self.display_range = _check_display_range_option(display_range)
        self.opacity = opacity

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, depth_map: DepthMap) -> ImageType:
        """Colour the depth map over the scene.

        A map whose size differs from the scene's is stretched over the whole scene,
        each scene pixel showing the map pixel under its centre, so a smaller map
        with the scene's aspect ratio lines up. A map with another aspect ratio is
        stretched along each axis on its own; if the model saw a letterboxed or
        cropped frame, undo that on the map before annotating.

        Args:
            scene: The image to draw on, a 3-channel `uint8` `numpy.ndarray` (BGR) or
                a `PIL.Image.Image` such as `RGB` or `RGBA`. Convert grayscale Pillow
                scenes with `.convert("RGB")` first. The scene is drawn on in place.
            depth_map: The depth map to colour.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray` or
                `PIL.Image.Image`).

        Raises:
            TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.
            ValueError: If `scene` is not a 3-channel `uint8` image.
            ValueError: If a selective write could affect overlapping scene
                pixels or the scene mask shares memory with the pixels.
            ValueError: If the scale is impossible for this map, for example
                `"metric"` for a relative map.
            ValueError: If `display_range` gives no usable colour range for this
                map's kind, such as a `depth_m` range with `low <= 0`.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> disparity = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
            >>> depth_map = sv.DepthMap(disparity, kind="disparity_px")
            >>> annotator = sv.DepthAnnotator(display_range=(1.0, 3.0))
            >>> image = np.zeros((2, 2, 3), dtype=np.uint8)
            >>> annotator.annotate(image, depth_map)[..., ::-1].tolist()
            [[[0, 0, 0], [48, 18, 59]], [[162, 252, 60], [122, 4, 3]]]

            ```
        """
        scene_array = _validate_map_scene(scene, "DepthAnnotator")
        conversion = _resolve_conversion(depth_map.kind, depth_map.camera, self.scale)
        # The frame is converted once, for both the mask and the colours.
        converted = conversion.apply(depth_map.values)
        valid = depth_map.valid_mask
        if self.scale is DepthScale.METRIC and depth_map.kind is DepthKind.DISPARITY_PX:
            # A disparity with `disparity + doffs_px <= 0`, or one whose distance
            # overflows, has no distance, so colouring metres keeps only the pixels
            # `to_depth` keeps.
            with np.errstate(invalid="ignore"):
                valid &= _holds_depth(converted, DepthKind.DEPTH_M)
        value_range = self._resolve_range(depth_map, valid, conversion)
        coordinates = _color_coordinates(converted, valid, conversion, value_range)
        colors = _colorize(coordinates, self.colormap)
        return _annotate_map_colors(scene_array, colors, valid, self.opacity)

    def _resolve_range(
        self,
        depth_map: DepthMap,
        valid: npt.NDArray[np.bool_],
        conversion: _Conversion,
    ) -> tuple[float, float]:
        """Return the colour range in the scale's unit for this map.

        An explicit range or clip range is converted from the map's unit. `"auto"` spans
        the pixels set in `valid`; a map without any depth falls back to `(0, 1)`.
        """
        option = self.display_range
        if isinstance(option, DepthClipRange):
            option = option.display_range
        if isinstance(option, tuple):
            return _convert_display_range(option, depth_map.kind, conversion)
        percentile = _percentile_range(depth_map.values[valid], conversion)
        return percentile if percentile is not None else _FALLBACK_RANGE


class NormalMapAnnotator:
    """Colour a three-channel normal map over an image.

    Each vector is normalized before its x, y and z components are encoded as red,
    green and blue. A component of -1 maps to 0, 0 to 128 and 1 to 255. Zero-length
    and nonfinite vectors are left unpainted, as are vectors with a masked component
    in a `numpy.ma.MaskedArray`, which count as NaN holes. Components must be
    representable as finite `float64` values to be painted.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> normals = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32)
        >>> image = np.zeros((1, 1, 3), dtype=np.uint8)
        >>> sv.NormalMapAnnotator().annotate(image, normals)[0, 0, ::-1].tolist()
        [128, 128, 255]

        ```
    """

    def __init__(self, opacity: float = 1.0) -> None:
        """Create a normal map annotator.

        Args:
            opacity: Opacity of the colours over the scene, from 0 to 1. Values
                outside are clamped: `<= 0` draws nothing and `>= 1` fully replaces
                pixels with valid normals. On a Pillow scene with alpha, only
                pixels whose colour changes are made opaque.
        """
        self.opacity = opacity

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, normal_map: np.ndarray) -> ImageType:
        """Colour normal vectors over the scene.

        A map whose size differs from the scene is stretched over the whole scene,
        each scene pixel showing the map pixel under its centre.

        Args:
            scene: The image to draw on, a 3-channel `uint8` `numpy.ndarray` (BGR) or
                a `PIL.Image.Image` such as `RGB` or `RGBA`. Convert grayscale Pillow
                scenes with `.convert("RGB")` first. The scene is drawn on in place.
            normal_map: A real numeric array shaped `(height, width, 3)` holding
                x, y and z normal components. Vectors are normalized per pixel. In a
                `numpy.ma.MaskedArray`, a masked component counts as NaN, so its
                pixel is left unpainted.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray` or
                `PIL.Image.Image`).

        Raises:
            TypeError: If `scene` is not an image or `normal_map` is not a NumPy array.
            ValueError: If `scene` is not a 3-channel `uint8` image, or `normal_map`
                is not a non-empty, three-channel real numeric array.
            ValueError: If a selective write could affect overlapping scene
                pixels or the scene mask shares memory with the pixels.
        """
        scene_array = _validate_map_scene(scene, "NormalMapAnnotator")
        colors, valid = _normal_map_colors(normal_map)
        return _annotate_map_colors(scene_array, colors, valid, self.opacity)


class GradientMapAnnotator:
    """Colour scalar gradient magnitudes over an image.

    A gradient map may hold scalar magnitudes shaped `(height, width)` or x and y
    derivative components shaped `(height, width, 2)`. The default `"auto"` range
    spans the valid values' 2nd to 98th percentile; when those coincide on a map that
    is not constant, as on a mostly flat map with a few edges, it spans the valid
    minimum to maximum instead. A fixed range keeps colours stable across frames.
    Nonfinite pixels are left unpainted, as are masked entries of a
    `numpy.ma.MaskedArray`, which count as NaN holes. Scalar magnitudes and derivative
    components must be representable as finite `float64` values to be painted.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> gradient = np.array([[0.0, 10.0]], dtype=np.float32)
        >>> image = np.zeros((1, 2, 3), dtype=np.uint8)
        >>> sv.GradientMapAnnotator(display_range=(0.0, 10.0)).annotate(
        ...     image, gradient
        ... )[0, 1, ::-1].tolist()
        [122, 4, 3]

        ```
    """

    def __init__(
        self,
        colormap: DepthColormap | str = DepthColormap.TURBO,
        display_range: str | tuple[float, float] = "auto",
        opacity: float = 1.0,
    ) -> None:
        """Create a gradient map annotator.

        Args:
            colormap: Colour table: `"turbo"` (default), `"viridis"`, `"cividis"`,
                `"inferno"`, `"magma"` or `"grayscale"`.
            display_range: The values the colour table spans; values outside clamp to
                its ends. `"auto"` (default) uses the map's 2nd to 98th percentile,
                or its minimum to maximum when those percentiles coincide on a map
                that is not constant. A `(low, high)` tuple fixes the range. Equal
                bounds, from a tuple with `low == high` or from `"auto"` on a map
                whose valid values are all the same, skip clamping: every valid
                pixel takes the colormap's low-end colour.
            opacity: Opacity of the colours over the scene, from 0 to 1. Values
                outside are clamped: `<= 0` draws nothing and `>= 1` fully replaces
                pixels covered by the map. On a Pillow scene with alpha, only
                pixels whose colour changes are made opaque.

        Raises:
            ValueError: If `colormap` or `display_range` is invalid.
        """
        self.colormap = DepthColormap.from_value(colormap)
        self.display_range = _check_gradient_display_range(display_range)
        self.opacity = opacity

    @ensure_cv2_image_for_class_method
    def annotate(self, scene: ImageType, gradient_map: np.ndarray) -> ImageType:
        """Colour gradient magnitudes over the scene.

        A map whose size differs from the scene is stretched over the whole scene,
        each scene pixel showing the map pixel under its centre.

        Args:
            scene: The image to draw on, a 3-channel `uint8` `numpy.ndarray` (BGR) or
                a `PIL.Image.Image` such as `RGB` or `RGBA`. Convert grayscale Pillow
                scenes with `.convert("RGB")` first. The scene is drawn on in place.
            gradient_map: A real numeric array shaped `(height, width)` with
                nonnegative scalar magnitudes, or `(height, width, 2)` with x and y
                derivative components. Component arrays are visualized by their
                Euclidean magnitude. A pixel whose magnitude overflows `float64` is
                left unpainted, whatever `display_range` is. In a
                `numpy.ma.MaskedArray`, a masked entry counts as NaN, so its pixel is
                left unpainted and ignored by `"auto"`.

        Returns:
            The annotated image, matching the type of `scene` (`numpy.ndarray` or
                `PIL.Image.Image`).

        Raises:
            TypeError: If `scene` is not an image or `gradient_map` is not a NumPy
                array.
            ValueError: If `scene` is not a 3-channel `uint8` image, if `gradient_map`
                has an unsupported shape or dtype, if a scalar magnitude is negative,
                or if its dimensions are empty.
            ValueError: If a selective write could affect overlapping scene
                pixels or the scene mask shares memory with the pixels.
        """
        scene_array = _validate_map_scene(scene, "GradientMapAnnotator")
        magnitudes, valid = _gradient_map_values(gradient_map)
        value_range = _gradient_map_range(magnitudes, valid, self.display_range)
        coordinates = _gradient_color_coordinates(magnitudes, valid, value_range)
        colors = _colorize(coordinates, self.colormap)
        return _annotate_map_colors(scene_array, colors, valid, self.opacity)


@dataclass(frozen=True)
class DepthClipRange:
    """One colour range for a whole clip of depth maps.

    Colouring each frame with its own range makes a still wall change colour as
    things enter and leave the frame. A clip range, computed in a first pass over the
    clip, keeps the colour scale fixed on every frame. Colours then stay put only
    where the depth values are steady, as in ground truth or calibrated stereo; a
    model's own frame-to-frame wobble becomes more visible.

    A clip range applies to maps of the kind it was computed from; on maps of another
    kind its values would be read in the wrong unit. A `disparity_px` clip range also
    applies to maps of the resolution it was computed at, because disparity scales
    with the map's width.

    Attributes:
        display_range: `(low, high)` colour range in the maps' own unit, read like a
            `            (low, high)` tuple passed to
            :class:`~supervision.depth.annotators.DepthAnnotator`. Equal ends, as from a
            clip of one flat value, paint every pixel the far-end colour, as `"auto"`
            does on a flat map.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> frames = [
        ...     sv.DepthMap(np.full((4, 4), d, dtype=np.float32), kind="disparity_px")
        ...     for d in (10.0, 20.0, 30.0)
        ... ]
        >>> sv.DepthClipRange.from_depth_maps(frames)
        DepthClipRange(display_range=(10.0, 30.0))

        ```
    """

    display_range: tuple[float, float]

    def __post_init__(self) -> None:
        """Store plain floats and reject a reversed or unusable range."""
        low, high = _display_range_pair(self.display_range)
        object.__setattr__(self, "display_range", (low, high))
        finite = math.isfinite(low) and math.isfinite(high)
        # Reject non-finite, reversed or float32-overflowing ranges; flat is allowed.
        if not (finite and (low == high or _has_usable_span(low, high))):
            raise ValueError(
                "DepthClipRange display_range must be two finite numbers with "
                "low <= high and a span that fits in float32, got "
                f"{self.display_range}."
            )

    @classmethod
    def from_depth_maps(
        cls,
        depth_maps: Iterable[DepthMap],
        low_percentile: float = _DEFAULT_LOW_PERCENTILE,
        high_percentile: float = _DEFAULT_HIGH_PERCENTILE,
    ) -> DepthClipRange:
        """Compute a clip's percentile range in one pass.

        Each map contributes up to about 65,536 valid values, thinned at random when
        it has more. Frames with at least that many valid values weigh equally, and
        sparser frames weigh by their count of valid values. Whenever the clip's
        samples pass 4,194,304, each one is kept with probability 1/2 and later maps
        are kept at half the previous rate, so memory stays bounded however long the
        clip is and early and late frames are sampled alike. Once thinning starts, the
        percentiles are estimates from the samples, so 0 and 100 only approximate the
        clip's minimum and maximum. The random draws are seeded, so the result is
        reproducible for a given NumPy version. Pass a generator to read the clip once
        without holding it.

        Args:
            depth_maps: The clip's maps, all of one kind.
            low_percentile: Percentile of the clip's valid values at the range's low
                end, from 0 to 100. Defaults to 2, as for `display_range="auto"`.
            high_percentile: Percentile at the range's high end, from 0 to 100.
                Defaults to 98, as for `display_range="auto"`.

        Returns:
            The clip's :class:`~supervision.depth.annotators.DepthClipRange`, in the
            maps' own unit.

        Raises:
            ValueError: If the percentiles are not
                `0 <= low_percentile < high_percentile <= 100`.
            ValueError: If the maps mix kinds.
            ValueError: If the maps hold no depth at all.
        """
        _check_percentiles(low_percentile, high_percentile)
        kind: DepthKind | None = None
        samples: list[npt.NDArray[np.float32]] = []
        retained = 0
        keep_share = 1.0
        rng = np.random.default_rng(0)
        for depth_map in depth_maps:
            if kind is None:
                kind = depth_map.kind
            elif depth_map.kind is not kind:
                raise ValueError(
                    f"A clip range needs maps of one kind; got {kind.value} and "
                    f"{depth_map.kind.value}."
                )
            values = depth_map.values[depth_map.valid_mask]
            if values.size == 0:
                continue
            share = keep_share * min(1.0, _CLIP_SAMPLES_PER_FRAME / values.size)
            if share < 1.0:
                # Random rather than every n-th sample: a fixed step aliases with
                # structured frames and skews the percentiles.
                values = _thin_at_random(values, share, rng)
                # Once the share has been halved, a sparse frame may keep nothing.
                if values.size == 0:
                    continue
            samples.append(values)
            retained += values.size
            if retained > _CLIP_SAMPLE_BUDGET:
                # Thinning keeps each sample with probability 1/2, so every sample of
                # the clip is now kept with probability `keep_share / 2`.
                kept = _thin_at_random(np.concatenate(samples), 0.5, rng)
                samples, retained, keep_share = [kept], kept.size, keep_share / 2
            elif len(samples) > _CLIP_SAMPLE_ARRAYS:
                # The budget bounds the values but not the arrays holding them; many
                # sparse frames would each add one. Merging copies every retained
                # value, so it runs only once per this many frames.
                samples = [np.concatenate(samples)]
        if retained == 0:
            raise ValueError("The clip holds no depth to compute a range from.")
        display_range = _values_at_ranks(
            np.concatenate(samples), low_percentile, high_percentile
        )
        return cls(display_range=display_range)


def _thin_at_random(
    values: npt.NDArray[np.float32], share: float, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Keep each value with probability `share`, drawing only the kept positions.

    A binomial count of distinct positions, drawn uniformly without replacement, has the
    same distribution as one coin flip per value, and for a small share costs time in
    the number of values kept rather than in the number given.
    """
    count = int(rng.binomial(values.size, share))
    positions = rng.choice(values.size, size=count, replace=False, shuffle=False)
    return values[positions]


def _check_display_range_option(
    display_range: str | tuple[float, float] | DepthClipRange,
) -> str | tuple[float, float] | DepthClipRange:
    """Validate the annotator's `display_range` option and normalise it."""
    if isinstance(display_range, DepthClipRange):
        return display_range
    if isinstance(display_range, str) and display_range.lower() == "auto":
        return "auto"
    # The pair reader's own message names only pairs, as `DepthClipRange` takes
    # nothing else; the annotator also takes "auto" and a clip range.
    try:
        low, high = _display_range_pair(display_range)
    except ValueError as error:
        raise ValueError(
            "display_range must be 'auto', a (low, high) pair of numbers or an "
            f"sv.DepthClipRange, got {display_range!r}."
        ) from error
    if not _has_usable_span(low, high):
        raise ValueError(
            "display_range must have finite bounds with low < high and a span that "
            f"fits in float32, got {display_range}."
        )
    return low, high


def _display_range_pair(display_range: Any) -> tuple[float, float]:
    """Read a `(low, high)` pair of numbers as plain floats, or raise `ValueError`."""
    # A string would unpack into characters and `"12"` pass as (1.0, 2.0).
    try:
        if isinstance(display_range, str):
            raise TypeError("a string is not a (low, high) pair")
        low, high = (float(bound) for bound in display_range)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "display_range must be a (low, high) pair of numbers, got "
            f"{display_range!r}."
        ) from error
    return low, high


def _convert_display_range(
    display_range: tuple[float, float], kind: DepthKind, conversion: _Conversion
) -> tuple[float, float]:
    """Convert an explicit display range from the map's unit to the coloured unit.

    Equal ends stay a flat range, which paints every pixel the far-end colour. So do
    ends a reciprocal brings to one float32 value.

    Raises:
        ValueError: If the kind is coloured as a reciprocal and
            `low + inner_offset <= 0`.
        ValueError: If the converted range is not finite.
        ValueError: If the converted range's span does not fit in float32.
    """
    low, high = display_range
    # A reciprocal sends low + inner_offset <= 0 to infinity or flips its sign, so
    # it bounds nothing.
    converted = None
    # Skip a reciprocal kind whose low end is not positive (see above); error follows.
    if not (conversion.reciprocal and low + conversion.inner_offset <= 0):
        converted = conversion.apply_range(display_range)
    if converted is not None:
        span = _float32_span(*converted)
        if low == high or (np.isfinite(span) and span > 0):
            return converted
        # Depths a float32 step apart can share one float32 reciprocal. Every pixel
        # between them converts to that value too, so the range is flat in the
        # coloured unit, as on a flat map.
        if span == 0:
            return converted[0], converted[0]
    raise ValueError(
        f"display_range {display_range} gives no usable colour range for a "
        f"{kind.value!r} map. The range is in the map's own unit; a 'depth_m' "
        "range is in metres and needs 0 < low < high, and a 'disparity_px' "
        "range coloured as depth needs low + doffs_px > 0."
    )


def _has_usable_span(low: float, high: float) -> bool:
    """Tell whether `high - low` is finite and positive in float32, as maps colour."""
    span = _float32_span(low, high)
    return bool(np.isfinite(span) and span > 0)


def _float32_span(low: float, high: float) -> np.float32:
    """Return `high - low` in float32; not finite if an end or the span overflows."""
    with np.errstate(over="ignore", invalid="ignore"):
        span: np.float32 = np.float32(high) - np.float32(low)
    return span


def _percentile_range(
    values: npt.NDArray[np.float32],
    conversion: _Conversion,
    low: float = _DEFAULT_LOW_PERCENTILE,
    high: float = _DEFAULT_HIGH_PERCENTILE,
) -> tuple[float, float] | None:
    """Return the nearest-rank percentile range of a map's valid values.

    It is the range `display_range="auto"` uses, converted to the coloured scale,
    such as inverse depth for a metric map coloured as `"disparity"`.

    Args:
        values: The map's valid values in the kind's unit, as a 1D array.
        conversion: The conversion from the kind's unit to the coloured scale.
        low: Lower percentile, from 0 to 100.
        high: Upper percentile, from 0 to 100.

    Returns:
        `(low, high)` in the coloured scale's unit, equal ends for a flat map, or
        `None` when there are no values or a converted end is not finite.

    Raises:
        ValueError: If the percentiles are out of order.
    """
    _check_percentiles(low, high)
    if values.size == 0:
        return None
    return conversion.apply_range(_values_at_ranks(values, low, high))


def _check_percentiles(low: float, high: float) -> None:
    """Reject percentiles outside `0 <= low < high <= 100`."""
    if not (math.isfinite(low) and math.isfinite(high) and 0 <= low < high <= 100):
        raise ValueError(
            f"Depth percentiles need 0 <= low < high <= 100, got {low} and {high}."
        )


def _values_at_ranks(
    values: npt.NDArray[np.floating], low: float, high: float
) -> tuple[float, float]:
    """Return the values at the low and high nearest ranks of an unsorted array."""
    low_rank = _nearest_rank(values.size, low / 100)
    high_rank = _nearest_rank(values.size, high / 100)
    ordered = np.partition(values, [low_rank, high_rank])
    return float(ordered[low_rank]), float(ordered[high_rank])


def _nearest_rank(count: int, fraction: float) -> int:
    """Return the nearest rank `round(fraction * (count - 1))`, rounding half up."""
    return math.floor(fraction * (count - 1) + 0.5)


def _validate_map_scene(scene: ImageType, annotator_name: str) -> npt.NDArray[np.uint8]:
    """Require a three-channel uint8 scene for a depth, normal or gradient overlay."""
    # Every caller's `annotate` runs under the conversion decorator, which rejects
    # other types and turns a Pillow image into an array, so this always holds; it
    # narrows `ImageType` for the type checker.
    assert isinstance(scene, np.ndarray)
    if scene.ndim != 3 or scene.shape[2] != 3:
        raise ValueError(
            f"{annotator_name} draws on 3-channel images, got shape {scene.shape}."
        )
    # The colours are uint8; a wider scene would blend differently on OpenCV and
    # on the NumPy fallback, and `opacity >= 1` would write 0-255 into a float one.
    if scene.dtype != np.uint8:
        raise ValueError(
            f"{annotator_name} draws on uint8 images, got dtype {scene.dtype}."
        )
    return scene


def _annotate_map_colors(
    scene: npt.NDArray[np.uint8],
    colors: npt.NDArray[np.uint8],
    valid: npt.NDArray[np.bool_],
    opacity: float,
) -> npt.NDArray[np.uint8]:
    """Resize a colour map and its validity mask, then blend it into a scene."""
    scene_height, scene_width = scene.shape[:2]
    map_height, map_width = valid.shape
    if (map_height, map_width) != (scene_height, scene_width):
        rows = _index_map(map_height, scene_height)
        columns = _index_map(map_width, scene_width)
        # One 1-D take per axis is several times faster than a broadcast
        # `[rows[:, None], columns]` fancy index and samples the same pixels.
        colors = colors.take(rows, axis=0).take(columns, axis=1)
        valid = valid.take(rows, axis=0).take(columns, axis=1)
    _blend_colors_inside_mask(scene, valid, colors, opacity)
    return scene


def _real_numeric_map(values: Any, name: str) -> np.ndarray:
    """Require a real numeric NumPy array, turning masked entries into NaN holes."""
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(values)}.")
    if values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have a real numeric dtype, got {values.dtype}.")
    if isinstance(values, np.ma.MaskedArray):
        # The finiteness checks and reductions downstream read the raw data and
        # ignore the mask, so masked entries would be painted. NaN marks them as
        # holes instead; the cast comes first because an integer array cannot
        # hold NaN.
        return np.ma.filled(values.astype(np.float64), np.nan)
    return values


def _normal_map_colors(
    normal_map: np.ndarray,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.bool_]]:
    """Normalize xyz vectors and encode them as BGR, marking unusable vectors."""
    values = _real_numeric_map(normal_map, "normal_map")
    if values.ndim != 3 or values.shape[2] != 3:
        raise ValueError(
            "normal_map must have shape (height, width, 3) for x, y and z, "
            f"got {values.shape}."
        )
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("normal_map must have non-empty height and width.")

    vectors = values.astype(np.float64, copy=False)
    finite = np.isfinite(vectors).all(axis=2)
    # Dividing each vector by its largest absolute component before squaring keeps
    # the squared sum in [1, 3], so squaring cannot overflow huge components or
    # underflow tiny ones to a zero length. `scale > 0` drops zero-length vectors.
    with np.errstate(over="ignore", invalid="ignore"):
        scale = np.max(np.abs(vectors), axis=2)
    valid = finite & (scale > 0)
    scaled = np.zeros(vectors.shape, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        np.divide(
            vectors, scale[..., np.newaxis], out=scaled, where=valid[..., np.newaxis]
        )
        length = np.sqrt(np.sum(scaled * scaled, axis=2))
        np.divide(
            scaled, length[..., np.newaxis], out=scaled, where=valid[..., np.newaxis]
        )
        rgb = np.clip(np.rint((scaled + 1.0) * 127.5), 0, 255).astype(np.uint8)
    colors = np.ascontiguousarray(rgb[..., ::-1])
    return colors, valid


def _gradient_map_values(
    gradient_map: np.ndarray,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Read scalar magnitudes or x/y derivatives and return magnitudes with a mask."""
    values = _real_numeric_map(gradient_map, "gradient_map")
    # Accept `(H, W)` magnitudes or `(H, W, 2)` x/y derivatives; reject other channels.
    if values.ndim not in (2, 3) or (values.ndim == 3 and values.shape[2] != 2):
        raise ValueError(
            "gradient_map must have shape (height, width) for magnitudes or "
            f"(height, width, 2) for x and y components, got {values.shape}."
        )
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("gradient_map must have non-empty height and width.")

    values_f64 = values.astype(np.float64, copy=False)
    if values.ndim == 2:
        finite = np.isfinite(values_f64)
        if np.any(finite & (values_f64 < 0)):
            raise ValueError("Scalar gradient magnitudes must be nonnegative.")
        return values_f64, finite

    valid = np.isfinite(values_f64).all(axis=2)
    with np.errstate(invalid="ignore", over="ignore"):
        magnitudes = np.hypot(values_f64[..., 0], values_f64[..., 1])
    valid &= np.isfinite(magnitudes)
    return magnitudes, valid


def _check_gradient_display_range(
    display_range: str | tuple[float, float],
) -> str | tuple[float, float]:
    """Validate and normalize the gradient annotator's colour range option."""
    if isinstance(display_range, str) and display_range.lower() == "auto":
        return "auto"
    try:
        low, high = _display_range_pair(display_range)
    except ValueError as error:
        raise ValueError(
            "display_range must be 'auto' or a (low, high) pair of finite numbers, "
            f"got {display_range!r}."
        ) from error
    span = high - low
    # Reject a range unless it has finite bounds in order and a finite span.
    if not (
        # Finite bounds; NaN or infinity cannot anchor the color scale.
        math.isfinite(low)
        and math.isfinite(high)
        # Ordered, since a reversed range has no valid span.
        and low <= high
        # `high - low` can overflow to infinity even when both bounds are finite.
        and math.isfinite(span)
    ):
        raise ValueError(
            "display_range must have finite bounds, low <= high and a finite span, "
            f"got {display_range!r}."
        )
    return low, high


def _gradient_map_range(
    magnitudes: npt.NDArray[np.float64],
    valid: npt.NDArray[np.bool_],
    display_range: str | tuple[float, float],
) -> tuple[float, float]:
    """Resolve the explicit or automatic colour range for a gradient map."""
    if isinstance(display_range, tuple):
        return display_range
    values = magnitudes[valid]
    if values.size == 0:
        return _FALLBACK_RANGE
    low, high = _values_at_ranks(
        values, _DEFAULT_LOW_PERCENTILE, _DEFAULT_HIGH_PERCENTILE
    )
    if low == high:
        # When nearly every value is the same, as in the edge magnitudes of a mostly
        # plain image, both percentiles land on it and a flat range would paint the
        # few real edges the lowest colour. Spanning the valid minimum to maximum
        # keeps them visible; on a constant map those coincide, so it stays flat.
        return float(values.min()), float(values.max())
    return low, high


def _gradient_color_coordinates(
    magnitudes: npt.NDArray[np.float64],
    valid: npt.NDArray[np.bool_],
    value_range: tuple[float, float],
) -> npt.NDArray[np.float64]:
    """Map gradient magnitudes to clamped colormap coordinates in `[0, 1]`.

    Equal bounds, `low == high`, skip clamping and map every pixel to 0, the colormap's
    low end, even a magnitude above them.
    """
    low, high = value_range
    coordinates = np.zeros(magnitudes.shape, dtype=np.float64)
    if low == high:
        return coordinates
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        coordinates[valid] = np.clip((magnitudes[valid] - low) / (high - low), 0.0, 1.0)
    return coordinates


def _color_coordinates(
    converted: npt.NDArray[np.floating],
    valid: npt.NDArray[np.bool_],
    conversion: _Conversion,
    value_range: tuple[float, float],
) -> npt.NDArray[np.floating]:
    """Return each pixel's colour coordinate in `[0, 1]`, 1 at the near end.

    `t = clamp((v - low) / (high - low))`, flipped when the scale's low end is
    near. A flat range, `low == high`, maps every pixel to 0, the far end, as
    matplotlib's `Normalize` does. Pixels not set in `valid` get 0; they are not
    painted. `converted` holds the map's values already in the coloured scale.
    """
    low, high = value_range
    if low == high:
        return np.zeros(converted.shape, dtype=np.float32)
    span = np.float32(high - low)
    # The subtraction allocates the result, so the map's values are never written;
    # pixels without depth may hold any float until they are zeroed below.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        coordinates: npt.NDArray[np.floating] = (converted - np.float32(low)) / span
    np.clip(coordinates, 0.0, 1.0, out=coordinates)
    if conversion.near_is_low:
        np.subtract(1.0, coordinates, out=coordinates)
    coordinates[~valid] = 0.0
    return coordinates
