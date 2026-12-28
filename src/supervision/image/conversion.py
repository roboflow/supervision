import functools
import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.image.types import ImageType, _is_bgra

F = TypeVar("F", bound=Callable[..., Any])

_PALETTE_MATCH_BATCH_SIZE = 4096
_ANNOTATION_COVERAGE: ContextVar[
    tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]] | None
] = ContextVar("annotation_coverage", default=None)


def _annotation_coverage_for(
    image: npt.NDArray[np.uint8],
) -> npt.NDArray[np.uint8] | None:
    """Return the active coverage view corresponding to a grayscale scene or view.

    An `(H, W, 1)` view gets a coverage view with its own shape and strides, so OpenCV
    draws on the coverage as it draws on the view, and masks computed on the view index
    the coverage.
    """
    active = _ANNOTATION_COVERAGE.get()
    if active is None or image.dtype != np.uint8 or _gray_plane(image).ndim != 2:
        return None
    original, coverage = active
    if not np.shares_memory(image, original):
        return None
    # The source and coverage are contiguous uint8 arrays with identical layouts,
    # so a shared scene view maps to the same offset and strides in the mask.
    offset = image.ctypes.data - original.ctypes.data
    return cast(
        npt.NDArray[np.uint8],
        np.ndarray(
            image.shape,
            dtype=np.uint8,
            buffer=coverage,
            offset=offset,
            strides=image.strides,
        ),
    )


def _gray_plane(image: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return the `(H, W)` plane of an `(H, W, 1)` image, or the image itself.

    A singleton channel axis adds no pixels, so the plane shares the image's memory
    and maps onto a coverage map like a grayscale scene does.

    Example:
        ```pycon
        >>> image = np.zeros((2, 3, 1), dtype=np.uint8)
        >>> _gray_plane(image).shape, np.shares_memory(_gray_plane(image), image)
        ((2, 3), True)
        >>> _gray_plane(np.zeros((2, 3, 3), dtype=np.uint8)).shape
        (2, 3, 3)

        ```
    """
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return image


@contextmanager
def _annotation_coverage_for_copy(
    original: npt.NDArray[Any], copied: npt.NDArray[Any]
) -> Iterator[None]:
    """Transfer recorded paint coverage from a temporary copy to its scene view."""
    coverage = _annotation_coverage_for(original)
    if coverage is None:
        yield
        return
    # The copy's coverage starts from the coverage already recorded, so paint on the
    # copy composites over it in the same order, with the same rounding, as paint
    # drawn on the scene itself. It has the copy's own layout, which the coverage
    # lookup requires.
    copied_coverage = np.empty_like(copied, dtype=np.uint8)
    copied_coverage[...] = coverage
    token = _ANNOTATION_COVERAGE.set((copied, copied_coverage))
    try:
        yield
        coverage[...] = copied_coverage
    finally:
        _ANNOTATION_COVERAGE.reset(token)


def _mark_annotation_coverage(
    coverage: npt.NDArray[np.uint8],
    painted: npt.NDArray[np.bool_],
    opacity: npt.ArrayLike = 1.0,
) -> None:
    """Record one blended layer of paint at `painted` pixels of a coverage map.

    Each call stands for one blend, so its 8-bit opacity composites over the coverage
    already recorded, like source-over alpha: two separate blends at `0.6` record
    `214`, as two layers of paint on a pixel would, and coverage never drops. Shapes
    painted into one overlay and blended once belong in one call, with their overlap
    counted once. Paint whose opacity rounds to `0` in 8 bits records nothing, like
    a blend too faint to change an 8-bit pixel.

    Args:
        coverage: Coverage map, or a view of it, updated in place.
        painted: Boolean mask of the pixels the paint covers, shaped like `coverage`.
            Either may carry the singleton channel axis of an `(H, W, 1)` view.
        opacity: Paint opacity from `0` to `1`, a scalar or an array. It broadcasts
            against the `(H, W)` plane of `painted`, after a singleton channel axis
            is dropped from `painted` and from a 3-D `opacity`: an `(H, W)`, `(W,)`
            or `(H, W, 1)` opacity fits an `(H, W, 1)` mask, while a `(W, 1)` one,
            which NumPy alone would broadcast to that mask, raises `ValueError`.

    Example:
        ```pycon
        >>> coverage = np.zeros((1, 2), dtype=np.uint8)
        >>> painted = np.array([[True, False]])
        >>> _mark_annotation_coverage(coverage, painted, 0.6)
        >>> coverage.tolist()
        [[153, 0]]
        >>> _mark_annotation_coverage(coverage, painted, 0.6)
        >>> coverage.tolist()
        [[214, 0]]
        >>> _mark_annotation_coverage(coverage, painted, 0.001)
        >>> coverage.tolist()
        [[214, 0]]
        >>> channel_coverage = np.zeros((1, 2, 1), dtype=np.uint8)
        >>> _mark_annotation_coverage(channel_coverage, painted, np.full((1, 2), 0.6))
        >>> channel_coverage[..., 0].tolist()
        [[153, 0]]

        ```
    """
    # Masks and opacities built on an `(H, W, 1)` view keep its channel axis, while
    # 2-D ones built from detections do not, so both are matched on their planes.
    coverage = _gray_plane(coverage)
    painted = _gray_plane(painted)
    weight = np.clip(np.rint(np.multiply(opacity, 255.0)), 0, 255)
    weight = _gray_plane(np.asarray(weight))
    paint = np.broadcast_to(weight, painted.shape)[painted].astype(np.float32) / 255
    under = coverage[painted].astype(np.float32)
    # Source-over: new paint covers its share of what earlier paint left open.
    coverage[painted] = np.rint(under + paint * (255 - under)).astype(np.uint8)


def mark_annotation_coverage(
    scene: npt.NDArray[np.uint8],
    mask: npt.NDArray[np.bool_] | npt.NDArray[np.uint8],
) -> None:
    """Record pixels painted by custom drawing on a Pillow ``La`` scene.

    Custom annotators that draw directly with OpenCV can call this after drawing
    to make matching-luminance pixels visible. Pass the original scene array or
    a view of it, and mark only pixels actually painted. Marked pixels count as
    opaque paint and are written back opaque. Outside an active ``La`` annotation
    this function leaves the scene unchanged.

    Args:
        scene: Scene array, or a view of the array passed to the annotator, shaped
            `(H, W)` or `(H, W, 1)`.
        mask: Boolean or uint8 mask with the scene's height and width. Nonzero
            pixels identify the painted footprint.

    Raises:
        ValueError: If the mask shape or dtype does not match the contract.

    Example:
        ```pycon
        >>> import supervision as sv
        >>> from supervision.image.conversion import ensure_cv2_image_for_class_method
        >>> class DotAnnotator:
        ...     @ensure_cv2_image_for_class_method
        ...     def annotate(self, scene):
        ...         # `scene` is the array passed by the decorator.
        ...         y, x = np.ogrid[:scene.shape[0], :scene.shape[1]]
        ...         footprint = (x - 10) ** 2 + (y - 10) ** 2 <= 3 ** 2
        ...         scene[footprint] = 0
        ...         sv.mark_annotation_coverage(scene, footprint)
        ...         return scene
        >>> # Black paint on transparent black changes no pixel value.
        >>> scene = Image.new("La", (20, 20), color=(0, 0))
        >>> _ = DotAnnotator().annotate(scene)
        >>> scene.getpixel((10, 10)), scene.getpixel((0, 0))
        ((0, 255), (0, 0))

        ```
    """
    if mask.shape != scene.shape[:2] or mask.dtype not in (np.bool_, np.uint8):
        raise ValueError(
            "Coverage mask must match the scene size and be bool or uint8."
        )
    coverage = _annotation_coverage_for(scene)
    if coverage is not None:
        _mark_annotation_coverage(coverage, mask != 0)


def ensure_cv2_image_for_class_method(
    annotate_func: F,
) -> F:
    """Decorates :meth:`~supervision.annotators.base.BaseAnnotator.annotate`
    implementations, converts scene to an image type used internally by the annotators,
    and converts back when annotation is complete.

    Assumes the annotators modify the scene in-place. A Pillow scene is updated in
    place and only the pixels the annotator drew change. In `RGBA` and `LA` scenes,
    only pixels whose colour changes are written back and made opaque. A transparent
    pixel stays transparent if its hidden colour matches the drawn colour.
    A premultiplied `La` scene hides no colour under transparent pixels, so its
    pixels painted with their own luminance also count: they keep that luminance
    and composite the paint's opacity over their alpha.
    On a palette scene (modes `P` and `PA`), RGB palettes add drawn colors in
    undefined opaque slots unused by untouched pixels; RGBA palettes and colors
    without a free slot use the nearest opaque entry.

    Raises:
        TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If `scene` is a palette image with no usable opaque entry to
            draw with.
    """
    return _annotate_on_cv2_image(annotate_func, copy_views=True)


def _ensure_cv2_image_for_numpy_writes(annotate_func: F) -> F:
    """Decorates annotators that handle NumPy views of the scene themselves.

    Like :func:`~supervision.image.conversion.ensure_cv2_image_for_class_method`, but a
    NumPy view is passed through without a frame copy, because these annotators write
    into the scene only through NumPy, call OpenCV only to read the scene or to draw
    into their own scratch arrays, or draw through
    :func:`~supervision.draw.primitives._draw_shapes`, which rejects views whose
    pixels may overlap when a contiguous copy is needed.
    """
    return _annotate_on_cv2_image(annotate_func, copy_views=False)


def _annotate_on_cv2_image(annotate_func: F, copy_views: bool) -> F:
    """Build the annotate wrapper, copying NumPy views for OpenCV when `copy_views`."""

    @functools.wraps(annotate_func)
    def wrapper(self: Any, scene: ImageType, *args: Any, **kwargs: Any) -> Any:
        if isinstance(scene, np.ndarray):
            if not copy_views:
                return annotate_func(self, scene, *args, **kwargs)
            return _draw_into_scene(
                lambda image: annotate_func(self, image, *args, **kwargs), scene
            )

        if isinstance(scene, Image.Image):
            return _draw_into_pillow_scene(
                lambda image: annotate_func(self, image, *args, **kwargs), scene
            )

        raise TypeError(f"Unsupported image type: {type(scene)}")

    return cast(F, wrapper)


def _draw_into_pillow_scene(
    draw: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]], scene: Image.Image
) -> Image.Image:
    """Call `draw` on a NumPy copy of `scene` and paste the drawn pixels back."""
    scene_np = pillow_to_cv2(scene)
    original_np = scene_np.copy()
    coverage = (
        np.zeros(scene_np.shape[:2], dtype=np.uint8) if scene.mode == "La" else None
    )
    token = _ANNOTATION_COVERAGE.set(
        (scene_np, coverage) if coverage is not None else None
    )
    try:
        annotated_np = draw(scene_np)
    finally:
        _ANNOTATION_COVERAGE.reset(token)
    _paste_annotated_pixels(scene, original_np, annotated_np, coverage)
    return scene


def _ensure_cv2_drawable_scene(draw_func: F) -> F:
    """Decorates drawing functions and methods that draw into an image and return it.

    The image is the first parameter after `self`, passed by position or keyword. When
    OpenCV cannot draw into the layout of a NumPy image, as for column steps, flips,
    channel subsets and transposes, the function draws on a copy that is written back,
    so the image and its parent array get the drawing and the image itself is returned.
    A Pillow image is updated in place and returned. Other images are passed through
    unchanged.
    """
    parameters = list(inspect.signature(draw_func).parameters)
    image_index = 1 if parameters[0] == "self" else 0
    image_name = parameters[image_index]

    def draw_into(draw: Callable[[npt.NDArray[Any]], Any], image: Any) -> Any:
        """Call `draw` on an array OpenCV accepts and return `image` updated."""
        if isinstance(image, Image.Image):
            return _draw_into_pillow_scene(draw, image)
        return _draw_into_scene(draw, image)

    @functools.wraps(draw_func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if len(args) > image_index:
            before, image, after = (
                args[:image_index],
                args[image_index],
                args[image_index + 1 :],
            )
            return draw_into(
                lambda drawable: draw_func(*before, drawable, *after, **kwargs), image
            )
        if image_name in kwargs:
            image = kwargs.pop(image_name)
            return draw_into(
                lambda drawable: draw_func(*args, **{image_name: drawable}, **kwargs),
                image,
            )
        # A missing image argument raises the decorated function's own TypeError.
        return draw_func(*args, **kwargs)

    return cast(F, wrapper)


def _draw_into_scene(
    draw: Callable[[npt.NDArray[Any]], Any], scene: npt.NDArray[Any]
) -> Any:
    """Call `draw` on `scene`, or on a copy written back when OpenCV needs one."""
    if not isinstance(scene, np.ndarray) or not _needs_contiguous_copy(scene):
        return draw(scene)
    _reject_overlapping_pixels(scene)
    # Draw on a copy OpenCV accepts, then write it back to keep the in-place
    # contract for slices, flips and transposes. `copy()` always makes positive
    # strides; `np.ascontiguousarray` returns a one-pixel wide flip unchanged
    # because NumPy already treats it as contiguous.
    copied = scene.copy()
    with _annotation_coverage_for_copy(scene, copied):
        scene[...] = draw(copied)
    return scene


def _draw_into_region(
    scene: npt.NDArray[Any],
    region: tuple[int, int, int, int]
    | Callable[[], tuple[int, int, int, int] | None]
    | None,
    draw: Callable[[npt.NDArray[Any], tuple[int, int]], Any],
    crop: bool = False,
) -> None:
    """Call `draw` on the part of `scene` inside `region`, copying only that part.

    `region` is ``(x_min, y_min, x_max, y_max)`` in scene pixels and must contain
    every pixel the drawing can change; it is clipped to the scene, and ``None``
    means the whole scene. `draw` receives the destination and the ``(x, y)`` offset
    of its top-left pixel in the scene, and draws with coordinates shifted by it.
    When OpenCV cannot draw into the layout of `scene`, only the region is copied
    and written back, instead of the whole frame as in
    :func:`~supervision.image.conversion._draw_into_scene`. Otherwise `draw` gets the
    whole scene, unless `crop` asks for the region, and a callable `region` is only
    evaluated when the region is used.
    """
    needs_copy = isinstance(scene, np.ndarray) and _needs_contiguous_copy(scene)
    # Whole-scene draw when no copy is needed and `crop` is off or cannot slice.
    if not needs_copy and (not crop or np.ndim(scene) not in (2, 3)):
        draw(scene, (0, 0))
        return
    if callable(region):
        region = region()
    height, width = scene.shape[:2]
    if region is None:
        x_min, y_min, x_max, y_max = 0, 0, width, height
    else:
        x_min, y_min = max(region[0], 0), max(region[1], 0)
        x_max, y_max = min(region[2], width), min(region[3], height)
        if x_min >= x_max or y_min >= y_max:
            # Nothing the drawing could change is inside the scene. Draw on the
            # whole scene anyway, so read-only and unsupported inputs still raise.
            x_min, y_min, x_max, y_max = 0, 0, width, height
    destination = scene[y_min:y_max, x_min:x_max]
    if not needs_copy:
        draw(destination, (x_min, y_min))
        return
    _reject_overlapping_pixels(scene)
    # `copy()` rather than `np.ascontiguousarray`, as in `_draw_into_scene`.
    patch = destination.copy()
    with _annotation_coverage_for_copy(destination, patch):
        draw(patch, (x_min, y_min))
        destination[...] = patch


def _reject_overlapping_pixels(scene: npt.NDArray[Any]) -> None:
    """Raise if `scene` pixels may share memory, since copy-back would lose writes.

    Sorted strides establish a safe bound: each axis stride must clear the span of all
    smaller-stride axes. Layouts that cannot be proven disjoint, such as broadcast
    views, are rejected rather than silently losing writes.

    Raises:
        ValueError: If pixel byte ranges of `scene` may overlap.
    """
    if not scene.size:
        # An empty image has no pixels to lose, and its strides carry no meaning.
        return
    span = scene.itemsize
    for stride, size in sorted(
        (abs(stride), size)
        for size, stride in zip(scene.shape, scene.strides)
        if size > 1
    ):
        if stride < span:
            raise ValueError("Cannot draw into potentially overlapping image pixels.")
        span += (size - 1) * stride


def _needs_contiguous_copy(scene: npt.NDArray[Any]) -> bool:
    """Check whether an annotator must draw on a copy of `scene` and write it back.

    Only OpenCV rejects these layouts; the NumPy backend draws into any view. Array
    subclasses such as masked arrays and read-only views keep the direct call, because a
    plain copy written back would drop the subclass state or fail. Arrays that aren't 2D
    or 3D images also keep the direct call.
    """
    # True only for a writable 2D or 3D NumPy image that OpenCV cannot draw into as is.
    return (
        # Only OpenCV rejects these layouts; the NumPy backend draws into any view.
        cv2._IS_CV2_AVAILABLE
        # Plain ndarray only: a copy written back drops subclass state, e.g. masked.
        and type(scene) is np.ndarray
        # Arrays that are not 2D or 3D images keep the direct call.
        and scene.ndim in (2, 3)
        # A copy written back into a read-only view would fail.
        and scene.flags.writeable
        # The layout itself: column steps, flips, channel subsets and transposes.
        and not _opencv_can_draw_into(scene)
    )


def _opencv_can_draw_into(image: npt.NDArray[Any]) -> bool:
    """Check whether OpenCV can draw into `image` without a copy.

    OpenCV accepts rows at any positive spacing that is a whole number of elements, so
    crops and row steps work, but pixels and channels within a row must be adjacent and
    in order. Column steps, flips, channel subsets and transposes break that and make
    OpenCV raise. Other dimensions return `False`.
    """
    if image.ndim not in (2, 3):
        return False
    row_stride = image.strides[0]
    if row_stride <= 0 or row_stride % image.itemsize:
        return False
    channels = 1 if image.ndim == 2 else image.shape[2]
    if image.ndim == 3 and image.strides[2] != image.itemsize:
        return False
    return bool(image.strides[1] == image.itemsize * channels)


def _paste_annotated_pixels(
    scene: Image.Image,
    original: npt.NDArray[np.uint8],
    annotated: npt.NDArray[np.uint8],
    coverage: npt.NDArray[np.uint8] | None = None,
    *,
    reuse_palette_entries: bool = False,
) -> None:
    """Write the pixels an annotator changed back into the Pillow scene in place.

    Annotators draw on the 8-bit BGR or grayscale copy
    :func:`~supervision.image.conversion.pillow_to_cv2` makes of the scene. Pasting
    that whole copy back would replace every pixel with its 8-bit round trip, so a
    transparent RGBA or LA background turned opaque and a 16-bit image lost its low
    byte. Only the changed pixels are pasted; the rest keep their original values.

    Args:
        scene: Pillow image the annotator was called with, updated in place.
        original: 8-bit copy of `scene` taken before annotation.
        annotated: The same copy after annotation.
        coverage: Optional 8-bit paint opacity per pixel, recorded even where the
            paint left the pixel value unchanged.
        reuse_palette_entries: Allow Pillow annotators to expand RGBA palettes and
            reclaim entries unused outside the drawing.
    """
    if annotated.shape != original.shape:
        scene.paste(cv2_to_pillow(annotated))
        return

    changed = annotated != original
    if changed.ndim == 3:
        changed = changed.any(axis=2)
    painted = changed if coverage is None else changed | (coverage > 0)
    if not painted.any():
        return

    if scene.mode == "I" or scene.mode.startswith("I;16"):
        # pillow_to_cv2 kept the high byte of these deep integer modes; scaling by
        # 257 maps 0-255 back onto 0-65535 so drawn pixels keep their brightness.
        patch = Image.fromarray(annotated.astype(np.int32) * 257)
    elif scene.mode in ("P", "PA"):
        patch = _palette_index_patch(
            scene, annotated, painted, reuse_entries=reuse_palette_entries
        )
    elif scene.mode == "La":
        patch = _premultiplied_gray_patch(scene, annotated, changed, coverage)
    else:
        patch = cv2_to_pillow(annotated)
    scene.paste(patch, mask=Image.fromarray(painted))


def _premultiplied_gray_patch(
    scene: Image.Image,
    annotated: npt.NDArray[np.uint8],
    changed: npt.NDArray[np.bool_],
    coverage: npt.NDArray[np.uint8] | None,
) -> Image.Image:
    """Return the annotated pixels of a premultiplied `La` scene as an `LA` patch.

    Changed pixels turn opaque, as they do in an `LA` scene. Pixels painted with
    their own luminance keep it, and the paint's opacity from `coverage` is
    composited over their alpha, so translucent paint makes them opaque only when
    that alpha rounds to 255.

    Args:
        scene: Pillow image in mode `La`.
        annotated: Annotated `(H, W)` grayscale copy of `scene`.
        changed: Boolean `(H, W)` array of the pixels whose luminance changed.
        coverage: Optional `(H, W)` 8-bit paint opacity per pixel.

    Returns:
        `LA` image with straight luminance, which `paste` premultiplies; Pillow
        cannot convert grayscale to `La` directly.

    Example:
        ```pycon
        >>> scene = Image.new("La", (1, 1), color=(0, 128))
        >>> annotated = np.zeros((1, 1), dtype=np.uint8)
        >>> unchanged = np.zeros((1, 1), dtype=bool)
        >>> coverage = np.full((1, 1), 128, dtype=np.uint8)
        >>> patch = _premultiplied_gray_patch(scene, annotated, unchanged, coverage)
        >>> patch.mode, patch.getpixel((0, 0))
        ('LA', (0, 192))

        ```
    """
    alpha = np.array(scene.getchannel("a"), dtype=np.uint8)
    if coverage is not None:
        covered = ~changed & (coverage > 0)
        paint = coverage[covered].astype(np.float32) / 255
        under = alpha[covered].astype(np.float32)
        # Source-over alpha: the paint covers `paint` of what the pixel left open.
        alpha[covered] = np.rint(under + paint * (255 - under)).astype(np.uint8)
    alpha[changed] = 255
    return Image.merge("LA", (cv2_to_pillow(annotated), Image.fromarray(alpha)))


def _opaque_palette_entries(scene: Image.Image) -> npt.NDArray[np.bool_]:
    """Return which of the 256 palette indices of `scene` its `info` leaves opaque.

    Args:
        scene: Pillow image in mode `P` or `PA`.

    Returns:
        Boolean array of shape `(256,)`, `False` at the transparent indices named by
        `scene.info["transparency"]`, one index as in GIF or an alpha per index as
        in PNG.
    """
    opaque = np.ones(256, dtype=bool)
    transparency = scene.info.get("transparency")
    if isinstance(transparency, int) and 0 <= transparency < 256:
        opaque[transparency] = False
    elif isinstance(transparency, bytes):
        alphas = np.frombuffer(transparency, dtype=np.uint8)[:256]
        opaque[: len(alphas)] = alphas == 255
    return opaque


def _allocate_pillow_palette_colors(
    scene: Image.Image,
    entries: npt.NDArray[np.int32],
    opaque: npt.NDArray[np.bool_],
    colors: npt.NDArray[np.int32],
    counts: npt.NDArray[np.intp],
    painted: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int32]:
    """Assign opaque palette entries to the most frequent colors in a Pillow drawing.

    Update the palette of `scene` and the `opaque` array in place when adding
    colors. Leave the palette entries used by untouched pixels intact.

    Args:
        scene: Pillow image in mode `P` or `PA` with an RGB or RGBA palette.
        entries: Current palette entries as an `(N, 4)` RGBA array.
        opaque: Boolean mask of 256 palette indices, initialized with
            :func:`~supervision.image.conversion._opaque_palette_entries` and
            filtered by the alpha of existing palette entries.
        colors: Unique drawn colors as an `(M, 3)` RGB array.
        counts: Number of painted pixels for each color in `colors`.
        painted: Boolean `(H, W)` mask of the pixels drawn by the annotator.

    Returns:
        The resulting RGBA palette entries, expanded if new indices were added.

    Example:
        ```pycon
        >>> scene = Image.new("P", (2, 1))
        >>> scene.putpalette([255, 0, 0])
        >>> entries = np.array([[255, 0, 0, 255]], dtype=np.int32)
        >>> opaque = _opaque_palette_entries(scene)
        >>> entries = _allocate_pillow_palette_colors(
        ...     scene, entries, opaque, np.array([[0, 0, 255]], dtype=np.int32),
        ...     np.array([1], dtype=np.intp), np.array([[True, False]]),
        ... )
        >>> scene.putpixel((0, 0), 1)
        >>> rgb = scene.convert("RGB")
        >>> rgb.getpixel((0, 0)), rgb.getpixel((1, 0))
        ((0, 0, 255), (255, 0, 0))

        ```
    """
    indices = np.asarray(scene)
    if scene.mode == "PA":
        indices = indices[:, :, 0]
    available = _opaque_palette_entries(scene)
    available[indices[~painted]] = False
    background = scene.info.get("background")
    if isinstance(background, int) and 0 <= background < 256:
        available[background] = False
    if not available.any():
        return entries

    # Exact colors at fixed indices already have a slot. Reserve existing matches
    # for the most frequent remaining colors before assigning the other slots.
    fixed_colors: set[tuple[int, ...]] = set()
    reusable_colors: dict[tuple[int, ...], np.intp] = {}
    for index in np.flatnonzero(opaque[: len(entries)]):
        color = tuple(entries[index, :3].tolist())
        if available[index]:
            reusable_colors.setdefault(color, index)
        else:
            fixed_colors.add(color)
    needed = [
        index
        for index in np.argsort(-counts, kind="stable")
        if tuple(colors[index].tolist()) not in fixed_colors
    ]
    additions = []
    for color in colors[needed[: int(available.sum())]].tolist():
        existing = reusable_colors.get(tuple(color))
        if existing is None:
            additions.append(color)
        else:
            available[existing] = False
    if not additions:
        return entries

    # Prefer undefined slots. A gap before a new RGBA entry gets opaque black,
    # Pillow's default for an undefined index, so untouched pixels stay the same.
    slots = np.flatnonzero(available)
    first_undefined = np.searchsorted(slots, len(entries))
    slots = np.concatenate((slots[first_undefined:], slots[:first_undefined]))
    slots = slots[: len(additions)]
    growth = int(slots.max()) + 1 - len(entries)
    if growth > 0:
        new_entries = np.zeros((growth, 4), dtype=np.int32)
        new_entries[:, 3] = 255
        entries = np.concatenate((entries, new_entries))
    entries[slots, :3] = additions
    entries[slots, 3] = 255
    opaque[slots] = True

    mode = scene.palette.mode
    scene.putpalette(entries[:, : len(mode)].astype(np.uint8).tobytes(), rawmode=mode)
    return entries


def _palette_index_patch(
    scene: Image.Image,
    annotated: npt.NDArray[np.uint8],
    changed: npt.NDArray[np.bool_],
    *,
    reuse_entries: bool = False,
) -> Image.Image:
    """Return the annotated pixels as indices into the palette of a `P` or `PA` scene.

    Pasting RGB pixels would index them with Pillow's web palette, and the scene's
    own palette then shows those indices as other colors or black. RGB palettes can
    grow into undefined opaque slots unused by untouched pixels. With reuse enabled,
    RGBA palettes can also grow, and both can reuse entries that no untouched pixel
    uses, prioritizing the most frequent drawn colors. Colors without a slot use the
    nearest opaque entry. A palette without a usable opaque entry raises `ValueError`.

    Args:
        scene: Pillow image in mode `P` or `PA`, whose palette may grow.
        annotated: Annotated `(H, W, 3)` BGR copy of `scene`.
        changed: Boolean `(H, W)` array of the pixels the annotator drew.
        reuse_entries: Whether to reclaim unused entries for Pillow annotations.

    Returns:
        Image of the scene's mode whose changed pixels hold palette indices.
    """
    # Packing RGB keeps lexicographic color order while avoiding the structured
    # three-channel sort used by unique(axis=0) on large blurred regions.
    rgb = annotated[changed][:, ::-1].astype(np.int32)
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    unique, inverse = np.unique(packed, return_inverse=True)
    colors = np.column_stack((unique >> 16, (unique >> 8) & 255, unique & 255))
    entries = np.array(scene.getpalette("RGBA"), dtype=np.int32).reshape(-1, 4)
    palette = entries[:, :3]
    opaque = _opaque_palette_entries(scene)
    opaque[: len(entries)] &= entries[:, 3] == 255

    known_colors = {tuple(color) for color in palette[opaque[: len(palette)]].tolist()}
    missing = [color for color in colors.tolist() if tuple(color) not in known_colors]
    if missing and reuse_entries and scene.palette.mode in ("RGB", "RGBA"):
        counts = np.bincount(inverse.reshape(-1), minlength=len(colors))
        entries = _allocate_pillow_palette_colors(
            scene=scene,
            entries=entries,
            opaque=opaque,
            colors=colors,
            counts=counts,
            painted=changed,
        )
        palette = entries[:, :3]
    elif missing and scene.palette.mode == "RGB":
        indices = np.asarray(scene)
        if scene.mode == "PA":
            indices = indices[:, :, 0]
        available = opaque.copy()
        available[: len(palette)] = False
        # Undefined indices still used outside the drawing display black; adding
        # a color there would recolor those pixels even though paste skips them.
        available[indices[~changed]] = False
        slots = np.flatnonzero(available)[: len(missing)]
        if slots.size:
            palette = np.pad(palette, ((0, int(slots[-1]) + 1 - len(palette)), (0, 0)))
            palette[slots] = missing[: len(slots)]
            scene.putpalette(palette.astype(np.uint8).tobytes())

    candidates = np.flatnonzero(opaque[: len(palette)])
    if candidates.size == 0:
        raise ValueError(
            "Cannot draw on this palette image: it has no opaque entry available "
            "to draw with."
        )
    nearest = np.empty(len(colors), dtype=np.intp)
    candidate_colors = palette[candidates]
    squared_norms = (candidate_colors**2).sum(axis=1)
    # A blurred or iconified region can hold far more colors than the palette, so
    # comparing them in batches keeps the distance table small.
    for start in range(0, len(colors), _PALETTE_MATCH_BATCH_SIZE):
        batch = colors[start : start + _PALETTE_MATCH_BATCH_SIZE]
        # Squared norms and an integer dot product give the same exact distance
        # and first-index tie order without a three-channel distance temporary.
        distances = (
            (batch**2).sum(axis=1)[:, np.newaxis]
            + squared_norms
            - 2 * (batch @ candidate_colors.T)
        )
        nearest[start : start + len(batch)] = candidates[distances.argmin(axis=1)]
    indices = np.zeros(changed.shape, dtype=np.uint8)
    indices[changed] = nearest[inverse.reshape(-1)]

    patch = Image.fromarray(indices)
    if scene.mode == "PA":
        patch = Image.merge("PA", (patch, Image.new("L", scene.size, 255)))
    return patch


def ensure_cv2_image_for_standalone_function(
    image_processing_fun: F,
) -> F:
    """Decorates image processing functions that accept np.ndarray, converting `image`
    to np.ndarray, converts back when processing is complete.

    Assumes the annotators do NOT modify the scene in-place.

    Raises:
        TypeError: If `image` is not a `numpy.ndarray` or `PIL.Image.Image`.
    """

    @functools.wraps(image_processing_fun)
    def wrapper(image: ImageType, *args: Any, **kwargs: Any) -> Any:
        if isinstance(image, np.ndarray):
            return image_processing_fun(image, *args, **kwargs)

        if isinstance(image, Image.Image):
            scene = pillow_to_cv2(image)
            annotated = image_processing_fun(scene, *args, **kwargs)
            return cv2_to_pillow(annotated)

        raise TypeError(f"Unsupported image type: {type(image)}")

    return cast(F, wrapper)


def ensure_pil_image_for_class_method(
    annotate_func: F,
) -> F:
    """Decorates image processing functions that accept np.ndarray, converting `image`
    to PIL image, converts back when processing is complete.

    Assumes the annotators modify the scene in-place. A palette scene (modes `P` and
    `PA`) is annotated on a color copy, and painted pixels are written back as palette
    indices. RGB and RGBA palettes add opaque colors in undefined slots first, then
    reuse entries that no untouched pixel uses, excluding the background and
    transparency indices. The most frequent drawn colors get the available slots.
    Other colors use the nearest opaque entry.

    Raises:
        TypeError: If `scene` is not a `numpy.ndarray` or `PIL.Image.Image`.
        ValueError: If `scene` is a palette image and a drawn color can neither be
            added to its palette nor mapped to an opaque palette entry.
    """

    @functools.wraps(annotate_func)
    def wrapper(self: Any, scene: ImageType, *args: Any, **kwargs: Any) -> Any:
        """Convert the scene for Pillow drawing and write the result back in place."""
        if isinstance(scene, Image.Image) and scene.mode in ("P", "PA"):
            # `ImageDraw` adds an RGB fill to a `P` palette, which fails once all
            # 256 entries are in use, and rejects it on `PA` scenes.
            original = pillow_to_cv2(scene)
            canvas = cv2_to_pillow(original).convert("RGBA")
            # Alpha records paint even when its RGB equals the transparent pixel.
            canvas.putalpha(0)
            canvas = annotate_func(self, canvas, *args, **kwargs)
            coverage = np.asarray(canvas.getchannel("A"), dtype=np.uint8)
            _paste_annotated_pixels(
                scene=scene,
                original=original,
                annotated=pillow_to_cv2(canvas),
                coverage=coverage,
                reuse_palette_entries=True,
            )
            return scene

        if isinstance(scene, np.ndarray):
            # A view without the singleton axis, so (H, W, 1) grayscale converts
            # like (H, W) and the result is still written into `scene`.
            canvas = (
                scene[:, :, 0] if scene.ndim == 3 and scene.shape[2] == 1 else scene
            )
            scene_pil = cv2_to_pillow(canvas)
            annotated_pil = annotate_func(self, scene_pil, *args, **kwargs)
            if _is_bgra(canvas):
                # `pillow_to_cv2` returns BGR, which a BGRA scene cannot take back.
                annotated_rgba = np.asarray(annotated_pil.convert("RGBA"))
                np.copyto(canvas, annotated_rgba[..., [2, 1, 0, 3]])
            else:
                np.copyto(canvas, pillow_to_cv2(annotated_pil))
            return scene

        if isinstance(scene, Image.Image):
            return cast(ImageType, annotate_func(self, scene, *args, **kwargs))

        raise TypeError(f"Unsupported image type: {type(scene)}")

    return cast(F, wrapper)


def images_to_cv2(
    images: list[npt.NDArray[np.uint8] | Image.Image],
) -> list[npt.NDArray[np.uint8]]:
    """Converts images provided either as Pillow images or OpenCV images into OpenCV
    format.

    Args:
        images: Images to be converted

    Returns:
        List of input images in OpenCV format
            (with order preserved).
    """
    result: list[npt.NDArray[np.uint8]] = []
    for image in images:
        if isinstance(image, Image.Image):
            result.append(pillow_to_cv2(image))
        else:
            result.append(image)
    return result


# Pillow modes that carry one luminance channel, plus modes that reduce to one:
# 1-bit, grayscale with alpha, and 32-bit float. Integer modes deeper than 8 bits
# (`I`, `I;16`, `I;16L`, `I;16B`, `I;16N`) are recognised by their array dtype.
_SINGLE_CHANNEL_MODES = frozenset({"L", "1", "LA", "La", "F"})


def pillow_to_cv2(image: Image.Image) -> npt.NDArray[np.uint8]:
    """Converts Pillow image into OpenCV image, handling RGB -> BGR conversion.

    Every Pillow mode is reduced to an 8-bit layout: an `(H, W)` grayscale array for
    single-channel modes and an `(H, W, 3)` BGR array for everything else. When
    `cv2.imread` reads a grayscale file with its default flags, it returns those
    pixel values in three equal channels. Palette images are expanded to RGB so
    palette indices are resolved to their actual colors, and CMYK ink values are
    converted to color instead of being read as RGB plus an extra channel. Alpha is
    dropped, as `cv2.imread` drops it with its default flags, so RGBA becomes BGR and
    LA becomes grayscale. A premultiplied `La` image is converted to `LA` first, which
    undoes the premultiplication. A 1-bit image becomes `0` and `255`. An integer image
    deeper than 8 bits (`I;16` and its endian variants, or the signed 32-bit `I`) is
    clipped to the 16-bit range and keeps its high byte, as `cv2.imread` does when
    it reads a 16-bit PNG as 8-bit. A 32-bit float image is clipped to `0`-`255`
    the way Pillow's own `convert("L")` clips it.

    Args:
        image: Pillow image in any mode.

    Returns:
        Input image converted to OpenCV format: `uint8` of shape `(H, W)` for
        single-channel modes or `(H, W, 3)` BGR otherwise.

    Examples:
        ```pycon
        >>> from PIL import Image
        >>> from supervision.image.conversion import pillow_to_cv2
        >>> image = Image.new("RGB", (10, 10), color=(255, 0, 0))
        >>> scene = pillow_to_cv2(image)
        >>> scene.shape
        (10, 10, 3)
        >>> scene[0, 0].tolist()
        [0, 0, 255]
        >>> pillow_to_cv2(Image.new("1", (2, 2), color=1)).tolist()
        [[255, 255], [255, 255]]

        ```
    """
    values = np.asarray(image)
    if values.dtype.kind in "iu" and values.dtype.itemsize > 1:
        # Any integer mode deeper than 8 bits, signed or not. Keep the high byte: a
        # 16-bit value cast to uint8 wraps modulo 256 and redraws a bright pixel as
        # a dark one, and a signed or 32-bit value must be clipped before the cast.
        clipped = np.clip(values, 0, np.iinfo(np.uint16).max).astype(np.uint16)
        return cast(npt.NDArray[np.uint8], (clipped >> 8).astype(np.uint8))

    if image.mode in _SINGLE_CHANNEL_MODES:
        # Annotators draw into the returned array, so hand back a writable copy
        # rather than the read-only view `np.asarray` makes of a Pillow buffer.
        if image.mode == "La":
            # Pillow cannot convert premultiplied `La` to `L` directly; going
            # through `LA` first restores the luminance the alpha was multiplied into.
            image = image.convert("LA")
        if image.mode != "L":
            return np.array(image.convert("L"), dtype=np.uint8)
        return np.array(values, dtype=np.uint8)

    if image.mode != "RGB":
        values = np.asarray(image.convert("RGB"))

    if values.size == 0:
        # OpenCV rejects empty arrays; keep the BGR layout and writable result.
        return cast(npt.NDArray[np.uint8], values[..., ::-1].copy())

    scene = cv2.cvtColor(values, cv2.COLOR_RGB2BGR)
    # cvtColor already returns uint8 here, so astype is a no-op other than the
    # full-image copy it forces; copy=False keeps the dtype guard without it.
    return cast(npt.NDArray[np.uint8], scene.astype(np.uint8, copy=False))


def cv2_to_pillow(image: npt.NDArray[np.uint8]) -> Image.Image:
    """Converts an OpenCV image into a Pillow image, reordering channels from OpenCV's
    BGR(A) convention to Pillow's RGB(A).

    Args:
        image: OpenCV image. Accepted shapes:
            - `(H, W)` — grayscale, passed through unchanged.
            - `(H, W, 3)` — BGR, converted to RGB.
            - `(H, W, 4)` — BGRA, converted to RGBA.

    Returns:
        Input image converted to Pillow format.

    Raises:
        ValueError: If `image` is not 2-D or 3-D with 3 or 4 channels.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.image.conversion import cv2_to_pillow
        >>> scene = np.zeros((10, 10, 3), dtype=np.uint8)
        >>> scene[:, :, 2] = 255
        >>> image = cv2_to_pillow(scene)
        >>> image.size
        (10, 10)
        >>> image.getpixel((0, 0))
        (255, 0, 0)

        ```
    """
    if image.ndim == 2:
        return Image.fromarray(np.ascontiguousarray(image))
    if image.ndim == 3 and image.shape[2] == 3:
        # Reversing the channels also handles an empty crop, which
        # `cv2.cvtColor` rejects.
        return Image.fromarray(np.ascontiguousarray(image[..., ::-1]))
    if _is_bgra(image):
        return Image.fromarray(np.ascontiguousarray(image[..., [2, 1, 0, 3]]))
    raise ValueError(f"Expected shape (H,W), (H,W,3), or (H,W,4), got {image.shape}.")
