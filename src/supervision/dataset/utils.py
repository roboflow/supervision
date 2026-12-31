from __future__ import annotations

__all__ = ["check_no_basename_collisions", "train_test_split"]

import contextlib
import copy
import os
import random
import shutil
import warnings
from collections.abc import Callable, Collection, Iterable
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast
from unicodedata import normalize

import numpy as np
import numpy.typing as npt
from PIL import Image, UnidentifiedImageError
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from supervision import _cv2 as cv2
from supervision._cv2._image import _EXIF_ORIENTATION_TAG, _read_pil_source
from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.core import Detections
from supervision.detection.shapes.converters import mask_to_polygons
from supervision.detection.shapes.polygons import (
    approximate_polygon,
    filter_polygons_by_area,
)

_QUARTER_TURN_EXIF_ORIENTATIONS = frozenset({5, 6, 7, 8})
_DATASET_METADATA_FILE_NAMES = frozenset(
    {
        "classes.txt",
        "data.yaml",
        "_annotations.coco.json",
        "_annotations.createml.json",
    }
)
_MAX_NAMED_SKIPPED_FILES = 10


def _read_gif_with_background(image_path: str) -> npt.NDArray[np.uint8] | None:
    """Read a transparent GIF with the colors `cv2.imread` gives it.

    OpenCV paints transparent pixels with the GIF background color, while Pillow keeps
    the color of the transparent palette entry. Returns `None` for any other file.
    """
    with Image.open(image_path) as image:
        transparency = image.info.get("transparency")
        if image.format != "GIF" or transparency is None:
            return None
        background = image.info.get("background", 0)
        if image.mode == "P":
            color = (image.getpalette() or [])[background * 3 : background * 3 + 3]
        else:
            color = [background] * 3
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        if len(color) == 3:
            rgb[np.asarray(image) == transparency] = color
    return np.ascontiguousarray(rgb[..., ::-1])


def _read_image(image_path: str) -> npt.NDArray[np.uint8] | None:
    """Read a dataset image as a BGR array, with OpenCV first and then Pillow.

    Both the check for loadable files and the loading of pixels use this function, so a
    file that passes the check also loads. Returns `None` if neither can read it.
    """
    try:
        image = cv2.imread(image_path)
    except Exception:
        # OpenCV raises instead of returning None for some files, such as huge images.
        image = None
    if image is None:
        try:
            image = _read_gif_with_background(image_path)
            if image is None:
                image = _read_pil_source(image_path, cv2.IMREAD_COLOR)
        except Exception:
            return None
    return cast("npt.NDArray[np.uint8] | None", image)


def _image_file_resolution_wh(image_path: str) -> tuple[int, int]:
    """Return the `(width, height)` at which `_read_image` loads an image file.

    Only the file header is read, which is much faster than decoding the image (#1554).
    Loading applies the EXIF orientation tag, and orientations 5 to 8 turn the image a
    quarter turn, so for those the header's width and height are swapped.
    """
    try:
        with Image.open(image_path) as image:
            width, height = image.size
            orientation = image.getexif().get(_EXIF_ORIENTATION_TAG)
    except UnidentifiedImageError:
        # OpenCV decodes some formats that Pillow cannot identify.
        decoded = _read_image(image_path)
        if decoded is None:
            raise
        return decoded.shape[1], decoded.shape[0]
    if orientation in _QUARTER_TURN_EXIF_ORIENTATIONS:
        return height, width
    return width, height


def _can_open_image(image_path: Path) -> bool:
    """Return whether the dataset image reader can decode a file."""
    return _read_image(str(image_path)) is not None


def _select_image_paths(
    files: Iterable[Path],
    extensions: Collection[str],
    label_suffix: str | None = None,
    stem_key: Callable[[str], str] = str,
) -> tuple[list[str], list[str]]:
    """Split the files of an image folder into images and skipped files.

    A file with a listed extension is taken as an image without reading it. Any
    other file is an image if it can be decoded. Hidden files and known dataset
    metadata files are ignored, as is a label file whose stem matches an image
    of the folder.

    Args:
        files: The files of one folder.
        extensions: Lowercase image extensions, each with its leading dot.
        label_suffix: Extension of the label files that may share the folder.
        stem_key: Maps a file stem to the key that pairs labels with images.

    Returns:
        The sorted image paths and the sorted paths of the skipped files.
    """
    image_paths: list[str] = []
    skipped_paths: list[str] = []
    label_files: list[Path] = []
    for path in files:
        if path.name.startswith(".") or path.name in _DATASET_METADATA_FILE_NAMES:
            continue
        suffix = path.suffix.lower()
        if suffix in extensions:
            image_paths.append(str(path))
        elif suffix == label_suffix:
            label_files.append(path)
        elif _can_open_image(path):
            image_paths.append(str(path))
        else:
            skipped_paths.append(str(path))

    image_stems = {stem_key(Path(image_path).stem) for image_path in image_paths}
    skipped_paths.extend(
        str(path) for path in label_files if stem_key(path.stem) not in image_stems
    )
    return sorted(image_paths), sorted(skipped_paths)


def _warn_skipped_files(skipped_paths: list[str]) -> None:
    """Warn once about all the files that a loader could not load as images."""
    if skipped_paths:
        names = ", ".join(skipped_paths[:_MAX_NAMED_SKIPPED_FILES])
        unnamed_count = len(skipped_paths) - _MAX_NAMED_SKIPPED_FILES
        if unnamed_count > 0:
            names += f", and {unnamed_count} more"
        warnings.warn(
            f"Skipped {len(skipped_paths)} file(s) that could not be loaded as "
            f"images: {names}",
            UserWarning,
            stacklevel=3,
        )


def _validate_flip_idx(flip_idx: object, keypoint_count: int) -> list[int]:
    """Check that a ``flip_idx`` permutes the keypoint indices and return it as ints.

    ``flip_idx`` maps each keypoint to the one it becomes under a horizontal flip, so
    training mirrors a left shoulder into a right one. A repeated or out-of-range
    entry would drop or duplicate a joint in every flipped sample. Shared by
    :class:`~supervision.dataset.core.KeyPointsDataset` and the YOLO pose loader, so
    that a value the dataset accepts is one the loader reads back after export.

    Args:
        flip_idx: The candidate permutation, as a list, tuple or 1D array of
            Python or NumPy integers.
        keypoint_count: The number of keypoints per skeleton, ``K``.

    Returns:
        The permutation as plain Python ints, which the YAML writer emits as plain
            integers rather than tagged NumPy scalars.

    Raises:
        ValueError: If ``flip_idx`` is not a sequence of ``K`` integers forming a
            permutation of ``0..K-1``; booleans and floats are refused.
    """
    values = flip_idx.tolist() if isinstance(flip_idx, np.ndarray) else flip_idx
    # bool subclasses int, so `[True, False]` would otherwise pass as `[1, 0]`;
    # np.bool_ and floats such as `1.0` fail the integer check on their own.
    # Valid: a list or tuple of `keypoint_count` integers naming each index once.
    if (
        # A list or tuple, so the length and the elements can be read safely.
        isinstance(values, (list, tuple))
        # One entry per keypoint, checked before scanning the elements.
        and len(values) == keypoint_count
        # Plain integers only, so the `int(value)` below never truncates a float.
        and all(
            # An integer that is not a bool, for the reason given above.
            isinstance(value, (int, np.integer)) and not isinstance(value, bool)
            for value in values
        )
        # A permutation: no index repeated and none out of range.
        and sorted(int(value) for value in values) == list(range(keypoint_count))
    ):
        return [int(value) for value in values]
    raise ValueError(
        f"`flip_idx` must be a permutation of the {keypoint_count} keypoint "
        f"indices 0..{keypoint_count - 1} given as integers, got {flip_idx!r}."
    )


if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset, KeyPointsDataset
    from supervision.key_points.core import KeyPoints

T = TypeVar("T")

# Per search pass: nearest indexed vertices queried per hole vertex and seam candidates
# that may be tested for a straight line on foreground. The second pass runs only
# when the first finds none.
_SEAM_SEARCH_PASSES = ((8, 64), (64, 1024))
# Vertices attached since the spatial index was built that are searched directly
# instead of triggering an index rebuild.
_RECENT_VERTEX_LIMIT = 512


def _is_hole_contour(polygon: npt.NDArray[np.number]) -> bool:
    """Return whether a traced contour borders a hole rather than an outer boundary.

    Contour tracing walks hole borders in the opposite direction to outer borders, so
    the shoelace sum has a positive sign only for holes.
    """
    x, y = polygon[:, 0].astype(np.int64), polygon[:, 1].astype(np.int64)
    return bool(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0)


def _group_holes_by_outer(
    mask: npt.NDArray[np.bool_], polygons: list[npt.NDArray[np.number]]
) -> list[tuple[npt.NDArray[np.number], list[npt.NDArray[np.number]]]]:
    """Pair every outer contour with the hole contours of its connected component.

    A contour lies on foreground pixels, so its first point carries the label of the
    component it belongs to. Holes whose outer contour is absent from `polygons` (for
    example, filtered out by area) are dropped with it.
    """
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    outers: dict[int, npt.NDArray[np.number]] = {}
    holes: dict[int, list[npt.NDArray[np.number]]] = {}
    for polygon in polygons:
        x, y = polygon[0]
        label = int(labels[y, x])
        if _is_hole_contour(polygon):
            holes.setdefault(label, []).append(polygon)
        else:
            outers[label] = polygon
    return [(outer, holes.get(label, [])) for label, outer in outers.items()]


def _is_segment_inside_mask(
    mask: npt.NDArray[np.bool_],
    start: npt.NDArray[np.number],
    end: npt.NDArray[np.number],
) -> bool:
    """Return whether every pixel under the segment `start`-`end` is foreground.

    Grid crossings split the line into intervals that each occupy one pixel cell. A
    crossing or interval on a cell border checks both sides, independent of rasterizer
    tie-breaking.
    """
    (x0, y0), (x1, y1) = np.asarray([start, end], dtype=np.float64)
    dx, dy = x1 - x0, y1 - y0
    first_x = int(np.floor(min(x0, x1) - 0.5)) + 1
    stop_x = int(np.ceil(max(x0, x1) - 0.5))
    first_y = int(np.floor(min(y0, y1) - 0.5)) + 1
    stop_y = int(np.ceil(max(y0, y1) - 0.5))
    x_boundaries = np.arange(first_x, stop_x, dtype=np.float64) + 0.5
    y_boundaries = np.arange(first_y, stop_y, dtype=np.float64) + 0.5
    x_crossings = (x_boundaries - x0) / dx if dx else np.empty(0)
    y_crossings = (y_boundaries - y0) / dy if dy else np.empty(0)
    events = np.unique(np.concatenate(([0.0, 1.0], x_crossings, y_crossings)))
    midpoints = (events[:-1] + events[1:]) / 2
    ratios = np.concatenate((events, midpoints))
    xs, ys = x0 + dx * ratios, y0 + dy * ratios
    low_x = np.floor(xs + (0.5 - 1e-6)).astype(np.intp)
    low_y = np.floor(ys + (0.5 - 1e-6)).astype(np.intp)
    high_x = np.floor(xs + (0.5 + 1e-6)).astype(np.intp)
    high_y = np.floor(ys + (0.5 + 1e-6)).astype(np.intp)
    height, width = mask.shape
    # A sample outside the mask leaves the foreground; lookups would wrap or raise.
    if (
        # Either side of a sample falls off the left or right edge.
        (low_x < 0).any()
        or (high_x >= width).any()
        # Either side of a sample falls off the top or bottom edge.
        or (low_y < 0).any()
        or (high_y >= height).any()
    ):
        return False
    # True when every pixel cell each sample touches is foreground.
    return bool(
        # Cells around a sample: four at a grid corner, two on an edge, one inside.
        mask[low_y, low_x].all()
        and mask[low_y, high_x].all()
        and mask[high_y, high_x].all()
        and mask[high_y, low_x].all()
    )


def _seam_candidates(
    points: npt.NDArray[np.number],
    hole: npt.NDArray[np.intp],
    tree: cKDTree,
    members: npt.NDArray[np.intp],
    recent: list[int],
    neighbour_count: int,
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]:
    """Pair each vertex of `hole` with its nearest already attached vertices.

    The attached vertices are `members`, held in `tree`, and the `recent` ones added
    since, which are measured directly. Returns the hole vertex, the attached vertex
    (both as indices into `points`) and the length of every candidate seam.
    """
    count = min(neighbour_count, len(members))
    distances, neighbours = tree.query(points[hole].astype(np.float64), k=count)
    distances = np.asarray(distances).reshape(len(hole), count)
    targets = members[np.asarray(neighbours).reshape(len(hole), count)]
    sources = np.broadcast_to(hole[:, np.newaxis], targets.shape)
    if not recent:
        return sources.ravel(), targets.ravel(), distances.ravel()
    recent_targets = np.asarray(recent)
    offsets = points[hole][:, np.newaxis, :] - points[recent_targets][np.newaxis, :, :]
    recent_distances = np.hypot(offsets[..., 0], offsets[..., 1])
    return (
        np.concatenate([sources.ravel(), np.repeat(hole, len(recent))]),
        np.concatenate([targets.ravel(), np.tile(recent_targets, len(hole))]),
        np.concatenate([distances.ravel(), recent_distances.ravel()]),
    )


class _SeamNotFoundError(ValueError):
    """No candidate seam from a mask hole stays on foreground pixels."""


def _find_seam(
    mask: npt.NDArray[np.bool_],
    points: npt.NDArray[np.number],
    hole: npt.NDArray[np.intp],
    tree: cKDTree,
    members: npt.NDArray[np.intp],
    recent: list[int],
) -> tuple[int, int]:
    """Find the shortest seam from `hole` to the attached vertices on foreground.

    Candidates are tried in order of length. The nearest fallback is validated by the
    same straight-line test; unsafe candidates fail instead of corrupting the mask.

    Raises:
        _SeamNotFoundError: If no bounded candidate seam stays within foreground pixels.
    """
    for neighbour_count, max_checks in _SEAM_SEARCH_PASSES:
        sources, targets, lengths = _seam_candidates(
            points, hole, tree, members, recent, neighbour_count
        )
        for index in np.argsort(lengths, kind="stable")[:max_checks]:
            source, target = int(sources[index]), int(targets[index])
            if _is_segment_inside_mask(mask, points[source], points[target]):
                return source, target
    sources, targets, lengths = _seam_candidates(points, hole, tree, members, recent, 1)
    nearest = int(np.argmin(lengths))
    source, target = int(sources[nearest]), int(targets[nearest])
    if _is_segment_inside_mask(mask, points[source], points[target]):
        return source, target
    raise _SeamNotFoundError("No foreground-contained seam found for a mask hole.")


def _splice_holes_in_order(
    mask: npt.NDArray[np.bool_],
    outer: npt.NDArray[np.number],
    holes: list[npt.NDArray[np.number]],
) -> npt.NDArray[np.number]:
    """Splice hole contours into an outer contour along seams that stay on foreground.

    Holes are attached in order, each along the shortest straight seam on foreground
    pixels of `mask` to the outer contour or to a hole attached before it. A seam is
    walked out and back, so it adds no area and the result is one closed polygon whose
    filled area excludes the holes under both even-odd and non-zero fill rules. The
    attached vertices stay in one spatial index that is rebuilt only after
    `_RECENT_VERTEX_LIMIT` new vertices, not once per hole.
    """
    contours = [outer, *holes]
    sizes = np.array([len(contour) for contour in contours])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    points = np.concatenate(contours)
    owners = np.repeat(np.arange(len(contours)), sizes)

    members = np.arange(sizes[0])
    tree = cKDTree(points[members])
    recent: list[int] = []
    # entry[c] is the vertex where hole c joins its parent, and children[p] lists the
    # (vertex of p, hole) pairs hanging from contour p.
    entry = {0: 0}
    children: dict[int, list[tuple[int, int]]] = {}
    for contour in range(1, len(contours)):
        hole = np.arange(starts[contour], starts[contour + 1])
        source, target = _find_seam(mask, points, hole, tree, members, recent)
        entry[contour] = source
        children.setdefault(int(owners[target]), []).append((target, contour))
        recent.extend(hole.tolist())
        if len(recent) > _RECENT_VERTEX_LIMIT:
            members = np.concatenate([members, recent])
            tree = cKDTree(points[members])
            recent = []

    # Walk each contour from its entry vertex; right after a vertex that a child hangs
    # from, walk the child's tour and return to that vertex. Tours expand on a stack
    # instead of by recursion, so a long chain of holes cannot hit the recursion limit.
    chunks: list[npt.NDArray[np.intp]] = []
    stack: list[npt.NDArray[np.intp] | int] = [0]
    while stack:
        item = stack.pop()
        if isinstance(item, np.ndarray):
            chunks.append(item)
            continue
        size = int(sizes[item])
        first_vertex = entry[item] - int(starts[item])
        ring = (np.arange(size) + first_vertex) % size + starts[item]
        if item:
            ring = np.append(ring, ring[0])
        hanging = sorted(
            ((vertex - int(starts[item]) - first_vertex) % size, child)
            for vertex, child in children.get(item, [])
        )
        tour: list[npt.NDArray[np.intp] | int] = []
        cursor = 0
        for position, child in hanging:
            tour.extend(
                [ring[cursor : position + 1], child, ring[position : position + 1]]
            )
            cursor = position + 1
        tour.append(ring[cursor:])
        stack.extend(reversed(tour))
    return points[np.concatenate(chunks)]


def _bridge_holes(
    mask: npt.NDArray[np.bool_],
    outer: npt.NDArray[np.number],
    holes: list[npt.NDArray[np.number]],
) -> npt.NDArray[np.number]:
    """Splice holes into an outer contour, retrying top-down if their order fails.

    A seam can only reach the outer contour or a hole attached earlier, so a hole
    enclosed by one listed after it has no seam, and backends list contours in
    different orders. Top-down order attaches the enclosing hole first. It is only the
    retry because the seam search is bounded, so neither order suits every mask, and a
    mask the given order can bridge keeps the polygon that order produces.

    Raises:
        _SeamNotFoundError: If no candidate seam stays on foreground in either order.
    """
    try:
        return _splice_holes_in_order(mask=mask, outer=outer, holes=holes)
    except _SeamNotFoundError:
        top_down = sorted(holes, key=lambda hole: (hole[:, 1].min(), hole[:, 0].min()))
        return _splice_holes_in_order(mask=mask, outer=outer, holes=top_down)


def approximate_mask_with_polygons(
    mask: npt.NDArray[np.bool_],
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.0,
    bridge_holes: bool = False,
) -> list[npt.NDArray[np.number]]:
    """Filter mask polygons by area and optionally simplify them.

    The default `approximation_percentage=0.0` preserves the original contour unless
    callers explicitly ask for simplification. Hole contours are filtered and
    simplified like any other polygon, then either returned as extra polygons or,
    with `bridge_holes=True`, spliced into their outer contour.

    Args:
        mask: Boolean mask of shape `(H, W)`.
        min_image_area_percentage: Minimum polygon area as a fraction of the image
            area. Ignored when the mask yields a single polygon.
        max_image_area_percentage: Maximum polygon area as a fraction of the image
            area.
        approximation_percentage: Fraction of polygon points to remove.
        bridge_holes: If `True`, each hole is joined to its outer contour, or to a
            hole already joined, by a zero-width seam along foreground pixels, so a
            mask with holes yields one polygon per connected component instead of
            one extra polygon per hole. A component whose simplified contours
            leave no seam on foreground is joined from its traced contours and so
            is returned unsimplified.

    Returns:
        A list of polygons, each of shape `(N, 2)`.

    Raises:
        ValueError: If no candidate seam stays within foreground pixels when
            `bridge_holes=True`, even between the traced contours.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.dataset.utils import approximate_mask_with_polygons
        >>> mask = np.zeros((9, 9), dtype=bool)
        >>> mask[1:8, 1:8] = True
        >>> mask[3:6, 3:6] = False
        >>> len(approximate_mask_with_polygons(mask))
        2
        >>> len(approximate_mask_with_polygons(mask, bridge_holes=True))
        1

        ```
    """
    height, width = mask.shape
    image_area = height * width
    minimum_detection_area = min_image_area_percentage * image_area
    maximum_detection_area = max_image_area_percentage * image_area

    polygons = cast(list[npt.NDArray[np.number]], mask_to_polygons(mask=mask))
    if len(polygons) == 1:
        polygons = filter_polygons_by_area(
            polygons=polygons, min_area=None, max_area=maximum_detection_area
        )
    else:
        polygons = filter_polygons_by_area(
            polygons=polygons,
            min_area=minimum_detection_area,
            max_area=maximum_detection_area,
        )
    if bridge_holes and any(_is_hole_contour(polygon) for polygon in polygons):
        bridged_polygons = []
        for outer, holes in _group_holes_by_outer(mask=mask, polygons=polygons):
            simplified_outer = approximate_polygon(
                polygon=outer, percentage=approximation_percentage
            )
            simplified_holes = [
                approximate_polygon(polygon=hole, percentage=approximation_percentage)
                for hole in holes
            ]
            bridged = simplified_outer
            if simplified_holes:
                try:
                    bridged = _bridge_holes(
                        mask=mask, outer=simplified_outer, holes=simplified_holes
                    )
                except _SeamNotFoundError:
                    # Simplifying can drop every vertex where a hole comes close to
                    # the outline, so no straight seam stays on foreground. The
                    # traced contours run along foreground pixels, so join those.
                    bridged = _bridge_holes(mask=mask, outer=outer, holes=holes)
            bridged_polygons.append(bridged)
        return bridged_polygons
    return [
        approximate_polygon(polygon=polygon, percentage=approximation_percentage)
        for polygon in polygons
    ]


def _index_class_names(names: Iterable[str]) -> tuple[list[str], dict[str, int]]:
    """Assign zero-based IDs in sorted, unique class-name order.

    Args:
        names: Labels collected from the annotations.

    Returns:
        The ordered class list and the index of each class name in it.

    Example:
        ```pycon
        >>> _index_class_names(["dog", "cat", "dog"])[0]
        ['cat', 'dog']

        ```
    """
    classes = sorted(set(names))
    return classes, {name: index for index, name in enumerate(classes)}


def _check_class_index(
    class_index: int | np.integer[Any], detection_index: int, class_count: int
) -> None:
    """Reject indices that cannot identify a class in the export list.

    Args:
        class_index: Class ID used as a zero-based list index.
        detection_index: Position of the detection in the export batch.
        class_count: Number of classes in the export list.

    Raises:
        ValueError:
            - If the class ID is outside the export list's bounds.

    Example:
        ```pycon
        >>> _check_class_index(class_index=1, detection_index=0, class_count=2)

        ```
    """
    if class_index < 0 or class_index >= class_count:
        class_id = int(class_index)
        raise ValueError(
            f"class_id {class_id} at detection index {detection_index} is out of "
            f"range for classes list of length {class_count}."
        )


def merge_class_lists(class_lists: list[list[str]]) -> list[str]:
    """Merge multiple lists of class names into a single deduplicated, sorted list.

    Args:
        class_lists: A list of class name lists to merge.

    Returns:
        A sorted list of unique class names across all input lists.

    Examples:
        ```pycon
        >>> from supervision.dataset.utils import merge_class_lists
        >>> merge_class_lists([["dog", "cat"], ["cat", "person"]])
        ['cat', 'dog', 'person']

        ```
    """
    unique_classes = set()

    for class_list in class_lists:
        for class_name in class_list:
            unique_classes.add(class_name)

    return sorted(list(unique_classes))


def build_class_index_mapping(
    source_classes: list[str], target_classes: list[str]
) -> dict[int, int]:
    """Build an index mapping from source classes to their positions in target classes.

    Args:
        source_classes: Ordered list of source class names.
        target_classes: Ordered list of target class names. Every class in
            ``source_classes`` must be present in ``target_classes``.

    Returns:
        A dictionary mapping each source class index to its corresponding target
        class index. Repeated target names use their first occurrence.

    Raises:
        ValueError: If any class in ``source_classes`` is not found in
            ``target_classes``.

    Examples:
        ```pycon
        >>> from supervision.dataset.utils import build_class_index_mapping
        >>> mapping = build_class_index_mapping(
        ...     source_classes=["dog", "cat"],
        ...     target_classes=["cat", "dog", "person"],
        ... )
        >>> mapping == {0: 1, 1: 0}
        True

        ```
    """
    index_mapping: dict[int, int] = {}

    target_indices: dict[str, int] = {}
    for target_index, class_name in enumerate(target_classes):
        target_indices.setdefault(class_name, target_index)

    for i, class_name in enumerate(source_classes):
        if class_name not in target_indices:
            raise ValueError(
                f"Class {class_name} not found in target classes. "
                "source_classes must be a subset of target_classes."
            )
        index_mapping[i] = target_indices[class_name]

    return index_mapping


def map_detections_class_id(
    source_to_target_mapping: dict[int, int], detections: Detections
) -> Detections:
    """Remap the ``class_id`` of detections onto a merged or transformed class list.

    The detection counterpart of
    :func:`~supervision.dataset.utils.map_key_points_class_id`, used by
    :meth:`~supervision.dataset.core.DetectionDataset.merge`.

    Args:
        source_to_target_mapping: Mapping from the source class index to the
            index of the same class in the target list.
        detections: The detections to remap; not mutated.

    Returns:
        A copy of ``detections`` carrying the remapped ``class_id``.

    Raises:
        ValueError: If ``detections.class_id`` is None.
        ValueError: If ``detections.class_id`` contains a class id not present
            in ``source_to_target_mapping``.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> from supervision.dataset.utils import map_detections_class_id
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     class_id=np.array([0]),
        ... )
        >>> remapped = map_detections_class_id({0: 2}, detections)
        >>> remapped.class_id.tolist()
        [2]

        ```
    """
    if detections.class_id is None:
        raise ValueError("Detections must have class_id attribute.")
    if set(np.unique(detections.class_id)) - set(source_to_target_mapping.keys()):
        raise ValueError(
            "Detections class_id must be a subset of source_to_target_mapping keys."
        )

    detections_copy = copy.deepcopy(detections)

    if len(detections) > 0:
        detections_copy.class_id = np.vectorize(source_to_target_mapping.get)(
            detections_copy.class_id
        )

    return detections_copy


def map_key_points_class_id(
    source_to_target_mapping: dict[int, int], key_points: KeyPoints
) -> KeyPoints:
    """Remap the ``class_id`` of key points onto a merged class list.

    The keypoint counterpart of
    :func:`~supervision.dataset.utils.map_detections_class_id`, used by
    :meth:`~supervision.dataset.core.KeyPointsDataset.merge`. Unlike the
    detection version it also drops ``data['class_name']``: after remapping, the
    stored names would describe the old class indices, so the copy carries none
    rather than stale ones until
    :class:`~supervision.dataset.core.KeyPointsDataset` re-derives them from the
    merged class list.

    Args:
        source_to_target_mapping: Mapping from the source class index to the
            index of the same class in the merged list.
        key_points: The key points to remap; not mutated.

    Returns:
        A copy carrying the remapped ``class_id`` and no ``data['class_name']``.

    Raises:
        ValueError: If the key points carry no ``class_id``.
        ValueError: If the key points hold a class id missing from the mapping.
    """
    if key_points.class_id is None:
        raise ValueError("KeyPoints must have class_id attribute.")
    if set(np.unique(key_points.class_id)) - set(source_to_target_mapping.keys()):
        raise ValueError(
            "KeyPoints class_id must be a subset of source_to_target_mapping keys."
        )

    key_points_copy = copy.deepcopy(key_points)
    if len(key_points_copy) > 0 and key_points_copy.class_id is not None:
        key_points_copy.class_id = np.vectorize(source_to_target_mapping.get)(
            key_points_copy.class_id
        )
        key_points_copy.data.pop(CLASS_NAME_DATA_FIELD, None)
    return key_points_copy


def check_no_basename_collisions(
    image_paths: list[str],
    key: Callable[[str], str],
    output_kind: str,
) -> None:
    """Raise if two image paths would be written to the same output file.

    Dataset image paths may share a basename when they originate from different
    directories (a legal, common state after
    :meth:`~supervision.dataset.core.DetectionDataset.merge`).
    Exporting them into a single flat output directory keyed on the basename or
    stem would silently overwrite one file with another and mispair images with
    their annotations. This guard detects such collisions before any file is
    written and names the colliding source paths. It compares output names
    after Unicode normalization and case folding.

    Args:
        image_paths: The dataset image paths about to be written.
        key: Maps an image path to the output file name it would be written to.
        output_kind: Human-readable description of the output (e.g. ``"image"``
            or ``"YOLO annotation"``) used in the error message.

    Raises:
        ValueError: If two image paths map to the same output file name.

    Examples:
        ```pycon
        >>> from pathlib import Path
        >>> from supervision.dataset.utils import check_no_basename_collisions
        >>> check_no_basename_collisions(
        ...     ["a/img.jpg", "b/img.jpg"], lambda p: Path(p).name, "image"
        ... )
        Traceback (most recent call last):
        ...
        ValueError: Cannot export dataset: image paths 'a/img.jpg' and ...

        ```
    """
    seen: dict[str, tuple[str, str]] = {}
    for image_path in image_paths:
        output_name = key(image_path)
        # Order combining marks before case folding can turn them into letters.
        normalized = normalize("NFC", normalize("NFD", output_name).casefold())
        if normalized in seen:
            first_name, first_path = seen[normalized]
            raise ValueError(
                f"Cannot export dataset: image paths {first_path!r} and "
                f"{image_path!r} both map to {output_kind} file {first_name!r}. "
                "Ensure all output paths are unique before exporting. "
                "Rename one of the two files."
            )
        seen[normalized] = (output_name, image_path)


def _check_image_destinations(
    image_paths: list[str],
    destination: Callable[[str], Path],
    *,
    file_backed: bool = True,
    allow_shared_in_place: bool = False,
) -> None:
    """Check all existing image destinations before writing any images.

    Args:
        image_paths: Image paths to export.
        destination: Map each source path to its output path.
        file_backed: Whether the paths name source files that must be protected.
        allow_shared_in_place: Allow flat exports to reuse aliases of their
            own sources when neither file needs to be copied.

    Raises:
        ValueError: If a destination link points to a missing file or through
            a non-directory, a copy could overwrite another source, or two
            destinations share a file or cannot be distinguished without IDs.
        OSError: If other filesystem errors prevent checking the paths.

    Examples:
        ```pycon
        >>> from pathlib import Path
        >>> import tempfile
        >>> from supervision.dataset.utils import _check_image_destinations
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     first, second = Path(tmp, "a.png"), Path(tmp, "b.png")
        ...     first.touch()
        ...     second.touch()
        ...     output = Path(tmp, "out")
        ...     output.mkdir()
        ...     (output / first.name).hardlink_to(second)
        ...     _check_image_destinations(
        ...         [str(first), str(second)], lambda path: output / Path(path).name
        ...     )
        Traceback (most recent call last):
        ...
        ValueError: Export would overwrite another source image: ...

        ```
    """
    sources = {}
    if file_backed:
        for image_path in image_paths:
            source = Path(image_path).stat()
            sources[image_path] = (source.st_dev, source.st_ino)
    source_ids = set(sources.values())

    destinations = set()
    for image_path in image_paths:
        target = destination(image_path)
        try:
            existing = target.stat()
        except OSError as error:
            # A non-directory component of a link target can surface as
            # ERROR_INVALID_NAME on Windows instead of NotADirectoryError.
            # The target cannot be reached, which for a link means it dangles.
            missing_target = (
                # Portable errors: target or a parent missing, or a parent is a file.
                isinstance(error, (FileNotFoundError, NotADirectoryError))
                # Windows spelling above; `winerror` exists only there, hence `getattr`.
                or getattr(error, "winerror", None) == 123
            )
            if missing_target and target.is_symlink():
                raise ValueError(
                    f"Cannot export through a dangling link: {target}."
                ) from None
            if isinstance(error, FileNotFoundError):
                continue
            raise

        identity = (existing.st_dev, existing.st_ino)
        if file_backed and not existing.st_ino:
            # Windows path equality folds case even in case-sensitive directories.
            if target.resolve().parts == Path(image_path).resolve().parts:
                continue
            raise ValueError(
                "Cannot verify whether export would overwrite another source image: "
                f"{target}."
            )
        if identity in source_ids:
            if identity != sources[image_path]:
                raise ValueError(
                    f"Export would overwrite another source image: {target}."
                )
            if allow_shared_in_place:
                continue
        if identity in destinations:
            if not existing.st_ino:
                raise ValueError(
                    f"Cannot verify distinct destinations without inode IDs: {target}."
                )
            raise ValueError(f"Two images share the same destination: {target}.")
        destinations.add(identity)


def save_dataset_images(
    dataset: DetectionDataset | KeyPointsDataset,
    images_directory_path: str,
    show_progress: bool = False,
) -> None:
    """Save all images from a dataset to a directory.

    Image files are copied with ``shutil.copyfile``. An image file that is
    already at its destination, because the images are exported into the folder
    they were loaded from, is left where it is.

    Args:
        dataset: The dataset whose images are saved.
        images_directory_path: Destination directory path; created
            automatically if it does not exist.
        show_progress: If ``True``, display a tqdm progress bar while
            saving images.

    Raises:
        ValueError: If basenames match after case folding or existing destinations
            fail the checks for links and file identities.

    Examples:
        ```pycon
        >>> from supervision.dataset.core import DetectionDataset
        >>> from supervision.dataset.utils import save_dataset_images
        >>> dataset = DetectionDataset(classes=["cat"], images=[], annotations={})
        >>> save_dataset_images(dataset, "/tmp/images")

        ```
    """
    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: Path(image_path).name,
        output_kind="image",
    )
    directory = Path(images_directory_path)
    resolved_directory = directory.resolve()
    if resolved_directory.exists():
        _check_image_destinations(
            image_paths=dataset.image_paths,
            destination=lambda path: resolved_directory / Path(path).name,
            allow_shared_in_place=True,
        )
    directory.mkdir(parents=True, exist_ok=True)
    for image_path in tqdm(
        dataset.image_paths,
        desc="Saving images",
        disable=not show_progress,
    ):
        final_path = os.path.join(images_directory_path, Path(image_path).name)
        # Exporting into the folder the image was loaded from leaves it where it
        # is, as `ClassificationDataset.as_folder_structure` does.
        with contextlib.suppress(shutil.SameFileError):
            shutil.copyfile(image_path, final_path)


def _train_split_index(length: int, train_ratio: float) -> int:
    """Returns how many of `length` items belong to the train part.

    The evaluated ratio's decimal representation is multiplied exactly, so
    `90 * 0.7` gives `63` instead of the `62` that floating-point multiplication
    floors to. The previous floating-point result is retained when it is larger,
    preserving computed ratios such as `1 / 3` for three items. A NumPy scalar
    ratio enters that floating-point product as the Python float of its decimal,
    so a low-precision ratio such as `np.float16(0.5)` neither rounds nor
    overflows the item count.

    Args:
        length: The number of items to split.
        train_ratio: The train fraction, already validated to lie in `[0, 1]`.

    Returns:
        The number of leading items that go to the train part.
    """
    # A zero-dimensional array is unwrapped to its NumPy scalar first, so that
    # `np.array(0.7, dtype=np.float32)` reads like `np.float32(0.7)`.
    if isinstance(train_ratio, np.ndarray) and train_ratio.ndim == 0:
        train_ratio = train_ratio[()]
    # `str` of a NumPy float gives the shortest decimal for its own precision,
    # so `np.float32(0.7)` reads as 0.7 and not as its float64 widening.
    if isinstance(train_ratio, np.floating):
        decimal = str(train_ratio)
    else:
        decimal = str(float(train_ratio))
    # NumPy 2 multiplies in the scalar's own dtype, so `4095 * np.float16(0.5)`
    # rounds 4095 up to 4096 and `70000 * np.float16(0.5)` overflows. Its decimal,
    # not its float64 widening, keeps `np.float16(0.7)` from reading as 0.70019.
    if isinstance(train_ratio, np.generic) and train_ratio.dtype.itemsize <= 8:
        train_ratio = float(decimal)
    return max(int(length * train_ratio), int(Fraction(decimal) * length))


def train_test_split(
    data: list[T],
    train_ratio: float = 0.8,
    random_state: int | None = None,
    shuffle: bool = True,
) -> tuple[list[T], list[T]]:
    """Splits the data into two parts using the provided train_ratio.

    Args:
        data: The data to split.
        train_ratio: The ratio of the training set to the entire dataset, within
            the inclusive range `[0, 1]`. `0` sends everything to the second part
            and `1` sends everything to the first.
        random_state: The seed for the random number generator.
        shuffle: Whether to shuffle the data before splitting.

    Returns:
        The split data. The input list is copied and never mutated.

    Raises:
        ValueError: If `train_ratio` is outside `[0, 1]`.
        ValueError: If `train_ratio` is not a finite number.

    Examples:
        ```pycon
        >>> train, test = train_test_split(
        ...     [1, 2, 3, 4, 5], train_ratio=0.6, random_state=0
        ... )
        >>> len(train), len(test)
        (3, 2)

        ```
    """
    # NaN fails both comparisons, so it is rejected here together with ±inf and
    # out-of-range values, before any shuffling or slicing happens.
    if not 0.0 <= train_ratio <= 1.0:
        raise ValueError(
            "Expected a split ratio within the inclusive range [0, 1], "
            f"got {train_ratio!r}."
        )

    rng = random.Random(random_state)  # noqa: S311 — dataset split, not cryptographic
    if shuffle:
        data = list(data)
        rng.shuffle(data)
    else:
        data = list(data)  # copy to guarantee non-mutation

    split_index = _train_split_index(len(data), train_ratio)
    return data[:split_index], data[split_index:]
