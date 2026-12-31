from __future__ import annotations

import warnings
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import numpy.typing as npt
from tqdm.auto import tqdm

from supervision.config import (
    AREA_DATA_FIELD,
    COCO_RAW_SEGMENTATION,
    ORIENTED_BOX_COORDINATES,
)
from supervision.dataset.utils import (
    _image_file_resolution_wh,
    _SeamNotFoundError,
    approximate_mask_with_polygons,
    check_no_basename_collisions,
    map_detections_class_id,
)
from supervision.detection.core import Detections
from supervision.detection.shapes._footprints import _oriented_box_corners
from supervision.detection.shapes.boxes import obb_polygon_area
from supervision.detection.shapes.converters import (
    MIN_POLYGON_POINT_COUNT,
    mask_to_polygons,
    mask_to_rle,
    polygon_to_mask,
    rle_to_mask,
)
from supervision.detection.shapes.masks import (
    contains_holes,
    contains_multiple_segments,
)
from supervision.io.file import read_json_file, save_json_file
from supervision.utils.internal import SupervisionWarnings

try:
    from pycocotools import mask as coco_mask
except ImportError:
    _IS_PYCOCOTOOLS_AVAILABLE = False
else:
    _IS_PYCOCOTOOLS_AVAILABLE = True

if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset

CocoDict = dict[str, Any]

_COCO_MISSING_CLASS_ID = "Detections must include class_id for COCO export."

#: Warning shown when an omitted ``mask_rasterizer`` decides how polygons are filled.
_MASK_RASTERIZER_DEFAULT_WARNING = (
    "Loading COCO polygon segmentation without an explicit `mask_rasterizer` is "
    "deprecated in `0.32.0`. The default changes from 'supervision' (rounded "
    "vertices, inclusive integer fill) to 'pycocotools' (COCO reference "
    "rasterization) no earlier than `0.35.0`. Pass mask_rasterizer='supervision' "
    "to keep the current masks, or mask_rasterizer='pycocotools' to match COCO "
    'evaluation masks (install it with: pip install "supervision[coco]").'
)


def coco_categories_to_classes(coco_categories: list[CocoDict]) -> list[str]:
    """Extract and sort class names from COCO ``categories`` entries by category id.

    Args:
        coco_categories: List of COCO category dictionaries, each containing
            at least ``id`` and ``name`` keys.

    Returns:
        A list of class names ordered by ascending category id.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import coco_categories_to_classes
        >>> categories = [
        ...     {"id": 2, "name": "dog"},
        ...     {"id": 1, "name": "cat"}
        ... ]
        >>> coco_categories_to_classes(categories)
        ['cat', 'dog']

        ```
    """
    return [
        category["name"]
        for category in sorted(coco_categories, key=lambda category: category["id"])
    ]


def _check_unique_ids(records: list[CocoDict], kind: str) -> None:
    """Reject ambiguous annotation references before indexing COCO records.

    Args:
        records: Image or category definitions from one COCO file.
        kind: Record type to include in the diagnostic.

    Raises:
        ValueError: If two definitions share an ID.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import _check_unique_ids
        >>> _check_unique_ids([{"id": 0}, {"id": 7}], "image")
        >>> _check_unique_ids([{"id": 0}, {"id": 0}], "image")
        Traceback (most recent call last):
            ...
        ValueError: COCO data contains duplicate image ID 0.

        ```
    """
    seen: set[int] = set()
    for record in records:
        record_id = record["id"]
        if record_id in seen:
            raise ValueError(f"COCO data contains duplicate {kind} ID {record_id!r}.")
        seen.add(record_id)


def build_coco_class_index_mapping(
    coco_categories: list[CocoDict], target_classes: list[str]
) -> dict[int, int]:
    """Build a mapping from COCO category id to internal target class index.

    Matches each class name in ``target_classes`` to its corresponding COCO category
    in ``coco_categories``. Source categories not present in ``target_classes`` are
    omitted from the resulting mapping. Every name in ``target_classes`` must exist in
    ``coco_categories``; otherwise, a ``KeyError`` is raised.

    Categories that share a name are matched in ascending id order: the n-th
    occurrence of the name in ``target_classes`` takes the n-th category with it.
    When ``target_classes`` repeats a name more often than ``coco_categories`` has
    categories with it, the surplus occurrences reuse the last of those categories,
    so its id maps to the index of the last occurrence.

    Args:
        coco_categories: List of COCO category dictionaries, each containing
            ``id`` and ``name`` keys.
        target_classes: Ordered list of target class names representing internal
            class indices (0-indexed).

    Returns:
        A dictionary mapping COCO ``category_id`` (source id) to the target
        class index (0-indexed position in ``target_classes``).

    Raises:
        ValueError: If category IDs are not unique.
        KeyError: If a class name in ``target_classes`` is not found in
            ``coco_categories``.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import build_coco_class_index_mapping
        >>> categories = [
        ...     {"id": 1, "name": "cat"},
        ...     {"id": 2, "name": "dog"}
        ... ]
        >>> target = ["dog", "cat"]
        >>> build_coco_class_index_mapping(categories, target) == {2: 0, 1: 1}
        True

        ```
    """
    _check_unique_ids(coco_categories, "category")
    category_ids_by_name: dict[str, list[int]] = {}
    for category in sorted(coco_categories, key=lambda category: category["id"]):
        category_ids_by_name.setdefault(category["name"], []).append(category["id"])

    class_index_mapping: dict[int, int] = {}
    for target_class_index, target_class_name in enumerate(target_classes):
        category_ids = category_ids_by_name[target_class_name]
        # Categories may share a name. Hand their ids out in ascending order so each
        # one gets its own class index, and keep the last id for any further repeats
        # of the name in `target_classes`.
        category_id = category_ids[0]
        if len(category_ids) > 1:
            category_ids.pop(0)
        class_index_mapping[category_id] = target_class_index
    return class_index_mapping


def classes_to_coco_categories(classes: list[str]) -> list[CocoDict]:
    """Convert a list of class names to COCO ``categories`` entries.

    Category ids are emitted 1-indexed to comply with the COCO specification
    and tools such as CVAT, which require ``category_id`` values to start at
    ``1``. The id assigned to the class at position ``class_index`` is
    ``class_index + 1``, keeping it consistent with the ``category_id`` written
    by :func:`~supervision.dataset.formats.coco.detections_to_coco_annotations`.

    Args:
        classes: Class names ordered by their internal (0-indexed) class id.

    Returns:
        A list of COCO category dictionaries with 1-indexed ``id`` values.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import classes_to_coco_categories
        >>> classes_to_coco_categories(classes=["cat", "dog"])
        [{'id': 1, 'name': 'cat', 'supercategory': 'common-objects'},
         {'id': 2, 'name': 'dog', 'supercategory': 'common-objects'}]

        ```
    """
    return [
        {
            "id": class_index + 1,
            "name": class_name,
            "supercategory": "common-objects",
        }
        for class_index, class_name in enumerate(classes)
    ]


def group_coco_annotations_by_image_id(
    coco_annotations: list[CocoDict],
) -> dict[int, list[CocoDict]]:
    """Group COCO annotation dictionaries by their associated ``image_id``.

    Args:
        coco_annotations: List of COCO annotation dictionaries, each containing
            an ``image_id`` key.

    Returns:
        A dictionary mapping each ``image_id`` to a list of annotations belonging
        to that image.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import (
        ...     group_coco_annotations_by_image_id,
        ... )
        >>> annotations = [
        ...     {"id": 1, "image_id": 10, "bbox": [0, 0, 50, 50]},
        ...     {"id": 2, "image_id": 20, "bbox": [10, 10, 30, 30]},
        ...     {"id": 3, "image_id": 10, "bbox": [5, 5, 40, 40]},
        ... ]
        >>> groups = group_coco_annotations_by_image_id(annotations)
        >>> sorted(groups.keys())
        [10, 20]
        >>> len(groups[10])
        2

        ```
    """
    annotations: dict[int, list[CocoDict]] = {}
    for annotation in coco_annotations:
        image_id = annotation["image_id"]
        if image_id not in annotations:
            annotations[image_id] = []
        annotations[image_id].append(annotation)
    return annotations


def coco_annotations_to_masks(
    image_annotations: list[CocoDict],
    resolution_wh: tuple[int, int],
    *,
    mask_rasterizer: Literal["supervision", "pycocotools"] = "supervision",
) -> npt.NDArray[np.bool_]:
    """Rasterise each annotation's RLE or polygon segmentation into one bool mask.

    Args:
        image_annotations: COCO annotations for a single image.
        resolution_wh: Image size as ``(width, height)``.
        mask_rasterizer: ``"supervision"`` rounds polygon vertices and fills
            integer boundaries inclusively. ``"pycocotools"`` preserves continuous
            vertices and uses COCO's reference rasterization, matching
            ``pycocotools`` for well-formed polygons: nested lists of even-length
            parts with at least three vertices each. For other input this
            function follows its own rules: a part with fewer than three vertices
            is skipped, a flat coordinate list is treated as one part, and an odd
            coordinate count raises :class:`ValueError`. Install
            ``supervision[coco]`` to enable it. RLE decoding is unaffected.

    Returns:
        One boolean mask per annotation.

    Raises:
        ValueError: If ``mask_rasterizer`` is not a supported value.
        ValueError: If a polygon vertex is not a finite number.
        ImportError: If ``mask_rasterizer="pycocotools"``, an annotation has a
            polygon part with at least three vertices, and the
            ``supervision[coco]`` extra is not installed.
    """
    _validate_mask_rasterizer(mask_rasterizer)
    height, width = resolution_wh[1], resolution_wh[0]
    empty_mask: npt.NDArray[np.bool_] = np.zeros((height, width), dtype=bool)
    masks = []

    for image_annotation in image_annotations:
        segmentation = image_annotation.get("segmentation")
        if not segmentation:
            # `force_masks=True` may request masks even for bbox-only annotations.
            # Keep detection count aligned by emitting an empty mask for that object.
            masks.append(empty_mask.copy())
            continue

        if isinstance(segmentation, dict):
            if "counts" not in segmentation:
                warnings.warn(
                    "Skipping annotation "
                    f"{image_annotation.get('id', '?')}: segmentation is a dict but "
                    "missing 'counts' key (expected RLE format)",
                    stacklevel=2,
                )
                masks.append(empty_mask.copy())
                continue
            masks.append(
                rle_to_mask(rle=segmentation["counts"], resolution_wh=resolution_wh)
            )
            continue

        if not isinstance(segmentation, list):
            masks.append(empty_mask.copy())
            continue
        polygons = segmentation if isinstance(segmentation[0], list) else [segmentation]

        object_mask = empty_mask.copy()
        reference_polygons = []
        for polygon in polygons:
            vertices = np.reshape(np.asarray(polygon, dtype=np.float64), (-1, 2))
            if vertices.size == 0:
                warnings.warn(
                    "Skipping empty polygon while loading COCO segmentation for "
                    f"annotation id={image_annotation.get('id')}.",
                    stacklevel=2,
                )
                continue
            if not np.isfinite(vertices).all():
                raise ValueError(
                    "COCO polygon segmentation for annotation "
                    f"id={image_annotation.get('id')} has a vertex that is not a "
                    "finite number."
                )
            if mask_rasterizer == "pycocotools":
                # frPyObjects picks its input format from the first part: two
                # vertices (four numbers) are read as a bounding box and raise a
                # TypeError, and one vertex is rejected outright. Degenerate parts
                # add no area, so drop all of them before any can come first.
                if len(vertices) >= MIN_POLYGON_POINT_COUNT:
                    reference_polygons.append(vertices.reshape(-1).tolist())
                continue
            # COCO vertices are sub-pixel floats. Round them to the nearest pixel, as
            # the YOLO, LabelMe and Pascal VOC loaders do; casting straight to int
            # truncates and shifts the mask up and to the left.
            polygon_array: npt.NDArray[np.int32] = np.round(vertices).astype(np.int32)
            # COCO polygon segmentation can contain multiple disjoint parts.
            # Merge all parts into a single per-object mask.
            object_mask |= polygon_to_mask(
                polygon=polygon_array, resolution_wh=resolution_wh
            ).astype(bool)

        if reference_polygons:
            _require_pycocotools()
            # Merge components as a union, retaining one mask per annotation.
            rles = coco_mask.frPyObjects(reference_polygons, height, width)
            merged_rle = coco_mask.merge(rles)
            # pycocotools' decode emits a NumPy 2 DeprecationWarning on every call;
            # supervision's reader decodes the same compressed column-major RLE.
            object_mask = rle_to_mask(
                rle=merged_rle["counts"], resolution_wh=resolution_wh
            )
        masks.append(object_mask)

    return np.asarray(masks, dtype=bool)


def _validate_mask_rasterizer(mask_rasterizer: str | None) -> None:
    """Reject unsupported COCO polygon rasterizers before reading annotations.

    ``None`` is accepted as the omitted-choice sentinel resolved by
    :func:`~supervision.dataset.formats.coco._resolve_mask_rasterizer`.
    """
    if mask_rasterizer not in (None, "supervision", "pycocotools"):
        raise ValueError(
            "mask_rasterizer must be 'supervision' or 'pycocotools', "
            f"got {mask_rasterizer!r}."
        )


def _require_pycocotools() -> None:
    """Ensure ``pycocotools`` is installed for ``mask_rasterizer="pycocotools"``.

    Raises:
        ImportError: If ``pycocotools`` is not installed.
    """
    if not _IS_PYCOCOTOOLS_AVAILABLE:
        raise ImportError(
            'mask_rasterizer="pycocotools" requires supervision[coco]. '
            'Install it with: pip install "supervision[coco]"'
        )


def _has_polygon_segmentation(annotation: CocoDict) -> bool:
    """Return whether an annotation has a polygon part that will be rasterized.

    Mirrors the polygon branch of
    :func:`~supervision.dataset.formats.coco.coco_annotations_to_masks`: RLE dicts,
    empty values and other types never reach the polygon rasterizer, and empty parts
    such as ``[[]]`` are skipped before it.
    """
    segmentation = annotation.get("segmentation")
    if not isinstance(segmentation, list) or not segmentation:
        return False
    polygons = segmentation if isinstance(segmentation[0], list) else [segmentation]
    # Only an empty list part is known to add no pixels; any other part, malformed
    # ones included, reaches the rasterizer or its validation.
    return any(
        not isinstance(polygon, list) or len(polygon) > 0 for polygon in polygons
    )


def _resolve_mask_rasterizer(
    mask_rasterizer: Literal["supervision", "pycocotools"] | None,
    annotations: list[CocoDict],
) -> Literal["supervision", "pycocotools"]:
    """Return the polygon rasterizer to use, warning when an omitted choice matters.

    An explicit value is validated and returned unchanged. ``None`` keeps the legacy
    ``"supervision"`` convention, and warns only when ``annotations`` contain a
    non-empty polygon part, because RLE, box-only and empty polygon annotations give
    the same masks under both conventions.

    Args:
        mask_rasterizer: The caller's choice, or ``None`` when it was omitted.
        annotations: COCO annotations that will be rasterized with the result.

    Returns:
        The rasterizer name to use for every polygon in ``annotations``.

    Raises:
        ValueError: If ``mask_rasterizer`` is not a supported value.
    """
    _validate_mask_rasterizer(mask_rasterizer)
    if mask_rasterizer is not None:
        return mask_rasterizer
    if any(_has_polygon_segmentation(annotation) for annotation in annotations):
        warnings.warn(
            _MASK_RASTERIZER_DEFAULT_WARNING,
            category=SupervisionWarnings,
            # Frames: this function, _load_coco_annotations, the public loader, its
            # caller.
            stacklevel=4,
        )
    return "supervision"


def _check_box_extent(image_annotation: CocoDict) -> list[float]:
    """Return a COCO ``bbox``, rejecting a negative width or height.

    COCO stores a box as ``[x, y, width, height]``, so a negative extent would place
    ``x_max`` before ``x_min`` once the corners are formed. Such a box makes
    ``Detections.area`` negative and scores two boxes covering the same region at
    ``0.0`` under ``box_iou_batch``.
    """
    bbox = image_annotation["bbox"]
    box_width, box_height = float(bbox[2]), float(bbox[3])
    if box_width < 0 or box_height < 0:
        raise ValueError(
            f"Invalid box extent ({bbox[2]}, {bbox[3]}) in COCO annotation "
            f"{image_annotation.get('id', '<no id>')}; expected a non-negative "
            "width and height."
        )
    return list(bbox)


def coco_annotations_to_detections(
    image_annotations: list[CocoDict],
    resolution_wh: tuple[int, int],
    with_masks: bool,
    use_iscrowd: bool = True,
    *,
    mask_rasterizer: Literal["supervision", "pycocotools"] = "supervision",
) -> Detections:
    """Convert COCO annotation dicts for a single image into a
    :class:`~supervision.detection.core.Detections` object.

    .. warning::
        The returned ``Detections.class_id`` contains **raw COCO** ``category_id``
        values, not the final 0-indexed internal class ids.  Callers **must** pass
        the result through :func:`~supervision.dataset.utils.map_detections_class_id`
        with the appropriate
        ``source_to_target_mapping`` (built by
        :func:`~supervision.dataset.formats.coco.build_coco_class_index_mapping`)
        before the ``class_id`` values are meaningful. Skipping the remap step
        yields 1-based ids in a field that the rest of supervision treats as
        0-based.

    Args:
        image_annotations: List of COCO annotation dicts for one image.
        resolution_wh: ``(width, height)`` of the image, used for mask decoding.
        with_masks: Whether to decode segmentation fields into binary masks.
        use_iscrowd: When ``True``, store ``iscrowd`` and ``area`` in
            ``Detections.data``.
        mask_rasterizer: Polygon rasterization convention; see
            :func:`~supervision.dataset.formats.coco.coco_annotations_to_masks`.

    Returns:
        Detections with ``class_id`` set to raw COCO ``category_id`` values.
        Call :func:`~supervision.dataset.utils.map_detections_class_id` on the
        result before use.
        When ``with_masks=False``, ``detections.data[COCO_RAW_SEGMENTATION]`` is
        populated as an object array (shape ``(N,)``) holding the raw polygon list or
        RLE dict per annotation; consumed by
        :func:`~supervision.dataset.formats.coco.detections_to_coco_annotations`
        for a coordinate-preserving round-trip.
        When ``use_iscrowd=True``, missing areas are derived from decoded masks
        for segmented annotations if ``with_masks=True``, or from the bounding
        box otherwise.

    Raises:
        ValueError: If an annotation's ``bbox`` has a negative width or height.
            A negative extent would place ``x_max`` before ``x_min`` once the
            corners are formed; a zero extent is accepted.
        ValueError: If ``with_masks=True`` and ``mask_rasterizer`` is invalid; see
            :func:`~supervision.dataset.formats.coco.coco_annotations_to_masks`.
        ValueError: If ``with_masks=True`` and a polygon vertex is invalid; see
            :func:`~supervision.dataset.formats.coco.coco_annotations_to_masks`.
        ImportError: If the ``pycocotools`` rasterizer is selected, a polygon
            requires rasterization, and ``supervision[coco]`` is missing.
    """
    if not image_annotations:
        return Detections.empty()

    class_ids = [
        image_annotation["category_id"] for image_annotation in image_annotations
    ]
    xyxy_list = [
        _check_box_extent(image_annotation) for image_annotation in image_annotations
    ]
    xyxy: npt.NDArray[np.float32] = np.asarray(xyxy_list, dtype=np.float32)
    xyxy[:, 2:4] += xyxy[:, 0:2]

    mask = (
        coco_annotations_to_masks(
            image_annotations=image_annotations,
            resolution_wh=resolution_wh,
            mask_rasterizer=mask_rasterizer,
        )
        if with_masks
        else None
    )
    data: dict[str, npt.NDArray[np.generic] | list[Any]] = {}
    if use_iscrowd:
        iscrowd = [
            image_annotation.get("iscrowd", 0) for image_annotation in image_annotations
        ]
        area = []
        for index, image_annotation in enumerate(image_annotations):
            if "area" in image_annotation:
                area.append(image_annotation["area"])
            elif mask is not None and _with_seg_mask(image_annotation):
                area.append(float(np.count_nonzero(mask[index])))
            else:
                area.append(image_annotation["bbox"][2] * image_annotation["bbox"][3])
        data = dict(
            iscrowd=np.asarray(iscrowd, dtype=int), area=np.asarray(area, dtype=float)
        )

    if not with_masks:
        # Preserve raw polygon/RLE data so as_coco() can round-trip without
        # binary-mask encoding. Stored as an object array (one entry per detection).
        raw_segs: npt.NDArray[np.object_] = np.empty(
            len(image_annotations), dtype=object
        )
        for k, _ann in enumerate(image_annotations):
            raw_segs[k] = _ann.get("segmentation", [])
        data[COCO_RAW_SEGMENTATION] = raw_segs

    return Detections(
        class_id=np.asarray(class_ids, dtype=int), xyxy=xyxy, mask=mask, data=data
    )


def _require_oriented_corners(detections: Detections) -> npt.NDArray[np.number]:
    """Return the ``(N, 4, 2)`` corners that an oriented-box export writes.

    Args:
        detections: Detections with corners in ``data["xyxyxyxy"]``, shaped
            ``(N, 4, 2)`` or ``(N, 8)``. Empty detections need no corners.

    Returns:
        Corners of shape ``(N, 4, 2)``.

    Raises:
        ValueError: If non-empty detections lack corners, their shape is wrong or
            a coordinate is not finite.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import _require_oriented_corners
        >>> _require_oriented_corners(Detections.empty()).shape
        (0, 4, 2)

        ```
    """
    if len(detections) == 0:
        return np.empty((0, 4, 2), dtype=np.float32)
    if ORIENTED_BOX_COORDINATES not in detections.data:
        raise ValueError(
            f"`is_obb=True` requires `'{ORIENTED_BOX_COORDINATES}'` in "
            "`detections.data` with shape (N, 4, 2) or (N, 8)."
        )
    corners = _oriented_box_corners(detections)
    # The COCO loader rejects such vertices, and JSON has no NaN or infinity.
    if not np.isfinite(corners.astype(np.float64)).all():
        raise ValueError(
            f"`detections.data['{ORIENTED_BOX_COORDINATES}']` must hold only finite "
            "coordinates when `is_obb=True`."
        )
    return corners


def detections_to_coco_annotations(
    detections: Detections,
    image_id: int,
    annotation_id: int,
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.75,
    is_obb: bool = False,
    resolution_wh: tuple[int, int] | None = None,
) -> tuple[list[CocoDict], int]:
    """Convert :class:`~supervision.detection.core.Detections` to COCO ``annotations``
    entries.

    The internal 0-indexed ``Detections.class_id`` is serialized as a 1-indexed
    COCO ``category_id`` (``category_id = class_id + 1``). This complies with the
    COCO specification and tools such as CVAT, and stays consistent with the ids
    emitted by :func:`~supervision.dataset.formats.coco.classes_to_coco_categories`,
    so a
    detection with internal ``class_id=k`` maps to ``category_id=k + 1``.

    Args:
        detections: The detections to convert. ``class_id`` must not be ``None``.
        image_id: COCO ``image_id`` shared by every produced annotation.
        annotation_id: First annotation id to assign; incremented per detection.
        min_image_area_percentage: Minimum area of each mask contour, relative to
            the mask's height times width, used only when approximating masks with
            polygons. This limit is skipped when the mask yields just one valid
            contour.
        max_image_area_percentage: Maximum area of each mask contour, relative to
            the mask's height times width, used only when approximating masks with
            polygons. Parts are filtered one by one, so an object written with
            several parts can exceed this limit in total.
        approximation_percentage: Polygon-simplification ratio in ``[0, 1)``.
        is_obb: If ``True``, writes the oriented corners in
            ``detections.data["xyxyxyxy"]`` as a four-point ``segmentation``
            polygon. The area is the rotated one unless ``detections.data`` holds
            a finite ``area``. ``bbox`` stays axis-aligned. Masks, stored
            segmentations and the polygon options above are ignored. Rows with
            ``iscrowd=1`` are written as RLE of the oriented box instead, because
            COCO does not allow polygons for crowds.
        resolution_wh: Width and height of the image. Required only when
            ``is_obb=True`` and a detection has ``iscrowd=1``.

    Returns:
        A ``(coco_annotations, next_annotation_id)`` tuple, where
        ``next_annotation_id`` is one greater than the last id assigned.

    Raises:
        ValueError: If any detection has ``class_id`` equal to ``None``.
        ValueError: If ``is_obb=True`` and non-empty detections lack
            ``data["xyxyxyxy"]``, its shape is neither ``(N, 4, 2)`` nor
            ``(N, 8)``, or a coordinate is not finite.
        ValueError: If ``is_obb=True``, a detection has ``iscrowd=1`` and
            ``resolution_wh`` is ``None``.

    Note:
        For ``iscrowd=0`` annotations, ``segmentation`` is a
        ``list[list[float]]`` where each inner list encodes one polygon
        part as flat ``[x1, y1, x2, y2, ...]`` coordinates. A single
        object with *N* disjoint parts produces *N* inner lists. A hole is
        joined to its part along a zero-width seam, because COCO readers
        union the parts of an object and would fill a separate hole polygon.
        If no seam is found, a warning is issued and the hole stays a
        separate part.

        When ``iscrowd`` is not in ``detections.data``, masks with holes
        or multiple disjoint segments are auto-encoded as RLE
        (``iscrowd=1``); simple single-region masks use polygon format
        (``iscrowd=0``). A nonempty mask whose pixels lie in one row or
        column, such as a straight line one pixel thick, traces no polygon
        and is also encoded as RLE (``iscrowd=1``). Supply
        ``data={"iscrowd": np.array([0])}`` to force polygon output
        regardless of mask topology.

        The area limits filter only masks written as polygons: a mask with
        holes or multiple disjoint segments, written as RLE when ``iscrowd`` is
        not in ``detections.data``, is not filtered. A mask whose contours are
        all filtered out keeps a box-only annotation, with an empty
        ``segmentation`` and a warning.

        A finite stored area takes precedence. Otherwise, an empty mask that
        produces no segmentation uses the bounding-box area. A nonempty mask
        keeps its pixel area even when polygon approximation filters it out.

        Raw polygon lists containing only empty parts and RLE dictionaries
        missing ``counts`` are exported with empty segmentation.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision import Detections
        >>> from supervision.dataset.formats.coco import (
        ...     detections_to_coco_annotations,
        ... )
        >>> detections = Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        ...     class_id=np.array([0], dtype=int),
        ... )
        >>> annotations, next_id = detections_to_coco_annotations(
        ...     detections=detections, image_id=1, annotation_id=1
        ... )
        >>> annotations[0]["category_id"]
        1
        >>> next_id
        2

        ```
    """
    oriented_corners = _require_oriented_corners(detections) if is_obb else None
    oriented_areas = (
        None if oriented_corners is None else obb_polygon_area(oriented_corners)
    )
    if is_obb and detections.mask is not None:
        warnings.warn(
            "`detections.mask` is ignored when `is_obb=True`; COCO annotations use "
            f"the corners in `detections.data['{ORIENTED_BOX_COORDINATES}']`.",
            UserWarning,
            stacklevel=2,
        )

    coco_annotations: list[CocoDict] = []
    for index, (xyxy, mask, _, class_id, _, data) in enumerate(detections):
        if class_id is None:
            raise ValueError(_COCO_MISSING_CLASS_ID)
        # Python scalars keep narrow-dtype arithmetic from wrapping or overflowing.
        x1, y1, x2, y2 = xyxy.tolist()
        # Order the corners first: a reversed box would otherwise be written
        # with a negative width or height, which the loader now rejects.
        x_min, x_max = min(x1, x2), max(x1, x2)
        y_min, y_max = min(y1, y2), max(y1, y2)
        box_width, box_height = x_max - x_min, y_max - y_min
        segmentation: list[list[float]] | dict[str, list[int]] = []
        if oriented_corners is not None:
            iscrowd = int(np.asarray(data.get("iscrowd", 0)).item())
            if iscrowd:
                # COCO readers expect RLE, not polygons, for crowd annotations.
                if resolution_wh is None:
                    raise ValueError(
                        "`resolution_wh` is required to write `iscrowd=1` detections "
                        "as RLE when `is_obb=True`."
                    )
                crowd_mask = polygon_to_mask(
                    oriented_corners[index], resolution_wh=resolution_wh
                )
                segmentation = {
                    "counts": cast(
                        list[int],
                        mask_to_rle(mask=crowd_mask.astype(bool), compressed=False),
                    ),
                    "size": list(crowd_mask.shape[:2]),
                }
            else:
                segmentation = [oriented_corners[index].reshape(-1).tolist()]
        elif mask is not None:
            mask_bool = mask
            if "iscrowd" in data:
                iscrowd = int(np.asarray(data["iscrowd"]).item())
            else:
                # Unset: complex masks go to RLE (crowd), simple ones to polygons.
                iscrowd = int(
                    # Not one solid region: it has holes or several pieces.
                    contains_holes(mask=mask_bool)
                    or contains_multiple_segments(mask=mask_bool)
                )

            if not iscrowd:
                approximate = partial(
                    approximate_mask_with_polygons,
                    mask=mask_bool,
                    min_image_area_percentage=min_image_area_percentage,
                    max_image_area_percentage=max_image_area_percentage,
                    approximation_percentage=approximation_percentage,
                )
                try:
                    polygons = approximate(bridge_holes=True)
                except _SeamNotFoundError:
                    # One mask must not abort the export of a whole dataset.
                    warnings.warn(
                        "Could not join the holes of COCO annotation "
                        f"id={annotation_id} to their outline, so they stay separate "
                        "polygon parts, which COCO readers fill.",
                        stacklevel=2,
                    )
                    polygons = approximate()
                # Small/noisy masks can be filtered out by approximation settings.
                # Guard against empty output and keep a valid COCO annotation record.
                # Case: at least one polygon survived approximation.
                if polygons:
                    # Export ALL polygons so disjoint mask components are preserved.
                    segmentation = [list(p.flatten()) for p in polygons]
                # Case: no polygon survived; write RLE so the segmentation is kept.
                elif (
                    # `iscrowd` left automatic; an explicit value, even 0, is kept.
                    "iscrowd" not in data
                    # Not an empty mask, which legitimately yields no polygon.
                    and mask_bool.any()
                    # Raw tracing finds none either: approximation did not remove them.
                    # Last because it retraces the whole mask.
                    and not mask_to_polygons(mask=mask_bool)
                ):
                    # Pixels in one row or column, such as a straight thin line,
                    # trace no polygon. Keep them as RLE, as for a mask with holes.
                    iscrowd = 1
                else:
                    warnings.warn(
                        "Skipping COCO polygon segmentation for annotation "
                        f"id={annotation_id} because mask approximation "
                        "returned no polygons.",
                        stacklevel=2,
                    )
            if iscrowd:
                segmentation = {
                    "counts": cast(
                        list[int], mask_to_rle(mask=mask_bool, compressed=False)
                    ),
                    "size": list(mask.shape[:2]),
                }
        else:
            iscrowd = int(np.asarray(data.get("iscrowd", 0)).item())
            # Reuse raw polygon/RLE data for a lossless round-trip, except for
            # encodings that mask inference already treats as box-only.
            raw_seg = data.get(COCO_RAW_SEGMENTATION)
            is_raw_coco = isinstance(raw_seg, (dict, list))
            if is_raw_coco and not _with_seg_mask({"segmentation": raw_seg}):
                raw_seg = None
            # A missing or empty stored segmentation keeps the empty default.
            if raw_seg is not None and bool(raw_seg):
                if isinstance(raw_seg, dict):
                    # RLE format — pass through unchanged
                    segmentation = raw_seg
                # Case: one polygon of bare coordinates, not a list of polygons.
                elif (
                    # A plain list; any other container takes the generic copy below.
                    isinstance(raw_seg, list)
                    # Non-empty, so `raw_seg[0]` below exists.
                    and raw_seg
                    # Its first item is a number, not a nested polygon.
                    and not isinstance(raw_seg[0], (list, tuple))
                ):
                    # Flat list shorthand [x1,y1,...] — wrap to list-of-lists
                    segmentation = [list(raw_seg)]
                else:
                    segmentation = list(raw_seg)

        stored_area = None
        if AREA_DATA_FIELD in data:
            stored_area = float(np.asarray(data[AREA_DATA_FIELD]).item())

        if stored_area is not None and np.isfinite(stored_area):
            area = stored_area
        elif oriented_areas is not None:
            area = float(oriented_areas[index])
        elif mask is not None:
            mask_area = np.count_nonzero(mask)
            area = float(
                mask_area if mask_area or segmentation else box_width * box_height
            )
        else:
            area = float(box_width * box_height)
        coco_annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": int(class_id) + 1,
            "bbox": [x_min, y_min, box_width, box_height],
            "area": area,
            "segmentation": segmentation,
            "iscrowd": iscrowd,
        }
        coco_annotations.append(coco_annotation)
        annotation_id += 1
    return coco_annotations, annotation_id


def get_coco_class_index_mapping(annotations_path: str) -> dict[int, int]:
    """Generates a mapping from sequential class indices to original COCO class ids.

    This function is essential when working with models that expect class ids to be
    zero-indexed and sequential (0 to 79), as opposed to the original COCO
    dataset where category ids are non-contiguous ranging from 1 to 90 but skipping some
    ids.

    Use Cases:
        - Evaluating models trained with COCO-style annotations where class ids
          are sequential ranging from 0 to 79.
        - Ensuring consistent class indexing across training, inference and evaluation,
          when using different tools or datasets with COCO format.
        - Reproducing results from models that assume sequential class ids (0 to 79).

    How it Works:
        - Reads the COCO annotation file in its original format (`annotations_path`).
        - Extracts and sorts all class names by their original COCO id (1 to 90).
        - Builds a mapping from COCO class ids (not sequential with skipped ids) to
          new class ids (sequential ranging from 0 to 79).
        - Returns a dictionary mapping: `{new_class_id: original_COCO_class_id}`.

    Args:
        annotations_path: Path to COCO JSON annotations file
        (e.g., `instances_val2017.json`).

    Returns:
        A mapping from new class id (sequential ranging from 0 to 79)
        to original COCO class id (1 to 90 with skipped ids).

    Raises:
        ValueError: If category IDs are not unique.

    Examples:
        ```pycon
        >>> import json
        >>> import os
        >>> import tempfile
        >>> from supervision.dataset.formats.coco import get_coco_class_index_mapping
        >>> coco_data = {
        ...     "categories": [
        ...         {"id": 1, "name": "person"},
        ...         {"id": 3, "name": "car"},
        ...     ],
        ...     "images": [],
        ...     "annotations": [],
        ... }
        >>> annotations_path = None
        >>> try:
        ...     with tempfile.NamedTemporaryFile(
        ...         mode="w", suffix=".json", delete=False
        ...     ) as f:
        ...         annotations_path = f.name
        ...         json.dump(coco_data, f)
        ...     mapping = get_coco_class_index_mapping(annotations_path)
        ...     print(mapping)
        ... finally:
        ...     if annotations_path is not None:
        ...         os.remove(annotations_path)
        {0: 1, 1: 3}
        >>> os.path.exists(annotations_path)
        False

        ```
    """
    coco_data = read_json_file(annotations_path)
    classes = coco_categories_to_classes(coco_categories=coco_data["categories"])
    class_mapping = build_coco_class_index_mapping(
        coco_categories=coco_data["categories"], target_classes=classes
    )
    return {v: k for k, v in class_mapping.items()}


def load_coco_annotations(
    images_directory_path: str,
    annotations_path: str,
    force_masks: bool = False,
    use_iscrowd: bool = True,
    show_progress: bool = False,
    *,
    mask_rasterizer: Literal["supervision", "pycocotools"] | None = None,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Load COCO annotations and convert them to
    :class:`~supervision.detection.core.Detections`.

    If `force_masks` is `False`, masks are still loaded for images with at least one
    annotation whose `segmentation` holds a non-empty polygon part or an RLE with
    `counts`. An image whose segmentations are all missing, hold only empty polygon
    parts or are RLEs without `counts` loads with `mask=None`. This keeps mask
    handling consistent with other dataset loaders that infer masks from annotation
    content.

    Args:
        images_directory_path: Path to the image directory.
        annotations_path: Path to COCO JSON annotations.
        force_masks: If `True`, always attempt to load masks.
        use_iscrowd: If `True`, include `iscrowd` and `area` in detection data.
        show_progress: If `True`, display a progress bar during loading.
        mask_rasterizer: Polygon rasterization convention; see
            :func:`~supervision.dataset.formats.coco.coco_annotations_to_masks`.
            ``None`` (default) keeps ``"supervision"`` and warns once per call
            when an image listed in the file has a non-empty polygon part to
            rasterize. Selecting
            ``"pycocotools"`` requires the ``supervision[coco]`` extra even when
            the file has no polygon segmentation.

    Returns:
        A tuple of `(classes, image_paths, annotations)` where image paths are
        canonicalized resolved paths inside ``images_directory_path``.

    Raises:
        ValueError: If any annotation's ``file_name`` resolves to the images
            directory itself, to a path outside the images directory (e.g. via
            ``../`` traversal or an absolute path), or to a subdirectory instead
            of a regular image file.
        ValueError: If image IDs or category IDs are not unique.
        ValueError: If two image entries resolve to the same canonical path.
        ValueError: If ``mask_rasterizer`` is not a supported value. This is
            checked before the annotation file is read.
        ValueError: If a polygon vertex is not a finite number.
        ImportError: If ``mask_rasterizer="pycocotools"`` and the
            ``supervision[coco]`` extra is not installed, even when the file has
            no polygon segmentation.

    Warns:
        SupervisionWarnings: When ``mask_rasterizer`` is omitted and an image
            listed in the file has a non-empty polygon part to rasterize.

    Note:
        Each annotation's ``file_name`` is validated against
        ``images_directory_path`` before loading. Annotations that reference
        paths outside the directory are rejected to prevent path-traversal
        attacks when loading user-supplied annotation files. Symlinked images
        pointing outside the resolved images directory are also rejected.
    """
    return _load_coco_annotations(
        images_directory_path=images_directory_path,
        annotations_path=annotations_path,
        force_masks=force_masks,
        use_iscrowd=use_iscrowd,
        show_progress=show_progress,
        mask_rasterizer=mask_rasterizer,
    )


def _load_coco_annotations(
    *,
    images_directory_path: str,
    annotations_path: str,
    force_masks: bool,
    use_iscrowd: bool,
    show_progress: bool,
    mask_rasterizer: Literal["supervision", "pycocotools"] | None,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Load COCO annotations for the public loaders.

    Both :func:`~supervision.dataset.formats.coco.load_coco_annotations` and
    :meth:`~supervision.dataset.core.DetectionDataset.from_coco` call this function
    directly, so the omitted-rasterizer warning always sits the same number of
    frames above their caller.
    """
    _validate_mask_rasterizer(mask_rasterizer)
    coco_data = read_json_file(file_path=annotations_path)
    coco_images = coco_data["images"]
    _check_unique_ids(coco_images, "image")
    coco_annotations_groups = group_coco_annotations_by_image_id(
        coco_annotations=coco_data["annotations"]
    )
    # Annotations whose image_id is not listed under "images" are never loaded, so
    # only listed images' annotations can make the omitted rasterizer matter.
    loaded_annotations = [
        annotation
        for coco_image in coco_images
        for annotation in coco_annotations_groups.get(coco_image["id"], [])
    ]
    resolved_rasterizer = _resolve_mask_rasterizer(mask_rasterizer, loaded_annotations)
    if resolved_rasterizer == "pycocotools":
        # Check the extra before any image is processed, even for files with no
        # polygon to rasterize, so opting in without it always fails the same way.
        _require_pycocotools()
    classes = coco_categories_to_classes(coco_categories=coco_data["categories"])

    class_index_mapping = build_coco_class_index_mapping(
        coco_categories=coco_data["categories"], target_classes=classes
    )

    images = []
    annotations = {}
    images_directory_resolved = Path(images_directory_path).resolve()

    for coco_image in tqdm(
        coco_images,
        total=len(coco_images),
        desc="Loading COCO annotations",
        disable=not show_progress,
    ):
        image_name, image_width, image_height = (
            coco_image["file_name"],
            coco_image["width"],
            coco_image["height"],
        )
        image_annotations = coco_annotations_groups.get(coco_image["id"], [])
        image_path = str(Path(images_directory_path) / Path(image_name))
        try:
            resolved_image_path = Path(image_path).resolve()
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"COCO annotation refers to image {image_name!r}, which "
                f"produces an invalid path: {exc}"
            ) from exc
        if resolved_image_path == images_directory_resolved:
            raise ValueError(
                f"COCO annotation refers to image {image_name!r}, which "
                f"resolves to the images directory itself "
                f"({images_directory_resolved}). Expected a path to an "
                "image file."
            )
        if images_directory_resolved not in resolved_image_path.parents:
            raise ValueError(
                f"COCO annotation refers to image {image_name!r}, which "
                f"resolves to {resolved_image_path} — outside the images "
                f"directory {images_directory_resolved}."
            )
        if resolved_image_path.is_dir():
            raise ValueError(
                f"COCO annotation refers to image {image_name!r}, which "
                f"resolves to directory {resolved_image_path}. Expected a "
                "path to an image file."
            )
        image_path = str(resolved_image_path)
        if image_path in annotations:
            raise ValueError(
                f"COCO annotation file contains duplicate entries for image "
                f"{image_name!r}. Each image must appear at most once."
            )

        # Decode masks when forced or an annotation has a segmentation; else boxes only.
        with_masks = (
            # Forced for every image, so the per-annotation scan is skipped.
            force_masks
            # At least one annotation of this image has a segmentation to decode.
            or any(_with_seg_mask(annotation) for annotation in image_annotations)
        )
        annotation = coco_annotations_to_detections(
            image_annotations=image_annotations,
            resolution_wh=(image_width, image_height),
            with_masks=with_masks,
            use_iscrowd=use_iscrowd,
            mask_rasterizer=resolved_rasterizer,
        )

        annotation = map_detections_class_id(
            source_to_target_mapping=class_index_mapping,
            detections=annotation,
        )

        images.append(image_path)
        annotations[image_path] = annotation

    return classes, images, annotations


def _with_seg_mask(annotation: dict[str, Any]) -> bool:
    """Return whether a segmentation can trigger automatic mask decoding.

    The predicate also selects mask-derived area when masks were decoded,
    area metadata is enabled, and the annotation has no stored area. Return
    ``True`` for a polygon list accepted by
    :func:`~supervision.dataset.formats.coco._has_polygon_segmentation` or an RLE
    dict containing ``"counts"``. The counts are validated by
    :func:`~supervision.detection.shapes.converters.rle_to_mask`.
    """
    segmentation = annotation.get("segmentation")
    if isinstance(segmentation, dict):
        return "counts" in segmentation
    return _has_polygon_segmentation(annotation)


def _validate_coco_starting_ids(
    starting_image_id: int, starting_annotation_id: int
) -> None:
    """Reject COCO starting ids below 1, before an export writes any file.

    Raises:
        ValueError: If either starting id is below 1.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.coco import _validate_coco_starting_ids
        >>> _validate_coco_starting_ids(1, 1)

        ```
    """
    if starting_image_id < 1 or starting_annotation_id < 1:
        raise ValueError(
            "starting_image_id and starting_annotation_id must be >= 1 "
            "(COCO spec requires 1-indexed ids); "
            f"got {starting_image_id=}, {starting_annotation_id=}"
        )


def save_coco_annotations(
    dataset: DetectionDataset,
    annotation_path: str,
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.0,
    starting_image_id: int = 1,
    starting_annotation_id: int = 1,
    show_progress: bool = False,
    is_obb: bool = False,
) -> tuple[int, int]:
    """Save a DetectionDataset to a COCO-format ``annotations.json`` file.

    Args:
        dataset: The DetectionDataset to write.
        annotation_path: Output path for the COCO ``annotations.json``.
        min_image_area_percentage: Minimum area of each mask contour, relative to
            the mask's height times width; used only for segmentation datasets.
            This limit is skipped when the mask yields just one valid contour.
        max_image_area_percentage: Maximum area of each mask contour, relative to
            the mask's height times width; used only for segmentation datasets.
            Parts are filtered one by one, so an object written with several parts
            can exceed this limit in total. Neither limit filters a mask written as
            RLE, such as a mask with holes or several disconnected parts when its
            detections hold no ``iscrowd`` data. A mask whose contours are all
            filtered out keeps a box-only annotation, with an empty
            ``segmentation`` and a warning.
        approximation_percentage: Polygon-simplification ratio in ``[0, 1)``;
            used only for segmentation datasets.
        starting_image_id: First image id to assign in the exported file.
            Defaults to ``1``. Override when exporting multiple splits into
            a coordinated COCO collection so ids remain unique across the set.
        starting_annotation_id: First annotation id to assign in the exported
            file. Defaults to ``1``. Override for the same multi-split reason
            as ``starting_image_id``.
        show_progress: If ``True``, display a progress bar during saving.
        is_obb: If ``True``, writes the oriented corners in
            ``detections.data["xyxyxyxy"]`` as four-point ``segmentation``
            polygons. The area is the rotated one unless ``detections.data`` holds
            a finite ``area``. Masks, stored segmentations and the polygon options
            above are ignored. Rows with ``iscrowd=1`` are written as RLE.

    Returns:
        A ``(next_image_id, next_annotation_id)`` tuple. The returned values
        are one greater than the highest ids written, so they can be fed
        directly back into ``starting_image_id`` and ``starting_annotation_id``
        when exporting another split into a coordinated COCO collection
        (see ``DetectionDataset.as_coco`` for the chaining pattern). When the
        dataset is empty the starting ids are returned unchanged.

        .. note::
            This function ensures globally unique integer ``id`` values across
            splits. It rejects duplicate image basenames before writing because
            ``file_name`` is set to the bare image basename, so two input paths
            that differ only by directory would otherwise collapse to the same
            COCO image record.

    Raises:
        ValueError: If two image paths share the same basename and would map to
            the same COCO ``file_name``.
        ValueError: If ``is_obb=True`` and non-empty detections lack usable
            corners in ``data["xyxyxyxy"]``.

    Example:
        ```python
        import supervision as sv
        from supervision.dataset.formats.coco import save_coco_annotations

        ds = sv.DetectionDataset.from_yolo(
            images_directory_path="train/images",
            annotations_directory_path="train/labels",
            data_yaml_path="data.yaml",
        )
        next_img_id, next_ann_id = save_coco_annotations(
            dataset=ds, annotation_path="out/train/annotations.json"
        )
        # next_img_id and next_ann_id are the first unused ids — pass them
        # to the next split to keep ids globally unique across files.
        ```
    """
    _validate_coco_starting_ids(
        starting_image_id=starting_image_id,
        starting_annotation_id=starting_annotation_id,
    )
    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: Path(image_path).name,
        output_kind="COCO image",
    )
    Path(annotation_path).parent.mkdir(parents=True, exist_ok=True)
    licenses = [
        {
            "id": 1,
            "url": "https://creativecommons.org/licenses/by/4.0/",
            "name": "CC BY 4.0",
        }
    ]

    coco_annotations = []
    coco_images = []
    coco_categories = classes_to_coco_categories(classes=dataset.classes)

    image_id, annotation_id = starting_image_id, starting_annotation_id
    for image_path in tqdm(
        dataset.image_paths,
        desc="Saving COCO annotations",
        disable=not show_progress,
    ):
        annotation = dataset.annotations[image_path]
        # Only the image size is needed here, so read it from the file header,
        # following its EXIF orientation the way loading the image does, instead
        # of iterating the dataset, which would fully decode every image.
        image_width, image_height = _image_file_resolution_wh(image_path)
        image_name = f"{Path(image_path).stem}{Path(image_path).suffix}"
        coco_image = {
            "id": image_id,
            "license": 1,
            "file_name": image_name,
            "height": image_height,
            "width": image_width,
            "date_captured": datetime.now().strftime("%m/%d/%Y,%H:%M:%S"),
        }

        coco_images.append(coco_image)
        coco_annotation, annotation_id = detections_to_coco_annotations(
            detections=annotation,
            image_id=image_id,
            annotation_id=annotation_id,
            min_image_area_percentage=min_image_area_percentage,
            max_image_area_percentage=max_image_area_percentage,
            approximation_percentage=approximation_percentage,
            is_obb=is_obb,
            resolution_wh=(image_width, image_height),
        )

        coco_annotations.extend(coco_annotation)
        image_id += 1

    annotation_dict = {
        "info": {},
        "licenses": licenses,
        "categories": coco_categories,
        "images": coco_images,
        "annotations": coco_annotations,
    }
    save_json_file(annotation_dict, file_path=annotation_path)
    return image_id, annotation_id
