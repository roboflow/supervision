from __future__ import annotations

import os
import struct
import warnings
from itertools import chain
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision.dataset.utils import (
    _check_class_index,
    _image_file_resolution_wh,
    _index_class_names,
    approximate_mask_with_polygons,
    check_no_basename_collisions,
)
from supervision.detection.core import Detections
from supervision.detection.shapes.converters import (
    polygon_to_mask,
    polygon_to_xyxy,
)
from supervision.io.file import (
    list_files_with_extensions,
    read_json_file,
    save_json_file,
)
from supervision.utils.internal import (
    has_masked_values,
    reports_mask,
    unwrap_legacy_real_elements,
    warn_deprecated,
)

if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset

LabelMeDict = dict[str, Any]
# Written to every exported JSON; never read back on import.
_LABELME_EXPORT_VERSION = "5.5.0"
_LABELME_MISSING_CLASS_ID = (
    "class_id is required for LabelMe export, but the provided "
    "Detections has class_id=None."
)
SUPPORTED_SHAPE_TYPES = ("rectangle", "polygon")

__all__ = [
    "detections_to_labelme_shapes",
    "labelme_shapes_to_detections",
    "load_labelme_annotations",
    "save_labelme_annotations",
]


def _shape_type(shape: LabelMeDict) -> str:
    """Return the type of a LabelMe shape, ``"polygon"`` if it has none.

    LabelMe had only polygons before version 3.4, so its files name no type. LabelMe
    3.4 to 5 read such shapes as polygons too.

    Args:
        shape: One entry of the ``shapes`` list in a LabelMe file.

    Returns:
        The ``shape_type`` value, or ``"polygon"`` if it is missing or null.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.labelme import _shape_type
        >>> _shape_type({"label": "dog", "points": [[0, 0], [4, 0], [4, 4]]})
        'polygon'
        >>> _shape_type({"label": "dog", "shape_type": "circle"})
        'circle'

        ```
    """
    shape_type = shape.get("shape_type")
    return "polygon" if shape_type is None else shape_type


def _rectangle_to_xyxy(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x_coordinates = points[:, 0]
    y_coordinates = points[:, 1]
    return np.array(
        [
            float(x_coordinates.min()),
            float(y_coordinates.min()),
            float(x_coordinates.max()),
            float(y_coordinates.max()),
        ],
        dtype=np.float32,
    )


def _xyxy_to_polygon(xyxy: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x_min, y_min, x_max, y_max = (float(value) for value in xyxy)
    return np.array(
        [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
        dtype=np.float32,
    )


#: Deprecation message for LabelMe point types that 0.34.1 still converted.
_DEPRECATED_POINT_TYPES = (
    "Boolean, complex or date and time LabelMe point coordinates are deprecated in "
    "`0.34.2` and will raise `ValueError` from `0.37.0`. Pass real numbers instead."
)


def _validate_labelme_points(
    points_raw: Any, shape_type: str, label: Any
) -> npt.NDArray[np.float32]:
    """Validate and convert LabelMe shape points to a finite ``float32`` array.

    Args:
        points_raw: Raw ``points`` field from a LabelMe shape dict.
        shape_type: Shape type string (``"rectangle"`` or ``"polygon"``).
        label: Shape label included in error messages.

    Returns:
        Finite ``float32`` array of shape ``(N, 2)``.

    Raises:
        ValueError: If ``points_raw`` is not an ``(N, 2)`` array convertible to
            finite real ``float32`` coordinates (including numeric strings), or
            contains masked values as described below, non-real complex values,
            NaT values, or non-finite / ``float32``-overflowing coordinates.

    Note:
        Masked coordinates are rejected in NumPy masked arrays (including
        `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples
        up to NumPy's depth limit, or stored in object array cells. This covers
        stored items of subclasses such as namedtuples. Other containers and
        custom iteration, indexing or array protocols have no such guarantee.

        Boolean points, complex points with zero imaginary part and date or time
        points still convert to their real value or count. All are deprecated in
        `0.34.2` and raise `ValueError` from `0.37.0`.

    Example:
        ```pycon
        >>> _validate_labelme_points([[1, 2], [3, 4]], "rectangle", "cat")
        array([[1., 2.],
               [3., 4.]], dtype=float32)

        ```
    """
    description = f"LabelMe shape of type {shape_type!r} (label={label!r})"
    if has_masked_values(points_raw):
        raise ValueError(f"{description} has masked point coordinates.")
    try:
        raw_points = np.asarray(points_raw)
    except np.ma.MaskError as exc:
        raise ValueError(f"{description} has masked point coordinates.") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} has malformed points: {exc}") from exc
    if raw_points.ndim != 2 or raw_points.shape[1] != 2:
        raise ValueError(
            f"{description} has malformed points: expected an (N, 2) array, "
            f"got shape {raw_points.shape}."
        )
    # Keep numeric rows on the direct cast path, including tuple and list subclasses.
    # Temporal and masked arrays are never such rows. The list test reads
    # `__class__`, which a subclass can make raise, so they skip it.
    real_type = type(points_raw)
    # A real array of dates or durations.
    temporal = issubclass(real_type, np.ndarray) and raw_points.dtype.kind in "mM"
    masked = issubclass(real_type, np.ma.MaskedArray)
    plain_numbers = not (temporal or masked) and isinstance(points_raw, (list, tuple))
    if plain_numbers:
        plain_numbers = set(map(type, chain.from_iterable(points_raw))) <= {int, float}
    if reports_mask(points_raw):
        raise ValueError(f"{description} has masked point coordinates.")
    # A temporal array goes straight to the float cast, as in 0.34.1, because object
    # conversion would turn its dates into `datetime` values. Lists are promoted to
    # one unit by `np.asarray`, so they take the element path below instead.
    if isinstance(points_raw, np.ndarray) and raw_points.dtype.kind in "mM":
        # NaT converts to the minimum integer, which is no coordinate.
        if np.isnat(raw_points).any():
            raise ValueError(f"{description} has a NaT point coordinate.")
        warn_deprecated(_DEPRECATED_POINT_TYPES)
    elif plain_numbers:
        pass
    # Promotion hides the real element types: `np.asarray([[True, False], [5, 5]])`
    # is an int array and mixed text turns every number into text. Convert the
    # original elements one by one instead, as `np.array(..., dtype=float32)` did.
    elif raw_points.dtype.kind not in "iuf" or isinstance(points_raw, (list, tuple)):
        try:
            elements, deprecated = unwrap_legacy_real_elements(
                points_raw, temporal="any", python_complex=True
            )
        except ValueError as exc:
            raise ValueError(
                f"{description} has masked or self-referential point coordinates."
            ) from exc
        for element in elements.flat:
            # A complex value with a nonzero imaginary part never was a coordinate.
            if isinstance(element, (complex, np.complexfloating)):
                raise ValueError(
                    f"{description} has complex point coordinates; "
                    "expected real numbers."
                )
            # NaT converts to the minimum integer, which is no coordinate.
            if isinstance(element, (np.datetime64, np.timedelta64)):
                raise ValueError(f"{description} has a NaT point coordinate.")
        if deprecated:
            warn_deprecated(_DEPRECATED_POINT_TYPES)
        raw_points = elements
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            points = np.asarray(raw_points, dtype=np.float32)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{description} has malformed points: {exc}") from exc
    if not np.isfinite(points).all():
        raise ValueError(
            f"LabelMe shape of type {shape_type!r} (label={label!r}) contains "
            "non-finite or overflowing coordinates."
        )
    return points


def labelme_shapes_to_detections(
    shapes: list[LabelMeDict],
    class_to_index: dict[str, int],
    resolution_wh: tuple[int, int],
    with_masks: bool,
) -> Detections:
    """Convert a single image's LabelMe shapes into
    :class:`~supervision.detection.core.Detections`.

    Only ``rectangle`` and ``polygon`` shapes are imported; other shape types
    (``circle``, ``line``, ``point``, ``linestrip``) are skipped with a warning.
    A shape without a ``shape_type``, as LabelMe wrote before version 3.4, is a
    ``polygon``.
    When ``with_masks`` is ``True``, both ``rectangle`` and ``polygon`` shapes
    produce masks: rectangles via a four-corner polygon fill.
    Shapes sharing a label and non-null ``group_id`` become one detection with
    an enclosing box and union mask. Missing or null group IDs remain independent.

    Args:
        shapes: List of LabelMe shape dicts for one image.
        class_to_index: Mapping from class name to integer class ID.
        resolution_wh: Image ``(width, height)`` used to rasterise masks.
        with_masks: If ``True``, produce a binary mask for every detection.

    Returns:
        A :class:`~supervision.detection.core.Detections` instance with
        ``xyxy``, ``class_id``, and optionally ``mask`` populated.

    Raises:
        ValueError: If a shape is missing its ``label`` or ``points`` field.
        ValueError: If ``points`` is not an ``(N, 2)`` array convertible to
            finite real ``float32`` coordinates (including numeric strings), or
            contains masked values as described below, non-real complex values,
            NaT values, or non-finite or ``float32``-overflowing coordinates.
        ValueError: If a ``polygon`` has fewer than 3 points.
        ValueError: If a ``rectangle`` has fewer than 2 points.

    Note:
        Mask detection covers NumPy masked arrays passed directly, nested in
        lists or tuples (including namedtuples), or stored in object array cells.
        Other containers and custom iteration, indexing or array protocols are
        outside this guarantee.

        Boolean points, complex points with zero imaginary part and date or time
        points still convert to their real value or count. All are deprecated in
        `0.34.2` and raise ``ValueError`` from `0.37.0`.

    Warns:
        UserWarning: When unsupported shape types are encountered and skipped.
    """
    xyxy_list: list[npt.NDArray[np.float32]] = []
    class_ids: list[int] = []
    masks: list[npt.NDArray[np.uint8]] = []
    group_indices: dict[tuple[str, int], int] = {}
    skipped_types: set[str] = set()

    for shape in shapes:
        shape_type = _shape_type(shape)
        if shape_type not in SUPPORTED_SHAPE_TYPES:
            skipped_types.add(str(shape_type))
            continue
        label = shape.get("label")
        points_raw = shape.get("points")
        if label is None or points_raw is None:
            missing = "label" if label is None else "points"
            raise ValueError(
                f"LabelMe shape of type {shape_type!r} is missing the "
                f"required {missing!r} field."
            )
        points = _validate_labelme_points(points_raw, shape_type, label)
        if shape_type == "rectangle":
            if len(points) < 2:
                raise ValueError(
                    f"LabelMe rectangle shape (label={label!r}) has "
                    f"{len(points)} point(s); expected at least 2."
                )
            xyxy = _rectangle_to_xyxy(points)
            polygon = _xyxy_to_polygon(xyxy)
        else:
            if len(points) < 3:
                raise ValueError(
                    f"LabelMe polygon shape (label={label!r}) has "
                    f"{len(points)} point(s); expected at least 3."
                )
            xyxy = polygon_to_xyxy(polygon=points).astype(np.float32)
            polygon = points
        if with_masks:
            # Pass rounded float vertices so polygon_to_mask clips finite coordinates
            # past int32 safely instead of wrapping them to INT32_MIN.
            mask = polygon_to_mask(
                polygon=np.round(polygon),
                resolution_wh=resolution_wh,
            )
        group_id = shape.get("group_id")
        index = None
        if group_id is not None:
            group_key = (label, group_id)
            index = group_indices.get(group_key)
        if index is not None:
            xyxy_list[index][:2] = np.minimum(xyxy_list[index][:2], xyxy[:2])
            xyxy_list[index][2:] = np.maximum(xyxy_list[index][2:], xyxy[2:])
            if with_masks:
                masks[index] |= mask
        else:
            if group_id is not None:
                group_indices[group_key] = len(xyxy_list)
            xyxy_list.append(xyxy)
            class_ids.append(class_to_index[label])
            if with_masks:
                masks.append(mask)

    if skipped_types:
        warnings.warn(
            f"Skipped unsupported LabelMe shape type(s) {sorted(skipped_types)}; "
            f"only {list(SUPPORTED_SHAPE_TYPES)} are imported.",
            UserWarning,
            stacklevel=2,
        )

    if not xyxy_list:
        return Detections.empty()

    xyxy = np.array(xyxy_list, dtype=np.float32)
    class_id = np.array(class_ids, dtype=int)
    if not with_masks:
        return Detections(xyxy=xyxy, class_id=class_id)

    return Detections(xyxy=xyxy, class_id=class_id, mask=np.array(masks, dtype=bool))


def load_labelme_annotations(
    images_directory_path: str,
    annotations_directory_path: str,
    force_masks: bool = False,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Load LabelMe annotations and convert them to
    :class:`~supervision.detection.core.Detections`.

    LabelMe stores one JSON file per image, each containing a list of ``shapes``.
    ``rectangle`` shapes become bounding boxes; ``polygon`` shapes become masks
    (and their bounding boxes); other shape types are skipped with a warning.
    When any polygon is present in a file or when ``force_masks`` is ``True``,
    both ``rectangle`` and ``polygon`` shapes produce masks: rectangles via a
    four-corner polygon fill. Class names are inferred from the labels present
    across all files and assigned sorted, zero-based ids.

    Each image is located by the basename of the JSON's ``imagePath`` joined to
    ``images_directory_path``; the directory portion of ``imagePath`` (which
    LabelMe stores relative to the JSON file) is ignored, so annotation-supplied
    path traversal cannot escape ``images_directory_path``.

    Args:
        images_directory_path: Path to the directory containing the images.
        annotations_directory_path: Path to the directory containing the LabelMe
            ``.json`` files.
        force_masks: If ``True``, load masks for every image regardless of
            whether it contains polygon shapes.

    Returns:
        A tuple of ``(classes, image_paths, annotations)``.

    Raises:
        ValueError: If an annotation's ``imagePath`` is missing, empty, or
            resolves to ``..`` or ``.``.
        ValueError: If two annotation files reference the same image basename.
        ValueError: If a mask is needed for a file whose ``imageWidth`` or
            ``imageHeight`` is missing, null or zero, and the image size cannot be
            read from the image.

    Examples:
        ```python
        from supervision.dataset.formats.labelme import load_labelme_annotations

        classes, image_paths, annotations = load_labelme_annotations(
            images_directory_path="<IMAGES_DIRECTORY_PATH>",
            annotations_directory_path="<ANNOTATIONS_DIRECTORY_PATH>",
        )

        classes
        # ['dog', 'person']
        ```
    """
    annotation_paths = sorted(
        str(path)
        for path in list_files_with_extensions(
            directory=annotations_directory_path, extensions=["json"]
        )
    )

    # Two-pass design (collect all class labels first, then assign IDs) requires
    # materialising all annotation dicts upfront.
    entries: list[LabelMeDict] = [
        read_json_file(file_path=annotation_path)
        for annotation_path in annotation_paths
    ]

    class_names = {
        shape.get("label")
        for entry in entries
        for shape in entry.get("shapes", [])
        if _shape_type(shape) in SUPPORTED_SHAPE_TYPES
    } - {None}
    classes, class_to_index = _index_class_names(class_names)

    image_paths: list[str] = []
    annotations: dict[str, Detections] = {}
    for entry in entries:
        shapes = entry.get("shapes", [])
        raw_image_path = entry.get("imagePath")
        if not raw_image_path:
            raise ValueError(
                "A LabelMe annotation file is missing the required "
                "'imagePath' field or it is empty."
            )
        # ponytail: basename-only, no symlink resolution — images_directory_path
        # is trusted; annotation-driven traversal is neutralised by .name.
        # See createml._resolve_image_path for the full .resolve()+parents pattern.
        # LabelMe writes imagePath with the separator of the OS that saved the file,
        # so files saved on Windows hold backslashes. PureWindowsPath splits on both
        # separators on every OS, as LabelMe does when it reads its own files.
        image_name = PureWindowsPath(raw_image_path).name
        if not image_name or image_name in ("..", "."):
            raise ValueError(
                f"LabelMe annotation has an invalid 'imagePath' {raw_image_path!r}."
            )
        image_path = str(Path(images_directory_path) / image_name)
        if image_path in annotations:
            raise ValueError(
                f"Duplicate image basename {image_name!r} resolved from multiple "
                "annotation files. All annotation files must reference unique "
                "image basenames."
            )
        # If forced or a polygon exists, every supported shape gets a mask.
        with_masks = (
            # Forced for every file, so the shape scan is skipped.
            force_masks
            # At least one polygon in this file.
            or any(_shape_type(shape) == "polygon" for shape in shapes)
        )
        resolution_wh = (0, 0)
        if with_masks:
            # Only mask rasterization needs the image dimensions.
            if entry.get("imageWidth") and entry.get("imageHeight"):
                resolution_wh = (
                    int(entry["imageWidth"]),
                    int(entry["imageHeight"]),
                )
            else:
                # LabelMe wrote no image size before version 3.6.
                try:
                    resolution_wh = _image_file_resolution_wh(image_path)
                except (
                    OSError,
                    # The image is over Pillow's pixel limit.
                    Image.DecompressionBombError,
                    # Pillow raises these for malformed EXIF data.
                    SyntaxError,
                    ValueError,
                    struct.error,
                ) as exc:
                    raise ValueError(
                        f"LabelMe annotation for {image_name!r} requires "
                        "'imageWidth' and 'imageHeight' to build masks, but they are "
                        "missing, null or zero, and the image size cannot be read from "
                        f"{image_path!r}."
                    ) from exc
        annotations[image_path] = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index=class_to_index,
            resolution_wh=resolution_wh,
            with_masks=with_masks,
        )
        image_paths.append(image_path)

    return classes, image_paths, annotations


def _build_shape(
    label: str,
    points: list[list[float]],
    shape_type: str,
    group_id: int | None = None,
) -> LabelMeDict:
    """Build a LabelMe shape with optional instance grouping."""
    return {
        "label": label,
        "points": points,
        "group_id": group_id,
        "description": "",
        "shape_type": shape_type,
        "flags": {},
    }


def detections_to_labelme_shapes(
    detections: Detections, classes: list[str]
) -> list[LabelMeDict]:
    """Convert :class:`~supervision.detection.core.Detections` into a list of LabelMe
    shape dicts.

    Masked detections are exported as ``polygon`` shapes (one per connected
    component, with each hole spliced into its outer contour by a zero-width seam
    rather than exported as a shape of its own); box-only detections — and masked
    detections whose mask yields no polygon contour (e.g. an empty or sub-pixel
    mask) — are exported as ``rectangle`` shapes, so no detection is silently
    dropped.
    Disconnected components of one mask share a ``group_id`` unique to that
    detection within the image.

    Args:
        detections: The detections to export.
        classes: List of class names indexed by ``class_id``.

    Returns:
        A list of LabelMe shape dicts ready to embed in a ``.json`` annotation.
        Empty detections give an empty list.

    Raises:
        ValueError: If ``detections`` is non-empty and ``detections.class_id`` is
            ``None``.
        ValueError: If any ``class_id`` value is out of range for ``classes``.
    """
    if len(detections) == 0:
        return []
    class_ids = detections.class_id
    if class_ids is None:
        raise ValueError(_LABELME_MISSING_CLASS_ID)
    masks = detections.mask
    shapes: list[LabelMeDict] = []
    for index in range(len(detections)):
        class_index = int(class_ids[index])
        _check_class_index(class_index, index, len(classes))
        label = classes[class_index]
        if masks is not None:
            mask_arr = np.asarray(masks[index], dtype=np.bool_)
            polygons = approximate_mask_with_polygons(mask=mask_arr, bridge_holes=True)
        else:
            polygons = []
        if polygons:
            group_id = index if len(polygons) > 1 else None
            for polygon in polygons:
                points = [[float(x), float(y)] for x, y in polygon]
                shapes.append(_build_shape(label, points, "polygon", group_id))
        else:
            x_min, y_min, x_max, y_max = (
                float(value) for value in detections.xyxy[index]
            )
            points = [[x_min, y_min], [x_max, y_max]]
            shapes.append(_build_shape(label, points, "rectangle"))
    return shapes


def save_labelme_annotations(
    dataset: DetectionDataset,
    annotations_directory_path: str,
    *,
    images_directory_path: str | None = None,
) -> None:
    """Export a :class:`~supervision.dataset.core.DetectionDataset` to per-image LabelMe
    ``.json`` files.

    Image dimensions are read from grayscale or color arrays without changing pixels.
    Each ``imagePath`` is relative to its JSON directory when the relative path
    leads to the intended image. It is absolute when the relative path cannot
    represent the target, such as across Windows drives, or when resolving the
    annotation directory changes the directory used for relative lookup.
    Images are referenced, not copied by this function.

    Args:
        dataset: The :class:`~supervision.dataset.core.DetectionDataset` to write.
        annotations_directory_path: Directory where the LabelMe ``.json`` files
            are written (created if it does not exist).
        images_directory_path: Directory containing images already copied for this
            export. If ``None``, reference the dataset's original image paths.

    Raises:
        ValueError: If two image paths map to the same output .json stem,
            which would cause one annotation file to overwrite another.

    Examples:
        ```pycon
        >>> import tempfile
        >>> import supervision as sv
        >>> from PIL import Image
        >>> from supervision.dataset.formats.labelme import save_labelme_annotations
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     image_path = str(Path(tmp) / "dog.jpg")
        ...     Image.new("RGB", (20, 10)).save(image_path)
        ...     detections = sv.Detections(
        ...         xyxy=np.array([[1, 1, 5, 5]]), class_id=np.array([0])
        ...     )
        ...     dataset = sv.DetectionDataset(
        ...         classes=["dog"],
        ...         images=[image_path],
        ...         annotations={image_path: detections},
        ...     )
        ...     save_labelme_annotations(
        ...         dataset=dataset,
        ...         annotations_directory_path=f"{tmp}/annotations",
        ...     )
        ...     print(sorted(path.name for path in Path(tmp, "annotations").iterdir()))
        ['dog.json']

        ```
    """
    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: f"{Path(image_path).stem}.json",
        output_kind="LabelMe annotation",
    )
    requested_annotations_directory = Path(annotations_directory_path)
    requested_annotations_directory.mkdir(parents=True, exist_ok=True)
    annotations_directory = requested_annotations_directory.resolve()
    lexical_directory = Path(os.path.abspath(requested_annotations_directory))
    same_directory = lexical_directory.parts == annotations_directory.parts
    if lexical_directory.anchor == "//":
        # POSIX can treat a double slash as a separate root, so verify the alias.
        single_root = Path("/", *lexical_directory.parts[1:])
        if single_root == annotations_directory:
            try:
                same_directory = lexical_directory.samefile(annotations_directory)
            except OSError:
                same_directory = False
    for image_path, image, detections in dataset:
        image_height, image_width = image.shape[:2]
        image_target = Path(image_path)
        if images_directory_path is not None:
            image_target = Path(images_directory_path) / image_target.name
        image_target = image_target.parent.resolve() / image_target.name
        try:
            image_reference = os.path.relpath(image_target, annotations_directory)
        except ValueError:
            image_reference = str(image_target)
        # Windows relpath can fold distinct directory components into one prefix.
        relative_target = os.path.normpath(annotations_directory / image_reference)
        if not same_directory or relative_target != str(image_target):
            image_reference = str(image_target)
        labelme_dict: LabelMeDict = {
            "version": _LABELME_EXPORT_VERSION,
            "flags": {},
            "shapes": detections_to_labelme_shapes(
                detections=detections, classes=dataset.classes
            ),
            "imagePath": image_reference,
            "imageData": None,
            "imageHeight": int(image_height),
            "imageWidth": int(image_width),
        }
        annotation_path = annotations_directory / f"{Path(image_path).stem}.json"
        save_json_file(data=labelme_dict, file_path=str(annotation_path))
