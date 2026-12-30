import math
import os
import warnings
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING
from unicodedata import normalize
from xml.etree.ElementTree import Element, SubElement

if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset

import numpy as np
import numpy.typing as npt
from defusedxml.ElementTree import parse, tostring
from defusedxml.minidom import parseString
from tqdm.auto import tqdm

from supervision import _cv2 as cv2
from supervision.dataset.utils import (
    _check_class_index,
    _index_class_names,
    _select_image_paths,
    _warn_skipped_files,
    approximate_mask_with_polygons,
    check_no_basename_collisions,
)
from supervision.detection.core import Detections
from supervision.detection.shapes.converters import (
    mask_to_polygons,
    polygon_to_mask,
    polygon_to_xyxy,
)
from supervision.io.file import list_files_with_extensions

_PASCAL_VOC_MISSING_CLASS_ID = "Detections must include class_id for Pascal VOC export."
_PASCAL_VOC_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


def object_to_pascal_voc(
    xyxy: npt.NDArray[np.number],
    name: str,
    polygon: npt.NDArray[np.number] | None = None,
) -> Element:
    """Build a Pascal VOC ``<object>`` XML element for one detection.

    ``<bndbox>`` follows the Pascal VOC devkit's 1-based inclusive pixel indices:
    only ``xmin`` and ``ymin`` shift by one, while ``xmax`` and ``ymax`` already
    name the last covered pixel. Coordinates are rounded to the nearest integer
    pixel. Polygon vertices are points, so every vertex shifts by one. The input
    arrays are never mutated.

    Args:
        xyxy: Bounding box ``[x1, y1, x2, y2]`` in zero-indexed pixel coordinates,
            with ``x2`` and ``y2`` on the far edge of the box, as
            :class:`~supervision.detection.core.Detections` stores it. Shape ``(4,)``.
        name: Class label string written to the ``<name>`` child element.
        polygon: Optional segmentation polygon in zero-indexed pixel coordinates.
            Shape ``(N, 2)``.

    Returns:
        An XML ``Element`` rooted at ``<object>`` containing ``<name>``,
        ``<bndbox>``, and optionally ``<polygon>`` children.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.dataset.formats.pascal_voc import object_to_pascal_voc
        >>> elem = object_to_pascal_voc(np.array([0, 0, 10, 10]), name="cat")
        >>> elem.find("bndbox/xmin").text
        '1'
        >>> elem.find("bndbox/xmax").text
        '10'

        ```
    """
    root = Element("object")

    object_name = SubElement(root, "name")
    object_name.text = name

    # Order the corners so a reversed box is written as the same rectangle
    # rather than with xmin past xmax. The VOC minimum offset applies after the
    # corners are ordered; maxima already denote the far edge of the box.
    x_min, x_max = min(xyxy[0], xyxy[2]), max(xyxy[0], xyxy[2])
    y_min, y_max = min(xyxy[1], xyxy[3]), max(xyxy[1], xyxy[3])

    bndbox = SubElement(root, "bndbox")
    xmin = SubElement(bndbox, "xmin")
    # Promote NumPy scalars (e.g. float16) to Python numbers before adding 1 so
    # narrow dtypes cannot round `x_min + 1` back onto `x_min` or `x_max`.
    xmin_value = round(x_min.item() + 1 if isinstance(x_min, np.generic) else x_min + 1)
    ymin_value = round(y_min.item() + 1 if isinstance(y_min, np.generic) else y_min + 1)
    # Keep positive subpixel boxes ordered after integer rounding; otherwise the
    # loader's reversed-corner normalization would silently move and enlarge them.
    xmax_value = max(round(x_max), xmin_value)
    ymax_value = max(round(y_max), ymin_value)
    xmin.text = str(xmin_value)
    ymin = SubElement(bndbox, "ymin")
    ymin.text = str(ymin_value)
    xmax = SubElement(bndbox, "xmax")
    xmax.text = str(xmax_value)
    ymax = SubElement(bndbox, "ymax")
    ymax.text = str(ymax_value)

    if polygon is not None:
        _append_polygon(root, polygon)

    return root


def _append_polygon(root: Element, polygon: npt.NDArray[np.number]) -> None:
    """Append a ``<polygon>`` child to ``root``, shifting vertices to 1-based."""
    # Rebind instead of `+= 1`: the caller's polygon must not be shifted.
    if np.issubdtype(polygon.dtype, np.floating) and polygon.dtype.itemsize < 8:
        polygon = polygon.astype(np.float64) + 1
    else:
        polygon = polygon + 1
    object_polygon = SubElement(root, "polygon")
    for index, point in enumerate(polygon, start=1):
        x_coordinate, y_coordinate = point
        x = SubElement(object_polygon, f"x{index}")
        x.text = str(x_coordinate)
        y = SubElement(object_polygon, f"y{index}")
        y.text = str(y_coordinate)


def detections_to_pascal_voc(
    detections: Detections,
    classes: list[str],
    filename: str,
    image_shape: tuple[int, int, int],
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.75,
) -> str:
    """Converts a :class:`~supervision.detection.core.Detections` object to Pascal VOC
    XML format.

    A mask is written as one object with one polygon per retained connected component.
    Contours with fewer than three points, such as a single pixel, are dropped when
    other parts yield polygons.
    :func:`~supervision.dataset.formats.pascal_voc.load_pascal_voc_annotations`
    merges the polygons back into one mask. Each retained hole is joined to its outer
    contour by a zero-width seam.

    Args:
        detections: A :class:`~supervision.detection.core.Detections` object
            containing bounding boxes,
            class ids, and other relevant information.
        classes: A list of class names corresponding to the
            class ids in the :class:`~supervision.detection.core.Detections`
            object.
        filename: The name of the image file associated with the detections.
        image_shape: The shape of the image
            file associated with the detections.
        min_image_area_percentage: Minimum area of each mask contour, relative
            to the mask's height times width. This limit is skipped when the mask
            yields just one valid contour.
        max_image_area_percentage: Maximum area of each mask contour, relative
            to the mask's height times width. Parts are filtered one by one, so an
            object written with several parts can exceed this limit in total.
        approximation_percentage: The percentage of
            polygon points to be removed from the input polygon, in the range [0, 1).
    Returns:
        An XML string in Pascal VOC format representing the detections.

    Raises:
        ValueError: If a detection has a missing or non-integer ``class_id``.
        ValueError: If any ``class_id`` value is out of range for ``classes``.

    Note:
        ``detections`` is never mutated by this function; the source ``xyxy``
        array is unchanged after the call. The function is therefore safe to
        call multiple times on the same
        :class:`~supervision.detection.core.Detections` object. Empty masks and
        masks with no valid contour are written as bounding boxes; contours
        excluded by the area filters remain omitted.
    """
    height, width, depth = image_shape

    # Create root element
    annotation = Element("annotation")

    # Add folder element
    folder = SubElement(annotation, "folder")
    folder.text = "VOC"

    # Add filename element
    file_name = SubElement(annotation, "filename")
    file_name.text = filename

    # Add source element
    source = SubElement(annotation, "source")
    database = SubElement(source, "database")
    database.text = "roboflow.ai"

    # Add size element
    size = SubElement(annotation, "size")
    w = SubElement(size, "width")
    w.text = str(width)
    h = SubElement(size, "height")
    h.text = str(height)
    d = SubElement(size, "depth")
    d.text = str(depth)

    # Add segmented element
    segmented = SubElement(annotation, "segmented")
    segmented.text = "0"

    # Add object elements
    for index, (xyxy, mask, _, class_id, _, _) in enumerate(detections):
        if class_id is None:
            raise ValueError(_PASCAL_VOC_MISSING_CLASS_ID)
        if not isinstance(class_id, (int, np.integer)):
            raise ValueError(
                f"Detections class_id must be an integer for Pascal VOC export, "
                f"got {type(class_id)!r}."
            )
        _check_class_index(class_id, index, len(classes))
        name = classes[class_id]
        # An empty mask (e.g. a box-only COCO annotation) has no polygon to
        # write, so fall back to the bounding box instead of dropping it.
        if mask is not None and mask.any():
            polygons = approximate_mask_with_polygons(
                mask=mask,
                min_image_area_percentage=min_image_area_percentage,
                max_image_area_percentage=max_image_area_percentage,
                approximation_percentage=approximation_percentage,
                bridge_holes=True,
            )
            if not polygons and not mask_to_polygons(mask=mask):
                # Preserve area-filtered omissions; only invalid contours fall back.
                annotation.append(object_to_pascal_voc(xyxy=xyxy, name=name))
                continue
            if not polygons:
                # Every contour fell outside the area filters: omit the object.
                continue
            # One detection stays one object: its disconnected parts become further
            # <polygon> children, and the box spans all of them. Contour extrema
            # are outermost mask pixels; the VOC maximum is the far edge
            # immediately after the last covered pixel.
            xyxy = polygon_to_xyxy(polygon=np.concatenate(polygons)) + np.array(
                [0, 0, 1, 1]
            )
            next_object = object_to_pascal_voc(
                xyxy=xyxy, name=name, polygon=polygons[0]
            )
            for polygon in polygons[1:]:
                _append_polygon(next_object, polygon)
            annotation.append(next_object)
        else:
            next_object = object_to_pascal_voc(xyxy=xyxy, name=name)
            annotation.append(next_object)

    # Generate XML string
    xml_string = str(
        parseString(tostring(annotation).decode("utf-8")).toprettyxml(indent="  ")
    )
    return xml_string


def _stem_key(stem: str) -> str:
    """Return the key under which a VOC image stem and XML stem pair up."""
    # Order combining marks before case folding can turn them into letters.
    return normalize("NFC", normalize("NFD", stem).casefold())


def _pick_annotated_image(
    image_paths: list[str], xml_path: Path, listed_extensions: Collection[str]
) -> str:
    """Choose which of the images sharing one XML file receives its labels.

    Args:
        image_paths: Two or more images that match the XML file.
        xml_path: The shared annotation file.
        listed_extensions: Lowercase image extensions that take precedence when
            ``<filename>`` does not decide.

    Returns:
        The image named by ``<filename>``, else the only one with a listed
            extension.

    Raises:
        ValueError: If neither rule picks an image.
    """
    root = parse(xml_path).getroot()
    declared = "" if root is None else (root.findtext("filename") or "").strip()
    declared_name = PureWindowsPath(declared).name
    for image_path in image_paths:
        if Path(image_path).name == declared_name:
            return image_path

    photos = ", ".join(image_paths)
    fix = (
        "set <filename> in the XML to the name of the image it describes, or give "
        "the images distinct file stems, each with its own XML file."
    )
    listed = [
        image_path
        for image_path in image_paths
        if Path(image_path).suffix.lower() in listed_extensions
    ]
    if len(listed) != 1:
        raise ValueError(
            f"Ambiguous Pascal VOC annotation: {xml_path!s} is shared by {photos}. "
            f"To fix this, {fix}"
        )
    warnings.warn(
        f"Pascal VOC annotation {xml_path!s} is shared by {photos} and its "
        f"<filename> names none of them, so {listed[0]} keeps the labels. To choose "
        f"another image, {fix}",
        UserWarning,
        stacklevel=4,
    )
    return listed[0]


def _match_annotations(
    image_paths: list[str],
    directory: Path,
    listed_extensions: Collection[str] = _PASCAL_VOC_IMAGE_EXTENSIONS,
) -> dict[str, Path]:
    """Pair VOC files independently of filesystem case sensitivity.

    Args:
        image_paths: Image files in this split.
        directory: Directory containing the XML files.
        listed_extensions: Lowercase image extensions that take precedence when
            several images share one XML file.

    Returns:
        Matched XML paths keyed by image path. Unlabelled images are omitted.

    Raises:
        ValueError: If a matching listed XML entry is not a file or an
            annotation match is ambiguous.

    Example:
        ```pycon
        >>> from pathlib import Path
        >>> from supervision.dataset.formats.pascal_voc import _match_annotations
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     xml = Path(folder) / "a.xml"
        ...     xml.touch()
        ...     pairs = _match_annotations(["A.jpg", "b.jpg"], Path(folder))
        ...     print(pairs["A.jpg"].name)
        a.xml

        ```
    """
    direct_lookup = False
    try:
        xml_paths = list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except PermissionError:
        # Search-only directories can still allow access by exact filename.
        direct_lookup = True
        xml_paths = [directory / f"{Path(image).stem}.xml" for image in image_paths]

    images: dict[str, list[str]] = defaultdict(list)
    labels: dict[str, dict[str, Path]] = defaultdict(dict)
    for image in image_paths:
        images[_stem_key(Path(image).stem)].append(image)
    for xml in xml_paths:
        key = _stem_key(xml.stem)
        if key not in images or xml.suffix.lower() != ".xml":
            continue
        if xml.is_file():
            labels[key][xml.name] = xml
        elif not direct_lookup:
            raise ValueError(f"Pascal VOC annotation is not a file: {xml!s}.")

    matches = {}
    for key, group in images.items():
        candidates = labels.get(key)
        if not candidates:
            continue
        if len(candidates) == 1:
            xml = next(iter(candidates.values()))
            image = (
                group[0]
                if len(group) == 1
                else _pick_annotated_image(group, xml, listed_extensions)
            )
            matches[image] = xml
            continue

        # When names differ only by case, require distinct exact matches.
        used: set[tuple[int, int] | str] = set()
        named: dict[str, list[str]] = defaultdict(list)
        for image in group:
            named[f"{Path(image).stem}.xml"].append(image)
        for name, sharers in named.items():
            image = sharers[0]
            if name not in candidates:
                raise ValueError(
                    f"Ambiguous Pascal VOC annotation for {image!r}: "
                    f"expected a unique {name!r}. Use distinct image and XML stems."
                )
            xml = candidates.pop(name)
            if len(sharers) > 1:
                image = _pick_annotated_image(sharers, xml, listed_extensions)
            info = xml.stat()
            identity: tuple[int, int] | str = (info.st_dev, info.st_ino)
            # Only a listing confirms distinct spellings. Resolve listed names
            # to catch symlinks when the filesystem supplies no inode numbers.
            if not info.st_ino and not direct_lookup:
                identity = str(xml.resolve())
            if identity in used:
                raise ValueError(
                    f"Ambiguous Pascal VOC annotation: no unique match for {xml!s}."
                )
            used.add(identity)
            matches[image] = xml
    return matches


def load_pascal_voc_annotations(
    images_directory_path: str,
    annotations_directory_path: str,
    force_masks: bool = False,
    show_progress: bool = False,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Load Pascal VOC XML annotations in sorted image-path order.

    Args:
        images_directory_path: The path to the directory containing the images.
            Files with a ``.bmp``, ``.jpeg``, ``.jpg``, ``.png``, ``.tif``,
            ``.tiff`` or ``.webp`` extension are loaded. Any other file is loaded
            if it can be opened as an image. Files that cannot are skipped with one
            warning that names them; hidden files and the ``.xml`` file of an image
            are ignored silently.
        annotations_directory_path: The path to the directory containing the
            PASCAL VOC annotation files. If listing is denied, only the
            original direct lookup by image stem and ``.xml`` is available.
        force_masks: If True, forces masks to be loaded for all
            annotations, regardless of whether they are present.
        show_progress: If True, display a progress bar during loading.

    Returns:
        A tuple with a sorted list of class names, a sorted list of paths to images,
            and a dictionary with image paths as keys and corresponding
            Detections instances as values.

    Raises:
        ValueError: If several images share an XML file and neither its
            ``<filename>`` nor a single listed extension picks one.
        ValueError: If a matching XML entry in the directory listing is
            not a regular file or the match is ambiguous. Within a normalized
            stem group, XML symlinks to the same file are ambiguous. Without
            inode IDs, the loader detects shared targets only when the links
            resolve to the same path. If listing is also denied, it rejects
            two exact ``<stem>.xml`` matches in that group.
    """
    # Keep distinct spellings even when Path equality ignores case on Windows.
    image_paths, skipped_paths = _select_image_paths(
        files=list_files_with_extensions(directory=images_directory_path),
        extensions=_PASCAL_VOC_IMAGE_EXTENSIONS,
        label_suffix=".xml",
        stem_key=_stem_key,
    )
    _warn_skipped_files(skipped_paths)

    matches = _match_annotations(image_paths, Path(annotations_directory_path))
    classes: list[str] = []
    annotations = {}

    for image_path in tqdm(
        image_paths,
        total=len(image_paths),
        desc="Loading Pascal VOC annotations",
        disable=not show_progress,
    ):
        annotation_path = matches.get(image_path)
        if annotation_path is None:
            annotations[image_path] = Detections.empty()
            continue

        tree = parse(annotation_path)
        root = tree.getroot()
        if root is None:
            raise ValueError(f"Failed to parse XML root from {annotation_path}")

        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from path: {image_path}")
        resolution_wh = (image.shape[1], image.shape[0])
        annotation, classes = detections_from_xml_obj(
            root, classes, resolution_wh, force_masks
        )
        annotations[image_path] = annotation

    # Classes are collected in the order they first appear, which depends on
    # which file each one is in. VOC has no class list, so give ids in sorted
    # name order instead: train and valid splits that hold the same classes
    # then get the same class ids.
    sorted_classes, class_to_index = _index_class_names(classes)
    if sorted_classes != classes:
        new_class_ids = np.array(
            [class_to_index[class_name] for class_name in classes], dtype=int
        )
        for detections in annotations.values():
            detections.class_id = new_class_ids[detections.class_id]

    return sorted_classes, image_paths, annotations


def detections_from_xml_obj(
    root: Element,
    classes: list[str],
    resolution_wh: tuple[int, int],
    force_masks: bool = False,
) -> tuple[Detections, list[str]]:
    """Converts an XML object in Pascal VOC format to a Detections object.

    ``<bndbox>`` is read as 1-based, inclusive Pascal VOC devkit pixel indices:
    ``xmin`` and ``ymin`` are shifted down by one, while ``xmax`` and ``ymax`` are
    kept, since they already equal the far edge of the box in zero-indexed
    coordinates. Polygon vertices are points, so every vertex is shifted by one.

    Expected XML format:
    <annotation>
        ...
        <object>
            <name>dog</name>
            <bndbox>
                <xmin>48</xmin>
                <ymin>240</ymin>
                <xmax>195</xmax>
                <ymax>371</ymax>
            </bndbox>
            <polygon>
                <x1>48</x1>
                <y1>240</y1>
                <x2>195</x2>
                <y2>240</y2>
                <x3>195</x3>
                <y3>371</y3>
                <x4>48</x4>
                <y4>371</y4>
            </polygon>
        </object>
    </annotation>

    Args:
        root: Parsed Pascal VOC ``<annotation>`` XML element.
        classes: Existing class names used to assign stable class ids.
        resolution_wh: Image resolution as ``(width, height)`` for mask
            rasterization.
        force_masks: If True, returns a mask array for every object even when
            no ``<polygon>`` element is present.

    Returns:
        A tuple containing a Detections object and an
            updated list of class names, extended with the class names
            from the XML object. The Detections ``class_id`` is always an
            integer-dtype array, including the zero-``<object>`` (background)
            case where it is empty.
    """
    xyxy: list[list[float]] = []
    class_names: list[str] = []
    masks: list[npt.NDArray[np.bool_]] = []
    # Masks for every object when forced or any object has a polygon; else boxes only.
    with_masks = (
        # Forced for every file, so the object scan is skipped.
        force_masks
        # At least one object of this file carries a `<polygon>` element.
        or any(_with_poly_mask(obj) for obj in root.findall("object"))
    )
    extended_classes = classes[:]
    for obj in root.findall("object"):
        class_name = _get_required_text(obj, "name")
        class_names.append(class_name)

        bbox = obj.find("bndbox")
        if bbox is None:
            raise ValueError("Missing bndbox in Pascal VOC annotation.")
        x1 = _parse_coordinate(_get_required_text(bbox, "xmin"), "xmin")
        y1 = _parse_coordinate(_get_required_text(bbox, "ymin"), "ymin")
        x2 = _parse_coordinate(_get_required_text(bbox, "xmax"), "xmax")
        y2 = _parse_coordinate(_get_required_text(bbox, "ymax"), "ymax")

        # Order the corners, as the LabelMe loader does for its rectangles: a
        # Pascal VOC box names two corners explicitly, so a reversed pair
        # describes the same rectangle rather than being malformed input.
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        xyxy.append([x1, y1, x2, y2])

        object_mask: npt.NDArray[np.bool_] = np.zeros(
            (resolution_wh[1], resolution_wh[0]), dtype=bool
        )
        for polygon_element in obj.findall("polygon"):
            polygon = parse_polygon_points(polygon_element)
            # https://github.com/roboflow/supervision/issues/144
            polygon -= 1

            # Round only after the 1-index offset, as the YOLO and LabelMe loaders
            # round zero-indexed vertices; rounding first would move `.5` values.
            mask_from_polygon = polygon_to_mask(
                polygon=np.round(polygon).astype(np.int32),
                resolution_wh=resolution_wh,
            )
            object_mask |= mask_from_polygon.astype(bool)

        if with_masks:
            masks.append(object_mask)

    xyxy_arr: npt.NDArray[np.float32]
    if xyxy:
        xyxy_arr = np.array(xyxy, dtype=np.float32)
    else:
        xyxy_arr = np.empty((0, 4), dtype=np.float32)

    # VOC indices are 1-based and inclusive, so only the minimum coordinates
    # shift back; maximum coordinates already name the far edge.
    xyxy_arr[:, :2] -= 1

    for k in sorted(set(class_names)):
        if k not in extended_classes:
            extended_classes.append(k)
    # dtype=int forced: on a background image class_names is empty, so
    # np.array([]) would default to float64 and fail Detections' integer
    # class_id validation. Redundant on the non-empty path (ints already).
    class_id = np.array(
        [extended_classes.index(class_name) for class_name in class_names],
        dtype=int,
    )

    mask_arr: npt.NDArray[np.bool_] | None
    if not with_masks:
        mask_arr = None
    elif masks:
        mask_arr = np.array(masks, dtype=bool)
    else:
        # Background image with force_masks=True: masks is empty, and
        # np.array([]) would collapse to shape (0,). Detections requires a 3D
        # (0, H, W) mask, so build the empty stack explicitly.
        mask_arr = np.empty((0, resolution_wh[1], resolution_wh[0]), dtype=bool)

    annotation = Detections(
        xyxy=xyxy_arr,
        mask=mask_arr,
        class_id=class_id,
    )

    return annotation, extended_classes


def _with_poly_mask(obj: Element) -> bool:
    return obj.find("polygon") is not None


def _parse_coordinate(text: str, tag: str) -> float:
    """Parse one Pascal VOC coordinate written as an integer or a decimal.

    Exporters that keep sub-pixel boxes write values such as ``48.5`` or ``48.0``, which
    ``int()`` rejects. Anything that is not a finite number still raises.
    """
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f"Invalid '{tag}' value {text!r} in Pascal VOC annotation.")
    return value


def parse_polygon_points(polygon: Element) -> npt.NDArray[np.float64]:
    """Parse ``<polygon>`` vertices, keeping decimal values as written.

    Vertices stay floats so the caller can apply the 1-index offset before rounding them
    to pixels for rasterisation.

    Raises:
        ValueError: If a coordinate element has no text, holds a non-finite or
            non-numeric value, or the polygon has an odd number of coordinates.
    """
    coordinates: list[float] = []
    for coord in polygon.findall(".//*"):
        if coord.text is None:
            raise ValueError("Missing polygon coordinate value in Pascal VOC.")
        coordinates.append(_parse_coordinate(coord.text, coord.tag))
    if len(coordinates) % 2 != 0:
        raise ValueError(
            "Pascal VOC polygon must have an even number of coordinate values, "
            f"got {len(coordinates)}."
        )
    if not coordinates:
        return np.empty((0, 2), dtype=np.float64)
    return np.array(
        [(coordinates[i], coordinates[i + 1]) for i in range(0, len(coordinates), 2)],
        dtype=np.float64,
    )


def _get_required_text(element: Element, tag: str) -> str:
    child = element.find(tag)
    if child is None or child.text is None:
        raise ValueError(f"Missing '{tag}' in Pascal VOC annotation.")
    return child.text


def save_pascal_voc_annotations(
    dataset: "DetectionDataset",
    annotations_directory_path: str,
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.75,
    show_progress: bool = False,
) -> None:
    """Write Pascal VOC XML annotation files for every image in *dataset*.

    Files are written as UTF-8, whatever the platform's default encoding is.
    Two-dimensional grayscale images are recorded with depth 1 without conversion.

    Args:
        dataset: Dataset whose annotations are saved.
        annotations_directory_path: Destination directory for ``.xml`` files;
            created automatically if it does not exist.
        min_image_area_percentage: Minimum area of each mask contour, relative to
            the mask's height times width. This limit is skipped when the mask
            yields just one valid contour. Must be in ``[0, 1]``. Default ``0.0``
            keeps every contour.
        max_image_area_percentage: Maximum area of each mask contour, relative to
            the mask's height times width. Parts are filtered one by one, so an
            object written with several parts can exceed this limit in total. Must
            be in ``[0, 1]``. Default ``1.0`` keeps every contour.
        approximation_percentage: Fraction of polygon vertices to remove when
            approximating instance masks as polygons. Range ``[0, 1)``. Default
            ``0.75`` applies aggressive simplification.
        show_progress: If ``True``, display a tqdm progress bar while writing
            annotation files. Default ``False``.

    Raises:
        ValueError: If two image paths map to the same ``.xml`` output name.

    Examples:
        ```pycon
        >>> import tempfile
        >>> from supervision.dataset.core import DetectionDataset
        >>> from supervision.dataset.formats.pascal_voc import (
        ...     save_pascal_voc_annotations,
        ... )
        >>> dataset = DetectionDataset(classes=[], images=[], annotations={})
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     save_pascal_voc_annotations(dataset, tmpdir)

        ```
    """

    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: f"{Path(image_path).stem}.xml",
        output_kind="Pascal VOC annotation",
    )
    Path(annotations_directory_path).mkdir(parents=True, exist_ok=True)
    for image_path, image, annotations in tqdm(
        dataset,
        total=len(dataset),
        desc="Saving Pascal VOC annotations",
        disable=not show_progress,
    ):
        annotation_name = Path(image_path).stem
        annotations_path = os.path.join(
            annotations_directory_path, f"{annotation_name}.xml"
        )
        image_name = Path(image_path).name
        image_depth = 1 if image.ndim == 2 else image.shape[2]
        pascal_voc_xml = detections_to_pascal_voc(
            detections=annotations,
            classes=dataset.classes,
            filename=image_name,
            image_shape=(image.shape[0], image.shape[1], image_depth),
            min_image_area_percentage=min_image_area_percentage,
            max_image_area_percentage=max_image_area_percentage,
            approximation_percentage=approximation_percentage,
        )
        # The XML declaration names no encoding, so readers decode it as UTF-8.
        with open(annotations_path, "w", encoding="utf-8") as f:
            f.write(pascal_voc_xml)
