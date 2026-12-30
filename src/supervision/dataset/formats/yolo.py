from __future__ import annotations

import math
import os
import stat
import warnings
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import yaml
from tqdm.auto import tqdm

from supervision.config import ISCROWD_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.dataset.utils import (
    _image_file_resolution_wh,
    _select_image_paths,
    _warn_skipped_files,
    approximate_mask_with_polygons,
    check_no_basename_collisions,
)
from supervision.detection._data import get_data_item
from supervision.detection.core import Detections
from supervision.detection.shapes._typing import _DetectionDataType
from supervision.detection.shapes.boxes import _sort_box_corners
from supervision.detection.shapes.compact_mask import (
    CompactMask,
    _polygon_to_compact_mask,
)
from supervision.detection.shapes.converters import (
    mask_to_polygons,
    polygon_to_mask,
    polygon_to_xyxy,
)
from supervision.detection.shapes.polygons import merge_multi_segment
from supervision.io.file import (
    _open_txt_file,
    _read_txt_lines,
    list_files_with_extensions,
    save_text_file,
    save_yaml_file,
)

if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset


#: Error raised for detections without ``class_id`` on YOLO export; shared by the
#: pre-export check in :meth:`~supervision.dataset.core.DetectionDataset.as_yolo`
#: and the label writer.
_YOLO_MISSING_CLASS_ID = "Class ID is required for YOLO annotations."


def _is_yolo_crowd_row(data: _DetectionDataType | None) -> bool:
    """Check whether row metadata marks a YOLO annotation as crowd.

    Args:
        data: Metadata selected for one detection row.

    Returns:
        Whether the row has a truthy crowd flag.

    Examples:
        ```pycon
        >>> from supervision.config import ISCROWD_DATA_FIELD
        >>> from supervision.dataset.formats.yolo import _is_yolo_crowd_row
        >>> _is_yolo_crowd_row({ISCROWD_DATA_FIELD: [1]})
        True
        >>> _is_yolo_crowd_row({ISCROWD_DATA_FIELD: [0]})
        False

        ```
    """
    if data is None:
        return False
    iscrowd = data.get(ISCROWD_DATA_FIELD)
    if iscrowd is None:
        return False
    return bool(np.asarray(iscrowd))


def _annotations_requiring_class_id(
    annotations: dict[str, Detections], ignore_crowd: bool
) -> dict[str, Detections]:
    """Select annotation sets for YOLO class-ID validation.

    Args:
        annotations: Detection sets keyed by image path.
        ignore_crowd: Whether the label writer skips crowd rows.

    Returns:
        Annotation sets to validate. When crowd rows are skipped, sets with
        class IDs and sets with only crowd rows are excluded.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.config import ISCROWD_DATA_FIELD
        >>> from supervision.detection.core import Detections
        >>> from supervision.dataset.formats.yolo import _annotations_requiring_class_id
        >>> crowd = Detections(
        ...     xyxy=np.array([[0, 0, 2, 2]]),
        ...     data={ISCROWD_DATA_FIELD: np.array([1])},
        ... )
        >>> annotations = {"crowd.jpg": crowd}
        >>> _annotations_requiring_class_id(annotations, ignore_crowd=True)
        {}
        >>> list(_annotations_requiring_class_id(annotations, ignore_crowd=False))
        ['crowd.jpg']

        ```
    """
    if not ignore_crowd:
        return annotations
    requiring_class_id = {}
    for path, detections in annotations.items():
        if detections.class_id is not None:
            continue
        crowd_flags = detections.data.get(ISCROWD_DATA_FIELD)
        if crowd_flags is not None:
            crowd_data = {ISCROWD_DATA_FIELD: crowd_flags}
            # Index before converting to bool, as the writer does for subclass
            # arrays and list-valued metadata.
            if all(
                _is_yolo_crowd_row(get_data_item(crowd_data, index))
                for index in range(len(detections))
            ):
                continue
        requiring_class_id[path] = detections
    return requiring_class_id


#: Image file extensions the YOLO detection and pose loaders take as images without
#: reading them; matched case-insensitively.
_YOLO_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".bmp",
    ".dng",
    ".jpg",
    ".jpeg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
)

#: YAML tag of a ``<<`` merge key, whose merged entries explicit keys may override.
_YAML_MERGE_TAG = "tag:yaml.org,2002:merge"

#: YAML tag of a string scalar, used to find the ``names`` key in data.yaml.
_YAML_STR_TAG = "tag:yaml.org,2002:str"


def _parse_box(values: list[str]) -> npt.NDArray[np.float32]:
    """Parse a YOLO ``x_center y_center width height`` box into relative ``xyxy``.

    Returns the corners of
    :func:`~supervision.dataset.formats.yolo._parse_relative_xyxy` as a
    ``float32`` array, the precision of the detection loader.
    """
    return np.array(_parse_relative_xyxy(values=values), dtype=np.float32)


def _parse_relative_xyxy(values: list[str]) -> tuple[float, float, float, float]:
    """Validate a YOLO ``x_center y_center width height`` box, return its corners.

    The corners are relative ``(x_min, y_min, x_max, y_max)`` Python floats, so
    a caller picks the array precision it stores them in.

    Every value must be finite: ``nan`` or an infinity cannot place a box, and
    ``nan`` would pass the extent check below unnoticed. A negative width or
    height would place ``x_min`` past ``x_max``, breaking the ordering every
    consumer of ``xyxy`` assumes:
    :func:`~supervision.detection.overlap.iou.box_iou_batch` reports no
    overlap between identical regions,
    :meth:`~supervision.detection.core.Detections.with_nms` stops suppressing,
    and the :class:`~supervision.detection.core.Detections` ``area`` property
    turns negative when only one of the two extents is negative. Reject both
    here rather than let a corrupt label travel on.
    """
    x_center, y_center, width, height = values
    numbers = [float(value) for value in values]
    if not all(math.isfinite(number) for number in numbers):
        raise ValueError(
            f"Invalid box ({x_center!r}, {y_center!r}, {width!r}, {height!r}) in YOLO "
            "annotation; expected a finite center, width and height."
        )
    box_x_center, box_y_center, box_width, box_height = numbers
    if box_width < 0 or box_height < 0:
        raise ValueError(
            f"Invalid box extent ({width!r}, {height!r}) in YOLO annotation; "
            "expected a non-negative width and height."
        )
    return (
        box_x_center - box_width / 2,
        box_y_center - box_height / 2,
        box_x_center + box_width / 2,
        box_y_center + box_height / 2,
    )


def _box_to_polygon(box: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return np.array(
        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
        dtype=np.float32,
    )


def _parse_polygon(values: list[str]) -> npt.NDArray[np.float32]:
    return np.array(values, dtype=np.float32).reshape(-1, 2)


def _polygons_to_masks(
    polygons: Sequence[npt.NDArray[np.number]], resolution_wh: tuple[int, int]
) -> npt.NDArray[np.bool_]:
    return np.array(
        [
            polygon_to_mask(
                polygon=np.round(polygon).astype(np.int32),
                resolution_wh=resolution_wh,
            )
            for polygon in polygons
        ],
        dtype=bool,
    )


def _polygons_to_compact_masks(
    polygons: Sequence[npt.NDArray[np.number]], resolution_wh: tuple[int, int]
) -> CompactMask:
    """Encode nonempty polygons individually, retaining only crop-scoped RLE.

    The result is lossless: it decodes to the pixels of
    :func:`~supervision.dataset.formats.yolo._polygons_to_masks`. Each polygon is
    rasterized full-frame and encoded by
    :func:`~supervision.detection.shapes.compact_mask._polygon_to_compact_mask` before
    the next one is drawn, so the temporary memory stays bounded by a few frame-sized
    buffers whatever the number of polygons, and a dense ``(N, H, W)`` stack is never
    constructed.
    """
    return CompactMask.merge(
        [
            _polygon_to_compact_mask(vertices=vertices, resolution_wh=resolution_wh)
            for vertices in polygons
        ]
    )


def _check_line_is_parsable(values: list[str], line: str, is_obb: bool) -> None:
    """Raise unless a YOLO line carries enough tokens for a box, polygon or OBB.

    Five tokens are a box, six add a trailing confidence or tracker id, and seven or
    more are a polygon. ``is_obb=True`` reads nine-token four-corner lines only, where
    an odd coordinate count cannot be paired into vertices. Anything else cannot be read
    as any of them.
    """
    if is_obb:
        if len(values) == 9:
            return
        raise ValueError(
            f"Invalid YOLO OBB annotation line {line!r}; expected 9 tokens "
            f"(class id and four corner pairs), got {len(values)}."
        )
    if len(values) >= 5:
        return
    raise ValueError(
        f"Invalid YOLO annotation line {line!r}; expected at least 5 tokens "
        f"(class id and four box values), got {len(values)}."
    )


def _is_axis_aligned_box_line(values: list[str], is_obb: bool) -> bool:
    """Return True when a YOLO line is an axis-aligned box, possibly with extras.

    Five tokens are ``class x y w h``. Six tokens add a trailing confidence or
    tracker id from Ultralytics ``save_txt``. Those six values cannot be a
    polygon: three xy pairs need seven tokens. OBB four-corner lines stay on
    the polygon path.
    """
    if len(values) == 5:
        return True
    return len(values) == 6 and not is_obb


def _with_seg_mask(lines: list[str]) -> bool:
    """Return True when any annotation line encodes a polygon rather than a box.

    A YOLO polygon has a class id plus at least three xy pairs, so seven or more tokens.
    Six tokens are a box with a trailing confidence or tracker id, which Ultralytics
    writes from ``save_txt``.
    """
    return any(len(line.split()) > 6 for line in lines)


def _check_names_keys_unique(
    loader: yaml.SafeLoader, root: yaml.Node, file_path: str
) -> None:
    """Reject a data.yaml that declares ``names`` twice or repeats a key inside it.

    PyYAML keeps only the last value of a repeated mapping key, so either repeat
    would silently relabel annotations. Keys are compared after construction:
    ``1``, ``01``, ``1.0``, and ``true`` all collapse to one dict key.

    Raises:
        ValueError: If the root repeats ``names``.
        ValueError: If a ``names`` mapping repeats a key.
    """
    if not isinstance(root, yaml.MappingNode):
        return
    visited: set[int] = set()

    def merged_mappings(node: yaml.MappingNode) -> list[yaml.MappingNode]:
        """Return merge sources in YAML precedence order."""
        result: list[yaml.MappingNode] = []
        for key, value in node.value:
            if key.tag == _YAML_MERGE_TAG:
                values = (
                    value.value if isinstance(value, yaml.SequenceNode) else [value]
                )
                result.extend(
                    item for item in values if isinstance(item, yaml.MappingNode)
                )
        return result

    def check_names(node: yaml.MappingNode) -> None:
        """Reject duplicate explicit keys in each contributing names mapping."""
        if id(node) in visited:
            return
        visited.add(id(node))
        seen: set[Any] = set()
        for key_node, _ in node.value:
            # Explicit keys only; `<<` merges are visited by the `merged_mappings` loop.
            if (
                # A scalar key, which can be built into a plain value to compare.
                isinstance(key_node, yaml.ScalarNode)
                # Not the merge key, whose value is a mapping to merge, not a class.
                and key_node.tag != _YAML_MERGE_TAG
            ):
                key = loader.construct_object(key_node)
                if key in seen:
                    raise ValueError(
                        f"Found duplicate class key {key!r} in 'names' "
                        f"at '{file_path}'."
                    )
                seen.add(key)
        for source in merged_mappings(node):
            check_names(source)

    def find_names(node: yaml.MappingNode, seen: set[int]) -> yaml.Node | None:
        """Find the effective names node while allowing overrides."""
        if id(node) in seen:
            return None
        seen.add(id(node))
        # Each `names` value written directly here; more than one means a repeated key.
        values = [
            value
            for key, value in node.value
            # A scalar key resolved as a YAML string, the kind the `names` key is.
            if isinstance(key, yaml.ScalarNode)
            and key.tag == _YAML_STR_TAG
            # The `names` key, which holds the class list.
            and key.value == "names"
        ]
        if len(values) > 1:
            raise ValueError(
                f"Found duplicate key 'names' in data.yaml at '{file_path}'."
            )
        if values:
            return cast(yaml.Node, values[0])
        for source in merged_mappings(node):
            value = find_names(source, seen)
            if value is not None:
                return value
        return None

    names_node = find_names(root, set())
    if isinstance(names_node, yaml.MappingNode):
        check_names(names_node)


def _load_data_yaml(file_path: str) -> Any:
    """Parse a YOLO data.yaml file, rejecting repeated ``names`` keys.

    The node tree is checked before construction, because the constructed dict
    has already dropped all but the last value of a repeated key.

    Raises:
        ValueError: If ``names`` is declared twice.
        ValueError: If ``names`` repeats a key.
    """
    with open(file_path, encoding="utf-8") as file:
        loader = yaml.SafeLoader(file)
        try:
            root = loader.get_single_node()
            if root is None:
                return None
            _check_names_keys_unique(loader=loader, root=root, file_path=file_path)
            return loader.construct_document(root)
        finally:
            loader.dispose()


def _read_data_yaml(file_path: str) -> dict[str, Any]:
    """Read a YOLO data.yaml file and check that its root is a mapping.

    Args:
        file_path: Path to the data.yaml file.

    Returns:
        The parsed data.yaml content.

    Raises:
        ValueError: If the YAML root is not a mapping.
        ValueError: If ``names`` is declared twice.
        ValueError: If a ``names`` mapping repeats a key.
    """
    data: dict[str, Any] = _load_data_yaml(file_path=file_path)
    if not isinstance(data, dict):
        raise ValueError(
            f"Expected mapping in data.yaml at '{file_path}',"
            f" got {type(data).__name__}."
        )
    return data


def _extract_class_names(file_path: str) -> list[str]:
    """Read a YOLO data.yaml file and return its class names by class index.

    Args:
        file_path: Path to the data.yaml file.

    Returns:
        Class names in class-index order.

    Raises:
        ValueError: If the YAML root is not a mapping.
        ValueError: If ``names`` is
            invalid as described in
            :func:`~supervision.dataset.formats.yolo._extract_class_names_from_data`.
    """
    return _extract_class_names_from_data(
        data=_read_data_yaml(file_path=file_path), file_path=file_path
    )


def _is_int_like(key: Any) -> bool:
    """Return whether a data.yaml ``names`` key is an int or a digit string."""
    # bool subclasses int; YAML `true`/`false` must not become class indices
    if isinstance(key, bool):
        return False
    if isinstance(key, int):
        return True
    if isinstance(key, str):
        stripped = key.strip()
        return stripped.isdigit()
    return False


def _extract_class_ids_from_data(data: dict[str, Any]) -> list[int]:
    """Return the class ids data.yaml declares, aligned with its class names.

    A ``names`` list declares ids ``0`` to ``N - 1``. A dict with numeric keys
    declares exactly its keys, which may start above ``0`` or skip values. A
    dict with non-numeric keys is read by position. Call this only after
    :func:`~supervision.dataset.formats.yolo._extract_class_names_from_data`
    has validated ``names``.
    """
    names = data["names"]
    if isinstance(names, dict) and all(_is_int_like(key) for key in names):
        return sorted(int(key) for key in names)
    return list(range(len(names)))


def _class_ids_to_indices(
    class_id: npt.NDArray[np.integer], declared_class_ids: list[int]
) -> npt.NDArray[np.intp]:
    """Map label class ids to positions in the class-name list of data.yaml.

    Raises:
        ValueError: If a class id is not declared in data.yaml ``names``.
    """
    try:
        declared = np.asarray(declared_class_ids, dtype=int)
    except OverflowError:
        # Keep wide YAML IDs in sorted order so they still occupy their class positions.
        declared = np.asarray(declared_class_ids, dtype=object)
    unknown = class_id[~np.isin(class_id, declared)]
    if unknown.size:
        raise ValueError(
            f"class id {int(unknown[0])} is not declared in data.yaml 'names'."
        )
    # `declared` is sorted, so each id's insertion point is its name's position.
    return np.searchsorted(declared, class_id)


def _extract_class_names_from_data(data: dict[str, Any], file_path: str) -> list[str]:
    """Return class names from parsed YOLO data.yaml content ordered by class index.

    Supports list and dict forms of the ``names`` field. Dict keys that are
    all int-like (plain ints or digit strings) are sorted numerically so
    class index 10 follows index 9. All-non-numeric keys are sorted
    lexicographically. Mixed numeric/non-numeric keys raise ``ValueError``.
    Boolean YAML keys (``true``/``false``) are excluded from numeric sorting
    because ``bool`` is a subclass of ``int`` in Python.

    Args:
        data: The parsed data.yaml content.
        file_path: Path to the data.yaml file, named in error messages.

    Returns:
        Class names in class-index order.

    Raises:
        ValueError: If ``names`` is neither a list nor a dict.
        ValueError: If the ``names`` dict has mixed key types.
    """
    names = data.get("names")
    if isinstance(names, dict):
        keys = list(names.keys())
        int_like = [_is_int_like(k) for k in keys]
        if any(int_like) and not all(int_like):
            mixed_numeric = [k for k, il in zip(keys, int_like) if il][:3]
            mixed_other = [k for k, il in zip(keys, int_like) if not il][:3]
            raise ValueError(
                f"Expected 'names' dict in data.yaml at '{file_path}' to have either "
                f"all numeric or all non-numeric keys, got a mix: "
                f"numeric {mixed_numeric} and non-numeric {mixed_other} keys."
            )
        if all(int_like):
            sorted_keys = sorted(keys, key=lambda k: int(k))
            numeric_ids = [int(key) for key in sorted_keys]
            for left, right in pairwise(numeric_ids):
                # Case: keys `1` and `"1"` give one number, so one id names two classes.
                if left == right:
                    raise ValueError(
                        f"Found duplicate class id {left} in 'names' at '{file_path}'."
                    )
        else:
            sorted_keys = sorted(keys, key=str)
        return [str(names[key]) for key in sorted_keys]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError(
        "Expected 'names' to be a list or dict in data.yaml at "
        f"'{file_path}', got {type(names).__name__}."
    )


def _is_positive_whole_number(value: Any) -> bool:
    """Return whether a YAML value is a positive whole number.

    Whole-number floats such as ``17.0`` count; booleans do not, although ``bool``
    subclasses ``int`` in Python.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value > 0
    return isinstance(value, float) and value.is_integer() and value > 0


def _extract_pose_value_count(file_path: str) -> int:
    """Read a YOLO data.yaml file and return the keypoint values per pose label.

    Args:
        file_path: Path to the data.yaml file.

    Returns:
        ``K * D``, or ``0`` when data.yaml has no ``kpt_shape``.

    Raises:
        ValueError: If the YAML root is not a mapping.
        ValueError: If ``kpt_shape`` is
            invalid as described in
            :func:`~supervision.dataset.formats.yolo._extract_pose_value_count_from_data`.
    """
    return _extract_pose_value_count_from_data(
        data=_read_data_yaml(file_path=file_path), file_path=file_path
    )


def _extract_pose_value_count_from_data(data: dict[str, Any], file_path: str) -> int:
    """Return the number of keypoint values that follow the box in a pose label.

    Ultralytics pose datasets declare ``kpt_shape: [K, D]`` in data.yaml and
    write each label as ``class x y w h`` followed by ``K * D`` keypoint values.

    Args:
        data: The parsed data.yaml content.
        file_path: Path to the data.yaml file, named in error messages.

    Returns:
        ``K * D``, or ``0`` when data.yaml has no ``kpt_shape``.

    Raises:
        ValueError: If ``kpt_shape`` is not ``[K, 2]`` or ``[K, 3]`` with a
            positive whole number ``K``.
    """
    if "kpt_shape" not in data:
        return 0
    kpt_shape = data["kpt_shape"]
    # Reject a `kpt_shape` that is not `[K, 2]` or `[K, 3]` with a positive whole `K`.
    if not (
        # A list, so its length and items can be read safely.
        isinstance(kpt_shape, list)
        # Exactly the two entries `[K, D]`.
        and len(kpt_shape) == 2
        # Both are positive whole numbers; booleans are refused and `17.0` accepted.
        and all(_is_positive_whole_number(value) for value in kpt_shape)
        # The values per keypoint, `D`, are 2 or 3 and nothing else.
        and kpt_shape[1] in (2, 3)
    ):
        raise ValueError(
            f"Expected 'kpt_shape' in data.yaml at '{file_path}' to be"
            f" [number of keypoints, 2 or 3], got {kpt_shape!r}. Fix it, or"
            " remove 'kpt_shape' if the dataset has no keypoints."
        )
    return int(kpt_shape[0]) * int(kpt_shape[1])


def _drop_keypoints(
    lines: list[str], pose_value_count: int, *, pose_predictions: bool = False
) -> list[str]:
    """Keep the box of each pose row and leave other label formats alone by default.

    In prediction mode every row must match the declared skeleton followed by zero, one
    or two numeric fields (confidence, track id or both). A single extra field is
    ambiguous, so neither is stored.
    """
    kept: list[str] = []
    expected = 5 + pose_value_count
    for line in lines:
        values = line.split()
        if pose_predictions:
            if not expected <= len(values) <= expected + 2:
                raise ValueError(
                    f"Expected {expected} pose values and up to two extra fields, "
                    f"got {len(values)}."
                )
            if not all(math.isfinite(float(value)) for value in values[5:]):
                raise ValueError("Expected finite keypoints and prediction fields.")
        elif len(values) != expected:
            kept.append(line)
            continue
        kept.append(" ".join(values[:5]))
    return kept


def _obb_prediction_to_label(line: str) -> str:
    """Keep the class and four corners of an Ultralytics OBB prediction.

    Args:
        line: A class ID and four corner pairs, with up to two trailing fields.

    Returns:
        The first nine fields joined by single spaces.

    Raises:
        ValueError: If the row has fewer than nine or more than eleven fields, the
            class ID is not a whole number that fits a NumPy integer, or any corner
            or trailing field is not a finite number.

    Example:
        ```pycon
        >>> _obb_prediction_to_label("1 0 0 1 0 1 1 0 1 0.9 12")
        '1 0 0 1 0 1 1 0 1'

        ```
    """
    values = line.split()
    if not 9 <= len(values) <= 11:
        raise ValueError(
            f"Expected 9 OBB values and up to two extra fields, got {len(values)}."
        )
    limits = np.iinfo(int)
    if not limits.min <= _parse_class_id(values[0]) <= limits.max:
        raise ValueError(f"OBB class id {values[0]!r} does not fit a NumPy integer.")
    if not all(math.isfinite(float(value)) for value in values[1:]):
        raise ValueError("Expected finite OBB corners and prediction fields.")
    return " ".join(values[:9])


def _image_name_to_annotation_name(image_name: str) -> str:
    base_name, _ = os.path.splitext(image_name)
    return base_name + ".txt"


def _parse_class_id(value: str) -> int:
    """Parse a YOLO class id written as an integer or as a whole decimal number.

    Label files saved with ``np.savetxt`` write every column as a float, such as
    ``1.000000000000000000e+00``, and Ultralytics reads the class column as a float, so
    such datasets train there. Values that are not finite whole numbers still raise.
    """
    try:
        return int(value)
    except ValueError:
        pass
    try:
        class_id = Decimal(value)
    except InvalidOperation:
        raise ValueError(
            f"Invalid class id {value!r} in YOLO annotation; expected a whole number."
        ) from None
    if not class_id.is_finite() or class_id != class_id.to_integral_value():
        raise ValueError(
            f"Invalid class id {value!r} in YOLO annotation; expected a whole number."
        )
    return int(class_id)


def yolo_annotations_to_detections(
    lines: list[str],
    resolution_wh: tuple[int, int],
    with_masks: bool,
    is_obb: bool = False,
    *,
    compact_masks: bool = False,
) -> Detections:
    """Convert YOLO annotation lines into
    :class:`~supervision.detection.core.Detections`.

    When ``is_obb=False``, five-token lines are axis-aligned boxes. Six-token
    lines add a trailing confidence or tracker id, which is ignored. Lines with
    seven or more tokens are polygons; an even token count means a polygon
    followed by one confidence or tracker id, which is also ignored. A polygon
    line that is malformed rather than annotated, with an odd coordinate count
    and no extra field, is indistinguishable from the latter and is read the
    same way. When ``is_obb=True``, annotations must use the nine-token
    four-corner OBB format. Pose keypoints are not stripped here;
    :func:`~supervision.dataset.formats.yolo.load_yolo_annotations` drops them
    before calling this function.

    Args:
        lines: YOLO annotation rows for one image.
        resolution_wh: Image width and height in pixels.
        with_masks: Whether to rasterize polygons and boxes into masks.
        is_obb: Whether to parse oriented bounding boxes.
        compact_masks: When `True` and `with_masks=True`, encode each mask as
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` instead of
            retaining a dense NumPy stack. Has no effect when masks are disabled.

    Returns:
        Parsed detections with dense masks by default, compact masks on request,
        or no masks when disabled or `lines` is empty.

    Raises:
        ValueError: If a line has fewer than five tokens, or is not nine tokens
            with ``is_obb=True``.
        ValueError: If a class id is not a whole number.
        ValueError: If a box value is not finite, or a box has a negative width
            or height.
        ValueError: If a coordinate token is not numeric.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.yolo import yolo_annotations_to_detections
        >>> detections = yolo_annotations_to_detections(
        ...     ["0 0.1 0.1 0.2 0.1 0.2 0.2"], (100, 80),
        ...     with_masks=True, compact_masks=True,
        ... )
        >>> detections.mask.shape
        (1, 80, 100)

        ```
    """
    if len(lines) == 0:
        return Detections.empty()

    class_id_list: list[int] = []
    relative_xyxy_list: list[npt.NDArray[np.number]] = []
    relative_polygon_list: list[npt.NDArray[np.float32]] = []
    relative_xyxyxyxy_list: list[npt.NDArray[np.float32]] = []
    w, h = resolution_wh
    for line in lines:
        values = line.split()
        # Every line passing this check appends exactly one box below, which keeps
        # class_id_list aligned with relative_xyxy_list.
        _check_line_is_parsable(values=values, line=line, is_obb=is_obb)
        class_id_list.append(_parse_class_id(values[0]))
        if _is_axis_aligned_box_line(values, is_obb):
            if len(values) == 6:
                _ = float(values[5])
            box = _parse_box(values=values[1:5])
            relative_xyxy_list.append(box)
            if with_masks:
                relative_polygon_list.append(_box_to_polygon(box=box))
        else:
            polygon_values = values[1:]
            if not is_obb and len(polygon_values) % 2:
                _ = float(polygon_values.pop())
            polygon = _parse_polygon(values=polygon_values)
            relative_xyxy_list.append(polygon_to_xyxy(polygon=polygon))
            if is_obb:
                relative_xyxyxyxy_list.append(np.array(values[1:], dtype=np.float32))
            if with_masks:
                relative_polygon_list.append(polygon)

    class_id = np.array(class_id_list, dtype=int)
    relative_xyxy = np.array(relative_xyxy_list, dtype=np.float32)
    xyxy = relative_xyxy * np.array([w, h, w, h], dtype=np.float32)
    data: _DetectionDataType = {}

    if is_obb:
        relative_xyxyxyxy = np.array(relative_xyxyxyxy_list, dtype=np.float32)
        xyxyxyxy = relative_xyxyxyxy.reshape(-1, 4, 2)
        xyxyxyxy *= np.array([w, h], dtype=np.float32)
        data[ORIENTED_BOX_COORDINATES] = cast(npt.NDArray[np.generic], xyxyxyxy)

    if not with_masks:
        return Detections(class_id=class_id, xyxy=xyxy, data=data)

    polygons = [
        polygon * np.array(resolution_wh, dtype=np.float32)
        for polygon in relative_polygon_list
    ]
    mask: npt.NDArray[np.bool_] | CompactMask
    if compact_masks:
        mask = _polygons_to_compact_masks(
            polygons=polygons, resolution_wh=resolution_wh
        )
    else:
        mask = _polygons_to_masks(polygons=polygons, resolution_wh=resolution_wh)
    return Detections(class_id=class_id, xyxy=xyxy, data=data, mask=mask)


def _remap_yolo_export_lines(lines: list[str], class_ids: list[int]) -> list[str]:
    """Restore source class IDs in serialized YOLO rows."""
    remapped = []
    for line in lines:
        class_id, values = line.split(" ", 1)
        remapped.append(f"{class_ids[int(class_id)]} {values}")
    return remapped


def _read_label_file(file_path: str) -> tuple[list[str], tuple[int, int] | None]:
    """Read the non-blank lines of a YOLO label file and identify that file.

    The identity, ``(st_dev, st_ino)``, comes from the handle the lines are read from,
    so a label file removed or replaced after it is read can neither abort the load nor
    be taken for another file. It is ``None`` when the filesystem cannot report one; the
    shared-label warning is then skipped for that file.

    Args:
        file_path: Path to the YOLO label file.

    Returns:
        The non-blank lines without newline characters, and the file identity or
        ``None``.

    Example:
        ```pycon
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     label_path = os.path.join(directory, "frame.txt")
        ...     save_text_file(["0 0.5 0.5 0.2 0.2", ""], label_path)
        ...     lines, _ = _read_label_file(label_path)
        >>> lines
        ['0 0.5 0.5 0.2 0.2']

        ```
    """
    with _open_txt_file(file_path) as label_file:
        lines = _read_txt_lines(label_file, skip_empty=True)
        try:
            label_stat = os.fstat(label_file.fileno())
        except OSError:
            return lines, None
    # st_ino identifies a file only when non-zero; a zero inode would make distinct
    # label files on the same device look shared.
    if label_stat.st_ino == 0:
        return lines, None
    return lines, (label_stat.st_dev, label_stat.st_ino)


def _is_same_label_file(first_path: str, second_path: str) -> bool:
    """Confirm that two label paths still name one file.

    A filesystem can give the inode of a removed file to a new one, so an equal
    identity recorded during the load is not proof by itself.

    Example:
        ```pycon
        >>> _is_same_label_file("missing-first.txt", "missing-second.txt")
        False

        ```
    """
    try:
        return os.path.samefile(first_path, second_path)
    except OSError:
        return False


def _has_label_identity(file_path: str, label_identity: tuple[int, int]) -> bool:
    """Check that a label path still opens the file with the given identity.

    The status comes from an open handle, as in
    :func:`~supervision.dataset.formats.yolo._read_label_file`, so both identities come
    from the same call rather than from a handle and a path lookup.

    Args:
        file_path: Path to the YOLO label file.
        label_identity: The ``(st_dev, st_ino)`` identity that
            :func:`~supervision.dataset.formats.yolo._read_label_file` returned.

    Returns:
        ``True`` if the path opens the file with that identity, ``False`` if it opens
        another file or cannot be opened or identified.

    Example:
        ```pycon
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     label_path = os.path.join(directory, "frame.txt")
        ...     save_text_file(["0 0.5 0.5 0.2 0.2"], label_path)
        ...     _, label_identity = _read_label_file(label_path)
        ...     has_identity = _has_label_identity(label_path, label_identity)
        ...     os.remove(label_path)
        ...     has_identity_after_removal = _has_label_identity(
        ...         label_path, label_identity
        ...     )
        >>> has_identity, has_identity_after_removal
        (True, False)

        ```
    """
    try:
        with open(file_path, "rb") as label_file:
            label_stat = os.fstat(label_file.fileno())
    except OSError:
        return False
    return (label_stat.st_dev, label_stat.st_ino) == label_identity


def _warn_if_shared_label(
    label_images: dict[tuple[int, int], list[tuple[str, str]]],
    label_identity: tuple[int, int] | None,
    image_path: str,
    annotation_path: str,
) -> None:
    """Record the first image for a nonempty label file and warn about aliases.

    Args:
        label_images: Maps each file identity to image and label path pairs.
        label_identity: Device and inode of the label file. If ``None``, do not
            record the image or warn.
        image_path: Path to the image loading the label.
        annotation_path: Path used to read the label file.

    Example:
        ```pycon
        >>> first_images = {}
        >>> _warn_if_shared_label(first_images, (1, 2), "frame.jpg", "frame.txt")
        >>> first_images[(1, 2)]
        [('frame.jpg', 'frame.txt')]

        ```
    """
    if label_identity is None:
        return
    # Retain aliases so later matches survive removal or retargeting of an earlier path.
    aliases = label_images.setdefault(label_identity, [])
    if not aliases or _has_label_identity(annotation_path, label_identity):
        for first_image, first_label in aliases:
            # Skip an entry that is not a different image still sharing this label file.
            if (
                # The same image again, which never shares a label with itself.
                first_image == image_path
                # A removed label's file identity can be reused, so confirm one file.
                # Last because it asks the filesystem.
                or not _is_same_label_file(first_label, annotation_path)
            ):
                continue
            warnings.warn(
                f"YOLO annotation file {first_label!r} is shared by images "
                f"{first_image!r} and {image_path!r}. Use unique image filenames "
                "without their extensions and distinct label files for each image.",
                UserWarning,
                stacklevel=3,
            )
            break
        aliases.append((image_path, annotation_path))


def load_yolo_annotations(
    images_directory_path: str,
    annotations_directory_path: str,
    data_yaml_path: str,
    force_masks: bool = False,
    is_obb: bool = False,
    show_progress: bool = False,
    *,
    compact_masks: bool = False,
    pose_predictions: bool = False,
    obb_predictions: bool = False,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Loads YOLO annotations and returns class names, images, and their corresponding
    detections.

    After listing images and before reading labels, checks both directories
    once and warns for each missing path or path blocked by a non-directory.
    This check does not change the image list or suppress label read errors.
    Individual missing labels still mean background and do not trigger this warning.

    Warns when two images load the same nonempty label file, identified by its
    device and inode number. A label file whose status cannot be read, or whose
    inode is reported as `0`, does not warn.

    Files with a ``.bmp``, ``.dng``, ``.jpg``, ``.jpeg``, ``.mpo``, ``.png``, ``.tif``,
    ``.tiff`` or ``.webp`` extension are loaded as images, and so is any other file that
    can be opened as one. Files that cannot be opened are skipped with one warning
    naming them; hidden files and the ``.txt`` file of an image are ignored silently.
    Images with the same stem, such as ``cat.jpg`` and ``cat.gif``, share one label
    file, so saving their labels raises ``ValueError`` until one is renamed.

    Args:
        images_directory_path: The path to the directory containing the images.
        annotations_directory_path: The path to the directory
            containing the YOLO annotation files.
        data_yaml_path: The path to the data
            YAML file containing class information and, for pose datasets,
            `kpt_shape`. By default, `[K, D]` makes rows of exactly
            `5 + K * D` values count as pose boxes, even for polygons of
            that length. This rule does not apply in OBB mode.
        force_masks: If True, forces masks to be loaded
            for all annotations, regardless of whether they are present.
            This parameter has no effect when `is_obb=True`; mask generation
            is always disabled for OBB annotations.
        is_obb: If True, loads the annotations in OBB format.
            OBB annotations are defined as `[class_id, x, y, x, y, x, y, x, y]`,
            where pairs of [x, y] are box corners.
        show_progress: If True, display a progress bar during loading.
        compact_masks: If True, store generated masks as
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` instead of
            dense NumPy arrays. Does not enable mask generation for box-only or
            OBB annotations. Each mask is rasterized full-frame before encoding.
        pose_predictions: Read every row as a pose box with the declared
            keypoints and optional trailing confidence and/or track id from
            Ultralytics `save_txt`. Only the class and box are retained. Discarded
            values must be finite numbers. Their meaning is not validated.
        obb_predictions: With `is_obb=True`, accept four corner pairs followed
            by up to two optional fields from Ultralytics `Results.save_txt`
            (confidence, track id or both). Only the class and corners are
            retained. A single extra value is ambiguous, so the loader checks
            for finite numbers without interpreting the extra fields. By
            default OBB rows must contain exactly nine values.

    Returns:
        A tuple containing class names, image file paths in sorted order, and a
        dictionary mapping image paths to
        :class:`~supervision.detection.core.Detections` instances.
            Each `class_id` indexes the class names, so a `names` dict such as
            `{1: cat, 2: dog}` loads label id `1` as class `0`.

    Raises:
        ValueError: If `pose_predictions=True` without `kpt_shape`, with
            `is_obb=True`, or if a prediction row has the wrong field count or a
            discarded field is nonnumeric or nonfinite.
        ValueError: If `obb_predictions=True` without `is_obb=True`, or if an
            OBB prediction has the wrong field count or contains a nonnumeric
            or nonfinite value.
        ValueError: If `data.yaml` is not a mapping.
        ValueError: If `data.yaml` `names` is missing, not a list or dict, or a
            dict mixing numeric and non-numeric keys.
        ValueError: If `data.yaml` `kpt_shape` is present but not `[K, 2]` or
            `[K, 3]`, `kpt_shape: null` included.
        ValueError: If an annotation file contains an invalid line or a class id
            that `names` does not declare; the message names the offending file.

    Example:
        ```python
        from supervision.dataset.formats.yolo import load_yolo_annotations

        classes, image_paths, annotations = load_yolo_annotations(
            images_directory_path="dataset/images",
            annotations_directory_path="dataset/labels",
            data_yaml_path="dataset/data.yaml",
            compact_masks=True,
        )
        ```
    """
    if is_obb and force_masks:
        warnings.warn(
            "`force_masks=True` has no effect when `is_obb=True`; "
            "mask generation is always disabled for OBB annotations.",
            UserWarning,
            stacklevel=2,
        )
    # Filesystems list files in different orders; sorting keeps the dataset order,
    # and so seeded splits, the same on every machine.
    image_paths, skipped_paths = _select_image_paths(
        files=list_files_with_extensions(directory=images_directory_path),
        extensions=_YOLO_IMAGE_EXTENSIONS,
        label_suffix=".txt",
    )
    _warn_skipped_files(skipped_paths)

    data = _read_data_yaml(file_path=data_yaml_path)
    classes = _extract_class_names_from_data(data=data, file_path=data_yaml_path)
    class_ids = _extract_class_ids_from_data(data=data)
    pose_value_count = _extract_pose_value_count(file_path=data_yaml_path)
    if pose_predictions and is_obb:
        raise ValueError("pose_predictions and is_obb cannot both be True.")
    if obb_predictions and not is_obb:
        raise ValueError("obb_predictions requires is_obb=True.")
    if pose_predictions and not pose_value_count:
        raise ValueError("pose_predictions requires kpt_shape in data.yaml.")
    if is_obb:
        # OBB rows are never pose labels, yet a nine-token OBB row would match
        # the pose length when 5 + K * D == 9 and lose its corners; kpt_shape
        # is still validated by the call above.
        pose_value_count = 0

    for argument, directory, effect in (
        ("images_directory_path", images_directory_path, "Check the image path."),
        (
            "annotations_directory_path",
            annotations_directory_path,
            "Images without label files are treated as background.",
        ),
    ):
        try:
            mode = Path(directory).stat().st_mode
        except FileNotFoundError:
            issue = f"was missing when checked. {effect}"
        except NotADirectoryError:
            issue = "has a parent that is not a directory."
        except OSError:
            # An inconclusive probe must not change how the loader handles I/O errors.
            continue
        else:
            if stat.S_ISDIR(mode):
                continue
            issue = "is not a directory."
        warnings.warn(
            f"YOLO {argument} '{directory}' {issue}", UserWarning, stacklevel=2
        )

    annotations = {}
    label_images: dict[tuple[int, int], list[tuple[str, str]]] = {}

    for image_path in tqdm(
        image_paths,
        total=len(image_paths),
        desc="Loading YOLO annotations",
        disable=not show_progress,
    ):
        image_stem = Path(image_path).stem
        annotation_path = os.path.join(annotations_directory_path, f"{image_stem}.txt")
        # Open the label instead of checking it first: a label removed between a
        # check and the open must load as missing, not abort the whole dataset.
        try:
            lines, label_identity = _read_label_file(annotation_path)
        except FileNotFoundError:
            annotations[image_path] = Detections.empty()
            continue

        w, h = _image_file_resolution_wh(image_path)
        resolution_wh = (w, h)
        try:
            if pose_value_count:
                lines = _drop_keypoints(
                    lines=lines,
                    pose_value_count=pose_value_count,
                    pose_predictions=pose_predictions,
                )
            elif obb_predictions:
                lines = [_obb_prediction_to_label(line) for line in lines]
            # Remove pose fields before checking for polygon masks.
            with_masks = not is_obb and (force_masks or _with_seg_mask(lines=lines))
            annotation = yolo_annotations_to_detections(
                lines=lines,
                resolution_wh=resolution_wh,
                with_masks=with_masks,
                is_obb=is_obb,
                compact_masks=compact_masks,
            )
            if annotation.class_id is not None:
                # data.yaml may declare ids such as {1: cat, 2: dog}; `classes`
                # is indexed by position, so class ids are remapped to match it.
                annotation.class_id = _class_ids_to_indices(
                    class_id=annotation.class_id, declared_class_ids=class_ids
                )
        except ValueError as error:
            # One bad label among thousands of files must be traceable to its file.
            raise ValueError(
                f"Invalid YOLO annotation file '{annotation_path}': {error}"
            ) from error
        if len(annotation):
            _warn_if_shared_label(
                label_images, label_identity, image_path, annotation_path
            )
        annotations[image_path] = annotation
    return classes, image_paths, annotations


def object_to_yolo(
    xyxy: npt.NDArray[np.number],
    class_id: int,
    image_shape: tuple[int, int] | tuple[int, int, int],
    polygon: npt.NDArray[np.number] | None = None,
) -> str:
    """Serialize one box or polygon using the source image's width and height.

    Args:
        xyxy: Bounding box in pixel coordinates ``[x1, y1, x2, y2]``.
        class_id: Class ID written before the normalized coordinates.
        image_shape: Image shape as ``(height, width)`` or
            ``(height, width, channels)``.
        polygon: Optional polygon vertices in pixel coordinates, shape ``(N, 2)``.

    Returns:
        A YOLO annotation line with coordinates normalized by the image dimensions.
        A reversed box, with ``x1 > x2`` or ``y1 > y2``, is written as the same
        rectangle with its corners ordered, so the line never carries a negative
        width or height.

    Examples:
        ```pycon
        >>> object_to_yolo(np.array([3, 2, 15, 10]), 0, (16, 24))
        '0 0.37500 0.37500 0.50000 0.50000'
        >>> object_to_yolo(np.array([15, 10, 3, 2]), 0, (16, 24))
        '0 0.37500 0.37500 0.50000 0.50000'

        ```
    """
    h, w = image_shape[:2]
    if polygon is None:
        xyxy_relative = xyxy / np.array([w, h, w, h], dtype=np.float32)
        # Detections does not enforce x_min <= x_max; a reversed box would be written
        # with a negative extent that the loader rejects.
        x_min, y_min, x_max, y_max = _sort_box_corners(xyxy_relative[np.newaxis])[0]
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min
        return f"{int(class_id)} {x_center:.5f} {y_center:.5f} {width:.5f} {height:.5f}"
    else:
        polygon_relative = polygon / np.array([w, h], dtype=np.float32)
        polygon_relative = polygon_relative.reshape(-1)
        polygon_parsed = " ".join([f"{value:.5f}" for value in polygon_relative])
        return f"{int(class_id)} {polygon_parsed}"


def detections_to_yolo_annotations(
    detections: Detections,
    image_shape: tuple[int, int] | tuple[int, int, int],
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.75,
    is_obb: bool = False,
    ignore_crowd: bool = True,
    merge_segments: bool = True,
) -> list[str]:
    """Convert detections to YOLO annotation lines.

    By default, disconnected mask contours are joined with zero-width seams and
    written as one polygon line per detection. With ``merge_segments=False``, each
    disconnected contour is written on a separate line. Holes are joined to their
    outer contour by a zero-width seam.

    Args:
        detections: The detections to serialize. Each detection must have a
            valid integer ``class_id``. When ``is_obb=True``, each non-empty
            detection must also carry ``detections.data['xyxyxyxy']`` with
            shape ``(N, 4, 2)``.
        image_shape: The ``(height, width)`` or ``(height, width, channels)``
            shape of the source image, used to normalize coordinates to ``[0, 1]``.
        min_image_area_percentage: Minimum area of each mask contour, relative to
            the mask's height times width. This limit is skipped when the mask
            yields just one valid contour. Ignored when ``is_obb=True``.
        max_image_area_percentage: Maximum area of each mask contour, relative to
            the mask's height times width. Contours are filtered one by one, before
            ``merge_segments`` joins them, so a detection written with several
            contours can exceed this limit in total. Ignored when ``is_obb=True``.
        approximation_percentage: Fraction of polygon points removed during
            contour approximation when saving mask annotations. Ignored when
            ``is_obb=True``.
        is_obb: If ``True``, serializes oriented bounding-box corners from
            ``detections.data['xyxyxyxy']`` as a 9-token YOLO OBB line
            ``class_id x1 y1 x2 y2 x3 y3 x4 y4``. Mask data is ignored.
        ignore_crowd: When ``True`` (default), detections carrying a non-zero
            ``iscrowd`` flag in ``detections.data`` are omitted from the export,
            matching standard COCO-to-YOLO practice where crowd regions are ignore
            regions rather than real detection instances. When ``False``, those
            detections are included.
        merge_segments: When ``True`` (default), multiple disconnected polygon
            contours belonging to a single detection mask are joined using zero-width
            seams via
            :func:`~supervision.detection.shapes.polygons.merge_multi_segment`, emitting
            exactly one YOLO polygon line per detection. When ``False``, each
            disconnected contour is exported on its own separate line.

    Returns:
        A list of YOLO annotation strings, one per detection (or one per
        polygon for instance-segmentation annotations). A detection whose mask
        is empty or has no valid contour is written as its bounding box.
        Contours excluded by the area filters remain omitted.

    Raises:
        ValueError: If any detection has ``class_id=None``.
        ValueError: If any detection has a non-integer ``class_id``.
        ValueError: If ``is_obb=True`` and any non-empty detection is missing
            ``'xyxyxyxy'`` in ``detections.data``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.core import Detections
        >>> from supervision.dataset.formats.yolo import detections_to_yolo_annotations
        >>> detections = Detections(
        ...     xyxy=np.array([[10, 10, 90, 90]], dtype=np.float32),
        ...     class_id=np.array([0]),
        ... )
        >>> detections_to_yolo_annotations(detections, image_shape=(100, 100, 3))
        ['0 0.50000 0.50000 0.80000 0.80000']

        ```
    """
    # OBB export writes corner coordinates, so reject detections that lack them.
    if (
        # Oriented-box export was requested.
        is_obb
        # Not empty, since an empty set writes no rows and needs no corners.
        and len(detections) > 0
        # The corner coordinates are absent from the per-detection data.
        and ORIENTED_BOX_COORDINATES not in detections.data
    ):
        raise ValueError(
            f"`is_obb=True` requires `'{ORIENTED_BOX_COORDINATES}'` in "
            "`detections.data` with shape (N, 4, 2). Load OBB datasets via "
            "`DetectionDataset.from_yolo(..., is_obb=True)` or set "
            f"`detections.data['{ORIENTED_BOX_COORDINATES}']` "
            "(shape (N, 4, 2)) before exporting."
        )

    if is_obb and detections.mask is not None:
        warnings.warn(
            "`detections.mask` is ignored when `is_obb=True`; "
            "OBB annotations use corner coordinates from "
            f"`detections.data['{ORIENTED_BOX_COORDINATES}']`.",
            UserWarning,
            stacklevel=2,
        )

    annotation: list[str] = []
    for xyxy, mask, _, class_id, _, data in detections:
        if ignore_crowd and _is_yolo_crowd_row(data):
            continue

        if class_id is None:
            raise ValueError(_YOLO_MISSING_CLASS_ID)
        if not isinstance(class_id, (int, np.integer)):
            raise ValueError(
                f"Detections class_id must be an integer for YOLO export, "
                f"got {type(class_id)!r}."
            )
        class_id_int = int(class_id)

        if is_obb:
            corners = np.asarray(data[ORIENTED_BOX_COORDINATES], dtype=np.float32)
            if corners.shape != (4, 2):
                raise ValueError(
                    f"OBB data for each detection must have shape (4, 2), "
                    f"got {corners.shape}. Ensure "
                    f"`detections.data['{ORIENTED_BOX_COORDINATES}']` has "
                    "shape (N, 4, 2) before exporting."
                )
            next_object = object_to_yolo(
                xyxy=xyxy,
                class_id=class_id_int,
                image_shape=image_shape,
                polygon=corners,
            )
            annotation.append(next_object)
            continue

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
                annotation.append(
                    object_to_yolo(
                        xyxy=xyxy, class_id=class_id_int, image_shape=image_shape
                    )
                )
                continue
            if merge_segments and len(polygons) > 1:
                polygons = [merge_multi_segment(polygons)]
            for polygon in polygons:
                xyxy = polygon_to_xyxy(polygon=polygon)
                next_object = object_to_yolo(
                    xyxy=xyxy,
                    class_id=class_id_int,
                    image_shape=image_shape,
                    polygon=polygon,
                )
                annotation.append(next_object)
        else:
            next_object = object_to_yolo(
                xyxy=xyxy, class_id=class_id_int, image_shape=image_shape
            )
            annotation.append(next_object)
    return annotation


def save_yolo_annotations(
    dataset: DetectionDataset,
    annotations_directory_path: str,
    min_image_area_percentage: float = 0.0,
    max_image_area_percentage: float = 1.0,
    approximation_percentage: float = 0.75,
    is_obb: bool = False,
    show_progress: bool = False,
    ignore_crowd: bool = True,
    merge_segments: bool = True,
) -> None:
    """Save dataset annotations in YOLO format.

    Args:
        dataset: The dataset whose annotations are saved.
        annotations_directory_path: Path to the directory where annotation
            ``.txt`` files are written; created automatically if absent.
        min_image_area_percentage: Minimum area of each mask contour, relative to
            the mask's height times width. This limit is skipped when the mask
            yields just one valid contour. Ignored when ``is_obb=True``.
        max_image_area_percentage: Maximum area of each mask contour, relative to
            the mask's height times width. Contours are filtered one by one, before
            ``merge_segments`` joins them, so a detection written with several
            contours can exceed this limit in total. Ignored when ``is_obb=True``.
        approximation_percentage: Fraction of polygon points removed during
            contour approximation when saving mask annotations. Ignored when
            ``is_obb=True``.
        is_obb: If ``True``, writes oriented bounding-box annotations using
            the 9-token format ``class_id x1 y1 x2 y2 x3 y3 x4 y4``. Each
            non-empty detection must carry ``detections.data['xyxyxyxy']``
            with shape ``(N, 4, 2)``.
        show_progress: If ``True``, display a tqdm progress bar while
            saving annotations.
        ignore_crowd: When ``True`` (default), detections carrying a non-zero
            ``iscrowd`` flag in ``detections.data`` are omitted from the export.
            When ``False``, those detections are included.
        merge_segments: When ``True`` (default), multiple disconnected polygon
            contours belonging to a single detection mask are joined using zero-width
            seams, emitting exactly one YOLO polygon line per detection.
            When ``False``, each disconnected contour is exported on a separate line.

    Examples:
        ```pycon
        >>> from supervision.dataset.core import DetectionDataset
        >>> from supervision.dataset.formats.yolo import save_yolo_annotations
        >>> dataset = DetectionDataset(classes=["cat"], images=[], annotations={})
        >>> save_yolo_annotations(dataset, "/tmp/labels")

        ```
    """
    if not dataset._yolo_normalized_export:
        # The dataset module imports this writer, so resolve the circular boundary here.
        from supervision.dataset.core import _prepare_yolo_export

        dataset = cast("DetectionDataset", _prepare_yolo_export(dataset))
    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: _image_name_to_annotation_name(Path(image_path).name),
        output_kind="YOLO annotation",
    )
    Path(annotations_directory_path).mkdir(parents=True, exist_ok=True)
    for image_path, image, annotation in tqdm(
        dataset,
        total=len(dataset),
        desc="Saving YOLO annotations",
        disable=not show_progress,
    ):
        image_name = Path(image_path).name
        yolo_annotations_name = _image_name_to_annotation_name(image_name=image_name)
        yolo_annotations_path = os.path.join(
            annotations_directory_path, yolo_annotations_name
        )
        lines = detections_to_yolo_annotations(
            detections=annotation,
            image_shape=image.shape,
            min_image_area_percentage=min_image_area_percentage,
            max_image_area_percentage=max_image_area_percentage,
            approximation_percentage=approximation_percentage,
            is_obb=is_obb,
            ignore_crowd=ignore_crowd,
            merge_segments=merge_segments,
        )
        export_ids = getattr(dataset, "_yolo_export_class_ids", None)
        if export_ids is not None:
            lines = _remap_yolo_export_lines(lines, export_ids)
        save_text_file(lines=lines, file_path=yolo_annotations_path)


def save_data_yaml(data_yaml_path: str, classes: list[str]) -> None:
    """Save class names and class count to a YOLO dataset YAML metadata file.

    Creates parent directories automatically if they do not exist, and writes
    a dictionary containing ``nc`` (number of classes) and ``names`` (list of class
    names).

    Args:
        data_yaml_path: Target filesystem path for the output YAML file.
        classes: List of class names ordered by class ID.

    Example:
        ```pycon
        >>> import tempfile
        >>> import supervision as sv
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     sv.dataset.formats.yolo.save_data_yaml(
        ...         data_yaml_path=f"{tmp}/data.yaml",
        ...         classes=["dog", "cat"],
        ...     )
        ...     data = yaml.safe_load(Path(tmp, "data.yaml").read_text())
        >>> data["nc"], data["names"]
        (2, ['dog', 'cat'])

        ```
    """
    data = {"nc": len(classes), "names": classes}
    Path(data_yaml_path).parent.mkdir(parents=True, exist_ok=True)
    save_yaml_file(data=data, file_path=data_yaml_path)
