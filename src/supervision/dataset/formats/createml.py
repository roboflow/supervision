from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from tqdm.auto import tqdm

from supervision.dataset.utils import (
    _check_class_index,
    _index_class_names,
    check_no_basename_collisions,
)
from supervision.detection.core import Detections
from supervision.io.file import read_json_file, save_json_file
from supervision.utils.internal import unwrap_legacy_real_scalar, warn_deprecated

if TYPE_CHECKING:
    from supervision.dataset.core import DetectionDataset

CreateMLDict = dict[str, Any]

_CREATEML_MISSING_CLASS_ID = (
    "class_id is required for CreateML export, but the provided "
    "Detections has class_id=None."
)


def _resolve_image_path(images_directory_path: str, image_name: str) -> str:
    """Resolve and validate an image path against the images directory.

    Rejects annotations whose ``image`` field escapes ``images_directory_path`` (via
    ``..`` traversal, an absolute path, or a symlink pointing outside), mirroring the
    protection used by the COCO loader. Returns the canonical resolved path so aliases
    collapse to a single dataset entry.
    """
    images_directory_resolved = Path(images_directory_path).resolve()
    image_path = Path(images_directory_path) / Path(image_name)
    try:
        resolved_image_path = image_path.resolve()
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"CreateML annotation refers to image {image_name!r}, which "
            f"produces an invalid path: {exc}"
        ) from exc
    if resolved_image_path == images_directory_resolved:
        raise ValueError(
            f"CreateML annotation refers to image {image_name!r}, which "
            f"resolves to the images directory itself "
            f"({images_directory_resolved}). Expected a path to an image file."
        )
    if images_directory_resolved not in resolved_image_path.parents:
        raise ValueError(
            f"CreateML annotation refers to image {image_name!r}, which "
            f"resolves to {resolved_image_path} — outside the images "
            f"directory {images_directory_resolved}."
        )
    if resolved_image_path.is_dir():
        raise ValueError(
            f"CreateML annotation refers to image {image_name!r}, which "
            f"resolves to directory {resolved_image_path}. Expected a path "
            "to an image file."
        )
    return str(resolved_image_path)


def _as_finite_createml_coord(value: Any, name: str) -> float:
    """Convert a real CreateML box coordinate to a finite float.

    Args:
        value: Raw coordinate value from the annotation.
        name: Coordinate key included in error messages.

    Returns:
        Finite Python float coordinate value.

    Raises:
        ValueError: If the coordinate is complex with a nonzero imaginary part or a
            Python complex, masked, non-finite, or not convertible to float, even
            inside nested single-element arrays.

    Note:
        A Boolean coordinate and a NumPy complex coordinate with zero imaginary part,
        also inside a nested single-element array, still convert to their real
        value. Both are deprecated in `0.34.2` and raise `ValueError` from `0.37.0`.

    Example:
        ```pycon
        >>> _as_finite_createml_coord(50, "x")
        50.0

        ```
    """
    try:
        scalar, is_deprecated_type = unwrap_legacy_real_scalar(value)
    except ValueError as exc:
        # A masked coordinate must never supply its hidden data as a number.
        raise ValueError(
            f"Malformed CreateML annotation: coordinate {name!r} has a {exc}."
        ) from exc
    # A complex value left over has a nonzero imaginary part or is a Python complex.
    if isinstance(scalar, (complex, np.complexfloating)):
        raise ValueError(
            f"Malformed CreateML annotation: coordinate {name!r} must be a real number."
        )
    if is_deprecated_type:
        warn_deprecated(
            f"Boolean or complex CreateML coordinate {name!r} is deprecated in "
            "`0.34.2` and will raise `ValueError` from `0.37.0`. "
            "Pass a real number instead."
        )
    try:
        # Convert the unwrapped scalar: `float` of a one-element array is deprecated.
        number = float(scalar)
    except (TypeError, ValueError, OverflowError) as exc:
        # A raw value can fail to format for the same reason conversion failed.
        raise ValueError(
            f"Malformed CreateML annotation: coordinate {name!r} "
            "cannot convert to float."
        ) from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite coordinate {name!r} in CreateML annotation.")
    return number


def createml_annotations_to_detections(
    image_annotations: list[CreateMLDict], class_to_index: dict[str, int]
) -> Detections:
    """Convert a single image's CreateML annotations into
    :class:`~supervision.detection.core.Detections`.

    CreateML stores each box as a pixel-space centre point plus width/height
    (``{"x", "y", "width", "height"}``); they are converted to ``xyxy`` corners.

    Args:
        image_annotations: List of annotation dicts for one image, each containing
            a ``"label"`` key and a ``"coordinates"`` dict with ``"x"``, ``"y"``,
            ``"width"``, and ``"height"`` keys.
        class_to_index: Mapping from class name to zero-based integer id.

    Returns:
        A :class:`~supervision.detection.core.Detections` instance with
        ``xyxy`` boxes and ``class_id`` set.
        Returns ``Detections.empty()`` when ``image_annotations`` is empty.

    Raises:
        ValueError: If an annotation is missing required keys (``"coordinates"``,
            ``"label"``, or any coordinate sub-key).
        ValueError: If a coordinate is complex with a nonzero imaginary part,
            masked, non-finite, or cannot be converted to float, or if computed
            corners overflow ``float32``.
        ValueError: If ``"width"`` or ``"height"`` is negative. A negative
            extent would place ``x_max`` before ``x_min`` once the corners are
            formed; a zero extent is accepted.

    Example:
        ```pycon
        >>> from supervision.dataset.formats.createml import (
        ...     createml_annotations_to_detections,
        ... )
        >>> annotations = [
        ...     {
        ...         "label": "dog",
        ...         "coordinates": {"x": 50, "y": 50, "width": 20, "height": 20},
        ...     }
        ... ]
        >>> detections = createml_annotations_to_detections(annotations, {"dog": 0})
        >>> detections.xyxy
        array([[40., 40., 60., 60.]], dtype=float32)
        >>> detections.class_id
        array([0])

        ```
    """
    if not image_annotations:
        return Detections.empty()

    xyxy = []
    class_ids = []
    for annotation in image_annotations:
        try:
            coordinates = annotation["coordinates"]
            raw_x = coordinates["x"]
            raw_y = coordinates["y"]
            raw_width = coordinates["width"]
            raw_height = coordinates["height"]
            label = annotation["label"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Malformed CreateML annotation entry {annotation!r}: {exc}"
            ) from exc
        x_center = _as_finite_createml_coord(raw_x, "x")
        y_center = _as_finite_createml_coord(raw_y, "y")
        width = _as_finite_createml_coord(raw_width, "width")
        height = _as_finite_createml_coord(raw_height, "height")
        if width < 0 or height < 0:
            raise ValueError(
                f"Invalid box extent ({raw_width}, "
                f"{raw_height}) in CreateML annotation for label "
                f"{label!r}; expected a non-negative width and height."
            )
        corners = [
            x_center - width / 2,
            y_center - height / 2,
            x_center + width / 2,
            y_center + height / 2,
        ]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            box_f32 = np.asarray(corners, dtype=np.float32)
        if not np.isfinite(box_f32).all():
            raise ValueError(
                f"Overflowing box coordinates for label {label!r} in CreateML "
                f"annotation entry {annotation!r}; expected finite float32 corners."
            )
        xyxy.append(box_f32)
        class_ids.append(class_to_index[label])

    return Detections(
        xyxy=np.stack(xyxy),
        class_id=np.array(class_ids, dtype=int),
    )


def load_createml_annotations(
    images_directory_path: str,
    annotations_path: str,
    show_progress: bool = False,
) -> tuple[list[str], list[str], dict[str, Detections]]:
    """Load CreateML object-detection annotations and convert them to
    :class:`~supervision.detection.core.Detections`.

    CreateML uses a single JSON file containing a list of per-image entries, each
    holding axis-aligned bounding boxes. Class names are inferred from the labels
    present in the file and assigned stable, sorted, zero-based ids. Because the
    format has no explicit category list, a class with no boxes anywhere in the
    file will not appear in the returned ``classes``.

    Args:
        images_directory_path: Path to the directory containing the images.
        annotations_path: Path to the CreateML JSON annotation file.
        show_progress: If ``True``, display a tqdm progress bar while loading
            annotations.

    Returns:
        A tuple of three elements:

        - ``classes`` (``list[str]``): globally sorted class names inferred from
          all labels present in the file.
        - ``image_paths`` (``list[str]``): canonical resolved path for every
          entry in the JSON, in file order.
        - ``annotations`` (``dict[str, Detections]``): mapping from canonical
          resolved image path to its :class:`~supervision.detection.core.Detections`.

    Raises:
        ValueError: If the JSON root is not a list.
        ValueError: If an entry is missing the required ``"image"`` key.
        ValueError: If an annotation is missing required coordinate or label keys.
        ValueError: If a box has a Boolean, non-finite, or unconvertible
            coordinate, a negative extent, or computed corners that overflow
            ``float32``.
        ValueError: If two entries resolve to the same image path.
        ValueError: If an annotation's ``image`` field resolves to the images
            directory itself or to a path outside it (e.g. via ``..`` traversal
            or an absolute path).
    """
    createml_data = cast(
        "list[CreateMLDict]", read_json_file(file_path=annotations_path)
    )
    if not isinstance(createml_data, list):
        raise ValueError(
            f"CreateML annotation file must contain a JSON list at the root, "
            f"got {type(createml_data).__name__}."
        )

    try:
        classes, class_to_index = _index_class_names(
            annotation["label"]
            for entry in createml_data
            for annotation in (entry.get("annotations") or [])
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"Malformed CreateML annotation entry "
            f"(missing or non-string 'label'): {exc}"
        ) from exc

    image_paths: list[str] = []
    annotations: dict[str, Detections] = {}
    for entry in tqdm(
        createml_data,
        desc="Loading CreateML annotations",
        disable=not show_progress,
    ):
        image_name = entry.get("image")
        if image_name is None:
            raise ValueError(
                f"CreateML annotation entry is missing the required 'image' key: "
                f"{entry!r}"
            )
        image_path = _resolve_image_path(
            images_directory_path=images_directory_path, image_name=image_name
        )
        if image_path in annotations:
            raise ValueError(
                f"CreateML annotation file contains duplicate entries for image "
                f"{image_name!r}. Each image must appear at most once."
            )
        annotations[image_path] = createml_annotations_to_detections(
            image_annotations=entry.get("annotations") or [],
            class_to_index=class_to_index,
        )
        image_paths.append(image_path)

    return classes, image_paths, annotations


def detections_to_createml_annotations(
    detections: Detections, classes: list[str]
) -> list[CreateMLDict]:
    """Convert :class:`~supervision.detection.core.Detections` into a list of CreateML
    annotation dicts.

    Each bounding box is stored as a pixel-space centre point plus width and
    height, which is the CreateML object-detection convention.

    Args:
        detections: The detections to convert. ``class_id`` must not be ``None``
            unless ``detections`` is empty.
        classes: Ordered list of class names; ``detections.class_id`` values are
            used as indices into this list.

    Returns:
        A list of dicts, each with a ``"label"`` key (class name) and a
        ``"coordinates"`` dict containing ``"x"``, ``"y"``, ``"width"``, and
        ``"height"`` in pixel space. Empty detections give an empty list.

    Raises:
        ValueError: If ``detections`` is non-empty and ``detections.class_id`` is
            ``None``.
        ValueError: If any ``class_id`` value is out of range for ``classes``.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> from supervision.dataset.formats.createml import (
        ...     detections_to_createml_annotations,
        ... )
        >>> detections = sv.Detections(
        ...     xyxy=np.array([[40, 40, 60, 60]], dtype=np.float32),
        ...     class_id=np.array([0], dtype=int),
        ... )
        >>> detections_to_createml_annotations(detections, classes=["dog"])
        [{'label': 'dog', 'coordinates':
          {'x': 50.0, 'y': 50.0, 'width': 20.0, 'height': 20.0}}]

        ```
    """
    if len(detections) == 0:
        return []
    class_ids = detections.class_id
    if class_ids is None:
        raise ValueError(_CREATEML_MISSING_CLASS_ID)
    annotations: list[CreateMLDict] = []
    for index, (xyxy, class_id) in enumerate(zip(detections.xyxy, class_ids)):
        class_index = int(class_id)
        _check_class_index(class_index, index, len(classes))
        x_min, y_min, x_max, y_max = (float(value) for value in xyxy)
        # Order the corners first: a reversed box would otherwise be written
        # with a negative width or height, which the loader now rejects.
        x_min, x_max = min(x_min, x_max), max(x_min, x_max)
        y_min, y_max = min(y_min, y_max), max(y_min, y_max)
        annotations.append(
            {
                "label": classes[class_index],
                "coordinates": {
                    "x": (x_min + x_max) / 2,
                    "y": (y_min + y_max) / 2,
                    "width": x_max - x_min,
                    "height": y_max - y_min,
                },
            }
        )
    return annotations


def save_createml_annotations(
    dataset: DetectionDataset,
    annotations_path: str,
) -> None:
    """Export a :class:`~supervision.dataset.core.DetectionDataset` to a CreateML
    object-detection JSON file.

    Only the filename component of each image path is stored in the JSON (e.g.
    ``"img.jpg"`` rather than ``"/data/train/img.jpg"``). This matches CreateML
    convention and means the loader reconstructs paths relative to
    ``images_directory_path``. As a consequence, two images with the same
    basename from different directories would collapse to the same ``"image"``
    key, so the exporter rejects that case before writing.

    Args:
        dataset: The :class:`~supervision.dataset.core.DetectionDataset` to write.
        annotations_path: Output path for the CreateML JSON file. Parent
            directories are created if they do not already exist.

    Raises:
        ValueError: If two image paths share the same basename and would map to
            the same CreateML ``image`` entry.

    Example:
        ```pycon
        >>> import json
        >>> import tempfile
        >>> import supervision as sv
        >>> from supervision.dataset.formats.createml import save_createml_annotations
        >>> dataset = sv.DetectionDataset(classes=["dog"], images=[], annotations={})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     save_createml_annotations(dataset, f"{tmp}/annotations.json")
        ...     print(json.loads(Path(tmp, "annotations.json").read_text()))
        []

        ```
    """
    check_no_basename_collisions(
        image_paths=dataset.image_paths,
        key=lambda image_path: Path(image_path).name,
        output_kind="CreateML image",
    )
    Path(annotations_path).parent.mkdir(parents=True, exist_ok=True)
    createml_data: list[CreateMLDict] = [
        {
            "image": Path(image_path).name,
            "annotations": detections_to_createml_annotations(
                detections=dataset.annotations[image_path], classes=dataset.classes
            ),
        }
        for image_path in dataset.image_paths
    ]
    save_json_file(
        data=createml_data,  # type: ignore[arg-type]  # save_json_file accepts list at runtime
        file_path=annotations_path,
    )
