from pathlib import Path

import numpy as np

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.utils.file import (
    find_valid_images_and_annotations,
    read_txt_file,
    save_text_file,
)

"""
DOTAV2 format for oriented bounding boxes
"""


def detections_to_dota_annotations(
    detections: Detections,
    classes: list[str],
) -> list[str]:
    """
    Convert detections to DOTAV2 annotations format.

    Args:
        detections (Detections): Detections object containing detection data.
        classes (list[str]): list of class names.
    Returns:
        list[str]: lines of DOTAV2 format to write to .txt file.
    """
    # Convert detections to DOTAV2 format
    lines = []
    for xyxy, _, _, class_id, _, data in detections:
        assert ORIENTED_BOX_COORDINATES in data
        xyxyxyxy = data[ORIENTED_BOX_COORDINATES].flatten().tolist()
        assert len(xyxyxyxy) == 8, f"Expected 8 coordinates, got {len(xyxyxyxy)}"
        category = classes[class_id]
        line = [str(x) for x in xyxyxyxy]
        line.append(str(category))
        line.append(str(0))
        line = " ".join(line)
        lines.append(line)
    return lines


def save_dotav2_annotations(
    dataset,
    annotations_directory_path: Path,
) -> None:
    """
    Save detections to DOTAV2 annotations format.

    Args:
        dataset (DetectionDataset): Dataset containing images and annotations.
        annotations_directory_path (Path): Directory path to save the annotations.
    Returns:
        None
    """
    # Create output directory if it doesn't exist
    annotations_directory_path.mkdir(parents=True, exist_ok=True)

    for image_path, image, annotation in dataset:
        image_path = Path(image_path)
        image_filename = image_path.name
        annotation_path = (annotations_directory_path / image_filename).with_suffix(
            ".txt"
        )
        lines = detections_to_dota_annotations(
            detections=annotation,
            classes=dataset.classes,
        )
        save_text_file(
            file_path=annotation_path,
            lines=lines,
        )
    return


def dota_annotation_to_detections(
    annotation_path: Path,
    classes: list[str],
) -> Detections:
    """
    Load DOTAV2 annotations from a .txt file.

    Args:
        annotation_path (Path): Path to the annotation file.
        classes (list[str]): list of class names.

    Returns:
        Detections: Detections object containing the loaded annotations.
    """
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    xyxys = []
    class_ids = []
    data = {ORIENTED_BOX_COORDINATES: []}

    lines = read_txt_file(annotation_path)
    for line in lines:
        parts = line.split(" ")
        assert len(parts) == 10
        (
            x1,
            y1,
            x2,
            y2,
            x3,
            y3,
            x4,
            y4,
        ) = [float(e) for e in parts[:8]]
        classname = parts[8]
        assert classname in classes, f"{classname} not in {classes}"
        xyxyxyxy = [
            [x1, y1],
            [x2, y2],
            [x3, y3],
            [x4, y4],
        ]
        data[ORIENTED_BOX_COORDINATES].append(xyxyxyxy)
        xyxy = [
            min(x1, x2, x3, x4),
            min(y1, y2, y3, y4),
            max(x1, x2, x3, x4),
            max(y1, y2, y3, y4),
        ]
        xyxys.append(xyxy)
        class_ids.append(classes.index(classname))

    if len(xyxys) == 0:
        return Detections.empty()

    xyxys = np.array(xyxys, dtype=np.float32)
    class_ids = np.array(class_ids, dtype=np.int32)
    data[ORIENTED_BOX_COORDINATES] = np.array(
        data[ORIENTED_BOX_COORDINATES], dtype=np.float32
    )
    return Detections(xyxy=xyxys, class_id=class_ids, data=data)


def load_dotav2_annotations(
    image_directory_path: Path,
    annotations_directory_path: Path,
    classes: list[str],
) -> None:
    image_paths, annotation_paths = find_valid_images_and_annotations(
        images_directory_path=image_directory_path,
        annotation_path=annotations_directory_path,
        annotation_extentions=["txt"],
    )
    images = []
    annotations = {}
    for image_path, annotation_path in zip(image_paths, annotation_paths):
        image_path = str(image_path)
        images.append(image_path)
        annotation = dota_annotation_to_detections(annotation_path, classes=classes)
        annotations[image_path] = annotation
    return classes, images, annotations
