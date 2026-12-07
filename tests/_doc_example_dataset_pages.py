"""Prepare local datasets for the how-to example runner."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

import supervision as sv

DATASET_PATHS = {
    "<SRC_IMAGE_PATH>": "example.png",
    "<TARGET_CSV_PATH>": "output.csv",
    "<TARGET_JSON_PATH>": "output.json",
    "<DATASET_DIR_PATH>": "classification",
    "<TRAIN_DIR_PATH>": "classified-train",
    "<TEST_DIR_PATH>": "classified-test",
    "<IMAGES_DIR_PATH>": "unlabeled",
    "<SORTED_DIR_PATH>": "sorted",
    "<IMAGE_DIRECTORY_PATH>": "export/images",
    "<ANNOTATIONS_PATH>": "export/annotations.json",
    **{
        f"<{split.upper()}_{kind}_DIRECTORY_PATH>": f"{split}/{folder}"
        for split in ("train", "valid", "test")
        for kind, folder in (("IMAGES", "images"), ("ANNOTATIONS", "labels"))
    },
}


def _detection_dataset(
    split: str, class_name: str, count: int, shape: tuple[int, int]
) -> sv.DetectionDataset:
    """Create distinct on-disk samples with one rectangular instance mask each."""
    root = Path("fixture-inputs")
    root.mkdir(exist_ok=True)
    paths = [root / f"{split}-{index}.png" for index in range(count)]
    mask = np.zeros((1, *shape), dtype=bool)
    mask[:, 5:17, 4:14] = True
    annotations = {}
    for path in paths:
        shutil.copyfile("example.png", path)
        annotations[str(path)] = sv.Detections(
            xyxy=np.array([[4, 5, 14, 17]], dtype=float),
            class_id=np.array([0]),
            mask=mask.copy(),
        )
    return sv.DetectionDataset([class_name], [str(path) for path in paths], annotations)


def _process_datasets(code: str, namespace: dict[str, Any]) -> None:
    """Populate only the export format and sources read by the fence."""
    shape = namespace["_example_image"].shape[:2]
    if "sv.DetectionDataset(...)" in code:
        count = 16 if "range(16)" in code else 4
        namespace["_example_dataset"] = _detection_dataset(
            "sample", "dog", count, shape
        )

    for split in ("train", "valid", "test"):
        if f"{{dataset.location}}/{split}" not in code and (
            f"<{split.upper()}_IMAGES_DIRECTORY_PATH>" not in code
        ):
            continue
        dataset = _detection_dataset(split, "dog", 1, shape)
        if "from_coco(" in code:
            dataset.as_coco(split, f"{split}/_annotations.coco.json")
        elif "from_yolo(" in code:
            dataset.as_yolo(f"{split}/images", f"{split}/labels", "data.yaml")
        elif "from_pascal_voc(" in code:
            dataset.as_pascal_voc(f"{split}/images", f"{split}/labels")
        elif "from_createml(" in code:
            dataset.as_createml(split, f"{split}/_annotations.createml.json")
        elif "from_labelme(" in code:
            dataset.as_labelme(f"{split}/images", f"{split}/labels")

    if "import albumentations" in code:
        _install_augmentation()


class _Augmentation:
    """Exercise the tutorial's bbox and category exchange with an external transform."""

    def __init__(
        self, transforms: list[SimpleNamespace], bbox_params: SimpleNamespace
    ) -> None:
        """Store the configured chain and validate its bbox format."""
        assert bbox_params.format == "pascal_voc"
        assert bbox_params.label_fields == ["category"]
        self.flip = any(transform.axis == "horizontal" for transform in transforms)

    def __call__(
        self, image: np.ndarray, bboxes: np.ndarray, category: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Apply the horizontal flip while keeping categories aligned with boxes."""
        if self.flip:
            image = image[:, ::-1].copy()
            bboxes = bboxes.copy()
            bboxes[:, [0, 2]] = image.shape[1] - bboxes[:, [2, 0]]
        return {"image": image, "bboxes": bboxes, "category": category.copy()}


def _install_augmentation() -> None:
    """Install the documented augmentation boundary without its optional package."""
    module = ModuleType("albumentations")
    vars(module).update(
        Compose=_Augmentation,
        BboxParams=SimpleNamespace,
        Perspective=lambda p: SimpleNamespace(axis=None),
        HorizontalFlip=lambda p: SimpleNamespace(axis="horizontal"),
        RandomBrightnessContrast=lambda p: SimpleNamespace(axis=None),
    )
    sys.modules[module.__name__] = module


def prepare_dataset_page(page: str, code: str, namespace: dict[str, Any]) -> None:
    """Supply tutorial inputs while leaving the actual dataset operations intact."""
    if page == "process_datasets":
        _process_datasets(code, namespace)
    elif page == "classify_images":
        if "<DATASET_DIR_PATH>" in code:
            for class_name in ("cat", "dog"):
                directory = Path("classification") / class_name
                directory.mkdir(parents=True)
                for index in range(3):
                    shutil.copyfile(
                        "example.png", directory / f"{class_name}-{index}.png"
                    )
        if "<IMAGES_DIR_PATH>" in code:
            Path("unlabeled").mkdir()
            shutil.copyfile("example.png", "unlabeled/example.png")
    elif page == "benchmark_a_model" and "sv.DetectionDataset.from_yolo(" in code:
        shape = namespace["_example_image"].shape[:2]
        dataset = _detection_dataset("test", "Corgi", 1, shape)
        dataset.as_yolo("test/images", "test/labels", "data.yaml")
