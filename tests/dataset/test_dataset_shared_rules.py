"""Characterize shared dataset loading, exporting, splitting, and merging rules."""

import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest
from PIL import Image

from supervision.dataset.core import DetectionDataset, KeyPointsDataset
from supervision.dataset.formats.createml import (
    detections_to_createml_annotations,
    load_createml_annotations,
)
from supervision.dataset.formats.labelme import (
    detections_to_labelme_shapes,
    load_labelme_annotations,
)
from supervision.dataset.formats.pascal_voc import (
    detections_to_pascal_voc,
    load_pascal_voc_annotations,
)
from supervision.detection.core import Detections
from supervision.key_points.core import KeyPoints

_DatasetT = TypeVar("_DatasetT", DetectionDataset, KeyPointsDataset)


def _write_labelme(
    directory: Path, labels_by_image: dict[str, tuple[str, ...]]
) -> Path:
    """Write one LabelMe annotation file per image and return their directory."""
    for image_name, labels in labels_by_image.items():
        payload = {
            "imagePath": image_name,
            "shapes": [
                {
                    "label": label,
                    "points": [[1, 1], [5, 5]],
                    "shape_type": "rectangle",
                }
                for label in labels
            ],
        }
        (directory / image_name).with_suffix(".json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
    return directory


def _write_createml(
    directory: Path, labels_by_image: dict[str, tuple[str, ...]]
) -> Path:
    """Write a CreateML annotation file with one entry per image."""
    payload = [
        {
            "image": image_name,
            "annotations": [
                {
                    "label": label,
                    "coordinates": {"x": 3, "y": 3, "width": 4, "height": 4},
                }
                for label in labels
            ],
        }
        for image_name, labels in labels_by_image.items()
    ]
    annotation_path = directory / "annotations.json"
    annotation_path.write_text(json.dumps(payload), encoding="utf-8")
    return annotation_path


def _write_pascal_voc(
    directory: Path, labels_by_image: dict[str, tuple[str, ...]]
) -> Path:
    """Write the tiny images and box-only XML files that Pascal VOC reads."""
    for image_name, labels in labels_by_image.items():
        image_path = directory / image_name
        Image.new("RGB", (8, 8)).save(image_path)
        objects = "".join(
            f"<object><name>{label}</name><bndbox><xmin>2</xmin><ymin>2</ymin>"
            "<xmax>5</xmax><ymax>5</ymax></bndbox></object>"
            for label in labels
        )
        image_path.with_suffix(".xml").write_text(
            f"<annotation>{objects}</annotation>", encoding="utf-8"
        )
    return directory


class TestDatasetLoaders:
    """Class lists and IDs inferred from annotations with no declared class order."""

    @pytest.mark.parametrize(
        ("loader", "write_annotations"),
        [
            pytest.param(load_labelme_annotations, _write_labelme, id="labelme"),
            pytest.param(load_createml_annotations, _write_createml, id="createml"),
            pytest.param(
                load_pascal_voc_annotations, _write_pascal_voc, id="pascal-voc"
            ),
        ],
    )
    @pytest.mark.parametrize(
        "label_layout",
        [
            pytest.param((("ant",),), id="one-label"),
            pytest.param((("ant", "mango", "zebra"),), id="sorted-in-one-image"),
            pytest.param((("zebra", "mango", "ant"),), id="reversed-in-one-image"),
            pytest.param((("zebra", "ant", "zebra"),), id="repeated-in-one-image"),
            pytest.param((("ant",), ("zebra",)), id="sorted-across-images"),
            pytest.param((("zebra",), ("ant",)), id="reversed-across-images"),
            pytest.param((("zebra", "mango"), ("ant", "zebra")), id="shared-label"),
            pytest.param((("ant", "Ant", "ant"),), id="case-sensitive-labels"),
            pytest.param(((),), id="one-background-image"),
            pytest.param(((), ()), id="all-background-images"),
            pytest.param(((), ("zebra",), ("ant",)), id="background-before-remap"),
            pytest.param((("zebra",), ("ant",), ()), id="background-after-remap"),
        ],
    )
    def test_sorts_unique_labels_and_assigns_integer_ids(
        self,
        tmp_path: Path,
        loader: Callable[
            [str, str], tuple[list[str], list[str], dict[str, Detections]]
        ],
        write_annotations: Callable[[Path, dict[str, tuple[str, ...]]], Path],
        label_layout: tuple[tuple[str, ...], ...],
    ) -> None:
        """Use sorted, unique labels and preserve per-image annotation order in IDs."""
        labels_by_image = {
            f"image-{index}.png": labels for index, labels in enumerate(label_layout)
        }
        annotation_path = write_annotations(tmp_path, labels_by_image)
        expected_classes = sorted(
            {label for labels in labels_by_image.values() for label in labels}
        )
        expected_ids = {
            name: [expected_classes.index(label) for label in labels]
            for name, labels in labels_by_image.items()
        }

        classes, _, annotations = loader(str(tmp_path), str(annotation_path))

        class_ids_by_image = {
            Path(path).name: np.asarray(detections.class_id)
            for path, detections in annotations.items()
        }
        assert classes == expected_classes
        assert all(
            np.issubdtype(class_ids.dtype, np.integer)
            for class_ids in class_ids_by_image.values()
        )
        assert {
            name: class_ids.tolist() for name, class_ids in class_ids_by_image.items()
        } == expected_ids


class TestDatasetExporters:
    """Range validation against the class list provided to each exporter."""

    @pytest.mark.parametrize(
        "exporter",
        [
            pytest.param(detections_to_labelme_shapes, id="labelme"),
            pytest.param(detections_to_createml_annotations, id="createml"),
            pytest.param(
                partial(
                    detections_to_pascal_voc,
                    filename="sample.png",
                    image_shape=(8, 8, 3),
                ),
                id="pascal-voc",
            ),
        ],
    )
    @pytest.mark.parametrize("class_id", [-1, 2, 7])
    @pytest.mark.parametrize("detection_index", [0, 1, 2])
    def test_rejects_out_of_range_class_id(
        self,
        exporter: Callable[[Detections, list[str]], object],
        class_id: int,
        detection_index: int,
    ) -> None:
        """Reject an invalid class ID and report its precise detection index."""
        class_ids = [0, 1, 0]
        class_ids[detection_index] = class_id
        detections = Detections(
            xyxy=np.array([[1, 1, 5, 5]] * len(class_ids)),
            class_id=np.array(class_ids, dtype=int),
        )
        classes = ["ant", "zebra"]
        expected_message = (
            f"class_id {class_id} at detection index {detection_index} is out of "
            "range for classes list of length 2."
        )
        exact_match = rf"\A{re.escape(expected_message)}\Z"

        with pytest.raises(ValueError, match=exact_match) as exc:
            exporter(detections, classes)

        assert exc.type is ValueError


def _detection_dataset(image_paths: list[str]) -> DetectionDataset:
    """Build a lazy detection dataset without needing any image files."""
    return DetectionDataset(
        classes=["ant", "zebra"],
        images=image_paths,
        annotations={path: Detections.empty() for path in image_paths},
    )


def _key_points_dataset(image_paths: list[str]) -> KeyPointsDataset:
    """Build a lazy keypoint dataset without needing any image files."""
    return KeyPointsDataset(
        classes=["ant", "zebra"],
        images=image_paths,
        annotations={path: KeyPoints.empty() for path in image_paths},
        keypoint_count=2,
    )


class TestDatasetSplit:
    """YOLO source metadata carried by both subsets of a split dataset."""

    @pytest.mark.parametrize(
        "build_dataset",
        [
            pytest.param(_detection_dataset, id="detection"),
            pytest.param(_key_points_dataset, id="key-points"),
        ],
    )
    @pytest.mark.parametrize(
        ("mapping", "source_paths", "ambiguous"),
        [
            pytest.param(None, (), False, id="no-source-mapping"),
            pytest.param(
                (("ant", "zebra"), (2, 7)),
                ("source-a.yaml", "source-b.yaml"),
                False,
                id="source-mapping-with-two-paths",
            ),
            pytest.param(None, (), True, id="ambiguous-source-mapping"),
        ],
    )
    @pytest.mark.parametrize("split_ratio", [0.0, 0.5, 1.0])
    def test_preserves_yolo_source_metadata_in_both_halves(
        self,
        build_dataset: Callable[[list[str]], DetectionDataset | KeyPointsDataset],
        mapping: tuple[tuple[str, ...], tuple[int, ...]] | None,
        source_paths: tuple[str, ...],
        ambiguous: bool,
        split_ratio: float,
    ) -> None:
        """Carry mapping, source paths, and ambiguity even to an empty subset."""
        image_paths = ["a.png", "b.png"]
        dataset = build_dataset(image_paths)
        dataset._yolo_source_mapping = mapping
        dataset._yolo_source_paths = source_paths
        dataset._yolo_mapping_ambiguous = ambiguous
        expected_metadata = (mapping, source_paths, ambiguous)
        train_count = int(len(image_paths) * split_ratio)

        train, test = dataset.split(split_ratio=split_ratio, shuffle=False)

        assert train is not test
        assert train.image_paths == image_paths[:train_count]
        assert test.image_paths == image_paths[train_count:]
        assert tuple(
            (
                subset._yolo_source_mapping,
                subset._yolo_source_paths,
                subset._yolo_mapping_ambiguous,
            )
            for subset in (train, test)
        ) == (expected_metadata, expected_metadata)


class TestDatasetMerge:
    """Image paths must be unique across the datasets supplied for a merge."""

    @pytest.mark.parametrize(
        ("build_dataset", "merge"),
        [
            pytest.param(_detection_dataset, DetectionDataset.merge, id="detection"),
            pytest.param(_key_points_dataset, KeyPointsDataset.merge, id="key-points"),
        ],
    )
    def test_rejects_a_repeated_image_path(
        self,
        build_dataset: Callable[[list[str]], _DatasetT],
        merge: Callable[[list[_DatasetT]], _DatasetT],
    ) -> None:
        """Reject a shared path and identify it in the error message."""
        datasets = [
            build_dataset(["a.png", "shared.png"]),
            build_dataset(["shared.png", "b.png"]),
        ]
        expected_message = "Image paths ['shared.png'] are not unique across datasets."
        exact_match = rf"\A{re.escape(expected_message)}\Z"

        with pytest.raises(ValueError, match=exact_match) as exc:
            merge(datasets)

        assert exc.type is ValueError
