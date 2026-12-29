import json
from collections.abc import Sequence
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np
import numpy.typing as npt
import pytest
from defusedxml import ElementTree
from PIL import Image

from supervision import (
    ClassificationDataset,
    Classifications,
    DetectionDataset,
    Detections,
    KeyPoints,
    KeyPointsDataset,
    _cv2,
)
from supervision.config import CLASS_NAME_DATA_FIELD, ISCROWD_DATA_FIELD
from supervision.io.file import read_yaml_file
from supervision.utils.internal import SupervisionWarnings
from tests.dataset.conftest import report_zero_inodes
from tests.helpers import _create_detections, create_yolo_dataset


def _can_create_link(*, symbolic: bool) -> bool:
    """Check whether the temporary filesystem allows the requested link."""
    with TemporaryDirectory() as directory:
        target = Path(directory) / "target"
        target.touch()
        try:
            link = target.parent / "link"
            if symbolic:
                link.symlink_to(target)
            else:
                link.hardlink_to(target)
        except (NotImplementedError, OSError):
            return False
        return True


_requires_hard_links = pytest.mark.skipif(
    not _can_create_link(symbolic=False), reason="Hard links unavailable"
)
_requires_symlinks = pytest.mark.skipif(
    not _can_create_link(symbolic=True), reason="File symlinks unavailable"
)


def _create_image(fill_value: int) -> npt.NDArray[np.uint8]:
    return np.full((4, 4, 3), fill_value, dtype=np.uint8)


@pytest.mark.parametrize(
    ("dataset_list", "expected_result", "exception"),
    [
        (
            [],
            DetectionDataset(classes=[], images=[], annotations={}),
            DoesNotRaise(),
        ),  # empty dataset list
        (
            [DetectionDataset(classes=[], images=[], annotations={})],
            DetectionDataset(classes=[], images=[], annotations={}),
            DoesNotRaise(),
        ),  # single empty dataset
        (
            [
                DetectionDataset(classes=["dog", "person"], images=[], annotations={}),
                DetectionDataset(classes=["dog", "person"], images=[], annotations={}),
            ],
            DetectionDataset(classes=["dog", "person"], images=[], annotations={}),
            DoesNotRaise(),
        ),  # two datasets; no images and annotations, the same classes
        (
            [
                DetectionDataset(classes=["dog", "person"], images=[], annotations={}),
                DetectionDataset(classes=["cat"], images=[], annotations={}),
            ],
            DetectionDataset(
                classes=["cat", "dog", "person"], images=[], annotations={}
            ),
            DoesNotRaise(),
        ),  # two datasets; no images and annotations, different classes
        (
            [
                DetectionDataset(
                    classes=["dog", "person"],
                    images=["image-1.png", "image-2.png"],
                    annotations={
                        "image-1.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                        "image-2.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[1]
                        ),
                    },
                ),
                DetectionDataset(classes=[], images=[], annotations={}),
            ],
            DetectionDataset(
                classes=["dog", "person"],
                images=["image-1.png", "image-2.png"],
                annotations={
                    "image-1.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[0]
                    ),
                    "image-2.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[1]
                    ),
                },
            ),
            DoesNotRaise(),
        ),  # two datasets; images and annotations, the same classes
        (
            [
                DetectionDataset(
                    classes=["dog", "person"],
                    images=["image-1.png", "image-2.png"],
                    annotations={
                        "image-1.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                        "image-2.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[1]
                        ),
                    },
                ),
                DetectionDataset(classes=["cat"], images=[], annotations={}),
            ],
            DetectionDataset(
                classes=["cat", "dog", "person"],
                images=["image-1.png", "image-2.png"],
                annotations={
                    "image-1.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[1]
                    ),
                    "image-2.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[2]
                    ),
                },
            ),
            DoesNotRaise(),
        ),  # two datasets; images and annotations, different classes
        (
            [
                DetectionDataset(
                    classes=["dog", "person"],
                    images=["image-1.png", "image-2.png"],
                    annotations={
                        "image-1.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                        "image-2.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[1]
                        ),
                    },
                ),
                DetectionDataset(
                    classes=["cat"],
                    images=["image-3.png"],
                    annotations={
                        "image-3.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                    },
                ),
            ],
            DetectionDataset(
                classes=["cat", "dog", "person"],
                images=["image-1.png", "image-2.png", "image-3.png"],
                annotations={
                    "image-1.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[1]
                    ),
                    "image-2.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[2]
                    ),
                    "image-3.png": _create_detections(
                        xyxy=[[0, 0, 10, 10]], class_id=[0]
                    ),
                },
            ),
            DoesNotRaise(),
        ),  # two datasets; images and annotations, different classes
        (
            [
                DetectionDataset(
                    classes=["dog", "person"],
                    images=["image-1.png", "image-2.png"],
                    annotations={
                        "image-1.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                        "image-2.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[1]
                        ),
                    },
                ),
                DetectionDataset(
                    classes=["dog", "person"],
                    images=["image-2.png", "image-3.png"],
                    annotations={
                        "image-2.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[0]
                        ),
                        "image-3.png": _create_detections(
                            xyxy=[[0, 0, 10, 10]], class_id=[1]
                        ),
                    },
                ),
            ],
            None,
            pytest.raises(ValueError, match="not unique across datasets"),
        ),
    ],
)
def test_dataset_merge(
    dataset_list: list[DetectionDataset],
    expected_result: DetectionDataset | None,
    exception: AbstractContextManager[object],
) -> None:
    """Verify that multiple DetectionDataset objects can be successfully merged.

    Ensures that multiple `DetectionDataset` objects can be merged into single dataset.
    This is vital for users who need to combine data from different sources or augment
    their datasets with additional labeled examples.
    """
    with exception:
        result = DetectionDataset.merge(dataset_list=dataset_list)
        assert result == expected_result


def test_preserves_unlabeled_and_remaps_labeled_annotations() -> None:
    """Merge datasets even when an annotation has no class IDs."""
    unlabeled = Detections(
        xyxy=np.array([[0, 0, 10, 10]]),
        confidence=np.array([0.75]),
        data={"source": np.array(["camera"])},
    )
    first = DetectionDataset(
        classes=["cat"],
        images=["unlabeled.png"],
        annotations={"unlabeled.png": unlabeled},
    )
    second = DetectionDataset(
        classes=["dog"],
        images=["labeled.png"],
        annotations={
            "labeled.png": _create_detections(xyxy=[[1, 1, 2, 2]], class_id=[0])
        },
    )

    merged = DetectionDataset.merge([first, second])

    assert merged.classes == ["cat", "dog"]
    assert merged.annotations["unlabeled.png"].class_id is None
    np.testing.assert_array_equal(
        merged.annotations["unlabeled.png"].xyxy, unlabeled.xyxy
    )
    np.testing.assert_array_equal(
        merged.annotations["unlabeled.png"].confidence, [0.75]
    )
    np.testing.assert_array_equal(
        merged.annotations["unlabeled.png"].data["source"], ["camera"]
    )
    assert not np.shares_memory(
        merged.annotations["unlabeled.png"].xyxy,
        first.annotations["unlabeled.png"].xyxy,
    )
    np.testing.assert_array_equal(merged.annotations["labeled.png"].class_id, [1])


def _write_one_image_yolo_dataset(
    root: Path, names: str, class_id: int, with_key_points: bool
) -> tuple[str, str, str]:
    """Write a one-image YOLO dataset named after ``root`` and return its paths."""
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir()
    Image.new("RGB", (100, 80)).save(images_dir / f"{root.name}.png")
    label = f"{class_id} 0.5 0.5 0.2 0.4"
    data_yaml = f"names:\n{names}"
    if with_key_points:
        label += " 0.45 0.3 2 0.55 0.6 0"
        data_yaml += "kpt_shape: [2, 3]\n"
    (labels_dir / f"{root.name}.txt").write_text(label + "\n")
    (root / "data.yaml").write_text(data_yaml)
    return str(images_dir), str(labels_dir), str(root / "data.yaml")


def _write_yolo_pair(
    root: Path, names: str, with_key_points: bool
) -> list[tuple[str, str, str]]:
    """Create two sources sharing a mapping with one example of each class."""
    return [
        _write_one_image_yolo_dataset(root / stem, names, index, with_key_points)
        for index, stem in enumerate(("first", "second"))
    ]


def _load_from_yolo(
    source: tuple[str, str, str], with_key_points: bool
) -> DetectionDataset | KeyPointsDataset:
    """Load one YOLO source with the dataset type the test exercises."""
    if with_key_points:
        return KeyPointsDataset.from_yolo(*source)
    return DetectionDataset.from_yolo(*source)


def _merge(
    datasets: Sequence[DetectionDataset | KeyPointsDataset],
) -> DetectionDataset | KeyPointsDataset:
    """Merge loaded datasets with the merge method of their dataset type."""
    key_points = [
        dataset for dataset in datasets if isinstance(dataset, KeyPointsDataset)
    ]
    if key_points:
        return KeyPointsDataset.merge(key_points)
    return DetectionDataset.merge(
        [dataset for dataset in datasets if isinstance(dataset, DetectionDataset)]
    )


def _merge_from_yolo(
    sources: list[tuple[str, str, str]], with_key_points: bool
) -> DetectionDataset | KeyPointsDataset:
    """Load each YOLO source with the matching dataset type and merge them."""
    return _merge([_load_from_yolo(source, with_key_points) for source in sources])


def _class_names(dataset: DetectionDataset | KeyPointsDataset) -> list[str]:
    """Return the class name of every label in ``dataset``, in image order."""
    names: list[str] = []
    for _, _, annotation in dataset:
        assert annotation.class_id is not None
        names.extend(dataset.classes[class_id] for class_id in annotation.class_id)
    return names


#: Source ``names`` blocks whose label id ``2`` names the paired class.
_SHARED_SPARSE_NAMES = [
    pytest.param("  1: cat\n  2: dog\n", "dog", id="sorted-names"),
    pytest.param("  1: dog\n  2: cat\n", "cat", id="unsorted-names"),
]


@pytest.mark.parametrize(
    "with_key_points",
    [
        pytest.param(False, id="detection"),
        pytest.param(True, id="key-points"),
    ],
)
class TestMergeYoloSourceMapping:
    """Test source ID preservation through public YOLO round trips.

    Loading records IDs in _yolo_source_mapping and merging uses
    :func:`~supervision.dataset.core._inherit_yolo_mapping`. Partial exports exercise
    :func:`~supervision.dataset.core._prepare_yolo_export`, and YAML-only writes also
    exercise :func:`~supervision.dataset.core._save_source_yolo_yaml`.
    """

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param("  [dog, cat]\n", id="list"),
            pytest.param("  0: dog\n  1: cat\n", id="contiguous-dict"),
        ],
    )
    @pytest.mark.parametrize("export", ["labels", "yaml", "both"])
    def test_contiguous_ids_round_trip_after_merge(
        self, tmp_path: Path, with_key_points: bool, names: str, export: str
    ) -> None:
        """Rewriting either half of a merged dataset keeps each image's class."""
        sources = _write_yolo_pair(tmp_path, names, with_key_points)
        merged = _merge_from_yolo(sources, with_key_points)
        labels = str(tmp_path / "out") if export != "yaml" else None
        yaml_path = str(tmp_path / "new.yaml") if export != "labels" else None

        merged.as_yolo(annotations_directory_path=labels, data_yaml_path=yaml_path)

        if yaml_path is not None:
            assert isinstance(read_yaml_file(yaml_path)["names"], list)
        for source, expected in zip(sources, ("dog", "cat")):
            paths = (source[0], labels or source[1], yaml_path or source[2])
            assert _class_names(_load_from_yolo(paths, with_key_points)) == [expected]

    def test_contiguous_yaml_uses_edited_classes_before_merge(
        self, tmp_path: Path, with_key_points: bool
    ) -> None:
        """An unmerged dataset can still write its edited consecutive class list."""
        source = _write_one_image_yolo_dataset(
            tmp_path / "first", "  [dog, cat]\n", 0, with_key_points
        )
        dataset = _load_from_yolo(source, with_key_points)
        dataset.classes[0] = "wolf"
        output = tmp_path / "edited.yaml"

        dataset.as_yolo(data_yaml_path=str(output))

        assert read_yaml_file(output)["names"] == ["wolf", "cat"]

    def test_different_contiguous_sources_can_export_merged_classes(
        self, tmp_path: Path, with_key_points: bool
    ) -> None:
        """Different consecutive class lists keep the merged dataset's own order."""
        sources = [
            _write_one_image_yolo_dataset(
                tmp_path / name, f"  [{name}]\n", 0, with_key_points
            )
            for name in ("dog", "cat")
        ]
        merged = _merge_from_yolo(sources, with_key_points)
        output = tmp_path / "merged.yaml"

        merged.as_yolo(data_yaml_path=str(output))

        assert read_yaml_file(output)["names"] == ["cat", "dog"]

    @pytest.mark.parametrize("export", ["labels", "yaml"])
    @pytest.mark.parametrize(
        "content",
        [
            pytest.param(None, id="directory"),
            pytest.param("names: [", id="malformed"),
            pytest.param("names: [!!bool invalid, cat]", id="invalid-bool"),
            pytest.param("names: [!!int '', cat]", id="empty-int"),
            pytest.param("names: [!!timestamp invalid, cat]", id="invalid-timestamp"),
        ],
    )
    def test_unreadable_source_blocks_partial_export(
        self, tmp_path: Path, with_key_points: bool, content: str | None, export: str
    ) -> None:
        """A failed source read identifies the mapping before writing output."""
        sources = _write_yolo_pair(tmp_path, "  [dog, cat]\n", with_key_points)
        merged = _merge_from_yolo(sources, with_key_points)
        source = Path(sources[0][2])
        if content is None:
            source.rename(tmp_path / "original.yaml")
            source.mkdir()
        else:
            source.write_text(content)
        labels = tmp_path / "out"
        yaml_path = tmp_path / "out.yaml"

        with pytest.raises(ValueError, match="Cannot read source YOLO") as error:
            merged.as_yolo(
                annotations_directory_path=str(labels) if export == "labels" else None,
                data_yaml_path=str(yaml_path) if export == "yaml" else None,
            )

        assert str(source) in str(error.value)
        assert not labels.exists()
        assert not yaml_path.exists()

    @_requires_symlinks
    @pytest.mark.parametrize("export", ["labels", "yaml"])
    def test_retargeted_source_blocks_partial_export(
        self, tmp_path: Path, with_key_points: bool, export: str
    ) -> None:
        """Retargeting a YAML link to reversed class names invalidates remapped IDs."""
        sources = _write_yolo_pair(tmp_path, "  [dog, cat]\n", with_key_points)
        source = Path(sources[0][2])
        original = source.rename(tmp_path / "original.yaml")
        source.symlink_to(original)
        merged = _merge_from_yolo(sources, with_key_points)
        replacement = tmp_path / "replacement.yaml"
        replacement.write_text(original.read_text().replace("dog, cat", "cat, dog"))
        source.unlink()
        source.symlink_to(replacement)
        labels = tmp_path / "out"
        yaml_path = tmp_path / "out.yaml"

        with pytest.raises(ValueError, match="Source YOLO class mapping changed"):
            merged.as_yolo(
                annotations_directory_path=str(labels) if export == "labels" else None,
                data_yaml_path=str(yaml_path) if export == "yaml" else None,
            )

        assert not labels.exists()
        assert not yaml_path.exists()

    @pytest.mark.parametrize("changed_source", [0, 1])
    def test_changed_source_blocks_partial_export(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        with_key_points: bool,
        changed_source: int,
    ) -> None:
        """A changed source blocks export even after a working directory change."""
        first = _write_one_image_yolo_dataset(
            tmp_path / "first", "  1: cat\n  2: dog\n", 2, with_key_points
        )
        second = _write_one_image_yolo_dataset(
            tmp_path / "second", "  1: cat\n  2: dog\n", 2, with_key_points
        )
        sources = [first, second]
        images, labels, yaml_path = sources[changed_source]
        source = Path(yaml_path)
        monkeypatch.chdir(source.parent)
        # Exercise C:data.yaml on Windows drives and data.yaml elsewhere.
        drive = source.drive if source.drive.endswith(":") else ""
        sources[changed_source] = (images, labels, drive + source.name)
        merged = _merge_from_yolo(sources, with_key_points)
        monkeypatch.chdir(tmp_path)
        source.write_text("names:\n  1: cat\n  2: bird\n")

        with pytest.raises(ValueError, match="mapping changed"):
            merged.as_yolo(annotations_directory_path=str(tmp_path / "out"))

    def test_duplicate_names_block_partial_export(
        self, tmp_path: Path, with_key_points: bool
    ) -> None:
        """Duplicate source names cannot silently collapse distinct IDs."""
        first = _write_one_image_yolo_dataset(
            tmp_path / "first", "  1: cat\n  2: cat\n", 1, with_key_points
        )
        second = _write_one_image_yolo_dataset(
            tmp_path / "second", "  1: cat\n  2: cat\n", 2, with_key_points
        )
        merged = _merge_from_yolo([first, second], with_key_points)

        with pytest.raises(ValueError, match="mappings differ"):
            merged.as_yolo(data_yaml_path=str(tmp_path / "out.yaml"))

    @pytest.mark.parametrize(("names", "expected_name"), _SHARED_SPARSE_NAMES)
    def test_annotation_only_export_keeps_shared_sparse_ids(
        self, tmp_path: Path, with_key_points: bool, names: str, expected_name: str
    ) -> None:
        """Equal sparse mappings from separate YAML files export the source IDs."""
        sources = [
            _write_one_image_yolo_dataset(tmp_path / name, names, 2, with_key_points)
            for name in ("first", "second")
        ]
        merged = _merge_from_yolo(sources, with_key_points)
        output_dir = tmp_path / "labels"

        merged.as_yolo(annotations_directory_path=str(output_dir))

        written_ids = [
            label_file.read_text().split()[0]
            for label_file in sorted(output_dir.iterdir())
        ]
        assert written_ids == ["2", "2"]
        assert _class_names(merged) == [expected_name, expected_name]

    @pytest.mark.parametrize(("names", "expected_name"), _SHARED_SPARSE_NAMES)
    def test_yaml_only_export_keeps_shared_sparse_ids(
        self, tmp_path: Path, with_key_points: bool, names: str, expected_name: str
    ) -> None:
        """A YAML exported from equal sparse mappings still reads the source labels."""
        sources = [
            _write_one_image_yolo_dataset(tmp_path / name, names, 2, with_key_points)
            for name in ("first", "second")
        ]
        merged = _merge_from_yolo(sources, with_key_points)
        exported_yaml = str(tmp_path / "exported.yaml")

        merged.as_yolo(data_yaml_path=exported_yaml)

        reloaded = DetectionDataset.from_yolo(
            sources[0][0], sources[0][1], exported_yaml
        )
        assert _class_names(reloaded) == [expected_name]

    @pytest.mark.parametrize(("names", "expected_name"), _SHARED_SPARSE_NAMES)
    def test_full_export_normalizes_shared_sparse_ids(
        self, tmp_path: Path, with_key_points: bool, names: str, expected_name: str
    ) -> None:
        """Exporting labels and a new YAML together keeps every label's class name."""
        sources = [
            _write_one_image_yolo_dataset(tmp_path / name, names, 2, with_key_points)
            for name in ("first", "second")
        ]
        merged = _merge_from_yolo(sources, with_key_points)
        output = (
            str(tmp_path / "out" / "images"),
            str(tmp_path / "out" / "labels"),
            str(tmp_path / "out" / "data.yaml"),
        )

        merged.as_yolo(*output)

        reloaded = DetectionDataset.from_yolo(*output)
        assert reloaded.classes == ["cat", "dog"]
        assert _class_names(reloaded) == [expected_name, expected_name]

    @pytest.mark.parametrize(("names", "expected_name"), _SHARED_SPARSE_NAMES)
    def test_unmerged_annotation_only_export_keeps_sparse_ids(
        self, tmp_path: Path, with_key_points: bool, names: str, expected_name: str
    ) -> None:
        """A single loaded dataset writes labels its source YAML still reads."""
        source = _write_one_image_yolo_dataset(
            tmp_path / "first", names, 2, with_key_points
        )
        dataset = _load_from_yolo(source, with_key_points)

        dataset.as_yolo(annotations_directory_path=source[1])

        assert Path(source[1], "first.txt").read_text().split()[0] == "2"
        assert _class_names(DetectionDataset.from_yolo(*source)) == [expected_name]

    @pytest.mark.parametrize(("names", "expected_name"), _SHARED_SPARSE_NAMES)
    def test_merged_splits_of_one_source_keep_sparse_ids(
        self, tmp_path: Path, with_key_points: bool, names: str, expected_name: str
    ) -> None:
        """Splits of one source merge back and still match the unchanged YAML."""
        source = _write_one_image_yolo_dataset(
            tmp_path / "first", names, 2, with_key_points
        )
        dataset = _load_from_yolo(source, with_key_points)
        merged = _merge(dataset.split(split_ratio=1, shuffle=False))

        merged.as_yolo(annotations_directory_path=source[1])

        assert Path(source[1], "first.txt").read_text().split()[0] == "2"
        assert _class_names(DetectionDataset.from_yolo(*source)) == [expected_name]

    @pytest.mark.parametrize(
        "second_names",
        [
            pytest.param("  1: cat\n  3: dog\n", id="sparse-ids-differ"),
            pytest.param("  0: cat\n  1: dog\n", id="sparse-vs-contiguous"),
            pytest.param("  1: dog\n  2: cat\n", id="sparse-ids-swapped"),
        ],
    )
    def test_differing_mappings_require_new_yaml(
        self, tmp_path: Path, with_key_points: bool, second_names: str
    ) -> None:
        """Mappings that disagree still block annotation-only export."""
        first = _write_one_image_yolo_dataset(
            tmp_path / "first", "  1: cat\n  2: dog\n", 2, with_key_points
        )
        second = _write_one_image_yolo_dataset(
            tmp_path / "second", second_names, 1, with_key_points
        )
        merged = _merge_from_yolo([first, second], with_key_points)

        with pytest.raises(ValueError, match="mappings differ"):
            merged.as_yolo(annotations_directory_path=str(tmp_path / "labels"))


class TestClassNamePopulation:
    """Verify that DetectionDataset populates CLASS_NAME_DATA_FIELD on init."""

    def test_class_name_populated_on_init(self) -> None:
        """Basic case: class_name data field is set from classes and class_id."""
        dataset = DetectionDataset(
            classes=["dog", "cat"],
            images=["img1.png"],
            annotations={
                "img1.png": _create_detections(
                    xyxy=[[0, 0, 10, 10], [20, 20, 30, 30]],
                    class_id=[0, 1],
                ),
            },
        )
        annotation = dataset.annotations["img1.png"]
        assert CLASS_NAME_DATA_FIELD in annotation.data
        np.testing.assert_array_equal(
            annotation.data[CLASS_NAME_DATA_FIELD],
            np.array(["dog", "cat"]),
        )

    def test_class_name_with_empty_annotations(self) -> None:
        """Empty Detections should not raise an error."""
        dataset = DetectionDataset(
            classes=["dog"],
            images=["img1.png"],
            annotations={"img1.png": Detections.empty()},
        )
        annotation = dataset.annotations["img1.png"]
        assert CLASS_NAME_DATA_FIELD in annotation.data
        assert len(annotation.data[CLASS_NAME_DATA_FIELD]) == 0

    def test_class_name_with_empty_classes(self) -> None:
        """When classes is empty, class_name should not be populated."""
        dataset = DetectionDataset(
            classes=[],
            images=[],
            annotations={},
        )
        assert len(dataset.annotations) == 0

    def test_class_name_after_merge(self) -> None:
        """After merging datasets, class_name must match remapped class_id."""
        ds1 = DetectionDataset(
            classes=["dog", "person"],
            images=["img1.png"],
            annotations={
                "img1.png": _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0]),
            },
        )
        ds2 = DetectionDataset(
            classes=["cat"],
            images=["img2.png"],
            annotations={
                "img2.png": _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0]),
            },
        )
        merged = DetectionDataset.merge([ds1, ds2])

        # merged.classes is ["cat", "dog", "person"]
        # ds1's dog (0) -> dog (1), ds2's cat (0) -> cat (0)
        ann1 = merged.annotations["img1.png"]
        assert CLASS_NAME_DATA_FIELD in ann1.data
        np.testing.assert_array_equal(
            ann1.data[CLASS_NAME_DATA_FIELD], np.array(["dog"])
        )

        ann2 = merged.annotations["img2.png"]
        assert CLASS_NAME_DATA_FIELD in ann2.data
        np.testing.assert_array_equal(
            ann2.data[CLASS_NAME_DATA_FIELD], np.array(["cat"])
        )

    def test_class_name_from_yolo(self, tmp_path: Path) -> None:
        """Integration test: from_yolo should produce class_name data."""
        dataset_info = create_yolo_dataset(
            str(tmp_path), num_images=2, classes=["cat", "dog"]
        )
        dataset = DetectionDataset.from_yolo(
            images_directory_path=dataset_info["images_dir"],
            annotations_directory_path=dataset_info["labels_dir"],
            data_yaml_path=dataset_info["data_yaml_path"],
        )

        for _, annotation in dataset.annotations.items():
            if annotation.class_id is not None and len(annotation.class_id) > 0:
                assert CLASS_NAME_DATA_FIELD in annotation.data
                expected_names = np.array(dataset.classes)[annotation.class_id]
                np.testing.assert_array_equal(
                    annotation.data[CLASS_NAME_DATA_FIELD], expected_names
                )

    def test_constructor_does_not_mutate_input_annotations(self) -> None:
        """Adding class_name metadata must not mutate caller-owned Detections."""
        annotation = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])

        dataset = DetectionDataset(
            classes=["dog"],
            images=["img1.png"],
            annotations={"img1.png": annotation},
        )

        assert CLASS_NAME_DATA_FIELD not in annotation.data
        assert CLASS_NAME_DATA_FIELD in dataset.annotations["img1.png"].data

    @pytest.mark.parametrize(
        ("annotation", "match"),
        [
            pytest.param(
                _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[-1]),
                "outside the valid range",
                id="negative",
            ),
            pytest.param(
                _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[1]),
                "outside the valid range",
                id="too-large",
            ),
            # Rejected before class-name mapping indexes with the ids.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0.5]),
                ),
                "non-integer class_id",
                id="non-integer",
            ),
        ],
    )
    def test_constructor_rejects_invalid_class_id(
        self, annotation: Detections, match: str
    ) -> None:
        """Invalid class ids raise a clear ValueError instead of indexing arrays."""
        annotations = {"img1.png": annotation}

        with pytest.raises(ValueError, match=match):
            DetectionDataset(
                classes=["dog"],
                images=["img1.png"],
                annotations=annotations,
            )


class TestDetectionDatasetEmpty:
    """Verify DetectionDataset.empty creates a dataset with classes and no images."""

    def test_empty_keeps_classes_without_images(self) -> None:
        """The empty dataset has the given classes and no images or annotations."""
        dataset = DetectionDataset.empty(classes=["dog", "person"])

        assert dataset.classes == ["dog", "person"]
        assert len(dataset) == 0
        assert dataset.annotations == {}

    def test_empty_equals_constructor_without_images(self) -> None:
        """The empty dataset equals one constructed with no images or annotations."""
        dataset = DetectionDataset.empty(classes=["dog"])

        assert dataset == DetectionDataset(classes=["dog"], images=[], annotations={})


class TestDetectionDatasetAdd:
    """Verify DetectionDataset.add accumulates images and annotations in place."""

    def test_add_appends_after_existing_images(self) -> None:
        """An added image is appended after the images the dataset already has."""
        dataset = DetectionDataset(
            classes=["dog"],
            images=["img1.png", "img2.png"],
            annotations={
                "img1.png": Detections.empty(),
                "img2.png": Detections.empty(),
            },
        )

        dataset.add("img3.png", _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0]))

        assert dataset.image_paths == ["img1.png", "img2.png", "img3.png"]
        assert len(dataset) == 3

    def test_add_matches_constructor(self) -> None:
        """A dataset built with add equals one built by the constructor."""
        annotations = {
            "img1.png": _create_detections(
                xyxy=[[0, 0, 10, 10], [5, 5, 15, 15]], class_id=[1, 0]
            ),
            "img2.png": Detections.empty(),
        }
        dataset = DetectionDataset.empty(classes=["dog", "person"])

        for image_path, annotation in annotations.items():
            dataset.add(image_path=image_path, annotation=annotation)

        assert dataset == DetectionDataset(
            classes=["dog", "person"],
            images=list(annotations),
            annotations=annotations,
        )

    def test_add_populates_class_name(self) -> None:
        """The stored annotation gets class names mapped from its class ids."""
        dataset = DetectionDataset.empty(classes=["dog", "person"])

        dataset.add(
            "img1.png",
            _create_detections(xyxy=[[0, 0, 10, 10], [5, 5, 15, 15]], class_id=[1, 0]),
        )

        np.testing.assert_array_equal(
            dataset.annotations["img1.png"].data[CLASS_NAME_DATA_FIELD],
            np.array(["person", "dog"]),
        )

    def test_add_without_class_id_generates_no_class_name(self) -> None:
        """Add() derives no class names for an annotation without class ids."""
        dataset = DetectionDataset.empty(classes=["dog", "person"])

        dataset.add("img1.png", _create_detections(xyxy=[[0, 0, 10, 10]]))

        stored = dataset.annotations["img1.png"]
        assert stored.class_id is None
        assert CLASS_NAME_DATA_FIELD not in stored.data
        np.testing.assert_array_equal(stored.xyxy, np.array([[0, 0, 10, 10]]))

    def test_add_does_not_mutate_input_annotation(self) -> None:
        """Adding class_name metadata must not mutate caller-owned Detections."""
        annotation = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
        dataset = DetectionDataset.empty(classes=["dog"])

        dataset.add("img1.png", annotation)

        assert CLASS_NAME_DATA_FIELD not in annotation.data
        assert CLASS_NAME_DATA_FIELD in dataset.annotations["img1.png"].data

    def test_add_stores_independent_copy(self) -> None:
        """Changing the passed Detections after adding it leaves the dataset intact."""
        annotation = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
        dataset = DetectionDataset.empty(classes=["dog"])
        dataset.add("img1.png", annotation)

        annotation.xyxy[0, 0] = 5

        assert dataset.annotations["img1.png"].xyxy[0, 0] == 0

    def test_add_raises_for_uncopyable_metadata(self) -> None:
        """Uncopyable annotation metadata raises and leaves the dataset empty."""
        dataset = DetectionDataset.empty(classes=["a"])
        annotation = _create_detections(xyxy=[[0, 0, 1, 1]], class_id=[0])
        annotation.metadata["lock"] = Lock()

        with pytest.raises(TypeError):
            dataset.add("img1.png", annotation)

        assert len(dataset) == 0
        assert dataset.annotations == {}

    def test_add_rejects_duplicate_image_path(self) -> None:
        """An image path already in the dataset raises and leaves it unchanged."""
        dataset = DetectionDataset(
            classes=["dog"],
            images=["img1.png"],
            annotations={
                "img1.png": _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
            },
        )
        expected = DetectionDataset(
            classes=["dog"],
            images=["img1.png"],
            annotations={
                "img1.png": _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
            },
        )

        with pytest.raises(ValueError, match="already in the dataset"):
            dataset.add(
                "img1.png", _create_detections(xyxy=[[5, 5, 20, 20]], class_id=[0])
            )

        assert dataset == expected

    @pytest.mark.parametrize(
        ("annotation", "match"),
        [
            pytest.param(
                _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[1]),
                "outside the valid range",
                id="too-large",
            ),
            pytest.param(
                _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[-1]),
                "outside the valid range",
                id="negative",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0.5]),
                ),
                "non-integer class_id",
                id="non-integer",
            ),
        ],
    )
    def test_add_rejects_invalid_class_id(
        self, annotation: Detections, match: str
    ) -> None:
        """Invalid class ids raise like the constructor and leave the dataset empty."""
        dataset = DetectionDataset.empty(classes=["dog"])

        with pytest.raises(ValueError, match=match):
            dataset.add("img1.png", annotation)

        assert len(dataset) == 0
        assert dataset.annotations == {}

    def test_added_images_export_and_reload_as_yolo(self, tmp_path: Path) -> None:
        """Images added from disk export to YOLO and load back with their boxes."""
        dataset = DetectionDataset.empty(classes=["cat", "dog"])
        annotations = {
            "a.png": _create_detections(xyxy=[[2, 4, 10, 12]], class_id=[1]),
            "b.png": _create_detections(
                xyxy=[[0, 0, 8, 8], [8, 8, 16, 16]], class_id=[0, 1]
            ),
        }
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        for file_name, annotation in annotations.items():
            image_path = source_dir / file_name
            Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(image_path)
            dataset.add(str(image_path), annotation)

        dataset.as_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
        )
        reloaded = DetectionDataset.from_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
        )

        assert reloaded.classes == ["cat", "dog"]
        assert sorted(Path(path).name for path in reloaded.image_paths) == [
            "a.png",
            "b.png",
        ]
        for reloaded_path, reloaded_annotation in reloaded.annotations.items():
            expected = annotations[Path(reloaded_path).name]
            np.testing.assert_allclose(
                reloaded_annotation.xyxy, expected.xyxy, atol=1e-3
            )
            np.testing.assert_array_equal(
                reloaded_annotation.class_id, expected.class_id
            )

    def test_merge_combines_added_dataset_with_other_dataset(self) -> None:
        """An empty-then-added dataset merges with another, remapping class ids."""
        added = DetectionDataset.empty(classes=["dog"])
        added.add("a.png", _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0]))
        other = DetectionDataset(
            classes=["cat"],
            images=["b.png"],
            annotations={
                "b.png": _create_detections(xyxy=[[5, 5, 15, 15]], class_id=[0])
            },
        )

        merged = DetectionDataset.merge([added, other])

        assert merged == DetectionDataset(
            classes=["cat", "dog"],
            images=["a.png", "b.png"],
            annotations={
                "a.png": _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[1]),
                "b.png": _create_detections(xyxy=[[5, 5, 15, 15]], class_id=[0]),
            },
        )


@pytest.mark.parametrize(
    "images",
    [
        pytest.param({}, id="empty"),
        pytest.param({"img1.png": _create_image(fill_value=1)}, id="one-image"),
    ],
)
def test_detection_dataset_rejects_dict_images(
    images: dict[str, npt.NDArray[np.uint8]],
) -> None:
    """A dict of in-memory images raises instead of silently dropping the pixels."""
    annotations = {path: Detections.empty() for path in images}

    with pytest.raises(TypeError, match=r"removed in `0\.33\.0`"):
        DetectionDataset(
            classes=["dog"],
            images=images,  # type: ignore[arg-type]
            annotations=annotations,
        )


@pytest.mark.parametrize(
    ("export_format", "annotation_file"),
    [
        pytest.param("yolo", "labels/photo.txt", id="yolo"),
        pytest.param("pascal_voc", "photo.xml", id="pascal-voc"),
        pytest.param("coco", "_annotations.coco.json", id="coco"),
        pytest.param("createml", "_annotations.createml.json", id="createml"),
        pytest.param("labelme", "photo.json", id="labelme"),
    ],
)
def test_export_into_image_folder_keeps_image_files(
    tmp_path: Path, export_format: str, annotation_file: str
) -> None:
    """Each exporter writes its annotations next to the unchanged image file."""
    image_path = tmp_path / "photo.jpg"
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(image_path)
    original_bytes = image_path.read_bytes()
    dataset = DetectionDataset(
        classes=["cat"],
        images=[str(image_path)],
        annotations={
            str(image_path): _create_detections(xyxy=[[1, 1, 6, 6]], class_id=[0])
        },
    )
    export_kwargs = {
        "yolo": {"annotations_directory_path": str(tmp_path / "labels")},
        "pascal_voc": {"annotations_directory_path": str(tmp_path)},
        "coco": {"annotations_path": str(tmp_path / "_annotations.coco.json")},
        "createml": {"annotations_path": str(tmp_path / "_annotations.createml.json")},
        "labelme": {"annotations_directory_path": str(tmp_path)},
    }[export_format]

    getattr(dataset, f"as_{export_format}")(
        images_directory_path=str(tmp_path), **export_kwargs
    )

    assert image_path.read_bytes() == original_bytes
    assert (tmp_path / annotation_file).is_file()


class TestDatasetEqualityContracts:
    """Dataset equality must respect class order and NumPy-backed annotations."""

    def test_detection_dataset_class_order_matters(self) -> None:
        """DetectionDataset equality is sensitive to the ordered class list."""
        ds_a = DetectionDataset(classes=["cat", "dog"], images=[], annotations={})
        ds_b = DetectionDataset(classes=["dog", "cat"], images=[], annotations={})

        assert ds_a != ds_b

    def test_classification_dataset_numpy_annotations(self) -> None:
        """ClassificationDataset equality handles multi-value NumPy annotations."""
        annotations = {
            "img.png": Classifications(
                class_id=np.array([0, 1], dtype=np.int_),
                confidence=np.array([0.25, 0.75], dtype=np.float32),
            )
        }
        ds_a = ClassificationDataset(
            classes=["cat", "dog"],
            images=["img.png"],
            annotations=annotations,
        )
        ds_b = ClassificationDataset(
            classes=["cat", "dog"],
            images=["img.png"],
            annotations={
                "img.png": Classifications(
                    class_id=np.array([0, 1], dtype=np.int_),
                    confidence=np.array([0.25, 0.75], dtype=np.float32),
                )
            },
        )
        ds_c = ClassificationDataset(
            classes=["dog", "cat"],
            images=["img.png"],
            annotations=annotations,
        )

        assert ds_a == ds_b
        assert ds_a != ds_c

    @pytest.mark.parametrize(
        "second_shape",
        [
            pytest.param((6, 8, 3), id="different-size"),
            pytest.param((4, 4), id="grayscale"),
        ],
    )
    def test_in_memory_images_of_different_shapes(
        self, second_shape: tuple[int, ...]
    ) -> None:
        """In-memory images of different shapes compare image by image."""
        images = {
            "img1.jpg": _create_image(fill_value=1),
            "img2.jpg": np.full(second_shape, 2, dtype=np.uint8),
        }
        changed_images = {**images, "img2.jpg": np.full(second_shape, 3, np.uint8)}

        def build(
            images: dict[str, npt.NDArray[np.uint8]],
        ) -> ClassificationDataset:
            """Build a classification dataset from in-memory images."""
            annotations = {
                path: Classifications(class_id=np.array([0])) for path in images
            }
            with pytest.warns(SupervisionWarnings, match="deprecated"):
                return ClassificationDataset(
                    classes=["dog"], images=images, annotations=annotations
                )

        dataset = build(images)

        assert dataset == dataset
        assert dataset == build(dict(images))
        assert dataset != build(changed_images)


class TestImageExportAliases:
    """Check all image destinations before copying any of the files."""

    @pytest.fixture
    def images(self, tmp_path: Path) -> list[Path]:
        """Use distinct images so a destructive copy changes the file contents."""
        paths = [tmp_path / f"{color}.png" for color in ("red", "green", "blue")]
        for path in paths:
            Image.new("RGB", (8, 8), path.stem).save(path)
        return paths

    @pytest.fixture
    def dataset(self, images: list[Path]) -> DetectionDataset:
        """Build a file-backed dataset with one entry per source."""
        paths = [str(path) for path in images]
        return DetectionDataset(
            classes=["cat"],
            images=paths,
            annotations={path: Detections.empty() for path in paths},
        )

    @_requires_hard_links
    @pytest.mark.usefixtures("inodes_hidden")
    def test_protects_later_source(
        self, images: list[Path], dataset: DetectionDataset
    ) -> None:
        """A later hard link to another source must stop even the first copy."""
        first, second, third = images
        output = first.parent / "export"
        output.mkdir()
        (output / second.name).hardlink_to(third)
        original = [path.read_bytes() for path in images]

        with pytest.raises(ValueError, match="source image"):
            dataset.as_coco(images_directory_path=str(output))

        assert not (output / first.name).exists()
        assert [path.read_bytes() for path in images] == original

    @_requires_hard_links
    def test_rejects_linked_outputs(self, images: list[Path]) -> None:
        """Two pose images cannot be copied onto the same destination file."""
        first, second, third = images
        output = first.parent / "export"
        output.mkdir()
        target = output / second.name
        target.write_bytes(b"previous")
        (output / third.name).hardlink_to(target)
        paths = [str(path) for path in images]
        dataset = KeyPointsDataset(
            classes=["cat"],
            images=paths,
            annotations={path: KeyPoints.empty() for path in paths},
            keypoint_count=1,
        )

        with pytest.raises(ValueError, match="same destination"):
            dataset.as_yolo(images_directory_path=str(output))

        assert not (output / first.name).exists()
        assert target.read_bytes() == b"previous"

    @_requires_hard_links
    @pytest.mark.parametrize(
        "method", ["as_yolo", "as_coco", "as_labelme", "as_createml", "as_pascal_voc"]
    )
    def test_allows_self_link_and_regular_overwrite(
        self, images: list[Path], dataset: DetectionDataset, method: str
    ) -> None:
        """A link to its own source and an unrelated stale file are both safe."""
        first, second, _ = images
        output = first.parent / "export"
        output.mkdir()
        (output / first.name).hardlink_to(first)
        (output / second.name).write_bytes(b"previous")
        original = [path.read_bytes() for path in images]

        getattr(dataset, method)(images_directory_path=str(output))

        assert (output / first.name).samefile(first)
        assert [path.read_bytes() for path in images] == original
        assert [(output / path.name).read_bytes() for path in images] == original

    @pytest.mark.usefixtures("hide_path_inodes")
    def test_allows_in_place_without_inode(
        self, images: list[Path], dataset: DetectionDataset
    ) -> None:
        """An exact in-place export needs no file IDs."""
        original = [path.read_bytes() for path in images]

        dataset.as_yolo(images_directory_path=str(images[0].parent))

        assert [path.read_bytes() for path in images] == original

    def test_rejects_non_directory_output(
        self, images: list[Path], dataset: DetectionDataset
    ) -> None:
        """A regular file in place of the output folder is not a dangling link."""
        original = images[0].read_bytes()

        with pytest.raises(OSError, match=r"red\.png"):
            dataset.as_yolo(images_directory_path=str(images[0]))

        assert images[0].read_bytes() == original

    @pytest.mark.parametrize("link_target", ["red.png", "file/child.png"])
    def test_rejects_dangling_link(
        self, images: list[Path], dataset: DetectionDataset, link_target: str
    ) -> None:
        """A link to a not-yet-created output can redirect another image there."""
        first, second, _ = images
        output = first.parent / "export"
        output.mkdir()
        (output / "file").touch()
        try:
            (output / second.name).symlink_to(link_target)
        except OSError:
            pytest.skip("Cannot create symlinks on this filesystem")

        with pytest.raises(ValueError, match="dangling link"):
            dataset.as_yolo(images_directory_path=str(output))

        assert not (output / first.name).exists()


class _DirectoryDependentPath(str):
    """Model a path that becomes truthy when the image export creates it."""

    def __str__(self) -> str:
        """Keep the subclass when callers use plain string conversion."""
        return self

    def __len__(self) -> int:
        """Return one only while the directory exists."""
        return int(Path(str.__str__(self)).is_dir())


def _assert_unlabeled_export(annotation: Path, source: Path, images_only: bool) -> None:
    """Check that the requested annotation describes the image without objects."""
    if images_only:
        assert not annotation.exists()
    elif annotation.suffix == ".xml":
        root = ElementTree.parse(str(annotation)).getroot()
        assert root is not None
        assert root.tag == "annotation"
        assert root.findtext("filename") == source.name
        assert root.findall("object") == []
    elif annotation.suffix == ".json":
        assert json.loads(annotation.read_bytes()) == [
            {"image": source.name, "annotations": []}
        ]
    else:
        assert (annotation / source.with_suffix(".txt").name).read_bytes() == b""


class TestDetectionDatasetExportValidation:
    """Detection exports reject invalid annotations and colliding paths up front."""

    @pytest.mark.parametrize(
        ("export_method", "annotation_name", "match", "path_type"),
        [
            pytest.param(
                "as_labelme",
                "",
                "class_id is required for LabelMe export",
                str,
                id="labelme",
            ),
            pytest.param(
                "as_coco",
                "annotations.json",
                "must include class_id for COCO",
                str,
                id="coco",
            ),
            pytest.param(
                "as_pascal_voc",
                "",
                "must include class_id for Pascal VOC export",
                str,
                id="pascal-voc",
            ),
            pytest.param(
                "as_pascal_voc",
                "",
                "must include class_id for Pascal VOC export",
                _DirectoryDependentPath,
                id="pascal-voc-path-changes-truth-value",
            ),
            pytest.param(
                "as_createml",
                "annotations.json",
                "class_id is required for CreateML export",
                str,
                id="createml",
            ),
            pytest.param(
                "as_yolo",
                "labels",
                "Class ID is required for YOLO",
                str,
                id="yolo",
            ),
            pytest.param(
                "as_yolo",
                "labels",
                "Class ID is required for YOLO",
                _DirectoryDependentPath,
                id="yolo-path-changes-truth-value",
            ),
        ],
    )
    def test_rejects_missing_class_id_before_writing(
        self,
        tmp_path: Path,
        export_method: str,
        annotation_name: str,
        match: str,
        path_type: type[str],
    ) -> None:
        """A missing class ID on a later image leaves no images or annotations."""
        valid_source = tmp_path / "a_valid.jpg"
        invalid_source = tmp_path / "b_invalid.jpg"
        for path in (valid_source, invalid_source):
            Image.fromarray(_create_image(0)).save(path)
        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(valid_source), str(invalid_source)],
            annotations={
                str(valid_source): _create_detections(
                    xyxy=[[0, 0, 2, 2]], class_id=[0]
                ),
                str(invalid_source): _create_detections(xyxy=[[0, 0, 2, 2]]),
            },
        )
        output = tmp_path / "export"

        with pytest.raises(ValueError, match=match):
            getattr(dataset, export_method)(
                str(output), path_type(output / annotation_name)
            )

        assert not output.exists()

    @pytest.mark.parametrize(
        ("export_method", "annotation_name"),
        [
            pytest.param("as_pascal_voc", "image.xml", id="pascal-voc"),
            pytest.param("as_createml", "annotations.json", id="createml"),
            pytest.param("as_yolo", "labels", id="yolo"),
        ],
    )
    @pytest.mark.parametrize("images_only", [True, False])
    def test_export_without_class_id_when_no_labels_are_needed(
        self,
        tmp_path: Path,
        export_method: str,
        annotation_name: str,
        images_only: bool,
    ) -> None:
        """Export images and, when requested, empty annotation files without IDs."""
        source = tmp_path / "image.jpg"
        Image.fromarray(_create_image(0)).save(source)
        boxes = np.array([[0, 0, 2, 2]]) if images_only else np.empty((0, 4))
        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(source)],
            annotations={str(source): Detections(xyxy=boxes)},
        )
        output = tmp_path / "export"
        annotation = output / annotation_name
        destination = output if export_method == "as_pascal_voc" else annotation

        getattr(dataset, export_method)(
            str(output), None if images_only else str(destination)
        )

        assert (output / source.name).is_file()
        _assert_unlabeled_export(annotation, source, images_only)

    @pytest.mark.parametrize(
        "iscrowd",
        [
            pytest.param(np.array([1, 1]), id="numeric-crowd"),
            pytest.param([1, [1]], id="mixed-shape-crowd"),
        ],
    )
    def test_yolo_all_crowd_annotations_do_not_need_class_id(
        self, tmp_path: Path, iscrowd: np.ndarray | list[int | list[int]]
    ) -> None:
        """All-crowd sets export empty labels without ``class_id``."""
        source = tmp_path / "image.jpg"
        Image.fromarray(_create_image(0)).save(source)
        detections = Detections(
            xyxy=np.array([[0, 0, 2, 2], [0, 0, 1, 1]]),
            data={ISCROWD_DATA_FIELD: iscrowd},
        )
        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(source)],
            annotations={str(source): detections},
        )
        output = tmp_path / "export"

        dataset.as_yolo(
            images_directory_path=str(output),
            annotations_directory_path=str(output / "labels"),
        )

        assert (output / source.name).is_file()
        assert (output / "labels" / f"{source.stem}.txt").read_text() == ""

    @pytest.mark.parametrize(
        ("iscrowd", "ignore_crowd"),
        [
            pytest.param(np.array([1, 1]), False, id="crowd-rows-without-ignore"),
            pytest.param(np.array([0, 1]), True, id="mixed-crowd"),
            pytest.param(
                np.ma.array([1, 1], mask=[True, False]),
                True,
                id="masked-non-crowd-row",
            ),
            pytest.param(
                np.array([[0], 1], dtype=object),
                True,
                id="object-non-crowd-row",
            ),
        ],
    )
    def test_yolo_crowd_annotations_still_require_class_id(
        self, tmp_path: Path, iscrowd: np.ndarray, ignore_crowd: bool
    ) -> None:
        """Crowd rows alone do not exempt a set that still needs ``class_id``."""
        source = tmp_path / "image.jpg"
        Image.fromarray(_create_image(0)).save(source)
        detections = Detections(
            xyxy=np.array([[0, 0, 2, 2], [0, 0, 1, 1]]),
            data={ISCROWD_DATA_FIELD: iscrowd},
        )
        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(source)],
            annotations={str(source): detections},
        )
        output = tmp_path / "export"

        with pytest.raises(ValueError, match="Class ID is required for YOLO"):
            dataset.as_yolo(
                images_directory_path=str(output),
                annotations_directory_path=str(output / "labels"),
                ignore_crowd=ignore_crowd,
            )

        assert not output.exists()

    @pytest.mark.parametrize(
        ("export_method", "image_paths", "output_directories", "match"),
        [
            pytest.param(
                "as_yolo",
                ("dir_a/img.png", "dir_b/img.png"),
                {"images_directory_path": "images"},
                "both map to image file",
                id="yolo-same-basename-images",
            ),
            pytest.param(
                "as_yolo",
                ("dir_a/café.jpg", "dir_b/cafe\u0301.png"),
                {"annotations_directory_path": "labels"},
                "both map to YOLO annotation file",
                id="yolo-unicode-equivalent-stems",
            ),
            pytest.param(
                "as_yolo",
                ("dir_a/img.jpg", "dir_b/img.png"),
                {
                    "images_directory_path": "images",
                    "annotations_directory_path": "labels",
                },
                "both map to YOLO annotation file",
                id="yolo-same-stem-annotations",
            ),
            pytest.param(
                "as_pascal_voc",
                ("dir_a/img.jpg", "dir_b/img.jpg"),
                {"images_directory_path": "images"},
                "both map to image file",
                id="pascal-voc-same-basename-images",
            ),
            pytest.param(
                "as_pascal_voc",
                ("dir_a/img.jpg", "dir_b/img.png"),
                {"annotations_directory_path": "annotations"},
                "both map to Pascal VOC annotation file",
                id="pascal-voc-same-stem-annotations",
            ),
        ],
    )
    def test_raises_on_colliding_output_files(
        self,
        tmp_path: Path,
        export_method: str,
        image_paths: tuple[str, str],
        output_directories: dict[str, str],
        match: str,
    ) -> None:
        """Images sharing an output name or stem must not overwrite each other."""
        dataset = DetectionDataset(
            classes=["cat"],
            images=list(image_paths),
            annotations={
                path: _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
                for path in image_paths
            },
        )
        export_arguments = {
            argument: str(tmp_path / directory)
            for argument, directory in output_directories.items()
        }

        with pytest.raises(ValueError, match=match):
            getattr(dataset, export_method)(**export_arguments)

    @pytest.mark.parametrize(
        ("export_method", "match"),
        [
            ("as_pascal_voc", "both map to Pascal VOC annotation file"),
            ("as_labelme", "both map to LabelMe annotation file"),
        ],
    )
    def test_rejects_annotation_collisions_before_writing(
        self, tmp_path: Path, export_method: str, match: str
    ) -> None:
        """Annotation name collisions raise before any image is copied."""
        source_root = tmp_path / "source"
        source_a = source_root / "dir_a"
        source_b = source_root / "dir_b"
        source_a.mkdir(parents=True)
        source_b.mkdir(parents=True)
        image_a_path = source_a / "img.jpg"
        image_b_path = source_b / "img.png"
        image_a_path.write_bytes(b"image-a")
        image_b_path.write_bytes(b"image-b")

        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(image_a_path), str(image_b_path)],
            annotations={
                str(image_a_path): _create_detections(
                    xyxy=[[0, 0, 10, 10]], class_id=[0]
                ),
                str(image_b_path): _create_detections(
                    xyxy=[[0, 0, 10, 10]], class_id=[0]
                ),
            },
        )

        images_directory = tmp_path / "images"
        annotations_directory = tmp_path / "annotations"

        with pytest.raises(ValueError, match=match):
            getattr(dataset, export_method)(
                images_directory_path=str(images_directory),
                annotations_directory_path=str(annotations_directory),
            )

        assert not images_directory.exists()
        assert not annotations_directory.exists()


# ---------------------------------------------------------------------------
# TST-03 - DetectionDataset.split()
# ---------------------------------------------------------------------------


def _make_detection_dataset(
    n: int, classes: list[str] | None = None
) -> DetectionDataset:
    """Build a DetectionDataset with n images using list[str] path API."""
    if classes is None:
        classes = ["cat"]
    image_paths = [f"img{i}.jpg" for i in range(n)]
    annotations = {
        f"img{i}.jpg": _create_detections(xyxy=[[0, 0, 2, 2]], class_id=[0])
        for i in range(n)
    }
    return DetectionDataset(
        classes=classes, images=image_paths, annotations=annotations
    )


class TestDetectionDatasetSplit:
    """DetectionDataset.split() partitions images correctly."""

    def test_split_is_deterministic(self) -> None:
        """Two calls with the same random_state produce identical partitions."""
        ds = _make_detection_dataset(10)
        train_a, test_a = ds.split(split_ratio=0.7, random_state=42)
        train_b, test_b = ds.split(split_ratio=0.7, random_state=42)
        assert train_a.image_paths == train_b.image_paths
        assert test_a.image_paths == test_b.image_paths

    def test_split_union_covers_all_images(self) -> None:
        """Train + test together contain exactly the original image set."""
        ds = _make_detection_dataset(10)
        train, test = ds.split(split_ratio=0.7, random_state=0)
        combined = set(train.image_paths) | set(test.image_paths)
        assert combined == set(ds.image_paths)

    def test_split_partitions_are_disjoint(self) -> None:
        """No image path appears in both train and test."""
        ds = _make_detection_dataset(10)
        train, test = ds.split(split_ratio=0.7, random_state=0)
        assert set(train.image_paths).isdisjoint(set(test.image_paths))

    @pytest.mark.parametrize(
        ("image_count", "split_ratio", "random_state", "shuffle", "expected_sizes"),
        [
            # 90 images at 0.7 split 63 / 27, not the 62 / 28 float flooring gives.
            pytest.param(90, 0.7, 0, True, (63, 27), id="float-rounding-keeps-image"),
            pytest.param(6, 0.0, None, False, (0, 6), id="ratio-zero-empties-train"),
            pytest.param(6, 1.0, None, False, (6, 0), id="ratio-one-empties-test"),
        ],
    )
    def test_split_ratio_sets_partition_sizes(
        self,
        image_count: int,
        split_ratio: float,
        random_state: int | None,
        shuffle: bool,
        expected_sizes: tuple[int, int],
    ) -> None:
        """The ratio decides how many images the train and test parts hold."""
        ds = _make_detection_dataset(image_count)
        train, test = ds.split(
            split_ratio=split_ratio, random_state=random_state, shuffle=shuffle
        )
        assert (len(train), len(test)) == expected_sizes

    def test_split_does_not_mutate_source_ordering(self) -> None:
        """Calling split() twice does not change the source image_paths order."""
        ds = _make_detection_dataset(8)
        original_order = list(ds.image_paths)
        ds.split(split_ratio=0.5, random_state=7)
        ds.split(split_ratio=0.5, random_state=99)
        assert ds.image_paths == original_order

    def test_split_classes_preserved(self) -> None:
        """Both halves inherit the full class list from the source dataset."""
        ds = _make_detection_dataset(6, classes=["cat", "dog"])
        train, test = ds.split(split_ratio=0.5, random_state=1)
        assert train.classes == ["cat", "dog"]
        assert test.classes == ["cat", "dog"]

    @pytest.mark.parametrize(
        "split_ratio",
        [
            -0.2,
            1.2,
            pytest.param(80.0, id="percentage-instead-of-fraction"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
        ],
    )
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_split_raises_for_out_of_range_ratio(
        self, split_ratio: float, shuffle: bool
    ) -> None:
        """A ratio outside [0, 1] raises instead of returning a plausible split."""
        ds = _make_detection_dataset(10)
        with pytest.raises(ValueError, match=r"inclusive range \[0, 1\]"):
            ds.split(split_ratio=split_ratio, shuffle=shuffle)

    def test_split_raises_for_out_of_range_ratio_on_empty_dataset(self) -> None:
        """An invalid ratio is rejected even when the dataset has no images."""
        ds = _make_detection_dataset(0)
        with pytest.raises(ValueError, match=r"inclusive range \[0, 1\]"):
            ds.split(split_ratio=1.2, shuffle=False)


# ---------------------------------------------------------------------------
# TST-03 - ClassificationDataset.split()
# ---------------------------------------------------------------------------


def _make_classification_dataset(n: int) -> ClassificationDataset:
    """Build a ClassificationDataset with n images using list[str] path API."""
    image_paths = [f"img{i}.jpg" for i in range(n)]
    annotations = {
        path: Classifications(class_id=np.array([0])) for path in image_paths
    }
    return ClassificationDataset(
        classes=["cat"], images=image_paths, annotations=annotations
    )


class TestClassificationDatasetSplit:
    """ClassificationDataset.split() partitions images correctly."""

    @pytest.mark.parametrize(
        ("image_count", "split_ratio", "random_state", "shuffle", "expected_sizes"),
        [
            # 90 images at 0.7 split 63 / 27, not the 62 / 28 float flooring gives.
            pytest.param(90, 0.7, 0, True, (63, 27), id="float-rounding-keeps-image"),
            pytest.param(6, 0.0, None, False, (0, 6), id="ratio-zero-empties-train"),
            pytest.param(6, 1.0, None, False, (6, 0), id="ratio-one-empties-test"),
        ],
    )
    def test_split_ratio_sets_partition_sizes(
        self,
        image_count: int,
        split_ratio: float,
        random_state: int | None,
        shuffle: bool,
        expected_sizes: tuple[int, int],
    ) -> None:
        """The ratio decides how many images the train and test parts hold."""
        ds = _make_classification_dataset(image_count)
        train, test = ds.split(
            split_ratio=split_ratio, random_state=random_state, shuffle=shuffle
        )
        assert (len(train), len(test)) == expected_sizes

    @pytest.mark.parametrize(
        "split_ratio",
        [
            -0.2,
            1.2,
            pytest.param(80.0, id="percentage-instead-of-fraction"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
        ],
    )
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_split_raises_for_out_of_range_ratio(
        self, split_ratio: float, shuffle: bool
    ) -> None:
        """A ratio outside [0, 1] raises instead of returning a plausible split."""
        ds = _make_classification_dataset(10)
        with pytest.raises(ValueError, match=r"inclusive range \[0, 1\]"):
            ds.split(split_ratio=split_ratio, shuffle=shuffle)

    def test_split_raises_for_out_of_range_ratio_on_empty_dataset(self) -> None:
        """An invalid ratio is rejected even when the dataset has no images."""
        ds = _make_classification_dataset(0)
        with pytest.raises(ValueError, match=r"inclusive range \[0, 1\]"):
            ds.split(split_ratio=-0.2, shuffle=False)


# ---------------------------------------------------------------------------
# TST-03 - ClassificationDataset folder-structure round-trip
# ---------------------------------------------------------------------------


class TestClassificationDatasetExportCollisions:
    """Folder exports must not overwrite images assigned to the same class."""

    @pytest.fixture
    def letters(self, tmp_path: Path) -> ClassificationDataset:
        """Different filenames let a merged class go unnoticed by file checks."""
        paths = [tmp_path / "upper.png", tmp_path / "lower.png"]
        for path, color in zip(paths, ["red", "blue"]):
            Image.new("RGB", (8, 8), color).save(path)
        return ClassificationDataset(
            classes=["A", "a"],
            images=[str(path) for path in paths],
            annotations={
                str(path): Classifications(class_id=np.array([i]))
                for i, path in enumerate(paths)
            },
        )

    @pytest.mark.usefixtures("inodes_hidden")
    def test_rejects_case_alias(
        self, tmp_path: Path, letters: ClassificationDataset
    ) -> None:
        """A case-insensitive destination would merge the two letters."""
        output = tmp_path / "export"
        (tmp_path / "probe").mkdir()
        if not (tmp_path / "PROBE").exists():
            pytest.skip("Case-sensitive filesystem")

        with pytest.raises(ValueError, match="class director"):
            letters.as_folder_structure(str(output))

        assert not list(output.rglob("*.png"))

    @pytest.mark.usefixtures("inodes_hidden")
    def test_preserves_distinct_directories(
        self, tmp_path: Path, letters: ClassificationDataset
    ) -> None:
        """Keep case-distinct labels on filesystems that support them."""
        output = tmp_path / "export"
        (tmp_path / "probe").mkdir()
        if (tmp_path / "PROBE").exists():
            letters.classes = ["A", "B"]

        letters.as_folder_structure(str(output))

        assert (output / "A" / "upper.png").is_file()
        assert (output / letters.classes[1] / "lower.png").is_file()
        assert not (output / "A" / "lower.png").exists()

    @pytest.mark.usefixtures("inodes_hidden")
    def test_rejects_linked_class_directories(
        self, tmp_path: Path, letters: ClassificationDataset
    ) -> None:
        """Reading linked class folders back would label both files twice."""
        output = tmp_path / "export"
        (output / "A").mkdir(parents=True)
        if (output / "a").exists():
            letters.classes = ["A", "B"]
        try:
            (output / letters.classes[1]).symlink_to("A", target_is_directory=True)
        except OSError:
            pytest.skip("Directory symlinks unavailable")

        with pytest.raises(ValueError, match="class director"):
            letters.as_folder_structure(str(output))

        assert not list((output / "A").iterdir())

    @pytest.mark.parametrize("destination", ["cats", "birds"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_rejects_overwriting_another_source(
        self, tmp_path: Path, destination: str, nested: bool
    ) -> None:
        """Neither a swap nor a chain may destroy an input during reclassification."""
        cats, dogs = (tmp_path / name / "frame.jpg" for name in ("cats", "dogs"))
        for image, color in ((cats, "red"), (dogs, "blue")):
            image.parent.mkdir()
            Image.new("RGB", (8, 8), color).save(image)
        original = {p: p.read_bytes() for p in (cats, dogs)}
        dataset = ClassificationDataset(
            classes=["dogs", destination],
            images=[str(cats), str(dogs)],
            annotations={
                str(cats): Classifications(class_id=np.array([0])),
                str(dogs): Classifications(class_id=np.array([1])),
            },
        )

        root = tmp_path / "missing" / ".." if nested else tmp_path
        with pytest.raises(ValueError, match="overwrite another source"):
            dataset.as_folder_structure(str(root))

        assert not (tmp_path / "missing").exists()

        assert not (tmp_path / "birds").exists()
        assert {p: p.read_bytes() for p in original} == original

    def test_rejects_alias_before_creating_class_directories(
        self, tmp_path: Path
    ) -> None:
        """Creating the first class directory can make a dangling link usable."""
        first, second = tmp_path / "frame.jpg", tmp_path / "dogs" / "frame.jpg"
        second.parent.mkdir()
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        try:
            (tmp_path / "cats").symlink_to("fresh/../dogs", target_is_directory=True)
        except OSError:
            pytest.skip("Directory symlinks unavailable")
        dataset = ClassificationDataset(
            classes=["fresh", "cats", "birds"],
            images=[str(first), str(second)],
            annotations={
                str(first): Classifications(class_id=np.array([1])),
                str(second): Classifications(class_id=np.array([2])),
            },
        )

        with pytest.raises(ValueError, match="overwrite another source"):
            dataset.as_folder_structure(str(tmp_path))

        assert not (tmp_path / "fresh").exists()
        assert second.read_bytes() == b"second"

    @_requires_hard_links
    @pytest.mark.usefixtures("inodes_hidden")
    def test_rejects_destination_linked_to_another_source(self, tmp_path: Path) -> None:
        """An existing hard link must not let the export truncate a source file."""
        first, second = tmp_path / "a.jpg", tmp_path / "b.jpg"
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        output = tmp_path / "cats"
        output.mkdir()
        (output / first.name).hardlink_to(second)

        paths = [str(first), str(second)]
        dataset = ClassificationDataset(
            classes=["cats"],
            images=paths,
            annotations={p: Classifications(class_id=np.array([0])) for p in paths},
        )

        with pytest.raises(ValueError, match="overwrite another source"):
            dataset.as_folder_structure(str(tmp_path))

        assert second.read_bytes() == b"second"
        assert not (output / second.name).exists()

    @pytest.fixture(params=["file", "memory"])
    def export_dataset(
        self, request: pytest.FixtureRequest, letters: ClassificationDataset
    ) -> ClassificationDataset:
        """Export the same two filenames from files or in-memory pixels."""
        letters.classes = ["cats", "dogs"]
        if request.param == "file":
            return letters
        return ClassificationDataset(
            classes=letters.classes,
            images={"upper.png": _create_image(0), "lower.png": _create_image(255)},
            annotations={Path(p).name: a for p, a in letters.annotations.items()},
        )

    @_requires_symlinks
    @pytest.mark.parametrize("target_name", ["upper.png", "missing.png"])
    def test_rejects_dangling_destination(
        self, tmp_path: Path, export_dataset: ClassificationDataset, target_name: str
    ) -> None:
        """Reject dangling links even when an earlier write would fill the target."""
        cats, dogs = tmp_path / "cats", tmp_path / "dogs"
        cats.mkdir()
        dogs.mkdir()
        (dogs / "lower.png").symlink_to(Path("..") / "cats" / target_name)

        with pytest.raises(ValueError, match="dangling link"):
            export_dataset.as_folder_structure(str(tmp_path))

        assert not list(cats.iterdir())

    @pytest.fixture(
        params=[
            pytest.param("symlink", marks=_requires_symlinks, id="symlink-no-inodes"),
            pytest.param("hardlink", marks=_requires_hard_links),
        ]
    )
    def linked_images(
        self,
        tmp_path: Path,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
    ) -> Path:
        """Create two class entries sharing a resolved path or an inode."""
        first, second = tmp_path / "cats" / "red.png", tmp_path / "dogs" / "blue.png"
        first.parent.mkdir()
        second.parent.mkdir()
        first.write_bytes(b"previous")
        if request.param == "symlink":
            second.symlink_to(first)
            report_zero_inodes(monkeypatch)
        else:
            second.hardlink_to(first)
        return first

    def test_rejects_shared_in_place_destinations(
        self, tmp_path: Path, linked_images: Path
    ) -> None:
        """In-place aliases share one output even when both copies are no-ops."""
        dataset = ClassificationDataset.from_folder_structure(str(tmp_path))

        with pytest.raises(ValueError, match="same destination"):
            dataset.as_folder_structure(str(tmp_path))

        assert linked_images.read_bytes() == b"previous"

    @_requires_hard_links
    def test_rejects_linked_destinations_across_classes(
        self, tmp_path: Path, export_dataset: ClassificationDataset
    ) -> None:
        """Two images must not overwrite one shared destination file."""
        target = tmp_path / "existing.png"
        target.write_bytes(b"previous")
        cats, dogs = tmp_path / "cats", tmp_path / "dogs"
        cats.mkdir()
        dogs.mkdir()
        (cats / "upper.png").hardlink_to(target)
        (dogs / "lower.png").hardlink_to(target)

        with pytest.raises(ValueError, match="same destination"):
            export_dataset.as_folder_structure(str(tmp_path))

        assert target.read_bytes() == b"previous"

    def test_rejects_case_distinct_destination_without_inode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Case-folding path equality cannot prove an exact in-place export."""
        source = tmp_path / "cats" / "frame.png"
        target = tmp_path / "CATS" / "frame.png"
        source.parent.mkdir()
        source.write_bytes(b"source")
        target.parent.mkdir(exist_ok=True)
        target.touch()
        dataset = ClassificationDataset(
            classes=["CATS"],
            images=[str(source)],
            annotations={str(source): Classifications(class_id=np.array([0]))},
        )
        report_zero_inodes(monkeypatch)
        # Model a case-sensitive directory with Windows path equality.
        monkeypatch.setattr(Path, "resolve", Path.absolute)
        monkeypatch.setattr(
            Path, "__eq__", lambda a, b: str(a).casefold() == str(b).casefold()
        )

        with pytest.raises(ValueError, match="source image"):
            dataset.as_folder_structure(str(tmp_path))

    @pytest.mark.parametrize(
        ("first_name", "second_name"),
        [
            pytest.param("image.png", "image.png", id="identical"),
            pytest.param("image.png", "IMAGE.png", id="case"),
            pytest.param("café.png", "cafe\u0301.png", id="unicode"),
            pytest.param("CAFÉ.png", "cafe\u0301.png", id="case-and-unicode"),
            pytest.param(
                "\u0391\u0345\u0301.png", "\u03b1\u0301\u0345.png", id="mark-order"
            ),
        ],
    )
    @pytest.mark.parametrize("with_confidence", [False, True])
    def test_rejects_collisions_before_writing(
        self, tmp_path: Path, first_name: str, second_name: str, with_confidence: bool
    ) -> None:
        """Resolve the winning class and reject duplicate output paths up front."""
        paths = [f"first/{first_name}", f"second/{second_name}"]
        annotations = {p: Classifications(class_id=np.array([0])) for p in paths}
        if with_confidence:
            annotations = {
                paths[0]: Classifications(
                    class_id=np.array([1, 0]), confidence=np.array([0.1, 0.9])
                ),
                paths[1]: Classifications(
                    class_id=np.array([0, 1]), confidence=np.array([0.9, 0.1])
                ),
            }
        dataset = ClassificationDataset(
            classes=["cats", "dogs"],
            images={p: np.zeros((4, 4, 3), dtype=np.uint8) for p in paths},
            annotations=annotations,
        )
        output = tmp_path / "export"

        with pytest.raises(
            ValueError, match="Ensure all output paths are unique before exporting"
        ) as error:
            dataset.as_folder_structure(str(output))

        assert paths[0] in str(error.value)
        assert paths[1] in str(error.value)
        assert not output.exists()

    def test_allows_same_basename_in_different_classes(self, tmp_path: Path) -> None:
        """Distinct class directories preserve both images with a shared basename."""
        paths = ["first/image.png", "second/image.png"]
        images = {
            p: np.full((4, 4, 3), i * 255, dtype=np.uint8) for i, p in enumerate(paths)
        }
        dataset = ClassificationDataset(
            classes=["cats", "dogs"],
            images=images,
            annotations={
                p: Classifications(class_id=np.array([i])) for i, p in enumerate(paths)
            },
        )

        dataset.as_folder_structure(str(tmp_path))

        for class_name, path in zip(dataset.classes, paths):
            saved = _cv2.imread(str(tmp_path / class_name / "image.png"))
            np.testing.assert_array_equal(saved, images[path])

    @pytest.mark.parametrize(
        "class_name",
        [
            pytest.param("../escaped", id="parent-directory"),
            pytest.param(r"..\escaped", id="windows-parent-directory"),
            pytest.param("<absolute>", id="absolute-path"),
            pytest.param(r"C:\escaped", id="windows-drive-path"),
        ],
    )
    def test_rejects_class_names_that_escape_output_root(
        self, tmp_path: Path, class_name: str
    ) -> None:
        """Reject path-like class names before creating any export files."""
        if class_name == "<absolute>":
            class_name = str(tmp_path / "absolute-class")
        source = tmp_path / "source.png"
        source.write_bytes(b"source image")
        output = tmp_path / "export"
        dataset = ClassificationDataset(
            classes=[class_name],
            images=[str(source)],
            annotations={str(source): Classifications(class_id=np.array([0]))},
        )

        with pytest.raises(ValueError, match=r"Class names|Classification output"):
            dataset.as_folder_structure(str(output))

        assert not output.exists()
        assert not (tmp_path / "escaped" / source.name).exists()
        assert not (tmp_path / "absolute-class" / source.name).exists()

    @pytest.mark.parametrize("target_is_directory", [False, True])
    def test_rejects_symlink_outside_output_root(
        self, tmp_path: Path, target_is_directory: bool
    ) -> None:
        """Reject class or image symlinks without overwriting their outside targets."""
        source = tmp_path / "source.png"
        source.write_bytes(b"source image")
        output = tmp_path / "export"
        output.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_image = outside / source.name
        outside_image.write_bytes(b"keep existing image")
        symlink = output / "cat"
        if not target_is_directory:
            symlink = symlink / source.name
        symlink.parent.mkdir(parents=True, exist_ok=True)
        target = outside if target_is_directory else outside_image
        try:
            symlink.symlink_to(target, target_is_directory=target_is_directory)
        except (NotImplementedError, OSError) as error:
            pytest.skip(f"symlinks are unavailable: {error}")
        dataset = ClassificationDataset(
            classes=["cat"],
            images=[str(source)],
            annotations={str(source): Classifications(class_id=np.array([0]))},
        )

        with pytest.raises(ValueError, match="output path"):
            dataset.as_folder_structure(str(output))

        assert outside_image.read_bytes() == b"keep existing image"
        assert symlink.is_symlink()

    def test_allows_space_and_unicode_class_names(self, tmp_path: Path) -> None:
        """Preserve ordinary class labels that contain spaces or Unicode."""
        source = tmp_path / "source.png"
        source.write_bytes(b"source image")
        output = tmp_path / "export"
        dataset = ClassificationDataset(
            classes=["red fox", "猫"],
            images=[str(source)],
            annotations={str(source): Classifications(class_id=np.array([0]))},
        )

        dataset.as_folder_structure(str(output))

        assert (output / "red fox" / source.name).read_bytes() == b"source image"
        assert (output / "猫").is_dir()


class TestClassificationDatasetImageWrites:
    """Classification folder exports surface failed in-memory image writes."""

    def test_raises_when_image_cannot_be_written(self, tmp_path: Path) -> None:
        """An unwritable image path raises with the destination path in the error."""
        dataset = ClassificationDataset(
            classes=["cat"],
            images={"image.png": np.zeros((4, 4, 3), dtype=np.uint8)},
            annotations={"image.png": Classifications(class_id=np.array([0]))},
        )
        image_path = tmp_path / "cat" / "image.png"
        image_path.mkdir(parents=True)

        with pytest.raises(OSError, match="Failed to save image") as error:
            dataset.as_folder_structure(str(tmp_path))

        assert str(image_path) in str(error.value)

    def test_writes_in_memory_pixels(self, tmp_path: Path) -> None:
        """A successful export keeps the image in its class directory unchanged."""
        image = np.full((4, 4, 3), 127, dtype=np.uint8)
        dataset = ClassificationDataset(
            classes=["cat"],
            images={"image.png": image},
            annotations={"image.png": Classifications(class_id=np.array([0]))},
        )

        dataset.as_folder_structure(str(tmp_path))

        saved = _cv2.imread(str(tmp_path / "cat" / "image.png"))
        np.testing.assert_array_equal(saved, image)


class TestClassificationDatasetFolderRoundTrip:
    """from_folder_structure -> as_folder_structure -> reload reproduces the dataset."""

    def _make_folder_tree(self, root: Path) -> None:
        """Write a tiny 2-class folder structure under root."""
        for cls_name, colour in [("cats", 0), ("dogs", 128)]:
            cls_dir = root / cls_name
            cls_dir.mkdir(parents=True)
            for idx in range(2):
                img = np.full((8, 8, 3), colour, dtype=np.uint8)
                _cv2.imwrite(str(cls_dir / f"{cls_name}_{idx}.png"), img)

    @pytest.mark.parametrize(
        ("class_ids", "scores"),
        [
            pytest.param([-1], None, id="unscored"),
            pytest.param([-1, 0], [0.95, 0.05], id="highest-confidence"),
        ],
    )
    def test_negative_selected_id_prevents_export(
        self, tmp_path: Path, class_ids: list[int], scores: list[float] | None
    ) -> None:
        """A negative class ID on the second image prevents all output."""
        src = tmp_path / "source"
        self._make_folder_tree(src)
        dataset = ClassificationDataset.from_folder_structure(str(src))
        second = dataset.image_paths[1]
        dataset.annotations[second] = Classifications(
            class_id=np.array(class_ids),
            confidence=None if scores is None else np.array(scores),
        )
        output = tmp_path / "export"

        with pytest.raises(ValueError, match=r"class_id -1.*\[0, 1\]") as error:
            dataset.as_folder_structure(str(output))

        assert Path(second).name in str(error.value)
        assert not output.exists()

    def test_reload_has_same_classes(self, tmp_path: Path) -> None:
        """Reloaded dataset has the same sorted class list."""
        src = tmp_path / "source"
        self._make_folder_tree(src)
        ds = ClassificationDataset.from_folder_structure(str(src))

        out = tmp_path / "export"
        ds.as_folder_structure(str(out))
        ds2 = ClassificationDataset.from_folder_structure(str(out))

        assert ds2.classes == ds.classes

    def test_reload_has_same_image_count(self, tmp_path: Path) -> None:
        """Reloaded dataset has the same number of images."""
        src = tmp_path / "source"
        self._make_folder_tree(src)
        ds = ClassificationDataset.from_folder_structure(str(src))

        out = tmp_path / "export"
        ds.as_folder_structure(str(out))
        ds2 = ClassificationDataset.from_folder_structure(str(out))

        assert len(ds2) == len(ds)

    def test_reload_annotation_class_ids_match(self, tmp_path: Path) -> None:
        """Reloaded annotations map each image to its original class folder."""
        src = tmp_path / "source"
        self._make_folder_tree(src)
        ds = ClassificationDataset.from_folder_structure(str(src))

        ds.annotations[str(src / "cats" / "cats_0.png")] = Classifications(
            class_id=np.array([-1, 0]), confidence=np.array([0.05, 0.95])
        )

        out = tmp_path / "export"
        ds.as_folder_structure(str(out))
        ds2 = ClassificationDataset.from_folder_structure(str(out))

        assert {
            Path(path).name: int(ann.class_id[0])
            for path, ann in ds2.annotations.items()
        } == {"cats_0.png": 0, "cats_1.png": 0, "dogs_0.png": 1, "dogs_1.png": 1}

    @pytest.mark.parametrize(
        ("file_name", "shape", "dtype"),
        [
            pytest.param("alpha.png", (8, 8, 4), np.uint8, id="png-with-alpha"),
            pytest.param("gray.png", (8, 8), np.uint8, id="grayscale-png"),
            pytest.param("depth.png", (8, 8), np.uint16, id="16-bit-png"),
            pytest.param("photo.jpg", (8, 8, 3), np.uint8, id="jpeg"),
        ],
    )
    def test_export_copies_image_files_unchanged(
        self,
        tmp_path: Path,
        file_name: str,
        shape: tuple[int, ...],
        dtype: type[np.unsignedinteger],
    ) -> None:
        """Exported images are byte-identical to the files they were loaded from."""
        source_path = tmp_path / "source" / "cats" / file_name
        source_path.parent.mkdir(parents=True)
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype)
        Image.fromarray(pixels).save(source_path)
        dataset = ClassificationDataset.from_folder_structure(str(tmp_path / "source"))

        (tmp_path / "export").mkdir()
        dataset.as_folder_structure(str(tmp_path / "export"))

        exported_path = tmp_path / "export" / "cats" / file_name
        assert exported_path.read_bytes() == source_path.read_bytes()

    @pytest.mark.usefixtures("inodes_hidden")
    def test_export_into_source_folder_keeps_image_files(self, tmp_path: Path) -> None:
        """Exporting into the folder the dataset was loaded from leaves files intact."""
        image_path = tmp_path / "cats" / "photo.jpg"
        image_path.parent.mkdir(parents=True)
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image_path)
        original_bytes = image_path.read_bytes()
        dataset = ClassificationDataset.from_folder_structure(str(tmp_path))

        dataset.as_folder_structure(str(tmp_path))

        assert image_path.read_bytes() == original_bytes

    def test_root_clutter_is_ignored(self, tmp_path: Path) -> None:
        """Clutter and non-image files do not break folder loading."""
        root = tmp_path / "source"
        cats = root / "cats"
        cats.mkdir(parents=True)
        (root / "README.md").write_text("notes", encoding="utf-8")
        (cats / "README.md").write_text("notes", encoding="utf-8")
        (cats / "classes.txt").write_text("cats", encoding="utf-8")
        (cats / "cat.png").write_bytes(b"image")

        dataset = ClassificationDataset.from_folder_structure(str(root))

        assert dataset.classes == ["cats"]
        assert dataset.image_paths == [str(cats / "cat.png")]
