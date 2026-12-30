"""Characterize shared dataset loading, exporting, splitting, and merging rules."""

import json
import re
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TypeVar
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from supervision import _cv2 as cv2
from supervision.dataset.core import (
    ClassificationDataset,
    DetectionDataset,
    KeyPointsDataset,
)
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
from tests.helpers import requires_opencv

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


@pytest.mark.parametrize(
    ("loader", "write_annotations"),
    [
        pytest.param(load_labelme_annotations, _write_labelme, id="labelme"),
        pytest.param(load_createml_annotations, _write_createml, id="createml"),
        pytest.param(load_pascal_voc_annotations, _write_pascal_voc, id="pascal-voc"),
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
    tmp_path: Path,
    loader: Callable[[str, str], tuple[list[str], list[str], dict[str, Detections]]],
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
def test_dataset_exporters_rejects_out_of_range_class_id(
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


@pytest.mark.parametrize(
    ("build_dataset", "merge"),
    [
        pytest.param(_detection_dataset, DetectionDataset.merge, id="detection"),
        pytest.param(_key_points_dataset, KeyPointsDataset.merge, id="key-points"),
    ],
)
def test_dataset_merge_rejects_repeated_image_path(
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


_LOADERS = ("yolo", "voc", "pose", "classification")
_FOLDER_LOADERS = ("yolo", "voc", "pose")
_LABEL_SUFFIX = {"yolo": ".txt", "voc": ".xml", "pose": ".txt"}


def _save_image(path: Path, image_format: str = "JPEG") -> None:
    """Save a small image whose content need not match its extension."""
    Image.new("RGB", (20, 20), "red").save(path, format=image_format)


def _write_label(directory: Path, loader: str, stem: str, filename: str = "") -> None:
    """Write a one-object label in the format the loader reads."""
    if loader == "voc":
        tag = f"<filename>{filename}</filename>" if filename else ""
        text = (
            f"<annotation>{tag}<object><name>cat</name><bndbox><xmin>2</xmin>"
            "<ymin>2</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
            "</annotation>"
        )
    elif loader == "pose":
        text = "0 0.5 0.5 0.5 0.5 0.5 0.5 2"
    else:
        text = "0 0.5 0.5 0.5 0.5"
    (directory / f"{stem}{_LABEL_SUFFIX[loader]}").write_text(text, encoding="utf-8")


def _image_folder(root: Path, loader: str) -> Path:
    """Create the folder the loader reads images from."""
    folder = root / ("cat" if loader == "classification" else "images")
    folder.mkdir()
    return folder


def _load(
    root: Path, loader: str
) -> ClassificationDataset | DetectionDataset | KeyPointsDataset:
    """Load a dataset whose images and labels share one folder."""
    images = str(root / "images")
    if loader == "classification":
        return ClassificationDataset.from_folder_structure(str(root))
    if loader == "voc":
        return DetectionDataset.from_pascal_voc(images, images)

    data_yaml = root / "data.yaml"
    keypoints = "kpt_shape: [1, 3]\n" if loader == "pose" else ""
    data_yaml.write_text(f"names: [cat]\nnc: 1\n{keypoints}", encoding="utf-8")
    cls = KeyPointsDataset if loader == "pose" else DetectionDataset
    return cls.from_yolo(images, images, str(data_yaml))


def _names(
    dataset: ClassificationDataset | DetectionDataset | KeyPointsDataset,
) -> list[str]:
    """Return the file names of the loaded images."""
    return [Path(path).name for path in dataset.image_paths]


class TestLoadUnlistedImageFiles:
    """Files outside a loader's extension list load when they can be opened."""

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_openable_files_load(self, tmp_path: Path, loader: str) -> None:
        """A GIF and a JFIF load beside a JPEG, with their annotations."""
        folder = _image_folder(tmp_path, loader)
        for name, image_format in [("a.jpg", "JPEG"), ("b.gif", "GIF")]:
            _save_image(folder / name, image_format)
        _save_image(folder / "c.jfif")
        if loader != "classification":
            for stem in "abc":
                _write_label(folder, loader, stem)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            dataset = _load(tmp_path, loader)

        assert _names(dataset) == ["a.jpg", "b.gif", "c.jfif"]
        assert all(len(annotation) == 1 for annotation in dataset.annotations.values())

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_unopenable_files_give_one_warning(
        self, tmp_path: Path, loader: str
    ) -> None:
        """Every skipped file is named in a single warning."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "a.jpg")
        (folder / "notes.txt").write_text("hello", encoding="utf-8")
        (folder / "broken.heic").write_bytes(b"not an image")

        with pytest.warns(UserWarning, match="could not be loaded") as records:
            dataset = _load(tmp_path, loader)

        assert _names(dataset) == ["a.jpg"]
        assert len(records) == 1
        assert "notes.txt" in str(records[0].message)
        assert "broken.heic" in str(records[0].message)

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_dataset_metadata_files_are_silently_ignored(
        self, tmp_path: Path, loader: str
    ) -> None:
        """Metadata files of the dataset formats are not reported as skipped."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "a.jpg")
        for name in (
            "classes.txt",
            "data.yaml",
            "_annotations.coco.json",
            "_annotations.createml.json",
            "notes.txt",
        ):
            (folder / name).write_text("hello", encoding="utf-8")

        with pytest.warns(UserWarning, match=r"Skipped 1 file.*notes\.txt"):
            dataset = _load(tmp_path, loader)

        assert _names(dataset) == ["a.jpg"]

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_skipped_file_warning_names_the_first_ten(
        self, tmp_path: Path, loader: str
    ) -> None:
        """A long list of skipped files is cut after ten names and counted."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "a.jpg")
        for index in range(13):
            (folder / f"stray{index:02}.dat").write_bytes(b"not an image")

        with pytest.warns(UserWarning, match=r"Skipped 13 file.*and 3 more") as records:
            _load(tmp_path, loader)

        message = str(records[0].message)
        assert "stray09.dat" in message
        assert "stray10.dat" not in message

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_hidden_files_are_silently_ignored(
        self, tmp_path: Path, loader: str
    ) -> None:
        """Hidden files neither load nor warn, whatever their extension."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "a.jpg")
        _save_image(folder / ".hidden.jpg")
        (folder / ".DS_Store").write_bytes(b"\0")

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            dataset = _load(tmp_path, loader)

        assert _names(dataset) == ["a.jpg"]

    @pytest.mark.parametrize("loader", _LOADERS)
    def test_listed_files_get_no_extra_read(self, tmp_path: Path, loader: str) -> None:
        """A listed extension is trusted without reading the image."""
        _save_image(_image_folder(tmp_path, loader) / "a.jpg")

        with patch("supervision.dataset.utils._can_open_image") as can_open:
            _load(tmp_path, loader)

        can_open.assert_not_called()

    @pytest.mark.parametrize("loader", _FOLDER_LOADERS)
    def test_label_of_a_photo_is_silently_skipped(
        self, tmp_path: Path, loader: str
    ) -> None:
        """`cat.xml` or `cat.txt` next to `cat.jpg` gives no warning."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "cat.jpg")
        _write_label(folder, loader, "cat")

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            dataset = _load(tmp_path, loader)

        assert _names(dataset) == ["cat.jpg"]

    @pytest.mark.parametrize("loader", _FOLDER_LOADERS)
    def test_label_without_a_photo_warns(self, tmp_path: Path, loader: str) -> None:
        """A label file matching no photo is named in the warning."""
        folder = _image_folder(tmp_path, loader)
        _save_image(folder / "cat.jpg")
        _write_label(folder, loader, "dog")

        with pytest.warns(UserWarning, match=rf"dog\{_LABEL_SUFFIX[loader]}"):
            _load(tmp_path, loader)


class TestLoadSharedPascalVocXml:
    """One VOC XML shared by several photos gives its boxes to one of them."""

    @pytest.mark.parametrize(
        ("photos", "named", "owner"),
        [
            pytest.param(("a.jpg", "a.gif"), "a.gif", "a.gif", id="names-unlisted"),
            pytest.param(("a.jpg", "a.png"), "a.png", "a.png", id="names-listed"),
            pytest.param(("a.gif", "a.jfif"), "a.jfif", "a.jfif", id="unlisted-pair"),
            pytest.param(("a.jpg", "a.gif"), "A.GIF", "a.gif", id="other-capitals"),
        ],
    )
    def test_filename_picks_the_photo(
        self, tmp_path: Path, photos: tuple[str, str], named: str, owner: str
    ) -> None:
        """The `<filename>` line decides which photo gets the labels."""
        folder = _image_folder(tmp_path, "voc")
        for photo in photos:
            _save_image(folder / photo)
        _write_label(folder, "voc", "a", filename=named)

        dataset = _load(tmp_path, "voc")

        boxes = {Path(p).name: len(d) for p, d in dataset.annotations.items()}
        assert boxes == {photo: int(photo == owner) for photo in photos}

    @pytest.mark.parametrize(
        ("photos", "named"),
        [
            pytest.param(("a.gif", "a.jfif"), "", id="no-filename"),
            pytest.param(("a.gif", "a.jpg"), "", id="no-filename-one-jpg"),
            pytest.param(("a.gif", "a.jpg"), "IMG_204.jpg", id="names-no-photo"),
            pytest.param(("a.JPG", "a.jpg"), "A.jpg", id="names-two-photos"),
        ],
    )
    def test_undecided_photos_raise(
        self, tmp_path: Path, photos: tuple[str, str], named: str
    ) -> None:
        """The error names the XML, the photos and the fix."""
        folder = _image_folder(tmp_path, "voc")
        for photo in photos:
            _save_image(folder / photo)
        if len(list(folder.iterdir())) != len(photos):
            pytest.skip("Requires case-sensitive filenames")
        _write_label(folder, "voc", "a", filename=named)
        first, second = (re.escape(photo) for photo in photos)

        with pytest.raises(ValueError, match=rf"a\.xml.*{first}.*{second}.*<filename>"):
            _load(tmp_path, "voc")

    @pytest.mark.parametrize(
        ("second_xml", "error"),
        [
            pytest.param("FRAME", None, id="each-set-own-xml"),
            pytest.param("Frame", "expected a unique 'FRAME.xml'", id="no-exact-xml"),
        ],
    )
    def test_two_xml_files_differing_in_case(
        self, tmp_path: Path, second_xml: str, error: str | None
    ) -> None:
        """Each XML serves only the photos whose stem it spells exactly."""
        folder = _image_folder(tmp_path, "voc")
        for photo in ("frame.gif", "frame.jpg", "FRAME.png"):
            _save_image(folder / photo)
        _write_label(folder, "voc", "frame", filename="frame.gif")
        if (folder / f"{second_xml}.xml").exists():
            pytest.skip("Requires case-sensitive filenames")
        _write_label(folder, "voc", second_xml)

        if error:
            with pytest.raises(ValueError, match=error):
                _load(tmp_path, "voc")
            return
        dataset = _load(tmp_path, "voc")

        boxes = {Path(p).name: len(d) for p, d in dataset.annotations.items()}
        assert boxes == {"FRAME.png": 1, "frame.gif": 1, "frame.jpg": 0}


@pytest.mark.filterwarnings("ignore:YOLO annotation file:UserWarning")
@pytest.mark.parametrize("labels_only", [False, True])
@pytest.mark.parametrize("loader", _FOLDER_LOADERS)
def test_saving_photos_that_share_a_label_name_raises(
    tmp_path: Path, loader: str, labels_only: bool
) -> None:
    """`cat.jpg` and `cat.gif` load, but nothing is written when saving labels."""
    folder = _image_folder(tmp_path, loader)
    _save_image(folder / "cat.jpg")
    _save_image(folder / "cat.gif", "GIF")
    _write_label(folder, loader, "cat", filename="cat.jpg")
    dataset = _load(tmp_path, loader)
    output = tmp_path / "out"
    images = None if labels_only else str(output / "images")
    labels = str(output / "labels")
    assert not isinstance(dataset, ClassificationDataset)
    if loader == "voc":
        assert isinstance(dataset, DetectionDataset)
        export = partial(dataset.as_pascal_voc, images, labels)
    else:
        export = partial(dataset.as_yolo, images, labels)

    with pytest.raises(ValueError, match=r"cat\.gif.*cat\.jpg.*Rename one"):
        export()

    assert not output.exists()


@pytest.mark.parametrize("loader", ["yolo", "pose"])
def test_photos_with_one_stem_share_the_label(tmp_path: Path, loader: str) -> None:
    """`a.jpg` and `a.gif` both get the objects of `a.txt`, with a warning."""
    folder = _image_folder(tmp_path, loader)
    _save_image(folder / "a.jpg")
    _save_image(folder / "a.gif", "GIF")
    _write_label(folder, loader, "a")

    with pytest.warns(UserWarning, match=r"a\.txt"):
        dataset = _load(tmp_path, loader)

    assert _names(dataset) == ["a.gif", "a.jpg"]
    assert all(len(annotation) == 1 for annotation in dataset.annotations.values())


@requires_opencv
@pytest.mark.parametrize("loader", _LOADERS)
def test_file_the_image_reader_rejects_is_skipped(tmp_path: Path, loader: str) -> None:
    """A file that makes OpenCV raise is skipped with the usual warning."""
    folder = _image_folder(tmp_path, loader)
    _save_image(folder / "a.jpg")
    # A header past OpenCV's pixel limit makes `imread` raise, not return None.
    (folder / "huge.dat").write_bytes(b"P6\n100000 100000\n255\n")

    with pytest.warns(UserWarning, match=r"could not be loaded.*huge\.dat"):
        dataset = _load(tmp_path, loader)

    assert _names(dataset) == ["a.jpg"]


@requires_opencv
@pytest.mark.parametrize("loader", ["yolo", "pose"])
def test_size_falls_back_to_image_reader(tmp_path: Path, loader: str) -> None:
    """An image only the image reader can read gets its size from it."""
    folder = _image_folder(tmp_path, loader)
    # Pillow cannot identify Radiance HDR, but OpenCV decodes it.
    assert cv2.imwrite(str(folder / "a.hdr"), np.zeros((20, 40, 3), np.float32))
    _write_label(folder, loader, "a")

    dataset = _load(tmp_path, loader)

    (annotation,) = dataset.annotations.values()
    if loader == "pose":
        assert isinstance(annotation, KeyPoints)
        np.testing.assert_allclose(annotation.xy, [[[20, 10]]])
    else:
        assert isinstance(annotation, Detections)
        np.testing.assert_allclose(annotation.xyxy, [[10, 5, 30, 15]])


def _save_palette_gif(path: Path, **options: int) -> None:
    """Save a GIF with a red left half and a green right half."""
    image = Image.new("P", (40, 20), 0)
    image.putpalette([255, 0, 0, 0, 255, 0, 0, 0, 255])
    image.paste(1, (20, 0, 40, 20))
    image.save(path, **options)


@pytest.mark.parametrize("loader", ["yolo", "voc"])
def test_gif_loads_when_opencv_cannot_read_it(tmp_path: Path, loader: str) -> None:
    """A GIF that OpenCV fails on is listed and loaded through Pillow."""
    folder = _image_folder(tmp_path, loader)
    _save_palette_gif(folder / "a.gif")
    _write_label(folder, loader, "a")

    with patch.object(cv2, "imread", return_value=None):
        dataset = _load(tmp_path, loader)
        ((_, image, annotation),) = list(dataset)

    assert image.shape == (20, 40, 3)
    assert image.dtype == np.uint8
    assert image[0, 0].tolist() == [0, 0, 255]
    assert image[0, -1].tolist() == [0, 255, 0]
    assert isinstance(annotation, Detections)
    assert len(annotation) == 1


@pytest.mark.parametrize("content", [b"not an image", b"GIF89a\x28\x00\x14\x00"])
def test_file_neither_reader_opens_is_skipped(tmp_path: Path, content: bytes) -> None:
    """Text and truncated files stay skipped with the Pillow fallback."""
    folder = _image_folder(tmp_path, "yolo")
    _save_image(folder / "a.jpg")
    (folder / "b.dat").write_bytes(content)

    with pytest.warns(UserWarning, match=r"could not be loaded.*b\.dat"):
        dataset = _load(tmp_path, "yolo")

    assert _names(dataset) == ["a.jpg"]


@requires_opencv
@pytest.mark.parametrize("transparency", [0, 1])
@pytest.mark.parametrize("background", [0, 2])
def test_gif_fallback_matches_opencv(
    tmp_path: Path, transparency: int, background: int
) -> None:
    """The Pillow fallback colors transparent GIF pixels as OpenCV does."""
    from supervision.dataset.utils import _read_image

    path = str(tmp_path / "a.gif")
    _save_palette_gif(
        Path(path),
        transparency=transparency,
        background=background,
        optimize=False,
    )
    expected = cv2.imread(path)

    with patch.object(cv2, "imread", return_value=None):
        actual = _read_image(path)

    np.testing.assert_array_equal(actual, expected)
