import re
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from pathlib import Path
from unittest.mock import patch
from xml.etree.ElementTree import Element

import numpy as np
import numpy.typing as npt
import pytest
from defusedxml import ElementTree
from PIL import Image

from supervision import _cv2 as cv2
from supervision.dataset.core import DetectionDataset
from supervision.dataset.formats.pascal_voc import (
    detections_from_xml_obj,
    detections_to_pascal_voc,
    load_pascal_voc_annotations,
    object_to_pascal_voc,
    parse_polygon_points,
    save_pascal_voc_annotations,
)
from supervision.detection.core import Detections
from tests.helpers import _create_detections


def _find(element: Element, path: str) -> Element:
    """Return the child element at ``path``, failing the test when it is absent."""
    found = element.find(path)
    assert found is not None, f"missing element: {path}"
    return found


def _findtext(element: Element, path: str) -> str:
    """Return the text of the child element at ``path``, asserting both exist."""
    text = _find(element, path).text
    assert text is not None, f"missing text: {path}"
    return text


def _class_ids(detections: Detections) -> list[int]:
    """Return the detections' class IDs as a list, asserting they are present."""
    assert detections.class_id is not None
    class_ids: list[int] = detections.class_id.tolist()
    return class_ids


def are_xml_elements_equal(elem1: Element, elem2: Element) -> bool:
    """Compare two XML elements recursively by tag, attributes, text and children."""
    # Differ on tag, attributes, text or child count; then compare children.
    if (
        elem1.tag != elem2.tag
        or elem1.attrib != elem2.attrib
        or elem1.text != elem2.text
        or len(elem1) != len(elem2)
    ):
        return False

    for child1, child2 in zip(elem1, elem2):
        if not are_xml_elements_equal(child1, child2):
            return False
    return True


@pytest.mark.parametrize(
    ("xyxy", "name", "polygon", "expected_result", "exception"),
    [
        pytest.param(
            np.array([0, 0, 10, 10]),
            "test",
            None,
            ElementTree.fromstring(
                "<object><name>test</name><bndbox><xmin>1</xmin><ymin>1</ymin>\n"
                "                <xmax>10</xmax><ymax>10</ymax></bndbox></object>"
            ),
            DoesNotRaise(),
            id="bbox_only",
        ),
        pytest.param(
            np.array([0, 0, 10, 10]),
            "test",
            np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
            ElementTree.fromstring(
                "<object><name>test</name><bndbox><xmin>1</xmin><ymin>1</ymin>\n"
                "                <xmax>10</xmax><ymax>10</ymax>\n"
                "                </bndbox><polygon><x1>1</x1><y1>1</y1><x2>11</x2>\n"
                "                <y2>1</y2><x3>11</x3><y3"
                ">11</y3><x4>1</x4><y4>11</y4>\n"
                "                </polygon></object>"
            ),
            DoesNotRaise(),
            id="bbox_and_polygon",
        ),
    ],
)
def test_object_to_pascal_voc(
    xyxy: np.ndarray,
    name: str,
    polygon: np.ndarray | None,
    expected_result: Element,
    exception: AbstractContextManager[object],
) -> None:
    """Serializing one object to Pascal VOC XML matches the expected element."""
    with exception:
        result = object_to_pascal_voc(xyxy=xyxy, name=name, polygon=polygon)
        assert are_xml_elements_equal(result, expected_result)


@pytest.mark.parametrize(
    ("xyxy", "expected_bndbox"),
    [
        pytest.param(
            np.array([10.9, 10.9, 20.9, 20.9]),
            ("12", "12", "21", "21"),
            id="fraction_above_half_rounds_up",
        ),
        pytest.param(
            np.array([10.2, 10.2, 20.2, 20.2]),
            ("11", "11", "20", "20"),
            id="fraction_below_half_rounds_down",
        ),
        pytest.param(
            # `from_yolo` reading the 6-decimal label of the integer box [0, 0, 37, 29]
            # on a 640x480 image; truncating writes xmin=0, outside 1-indexed VOC.
            np.array([-0.00032, -0.00024, 37.0, 28.99992]),
            ("1", "1", "37", "29"),
            id="yolo_float_noise",
        ),
    ],
)
def test_object_to_pascal_voc_rounds_fractional_bndbox(
    xyxy: np.ndarray, expected_bndbox: tuple[str, str, str, str]
) -> None:
    """Fractional box corners are rounded, not truncated, when written."""
    result = object_to_pascal_voc(xyxy=xyxy, name="test")

    bndbox = tuple(
        _findtext(result, f"bndbox/{tag}") for tag in ("xmin", "ymin", "xmax", "ymax")
    )
    assert bndbox == expected_bndbox


def test_object_to_pascal_voc_does_not_mutate_inputs() -> None:
    """Serializing an object must not write the 1-index offset back into the inputs."""
    xyxy = np.array([10, 20, 30, 40], dtype=np.float32)
    polygon = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)

    object_to_pascal_voc(xyxy=xyxy, name="test", polygon=polygon)

    assert np.array_equal(xyxy, np.array([10, 20, 30, 40], dtype=np.float32))
    assert np.array_equal(
        polygon, np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
    )


def test_object_to_pascal_voc_does_not_mutate_view_input() -> None:
    """Mutation guard holds when xyxy is a NumPy row-view (the actual bug scenario)."""
    base = np.array([[10, 20, 30, 40]], dtype=np.float32)
    xyxy_view = base[0]  # row-view, shares memory with base

    object_to_pascal_voc(xyxy=xyxy_view, name="test", polygon=None)

    assert np.array_equal(base[0], np.array([10, 20, 30, 40], dtype=np.float32)), (
        "object_to_pascal_voc mutated the source array via a view"
    )


def test_detections_to_pascal_voc_does_not_mutate_detections() -> None:
    """Exporting detections must not shift the source xyxy, and must be repeatable."""
    detections = _create_detections(xyxy=[[10, 20, 30, 40]], class_id=[0])
    expected_xyxy = detections.xyxy.copy()

    first = detections_to_pascal_voc(
        detections, classes=["test"], filename="image.jpg", image_shape=(100, 100, 3)
    )
    second = detections_to_pascal_voc(
        detections, classes=["test"], filename="image.jpg", image_shape=(100, 100, 3)
    )
    assert np.array_equal(detections.xyxy, expected_xyxy)
    assert first == second


@pytest.mark.parametrize(
    ("class_id", "match"),
    [
        pytest.param(None, "must include class_id for Pascal VOC export", id="missing"),
        pytest.param([-1], "out of range", id="negative"),
        pytest.param([2], "out of range", id="past-last-class"),
    ],
)
def test_detections_to_pascal_voc_rejects_invalid_class_id(
    class_id: list[int] | None, match: str
) -> None:
    """The serializer rejects missing or out-of-range IDs even when called directly."""
    detections = _create_detections(xyxy=[[10, 20, 30, 40]], class_id=class_id)

    with pytest.raises(ValueError, match=match):
        detections_to_pascal_voc(
            detections,
            classes=["cat", "dog"],
            filename="image.jpg",
            image_shape=(100, 100, 3),
        )


@pytest.mark.parametrize(
    ("polygon_element", "expected_result", "exception"),
    [
        pytest.param(
            ElementTree.fromstring(
                "<polygon><x1>0</x1><y1>0</y1><x2>10</x2><y2>0</y2><x3>10</x3>\n"
                "                <y3>10</y3><x4>0</x4><y4>10</y4></polygon>"
            ),
            np.array([[0, 0], [10, 0], [10, 10], [0, 10]]),
            DoesNotRaise(),
            id="standard_polygon",
        ),
        pytest.param(
            ElementTree.fromstring("<polygon/>"),
            np.empty((0, 2), dtype=np.float64),
            DoesNotRaise(),
            id="empty_polygon",
        ),
        pytest.param(
            ElementTree.fromstring(
                "<polygon><x1>0</x1><y1>0</y1><x2>10</x2></polygon>"
            ),
            np.empty((0, 2), dtype=np.float64),
            pytest.raises(
                ValueError, match=r"even number of coordinate values, got 3\."
            ),
            id="odd_coordinate_count",
        ),
    ],
)
def test_parse_polygon_points(
    polygon_element: Element,
    expected_result: npt.NDArray[np.float64],
    exception: AbstractContextManager[object],
) -> None:
    """Polygon point elements parse into an (N, 2) coordinate array or raise."""
    with exception:
        result = parse_polygon_points(polygon_element)
        assert result.shape == expected_result.shape
        assert np.array_equal(result, expected_result)


ONE_CLASS_N_BBOX = (
    "<annotation><object><name>test</name><bndbox><xmin>1</xmin>\n"
    "<ymin>1</ymin><xmax>10</xmax><ymax>10</ymax>\n"
    "</bndbox></object><object><name>test</na"
    "me><bndbox><xmin>11</xmin><ymin>11</ymin"
    ">\n"
    "<xmax>20</xmax><ymax>20</ymax></bndbox></object></annotation>"
)


ONE_CLASS_ONE_BBOX = (
    "<annotation><object><name>test</name><bndbox>\n"
    "<xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>\n"
    "</annotation>"
)


N_CLASS_N_BBOX = (
    "<annotation><object><name>test</name><bndbox><xmin>1</xmin>\n"
    "<ymin>1</ymin><xmax>10</xmax><ymax>10</ymax>\n"
    "</bndbox></object><object><name>test</name><bndbox>\n"
    "<xmin>21</xmin><ymin>31</ymin><xmax>30</xmax><ymax>40</ymax></bndbox>\n"
    "</object><object><name>test2</name><bndbox><xmin>\n"
    "11</xmin><ymin>11</ymin><xmax>20</xmax><ymax>\n"
    "20</ymax></bndbox></object></annotation>"
)

NO_DETECTIONS = "<annotation></annotation>"
MIXED_POLYGON_AND_BOX = (
    "<annotation><object><name>test</name><bndbox>\n"
    "<xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox>\n"
    "<polygon><x1>1</x1><y1>1</y1><x2>11</x2><y2>1</y2><x3>11</x3><y3>11</y3>\n"
    "<x4>1</x4><y4>11</y4></polygon></object><object><name>test</name><bndbox>\n"
    "<xmin>11</xmin><ymin>11</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>\n"
    "</annotation>"
)


@pytest.mark.parametrize(
    (
        "xml_string",
        "classes",
        "resolution_wh",
        "force_masks",
        "expected_result",
        "exception",
    ),
    [
        pytest.param(
            ONE_CLASS_ONE_BBOX,
            ["test"],
            (100, 100),
            False,
            _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0]),
            DoesNotRaise(),
            id="one_class_one_bbox",
        ),
        pytest.param(
            ONE_CLASS_N_BBOX,
            ["test"],
            (100, 100),
            False,
            _create_detections(
                xyxy=np.array([[0, 0, 10, 10], [10, 10, 20, 20]]), class_id=[0, 0]
            ),
            DoesNotRaise(),
            id="one_class_n_bbox",
        ),
        pytest.param(
            N_CLASS_N_BBOX,
            ["test", "test2"],
            (100, 100),
            False,
            _create_detections(
                xyxy=np.array([[0, 0, 10, 10], [20, 30, 30, 40], [10, 10, 20, 20]]),
                class_id=[0, 0, 1],
            ),
            DoesNotRaise(),
            id="n_class_n_bbox",
        ),
        pytest.param(
            NO_DETECTIONS,
            [],
            (100, 100),
            False,
            _create_detections(xyxy=np.empty((0, 4)), class_id=[]),
            DoesNotRaise(),
            id="no_detections",
        ),
    ],
)
def test_detections_from_xml_obj(
    xml_string: str,
    classes: list[str],
    resolution_wh: tuple[int, int],
    force_masks: bool,
    expected_result: Detections,
    exception: AbstractContextManager[object],
) -> None:
    """Pascal VOC XML converts to the expected Detections object."""
    with exception:
        root = ElementTree.fromstring(xml_string)
        result, _ = detections_from_xml_obj(root, classes, resolution_wh, force_masks)
        assert result == expected_result


@pytest.mark.parametrize("force_masks", [False, True])
def test_detections_from_xml_obj_mixed_polygon_and_bbox_masks_aligned(
    force_masks: bool,
) -> None:
    root = ElementTree.fromstring(MIXED_POLYGON_AND_BOX)
    detections, _ = detections_from_xml_obj(
        root=root,
        classes=["test"],
        resolution_wh=(30, 30),
        force_masks=force_masks,
    )

    assert detections.mask is not None
    assert detections.mask.shape == (2, 30, 30)
    assert detections.mask[0].any()
    assert not detections.mask[1].any()


def _write_voc_sample(
    images_dir: Path, annotations_dir: Path, stem: str, class_names: list[str]
) -> None:
    """Write one VOC image plus its bbox-only XML annotation to disk."""
    cv2.imwrite(str(images_dir / f"{stem}.png"), np.zeros((20, 20, 3), dtype=np.uint8))
    objects = "".join(
        f"<object><name>{name}</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
        f"<xmax>10</xmax><ymax>10</ymax></bndbox></object>"
        for name in class_names
    )
    (annotations_dir / f"{stem}.xml").write_text(f"<annotation>{objects}</annotation>")


class TestLoadPascalVocDeterministicClasses:
    """Regression tests for deterministic VOC class ordering (DAT-03)."""

    def test_classes_sorted_within_file(self, tmp_path: Path) -> None:
        """Class names from one file are assigned ids in sorted, stable order."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "img", ["zebra", "ant", "mango"])

        classes, _, _ = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert classes == sorted(classes) == ["ant", "mango", "zebra"]

    def test_repeated_loads_give_identical_class_ids(self, tmp_path: Path) -> None:
        """Two loads of the same multi-file VOC set produce identical class ids."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "a_img", ["zebra"])
        _write_voc_sample(images_dir, annotations_dir, "b_img", ["ant", "mango"])

        first = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )
        second = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert first[0] == second[0]
        assert {p: _class_ids(d) for p, d in first[2].items()} == {
            p: _class_ids(d) for p, d in second[2].items()
        }

    def test_classes_sorted_across_files(self, tmp_path: Path) -> None:
        """Class ids follow sorted names, not the file a class first appears in."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "a_img", ["zebra"])
        _write_voc_sample(images_dir, annotations_dir, "b_img", ["mango", "ant"])

        classes, image_paths, annotations = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert classes == ["ant", "mango", "zebra"]
        assert [_class_ids(annotations[path]) for path in image_paths] == [[2], [1, 0]]

    def test_splits_with_same_classes_get_same_class_ids(self, tmp_path: Path) -> None:
        """Two splits holding the same classes in a different file order agree."""
        datasets = []
        for split, first, second in [
            ("train", "person", "car"),
            ("valid", "car", "person"),
        ]:
            images_dir = tmp_path / split / "images"
            images_dir.mkdir(parents=True)
            annotations_dir = tmp_path / split / "annotations"
            annotations_dir.mkdir(parents=True)
            _write_voc_sample(images_dir, annotations_dir, "a_img", [first])
            _write_voc_sample(images_dir, annotations_dir, "b_img", [second])
            datasets.append(
                DetectionDataset.from_pascal_voc(
                    images_directory_path=str(images_dir),
                    annotations_directory_path=str(annotations_dir),
                )
            )

        train, valid = datasets
        assert train.classes == valid.classes == ["car", "person"]
        for dataset, names in [(train, ["person", "car"]), (valid, ["car", "person"])]:
            loaded = [
                dataset.classes[class_id]
                for path in dataset.image_paths
                for class_id in _class_ids(dataset.annotations[path])
            ]
            assert loaded == names


class TestPascalVocAnnotationMatching:
    """VOC names must resolve to at most one annotation per image."""

    @pytest.mark.parametrize(
        ("stem", "xml_name"),
        [
            pytest.param("Frame", "frame.xml", id="stem"),
            pytest.param("Frame", "frame.XML", id="stem-and-extension"),
            pytest.param("Frame", "Frame.Xml", id="extension"),
            pytest.param("ς", "Σ.xml", id="greek-sigma"),
            pytest.param("Café", "Cafe\u0301.xml", id="normalization"),
            pytest.param(
                "\u0391\u0345\u0301", "\u03b1\u0301\u0345.xml", id="mark-order"
            ),
        ],
    )
    def test_case_variant_preserves_annotations(
        self, tmp_path: Path, stem: str, xml_name: str
    ) -> None:
        """A unique XML match keeps its labels and unrelated images stay empty."""
        _write_voc_sample(tmp_path, tmp_path, stem, ["cat"])
        (tmp_path / f"{stem}.xml").rename(tmp_path / xml_name)
        Image.new("RGB", (20, 20)).save(tmp_path / "other.jpg")

        image_name = next(tmp_path.glob("*.png")).name

        dataset = DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))

        assert dataset.classes == ["cat"]
        assert {Path(k).name: len(v) for k, v in dataset.annotations.items()} == {
            image_name: 1,
            "other.jpg": 0,
        }

    def test_absent_annotation_directory_keeps_backgrounds(
        self, tmp_path: Path
    ) -> None:
        """Images without any XML file do not compete for an annotation."""
        for name in ("frame.jpg", "frame.png"):
            Image.new("RGB", (20, 20)).save(tmp_path / name)

        dataset = DetectionDataset.from_pascal_voc(
            str(tmp_path), str(tmp_path / "labels")
        )

        assert [len(d) for d in dataset.annotations.values()] == [0, 0]

    @pytest.mark.parametrize("name", ["frame.xml", "FRAME.Xml"])
    def test_matching_xml_directory_is_rejected(
        self, tmp_path: Path, name: str
    ) -> None:
        """A listed XML directory must not turn a labelled image into background."""
        Image.new("RGB", (20, 20)).save(tmp_path / "frame.jpg")
        entry = tmp_path / name
        entry.mkdir()

        with pytest.raises(ValueError, match=re.escape(str(entry))):
            DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))

    def test_exact_match_without_directory_listing(self, tmp_path: Path) -> None:
        """Known annotations remain readable in a search-only directory."""
        labels = tmp_path / "labels"
        labels.mkdir()
        _write_voc_sample(tmp_path, labels, "frame", ["cat"])

        with patch.object(Path, "iterdir", side_effect=PermissionError) as listing:
            dataset = DetectionDataset.from_pascal_voc(str(tmp_path), str(labels))

        listing.assert_called_once()
        assert dataset.classes == ["cat"]

    def test_aliases_without_directory_listing(self, tmp_path: Path) -> None:
        """Different exact spellings can refer to the same XML file."""
        _write_voc_sample(tmp_path, tmp_path, "frame", ["cat"])
        Image.new("RGB", (20, 20)).save(tmp_path / "FRAME.jpg")
        alias = tmp_path / "FRAME.xml"
        if not alias.exists():
            alias.hardlink_to(tmp_path / "frame.xml")

        with (
            patch.object(Path, "iterdir", side_effect=PermissionError),
            pytest.raises(ValueError, match="Ambiguous Pascal VOC"),
        ):
            DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))

    @pytest.mark.parametrize("sibling", ["frame.jpg", "FRAME.jpg"])
    def test_shared_xml_is_rejected(self, tmp_path: Path, sibling: str) -> None:
        """One XML file must not supply detections to two distinct images."""
        _write_voc_sample(tmp_path, tmp_path, "frame", ["cat"])
        Image.new("RGB", (20, 20)).save(tmp_path / sibling)

        with pytest.raises(ValueError, match=r"(?i)Ambiguous Pascal VOC.*frame\.xml"):
            DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))

    @pytest.fixture
    def frame_sample(self, tmp_path: Path) -> None:
        """Write `frame.png` and `frame.xml`; skip on case-insensitive filenames."""
        _write_voc_sample(tmp_path, tmp_path, "frame", ["cat"])
        if (tmp_path / "FRAME.xml").exists():
            pytest.skip("Requires case-sensitive filenames")

    @pytest.mark.usefixtures("frame_sample", "inodes_hidden")
    def test_distinct_case_variants_keep_own_annotations(self, tmp_path: Path) -> None:
        """Names differing only in case match exactly, with or without file IDs."""
        _write_voc_sample(tmp_path, tmp_path, "FRAME", ["dog"])

        classes, _, labels = load_pascal_voc_annotations(str(tmp_path), str(tmp_path))

        assert classes == ["cat", "dog"]
        assert _class_ids(labels[str(tmp_path / "frame.png")]) == [0]
        assert _class_ids(labels[str(tmp_path / "FRAME.png")]) == [1]

    @pytest.mark.usefixtures("hide_inodes")
    def test_distinct_files_without_inodes(self, tmp_path: Path) -> None:
        """An unavailable file ID is not evidence that two XML files are aliases."""
        # List both spellings even on hosts that store only one case variant.
        other = tmp_path / "other"
        other.mkdir()
        _write_voc_sample(tmp_path, tmp_path, "frame", ["cat"])
        _write_voc_sample(other, other, "FRAME", ["dog"])
        Image.new("RGB", (20, 20)).save(tmp_path / "FRAME.jpg")
        entries = [tmp_path / "frame.xml", other / "FRAME.xml"]

        with patch.object(Path, "iterdir", autospec=True, return_value=entries):
            classes, _, labels = load_pascal_voc_annotations(
                str(tmp_path), str(tmp_path)
            )

        assert classes == ["cat", "dog"]
        assert _class_ids(labels[str(tmp_path / "frame.png")]) == [0]
        assert _class_ids(labels[str(tmp_path / "FRAME.jpg")]) == [1]

    @pytest.mark.usefixtures("hide_inodes")
    @pytest.mark.parametrize(
        ("listing_error", "targets"),
        [
            pytest.param(None, ("shared.xml", "shared.xml"), id="same-target"),
            pytest.param(
                PermissionError, ("first.xml", "second.xml"), id="listing-denied"
            ),
        ],
    )
    def test_ambiguous_files_without_inodes_are_rejected(
        self,
        tmp_path: Path,
        listing_error: type[PermissionError] | None,
        targets: tuple[str, str],
    ) -> None:
        """Without file IDs, exact matches need distinct targets and a listing."""
        _write_voc_sample(tmp_path, tmp_path, "frame", ["cat"])
        Image.new("RGB", (20, 20)).save(tmp_path / "FRAME.jpg")
        entries = [tmp_path / "frame.xml", tmp_path / "FRAME.xml"]
        entries[1].write_text("<annotation/>")
        resolved = [tmp_path / name for name in targets]

        with (
            patch.object(
                Path,
                "iterdir",
                autospec=True,
                return_value=entries,
                side_effect=listing_error,
            ),
            patch.object(Path, "resolve", autospec=True, side_effect=resolved),
            pytest.raises(ValueError, match="no unique match"),
        ):
            DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))

    @pytest.mark.usefixtures("frame_sample")
    def test_multiple_xml_candidates_are_rejected(self, tmp_path: Path) -> None:
        """Two inexact XML matches must not be resolved by directory order."""
        (tmp_path / "frame.png").rename(tmp_path / "Frame.png")
        (tmp_path / "FRAME.xml").write_text("<annotation/>")

        with pytest.raises(ValueError, match=r"Ambiguous Pascal VOC.*Frame\.png"):
            DetectionDataset.from_pascal_voc(str(tmp_path), str(tmp_path))


class TestLoadPascalVocBackgroundImages:
    """Regression tests for VOC images that contain no annotated objects."""

    def test_background_image_gets_integer_class_id(self, tmp_path: Path) -> None:
        """An XML file with no object elements loads with an integer class_id."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "background", [])

        _, _, annotations = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        class_id = next(iter(annotations.values())).class_id
        assert class_id is not None
        assert np.issubdtype(class_id.dtype, np.integer)

    def test_background_image_round_trips_through_dataset(self, tmp_path: Path) -> None:
        """A dataset mixing annotated and background images loads from VOC."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "annotated", ["cat"])
        _write_voc_sample(images_dir, annotations_dir, "background", [])

        dataset = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert len(dataset) == 2
        counts = {Path(path).stem: len(d) for path, d in dataset.annotations.items()}
        assert counts == {"annotated": 1, "background": 0}

    def test_all_background_dataset_has_no_classes_and_empty_detections(
        self, tmp_path: Path
    ) -> None:
        """A dataset where every image is background loads with no classes."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "bg_a", [])
        _write_voc_sample(images_dir, annotations_dir, "bg_b", [])

        dataset = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert dataset.classes == []
        counts = {Path(path).stem: len(d) for path, d in dataset.annotations.items()}
        assert counts == {"bg_a": 0, "bg_b": 0}

    def test_background_image_sorted_first_still_integer_class_id(
        self, tmp_path: Path
    ) -> None:
        """A background image parsed before any annotated one keeps integer ids."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_voc_sample(images_dir, annotations_dir, "aaa_background", [])
        _write_voc_sample(images_dir, annotations_dir, "zzz_annotated", ["cat"])

        _, _, annotations = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        by_stem = {Path(path).stem: d for path, d in annotations.items()}
        background_class_id = by_stem["aaa_background"].class_id
        assert background_class_id is not None
        assert np.issubdtype(background_class_id.dtype, np.integer)
        assert background_class_id.size == 0

    def test_force_masks_background_image_gets_empty_3d_mask(self) -> None:
        """force_masks=True on a background XML yields an empty (0, H, W) mask."""
        root = ElementTree.fromstring("<annotation></annotation>")

        detections, _ = detections_from_xml_obj(
            root, classes=[], resolution_wh=(30, 20), force_masks=True
        )

        assert detections.mask is not None
        assert detections.mask.shape == (0, 20, 30)


class TestLoadPascalVocImageFormats:
    """Every image format the other dataset loaders accept is loaded from VOC."""

    @pytest.mark.parametrize(
        "extension", ["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"]
    )
    def test_image_with_annotation_is_loaded(
        self, tmp_path: Path, extension: str
    ) -> None:
        """An annotated image is loaded regardless of its file extension."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        image_path = images_dir / f"img.{extension}"
        cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
        (annotations_dir / "img.xml").write_text(
            "<annotation><object><name>cat</name><bndbox><xmin>1</xmin>"
            "<ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
            "</annotation>"
        )

        dataset = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert [Path(path).name for path in dataset.image_paths] == [image_path.name]
        assert len(dataset.annotations[dataset.image_paths[0]]) == 1

    def test_save_then_load_keeps_every_image(self, tmp_path: Path) -> None:
        """A dataset exported to VOC reloads with all of its images."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        image_paths = [str(images_dir / f"img_{ext}.{ext}") for ext in ("jpg", "bmp")]
        for image_path in image_paths:
            cv2.imwrite(image_path, np.zeros((20, 20, 3), dtype=np.uint8))
        dataset = DetectionDataset(
            classes=["cat"],
            images=image_paths,
            annotations={
                image_path: Detections(
                    xyxy=np.array([[1, 1, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                )
                for image_path in image_paths
            },
        )
        annotations_dir = tmp_path / "annotations"
        dataset.as_pascal_voc(annotations_directory_path=str(annotations_dir))

        reloaded = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert sorted(Path(path).name for path in reloaded.image_paths) == [
            "img_bmp.bmp",
            "img_jpg.jpg",
        ]


def _single_object_xml(
    bndbox: tuple[str, str, str, str], polygon: tuple[str, ...] = ()
) -> str:
    """Build a one-object VOC annotation from raw coordinate text."""
    xmin, ymin, xmax, ymax = bndbox
    polygon_xml = "".join(
        f"<{'x' if index % 2 == 0 else 'y'}{index // 2 + 1}>{value}"
        f"</{'x' if index % 2 == 0 else 'y'}{index // 2 + 1}>"
        for index, value in enumerate(polygon)
    )
    if polygon_xml:
        polygon_xml = f"<polygon>{polygon_xml}</polygon>"
    return (
        f"<annotation><object><name>dog</name><bndbox><xmin>{xmin}</xmin>"
        f"<ymin>{ymin}</ymin><xmax>{xmax}</xmax><ymax>{ymax}</ymax></bndbox>"
        f"{polygon_xml}</object></annotation>"
    )


class TestLoadPascalVocDecimalCoordinates:
    """VOC coordinates written as decimals load instead of raising."""

    @pytest.mark.parametrize(
        ("bndbox", "expected_xyxy"),
        [
            pytest.param(
                ("48.5", "24.25", "95.75", "71.5"),
                [47.5, 23.25, 95.75, 71.5],
                id="fractional",
            ),
            pytest.param(
                ("48.0", "24.0", "95.0", "71.0"),
                [47.0, 23.0, 95.0, 71.0],
                id="whole-number-written-as-decimal",
            ),
        ],
    )
    def test_bndbox_keeps_decimal_precision(
        self, bndbox: tuple[str, str, str, str], expected_xyxy: list[float]
    ) -> None:
        """Decimal bndbox values are read as-is before the 1-index offset."""
        root = ElementTree.fromstring(_single_object_xml(bndbox=bndbox))

        detections, classes = detections_from_xml_obj(
            root, classes=[], resolution_wh=(100, 100)
        )

        assert classes == ["dog"]
        np.testing.assert_allclose(detections.xyxy, [expected_xyxy])

    @pytest.mark.parametrize(
        ("decimal_polygon", "integer_polygon"),
        [
            pytest.param(
                ("2.4", "2.6", "11.6", "2.6", "11.6", "11.4", "2.4", "11.4"),
                ("2", "3", "12", "3", "12", "11", "2", "11"),
                id="fractional",
            ),
            pytest.param(
                ("2.5", "2.5", "11.5", "2.5", "11.5", "11.5", "2.5", "11.5"),
                ("3", "3", "11", "3", "11", "11", "3", "11"),
                id="half-pixel-rounded-after-offset",
            ),
        ],
    )
    def test_polygon_rasterises_like_rounded_polygon(
        self, decimal_polygon: tuple[str, ...], integer_polygon: tuple[str, ...]
    ) -> None:
        """A decimal polygon rasterises like its zero-indexed vertices rounded."""
        bndbox = ("3", "3", "12", "12")
        decimal_root = ElementTree.fromstring(
            _single_object_xml(bndbox=bndbox, polygon=decimal_polygon)
        )
        rounded_root = ElementTree.fromstring(
            _single_object_xml(bndbox=bndbox, polygon=integer_polygon)
        )

        decimal, _ = detections_from_xml_obj(
            decimal_root, classes=[], resolution_wh=(20, 20)
        )
        rounded, _ = detections_from_xml_obj(
            rounded_root, classes=[], resolution_wh=(20, 20)
        )

        assert isinstance(decimal.mask, np.ndarray)
        assert isinstance(rounded.mask, np.ndarray)
        assert rounded.mask.any()
        np.testing.assert_array_equal(decimal.mask, rounded.mask)

    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "12px"])
    @pytest.mark.parametrize("location", ["bndbox", "polygon"])
    def test_non_numeric_coordinate_is_rejected(
        self, value: str, location: str
    ) -> None:
        """A coordinate that is not a finite number still raises ValueError."""
        if location == "bndbox":
            xml = _single_object_xml(bndbox=(value, "1", "10", "10"))
        else:
            xml = _single_object_xml(
                bndbox=("1", "1", "10", "10"),
                polygon=(value, "1", "10", "1", "10", "10"),
            )
        root = ElementTree.fromstring(xml)

        with pytest.raises(ValueError, match=value):
            detections_from_xml_obj(root, classes=[], resolution_wh=(20, 20))

    def test_from_pascal_voc_loads_decimal_annotation_file(
        self, tmp_path: Path
    ) -> None:
        """DetectionDataset.from_pascal_voc reads a file with decimal coordinates."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        cv2.imwrite(str(images_dir / "img.jpg"), np.zeros((100, 100, 3), np.uint8))
        (annotations_dir / "img.xml").write_text(
            _single_object_xml(bndbox=("48.5", "24.25", "95.75", "71.5"))
        )

        dataset = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        _, _, detections = dataset[0]
        assert dataset.classes == ["dog"]
        np.testing.assert_allclose(detections.xyxy, [[47.5, 23.25, 95.75, 71.5]])


class TestSavePascalVocAnnotations:
    """save_pascal_voc_annotations: filesystem output contract."""

    def test_empty_dataset_creates_directory_and_no_xml_files(
        self, tmp_path: Path
    ) -> None:
        """Empty dataset produces no XML files; output directory is created."""
        dataset = DetectionDataset(classes=[], images=[], annotations={})
        out_dir = tmp_path / "annotations"

        save_pascal_voc_annotations(dataset, str(out_dir))

        assert out_dir.is_dir()
        assert list(out_dir.glob("*.xml")) == []

    def test_zero_detection_image_writes_xml_without_object_elements(
        self, tmp_path: Path
    ) -> None:
        """Image with no detections produces one XML file with no object elements."""
        img_path = tmp_path / "img.jpg"
        cv2.imwrite(str(img_path), np.zeros((50, 50, 3), dtype=np.uint8))

        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(img_path)],
            annotations={str(img_path): Detections.empty()},
        )
        out_dir = tmp_path / "annotations"

        save_pascal_voc_annotations(dataset, str(out_dir))

        xml_files = list(out_dir.glob("*.xml"))
        assert len(xml_files) == 1
        tree = ElementTree.parse(str(xml_files[0]))
        assert tree.findall("object") == []

    def test_show_progress_true_is_accepted_without_error(self, tmp_path: Path) -> None:
        """show_progress=True is accepted by the function without raising."""
        img_path = tmp_path / "img.jpg"
        cv2.imwrite(str(img_path), np.zeros((50, 50, 3), dtype=np.uint8))

        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(img_path)],
            annotations={str(img_path): Detections.empty()},
        )
        out_dir = tmp_path / "annotations"

        save_pascal_voc_annotations(dataset, str(out_dir), show_progress=True)

        assert out_dir.is_dir()

    def test_background_image_survives_save_then_load_round_trip(
        self, tmp_path: Path
    ) -> None:
        """A background image written to VOC reloads with integer, empty class_id."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        img_path = images_dir / "background.jpg"
        cv2.imwrite(str(img_path), np.zeros((50, 50, 3), dtype=np.uint8))
        dataset = DetectionDataset(
            classes=["cat"],
            images=[str(img_path)],
            annotations={str(img_path): Detections.empty()},
        )
        out_dir = tmp_path / "annotations"
        save_pascal_voc_annotations(dataset, str(out_dir))

        _, _, annotations = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(out_dir),
        )

        class_id = next(iter(annotations.values())).class_id
        assert class_id is not None
        assert np.issubdtype(class_id.dtype, np.integer)
        assert class_id.size == 0

    def test_non_ascii_class_names_survive_save_then_load_round_trip(
        self, tmp_path: Path
    ) -> None:
        """Class names outside ASCII reload unchanged on every platform."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        img_path = images_dir / "animals.jpg"
        cv2.imwrite(str(img_path), np.zeros((50, 50, 3), dtype=np.uint8))
        dataset = DetectionDataset(
            classes=["café", "고양이"],
            images=[str(img_path)],
            annotations={
                str(img_path): Detections(
                    xyxy=np.array([[5, 5, 20, 20], [25, 25, 40, 40]], dtype=float),
                    class_id=np.array([0, 1]),
                )
            },
        )
        out_dir = tmp_path / "annotations"
        save_pascal_voc_annotations(dataset, str(out_dir))

        classes, _, _ = load_pascal_voc_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(out_dir),
        )

        assert classes == ["café", "고양이"]


class TestDetectionsToPascalVocEmptyMask:
    """detections_to_pascal_voc: detections whose mask has no pixels."""

    def test_writes_bounding_box_for_empty_mask(self) -> None:
        """A detection with an empty mask is written as a bndbox object."""
        mask = np.zeros((2, 100, 100), dtype=bool)
        mask[0, 10:50, 10:50] = True
        detections = _create_detections(
            xyxy=[[10, 10, 49, 49], [60, 60, 90, 90]], mask=list(mask), class_id=[0, 1]
        )

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["cat", "dog"],
            filename="image.jpg",
            image_shape=(100, 100, 3),
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert [obj.findtext("name") for obj in objects] == ["cat", "dog"]
        assert [obj.find("polygon") is not None for obj in objects] == [True, False]
        dog_box = _find(objects[1], "bndbox")
        actual = [dog_box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax")]
        expected = ["61", "61", "90", "90"]
        assert actual == expected

    def test_writes_bounding_box_for_nonempty_mask_without_contour(self) -> None:
        """A nonempty mask without a valid contour is written as a box."""
        mask = np.zeros((100, 100), dtype=bool)
        mask[30, 40] = True
        detections = _create_detections(
            xyxy=[[30, 20, 50, 40]], mask=[mask], class_id=[0]
        )

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["cat"],
            filename="image.jpg",
            image_shape=(100, 100, 3),
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert len(objects) == 1
        assert objects[0].find("polygon") is None
        box = _find(objects[0], "bndbox")
        actual = [box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax")]
        expected = ["31", "21", "50", "40"]
        assert actual == expected

    def test_keeps_area_filter_for_masks_with_contours(self) -> None:
        """A valid contour filtered by maximum area remains omitted."""
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:90, 10:90] = True
        detections = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[mask], class_id=[0]
        )

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["cat"],
            filename="image.jpg",
            image_shape=(100, 100, 3),
            max_image_area_percentage=0.5,
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert objects == []


@pytest.mark.parametrize(
    "image_shape",
    [
        pytest.param((16, 24), id="grayscale"),
        pytest.param((16, 24, 3), id="color"),
    ],
)
@pytest.mark.parametrize("with_mask", [False, True])
def test_preserves_dimensions_geometry_and_source_image(
    tmp_path: Path,
    image_shape: tuple[int, ...],
    with_mask: bool,
) -> None:
    """Grayscale and color files export dimensions, depth, boxes, and masks."""
    image = np.arange(np.prod(image_shape), dtype=np.uint8).reshape(image_shape)
    image_path = tmp_path / "image.png"
    Image.fromarray(image).save(image_path)
    original_bytes = image_path.read_bytes()
    mask = np.zeros((1, 16, 24), dtype=bool)
    mask[0, 2:11, 3:16] = True
    detections = Detections(
        xyxy=np.array([[3, 2, 16, 11]], dtype=np.float32),
        class_id=np.array([0]),
        mask=mask if with_mask else None,
    )
    dataset = DetectionDataset(
        classes=["object"],
        images=[str(image_path)],
        annotations={str(image_path): detections},
    )

    dataset.as_pascal_voc(annotations_directory_path=str(tmp_path))

    annotation = ElementTree.parse(str(tmp_path / "image.xml"))
    assert annotation.findtext("size/width") == "24"
    assert annotation.findtext("size/height") == "16"
    assert annotation.findtext("size/depth") == "3"
    objects = annotation.findall("object")
    assert len(objects) == 1
    obj = objects[0]
    assert obj.findtext("name") == "object"
    # The far edge stays unchanged for both a plain box and a mask-derived
    # box; the mask polygon reaches the same outermost pixel coordinates.
    expected_bndbox = ["4", "3", "16", "11"]
    assert [
        obj.findtext(f"bndbox/{tag}") for tag in ("xmin", "ymin", "xmax", "ymax")
    ] == expected_bndbox
    polygon = obj.find("polygon")
    if with_mask:
        assert polygon is not None
        points = [
            [
                float(_findtext(polygon, f"x{i}")),
                float(_findtext(polygon, f"y{i}")),
            ]
            for i in range(1, len(polygon) // 2 + 1)
        ]
        assert sorted(points) == [[4, 3], [4, 11], [16, 3], [16, 11]]
    else:
        assert polygon is None
    assert image_path.read_bytes() == original_bytes


class TestPascalVocBoxExtent:
    """Tests for how the Pascal VOC loader and exporter handle a reversed box."""

    def test_orders_reversed_corners_on_load(self) -> None:
        """Two corners name the same rectangle in either order.

        This matches how the LabelMe loader reads its rectangles.
        """
        xml = (
            "<annotation><size><width>100</width><height>100</height>"
            "<depth>3</depth></size><object><name>thing</name><bndbox>"
            "<xmin>70</xmin><ymin>70</ymin><xmax>30</xmax><ymax>30</ymax>"
            "</bndbox></object></annotation>"
        )

        detections, _ = detections_from_xml_obj(
            ElementTree.fromstring(xml),
            classes=["thing"],
            resolution_wh=(100, 100),
        )

        assert detections.xyxy[0].tolist() == [29.0, 29.0, 70.0, 70.0]
        assert detections.area[0] > 0

    def test_exports_reversed_box_with_ordered_corners(self) -> None:
        """Export preserves the rectangle with ordered corners in VOC convention."""
        xyxy = np.array([70, 70, 30, 30], dtype=np.float32)

        element = object_to_pascal_voc(xyxy=xyxy, name="thing")

        assert [
            int(_findtext(element, f"bndbox/{coordinate}"))
            for coordinate in ("xmin", "ymin", "xmax", "ymax")
        ] == [31, 31, 70, 70]


class TestAsPascalVocMaskWithHole:
    """Tests for exporting a mask that contains a hole through `as_pascal_voc`."""

    def test_round_trip_keeps_one_instance_with_hole(self, tmp_path: Path) -> None:
        """A ring mask reloads as one object with its hole intact."""
        image_path = str(tmp_path / "source" / "ring.png")
        Path(image_path).parent.mkdir()
        cv2.imwrite(image_path, np.zeros((100, 150, 3), dtype=np.uint8))
        mask = np.zeros((1, 100, 150), dtype=bool)
        mask[0, 10:60, 10:60] = True
        mask[0, 25:45, 25:45] = False
        detections = Detections(
            xyxy=np.array([[10, 10, 59, 59]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["ring"], images=[image_path], annotations={image_path: detections}
        )

        dataset.as_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
        )
        reloaded = DetectionDataset.from_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
            force_masks=True,
        )

        result = next(iter(reloaded.annotations.values()))
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, mask)

    def test_simplified_export_keeps_hole_behind_thin_walls(
        self, tmp_path: Path, ragged_mask_with_hole: np.ndarray
    ) -> None:
        """A ragged mask exports with simplification instead of raising."""
        mask = ragged_mask_with_hole[np.newaxis, ...]
        image_path = str(tmp_path / "source" / "ragged.png")
        Path(image_path).parent.mkdir()
        cv2.imwrite(image_path, np.zeros((10, 7, 3), dtype=np.uint8))
        detections = Detections(
            xyxy=np.array([[1, 1, 5, 8]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["blob"], images=[image_path], annotations={image_path: detections}
        )

        dataset.as_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
            approximation_percentage=0.5,
        )
        reloaded = DetectionDataset.from_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
            force_masks=True,
        )

        result = next(iter(reloaded.annotations.values()))
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, mask)


class TestAsPascalVocMaskWithDisconnectedParts:
    """Tests for exporting a mask made of disconnected parts to Pascal VOC."""

    @staticmethod
    def _two_part_mask() -> np.ndarray:
        """Return one object split into two parts, as an occluder would leave it."""
        mask = np.zeros((1, 100, 120), dtype=bool)
        mask[0, 10:31, 70:81] = True
        mask[0, 60:91, 90:111] = True
        return mask

    def test_writes_parts_as_polygons_of_one_object(self) -> None:
        """Both parts are polygons of one object whose box spans them."""
        detections = Detections(
            xyxy=np.array([[70, 10, 111, 91]], dtype=np.float32),
            class_id=np.array([0]),
            mask=self._two_part_mask(),
        )

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["person"],
            filename="image.png",
            image_shape=(100, 120, 3),
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert len(objects) == 1
        assert len(objects[0].findall("polygon")) == 2
        box = _find(objects[0], "bndbox")
        actual = [box.findtext(tag) for tag in ("xmin", "ymin", "xmax", "ymax")]
        assert actual == ["71", "11", "111", "91"]

    def test_area_filter_applies_to_each_mask_part(self) -> None:
        """Small parts survive and an oversized part is dropped on its own."""
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 2:7, 2:7] = True
        mask[0, 12:17, 12:17] = True
        mask[0, 2:10, 10:18] = True
        detections = _create_detections(xyxy=[[2, 2, 18, 17]], class_id=[0], mask=mask)

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["person"],
            filename="image.png",
            image_shape=(20, 20, 3),
            max_image_area_percentage=0.06,
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert len(objects) == 1
        assert len(objects[0].findall("polygon")) == 2

    def test_omits_single_pixel_part(self) -> None:
        """A disconnected single pixel is omitted when a square yields a polygon."""
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 2:8, 2:8] = True
        mask[0, 15, 15] = True
        detections = _create_detections(xyxy=[[2, 2, 16, 16]], class_id=[0], mask=mask)

        xml_string = detections_to_pascal_voc(
            detections,
            classes=["person"],
            filename="image.png",
            image_shape=(20, 20, 3),
        )

        objects = ElementTree.fromstring(xml_string).findall("object")
        assert len(objects) == 1
        polygons = objects[0].findall("polygon")
        assert len(polygons) == 1
        np.testing.assert_array_equal(
            np.unique(parse_polygon_points(polygons[0]) - 1, axis=0),
            np.array([[2, 2], [2, 7], [7, 2], [7, 7]]),
        )

    def test_round_trip_keeps_one_instance(self, tmp_path: Path) -> None:
        """A mask with two disconnected parts reloads as one detection."""
        image_path = str(tmp_path / "source" / "occluded.png")
        Path(image_path).parent.mkdir()
        cv2.imwrite(image_path, np.zeros((100, 120, 3), dtype=np.uint8))
        mask = self._two_part_mask()
        detections = Detections(
            xyxy=np.array([[70, 10, 111, 91]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["person"],
            images=[image_path],
            annotations={image_path: detections},
        )

        dataset.as_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
        )
        reloaded = DetectionDataset.from_pascal_voc(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "annotations"),
            force_masks=True,
        )

        result = next(iter(reloaded.annotations.values()))
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, mask)


class TestPascalVocDevkitBndbox:
    """Pascal VOC boxes use the devkit's 1-based, inclusive pixel indices."""

    @pytest.mark.parametrize(
        ("xyxy", "expected_bndbox"),
        [
            pytest.param(
                np.array([0, 0, 37, 29], dtype=np.float32),
                ["1", "1", "37", "29"],
                id="box-at-origin",
            ),
            pytest.param(
                np.array([10, 20, 40, 60], dtype=np.float32),
                ["11", "21", "40", "60"],
                id="coco-box-10-20-30-40",
            ),
            pytest.param(
                np.array([0, 0, 100, 80], dtype=np.float32),
                ["1", "1", "100", "80"],
                id="full-image",
            ),
            # A COCO box at x=10, y=20, w=30, h=40, held as integers.
            pytest.param(
                np.array([10, 20, 40, 60]),
                ["11", "21", "40", "60"],
                id="integer-dtype-box",
            ),
            # A box under one pixel wide clamps to a one-pixel extent, never inverts.
            pytest.param(
                np.array([10.25, 20.25, 10.40, 20.40]),
                ["11", "21", "11", "21"],
                id="subpixel-box-clamped",
            ),
        ],
    )
    def test_export_writes_devkit_bndbox(
        self, xyxy: np.ndarray, expected_bndbox: list[str]
    ) -> None:
        """Export adds one to xmin and ymin only, never inverting subpixel bounds."""
        element = object_to_pascal_voc(xyxy=xyxy, name="box")

        actual = [
            _findtext(element, f"bndbox/{tag}")
            for tag in ("xmin", "ymin", "xmax", "ymax")
        ]
        assert actual == expected_bndbox

    def test_export_mask_box_spans_outermost_mask_pixels(self) -> None:
        """A mask's box runs from its first to its last covered pixel, inclusive."""
        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[0, 20:60, 10:40] = True
        detections = Detections(
            xyxy=np.array([[10, 20, 40, 60]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
        )

        xml_string = detections_to_pascal_voc(
            detections, classes=["box"], filename="image.jpg", image_shape=(100, 100, 3)
        )

        obj = _find(ElementTree.fromstring(xml_string), "object")
        assert obj.find("polygon") is not None
        actual = [
            obj.findtext(f"bndbox/{tag}") for tag in ("xmin", "ymin", "xmax", "ymax")
        ]
        assert actual == ["11", "21", "40", "60"]

    @pytest.mark.parametrize(
        ("bndbox", "expected_xyxy"),
        [
            pytest.param(("1", "1", "37", "29"), [0, 0, 37, 29], id="box-at-origin"),
            pytest.param(
                ("11", "21", "40", "60"), [10, 20, 40, 60], id="coco-box-10-20-30-40"
            ),
            pytest.param(("1", "1", "100", "80"), [0, 0, 100, 80], id="full-image"),
        ],
    )
    def test_load_offsets_only_min_corner(
        self, bndbox: tuple[str, str, str, str], expected_xyxy: list[float]
    ) -> None:
        """Loading subtracts one from xmin and ymin only; xmax and ymax are kept."""
        root = ElementTree.fromstring(_single_object_xml(bndbox=bndbox))

        detections, _ = detections_from_xml_obj(
            root, classes=[], resolution_wh=(100, 80)
        )

        np.testing.assert_array_equal(detections.xyxy, [expected_xyxy])

    @pytest.mark.parametrize(
        ("xyxy", "expected_xyxy"),
        [
            pytest.param([10, 20, 40, 60], [10, 20, 40, 60], id="integer"),
            pytest.param(
                [-0.00032, -0.00024, 37.0, 28.99992],
                [0, 0, 37, 29],
                id="yolo-float-noise",
            ),
            pytest.param(
                [10.9, 10.9, 20.9, 20.9], [11, 11, 21, 21], id="fraction-above-half"
            ),
            pytest.param(
                [10.2, 10.2, 20.2, 20.2], [10, 10, 20, 20], id="fraction-below-half"
            ),
        ],
    )
    def test_export_then_load_returns_rounded_source_box(
        self, xyxy: list[float], expected_xyxy: list[float]
    ) -> None:
        """A box written and read back is the source box rounded to whole pixels."""
        detections = _create_detections(xyxy=[xyxy], class_id=[0])

        xml_string = detections_to_pascal_voc(
            detections, classes=["box"], filename="image.jpg", image_shape=(80, 100, 3)
        )
        reloaded, _ = detections_from_xml_obj(
            ElementTree.fromstring(xml_string), classes=["box"], resolution_wh=(100, 80)
        )

        np.testing.assert_array_equal(reloaded.xyxy, [expected_xyxy])

    def test_dataset_export_then_load_returns_source_box(self, tmp_path: Path) -> None:
        """A box exported with as_pascal_voc reloads unchanged via from_pascal_voc."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        image_path = str(images_dir / "image.jpg")
        cv2.imwrite(image_path, np.zeros((100, 100, 3), dtype=np.uint8))
        source_xyxy = np.array([[10, 20, 40, 60]], dtype=np.float32)
        dataset = DetectionDataset(
            classes=["box"],
            images=[image_path],
            annotations={
                image_path: Detections(xyxy=source_xyxy, class_id=np.array([0]))
            },
        )
        annotations_dir = tmp_path / "annotations"

        dataset.as_pascal_voc(annotations_directory_path=str(annotations_dir))
        reloaded = DetectionDataset.from_pascal_voc(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        np.testing.assert_array_equal(
            reloaded.annotations[image_path].xyxy, source_xyxy
        )


class TestPascalVocDevkitConvention:
    """VOC indices are 1-based and inclusive: only xmin/ymin carry the offset."""

    def test_reads_devkit_box_extents(self) -> None:
        """A devkit-encoded box loads with its maximum corner unchanged."""
        root = ElementTree.fromstring(
            _single_object_xml(bndbox=("11", "21", "40", "60"))
        )

        detections, _ = detections_from_xml_obj(
            root, classes=[], resolution_wh=(100, 100)
        )

        np.testing.assert_allclose(detections.xyxy, [[10, 20, 40, 60]])

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([0, 0, 10, 10], id="origin"),
            pytest.param([10, 20, 40, 60], id="offset"),
            pytest.param([0, 0, 100, 100], id="whole-image"),
        ],
    )
    def test_export_then_load_returns_same_box(self, xyxy: list[int]) -> None:
        """Boxes survive a VOC export and reload without growing by a pixel."""
        detections = _create_detections(xyxy=[xyxy], class_id=[0])
        xml_string = detections_to_pascal_voc(
            detections,
            classes=["box"],
            filename="a.jpg",
            image_shape=(100, 100, 3),
        )

        result, _ = detections_from_xml_obj(
            ElementTree.fromstring(xml_string),
            classes=["box"],
            resolution_wh=(100, 100),
        )

        np.testing.assert_allclose(result.xyxy, [xyxy])

    def test_mask_export_box_encloses_polygon(self) -> None:
        """A mask's box reaches the polygon's last row and column, not one short."""
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 2:11, 3:16] = True
        detections = Detections(
            xyxy=np.array([[3, 2, 16, 11]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        xml_string = detections_to_pascal_voc(
            detections,
            classes=["box"],
            filename="a.jpg",
            image_shape=(20, 20, 3),
        )

        root = ElementTree.fromstring(xml_string)
        obj = _find(root, "object")
        bndbox = [
            int(_findtext(obj, f"bndbox/{tag}"))
            for tag in ("xmin", "ymin", "xmax", "ymax")
        ]
        polygon = parse_polygon_points(_find(obj, "polygon"))

        assert bndbox == [4, 3, 16, 11]
        assert bndbox[2] >= np.max(polygon[:, 0])
        assert bndbox[3] >= np.max(polygon[:, 1])


def test_object_to_pascal_voc_preserves_float16_large_coordinates() -> None:
    """Preserve box and polygon coordinates when applying the VOC offset."""
    xyxy = np.array([2050, 2054, 2052, 2056], dtype=np.float16)
    polygon = np.array([[2050, 2054], [2052, 2054], [2052, 2056]], dtype=np.float16)

    element = object_to_pascal_voc(xyxy=xyxy, name="box", polygon=polygon)

    bndbox = element.find("bndbox")
    assert bndbox is not None
    assert bndbox.findtext("xmin") == "2051"
    assert bndbox.findtext("ymin") == "2055"
    assert bndbox.findtext("xmax") == "2052"
    assert bndbox.findtext("ymax") == "2056"
    poly = element.find("polygon")
    assert poly is not None
    np.testing.assert_array_equal(
        parse_polygon_points(poly),
        np.array([[2051, 2055], [2053, 2055], [2053, 2057]]),
    )


@pytest.mark.parametrize("class_id_value", [False, True])
def test_detections_to_pascal_voc_rejects_bool_class_id(
    class_id_value: bool,
) -> None:
    """Boolean class IDs must be rejected instead of indexing classes 0 or 1."""
    detections = Detections(
        xyxy=np.array([[10, 10, 20, 20]], dtype=np.float32),
        class_id=np.array([class_id_value], dtype=object),
    )

    with pytest.raises(ValueError, match="must be an integer"):
        detections_to_pascal_voc(
            detections=detections,
            classes=["zero", "one"],
            filename="image.jpg",
            image_shape=(100, 100, 3),
        )
