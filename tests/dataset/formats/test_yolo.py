import os
import re
import stat
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pytest
from PIL import Image

from supervision.config import (
    CLASS_NAME_DATA_FIELD,
    ISCROWD_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.dataset.core import DetectionDataset
from supervision.dataset.formats.yolo import (
    _extract_class_names,
    _image_name_to_annotation_name,
    _polygons_to_masks,
    _read_label_file,
    _with_seg_mask,
    detections_to_yolo_annotations,
    load_yolo_annotations,
    object_to_yolo,
    save_data_yaml,
    save_yolo_annotations,
    yolo_annotations_to_detections,
)
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.io.file import _read_txt_lines, read_yaml_file
from tests.dataset.conftest import report_zero_inodes
from tests.dataset.formats.helpers import (
    interleaved_paths,
    list_files_in_order,
    reversed_paths,
)


def _mock_simple_mask(resolution_wh: tuple[int, int], box: list[int]) -> np.ndarray:
    x_min, y_min, x_max, y_max = box
    mask = np.full(resolution_wh, False, dtype=bool)
    mask[y_min:y_max, x_min:x_max] = True
    return mask


# The result of _mock_simple_mask is a little different from the result produced by cv2.
def _arrays_almost_equal(
    arr1: np.ndarray, arr2: np.ndarray, threshold: float = 0.99
) -> bool:
    equal_elements = np.equal(arr1, arr2)
    proportion_equal = np.mean(equal_elements)
    return bool(proportion_equal >= threshold)


@pytest.mark.parametrize(
    ("lines", "expected_result", "exception"),
    [
        ([], False, DoesNotRaise()),  # empty yolo annotation file
        (
            ["0 0.5 0.5 0.2 0.2"],
            False,
            DoesNotRaise(),
        ),  # yolo annotation file with single line with box
        (
            ["0 0.50 0.50 0.20 0.20", "1 0.11 0.47 0.22 0.30"],
            False,
            DoesNotRaise(),
        ),  # yolo annotation file with two lines with box
        (
            ["0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6"],
            True,
            DoesNotRaise(),
        ),  # yolo annotation file with single line with polygon
        (
            ["0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6", "1 0.11 0.47 0.22 0.30"],
            True,
            DoesNotRaise(),
        ),  # yolo annotation file with two lines - one box and one polygon
        pytest.param(
            ["0 0.5 0.5 0.2 0.4 0.95"],
            False,
            DoesNotRaise(),
            id="box-with-trailing-confidence",
        ),
        pytest.param(
            ["0 0.5 0.5 0.2 0.4 3"],
            False,
            DoesNotRaise(),
            id="box-with-trailing-tracker-id",
        ),
    ],
)
def test_with_mask(
    lines: list[str],
    expected_result: bool | None,
    exception: AbstractContextManager[object],
) -> None:
    """Detect polygon lines; a sixth box token is not a mask."""
    with exception:
        result = _with_seg_mask(lines=lines)
        assert result == expected_result


@pytest.mark.parametrize(
    ("lines", "resolution_wh", "with_masks", "expected_result", "exception"),
    [
        (
            [],
            (1000, 1000),
            False,
            Detections.empty(),
            DoesNotRaise(),
        ),  # empty yolo annotation file
        (
            ["0 0.5 0.5 0.2 0.2"],
            (1000, 1000),
            False,
            Detections(
                xyxy=np.array([[400, 400, 600, 600]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with single line with box
        (
            ["0 0.50 0.50 0.20 0.20", "1 0.11 0.47 0.22 0.30"],
            (1000, 1000),
            False,
            Detections(
                xyxy=np.array(
                    [[400, 400, 600, 600], [0, 320, 220, 620]], dtype=np.float32
                ),
                class_id=np.array([0, 1], dtype=int),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with two lines with box
        (
            ["0 0.5 0.5 0.2 0.2"],
            (1000, 1000),
            True,
            Detections(
                xyxy=np.array([[400, 400, 600, 600]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
                mask=np.array(
                    [
                        _mock_simple_mask(
                            resolution_wh=(1000, 1000), box=[400, 400, 600, 600]
                        )
                    ],
                    dtype=bool,
                ),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with single line with box in with_masks mode
        (
            ["0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6"],
            (1000, 1000),
            True,
            Detections(
                xyxy=np.array([[400, 400, 600, 600]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
                mask=np.array(
                    [
                        _mock_simple_mask(
                            resolution_wh=(1000, 1000), box=[400, 400, 600, 600]
                        )
                    ],
                    dtype=bool,
                ),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with single line with polygon
        (
            ["0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6", "1 0.11 0.47 0.22 0.30"],
            (1000, 1000),
            True,
            Detections(
                xyxy=np.array(
                    [[400, 400, 600, 600], [0, 320, 220, 620]], dtype=np.float32
                ),
                class_id=np.array([0, 1], dtype=int),
                mask=np.array(
                    [
                        _mock_simple_mask(
                            resolution_wh=(1000, 1000), box=[400, 400, 600, 600]
                        ),
                        _mock_simple_mask(
                            resolution_wh=(1000, 1000), box=[0, 320, 220, 620]
                        ),
                    ],
                    dtype=bool,
                ),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with two lines -
        # one box and one polygon in with_masks mode
        (
            ["0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6", "1 0.11 0.47 0.22 0.30"],
            (1000, 1000),
            False,
            Detections(
                xyxy=np.array(
                    [[400, 400, 600, 600], [0, 320, 220, 620]], dtype=np.float32
                ),
                class_id=np.array([0, 1], dtype=int),
            ),
            DoesNotRaise(),
        ),  # yolo annotation file with two lines - one box and one polygon
        (
            ["0 0.4056 0.4078 0.5967 0.4089 0.5978 0.6012 0.4067 0.5989"],
            (1000, 1000),
            True,
            Detections(
                xyxy=np.array([[405.6, 407.8, 597.8, 601.2]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
                mask=np.array(
                    [
                        _mock_simple_mask(
                            resolution_wh=(1000, 1000), box=[406, 408, 598, 601]
                        )
                    ],
                    dtype=bool,
                ),
            ),
            DoesNotRaise(),
        ),
    ],
)
def test_yolo_annotations_to_detections(
    lines: list[str],
    resolution_wh: tuple[int, int],
    with_masks: bool,
    expected_result: Detections | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = yolo_annotations_to_detections(
            lines=lines, resolution_wh=resolution_wh, with_masks=with_masks
        )
        assert expected_result is not None
        assert np.array_equal(result.xyxy, expected_result.xyxy)
        assert result.class_id is not None
        assert expected_result.class_id is not None
        assert np.array_equal(result.class_id, expected_result.class_id)
        if result.mask is not None or expected_result.mask is not None:
            assert isinstance(result.mask, np.ndarray)
            assert isinstance(expected_result.mask, np.ndarray)
            assert _arrays_almost_equal(result.mask, expected_result.mask)


class TestYoloAnnotationsToDetectionsClassId:
    """Tests for how ``yolo_annotations_to_detections`` reads the class id column."""

    @pytest.mark.parametrize(
        "class_token",
        [
            "2",
            "2.0",
            pytest.param("2.000000000000000000e+00", id="numpy-savetxt-default"),
        ],
    )
    def test_loads_whole_number_class_id(self, class_token: str) -> None:
        """Class ids written as whole numbers load as integers in any notation."""
        lines = [f"{class_token} 0.5 0.5 0.2 0.2"]

        result = yolo_annotations_to_detections(
            lines=lines, resolution_wh=(100, 100), with_masks=False
        )

        np.testing.assert_array_equal(result.class_id, np.array([2]))
        np.testing.assert_allclose(result.xyxy, [[40.0, 40.0, 60.0, 60.0]])

    @pytest.mark.parametrize(
        "class_token",
        [
            "2.5",
            "nan",
            "inf",
            "dog",
            pytest.param("2.0000000000000001", id="binary-rounding"),
            pytest.param("1e-400", id="binary-underflow"),
        ],
    )
    def test_rejects_class_id_is_not_whole_number(self, class_token: str) -> None:
        """Class ids that are not finite whole numbers raise ValueError."""
        lines = [f"{class_token} 0.5 0.5 0.2 0.2"]

        with pytest.raises(ValueError, match="class id"):
            yolo_annotations_to_detections(
                lines=lines, resolution_wh=(100, 100), with_masks=False
            )


class TestYoloAnnotationsToDetectionsMalformedLine:
    """Tests for YOLO lines that match no known annotation shape."""

    @pytest.mark.parametrize(
        "line",
        [
            pytest.param("0", id="class-only"),
            pytest.param("0 0.5", id="one-coordinate"),
            pytest.param("0 0.5 0.5", id="two-coordinates"),
            pytest.param("0 0.5 0.5 0.2", id="missing-height"),
            pytest.param("", id="blank"),
            pytest.param("   ", id="whitespace-only"),
        ],
    )
    def test_rejects_line_is_too_short(self, line: str) -> None:
        """Rejects a line with fewer than five tokens."""
        expected = re.escape(
            f"Invalid YOLO annotation line {line!r}; expected at least 5 tokens "
            f"(class id and four box values), got {len(line.split())}."
        )

        with pytest.raises(ValueError, match=expected):
            yolo_annotations_to_detections(
                lines=[line], resolution_wh=(100, 100), with_masks=False
            )

    @pytest.mark.parametrize(
        "coordinate_count",
        [
            pytest.param(4, id="axis-aligned-box"),
            pytest.param(5, id="too-few"),
            pytest.param(7, id="odd-count"),
            pytest.param(9, id="corners-with-confidence"),
            pytest.param(10, id="too-many"),
        ],
    )
    def test_rejects_obb_line_is_not_four_corners(self, coordinate_count: int) -> None:
        """Rejects an OBB line that is not a class id and four corner pairs."""
        line = " ".join(["0"] + ["0.5"] * coordinate_count)
        expected = re.escape(
            f"Invalid YOLO OBB annotation line {line!r}; expected 9 tokens "
            f"(class id and four corner pairs), got {coordinate_count + 1}."
        )

        with pytest.raises(ValueError, match=expected):
            yolo_annotations_to_detections(
                lines=[line], resolution_wh=(100, 100), with_masks=False, is_obb=True
            )

    def test_reports_short_line_rather_than_class_id(self) -> None:
        """Reports a short line that follows a valid one by quoting the short line."""
        valid_line = "0 0.5 0.5 0.2 0.2"
        short_line = "0 0.5 0.5 0.2"
        expected = re.escape(
            f"Invalid YOLO annotation line {short_line!r}; expected at least 5 "
            f"tokens (class id and four box values), got 4."
        )

        with pytest.raises(ValueError, match=expected):
            yolo_annotations_to_detections(
                lines=[valid_line, short_line],
                resolution_wh=(100, 100),
                with_masks=False,
            )


class TestYoloAnnotationsToDetectionsBoxExtent:
    """Tests for how ``yolo_annotations_to_detections`` reads box width and height."""

    @pytest.mark.parametrize(
        ("width_token", "height_token"),
        [
            pytest.param("-0.4", "0.4", id="negative-width"),
            pytest.param("0.4", "-0.4", id="negative-height"),
            pytest.param("-0.4", "-0.4", id="negative-both"),
            pytest.param("-1e-9", "0.4", id="tiny-negative-width"),
        ],
    )
    def test_rejects_negative_box_extent(
        self, width_token: str, height_token: str
    ) -> None:
        """A negative extent puts x_min past x_max, which the library never expects."""
        lines = [f"0 0.5 0.5 {width_token} {height_token}"]

        with pytest.raises(
            ValueError, match=r"Invalid box extent \(.*\) in YOLO annotation"
        ):
            yolo_annotations_to_detections(
                lines=lines, resolution_wh=(100, 100), with_masks=False
            )

    @pytest.mark.parametrize("token", ["nan", "inf", "-inf"])
    @pytest.mark.parametrize(
        "line_template",
        [
            pytest.param("0 {} 0.5 0.2 0.4", id="x-center"),
            pytest.param("0 0.5 {} 0.2 0.4", id="y-center"),
            pytest.param("0 0.5 0.5 {} 0.4", id="width"),
            pytest.param("0 0.5 0.5 0.2 {}", id="height"),
        ],
    )
    def test_rejects_non_finite_box_value(self, line_template: str, token: str) -> None:
        """A nan or infinite center, width or height is rejected as not finite."""
        lines = [line_template.format(token)]
        expected = (
            rf"Invalid box \(.*'{re.escape(token)}'.*\) in YOLO annotation; "
            r"expected a finite center, width and height\."
        )

        with pytest.raises(ValueError, match=expected):
            yolo_annotations_to_detections(
                lines=lines, resolution_wh=(100, 100), with_masks=False
            )

    @pytest.mark.parametrize(
        ("line", "with_masks", "is_obb"),
        [
            pytest.param(
                "0 0.5 0.5 -0.4 0.4 0.9", False, False, id="box-with-confidence"
            ),
            pytest.param("0 0.5 0.5 -0.4 0.4", True, False, id="box-with-masks"),
        ],
    )
    def test_rejects_negative_extent_on_every_box_line_shape(
        self, line: str, with_masks: bool, is_obb: bool
    ) -> None:
        """The guard also covers confidence-suffixed and masked boxes."""
        with pytest.raises(ValueError, match="Invalid box extent"):
            yolo_annotations_to_detections(
                lines=[line],
                resolution_wh=(100, 100),
                with_masks=with_masks,
                is_obb=is_obb,
            )

    @pytest.mark.parametrize(
        ("width_token", "height_token", "expected_xyxy"),
        [
            pytest.param("0.0", "0.4", [50.0, 30.0, 50.0, 70.0], id="zero-width"),
            pytest.param("0.4", "0.0", [30.0, 50.0, 70.0, 50.0], id="zero-height"),
            pytest.param(
                "-0.0", "0.4", [50.0, 30.0, 50.0, 70.0], id="negative-zero-width"
            ),
            pytest.param(
                "0.4", "-0.0", [30.0, 50.0, 70.0, 50.0], id="negative-zero-height"
            ),
        ],
    )
    def test_loads_zero_box_extent(
        self, width_token: str, height_token: str, expected_xyxy: list[float]
    ) -> None:
        """A zero extent, written ``-0.0`` or ``0.0``, is ordered and keeps loading."""
        lines = [f"0 0.5 0.5 {width_token} {height_token}"]

        result = yolo_annotations_to_detections(
            lines=lines, resolution_wh=(100, 100), with_masks=False
        )

        np.testing.assert_allclose(result.xyxy, [expected_xyxy], atol=1e-4)


class TestYoloAnnotationsToDetectionsTrailingToken:
    """Tests for YOLO box and polygon lines carrying a confidence or tracker id."""

    @pytest.mark.parametrize(
        "extra_token",
        [
            "0.95",
            "3",
            pytest.param("9.500000000000000000e-01", id="numpy-savetxt-confidence"),
        ],
    )
    def test_loads_box_has_trailing_token(self, extra_token: str) -> None:
        """A sixth token is ignored so Ultralytics save_txt labels load as boxes."""
        lines = [f"0 0.5 0.5 0.2 0.4 {extra_token}"]

        result = yolo_annotations_to_detections(
            lines=lines, resolution_wh=(100, 80), with_masks=False
        )

        np.testing.assert_array_equal(result.class_id, np.array([0]))
        np.testing.assert_allclose(result.xyxy, [[40.0, 24.0, 60.0, 56.0]])
        assert result.mask is None

    def test_rejects_nonnumeric_trailing_token(self) -> None:
        """Reject malformed trailing fields instead of accepting corrupt labels."""
        lines = ["0 0.5 0.5 0.2 0.4 garbage"]

        with pytest.raises(ValueError, match="garbage"):
            yolo_annotations_to_detections(
                lines=lines, resolution_wh=(100, 80), with_masks=False
            )

    @pytest.mark.parametrize(
        "suffix",
        [
            # Seven tokens remain a polygon: class id plus three xy pairs.
            pytest.param("", id="no-trailing-token"),
            pytest.param(" 0.87", id="confidence"),
            pytest.param(" 3", id="tracker-id"),
        ],
    )
    def test_loads_three_point_polygon_as_mask(self, suffix: str) -> None:
        """A saved confidence or track id does not change polygon geometry."""
        lines = [f"1 0.1 0.1 0.9 0.1 0.5 0.9{suffix}"]

        result = yolo_annotations_to_detections(
            lines=lines, resolution_wh=(10, 10), with_masks=True
        )

        np.testing.assert_array_equal(result.class_id, np.array([1]))
        np.testing.assert_allclose(result.xyxy, [[1.0, 1.0, 9.0, 9.0]])
        assert isinstance(result.mask, np.ndarray)
        assert result.mask.shape == (1, 10, 10)
        assert bool(result.mask[0, 5, 5])

    def test_rejects_nonnumeric_trailing_token_after_polygon(self) -> None:
        """Guard that the token dropped from a polygon line is parsed, not discarded."""
        lines = ["1 0.1 0.1 0.9 0.1 0.5 0.9 garbage"]

        with pytest.raises(ValueError, match="garbage"):
            yolo_annotations_to_detections(
                lines=lines, resolution_wh=(10, 10), with_masks=True
            )


def test_from_yolo_loads_segmentation_saved_with_confidence(tmp_path: Path) -> None:
    """Dataset import accepts an Ultralytics polygon with saved confidence."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (10, 10)).save(images_dir / "test.png")
    (labels_dir / "test.txt").write_text("1 0.1 0.1 0.9 0.1 0.5 0.9 0.87\n")
    (tmp_path / "data.yaml").write_text("names: ['cat', 'dog']\n")

    dataset = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
    )
    _, _, detections = dataset[0]

    np.testing.assert_array_equal(detections.class_id, np.array([1]))
    np.testing.assert_allclose(detections.xyxy, [[1.0, 1.0, 9.0, 9.0]])
    assert isinstance(detections.mask, np.ndarray)
    assert bool(detections.mask[0, 5, 5])


def test_from_yolo_loads_labels_saved_with_ultralytics_save_conf(
    tmp_path: Path,
) -> None:
    """Label files written by Ultralytics ``save_txt(..., save_conf=True)`` load."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 80)).save(images_dir / "test.png")
    (labels_dir / "test.txt").write_text("1 0.5 0.5 0.2 0.4 0.87\n")
    (tmp_path / "data.yaml").write_text("names: ['cat', 'dog']\n")

    dataset = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
    )
    _, _, detections = dataset[0]

    np.testing.assert_array_equal(detections.class_id, np.array([1]))
    np.testing.assert_allclose(detections.xyxy, [[40.0, 24.0, 60.0, 56.0]])
    assert detections.mask is None


def test_from_yolo_loads_labels_saved_with_numpy_savetxt(tmp_path: Path) -> None:
    """Label files written by ``np.savetxt``, floats in every column, load."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 80)).save(images_dir / "test.png")
    np.savetxt(labels_dir / "test.txt", np.array([[1, 0.5, 0.5, 0.2, 0.4]]))
    (tmp_path / "data.yaml").write_text("names: ['cat', 'dog']\n")

    dataset = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
    )
    _, _, detections = dataset[0]

    np.testing.assert_array_equal(detections.class_id, np.array([1]))
    np.testing.assert_allclose(detections.xyxy, [[40.0, 24.0, 60.0, 56.0]])


def _write_yolo_dataset(
    root: Path, label: str, data_yaml: str = "names: ['cat', 'dog']\n"
) -> tuple[str, str, str]:
    """Write a one-image YOLO dataset and return the paths `from_yolo` takes."""
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 80)).save(images_dir / "test.png")
    (labels_dir / "test.txt").write_text(label)
    (root / "data.yaml").write_text(data_yaml)
    return str(images_dir), str(labels_dir), str(root / "data.yaml")


class TestFromYoloClassNames:
    """Tests that ``DetectionDataset.from_yolo`` maps class ids to declared names."""

    def test_annotation_only_export_retains_sparse_class_ids(
        self, tmp_path: Path
    ) -> None:
        """Annotation-only export remains compatible with the source YAML."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)

        dataset.as_yolo(annotations_directory_path=paths[1])
        reloaded = DetectionDataset.from_yolo(*paths)

        class_ids = reloaded[0][2].class_id
        assert class_ids is not None
        assert reloaded.classes[class_ids[0]] == "dog"

    @pytest.mark.parametrize(
        ("data_yaml", "class_id", "match"),
        [
            # Keys resolving to one class ID are ambiguous, however spelled.
            pytest.param(
                "names:\n  1: cat\n  '1': dog\n",
                1,
                r"duplicate.*class.*1",
                id="int-and-digit-string",
            ),
            pytest.param(
                "names:\n  1: cat\n  1: dog\n",
                1,
                r"duplicate.*class.*1",
                id="repeated-block-key",
            ),
            pytest.param(
                "names: {1: cat, 1: dog}\n",
                1,
                r"duplicate.*class.*1",
                id="repeated-flow-key",
            ),
            pytest.param(
                "names:\n  1: cat\n  01: dog\n",
                1,
                r"duplicate.*class.*1",
                id="octal-equal-key",
            ),
            pytest.param(
                "names:\n  1: cat\n  1.0: dog\n",
                1,
                r"duplicate.*class.*1",
                id="float-equal-key",
            ),
            # Duplicate class IDs in inherited mappings are rejected too.
            pytest.param(
                "base: &base {1: cat, 1: dog}\nnames: {<<: *base}\n",
                1,
                r"duplicate.*class.*1",
                id="names-merge",
            ),
            pytest.param(
                "base: &base {names: {1: cat, 1: dog}}\n<<: *base\n",
                1,
                r"duplicate.*class.*1",
                id="root-merge",
            ),
            pytest.param(
                "names: [cat]\nnames: [dog]\n",
                0,
                r"duplicate key 'names'",
                id="repeated-names-field",
            ),
        ],
    )
    def test_rejects_ambiguous_data_yaml(
        self, tmp_path: Path, data_yaml: str, class_id: int, match: str
    ) -> None:
        """A data.yaml with repeated class IDs or `names` field is rejected."""
        paths = _write_yolo_dataset(
            tmp_path, f"{class_id} 0.5 0.5 0.2 0.4\n", data_yaml
        )

        with pytest.raises(ValueError, match=match):
            DetectionDataset.from_yolo(*paths)

    def test_merge_key_override_is_not_duplicate(self, tmp_path: Path) -> None:
        """A YAML merge key may be overridden by an explicit `names` entry."""
        paths = _write_yolo_dataset(
            tmp_path,
            "2 0.5 0.5 0.2 0.4\n",
            "base: &base {1: cat, 2: dog}\nnames:\n  <<: *base\n  2: bird\n",
        )

        dataset = DetectionDataset.from_yolo(*paths)

        assert dataset.classes == ["cat", "bird"]

    def test_root_names_override_ignores_shadowed_mapping(self, tmp_path: Path) -> None:
        """An explicit names mapping overrides an unused inherited mapping."""
        paths = _write_yolo_dataset(
            tmp_path,
            "1 0.5 0.5 0.2 0.4\n",
            "base: &base {names: {1: cat, 1: dog}}\n<<: *base\nnames: {1: bird}\n",
        )

        dataset = DetectionDataset.from_yolo(*paths)

        assert dataset.classes == ["bird"]

    def test_split_preserves_sparse_mapping(self, tmp_path: Path) -> None:
        """A split can export labels against the original class mapping."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)
        subset, _ = dataset.split(split_ratio=1, shuffle=False)

        subset.as_yolo(annotations_directory_path=paths[1])

        assert Path(paths[1], "test.txt").read_text().split()[0] == "2"

    def test_new_yaml_uses_normalized_ids(self, tmp_path: Path) -> None:
        """Exporting a new YAML writes IDs aligned with its names list."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)
        new_yaml = str(tmp_path / "new.yaml")

        dataset.as_yolo(annotations_directory_path=paths[1], data_yaml_path=new_yaml)
        reloaded = DetectionDataset.from_yolo(paths[0], paths[1], new_yaml)

        class_ids = reloaded[0][2].class_id
        assert class_ids is not None
        assert reloaded.classes[class_ids[0]] == "dog"

    def test_yaml_only_export_retains_sparse_class_ids(self, tmp_path: Path) -> None:
        """A YAML-only export stays compatible with existing sparse-ID labels."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  0: cat\n  2: dog\n  3: bird\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)

        dataset.as_yolo(data_yaml_path=paths[2])
        reloaded = DetectionDataset.from_yolo(*paths)

        class_ids = reloaded[0][2].class_id
        assert class_ids is not None
        assert reloaded.classes[class_ids[0]] == "dog"

    def test_direct_writer_retains_sparse_class_ids(self, tmp_path: Path) -> None:
        """The direct annotation writer remains compatible with the source YAML."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)

        save_yolo_annotations(dataset, paths[1])
        reloaded = DetectionDataset.from_yolo(*paths)

        class_ids = reloaded[0][2].class_id
        assert class_ids is not None
        assert reloaded.classes[class_ids[0]] == "dog"

    def test_changed_classes_require_new_yaml(self, tmp_path: Path) -> None:
        """Changed class names cannot silently reuse the original YAML mapping."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)
        dataset.classes.reverse()

        with pytest.raises(ValueError, match=r"classes changed.*data\.yaml"):
            dataset.as_yolo(annotations_directory_path=paths[1])

    def test_changed_source_yaml_requires_new_yaml(self, tmp_path: Path) -> None:
        """An externally changed source mapping is not silently reused."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)
        Path(paths[2]).write_text("names: [cat, dog]\n")

        with pytest.raises(ValueError, match="mapping changed"):
            dataset.as_yolo(annotations_directory_path=paths[1])

    def test_invalid_changed_id_fails_before_export(self, tmp_path: Path) -> None:
        """Negative class IDs cannot wrap around the stored source mapping."""
        paths = _write_yolo_dataset(
            tmp_path, "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        dataset = DetectionDataset.from_yolo(*paths)
        class_ids = dataset.annotations[dataset.image_paths[0]].class_id
        assert class_ids is not None
        class_ids[0] = -1

        with pytest.raises(ValueError, match="Invalid class ids"):
            dataset.as_yolo(annotations_directory_path=paths[1])

        assert Path(paths[1], "test.txt").read_text().startswith("2 ")

    def test_incompatible_merged_mappings_require_yaml(self, tmp_path: Path) -> None:
        """Merged datasets with different source IDs need a new class mapping."""
        (tmp_path / "first").mkdir()
        (tmp_path / "second").mkdir()
        paths = _write_yolo_dataset(
            tmp_path / "first", "2 0.5 0.5 0.2 0.4\n", "names:\n  1: cat\n  2: dog\n"
        )
        other = _write_yolo_dataset(
            tmp_path / "second", "1 0.5 0.5 0.2 0.4\n", "names: [cat, dog]\n"
        )
        merged = DetectionDataset.merge(
            [DetectionDataset.from_yolo(*paths), DetectionDataset.from_yolo(*other)]
        )

        with pytest.raises(ValueError, match="mappings differ"):
            merged.as_yolo(annotations_directory_path=str(tmp_path / "out"))

    @pytest.mark.parametrize(
        ("data_yaml", "label", "expected_names"),
        [
            pytest.param(
                "names: ['cat', 'dog']\n",
                "1 0.5 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n",
                ["dog", "cat"],
                id="list",
            ),
            pytest.param(
                "names:\n  0: cat\n  1: dog\n",
                "1 0.5 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n",
                ["dog", "cat"],
                id="contiguous-dict",
            ),
            pytest.param(
                "names:\n  1: cat\n  2: dog\n",
                "1 0.5 0.5 0.2 0.4\n2 0.5 0.5 0.2 0.4\n",
                ["cat", "dog"],
                id="one-indexed-dict",
            ),
            pytest.param(
                "names:\n  0: background\n  2: car\n  10: traffic_light\n",
                "2 0.5 0.5 0.2 0.4\n10 0.5 0.5 0.2 0.4\n0 0.5 0.5 0.2 0.4\n",
                ["car", "traffic_light", "background"],
                id="dict-with-gaps",
            ),
        ],
    )
    def test_class_id_resolves_to_its_declared_name(
        self, tmp_path: Path, data_yaml: str, label: str, expected_names: list[str]
    ) -> None:
        """Each label's class id indexes the name data.yaml declares for that id."""
        paths = _write_yolo_dataset(tmp_path, label=label, data_yaml=data_yaml)

        dataset = DetectionDataset.from_yolo(*paths)

        _, _, detections = dataset[0]
        assert detections.class_id is not None
        names = [dataset.classes[class_id] for class_id in detections.class_id]
        assert names == expected_names

    @pytest.mark.parametrize(
        ("data_yaml", "label", "unknown_id"),
        [
            pytest.param(
                "names: ['cat', 'dog']\n", "2 0.5 0.5 0.2 0.4\n", 2, id="list"
            ),
            pytest.param(
                "names:\n  1: cat\n  2: dog\n", "0 0.5 0.5 0.2 0.4\n", 0, id="dict-gap"
            ),
            pytest.param(
                "names:\n  1: cat\n  2: dog\n",
                "3 0.5 0.5 0.2 0.4\n",
                3,
                id="dict-past-last-key",
            ),
            pytest.param(
                "names: ['cat', 'dog']\n", "-1 0.5 0.5 0.2 0.4\n", -1, id="negative"
            ),
        ],
    )
    def test_raises_for_class_id_not_in_names(
        self, tmp_path: Path, data_yaml: str, label: str, unknown_id: int
    ) -> None:
        """A label whose class id data.yaml does not declare fails, naming its file."""
        paths = _write_yolo_dataset(tmp_path, label=label, data_yaml=data_yaml)
        label_path = tmp_path / "labels" / "test.txt"
        expected = (
            re.escape(f"Invalid YOLO annotation file '{label_path}': ")
            + f".*class id {unknown_id} .*not declared"
        )

        with pytest.raises(ValueError, match=expected):
            DetectionDataset.from_yolo(*paths)


class TestFromYoloLabelLines:
    """Tests for how ``DetectionDataset.from_yolo`` reads the lines of a label file."""

    @pytest.mark.parametrize("compact_masks", [False, True])
    @pytest.mark.parametrize(
        ("valid_line", "invalid_line", "is_obb", "line_error"),
        [
            pytest.param(
                "0 0.5 0.5 0.2 0.4",
                "1 0.5 0.5 0.2",
                False,
                "Invalid YOLO annotation line '1 0.5 0.5 0.2'; expected at least 5 "
                "tokens (class id and four box values), got 4.",
                id="box-missing-height",
            ),
            pytest.param(
                "0 0.1 0.2 0.6 0.2 0.3 0.7",
                "1 0.5 0.5 0.2",
                False,
                "Invalid YOLO annotation line '1 0.5 0.5 0.2'; expected at least 5 "
                "tokens (class id and four box values), got 4.",
                id="polygon-file-box-missing-height",
            ),
            pytest.param(
                "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9",
                "1 0.5 0.5 0.2 0.4",
                True,
                "Invalid YOLO OBB annotation line '1 0.5 0.5 0.2 0.4'; expected 9 "
                "tokens (class id and four corner pairs), got 5.",
                id="obb-axis-aligned-box",
            ),
        ],
    )
    def test_names_file_and_invalid_line(
        self,
        tmp_path: Path,
        valid_line: str,
        invalid_line: str,
        is_obb: bool,
        line_error: str,
        compact_masks: bool,
    ) -> None:
        """An invalid line between valid ones is reported with its file and its text."""
        paths = _write_yolo_dataset(
            tmp_path, label=f"{valid_line}\n{invalid_line}\n{valid_line}\n"
        )
        label_path = tmp_path / "labels" / "test.txt"
        expected = re.escape(
            f"Invalid YOLO annotation file '{label_path}': {line_error}"
        )

        with pytest.raises(ValueError, match=expected):
            DetectionDataset.from_yolo(
                *paths, is_obb=is_obb, compact_masks=compact_masks
            )

    def test_skips_trailing_blank_and_whitespace_only_lines(
        self, tmp_path: Path
    ) -> None:
        """A label file ending in blank and whitespace-only lines loads its box."""
        paths = _write_yolo_dataset(tmp_path, label="0 0.5 0.5 0.2 0.4\n\n   \n\t\n")

        dataset = DetectionDataset.from_yolo(*paths)

        _, _, detections = dataset[0]
        np.testing.assert_array_equal(detections.class_id, np.array([0]))
        np.testing.assert_allclose(detections.xyxy, [[40.0, 24.0, 60.0, 56.0]])


def _write_pose_dataset(
    root: Path, label: str, kpt_shape: str = "[2, 3]"
) -> tuple[str, str, str]:
    """Write a one-image pose dataset and return the paths `from_yolo` takes."""
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir()
    Image.new("RGB", (100, 80)).save(images_dir / "test.png")
    (labels_dir / "test.txt").write_text(label)
    (root / "data.yaml").write_text(f"names: ['person']\nkpt_shape: {kpt_shape}\n")
    return str(images_dir), str(labels_dir), str(root / "data.yaml")


class TestFromYoloObbPredictions:
    """Read four corners without treating prediction fields as vertices."""

    @pytest.mark.parametrize(
        "suffix",
        [
            pytest.param("", id="plain"),
            pytest.param(" 0.91", id="confidence"),
            pytest.param(" 12", id="track-id"),
            pytest.param(" 0.91 12", id="confidence-and-track-id"),
        ],
    )
    def test_keeps_corners_and_class_order(self, tmp_path: Path, suffix: str) -> None:
        """Preserve rotated corners and their envelopes across mixed row lengths."""
        paths = _write_yolo_dataset(
            tmp_path,
            label=(
                f"1 0.5 0.1 0.9 0.5 0.5 0.9 0.1 0.5{suffix}\n"
                "0 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6\n"
            ),
            data_yaml="names: [cat, dog]\nkpt_shape: [2, 2]\n",
        )

        dataset = DetectionDataset.from_yolo(*paths, is_obb=True, obb_predictions=True)

        detections = dataset[0][2]
        np.testing.assert_array_equal(detections.class_id, [1, 0])
        np.testing.assert_allclose(detections.xyxy, [[10, 8, 90, 72], [10, 16, 40, 48]])
        np.testing.assert_allclose(
            np.asarray(detections.data[ORIENTED_BOX_COORDINATES]),
            [
                [[50, 8], [90, 40], [50, 72], [10, 40]],
                [[10, 16], [40, 16], [40, 48], [10, 48]],
            ],
        )
        assert detections.mask is None
        assert detections.confidence is None
        assert detections.tracker_id is None

    def test_keeps_class_positions_with_unused_wide_ids(self, tmp_path: Path) -> None:
        """Keep class positions when unused declarations exceed integer limits."""
        wide_id = int(np.iinfo(int).max) + 1
        paths = _write_yolo_dataset(
            tmp_path,
            label="0 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6 0.91",
            data_yaml=f"names: {{{-wide_id - 1}: before, 0: cat, {wide_id}: after}}\n",
        )

        dataset = DetectionDataset.from_yolo(*paths, is_obb=True, obb_predictions=True)

        assert dataset.classes == ["before", "cat", "after"]
        np.testing.assert_array_equal(dataset[0][2].class_id, [1])

    @pytest.mark.parametrize(
        "tail",
        [
            pytest.param("", id="missing-corner-value"),
            pytest.param("0.5 0.9 12 3", id="too-many-fields"),
            pytest.param("0.5 bad", id="nonnumeric"),
            pytest.param("0.5 nan", id="nonfinite-confidence"),
            pytest.param("0.5 0.9 inf", id="nonfinite-track-id"),
            pytest.param("nan 0.9", id="nonfinite-corner"),
        ],
    )
    def test_reports_invalid_file(self, tmp_path: Path, tail: str) -> None:
        """An invalid prediction must identify the offending label file."""
        paths = _write_yolo_dataset(
            tmp_path, label=f"0 0.5 0.1 0.9 0.5 0.5 0.9 0.1 {tail}"
        )

        with pytest.raises(ValueError, match=r"test\.txt"):
            DetectionDataset.from_yolo(*paths, is_obb=True, obb_predictions=True)

    def test_reports_oversized_class_id(self, tmp_path: Path) -> None:
        """Report the source file even when the class id overflows a NumPy integer."""
        paths = _write_yolo_dataset(
            tmp_path, label="1e20 0.1 0.2 0.4 0.2 0.4 0.6 0.1 0.6 0.91"
        )

        with pytest.raises(ValueError, match=r"test\.txt.*class id"):
            load_yolo_annotations(*paths, is_obb=True, obb_predictions=True)

    def test_requires_obb_mode(self, tmp_path: Path) -> None:
        """Never truncate polygons outside explicit OBB mode."""
        paths = _write_yolo_dataset(tmp_path, label="")

        with pytest.raises(ValueError, match="is_obb"):
            DetectionDataset.from_yolo(*paths, obb_predictions=True)

    @pytest.mark.parametrize("suffix", ["0.91", "0.91 12"])
    def test_labels_stay_strict(self, tmp_path: Path, suffix: str) -> None:
        """Standard OBB annotations still require exactly nine tokens."""
        paths = _write_yolo_dataset(
            tmp_path, label=f"0 0.5 0.1 0.9 0.5 0.5 0.9 0.1 0.5 {suffix}"
        )

        with pytest.raises(ValueError, match="expected 9 tokens"):
            DetectionDataset.from_yolo(*paths, is_obb=True)


class TestFromYoloPoseLabels:
    @pytest.mark.parametrize(
        ("kpt_shape", "keypoints"),
        [
            pytest.param("[2, 3]", "0.45 0.3 2 0.55 0.6 0", id="xy-visibility"),
            pytest.param("[2, 2]", "0.45 0.3 0.55 0.6", id="xy-only"),
            pytest.param("[2.0, 3]", "0.45 0.3 2 0.55 0.6 0", id="whole-number-floats"),
        ],
    )
    def test_reads_box_and_skips_keypoints(
        self, tmp_path: Path, kpt_shape: str, keypoints: str
    ) -> None:
        """Pose labels load as their boxes, with no mask built from keypoints."""
        paths = _write_pose_dataset(
            tmp_path,
            label=f"0 0.5 0.5 0.2 0.4 {keypoints}\n0 0.25 0.25 0.1 0.1 {keypoints}\n",
            kpt_shape=kpt_shape,
        )

        dataset = DetectionDataset.from_yolo(*paths)

        _, _, detections = dataset[0]
        np.testing.assert_allclose(
            detections.xyxy, [[40.0, 24.0, 60.0, 56.0], [20.0, 16.0, 30.0, 24.0]]
        )
        assert detections.mask is None

    @pytest.mark.parametrize(
        "suffix",
        [
            pytest.param("", id="plain"),
            pytest.param(" 0.89", id="confidence"),
            pytest.param(" 11", id="track-id"),
            pytest.param(" 0.89 11", id="confidence-and-track-id"),
        ],
    )
    def test_prediction_box(self, tmp_path: Path, suffix: str) -> None:
        """Read the box before the joints and optional save_txt fields."""
        paths = _write_pose_dataset(
            tmp_path, label=f"0 0.5 0.5 0.2 0.4 0.1 0.2 0.7 0.8 0.9 0.6{suffix}\n"
        )

        detections = DetectionDataset.from_yolo(*paths, pose_predictions=True)[0][2]

        np.testing.assert_allclose(detections.xyxy, [[40, 24, 60, 56]])
        np.testing.assert_array_equal(detections.class_id, [0])
        assert detections.mask is None
        assert detections.confidence is None
        assert detections.tracker_id is None
        assert set(detections.data) == {CLASS_NAME_DATA_FIELD}
        np.testing.assert_array_equal(
            detections.data[CLASS_NAME_DATA_FIELD], ["person"]
        )

    @pytest.mark.parametrize(
        ("load", "expected_box", "has_mask"),
        [
            pytest.param(
                DetectionDataset.from_yolo, [10, 16, 80, 72], True, id="default-polygon"
            ),
            pytest.param(
                partial(DetectionDataset.from_yolo, pose_predictions=True),
                [40, 24, 60, 56],
                False,
                id="prediction-box",
            ),
        ],
    )
    def test_prediction_or_polygon(
        self,
        tmp_path: Path,
        load: Callable[[str, str, str], DetectionDataset],
        expected_box: list[int],
        has_mask: bool,
    ) -> None:
        """Check how the selected import mode interprets an ambiguous polygon row."""
        paths = _write_pose_dataset(
            tmp_path,
            label="0 0.5 0.5 0.2 0.4 0.1 0.2 0.8 0.9 0.75\n",
            kpt_shape="[2, 2]",
        )

        detections = load(*paths)[0][2]

        np.testing.assert_allclose(detections.xyxy, [expected_box])
        assert (detections.mask is not None) == has_mask

    @pytest.mark.parametrize(
        "suffix",
        [
            pytest.param("", id="no-joints"),
            pytest.param("0.1 0.2 0.3 0.4 0.5 0.6 nan", id="nonfinite"),
            pytest.param("1 2 3 4 5 6 7 8 9", id="too-many-fields"),
        ],
    )
    def test_invalid_prediction(self, tmp_path: Path, suffix: str) -> None:
        """A bad prediction must name the file instead of turning into a mask."""
        paths = _write_pose_dataset(tmp_path, label=f"0 0.5 0.5 0.2 0.4 {suffix}\n")

        with pytest.raises(ValueError, match=r"test\.txt"):
            DetectionDataset.from_yolo(*paths, pose_predictions=True)

    @pytest.mark.parametrize(
        ("is_obb", "message"),
        [
            pytest.param(True, "is_obb", id="obb"),
            pytest.param(False, "kpt_shape", id="no-schema"),
        ],
    )
    def test_prediction_requires_pose_schema(
        self, tmp_path: Path, is_obb: bool, message: str
    ) -> None:
        """Prediction mode needs a declared skeleton and axis-aligned boxes."""
        paths = _write_pose_dataset(tmp_path, label="")
        if not is_obb:
            Path(paths[2]).write_text("names: [person]\n")

        with pytest.raises(ValueError, match=message):
            DetectionDataset.from_yolo(*paths, pose_predictions=True, is_obb=is_obb)

    def test_forced_masks_cover_box_not_keypoints(self, tmp_path: Path) -> None:
        """With `force_masks`, a pose label gets the same mask as its box alone."""
        box_paths = _write_pose_dataset(tmp_path / "box", label="0 0.5 0.5 0.2 0.4\n")
        box_dataset = DetectionDataset.from_yolo(*box_paths, force_masks=True)
        pose_paths = _write_pose_dataset(
            tmp_path / "pose", label="0 0.5 0.5 0.2 0.4 0.05 0.05 2 0.95 0.95 2\n"
        )

        dataset = DetectionDataset.from_yolo(*pose_paths, force_masks=True)

        np.testing.assert_array_equal(dataset[0][2].mask, box_dataset[0][2].mask)

    def test_reads_rows_of_other_lengths_as_before(self, tmp_path: Path) -> None:
        """Only pose-length rows drop keypoints; boxes and polygons load as before."""
        paths = _write_pose_dataset(
            tmp_path,
            label=(
                "0 0.5 0.5 0.2 0.4 0.45 0.3 2 0.55 0.6 0\n"
                "0 0.5 0.5 0.2 0.4\n"
                "0 0.1 0.1 0.9 0.1 0.5 0.9\n"
            ),
        )

        dataset = DetectionDataset.from_yolo(*paths)

        np.testing.assert_allclose(
            dataset[0][2].xyxy,
            [
                [40.0, 24.0, 60.0, 56.0],
                [40.0, 24.0, 60.0, 56.0],
                [10.0, 8.0, 90.0, 72.0],
            ],
        )

    def test_reads_polygon_of_pose_length_as_box(self, tmp_path: Path) -> None:
        """A triangle as long as a `[1, 2]` pose row is read as a box, with no mask."""
        paths = _write_pose_dataset(
            tmp_path, label="0 0.5 0.5 0.2 0.4 0.1 0.9\n", kpt_shape="[1, 2]"
        )

        dataset = DetectionDataset.from_yolo(*paths)

        _, _, detections = dataset[0]
        np.testing.assert_allclose(detections.xyxy, [[40.0, 24.0, 60.0, 56.0]])
        assert detections.mask is None

    def test_obb_rows_keep_their_corners(self, tmp_path: Path) -> None:
        """An OBB row as long as a `[2, 2]` pose row keeps all four corners."""
        paths = _write_pose_dataset(
            tmp_path,
            label="0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n",
            kpt_shape="[2, 2]",
        )

        dataset = DetectionDataset.from_yolo(*paths, is_obb=True)

        corners = np.asarray(
            dataset[0][2].data[ORIENTED_BOX_COORDINATES], dtype=np.float64
        )
        assert corners.shape == (1, 4, 2)
        np.testing.assert_allclose(
            corners, [[[10.0, 8.0], [90.0, 8.0], [90.0, 72.0], [10.0, 72.0]]]
        )

    @pytest.mark.parametrize(
        "kpt_shape",
        ["[17]", "[17, 4]", "[0, 3]", "[17.5, 3]", "[true, 3]", "[17, 3, 1]", "null"],
    )
    @pytest.mark.parametrize(
        "is_obb",
        [pytest.param(False, id="boxes"), pytest.param(True, id="obb")],
    )
    def test_raises_on_invalid_kpt_shape(
        self, tmp_path: Path, kpt_shape: str, is_obb: bool
    ) -> None:
        """A `kpt_shape` other than `[K, 2]` or `[K, 3]` is rejected."""
        paths = _write_pose_dataset(
            tmp_path, label="0 0.5 0.5 0.2 0.4\n", kpt_shape=kpt_shape
        )

        with pytest.raises(ValueError, match="kpt_shape"):
            DetectionDataset.from_yolo(*paths, is_obb=is_obb)


@pytest.mark.parametrize(
    ("image_name", "expected_result", "exception"),
    [
        ("image.png", "image.txt", DoesNotRaise()),  # simple png image
        ("image.jpeg", "image.txt", DoesNotRaise()),  # simple jpeg image
        ("image.jpg", "image.txt", DoesNotRaise()),  # simple jpg image
        (
            "image.000.jpg",
            "image.000.txt",
            DoesNotRaise(),
        ),  # jpg image with multiple dots in name
    ],
)
def test_image_name_to_annotation_name(
    image_name: str,
    expected_result: str | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = _image_name_to_annotation_name(image_name=image_name)
        assert result == expected_result


@pytest.mark.parametrize(
    ("yaml_text", "expected_names", "exception"),
    [
        (
            "names:\n  '0': background\n  '1': person\n"
            "  '2': car\n  '10': traffic_light\n",
            ["background", "person", "car", "traffic_light"],
            DoesNotRaise(),
        ),  # quoted string numeric keys sort by integer value, not lexicographically
        (
            "names:\n  0: background\n  2: car\n  10: traffic_light\n",
            ["background", "car", "traffic_light"],
            DoesNotRaise(),
        ),  # native int keys (most common YOLO format from Ultralytics/Roboflow)
        (
            "names:\n  cat: 0\n  dog: 1\n",
            ["0", "1"],
            DoesNotRaise(),
        ),  # non-numeric string keys fall back to lexicographic sort
        (
            "names: {}\n",
            [],
            DoesNotRaise(),
        ),  # empty names dict returns empty list
        (
            "names:\n  '--1': ignore\n  '0': person\n",
            None,
            pytest.raises(ValueError, match="mix"),
        ),  # mixed numeric/non-numeric keys raise ValueError
    ],
)
def test_extract_class_names_sorts_numeric_string_keys(
    tmp_path: Path,
    yaml_text: str,
    expected_names: list[str] | None,
    exception: AbstractContextManager[object],
) -> None:
    """_extract_class_names returns class names sorted by class index."""
    data_yaml_path = tmp_path / "data.yaml"
    data_yaml_path.write_text(yaml_text, encoding="utf-8")
    with exception:
        assert _extract_class_names(file_path=str(data_yaml_path)) == expected_names


@pytest.mark.parametrize(
    ("xyxy", "class_id", "image_shape", "polygon", "expected_result", "exception"),
    [
        (
            np.array([100, 100, 200, 200], dtype=np.float32),
            1,
            (1000, 1000, 3),
            None,
            "1 0.15000 0.15000 0.10000 0.10000",
            DoesNotRaise(),
        ),  # square bounding box on square image
        (
            np.array([100, 100, 200, 200], dtype=np.float32),
            1,
            (800, 1000, 3),
            None,
            "1 0.15000 0.18750 0.10000 0.12500",
            DoesNotRaise(),
        ),  # square bounding box on horizontal image
        (
            np.array([100, 100, 200, 200], dtype=np.float32),
            1,
            (1000, 800, 3),
            None,
            "1 0.18750 0.15000 0.12500 0.10000",
            DoesNotRaise(),
        ),  # square bounding box on vertical image
        (
            np.array([100, 200, 200, 400], dtype=np.float32),
            1,
            (1000, 1000, 3),
            None,
            "1 0.15000 0.30000 0.10000 0.20000",
            DoesNotRaise(),
        ),  # horizontal bounding box on square image
        (
            np.array([200, 100, 400, 200], dtype=np.float32),
            1,
            (1000, 1000, 3),
            None,
            "1 0.30000 0.15000 0.20000 0.10000",
            DoesNotRaise(),
        ),  # vertical bounding box on square image
        (
            np.array([100, 100, 200, 200], dtype=np.float32),
            1,
            (1000, 1000, 3),
            np.array(
                [[100, 100], [200, 100], [200, 200], [100, 100]], dtype=np.float32
            ),
            "1 0.10000 0.10000 0.20000 0.10000 0.20000 0.20000 0.10000 0.10000",
            DoesNotRaise(),
        ),  # square mask on square image
    ],
)
def test_object_to_yolo(
    xyxy: np.ndarray,
    class_id: int,
    image_shape: tuple[int, int, int],
    polygon: np.ndarray | None,
    expected_result: str | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = object_to_yolo(
            xyxy=xyxy, class_id=class_id, image_shape=image_shape, polygon=polygon
        )
        assert result == expected_result


def test_detections_to_yolo_annotations_raises_for_non_integer_class_id() -> None:
    detections = Detections(
        xyxy=np.array([[100, 100, 200, 200]], dtype=np.float32),
        class_id=np.array([1.9], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="must be an integer"):
        detections_to_yolo_annotations(
            detections=detections, image_shape=(1000, 1000, 3)
        )


_BOX_LABEL = "0 0.5 0.5 0.4 0.4\n"

#: A second box label, distinct from `_BOX_LABEL`.
_SECOND_BOX_LABEL = "0 0.2 0.2 0.2 0.2\n"

#: Windows refuses to remove a file that is open, so the race cannot happen there.
_SKIP_OPEN_FILE_REMOVAL = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot remove a file that is open"
)


def _write_labelled_images(
    root: Path,
    images: dict[str, tuple[int, int]],
    labels: tuple[str, ...] = (),
) -> None:
    """Write blank images of the given sizes and one box label per `labels` name."""
    (root / "images").mkdir()
    (root / "labels").mkdir(exist_ok=True)
    for name, size_wh in images.items():
        Image.new("RGB", size_wh).save(root / "images" / name)
    for name in labels:
        (root / "labels" / name).write_text(_BOX_LABEL, encoding="utf-8")
    (root / "data.yaml").write_text("names: [object]\n", encoding="utf-8")


def _load_labelled_images(root: Path) -> DetectionDataset:
    """Load the dataset written by `_write_labelled_images`."""
    return DetectionDataset.from_yolo(
        str(root / "images"), str(root / "labels"), str(root / "data.yaml")
    )


def test_from_yolo_warns_once_for_missing_labels_directory(tmp_path: Path) -> None:
    """A wrong directory still loads every image, without one warning per image."""
    _write_labelled_images(tmp_path, {"a.png": (12, 9), "b.png": (10, 8)})
    labels = tmp_path / "labels"
    labels.rmdir()

    with pytest.warns(UserWarning, match="annotations_directory_path") as caught:
        dataset = _load_labelled_images(tmp_path)

    assert len(caught) == 1
    assert str(labels) in str(caught[0].message)
    assert len(dataset) == 2
    assert [len(d) for d in dataset.annotations.values()] == [0, 0]


def test_from_yolo_warns_for_missing_images_directory(tmp_path: Path) -> None:
    """Point out a missing image directory without changing the empty result."""
    _write_labelled_images(tmp_path, {})
    images = tmp_path / "images"
    images.rmdir()

    with pytest.warns(UserWarning, match="images_directory_path") as caught:
        dataset = _load_labelled_images(tmp_path)

    assert len(caught) == 1
    assert str(images) in str(caught[0].message)
    assert dataset.classes == ["object"]
    assert len(dataset) == 0


def test_from_yolo_accepts_empty_directories(
    tmp_path: Path, recwarn: pytest.WarningsRecorder
) -> None:
    """Existing empty directories are not missing."""
    _write_labelled_images(tmp_path, {})

    dataset = _load_labelled_images(tmp_path)

    assert len(dataset) == 0
    assert not recwarn


def test_from_yolo_warns_for_directories_below_file(tmp_path: Path) -> None:
    """Warn for both missing directories when their parent is a regular file."""
    _write_labelled_images(tmp_path, {})
    parent = tmp_path / "file"
    parent.touch()
    images = parent / "images"
    labels = parent / "labels"

    with pytest.warns(
        UserWarning, match=r"(images|annotations)_directory_path"
    ) as caught:
        dataset = DetectionDataset.from_yolo(
            images_directory_path=str(images),
            annotations_directory_path=str(labels),
            data_yaml_path=str(tmp_path / "data.yaml"),
        )

    assert len(caught) == 2
    assert f"images_directory_path '{images}'" in str(caught[0].message)
    assert f"annotations_directory_path '{labels}'" in str(caught[1].message)
    assert dataset.classes == ["object"]
    assert len(dataset) == 0


@pytest.mark.parametrize("blocked_parent", [False, True])
def test_from_yolo_warns_for_blocked_label_path(
    tmp_path: Path, blocked_parent: bool
) -> None:
    """Warn when a file blocks label reads without masking the original I/O error."""
    _write_labelled_images(tmp_path, {"frame.png": (12, 9)})
    blocker = tmp_path / "file"
    blocker.touch()
    labels = blocker / "labels" if blocked_parent else blocker
    # Windows can report a missing file where POSIX reports a non-directory.
    with pytest.raises((FileNotFoundError, NotADirectoryError)) as error:
        (labels / "frame.txt").read_bytes()
    missing = error.type is FileNotFoundError
    expected = DoesNotRaise() if missing else pytest.raises(NotADirectoryError)

    with (
        pytest.warns(UserWarning, match="annotations_directory_path") as caught,
        expected,
    ):
        DetectionDataset.from_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(labels),
            data_yaml_path=str(tmp_path / "data.yaml"),
        )

    assert len(caught) == 1
    message = str(caught[0].message)
    assert str(labels) in message
    missing_parent = blocked_parent and missing
    assert missing_parent or "treated as background" not in message
    assert missing_parent or "not a directory" in message


def test_from_yolo_does_not_mistake_a_failed_stat_for_missing_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder
) -> None:
    """A readable label still loads if the directory probe is inconclusive."""
    _write_labelled_images(tmp_path, {"frame.png": (12, 9)}, ("frame.txt",))
    labels = tmp_path / "labels"
    original_stat = Path.stat
    failed_probes: list[Path] = []

    def stat_directory(path: Path, **kwargs: Any) -> os.stat_result:
        """Fail only the directory probe, not the label read."""
        if path == labels:
            failed_probes.append(path)
            raise PermissionError
        return original_stat(path, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_directory)

    dataset = _load_labelled_images(tmp_path)

    assert failed_probes == [labels]
    detections = dataset[0][2]
    np.testing.assert_array_equal(detections.class_id, [0])
    np.testing.assert_allclose(detections.xyxy, [[3.6, 2.7, 8.4, 6.3]])
    assert not recwarn


def _keep_label_files(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Leave the label files, and what the filesystem reports for them, as written."""


def _write_empty_label(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Write an empty label file for the `frame` stem."""
    (labels / "frame.txt").touch()


def _remove_label_before_open(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Write a box label for the `frame` stem that is removed right before it opens.

    The removal lands after any check that the label exists, as when another process
    deletes the label while the dataset loads.
    """
    label = labels / "frame.txt"
    label.write_text(_BOX_LABEL, encoding="utf-8")

    def remove_then_open(file: str, *args: Any, **kwargs: Any) -> Any:
        """Remove the label file, then open `file` as the loader asked."""
        if Path(file) == label:
            label.unlink(missing_ok=True)
        return open(file, *args, **kwargs)

    monkeypatch.setattr("supervision.io.file.open", remove_then_open, raising=False)


def _retarget_label_after_read(
    monkeypatch: pytest.MonkeyPatch, label: Path, target: Path, after_read: Path
) -> None:
    """Retarget a label after the loader reads the specified file."""

    def read_then_retarget(file_path: str) -> tuple[list[str], tuple[int, int] | None]:
        """Change the link at the chosen point in the load."""
        lines_and_identity = _read_label_file(file_path)
        if Path(file_path) == after_read:
            label.unlink()
            label.symlink_to(target)
        return lines_and_identity

    monkeypatch.setattr(
        "supervision.dataset.formats.yolo._read_label_file", read_then_retarget
    )


def _change_second_label_after_read(
    monkeypatch: pytest.MonkeyPatch, labels: Path, relink_to_first: bool
) -> None:
    """Give `second.txt` its own box, then remove or relink it right after reading.

    The change lands between reading the lines and identifying the file, so a loader
    that identified the label by its path would fail or take it for `first.txt`.
    """
    (labels / "second.txt").write_text(_SECOND_BOX_LABEL, encoding="utf-8")

    def read_then_change(file: TextIO, skip_empty: bool = False) -> list[str]:
        """Read the lines of `file`, then change `second.txt` while it is open."""
        lines = _read_txt_lines(file, skip_empty=skip_empty)
        if Path(file.name).name == "second.txt":
            (labels / "second.txt").unlink()
            if relink_to_first:
                (labels / "second.txt").hardlink_to(labels / "first.txt")
        return lines

    monkeypatch.setattr(
        "supervision.dataset.formats.yolo._read_txt_lines", read_then_change
    )


def _report_zero_inodes(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Report inode 0 for every file, which `st_ino` allows when it has no file ID."""
    report_zero_inodes(monkeypatch)


class _OsWithoutFstat:
    """Stand-in for the `os` module whose `fstat` fails and whose rest is real."""

    def __getattr__(self, name: str) -> Any:
        """Return the real `os` attribute for everything but `fstat`."""
        return getattr(os, name)

    @staticmethod
    def fstat(fd: int) -> os.stat_result:
        """Raise the error of a handle whose status cannot be read."""
        raise OSError(f"cannot read the status of file descriptor {fd}")


def _fail_fstat(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Make the YOLO loader's `os.fstat` fail, as on a filesystem without file status.

    Only the loader's `os` is replaced: other code in the process, such as the test
    runner, may call `os.fstat` while the test runs and must keep working.
    """
    monkeypatch.setattr("supervision.dataset.formats.yolo.os", _OsWithoutFstat())


class _OsWithOneInode(_OsWithoutFstat):
    """Stand-in for the `os` module whose `fstat` reports one inode for every file."""

    @staticmethod
    def fstat(fd: int) -> os.stat_result:
        """Return the real file status with a fixed inode number."""
        fields = list(os.fstat(fd))
        fields[stat.ST_INO] = 1
        return os.stat_result(fields)


def _recycle_inodes(monkeypatch: pytest.MonkeyPatch, labels: Path) -> None:
    """Give both labels one identity, as when a removed label's inode is reused."""
    monkeypatch.setattr("supervision.dataset.formats.yolo.os", _OsWithOneInode())


class TestSharedYoloLabels:
    @pytest.fixture
    def case_alias(self, tmp_path: Path) -> bool:
        """Prepare label paths and report whether case variants share a file."""
        labels = tmp_path / "labels"
        labels.mkdir()
        (labels / "frame.txt").write_text(_BOX_LABEL, encoding="utf-8")
        alias = labels / "Frame.txt"
        shared = alias.exists()
        if not shared:
            alias.write_text(_BOX_LABEL, encoding="utf-8")
        return shared

    def test_case_variant_labels_follow_filesystem_identity(
        self, tmp_path: Path, case_alias: bool, recwarn: pytest.WarningsRecorder
    ) -> None:
        """Warn for case aliases while preserving distinct case-sensitive labels."""
        _write_labelled_images(
            tmp_path, {"frame.jpg": (100, 100), "Frame.png": (100, 100)}
        )

        dataset = _load_labelled_images(tmp_path)

        assert len(recwarn) == int(case_alias)
        assert [len(annotation) for annotation in dataset.annotations.values()] == [
            1,
            1,
        ]

    def test_warns_when_label_paths_reference_same_file(self, tmp_path: Path) -> None:
        """Warn when differently named label paths reference one file."""
        _write_labelled_images(
            tmp_path,
            {"first.jpg": (100, 100), "second.png": (100, 100)},
            labels=("first.txt",),
        )
        (tmp_path / "labels" / "second.txt").hardlink_to(
            tmp_path / "labels" / "first.txt"
        )

        with pytest.warns(
            UserWarning, match=r"first\.txt.*first\.jpg.*second\.png.*distinct label"
        ):
            dataset = _load_labelled_images(tmp_path)

        assert [len(annotation) for annotation in dataset.annotations.values()] == [
            1,
            1,
        ]

    @pytest.mark.parametrize(
        ("change_labels", "second_xyxy"),
        [
            pytest.param(_keep_label_files, [[30, 30, 70, 70]], id="unchanged"),
            pytest.param(
                partial(_change_second_label_after_read, relink_to_first=False),
                [[10, 10, 30, 30]],
                id="second-removed-after-read",
                marks=_SKIP_OPEN_FILE_REMOVAL,
            ),
            pytest.param(
                partial(_change_second_label_after_read, relink_to_first=True),
                [[10, 10, 30, 30]],
                id="second-relinked-to-first-after-read",
                marks=_SKIP_OPEN_FILE_REMOVAL,
            ),
            pytest.param(_report_zero_inodes, [[30, 30, 70, 70]], id="zero-inode"),
            pytest.param(_fail_fstat, [[30, 30, 70, 70]], id="status-unavailable"),
            pytest.param(_recycle_inodes, [[30, 30, 70, 70]], id="recycled-inode"),
        ],
    )
    def test_does_not_warn_for_distinct_label_files(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recwarn: pytest.WarningsRecorder,
        change_labels: Callable[[pytest.MonkeyPatch, Path], None],
        second_xyxy: list[list[int]],
    ) -> None:
        """Keep matching labels apart, even if changed after read or unidentifiable."""
        _write_labelled_images(
            tmp_path,
            {"first.jpg": (100, 100), "second.png": (100, 100)},
            labels=("first.txt", "second.txt"),
        )
        change_labels(monkeypatch, tmp_path / "labels")

        dataset = _load_labelled_images(tmp_path)

        images = tmp_path / "images"
        assert not recwarn
        np.testing.assert_allclose(
            dataset.annotations[str(images / "first.jpg")].xyxy, [[30, 30, 70, 70]]
        )
        np.testing.assert_allclose(
            dataset.annotations[str(images / "second.png")].xyxy, second_xyxy
        )

    def test_warns_and_keeps_both_annotations(self, tmp_path: Path) -> None:
        """Warn when two images load one label file and keep their annotations."""
        _write_labelled_images(
            tmp_path,
            {"frame.jpg": (100, 100), "frame.png": (200, 100)},
            labels=("frame.txt",),
        )

        with pytest.warns(UserWarning, match=r"frame\.txt.*frame\.jpg.*frame\.png"):
            dataset = _load_labelled_images(tmp_path)

        images = tmp_path / "images"
        np.testing.assert_allclose(
            dataset.annotations[str(images / "frame.jpg")].xyxy, [[30, 30, 70, 70]]
        )
        np.testing.assert_allclose(
            dataset.annotations[str(images / "frame.png")].xyxy, [[60, 30, 140, 70]]
        )

    @pytest.mark.parametrize(
        ("retargeted_stem", "after_read", "expected_messages"),
        [
            pytest.param("a", "a", [r"b\.txt.*b\.jpg.*c\.jpg"], id="first-link"),
            pytest.param("b", "b", [r"a\.txt.*a\.jpg.*c\.jpg"], id="second-link"),
            pytest.param(
                "a",
                "c",
                [r"a\.txt.*a\.jpg.*b\.jpg", r"b\.txt.*b\.jpg.*c\.jpg"],
                id="first-link-after-first-warning",
            ),
            pytest.param(
                "b",
                "c",
                [r"a\.txt.*a\.jpg.*b\.jpg", r"a\.txt.*a\.jpg.*c\.jpg"],
                id="second-link-after-first-warning",
            ),
        ],
    )
    def test_warns_for_remaining_aliases_after_link_is_retargeted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recwarn: pytest.WarningsRecorder,
        retargeted_stem: str,
        after_read: str,
        expected_messages: list[str],
    ) -> None:
        """Warn for the links that still share a label after one is retargeted."""
        _write_labelled_images(
            tmp_path, {"a.jpg": (100, 100), "b.jpg": (100, 100), "c.jpg": (100, 100)}
        )
        labels = tmp_path / "labels"
        shared, other = tmp_path / "shared.txt", tmp_path / "other.txt"
        shared.write_text(_BOX_LABEL, encoding="utf-8")
        other.write_text(_BOX_LABEL, encoding="utf-8")
        try:
            for stem in ("a", "b", "c"):
                (labels / f"{stem}.txt").symlink_to(shared)
        except (NotImplementedError, OSError) as error:
            pytest.skip(f"symlinks are unavailable: {error}")
        _retarget_label_after_read(
            monkeypatch=monkeypatch,
            label=labels / f"{retargeted_stem}.txt",
            target=other,
            after_read=labels / f"{after_read}.txt",
        )

        _load_labelled_images(tmp_path)

        assert len(recwarn) == len(expected_messages)
        assert all(
            re.search(pattern, str(warning.message))
            for pattern, warning in zip(expected_messages, recwarn, strict=True)
        )

    @pytest.mark.parametrize(
        "write_label",
        [
            pytest.param(_keep_label_files, id="no-label-file"),
            pytest.param(_write_empty_label, id="empty-label-file"),
            pytest.param(_remove_label_before_open, id="label-removed-before-open"),
        ],
    )
    def test_does_not_warn_without_annotations(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recwarn: pytest.WarningsRecorder,
        write_label: Callable[[pytest.MonkeyPatch, Path], None],
    ) -> None:
        """Load same-stem background images as empty, without a shared-label warning."""
        _write_labelled_images(
            tmp_path, {"frame.jpg": (100, 100), "frame.png": (100, 100)}
        )
        write_label(monkeypatch, tmp_path / "labels")

        dataset = _load_labelled_images(tmp_path)

        images = tmp_path / "images"
        assert len(recwarn) == 0
        assert {
            path: len(annotation) for path, annotation in dataset.annotations.items()
        } == {str(images / "frame.jpg"): 0, str(images / "frame.png"): 0}


@pytest.mark.parametrize(
    ("annotation_line", "load_kwargs", "expect_mask"),
    [
        pytest.param(
            "0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6",
            {"is_obb": True},
            False,
            id="obb-no-mask",
        ),
        pytest.param(
            "0 0.4 0.4 0.6 0.4 0.6 0.6 0.4 0.6",
            {"is_obb": True, "force_masks": True},
            False,
            id="obb-force_masks-ignored",
        ),
        pytest.param(
            "0 0.1 0.1 0.9 0.1 0.9 0.9",
            {"is_obb": False},
            True,
            id="segmentation-produces-mask",
        ),
    ],
)
def test_load_yolo_annotations_mask_behaviour(
    tmp_path: Path,
    annotation_line: str,
    load_kwargs: dict[str, Any],
    expect_mask: bool,
) -> None:
    """Mask presence depends on annotation format and OBB/segmentation flag."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 100)).save(images_dir / "test.jpg")
    (labels_dir / "test.txt").write_text(annotation_line + "\n")
    (tmp_path / "data.yaml").write_text("names: ['object']\n")

    _, _, annotations = load_yolo_annotations(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
        **load_kwargs,
    )

    detection = next(iter(annotations.values()))
    assert (detection.mask is not None) == expect_mask


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("RGBA", id="rgba"),
        pytest.param("P", id="palette"),
    ],
)
def test_load_yolo_annotations_accepts_pil_readable_image_modes(
    tmp_path: Path, mode: str
) -> None:
    """YOLO loading accepts non-RGB images because only dimensions are needed."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new(mode, (100, 80)).save(images_dir / "test.png")
    (labels_dir / "test.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (tmp_path / "data.yaml").write_text("names: ['object']\n")

    _, image_paths, annotations = load_yolo_annotations(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
    )

    assert image_paths == [str(images_dir / "test.png")]
    np.testing.assert_allclose(
        annotations[str(images_dir / "test.png")].xyxy,
        np.array([[40.0, 24.0, 60.0, 56.0]], dtype=np.float32),
    )


@pytest.mark.parametrize(
    ("compact_masks", "mask_type"),
    [
        pytest.param(False, np.ndarray, id="dense"),
        pytest.param(True, CompactMask, id="compact"),
    ],
)
def test_from_yolo_scales_annotations_to_exif_rotated_image(
    tmp_path: Path,
    compact_masks: bool,
    mask_type: type[np.ndarray] | type[CompactMask],
) -> None:
    """Boxes and masks match the image as loaded, after its EXIF rotation."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (100, 40)).save(images_dir / "photo.jpg", exif=exif.tobytes())
    (labels_dir / "photo.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (tmp_path / "data.yaml").write_text("names: ['object']\n")
    paths = (str(images_dir), str(labels_dir), str(tmp_path / "data.yaml"))
    _, _, dense_detections = DetectionDataset.from_yolo(*paths, force_masks=True)[0]

    dataset = DetectionDataset.from_yolo(
        *paths, force_masks=True, compact_masks=compact_masks
    )
    _, image, detections = dataset[0]

    assert image.shape[:2] == (100, 40)
    assert isinstance(detections.mask, mask_type)
    assert detections.mask.shape == (1, 100, 40)
    np.testing.assert_array_equal(np.asarray(detections.mask), dense_detections.mask)
    np.testing.assert_allclose(detections.xyxy, [[10.0, 25.0, 30.0, 75.0]])


def test_polygons_to_masks_multiple_polygons_shape() -> None:
    """Regression test for #1746: _polygons_to_masks must return shape (N, H, W).

    The original PR rewrite processed only a single polygon and always returned shape
    (1, H, W), breaking multi-polygon detections.
    """
    resolution_wh = (100, 100)
    # Fractional pixel coords ensure the rounding path inside the function is exercised
    polygon_a = np.array(
        [[10.5, 20.5], [10.5, 50.5], [40.5, 50.5], [40.5, 20.5]], dtype=np.float32
    )
    polygon_b = np.array(
        [[60.3, 30.7], [60.3, 70.3], [90.3, 70.3], [90.3, 30.7]], dtype=np.float32
    )

    masks = _polygons_to_masks(
        polygons=[polygon_a, polygon_b], resolution_wh=resolution_wh
    )

    assert masks.shape == (2, 100, 100), f"Expected (2, 100, 100), got {masks.shape}"
    assert masks.dtype == np.bool_
    assert masks[0].any(), "Polygon A produced an empty mask"
    assert masks[1].any(), "Polygon B produced an empty mask"
    assert not np.any(masks[0] & masks[1]), (
        "Non-overlapping polygons produced overlapping masks"
    )


@pytest.fixture
def yolo_mask_round_trip_sample(
    tmp_path: Path,
) -> tuple[str, str, str, tuple[int, int], str]:
    """Create a minimal YOLO segmentation sample for round-trip mask tests."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()

    # Odd resolution ensures coord * dim is non-integer (e.g. 0.25 * 101 = 25.25)
    resolution_wh = (101, 97)
    Image.new("RGB", resolution_wh).save(images_dir / "test.jpg")

    original_line = "0 0.25000 0.40000 0.25000 0.60000 0.45000 0.60000 0.45000 0.40000"
    (labels_dir / "test.txt").write_text(original_line + "\n")

    data_yaml_path = tmp_path / "data.yaml"
    data_yaml_path.write_text("names: ['class0']\n")

    return (
        str(images_dir),
        str(labels_dir),
        str(data_yaml_path),
        resolution_wh,
        original_line,
    )


def test_yolo_polygon_mask_precision_no_coord_drift_loads_mask(
    yolo_mask_round_trip_sample: tuple[str, str, str, tuple[int, int], str],
) -> None:
    """YOLO load with force_masks=True should produce a non-empty mask."""
    images_dir, labels_dir, data_yaml_path, _, _ = yolo_mask_round_trip_sample

    _, _, annotations = load_yolo_annotations(
        images_directory_path=images_dir,
        annotations_directory_path=labels_dir,
        data_yaml_path=data_yaml_path,
        force_masks=True,
    )

    assert len(annotations) == 1
    detection = next(iter(annotations.values()))
    assert detection.mask is not None
    assert detection.mask.shape[0] == 1
    assert detection.mask[0].any()


def test_yolo_polygon_mask_precision_no_coord_drift_round_trip_iou(
    yolo_mask_round_trip_sample: tuple[str, str, str, tuple[int, int], str],
) -> None:
    """YOLO load/save round-trip should keep segmentation mask geometry stable."""
    images_dir, labels_dir, data_yaml_path, resolution_wh, original_line = (
        yolo_mask_round_trip_sample
    )

    _, _, annotations = load_yolo_annotations(
        images_directory_path=images_dir,
        annotations_directory_path=labels_dir,
        data_yaml_path=data_yaml_path,
        force_masks=True,
    )
    detection = next(iter(annotations.values()))

    image_arr = np.zeros((resolution_wh[1], resolution_wh[0], 3), dtype=np.uint8)
    saved_lines = detections_to_yolo_annotations(
        detections=detection, image_shape=image_arr.shape
    )

    assert len(saved_lines) == 1
    original_detection = yolo_annotations_to_detections(
        lines=[original_line], resolution_wh=resolution_wh, with_masks=True
    )
    saved_detection = yolo_annotations_to_detections(
        lines=saved_lines, resolution_wh=resolution_wh, with_masks=True
    )

    assert original_detection.mask is not None
    assert saved_detection.mask is not None

    original_mask = original_detection.mask[0]
    saved_mask = saved_detection.mask[0]
    intersection = np.logical_and(original_mask, saved_mask).sum()
    union = np.logical_or(original_mask, saved_mask).sum()
    assert union > 0
    # Keep polygon round-trip drift bounded while avoiding vertex-order assumptions.
    iou = float(intersection) / float(union)
    assert iou > 0.95, (
        f"Mask IoU {iou:.6f} too low after YOLO load/save round-trip — "
        "precision regression in polygon mask conversion"
    )


def test_detections_to_yolo_annotations_obb_emits_nine_tokens() -> None:
    """`is_obb=True` must serialize the 4 corners from `data['xyxyxyxy']`."""
    corners = np.array(
        [[[50.0, 10.0], [90.0, 50.0], [50.0, 90.0], [10.0, 50.0]]], dtype=np.float32
    )
    detections = Detections(
        xyxy=np.array([[10.0, 10.0, 90.0, 90.0]], dtype=np.float32),
        class_id=np.array([0], dtype=int),
        data={ORIENTED_BOX_COORDINATES: corners},
    )

    lines = detections_to_yolo_annotations(
        detections=detections, image_shape=(100, 100, 3), is_obb=True
    )

    assert len(lines) == 1
    tokens = lines[0].split()
    assert len(tokens) == 9, (
        f"OBB export must produce 9 tokens (class + 4 (x,y) pairs), got {tokens}"
    )
    assert tokens[0] == "0"
    np.testing.assert_allclose(
        np.array(tokens[1:], dtype=np.float32),
        np.array([0.5, 0.1, 0.9, 0.5, 0.5, 0.9, 0.1, 0.5], dtype=np.float32),
        atol=1e-5,
    )


def test_detections_to_yolo_annotations_obb_raises_without_corners() -> None:
    """`is_obb=True` without `'xyxyxyxy'` in data must fail loudly, not silently."""
    detections = Detections(
        xyxy=np.array([[10.0, 10.0, 90.0, 90.0]], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    with pytest.raises(ValueError, match=ORIENTED_BOX_COORDINATES):
        detections_to_yolo_annotations(
            detections=detections, image_shape=(100, 100, 3), is_obb=True
        )


def test_detections_to_yolo_annotations_obb_empty_emits_no_lines() -> None:
    """`is_obb=True` on an empty `Detections` must not raise — image had no labels."""
    lines = detections_to_yolo_annotations(
        detections=Detections.empty(), image_shape=(100, 100, 3), is_obb=True
    )
    assert lines == []


def test_detections_to_yolo_annotations_obb_multiple_detections() -> None:
    """OBB export must correctly serialize N>1 detections per image."""
    corners = np.array(
        [
            [[50.0, 10.0], [90.0, 50.0], [50.0, 90.0], [10.0, 50.0]],
            [[20.0, 20.0], [80.0, 20.0], [80.0, 40.0], [20.0, 40.0]],
        ],
        dtype=np.float32,
    )
    detections = Detections(
        xyxy=np.array(
            [[10.0, 10.0, 90.0, 90.0], [20.0, 20.0, 80.0, 40.0]], dtype=np.float32
        ),
        class_id=np.array([0, 1], dtype=int),
        data={ORIENTED_BOX_COORDINATES: corners},
    )

    lines = detections_to_yolo_annotations(
        detections=detections, image_shape=(100, 100, 3), is_obb=True
    )

    assert len(lines) == 2, f"Expected 2 annotation lines, got {len(lines)}"
    for i, line in enumerate(lines):
        tokens = line.split()
        assert len(tokens) == 9, (
            f"Detection {i}: expected 9 tokens, got {len(tokens)}: {tokens}"
        )
    assert lines[0].split()[0] == "0"
    assert lines[1].split()[0] == "1"
    np.testing.assert_allclose(
        np.array(lines[1].split()[1:], dtype=np.float32),
        np.array([0.2, 0.2, 0.8, 0.2, 0.8, 0.4, 0.2, 0.4], dtype=np.float32),
        atol=1e-5,
    )


def test_detections_to_yolo_annotations_obb_data_ignored_when_is_obb_false() -> None:
    """OBB data in detections.data must be silently ignored when is_obb=False."""
    corners = np.array(
        [[[50.0, 10.0], [90.0, 50.0], [50.0, 90.0], [10.0, 50.0]]],
        dtype=np.float32,
    )
    detections = Detections(
        xyxy=np.array([[10.0, 10.0, 90.0, 90.0]], dtype=np.float32),
        class_id=np.array([0], dtype=int),
        data={ORIENTED_BOX_COORDINATES: corners},
    )

    lines = detections_to_yolo_annotations(
        detections=detections, image_shape=(100, 100, 3), is_obb=False
    )

    assert len(lines) == 1
    assert len(lines[0].split()) == 5, (
        "Without is_obb=True, OBB data must be ignored and bbox format (5 tokens) used"
    )


@pytest.mark.parametrize(
    ("is_obb_save", "expected_tokens"),
    [
        pytest.param(True, 9, id="obb-save-nine-tokens"),
        pytest.param(False, 5, id="default-save-five-tokens"),
    ],
)
def test_dataset_as_yolo_obb_output_token_count(
    tmp_path: Path, is_obb_save: bool, expected_tokens: int
) -> None:
    """Token count in saved YOLO line reflects the is_obb flag at export time."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 100)).save(images_dir / "test.jpg")
    (labels_dir / "test.txt").write_text("0 0.5 0.1 0.9 0.5 0.5 0.9 0.1 0.5\n")
    (tmp_path / "data.yaml").write_text("names: ['object']\n")

    loaded = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
        is_obb=True,
    )

    out_labels_dir = tmp_path / "out_labels"
    loaded.as_yolo(
        annotations_directory_path=str(out_labels_dir),
        data_yaml_path=str(tmp_path / "out_data.yaml"),
        is_obb=is_obb_save,
    )

    tokens = (out_labels_dir / "test.txt").read_text().split()
    assert len(tokens) == expected_tokens, (
        f"expected {expected_tokens}-token line, got {len(tokens)}: {tokens}"
    )


def test_dataset_as_yolo_obb_round_trip_corner_accuracy(tmp_path: Path) -> None:
    """OBB round-trip via `from_yolo` -> `as_yolo` must preserve the 4 corners."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    # Non-square image and rotated rhombus exercise both axes.
    Image.new("RGB", (200, 100)).save(images_dir / "test.jpg")
    (labels_dir / "test.txt").write_text("0 0.5 0.1 0.9 0.5 0.5 0.9 0.1 0.5\n")
    (tmp_path / "data.yaml").write_text("names: ['object']\n")

    loaded = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
        is_obb=True,
    )

    out_labels_dir = tmp_path / "out_labels"
    loaded.as_yolo(
        annotations_directory_path=str(out_labels_dir),
        data_yaml_path=str(tmp_path / "out_data.yaml"),
        is_obb=True,
    )

    reloaded = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(out_labels_dir),
        data_yaml_path=str(tmp_path / "out_data.yaml"),
        is_obb=True,
    )
    original = next(iter(loaded.annotations.values()))
    round_tripped = next(iter(reloaded.annotations.values()))
    np.testing.assert_allclose(
        np.asarray(round_tripped.data[ORIENTED_BOX_COORDINATES], dtype=np.float64),
        np.asarray(original.data[ORIENTED_BOX_COORDINATES], dtype=np.float64),
        atol=1e-3,
    )


def test_dataset_as_yolo_obb_round_trip_with_background_image(
    tmp_path: Path,
) -> None:
    """OBB round-trip with a label-less image must not raise ValueError."""
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    Image.new("RGB", (100, 100)).save(images_dir / "annotated.jpg")
    Image.new("RGB", (100, 100)).save(images_dir / "background.jpg")
    (labels_dir / "annotated.txt").write_text("0 0.5 0.1 0.9 0.5 0.5 0.9 0.1 0.5\n")
    # No labels/background.txt — background image has no annotations.
    (tmp_path / "data.yaml").write_text("names: ['object']\n")

    loaded = DetectionDataset.from_yolo(
        images_directory_path=str(images_dir),
        annotations_directory_path=str(labels_dir),
        data_yaml_path=str(tmp_path / "data.yaml"),
        is_obb=True,
    )

    out_labels_dir = tmp_path / "out_labels"
    loaded.as_yolo(
        annotations_directory_path=str(out_labels_dir),
        data_yaml_path=str(tmp_path / "out_data.yaml"),
        is_obb=True,
    )

    bg_label = out_labels_dir / "background.txt"
    assert bg_label.exists(), "Background image must produce a label file"
    assert bg_label.read_text().strip() == "", (
        "Background image label file must be empty"
    )


class TestObjectToYoloBoxOrdering:
    """Tests that ``object_to_yolo`` writes a width and height the loader accepts."""

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([70.0, 30.0, 30.0, 70.0], id="reversed-x"),
            pytest.param([30.0, 70.0, 70.0, 30.0], id="reversed-y"),
            pytest.param([70.0, 70.0, 30.0, 30.0], id="reversed-both"),
        ],
    )
    def test_writes_non_negative_extent_for_reversed_box(
        self, xyxy: list[float]
    ) -> None:
        """Detections allows a reversed box, so order the corners before measuring."""
        line = object_to_yolo(
            xyxy=np.array(xyxy), class_id=0, image_shape=(100, 100, 3)
        )

        result = yolo_annotations_to_detections(
            lines=[line], resolution_wh=(100, 100), with_masks=False
        )

        assert line == "0 0.50000 0.50000 0.40000 0.40000"
        np.testing.assert_allclose(result.xyxy, [[30.0, 30.0, 70.0, 70.0]], atol=1e-3)

    def test_keeps_non_finite_corner_visible(self) -> None:
        """A NaN corner is written as ``nan`` rather than hidden as a zero-width box."""
        line = object_to_yolo(
            xyxy=np.array([30.0, 30.0, np.nan, 70.0]),
            class_id=0,
            image_shape=(100, 100, 3),
        )

        assert "nan" in line.lower()

    def test_reversed_box_survives_dataset_export_and_reload(
        self, tmp_path: Path
    ) -> None:
        """A reversed box written by ``as_yolo`` reloads through ``from_yolo``."""
        detections = Detections(
            xyxy=np.array([[70.0, 30.0, 30.0, 70.0]], dtype=np.float32),
            class_id=np.array([0]),
        )
        image_path = str(tmp_path / "source" / "image.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (100, 100)).save(image_path)
        dataset = DetectionDataset(
            classes=["object"],
            images=[image_path],
            annotations={image_path: detections},
        )
        images_dir = tmp_path / "images"
        labels_dir = tmp_path / "labels"
        data_yaml = tmp_path / "data.yaml"
        dataset.as_yolo(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(labels_dir),
            data_yaml_path=str(data_yaml),
        )

        reloaded = DetectionDataset.from_yolo(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(labels_dir),
            data_yaml_path=str(data_yaml),
        )

        (reloaded_detections,) = reloaded.annotations.values()
        np.testing.assert_allclose(
            reloaded_detections.xyxy, [[30.0, 30.0, 70.0, 70.0]], atol=1e-3
        )
        np.testing.assert_allclose(
            reloaded_detections.area.astype(np.float64), [1600.0], atol=0.2
        )


_EMPTY_MASK = np.zeros((100, 100), dtype=bool)
#: One set pixel: a nonempty mask too small to trace into a polygon contour.
_SINGLE_PIXEL_MASK = _mock_simple_mask((100, 100), [40, 30, 41, 31])


class TestDetectionsToYoloAnnotationsEmptyMask:
    """detections_to_yolo_annotations: detections whose mask yields no polygon."""

    @pytest.mark.parametrize(
        ("detections", "expected_lines"),
        [
            pytest.param(
                Detections(
                    xyxy=np.array([[60, 60, 90, 90]], dtype=np.float32),
                    class_id=np.array([1]),
                    mask=_EMPTY_MASK[np.newaxis],
                ),
                ["1 0.75000 0.75000 0.30000 0.30000"],
                id="only-empty-mask",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array(
                        [[10, 10, 50, 50], [60, 60, 90, 90]], dtype=np.float32
                    ),
                    class_id=np.array([0, 1]),
                    mask=np.stack(
                        [_mock_simple_mask((100, 100), [10, 10, 50, 50]), _EMPTY_MASK]
                    ),
                ),
                [
                    "0 0.10000 0.10000 0.10000 0.49000 0.49000 0.49000 0.49000 0.10000",
                    "1 0.75000 0.75000 0.30000 0.30000",
                ],
                id="empty-mask-beside-polygon",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[30, 20, 50, 40]], dtype=np.float32),
                    class_id=np.array([0]),
                    mask=_SINGLE_PIXEL_MASK[np.newaxis],
                ),
                ["0 0.40000 0.30000 0.20000 0.20000"],
                id="nonempty-mask-without-contour",
            ),
        ],
    )
    def test_writes_bounding_box_for_mask_without_contour(
        self, detections: Detections, expected_lines: list[str]
    ) -> None:
        """A detection with no valid mask contour is written as its box line."""
        lines = detections_to_yolo_annotations(
            detections=detections, image_shape=(100, 100, 3)
        )

        assert lines == expected_lines

    def test_keeps_area_filter_for_masks_with_contours(self) -> None:
        """A valid contour filtered by maximum area remains omitted."""
        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[0, 10:90, 10:90] = True
        detections = Detections(
            xyxy=np.array([[10, 10, 90, 90]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )

        lines = detections_to_yolo_annotations(
            detections=detections,
            image_shape=(100, 100, 3),
            max_image_area_percentage=0.5,
        )

        assert lines == []


class TestDetectionDatasetYoloImageShapes:
    """YOLO exports normalize coordinates for grayscale and color images."""

    @pytest.mark.parametrize(
        "image_shape",
        [
            pytest.param((16, 24), id="grayscale"),
            pytest.param((16, 24, 3), id="color"),
        ],
    )
    @pytest.mark.parametrize("with_mask", [False, True])
    def test_preserves_normalized_geometry_and_source_image(
        self, tmp_path: Path, image_shape: tuple[int, ...], with_mask: bool
    ) -> None:
        """Grayscale and color boxes and masks use the same width and height."""
        image = np.arange(np.prod(image_shape), dtype=np.uint8).reshape(image_shape)
        image_path = tmp_path / "image.png"
        Image.fromarray(image).save(image_path)
        original_bytes = image_path.read_bytes()
        mask = np.zeros((1, 16, 24), dtype=bool)
        mask[0, 2:11, 3:16] = True
        detections = Detections(
            xyxy=np.array([[3, 2, 15, 10]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask if with_mask else None,
        )
        dataset = DetectionDataset(
            classes=["object"],
            images=[str(image_path)],
            annotations={str(image_path): detections},
        )

        dataset.as_yolo(annotations_directory_path=str(tmp_path))

        lines = (tmp_path / "image.txt").read_text().splitlines()
        assert len(lines) == 1
        if with_mask:
            tokens = lines[0].split()
            assert tokens[0] == "0"
            points = np.array(tokens[1:], dtype=float).reshape(-1, 2)
            assert sorted(points.tolist()) == [
                [0.125, 0.125],
                [0.125, 0.625],
                [0.625, 0.125],
                [0.625, 0.625],
            ]
        else:
            assert lines == ["0 0.37500 0.37500 0.50000 0.50000"]
        assert image_path.read_bytes() == original_bytes

    def test_writes_nine_normalized_obb_tokens_for_grayscale_image(
        self, tmp_path: Path
    ) -> None:
        """A grayscale OBB export preserves class and normalized corners."""
        image_path = str(tmp_path / "image.png")
        Image.new("L", (24, 16)).save(image_path)
        corners = np.array(
            [[[3.0, 2.0], [15.0, 2.0], [15.0, 10.0], [3.0, 10.0]]],
            dtype=np.float32,
        )
        detections = Detections(
            xyxy=np.array([[3.0, 2.0, 15.0, 10.0]], dtype=np.float32),
            class_id=np.array([1]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )
        dataset = DetectionDataset(
            classes=["background", "object"],
            images=[image_path],
            annotations={image_path: detections},
        )

        dataset.as_yolo(annotations_directory_path=str(tmp_path), is_obb=True)

        tokens = (tmp_path / "image.txt").read_text().split()
        assert len(tokens) == 9
        assert tokens[0] == "1"
        np.testing.assert_allclose(
            np.array(tokens[1:], dtype=np.float32),
            np.array(
                [0.125, 0.125, 0.625, 0.125, 0.625, 0.625, 0.125, 0.625],
                dtype=np.float32,
            ),
            atol=1e-5,
        )


class TestAsYoloMaskWithHole:
    """Tests for exporting a mask that contains a hole through `as_yolo`."""

    def test_round_trip_keeps_one_instance_with_hole(self, tmp_path: Path) -> None:
        """A ring mask reloads as one instance with its hole intact."""
        image_path = str(tmp_path / "source" / "ring.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (150, 100)).save(image_path)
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

        dataset.as_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
        )
        reloaded = DetectionDataset.from_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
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
        Image.new("RGB", (7, 10)).save(image_path)
        detections = Detections(
            xyxy=np.array([[1, 1, 5, 8]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["blob"], images=[image_path], annotations={image_path: detections}
        )

        dataset.as_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
            approximation_percentage=0.5,
        )
        reloaded = DetectionDataset.from_yolo(
            images_directory_path=str(tmp_path / "images"),
            annotations_directory_path=str(tmp_path / "labels"),
            data_yaml_path=str(tmp_path / "data.yaml"),
            force_masks=True,
        )

        result = next(iter(reloaded.annotations.values()))
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, mask)


class TestAsYoloMultiSegmentMask:
    """Tests for exporting masks consisting of disconnected segments to YOLO."""

    def test_multi_segment_mask_exported_as_single_line_by_default(
        self, tmp_path: Path
    ) -> None:
        """A multi-part mask is merged and exported as one continuous YOLO line."""
        image_path = str(tmp_path / "source" / "two_blobs.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (100, 100)).save(image_path)
        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[0, 5:15, 5:15] = True
        mask[0, 5:15, 35:45] = True
        detections = Detections(
            xyxy=np.array([[5, 5, 45, 15]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["object"],
            images=[image_path],
            annotations={image_path: detections},
        )
        labels_dir = tmp_path / "labels"

        dataset.as_yolo(annotations_directory_path=str(labels_dir))

        ann_file = labels_dir / "two_blobs.txt"
        lines = ann_file.read_text().strip().splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("0 ")

    def test_multi_segment_mask_split_when_merge_segments_false(
        self, tmp_path: Path
    ) -> None:
        """When merge_segments=False, each component is written separately."""
        image_path = str(tmp_path / "source" / "two_blobs.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (100, 100)).save(image_path)
        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[0, 5:15, 5:15] = True
        mask[0, 5:15, 35:45] = True
        detections = Detections(
            xyxy=np.array([[5, 5, 45, 15]], dtype=np.float32),
            class_id=np.array([0]),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["object"],
            images=[image_path],
            annotations={image_path: detections},
        )
        labels_dir = tmp_path / "labels"

        dataset.as_yolo(
            annotations_directory_path=str(labels_dir), merge_segments=False
        )

        ann_file = labels_dir / "two_blobs.txt"
        lines = ann_file.read_text().strip().splitlines()
        assert len(lines) == 2


class TestAsYoloCrowdAnnotations:
    """Tests for handling COCO iscrowd annotations during YOLO export."""

    def test_crowd_annotations_skipped_by_default(self, tmp_path: Path) -> None:
        """Crowd regions (iscrowd=1) are omitted by default during YOLO export."""
        image_path = str(tmp_path / "source" / "sample.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (100, 100)).save(image_path)
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20], [30, 30, 80, 80]], dtype=np.float32),
            class_id=np.array([0, 0]),
            data={ISCROWD_DATA_FIELD: np.array([0, 1])},
        )
        dataset = DetectionDataset(
            classes=["person"],
            images=[image_path],
            annotations={image_path: detections},
        )
        labels_dir = tmp_path / "labels"

        dataset.as_yolo(annotations_directory_path=str(labels_dir))

        ann_file = labels_dir / "sample.txt"
        lines = ann_file.read_text().strip().splitlines()
        assert len(lines) == 1

    def test_crowd_annotations_exported_when_ignore_crowd_false(
        self, tmp_path: Path
    ) -> None:
        """When ignore_crowd=False, crowd annotations are exported."""
        image_path = str(tmp_path / "source" / "sample.png")
        Path(image_path).parent.mkdir()
        Image.new("RGB", (100, 100)).save(image_path)
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20], [30, 30, 80, 80]], dtype=np.float32),
            class_id=np.array([0, 0]),
            data={ISCROWD_DATA_FIELD: np.array([0, 1])},
        )
        dataset = DetectionDataset(
            classes=["person"],
            images=[image_path],
            annotations={image_path: detections},
        )
        labels_dir = tmp_path / "labels"

        dataset.as_yolo(annotations_directory_path=str(labels_dir), ignore_crowd=False)

        ann_file = labels_dir / "sample.txt"
        lines = ann_file.read_text().strip().splitlines()
        assert len(lines) == 2


@pytest.mark.parametrize(
    ("relative_path", "classes"),
    [
        pytest.param(
            "nested/dir/data.yaml",
            ["dog", "cat", "horse"],
            id="strings-into-missing-parents",
        ),
        # class names taken from a NumPy array, as in `class_name` data
        pytest.param("data.yaml", list(np.array(["dog", "cat"])), id="numpy-strings"),
    ],
)
def test_save_data_yaml(tmp_path: Path, relative_path: str, classes: list[str]) -> None:
    """Verify save_data_yaml writes plain class names and count, creating parents."""
    yaml_path = tmp_path / relative_path

    save_data_yaml(data_yaml_path=str(yaml_path), classes=classes)

    assert yaml_path.is_file()
    assert read_yaml_file(str(yaml_path)) == {"nc": len(classes), "names": classes}


_IMAGE_ORDER_STEMS = ["c", "a", "e", "b", "d"]


def _write_unordered_yolo_dataset(root: Path) -> tuple[str, str, str]:
    """Write a YOLO dataset of several labelled images and return its three paths."""
    images_dir = root / "images"
    labels_dir = root / "labels"
    images_dir.mkdir()
    labels_dir.mkdir()
    for stem in _IMAGE_ORDER_STEMS:
        Image.new("RGB", (40, 30)).save(images_dir / f"{stem}.png")
        (labels_dir / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (root / "data.yaml").write_text("names: ['cat']\n")
    return str(images_dir), str(labels_dir), str(root / "data.yaml")


class TestFromYoloImageOrder:
    """Tests that ``DetectionDataset.from_yolo`` orders images independently of the
    filesystem listing order."""

    @pytest.mark.parametrize(
        "reorder",
        [
            pytest.param(reversed_paths, id="reversed-listing"),
            pytest.param(interleaved_paths, id="interleaved-listing"),
        ],
    )
    def test_image_paths_follow_sorted_file_names(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reorder: Callable[[list[Path]], list[Path]],
    ) -> None:
        """Images load in sorted path order whatever order the directory lists."""
        paths = _write_unordered_yolo_dataset(tmp_path)
        list_files_in_order(monkeypatch, reorder, "supervision.dataset.formats.yolo")

        dataset = DetectionDataset.from_yolo(*paths)

        assert [Path(path).stem for path in dataset.image_paths] == sorted(
            _IMAGE_ORDER_STEMS
        )

    def test_seeded_split_does_not_depend_on_listing_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The same files and seed give the same split for two listing orders."""
        paths = _write_unordered_yolo_dataset(tmp_path)
        splits = []
        for reorder in (reversed_paths, interleaved_paths):
            list_files_in_order(
                monkeypatch, reorder, "supervision.dataset.formats.yolo"
            )
            dataset = DetectionDataset.from_yolo(*paths)

            train, test = dataset.split(split_ratio=0.6, random_state=0)
            splits.append((train.image_paths, test.image_paths))

        assert splits[0] == splits[1]


@pytest.mark.parametrize("class_id_value", [False, True])
def test_detections_to_yolo_annotations_rejects_bool_class_id(
    class_id_value: bool,
) -> None:
    """Boolean class IDs must be rejected instead of exporting as 0 or 1."""
    detections = Detections(
        xyxy=np.array([[10, 10, 20, 20]], dtype=np.float32),
        class_id=np.array([class_id_value], dtype=object),
    )

    with pytest.raises(ValueError, match="must be an integer"):
        detections_to_yolo_annotations(detections, image_shape=(100, 100, 3))
