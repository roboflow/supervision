"""Tests for the LabelMe dataset format loader and exporter."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from supervision.dataset.core import DetectionDataset
from supervision.dataset.formats.labelme import (
    detections_to_labelme_shapes,
    labelme_shapes_to_detections,
    load_labelme_annotations,
    save_labelme_annotations,
)
from supervision.detection.core import Detections
from tests.helpers import (
    BrokenIterationList,
    EndlessSequence,
    MaskForwardingProxy,
    SelfNestingSequence,
    UnreadableClassArray,
    UnreadableDtypeArray,
    object_box_with_cell,
)


class _Point(NamedTuple):
    """Store numeric point coordinates as a tuple subclass."""

    x: int
    y: int


class _NumericRow(list[int]):
    """Expose coordinates only as numeric arrays."""

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        """Reject object conversion while allowing numeric conversion."""
        if dtype == np.dtype(object):
            raise TypeError("expected numeric dtype")
        return np.asarray(list(self), dtype=dtype)


class _FilledRow(np.ma.MaskedArray):
    """Hide the mask from iteration over a point row."""

    def __iter__(self) -> Iterator[Any]:
        """Yield plain numbers even for missing coordinates."""
        return iter(self.filled(0).tolist())


class _FilledListRow(list[Any]):
    """Store a masked coordinate but yield finite coordinates."""

    def __iter__(self) -> Iterator[int]:
        """Yield the visible numeric row."""
        return iter((1, 2))


def _rectangle(
    label: str, x1: float, y1: float, x2: float, y2: float
) -> dict[str, Any]:
    """Build a LabelMe rectangle shape dict for the given label and corners."""
    return {
        "label": label,
        "points": [[x1, y1], [x2, y2]],
        "shape_type": "rectangle",
    }


def _polygon(label: str, points: list[list[float]]) -> dict[str, Any]:
    """Build a LabelMe polygon shape dict for the given label and points."""
    return {"label": label, "points": points, "shape_type": "polygon"}


def _write_labelme(
    path: Path,
    image_name: str,
    shapes: list[dict[str, Any]],
    wh: tuple[int, int] = (64, 48),
) -> None:
    """Write a minimal LabelMe JSON annotation file for one image."""
    payload: dict[str, Any] = {
        "version": "5.5.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": wh[1],
        "imageWidth": wh[0],
    }
    path.write_text(json.dumps(payload))


def _write_labelme_without_size(path: Path, image_path: str) -> None:
    """Write a LabelMe file with one polygon and no image size."""
    payload = {
        "shapes": [_polygon("cat", [[1, 1], [5, 1], [5, 5], [1, 5]])],
        "imagePath": image_path,
    }
    path.write_text(json.dumps(payload))


def _write_image(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height)).save(path)


def _supports_directory_symlinks() -> bool:
    """Check whether the temporary filesystem permits a directory symlink."""
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        try:
            (root / "alias").symlink_to(root, target_is_directory=True)
        except OSError:
            return False
    return True


def _dataset_with_image(image_path: Path) -> DetectionDataset:
    """Create a file-backed dataset with one rectangle for export tests."""
    _write_image(image_path, 64, 48)
    detections = Detections(
        xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )
    return DetectionDataset(
        classes=["dog"],
        images=[str(image_path)],
        annotations={str(image_path): detections},
    )


class TestLabelmeShapesToDetections:
    """Unit tests for ``labelme_shapes_to_detections``."""

    @pytest.mark.parametrize(
        ("points", "expected_xyxy"),
        [
            pytest.param([[10, 20], [30, 40]], [[10, 20, 30, 40]], id="top-left-first"),
            pytest.param(
                [_Point(10, 20), _Point(30, 40)],
                [[10, 20, 30, 40]],
                id="namedtuple-rows",
            ),
            pytest.param(
                [_NumericRow([10, 20]), _NumericRow([30, 40])],
                [[10, 20, 30, 40]],
                id="numeric-only-rows",
            ),
            pytest.param(
                np.ma.array([[10, 20], [30, 40]], mask=False),
                [[10, 20, 30, 40]],
                id="unmasked-array",
            ),
            pytest.param(
                [[30, 40], [10, 20]], [[10, 20, 30, 40]], id="bottom-right-first"
            ),
        ],
    )
    def test_rectangle_normalizes_to_xyxy(
        self,
        points: list[list[float]] | list[_Point] | npt.NDArray[Any],
        expected_xyxy: list[list[float]],
    ) -> None:
        """Rectangle normalises to (x_min, y_min, x_max, y_max) regardless of order."""
        shapes = [{"label": "dog", "points": points, "shape_type": "rectangle"}]

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"dog": 0},
            resolution_wh=(64, 48),
            with_masks=False,
        )

        np.testing.assert_array_almost_equal(
            result.xyxy, np.array(expected_xyxy, dtype=np.float32)
        )
        np.testing.assert_array_equal(result.class_id, np.array([0], dtype=int))
        assert result.mask is None

    def test_polygon_builds_mask(self) -> None:
        """Polygon shapes produce a binary mask rasterised at the given resolution."""
        shapes = [_polygon("cat", [[10, 10], [30, 10], [30, 30], [10, 30]])]

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"cat": 0},
            resolution_wh=(64, 48),
            with_masks=True,
        )

        np.testing.assert_array_almost_equal(
            result.xyxy, np.array([[10, 10, 30, 30]], dtype=np.float32)
        )
        assert isinstance(result.mask, np.ndarray)
        assert result.mask.shape == (1, 48, 64)
        assert result.mask[0, 15:25, 15:25].all()

    @pytest.mark.parametrize("group_id", [0, 7])
    @pytest.mark.parametrize("with_masks", [False, True])
    @pytest.mark.parametrize(
        "shapes",
        [
            pytest.param(
                [
                    _polygon("dog", [[5, 5], [15, 5], [15, 15], [5, 15]]),
                    _polygon("dog", [[30, 30], [40, 30], [40, 40], [30, 40]]),
                ],
                id="polygons",
            ),
            pytest.param(
                [_rectangle("dog", 5, 5, 15, 15), _rectangle("dog", 30, 30, 40, 40)],
                id="rectangles",
            ),
            pytest.param(
                [
                    _rectangle("dog", 5, 5, 15, 15),
                    _polygon("dog", [[30, 30], [40, 30], [40, 40], [30, 40]]),
                ],
                id="mixed-shapes",
            ),
        ],
    )
    def test_explicit_group_combines_shapes(
        self, shapes: list[dict[str, Any]], with_masks: bool, group_id: int
    ) -> None:
        """Shapes sharing a label and group form one box and a union mask."""
        shapes = [dict(shape, group_id=group_id) for shape in shapes]
        expected_mask = np.zeros((1, 48, 64), dtype=bool)
        expected_mask[0, 5:16, 5:16] = True
        expected_mask[0, 30:41, 30:41] = True

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"dog": 0},
            resolution_wh=(64, 48),
            with_masks=with_masks,
        )

        assert len(result) == 1
        np.testing.assert_array_equal(result.xyxy, [[5, 5, 40, 40]])
        np.testing.assert_array_equal(result.class_id, [0])
        assert result.xyxy.dtype == np.float32
        if with_masks:
            assert result.mask is not None
            assert result.mask.dtype == bool
            np.testing.assert_array_equal(result.mask, expected_mask)
        else:
            assert result.mask is None

    def test_interleaved_groups_combine_in_first_seen_order(self) -> None:
        """Interleaved grouped shapes retain first-seen output order and union masks."""
        shapes = [
            dict(
                _polygon("dog", [[5, 5], [15, 5], [15, 15], [5, 15]]),
                group_id=7,
            ),
            dict(
                _polygon("cat", [[20, 20], [25, 20], [25, 25], [20, 25]]),
                group_id=11,
            ),
            dict(
                _polygon("dog", [[30, 30], [40, 30], [40, 40], [30, 40]]),
                group_id=7,
            ),
        ]
        expected_masks = np.zeros((2, 48, 64), dtype=bool)
        expected_masks[0, 5:16, 5:16] = True
        expected_masks[0, 30:41, 30:41] = True
        expected_masks[1, 20:26, 20:26] = True

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"dog": 0, "cat": 1},
            resolution_wh=(64, 48),
            with_masks=True,
        )

        assert len(result) == 2
        np.testing.assert_array_equal(result.xyxy, [[5, 5, 40, 40], [20, 20, 25, 25]])
        np.testing.assert_array_equal(result.class_id, [0, 1])
        np.testing.assert_array_equal(result.mask, expected_masks)

    @pytest.mark.parametrize(
        ("first_fields", "second_fields", "expected_class_ids"),
        [
            pytest.param({}, {}, [0, 0], id="missing-groups"),
            pytest.param(
                {"group_id": None}, {"group_id": None}, [0, 0], id="null-groups"
            ),
            pytest.param(
                {"group_id": 0}, {"group_id": 1}, [0, 0], id="different-groups"
            ),
            pytest.param(
                {"group_id": 0},
                {"group_id": 0, "label": "cat"},
                [0, 1],
                id="different-labels",
            ),
            pytest.param({"group_id": 0}, {}, [0, 0], id="grouped-and-ungrouped"),
        ],
    )
    def test_keeps_distinct_instances(
        self,
        first_fields: dict[str, Any],
        second_fields: dict[str, Any],
        expected_class_ids: list[int],
    ) -> None:
        """Ungrouped shapes, distinct groups, and distinct labels stay independent."""
        shapes = [
            dict(_polygon("dog", [[5, 5], [15, 5], [15, 15], [5, 15]]), **first_fields),
            dict(
                _polygon("dog", [[30, 30], [40, 30], [40, 40], [30, 40]]),
                **second_fields,
            ),
        ]
        expected_masks = np.zeros((2, 48, 64), dtype=bool)
        expected_masks[0, 5:16, 5:16] = True
        expected_masks[1, 30:41, 30:41] = True

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"dog": 0, "cat": 1},
            resolution_wh=(64, 48),
            with_masks=True,
        )

        assert len(result) == 2
        np.testing.assert_array_equal(result.xyxy, [[5, 5, 15, 15], [30, 30, 40, 40]])
        np.testing.assert_array_equal(result.class_id, expected_class_ids)
        np.testing.assert_array_equal(result.mask, expected_masks)

    def test_empty_shapes(self) -> None:
        """Empty shape list returns an empty Detections instance."""
        result = labelme_shapes_to_detections(
            shapes=[], class_to_index={}, resolution_wh=(64, 48), with_masks=False
        )
        assert len(result) == 0

    def test_skips_unsupported_shape_type_with_warning(self) -> None:
        """Unsupported shape types are skipped and a UserWarning is emitted."""
        shapes = [
            _rectangle("dog", 10, 20, 30, 40),
            {"label": "x", "points": [[5, 5], [2, 2]], "shape_type": "circle"},
        ]

        with pytest.warns(UserWarning, match="unsupported LabelMe shape"):
            result = labelme_shapes_to_detections(
                shapes=shapes,
                class_to_index={"dog": 0},
                resolution_wh=(64, 48),
                with_masks=False,
            )

        assert len(result) == 1
        np.testing.assert_array_equal(result.class_id, np.array([0], dtype=int))
        np.testing.assert_array_almost_equal(
            result.xyxy, np.array([[10, 20, 30, 40]], dtype=np.float32)
        )


class TestLoadLabelmeAnnotations:
    """Unit tests for ``load_labelme_annotations``."""

    def test_rectangles_loaded_as_boxes(self, tmp_path: Path) -> None:
        """Rectangle shapes load as xyxy boxes with no mask."""
        _write_labelme(
            tmp_path / "a.json", "a.jpg", [_rectangle("dog", 10, 20, 30, 40)]
        )
        _write_labelme(tmp_path / "b.json", "b.jpg", [])

        classes, image_paths, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        assert classes == ["dog"]
        assert image_paths == [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")]
        np.testing.assert_array_almost_equal(
            annotations[str(tmp_path / "a.jpg")].xyxy,
            np.array([[10, 20, 30, 40]], dtype=np.float32),
        )
        assert annotations[str(tmp_path / "a.jpg")].mask is None
        assert len(annotations[str(tmp_path / "b.jpg")]) == 0

    def test_polygons_loaded_with_masks(self, tmp_path: Path) -> None:
        """Polygon shapes load with a rasterised binary mask."""
        _write_labelme(
            tmp_path / "a.json",
            "a.jpg",
            [_polygon("cat", [[10, 10], [30, 10], [30, 30], [10, 30]])],
        )

        _, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        detections = annotations[str(tmp_path / "a.jpg")]
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == (1, 48, 64)
        assert detections.mask[0, 15:25, 15:25].all()

    def test_assigns_global_sorted_class_ids(self, tmp_path: Path) -> None:
        """Class IDs are assigned by sorted label order across all annotation files."""
        _write_labelme(tmp_path / "a.json", "a.jpg", [_rectangle("zebra", 1, 1, 5, 5)])
        _write_labelme(tmp_path / "b.json", "b.jpg", [_rectangle("ant", 2, 2, 6, 6)])

        classes, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        assert classes == ["ant", "zebra"]
        np.testing.assert_array_equal(
            annotations[str(tmp_path / "a.jpg")].class_id, np.array([1], dtype=int)
        )
        np.testing.assert_array_equal(
            annotations[str(tmp_path / "b.jpg")].class_id, np.array([0], dtype=int)
        )

    def test_resolves_image_by_basename(self, tmp_path: Path) -> None:
        """Directory portion of imagePath is stripped; only the basename is used."""
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        _write_labelme(
            tmp_path / "a.json", "../somewhere/a.jpg", [_rectangle("dog", 1, 1, 5, 5)]
        )

        _, image_paths, _ = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(tmp_path),
        )

        assert image_paths == [str(images_dir / "a.jpg")]

    @pytest.mark.parametrize(
        "image_path_value",
        [
            pytest.param("..\\images\\a.jpg", id="relative"),
            pytest.param("C:\\data\\images\\a.jpg", id="absolute-with-drive"),
        ],
    )
    def test_loads_image_referenced_by_windows_style_image_path(
        self, tmp_path: Path, image_path_value: str
    ) -> None:
        """A backslash-separated imagePath, as LabelMe saves on Windows, loads."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        _write_image(images_dir / "a.jpg", 64, 48)
        _write_labelme(
            annotations_dir / "a.json",
            image_path_value,
            [_rectangle("dog", 1, 1, 5, 5)],
        )

        dataset = DetectionDataset.from_labelme(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )
        image_path, image, _ = dataset[0]

        assert image_path == str(images_dir / "a.jpg")
        assert image.shape == (48, 64, 3)

    @pytest.mark.parametrize(
        "image_path_value",
        [
            pytest.param(".", id="dot"),
            pytest.param("..", id="dotdot"),
        ],
    )
    def test_rejects_invalid_image_path(
        self, tmp_path: Path, image_path_value: str
    ) -> None:
        """Dot and dotdot imagePath values raise ValueError."""
        _write_labelme(tmp_path / "a.json", image_path_value, [])

        with pytest.raises(ValueError, match="imagePath"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    def test_missing_image_path_key_raises_value_error(self, tmp_path: Path) -> None:
        """Annotation JSON missing imagePath key raises ValueError, not KeyError."""
        (tmp_path / "a.json").write_text('{"shapes": []}')

        with pytest.raises(ValueError, match="imagePath"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    def test_duplicate_image_basename_raises_value_error(self, tmp_path: Path) -> None:
        """Two annotation files with same image basename raise ValueError."""
        _write_labelme(
            tmp_path / "a.json", "subdir1/image.jpg", [_rectangle("dog", 1, 1, 5, 5)]
        )
        _write_labelme(
            tmp_path / "b.json", "subdir2/image.jpg", [_rectangle("cat", 2, 2, 6, 6)]
        )

        with pytest.raises(ValueError, match=r"[Dd]uplicate"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    def test_force_masks_on_rectangles(self, tmp_path: Path) -> None:
        """force_masks=True produces masks for rectangle shapes via polygon fill."""
        _write_labelme(
            tmp_path / "a.json", "a.jpg", [_rectangle("dog", 10, 10, 30, 30)]
        )

        _, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
            force_masks=True,
        )

        detections = annotations[str(tmp_path / "a.jpg")]
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == (1, 48, 64)
        assert detections.mask[0, 15:25, 15:25].all()

    def test_rectangles_load_with_null_image_dimensions(self, tmp_path: Path) -> None:
        """Load bounding boxes without using null image dimensions."""
        payload = {
            "imagePath": "a.jpg",
            "imageWidth": None,
            "imageHeight": None,
            "shapes": [_rectangle("dog", 10, 10, 30, 30)],
        }
        (tmp_path / "a.json").write_text(json.dumps(payload))

        _, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        detections = annotations[str(tmp_path / "a.jpg")]
        np.testing.assert_array_equal(detections.xyxy, [[10, 10, 30, 30]])
        assert detections.mask is None

    @pytest.mark.parametrize(
        "dimensions",
        [
            pytest.param({}, id="missing"),
            pytest.param({"imageWidth": None, "imageHeight": None}, id="null"),
        ],
    )
    @pytest.mark.parametrize(
        ("shapes", "force_masks"),
        [
            pytest.param(
                [_polygon("cat", [[1, 1], [5, 1], [5, 5], [1, 5]])],
                False,
                id="polygon-shape",
            ),
            pytest.param(
                [_rectangle("dog", 10, 10, 30, 30)],
                True,
                id="force-masks-rectangle",
            ),
        ],
    )
    def test_requires_image_dims_when_mask_needed(
        self,
        tmp_path: Path,
        shapes: list[dict[str, Any]],
        force_masks: bool,
        dimensions: dict[str, Any],
    ) -> None:
        """Reject missing or null dimensions when masks are needed."""
        payload = {"shapes": shapes, "imagePath": "a.jpg", **dimensions}
        (tmp_path / "a.json").write_text(json.dumps(payload))

        with pytest.raises(ValueError, match="imageWidth"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
                force_masks=force_masks,
            )

    @pytest.mark.parametrize(
        "dimensions",
        [
            pytest.param({}, id="missing"),
            pytest.param({"imageWidth": None, "imageHeight": None}, id="null"),
            pytest.param({"imageWidth": 0, "imageHeight": 0}, id="zero"),
        ],
    )
    def test_reads_missing_image_dims_from_image(
        self, tmp_path: Path, dimensions: dict[str, int | None]
    ) -> None:
        """Use the size of the image when a file that needs masks gives none."""
        _write_image(tmp_path / "a.png", width=64, height=48)
        payload = {
            "shapes": [_polygon("cat", [[1, 1], [5, 1], [5, 5], [1, 5]])],
            "imagePath": "a.png",
            **dimensions,
        }
        (tmp_path / "a.json").write_text(json.dumps(payload))

        _, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        mask = annotations[str(tmp_path / "a.png")].mask
        assert isinstance(mask, np.ndarray)
        assert mask.shape == (1, 48, 64)

    def test_image_over_pixel_limit_raises_value_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Report an image too large for Pillow as an image size that is missing."""
        _write_image(tmp_path / "a.png", width=64, height=48)
        _write_labelme_without_size(tmp_path / "a.json", "a.png")
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)

        with pytest.raises(ValueError, match="image size cannot be read"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    @pytest.mark.parametrize(
        "exif",
        [
            pytest.param(b"not a TIFF header", id="bad-header"),
            pytest.param(b"II*\x00", id="cut-short"),
        ],
    )
    def test_malformed_exif_raises_value_error(
        self, tmp_path: Path, exif: bytes
    ) -> None:
        """Report an image with unreadable EXIF as an image size that is missing."""
        Image.new("RGB", (64, 48)).save(tmp_path / "a.png", exif=exif)
        _write_labelme_without_size(tmp_path / "a.json", "a.png")

        with pytest.raises(ValueError, match="image size cannot be read"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    @pytest.mark.parametrize(
        "shape_type",
        [
            pytest.param({}, id="missing"),
            pytest.param({"shape_type": None}, id="null"),
        ],
    )
    def test_shape_without_type_loads_as_polygon(
        self, tmp_path: Path, shape_type: dict[str, None]
    ) -> None:
        """Files from LabelMe before 3.4 name no shape type and hold only polygons."""
        points = [[10, 10], [30, 10], [30, 30], [10, 30]]
        _write_labelme(
            tmp_path / "a.json",
            "a.jpg",
            [{"label": "dog", "points": points, **shape_type}],
        )

        classes, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        detections = annotations[str(tmp_path / "a.jpg")]
        assert classes == ["dog"]
        np.testing.assert_array_equal(detections.class_id, [0])
        np.testing.assert_array_equal(detections.xyxy, [[10, 10, 30, 30]])
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask[0, 15:25, 15:25].all()

    def test_mixed_rectangle_and_polygon(self, tmp_path: Path) -> None:
        """Mixed rectangle and polygon shapes in one file both load with masks."""
        _write_labelme(
            tmp_path / "a.json",
            "a.jpg",
            [
                _rectangle("dog", 5, 5, 15, 15),
                _polygon("cat", [[20, 20], [40, 20], [40, 40], [20, 40]]),
            ],
        )

        classes, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        detections = annotations[str(tmp_path / "a.jpg")]
        assert classes == ["cat", "dog"]
        assert len(detections) == 2
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == (2, 48, 64)
        np.testing.assert_array_almost_equal(
            detections.xyxy,
            np.array([[5, 5, 15, 15], [20, 20, 40, 40]], dtype=np.float32),
        )

    def test_duplicate_labels_merge_to_single_class(self, tmp_path: Path) -> None:
        """Multiple shapes with the same label map to a single class entry."""
        _write_labelme(
            tmp_path / "a.json",
            "a.jpg",
            [_rectangle("dog", 1, 1, 5, 5), _rectangle("dog", 10, 10, 15, 15)],
        )

        classes, _, annotations = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        assert classes == ["dog"]
        detections = annotations[str(tmp_path / "a.jpg")]
        assert len(detections) == 2
        np.testing.assert_array_equal(detections.class_id, np.array([0, 0], dtype=int))

    def test_ignores_non_json_files_in_annotations_dir(self, tmp_path: Path) -> None:
        """Non-JSON files in the annotations directory are silently ignored."""
        _write_labelme(tmp_path / "a.json", "a.jpg", [_rectangle("dog", 1, 1, 5, 5)])
        (tmp_path / "README.txt").write_text("not an annotation")
        (tmp_path / "stray.xml").write_text("<x/>")

        classes, image_paths, _ = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        assert classes == ["dog"]
        assert image_paths == [str(tmp_path / "a.jpg")]

    def test_missing_label_or_points_raises(self, tmp_path: Path) -> None:
        """Shape missing required label field raises ValueError during load."""
        _write_labelme(
            tmp_path / "a.json",
            "a.jpg",
            [{"shape_type": "rectangle", "points": [[1, 1], [5, 5]]}],
        )

        with pytest.raises(ValueError, match="missing the required 'label'"):
            load_labelme_annotations(
                images_directory_path=str(tmp_path),
                annotations_directory_path=str(tmp_path),
            )

    def test_annotation_path_traversal_is_stripped(self, tmp_path: Path) -> None:
        """Annotation-driven path traversal is neutralised: only basename is used."""
        _write_labelme(
            tmp_path / "evil.json",
            "../../../evil.jpg",
            [_rectangle("dog", 0, 0, 10, 10)],
        )

        classes, image_paths, _ = load_labelme_annotations(
            images_directory_path=str(tmp_path),
            annotations_directory_path=str(tmp_path),
        )

        assert classes == ["dog"]
        assert len(image_paths) == 1
        assert image_paths[0] == str(tmp_path / "evil.jpg")


class TestDetectionsToLabelmeShapes:
    """Unit tests for ``detections_to_labelme_shapes``."""

    def test_box_only_exports_rectangle(self) -> None:
        """Box-only detection is exported as a rectangle shape."""
        detections = Detections(
            xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
            class_id=np.array([1], dtype=int),
        )

        shapes = detections_to_labelme_shapes(
            detections=detections, classes=["cat", "dog"]
        )

        assert shapes == [
            {
                "label": "dog",
                "points": [[10.0, 20.0], [30.0, 40.0]],
                "group_id": None,
                "description": "",
                "shape_type": "rectangle",
                "flags": {},
            }
        ]

    def test_no_class_id_raises(self) -> None:
        """Detections without class_id raises ValueError."""
        detections = Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32))

        with pytest.raises(ValueError, match="class_id"):
            detections_to_labelme_shapes(detections=detections, classes=["dog"])

    def test_empty_detections_without_class_id_export_no_shapes(self) -> None:
        """An image without objects needs no class_id and exports no shapes."""
        detections = Detections(xyxy=np.empty((0, 4), dtype=np.float32))

        shapes = detections_to_labelme_shapes(detections=detections, classes=["dog"])

        assert shapes == []

    @pytest.mark.parametrize(
        ("class_id", "match"),
        [
            # Negative ids must raise, not wrap via Python indexing.
            pytest.param(-1, "class_id", id="minus-one"),
            pytest.param(-99, "class_id", id="large-negative"),
            pytest.param(5, "out of range", id="past-class-list"),
        ],
    )
    def test_invalid_class_id_raises(self, class_id: int, match: str) -> None:
        """A class_id outside classes list raises ValueError."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([class_id], dtype=int),
        )

        with pytest.raises(ValueError, match=match):
            detections_to_labelme_shapes(detections=detections, classes=["dog"])

    def test_multi_component_mask(self) -> None:
        """Disconnected mask regions export as polygons sharing one explicit group."""
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 5:15, 5:15] = True
        mask[0, 30:40, 30:40] = True
        detections = Detections(
            xyxy=np.array([[5, 5, 40, 40]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            mask=mask,
        )

        shapes = detections_to_labelme_shapes(detections=detections, classes=["dog"])

        assert len(shapes) == 2
        assert all(shape["shape_type"] == "polygon" for shape in shapes)
        assert all(shape["label"] == "dog" for shape in shapes)
        assert shapes[0]["group_id"] is not None
        assert shapes[0]["group_id"] == shapes[1]["group_id"]

    def test_mask_with_hole_exports_single_polygon(self) -> None:
        """A hole is spliced into its outer contour instead of becoming a shape."""
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 5:40, 5:40] = True
        mask[0, 15:30, 15:30] = False
        detections = Detections(
            xyxy=np.array([[5, 5, 39, 39]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            mask=mask,
        )

        shapes = detections_to_labelme_shapes(detections=detections, classes=["dog"])

        assert len(shapes) == 1
        assert shapes[0]["group_id"] is None

    def test_empty_mask_falls_back_to_rectangle(self) -> None:
        """All-zero mask falls back to rectangle; detection is not silently dropped."""
        mask = np.zeros((1, 48, 64), dtype=bool)
        detections = Detections(
            xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            mask=mask,
        )

        shapes = detections_to_labelme_shapes(detections=detections, classes=["dog"])

        assert len(shapes) == 1
        assert shapes[0]["shape_type"] == "rectangle"
        assert shapes[0]["points"] == [[10.0, 20.0], [30.0, 40.0]]

    def test_single_pixel_mask_falls_back_to_rectangle(self) -> None:
        """Single-pixel mask yields no polygon contour and falls back to rectangle."""
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 20, 20] = True
        detections = Detections(
            xyxy=np.array([[20, 20, 21, 21]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            mask=mask,
        )

        shapes = detections_to_labelme_shapes(detections=detections, classes=["dog"])

        assert len(shapes) == 1
        assert shapes[0]["shape_type"] == "rectangle"
        assert shapes[0]["label"] == "dog"


def test_from_labelme_returns_detection_dataset(tmp_path: Path) -> None:
    """from_labelme returns DetectionDataset with classes and annotations."""
    _write_labelme(tmp_path / "a.json", "a.jpg", [_rectangle("dog", 10, 20, 30, 40)])

    dataset = DetectionDataset.from_labelme(
        images_directory_path=str(tmp_path),
        annotations_directory_path=str(tmp_path),
    )

    assert isinstance(dataset, DetectionDataset)
    assert dataset.classes == ["dog"]
    assert len(dataset.image_paths) == 1
    detections = dataset.annotations[str(tmp_path / "a.jpg")]
    np.testing.assert_array_almost_equal(
        detections.xyxy, np.array([[10, 20, 30, 40]], dtype=np.float32)
    )


class TestAsLabelmeRoundTrip:
    """Save-load round-trip tests for ``DetectionDataset.as_labelme``."""

    def test_boxes_round_trip(self, tmp_path: Path) -> None:
        """Box-only detections survive a save-load cycle with exact coordinates."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        image_paths = [str(images_dir / "a.jpg")]
        annotations = {
            image_paths[0]: Detections(
                xyxy=np.array([[10, 20, 30, 40]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
            )
        }
        dataset = DetectionDataset(
            classes=["dog"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        classes, _, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert classes == ["dog"]
        loaded_detections = loaded[str(images_dir / "a.jpg")]
        np.testing.assert_array_almost_equal(
            loaded_detections.xyxy, annotations[image_paths[0]].xyxy
        )
        assert loaded_detections.mask is None

    @pytest.mark.parametrize("instance_count", [1, 2])
    def test_disconnected_masks_round_trip(
        self, tmp_path: Path, instance_count: int
    ) -> None:
        """Disconnected same-class masks retain instance membership and geometry."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        image_path = str(images_dir / "a.jpg")
        masks = np.zeros((instance_count, 48, 64), dtype=bool)
        for index in range(instance_count):
            offset = index * 20
            masks[index, 5:15, 5 + offset : 15 + offset] = True
            masks[index, 30:40, 30 + offset : 40 + offset] = True
        xyxy = np.array([[5, 5, 39, 39], [25, 5, 59, 39]], dtype=np.float32)
        detections = Detections(
            xyxy=xyxy[:instance_count],
            mask=masks,
            class_id=np.zeros(instance_count, dtype=int),
        )
        dataset = DetectionDataset(
            classes=["dog"], images=[image_path], annotations={image_path: detections}
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        loaded = DetectionDataset.from_labelme(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        result = loaded.annotations[image_path]
        assert len(result) == instance_count
        np.testing.assert_array_equal(result.class_id, detections.class_id)
        np.testing.assert_array_equal(result.xyxy, detections.xyxy)
        np.testing.assert_array_equal(result.mask, masks)

    def test_mask_with_hole_round_trip(self, tmp_path: Path) -> None:
        """A ring mask reloads as one instance with its hole intact."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        image_path = str(images_dir / "a.jpg")
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 5:40, 5:40] = True
        mask[0, 15:30, 15:30] = False
        detections = Detections(
            xyxy=np.array([[5, 5, 39, 39]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
            mask=mask,
        )
        dataset = DetectionDataset(
            classes=["dog"], images=[image_path], annotations={image_path: detections}
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        loaded = DetectionDataset.from_labelme(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        result = loaded.annotations[image_path]
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, mask)

    def test_masks_round_trip(self, tmp_path: Path) -> None:
        """Masked detections survive a save-load cycle with approximate coordinates."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 10:30, 10:30] = True
        image_paths = [str(images_dir / "a.jpg")]
        annotations = {
            image_paths[0]: Detections(
                xyxy=np.array([[10, 10, 30, 30]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
                mask=mask,
            )
        }
        dataset = DetectionDataset(
            classes=["cat"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        _, _, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        loaded_detections = loaded[str(images_dir / "a.jpg")]
        assert loaded_detections.mask is not None
        np.testing.assert_array_almost_equal(
            loaded_detections.xyxy,
            np.array([[10, 10, 30, 30]], dtype=np.float32),
            decimal=0,
        )

    def test_multi_image_round_trip(self, tmp_path: Path) -> None:
        """Multiple images with different detections all survive a save-load cycle."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        _write_image(images_dir / "b.jpg", 64, 48)
        image_paths = [str(images_dir / "a.jpg"), str(images_dir / "b.jpg")]
        annotations = {
            image_paths[0]: Detections(
                xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
            ),
            image_paths[1]: Detections(
                xyxy=np.array([[5, 6, 7, 8]], dtype=np.float32),
                class_id=np.array([1], dtype=int),
            ),
        }
        dataset = DetectionDataset(
            classes=["cat", "dog"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        _, loaded_paths, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert loaded_paths == image_paths
        np.testing.assert_array_almost_equal(
            loaded[image_paths[0]].xyxy, np.array([[1, 2, 3, 4]], dtype=np.float32)
        )
        np.testing.assert_array_almost_equal(
            loaded[image_paths[1]].xyxy, np.array([[5, 6, 7, 8]], dtype=np.float32)
        )

    @pytest.mark.parametrize(
        ("images_subdirectory", "annotations_subdirectory"),
        [
            pytest.param(None, "nested/annotations", id="annotations-only"),
            pytest.param("export/images", "export/annotations", id="separate-folders"),
            pytest.param("export", "export", id="same-folder"),
        ],
    )
    @pytest.mark.parametrize("relative_paths", [False, True])
    def test_creates_directory_and_writes_envelope(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        images_subdirectory: str | None,
        annotations_subdirectory: str,
        relative_paths: bool,
    ) -> None:
        """Exported JSON resolves its actual image from the annotation directory."""
        monkeypatch.chdir(tmp_path)
        root = Path(".") if relative_paths else tmp_path
        image_path = root / "source images" / "café.png"
        dataset = _dataset_with_image(image_path)
        annotations_dir = root / annotations_subdirectory
        images_directory = None
        expected_image = image_path
        if images_subdirectory is not None:
            images_dir = root / images_subdirectory
            images_directory = str(images_dir)
            expected_image = images_dir / image_path.name

        dataset.as_labelme(
            images_directory_path=images_directory,
            annotations_directory_path=str(annotations_dir),
        )

        output = json.loads((annotations_dir / "café.json").read_text())
        referenced_image = annotations_dir / output["imagePath"]
        assert referenced_image.resolve() == expected_image.resolve()
        assert referenced_image.read_bytes() == image_path.read_bytes()
        assert not Path(output["imagePath"]).is_absolute()
        assert output["imageData"] is None
        assert output["imageWidth"] == 64
        assert output["imageHeight"] == 48
        assert output["version"] == "5.5.0"
        assert output["shapes"][0]["shape_type"] == "rectangle"

    def test_creates_requested_directory_before_resolving_path(
        self, tmp_path: Path
    ) -> None:
        """Export creates missing path components before normalising the path."""
        image_path = tmp_path / "source" / "a.png"
        dataset = _dataset_with_image(image_path)
        annotations_dir = tmp_path / "missing" / ".." / "annotations"

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))

        annotation_path = annotations_dir / "a.json"
        assert annotation_path.is_file()
        output = json.loads(annotation_path.read_text())
        assert (annotations_dir / output["imagePath"]).resolve() == image_path

    @pytest.mark.parametrize("copy_images", [False, True])
    def test_ignores_unrelated_image_beside_annotation(
        self, tmp_path: Path, copy_images: bool
    ) -> None:
        """A same-named image beside the JSON cannot replace the intended image."""
        image_path = tmp_path / "source" / "a.png"
        dataset = _dataset_with_image(image_path)
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        Image.new("RGB", (64, 48), color="red").save(annotations_dir / "a.png")
        images_dir = tmp_path / "images"
        images_directory = str(images_dir) if copy_images else None
        expected_image = images_dir / "a.png" if copy_images else image_path

        dataset.as_labelme(
            images_directory_path=images_directory,
            annotations_directory_path=str(annotations_dir),
        )

        output = json.loads((annotations_dir / "a.json").read_text())
        referenced_image = annotations_dir / output["imagePath"]
        assert referenced_image.resolve() == expected_image.resolve()
        assert referenced_image.read_bytes() == image_path.read_bytes()
        assert referenced_image.read_bytes() != (annotations_dir / "a.png").read_bytes()

    @pytest.mark.parametrize(
        "extra_root_slash",
        [
            "",
            pytest.param(
                "/",
                id="equivalent-posix-double-root",
                marks=pytest.mark.skipif(
                    Path("//").anchor != "//" or not Path("//").samefile("/"),
                    reason="Double-slash POSIX root does not alias the ordinary root",
                ),
            ),
        ],
    )
    def test_copied_image_reference_survives_relocation(
        self, tmp_path: Path, extra_root_slash: str
    ) -> None:
        """Moving an export tree preserves the relative link to its copied image."""
        image_path = tmp_path / "source" / "a.png"
        dataset = _dataset_with_image(image_path)
        export_dir = tmp_path / "export"
        annotations_path = extra_root_slash + str(export_dir / "annotations")
        dataset.as_labelme(
            images_directory_path=str(export_dir / "images"),
            annotations_directory_path=annotations_path,
        )
        moved_dir = tmp_path / "moved"

        shutil.move(str(export_dir), moved_dir)

        annotations_dir = moved_dir / "annotations"
        output = json.loads((annotations_dir / "a.json").read_text())
        referenced_image = annotations_dir / output["imagePath"]
        assert referenced_image.resolve() == moved_dir / "images" / "a.png"
        assert referenced_image.read_bytes() == image_path.read_bytes()

    @pytest.mark.skipif(
        not _supports_directory_symlinks(), reason="Directory symlinks unavailable"
    )
    def test_reference_through_annotation_directory_symlink(
        self, tmp_path: Path
    ) -> None:
        """Opening JSON through a directory link or its target finds the same image."""
        image_path = tmp_path / "source" / "a.png"
        dataset = _dataset_with_image(image_path)
        physical_dir = tmp_path / "deep" / "nested" / "annotations"
        physical_dir.mkdir(parents=True)
        annotations_dir = tmp_path / "annotations"
        annotations_dir.symlink_to(physical_dir, target_is_directory=True)

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))

        output = json.loads((annotations_dir / "a.json").read_text())
        assert Path(output["imagePath"]).is_absolute()
        assert (annotations_dir / output["imagePath"]).resolve() == image_path
        assert (physical_dir / output["imagePath"]).resolve() == image_path

    def test_preserves_image_symlink_basename(self, tmp_path: Path) -> None:
        """An image symlink retains its name for basename-based dataset imports."""
        image_path = tmp_path / "source" / "original.png"
        dataset = _dataset_with_image(image_path)
        image_link = image_path.with_name("alias.png")
        try:
            image_link.symlink_to(image_path)
        except OSError:
            pytest.skip("File symlinks unavailable")
        dataset = DetectionDataset(
            classes=dataset.classes,
            images=[str(image_link)],
            annotations={str(image_link): dataset.annotations[str(image_path)]},
        )
        annotations_dir = tmp_path / "annotations"

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))

        output = json.loads((annotations_dir / "alias.json").read_text())
        assert Path(output["imagePath"]).name == "alias.png"
        assert (annotations_dir / output["imagePath"]).resolve() == image_path

    @pytest.mark.parametrize(
        ("relative_reference", "relative_error"),
        [
            pytest.param(None, ValueError("different drive"), id="different-drive"),
            pytest.param("a.png", None, id="relative-path-selects-decoy"),
        ],
    )
    def test_uses_absolute_reference_when_relative_lookup_fails(
        self,
        tmp_path: Path,
        relative_reference: str | None,
        relative_error: ValueError | None,
    ) -> None:
        """The export references the intended image when a relative path cannot."""
        image_path = tmp_path / "source" / "a.png"
        dataset = _dataset_with_image(image_path)
        annotations_dir = tmp_path / "annotations"
        annotations_dir.mkdir()
        Image.new("RGB", (64, 48), color="red").save(annotations_dir / "a.png")

        with patch(
            "supervision.dataset.formats.labelme.os.path.relpath",
            autospec=True,
            return_value=relative_reference,
            side_effect=relative_error,
        ):
            save_labelme_annotations(
                dataset=dataset, annotations_directory_path=str(annotations_dir)
            )

        output = json.loads((annotations_dir / "a.json").read_text())
        assert Path(output["imagePath"]) == image_path

    def test_float_coordinates_round_trip(self, tmp_path: Path) -> None:
        """Sub-pixel float coordinates are preserved across a save-load cycle."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        xyxy = np.array([[10.7, 20.3, 30.1, 40.9]], dtype=np.float32)
        image_paths = [str(images_dir / "a.jpg")]
        annotations = {
            image_paths[0]: Detections(xyxy=xyxy, class_id=np.array([0], dtype=int))
        }
        dataset = DetectionDataset(
            classes=["dog"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        _, _, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        np.testing.assert_array_almost_equal(
            loaded[str(images_dir / "a.jpg")].xyxy, xyxy, decimal=4
        )

    def test_multi_class_id_ordering(self, tmp_path: Path) -> None:
        """Class IDs are preserved correctly across a multi-class save-load cycle."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        for name in ["a.jpg", "b.jpg"]:
            _write_image(images_dir / name, 64, 48)
        image_paths = [str(images_dir / "a.jpg"), str(images_dir / "b.jpg")]
        annotations = {
            image_paths[0]: Detections(
                xyxy=np.array([[1, 1, 10, 10], [11, 11, 20, 20]], dtype=np.float32),
                class_id=np.array([0, 1], dtype=int),
            ),
            image_paths[1]: Detections(
                xyxy=np.array([[5, 5, 30, 30]], dtype=np.float32),
                class_id=np.array([2], dtype=int),
            ),
        }
        dataset = DetectionDataset(
            classes=["ant", "cat", "zebra"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        classes, _, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        assert classes == ["ant", "cat", "zebra"]
        np.testing.assert_array_equal(
            loaded[image_paths[0]].class_id, np.array([0, 1], dtype=int)
        )
        np.testing.assert_array_equal(
            loaded[image_paths[1]].class_id, np.array([2], dtype=int)
        )

    def test_mask_iou_above_threshold(self, tmp_path: Path) -> None:
        """Mask round-trip preserves mask with IoU >= 0.95."""
        images_dir = tmp_path / "images"
        annotations_dir = tmp_path / "annotations"
        _write_image(images_dir / "a.jpg", 64, 48)
        mask = np.zeros((1, 48, 64), dtype=bool)
        mask[0, 10:30, 10:30] = True
        image_paths = [str(images_dir / "a.jpg")]
        annotations = {
            image_paths[0]: Detections(
                xyxy=np.array([[10, 10, 30, 30]], dtype=np.float32),
                class_id=np.array([0], dtype=int),
                mask=mask,
            )
        }
        dataset = DetectionDataset(
            classes=["cat"], images=image_paths, annotations=annotations
        )

        dataset.as_labelme(annotations_directory_path=str(annotations_dir))
        _, _, loaded = load_labelme_annotations(
            images_directory_path=str(images_dir),
            annotations_directory_path=str(annotations_dir),
        )

        loaded_mask = loaded[image_paths[0]].mask
        assert loaded_mask is not None
        original, reloaded = mask[0], loaded_mask[0]
        intersection = float((original & reloaded).sum())
        union = float((original | reloaded).sum())
        iou = intersection / union
        assert iou >= 0.95, f"mask round-trip IoU {iou:.4f} below threshold"


def test_raises_on_duplicate_image_stems(tmp_path: Path) -> None:
    """Images sharing a stem would overwrite each other's .json and are rejected."""
    image_paths = ["dir_a/img.jpg", "dir_b/img.jpg"]
    dataset = DetectionDataset(
        classes=["object"],
        images=image_paths,
        annotations={path: Detections.empty() for path in image_paths},
    )

    with pytest.raises(ValueError, match="LabelMe annotation file"):
        save_labelme_annotations(
            dataset=dataset,
            annotations_directory_path=str(tmp_path / "annotations"),
        )


@pytest.mark.parametrize(
    "image_shape",
    [
        pytest.param((16, 24), id="grayscale"),
        pytest.param((16, 24, 3), id="color"),
    ],
)
@pytest.mark.parametrize("with_mask", [False, True])
def test_preserves_dimensions_geometry_and_source_image(
    tmp_path: Path, image_shape: tuple[int, ...], with_mask: bool
) -> None:
    """Grayscale and color images export boxes and masks without pixel changes."""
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

    dataset.as_labelme(annotations_directory_path=str(tmp_path))

    output = json.loads((tmp_path / "image.json").read_text())
    assert output["imageWidth"] == 24
    assert output["imageHeight"] == 16
    assert len(output["shapes"]) == 1
    shape = output["shapes"][0]
    assert shape["label"] == "object"
    if with_mask:
        assert shape["shape_type"] == "polygon"
        assert sorted(shape["points"]) == [[3, 2], [3, 10], [15, 2], [15, 10]]
    else:
        assert shape["shape_type"] == "rectangle"
        assert shape["points"] == [[3, 2], [15, 10]]
    assert image_path.read_bytes() == original_bytes


class TestLabelMePointValidation:
    """`labelme_shapes_to_detections` rejects invalid point arrays cleanly."""

    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param(UnreadableClassArray, id="unreadable-class"),
            pytest.param(UnreadableDtypeArray, id="unreadable-dtype"),
        ],
    )
    @pytest.mark.parametrize("dtype", [np.int64, object])
    def test_accepts_unmasked_array_subclass_row(
        self, kind: type[np.ndarray], dtype: type
    ) -> None:
        """An unmasked row converts even when its class or dtype cannot be read."""
        row = np.array([1, 2], dtype=dtype).view(kind)
        shape = {"label": "cat", "shape_type": "rectangle", "points": [row, [5, 6]]}

        detections = labelme_shapes_to_detections(
            shapes=[shape],
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=False,
        )

        np.testing.assert_array_equal(detections.xyxy, [[1, 2, 5, 6]])

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_accepts_temporal_matrix_with_unreadable_class(self) -> None:
        """A date matrix converts without its reported class being read."""
        dates = np.array([[1, 2], [5, 6]], dtype="datetime64[D]")
        points = dates.view(UnreadableClassArray)
        shape = {"label": "cat", "shape_type": "rectangle", "points": points}

        detections = labelme_shapes_to_detections(
            shapes=[shape],
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=False,
        )

        np.testing.assert_array_equal(detections.xyxy, [[1, 2, 5, 6]])

    @pytest.mark.parametrize(
        ("points", "match"),
        [
            pytest.param([[0, 0], [5]], "malformed points", id="ragged-points"),
            pytest.param(
                BrokenIterationList([1, 2]), "malformed points", id="broken-iterator"
            ),
            pytest.param(SelfNestingSequence(), "malformed points", id="self-nesting"),
            pytest.param(
                object_box_with_cell(BrokenIterationList([1])).reshape(2, 2),
                "malformed points",
                id="broken-list-cell",
            ),
            pytest.param(
                object_box_with_cell(EndlessSequence()).reshape(2, 2),
                "malformed points",
                id="endless-sequence-cell",
            ),
            pytest.param(
                [np.ma.array([1, 2], mask=[True, False]).view(_FilledRow), [5, 6]],
                "masked",
                id="filled-iterator",
            ),
            pytest.param(
                [memoryview(bytes(4)).cast("B", (2, 2))],
                r"expected an \(N, 2\) array",
                id="multidimensional-memoryview",
            ),
            pytest.param([1, 2], r"got shape \(2,\)", id="flat-list"),
            pytest.param(
                np.ma.array([[1, 2], [5, 6]], mask=[[True, False], [False, False]]),
                "masked",
                id="masked-array",
            ),
            pytest.param(
                MaskForwardingProxy(
                    np.ma.array([[1, 2], [5, 6]], mask=[[True, False], [False, False]])
                ),
                "masked",
                id="mask-forwarding-proxy",
            ),
            pytest.param(
                [np.ma.array([1, 2], mask=[True, False]), [5, 6]],
                "masked",
                id="list-with-masked-row",
            ),
            pytest.param(
                ((1, 2), np.ma.array([5, 6], mask=[False, True])),
                "masked",
                id="tuple-with-masked-row",
            ),
            pytest.param(
                [[np.ma.array(1, mask=True), 2], [5, 6]],
                "masked",
                id="masked-scalar",
            ),
            pytest.param(
                [[np.ma.masked, 2], [5, 6]],
                "masked",
                id="masked-constant",
            ),
            pytest.param(
                [_FilledListRow([np.ma.masked, 2]), [5, 6]],
                "masked",
                id="masked-stored-list-row",
            ),
            pytest.param(
                [[np.array([1]), 2], [5, 6]],
                "malformed points",
                id="wrapped-mix",
                # NumPy 1.x builds a ragged object array here and accepts it.
                marks=pytest.mark.skipif(
                    np.lib.NumpyVersion(np.__version__) < "2.0.0",
                    reason="NumPy 1.x accepts a ragged point list",
                ),
            ),
            pytest.param(
                [[0, 0], [5 + 1j, 5]],
                "complex point coordinates",
                id="complex-points",
            ),
            pytest.param(
                np.array([[0, 0], [np.array(2 + 3j), 5]], dtype=object),
                "complex point coordinates",
                id="wrapped-complex-point",
            ),
            pytest.param(
                np.array([["NaT", 0], [5, 5]], dtype="datetime64[D]"),
                "NaT point coordinate",
                id="datetime-nat-point",
            ),
            pytest.param([[0, 0], ["bad", 5]], "malformed points", id="non-numeric"),
            pytest.param(
                [[float("nan"), 0], [5, 5]],
                "non-finite or overflowing",
                id="nan-point",
            ),
            pytest.param(
                [[0, 0], [float("inf"), 5]],
                "non-finite or overflowing",
                id="inf-point",
            ),
            pytest.param(
                [[0, 0], [1e308, 5]],
                "non-finite or overflowing",
                id="float32-overflow",
            ),
        ],
    )
    def test_rejects_invalid_rectangle_points(
        self,
        points: Any,
        match: str,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Missing, non-real, non-numeric, and out-of-range points raise."""
        shapes = [{"label": "cat", "shape_type": "rectangle", "points": points}]

        with pytest.raises(ValueError, match=match):
            labelme_shapes_to_detections(
                shapes=shapes,
                class_to_index={"cat": 0},
                resolution_wh=(10, 10),
                with_masks=False,
            )

        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
        mask_warnings = [
            w for w in recwarn if "converting a masked element" in str(w.message)
        ]
        assert match != "masked" or not mask_warnings

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "points",
        [
            pytest.param([[True, False], [5, 6]], id="bool-points"),
            pytest.param(
                np.array([[np.bool_(True), 0], [5, 6]], dtype=object),
                id="object-bool-point",
            ),
            pytest.param(np.array([[1, 0], [5, 6]], dtype=complex), id="complex-array"),
            pytest.param(
                np.array([[np.array(True), 0], [5, 6]], dtype=object),
                id="wrapped-bool-point",
            ),
            pytest.param(
                np.array([[np.array(1 + 0j), 0], [5, 6]], dtype=object),
                id="wrapped-complex-point",
            ),
            pytest.param(
                np.array([[1, 0], [5, 6]], dtype="timedelta64[ns]"),
                id="timedelta-array",
            ),
            pytest.param(
                np.array([[1, 0], [5, 6]], dtype="datetime64[D]"), id="datetime-array"
            ),
            pytest.param(
                [[np.timedelta64(1, "ns"), 0], [5, 6]], id="timedelta-element"
            ),
        ],
    )
    def test_deprecated_coordinate_types_keep_their_real_value(
        self, points: Any
    ) -> None:
        """Deprecated point types keep their 0.34.1 values."""
        shapes = [{"label": "cat", "shape_type": "rectangle", "points": points}]

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=False,
        )

        np.testing.assert_array_equal(result.xyxy, [[1, 0, 5, 6]])

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "points",
        [
            pytest.param(
                [
                    [np.timedelta64(1, "D"), np.timedelta64(2, "h")],
                    [np.timedelta64(3, "D"), np.timedelta64(4, "h")],
                ],
                id="mixed-timedelta-units",
            ),
            pytest.param(
                [
                    [np.datetime64(1, "D"), np.datetime64(2, "h")],
                    [np.datetime64(3, "D"), np.datetime64(4, "h")],
                ],
                id="mixed-datetime-units",
            ),
        ],
    )
    def test_mixed_unit_temporal_points_keep_their_stored_counts(
        self, points: Any
    ) -> None:
        """Each date or time point keeps its own count instead of a common unit."""
        shapes = [{"label": "cat", "shape_type": "rectangle", "points": points}]

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=False,
        )

        np.testing.assert_array_equal(result.xyxy, [[1, 2, 3, 4]])

    def test_text_coordinate_does_not_round_neighboring_float16(self) -> None:
        """A numeric string among NumPy floats leaves the other values exact."""
        shapes = [
            {
                "label": "cat",
                "shape_type": "rectangle",
                "points": [[np.float16(10008), 0], ["1", 6]],
            }
        ]

        result = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=False,
        )

        np.testing.assert_array_equal(result.xyxy, [[1, 0, 10008, 6]])

    def test_large_finite_polygon_mask_emits_no_cast_warning(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        """Finite vertices beyond `int32` clip safely without `RuntimeWarning`."""
        shapes = [
            {
                "label": "cat",
                "shape_type": "polygon",
                "points": [[0, 0], [1e20, 0], [1e20, 1e20], [0, 1e20]],
            }
        ]

        detections = labelme_shapes_to_detections(
            shapes=shapes,
            class_to_index={"cat": 0},
            resolution_wh=(10, 10),
            with_masks=True,
        )

        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == (1, 10, 10)
        assert detections.mask.all()
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
