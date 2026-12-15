from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

from supervision.config import (
    CLASS_NAME_DATA_FIELD,
    KEYPOINT_VISIBILITY_DATA_FIELD,
    XYXY_DATA_FIELD,
)
from supervision.dataset.core import KeyPointsDataset
from supervision.key_points.core import KeyPoints


def _key_points(class_id: int = 0, keypoint_count: int = 2) -> KeyPoints:
    """Build a single-skeleton annotation with ascending coordinates."""
    xy = np.arange(keypoint_count * 2, dtype=np.float32).reshape(1, keypoint_count, 2)
    return KeyPoints(xy=xy, class_id=np.array([class_id]))


def _dataset(
    image_paths: list[str],
    classes: list[str] | None = None,
    class_ids: list[int] | None = None,
    keypoint_count: int = 2,
    flip_idx: list[int] | None = None,
) -> KeyPointsDataset:
    """Build a dataset whose annotations are one skeleton per image."""
    resolved_classes = ["person"] if classes is None else classes
    resolved_ids = [0] * len(image_paths) if class_ids is None else class_ids
    return KeyPointsDataset(
        classes=resolved_classes,
        images=image_paths,
        annotations={
            path: _key_points(class_id=class_id, keypoint_count=keypoint_count)
            for path, class_id in zip(image_paths, resolved_ids)
        },
        keypoint_count=keypoint_count,
        flip_idx=flip_idx,
    )


def _key_points_with_empty_visible() -> KeyPoints:
    """Build a skeleton whose `visible` array was replaced by one without rows."""
    key_points = KeyPoints(
        xy=np.zeros((1, 2, 2), dtype=np.float32), class_id=np.array([0])
    )
    key_points.visible = np.empty((0, 2), dtype=bool)
    return key_points


class TestKeyPointsDatasetInit:
    """Tests for the checks applied when a keypoint dataset is built."""

    def test_assigns_class_names_from_class_id(self) -> None:
        """Each annotation gains the class name matching its class id."""
        dataset = _dataset(["a.png"], classes=["cat", "dog"], class_ids=[1])

        names = dataset.annotations["a.png"].payload[CLASS_NAME_DATA_FIELD]

        np.testing.assert_array_equal(names, np.array(["dog"]))

    def test_does_not_mutate_annotations_passed_in(self) -> None:
        """Annotations are deep-copied, so the caller's objects are untouched."""
        annotation = _key_points()
        KeyPointsDataset(
            classes=["person"],
            images=["a.png"],
            annotations={"a.png": annotation},
            keypoint_count=2,
        )

        assert CLASS_NAME_DATA_FIELD not in annotation.payload

    def test_drops_duplicate_image_paths(self) -> None:
        """A repeated image path is kept once, in its first position."""
        dataset = KeyPointsDataset(
            classes=["person"],
            images=["a.png", "a.png"],
            annotations={"a.png": _key_points()},
            keypoint_count=2,
        )

        assert dataset.image_paths == ["a.png"]

    @pytest.mark.parametrize(
        ("annotations", "keypoint_count", "match"),
        [
            # Every image needs an annotation entry and the reverse.
            pytest.param(
                {"b.png": _key_points()}, 2, "must match", id="images-mismatch"
            ),
            pytest.param(
                {"a.png": _key_points(keypoint_count=2)},
                17,
                "declares 17",
                id="foreign-keypoint-count",
            ),
            # The message names the offending image and range.
            pytest.param(
                {"a.png": _key_points(class_id=4)},
                2,
                r"outside the valid range \[0, 0\]",
                id="class-id-outside-class-list",
            ),
            # A float class_id names its image instead of failing inside numpy.
            pytest.param(
                {
                    "a.png": KeyPoints(
                        xy=np.zeros((1, 2, 2), dtype=np.float32),
                        class_id=np.array([0.0]),
                    )
                },
                2,
                "non-integer class_id",
                id="non-integer-class-id",
            ),
            # Non-empty key points without a class id cannot become YOLO pose labels.
            pytest.param(
                {"a.png": KeyPoints(xy=np.zeros((1, 2, 2), dtype=np.float32))},
                2,
                r"'a\.png' holds 1 skeletons but no",
                id="skeletons-without-class-id",
            ),
        ],
    )
    def test_rejects_inconsistent_annotations(
        self, annotations: dict[str, KeyPoints], keypoint_count: int, match: str
    ) -> None:
        """Annotations that disagree with the images, shape or classes are refused."""
        with pytest.raises(ValueError, match=match):
            KeyPointsDataset(
                classes=["person"],
                images=["a.png"],
                annotations=annotations,
                keypoint_count=keypoint_count,
            )

    @pytest.mark.parametrize(
        ("shape_arguments", "match"),
        [
            # A skeleton holds at least one keypoint.
            pytest.param(
                {"keypoint_count": 0}, "positive integer", id="zero-keypoint-count"
            ),
            pytest.param(
                {"keypoint_count": -1},
                "positive integer",
                id="negative-keypoint-count",
            ),
            # A boolean or float keypoint count is refused rather than coerced.
            pytest.param(
                {"keypoint_count": True},
                "positive integer",
                id="boolean-keypoint-count",
            ),
            pytest.param(
                {"keypoint_count": 2.0}, "positive integer", id="float-keypoint-count"
            ),
            # YOLO pose stores two or three values per keypoint, nothing else.
            pytest.param(
                {"keypoint_count": 2, "value_dim": 1},
                "must be 2 or 3",
                id="value-dim-one",
            ),
            pytest.param(
                {"keypoint_count": 2, "value_dim": 4},
                "must be 2 or 3",
                id="value-dim-four",
            ),
        ],
    )
    def test_rejects_invalid_keypoint_shape(
        self, shape_arguments: dict[str, Any], match: str
    ) -> None:
        """A keypoint count or value dimension the format cannot hold is refused."""
        with pytest.raises(ValueError, match=match):
            KeyPointsDataset(
                classes=["person"],
                images=[],
                annotations={},
                **shape_arguments,
            )

    def test_stores_numpy_keypoint_count_as_python_int(self) -> None:
        """A NumPy integer count is kept as a plain int that YAML writes plainly."""
        dataset = KeyPointsDataset(
            classes=["person"],
            images=[],
            annotations={},
            keypoint_count=np.int64(2),
            value_dim=np.int64(3),
        )

        assert type(dataset.keypoint_count) is int
        assert type(dataset.value_dim) is int

    @pytest.mark.parametrize(
        "annotation",
        [
            pytest.param(KeyPoints.empty(), id="key-points-empty"),
            pytest.param(
                KeyPoints(xy=np.empty((0, 2, 2), dtype=np.float32)),
                id="zero-length-without-class-id",
            ),
        ],
    )
    def test_accepts_empty_key_points_without_class_ids(
        self, annotation: KeyPoints
    ) -> None:
        """An image with no skeletons needs no class id."""
        dataset = KeyPointsDataset(
            classes=["person"],
            images=["a.png"],
            annotations={"a.png": annotation},
            keypoint_count=2,
        )

        assert len(dataset.annotations["a.png"]) == 0


class TestKeyPointsDatasetSequence:
    """Tests for length, indexing and iteration."""

    def test_len_counts_images(self) -> None:
        """The dataset length is its image count."""
        dataset = _dataset(["a.png", "b.png"])

        assert len(dataset) == 2

    def test_getitem_returns_path_image_and_annotation(self, tmp_path: Path) -> None:
        """Indexing reads the image from disk and pairs it with its annotation."""
        image_path = tmp_path / "a.png"
        Image.new("RGB", (20, 10)).save(image_path)
        dataset = _dataset([str(image_path)])

        path, image, annotation = dataset[0]

        assert path == str(image_path)
        assert image.shape == (10, 20, 3)
        assert len(annotation) == 1

    def test_iter_yields_every_image(self, tmp_path: Path) -> None:
        """Iteration walks all images in order."""
        paths = []
        for stem in ("a", "b"):
            image_path = tmp_path / f"{stem}.png"
            Image.new("RGB", (20, 10)).save(image_path)
            paths.append(str(image_path))
        dataset = _dataset(paths)

        assert [path for path, _, _ in dataset] == paths

    def test_getitem_reports_unreadable_image(self, tmp_path: Path) -> None:
        """A path that is not an image names itself in the error."""
        missing = tmp_path / "missing.png"
        dataset = _dataset([str(missing)])

        with pytest.raises(ValueError, match="Could not read image"):
            dataset[0]


class TestKeyPointsDatasetEquality:
    """Tests for how two keypoint datasets are compared."""

    def test_equal_datasets_compare_equal(self) -> None:
        """Two datasets built from the same inputs are equal."""
        assert _dataset(["a.png"]) == _dataset(["a.png"])

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param({"classes": ["dog"]}, id="classes"),
            pytest.param({"keypoint_count": 3}, id="keypoint-count"),
        ],
    )
    def test_differing_fields_compare_unequal(self, other: dict[str, Any]) -> None:
        """A difference in any compared field makes the datasets unequal."""
        base = _dataset(["a.png"])
        changed = _dataset(
            ["a.png"],
            classes=other.get("classes"),
            keypoint_count=other.get("keypoint_count", 2),
        )

        assert base != changed

    def test_other_types_compare_unequal(self) -> None:
        """Comparing against a non-dataset returns False rather than raising."""
        assert _dataset(["a.png"]) != "not a dataset"


class TestKeyPointsDatasetSplit:
    """Tests for splitting a keypoint dataset in two."""

    def test_split_partitions_every_image(self) -> None:
        """The two parts together hold each image exactly once."""
        dataset = _dataset([f"{i}.png" for i in range(10)])

        train, test = dataset.split(split_ratio=0.7, random_state=0)

        assert len(train) == 7
        assert len(test) == 3
        assert set(train.image_paths) | set(test.image_paths) == set(
            dataset.image_paths
        )

    def test_split_carries_shape_forward(self) -> None:
        """Both parts keep the keypoint shape of the source dataset."""
        dataset = KeyPointsDataset(
            classes=["person"],
            images=["a.png", "b.png"],
            annotations={
                "a.png": _key_points(keypoint_count=3),
                "b.png": _key_points(keypoint_count=3),
            },
            keypoint_count=3,
            value_dim=2,
        )

        train, test = dataset.split(split_ratio=0.5, random_state=0)

        assert (train.keypoint_count, train.value_dim) == (3, 2)
        assert (test.keypoint_count, test.value_dim) == (3, 2)

    @pytest.mark.parametrize(
        "split_ratio",
        [
            -0.2,
            1.2,
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="inf"),
        ],
    )
    def test_split_rejects_ratio_outside_zero_to_one(self, split_ratio: float) -> None:
        """A ratio that is not a finite number in [0, 1] raises."""
        dataset = _dataset([f"{i}.png" for i in range(4)])

        with pytest.raises(ValueError, match=r"inclusive range \[0, 1\]"):
            dataset.split(split_ratio=split_ratio)

    def test_split_does_not_mutate_source(self) -> None:
        """Splitting leaves the original dataset intact."""
        dataset = _dataset([f"{i}.png" for i in range(4)])

        dataset.split(split_ratio=0.5, random_state=0)

        assert len(dataset) == 4


class TestKeyPointsDatasetMerge:
    """Tests for merging keypoint datasets."""

    def test_merge_unions_classes_and_remaps_class_ids(self) -> None:
        """Class lists are merged and each class id is renumbered to match."""
        first = _dataset(["a.png"], classes=["cat"], class_ids=[0])
        second = _dataset(["b.png"], classes=["dog"], class_ids=[0])

        merged = KeyPointsDataset.merge([first, second])

        assert merged.classes == ["cat", "dog"]
        np.testing.assert_array_equal(
            merged.annotations["b.png"].class_id, np.array([1])
        )

    def test_merge_keeps_every_image(self) -> None:
        """The merged dataset holds the images of all its inputs."""
        first = _dataset(["a.png"])
        second = _dataset(["b.png"])

        merged = KeyPointsDataset.merge([first, second])

        assert merged.image_paths == ["a.png", "b.png"]

    @pytest.mark.parametrize(
        ("datasets", "match"),
        [
            # There is no dataset to return for an empty input.
            pytest.param([], "empty list", id="empty-list"),
            # Skeletons of different sizes cannot share one dataset.
            pytest.param(
                [
                    _dataset(["a.png"], keypoint_count=2),
                    _dataset(["b.png"], keypoint_count=3),
                ],
                "different keypoint counts",
                id="differing-keypoint-counts",
            ),
            # Two and three values per keypoint cannot be merged.
            pytest.param(
                [
                    KeyPointsDataset(
                        classes=["person"],
                        images=["a.png"],
                        annotations={"a.png": _key_points()},
                        keypoint_count=2,
                        value_dim=2,
                    ),
                    KeyPointsDataset(
                        classes=["person"],
                        images=["b.png"],
                        annotations={"b.png": _key_points()},
                        keypoint_count=2,
                        value_dim=3,
                    ),
                ],
                "different `value_dim`",
                id="differing-value-dims",
            ),
            # An image appearing in two datasets is ambiguous, so it is an error.
            pytest.param(
                [_dataset(["a.png"]), _dataset(["a.png"])],
                "not unique",
                id="repeated-image-path",
            ),
            # Datasets that disagree on which keypoint is which cannot merge.
            pytest.param(
                [
                    _dataset(["a.png"], flip_idx=[0, 1]),
                    _dataset(["b.png"], flip_idx=[1, 0]),
                ],
                "different `flip_idx`",
                id="differing-flip-idx",
            ),
        ],
    )
    def test_merge_rejects_incompatible_datasets(
        self, datasets: list[KeyPointsDataset], match: str
    ) -> None:
        """Inputs that cannot form one consistent dataset are refused."""
        with pytest.raises(ValueError, match=match):
            KeyPointsDataset.merge(datasets)

    def test_merge_keeps_empty_annotation_without_class_id(self) -> None:
        """An empty annotation without class ids has nothing to remap and is kept."""
        empty = KeyPointsDataset(
            classes=["dog"],
            images=["b.png"],
            annotations={"b.png": KeyPoints(xy=np.empty((0, 2, 2), dtype=np.float32))},
            keypoint_count=2,
        )

        merged = KeyPointsDataset.merge([_dataset(["a.png"]), empty])

        assert merged.image_paths == ["a.png", "b.png"]
        assert len(merged.annotations["b.png"]) == 0


class TestKeyPointsDatasetExport:
    """Tests for writing a keypoint dataset back to disk."""

    def test_rejects_colliding_label_names_before_writing(self, tmp_path: Path) -> None:
        """Images sharing a label name are refused with nothing left on disk."""
        image_paths = []
        for name in ("a.png", "a.jpg"):
            image_path = tmp_path / name
            Image.new("RGB", (20, 10)).save(image_path)
            image_paths.append(str(image_path))
        dataset = _dataset(image_paths)
        output = tmp_path / "out"

        with pytest.raises(ValueError, match="YOLO pose annotation"):
            dataset.as_yolo(
                images_directory_path=str(output / "images"),
                annotations_directory_path=str(output / "labels"),
            )

        assert not output.exists()

    def test_writes_labels_without_decoding_images(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Labels are normalized against the header size; no image is decoded."""
        image_path = tmp_path / "a.png"
        Image.new("RGB", (20, 10)).save(image_path)
        dataset = _dataset([str(image_path)])

        def _refuse_decoding(self: KeyPointsDataset, image_path: str) -> None:
            """Fail the test if the writer decodes an image."""
            raise AssertionError(f"decoded {image_path}")

        monkeypatch.setattr(KeyPointsDataset, "_get_image", _refuse_decoding)
        labels = tmp_path / "labels"

        dataset.as_yolo(annotations_directory_path=str(labels))

        # Keypoints (0, 1) and (2, 3) span a 2 x 2 box centred at (1, 2) in 20 x 10.
        assert (labels / "a.txt").read_text().split()[:5] == [
            "0",
            "0.05",
            "0.2",
            "0.1",
            "0.2",
        ]

    def test_reports_unreadable_image_as_loader_does(self, tmp_path: Path) -> None:
        """A file that is no image fails with the PIL error the loader raises."""
        image_path = tmp_path / "a.png"
        image_path.write_bytes(b"not an image")
        dataset = _dataset([str(image_path)])

        with pytest.raises(UnidentifiedImageError):
            dataset.as_yolo(annotations_directory_path=str(tmp_path / "labels"))

    def test_rejects_replaced_annotation_without_class_id_before_writing(
        self, tmp_path: Path
    ) -> None:
        """An annotation swapped in after construction fails with nothing written."""
        image_path = tmp_path / "a.png"
        Image.new("RGB", (20, 10)).save(image_path)
        dataset = _dataset([str(image_path)])
        dataset.annotations[str(image_path)] = KeyPoints(
            xy=np.zeros((1, 2, 2), dtype=np.float32)
        )
        output = tmp_path / "out"

        with pytest.raises(ValueError, match="no class_id"):
            dataset.as_yolo(
                images_directory_path=str(output / "images"),
                annotations_directory_path=str(output / "labels"),
            )

        assert not output.exists()

    @pytest.mark.parametrize(
        ("replacement", "match"),
        [
            pytest.param(
                KeyPoints(
                    xy=np.zeros((1, 2, 2), dtype=np.float32),
                    class_id=np.array([0]),
                    payload={KEYPOINT_VISIBILITY_DATA_FIELD: np.array([2.0])},
                ),
                r"b\.png",
                id="one-dimensional-visibility",
            ),
            pytest.param(
                KeyPoints(
                    xy=np.zeros((1, 2, 2), dtype=np.float32),
                    class_id=np.array([0]),
                    payload={XYXY_DATA_FIELD: np.array([[np.nan, 0.0, 2.0, 2.0]])},
                ),
                r"b\.png",
                id="nan-box",
            ),
            pytest.param(
                KeyPoints(
                    xy=np.zeros((1, 2, 2), dtype=np.float32),
                    class_id=np.array([0]),
                    payload={XYXY_DATA_FIELD: np.array([[-1e308, 0.0, 1e308, 2.0]])},
                ),
                r"b\.png",
                id="overflowing-box-extent",
            ),
            # A `visible` array that no longer matches the skeletons fails up front.
            pytest.param(
                _key_points_with_empty_visible(),
                r"b\.png.*visible",
                id="visible-array-without-rows",
            ),
        ],
    )
    def test_rejects_malformed_replacement_before_writing(
        self, tmp_path: Path, replacement: KeyPoints, match: str
    ) -> None:
        """Box or visibility data the loader would refuse fails with nothing written."""
        image_paths = []
        for name in ("a.png", "b.png"):
            Image.new("RGB", (20, 10)).save(tmp_path / name)
            image_paths.append(str(tmp_path / name))
        dataset = _dataset(image_paths)
        dataset.annotations[image_paths[1]] = replacement
        output = tmp_path / "out"

        with pytest.raises(ValueError, match=match):
            dataset.as_yolo(
                images_directory_path=str(output / "images"),
                annotations_directory_path=str(output / "labels"),
            )

        assert not output.exists()

    @pytest.mark.parametrize(
        ("coordinates", "class_id", "error"),
        [
            pytest.param([np.nan, 2.0], np.array([0]), "coordinates", id="nan-x"),
            pytest.param([1.0, np.inf], np.array([0]), "coordinates", id="infinite-y"),
            pytest.param(
                [1.0, 2.0], np.array([0.9]), "class_id", id="fractional-class"
            ),
            pytest.param([1.0, 2.0], np.array([1]), "class_id", id="unknown-class"),
            pytest.param([1.0, 2.0], np.array([-1]), "class_id", id="negative-class"),
            pytest.param(
                [1.0, 2.0],
                np.array([np.timedelta64(0, "ms")]),
                "class_id",
                id="duration-is-not-class",
            ),
            pytest.param(
                [1.0, 2.0], np.empty(0, dtype=int), "class_id", id="missing-class-row"
            ),
        ],
    )
    def test_rejects_invalid_pose_rows_before_writing(
        self, tmp_path: Path, coordinates: list[float], class_id: Any, error: str
    ) -> None:
        """A bad second annotation leaves all requested outputs untouched."""
        first_image = tmp_path / "a.png"
        second_image = tmp_path / "b.png"
        Image.new("RGB", (20, 10)).save(first_image)
        Image.new("RGB", (20, 10)).save(second_image)
        dataset = _dataset([str(first_image), str(second_image)])
        replacement = KeyPoints(
            xy=np.array([[coordinates, [4.0, 5.0]]], dtype=np.float32),
            class_id=np.array([0]),
            payload={XYXY_DATA_FIELD: np.array([[0.0, 0.0, 10.0, 8.0]])},
        )
        replacement.class_id = class_id
        dataset.annotations[str(second_image)] = replacement
        output = tmp_path / "out"

        with pytest.raises(ValueError, match=rf"b\.png.*{error}"):
            dataset.as_yolo(
                images_directory_path=str(output / "images"),
                annotations_directory_path=str(output / "labels"),
                data_yaml_path=str(output / "data.yaml"),
            )

        assert not output.exists()


class TestKeyPointsDatasetFlipIdx:
    """Tests for the `flip_idx` keypoint permutation on the dataset."""

    @pytest.mark.parametrize(
        ("keypoint_count", "flip_idx"),
        [
            # A `flip_idx` that would drop or duplicate a joint is refused.
            pytest.param(3, [0, 1, 1], id="duplicated-joint"),
            pytest.param(2, [True, False], id="booleans"),
            pytest.param(2, [1.0, 0.0], id="floats"),
            pytest.param(2, np.array([True, False]), id="boolean-array"),
            pytest.param(2, np.array([1.0, 0.0]), id="float-array"),
            pytest.param(2, [0, 2], id="out-of-range"),
            pytest.param(2, "10", id="string"),
            pytest.param(2, 1, id="scalar-integer"),
            pytest.param(2, True, id="scalar-boolean"),
        ],
    )
    def test_rejects_flip_idx_loader_would_refuse(
        self, keypoint_count: int, flip_idx: Any
    ) -> None:
        """Booleans, floats and non-permutations fail here as they fail on reload."""
        with pytest.raises(ValueError, match="permutation"):
            KeyPointsDataset(
                classes=["person"],
                images=[],
                annotations={},
                keypoint_count=keypoint_count,
                flip_idx=flip_idx,
            )

    @pytest.mark.parametrize(
        "flip_idx",
        [
            pytest.param(np.array([1, 0]), id="int64-array"),
            pytest.param([np.int64(1), np.int64(0)], id="numpy-integers"),
            pytest.param((1, 0), id="tuple"),
        ],
    )
    def test_stores_integer_flip_idx_as_python_ints(self, flip_idx: Any) -> None:
        """NumPy integers are accepted and kept as a list of plain ints."""
        dataset = KeyPointsDataset(
            classes=["person"],
            images=[],
            annotations={},
            keypoint_count=2,
            flip_idx=flip_idx,
        )

        assert dataset.flip_idx == [1, 0]
        assert all(type(value) is int for value in dataset.flip_idx)

    def test_split_carries_flip_idx_to_both_parts(self) -> None:
        """Both halves of a split keep the permutation of the source."""
        dataset = _dataset(["a.png", "b.png"], flip_idx=[1, 0])

        train, test = dataset.split(split_ratio=0.5, random_state=0)

        assert train.flip_idx == [1, 0]
        assert test.flip_idx == [1, 0]

    def test_merge_keeps_shared_flip_idx(self) -> None:
        """A permutation common to every input survives the merge."""
        first = _dataset(["a.png"], flip_idx=[1, 0])
        second = _dataset(["b.png"], flip_idx=[1, 0])

        merged = KeyPointsDataset.merge([first, second])

        assert merged.flip_idx == [1, 0]

    def test_differing_flip_idx_compares_unequal(self) -> None:
        """Equality is sensitive to the permutation."""
        first = _dataset(["a.png"])
        second = _dataset(["a.png"], flip_idx=[1, 0])

        assert first != second
