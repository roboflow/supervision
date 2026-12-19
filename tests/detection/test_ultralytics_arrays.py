from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from supervision import _cv2 as cv2
from supervision._cv2._image import _resize
from supervision.classification.core import Classifications
from supervision.config import CLASS_NAME_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.inference import adapters
from supervision.key_points.core import KeyPoints
from tests.helpers import peak_traced_bytes


class _Tensor:
    """Emulate the tensor methods used by Ultralytics adapters."""

    def __init__(self, data: np.ndarray) -> None:
        """Keep the property values returned by the model."""
        self.data = data

    def cpu(self) -> "_Tensor":
        """Return the CPU tensor stand-in."""
        return self

    def numpy(self) -> np.ndarray:
        """Expose the model property's NumPy values."""
        return self.data

    def numel(self) -> int:
        """Return the tensor's element count."""
        return self.data.size

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the tensor's dimensions."""
        return self.data.shape

    def int(self) -> "_Tensor":
        """Convert tracker IDs as torch's int method does."""
        return _Tensor(self.data.astype(np.int32))


def _property(data: np.ndarray, backend: str) -> Any:
    """Represent the same Ultralytics property as a tensor or NumPy array."""
    return data if backend == "numpy" else _Tensor(data)


def _boxes(backend: str, count: int, tracked: bool = False) -> SimpleNamespace:
    """Build Ultralytics box properties with deterministic coordinates and IDs."""
    return SimpleNamespace(
        xyxy=_property(np.tile([1, 1, 4, 4], (count, 1)).astype(np.float32), backend),
        conf=_property(np.full(count, 0.75, dtype=np.float32), backend),
        cls=_property(np.zeros(count, dtype=np.float32), backend),
        id=_property(np.arange(count, dtype=np.float32), backend) if tracked else None,
    )


class TestUltralyticsArrayResults:
    """Keep tensor and NumPy Results equivalent across the public adapters."""

    @pytest.mark.parametrize(
        ("make_masks", "shape", "eligible"),
        [
            pytest.param(np.float64, (6, 9), True, id="float64"),
            pytest.param(np.float16, (6, 9), False, id="float16"),
            pytest.param(np.bool_, (6, 9), False, id="bool"),
            pytest.param(np.int32, (6, 9), False, id="int32"),
            pytest.param(
                np.asarray, np.array([6, 9], dtype=object), False, id="array-shape"
            ),
            pytest.param(
                np.asarray, (np.int64(6), np.int64(9)), False, id="numpy-dimensions"
            ),
            pytest.param(np.asarray, [6, 9], False, id="list-shape"),
            pytest.param(np.ma.asarray, (6, 9), False, id="array-subclass"),
            pytest.param(lambda a: a[..., None], (6, 9), False, id="extra-axis"),
        ],
    )
    def test_only_uniform_mask_planes_can_share_resized_output(
        self,
        make_masks: Callable[[np.ndarray], np.ndarray],
        shape: Any,
        eligible: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only plain supported masks and integer shape tuples share output."""
        masks = make_masks(np.ones((2, 2, 3), dtype=np.uint8))
        monkeypatch.setattr(cv2, "_IS_CV2_AVAILABLE", True)

        result = adapters._can_stack_resized_masks(masks, shape)

        assert result is eligible

    def test_halfway_pixels_stay_background_without_opencv(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The middle column interpolates to exactly 0.5 and stays background."""
        monkeypatch.setattr(cv2, "_IS_CV2_AVAILABLE", False)
        monkeypatch.setattr(cv2, "resize", _resize)
        data = np.array([[[0, 1], [0, 1]]], dtype=np.uint8)
        results = SimpleNamespace(
            orig_shape=(3, 3), masks=SimpleNamespace(data=_Tensor(data))
        )

        masks = adapters.extract_ultralytics_masks(results)

        assert masks is not None
        assert masks.tolist() == [[[False, False, True]] * 3]

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="Native resize only")
    @pytest.mark.parametrize(
        ("shape", "factory"),
        [
            pytest.param((6, 9), np.asarray, id="resized"),
            pytest.param((6, 9), np.float32, id="float32"),
            pytest.param((6, 9), np.ma.asarray, id="subclass"),
            pytest.param((2, 3), np.asarray, id="original"),
        ],
    )
    def test_masks_keep_distinct_edges_at_both_resolutions(
        self,
        shape: tuple[int, int],
        factory: Callable[[np.ndarray], np.ndarray],
    ) -> None:
        """Distinct edges survive resizing and stacking."""
        data = np.zeros((2, 2, 3), dtype=np.uint8)
        data[0, 0, 0] = data[1, 1, 2] = 1
        original = data.copy()
        results = SimpleNamespace(
            orig_shape=shape, masks=SimpleNamespace(data=_Tensor(factory(data)))
        )
        expected = np.stack(
            [cv2.resize(m.astype(np.float32), shape[::-1]) > 0.5 for m in original]
        )

        masks = adapters.extract_ultralytics_masks(results)

        assert masks is not None
        assert masks[:, 0, 0].tolist() == [True, False]
        assert masks[:, -1, -1].tolist() == [False, True]
        assert not np.shares_memory(masks, data)
        np.testing.assert_array_equal(data, original)
        np.testing.assert_array_equal(masks, expected)

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="Native resize only")
    def test_resized_masks_need_less_memory_than_stacking_planes(self) -> None:
        """Letterboxed masks match full-plane thresholding with less peak memory."""
        data = np.zeros((20, 40, 48), dtype=np.uint8)
        data[:, :4] = 1
        data[::2, 12:20, 6:23] = 1
        data[1::2, 21:31, 27:40] = 1
        results = SimpleNamespace(
            orig_shape=(320, 480), masks=SimpleNamespace(data=data)
        )

        def whole_stack() -> np.ndarray:
            """Resize the cropped float planes and stack their thresholded copies."""
            planes = [
                cv2.resize(m[4:36].astype(np.float32), (480, 320)) > 0.5 for m in data
            ]
            return np.asarray(planes, dtype=bool)

        expected, baseline = peak_traced_bytes(whole_stack)

        masks, peak = peak_traced_bytes(
            lambda: adapters.extract_ultralytics_masks(results)
        )

        assert masks is not None
        np.testing.assert_array_equal(masks, expected)
        assert masks[0, 120, 100]
        assert not masks[1, 120, 100]
        # One stack plus a float plane is about 60% of two stacks for 20 masks.
        assert peak < baseline * 3 // 4

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize("portrait", [False, True])
    @pytest.mark.parametrize("with_boxes", [False, True])
    @pytest.mark.parametrize("inference_height", [32, 640])
    @pytest.mark.parametrize(
        "orig_shape",
        [
            pytest.param((1, 1920), id="one-pixel-axis"),
            pytest.param((2, 4096), id="two-pixel-axis"),
        ],
    )
    def test_restores_thin_letterboxed_masks(
        self,
        backend: str,
        portrait: bool,
        with_boxes: bool,
        inference_height: int,
        orig_shape: tuple[int, int],
    ) -> None:
        """LetterBox's one-pixel content survives padding removal and restoration."""
        masks = np.zeros((1, inference_height, 640), dtype=np.float32)
        top = (inference_height - 1) // 2
        masks[:, top : top + 1] = 1
        if portrait:
            masks = masks.transpose(0, 2, 1)
            orig_shape = orig_shape[::-1]
        original_masks = masks.copy()
        height, width = orig_shape
        xyxy = np.array([[0, 0, width - 1, height - 1]], dtype=np.float32)
        boxes = _boxes(backend, 1)
        boxes.xyxy = _property(xyxy, backend)
        results = SimpleNamespace(
            boxes=boxes if with_boxes else None,
            obb=None,
            masks=SimpleNamespace(data=_property(masks, backend)),
            orig_shape=orig_shape,
            names={0: "person"},
        )

        detections = Detections.from_ultralytics(results)

        np.testing.assert_array_equal(
            detections.mask, np.ones((1, height, width), bool)
        )
        np.testing.assert_array_equal(detections.xyxy, xyxy)
        np.testing.assert_array_equal(masks, original_masks)

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize("portrait", [False, True])
    @pytest.mark.parametrize("with_boxes", [False, True])
    def test_restores_letterboxed_foreground(
        self, backend: str, portrait: bool, with_boxes: bool
    ) -> None:
        """Removing rounded letterbox padding preserves every foreground pixel."""
        masks = np.zeros((1, 448, 640), dtype=np.float32)
        masks[:, 11:437, :] = 1
        orig_shape = (333, 500)
        if portrait:
            masks = masks.transpose(0, 2, 1)
            orig_shape = orig_shape[::-1]
        height, width = orig_shape
        xyxy = np.array([[0, 0, width - 1, height - 1]], dtype=np.float32)
        boxes = _boxes(backend, 1)
        boxes.xyxy = _property(xyxy, backend)
        results = SimpleNamespace(
            boxes=boxes if with_boxes else None,
            obb=None,
            masks=SimpleNamespace(data=_property(masks, backend)),
            orig_shape=orig_shape,
            names={0: "person"},
        )

        detections = Detections.from_ultralytics(results)

        np.testing.assert_array_equal(
            detections.mask, np.ones((1, height, width), bool)
        )
        np.testing.assert_array_equal(detections.xyxy, xyxy)

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize(
        "tracked", [pytest.param(False, id="plain"), pytest.param(True, id="tracked")]
    )
    @pytest.mark.parametrize(
        "empty", [pytest.param(False, id="nonempty"), pytest.param(True, id="empty")]
    )
    @pytest.mark.parametrize(
        "oriented", [pytest.param(False, id="boxes"), pytest.param(True, id="obb")]
    )
    def test_detection(
        self, backend: str, tracked: bool, empty: bool, oriented: bool
    ) -> None:
        """Keep coordinates, scores, classes and tracker IDs in both box routes."""
        count = 0 if empty else 2
        boxes = _boxes(backend, count, tracked)
        corners = np.tile([[1, 1], [4, 1], [4, 4], [1, 4]], (count, 1, 1))
        boxes.xyxyxyxy = _property(corners.astype(np.float32), backend)
        results = SimpleNamespace(
            boxes=boxes,
            obb=boxes if oriented else None,
            masks=None,
            names={0: "person"},
        )

        actual = Detections.from_ultralytics(results)

        np.testing.assert_array_equal(actual.xyxy, np.tile([1, 1, 4, 4], (count, 1)))
        np.testing.assert_array_equal(actual.confidence, np.full(count, 0.75))
        np.testing.assert_array_equal(actual.class_id, np.zeros(count, dtype=int))
        np.testing.assert_array_equal(
            actual.data[CLASS_NAME_DATA_FIELD], ["person"] * count
        )
        if tracked:
            assert actual.tracker_id is not None
            np.testing.assert_array_equal(actual.tracker_id, np.arange(count))
            assert actual.tracker_id.dtype == np.int32
        else:
            assert actual.tracker_id is None
        if oriented:
            np.testing.assert_array_equal(
                actual.data[ORIENTED_BOX_COORDINATES], corners
            )

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize(
        "with_boxes",
        [pytest.param(False, id="mask_only"), pytest.param(True, id="with_boxes")],
    )
    def test_segmentation(self, backend: str, with_boxes: bool) -> None:
        """Keep the mask extraction route usable with either property backend."""
        masks = np.zeros((2, 6, 8), dtype=np.float32)
        masks[:, 1:5, 1:5] = 1
        results = SimpleNamespace(
            boxes=_boxes(backend, 2) if with_boxes else None,
            obb=None,
            masks=SimpleNamespace(data=_property(masks, backend)),
            orig_shape=(6, 8),
            names={0: "person"},
        )

        detections = Detections.from_ultralytics(results)

        np.testing.assert_array_equal(detections.mask, masks.astype(bool))
        np.testing.assert_array_equal(detections.xyxy, [[1, 1, 4, 4]] * 2)
        np.testing.assert_array_equal(masks[:, 1:5, 1:5], 1)

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize(
        "visibility",
        [pytest.param(False, id="xy"), pytest.param(True, id="xy_visibility")],
    )
    @pytest.mark.parametrize(
        "empty", [pytest.param(False, id="nonempty"), pytest.param(True, id="empty")]
    )
    def test_pose(self, backend: str, visibility: bool, empty: bool) -> None:
        """Keep pose coordinates and optional visibility aligned with box scores."""
        count = 0 if empty else 2
        xy = np.tile([[1, 2], [3, 4]], (count, 1, 1)).astype(np.float32)
        confidence = np.full((count, 2), 0.8, dtype=np.float32)
        results = SimpleNamespace(
            boxes=_boxes(backend, count),
            keypoints=SimpleNamespace(
                xy=_property(xy, backend),
                conf=_property(confidence, backend) if visibility else None,
            ),
            names={0: "person"},
        )

        keypoints = KeyPoints.from_ultralytics(results)

        if empty:
            assert keypoints == KeyPoints.empty()
        else:
            np.testing.assert_array_equal(keypoints.xy, xy)
            np.testing.assert_array_equal(keypoints.detection_confidence, [0.75, 0.75])
            if visibility:
                np.testing.assert_array_equal(keypoints.keypoint_confidence, confidence)
            else:
                assert keypoints.keypoint_confidence is None

    @pytest.mark.parametrize("backend", ["numpy", "tensor"])
    @pytest.mark.parametrize(
        "empty", [pytest.param(False, id="nonempty"), pytest.param(True, id="empty")]
    )
    def test_classification(self, backend: str, empty: bool) -> None:
        """Preserve classification probabilities without applying another softmax."""
        scores = (
            np.empty(0, dtype=np.float32)
            if empty
            else np.array([0.25, 0.75], dtype=np.float32)
        )
        results = SimpleNamespace(
            probs=SimpleNamespace(data=_property(scores, backend))
        )

        classifications = Classifications.from_ultralytics(results)

        np.testing.assert_array_equal(classifications.confidence, scores)
        np.testing.assert_array_equal(classifications.class_id, np.arange(len(scores)))
