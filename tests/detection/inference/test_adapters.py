import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from supervision import _cv2 as cv2
from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.inference import adapters
from supervision.detection.inference.adapters import (
    _decode_rle_mask,
    _rle_run_lengths,
    _sample_rle_mask,
    extract_ultralytics_masks,
    process_roboflow_result,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import mask_to_rle, rle_to_mask
from tests.helpers import peak_traced_bytes


class _FakeMasksData:
    """Ultralytics-like mask tensor exposing shape and cpu().numpy()."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)
        self.shape = self._arr.shape

    def cpu(self) -> "_FakeMasksData":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeMasks:
    """Ultralytics-like masks container holding a data tensor."""

    def __init__(self, data: _FakeMasksData) -> None:
        self.data = data

    def __bool__(self) -> bool:
        return True


class _FakeYOLOMaskResults:
    """Minimal Ultralytics results exposing masks and orig_shape."""

    def __init__(self, masks_arr: np.ndarray, orig_shape: tuple[int, int]) -> None:
        self.masks = _FakeMasks(_FakeMasksData(masks_arr))
        self.orig_shape = orig_shape


@pytest.mark.parametrize("dtype", [np.float32, np.uint8])
def test_extract_ultralytics_masks_thresholds_resized_proto_at_half(
    dtype: type,
) -> None:
    """Resized proto masks threshold at 0.5, so interpolated edges don't dilate."""
    orig_shape = (3, 3)
    proto: np.ndarray = np.array([[[1.0, 1.0], [0.0, 0.0]]], dtype=dtype)
    results = _FakeYOLOMaskResults(masks_arr=proto, orig_shape=orig_shape)

    masks = extract_ultralytics_masks(results)

    resized = cv2.resize(proto[0].astype(np.float32), (orig_shape[1], orig_shape[0]))
    assert masks is not None
    assert masks.dtype == bool
    np.testing.assert_array_equal(masks[0], resized > 0.5)
    # A naive `> 0` cast would flag the interpolated boundary row as True.
    assert masks[0].sum() < int((resized > 0).sum())


@pytest.mark.parametrize("portrait", [False, True])
@pytest.mark.parametrize(
    ("orig_shape", "inference_shape", "content_rows"),
    [
        pytest.param((333, 500), (448, 640), (11, 437), id="fractional-padding"),
        pytest.param((332, 500), (448, 640), (11, 436), id="odd-padding"),
        pytest.param((480, 640), (640, 640), (80, 560), id="integer-padding"),
        pytest.param((320, 320), (640, 640), (0, 640), id="resize-without-padding"),
        pytest.param((17, 19), (17, 19), (0, 17), id="original-resolution"),
    ],
)
def test_preserves_content_geometry(
    portrait: bool,
    orig_shape: tuple[int, int],
    inference_shape: tuple[int, int],
    content_rows: tuple[int, int],
) -> None:
    """Foreground bands are scaled from content pixels, excluding padding."""
    top, bottom = content_rows
    content = np.zeros((bottom - top, inference_shape[1]), dtype=np.float32)
    content[2:-2, 2:-2] = 1
    content[5:9] = 0
    proto = np.zeros((1, *inference_shape), dtype=np.float32)
    proto[0, top:bottom] = content
    if portrait:
        proto = proto.transpose(0, 2, 1)
        content = content.T
        orig_shape = orig_shape[::-1]
    expected = cv2.resize(content, (orig_shape[1], orig_shape[0])) > 0.5
    results = _FakeYOLOMaskResults(masks_arr=proto, orig_shape=orig_shape)

    actual = extract_ultralytics_masks(results)

    assert actual is not None
    np.testing.assert_array_equal(actual[0], expected)


def _pred(
    yx: tuple[float, float] = (1.5, 1.5),
    size: tuple[float, float] = (2.0, 2.0),
    confidence: float = 0.9,
    class_id: int = 0,
    class_name: str = "person",
    **extra: Any,
) -> dict[str, Any]:
    """Build a minimal Roboflow prediction dict; `extra` adds/overrides fields."""
    pred: dict[str, Any] = {
        "x": yx[1],
        "y": yx[0],
        "width": size[0],
        "height": size[1],
        "confidence": confidence,
        "class_id": class_id,
        "class": class_name,
    }
    pred.update(extra)
    return pred


def _result(
    *predictions: dict[str, Any],
    img_w: int = 4,
    img_h: int = 4,
) -> dict[str, Any]:
    """Wrap predictions in a Roboflow result envelope."""
    return {
        "predictions": list(predictions),
        "image": {"width": img_w, "height": img_h},
    }


def _result_1k(*predictions: dict[str, Any]) -> dict[str, Any]:
    """Wrap predictions in a 1000x1000 Roboflow result envelope."""
    return _result(*predictions, img_w=1000, img_h=1000)


TEST_MASK = np.zeros((1, 1000, 1000), dtype=bool)
TEST_MASK[:, 300:351, 200:251] = True

TEST_RLE_MASK = np.zeros((1, 4, 4), dtype=bool)
TEST_RLE_MASK[0, 1:3, 1:3] = True

TEST_RLE_NONCONTIGUOUS_MASK = np.zeros((1, 4, 4), dtype=bool)
TEST_RLE_NONCONTIGUOUS_MASK[0, 0:2, 0:2] = True
TEST_RLE_NONCONTIGUOUS_MASK[0, 3, 2:4] = True


def _optional_array_equal(
    actual: np.ndarray | None, expected: np.ndarray | None
) -> bool:
    """Compare two optional arrays, treating two ``None`` values as equal."""
    if actual is None or expected is None:
        return actual is None and expected is None
    return np.array_equal(actual, expected)


@pytest.mark.parametrize(
    ("roboflow_result", "expected_result", "exception"),
    [
        (
            {"predictions": [], "image": {"width": 1000, "height": 1000}},
            (
                np.empty((0, 4)),
                np.empty(0),
                np.empty(0),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)},
            ),
            DoesNotRaise(),
        ),  # empty result
        (
            _result_1k(_pred(yx=(300.0, 200.0), size=(50.0, 50.0))),
            (
                np.array([[175.0, 275.0, 225.0, 325.0]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single correct object detection result
        (
            _result_1k(
                _pred(yx=(300.0, 200.0), size=(50.0, 50.0), tracker_id=1),
                _pred(
                    yx=(500.0, 500.0),
                    size=(100.0, 100.0),
                    confidence=0.8,
                    class_id=7,
                    class_name="truck",
                    tracker_id=2,
                ),
            ),
            (
                np.array([[175.0, 275.0, 225.0, 325.0], [450.0, 450.0, 550.0, 550.0]]),
                np.array([0.9, 0.8]),
                np.array([0, 7]),
                None,
                np.array([1, 2]),
                {CLASS_NAME_DATA_FIELD: np.array(["person", "truck"])},
            ),
            DoesNotRaise(),
        ),  # two correct object detection result
        (
            _result_1k(
                _pred(
                    yx=(300.0, 200.0),
                    size=(50.0, 50.0),
                    points=[],
                    tracker_id=None,
                ),
            ),
            (
                np.array([[175.0, 275.0, 225.0, 325.0]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single invalid polygon result with no points falls back to box-only
        (
            _result_1k(
                _pred(
                    yx=(300.0, 200.0),
                    size=(50.0, 50.0),
                    points=[{"x": 200.0, "y": 300.0}, {"x": 250.0, "y": 300.0}],
                ),
            ),
            (
                np.array([[175.0, 275.0, 225.0, 325.0]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single invalid polygon result with too few points falls back to box-only
        (
            _result_1k(
                _pred(
                    yx=(300.0, 200.0),
                    size=(50.0, 50.0),
                    points=[
                        {"x": 200.0, "y": 300.0},
                        {"x": 250.0, "y": 300.0},
                        {"x": 250.0, "y": 350.0},
                        {"x": 200.0, "y": 350.0},
                    ],
                ),
            ),
            (
                np.array([[175.0, 275.0, 225.0, 325.0]]),
                np.array([0.9]),
                np.array([0]),
                TEST_MASK,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single incorrect instance segmentation result with no enough points
        (
            _result_1k(
                _pred(
                    yx=(300.0, 200.0),
                    size=(50.0, 50.0),
                    points=[
                        {"x": 200.0, "y": 300.0},
                        {"x": 250.0, "y": 300.0},
                        {"x": 250.0, "y": 350.0},
                        {"x": 200.0, "y": 350.0},
                    ],
                ),
                _pred(
                    yx=(500.0, 500.0),
                    size=(100.0, 100.0),
                    confidence=0.8,
                    class_id=7,
                    class_name="truck",
                    points=[],
                ),
            ),
            (
                np.array([[175.0, 275.0, 225.0, 325.0], [450.0, 450.0, 550.0, 550.0]]),
                np.array([0.9, 0.8]),
                np.array([0, 7]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person", "truck"])},
            ),
            DoesNotRaise(),
        ),  # mixed valid polygon and invalid polygon keeps boxes and drops masks
        (
            _result(_pred(rle={"size": [4, 4], "counts": "52203"})),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                TEST_RLE_MASK,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single RLE prediction with compressed string counts
        (
            _result(
                _pred(
                    yx=(2.0, 2.0),
                    size=(4.0, 4.0),
                    confidence=0.85,
                    class_id=1,
                    class_name="cat",
                    rle={"size": [4, 4], "counts": "02203ON0"},
                )
            ),
            (
                np.array([[0.0, 0.0, 4.0, 4.0]]),
                np.array([0.85]),
                np.array([1]),
                TEST_RLE_NONCONTIGUOUS_MASK,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["cat"])},
            ),
            DoesNotRaise(),
        ),  # single RLE prediction with non-contiguous mask
        (
            _result(_pred(rle={"size": [4, 4], "counts": "52203"}, tracker_id=5)),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                TEST_RLE_MASK,
                np.array([5]),
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # RLE prediction with tracker_id
        (
            _result(_pred(rle_mask={"size": [4, 4], "counts": "52203"})),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                TEST_RLE_MASK,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # single RLE prediction with compressed string counts under rle_mask key
        (
            _result(_pred(rle="bad_string")),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # malformed RLE payload should fall through to box-only detection
        (
            _result(_pred(rle={"size": [4, 4]})),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # RLE dict missing counts falls through to box-only detection
        (
            _result(_pred(rle={"size": [4, 4], "counts": "!"})),
            (
                np.array([[0.5, 0.5, 2.5, 2.5]]),
                np.array([0.9]),
                np.array([0]),
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person"])},
            ),
            DoesNotRaise(),
        ),  # malformed compressed counts falls through to box-only detection
        (
            _result(
                _pred(rle={"size": [4, 4], "counts": "52203"}),
                _pred(yx=(3.0, 3.0), confidence=0.8, class_id=1, class_name="car"),
            ),
            (
                np.array([[0.5, 0.5, 2.5, 2.5], [2.0, 2.0, 4.0, 4.0]]),
                np.array([0.9, 0.8]),
                np.array([0, 1]),
                # Mixed-modality batch: only a subset carries masks.
                # All masks dropped to preserve xyxy alignment (mirrors
                # the tracker_id mixed-batch handling).
                None,
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person", "car"])},
            ),
            DoesNotRaise(),
        ),  # mixed RLE + box-only batch — masks dropped to preserve xyxy alignment
        pytest.param(
            _result(
                _pred(tracker_id=7),
                _pred(yx=(3.0, 3.0), confidence=0.8, class_id=1, class_name="car"),
            ),
            (
                np.array([[0.5, 0.5, 2.5, 2.5], [2.0, 2.0, 4.0, 4.0]]),
                np.array([0.9, 0.8]),
                np.array([0, 1]),
                None,
                # tracker_id is None when only some detections carry one, rather
                # than an array misaligned with xyxy that would raise ValueError.
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person", "car"])},
            ),
            DoesNotRaise(),
            id="mixed_tracker_id_batch_drops_to_none",
        ),
        pytest.param(
            _result(
                _pred(),
                _pred(yx=(3.0, 3.0), confidence=0.8, class_id=1, class_name="car"),
            ),
            (
                np.array([[0.5, 0.5, 2.5, 2.5], [2.0, 2.0, 4.0, 4.0]]),
                np.array([0.9, 0.8]),
                np.array([0, 1]),
                None,
                # None not in tracker_ids prevents np.array([None, None], dtype=int64)
                None,
                {CLASS_NAME_DATA_FIELD: np.array(["person", "car"])},
            ),
            DoesNotRaise(),
            id="all_absent_tracker_id_no_raise",
        ),
    ],
)
def test_process_roboflow_result(
    roboflow_result: dict[str, Any],
    expected_result: tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        dict[str, Any],
    ],
    exception: AbstractContextManager[object],
) -> None:
    """Roboflow API results are parsed into boxes, scores, ids, masks and data."""
    with exception:
        result = process_roboflow_result(roboflow_result=roboflow_result)
        assert np.array_equal(result[0], expected_result[0])
        assert np.array_equal(result[1], expected_result[1])
        assert np.array_equal(result[2], expected_result[2])
        assert _optional_array_equal(result[3], expected_result[3])
        assert _optional_array_equal(result[4], expected_result[4])
        for key, value in result[5].items():
            expected_value = expected_result[5][key]
            if isinstance(value, np.ndarray):
                assert np.array_equal(value, expected_value), (
                    f"Mismatch in arrays for key {key}"
                )
                assert value.dtype == expected_value.dtype, (
                    f"dtype mismatch for key {key}: "
                    f"got {value.dtype}, "
                    f"expected {expected_value.dtype}"
                )
            else:
                assert value == expected_value, (
                    f"Mismatch in non-array data for key {key}"
                )


def test_process_roboflow_result_compact_masks_returns_compact_mask() -> None:
    """compact_masks=True should return CompactMask for valid RLE predictions."""
    roboflow_result = _result(_pred(rle={"size": [4, 4], "counts": "52203"}))

    result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    assert isinstance(result[3], CompactMask)
    np.testing.assert_array_equal(result[3].to_dense(), TEST_RLE_MASK)


@pytest.mark.parametrize(
    "roboflow_result",
    [
        # RLE is 2x2 under `rle`; the compact path keeps the dense resize behaviour.
        pytest.param(
            _result(
                _pred(
                    yx=(2.0, 2.0),
                    size=(4.0, 4.0),
                    rle={"size": [2, 2], "counts": [0, 4]},
                )
            ),
            id="rle-size-mismatch",
        ),
        # RLE is 2x2; image is 4x4, so the compact path resizes it to the image grid.
        pytest.param(
            _result(
                _pred(
                    yx=(2.0, 2.0),
                    size=(4.0, 4.0),
                    rle_mask={"size": [2, 2], "counts": [0, 4]},
                )
            ),
            id="rle-mask-key-size-mismatch",
        ),
        # A valid `rle_mask` is used when `rle` lacks `size` or `counts`.
        pytest.param(
            _result(
                _pred(rle={"foo": "bar"}, rle_mask={"size": [4, 4], "counts": "52203"})
            ),
            id="rle-mask-fallback-for-incomplete-rle",
        ),
    ],
)
def test_process_roboflow_result_compact_masks_match_dense_masks(
    roboflow_result: dict[str, Any],
) -> None:
    """Compact RLE decoding matches the dense path when foreground lies in the box."""
    dense_result = process_roboflow_result(roboflow_result=roboflow_result)

    compact_result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    assert isinstance(dense_result[3], np.ndarray)
    assert isinstance(compact_result[3], CompactMask)
    np.testing.assert_array_equal(compact_result[3].to_dense(), dense_result[3])


def test_process_roboflow_result_compact_masks_crop_size_matched_rle_to_box() -> None:
    """Size-matched compact RLE drops foreground outside the detection box."""
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:3, 1:3] = True
    expected = mask.copy()
    mask[0, 0] = mask[1, 5] = mask[5, 1] = True
    roboflow_result = _result(
        _pred(
            yx=(2.0, 2.0),
            size=(2.0, 2.0),
            rle={"size": [6, 6], "counts": mask_to_rle(mask)},
        ),
        img_w=6,
        img_h=6,
    )

    dense_result = process_roboflow_result(roboflow_result=roboflow_result)
    compact_result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    assert isinstance(dense_result[3], np.ndarray)
    assert isinstance(compact_result[3], CompactMask)
    compact_mask = compact_result[3].to_dense()
    assert dense_result[3].sum() == 7
    np.testing.assert_array_equal(compact_mask, expected[None])


def test_process_roboflow_result_compact_masks_invalid_rle_is_box_only() -> None:
    """compact_masks=True should keep malformed RLE fallback behavior."""
    roboflow_result = _result(_pred(rle={"size": [4, 4], "counts": "!"}))

    result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    assert result[3] is None
    np.testing.assert_array_equal(result[0], np.array([[0.5, 0.5, 2.5, 2.5]]))


def test_process_roboflow_result_compact_masks_overflow_rle_is_box_only() -> None:
    """compact_masks=True should not leak OverflowError from invalid counts."""
    roboflow_result = _result(_pred(rle={"size": [4, 4], "counts": [2**31]}))

    result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    assert result[3] is None
    np.testing.assert_array_equal(result[0], np.array([[0.5, 0.5, 2.5, 2.5]]))


def test_process_roboflow_result_compact_masks_partial_failure_drops_all_masks() -> (
    None
):
    """One invalid RLE in a two-prediction batch drops all masks but keeps both xyxy."""
    roboflow_result = _result(
        _pred(rle={"size": [4, 4], "counts": "52203"}),  # valid: sum == 16
        _pred(rle={"size": [4, 4], "counts": [1, 2, 3]}),  # invalid: sum == 6, not 16
    )

    result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )

    # Mixed-modality: one mask decoded, one failed → all masks dropped for alignment.
    assert result[3] is None
    # Both detections preserved in xyxy.
    assert result[0].shape == (2, 4)


def test_process_roboflow_result_invalid_polygon_is_box_only(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Predictions with fewer than three polygon points are kept as box-only."""
    roboflow_result = _result(_pred(points=[{"x": 1, "y": 1}, {"x": 2, "y": 2}]))

    with caplog.at_level("WARNING"):
        xyxy, confidence, class_id, masks, tracker_ids, data = process_roboflow_result(
            roboflow_result=roboflow_result
        )

    np.testing.assert_array_equal(xyxy, np.array([[0.5, 0.5, 2.5, 2.5]]))
    np.testing.assert_array_equal(confidence, np.array([0.9]))
    np.testing.assert_array_equal(class_id, np.array([0]))
    assert masks is None
    assert tracker_ids is None
    np.testing.assert_array_equal(data[CLASS_NAME_DATA_FIELD], np.array(["person"]))
    assert "fewer than 3 points" in caplog.text

    compact_result = process_roboflow_result(
        roboflow_result=roboflow_result, compact_masks=True
    )
    np.testing.assert_array_equal(compact_result[0], xyxy)
    assert compact_result[3] is None


def test_polygon_prediction_compact_masks_true() -> None:
    """Polygon prediction with compact_masks=True returns a CompactMask."""
    roboflow_result = _result(
        _pred(
            yx=(2.5, 2.5),
            size=(4.0, 4.0),
            confidence=0.75,
            class_name="dog",
            points=[
                {"x": 1, "y": 1},
                {"x": 4, "y": 1},
                {"x": 4, "y": 4},
                {"x": 1, "y": 4},
            ],
        ),
        img_w=6,
        img_h=6,
    )
    _, _, _, masks, _, _ = process_roboflow_result(roboflow_result, compact_masks=True)

    assert isinstance(masks, CompactMask)
    assert len(masks) == 1


@pytest.mark.parametrize(
    ("points", "expected_offset", "expected_crop_shape"),
    [
        pytest.param(
            [(10, 20), (40, 20), (40, 30), (10, 30)],
            [10, 20],
            (11, 31),
            id="inside-image",
        ),
        pytest.param(
            [(-5, -5), (8, -5), (8, 6), (-5, 6)],
            [0, 0],
            (7, 9),
            id="crosses-top-left-corner",
        ),
        pytest.param(
            [(40, 50), (70, 50), (70, 70), (40, 70)],
            [40, 50],
            (10, 24),
            id="crosses-bottom-right-corner",
        ),
    ],
)
def test_polygon_prediction_compact_mask_is_cropped_to_polygon(
    points: list[tuple[int, int]],
    expected_offset: list[int],
    expected_crop_shape: tuple[int, int],
) -> None:
    """A compact polygon mask covers the polygon's own box, not the whole image."""
    roboflow_result = _result(
        _pred(points=[{"x": x, "y": y} for x, y in points]),
        img_w=64,
        img_h=60,
    )

    _, _, _, masks, _, _ = process_roboflow_result(roboflow_result, compact_masks=True)

    assert isinstance(masks, CompactMask)
    assert masks.offsets[0].tolist() == expected_offset
    assert masks.crop(0).shape == expected_crop_shape


def test_polygon_prediction_compact_masks_match_dense_masks() -> None:
    """Compact polygon masks hold the same pixels as dense ones, at the borders too."""
    rng = np.random.default_rng(0)
    predictions = []
    for _ in range(25):
        center_x, center_y = rng.uniform(-10, 74), rng.uniform(-10, 70)
        radius = rng.uniform(2, 20)
        angles = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(3, 12)))
        points = [
            {"x": center_x + radius * np.cos(a), "y": center_y + radius * np.sin(a)}
            for a in angles
        ]
        predictions.append(_pred(points=points))
    roboflow_result = _result(*predictions, img_w=64, img_h=60)

    _, _, _, compact, _, _ = process_roboflow_result(
        roboflow_result, compact_masks=True
    )
    _, _, _, dense, _, _ = process_roboflow_result(roboflow_result)

    assert isinstance(compact, CompactMask)
    np.testing.assert_array_equal(compact.to_dense(), dense)


def _rectangle_points(right: float) -> list[dict[str, float]]:
    """Return sub-pixel rectangle vertices whose right edge sits at `right`."""
    return [
        {"x": 2.6, "y": 2.6},
        {"x": right, "y": 2.6},
        {"x": right, "y": 7.6},
        {"x": 2.6, "y": 7.6},
    ]


def _triangle_points(right: float) -> list[dict[str, float]]:
    """Return sub-pixel triangle vertices whose right edge sits at `right`."""
    return [{"x": 2.6, "y": 2.6}, {"x": right, "y": 2.6}, {"x": right, "y": 7.6}]


def _rectangle_prediction(right: float) -> dict[str, Any]:
    """Return a rectangle prediction whose fixed box spans 2.6 to 7.6 on both axes."""
    return _pred(yx=(5.1, 5.1), size=(5.0, 5.0), points=_rectangle_points(right))


@pytest.mark.parametrize("compact_masks", [False, True])
@pytest.mark.parametrize(
    ("prediction", "filled"),
    [
        pytest.param(
            _rectangle_prediction(7.6), [(slice(3, 9), slice(3, 9))], id="ordinary"
        ),
        pytest.param(
            _rectangle_prediction(1e10),
            [(slice(3, 9), slice(3, 12))],
            id="huge-float",
        ),
        pytest.param(
            _rectangle_prediction(2**40),
            [(slice(3, 9), slice(3, 12))],
            id="huge-integer",
        ),
        # The default box lies outside the triangle, so the polygon alone sets the mask.
        pytest.param(
            _pred(points=_triangle_points(1e10)),
            [(3, slice(3, None)), (4, slice(8, None))],
            id="huge-float-triangle-outside-box",
        ),
        pytest.param(
            _pred(points=_triangle_points(2**40)),
            [(3, slice(3, None)), (4, slice(8, None))],
            id="huge-integer-triangle-outside-box",
        ),
    ],
)
def test_polygon_prediction_rounds_and_clips_vertices(
    compact_masks: bool,
    prediction: dict[str, Any],
    filled: list[tuple[int | slice, slice]],
) -> None:
    """Round sub-pixel vertices and rasterize oversized coordinates through the edge."""
    roboflow_result = _result(prediction, img_w=12, img_h=12)
    expected_mask = np.zeros((1, 12, 12), dtype=bool)
    for rows, columns in filled:
        expected_mask[0, rows, columns] = True

    with np.errstate(invalid="raise"):
        xyxy, _, _, masks, _, _ = process_roboflow_result(
            roboflow_result, compact_masks=compact_masks
        )

    assert len(xyxy) == 1
    assert isinstance(masks, CompactMask if compact_masks else np.ndarray)
    dense_masks = masks.to_dense() if isinstance(masks, CompactMask) else masks
    np.testing.assert_array_equal(dense_masks, expected_mask)


@pytest.mark.parametrize("vertex", [float("nan"), float("inf")])
def test_polygon_prediction_rejects_non_finite_vertex(vertex: float) -> None:
    """A polygon vertex that is not a finite number is rejected with a clear error."""
    roboflow_result = _result(
        _pred(
            yx=(5.1, 5.1),
            size=(5.0, 5.0),
            points=[
                {"x": 2.6, "y": 2.6},
                {"x": vertex, "y": 2.6},
                {"x": 7.6, "y": 7.6},
                {"x": 2.6, "y": 7.6},
            ],
        ),
        img_w=12,
        img_h=12,
    )

    with pytest.raises(ValueError, match="has a vertex that is not a finite number"):
        process_roboflow_result(roboflow_result)


def test_box_only_compact_masks_true_returns_none_mask() -> None:
    """Box-only predictions with compact_masks=True yield None mask."""
    roboflow_result = _result(
        _pred(yx=(2.0, 2.0), size=(3.0, 3.0), class_name="cat"),
        img_w=5,
        img_h=5,
    )
    _, _, _, masks, _, _ = process_roboflow_result(roboflow_result, compact_masks=True)

    assert masks is None


def test_rle_size_mismatch_resizes_dense_mask() -> None:
    """Dense path resizes mask when RLE size differs from image dimensions."""
    # counts=[0, 4]: 0 False runs then 4 True runs — all-True 2x2 mask.
    # Image is 4x4, so cv2.resize must expand the decoded 2x2 to 4x4.
    roboflow_result = _result(
        _pred(
            yx=(2.0, 2.0),
            size=(4.0, 4.0),
            class_name="cat",
            rle_mask={"size": [2, 2], "counts": [0, 4]},
        )
    )
    _, _, _, masks, _, _ = process_roboflow_result(roboflow_result, compact_masks=False)

    assert masks is not None
    assert masks.shape == (1, 4, 4)
    assert masks[0].sum() > 0


@pytest.mark.parametrize(("img_w", "img_h"), [(0, 50), (50, 0), (-3, 50)])
def test_rle_mask_with_empty_image_size_raises_before_decoding(
    img_w: int, img_h: int
) -> None:
    """A large RLE grid is not decoded for an image without pixels."""
    side = 12_000
    rle = {"size": [side, side], "counts": [10, side**2 - 10]}
    roboflow_result = _result(_pred(rle_mask=rle), img_w=img_w, img_h=img_h)

    with (
        patch.object(adapters, "_decode_rle_mask", autospec=True) as decode,
        patch.object(adapters, "rle_to_mask", autospec=True) as full_decode,
        pytest.raises(ValueError, match=f"width {img_w} and height {img_h}"),
    ):
        process_roboflow_result(roboflow_result)

    decode.assert_not_called()
    full_decode.assert_not_called()


@pytest.mark.parametrize(
    ("counts", "compact_masks"),
    [
        pytest.param([0.5, 3.5], False, id="fractional-dense-counts"),
        pytest.param([1, 2], False, id="short-dense-counts"),
        pytest.param([0.0, "4"], False, id="mixed-malformed-dense-counts"),
        pytest.param([0, 4], True, id="valid-compact-counts"),
    ],
)
def test_rle_invalid_image_size_preserves_box_before_dense_resize(
    counts: list[float | str], compact_masks: bool
) -> None:
    """Malformed dense RLE and rejected compact resize retain the box."""
    result = _result(
        _pred(rle_mask={"size": [2, 2], "counts": counts}), img_w=0, img_h=4
    )

    boxes, _, _, masks, _, _ = process_roboflow_result(
        result, compact_masks=compact_masks
    )

    assert boxes.shape == (1, 4)
    assert masks is None


def _sample_rle_counts(
    counts: str, mask_wh: tuple[int, int], image_wh: tuple[int, int]
) -> np.ndarray:
    """Decode compressed runs with the sampler for resize parity tests."""
    return _sample_rle_mask(_rle_run_lengths(counts, mask_wh), mask_wh, image_wh)


class TestDecodeRleMask:
    """Check RLE decoding at the image size against a decode and resize."""

    @pytest.mark.parametrize(
        "decode",
        [
            pytest.param(_decode_rle_mask, id="decoder"),
            pytest.param(_sample_rle_counts, id="sampler"),
        ],
    )
    @pytest.mark.parametrize("foreground", [0.0, 0.02, 0.5, 1.0])
    @pytest.mark.parametrize(
        ("mask_wh", "image_wh"),
        [
            pytest.param((64, 48), (64, 48), id="same-size"),
            pytest.param((64, 48), (32, 24), id="half"),
            pytest.param((34, 51), (6, 17), id="reciprocal-rounding"),
            pytest.param((97, 61), (40, 23), id="downscale"),
            pytest.param((23, 40), (61, 97), id="upscale"),
            pytest.param((9, 200), (31, 20), id="wider-and-shorter"),
            pytest.param((200, 9), (20, 31), id="narrower-and-taller"),
            pytest.param((50, 40), (1, 1), id="single-pixel"),
            pytest.param((500, 1), (7, 3), id="single-row"),
        ],
    )
    def test_matches_nearest_resize_of_full_mask(
        self,
        mask_wh: tuple[int, int],
        image_wh: tuple[int, int],
        foreground: float,
        decode: Callable[[str, tuple[int, int], tuple[int, int]], np.ndarray],
    ) -> None:
        """Every scale gives the pixels of a nearest-neighbor resize."""
        width, height = mask_wh
        noise = np.random.default_rng(0).random((height, width))
        # Joining vertical neighbors gives runs that end inside and across columns.
        mask = (noise < foreground) | (np.roll(noise, 1, axis=0) < foreground)
        counts = mask_to_rle(mask, compressed=True)

        assert isinstance(counts, str)
        decoded = decode(counts, mask_wh, image_wh)

        expected = cv2.resize(
            rle_to_mask(counts, mask_wh).astype(np.uint8),
            image_wh,
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        assert decoded.dtype == np.bool_
        np.testing.assert_array_equal(decoded, expected)

    @pytest.mark.parametrize("dimension_type", [int, np.uint8])
    def test_downscales_fragmented_grid_with_integer_dimensions(
        self, dimension_type: type
    ) -> None:
        """Compute dense grid size without overflowing NumPy integer dimensions."""
        side = dimension_type(16)
        counts = [0] + [1] * 256

        decoded = _decode_rle_mask(counts, (side, side), (8, 8))

        np.testing.assert_array_equal(decoded, np.ones((8, 8), dtype=bool))

    @pytest.mark.parametrize(
        "mask_wh",
        [
            pytest.param((20_000, 20_000), id="square"),
            pytest.param((400_000_000, 1), id="single-row"),
            pytest.param((1, 400_000_000), id="single-column"),
        ],
    )
    def test_decodes_large_grid_at_requested_size(
        self, mask_wh: tuple[int, int]
    ) -> None:
        """A large grid is decoded at the requested size, not at its own."""
        half = 200_000_000

        decoded, peak_bytes = peak_traced_bytes(
            lambda: _decode_rle_mask([half, half], mask_wh, (10, 10))
        )

        # Column order puts the change halfway down a single column, and halfway
        # across the columns of the other grids.
        expected = np.zeros((10, 10), dtype=bool)
        if mask_wh[0] == 1:
            expected[5:] = True
        else:
            expected[:, 5:] = True
        np.testing.assert_array_equal(decoded, expected)
        assert peak_bytes < 1_000_000

    def test_fragmented_grid_keeps_traced_peak_below_25_mb(self) -> None:
        """Decoding a grid of one-pixel runs keeps traced allocations below 25 MB."""
        # The first 300 of 1000 columns are background.
        counts = np.ones(700_001, dtype=np.int32)
        counts[0] = 300_000

        decoded, peak_bytes = peak_traced_bytes(
            lambda: _decode_rle_mask(counts, (1000, 1000), (40, 40))
        )

        # Behind them even rows are foreground. Every 25th row and column is sampled.
        expected = np.zeros((40, 40), dtype=bool)
        expected[::2, 12:] = True
        np.testing.assert_array_equal(decoded, expected)
        assert peak_bytes < 25_000_000

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param([], id="empty"),
            pytest.param([1, 2, 3], id="wrong-pixel-count"),
            pytest.param([-1, 17], id="negative"),
            pytest.param([0.5, 15.5], id="fractional"),
            pytest.param([2**31], id="above-int32"),
            pytest.param([[8, 8]], id="two-dimensional"),
            pytest.param(None, id="missing"),
            pytest.param("!", id="invalid-text"),
            pytest.param("o" * 40, id="text-above-int32"),
            pytest.param(["8", 8.0], id="mixed-text-and-float"),
        ],
    )
    def test_invalid_counts_raise_full_decoder_error(self, counts: Any) -> None:
        """Invalid counts raise the same error as decoding the whole grid."""
        with pytest.raises((ValueError, OverflowError)) as expected:
            rle_to_mask(counts, (4, 4))

        with pytest.raises(expected.type) as actual:
            _decode_rle_mask(counts, (4, 4), (2, 2))

        assert str(actual.value) == str(expected.value)


def test_process_roboflow_result_compact_masks_batch_retry_logs_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Batch RLE failure triggers per-prediction retry; mixed-modality drops masks."""
    roboflow_result = _result(
        _pred(rle={"size": [4, 4], "counts": "52203"}),
        _pred(rle={"size": [4, 4], "counts": "52203"}),
        # sum=6 != 16 — triggers batch failure → per-prediction retry
        _pred(rle={"size": [4, 4], "counts": [1, 2, 3]}),
    )

    with caplog.at_level(logging.WARNING):
        result = process_roboflow_result(
            roboflow_result=roboflow_result, compact_masks=True
        )

    # Batch call fails, per-prediction retry produces 2/3 decoded → mixed-modality drop.
    assert "Batch compact RLE decode failed" in caplog.text
    assert result[3] is None
    assert result[0].shape == (3, 4)
