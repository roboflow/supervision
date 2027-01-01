"""Helper functions and utilities for testing the `supervision` library.

This module provides convenient factory functions for creating `Detections` and
`KeyPoints` objects from simple list-based inputs, as well as utilities for generating
synthetic test data and performing custom assertions.
"""

from __future__ import annotations

import importlib
import io
import os
import subprocess
import sys
import tracemalloc
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any, TypeVar

import numpy as np
import pytest
import yaml
from PIL import Image

from supervision import _cv2 as cv2
from supervision.detection.core import Detections
from supervision.key_points.core import KeyPoints

_T = TypeVar("_T")


class BrokenIterationList(list[Any]):
    """Represent coordinates that fail during NumPy conversion."""

    def __iter__(self) -> Iterator[Any]:
        """Fail even though indexing is available."""
        raise TypeError("cannot iterate coordinates")


class SelfNestingSequence(Sequence[Any]):
    """Produce fresh children so identity checks alone cannot stop traversal."""

    def __init__(self, depth: int = 0) -> None:
        """Track depth to fail a runaway scan promptly."""
        self.depth = depth

    def __len__(self) -> int:
        """Expose one child per level."""
        return 1

    def __getitem__(self, index: Any) -> SelfNestingSequence:
        """Return a fresh sequence until the scan exceeds NumPy's limit."""
        if index != 0:
            raise IndexError
        if self.depth >= 64:
            raise AssertionError("exceeded NumPy nesting limit")
        return SelfNestingSequence(self.depth + 1)


class EndlessSequence(Sequence[int]):
    """Model a sequence that never signals the end with IndexError."""

    def __len__(self) -> int:
        """Advertise one element despite unbounded indexing."""
        return 1

    def __getitem__(self, index: Any) -> Any:
        """Stop a runaway test before it exhausts memory."""
        if index > 4:
            raise AssertionError("iterated an object array cell")
        return 1


class ClassProxy:
    """Stand in for coordinates and report their class, as object proxies do."""

    def __init__(self, wrapped: Any) -> None:
        """Keep the wrapped coordinates."""
        self._wrapped = wrapped

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Report the wrapped class to `isinstance`."""
        return type(self._wrapped)

    def __len__(self) -> int:
        """Expose the wrapped length."""
        return len(self._wrapped)

    def __getitem__(self, index: Any) -> Any:
        """Read one wrapped item."""
        return self._wrapped[index]


class MaskForwardingProxy:
    """Proxy that forwards every attribute, mask included, to a masked array."""

    def __init__(self, wrapped: np.ma.MaskedArray) -> None:
        """Keep the wrapped array."""
        self._wrapped = wrapped

    def __getattr__(self, name: str) -> Any:
        """Forward attribute reads."""
        return getattr(self._wrapped, name)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """Hand NumPy the data without its mask."""
        return np.asarray(self._wrapped.data, dtype=dtype)

    def __len__(self) -> int:
        """Expose the wrapped length."""
        return len(self._wrapped)


class UnreadableClassArray(np.ndarray):
    """Array subclass whose reported class cannot be read."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Raise on any class lookup."""
        raise RuntimeError("class")


class UnreadableDtypeArray(np.ndarray):
    """Array subclass whose dtype cannot be read."""

    @property
    def dtype(self) -> Any:
        """Raise on any dtype lookup."""
        raise RuntimeError("dtype")


def object_box_with_cell(value: Any) -> np.ndarray:
    """Store a single coordinate without letting NumPy unpack it."""
    box = np.array([1, 2, 5, 6], dtype=object)
    box[0] = value
    return box


_reference_cv2: ModuleType | None
try:
    _reference_cv2 = importlib.import_module("cv2")
except (ImportError, OSError):
    _reference_cv2 = None

requires_opencv = pytest.mark.skipif(
    _reference_cv2 is None, reason="OpenCV is required as the reference implementation"
)

_BLOCK_OPENCV = """\
import sys


class BlockCv2:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "cv2":
            raise ModuleNotFoundError("blocked for test")
        return None


sys.modules.pop("cv2", None)
sys.meta_path.insert(0, BlockCv2())
"""


def run_python_source(
    source: str, *, env: dict[str, str] | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run Python source in a child that imports the current checkout first."""
    environment = os.environ.copy()
    if env is not None:
        environment.update(env)
    source_path = str(Path(__file__).resolve().parents[1] / "src")
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, (source_path, environment.get("PYTHONPATH")))
    )
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        env=environment,
        timeout=timeout,
    )


def peak_traced_bytes(function: Callable[[], _T]) -> tuple[_T, int]:
    """Run a call and return its result with the peak traced memory, in bytes.

    Tracing starts just before the call, so the peak counts only blocks allocated while
    it runs. A session started elsewhere, e.g. by `-X tracemalloc`, also counts older
    blocks, and freeing them could hide new allocations, so the test is skipped.
    """
    if tracemalloc.is_tracing():
        pytest.skip("tracemalloc is already tracing; its peak is the caller's")
    tracemalloc.start()
    try:
        result = function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


def run_without_opencv(
    source: str, *, env: dict[str, str] | None = None, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    """Run Python source with OpenCV blocked and return captured text output."""
    return run_python_source(
        f"{_BLOCK_OPENCV}\nexec({source!r})", env=env, timeout=timeout
    )


def make_panoptic_png(segment_map: np.ndarray) -> bytes:
    """Encode a segment-ID array as a 24-bit RGBA PNG byte string.

    Segment IDs are stored in RGB little-endian order so tests can cover panoptic labels
    above 255 without collisions.
    """
    segment_map_u32 = np.asarray(segment_map, dtype=np.uint32)
    arr = np.zeros((*segment_map_u32.shape, 4), dtype=np.uint8)
    arr[:, :, 0] = (segment_map_u32 & 0xFF).astype(np.uint8)
    arr[:, :, 1] = ((segment_map_u32 >> 8) & 0xFF).astype(np.uint8)
    arr[:, :, 2] = ((segment_map_u32 >> 16) & 0xFF).astype(np.uint8)
    arr[:, :, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _create_detections(
    xyxy: Sequence[Sequence[float]] | np.ndarray,
    mask: Sequence[np.ndarray] | np.ndarray | None = None,
    confidence: Sequence[float] | np.ndarray | None = None,
    class_id: Sequence[int] | np.ndarray | None = None,
    tracker_id: Sequence[int] | np.ndarray | None = None,
    data: Mapping[str, Any] | None = None,
) -> Detections:
    """Create a Detections object from list-based inputs.

    This is a helper function primarily used for testing purposes to quickly
    instantiate a Detections object without manually converting lists to numpy arrays.

    Args:
        xyxy: Bounding boxes in `(x_min, y_min, x_max, y_max)`
            format.
        mask: Binary masks for each detection.
        confidence: Confidence scores for each detection.
        class_id: Class identifiers for each detection.
        tracker_id: Tracker identifiers for each detection.
        data: Additional data to be associated with
            each detection.

    Returns:
        A Detections object containing the provided data.

    Examples:
        >>> import numpy as np
        >>> detections = _create_detections(
        ...     xyxy=[[0, 0, 10, 10], [20, 20, 30, 30]],
        ...     confidence=[0.5, 0.8],
        ...     class_id=[0, 1]
        ... )
        >>> detections.xyxy
        array([[ 0.,  0., 10., 10.],
               [20., 20., 30., 30.]], dtype=float32)
        >>> detections.confidence
        array([0.5, 0.8], dtype=float32)
        >>> detections.class_id
        array([0, 1])
    """

    def convert_data(
        data: Mapping[str, Any],
    ) -> dict[str, np.ndarray | list[Any]]:
        """Convert each metadata value to a NumPy array."""
        return {k: np.array(v) for k, v in data.items()}

    return Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        mask=(mask if mask is None else np.array(mask, dtype=bool)),
        confidence=(
            confidence if confidence is None else np.array(confidence, dtype=np.float32)
        ),
        class_id=(class_id if class_id is None else np.array(class_id, dtype=int)),
        tracker_id=(
            tracker_id if tracker_id is None else np.array(tracker_id, dtype=int)
        ),
        data=convert_data(data) if data else {},
    )


class _ShiftTransform:
    """A camera motion that shifts the reference frame by `(dx, dy)` pixels."""

    def __init__(self, dx: float, dy: float) -> None:
        """Store the shift from reference-frame to current-frame coordinates."""
        self.offset = np.array([dx, dy], dtype=np.float64)

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points to the current frame."""
        return points + self.offset

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points to the reference frame."""
        return points - self.offset


class _ConstantTransform:
    """A degenerate transform that maps every point to the same `(x, y)`.

    Used to feed non-finite or far-away mapped anchors into the zones.
    """

    def __init__(self, x: float, y: float) -> None:
        """Store the point that every input point is mapped to."""
        self.point = np.array([x, y], dtype=np.float64)

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map every point to the stored point."""
        return np.tile(self.point, (len(points), 1))

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map every point to the stored point."""
        return np.tile(self.point, (len(points), 1))


class _WrongShapeTransform:
    """A transform that drops points, violating the protocol."""

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Return only the first point."""
        return points[:1]

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Return only the first point."""
        return points[:1]


class _NanBeyondX:
    """An identity transform that maps points with `x > x_max` to NaN."""

    def __init__(self, x_max: float) -> None:
        """Store the largest x coordinate that maps to a finite point."""
        self.x_max = x_max

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Return points unchanged, with NaN rows where `x > x_max`."""
        return np.where(points[:, :1] > self.x_max, np.nan, points)

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Return points unchanged, with NaN rows where `x > x_max`."""
        return np.where(points[:, :1] > self.x_max, np.nan, points)


class _MoveBeyondX:
    """An identity transform that moves points with `x > x_max` to x = `new_x`.

    Like `_NanBeyondX`, both directions apply the same move rather than inverses:
    the drawing tests that use it only call `abs_to_rel`.
    """

    def __init__(self, x_max: float, new_x: float) -> None:
        """Store the largest x left in place and the x the others move to."""
        self.x_max = x_max
        self.new_x = new_x

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Return points unchanged, with x set to `new_x` where `x > x_max`."""
        moved: np.ndarray = np.array(points, dtype=np.float64)
        moved[moved[:, 0] > self.x_max, 0] = self.new_x
        return moved

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Apply the same move as `abs_to_rel`."""
        return self.abs_to_rel(points)


class _ShearXTransform:
    """A camera motion that shifts each point's x by `factor` times its y."""

    def __init__(self, factor: float) -> None:
        """Store how much x shifts per unit of y."""
        self.factor = factor

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points to the current frame."""
        sheared = np.array(points, dtype=np.float64)
        sheared[:, 0] += self.factor * sheared[:, 1]
        return sheared

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points to the reference frame."""
        sheared = np.array(points, dtype=np.float64)
        sheared[:, 0] -= self.factor * sheared[:, 1]
        return sheared


class _ScaleTransform:
    """A camera zoom that multiplies current-frame coordinates by `factor`."""

    def __init__(self, factor: float) -> None:
        """Store the factor from current-frame to reference-frame coordinates."""
        self.factor = factor

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points to the current frame."""
        return points / self.factor

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points to the reference frame."""
        return points * self.factor


class _HugeShearTransform:
    """A shear about `(50, 50)` scaled by `factor`, to reach huge finite coordinates."""

    def __init__(self, factor: float) -> None:
        """Store the scale from current-frame to reference-frame coordinates."""
        self.factor = factor

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points to the current frame."""
        points = np.asarray(points, dtype=np.float64)
        y = points[:, 1] / self.factor
        x = points[:, 0] / self.factor - 0.5 * y
        return np.stack([x + 50.0, y + 50.0], axis=1)

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points to the reference frame."""
        centered = np.asarray(points, dtype=np.float64) - 50.0
        x = (centered[:, 0] + 0.5 * centered[:, 1]) * self.factor
        return np.stack([x, centered[:, 1] * self.factor], axis=1)


class _InPlaceShiftTransform:
    """A shift that adds `(dx, dy)` to the points array it is given, in place."""

    def __init__(self, dx: float, dy: float) -> None:
        """Store the shift from reference-frame to current-frame coordinates."""
        self.offset = np.array([dx, dy], dtype=np.float64)

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Shift the given points in place and return them."""
        points += self.offset
        return points

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Shift the given points back in place and return them."""
        points -= self.offset
        return points


def _create_key_points(
    xy: list[list[list[float]]],
    confidence: list[list[float]] | None = None,
    class_id: list[int] | None = None,
    detection_confidence: list[float] | None = None,
    visible: list[list[bool]] | None = None,
    data: dict[str, list[Any]] | None = None,
) -> KeyPoints:
    """Create a KeyPoints object from list-based inputs.

    This is a helper function primarily used for testing purposes to quickly
    instantiate a KeyPoints object without manually converting lists to numpy arrays.

    Args:
        xy: Keypoint coordinates in `(x, y)` format for
            each detection.
        confidence: Per-keypoint confidence scores.
        class_id: Class identifiers for each keypoint set.
        detection_confidence: Detection-level confidence scores.
        data: Additional data to be associated with
            each keypoint set.

    Returns:
        A KeyPoints object containing the provided data.

    Examples:
        >>> import numpy as np
        >>> key_points = _create_key_points(
        ...     xy=[[[0, 0], [10, 10]], [[20, 20], [30, 30]]],
        ...     confidence=[[0.5, 0.8], [0.9, 0.1]],
        ...     class_id=[0, 1]
        ... )
        >>> key_points.xy
        array([[[ 0.,  0.],
                [10., 10.]],
        <BLANKLINE>
               [[20., 20.],
                [30., 30.]]], dtype=float32)
        >>> key_points.keypoint_confidence
        array([[0.5, 0.8],
               [0.9, 0.1]], dtype=float32)
        >>> key_points.class_id
        array([0, 1])
    """

    def convert_data(data: dict[str, list[Any]]) -> dict[str, np.ndarray | list[Any]]:
        return {k: np.array(v) for k, v in data.items()}

    return KeyPoints(
        xy=np.array(xy, dtype=np.float32),
        keypoint_confidence=(
            confidence if confidence is None else np.array(confidence, dtype=np.float32)
        ),
        detection_confidence=(
            detection_confidence
            if detection_confidence is None
            else np.array(detection_confidence, dtype=np.float32)
        ),
        visible=(visible if visible is None else np.array(visible, dtype=bool)),
        class_id=(class_id if class_id is None else np.array(class_id, dtype=int)),
        data=convert_data(data) if data else {},
    )


def _generate_random_boxes(
    count: int,
    image_size: tuple[int, int] = (1920, 1080),
    min_box_size: int = 20,
    max_box_size: int = 200,
    seed: int | None = None,
) -> np.ndarray:
    """Generate random bounding boxes within given image dimensions and size
    constraints.

    Creates `count` bounding boxes randomly positioned and sized, ensuring each
    stays within image bounds and has width and height in the specified range.

    Args:
        count: Number of random bounding boxes to generate.
        image_size: Image size as `(width, height)`.
        min_box_size: Minimum side length (pixels) for generated boxes.
        max_box_size: Maximum side length (pixels) for generated boxes.
        seed: Optional random seed for reproducibility.

    Returns:
        Array of shape `(count, 4)` with bounding boxes as
            `(x_min, y_min, x_max, y_max)`.

    Examples:
        >>> boxes = _generate_random_boxes(
        ...     count=2, image_size=(1000, 1000),
        ...     min_box_size=10, max_box_size=20, seed=42)
        >>> boxes.shape
        (2, 4)
        >>> boxes
        array([[843.36676, 687.33374, 861.1063 , 701.72253],
               [752.81146, 770.53467, 763.75323, 790.2909 ]], dtype=float32)
    """
    rng = np.random.default_rng(seed)

    img_w, img_h = image_size
    out = np.zeros((count, 4), dtype=np.float32)

    for i in range(count):
        w = rng.uniform(min_box_size, max_box_size)
        h = rng.uniform(min_box_size, max_box_size)

        x_min = rng.uniform(0, img_w - w)
        y_min = rng.uniform(0, img_h - h)
        x_max = x_min + w
        y_max = y_min + h

        out[i] = (x_min, y_min, x_max, y_max)

    return out


def assert_almost_equal(
    actual: float, expected: float, tolerance: float = 1e-5
) -> None:
    """Assert that two values are equal within a specified tolerance.

    Args:
        actual: The value to check.
        expected: The expected value.
        tolerance: The maximum allowed difference between `actual`
            and `expected`.

    Examples:
        >>> assert_almost_equal(0.500001, 0.5)
        >>> assert_almost_equal(0.6, 0.5, tolerance=0.2)
        >>> assert_almost_equal(0.6, 0.5)
        Traceback (most recent call last):
            ...
        AssertionError: Expected 0.5, but got 0.6.
    """
    assert abs(actual - expected) < tolerance, f"Expected {expected}, but got {actual}."


def assert_image_mostly_same(
    original: np.ndarray, annotated: np.ndarray, similarity_threshold: float = 0.9
) -> None:
    """Assert that the annotated image is mostly the same as the original.

    Args:
        original: Original image
        annotated: Annotated image
        similarity_threshold:
          Minimum percentage of pixels that should be the same (0.0 to 1.0)
    """
    # Check that images have the same shape
    assert original.shape == annotated.shape

    # Calculate number of identical pixels
    identical_pixels = np.sum(np.all(original == annotated, axis=-1))
    total_pixels = original.shape[0] * original.shape[1]
    similarity = identical_pixels / total_pixels

    # Check that at least similarity_threshold of pixels are identical
    assert similarity >= similarity_threshold, (
        f"Images are only {similarity:.1%} similar, "
        f"which is below the {similarity_threshold:.1%} threshold"
    )

    # Check that the image is not completely identical
    assert not np.array_equal(original, annotated), "Images are completely identical"


class _FakeTensor:
    """Minimal tensor wrapper for cpu().numpy() and int()."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr

    def int(self) -> _FakeTensor:
        return _FakeTensor(self._arr.astype(int))


class _FakeYOLOv5Results:
    """YOLOv5-like results exposing pred list."""

    def __init__(self, pred0: np.ndarray) -> None:
        self.pred = [_FakeTensor(pred0)]


class _FakeUltralyticsBoxes:
    """Ultralytics-like Boxes exposing xyxy/conf/cls and optional id."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
        id_: np.ndarray | None = None,
    ) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)
        self.id = _FakeTensor(id_) if id_ is not None else None


class _FakeUltralyticsResults:
    """Ultralytics-like results container used by from_ultralytics."""

    def __init__(
        self,
        boxes: _FakeUltralyticsBoxes | None,
        names: dict[int, str],
        length: int = 0,
        semantic_mask: object | None = None,
    ) -> None:
        self.boxes = boxes
        self.names = names
        self.obb = None
        self.masks = None
        self.semantic_mask = semantic_mask
        self._length = length

    def __len__(self) -> int:
        return self._length


class _FakeYoloNasPrediction:
    """YOLO-NAS-like prediction struct."""

    def __init__(
        self, bboxes_xyxy: np.ndarray, confidence: np.ndarray, labels: np.ndarray
    ) -> None:
        self.bboxes_xyxy = bboxes_xyxy
        self.confidence = confidence
        self.labels = labels


class _FakeYoloNasResults:
    """YOLO-NAS-like results exposing prediction."""

    def __init__(self, prediction: _FakeYoloNasPrediction) -> None:
        self.prediction = prediction


class _FakeYoloNasKeyPoint:
    """YOLO-NAS-like key point struct."""

    def __init__(self, poses: Any, scores: Any, labels: Any = None) -> None:
        """Store `(N, K, 3)` poses with one score and optional label per pose."""
        self.poses = np.array(poses, dtype=np.float32)
        self.scores = np.array(scores, dtype=np.float32)
        self.bboxes_xyxy: np.ndarray | _FakeTensor | None = None
        if labels is not None:
            self.labels = np.array(labels, dtype=int)


class _FakeYoloNasKeyPointResults:
    """YOLO-NAS-like results exposing key points."""

    def __init__(
        self, prediction: _FakeYoloNasKeyPoint, class_names: list[str] | None = None
    ) -> None:
        self.prediction = prediction
        self.class_names = class_names


class _FakeMediapipeLandmark:
    def __init__(self, x: float, y: float, visibility: float = 1.0) -> None:
        self.x = x
        self.y = y
        self.visibility = visibility


class _FakeMediapipeLandmarkWithoutVisibility:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y


class _FakeMediapipeLandmarkWithNoneVisibility:
    """Tasks API landmark from MediaPipe 0.10.32+: unset `visibility` is None."""

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.visibility = None


class _FakeMediapipeLandmarkWithZeroVisibility:
    """Landmark whose unset `visibility` reads back as the 0.0 proto2 default.

    Legacy solutions return such landmarks, and so does the Tasks API up to MediaPipe
    0.10.26, which copied every landmark field from its proto.
    """

    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.visibility = 0.0


_AnyFakeMediapipeLandmark = (
    _FakeMediapipeLandmark
    | _FakeMediapipeLandmarkWithoutVisibility
    | _FakeMediapipeLandmarkWithNoneVisibility
    | _FakeMediapipeLandmarkWithZeroVisibility
)


class _FakeMediapipePose:
    def __init__(self, landmarks: Sequence[_AnyFakeMediapipeLandmark]) -> None:
        self.landmark = landmarks


class _FakeMediapipeHandednessCategory:
    """Tasks API handedness category: the `Left`/`Right` label and its score."""

    def __init__(self, category_name: str, score: float) -> None:
        self.category_name = category_name
        self.score = score


class _FakeMediapipeClassification:
    """Legacy proto2 handedness entry: same decision, but the field is named `label`."""

    def __init__(self, label: str, score: float) -> None:
        self.label = label
        self.score = score


class _FakeMediapipeHandedness:
    """Legacy proto2 `multi_handedness` item wrapping its classification list."""

    def __init__(self, classifications: list[_FakeMediapipeClassification]) -> None:
        self.classification = classifications


class _FakeMediapipeResults:
    def __init__(
        self,
        pose_landmarks: Sequence[Sequence[_AnyFakeMediapipeLandmark]]
        | _FakeMediapipePose
        | None = None,
        face_landmarks: Sequence[Sequence[_AnyFakeMediapipeLandmark]] | None = None,
        hand_landmarks: Sequence[Sequence[_AnyFakeMediapipeLandmark]] | None = None,
        multi_face_landmarks: list[_FakeMediapipePose] | None = None,
        multi_hand_landmarks: list[_FakeMediapipePose] | None = None,
        handedness: list[list[_FakeMediapipeHandednessCategory]] | None = None,
        multi_handedness: list[_FakeMediapipeHandedness] | None = None,
    ) -> None:
        self.pose_landmarks = pose_landmarks
        self.face_landmarks = face_landmarks
        self.hand_landmarks = hand_landmarks
        self.multi_face_landmarks = multi_face_landmarks
        self.multi_hand_landmarks = multi_hand_landmarks
        self.handedness = handedness
        self.multi_handedness = multi_handedness


def create_yolo_dataset(
    dataset_dir: str,
    num_images: int = 15,
    image_size: tuple[int, int, int] = (640, 640, 3),
    classes: list[str] | None = None,
    objects_per_image_range: tuple[int, int] = (2, 4),
    seed: int = 42,
) -> dict[str, Any]:
    """Create a synthetic YOLO-format dataset on disk.

    Generates dummy images with YOLO-format annotations, `data.yaml` file,
    and directory structure suitable for testing dataset loading.

    Args:
        dataset_dir: Root directory path for the dataset.
        num_images: Number of images to generate.
        image_size: Image dimensions as `(width, height, channels)`.
        classes: List of class names. Defaults to `["class_0", "class_1"]`.
        objects_per_image_range: Range of objects per image as `(min, max)`.
            Actual count will cycle through this range.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary containing:
            - `tmpdir`: Root dataset directory path
            - `images_dir`: Images directory path
            - `labels_dir`: Labels directory path
            - `data_yaml_path`: `data.yaml` file path
            - `num_images`: Number of images created
            - `image_size`: Image dimensions
            - `image_annotations`: List of annotations per image

    Examples:
        >>> from pathlib import Path
        >>> import tempfile
        >>> tmpdir = Path(tempfile.mkdtemp())
        >>> dataset_info = create_yolo_dataset(str(tmpdir), num_images=5)
        >>> dataset_info["num_images"]
        5
        >>> len(list(Path(dataset_info["images_dir"]).glob("*.jpg")))
        5
    """
    if classes is None:
        classes = ["class_0", "class_1"]

    np.random.seed(seed)

    dataset_path = Path(dataset_dir)
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    image_width, image_height, image_channels = image_size
    min_objects, max_objects = objects_per_image_range
    num_classes = len(classes)
    image_annotations = []

    for i in range(num_images):
        # Create dummy image
        img_path = images_dir / f"image_{i:03d}.jpg"
        img = np.zeros((image_height, image_width, image_channels), dtype=np.uint8)
        cv2.imwrite(str(img_path), img)

        # Determine number of objects for this image
        num_objects = min_objects + (i % (max_objects - min_objects + 1))
        yolo_lines = []
        objects = []

        for j in range(num_objects):
            class_id = j % num_classes
            # Random positions with spacing to avoid overlap
            x_center = 0.15 + (j * 0.25) + np.random.uniform(-0.05, 0.05)
            y_center = 0.15 + (j * 0.2) + np.random.uniform(-0.05, 0.05)
            width = 0.12
            height = 0.12

            # Clip to valid range [0, 1]
            x_center = np.clip(x_center, width / 2, 1 - width / 2)
            y_center = np.clip(y_center, height / 2, 1 - height / 2)

            yolo_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
            )
            objects.append((class_id, x_center, y_center, width, height))

        # Write YOLO annotation file
        label_path = labels_dir / f"image_{i:03d}.txt"
        label_path.write_text("".join(yolo_lines))
        image_annotations.append(objects)

    # Create data.yaml
    data_yaml_path = dataset_path / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump({"names": list(classes)}))

    return {
        "tmpdir": dataset_path,
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "data_yaml_path": str(data_yaml_path),
        "num_images": num_images,
        "image_size": image_size,
        "image_annotations": image_annotations,
    }


class _FakeDetachTensor:
    """Fake torch.Tensor supporting the cpu().detach().numpy() call chain."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    def cpu(self) -> _FakeDetachTensor:
        """Return self to allow chaining."""
        return self

    def detach(self) -> _FakeDetachTensor:
        """Return self to allow chaining."""
        return self

    def numpy(self) -> np.ndarray:
        """Return underlying array."""
        return self._arr


class _FakeDetectron2Boxes:
    """Fake Detectron2 Boxes exposing .tensor for the cpu().numpy() chain."""

    def __init__(self, xyxy: np.ndarray) -> None:
        self.tensor = _FakeTensor(xyxy)


class _FakeDetectron2Instances:
    """Fake Detectron2 Instances: pred_boxes, scores, pred_classes, optional masks."""

    def __init__(
        self,
        xyxy: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        masks: np.ndarray | None = None,
    ) -> None:
        self.pred_boxes = _FakeDetectron2Boxes(xyxy)
        self.scores = _FakeTensor(scores)
        self.pred_classes = _FakeTensor(class_ids)
        if masks is not None:
            self.pred_masks = _FakeTensor(masks)


class _FakeMMDetPredInstances:
    """Fake MMDetection pred_instances supporting the 'masks' in membership check."""

    def __init__(
        self,
        xyxy: np.ndarray,
        scores: np.ndarray,
        labels: np.ndarray,
        masks: np.ndarray | None = None,
    ) -> None:
        self.bboxes = _FakeTensor(xyxy)
        self.scores = _FakeTensor(scores)
        self.labels = _FakeTensor(labels)
        self._masks: np.ndarray | None = masks
        if masks is not None:
            self.masks = _FakeTensor(masks)

    def __contains__(self, key: str) -> bool:
        """Return True for 'masks' only when masks were provided at construction."""
        return key == "masks" and self._masks is not None


class _FakeMMDetResults:
    """Fake MMDetection inference result wrapping pred_instances."""

    def __init__(self, pred_instances: _FakeMMDetPredInstances) -> None:
        self.pred_instances = pred_instances


class _FakeDeepSparseResults:
    """Fake DeepSparse inference result with list attributes boxes, scores, labels."""

    def __init__(
        self,
        boxes: list[np.ndarray],
        scores: list[np.ndarray],
        labels: list[np.ndarray],
    ) -> None:
        self.boxes = boxes
        self.scores = scores
        self.labels = labels


class _FakeNCNNRect:
    """Fake ncnn Rect with x, y, w, h as numpy float32 scalars supporting .astype()."""

    def __init__(self, x: float, y: float, w: float, h: float) -> None:
        self.x = np.float32(x)
        self.y = np.float32(y)
        self.w = np.float32(w)
        self.h = np.float32(h)


class _FakeNCNNObject:
    """Fake ncnn detected object with rect, prob, label."""

    def __init__(
        self, x: float, y: float, w: float, h: float, prob: float, label: int
    ) -> None:
        self.rect = _FakeNCNNRect(x, y, w, h)
        self.prob = prob
        self.label = label


def create_predictions_with_class_iou_tests(
    gt_detections: Detections, num_classes: int
) -> Detections:
    """Create predictions that test IoU+class matching behavior.

    For each ground truth detection, creates predictions with different patterns:
    - Pattern 0 (i%3==0): Correct match (same bbox, correct class)
    - Pattern 1 (i%3==1): Wrong class with perfect IoU + correct class with offset
    - Pattern 2 (i%3==2): Correct class with slight offset

    This tests that predictions with wrong class don't match even with high IoU,
    which is the key fix in the confusion matrix calculation.

    Args:
        gt_detections: Ground truth detections to create predictions for
        num_classes: Total number of classes in the dataset

    Returns:
        Detections object with predictions designed to test IoU+class matching
    """
    if len(gt_detections) == 0:
        # No ground truth, return a single false positive
        return _create_detections(
            xyxy=[[10, 10, 50, 50]], class_id=[0], confidence=[0.9]
        )

    pred_boxes = []
    pred_classes = []
    pred_confs = []

    assert gt_detections.class_id is not None
    for i, (box, cls) in enumerate(zip(gt_detections.xyxy, gt_detections.class_id)):
        if i % 3 == 0:
            # Pattern 1: Correct match
            pred_boxes.append(box)
            pred_classes.append(cls)
            pred_confs.append(0.95)

        elif i % 3 == 1:
            # Pattern 2: Test the fix - add wrong class prediction with perfect IoU,
            # then correct class with slightly offset bbox
            wrong_cls = (cls + 1) % num_classes
            pred_boxes.append(box)  # Perfect IoU
            pred_classes.append(wrong_cls)  # Wrong class
            pred_confs.append(0.90)

            # Add correct class with slight offset
            offset_box = box + np.array([2, 2, 2, 2], dtype=np.float32)
            pred_boxes.append(offset_box)
            pred_classes.append(cls)  # Correct class
            pred_confs.append(0.85)

        else:
            # Pattern 3: Correct match with slight offset
            offset_box = box + np.array([1, 1, 1, 1], dtype=np.float32)
            pred_boxes.append(offset_box)
            pred_classes.append(cls)
            pred_confs.append(0.92)

    return _create_detections(
        xyxy=pred_boxes, class_id=pred_classes, confidence=pred_confs
    )


def write_browser_recorded_webm(
    path: str,
    frame_count: int = 60,
    audio_seconds: float = 0.0,
    slow_after: int | None = None,
    gap_after: int | None = None,
) -> None:
    """Write a ~30 fps VP8 WebM laid out like a browser `MediaRecorder` file.

    The header holds no frame rate and the timestamps are 1 ms ticks with uneven spacing
    (38, 28, 33 ms), so OpenCV reports the 1 kHz timebase as the rate. A positive
    `audio_seconds` adds a silent Opus track of that length, as a recording with a
    microphone has.
    """
    import av

    with av.open(path, mode="w", format="webm") as container:
        stream = container.add_stream("libvpx")
        stream.codec_context.width = 64
        stream.codec_context.height = 48
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.framerate = Fraction(0, 1)
        stream.time_base = Fraction(1, 1000)
        # Every stream must exist before the first packet writes the header.
        audio_stream = None
        if audio_seconds > 0:
            audio_stream = container.add_stream("libopus", rate=48000)
            audio_stream.codec_context.layout = "mono"
            audio_stream.time_base = Fraction(1, 48000)
        for index in range(frame_count):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), index * 4 % 256, dtype=np.uint8), format="bgr24"
            )
            jitter_ms = 5 if index % 3 == 1 else 0
            frame.pts = index * 33 + jitter_ms
            if slow_after is not None and index >= slow_after:
                frame.pts += (index - slow_after) * 66
            if gap_after is not None and index >= gap_after:
                frame.pts += 1000
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        if audio_stream is not None:
            _write_silent_opus(container, audio_stream, audio_seconds)
    _void_matroska_default_duration(path)


def _write_silent_opus(container: Any, stream: Any, seconds: float) -> None:
    """Mux `seconds` of silence into a 48 kHz mono Opus `stream` of `container`."""
    import av

    samples_per_frame = 960
    silence = np.zeros((1, samples_per_frame), dtype=np.int16)
    for index in range(round(seconds * 48000 / samples_per_frame)):
        frame = av.AudioFrame.from_ndarray(silence, format="s16", layout="mono")
        frame.sample_rate = 48000
        frame.time_base = Fraction(1, 48000)
        frame.pts = index * samples_per_frame
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def _void_matroska_default_duration(path: str) -> None:
    """Blank the track's `DefaultDuration`, the frame rate a browser never writes.

    PyAV before 19 writes a 24 fps `DefaultDuration` even when the frame rate is zero.
    The element is overwritten in place by an EBML `Void` element of the same length, so
    no parent size changes.
    """
    data = bytearray(Path(path).read_bytes())
    # DefaultDuration ID followed by a one-byte size of a 1-8 byte unsigned int.
    start = data.find(b"\x23\xe3\x83")
    if start < 0:
        return
    length = 4 + (data[start + 3] & 0x7F)
    # Void element: ID 0xEC, one-byte size, zero payload.
    data[start : start + length] = bytes([0xEC, 0x80 | (length - 2)]) + bytes(
        length - 2
    )
    Path(path).write_bytes(data)
