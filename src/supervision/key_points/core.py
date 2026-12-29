from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar, cast

import numpy as np
import numpy.typing as npt

from supervision.config import (
    CLASS_NAME_DATA_FIELD,
    HANDEDNESS_SCORE_DATA_FIELD,
    KEYPOINT_ALIGNED_DATA_FIELDS,
    KEYPOINTS_XY_DATA_FIELD,
    XYXY_DATA_FIELD,
)
from supervision.detection._data import (
    array_equal_or_none,
    get_data_item,
    is_data_equal,
    merge_data,
    set_data_item,
    stack_optional,
)
from supervision.detection._keypoints import (
    _has_joint_axis,
    _keypoint_boxes,
    _unpack_keypoints,
)
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import OverlapMetric
from supervision.detection.overlap.nms import _box_non_max_suppression
from supervision.detection.shapes._typing import (
    _DetectionDataType,
    _DetectionDataValueType,
    _is_bool_list,
    _is_scalar_row_index,
)
from supervision.detection.shapes.converters import xcycwh_to_xyxy
from supervision.utils.internal import _to_numpy, warn_deprecated
from supervision.validators import _validate_keypoints_fields

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    _AnyInteger: TypeAlias = np.integer[Any]
else:
    try:
        _AnyInteger = np.integer[Any]
    except TypeError:  # NumPy < 1.22 cannot subscript scalar types.
        _AnyInteger = np.integer


Index1D = (
    int
    | _AnyInteger
    | slice
    | list[int]
    | list[bool]
    | npt.NDArray[np.int_]
    | npt.NDArray[np.bool_]
)
Index2D = tuple[Index1D, Index1D]
_RowIndexInput = int | _AnyInteger | npt.NDArray[np.generic] | list[Any] | slice
_NormalizedRowIndex = npt.NDArray[np.generic] | list[Any] | slice
_SelectionValue = TypeVar("_SelectionValue")


def _own_selected_array(value: _SelectionValue) -> _SelectionValue:
    """Copy views and forwarded scalar arrays, retaining fresh array allocations.

    Args:
        value: A selected array, or any other field value, which is returned as is.

    Returns:
        An array that owns its data, or `value` when it is not an array or already
        owns its data.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> source = np.arange(4)
        >>> bool(np.shares_memory(_own_selected_array(source[1:]), source))
        False
        >>> fresh = source[[0, 1]]
        >>> _own_selected_array(fresh) is fresh
        True

        ```
    """
    # Copy views and 0-d arrays, which selection forwards as the source's own object.
    if isinstance(value, np.ndarray) and (value.ndim == 0 or not value.flags.owndata):
        return cast(_SelectionValue, value.copy())
    return value


#: Stable `class_id` assigned to each MediaPipe handedness label. The labels are the
#: only two values MediaPipe emits, so the mapping is fixed rather than discovered.
_HAND_CLASS_ID_BY_LABEL: dict[str, int] = {"Left": 0, "Right": 1}


def _handedness_pairs(
    top_categories: Iterable[Any], label_attr: str
) -> list[tuple[str, float]] | None:
    """Convert MediaPipe top-1 handedness categories into `(label, score)` pairs.

    Returns `None` as soon as any category is missing a label or a score, so the caller
    can drop handedness wholesale instead of emitting a partially filled array that
    would silently mis-align with `xy`.
    """
    pairs: list[tuple[str, float]] = []
    for top in top_categories:
        label = getattr(top, label_attr, None)
        score = getattr(top, "score", None)
        if label is None or score is None:
            return None
        pairs.append((str(label), float(score)))
    return pairs


def _tasks_api_handedness(mediapipe_results: Any) -> list[tuple[str, float]] | None:
    """Read handedness `(label, score)` pairs from a Tasks API `HandLandmarkerResult`.

    The Tasks API exposes `handedness` as one descending-score category list per hand;
    only the top-1 entry carries the `Left`/`Right` decision.
    """
    handedness = getattr(mediapipe_results, "handedness", None)
    if not handedness or not all(handedness):
        return None
    return _handedness_pairs(
        [categories[0] for categories in handedness], "category_name"
    )


def _legacy_handedness(mediapipe_results: Any) -> list[tuple[str, float]] | None:
    """Read handedness `(label, score)` pairs from a legacy `Hands` solution result.

    The legacy proto2 solution nests the same top-1 decision one level deeper, under
    `multi_handedness[i].classification`, and names the label field `label`.
    """
    multi_handedness = getattr(mediapipe_results, "multi_handedness", None)
    if not multi_handedness:
        return None
    classifications = [
        getattr(handedness, "classification", None) for handedness in multi_handedness
    ]
    if not all(classifications):
        return None
    return _handedness_pairs(
        [classification[0] for classification in classifications],  # type: ignore[index]
        "label",
    )


def _normalize_row_index(
    i: _RowIndexInput,
) -> _NormalizedRowIndex:
    """Normalise *i* to a 1-D row index for 1-D per-object fields.

    Handles:
    - Python int or np.integer scalar  -> np.array([int(i)])
    - boolean np.ndarray (any shape)   -> np.flatnonzero(i.ravel())
    - non-bool 0-d np.ndarray          -> reshaped to shape (1,)
    - list of bool                     -> np.flatnonzero(np.array(i))
    - slice, list of ints, 1-D ndarray -> returned as-is
    """
    if isinstance(i, np.ndarray):
        if i.dtype == bool:
            return np.flatnonzero(i.ravel())
        if i.ndim == 0:
            return i.reshape(1)
        return i
    if isinstance(i, list):
        if i and all(isinstance(x, bool) for x in i):
            return np.flatnonzero(np.array(i))
        return i
    if _is_scalar_row_index(i):
        return np.array([int(i)])
    return cast(_NormalizedRowIndex, i)


@dataclass(init=False)
class KeyPoints:
    """The :class:`~supervision.key_points.core.KeyPoints` class standardizes results
    from various keypoint detection and pose estimation models into a consistent format.
    This class simplifies data manipulation and filtering, providing a uniform API for
    integration with Supervision [keypoints annotators](/latest/keypoint/annotators).

    === "RF-DETR"

        [RF-DETR](https://github.com/roboflow/rf-detr) keypoint models return
        :class:`~supervision.key_points.core.KeyPoints` directly from
        `model.predict()` — no additional
        conversion is needed.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from rfdetr import RFDETRKeypointPreview

        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        model = RFDETRKeypointPreview()

        # cv2 loads BGR; RF-DETR expects RGB.
        key_points = model.predict(image[:, :, ::-1])
        ```

    === "Ultralytics"

        Use :meth:`~supervision.key_points.core.KeyPoints.from_ultralytics`,
        which accepts [YOLOv8-pose](https://docs.ultralytics.com/models/yolov8/),
        [YOLO11-pose](https://docs.ultralytics.com/models/yolo11/)
        [pose](https://docs.ultralytics.com/tasks/pose/) result.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from ultralytics import YOLO

        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        model = YOLO('yolo11s-pose.pt')

        result = model(image)[0]
        key_points = sv.KeyPoints.from_ultralytics(result)
        ```

    === "Inference"

        Use :meth:`~supervision.key_points.core.KeyPoints.from_inference`
        method, which accepts [Inference](https://inference.roboflow.com/) pose result.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from inference import get_model

        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        model = get_model(model_id="<POSE_MODEL_ID>", api_key="<ROBOFLOW_API_KEY>")

        result = model.infer(image)[0]
        key_points = sv.KeyPoints.from_inference(result)
        ```

    === "MediaPipe"

        Use :meth:`~supervision.key_points.core.KeyPoints.from_mediapipe`
        method, which accepts [MediaPipe](https://github.com/google-ai-edge/mediapipe)
        pose result.


        ```python
        from supervision import _cv2 as cv2
        import mediapipe as mp
        import supervision as sv

        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        image_height, image_width, _ = image.shape
        mediapipe_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path="pose_landmarker_heavy.task"
            ),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_poses=2)

        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        with PoseLandmarker.create_from_options(options) as landmarker:
            pose_landmarker_result = landmarker.detect(mediapipe_image)

        key_points = sv.KeyPoints.from_mediapipe(
            pose_landmarker_result, (image_width, image_height))
        ```

    === "Transformers"

        Use :meth:`~supervision.key_points.core.KeyPoints.from_transformers`
        method, which accepts [ViTPose](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vitpose) result.

        ```python
        from PIL import Image
        import requests
        import supervision as sv
        import torch
        from transformers import (
            AutoProcessor,
            RTDetrForObjectDetection,
            VitPoseForPoseEstimation,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        image = Image.open("<SOURCE_IMAGE_PATH>")

        DETECTION_MODEL_ID = "PekingU/rtdetr_r50vd_coco_o365"

        detection_processor = AutoProcessor.from_pretrained(DETECTION_MODEL_ID, use_fast=True)
        detection_model = RTDetrForObjectDetection.from_pretrained(DETECTION_MODEL_ID).to(device)

        inputs = detection_processor(images=image, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = detection_model(**inputs)

        target_size = torch.tensor([(image.height, image.width)])
        results = detection_processor.post_process_object_detection(
            outputs, target_sizes=target_size, threshold=0.3)

        detections = sv.Detections.from_transformers(results[0])
        boxes = sv.xyxy_to_xywh(detections[detections.class_id == 0].xyxy)

        POSE_ESTIMATION_MODEL_ID = "usyd-community/vitpose-base-simple"

        pose_estimation_processor = AutoProcessor.from_pretrained(POSE_ESTIMATION_MODEL_ID)
        pose_estimation_model = VitPoseForPoseEstimation.from_pretrained(
            POSE_ESTIMATION_MODEL_ID).to(device)

        inputs = pose_estimation_processor(image, boxes=[boxes], return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = pose_estimation_model(**inputs)

        results = pose_estimation_processor.post_process_pose_estimation(outputs, boxes=[boxes])
        key_point = sv.KeyPoints.from_transformers(
            results[0], num_keypoints=len(pose_estimation_model.config.id2label)
        )
        ```

    Attributes:
        xy: An array of shape `(n, m, 2)` containing
            `n` detected objects, each composed of `m` equally-sized
            sets of key points, where each point is `[x, y]`.
        class_id: An array of shape
            `(n,)` containing the class ids of the detected objects.
        keypoint_confidence: An array of shape
            `(n, m)` containing the confidence scores of each keypoint.
        detection_confidence: An array of shape
            `(n,)` containing the detection-level confidence scores.
        visible: An optional boolean array of shape
            `(n, m)` indicating which keypoints are visible. When ``None``,
            all keypoints are treated as visible. Set this to filter anchors
            without removing data: ``key_points.visible = key_points.keypoint_confidence > 0.3``.
        data: A dictionary containing additional
            data where each key is a string representing the data type, and the value
            is either a NumPy array or a list of corresponding data of length `n`
            (one entry per detected object), or a zero-dimensional NumPy array
            containing data shared across objects. Scalar arrays are preserved by
            object selection, but :meth:`~supervision.key_points.core.KeyPoints.merge`
            does not support them. Keypoint-aligned data fields require an array with
            both object and keypoint dimensions. Entry `i` of a per-object value
            describes the skeleton `xy[i]`; `class_name` holds its class, `xyxy` its
            box, `iscrowd` and `area` its COCO annotation values. The keys in
            `supervision.config.KEYPOINT_ALIGNED_DATA_FIELDS`, such as
            `keypoints_class_name`, follow key point selection when the value has
            the `(n, m)` joint grid of `xy`; other shapes are indexed per object.
    """  # noqa: E501 // docs

    xy: npt.NDArray[np.floating[Any]]
    class_id: npt.NDArray[np.int_] | None = None
    keypoint_confidence: npt.NDArray[np.float32] | None = None
    detection_confidence: npt.NDArray[np.float32] | None = None
    visible: npt.NDArray[np.bool_] | None = None
    data: _DetectionDataType = field(default_factory=dict)

    def __init__(
        self,
        xy: npt.NDArray[np.floating[Any]],
        class_id: npt.NDArray[np.int_] | None = None,
        keypoint_confidence: npt.NDArray[np.float32] | None = None,
        detection_confidence: npt.NDArray[np.float32] | None = None,
        visible: npt.NDArray[np.bool_] | None = None,
        data: _DetectionDataType | None = None,
    ) -> None:
        """Initialize KeyPoints.

        Args:
            xy: Array of shape `(n, m, 2)` with keypoint coordinates.
            class_id: Array of shape `(n,)` with class IDs. Defaults to None.
            keypoint_confidence: Array of shape `(n, m)` with per-keypoint
                confidence scores. Defaults to None.
            detection_confidence: Array of shape `(n,)` with detection-level
                confidence scores. Defaults to None.
            visible: Boolean array of shape `(n, m)` indicating visible
                keypoints. Defaults to None.
            data: Dictionary of additional per-detection data arrays.
                Defaults to an empty dict.
        """
        self.xy = xy
        self.class_id = class_id
        self.keypoint_confidence = keypoint_confidence
        self.detection_confidence = detection_confidence
        self.visible = visible
        self.data = data if data is not None else {}
        self.__post_init__()

    def __post_init__(self) -> None:
        _validate_keypoints_fields(
            xy=self.xy,
            class_id=self.class_id,
            confidence=self.keypoint_confidence,
            detection_confidence=self.detection_confidence,
            visible=self.visible,
            data=self.data,
        )

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign an attribute, rejecting the ``confidence`` name removed in `0.32.0`.

        Without this guard, ``key_points.confidence = ...`` would silently create a
        detached attribute that nothing reads, so code written for earlier releases
        would keep running while its confidence update is ignored. Reading
        ``confidence`` raises the default :class:`AttributeError`.

        Args:
            name: Name of the attribute to assign.
            value: Value to assign.

        Raises:
            AttributeError: If ``name`` is ``"confidence"``; assign
                ``keypoint_confidence`` instead.
        """
        if name == "confidence":
            raise AttributeError(
                "'KeyPoints.confidence' was removed in `0.32.0`. "
                "Assign 'KeyPoints.keypoint_confidence' instead."
            )
        super().__setattr__(name, value)

    def __len__(self) -> int:
        """Returns the number of objects in the
        :class:`~supervision.key_points.core.KeyPoints` object.

        Returns:
            The number of objects.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> xy = np.array([[[10, 20], [30, 40]]], dtype=np.float32)
            >>> key_points = sv.KeyPoints(xy=xy)
            >>> len(key_points)
            1

            ```
        """
        return len(self.xy)

    def __iter__(
        self,
    ) -> Iterator[
        tuple[
            npt.NDArray[np.floating[Any]],
            npt.NDArray[np.float32] | None,
            npt.NDArray[np.int_] | None,
            _DetectionDataType,
        ]
    ]:
        """Iterates over the Keypoint object and yield a tuple of `(xy,
        keypoint_confidence, class_id, data)` for each object detection."""
        for i in range(len(self.xy)):
            yield (
                self.xy[i],
                self.keypoint_confidence[i]
                if self.keypoint_confidence is not None
                else None,
                self.class_id[i] if self.class_id is not None else None,
                get_data_item(self.data, i),
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KeyPoints):
            return NotImplemented
        return all(
            [
                np.array_equal(self.xy, other.xy),
                array_equal_or_none(self.class_id, other.class_id),
                array_equal_or_none(
                    self.keypoint_confidence, other.keypoint_confidence
                ),
                array_equal_or_none(
                    self.detection_confidence, other.detection_confidence
                ),
                array_equal_or_none(self.visible, other.visible),
                is_data_equal(self.data, other.data),
            ]
        )

    @classmethod
    def from_detections(cls, detections: Detections) -> KeyPoints:
        """Create key points from the ``keypoints_*`` entries of detections.

        Reads the layout written by
        :meth:`~supervision.detection.core.Detections.from_key_points` and by
        Roboflow Workflows. Each joint moves to the column given by
        ``keypoints_class_id``; without that entry the columns stay as they are.
        In ``keypoints_class_name``, both ``""`` and ``b""`` mark padding even at
        nonzero coordinates. Without names, only ``[0, 0]`` marks padding.
        When every joint has its COCO name and ``keypoints_class_id`` gives its
        COCO slot, the skeletons get all 17 columns, even if the last joints
        are missing everywhere. Without that entry nothing is widened.

        ``xyxy`` goes to ``data["xyxy"]`` and ``confidence`` to
        ``detection_confidence``. ``mask``, ``tracker_id`` and ``metadata`` have
        no place in :class:`~supervision.key_points.core.KeyPoints` and are dropped.
        Joint-aligned ``keypoint_visibility`` and ``covariance`` move with the
        coordinates in both directions. Per-object entries are copied unchanged.
        Padding cells lose their coordinates, scores, names and other aligned
        values. Detections without objects and without a
        ``keypoints_xy`` entry become empty key points, and their other ``data``
        entries are dropped.

        Args:
            detections: Detections holding at least ``data["keypoints_xy"]`` of
                shape `(n, m, 2)`. Empty detections need no entry; those that have
                one keep its key point count.

        Returns:
            The key points, one skeleton per detection, owning their arrays.

        Raises:
            ValueError: If ``keypoints_xy`` is missing, a ``keypoints_*`` entry has
                the wrong shape, or ``keypoints_class_id`` holds an id that is not
                a finite whole number of at least 0, an id repeated within one
                object, or one that widens the rows beyond 1024 columns. Integer
                coordinates are read as ``float64``.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 50, 50]], dtype=np.float32),
            ...     data={
            ...         "keypoints_xy": np.array([[[10, 20], [30, 40]]]),
            ...         "keypoints_class_id": np.array([[0, 2]]),
            ...     },
            ... )
            >>> key_points = sv.KeyPoints.from_detections(detections)
            >>> key_points.xy.tolist()
            [[[10.0, 20.0], [0.0, 0.0], [30.0, 40.0]]]

            ```
        """
        if len(detections) == 0 and KEYPOINTS_XY_DATA_FIELD not in detections.data:
            return cls.empty()

        xy, keypoint_confidence, visible, data = _unpack_keypoints(detections.data)
        data[XYXY_DATA_FIELD] = detections.xyxy.copy()
        class_id = None
        if detections.class_id is not None:
            class_id = detections.class_id.copy()
        detection_confidence = None
        if detections.confidence is not None:
            detection_confidence = detections.confidence.astype(np.float32)

        return cls(
            xy=xy,
            class_id=class_id,
            keypoint_confidence=keypoint_confidence,
            detection_confidence=detection_confidence,
            visible=visible,
            data=data,
        )

    @classmethod
    def from_inference(
        cls,
        inference_result: Any,
        *,
        num_keypoints: int | None = None,
        include_boxes: bool = False,
    ) -> KeyPoints:
        """
        Create a :class:`~supervision.key_points.core.KeyPoints` object from the
        [Roboflow](https://roboflow.com/)
        API inference result or the [Inference](https://inference.roboflow.com/)
        package results.

        Args:
            inference_result: The result from the
                Roboflow API or Inference package containing predictions with keypoints.
            num_keypoints: Full skeleton size, when known. Inference leaves out key
                points scored below the request's `keypoint_confidence`, so without
                it the key point axis ends at the largest key point index any
                object kept. Supply it to keep trailing key points that every
                object lost, so frames load with the same number of key points,
                including when no objects are detected.
            include_boxes: Store the box the model predicted for each object in
                `data["xyxy"]`, where
                :meth:`~supervision.detection.core.Detections.from_key_points`
                uses it instead of fitting a box to the key points. Defaults to
                False, so the result can still be merged with key points that have
                no boxes.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates, class IDs,
                class names, and per-keypoint confidences when supplied by the
                source result. `detection_confidence` is populated only when every
                prediction has a non-`None` object confidence; if any prediction
                omits it or sets it to `None`, the field is `None` for the batch and
                `as_detections()` uses keypoint-confidence means for all predictions.
                Two-value keypoints have `keypoint_confidence=None`. Omitted key
                points are zero-filled slots.
                With `include_boxes`, `data["xyxy"]` holds the predicted boxes,
                unless a prediction has none.

        Raises:
            ValueError: If `inference_result` is a list.
            ValueError: If `num_keypoints` is not positive.
            ValueError: If `num_keypoints` cannot contain the retained key point
                indices.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from inference import get_model

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = get_model(model_id="<POSE_MODEL_ID>", api_key="<ROBOFLOW_API_KEY>")

            result = model.infer(image)[0]
            key_points = sv.KeyPoints.from_inference(result)
            ```

            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from inference_sdk import InferenceHTTPClient

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            client = InferenceHTTPClient(
                api_url="https://detect.roboflow.com",
                api_key="<ROBOFLOW_API_KEY>"
            )

            result = client.infer(image, model_id="<POSE_MODEL_ID>")
            key_points = sv.KeyPoints.from_inference(result, num_keypoints=17)
            ```

            Keep the box the model predicted:

            ```pycon
            >>> import supervision as sv
            >>> result = {
            ...     "predictions": [
            ...         {
            ...             "x": 50, "y": 60, "width": 80, "height": 100,
            ...             "class_id": 0, "class": "person", "confidence": 0.9,
            ...             "keypoints": [
            ...                 {"x": 45, "y": 30, "confidence": 0.9, "class_id": 0},
            ...                 {"x": 60, "y": 70, "confidence": 0.8, "class_id": 1},
            ...             ],
            ...         }
            ...     ]
            ... }
            >>> key_points = sv.KeyPoints.from_inference(result)
            >>> sv.Detections.from_key_points(key_points).xyxy.tolist()
            [[45.0, 30.0, 60.0, 70.0]]
            >>> key_points = sv.KeyPoints.from_inference(result, include_boxes=True)
            >>> sv.Detections.from_key_points(key_points).xyxy.tolist()
            [[10.0, 10.0, 90.0, 110.0]]

            ```
        """
        if isinstance(inference_result, list):
            raise ValueError(
                "from_inference() operates on a single result at a time."
                "You can retrieve it like so:  inference_result = model.infer(image)[0]"
            )
        if num_keypoints is not None and num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive.")

        if hasattr(inference_result, "dict"):
            inference_result = inference_result.dict(exclude_none=True, by_alias=True)
        elif hasattr(inference_result, "json"):
            inference_result = inference_result.json()
        if not inference_result.get("predictions"):
            if num_keypoints is None:
                return cls.empty()
            return cls(
                xy=np.empty((0, num_keypoints, 2), dtype=np.float32),
                class_id=np.array([], dtype=int),
                keypoint_confidence=np.empty((0, num_keypoints), dtype=np.float32),
                detection_confidence=np.array([], dtype=np.float32),
            )

        predictions = inference_result["predictions"]

        # Inference omits every key point scored below the request's
        # `keypoint_confidence`, so objects can list different key points. Each key
        # point's `class_id` is its index in the skeleton; placing it there keeps
        # skeleton edges on the right joints. Results without that field fall back
        # to list order. Omitted slots stay at (0, 0) with zero confidence, the
        # missing-key-point marker that the annotators and `as_detections` skip.
        slots = [
            [
                keypoint.get("class_id", position)
                for position, keypoint in enumerate(prediction["keypoints"])
            ]
            for prediction in predictions
        ]
        keypoint_count = max(
            (max(object_slots) + 1 for object_slots in slots if object_slots),
            default=0,
        )
        if num_keypoints is not None:
            if keypoint_count > num_keypoints:
                raise ValueError("num_keypoints must include all retained key points.")
            keypoint_count = num_keypoints

        xy = np.zeros((len(predictions), keypoint_count, 2), dtype=np.float32)
        confidence = np.zeros((len(predictions), keypoint_count), dtype=np.float32)
        for object_index, (prediction, object_slots) in enumerate(
            zip(predictions, slots)
        ):
            for slot, keypoint in zip(object_slots, prediction["keypoints"]):
                xy[object_index, slot] = (keypoint["x"], keypoint["y"])
                confidence[object_index, slot] = keypoint["confidence"]

        class_id = np.array([prediction["class_id"] for prediction in predictions])
        class_names = np.array([prediction["class"] for prediction in predictions])
        data: _DetectionDataType = {CLASS_NAME_DATA_FIELD: class_names}
        box_fields = ("x", "y", "width", "height")
        # One row per object is needed, so a single incomplete box leaves out all.
        if include_boxes and all(
            prediction.get(name) is not None
            for prediction in predictions
            for name in box_fields
        ):
            boxes_xywh = np.array(
                [[item[name] for name in box_fields] for item in predictions]
            )
            data[XYXY_DATA_FIELD] = xcycwh_to_xyxy(boxes_xywh).astype(np.float32)

        # This batch-wide field cannot represent a partially missing score vector.
        detection_confidence = None
        if all(prediction.get("confidence") is not None for prediction in predictions):
            detection_confidence = np.array(
                [prediction["confidence"] for prediction in predictions],
                dtype=np.float32,
            )

        return cls(
            xy=xy,
            keypoint_confidence=confidence,
            detection_confidence=detection_confidence,
            class_id=class_id.astype(int),
            data=data,
        )

    @classmethod
    def from_mediapipe(
        cls, mediapipe_results: Any, resolution_wh: tuple[int, int]
    ) -> KeyPoints:
        """
        Creates a :class:`~supervision.key_points.core.KeyPoints` instance from a
        [MediaPipe](https://github.com/google-ai-edge/mediapipe)
        pose, face, or hand landmark detection inference result.

        Args:
            mediapipe_results: The output results from Mediapipe. It supports pose,
                face, and hand landmarks from `PoseLandmarker`, `FaceLandmarker`,
                `HandLandmarker`, and the legacy ones from `Pose`, `FaceMesh`, and
                `Hands`.
            resolution_wh: A tuple of the form `(width, height)` representing the
                resolution of the frame.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates and
                confidences of each keypoint.

        !!! tip
            Before you start, download model bundles from the MediaPipe website:
            [pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/index#models),
            [face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/index#models),
            [hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/index#models).

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import mediapipe as mp
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            image_height, image_width, _ = image.shape
            mediapipe_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            options = mp.tasks.vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path="pose_landmarker_heavy.task"
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_poses=2)

            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            with PoseLandmarker.create_from_options(options) as landmarker:
                pose_landmarker_result = landmarker.detect(mediapipe_image)

            key_points = sv.KeyPoints.from_mediapipe(
                pose_landmarker_result, (image_width, image_height))
            ```

            ```python
            from supervision import _cv2 as cv2
            import mediapipe as mp
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            image_height, image_width, _ = image.shape
            mediapipe_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path="face_landmarker.task"
                ),
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=2)

            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            with FaceLandmarker.create_from_options(options) as landmarker:
                face_landmarker_result = landmarker.detect(mediapipe_image)

            key_points = sv.KeyPoints.from_mediapipe(
                face_landmarker_result, (image_width, image_height))
            ```

            ```python
            from supervision import _cv2 as cv2
            import mediapipe as mp
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            image_height, image_width, _ = image.shape
            mediapipe_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path="hand_landmarker.task"
                ),
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=2)

            HandLandmarker = mp.tasks.vision.HandLandmarker
            with HandLandmarker.create_from_options(options) as landmarker:
                hand_landmarker_result = landmarker.detect(mediapipe_image)

            key_points = sv.KeyPoints.from_mediapipe(
                hand_landmarker_result, (image_width, image_height))
            ```

        """
        landmark_fields = (
            "pose_landmarks",
            "face_landmarks",
            "hand_landmarks",
            "multi_face_landmarks",
            "multi_hand_landmarks",
        )

        # Only pose models populate `visibility` with a real score. Hand and face
        # landmarks always declare the field but leave it unset, so the hand and
        # face branches below opt out of reading it.
        read_landmark_visibility = True

        # Handedness lives beside the landmarks on the original result object, so it
        # is captured per branch before `results` flattens that structure away. Hand
        # models are the only ones that report it; it stays `None` everywhere else.
        handedness_pairs: list[tuple[str, float]] | None = None

        if getattr(mediapipe_results, "pose_landmarks", None) is not None:
            results = mediapipe_results.pose_landmarks
            if not isinstance(mediapipe_results.pose_landmarks, list):
                results = [
                    [landmark for landmark in mediapipe_results.pose_landmarks.landmark]
                ]
        elif getattr(mediapipe_results, "face_landmarks", None) is not None:
            results = mediapipe_results.face_landmarks
            read_landmark_visibility = False
        elif getattr(mediapipe_results, "hand_landmarks", None) is not None:
            results = mediapipe_results.hand_landmarks
            read_landmark_visibility = False
            handedness_pairs = _tasks_api_handedness(mediapipe_results)
        elif getattr(mediapipe_results, "multi_face_landmarks", None) is not None:
            results = [
                face_landmark.landmark
                for face_landmark in mediapipe_results.multi_face_landmarks
            ]
            read_landmark_visibility = False
        elif getattr(mediapipe_results, "multi_hand_landmarks", None) is not None:
            results = [
                hand_landmark.landmark
                for hand_landmark in mediapipe_results.multi_hand_landmarks
            ]
            read_landmark_visibility = False
            handedness_pairs = _legacy_handedness(mediapipe_results)
        elif any(hasattr(mediapipe_results, field) for field in landmark_fields):
            # A recognized result object that simply detected nothing: MediaPipe
            # reports `None` rather than an empty container, so this is not an error.
            results = []
        else:
            # Reject unsupported MediaPipe-like payloads before landmark parsing.
            raise ValueError(
                "Unsupported MediaPipe result type. Expected an object with one "
                f"of: {', '.join(landmark_fields)}."
            )

        if len(results) == 0:
            return cls.empty()

        xy = []
        confidence = []
        for pose in results:
            prediction_xy = []
            prediction_confidence = []
            for landmark in pose:
                keypoint_xy = [
                    landmark.x * resolution_wh[0],
                    landmark.y * resolution_wh[1],
                ]
                prediction_xy.append(keypoint_xy)

                # The Tasks API from MediaPipe 0.10.32 leaves `visibility` as None
                # when unset, while earlier Tasks API releases and the legacy
                # proto2 solutions default it to 0.0. Neither is a real score for
                # hand and face models, so those keypoints are reported as fully
                # visible instead of as fabricated zero confidence.
                visibility = getattr(landmark, "visibility", None)
                if visibility is None or not read_landmark_visibility:
                    visibility = 1.0
                prediction_confidence.append(visibility)

            xy.append(prediction_xy)
            confidence.append(prediction_confidence)

        # Handedness is all-or-nothing: a count mismatch or an unrecognised label
        # would misalign `class_id` with `xy`, so both outputs are dropped together
        # rather than filled with a guessed value for the offending hand.
        class_id: npt.NDArray[np.int_] | None = None
        data: _DetectionDataType = {}
        # Handedness read and every label is a MediaPipe one, so each has a class id.
        labels_are_known = handedness_pairs is not None and all(
            label in _HAND_CLASS_ID_BY_LABEL for label, _ in handedness_pairs
        )
        # Fill `class_id` and the score only when every hand has a known label.
        if (
            # Handedness was read, and every label has a class id to map to.
            handedness_pairs is not None
            and labels_are_known
            # One pair per detected hand, so `class_id` stays aligned with `xy`.
            and len(handedness_pairs) == len(results)
        ):
            class_id = np.array(
                [_HAND_CLASS_ID_BY_LABEL[label] for label, _ in handedness_pairs],
                dtype=int,
            )
            data[HANDEDNESS_SCORE_DATA_FIELD] = np.array(
                [score for _, score in handedness_pairs], dtype=np.float32
            )

        return cls(
            xy=np.array(xy, dtype=np.float32),
            keypoint_confidence=np.array(confidence, dtype=np.float32),
            class_id=class_id,
            data=data,
        )

    @classmethod
    def from_ultralytics(
        cls, ultralytics_results: Any, *, include_boxes: bool = False
    ) -> KeyPoints:
        """
        Creates a :class:`~supervision.key_points.core.KeyPoints` instance from a
        [YOLOv8](https://github.com/ultralytics/ultralytics) pose inference result.

        Args:
            ultralytics_results: The output Results instance from YOLOv8,
                with tensor or NumPy properties (including `Results.numpy()`).
            include_boxes: Store the box the model predicted for each object in
                `data["xyxy"]`, where
                :meth:`~supervision.detection.core.Detections.from_key_points`
                uses it instead of fitting a box to the key points. Defaults to
                False, so the result can still be merged with key points that have
                no boxes.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates, class IDs,
                class names, detection confidences, and confidences of each keypoint.
                With `include_boxes`, `data["xyxy"]` holds the predicted boxes.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from ultralytics import YOLO

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = YOLO('yolov8s-pose.pt')

            result = model(image)[0]
            key_points = sv.KeyPoints.from_ultralytics(result)
            ```
        """
        xy = _to_numpy(ultralytics_results.keypoints.xy)
        if xy.size == 0:
            return cls.empty()

        class_id = _to_numpy(ultralytics_results.boxes.cls).astype(int)
        class_names = np.array([ultralytics_results.names[i] for i in class_id])

        # Models trained with a two-value `kpt_shape` report no per-keypoint
        # visibility, and Ultralytics exposes `keypoints.conf` as `None` for them.
        keypoints_conf = ultralytics_results.keypoints.conf
        confidence = None if keypoints_conf is None else _to_numpy(keypoints_conf)
        detection_confidence = _to_numpy(ultralytics_results.boxes.conf)
        data: _DetectionDataType = {CLASS_NAME_DATA_FIELD: class_names}
        if include_boxes:
            data[XYXY_DATA_FIELD] = _to_numpy(ultralytics_results.boxes.xyxy)
        return cls(
            xy=xy,
            class_id=class_id,
            keypoint_confidence=confidence,
            detection_confidence=detection_confidence,
            data=data,
        )

    @classmethod
    def from_yolo_nas(
        cls, yolo_nas_results: Any, *, include_boxes: bool = False
    ) -> KeyPoints:
        """
        Create a :class:`~supervision.key_points.core.KeyPoints` instance from a
        [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS-POSE.md)
        pose inference results.

        Args:
            yolo_nas_results: The output object from YOLO NAS.
            include_boxes: Store the box the model predicted for each object in
                `data["xyxy"]`, where
                :meth:`~supervision.detection.core.Detections.from_key_points`
                uses it instead of fitting a box to the key points. Defaults to
                False, so the result can still be merged with key points that have
                no boxes.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates, class IDs,
                class names, detection confidences, and confidences of each keypoint.
                With `include_boxes`, `data["xyxy"]` holds the predicted boxes,
                when the result has them.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import torch
            import supervision as sv
            import super_gradients

            image = cv2.imread("<SOURCE_IMAGE_PATH>")

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = super_gradients.training.models.get(
                "yolo_nas_pose_s", pretrained_weights="coco_pose").to(device)

            results = model.predict(image, conf=0.1)
            key_points = sv.KeyPoints.from_yolo_nas(results)
            ```
        """
        if len(yolo_nas_results.prediction.poses) == 0:
            return cls.empty()

        xy = yolo_nas_results.prediction.poses[:, :, :2]
        confidence = yolo_nas_results.prediction.poses[:, :, 2]
        detection_confidence = yolo_nas_results.prediction.scores

        # yolo_nas_results treats params differently.
        # prediction.labels may not exist, whereas class_names might be None
        if hasattr(yolo_nas_results.prediction, "labels"):
            class_id = yolo_nas_results.prediction.labels  # np.array[int]
        else:
            class_id = None

        data: _DetectionDataType = {}
        if class_id is not None and yolo_nas_results.class_names is not None:
            class_names = []
            for c_id in class_id:
                name = yolo_nas_results.class_names[c_id]  # tuple[str]
                class_names.append(name)
            data[CLASS_NAME_DATA_FIELD] = class_names
        boxes = getattr(yolo_nas_results.prediction, "bboxes_xyxy", None)
        if include_boxes and boxes is not None:
            data[XYXY_DATA_FIELD] = _to_numpy(boxes)

        return cls(
            xy=xy,
            keypoint_confidence=confidence,
            detection_confidence=detection_confidence,
            class_id=class_id,
            data=data,
        )

    @classmethod
    def from_detectron2(
        cls, detectron2_results: Any, *, include_boxes: bool = False
    ) -> KeyPoints:
        """
        Create a :class:`~supervision.key_points.core.KeyPoints` object from the
        [Detectron2](https://github.com/facebookresearch/detectron2) inference result.

        Args:
            detectron2_results: The output of a
                Detectron2 model containing instances with prediction data.
            include_boxes: Store the box the model predicted for each object in
                `data["xyxy"]`, where
                :meth:`~supervision.detection.core.Detections.from_key_points`
                uses it instead of fitting a box to the key points. Defaults to
                False, so the result can still be merged with key points that have
                no boxes.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates, class IDs,
                detection confidences, and confidences of each keypoint.
                With `include_boxes`, `data["xyxy"]` holds the predicted boxes,
                when the result has them.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from detectron2.engine import DefaultPredictor
            from detectron2.config import get_cfg


            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            cfg = get_cfg()
            cfg.merge_from_file("<CONFIG_PATH>")
            cfg.MODEL.WEIGHTS = "<WEIGHTS_PATH>"
            predictor = DefaultPredictor(cfg)

            result = predictor(image)
            keypoints = sv.KeyPoints.from_detectron2(result)
            ```
        """

        if hasattr(detectron2_results["instances"], "pred_keypoints"):
            if detectron2_results["instances"].pred_keypoints.cpu().numpy().size == 0:
                return cls.empty()
            data: _DetectionDataType = {}
            if include_boxes and hasattr(detectron2_results["instances"], "pred_boxes"):
                data[XYXY_DATA_FIELD] = (
                    detectron2_results["instances"].pred_boxes.tensor.cpu().numpy()
                )
            return cls(
                xy=detectron2_results["instances"]
                .pred_keypoints.cpu()
                .numpy()[:, :, :2],
                keypoint_confidence=detectron2_results["instances"]
                .pred_keypoints.cpu()
                .numpy()[:, :, 2],
                detection_confidence=detectron2_results["instances"]
                .scores.cpu()
                .numpy(),
                class_id=detectron2_results["instances"]
                .pred_classes.cpu()
                .numpy()
                .astype(int),
                data=data,
            )
        else:
            return cls.empty()

    @classmethod
    def from_transformers(
        cls, transformers_results: Any, *, num_keypoints: int | None = None
    ) -> KeyPoints:
        """
        Create a :class:`~supervision.key_points.core.KeyPoints` object from the
        [Transformers](https://github.com/huggingface/transformers) inference result.

        Args:
            transformers_results: The per-image output of a Transformers pose
                post-processor: a list with one dict of prediction data per
                detected pose. An empty list means no poses were detected.
            num_keypoints: Full skeleton size, when known. Supply this to retain
                trailing joints removed by confidence filtering. Defaults to the
                largest retained joint label plus one. A pose with no retained
                joints is kept as zero-filled slots when this is supplied.

        Returns:
            A :class:`~supervision.key_points.core.KeyPoints` object containing
            the keypoint coordinates and confidences of each pose. Every pose has
                class ID `0`: the post-processor estimates poses for boxes of one
                object category and reports no class of its own. An empty
                `transformers_results` returns
                :meth:`~supervision.key_points.core.KeyPoints.empty`.
                Joint `labels` retain their skeleton indices after confidence
                filtering. Missing slots have zero coordinates and confidence;
                the joint axis ends at the largest retained label unless
                `num_keypoints` is supplied. Results without `labels` use their
                keypoint list order.

        Raises:
            ValueError: If `num_keypoints` is not positive.
            ValueError: If `num_keypoints` cannot contain the retained joint
                labels.
            ValueError: If a pose has a negative or repeated joint label.

        Examples:
            ```python
            from PIL import Image
            import requests
            import supervision as sv
            import torch
            from transformers import (
                AutoProcessor,
                RTDetrForObjectDetection,
                VitPoseForPoseEstimation,
            )

            device = "cuda" if torch.cuda.is_available() else "cpu"
            image = Image.open("<SOURCE_IMAGE_PATH>")

            DETECTION_MODEL_ID = "PekingU/rtdetr_r50vd_coco_o365"

            detection_processor = AutoProcessor.from_pretrained(DETECTION_MODEL_ID, use_fast=True)
            detection_model = RTDetrForObjectDetection.from_pretrained(DETECTION_MODEL_ID).to(device)

            inputs = detection_processor(images=image, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = detection_model(**inputs)

            target_size = torch.tensor([(image.height, image.width)])
            results = detection_processor.post_process_object_detection(
                outputs, target_sizes=target_size, threshold=0.3)

            detections = sv.Detections.from_transformers(results[0])
            boxes = sv.xyxy_to_xywh(detections[detections.class_id == 0].xyxy)

            POSE_ESTIMATION_MODEL_ID = "usyd-community/vitpose-base-simple"

            pose_estimation_processor = AutoProcessor.from_pretrained(POSE_ESTIMATION_MODEL_ID)
            pose_estimation_model = VitPoseForPoseEstimation.from_pretrained(
                POSE_ESTIMATION_MODEL_ID).to(device)

            inputs = pose_estimation_processor(image, boxes=[boxes], return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = pose_estimation_model(**inputs)

            results = pose_estimation_processor.post_process_pose_estimation(outputs, boxes=[boxes])
            key_point = sv.KeyPoints.from_transformers(
                results[0], num_keypoints=len(pose_estimation_model.config.id2label)
            )
            ```

        """  # noqa: E501 // docs

        if num_keypoints is not None and num_keypoints <= 0:
            raise ValueError("num_keypoints must be positive.")

        if len(transformers_results) == 0:
            return cls.empty()

        if "keypoints" in transformers_results[0]:

            def pose_to_numpy(value: Any) -> npt.NDArray[Any]:
                """Detach tensor inputs while preserving NumPy pose arrays."""
                return _to_numpy(value.detach() if hasattr(value, "detach") else value)

            result_data = []
            for result in transformers_results:
                points = pose_to_numpy(result["keypoints"])
                labels = (
                    pose_to_numpy(result["labels"])
                    if "labels" in result
                    else np.arange(len(points))
                )
                # Labels index the joint axis directly: NumPy would wrap a negative
                # label onto a valid joint, and a repeated label would overwrite an
                # earlier prediction for the same joint.
                if np.any(labels < 0):
                    raise ValueError("Joint labels must be non-negative.")
                if np.unique(labels).size != labels.size:
                    raise ValueError("Joint labels must not repeat within a pose.")
                result_data.append((points, pose_to_numpy(result["scores"]), labels))
            keypoint_count = max(
                (int(labels.max()) + 1 for _, _, labels in result_data if labels.size),
                default=0,
            )
            if num_keypoints is not None:
                # Fewer slots than the highest joint label + 1 would drop joints.
                if keypoint_count > num_keypoints:
                    raise ValueError("num_keypoints must include all retained joints.")
                keypoint_count = num_keypoints
            if keypoint_count == 0:
                return cls.empty()
            xy = np.zeros((len(result_data), keypoint_count, 2), dtype=np.float32)
            scores = np.zeros((len(result_data), keypoint_count), dtype=np.float32)
            for index, (points, confidence, labels) in enumerate(result_data):
                xy[index, labels] = points
                scores[index, labels] = confidence

            return cls(
                xy=xy,
                keypoint_confidence=scores,
                class_id=np.zeros(len(xy), dtype=int),
            )
        else:
            return cls.empty()

    def _get_by_2d_bool_mask(self, mask: npt.NDArray[np.bool_]) -> KeyPoints:
        """Filter keypoints using a 2D boolean mask of shape `(n, m)`.

        This method selects the **same set of keypoints from every object**, so
        every row of `mask` must contain the same number of `True` values.  The
        result is a new :class:`~supervision.key_points.core.KeyPoints` whose
        keypoint count is that uniform `k`.

        This is suitable for use cases such as *"keep only the left-side joints for
        all persons"* — where the selected joint indices are identical across objects.

        It is **not** suitable for per-object confidence filtering
        (`kp[kp.keypoint_confidence > 0.5]`) when the threshold yields a different
        number of passing keypoints per object, because NumPy cannot represent a ragged
        `(n, ?, 2)` array.  For that pattern either process objects individually or
        zero out low-confidence entries in-place via `kp.keypoint_confidence`.

        For the single-object case (`n == 1`) any boolean mask always satisfies the
        uniform-count requirement, so `kp[kp.keypoint_confidence > 0.5]` works as
        expected.

        Args:
            mask: A boolean array of shape `(n, m)` where `n` is the number of
                objects and `m` is the number of keypoints per object.  Every row
                must select the same number of keypoints so that the result can be
                stored in a uniform `(n, k, ...)` array.

        Returns:
            A new :class:`~supervision.key_points.core.KeyPoints` instance
            containing only the keypoints selected by the mask for each object.

        Raises:
            ValueError: If `mask.shape[0]` does not match the number of objects.
            ValueError: If `mask.shape[1]` does not match the number of keypoints.
            ValueError: If different rows of the mask select different numbers of
                `True` values.
        """
        n = len(self.xy)
        if mask.shape[0] != n:
            raise ValueError(
                f"2D boolean mask row count {mask.shape[0]} does not match "
                f"object count {n}."
            )
        if mask.shape[1] != self.xy.shape[1]:
            raise ValueError(
                f"2D boolean mask column count {mask.shape[1]} does not match "
                f"keypoint count {self.xy.shape[1]}."
            )
        counts = np.sum(mask, axis=1)
        if n > 0 and not np.all(counts == counts[0]):
            raise ValueError(
                "Cannot filter keypoints with a 2D boolean mask where rows have "
                "different numbers of True values. "
                "All objects must select the same number of keypoints. "
                f"Got counts per object: {counts.tolist()}"
            )
        k = int(counts[0]) if n > 0 else 0
        xy_selected = np.zeros((n, k, self.xy.shape[2]), dtype=self.xy.dtype)
        keypoint_confidence_selected: npt.NDArray[np.float32] | None = None
        if self.keypoint_confidence is not None:
            keypoint_confidence_selected = cast(
                npt.NDArray[np.float32],
                np.zeros((n, k), dtype=self.keypoint_confidence.dtype),
            )
        visible_selected: npt.NDArray[np.bool_] | None = None
        if self.visible is not None:
            visible_selected = np.zeros((n, k), dtype=bool)
        for row in range(n):
            row_indices = np.flatnonzero(mask[row])
            xy_selected[row] = self.xy[row, row_indices]
            # Copy this row's keypoint confidences only when the source carries them.
            if (
                # Buffer exists only with source confidences; the read needs the array.
                keypoint_confidence_selected is not None
                and self.keypoint_confidence is not None
            ):
                keypoint_confidence_selected[row] = self.keypoint_confidence[
                    row, row_indices
                ]
            if visible_selected is not None and self.visible is not None:
                visible_selected[row] = self.visible[row, row_indices]
        detection_confidence_selected = None
        if self.detection_confidence is not None:
            detection_confidence_selected = self.detection_confidence.copy()

        class_id_selected = None
        if self.class_id is not None:
            class_id_selected = self.class_id.copy()

        data_selected = get_data_item(self.data, slice(None))
        # Every row selects the same number of keypoints, so the selected
        # columns form an (n, k) grid that indexes keypoint-aligned fields.
        columns = np.nonzero(mask)[1].reshape(n, k)
        rows = np.arange(n)[:, np.newaxis]
        for key in KEYPOINT_ALIGNED_DATA_FIELDS & data_selected.keys():
            # Keypoint-aligned fields take both axes; per-object entries are skipped.
            if not _has_joint_axis(key, self.data[key], self.xy.shape[:2]):
                continue
            data_selected[key] = np.asarray(self.data[key])[rows, columns]

        return KeyPoints(
            xy=xy_selected,
            keypoint_confidence=keypoint_confidence_selected,
            detection_confidence=detection_confidence_selected,
            visible=visible_selected,
            class_id=class_id_selected,
            data={
                key: _own_selected_array(value) for key, value in data_selected.items()
            },
        )

    def get_data(self, key: str) -> _DetectionDataValueType | None:
        """Get a value from the keypoint data dictionary.

        Args:
            key: Data field name.

        Returns:
            The stored data value, or `None` when the key is absent.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision import KeyPoints
            >>> key_points = KeyPoints(
            ...     xy=np.array([[[0, 0]]]),
            ...     data={"class_name": np.array(["person"])},
            ... )
            >>> key_points.get_data("class_name").tolist()
            ['person']

            ```
        """
        return self.data.get(key)

    def select(
        self,
        index: Index1D | Index2D,
    ) -> KeyPoints:
        """Get a subset of the KeyPoints object.

        Supports detection-level (skeleton) filtering, keypoint-level (anchor)
        filtering, and combined tuple indexing. Returned arrays, including
        array-valued data fields, are copies; objects nested inside them or inside
        list-valued data fields stay shared with the original.

        Args:
            index: Index, indices, slice, or boolean mask selecting key points.

        Returns:
            A new :class:`~supervision.key_points.core.KeyPoints` instance
            containing the selected rows or anchors.

        A boolean scalar or zero-dimensional boolean array as the row selector is
        deprecated in 0.34.0 and will raise `TypeError` in 0.37.0. Use integer row
        indices or a one-dimensional boolean mask instead.

        Raises:
            IndexError:
                - A nonempty one-dimensional boolean row mask has a different
                  length from the object count.
                - A nonempty one-dimensional boolean anchor mask has a different
                  length from the keypoint count. Anchor selection on
                  :meth:`~supervision.key_points.core.KeyPoints.empty` stays empty.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision import KeyPoints
            >>> key_points = KeyPoints(xy=np.array([[[0, 1]], [[2, 3]]]))
            >>> key_points.select([1]).xy.tolist()
            [[[2, 3]]]

            ```
        """
        if isinstance(index, np.ndarray) and index.ndim == 2 and index.dtype == bool:
            return self._get_by_2d_bool_mask(cast(npt.NDArray[np.bool_], index))

        if not isinstance(index, tuple):
            index = (index, slice(None))

        i, j = index
        # Recorded before `i` is normalized into an integer array below.
        # True for a lone boolean row selector, the deprecated form warned about later.
        is_bool_scalar_row = isinstance(i, (bool, np.bool_)) or (
            # A zero-dimensional boolean array is the array form of the same scalar.
            isinstance(i, np.ndarray) and i.ndim == 0 and i.dtype == bool
        )

        # `KeyPoints.empty()`, which connectors return for a frame without poses, has
        # no keypoint axis to index, so selecting keypoints from it stays empty.
        if self.xy.shape[:2] == (0, 0):
            if isinstance(j, slice):
                j.indices(0)
            j = slice(None)

        if isinstance(i, int):
            i = [i]
        elif isinstance(i, np.ndarray) and _is_scalar_row_index(i):
            i = cast(npt.NDArray[Any], i).reshape(1)

        if _is_bool_list(i):
            i = np.array(i)
        if _is_bool_list(j):
            j = np.array(j)

        if isinstance(i, np.ndarray) and i.dtype == bool:
            if i.ndim == 1 and i.size not in (0, self.xy.shape[0]):
                raise IndexError(
                    f"boolean index has length {i.size}, but object count is "
                    f"{self.xy.shape[0]}"
                )
            i = np.flatnonzero(i)
        if isinstance(j, np.ndarray) and j.dtype == bool:
            if j.ndim == 1 and j.size not in (0, self.xy.shape[1]):
                raise IndexError(
                    f"boolean index has length {j.size}, but keypoint count is "
                    f"{self.xy.shape[1]}"
                )
            j = np.flatnonzero(j)

        raw_i = i

        # Take the rows-by-keypoints outer product via `np.ix_`, not element-wise pairs.
        if (
            # Both selectors are lists or arrays, the sequences `np.ix_` combines.
            isinstance(i, (list, np.ndarray))
            and isinstance(j, (list, np.ndarray))
            # A subclass registered as a scalar number keeps paired indexing.
            and not np.isscalar(i)
            and not np.isscalar(j)
            # A 0-d integer array selects one joint directly but np.isscalar misses it.
            and not _is_scalar_row_index(j)
        ):
            i_ix, j_ix = np.ix_(cast(Any, i), cast(Any, j))
            i = cast(Any, i_ix)
            j = cast(Any, j_ix)

        row_i = _normalize_row_index(raw_i)

        xy_selected = self.xy[i, j]

        keypoint_confidence_selected = None
        if self.keypoint_confidence is not None:
            keypoint_confidence_selected = self.keypoint_confidence[i, j]

        detection_confidence_selected = None
        if self.detection_confidence is not None:
            detection_confidence_selected = self.detection_confidence[row_i]

        visible_selected = None
        if self.visible is not None:
            visible_selected = self.visible[i, j]

        class_id_selected = self.class_id[row_i] if self.class_id is not None else None

        data_selected = get_data_item(self.data, cast(Any, row_i))

        if xy_selected.ndim == 1:
            xy_selected = xy_selected.reshape(1, 1, self.xy.shape[2])
            if keypoint_confidence_selected is not None:
                keypoint_confidence_selected = keypoint_confidence_selected.reshape(
                    1, 1
                )
            if visible_selected is not None:
                visible_selected = visible_selected.reshape(1, 1)
        elif xy_selected.ndim == 2:
            # Zero-dimensional row arrays already retain their axis after normalization.
            if np.isscalar(index[0]):
                xy_selected = xy_selected[np.newaxis, ...]
                # The optional confidences take the same size-1 axis as `xy`.
                if keypoint_confidence_selected is not None:
                    keypoint_confidence_selected = keypoint_confidence_selected[
                        np.newaxis, ...
                    ]
                # The optional visibility flags take the same size-1 axis as `xy`.
                if visible_selected is not None:
                    visible_selected = visible_selected[np.newaxis, ...]
            # A scalar keypoint selector picks one keypoint; restore its size-1 axis.
            elif np.isscalar(index[1]) or (
                # A 0-d array selects like a scalar, though `np.isscalar` rejects it.
                isinstance(index[1], np.ndarray) and index[1].ndim == 0
            ):
                xy_selected = xy_selected[:, np.newaxis, :]
                # The optional confidences take the same size-1 axis as `xy`.
                if keypoint_confidence_selected is not None:
                    keypoint_confidence_selected = keypoint_confidence_selected[
                        :, np.newaxis
                    ]
                # The optional visibility flags take the same size-1 axis as `xy`.
                if visible_selected is not None:
                    visible_selected = visible_selected[:, np.newaxis]

        # Keypoint-aligned fields follow the keypoint axis like `visible`; the
        # fix-ups above only restore size-1 axes a scalar index dropped, so
        # reshaping to the leading axes of `xy` restores them here as well.
        for key in KEYPOINT_ALIGNED_DATA_FIELDS & data_selected.keys():
            # Keypoint-aligned fields take both axes; per-object entries are skipped.
            if not _has_joint_axis(key, self.data[key], self.xy.shape[:2]):
                continue
            value = np.asarray(self.data[key])
            # An object array returns a bare Python value for scalar indices.
            data_selected[key] = np.asarray(value[i, j]).reshape(
                xy_selected.shape[:2] + value.shape[2:]
            )

        selected = KeyPoints(
            xy=_own_selected_array(xy_selected),
            keypoint_confidence=_own_selected_array(keypoint_confidence_selected),
            detection_confidence=_own_selected_array(detection_confidence_selected),
            visible=_own_selected_array(visible_selected),
            class_id=_own_selected_array(class_id_selected),
            data={
                key: _own_selected_array(value) for key, value in data_selected.items()
            },
        )
        # Warn only after the result validated; other shapes already raise.
        if is_bool_scalar_row:
            warn_deprecated(
                "Boolean scalar row indexing on KeyPoints is deprecated in 0.34.0 "
                "and will raise TypeError in 0.37.0. Use integer row indices or a "
                "one-dimensional boolean mask instead."
            )
        return selected

    def __getitem__(
        self,
        index: Index1D | Index2D | str,
    ) -> KeyPoints | npt.NDArray[np.generic] | list[Any] | None:
        """Get a subset of the KeyPoints object or access an item from its data field.

        Supports detection-level (skeleton) filtering, keypoint-level (anchor)
        filtering, combined tuple indexing, and data field access by string key.
        Subsets own their arrays, including array-valued data fields, but
        objects nested inside them or inside list-valued data fields stay shared
        with the original. A string key returns the stored data value directly.
        For a result from :meth:`~supervision.key_points.core.KeyPoints.empty`,
        anchor selection such as `key_points[:, [0, 1]]` returns an empty result
        when the skeleton selector is valid. Out-of-range skeleton indexes, such
        as `key_points[0]`, still raise `IndexError`.

        A boolean scalar row selector is deprecated; see
        :meth:`~supervision.key_points.core.KeyPoints.select`.

        Args:
            index: The index, indices, or key to access a subset of the KeyPoints
                or an item from the data.

        Returns:
            A subset of the KeyPoints object or an item from the data field.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array([
            ...         [[10, 10], [20, 10], [15, 20]],
            ...         [[12, 11], [22, 11], [17, 21]],
            ...         [[100, 100], [110, 100], [105, 110]],
            ...     ], dtype=float),
            ...     class_id=np.array([0, 0, 1]),
            ...     detection_confidence=np.array([0.9, 0.6, 0.8]),
            ...     keypoint_confidence=np.array(
            ...         [[0.9, 0.9, 0.2], [0.8, 0.8, 0.1], [0.7, 0.7, 0.2]]
            ...     ),
            ...     data={'class_name': np.array(['person', 'person', 'dog'])},
            ... )

            Detection-level filtering returns a
            :class:`~supervision.key_points.core.KeyPoints` subset:

            >>> key_points[key_points.detection_confidence > 0.7].class_id
            array([0, 1])
            >>> key_points[key_points.class_id == 0].detection_confidence
            array([0.9, 0.6])

            Keypoint-level filtering with a 2D boolean mask keeps only the
            selected anchors. Every skeleton must keep the same number of
            anchors, otherwise a `ValueError` is raised:

            >>> key_points[key_points.keypoint_confidence > 0.3].xy.shape
            (3, 2, 2)

            Integer, slice, and list indexing:

            >>> key_points[0].xy
            array([[[10., 10.],
                    [20., 10.],
                    [15., 20.]]])
            >>> key_points[0:2].xy.shape
            (2, 3, 2)
            >>> key_points[[0, 2]].class_id
            array([0, 1])

            Anchor selection, uniform across all skeletons:

            >>> key_points[:, [0, 1]].xy.shape
            (3, 2, 2)

            Data field access:

            >>> key_points['class_name']
            array(['person', 'person', 'dog'], dtype='<U6')

            ```
        """
        if isinstance(index, str):
            return self.get_data(index)
        return self.select(index)

    def __setitem__(self, key: str, value: npt.NDArray[np.generic] | list[Any]) -> None:
        """Set a value in the data dictionary of the
        :class:`~supervision.key_points.core.KeyPoints` object.

        Args:
            key: The key in the data dictionary to set.
            value: A list or array with one entry per object, or a zero-dimensional
                NumPy array containing data shared across objects. Scalar arrays are
                preserved by object selection but are not supported by
                :meth:`~supervision.key_points.core.KeyPoints.merge`. Keypoint-aligned
                data fields require object and keypoint dimensions. A list is stored
                as an array, unless NumPy cannot build one array from it, as with
                entries of different lengths; such a list is stored as given, as the
                constructor stores it.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from ultralytics import YOLO

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = YOLO('yolov8s-pose.pt')

            result = model(image)[0]
            key_points = sv.KeyPoints.from_ultralytics(result)

            key_points['class_name'] = [
                 model.model.names[class_id]
                 for class_id
                 in key_points.class_id
             ]
            ```

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array([[[10, 10], [20, 10]], [[100, 100], [110, 100]]]),
            ...     class_id=np.array([0, 1]),
            ... )
            >>> names = {0: 'person', 1: 'dog'}
            >>> key_points['class_name'] = [names[c] for c in key_points.class_id]
            >>> key_points['class_name']
            array(['person', 'dog'], dtype='<U6')

            ```

        Raises:
            TypeError: If `value` is not a `np.ndarray` or `list`.
            ValueError: If `value` has one or more dimensions and its first
                dimension does not match the number of objects in the
                :class:`~supervision.key_points.core.KeyPoints` object.
        """
        set_data_item(self.data, key, value, len(self))

    @classmethod
    def empty(cls) -> KeyPoints:
        """Create an empty KeyPoints object with no key points.

        Returns:
            An empty :class:`~supervision.key_points.core.KeyPoints` object.

        Examples:
            ```pycon
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints.empty()
            >>> len(key_points)
            0
            >>> key_points.detection_confidence
            array([], dtype=float32)

            ```
        """
        return cls(
            xy=np.empty((0, 0, 2), dtype=np.float32),
            class_id=np.array([], dtype=int),
            keypoint_confidence=np.empty((0, 0), dtype=np.float32),
            detection_confidence=np.array([], dtype=np.float32),
        )

    def is_empty(self) -> bool:
        """Returns `True` if the :class:`~supervision.key_points.core.KeyPoints` object
        is considered empty.

        Returns:
            `True` if the object is empty, `False` otherwise.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints.empty()
            >>> key_points.is_empty()
            True

            ```
        """
        return len(self) == 0

    @classmethod
    def merge(cls, key_points_list: list[KeyPoints]) -> KeyPoints:
        """Merge a list of KeyPoints objects into a single KeyPoints object.

        This method takes a list of KeyPoints objects and combines their
        respective fields (`xy`, `class_id`, `keypoint_confidence`,
        `detection_confidence`, and `visible`) into a single KeyPoints object.
        The `data` dictionaries are merged key-wise, following the same rules
        as :meth:`~supervision.detection.core.Detections.merge`.

        For example, if merging KeyPoints with 2 and 3 skeletons, this method
        will return a KeyPoints with 5 skeletons (5 entries in `xy`, etc).

        !!! Note

            When merging, empty :class:`~supervision.key_points.core.KeyPoints`
            objects are ignored.

        Args:
            key_points_list: A list of KeyPoints objects to merge.

        Returns:
            A single KeyPoints object containing the merged data from the input list.

        Raises:
            ValueError: If the non-empty inputs do not share the same number
                of keypoints per skeleton.
            ValueError: If the non-empty inputs do not share the same
                coordinate depth (`xy.shape[2]`) per skeleton.
            ValueError: If some inputs have a field set (`class_id`,
                `keypoint_confidence`, `detection_confidence`, or `visible`)
                and others do not.
            ValueError: If the input `data` dictionaries do not share the
                same keys.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points_1 = sv.KeyPoints(
            ...     xy=np.array([[[10, 10], [20, 20]]], dtype=np.float32),
            ...     class_id=np.array([0]),
            ...     data={'class_name': np.array(['person'])},
            ... )
            >>> key_points_2 = sv.KeyPoints(
            ...     xy=np.array([[[30, 30], [40, 40]]], dtype=np.float32),
            ...     class_id=np.array([1]),
            ...     data={'class_name': np.array(['dog'])},
            ... )
            >>> merged = sv.KeyPoints.merge([key_points_1, key_points_2])
            >>> len(merged)
            2
            >>> merged.class_id
            array([0, 1])
            >>> merged.data['class_name']
            array(['person', 'dog'], dtype='<U6')

            ```
        """
        key_points_list = [
            key_points for key_points in key_points_list if not key_points.is_empty()
        ]

        if len(key_points_list) == 0:
            return cls.empty()

        for key_points in key_points_list:
            _validate_keypoints_fields(
                xy=key_points.xy,
                class_id=key_points.class_id,
                confidence=key_points.keypoint_confidence,
                detection_confidence=key_points.detection_confidence,
                visible=key_points.visible,
                data=key_points.data,
            )

        keypoint_counts = {key_points.xy.shape[1] for key_points in key_points_list}
        if len(keypoint_counts) > 1:
            raise ValueError(
                "All KeyPoints must have the same number of keypoints per "
                f"skeleton to be merged; got counts {sorted(keypoint_counts)}."
            )

        keypoint_depths = {key_points.xy.shape[2] for key_points in key_points_list}
        if len(keypoint_depths) > 1:
            raise ValueError(
                "All KeyPoints must have the same coordinate depth per "
                f"skeleton to be merged; got depths {sorted(keypoint_depths)}."
            )

        xy = np.vstack([key_points.xy for key_points in key_points_list])

        def stack_or_none(name: str) -> npt.NDArray[np.generic] | None:
            return stack_optional(
                [getattr(key_points, name) for key_points in key_points_list], name
            )

        class_id = cast(npt.NDArray[np.int_] | None, stack_or_none("class_id"))
        keypoint_confidence = cast(
            npt.NDArray[np.float32] | None, stack_or_none("keypoint_confidence")
        )
        detection_confidence = cast(
            npt.NDArray[np.float32] | None, stack_or_none("detection_confidence")
        )
        visible = cast(npt.NDArray[np.bool_] | None, stack_or_none("visible"))

        data = merge_data([key_points.data for key_points in key_points_list])

        return cls(
            xy=xy,
            class_id=class_id,
            keypoint_confidence=keypoint_confidence,
            detection_confidence=detection_confidence,
            visible=visible,
            data=data,
        )

    def _usable_mask(
        self, indices: npt.NDArray[np.intp] | None = None
    ) -> npt.NDArray[np.bool_]:
        """Return the ``(n, m)`` mask of key points whose x/y position can be used.

        A key point is usable when its x/y coordinates are finite, are not exactly
        ``[0, 0]`` (the marker some frameworks use for a missing point), and, when
        ``visible`` is set, it is marked visible; callers hide unreliable key points
        that way instead of removing them. An extra coordinate such as depth is
        ignored. :meth:`~supervision.key_points.core.KeyPoints.with_nms`,
        :meth:`~supervision.key_points.core.KeyPoints.as_detections` and
        :func:`~supervision.key_points.angles.joint_angles` share this rule.

        When ``indices`` is provided, check only the selected key points.
        """
        xy = self.xy[..., :2]
        visible = self.visible
        if indices is not None:
            xy = xy[:, indices, :]
            if visible is not None:
                visible = visible[:, indices]
        not_missing = ~np.all(xy == 0, axis=-1)
        usable: npt.NDArray[np.bool_] = not_missing & np.isfinite(xy).all(axis=-1)
        if visible is not None:
            usable &= visible.astype(bool)
        return usable

    def with_nms(
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric = OverlapMetric.IOU,
    ) -> KeyPoints:
        """Performs non-max suppression on the keypoint detections. Bounding boxes are
        derived from valid keypoints of each skeleton, and standard box NMS is applied.
        A keypoint is considered valid when its x/y coordinates are finite and not both
        zero, and its `visible` flag is `True` (if `visible` is set). An extra
        coordinate does not affect the image-space box. A skeleton without any valid
        keypoints, including an empty keypoint axis, keeps a zero-area box, so it
        overlaps nothing and passes through.

        Args:
            threshold: The intersection-over-union threshold to use for
                non-maximum suppression. Must be in [0, 1]. Defaults to 0.5.
            class_agnostic: Whether to perform class-agnostic non-maximum
                suppression. If True, the class_id of each detection will be
                ignored. Defaults to False.
            overlap_metric: Metric used to compute the degree of overlap
                between pairs of bounding boxes. Defaults to
                `OverlapMetric.IOU`.

        Returns:
            A new :class:`~supervision.key_points.core.KeyPoints` object after
            non-maximum suppression.

        Raises:
            ValueError: If `detection_confidence` is None.
            ValueError: If `class_agnostic` is False and `class_id`
                is None.

        Examples:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from rfdetr import RFDETRKeypointPreview

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = RFDETRKeypointPreview()

            # cv2 loads BGR; RF-DETR expects RGB.
            key_points = model.predict(image[:, :, ::-1])
            key_points = key_points.with_nms(threshold=0.5)
            ```

            Two overlapping skeletons of the same class collapse to the more
            confident one:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array([
            ...         [[10, 10], [20, 10], [15, 20]],
            ...         [[12, 11], [22, 11], [17, 21]],
            ...         [[100, 100], [110, 100], [105, 110]],
            ...     ], dtype=float),
            ...     class_id=np.array([0, 0, 1]),
            ...     detection_confidence=np.array([0.9, 0.6, 0.8]),
            ... )
            >>> suppressed = key_points.with_nms(threshold=0.5)
            >>> suppressed.detection_confidence
            array([0.9, 0.8])
            >>> suppressed.class_id
            array([0, 1])

            ```
        """
        if len(self) == 0:
            return self

        if self.detection_confidence is None:
            raise ValueError(
                "KeyPoints detection_confidence must be given for NMS to be executed."
            )

        if not class_agnostic and self.class_id is None:
            raise ValueError(
                "KeyPoints class_id must be given for NMS to be executed. If "
                "you intended to perform class agnostic NMS set "
                "class_agnostic=True."
            )

        xy = self.xy[..., :2]
        # A non-finite keypoint marks an undetected joint, so it must not reach the
        # box: `xy == 0` does not catch it and `np.min`/`np.max` propagate it into
        # every corner, leaving an all-`NaN` box that compares False against every
        # IoU threshold and therefore suppresses nothing.
        valid = self._usable_mask()
        has_valid = valid.any(axis=1)
        x_min = np.min(np.where(valid, xy[..., 0], np.inf), axis=1, initial=np.inf)
        y_min = np.min(np.where(valid, xy[..., 1], np.inf), axis=1, initial=np.inf)
        x_max = np.max(np.where(valid, xy[..., 0], -np.inf), axis=1, initial=-np.inf)
        y_max = np.max(np.where(valid, xy[..., 1], -np.inf), axis=1, initial=-np.inf)
        xyxy = np.stack([x_min, y_min, x_max, y_max], axis=1).astype(np.float32)
        # Skeletons left without a single valid keypoint would otherwise carry the
        # `inf` sentinels above; a zero-area box keeps them out of every overlap.
        xyxy[~has_valid] = 0.0

        if class_agnostic:
            predictions = np.hstack([xyxy, self.detection_confidence.reshape(-1, 1)])
        else:
            class_id = cast(npt.NDArray[np.int_], self.class_id)
            predictions = np.hstack(
                [
                    xyxy,
                    self.detection_confidence.reshape(-1, 1),
                    class_id.reshape(-1, 1),
                ]
            )

        keep = _box_non_max_suppression(
            predictions=predictions,
            iou_threshold=threshold,
            overlap_metric=overlap_metric,
        )

        return self.select(keep)

    def as_detections(
        self, selected_keypoint_indices: Iterable[int] | None = None
    ) -> Detections:
        """Convert a KeyPoints object to a Detections object. This approximates the
        bounding box of the detected object by taking the bounding box that fits all key
        points. Key points whose x/y coordinates are missing (`[0, 0]`), not finite, or
        marked not visible via `visible` are left out, as in
        :meth:`~supervision.key_points.core.KeyPoints.with_nms`, and a skeleton with no
        other key point is dropped. An extra coordinate does not affect the box.

        Args:
            selected_keypoint_indices: The
                indices of the key points to include in the bounding box
                calculation. This helps focus on a subset of key points,
                e.g. when some are occluded. Captures all key points by
                default. An empty sequence (`[]`) is treated the same as
                `None` and selects all key points.

        Returns:
            detections: The converted detections object.

        Raises:
            IndexError: If an index in `selected_keypoint_indices` is out of range
                for the number of key points, also when there are no skeletons. A
                zero-length key point axis is exempt from this check.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array([[[10, 20], [30, 40]]], dtype=np.float32)
            ... )
            >>> detections = key_points.as_detections()
            >>> detections.xyxy
            array([[10., 20., 30., 40.]], dtype=float32)

            ```
        """
        indices: npt.NDArray[np.intp] | None = None
        if selected_keypoint_indices is not None:
            candidate = np.asarray(list(selected_keypoint_indices), dtype=np.intp)
            if candidate.size > 0:
                indices = candidate
        keypoint_count = self.xy.shape[1]
        # Check indices before the empty return, so a frame without poses rejects
        # the same indices as a frame with poses. A zero-length key point axis is
        # exempt: Inference returns it when every joint was omitted.
        if indices is not None and keypoint_count > 0:
            out_of_range = (indices < -keypoint_count) | (indices >= keypoint_count)
            if out_of_range.any():
                raise IndexError(
                    f"selected_keypoint_indices {indices[out_of_range].tolist()} "
                    f"are out of range for {keypoint_count} key points."
                )

        # Inference can retain objects after every keypoint is omitted; an empty
        # keypoint axis has no coordinates from which to construct a detection box.
        if self.is_empty() or keypoint_count == 0:
            # Drop every row but keep `data` keys and the class_id dtype, as for
            # skeletons whose key points are all invalid. A missing class_id and the
            # confidence stay empty arrays, as in `Detections.empty()`, so existing
            # callers see the same fields as before.
            count = len(self)
            class_id = self.class_id
            if class_id is None:
                class_id = np.zeros(count, dtype=int)
            detections = Detections(
                xyxy=np.zeros((count, 4), dtype=np.float32),
                confidence=np.zeros(count, dtype=np.float32),
                class_id=class_id,
                data=self.data,
            )
            return detections.select(np.zeros(count, dtype=bool))

        xy = self.xy[..., :2]
        valid = self._usable_mask(indices)  # (N, M)
        if indices is not None:
            xy = xy[:, indices, :]
        has_valid = cast(npt.NDArray[np.bool_], valid.any(axis=1))  # (N,)

        xyxy = _keypoint_boxes(xy, valid)

        if self.detection_confidence is not None:
            confidence = self.detection_confidence.astype(np.float32)
        elif self.keypoint_confidence is not None:
            keypoint_confidence = self.keypoint_confidence
            if indices is not None:
                keypoint_confidence = keypoint_confidence[:, indices]
            confidence = keypoint_confidence.mean(axis=1).astype(np.float32)
        else:
            confidence = None

        detections = Detections(xyxy=xyxy, confidence=confidence)
        detections.class_id = self.class_id
        detections.data = self.data
        detections = detections.select(has_valid)

        return detections
