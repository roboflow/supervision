from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
import numpy.typing as npt

from supervision.config import (
    CLASS_NAME_DATA_FIELD,
    HEADING_DATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    XYXY_DATA_FIELD,
)
from supervision.detection._data import (
    array_equal_or_none,
    as_array_unless_ragged,
    copy_or_share,
    get_data_item,
    is_data_equal,
    is_metadata_equal,
    merge_data,
    merge_metadata,
    merge_metadata_lenient,
    set_data_item,
    stack_optional,
)
from supervision.detection._keypoints import _keypoint_boxes, _pack_keypoints
from supervision.detection.inference.adapters import (
    _decode_rle_mask,
    extract_ultralytics_masks,
    extract_ultralytics_semantic_masks,
    process_roboflow_result,
    process_semantic_segmentation,
    read_semantic_result,
)
from supervision.detection.inference.transformers import (
    process_transformers_detection_result,
    process_transformers_v4_segmentation_result,
    process_transformers_v5_segmentation_result,
)
from supervision.detection.inference.vlm import (
    VLM,
    _validate_vlm_parameters,
    from_deepseek_vl_2,
    from_florence_2,
    from_google_gemini_2_0,
    from_google_gemini_2_5,
    from_google_gemini_3_5,
    from_google_gemini_3_6,
    from_google_gemini_3_7,
    from_kosmos_2,
    from_moondream,
    from_paligemma,
    from_qwen_2_5_vl,
    from_qwen_3_vl,
)
from supervision.detection.overlap._dispatch import (
    detection_area,
    resolve_overlap_strategy,
)
from supervision.detection.overlap._fusion import (
    _prepare_fusion_sources,
    _validate_can_seed,
    _validate_num_models,
)
from supervision.detection.overlap._mask_fusion import _paint_fused_masks
from supervision.detection.overlap.iou import (
    OverlapMetric,
    OverlapOn,
    _as_dense_masks,
    _validate_iou_threshold,
)
from supervision.detection.overlap.nms import (
    FusionBoxWeights,
    box_non_max_merge,  # noqa: F401  (re-exported for existing imports from this module)
    box_non_max_suppression,  # noqa: F401
    box_soft_non_max_suppression,  # noqa: F401
    mask_non_max_merge,  # noqa: F401
    mask_non_max_suppression,  # noqa: F401
    mask_soft_non_max_suppression,  # noqa: F401
    oriented_box_non_max_merge,  # noqa: F401
    oriented_box_non_max_suppression,  # noqa: F401
    oriented_box_soft_non_max_suppression,  # noqa: F401
)
from supervision.detection.shapes._footprints import (
    _detections_to_union_mask,
    _oriented_box_corners,
    _polygons_union_mask,
)
from supervision.detection.shapes._obb_frame import (
    corners_to_frame,
    frame_to_corners,
    seed_frame,
)
from supervision.detection.shapes._typing import (
    _DetectionDataType,
    _DetectionDataValueType,
    _is_scalar_row_index,
    _MetadataType,
)
from supervision.detection.shapes.boxes import (
    _box_midpoint,
    _oriented_box_anchors,
    _sort_box_corners,
    xyxyxyxy_to_xyxy,
)
from supervision.detection.shapes.compact_mask import CompactMask, _compact_mask_union
from supervision.detection.shapes.converters import (
    MIN_POLYGON_POINT_COUNT,
    _finite_vertices_to_int32,
    mask_to_xyxy,
    polygon_to_mask,
    rle_to_mask,
    xywh_to_xyxy,
)
from supervision.detection.shapes.masks import (
    calculate_masks_centroids,
)
from supervision.detection.shapes.native_obb import (
    _parse_ordinary_fallback,
    _try_parse_native_obb_result,
)
from supervision.geometry.core import Position
from supervision.utils.internal import (
    SupervisionWarnings,
    _to_numpy,
    get_instance_variables,
    warn_deprecated,
)
from supervision.validators import (
    _validate_detections_fields,
    _validate_resolution,
)

if TYPE_CHECKING:
    from supervision.key_points.core import KeyPoints

#: VLM parsers taking a string result and returning `(xyxy, class_id, class_name)`.
_VLM_BOX_PARSERS: dict[VLM, Callable[..., tuple[Any, Any, Any]]] = {
    VLM.PALIGEMMA: from_paligemma,
    VLM.QWEN_2_5_VL: from_qwen_2_5_vl,
    VLM.QWEN_3_VL: from_qwen_3_vl,
    VLM.DEEPSEEK_VL_2: from_deepseek_vl_2,
    VLM.GOOGLE_GEMINI_2_0: from_google_gemini_2_0,
}

#: VLM parsers taking a string result and additionally returning `confidence` and
#: `mask`, as `(xyxy, class_id, class_name, confidence, mask)`.
_VLM_SEGMENTATION_PARSERS: dict[VLM, Callable[..., tuple[Any, Any, Any, Any, Any]]] = {
    VLM.GOOGLE_GEMINI_2_5: from_google_gemini_2_5,
    VLM.GOOGLE_GEMINI_3_5: from_google_gemini_3_5,
    VLM.GOOGLE_GEMINI_3_6: from_google_gemini_3_6,
    VLM.GOOGLE_GEMINI_3_7: from_google_gemini_3_7,
}

#: VLMs whose parsers report no per-detection score, so `Detections.from_vlm` fills
#: `confidence` with an all-ones array to keep the field populated.
_VLM_UNIT_CONFIDENCE: frozenset[VLM] = frozenset({VLM.QWEN_2_5_VL, VLM.QWEN_3_VL})


@dataclass
class Detections:
    """The :class:`~supervision.detection.core.Detections` class standardizes
    results from
    various object detection and segmentation models into a consistent format. This
    class simplifies data manipulation and filtering, providing a uniform API for
    integration with the external [trackers](https://trackers.roboflow.com/latest/),
    [annotators](/latest/detection/annotators/), and
    [tools](/detection/tools/line_zone/).

    === "RF-DETR"

        [RF-DETR](https://github.com/roboflow/rf-detr)'s `predict` method returns a
        :class:`~supervision.detection.core.Detections` object directly, so no
        conversion step is needed. Segmentation models such as `RFDETRSegSmall`
        also fill `detections.mask`, so the result works with
        :class:`~supervision.annotators.core.MaskAnnotator` as is.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from rfdetr import RFDETRMedium

        model = RFDETRMedium()
        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        detections = model.predict(image[:, :, ::-1])
        ```

    === "Inference"

        Use :meth:`~supervision.detection.core.Detections.from_inference`, which
        accepts model results from both detection and segmentation models.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from inference import get_model

        model = get_model(model_id="rfdetr-small")
        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        results = model.infer(image)[0]
        detections = sv.Detections.from_inference(results)
        ```

    === "Ultralytics"

        Use :meth:`~supervision.detection.core.Detections.from_ultralytics`, which
        accepts model results from both detection and segmentation models.

        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from ultralytics import YOLO

        model = YOLO("yolov8n.pt")
        image = cv2.imread("<SOURCE_IMAGE_PATH>")
        results = model(image)[0]
        detections = sv.Detections.from_ultralytics(results)
        ```

    === "Transformers"

        Use :meth:`~supervision.detection.core.Detections.from_transformers`, which
        accepts model results from both detection and segmentation models.

        ```python
        import torch
        import supervision as sv
        from PIL import Image
        from transformers import DetrImageProcessor, DetrForObjectDetection

        processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
        model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

        image = Image.open("<SOURCE_IMAGE_PATH>")
        inputs = processor(images=image, return_tensors="pt")

        with torch.no_grad():
            outputs = model(**inputs)

        width, height = image.size
        target_size = torch.tensor([[height, width]])
        results = processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_size)[0]
        detections = sv.Detections.from_transformers(
            transformers_results=results,
            id2label=model.config.id2label)
        ```

    Attributes:
        xyxy: An array of shape `(n, 4)` containing
            the bounding boxes coordinates in format `[x1, y1, x2, y2]`
        mask: An array of shape `(n, H, W)` containing the segmentation masks
            (`bool` data type), or `None` when masks are not available, or as
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
        confidence: An array of shape `(n,)` containing the confidence scores
            of the detections, or `None` when confidence values are not available.
        class_id: An array of shape `(n,)` containing the class ids of the
            detections, or `None` when class ids are not available.
        tracker_id: An array of shape `(n,)` containing the tracker ids of the
            detections, or `None` when tracker ids are not available.
        data: A dictionary containing additional
            data where each key is a string representing the data type, and the value
            is either a NumPy array or a list of corresponding data. Values are per
            object: entry `i` describes the box `xyxy[i]`, except shared
            zero-dimensional entries copied by
            :meth:`~supervision.detection.core.Detections.from_key_points`. Common
            keys are `class_name`, `iscrowd`, `area`, `xyxyxyxy` and `ignore`. Key
            points written by that method are held under `keypoints_xy`,
            `keypoints_confidence`, `keypoints_class_id`, `keypoints_class_name` and
            `keypoints_visible`: the joints of an object lead its row, padding
            trails and has the class name `""`. Detections from
            :meth:`~supervision.key_points.core.KeyPoints.as_detections` keep
            `keypoints_class_name` in skeleton slots instead.
        metadata: A dictionary containing collection-level metadata
            that applies to the entire set of detections. This may include information such
            as the video name, camera parameters, timestamp, or other global metadata.
    """  # noqa: E501 // docs

    xyxy: npt.NDArray[np.number]
    mask: npt.NDArray[np.bool_] | CompactMask | None = None
    confidence: npt.NDArray[np.floating] | None = None
    class_id: npt.NDArray[np.integer] | None = None
    tracker_id: npt.NDArray[np.integer] | None = None
    data: _DetectionDataType = field(default_factory=dict)
    metadata: _MetadataType = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_detections_fields(
            xyxy=self.xyxy,
            mask=self.mask,
            confidence=self.confidence,
            class_id=self.class_id,
            tracker_id=self.tracker_id,
            data=self.data,
        )

    def __len__(self) -> int:
        """Returns the number of detections in the Detections object."""
        return len(self.xyxy)

    def __iter__(
        self,
    ) -> Iterator[
        tuple[
            npt.NDArray[np.number],
            npt.NDArray[np.bool_] | None,
            np.generic | None,
            np.generic | None,
            np.generic | None,
            _DetectionDataType,
        ]
    ]:
        """Iterates over the Detections object and yield a tuple of `(xyxy, mask,
        confidence, class_id, tracker_id, data)` for each detection."""
        for i in range(len(self.xyxy)):
            yield (
                self.xyxy[i],
                self.mask[i] if self.mask is not None else None,
                self.confidence[i] if self.confidence is not None else None,
                self.class_id[i] if self.class_id is not None else None,
                self.tracker_id[i] if self.tracker_id is not None else None,
                get_data_item(self.data, i),
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Detections):
            return NotImplemented

        def mask_equal(
            a: npt.NDArray[np.generic] | CompactMask | None,
            b: npt.NDArray[np.generic] | CompactMask | None,
        ) -> bool:
            if a is None or b is None:
                return a is b
            if isinstance(a, CompactMask):
                return bool(a == b)
            if isinstance(b, CompactMask):
                return bool(b == a)
            return bool(np.array_equal(a, b))

        return all(
            [
                np.array_equal(self.xyxy, other.xyxy),
                mask_equal(self.mask, other.mask),
                array_equal_or_none(self.class_id, other.class_id),
                array_equal_or_none(self.confidence, other.confidence),
                array_equal_or_none(self.tracker_id, other.tracker_id),
                is_data_equal(self.data, other.data),
                is_metadata_equal(self.metadata, other.metadata),
            ]
        )

    @classmethod
    def from_yolov5(cls, yolov5_results: Any) -> Detections:
        """
        Creates a Detections instance from a
        [YOLOv5](https://github.com/ultralytics/yolov5) inference result.

        Args:
            yolov5_results: The output Detections instance from YOLOv5.

        Returns:
            A new Detections object.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import torch
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = torch.hub.load('ultralytics/yolov5', 'yolov5s')
            result = model(image)
            detections = sv.Detections.from_yolov5(result)
            ```
        """
        yolov5_detections_predictions = yolov5_results.pred[0].cpu().cpu().numpy()

        return cls(
            xyxy=yolov5_detections_predictions[:, :4],
            confidence=yolov5_detections_predictions[:, 4],
            class_id=yolov5_detections_predictions[:, 5].astype(int),
        )

    @classmethod
    def from_ultralytics(cls, ultralytics_results: Any) -> Detections:
        """
        Creates a :class:`~supervision.detection.core.Detections` instance from a
        [YOLOv8](https://github.com/ultralytics/ultralytics) inference result.

        !!! Note

            :meth:`~supervision.detection.core.Detections.from_ultralytics` is
            compatible with
            [detection](https://docs.ultralytics.com/tasks/detect/),
            [segmentation](https://docs.ultralytics.com/tasks/segment/),
            [semantic segmentation](https://docs.ultralytics.com/tasks/semantic/),
            and [OBB](https://docs.ultralytics.com/tasks/obb/) models. A semantic
            segmentation result gives one detection per class present in the image,
            with a mask covering all of that class's pixels and no confidence.

        Args:
            ultralytics_results: The output Results instance from Ultralytics,
                with tensor or NumPy properties (including `Results.numpy()`).

        Returns:
            A new Detections object.

        Raises:
            ValueError: If a semantic segmentation result's `semantic_mask` is not a
                single-channel integer `(H, W)` class map.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from ultralytics import YOLO

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = YOLO('yolov8s.pt')
            results = model(image)[0]
            detections = sv.Detections.from_ultralytics(results)
            ```
        """

        if hasattr(ultralytics_results, "obb") and ultralytics_results.obb is not None:
            class_id = _to_numpy(ultralytics_results.obb.cls).astype(int)
            class_names = np.array([ultralytics_results.names[i] for i in class_id])
            oriented_box_coordinates = _to_numpy(ultralytics_results.obb.xyxyxyxy)
            return cls(
                xyxy=_to_numpy(ultralytics_results.obb.xyxy),
                confidence=_to_numpy(ultralytics_results.obb.conf),
                class_id=class_id,
                tracker_id=(
                    _to_numpy(ultralytics_results.obb.id).astype(np.int32)
                    if ultralytics_results.obb.id is not None
                    else None
                ),
                data={
                    ORIENTED_BOX_COORDINATES: oriented_box_coordinates,
                    CLASS_NAME_DATA_FIELD: class_names,
                },
            )

        if getattr(ultralytics_results, "semantic_mask", None) is not None:
            class_id, semantic_masks = extract_ultralytics_semantic_masks(
                ultralytics_results
            )
            if len(class_id) == 0:
                # A map with no named class returns the same empty form as the
                # other branches, not a (0, H, W) mask.
                empty = cls.empty()
                empty.data = {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)}
                return empty
            class_names = np.array(
                [ultralytics_results.names[i] for i in class_id], dtype=str
            )
            return cls(
                xyxy=mask_to_xyxy(semantic_masks),
                mask=semantic_masks,
                class_id=class_id,
                data={CLASS_NAME_DATA_FIELD: class_names},
            )

        if hasattr(ultralytics_results, "boxes") and ultralytics_results.boxes is None:
            masks = extract_ultralytics_masks(ultralytics_results)
            if masks is None:
                empty = cls.empty()
                empty.data = {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)}
                return empty
            return cls(
                xyxy=mask_to_xyxy(masks),
                mask=masks,
                class_id=np.zeros(len(masks), dtype=int),
            )

        # Populated boxes; mask-only results returned above, other objects get empty.
        if (
            # The result exposes `boxes` at all, which the next operand reads.
            hasattr(ultralytics_results, "boxes")
            # The boxes are populated; `None` marks the mask-only result handled above.
            and ultralytics_results.boxes is not None
        ):
            class_id = _to_numpy(ultralytics_results.boxes.cls).astype(int)
            class_names = np.array([ultralytics_results.names[i] for i in class_id])
            return cls(
                xyxy=_to_numpy(ultralytics_results.boxes.xyxy),
                confidence=_to_numpy(ultralytics_results.boxes.conf),
                class_id=class_id,
                mask=extract_ultralytics_masks(ultralytics_results),
                tracker_id=(
                    _to_numpy(ultralytics_results.boxes.id).astype(np.int32)
                    if ultralytics_results.boxes.id is not None
                    else None
                ),
                data={CLASS_NAME_DATA_FIELD: class_names},
            )

        empty = cls.empty()
        empty.data = {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)}
        return empty

    @classmethod
    def from_yolo_nas(cls, yolo_nas_results: Any) -> Detections:
        """
        Creates a Detections instance from a
        [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md)
        inference result.

        Args:
            yolo_nas_results: The output Results instance from YOLO-NAS.
                ImageDetectionPrediction is coming from
                'super_gradients.training.models.prediction_results'.

        Returns:
            A new Detections object.

        Example:
            ```python
            from supervision import _cv2 as cv2
            from super_gradients.training import models
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = models.get('yolo_nas_l', pretrained_weights="coco")

            result = list(model.predict(image, conf=0.35))[0]
            detections = sv.Detections.from_yolo_nas(result)
            ```
        """
        if np.asarray(yolo_nas_results.prediction.bboxes_xyxy).shape[0] == 0:
            return cls.empty()

        return cls(
            xyxy=yolo_nas_results.prediction.bboxes_xyxy,
            confidence=yolo_nas_results.prediction.confidence,
            class_id=yolo_nas_results.prediction.labels.astype(int),
        )

    @classmethod
    def from_tensorflow(
        cls, tensorflow_results: dict[str, Any], resolution_wh: tuple[int, int]
    ) -> Detections:
        """
        Creates a Detections instance from a
        [Tensorflow Hub](https://www.tensorflow.org/hub/tutorials/tf2_object_detection)
        inference result.

        Args:
            tensorflow_results: Raw output dict from a TensorFlow Hub
                object-detection model. Must contain:
                ``"detection_boxes"`` (shape ``[1, N, 4]``, normalized
                ``[ymin, xmin, ymax, xmax]``), ``"detection_scores"``
                (shape ``[1, N]``), and ``"detection_classes"``
                (shape ``[1, N]``).
            resolution_wh: The input image resolution as `(width, height)`.
                Bounding boxes from Tensorflow are normalized and are scaled
                to absolute coordinates using this resolution.

        Returns:
            A new Detections object.

        Note:
            TensorFlow Hub object-detection models return bounding boxes
            normalized as ``[ymin, xmin, ymax, xmax]``. This method rescales
            them to absolute pixel coordinates and reorders them to ``xyxy``
            (``[xmin, ymin, xmax, ymax]``) before constructing the
            :class:`~supervision.detection.core.Detections` object.

        Example:
            ```python
            import tensorflow as tf
            import tensorflow_hub as hub
            import numpy as np
            import supervision as sv
            from PIL import Image

            module_handle = "https://tfhub.dev/tensorflow/centernet/hourglass_512x512_kpts/1"
            model = hub.load(module_handle)
            img = np.array(Image.open("<SOURCE_IMAGE_PATH>"))
            result = model(np.expand_dims(img, axis=0))
            detections = sv.Detections.from_tensorflow(
                result, resolution_wh=(img.shape[1], img.shape[0])
            )
            ```
        """

        # Tensorflow returns normalized boxes as [ymin, xmin, ymax, xmax], so the
        # y coordinates (cols 0, 2) scale by height and x (cols 1, 3) by width.
        # `.numpy()` may share memory with the source tensor, so copy before the
        # in-place scaling to avoid mutating the caller's result / double-scaling.
        boxes = tensorflow_results["detection_boxes"][0].numpy().copy()
        boxes[:, [0, 2]] *= resolution_wh[1]
        boxes[:, [1, 3]] *= resolution_wh[0]
        boxes = boxes[:, [1, 0, 3, 2]]
        return cls(
            xyxy=boxes,
            confidence=tensorflow_results["detection_scores"][0].numpy(),
            class_id=tensorflow_results["detection_classes"][0].numpy().astype(int),
        )

    @classmethod
    def from_deepsparse(cls, deepsparse_results: Any) -> Detections:
        """
        Creates a Detections instance from a
        [DeepSparse](https://github.com/neuralmagic/deepsparse)
        inference result.

        Args:
            deepsparse_results: The output Results instance from DeepSparse.

        Returns:
            A new Detections object.

        Example:
            ```python
            import supervision as sv
            from deepsparse import Pipeline

            yolo_pipeline = Pipeline.create(
                task="yolo",
                model_path = "zoo:cv/detection/yolov5-l/pytorch/ultralytics/coco/pruned80_quant-none"
             )
            result = yolo_pipeline("<SOURCE_IMAGE_PATH>")
            detections = sv.Detections.from_deepsparse(result)
            ```
        """  # noqa: E501 // docs

        if np.asarray(deepsparse_results.boxes[0]).shape[0] == 0:
            return cls.empty()

        return cls(
            xyxy=np.array(deepsparse_results.boxes[0]),
            confidence=np.array(deepsparse_results.scores[0]),
            class_id=np.array(deepsparse_results.labels[0]).astype(float).astype(int),
        )

    @classmethod
    def from_mmdetection(cls, mmdet_results: Any) -> Detections:
        """
        Creates a Detections instance from a
        [mmdetection](https://github.com/open-mmlab/mmdetection) and
        [mmyolo](https://github.com/open-mmlab/mmyolo) inference result.

        Args:
            mmdet_results: The output Results instance from MMDetection.

        Returns:
            A new Detections object.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from mmdet.apis import init_detector, inference_detector

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = init_detector("<CONFIG_PATH>", "<WEIGHTS_PATH>", device="<DEVICE>")

            result = inference_detector(model, image)
            detections = sv.Detections.from_mmdetection(result)
            ```
        """

        return cls(
            xyxy=_to_numpy(mmdet_results.pred_instances.bboxes),
            confidence=_to_numpy(mmdet_results.pred_instances.scores),
            class_id=mmdet_results.pred_instances.labels.cpu().numpy().astype(int),
            mask=(
                mmdet_results.pred_instances.masks.cpu().numpy()
                if "masks" in mmdet_results.pred_instances
                else None
            ),
        )

    @classmethod
    def from_transformers(
        cls,
        transformers_results: dict[str, Any],
        id2label: dict[int, str] | None = None,
    ) -> Detections:
        """
        Creates a Detections instance from object detection or panoptic, semantic
        and instance segmentation
        [Transformer](https://github.com/huggingface/transformers) inference result.

        For object detection, pass post-processed predictions with pixel `xyxy`
        boxes, `labels`, and `scores`. Training targets containing `class_labels`
        need a separate conversion; see
        [Evaluate targets from a PyTorch DataLoader](https://supervision.roboflow.com/latest/metrics/mean_average_precision/#evaluate-targets-from-a-pytorch-dataloader).

        For semantic segmentation, pass either a class-ID tensor or the result of
        `post_process_semantic_segmentation(return_segmentation_scores=True)`.
        Per-pixel `segmentation_scores` are ignored because `Detections.confidence`
        holds one score per detection. Every class in the map is kept, including id 0.
        To load a Roboflow Inference result or build compact masks, use
        :meth:`~supervision.detection.core.Detections.from_semantic_segmentation`.

        !!! tip "RF-DETR"

            For RF-DETR, prefer the official
            [`rfdetr`](https://github.com/roboflow/rf-detr) package maintained by
            Roboflow: its `predict()` returns
            :class:`~supervision.detection.core.Detections` directly. RF-DETR
            results from Transformers can also be converted here.

        For zero-shot object detection, pass the result of
        `post_process_grounded_object_detection`. Class names come from its
        `text_labels` rather than `id2label`. OWL-ViT, OWLv2 and OmDet-Turbo set
        `class_id` to the index of the matched text query; Grounding DINO reports
        the matched phrases instead of indices, so its `class_id` is `None`.

        Class-agnostic results carry no class labels and also give
        `class_id=None`: SAM 3 `post_process_object_detection` and
        `post_process_instance_segmentation`, and OWL-ViT and OWLv2
        `post_process_image_guided_detection`.

        Args:
            transformers_results: Inference results from your Transformers model.
                This can be either a dictionary containing valuable outputs like
                `scores`, `labels`, `boxes`, `masks`, `segments_info`, and
                `segmentation`, or a `torch.Tensor` holding a segmentation map
                where values represent class IDs.
            id2label: A dictionary mapping class IDs to labels, typically part of
                the `transformers` model configuration. When provided, detections
                with numeric class IDs get class names. Object detection results
                with `labels` take names from `text_labels` instead when it is
                present, or from phrase `labels`. Detection results without `labels`,
                such as class-agnostic ones, get no names, even with `text_labels`.

        Returns:
            A new Detections object.

        Example:
            ```python
            import torch
            import supervision as sv
            from PIL import Image
            from transformers import DetrImageProcessor, DetrForObjectDetection

            processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
            model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

            image = Image.open("<SOURCE_IMAGE_PATH>")
            inputs = processor(images=image, return_tensors="pt")

            with torch.no_grad():
                outputs = model(**inputs)

            width, height = image.size
            target_size = torch.tensor([[height, width]])
            results = processor.post_process_object_detection(
                outputs=outputs, target_sizes=target_size)[0]

            detections = sv.Detections.from_transformers(
                transformers_results=results,
                id2label=model.config.id2label
            )
            ```
        """
        # Transformers v5 segmentation output: a bare map tensor or a dict holding one.
        if (
            # A bare segmentation map tensor, not a result dict.
            transformers_results.__class__.__name__ == "Tensor"
            # A result dict carrying the `segmentation` map.
            or "segmentation" in transformers_results
        ):
            return cls(
                **process_transformers_v5_segmentation_result(
                    transformers_results, id2label
                )
            )

        if "masks" in transformers_results or "png_string" in transformers_results:
            return cls(
                **process_transformers_v4_segmentation_result(
                    transformers_results, id2label
                )
            )

        if "boxes" in transformers_results:
            return cls(
                **process_transformers_detection_result(transformers_results, id2label)
            )

        else:
            raise ValueError(
                "The provided Transformers results do not contain any valid fields."
                " Expected fields are 'boxes', 'masks', 'segments_info' or"
                " 'segmentation'. If you are using RF-DETR, consider the official"
                " `rfdetr` package, whose predict() returns Detections directly."
            )

    @classmethod
    def from_detectron2(cls, detectron2_results: Any) -> Detections:
        """
        Create a Detections object from the
        [Detectron2](https://github.com/facebookresearch/detectron2) inference result.

        Args:
            detectron2_results: The output of a
                Detectron2 model containing instances with prediction data.

        Returns:
            A Detections object containing the bounding boxes,
                class IDs, and confidences of the predictions.

        Example:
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
            detections = sv.Detections.from_detectron2(result)
            ```
        """

        return cls(
            xyxy=detectron2_results["instances"].pred_boxes.tensor.cpu().numpy(),
            confidence=detectron2_results["instances"].scores.cpu().numpy(),
            mask=(
                detectron2_results["instances"].pred_masks.cpu().numpy()
                if hasattr(detectron2_results["instances"], "pred_masks")
                else None
            ),
            class_id=detectron2_results["instances"]
            .pred_classes.cpu()
            .numpy()
            .astype(int),
        )

    @classmethod
    def from_inference(
        cls,
        roboflow_result: dict[str, Any] | Any,
        *,
        compact_masks: bool = False,
    ) -> Detections:
        """
        Create a :class:`~supervision.detection.core.Detections` object from the
        [Roboflow](https://roboflow.com/)
        API inference result or the [Inference](https://inference.roboflow.com/)
        package results. This method extracts bounding boxes, class IDs,
        confidences, and class names from the Roboflow API result and encapsulates
        them into a Detections object.

        A semantic segmentation result, whose `predictions` hold one
        `segmentation_mask` instead of a list of objects, is loaded with
        :meth:`~supervision.detection.core.Detections.from_semantic_segmentation`
        and its defaults: one detection per class id, background id `0` dropped.

        Args:
            roboflow_result: The result from the
                Roboflow API or Inference package containing predictions.
            compact_masks: When `True`, return segmentation masks as
                :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
                The default `False` preserves the existing dense NumPy mask
                representation.

                Warning:
                    When `compact_masks=True`, the crop policy depends on how
                    each prediction encodes its mask:

                    - Native size-matched COCO-RLE (the RLE `size` equals the
                      image size) with sides at most 32768 pixels is **cropped
                      to the detector bounding box** (`xyxy`). For instance-
                      segmentation models the detector box may not tightly bound
                      the mask, so pixels beyond the box boundary are silently
                      dropped. Larger grids are decoded densely and compacted
                      full-frame without a box crop.
                    - Polygon-derived masks (`points`) are cropped to the
                      axis-aligned bounds of their rounded vertices, clipped
                      to the image. When rounded vertices exceed the signed
                      32-bit range, the crop instead follows the visible
                      foreground bounds. Every filled polygon pixel is retained.
                    - Size-mismatched COCO-RLE masks are resized directly in
                      RLE space and retained full-frame, without a box crop.
                      When the RLE grid or the image has a side above 32768
                      pixels, a dense mask of the image size is built
                      instead, then compacted full-frame.

                    Both settings resize size-mismatched COCO-RLE with
                    nearest-neighbor sampling, so downsampling can drop
                    foreground pixels either way. Because only the box crop
                    drops pixels that the dense decode keeps,
                    `from_inference(r)` and
                    `from_inference(r, compact_masks=True)` can return masks
                    with different areas and IoU **only** for native
                    size-matched COCO-RLE predictions. Use `compact_masks=True`
                    only when the memory savings outweigh the boundary loss on
                    that path.

        Returns:
            A Detections object containing the bounding boxes, class IDs,
                and confidences of the predictions.
                `detections.data["class_name"]` is always present as a
                string-dtype NumPy array aligned with the detections; it is
                empty (shape `(0,)`, dtype str) when `predictions` is empty
                or absent. `detections.tracker_id` is `None` when no
                predictions carry a tracker ID, or when only a subset do
                (mixed batch) — in that case all tracker IDs are dropped to
                preserve alignment with the bounding boxes. Similarly,
                `detections.mask` is `None` when no predictions include mask
                data, or when only a subset carry masks — all masks are dropped
                to preserve xyxy alignment.
                When `compact_masks=True` and all predictions carry mask data,
                `detections.mask` is a
                :class:`~supervision.detection.shapes.compact_mask.CompactMask` rather
                than a dense boolean array.
                Native `oriented-object-detection` responses retain float ordered
                corners in `data["xyxyxyxy"]`, required class front capability in
                `data["heading"]`, and stable `data["detection_id"]`. Each
                prediction's `obb` is `[cx, cy, width, height, theta]` with
                `theta` in radians; positive `theta` rotates the box clockwise on
                screen because the image y axis points down. The positive first-edge
                direction is the native front axis; ordered width and height are
                never canonicalized. Frozen capabilities are retained in
                `metadata["class_heading"]`. Native validation requires an
                explicit direction capability. Values that native validation
                rejects but `0.33.0` converted, such as numeric strings, booleans,
                `decimal.Decimal` values, a nested `obb` or fractional tracker IDs,
                are still parsed natively to the values `0.33.0` gave; they are
                deprecated in `0.33.1` and will raise `ValueError` from `0.36.0`.
                An `oriented-object-detection` response without `class_heading`,
                or with any other native validation error, is parsed as ordinary
                detections, without ordered corners or headings. After a native
                validation error, predictions without finite numbers in `x`, `y`,
                `width` and `height` take the bounds of a readable `obb`, and
                predictions of a response without `image` load without their
                masks. Both are part of the fallback deprecated in `0.33.0`,
                which will be removed in `0.36.0`.

        Raises:
            ValueError: If PNG pixel data in a semantic result's segmentation or
                confidence map cannot be decoded, or if an ordinary detection with
                a valid RLE mask needs dense resize to an image with a nonpositive
                width or height.

        Warns:
            SupervisionWarnings: If an `oriented-object-detection` response lacks
                `class_heading` or fails native oriented-box validation. For a
                validation failure, the warning includes the original error and
                the response will raise `ValueError` from `0.36.0`, also when its
                deprecated values are still parsed natively.
                When every native prediction carries `tracker_id`, native
                validation requires integral numbers within the int64 range.
                Integer strings, booleans and fractions as tracker IDs still parse
                natively with that warning, fractions truncated toward zero as in
                `0.33.0`.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from inference import get_model

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = get_model(model_id="rfdetr-seg-small")

            result = model.infer(image)[0]
            detections = sv.Detections.from_inference(result)
            compact_detections = sv.Detections.from_inference(
                result, compact_masks=True
            )
            ```
        """
        if hasattr(roboflow_result, "dict"):
            roboflow_result = roboflow_result.dict(exclude_none=True, by_alias=True)
        elif hasattr(roboflow_result, "json"):
            roboflow_result = roboflow_result.json()
        native_obb = None
        response = roboflow_result
        if isinstance(roboflow_result, dict):
            native_obb, roboflow_result = _try_parse_native_obb_result(roboflow_result)
        if native_obb is not None:
            (
                native_xyxy,
                native_confidence,
                native_class_id,
                native_tracker_id,
                native_data,
                native_metadata,
            ) = native_obb
            return cls(
                xyxy=native_xyxy,
                confidence=native_confidence,
                class_id=native_class_id,
                tracker_id=native_tracker_id,
                data=native_data,
                metadata=native_metadata,
            )
        semantic_predictions = (
            roboflow_result.get("predictions")
            if isinstance(roboflow_result, dict)
            else None
        )
        # Every other task returns a list (or, for multi-label classification, a
        # dict keyed by class name), so only a semantic result holds this field.
        if (
            # A dict, not the list most tasks return; `None` marks a non-dict response.
            isinstance(semantic_predictions, dict)
            # A semantic result carries its class map under this key.
            and "segmentation_mask" in semantic_predictions
        ):
            return cls.from_semantic_segmentation(
                roboflow_result, compact_masks=compact_masks
            )
        masks: npt.NDArray[np.bool_] | CompactMask | None
        # Design note (ADR): the `compact_masks` flag changes the runtime type of
        # `detections.mask` from `NDArray[bool_]` to `CompactMask`, so every mask
        # consumer must branch on `isinstance(detections.mask, CompactMask)`. A
        # typed factory / `mask_format=` enum would be cleaner but would require a
        # deprecation cycle if introduced later.
        # Only a response that failed native validation was swapped for a copy.
        if roboflow_result is response:
            parsed = process_roboflow_result(
                roboflow_result=roboflow_result, compact_masks=compact_masks
            )
        else:
            parsed = _parse_ordinary_fallback(
                fallback=roboflow_result, compact_masks=compact_masks
            )
        xyxy, confidence, class_id, masks, trackers, data = parsed

        if np.asarray(xyxy).shape[0] == 0:
            empty_detection = cls.empty()
            empty_detection.data = data
            return empty_detection

        return cls(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
            mask=masks,
            tracker_id=trackers,
            data=data,
        )

    @classmethod
    def from_semantic_segmentation(
        cls,
        segmentation_result: Any,
        *,
        class_map: dict[int, str] | dict[str, str] | None = None,
        confidence_mask: Any = None,
        background_id: int | None = 0,
        compact_masks: bool = False,
        split_components: bool = False,
    ) -> Detections:
        """
        Create a :class:`~supervision.detection.core.Detections` object from a
        semantic segmentation result, such as the one a
        [Roboflow Inference](https://inference.roboflow.com/) semantic
        segmentation model returns.

        Each class id present in the map becomes one detection with a mask
        covering every pixel of that class and the tight box around it. Pass
        `split_components=True` to get one detection per separate patch of a class
        instead, for example each flooded area of a `water` class.

        :meth:`~supervision.detection.core.Detections.from_inference` calls this
        method for a semantic result, so a whole Inference result loads either way.
        Call this one directly for a raw map, to override the result's `class_map`
        or `confidence_mask`, to keep the background, or to split classes into
        separate patches.

        For Hugging Face Transformers models, use
        :meth:`~supervision.detection.core.Detections.from_transformers`, which takes
        the post-processed tensor directly and keeps every class.

        Args:
            segmentation_result: One Inference result or its `predictions`, as a dict
                or an object, from which `segmentation_mask`, `class_map` and
                `confidence_mask` are read. Also accepts the per-pixel class ids
                alone, as a base64 PNG string without a data-URI prefix or an
                `(H, W)` integer array or tensor. A one-bit PNG holds class IDs
                `0` and `1`. Class IDs must fit in `int64`.
            class_map: Maps a class id, as an integer or as text, to its name, for
                example `{"1": "road"}`. A class missing from it is named by its id.
                Overrides the one inside `segmentation_result`.
            confidence_mask: Optional per-pixel 8-bit confidence with the same
                shape as the class ids, in the same formats except a one-bit PNG,
                and in the range 0-255.
                When available,
                `confidence` is each detection's mean over its mask pixels divided
                by 255; otherwise `confidence` is `None`. Overrides the one inside
                `segmentation_result`.
            background_id: Class id left out of the result. Pass `None` to keep
                every class.
            compact_masks: When `True`, return
                :class:`~supervision.detection.shapes.compact_mask.CompactMask`, built
                one detection at a time, instead of a dense `(N, H, W)` array.
            split_components: When `True`, split each class into its 8-connected
                patches, so pixels touching only at a corner belong to the same
                patch. Each patch becomes its own detection with its own mask, box
                and mean `confidence`, and the name of its class. Entries are ordered
                by class id, then by the top-left corner of each patch's box, top
                to bottom and then left to right. A dense `mask`
                holds one full `(H, W)` plane per patch, so pass `compact_masks=True`
                to keep memory low when a map has many patches.

        Returns:
            A Detections object with one entry per remaining class id, or per
                patch with `split_components`.
                `detections.data["class_name"]` is always present, empty when
                no class remains. An empty result keeps a zero-length `mask` of
                the requested kind, and `confidence` follows the rule above.

        Raises:
            ValueError: If the input is a list or holds no map.
            ValueError: If a string map is not valid base64.
            ValueError: If a decoded string map is not a PNG.
            ValueError: If PNG pixel data cannot be decoded.
            ValueError: If a map is not a single-channel integer `(H, W)` map.
            ValueError: If the two maps differ in shape.
            ValueError: If a class ID exceeds the `int64` range.
            ValueError: If confidence values are outside 0-255.

        Example:
            ```python
            import supervision as sv
            from inference import get_model

            model = get_model(model_id="<SEMANTIC_SEGMENTATION_MODEL_ID>")
            result = model.infer("<SOURCE_IMAGE_PATH>")[0]

            detections = sv.Detections.from_semantic_segmentation(result)
            ```
        """
        segmentation_mask, class_map, confidence_mask = read_semantic_result(
            segmentation_result, class_map, confidence_mask
        )
        xyxy, confidence, class_id, masks, data = process_semantic_segmentation(
            segmentation_mask=segmentation_mask,
            class_map=class_map,
            confidence_mask=confidence_mask,
            background_id=background_id,
            compact_masks=compact_masks,
            split_components=split_components,
        )
        return cls(
            xyxy=xyxy, confidence=confidence, class_id=class_id, mask=masks, data=data
        )

    @classmethod
    def from_sam(cls, sam_result: list[dict[str, Any]]) -> Detections:
        """
        Creates a Detections instance from
        [Segment Anything Model](https://github.com/facebookresearch/segment-anything)
        inference result.

        Args:
            sam_result: The output Results instance from SAM.

        Returns:
            A new Detections object.

        Example:
            ```python
            import supervision as sv
            from segment_anything import (
                sam_model_registry,
                SamAutomaticMaskGenerator
             )

            sam_model_reg = sam_model_registry[MODEL_TYPE]
            sam = sam_model_reg(checkpoint=CHECKPOINT_PATH).to(device=DEVICE)
            mask_generator = SamAutomaticMaskGenerator(sam)
            sam_result = mask_generator.generate(IMAGE)
            detections = sv.Detections.from_sam(sam_result=sam_result)
            ```
        """

        sorted_generated_masks = sorted(
            sam_result, key=lambda x: x["area"], reverse=True
        )
        if len(sorted_generated_masks) == 0:
            return cls.empty()

        xywh = np.array([mask["bbox"] for mask in sorted_generated_masks])
        segmentations = [mask["segmentation"] for mask in sorted_generated_masks]
        first_segmentation = segmentations[0]

        if all(isinstance(segmentation, np.ndarray) for segmentation in segmentations):
            mask = np.stack(segmentations, axis=0)
        elif all(isinstance(segmentation, dict) for segmentation in segmentations):
            image_height, image_width = cast(
                tuple[int, int], tuple(int(v) for v in first_segmentation["size"])
            )
            mask = np.stack(
                [
                    rle_to_mask(
                        segmentation["counts"],
                        (image_width, image_height),
                    )
                    for segmentation in segmentations
                ],
                axis=0,
            )
        else:
            raise ValueError(
                "SAM segmentations must all be dense arrays or COCO RLE dictionaries."
            )

        xyxy = xywh_to_xyxy(xywh=xywh)
        return cls(xyxy=xyxy, mask=mask)

    @classmethod
    def from_sam3(
        cls, sam3_result: dict[str, Any] | Any, resolution_wh: tuple[int, int]
    ) -> Detections:
        """
        Creates a Detections instance from
        [SAM 3](https://github.com/facebookresearch/sam3) inference result.
        Supports both PVS and PCS SAM3 segmentation formats.

        Args:
            sam3_result: The output result from SAM 3 inference, either
                a Sam3PromptResult from the Inference package or a dictionary
                with nested `prompt_results` or top-level `predictions`.
                Predictions can use the `polygon` or `rle` format.
            resolution_wh: The width and height of the image used for mask
                generation. RLE masks of another size are resized with
                nearest-neighbor sampling. Downsampling can remove all foreground.

        Returns:
            A new Detections object. The `class_id` field contains the prompt
                index for each mask. RLE predictions that cannot be decoded
                are skipped with a warning. RLE masks with no foreground after
                decoding and any resizing are skipped.

        Raises:
            ValueError: If `resolution_wh` is not a tuple of two positive integers,
                or a dimension is too large to convert to a finite float.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from inference.models.sam3 import SegmentAnything3
            from inference.core.entities.requests.sam3 import Sam3Prompt

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = SegmentAnything3(
                model_id="sam3/sam3_final",
                api_key="<ROBOFLOW_API_KEY>"
            )

            prompts = [
                Sam3Prompt(type="text", text="car"),
                Sam3Prompt(type="text", text="tire"),
            ]

            result = model.segment_image(
                image=image,
                prompts=prompts,
                output_prob_thresh=0.5,
                format="polygon"
            )

            height, width = image.shape[:2]
            detections = sv.Detections.from_sam3(
                sam3_result=result,
                resolution_wh=(width, height)
            )
            ```
        """

        width, height = _validate_resolution(resolution_wh)

        masks = []
        confidences = []
        class_ids = []

        if isinstance(sam3_result, dict):
            prompt_results = sam3_result.get("prompt_results", [])
            if not prompt_results and "predictions" in sam3_result:
                prompt_results = [
                    {"predictions": sam3_result["predictions"], "prompt_index": 0}
                ]
        else:
            prompt_results = getattr(sam3_result, "prompt_results", [])
            if not prompt_results and hasattr(sam3_result, "predictions"):
                prompt_results = [
                    {
                        "predictions": getattr(sam3_result, "predictions"),
                        "prompt_index": 0,
                    }
                ]

        for i, prompt_result in enumerate(prompt_results):
            if isinstance(prompt_result, dict):
                predictions = prompt_result.get("predictions", [])
                prompt_index = prompt_result.get("prompt_index", i)
            else:
                predictions = getattr(prompt_result, "predictions", [])
                prompt_index = getattr(prompt_result, "prompt_index", i)

            for prediction in predictions:
                if isinstance(prediction, dict):
                    prediction_format = prediction.get("format")
                    pred_masks = prediction.get("masks", [])
                    confidence = prediction.get("confidence", 1.0)
                else:
                    prediction_format = getattr(prediction, "format", None)
                    pred_masks = getattr(prediction, "masks", [])
                    confidence = getattr(prediction, "confidence", 1.0)

                if prediction_format == "rle":
                    try:
                        mask_height, mask_width = pred_masks["size"]
                        rle_mask = _decode_rle_mask(
                            counts=pred_masks["counts"],
                            mask_wh=(mask_width, mask_height),
                            image_wh=(width, height),
                        )
                    # Indexing an array payload by `size` raises `IndexError`.
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        OverflowError,
                    ) as error:
                        warnings.warn(
                            "SAM 3 prediction skipped because its RLE mask could not "
                            f"be decoded: {error!r}",
                            category=SupervisionWarnings,
                            stacklevel=2,
                        )
                        continue
                    # An empty mask has no box, and its polygon form lists no polygon.
                    if rle_mask.any():
                        masks.append(rle_mask)
                        confidences.append(confidence)
                        class_ids.append(prompt_index)
                    continue

                if prediction_format and prediction_format != "polygon":
                    continue

                if not pred_masks:
                    continue

                full_mask: npt.NDArray[np.bool_] = np.zeros((height, width), dtype=bool)
                for poly in pred_masks:
                    # Clip finite vertices; other input keeps the plain int32 cast.
                    clipped = _finite_vertices_to_int32(np.asarray(poly))
                    polygon = (
                        clipped
                        if clipped is not None
                        else np.array(poly, dtype=np.int32)
                    )
                    if polygon.ndim != 2 or polygon.shape[0] < MIN_POLYGON_POINT_COUNT:
                        _draw_degenerate_polygon(full_mask, polygon)
                        continue
                    mask = polygon_to_mask(
                        polygon=polygon, resolution_wh=(width, height)
                    )
                    mask = mask.astype(bool, copy=False)
                    np.logical_or(full_mask, mask, out=full_mask)

                masks.append(full_mask)
                confidences.append(confidence)
                class_ids.append(prompt_index)

        if not masks:
            return cls.empty()

        masks_np = np.stack(masks, axis=0)
        xyxy = mask_to_xyxy(masks_np)

        return cls(
            xyxy=xyxy.astype(np.float32),
            mask=masks_np,
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
        )

    @classmethod
    def from_azure_analyze_image(
        cls,
        azure_result: dict[str, Any],
        class_map: dict[int, str] | None = None,
        *,
        include_class_names: bool = False,
    ) -> Detections:
        """
        Creates a Detections instance from [Azure Image Analysis 4.0](
        https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/
        concept-object-detection-40).

        Args:
            azure_result: The Azure Image Analysis response with detected objects
                in `objectsResult.values`. Each object provides a `boundingBox`
                and `tags` with class names and confidence scores.
            class_map: A mapping of class IDs to class names. If None, a new
                mapping is created dynamically.
            include_class_names: Store the selected tag name for each retained
                detection. Defaults to False so Azure detections can still be
                merged with detections that have no class-name metadata.

        Returns:
            A new :class:`~supervision.detection.core.Detections` object. When
                `include_class_names` is True and at least one detection is
                retained, `data["class_name"]` contains the selected tag names.
                Empty results omit the field.

        Example:
            ```python
            import requests
            import supervision as sv

            with open("<SOURCE_IMAGE_PATH>", "rb") as image_file:
                image = image_file.read()

            response = requests.post(
                "<IMAGE_ANALYSIS_ANALYZE_OPERATION_URL>",
                params={"api-version": "<API_VERSION>", "features": "objects"},
                headers={
                    "Content-Type": "application/octet-stream",
                    "Ocp-Apim-Subscription-Key": "<SUBSCRIPTION_KEY>",
                },
                data=image,
            )
            response.raise_for_status()
            detections = sv.Detections.from_azure_analyze_image(
                response.json(), include_class_names=True
            )
            ```
        """
        if "error" in azure_result:
            raise ValueError(
                f"Azure API returned an error {azure_result['error']['message']}"
            )

        xyxy, confidences, class_ids, class_names = [], [], [], []

        is_dynamic_mapping = class_map is None
        if class_map is None:
            class_map = {}

        inverted_map: dict[str, int] = {value: key for key, value in class_map.items()}

        for detection in azure_result["objectsResult"]["values"]:
            bbox = detection["boundingBox"]

            tags = detection["tags"]

            x0 = bbox["x"]
            y0 = bbox["y"]
            x1 = x0 + bbox["w"]
            y1 = y0 + bbox["h"]

            selected_tag: dict[str, Any] | None = None
            selected_class_id: int | None = None
            for tag in sorted(
                tags, key=lambda candidate: candidate["confidence"], reverse=True
            ):
                class_name = tag["name"]
                class_id_val = inverted_map.get(class_name, None)

                if is_dynamic_mapping and class_id_val is None:
                    class_id_val = len(inverted_map)
                    inverted_map[class_name] = class_id_val

                if class_id_val is not None:
                    selected_tag = tag
                    selected_class_id = class_id_val
                    break

            if selected_tag is None:
                if tags:
                    warnings.warn(
                        "Azure detection skipped because none of its tags matched "
                        "the provided class_map.",
                        category=SupervisionWarnings,
                        stacklevel=2,
                    )
                continue

            xyxy.append([x0, y0, x1, y1])
            confidences.append(selected_tag["confidence"])
            class_ids.append(cast(int, selected_class_id))
            if include_class_names:
                class_names.append(selected_tag["name"])

        if len(xyxy) == 0:
            return Detections.empty()

        detections = cls(
            xyxy=np.array(xyxy),
            class_id=np.array(class_ids),
            confidence=np.array(confidences),
        )
        if include_class_names:
            detections[CLASS_NAME_DATA_FIELD] = np.array(class_names)
        return detections

    @classmethod
    def from_paddledet(cls, paddledet_result: Any) -> Detections:
        """
        Creates a Detections instance from
            [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection)
            inference result.

        Args:
            paddledet_result: The output Results instance from PaddleDet.

        Returns:
            A new Detections object.

        Example:
            ```python
            import supervision as sv
            import paddle
            from ppdet.engine import Trainer
            from ppdet.core.workspace import load_config

            weights = ()
            config = ()

            cfg = load_config(config)
            trainer = Trainer(cfg, mode='test')
            trainer.load_weights(weights)

            paddledet_result = trainer.predict([images])[0]

            detections = sv.Detections.from_paddledet(paddledet_result)
            ```
        """

        if np.asarray(paddledet_result["bbox"][:, 2:6]).shape[0] == 0:
            return cls.empty()

        return cls(
            xyxy=paddledet_result["bbox"][:, 2:6],
            confidence=paddledet_result["bbox"][:, 1],
            class_id=paddledet_result["bbox"][:, 0].astype(int),
        )

    @classmethod
    def from_vlm(
        cls,
        vlm: VLM | str,
        result: str | dict[str, Any] | tuple[str, list[Any]],
        **kwargs: Any,
    ) -> Detections:
        """Creates a Detections object from the given result string based on the
        specified Vision Language Model, :class:`~supervision.detection.inference.vlm.VLM`.

        | Name                | VLM member           | Tasks                   | Required parameters         | Optional parameters |
        |---------------------|----------------------|-------------------------|-----------------------------|---------------------|
        | PaliGemma           | `PALIGEMMA`          | detection               | `resolution_wh`             | `classes`           |
        | PaliGemma 2         | `PALIGEMMA`          | detection               | `resolution_wh`             | `classes`           |
        | Qwen2.5-VL          | `QWEN_2_5_VL`        | detection               | `resolution_wh`, `input_wh` | `classes`           |
        | Qwen3-VL            | `QWEN_3_VL`          | detection               | `resolution_wh`             | `classes`           |
        | Google Gemini 2.0   | `GOOGLE_GEMINI_2_0`  | detection               | `resolution_wh`             | `classes`           |
        | Google Gemini 2.5   | `GOOGLE_GEMINI_2_5`  | detection, segmentation | `resolution_wh`             | `classes`           |
        | Google Gemini 3.5   | `GOOGLE_GEMINI_3_5`  | detection, segmentation | `resolution_wh`             | `classes`           |
        | Google Gemini 3.6   | `GOOGLE_GEMINI_3_6`  | detection, segmentation | `resolution_wh`             | `classes`           |
        | Google Gemini 3.7   | `GOOGLE_GEMINI_3_7`  | detection, segmentation | `resolution_wh`             | `classes`           |
        | Moondream           | `MOONDREAM`          | detection               | `resolution_wh`             |                     |
        | DeepSeek-VL2        | `DEEPSEEK_VL_2`      | detection               | `resolution_wh`             | `classes`           |
        | Kosmos-2            | `KOSMOS_2`           | detection               | `resolution_wh`             | `classes`           |

        Args:
            vlm: The type of VLM (Vision Language Model) to use.
            result: The model output containing the detection data: a string for
                text-based VLMs, a dict for Florence-2 and Moondream, or the
                `(caption, entities)` tuple returned by Kosmos-2. For Qwen, detection
                objects outside a list are read only when the string holds nothing
                else, apart from code fences. For Gemini 2.0, 2.5 and 3.5, this also
                applies to a single object in a code fence whose opening line is
                exactly `` ```json `` and that holds nothing else.
            **kwargs: Additional keyword arguments required by the specified VLM.

        Returns:
            A new Detections object.

        Raises:
            ValueError: If the VLM is invalid.
            ValueError: If required arguments are missing.
            ValueError: If disallowed arguments are provided.
            ValueError: If the specified VLM is not supported.
            ValueError: If a parser that validates `resolution_wh` (or Qwen2.5-VL's
                `input_wh`) receives dimensions that are not positive integers or
                are too large to convert to a finite float.

        !!! example "PaliGemma"
            ```pycon
            >>> import supervision as sv

            >>> paligemma_result = "<loc0256><loc0256><loc0768><loc0768> cat"
            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.PALIGEMMA,
            ...     paligemma_result,
            ...     resolution_wh=(1000, 1000),
            ...     classes=['cat', 'dog']
            ... )
            >>> detections.xyxy
            array([[250., 250., 750., 750.]])
            >>> detections.class_id
            array([0])
            >>> detections.data
            {'class_name': array(['cat'], dtype='<U4')}

            ```

        !!! example "Qwen2.5-VL"

            ??? tip "Prompt engineering"

                To get the best results from Qwen2.5-VL, use clear and descriptive prompts
                that specify exactly what you want to detect.

                **For general object detection, use this comprehensive prompt:**

                ```
                Detect all objects in the image and return their locations and labels.
                ```

                **For specific object detection with detailed descriptions:**

                ```
                Detect the red object that is leading in this image and return its location and label.
                ```

                **For simple, targeted detection:**

                ```
                leading blue truck
                ```

                **Additional effective prompts:**

                ```
                Find all people and vehicles in this scene
                ```

                ```
                Locate all animals in the image
                ```

                ```
                Identify traffic signs and their positions
                ```

                **Tips for better results:**

                - Use descriptive language that clearly specifies what to look for
                - Include color, size, or position descriptors when targeting specific objects
                - Be specific about the type of objects you want to detect
                - The model responds well to both detailed instructions and concise phrases
                - Results are returned in JSON format with `bbox_2d` coordinates and `label` fields


            ```pycon
            >>> import supervision as sv

            >>> qwen_2_5_vl_result = \"\"\"```json
            ... [
            ...     {"bbox_2d": [139, 768, 315, 954], "label": "cat"},
            ...     {"bbox_2d": [366, 679, 536, 849], "label": "dog"}
            ... ]
            ... ```\"\"\"
            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.QWEN_2_5_VL,
            ...     qwen_2_5_vl_result,
            ...     input_wh=(1000, 1000),
            ...     resolution_wh=(1000, 1000),
            ...     classes=['cat', 'dog'],
            ... )
            >>> detections.xyxy
            array([[139., 768., 315., 954.],
                   [366., 679., 536., 849.]])
            >>> detections.class_id
            array([0, 1])
            >>> detections.data
            {'class_name': array(['cat', 'dog'], dtype='<U3')}

            ```

        !!! example "Qwen3-VL"

            ```pycon
            >>> import supervision as sv

            >>> qwen_3_vl_result = \"\"\"```json
            ... [
            ...     {"bbox_2d": [139, 768, 315, 954], "label": "cat"},
            ...     {"bbox_2d": [366, 679, 536, 849], "label": "dog"}
            ... ]
            ... ```\"\"\"
            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.QWEN_3_VL,
            ...     qwen_3_vl_result,
            ...     resolution_wh=(1000, 1000),
            ...     classes=['cat', 'dog'],
            ... )
            >>> detections.xyxy
            array([[139., 768., 315., 954.],
                   [366., 679., 536., 849.]])
            >>> detections.class_id
            array([0, 1])
            >>> detections.data
            {'class_name': array(['cat', 'dog'], dtype='<U3')}

            ```

        !!! example "Gemini 2.0"

            ??? tip "Prompt engineering"

                From Gemini 2.0 onwards, models are further trained to detect objects in
                an image and get their bounding box coordinates. The coordinates,
                relative to image dimensions, scale to [0, 1000]. You need to convert
                these normalized coordinates back to pixel coordinates based on your
                original image size.
                According to the [Gemini API documentation on image prompts](
                https://ai.google.dev/gemini-api/docs/vision?lang=python#image_prompts), when using
                a single image with text, the recommended approach is to place the text
                prompt after the image part in the `contents` array (for example,
                `contents=[image_part, text_part]`). This ordering has been shown to
                produce significantly better results in practice.

                To get the best results from Google Gemini 2.0, use the following prompt.

                ```
                Detect all the cats and dogs in the image. The box_2d should be
                [ymin, xmin, ymax, xmax] normalized to 0-1000.
                ```

            ```pycon
            >>> import supervision as sv

            >>> gemini_response_text = \"\"\"```json
            ...     [
            ...         {"box_2d": [543, 40, 728, 200], "label": "cat", "id": 1},
            ...         {"box_2d": [653, 352, 820, 522], "label": "dog", "id": 2}
            ...     ]
            ... ```\"\"\"

            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.GOOGLE_GEMINI_2_0,
            ...     gemini_response_text,
            ...     resolution_wh=(1000, 1000),
            ...     classes=['cat', 'dog'],
            ... )
            >>> detections.xyxy
            array([[ 40., 543., 200., 728.],
                   [352., 653., 522., 820.]])
            >>> detections.data
            {'class_name': array(['cat', 'dog'], dtype='<U3')}
            >>> detections.class_id
            array([0, 1])

            ```

        !!! example "Gemini 2.5"

            ??? tip "Prompt engineering"

                To get the best results from Google Gemini 2.5, use the following prompt.

                This prompt is designed to detect all visible objects in the image,
                including small, distant, or partially visible ones, and to return
                tight bounding boxes.

                According to the [Gemini API documentation on image prompts](
                https://ai.google.dev/gemini-api/docs/vision?hl=en),
                when using a single image with text, place the text prompt after the image
                part in the `contents` array. For example, with the `google-genai` client:

                ```python
                response = model.generate_content(
                    [
                        {
                            "role": "user",
                            "parts": [
                                types.Part.from_bytes(image_bytes, mime_type="image/png"),
                                types.Part.from_text(prompt),
                            ],
                        }
                    ]
                )
                ```

                This ordering has been shown to produce significantly better results in practice.

                ```
                Carefully examine this image and detect ALL visible objects, including
                small, distant, or partially visible ones.

                IMPORTANT: Focus on finding as many objects as possible, even if you are
                only moderately confident.

                Make sure each bounding box is as tight as possible.

                Valid object classes: {class_list}

                For each detected object, provide:
                - "label": the exact class name from the list above
                - "confidence": your certainty (between 0.0 and 1.0)
                - "box_2d": the bounding box [ymin, xmin, ymax, xmax] normalized to 0-1000
                - "mask": the binary mask of the object as a base64-encoded string

                Detect everything that matches the valid classes. Do not be
                conservative; include objects even with moderate confidence.

                Return a JSON array, for example:
                [
                    {
                        "label": "person",
                        "confidence": 0.95,
                        "box_2d": [100, 200, 300, 400],
                        "mask": "..."
                    },
                    {
                        "label": "kite",
                        "confidence": 0.80,
                        "box_2d": [50, 150, 250, 350],
                        "mask": "..."
                    }
                ]
                ```

                When using the google-genai library, it is recommended to set
                thinking_budget=0 in thinking_config for more direct and faster responses.

                ```python
                from google.generativeai import types

                model.generate_content(
                    ...,
                    generation_config=generation_config,
                    safety_settings=safety_settings,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=0
                    )
                )
                ```

                For a shorter prompt focused only on segmentation masks, you can use:

                ```
                Return a JSON list of segmentation masks. Each entry should include the
                2D bounding box in the "box_2d" key, the segmentation mask in the "mask"
                key, and the text label in the "label" key. Use descriptive labels.
                ```

            ```pycon
            >>> import supervision as sv

            >>> gemini_response_text = \"\"\"```json
            ...     [
            ...         {"box_2d": [543, 40, 728, 200], "label": "cat", "id": 1},
            ...         {"box_2d": [653, 352, 820, 522], "label": "dog", "id": 2}
            ...     ]
            ... ```\"\"\"

            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.GOOGLE_GEMINI_2_5,
            ...     gemini_response_text,
            ...     resolution_wh=(1000, 1000),
            ...     classes=['cat', 'dog'],
            ... )
            >>> detections.xyxy
            array([[ 40., 543., 200., 728.],
                   [352., 653., 522., 820.]])
            >>> detections.data
            {'class_name': array(['cat', 'dog'], dtype='<U3')}
            >>> detections.class_id
            array([0, 1])

            ```

        !!! example "Google Gemini 3.6 / 3.7"

            Gemini 3.6 and 3.7 return structured JSON with a top-level `boxes` key.
            Each entry carries `box_2d` as `[y_min, x_min, y_max, x_max]`, a `label`,
            and an optional `mask` polygon of `[x, y]` points, all normalized to
            0-1000 across the full image. Use `sv.VLM.GOOGLE_GEMINI_3_7` the same way.

            ```pycon
            >>> import supervision as sv

            >>> gemini_response_text = (
            ...     '{"boxes": [{"box_2d": [250, 200, 750, 800], '
            ...     '"mask": [[200, 250], [800, 250], [800, 750], [200, 750]], '
            ...     '"label": "wooden bowl"}]}'
            ... )

            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.GOOGLE_GEMINI_3_6,
            ...     gemini_response_text,
            ...     resolution_wh=(100, 80),
            ... )
            >>> detections.xyxy
            array([[20., 20., 80., 60.]])
            >>> detections.mask.shape
            (1, 80, 100)
            >>> detections.data
            {'class_name': array(['wooden bowl'], dtype='<U11')}

            ```

        !!! example "Moondream"


            ??? tip "Prompt engineering"

                To get the best results from Moondream, use optimized prompts that leverage
                its object detection capabilities effectively.

                **For general object detection, use this simple prompt:**

                ```
                objects
                ```

                This single-word prompt instructs Moondream to detect all visible objects
                and return them in the proper JSON format with normalized coordinates.


            ```pycon
            >>> import supervision as sv

            >>> moondream_result = {
            ...     'objects': [
            ...         {
            ...             'x_min': 0.5704046934843063,
            ...             'y_min': 0.20069346576929092,
            ...             'x_max': 0.7049859315156937,
            ...             'y_max': 0.3012596592307091
            ...         },
            ...         {
            ...             'x_min': 0.6210969910025597,
            ...             'y_min': 0.3300672620534897,
            ...             'x_max': 0.8417936339974403,
            ...             'y_max': 0.4961046129465103
            ...         }
            ...     ]
            ... }

            >>> detections = sv.Detections.from_vlm(
            ...     sv.VLM.MOONDREAM,
            ...     moondream_result,
            ...     resolution_wh=(1000, 1000),
            ... )
            >>> detections.xyxy  # doctest: +ELLIPSIS
            array([[570.404..., 200.693..., 704.985..., 301.259...],
                   [621.096..., 330.067..., 841.793..., 496.104...]])

            ```

        !!! example "DeepSeek-VL2"


            ??? tip "Prompt engineering"

                To get the best results from DeepSeek-VL2, use optimized prompts that leverage
                its object detection and visual grounding capabilities effectively.

                **For general object detection, use the following user prompt:**

                ```
                <image>\\n<|ref|>The giraffe at the front<|/ref|>
                ```

                **For visual grounding, use the following user prompt:**

                ```
                <image>\\n<|grounding|>Detect the giraffes
                ```

            ```pycon
            >>> import supervision as sv

            >>> deepseek_vl2_result = "<|ref|>The giraffe at the back<|/ref|><|det|>[[580, 270, 999, 904]]<|/det|><|ref|>The giraffe at the front<|/ref|><|det|>[[26, 31, 632, 998]]<|/det|><|end▁of▁sentence|>"

            >>> detections = sv.Detections.from_vlm(
            ...     vlm=sv.VLM.DEEPSEEK_VL_2,
            ...     result=deepseek_vl2_result,
            ...     resolution_wh=(1000, 1000),
            ... )
            >>> detections.xyxy
            array([[ 580.58057 ,  270.27026 , 1000.      ,  904.9049  ],
                   [  26.026026,   31.03103 ,  632.6326  ,  998.999   ]],
                  dtype=float32)
            >>> detections.class_id
            array([0, 1])
            >>> detections.data
            {'class_name': array(['The giraffe at the back', 'The giraffe at the front'],
                  dtype='<U24')}

            ```

        !!! example "Kosmos-2"

            ??? tip "Prompt engineering"
                Kosmos-2 grounds phrases only when the prompt opens with the
                `<grounding>` token.

                **To ground a specific object, use the following user prompt:**

                ```
                <grounding>Detect the cats
                ```

                **To ground every phrase of a caption, use the following user prompt:**

                ```
                <grounding>Describe this image in detail
                ```

            `result` is the `(caption, entities)` pair returned by the model's
            `AutoProcessor.post_process_generation`. An entity grounding several
            regions contributes one detection per region.

            ```pycon
            >>> import supervision as sv

            >>> kosmos_2_result = (
            ...     'An image of a cat and a gramophone.',
            ...     [
            ...         ('a cat', (12, 17), [(0.265625, 0.015625, 0.703125, 0.984375)]),
            ...         ('a gramophone', (24, 36), [(0.234375, 0.015625, 0.703125, 0.515625)]),
            ...     ],
            ... )

            >>> detections = sv.Detections.from_vlm(
            ...     vlm=sv.VLM.KOSMOS_2,
            ...     result=kosmos_2_result,
            ...     resolution_wh=(1000, 1000),
            ... )
            >>> detections.xyxy
            array([[265.625,  15.625, 703.125, 984.375],
                   [234.375,  15.625, 703.125, 515.625]])
            >>> detections.class_id
            array([0, 1])
            >>> detections.data
            {'class_name': array(['a cat', 'a gramophone'], dtype='<U12')}

            ```
        """  # noqa: E501

        vlm = _validate_vlm_parameters(vlm, result, kwargs)

        # `_validate_vlm_parameters` already enforced `RESULT_TYPES[vlm]`, but the type
        # checker cannot narrow `result` through that table lookup, so each group
        # restates the type it expects before delegating to its handler.
        if vlm in _VLM_BOX_PARSERS or vlm in _VLM_SEGMENTATION_PARSERS:
            if not isinstance(result, str):
                raise ValueError(
                    f"Invalid VLM result type: {type(result)}. Must be str."
                )
            return cls._from_vlm_text_result(vlm, result, **kwargs)

        if vlm == VLM.FLORENCE_2:
            if not isinstance(result, dict):
                raise ValueError(
                    f"Invalid VLM result type: {type(result)}. Must be dict."
                )
            return cls._from_florence_2_result(result, **kwargs)

        if vlm == VLM.MOONDREAM:
            if not isinstance(result, dict):
                raise ValueError(
                    f"Invalid VLM result type: {type(result)}. Must be dict."
                )
            return cls._from_moondream_result(result, **kwargs)

        if vlm == VLM.KOSMOS_2:
            if not isinstance(result, tuple):
                raise ValueError(
                    f"Invalid VLM result type: {type(result)}. Must be tuple."
                )
            return cls._from_kosmos_2_result(result, **kwargs)

        raise ValueError(f"Unsupported VLM value: {vlm}.")

    @classmethod
    def _from_vlm_text_result(cls, vlm: VLM, result: str, **kwargs: Any) -> Detections:
        """Build detections from the VLMs whose parser consumes a string result.

        Covers both `_VLM_BOX_PARSERS`, which report boxes and labels only, and
        `_VLM_SEGMENTATION_PARSERS`, which additionally report confidence and masks.
        The two differ only in how many arrays their parser hands back, so they share
        one construction site here rather than one near-identical branch each.

        Args:
            vlm: The VLM whose parser to dispatch to; must be a key of either
                `_VLM_BOX_PARSERS` or `_VLM_SEGMENTATION_PARSERS`.
            result: The raw string response from the model.
            **kwargs: Parser arguments, already validated against
                `REQUIRED_ARGUMENTS` and `ALLOWED_ARGUMENTS`.

        Returns:
            The parsed :class:`~supervision.detection.core.Detections`.
        """
        mask: npt.NDArray[np.bool_] | CompactMask | None
        confidence: npt.NDArray[np.floating] | None
        if vlm in _VLM_BOX_PARSERS:
            xyxy, class_id, class_name = _VLM_BOX_PARSERS[vlm](result, **kwargs)
            mask = None
            confidence = (
                np.ones(len(xyxy), dtype=float) if vlm in _VLM_UNIT_CONFIDENCE else None
            )
        else:
            xyxy, class_id, class_name, confidence, mask = _VLM_SEGMENTATION_PARSERS[
                vlm
            ](result, **kwargs)

        # Sorting is redundant for the Gemini parsers, which already order each box's
        # corners, but it is idempotent and keeps every string-result VLM on one code
        # path instead of tracking which parsers happen to emit ordered corners.
        return cls(
            xyxy=_sort_box_corners(xyxy),
            class_id=class_id,
            mask=mask,
            confidence=confidence,
            data={CLASS_NAME_DATA_FIELD: class_name},
        )

    @classmethod
    def _from_florence_2_result(
        cls, result: dict[str, Any], **kwargs: Any
    ) -> Detections:
        """Build detections from a Florence-2 task payload.

        Florence-2 is the only VLM whose per-detection fields vary by task: labels are
        absent for region proposals and oriented boxes are present only for
        `<OCR_WITH_REGION>`, so `data` is assembled from whichever the task returned
        rather than from a fixed set of keys.

        Args:
            result: The task payload returned by the model.
            **kwargs: Parser arguments, already validated against
                `REQUIRED_ARGUMENTS` and `ALLOWED_ARGUMENTS`.

        Returns:
            The parsed :class:`~supervision.detection.core.Detections`, or an
            empty one carrying an empty `class_name` array when the task
            reported no boxes.
        """
        xyxy, labels, mask, xyxyxyxy = from_florence_2(result, **kwargs)
        xyxy = _sort_box_corners(xyxy)
        if len(xyxy) == 0:
            empty = cls.empty()
            empty.data = {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)}
            return empty

        data: _DetectionDataType = {}
        if labels is not None:
            data[CLASS_NAME_DATA_FIELD] = labels
        if xyxyxyxy is not None:
            data[ORIENTED_BOX_COORDINATES] = xyxyxyxy

        return cls(xyxy=xyxy, mask=mask, data=data)

    @classmethod
    def _from_moondream_result(
        cls, result: dict[str, Any], **kwargs: Any
    ) -> Detections:
        """Build detections from a Moondream payload.

        Moondream reports boxes only - no labels, scores, or masks - so the result
        carries `xyxy` and nothing else.

        Args:
            result: The JSON payload returned by the model.
            **kwargs: Parser arguments, already validated against
                `REQUIRED_ARGUMENTS` and `ALLOWED_ARGUMENTS`.

        Returns:
            The parsed :class:`~supervision.detection.core.Detections`, carrying
            boxes only.
        """
        xyxy = from_moondream(result, **kwargs)
        return cls(xyxy=_sort_box_corners(xyxy))

    @classmethod
    def _from_kosmos_2_result(
        cls, result: tuple[str, list[Any]], **kwargs: Any
    ) -> Detections:
        """Build detections from a Kosmos-2 grounding payload.

        Kosmos-2 is the only VLM whose result is a `(caption, entities)` tuple rather
        than a string or a mapping, so it gets its own construction site here.

        Args:
            result: The `(caption, entities)` pair returned by the model's
                post-processor.
            **kwargs: Parser arguments, already validated against
                `REQUIRED_ARGUMENTS` and `ALLOWED_ARGUMENTS`.

        Returns:
            The parsed :class:`~supervision.detection.core.Detections`, carrying
            boxes and labels.
        """
        xyxy, class_id, class_name = from_kosmos_2(result, **kwargs)
        return cls(
            xyxy=_sort_box_corners(xyxy),
            class_id=class_id,
            data={CLASS_NAME_DATA_FIELD: class_name},
        )

    @classmethod
    def from_easyocr(cls, easyocr_results: list[Any]) -> Detections:
        """
        Create a Detections object from the
        [EasyOCR](https://github.com/JaidedAI/EasyOCR) result.

        Results are placed in the `data` field with the key `"class_name"`.
        When EasyOCR returns quadrilateral corners, the original corners are
        preserved in ``ORIENTED_BOX_COORDINATES``. Call EasyOCR with
        ``detail=1`` so bounding boxes are available; ``detail=0`` returns text
        strings only and cannot be converted into detections.

        Args:
            easyocr_results: The output Results instance from EasyOCR.

        Returns:
            A new Detections object.

        Example:
            ```python
            import supervision as sv
            import easyocr

            reader = easyocr.Reader(['en'])
            results = reader.readtext("<SOURCE_IMAGE_PATH>")
            detections = sv.Detections.from_easyocr(results)
            detected_text = detections["class_name"]
            ```
        """
        if len(easyocr_results) == 0:
            return cls.empty()

        if isinstance(easyocr_results[0], str):
            raise ValueError(
                "EasyOCR results produced with detail=0 do not include bounding "
                "boxes. Call reader.readtext(..., detail=1) instead."
            )

        bbox = np.array([result[0] for result in easyocr_results], dtype=np.float32)
        if bbox.ndim != 3 or bbox.shape[1:] != (4, 2):
            raise ValueError(
                "EasyOCR results must contain four corner points per detection."
            )
        xyxy = np.hstack((np.min(bbox, axis=1), np.max(bbox, axis=1)))
        confidence = np.array(
            [
                result[2] if len(result) > 2 and result[2] else 0
                for result in easyocr_results
            ]
        )
        ocr_text = np.array([result[1] for result in easyocr_results])

        data: _DetectionDataType = {
            CLASS_NAME_DATA_FIELD: ocr_text,
            ORIENTED_BOX_COORDINATES: bbox,
        }
        return cls(
            xyxy=xyxy.astype(np.float32),
            confidence=confidence.astype(np.float32),
            data=data,
        )

    @classmethod
    def from_ncnn(cls, ncnn_results: Any) -> Detections:
        """
        Creates a Detections instance from the
        [ncnn](https://github.com/Tencent/ncnn) inference result.
        Supports object detection models.

        Args:
            ncnn_results: The output Results instance from ncnn.

        Returns:
            A new Detections object.

        Example:
            ```python
            from supervision import _cv2 as cv2
            from ncnn.model_zoo import get_model
            import supervision as sv

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = get_model(
                "yolov8s",
                target_size=640,
                prob_threshold=0.5,
                nms_threshold=0.45,
                num_threads=4,
                use_gpu=True,
                )
            result = model(image)
            detections = sv.Detections.from_ncnn(result)
            ```
        """

        xywh, confidences, class_ids = [], [], []

        if len(ncnn_results) == 0:
            return cls.empty()

        for ncnn_result in ncnn_results:
            rect = ncnn_result.rect
            xywh.append(
                [
                    rect.x,
                    rect.y,
                    rect.w,
                    rect.h,
                ]
            )

            confidences.append(ncnn_result.prob)
            class_ids.append(ncnn_result.label)

        return cls(
            xyxy=xywh_to_xyxy(np.array(xywh, dtype=np.float32)),
            confidence=np.array(confidences, dtype=np.float32),
            class_id=np.array(class_ids, dtype=int),
        )

    @classmethod
    def from_key_points(cls, key_points: KeyPoints) -> Detections:
        """Create detections that keep the key points of each object in ``data``.

        Joints at ``[0, 0]`` or at a non-finite position are missing. The others
        move to the front of their row, so ``keypoints_xy``,
        ``keypoints_confidence``, ``keypoints_class_id``,
        ``keypoints_class_name`` and, when ``visible`` is set,
        ``keypoints_visible`` follow the layout Roboflow Workflows reads. The
        skeleton slot of each joint is in ``keypoints_class_id``; padding has the
        class name ``""``. A third coordinate is dropped. When there is no
        ``keypoint_confidence``, every present joint gets ``1.0``. A present joint
        gets its slot number as a string when ``keypoints_class_name`` is absent
        or its name is ``""`` or ``b""``.
        :meth:`~supervision.key_points.core.KeyPoints.from_detections` puts the
        joints back into their slots; a pose whose stored names follow the COCO
        order comes back with all 17 columns. Scores, names and other values stored
        for a missing joint are not kept.
        :meth:`~supervision.detection.core.Detections.merge` needs the same number
        of joints in every input.

        Joint-aligned ``keypoint_visibility`` and ``covariance`` entries move with
        the coordinates. The other entries of ``data`` are copied as they are, so a
        shared zero-dimensional entry stays zero-dimensional and
        :meth:`~supervision.detection.core.Detections.merge` rejects it. Entries
        stored under the ``keypoints_*`` names above are rebuilt from the key
        points and replace the ones in ``data``.

        Boxes stored in ``data["xyxy"]`` keep their dtype. Otherwise, boxes are
        computed from usable joints as in
        :meth:`~supervision.key_points.core.KeyPoints.as_detections`. An object
        without a usable joint keeps its row with the box ``[0, 0, 0, 0]``.
        Computed boxes use ``float32``. A coordinate just beyond its range can
        round to the nearest finite limit. If conversion overflows to infinity,
        construction raises ``ValueError``. Tiny coordinates can round to ``0``.
        ``confidence`` is ``detection_confidence``, else the mean
        ``keypoint_confidence``.

        Args:
            key_points: Key points to convert.

        Returns:
            The detections, one per skeleton, owning their arrays.

        Raises:
            ValueError: If ``data["keypoints_class_name"]`` or ``data["xyxy"]``
                does not match the shape of ``xy``, or a box is not finite.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> key_points = sv.KeyPoints(
            ...     xy=np.array([[[10, 20], [0, 0], [30, 40]]], dtype=np.float32)
            ... )
            >>> detections = sv.Detections.from_key_points(key_points)
            >>> detections.xyxy.tolist()
            [[10.0, 20.0, 30.0, 40.0]]
            >>> detections.data["keypoints_class_id"].tolist()
            [[0, 2, 0]]
            >>> detections.data["keypoints_class_name"].tolist()
            [['0', '2', '']]

            ```
        """
        data = _pack_keypoints(
            xy=key_points.xy,
            confidence=key_points.keypoint_confidence,
            visible=key_points.visible,
            data=key_points.data,
        )
        xyxy = data.pop(XYXY_DATA_FIELD, None)
        if xyxy is None:
            xyxy = _keypoint_boxes(key_points.xy[..., :2], key_points._usable_mask())

        confidence = None
        if key_points.detection_confidence is not None:
            confidence = key_points.detection_confidence.astype(np.float32)
        elif key_points.keypoint_confidence is not None:
            scores = key_points.keypoint_confidence
            # A skeleton without joint columns has no score to average.
            joint_count = max(scores.shape[1], 1)
            confidence = (scores.sum(axis=1) / joint_count).astype(np.float32)

        class_id = None
        if key_points.class_id is not None:
            class_id = key_points.class_id.copy()

        return cls(
            xyxy=np.asarray(xyxy),
            confidence=confidence,
            class_id=class_id,
            data=data,
        )

    @classmethod
    def empty(cls) -> Detections:
        """Create an empty Detections object with no bounding boxes, confidences, or
        class IDs.

        Returns:
            An empty Detections object.

        Example:
            ```pycon
            >>> from supervision import Detections
            >>> empty_detections = Detections.empty()
            >>> empty_detections.xyxy.shape
            (0, 4)

            ```
        """
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.array([], dtype=np.float32),
            class_id=np.array([], dtype=int),
        )

    def is_empty(self) -> bool:
        """Check whether the :class:`~supervision.detection.core.Detections` object has
        zero bounding boxes.

        Returns:
            `True` if there are no detections, `False` otherwise.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[10, 20, 110, 120]]),
            ...     class_id=np.array([1]),
            ...     tracker_id=np.array([1]),
            ... )
            >>> filtered = detections[detections.class_id == 99]
            >>> filtered.is_empty()
            True

            ```
        """
        return len(self.xyxy) == 0

    def complement(self, resolution_wh: tuple[int, int]) -> Detections:
        """Return one detection that covers everything these detections do not.

        Annotate the result to act on the negative space of a frame, for example to
        dim or tint the background with
        :class:`~supervision.annotators.core.MaskAnnotator`.

        The covered region is the union of the segmentation masks when
        :attr:`~supervision.detection.core.Detections.mask` is set, otherwise of the
        oriented boxes in ``data[ORIENTED_BOX_COORDINATES]``, otherwise of the boxes
        in :attr:`~supervision.detection.core.Detections.xyxy`. Oriented boxes
        accept four ordered coordinate pairs as ``(N, 4, 2)`` or flat ``(N, 8)``.

        Args:
            resolution_wh: Frame width and height in pixels. Pass the size of the
                image you annotate; masks of another size are cropped or zero-padded
                to it.

        Returns:
            A :class:`~supervision.detection.core.Detections` with exactly one row.
                Its `mask`, of shape `(1, height, width)`, marks the uncovered
                pixels and its `xyxy` spans the whole frame. `class_id` is `0`, so
                annotators that color by class work on it, and `metadata` is copied.
                `confidence`, `tracker_id` and `data` are not set. Empty detections
                give a mask of the whole frame.

        Raises:
            ValueError: If `resolution_wh` is not a pair of positive integers.
            ValueError: If non-empty detections have a dense mask whose shape
                is not `(N, H, W)`, where `N` is the number of detections.
            ValueError: If non-empty detections without masks use oriented boxes
                whose corners have neither shape `(N, 4, 2)` nor `(N, 8)`.

        Examples:
            ```pycon
            >>> import supervision as sv
            >>> detections = sv.Detections(xyxy=np.array([[1, 1, 3, 3]]))
            >>> outside = detections.complement(resolution_wh=(4, 4))
            >>> print(outside.mask[0].astype(int))
            [[1 1 1 1]
             [1 0 0 1]
             [1 0 0 1]
             [1 1 1 1]]
            >>> print(outside.xyxy)
            [[0. 0. 4. 4.]]

            ```
        """
        width, height = _validate_resolution(resolution_wh)
        # PolygonZone also rasterizes oriented boxes using the same accepted layouts.
        if len(self) and self.mask is None and ORIENTED_BOX_COORDINATES in self.data:
            covered = _polygons_union_mask(
                polygons=_oriented_box_corners(self), resolution_wh=(width, height)
            )
        else:
            covered = _detections_to_union_mask(self, (width, height))
        return self.__class__(
            xyxy=np.array([[0, 0, width, height]], dtype=np.float32),
            mask=~covered[np.newaxis],
            class_id=np.array([0], dtype=int),
            metadata=dict(self.metadata),
        )

    @classmethod
    def merge(cls, detections_list: list[Detections]) -> Detections:
        """Merge a list of Detections objects into a single Detections object.

        This method takes a list of Detections objects and combines their
        respective fields (`xyxy`, `mask`, `confidence`, `class_id`, and `tracker_id`)
        into a single Detections object.

        For example, if merging Detections with 3 and 4 detected objects, this method
        will return a Detections with 7 objects (7 entries in `xyxy`, `mask`, etc).

        !!! Note

            When merging, empty :class:`~supervision.detection.core.Detections`
            objects are ignored.

        !!! Note

            **Mask merge policy** — the output mask type follows these rules:

            * All inputs carry
              :class:`~supervision.detection.shapes.compact_mask.CompactMask` → result
              mask is :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
            * Mixed dense `ndarray` +
              :class:`~supervision.detection.shapes.compact_mask.CompactMask` inputs →
              result is :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
              Compact crops for dense masks follow each mask's foreground bounds and
              preserve every true pixel, including those outside `xyxy`. No full
              `(N, H, W)` stack is allocated.
            * All inputs carry dense `ndarray` → result is `ndarray` (backward
              compatible).
            * :meth:`~supervision.detection.core.Detections.with_nms` preserves
              compact masks by selecting detections.
              :meth:`~supervision.detection.core.Detections.with_nmm` preserves
              compact masks by taking their union within each merge group.

        Args:
            detections_list: A list of Detections objects to merge.

        Returns:
            A single Detections object containing the merged data from the input list.

        Raises:
            ValueError: If some :class:`~supervision.detection.core.Detections`
                have a `mask` and others do not.
            ValueError: If
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`
                inputs have different `image_shape` values.
            ValueError: If a dense mask `(H, W)` shape differs from the
                :class:`~supervision.detection.shapes.compact_mask.CompactMask`
                `image_shape` when mixing mask types.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections_1 = sv.Detections(
            ...     xyxy=np.array([[15, 15, 100, 100], [200, 200, 300, 300]]),
            ...     class_id=np.array([1, 2]),
            ...     data={'feature_vector': np.array([0.1, 0.2])}
            ... )
            >>> detections_2 = sv.Detections(
            ...     xyxy=np.array([[30, 30, 120, 120]]),
            ...     class_id=np.array([1]),
            ...     data={'feature_vector': np.array([0.3])}
            ... )
            >>> merged_detections = sv.Detections.merge([detections_1, detections_2])
            >>> merged_detections.xyxy
            array([[ 15,  15, 100, 100],
                   [200, 200, 300, 300],
                   [ 30,  30, 120, 120]])
            >>> merged_detections.class_id
            array([1, 2, 1])
            >>> merged_detections.data['feature_vector']
            array([0.1, 0.2, 0.3])

            ```

        Compact mask merge example:

            ```pycon
            >>> import supervision as sv
            >>> H, W = 720, 1280
            >>> masks_a = np.zeros((2, H, W), dtype=bool)
            >>> masks_a[0, 100:200, 100:300] = True
            >>> xyxy_a = np.array([[100., 100., 299., 199.], [400., 300., 600., 500.]])
            >>> cm_a = CompactMask.from_dense(masks_a, xyxy_a, image_shape=(H, W))
            >>> det_compact = sv.Detections(
            ...     xyxy=xyxy_a, mask=cm_a, class_id=np.array([0, 1])
            ... )
            >>> masks_b = np.zeros((1, H, W), dtype=bool)
            >>> masks_b[0, 50:100, 50:150] = True
            >>> xyxy_b = np.array([[50., 50., 149., 99.]])
            >>> det_dense = sv.Detections(
            ...     xyxy=xyxy_b, mask=masks_b, class_id=np.array([2])
            ... )
            >>> # Dense mask is converted to CompactMask; no (N, H, W) stack allocated.
            >>> merged = sv.Detections.merge([det_compact, det_dense])
            >>> isinstance(merged.mask, CompactMask)
            True
            >>> len(merged)
            3

            ```
        """
        detections_list = [
            detections for detections in detections_list if not detections.is_empty()
        ]

        if len(detections_list) == 0:
            return Detections.empty()

        for detections in detections_list:
            _validate_detections_fields(
                xyxy=detections.xyxy,
                mask=detections.mask,
                confidence=detections.confidence,
                class_id=detections.class_id,
                tracker_id=detections.tracker_id,
                data=detections.data,
            )

        xyxy = np.vstack([d.xyxy for d in detections_list])

        def stack_mask_or_none() -> npt.NDArray[np.generic] | CompactMask | None:
            """Merge masks according to their input types, preserving foreground."""
            masks = [d.mask for d in detections_list]
            if all(m is None for m in masks):
                return None
            if any(m is None for m in masks):
                raise ValueError("All or none of the 'mask' fields must be None")
            if all(isinstance(m, CompactMask) for m in masks):
                return CompactMask.merge(cast(list[CompactMask], masks))
            if all(not isinstance(m, CompactMask) for m in masks):
                # All-dense: preserve backward-compatible dense stacking.
                dense_masks = [
                    _as_dense_masks(cast(npt.NDArray[Any], m)) for m in masks
                ]
                return cast(npt.NDArray[np.generic], np.vstack(dense_masks))
            # Mixed dense and CompactMask: convert dense masks to CompactMask to
            # avoid materialising a full (N, H, W) stack.
            compact_image_shapes = {
                m.image_shape for m in masks if isinstance(m, CompactMask)
            }
            if len(compact_image_shapes) != 1:
                raise ValueError(
                    "Cannot merge CompactMask objects with different image shapes: "
                    f"{sorted(compact_image_shapes)}"
                )
            image_shape: tuple[int, int] = next(iter(compact_image_shapes))
            compact_list: list[CompactMask] = []
            for m in masks:
                if isinstance(m, CompactMask):
                    compact_list.append(m)
                else:
                    dense = _as_dense_masks(cast(npt.NDArray[Any], m)).astype(
                        bool, copy=False
                    )
                    if dense.shape[1:] != image_shape:
                        raise ValueError(
                            f"Dense mask shape {dense.shape[1:]} does not match "
                            f"CompactMask image_shape {image_shape}."
                        )
                    compact_list.append(
                        CompactMask._from_dense_tight(dense, image_shape)
                    )
            return CompactMask.merge(compact_list)

        def stack_or_none(name: str) -> npt.NDArray[np.generic] | None:
            return stack_optional([getattr(d, name) for d in detections_list], name)

        mask = cast(npt.NDArray[np.bool_] | CompactMask | None, stack_mask_or_none())
        confidence = cast(npt.NDArray[np.floating] | None, stack_or_none("confidence"))
        class_id = cast(npt.NDArray[np.integer] | None, stack_or_none("class_id"))
        tracker_id = cast(npt.NDArray[np.integer] | None, stack_or_none("tracker_id"))

        data = merge_data([d.data for d in detections_list])

        metadata_list = [detections.metadata for detections in detections_list]
        metadata = merge_metadata(metadata_list)

        return cls(
            xyxy=xyxy,
            mask=mask,
            confidence=confidence,
            class_id=class_id,
            tracker_id=tracker_id,
            data=data,
            metadata=metadata,
        )

    @overload
    @classmethod
    def fuse(
        cls,
        *detections: Detections,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: Sequence[float] | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        return_groups: Literal[False] = ...,
    ) -> Detections: ...

    @overload
    @classmethod
    def fuse(
        cls,
        *detections: Detections,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: Sequence[float] | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        return_groups: Literal[True],
    ) -> tuple[Detections, list[list[int]]]: ...

    @overload
    @classmethod
    def fuse(
        cls,
        *detections: Detections,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: Sequence[float] | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        return_groups: bool,
    ) -> Detections | tuple[Detections, list[list[int]]]: ...

    @classmethod
    def fuse(
        cls,
        *detections: Detections,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
        box_weights: FusionBoxWeights | str = FusionBoxWeights.CONFIDENCE,
        source_weights: Sequence[float] | None = None,
        can_seed: npt.ArrayLike | None = None,
        return_groups: bool = False,
    ) -> Detections | tuple[Detections, list[list[int]]]:
        """
        Fuse the detections of several models or passes with Weighted Box Fusion.

        Each positional argument is one source, such as one model or one test-time
        augmentation pass. The inputs are concatenated, each detection is labelled
        with the position of its input, and the result is
        :meth:`~supervision.detection.core.Detections.with_fusion` with
        `num_models` equal to the number of inputs. A cluster holds at most one
        detection per input, and an input that found nothing, even an empty one,
        still counts as a source that missed the object, which lowers the fused
        confidence. To fuse a list, unpack it: `Detections.fuse(*detections_list)`.

        Unlike :meth:`~supervision.detection.core.Detections.merge`, `fuse` keeps
        only the fields that every nonempty input has and drops the others: if some
        input has no mask, `tracker_id`, `class_id` or `confidence`, that field is
        dropped from all of them. Only `data` keys present in every nonempty input
        are kept. Compatible list and array values are combined as arrays; ragged
        lists remain lists. Oriented corners use the first nonempty input's layout.
        When dense and
        compact masks are mixed, the output uses compact masks without discarding
        foreground. Collection metadata is retained only when every nonempty input
        has the same value for the key. Fusion requires `confidence` and, unless
        `class_agnostic=True`, `class_id`.

        For nonempty inputs, `class_id` can widen the dtype of fused `xyxy` and
        `confidence` in class-aware fusion. This is deprecated in `0.34.0`. From
        `0.37.0`, only `xyxy` and `confidence` determine the dtype, with a minimum
        of `float32`. See :meth:`~supervision.detection.core.Detections.with_fusion`.

        When every input is empty, only fields and `data` keys present in all
        inputs survive, and metadata values must also agree across all inputs.
        The result copies those fields from the first input, preserving its dtypes,
        mask type and shape, `data` containers and corner layout. Each retained
        `data` or `metadata` value is deep-copied when possible. If that fails,
        a shallow copy shares nested objects. If both copies fail, the value
        itself is shared by reference.

        Args:
            *detections: The detections of each source, at least one.
            threshold: Overlap a detection must strictly exceed to join a cluster.
                Keyword-only, like every argument after `*detections`.
            class_agnostic: Whether to fuse detections of different classes together.
            overlap_metric: Metric used to measure overlap in the selected geometry.
            overlap_on: Geometry to measure overlap on; see
                :meth:`~supervision.detection.core.Detections.with_fusion`.
            box_weights: Member weighting, `"confidence"` or `"uniform"`.
            source_weights: One positive finite weight per input, in the order of
                the positional arguments, or `None`; see
                :meth:`~supervision.detection.core.Detections.with_fusion`.
            can_seed: One Boolean per detection across all inputs in argument
                order, or `None` to let every detection seed. See
                :meth:`~supervision.detection.core.Detections.with_fusion`.
            return_groups: Whether to also return the input rows behind each fused
                detection, numbered across all inputs in argument order. See
                :meth:`~supervision.detection.core.Detections.with_fusion`.

        Returns:
            One fused detection per cluster, ordered by descending confidence. With
                `return_groups=True`, a tuple of those detections and their groups.

        Raises:
            TypeError: If an argument is not a `Detections`, for example a list that
                was not unpacked.
            ValueError: If no detections are given, or in the cases that
                :meth:`~supervision.detection.core.Detections.with_fusion` lists.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> model_a = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]], dtype=float),
            ...     confidence=np.array([0.9]),
            ...     class_id=np.array([0]),
            ... )
            >>> model_b = sv.Detections(
            ...     xyxy=np.array([[1, 1, 11, 11], [50, 50, 60, 60]], dtype=float),
            ...     confidence=np.array([0.8, 0.7]),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> fused = sv.Detections.fuse(model_a, model_b)
            >>> fused.confidence.round(2).tolist()
            [0.85, 0.35]
            >>> fused = sv.Detections.fuse(*[model_a, model_b], threshold=0.6)
            >>> fused.confidence.round(2).tolist()
            [0.85, 0.35]
            >>> fused, groups = sv.Detections.fuse(model_a, model_b, return_groups=True)
            >>> groups
            [[0, 1], [2]]

            ```
        """
        if len(detections) == 0:
            raise ValueError("fuse needs at least one Detections object.")
        for position, item in enumerate(detections):
            if not isinstance(item, Detections):
                raise TypeError(
                    "fuse takes Detections objects as positional arguments, got "
                    f"{type(item).__name__} at position {position}. To fuse a list, "
                    "unpack it with `Detections.fuse(*detections_list)`."
                )
        lengths = np.array([len(item) for item in detections])
        sources = np.repeat(np.arange(len(detections)), lengths)

        nonempty = [item for item in detections if len(item)]
        # With no rows anywhere, the empty inputs themselves set the shared schema.
        contributors = nonempty or list(detections)
        keep_mask = all(item.mask is not None for item in contributors)
        keep_confidence = all(d.confidence is not None for d in contributors)
        keep_class_id = all(d.class_id is not None for d in contributors)
        keep_tracker_id = all(d.tracker_id is not None for d in contributors)
        shared_keys = set.intersection(*(set(d.data) for d in contributors))
        array_keys = {
            key
            for key in shared_keys
            if any(isinstance(d.data[key], np.ndarray) for d in contributors)
        }
        oriented_shape = None
        # Empty corners may have any shape, so only rows give a layout to follow.
        if nonempty and ORIENTED_BOX_COORDINATES in shared_keys:
            oriented_shape = np.asarray(
                nonempty[0].data[ORIENTED_BOX_COORDINATES]
            ).shape[1:]
        metadata, _ = merge_metadata_lenient([d.metadata for d in contributors])
        aligned = []
        for item in contributors:
            aligned_detections = copy(item)
            if not keep_mask:
                aligned_detections.mask = None
            if not keep_confidence:
                aligned_detections.confidence = None
            if not keep_class_id:
                aligned_detections.class_id = None
            if not keep_tracker_id:
                aligned_detections.tracker_id = None
            aligned_detections.data = {}
            for key, value in item.data.items():
                if key not in shared_keys:
                    continue
                if nonempty and key in array_keys:
                    # Ragged lists must reach merge_data without forced conversion.
                    value = as_array_unless_ragged(value)
                aligned_detections.data[key] = value
            if oriented_shape is not None:
                corners = np.asarray(item.data[ORIENTED_BOX_COORDINATES])
                if corners.shape[1:] not in ((8,), (4, 2)):
                    raise ValueError(
                        "Oriented box coordinates must have shape (N, 8) or (N, 4, 2)."
                    )
                aligned_detections.data[ORIENTED_BOX_COORDINATES] = corners.reshape(
                    len(item), *oriented_shape
                )
            aligned_detections.metadata = metadata
            aligned.append(aligned_detections)
        # Keep the original call binding for subclasses with legacy overrides.
        options: dict[str, Any] = {}
        if can_seed is not None:
            options["can_seed"] = can_seed
        if return_groups:
            options["return_groups"] = True
        if nonempty:
            merged = cls.merge(aligned)
        else:
            # `merge` would drop the fields of empty inputs. Copy only the retained
            # fields of the first one into a plain `Detections`, as `merge` returns,
            # so legacy overrides still bind and subclass attributes are not copied.
            first = aligned[0]
            xyxy, mask, confidence, class_id, tracker_id = deepcopy(
                (
                    first.xyxy,
                    first.mask,
                    first.confidence,
                    first.class_id,
                    first.tracker_id,
                )
            )
            # Values of unknown type are copied one by one, and shared when they
            # cannot be copied, so one uncopyable value never fails the call.
            merged = Detections(
                xyxy=xyxy,
                mask=mask,
                confidence=confidence,
                class_id=class_id,
                tracker_id=tracker_id,
                data={key: copy_or_share(value) for key, value in first.data.items()},
                metadata={
                    key: copy_or_share(value) for key, value in first.metadata.items()
                },
            )
        result: Detections | tuple[Detections, list[list[int]]] = merged.with_fusion(
            threshold,
            class_agnostic,
            overlap_metric,
            overlap_on,
            len(detections),
            sources,
            box_weights,
            source_weights,
            **options,
        )
        return result

    def get_anchors_coordinates(self, anchor: Position) -> npt.NDArray[np.generic]:
        """Compute anchor-point coordinates for each detection.

        The anchor can be any position in the
        :class:`~supervision.geometry.core.Position` enum, such as
        `CENTER`, `CENTER_LEFT`, `BOTTOM_RIGHT`, etc.

        Selection order:

        1. If ``data[ORIENTED_BOX_COORDINATES]`` is set and ``anchor`` is not
           ``Position.CENTER_OF_MASS``, the anchor is computed by bilinear
           interpolation of the four quadrilateral corners. List the corners
           consecutively, clockwise or counterclockwise, starting at any vertex.
           Corner anchors are vertices, side anchors are edge midpoints, and
           ``CENTER`` is the mean of the four vertices. These anchors lie on or
           inside any convex quadrilateral, including a rotated rectangle.
        2. If ``anchor`` is ``Position.CENTER_OF_MASS``, the detection mask
           centroid is returned regardless of OBB data presence. A detection
           whose mask has no pixels has no centroid, so it is anchored at the
           center of its ``xyxy`` box instead of the frame's top-left corner.
           Across frames, that anchor can differ from the centroid the same
           object has when its mask is not empty.
           An empty batch returns no anchors, with or without a mask.
        3. Otherwise, the anchor is derived from the axis-aligned envelope
           (``xyxy``).

        Args:
            anchor: Anchor position to compute. Supported positions are
                defined in the :class:`~supervision.geometry.core.Position` enum.

        Returns:
            Array of shape `(n, 2)` where each row is the `[x, y]` anchor
            coordinate for the corresponding detection. Quadrilateral anchors
            use `float64`. For `xyxy` boxes, anchors that average two corners
            of an integer box, such as `Position.CENTER`, are
            returned as `float64`; a corner sum beyond `2**53` is rounded
            once to the nearest `float64`. Anchors that are corners keep the
            integer dtype of `xyxy`, and floating-point boxes keep their own
            dtype. For `CENTER_OF_MASS`, a batch containing an empty mask
            returns floating-point coordinates so its box center is preserved.

        Raises:
            ValueError: If the provided `anchor` is not supported.
            ValueError: If `anchor` is ``Position.CENTER_OF_MASS`` and a non-empty
                batch has no mask.

        Examples:
            Axis-aligned detection:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0.0, 0.0, 10.0, 4.0]])
            ... )
            >>> detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            array([[5., 4.]])

            ```

            For this trapezoid, the bottom edge runs from `(4, 4)` to `(8, 4)`,
            so its midpoint is `(6, 4)`.

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> from supervision.config import ORIENTED_BOX_COORDINATES
            >>> corners = np.array(
            ...     [[[0.0, 0.0], [10.0, 0.0], [8.0, 4.0], [4.0, 4.0]]]
            ... )
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0.0, 0.0, 10.0, 4.0]]),
            ...     data={ORIENTED_BOX_COORDINATES: corners},
            ... )
            >>> detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            array([[6., 4.]])

            ```
        """
        if ORIENTED_BOX_COORDINATES in self.data and anchor != Position.CENTER_OF_MASS:
            return cast(
                npt.NDArray[np.generic],
                _oriented_box_anchors(
                    np.asarray(self.data[ORIENTED_BOX_COORDINATES]), anchor
                ),
            )

        xyxy = self.xyxy

        def coordinates(
            x: npt.NDArray[np.number], y: npt.NDArray[np.number]
        ) -> npt.NDArray[np.generic]:
            """Combine x and y coordinate arrays into anchor points."""
            return cast(npt.NDArray[np.generic], np.array([x, y]).transpose())

        if anchor == Position.CENTER:
            return coordinates(
                _box_midpoint(xyxy[:, 0], xyxy[:, 2]),
                _box_midpoint(xyxy[:, 1], xyxy[:, 3]),
            )
        elif anchor == Position.CENTER_OF_MASS:
            if self.mask is None:
                # `from_inference` and `from_ultralytics` return an empty batch without
                # a mask when a model finds nothing. It has no anchors to compute.
                if len(self) == 0:
                    return np.empty((0, 2), dtype=np.int_)
                raise ValueError(
                    "Cannot use `Position.CENTER_OF_MASS` without a detection mask."
                )
            centroids = calculate_masks_centroids(masks=self.mask)
            # An empty mask has no centroid and the helper reports (0, 0), which is
            # the frame's top-left corner. Anchor those detections at their box
            # center instead, without truncating fractions or overflowing integers.
            is_empty_mask = self.area == 0
            if np.any(is_empty_mask):
                box_centers = coordinates(
                    _box_midpoint(xyxy[:, 0], xyxy[:, 2]),
                    _box_midpoint(xyxy[:, 1], xyxy[:, 3]),
                )
                centroids = np.where(
                    is_empty_mask[:, np.newaxis], box_centers, centroids
                )
            return centroids
        elif anchor == Position.CENTER_LEFT:
            return coordinates(xyxy[:, 0], _box_midpoint(xyxy[:, 1], xyxy[:, 3]))
        elif anchor == Position.CENTER_RIGHT:
            return coordinates(xyxy[:, 2], _box_midpoint(xyxy[:, 1], xyxy[:, 3]))
        elif anchor == Position.BOTTOM_CENTER:
            return coordinates(_box_midpoint(xyxy[:, 0], xyxy[:, 2]), xyxy[:, 3])
        elif anchor == Position.BOTTOM_LEFT:
            return coordinates(xyxy[:, 0], xyxy[:, 3])
        elif anchor == Position.BOTTOM_RIGHT:
            return coordinates(xyxy[:, 2], xyxy[:, 3])
        elif anchor == Position.TOP_CENTER:
            return coordinates(_box_midpoint(xyxy[:, 0], xyxy[:, 2]), xyxy[:, 1])
        elif anchor == Position.TOP_LEFT:
            return coordinates(xyxy[:, 0], xyxy[:, 1])
        elif anchor == Position.TOP_RIGHT:
            return coordinates(xyxy[:, 2], xyxy[:, 1])

        raise ValueError(f"{anchor} is not supported.")

    def get_data(self, key: str) -> _DetectionDataValueType | None:
        """Get a value from the detection data dictionary.

        Args:
            key: Data field name.

        Returns:
            The stored data value, or `None` when the key is absent.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision import Detections
            >>> detections = Detections(
            ...     xyxy=np.array([[0, 0, 1, 1]]),
            ...     data={"class_name": np.array(["cat"])},
            ... )
            >>> detections.get_data("class_name").tolist()
            ['cat']

            ```
        """
        return self.data.get(key)

    def select(
        self,
        index: int | np.integer[Any] | slice | list[int] | npt.NDArray[np.generic],
    ) -> Detections:
        """Get a subset of the Detections object.

        Args:
            index: Row index, indices, slice, or boolean mask selecting detections.

        Returns:
            A new :class:`~supervision.detection.core.Detections` instance
            containing the selected rows. Direct NumPy array fields and top-level
            arrays in `data` have independent storage, even for empty selections.
            Nested objects in `data` can still be shared. The `metadata` dictionary
            is shallow-copied, so its values are shared.

        A Python boolean `index` is deprecated in 0.34.0 and will raise
        `TypeError` in 0.37.0. Use an integer row index instead.

        Example:
            ```pycon
            >>> import numpy as np
            >>> from supervision import Detections
            >>> detections = Detections(xyxy=np.array([[0, 0, 1, 1], [1, 1, 2, 2]]))
            >>> detections.select([1]).xyxy.tolist()
            [[1, 1, 2, 2]]

            ```
        """
        selected = self._select_rows(index)
        # Warn only after the selection succeeded. `True` on a single row already
        # raises, so it needs no warning.
        # Only a boolean scalar warns; a boolean mask array is still supported.
        if isinstance(index, (bool, np.bool_)) and not (index and len(self) == 1):
            warn_deprecated(
                "Boolean scalar indexing on Detections is deprecated in 0.34.0 "
                "and will raise TypeError in 0.37.0. Use an integer row index instead."
            )
        return selected

    def _select_rows(
        self,
        index: int | np.integer[Any] | slice | list[int] | npt.NDArray[np.generic],
    ) -> Detections:
        """Select rows like :meth:`select`, without any deprecation warning."""
        mask: npt.NDArray[np.bool_] | CompactMask | None
        if len(self) == 0:
            if isinstance(self.mask, CompactMask):
                mask = self.mask[:0]
            elif self.mask is not None:
                mask = self.mask[:0].copy()
            else:
                mask = None
            data = {
                key: value.copy() if isinstance(value, np.ndarray) else list(value)
                for key, value in self.data.items()
            }
            return Detections(
                xyxy=self.xyxy.copy(),
                mask=mask,
                confidence=(
                    self.confidence.copy() if self.confidence is not None else None
                ),
                class_id=self.class_id.copy() if self.class_id is not None else None,
                tracker_id=(
                    self.tracker_id.copy() if self.tracker_id is not None else None
                ),
                data=data,
                metadata=dict(self.metadata),
            )
        # A 0-d integer array is a scalar index in NumPy, so it must keep the row
        # axis like an int; indexing with it directly would drop that axis.
        if _is_scalar_row_index(index):
            index = [int(index)]
        array_index = cast(
            slice | list[int] | npt.NDArray[np.integer | np.bool_], index
        )
        # Slice indexing returns a view in NumPy and needs `.copy()` to guarantee
        # independence from `self`; fancy/boolean indexing already returns a fresh
        # owning array, so skipping the extra `.copy()` halves peak memory.
        needs_copy = isinstance(array_index, slice)

        def _own(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
            """Return an owning copy when slicing, viewing, or forwarding 0-D data."""
            # Copy only when the result would otherwise share memory with `self`.
            return (
                arr.copy()
                # Slices are views, 0-D data is forwarded as-is, and a non-None `base`
                # means `arr` already views another buffer; only then is a copy needed.
                if (needs_copy or arr.ndim == 0 or arr.base is not None)
                else arr
            )

        data = get_data_item(self.data, array_index)
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                data[key] = _own(value)
            else:
                # Mixed merges store array rows inside a list. Indexing the list
                # copies the container but leaves those rows tied to the source.
                data[key] = [
                    row.copy() if isinstance(row, np.ndarray) else row for row in value
                ]
        # NumPy rejects a bad selector here, before `CompactMask` can warn about it.
        xyxy = _own(self.xyxy[array_index])
        if isinstance(self.mask, CompactMask):
            mask = self.mask[cast(Any, array_index)]
        elif self.mask is not None:
            mask = _own(self.mask[cast(Any, array_index)])
        else:
            mask = None
        return Detections(
            xyxy=xyxy,
            mask=mask,
            confidence=(
                _own(self.confidence[array_index])
                if self.confidence is not None
                else None
            ),
            class_id=(
                _own(self.class_id[array_index]) if self.class_id is not None else None
            ),
            tracker_id=(
                _own(self.tracker_id[array_index])
                if self.tracker_id is not None
                else None
            ),
            data=data,
            metadata=dict(self.metadata),
        )

    def __getitem__(
        self,
        index: int
        | np.integer[Any]
        | slice
        | list[int]
        | npt.NDArray[np.generic]
        | str,
    ) -> Detections | list[Any] | npt.NDArray[np.generic] | None:
        """Get a subset of the Detections object or access an item from its data field.

        When provided with an integer, slice, list of integers, or a numpy array, this
        method returns a new Detections object that represents a subset of the original
        detections. When provided with a string, it accesses the corresponding item in
        the data dictionary.

        Indexing with a Python boolean scalar is deprecated in 0.34.0 and will
        raise `TypeError` in 0.37.0. Use an integer row index instead.

        Args:
            index: The index, indices, or key to access a subset of the Detections
                or an item from the data.

        Returns:
            A subset of the Detections object or an item from the data field.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array(
            ...         [[10, 10, 50, 50], [60, 10, 180, 50], [10, 60, 50, 180]]
            ...     ),
            ...     confidence=np.array([0.9, 0.4, 0.7]),
            ...     class_id=np.array([0, 1, 0]),
            ...     data={'feature_vector': np.array([1.0, 2.0, 3.0])},
            ... )
            >>> detections[0].xyxy
            array([[10, 10, 50, 50]])
            >>> detections[0:2].xyxy
            array([[ 10,  10,  50,  50],
                   [ 60,  10, 180,  50]])
            >>> detections[[0, 2]].xyxy
            array([[ 10,  10,  50,  50],
                   [ 10,  60,  50, 180]])
            >>> detections[detections.class_id == 0].xyxy
            array([[ 10,  10,  50,  50],
                   [ 10,  60,  50, 180]])
            >>> detections[detections.confidence > 0.5].xyxy
            array([[ 10,  10,  50,  50],
                   [ 10,  60,  50, 180]])
            >>> detections['feature_vector']
            array([1., 2., 3.])

            ```
        """
        if isinstance(index, str):
            return self.get_data(index)
        return self.select(index)

    def __setitem__(self, key: str, value: npt.NDArray[np.generic] | list[Any]) -> None:
        """Set a value in the data dictionary of the Detections object.

        Args:
            key: The key in the data dictionary to set.
            value: The value to set for the key. A list is stored as an array,
                unless NumPy cannot build one array from it, as with polygons
                that have different vertex counts; such a list is stored as
                given, as the constructor stores it.

        Example:
            ```python
            from supervision import _cv2 as cv2
            import supervision as sv
            from ultralytics import YOLO

            image = cv2.imread("<SOURCE_IMAGE_PATH>")
            model = YOLO('yolov8s.pt')

            result = model(image)[0]
            detections = sv.Detections.from_ultralytics(result)

            detections['names'] = [
                 model.model.names[class_id]
                 for class_id
                 in detections.class_id
             ]
            ```

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[10, 10, 50, 50], [60, 10, 180, 50]]),
            ...     class_id=np.array([0, 1]),
            ... )
            >>> names = {0: 'person', 1: 'car'}
            >>> detections['names'] = [names[c] for c in detections.class_id]
            >>> detections['names']
            array(['person', 'car'], dtype='<U6')

            ```

        Raises:
            TypeError: If `value` is not a `np.ndarray` or `list`.
            ValueError: If `value` has a length or shape incompatible with
                the detection count.
        """
        set_data_item(self.data, key, value, len(self))

    @property
    def area(self) -> npt.NDArray[np.generic]:
        """Calculate the area of each detection in the set of object detections.

        Selection order:

        1. If ``mask`` is set, return the area of each mask.
        2. Else, if ``data[ORIENTED_BOX_COORDINATES]`` is set, return the area of
           the rotated body (shoelace formula on the four corners).
        3. Otherwise, return the axis-aligned box area
           (:meth:`~supervision.detection.core.Detections.box_area`).

        **OBB dispatch contract**: presence of ``data[ORIENTED_BOX_COORDINATES]``
        with shape ``(N, 4, 2)`` is the canonical signal that a detection carries
        oriented bounding box geometry. The same presence-of-key check governs
        :meth:`~supervision.detection.core.Detections.with_nms`,
        :meth:`~supervision.detection.core.Detections.with_nmm`, and this
        property — always store OBB corners
        under ``config.ORIENTED_BOX_COORDINATES`` with that shape.

        **Return dtype**: ``float64`` (OBB branch and integer AABB fallback),
        ``float32`` (float16 AABB fallback), other floating input dtype
        (floating AABB fallback), ``int64`` (mask branch).

        Returns:
            An array containing the area of each detection
                in the format of `(area_1, area_2, ..., area_n)`,
                where n is the number of detections.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> corners = np.array(
            ...     [[[0, 5], [5, 10], [10, 5], [5, 0]]], dtype=np.float32
            ... )
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            ...     class_id=np.array([0]),
            ...     data={"xyxyxyxy": corners},
            ... )
            >>> detections.area
            array([50.])

            Mask branch returns ``int64`` pixel counts:

            >>> mask = np.zeros((2, 10, 10), dtype=bool)
            >>> mask[0, :3, :3] = True   # 9 pixels
            >>> mask[1, :5, :5] = True   # 25 pixels
            >>> detections = sv.Detections(
            ...     xyxy=np.array(
            ...         [[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32
            ...     ),
            ...     mask=mask,
            ... )
            >>> detections.area
            array([ 9, 25])

            ```
        """
        return detection_area(self)

    @property
    def box_area(self) -> npt.NDArray[np.generic]:
        """Calculate the area of each bounding box in the set of object detections.

        Returns:
            An array of floats containing the area of each bounding
            box in the format of `(area_1, area_2, ..., area_n)`,
                where n is the number of detections. Integer coordinates
                produce ``float64``; ``float16`` coordinates produce ``float32``
                to avoid overflow and underflow. Other floating coordinates
                preserve their dtype.
        """
        xyxy = self.xyxy
        if np.issubdtype(xyxy.dtype, np.integer):
            # Subtract as Python integers first: converting corners to float64
            # would collapse adjacent 64-bit coordinates above 2**53, while
            # native integer subtraction can overflow across the dtype range.
            integer_coordinates = xyxy.astype(object)
            widths = integer_coordinates[:, 2] - integer_coordinates[:, 0]
            heights = integer_coordinates[:, 3] - integer_coordinates[:, 1]
            return np.asarray(widths, dtype=np.float64) * np.asarray(
                heights, dtype=np.float64
            )

        if np.issubdtype(xyxy.dtype, np.float16):
            xyxy = xyxy.astype(np.float32)
        widths = xyxy[:, 2] - xyxy[:, 0]
        heights = xyxy[:, 3] - xyxy[:, 1]
        return widths * heights

    @property
    def box_aspect_ratio(self) -> npt.NDArray[np.generic]:
        """Compute the aspect ratio (width divided by height) for each bounding box.

        Returns:
            Array containing one aspect ratio (width / height) per box.
                The shape is `(N,)` for a plain NumPy array with `N` boxes.
                Zero-height boxes with real coordinates return NaN. For float16
                and float32 coordinates, only boxes whose width, height or ratio
                overflows are recomputed in float64.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> xyxy = np.array([
            ...     [10, 10, 50, 50],
            ...     [60, 10, 180, 50],
            ...     [10, 60, 50, 180],
            ... ])
            >>> detections = sv.Detections(xyxy=xyxy)
            >>> detections.box_aspect_ratio
            array([1.        , 3.        , 0.33333333])
            >>> ar = detections.box_aspect_ratio
            >>> detections[(ar < 2.0) & (ar > 0.5)].xyxy
            array([[10, 10, 50, 50]])

            ```
        """
        xyxy = self.xyxy
        if np.issubdtype(xyxy.dtype, np.integer):
            # Subtract before converting to float64 to preserve narrow boxes at
            # large integer origins and differences spanning the dtype range.
            dtype = np.int64 if xyxy.dtype.itemsize < 8 else object
            integer_coordinates = xyxy.astype(dtype)
            widths: npt.NDArray[np.generic] = np.asarray(
                integer_coordinates[:, 2] - integer_coordinates[:, 0], dtype=np.float64
            )
            heights: npt.NDArray[np.generic] = np.asarray(
                integer_coordinates[:, 3] - integer_coordinates[:, 1], dtype=np.float64
            )
            return _divide_box_extents(widths, heights)

        if not np.issubdtype(xyxy.dtype, np.floating) or xyxy.dtype.itemsize >= 8:
            return _divide_box_extents(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1])

        # Keep native rounding for ordinary boxes, even in a batch with overflow.
        with np.errstate(over="ignore"):
            widths = xyxy[:, 2] - xyxy[:, 0]
            heights = xyxy[:, 3] - xyxy[:, 1]
            # An infinite height can hide overflow behind a finite zero ratio.
            overflow = np.isinf(np.asarray(widths)) | np.isinf(np.asarray(heights))
            # Skip these rows until both spans are finite to avoid inf / inf.
            np.asarray(heights)[overflow] = 0
            ratios = _divide_box_extents(widths, heights)

        ratio_values = np.asarray(ratios)
        overflow |= np.isinf(ratio_values)
        if overflow.any():
            # Column-preserving subclasses need one flag per box for row selection.
            boxes = np.asarray(xyxy)[overflow.ravel()].astype(np.float64)
            ratio_values[overflow] = _divide_box_extents(
                boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
            )
        return ratios

    def to_compact_masks(self) -> Detections:
        """Return a copy of this Detections with masks converted to CompactMask.

        The dense :attr:`~supervision.detection.core.Detections.mask` field
        (``NDArray[np.bool_]``) is converted to a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` without changing
        mask pixels. When :attr:`~supervision.detection.core.Detections.mask` is
        already a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` or is ``None``,
        the instance is returned unchanged.

        Each crop is bounded by the mask's foreground, preserving pixels
        outside the detector box and retaining their original image coordinates.
        Masks without foreground use a 1-by-1 background crop.

        Returns:
            A new :class:`~supervision.detection.core.Detections` instance with
            ``mask`` set to a
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`,
            or ``self``
            when conversion is not needed.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     mask=np.ones((1, 20, 20), dtype=bool),
            ... )
            >>> compact = detections.to_compact_masks()
            >>> type(compact.mask).__name__
            'CompactMask'
            >>> compact.mask.image_shape
            (20, 20)
            >>> np.array_equal(compact.mask.to_dense(), detections.mask)
            True

            ```
        """
        from supervision.detection.shapes.compact_mask import CompactMask

        if self.mask is None or isinstance(self.mask, CompactMask):
            return self
        image_shape = (int(self.mask.shape[1]), int(self.mask.shape[2]))
        new = self.__class__(
            xyxy=self.xyxy,
            mask=CompactMask._from_dense_tight(
                masks=self.mask,
                image_shape=image_shape,
            ),
            confidence=self.confidence,
            class_id=self.class_id,
            tracker_id=self.tracker_id,
            data=self.data,
            metadata=dict(self.metadata),
        )
        return new

    def _resolve_nms_categories(
        self, class_agnostic: bool, operation_name: str
    ) -> npt.NDArray[np.integer] | None:
        """Return class IDs for NMS/NMM/Soft-NMS or validate class-aware mode."""
        if class_agnostic:
            return None
        if self.class_id is None:
            raise ValueError(
                f"Detections class_id must be given for {operation_name} to be "
                f"executed. If you intended to perform class agnostic "
                f"{operation_name} set class_agnostic=True."
            )
        return self.class_id

    def _build_nms_predictions(
        self, class_agnostic: bool, operation_name: str
    ) -> npt.NDArray[np.floating]:
        """Stack xyxy + confidence (+ class_id) for NMS/NMM/Soft-NMS dispatch.

        Integer class IDs are stacked as their dense ranks, which the kernels compare
        exactly as they would the IDs, while the stacked dtype stays the one the IDs
        give. Callers must already have verified `self.confidence is not None`.
        """
        categories = self._resolve_nms_categories(class_agnostic, operation_name)
        confidence = cast(np.ndarray, self.confidence).reshape(-1, 1)
        if categories is None:
            return cast(
                npt.NDArray[np.floating],
                np.hstack((self.xyxy, confidence)),
            )
        predictions = np.hstack((self.xyxy, confidence, categories.reshape(-1, 1)))
        if np.issubdtype(categories.dtype, np.integer):
            # Float64 rounds 64-bit IDs above 2**53, so distinct classes could
            # compare equal. Ranks stay below the detection count and below the
            # distinct values of the ID dtype, so the stacked float holds them.
            predictions[:, -1] = np.unique(categories, return_inverse=True)[1]
        return cast(npt.NDArray[np.floating], predictions)

    @overload
    def with_nms(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        *,
        return_suppressed: Literal[False] = ...,
    ) -> Detections: ...

    @overload
    def with_nms(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        *,
        return_suppressed: Literal[True],
    ) -> tuple[Detections, Detections]: ...

    @overload
    def with_nms(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        *,
        return_suppressed: bool,
    ) -> Detections | tuple[Detections, Detections]: ...

    def with_nms(
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
        *,
        return_suppressed: bool = False,
    ) -> Detections | tuple[Detections, Detections]:
        """Performs non-max suppression on detection set.

        Dispatch order: (1) if mask data present, IoU mask is used; (2) else if
        oriented-box coordinates (``data[ORIENTED_BOX_COORDINATES]``) present,
        oriented-box IoU is used; (3) otherwise, axis-aligned box IoU is used.
        Pass `overlap_on` to choose the geometry explicitly.

        Args:
            threshold: The intersection-over-union threshold
                to use for non-maximum suppression. The lower the value the more
                restrictive the NMS becomes. Defaults to 0.5.
            class_agnostic: Whether to perform class-agnostic
                non-maximum suppression. If True, the class_id of each detection
                will be ignored. Defaults to False.
            overlap_metric: Metric used to compute the degree of
                overlap between pairs of masks or boxes (e.g., IoU, IoS).
            overlap_on: Geometry to measure overlap on: `"box"` uses the
                oriented box when `data["xyxyxyxy"]` is present and the
                axis-aligned box otherwise, ignoring masks (they are carried
                through); `"mask"` uses the masks. `None` (default) picks the
                richest geometry present: mask, then oriented box, then box.
            return_suppressed: If True, also return the detections removed by
                non-maximum suppression.

        Returns:
            The kept :class:`~supervision.detection.core.Detections` by default,
            or a `(kept, suppressed)` pair when `return_suppressed=True`.
            Both subsets preserve input order and per-detection data. Empty
            input returns itself by default or two empty subsets on request.

        Raises:
            ValueError: If nonempty detections have no `confidence`.
            ValueError: If nonempty detections have no `class_id` and
                `class_agnostic` is False.
            ValueError: If `overlap_on` is not a valid value, or is `"mask"`
                and nonempty detections have no mask.

        Warns:
            SupervisionWarnings: If any confidence score is NaN. Passing NaN
                scores is deprecated in `0.33.0` and will raise `ValueError`
                from `0.36.0`. Remove or replace NaN scores.
        """
        overlap_on = None if overlap_on is None else OverlapOn.from_value(overlap_on)

        if len(self) == 0:
            if return_suppressed:
                return self.select(slice(None)), self.select(slice(None))
            return self

        if self.confidence is None:
            raise ValueError(
                "Detections confidence must be given for NMS to be executed."
            )

        strategy = resolve_overlap_strategy(self, overlap_on)
        keep = strategy.nms_keep_mask(self, class_agnostic, threshold, overlap_metric)

        kept = self.select(keep)
        if return_suppressed:
            return kept, self.select(~keep)
        return kept

    def with_soft_nms(
        self,
        sigma: float = 0.5,
        class_agnostic: bool = False,
        score_threshold: float | None = None,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
    ) -> Detections:
        """Performs Gaussian Soft Non-Maximum Suppression on detection set.

        By default, overlap is measured on masks, then oriented boxes if present,
        then axis-aligned boxes. Pass `overlap_on` to choose the geometry explicitly.

        Unlike :meth:`~supervision.detection.core.Detections.with_nms`, which
        discards overlapping detections by default,
        Soft-NMS keeps every detection and instead rescales its confidence by
        `score *= exp(-overlap**2 / sigma)` for each same-category detection with
        positive overlap that is selected before it. Detections are selected one
        at a time by highest current score, so of two equal scores the one
        selected first decays the other. The selected `overlap_metric` supplies
        the overlap value and
        defaults to IoU. By default (`score_threshold=None`) nothing is dropped — the
        method only rescales confidence, despite the "suppression" name; pass
        `score_threshold` to additionally filter the decayed scores into a real
        subset, matching the default return type of
        :meth:`~supervision.detection.core.Detections.with_nms`.

        Args:
            sigma: Controls the strength of the confidence decay; must be
                greater than `0`. The lower the value the stronger the decay.
                No value of `sigma` reproduces
                :meth:`~supervision.detection.core.Detections.with_nms`'s hard cutoff —
                Soft-NMS never drops detections on its own.
            class_agnostic: Whether to perform class-agnostic Soft-NMS. If
                True, the class_id of each detection will be ignored.
                Defaults to False.
            score_threshold: If given, detections whose decayed confidence is
                at or below this value are dropped, producing a real subset
                (like :meth:`~supervision.detection.core.Detections.with_nms`). If
                `None` (default), all detections are
                kept, with their confidence rescaled in place on the returned
                copy.
            overlap_metric: Metric used to compute the degree of
                overlap between pairs of masks or boxes (e.g., IoU, IoS).
            overlap_on: Geometry to measure overlap on: `"box"` uses the
                oriented box when `data["xyxyxyxy"]` is present and the
                axis-aligned box otherwise, ignoring masks (they are carried
                through); `"mask"` uses the masks. `None` (default) picks the
                richest geometry present: mask, then oriented box, then box.

        Returns:
            A new Detections object with decayed confidence scores and,
                if `score_threshold` is given, filtered to a real subset.
                The original :class:`~supervision.detection.core.Detections`
                instance is never modified. Empty input is returned unchanged
                after validating the `overlap_on` value.

        Raises:
            ValueError: If `confidence` is None.
            ValueError: If `class_id` is None and class_agnostic is False.
            ValueError: If `sigma` is not greater than `0`.
            ValueError: If `overlap_on` is not a valid value, or is `"mask"`
                and nonempty detections have no mask.

        Warns:
            SupervisionWarnings: If any confidence score is NaN. Passing NaN
                scores is deprecated in `0.33.0` and will raise `ValueError`
                from `0.36.0`. Remove or replace NaN scores.

        Example:
            Two identical boxes show that Soft-NMS decays the lower score but
            keeps both detections by default. A score threshold removes the
            detection whose decayed score falls below it.

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.float32),
            ...     confidence=np.array([0.9, 0.8], dtype=np.float32),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> softened = detections.with_soft_nms(sigma=0.5)
            >>> len(softened), np.round(softened.confidence, 3).tolist()
            (2, [0.9, 0.108])
            >>> filtered = detections.with_soft_nms(sigma=0.5, score_threshold=0.2)
            >>> len(filtered), np.round(filtered.confidence, 3).tolist()
            (1, [0.9])

            ```
        """
        overlap_on = None if overlap_on is None else OverlapOn.from_value(overlap_on)

        if len(self) == 0:
            return self

        if self.confidence is None:
            raise ValueError(
                "Detections confidence must be given for Soft-NMS to be executed."
            )

        strategy = resolve_overlap_strategy(self, overlap_on)
        decayed_confidence = strategy.soft_nms_confidence(
            self, class_agnostic, sigma, overlap_metric
        )

        result = self.select(np.arange(len(self)))
        result.confidence = decayed_confidence

        if score_threshold is None:
            return result
        return result.select(decayed_confidence > score_threshold)

    def with_nmm(
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
    ) -> Detections:
        """
        Perform non-maximum merging on the current set of object detections.
        Dispatch order: (1) if mask data present, IoU mask is used; (2) else if
        oriented-box coordinates (``data[ORIENTED_BOX_COORDINATES]``) present,
        oriented-box IoU is used; (3) otherwise, axis-aligned box IoU is used.
        Pass `overlap_on` to choose the geometry explicitly.

        Merged axis-aligned boxes use the common dtype of their coordinates.
        Integer dtypes are retained and floating dtypes widen to at least
        float32. Other dtypes produce float32 unions. Singleton groups are
        unchanged before stacking; the final array follows NumPy's common dtype
        promotion, which can round integer coordinates when promoted to float.

        Compact masks stay compact as inputs and outputs, and no full-image mask
        stack is allocated for merging. Matching decodes the mask crops it
        compares and keeps up to 16 Mi pixels of them between rounds. It holds
        the union of a group on a dense canvas over the crop boxes of its
        members; a group whose box grows past 16 Mi pixels is matched on
        encoded masks instead. The final union of a group may allocate another
        bbox-local dense canvas of up to 16 Mi pixels.

        Args:
            threshold: The intersection-over-union threshold
                to use for non-maximum merging. Defaults to 0.5.
            class_agnostic: Whether to perform class-agnostic
                non-maximum merging. If True, the class_id of each detection
                will be ignored. Defaults to False.
            overlap_metric: Metric used to compute the degree of
                overlap between pairs of masks or boxes (e.g., IoU, IoS).
            overlap_on: Geometry to measure overlap on: `"box"` uses the
                oriented box when `data["xyxyxyxy"]` is present and the
                axis-aligned box otherwise, ignoring masks for overlap (the
                masks of a merge group are still unioned except for native
                Inference OBBs, as described in the note below). `"mask"` uses
                the masks. `None` (default) picks the richest geometry present:
                mask, then oriented box, then box.

        Returns:
            A new Detections object containing the subset of detections
                after non-maximum merging. Empty input is returned unchanged
                after validating the `overlap_on` value.

        Note:
            For detections carrying oriented bounding box data
            (``data[ORIENTED_BOX_COORDINATES]``), each merge group's output OBB
            is the tightest rectangle at the winner's orientation enclosing all
            corners contributed by every detection in the group. The winner is
            the highest-confidence detection in the group. The output corners
            keep the winner's layout: `(N, 4, 2)` or flat `(N, 8)`. The
            axis-aligned ``xyxy`` field is updated to the tight bounding box of
            that rect.
            For zero-rotation OBBs this equals the axis-aligned union exactly;
            for rotated OBBs the merged rect inherits the winner's rotation angle.
            Groups of size 1 keep the original OBB unchanged.
            Native Inference OBBs (`data["native_obb"]`) instead retain the exact
            highest-confidence contributor, including its ordered geometry,
            front, mask, confidence and identity. Equal-confidence ties keep one
            tied contributor unchanged; which one is not guaranteed. Opposite
            fronts can localize the same footprint; this policy
            selects one observed front and does not assert directional agreement.
            Conflicting class heading capabilities are rejected.

        Raises:
            ValueError: If `confidence` is None.
            ValueError: If `class_id` is None and class_agnostic is False.
            ValueError: If `overlap_on` is not a valid value, or is `"mask"`
                and nonempty detections have no mask.
            ValueError: If oriented boxes have a shape other than `(N, 4, 2)`
                or `(N, 8)` when used for overlap or merged in an ordinary group.
            ValueError: If a merge group of two or more overlapping detections
                contains native Inference OBB rows (`data["native_obb"]`) and
                mixes them with ordinary rows, lacks `data["xyxyxyxy"]` or
                `data["heading"]`, has no `class_id` (required for native groups
                even when `class_agnostic=True`), or gives one `class_id`
                conflicting heading capabilities.

        Warns:
            SupervisionWarnings: If any confidence score is NaN. Passing NaN
                scores is deprecated in `0.33.0` and will raise `ValueError`
                from `0.36.0`. Remove or replace NaN scores.

        ![non-max-merging](https://media.roboflow.com/supervision-docs/non-max-merging.png){ align=center width="800" }
        """  # noqa: E501 // docs
        overlap_on = None if overlap_on is None else OverlapOn.from_value(overlap_on)

        if len(self) == 0:
            return self

        if self.confidence is None:
            raise ValueError(
                "Detections confidence must be given for NMM to be executed."
            )

        strategy = resolve_overlap_strategy(self, overlap_on)
        merge_groups = strategy.nmm_groups(
            self, class_agnostic, threshold, overlap_metric
        )

        # Fast path: assemble merged rows from selections when every column is plain.
        if (
            # Base class with no mask or a row-mergeable one: subclasses and other
            # mask layouts take the per-group path.
            type(self) is Detections
            and _has_row_mergeable_mask(self.mask)
            # Plain containers, no oriented boxes; the row path is axis-aligned only.
            and type(self.metadata) is dict
            and type(self.data) is dict
            and ORIENTED_BOX_COORDINATES not in self.data
            and NATIVE_OBB_DATA_FIELD not in self.data
            # Float box and score arrays keep the dtypes the per-group merge returns.
            and type(self.xyxy) is np.ndarray
            and type(self.confidence) is np.ndarray
            and self.xyxy.dtype in (np.float32, np.float64)
            and self.confidence.dtype in (np.float32, np.float64)
            # Id arrays, if any, in native byte order; row selection copies them as is.
            and all(
                type(a) is np.ndarray and a.dtype.isnative
                for a in (self.class_id, self.tracker_id)
                if a is not None
            )
            # Row-selectable data: lists, or non-scalar native-byte-order arrays.
            and all(
                type(a) is list
                or (type(a) is np.ndarray and a.ndim > 0 and a.dtype.isnative)
                for a in self.data.values()
            )
            # Full scans, run last: first member matches argmax only for finite scores;
            # non-finite boxes would poison the area weights.
            and np.isfinite(self.confidence).all()
            and np.isfinite(self.xyxy).all()
            # No groups leaves the empty result to the per-group path.
            and merge_groups
        ):
            return _merge_box_rows(self, merge_groups)

        result: list[Detections] = []
        for merge_group in merge_groups:
            group = [self.select(i) for i in merge_group]
            result.append(_merge_detection_group(group))

        return Detections.merge(result)

    @overload
    def with_fusion(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        num_models: int | None = ...,
        sources: npt.ArrayLike | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: npt.ArrayLike | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        *,
        return_groups: Literal[False] = ...,
    ) -> Detections: ...

    @overload
    def with_fusion(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        num_models: int | None = ...,
        sources: npt.ArrayLike | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: npt.ArrayLike | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        *,
        return_groups: Literal[True],
    ) -> tuple[Detections, list[list[int]]]: ...

    @overload
    def with_fusion(
        self,
        threshold: float = ...,
        class_agnostic: bool = ...,
        overlap_metric: OverlapMetric | str = ...,
        overlap_on: OverlapOn | str | None = ...,
        num_models: int | None = ...,
        sources: npt.ArrayLike | None = ...,
        box_weights: FusionBoxWeights | str = ...,
        source_weights: npt.ArrayLike | None = ...,
        can_seed: npt.ArrayLike | None = ...,
        *,
        return_groups: bool,
    ) -> Detections | tuple[Detections, list[list[int]]]: ...

    def with_fusion(
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
        num_models: int | None = None,
        sources: npt.ArrayLike | None = None,
        box_weights: FusionBoxWeights | str = FusionBoxWeights.CONFIDENCE,
        source_weights: npt.ArrayLike | None = None,
        can_seed: npt.ArrayLike | None = None,
        *,
        return_groups: bool = False,
    ) -> Detections | tuple[Detections, list[list[int]]]:
        """
        Fuse overlapping detections with Weighted Box Fusion (WBF).

        Unlike :meth:`~supervision.detection.core.Detections.with_nms`, which
        discards overlapping detections by default, and
        :meth:`~supervision.detection.core.Detections.with_nmm`, which unions
        their boxes (for native oriented boxes it keeps the highest-confidence
        observed box instead), WBF replaces each cluster of
        overlapping detections with one detection whose box is the
        confidence-weighted average of the cluster and whose confidence is the
        cluster's mean confidence. By default every detection contributes, which
        typically improves box localization when combining several models or
        test-time augmentations. Based on Solovyev et al., "Weighted Boxes
        Fusion: Ensembling boxes from different object detection models" (2019).

        Detections are clustered within their class (across all of them when
        `class_agnostic=True`). They are visited in descending confidence order
        and compared with each cluster's current fused geometry. A detection
        joins the cluster with the highest overlap when that overlap is strictly
        greater than `threshold`. Otherwise it starts a new cluster if eligible
        to seed, or is omitted. As the fused geometry changes, a detection can
        join a cluster even if its
        overlap with the highest-confidence member alone is too low.

        !!! warning

            The fused confidence is the mean of the cluster, not its maximum, so it
            can be lower than the best detection's confidence. For example, `0.95`
            fused with an overlapping `0.15` gives `0.55`, where
            :meth:`~supervision.detection.core.Detections.with_nms` would keep
            `0.95`. Revisit a confidence filter tuned for NMS before switching.

        Each fused detection takes its `class_id`, `tracker_id` and `data` from
        the cluster's highest-confidence member (the first one on ties). Fused
        detections come back ordered by descending confidence. Ties follow class
        ID and then cluster creation order, or just cluster creation order with
        `class_agnostic=True`.

        Detections that carry masks are fused by mask overlap (`overlap_on=None` or
        `"mask"`): each detection is compared with the current fused mask of every
        cluster. A pixel is kept when its effective vote weight reaches half the
        cluster's total. Ties keep the pixel, and members of all-zero clusters vote
        equally. The winner's mask is used if no pixel survives. Under default
        weighting, with no source weights, two members of unequal confidence give
        the winner's mask, and equal confidence gives their union. The fused `xyxy`
        averages the members' boxes using the same effective weights. A singleton
        cluster keeps its seed's mask and `xyxy`, with hidden masked-array pixels
        treated as background. Mask overlap returns non-empty
        `np.ma.MaskedArray` masks as a plain `np.ndarray`. This extends published
        WBF, which fuses boxes only.
        With `overlap_on="box"` clustering uses box overlap
        and a fused detection carries
        the union of its members' masks, as
        :meth:`~supervision.detection.core.Detections.with_nmm` does.

        Detections that carry oriented boxes (`data["xyxyxyxy"]`) are fused as
        oriented boxes: overlap is measured between the rotated boxes, and each
        cluster is fused in the frame of its highest-confidence member, whose first
        edge gives the x axis. Every member's corners are projected onto that frame
        and the fused box is the rectangle whose per-axis extremes are the
        confidence-weighted means of the members' extremes, rotated back. The fused
        corners go to `data["xyxyxyxy"]` in the input's layout (`(N, 4, 2)` or
        `(N, 8)`) as float64, and `xyxy` is their envelope. A singleton cluster
        keeps its seed's corners and `xyxy` to the precision of their
        output dtypes. Its overlap is computed from the rotated polygons after
        rounding their local corner coordinates to float32, so a detection
        whose overlap sits
        within rounding of `threshold` can cluster differently from the
        axis-aligned path.

        Fusion evaluates coordinates and scores as float64, and counts mask
        votes exactly for those scores. For nonempty inputs, fused `xyxy` and
        `confidence` use the common dtype of `xyxy`, `confidence` and, unless
        `class_agnostic=True`, `class_id`, widened to at least `float32`.
        Including `class_id` in this calculation is deprecated in `0.34.0`.
        From `0.37.0`, `float32` boxes and scores will stay `float32` even with
        `int64` class IDs. Pass `xyxy` and `confidence` as `float64` to keep
        `float64`, or cast `class_id` to `int16` for `float32` now if all IDs fit.

        Scores are rounded to the output dtype before sorting, so close scores
        can tie and change which box wins in a subsequent
        :meth:`~supervision.detection.core.Detections.with_nms` or
        :meth:`~supervision.detection.core.Detections.with_nmm` call.
        Axis-aligned boxes whose areas or pairwise area sums overflow `float64`
        are unsupported for box fusion and can produce unreliable overlap scores.

        To fuse the output of several models or test-time augmentation passes, use
        :meth:`~supervision.detection.core.Detections.fuse`, which labels each
        input as a source. To concatenate the inputs yourself, pass each row's
        source as `sources` and the number of sources as `num_models`. With
        `sources` a cluster holds at most one detection per source, so a source
        that predicts several near-copies of one object counts once, and the fused
        confidence is the sum of the members' confidences over `num_models`: a
        source that missed the object counts as zero. Without `sources`, `T` counts
        detections and the confidence of a cluster larger than `num_models` is the
        plain mean.

        Args:
            threshold: Overlap a detection must strictly exceed to join a cluster,
                measured against its current fused mask or box. Defaults to 0.5.
            class_agnostic: Whether to fuse detections of different classes
                together. If True, `class_id` is ignored. Defaults to False.
            overlap_metric: Metric used to measure overlap in the selected
                geometry (e.g., IoU or IoS).
            overlap_on: Geometry to measure overlap on. `"box"` fuses the detections'
                own boxes (oriented when oriented-box coordinates are present,
                else axis-aligned) and ignores masks for overlap. `"mask"` fuses by
                mask overlap. `None` (default) picks the richest geometry present.
            num_models: Number of models (or test-time augmentations) whose
                detections were concatenated. When set, each fused confidence is
                multiplied by `min(T, num_models) / num_models`, where `T` is the
                number of detections in the cluster, so a box predicted by only
                some of the models is demoted. Without `sources`, `T` counts
                detections, not distinct models. Defaults to `None`, which keeps
                the plain mean. Required when `sources` is given.
            sources: One integer id per detection naming the model or pass that
                produced it, each in `[0, num_models)`. A detection can join a
                cluster only if the cluster holds no detection of its source, which
                is checked before the best overlap is picked. Defaults to `None`.
            box_weights: How the members of a cluster are weighted in the fused
                geometry and, for masks, in the vote: `"confidence"` by their
                confidence (the Weighted Box Fusion paper's rule), or `"uniform"`
                equally before any source weighting. The confidence formula for a
                fixed cluster is the same either way, but moving the running
                geometry can change which detections join. Accepts a
                :class:`~supervision.detection.overlap.nms.FusionBoxWeights` member or
                its string.
            source_weights: One positive finite weight per source id, indexed by id,
                with `len(source_weights) == num_models`; requires `sources`. A
                member counts in the fused geometry and vote in proportion to its
                confidence (or equally with `box_weights="uniform"`) times the
                weight of its source, and the fused confidence is the weighted sum
                of the members' confidences over the sum of all source weights, so
                a source that missed the object still counts. The largest weight
                can be at most `2**100` times the smallest. Equal weights give the
                same result as none. Defaults to `None`.
            can_seed: One value per detection indicating whether it may start a
                cluster. For nonempty input, `np.asarray(can_seed)` must infer a
                one-dimensional array with Boolean dtype. Detections are
                visited in descending confidence order. A non-seed joins a cluster
                if one qualifies at its turn and is otherwise left out. Use the
                mask when only detections above a score cutoff can seed, such as
                in test-time augmentation. Lower-confidence rows still contribute
                to any clusters they join. For
                axis-aligned boxes, this can speed up workloads where most late
                rows match no cluster. A fused confidence is never above its
                seed's, up to rounding, so a cluster that a row below a score
                threshold would have started
                could not have passed that threshold. Because the clusters
                that low rows would have started are absent, a low row can join a
                different cluster than without the mask, so results for two masks
                need not agree on the clusters both keep. Defaults to `None`,
                which lets every detection seed.
            return_groups: Whether to also return the rows behind each fused
                detection, as
                :meth:`~supervision.detection.core.Detections.fusion_groups` does,
                from the same clustering run. Keyword-only. Defaults to False.

        Returns:
            A new Detections object with one detection per cluster, so a
                detection left out through `can_seed` is in none. Empty input is
                returned unchanged after validating the arguments. With
                `return_groups=True`, a tuple of those detections and a list whose
                item `i` holds the input rows fused into row `i`, empty for empty
                input.

        Raises:
            ValueError: If `confidence` is None.
            ValueError: If `class_id` is None and `class_agnostic` is False.
            ValueError: If boxes have unordered or nonfinite coordinates, scores
                are negative or nonfinite, or class-aware IDs are nonfinite.
            ValueError: If the envelope of a fused oriented box is finite but
                overflows the output dtype, for example `float32`; pass `xyxy` as
                `float64`.
            ValueError: If `threshold` is not within the closed range from 0 to 1.
            ValueError: If `num_models` is not `None` and not a positive integer.
            ValueError: If `overlap_on` or `box_weights` is not a valid value, or
                `overlap_on` is `"mask"` and nonempty detections have no mask.
            ValueError: If `sources` is not one integer id in `[0, num_models)` per
                detection or is given without `num_models`, or `source_weights` is
                given without `sources`, or is not one finite positive weight per
                source within the allowed ratio.
            ValueError: If `can_seed` does not have one value per detection in one
                dimension, or its inferred dtype is not Boolean for nonempty input.
            ValueError: If oriented-box coordinates do not have shape `(N, 4, 2)` or
                `(N, 8)`, or have nonfinite values.
            ValueError: If the detections carry both masks and oriented-box
                coordinates.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=float),
            ...     confidence=np.array([0.9, 0.8]),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> fused = detections.with_fusion(threshold=0.5)
            >>> len(fused)
            1
            >>> fused.confidence.round(2).tolist()
            [0.85]
            >>> fused.xyxy.round(2).tolist()
            [[0.47, 0.47, 10.47, 10.47]]

            ```

            Fuse two models. The second box was predicted by only one model, so
            its confidence is halved:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> model_a = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]], dtype=float),
            ...     confidence=np.array([0.9]),
            ...     class_id=np.array([0]),
            ... )
            >>> model_b = sv.Detections(
            ...     xyxy=np.array([[1, 1, 11, 11], [50, 50, 60, 60]], dtype=float),
            ...     confidence=np.array([0.8, 0.7]),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> ensemble = sv.Detections.merge([model_a, model_b])
            >>> fused = ensemble.with_fusion(num_models=2, sources=[0, 1, 1])
            >>> fused.confidence.round(2).tolist()
            [0.85, 0.35]

            ```

            Label each detection with its model through `sources`. The first model
            also predicted a near-copy at `0.05`, which cannot join the cluster that
            already holds that model's box, so it stays apart and counts for one
            model out of two:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array(
            ...         [[0, 0, 10, 10], [0, 0, 10, 10], [1, 1, 11, 11]], dtype=float
            ...     ),
            ...     confidence=np.array([0.9, 0.05, 0.8]),
            ...     class_id=np.array([0, 0, 0]),
            ... )
            >>> fused = detections.with_fusion(sources=[0, 0, 1], num_models=2)
            >>> fused.confidence.round(3).tolist()
            [0.85, 0.025]

            ```

            Fuse masks. Two members of unequal confidence give the winner's mask:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> masks = np.zeros((2, 8, 8), dtype=bool)
            >>> masks[0, 0:4, 0:4] = True
            >>> masks[1, 0:4, 1:5] = True
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 3, 3], [1, 0, 4, 3]], dtype=float),
            ...     mask=masks,
            ...     confidence=np.array([0.9, 0.6]),
            ...     class_id=np.array([0, 0]),
            ... )
            >>> fused = detections.with_fusion()
            >>> len(fused), bool((fused.mask[0] == masks[0]).all())
            (1, True)

            ```

            Fuse oriented boxes. The fused corners go to `data["xyxyxyxy"]`:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> corners = np.array(
            ...     [
            ...         [[0, 0], [10, 0], [10, 10], [0, 10]],
            ...         [[1, 0], [11, 0], [11, 10], [1, 10]],
            ...     ],
            ...     dtype=float,
            ... )
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=float),
            ...     confidence=np.array([0.9, 0.6]),
            ...     class_id=np.array([0, 0]),
            ...     data={"xyxyxyxy": corners},
            ... )
            >>> fused = detections.with_fusion()
            >>> fused.data["xyxyxyxy"].round(2).tolist()
            [[[0.4, 0.0], [10.4, 0.0], [10.4, 10.0], [0.4, 10.0]]]

            ```

            Let only detections above a confidence start a cluster. The second
            detection still counts in the first cluster, and the third, which
            matches no cluster, is left out:

            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array(
            ...         [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float
            ...     ),
            ...     confidence=np.array([0.9, 0.2, 0.3]),
            ...     class_id=np.array([0, 0, 0]),
            ... )
            >>> can_seed = detections.confidence > 0.5
            >>> detections.with_fusion(can_seed=can_seed).confidence.round(2).tolist()
            [0.55]
            >>> fused, groups = detections.with_fusion(
            ...     can_seed=can_seed, return_groups=True
            ... )
            >>> groups
            [[0, 1]]

            ```
        """
        clusters = self._fusion_clusters(
            threshold,
            class_agnostic,
            overlap_metric,
            overlap_on,
            num_models,
            sources,
            box_weights,
            source_weights,
            can_seed,
        )
        if clusters is None:
            return (self, []) if return_groups else self
        fused_geometry, fused_confidence, labels, cluster_masks = clusters

        # The winner of a cluster is its first member in stable descending
        # confidence order, which is also the member that seeds the cluster in the
        # fusion kernel.
        visit_order = self._fusion_visit_order()
        visit_order = visit_order[labels[visit_order] >= 0]
        _, first_visited = np.unique(labels[visit_order], return_index=True)
        winner_rows = visit_order[first_visited]

        if cluster_masks is not None:
            if type(self) is Detections:
                # The painter builds the mask result from the original source.
                without_mask = copy(self)
                without_mask.mask = None
                result = without_mask.select(winner_rows)
            else:
                result = self.select(winner_rows)
            result.mask = _paint_fused_masks(
                cast(npt.NDArray[Any] | CompactMask, self.mask),
                winner_rows,
                cluster_masks,
            )
        else:
            result = self._select_winners_with_united_masks(winner_rows, labels)
        if fused_geometry.ndim == 3:
            self._set_fused_oriented_boxes(
                result, fused_geometry, winner_rows, labels, fused_confidence.dtype
            )
        else:
            result.xyxy = fused_geometry
        result.confidence = fused_confidence
        if return_groups:
            return result, self._fusion_member_rows(labels, len(fused_confidence))
        return result

    def _fusion_visit_order(self) -> npt.NDArray[np.intp]:
        """Return the rows in the order fusion visits them: stable, best first.

        Returns:
            Row indices sorted by descending confidence, input order on ties.
        """
        confidence = cast(npt.NDArray[Any], self.confidence)
        return np.argsort(-confidence.astype(np.float64), kind="stable")

    def _fusion_clusters(
        self,
        threshold: float,
        class_agnostic: bool,
        overlap_metric: OverlapMetric | str,
        overlap_on: OverlapOn | str | None,
        num_models: int | None,
        sources: npt.ArrayLike | None,
        box_weights: FusionBoxWeights | str,
        source_weights: npt.ArrayLike | None,
        can_seed: npt.ArrayLike | None,
    ) -> (
        tuple[
            npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[np.int64], list[Any] | None
        ]
        | None
    ):
        """Validate the fusion arguments and cluster the detections.

        Shared by :meth:`~supervision.detection.core.Detections.with_fusion` and
        :meth:`~supervision.detection.core.Detections.fusion_groups`, so both see
        the same validation and clusters.

        Args:
            threshold: Overlap a detection must strictly exceed to join a cluster.
            class_agnostic: Whether class ids are ignored.
            overlap_metric: Metric used to measure overlap.
            overlap_on: Geometry to measure overlap on, or `None` for the richest.
            num_models: Number of sources, or `None`.
            sources: Source id of each detection, or `None`.
            box_weights: Member weighting in the fused geometry.
            source_weights: Weight of each source id, or `None`.
            can_seed: Whether each detection may start a cluster, or `None`.

        Returns:
            `None` for empty detections, otherwise the fused geometry, the fused
                confidence, the fused row of each detection and the fused masks.

        Raises:
            ValueError: If any argument or the detections are invalid for fusion.
        """
        overlap_on = None if overlap_on is None else OverlapOn.from_value(overlap_on)
        _validate_iou_threshold(threshold)
        _validate_num_models(num_models)
        overlap_metric = OverlapMetric.from_value(overlap_metric)
        box_weights = FusionBoxWeights.from_value(box_weights)
        if sources is not None and num_models is None:
            raise ValueError(
                "num_models is required when sources is given: pass the number of "
                "sources, which can exceed the number of distinct ids when a source "
                "returned nothing."
            )
        source_ids, weights = _prepare_fusion_sources(
            sources, source_weights, num_models, len(self)
        )

        seeds = _validate_can_seed(can_seed, len(self))

        if len(self) == 0:
            return None

        if self.confidence is None:
            raise ValueError(
                "Detections confidence must be given for fusion to be executed."
            )
        if self.mask is not None and ORIENTED_BOX_COORDINATES in self.data:
            raise ValueError(
                "with_fusion cannot fuse detections that carry both masks and "
                "oriented boxes; drop the masks or `data['xyxyxyxy']` first."
            )

        strategy = resolve_overlap_strategy(self, overlap_on)
        return strategy.fusion_clusters(
            self,
            class_agnostic,
            threshold,
            overlap_metric,
            num_models,
            source_ids,
            box_weights,
            weights,
            seeds,
        )

    def fusion_groups(
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
        num_models: int | None = None,
        sources: npt.ArrayLike | None = None,
        box_weights: FusionBoxWeights | str = FusionBoxWeights.CONFIDENCE,
        source_weights: npt.ArrayLike | None = None,
        can_seed: npt.ArrayLike | None = None,
    ) -> list[list[int]]:
        """
        Return the input row indexes grouped into each fused detection.

        Takes the same clustering arguments as
        :meth:`~supervision.detection.core.Detections.with_fusion` (excluding
        `return_groups`) and clusters detections the same way, so `groups[i]` holds
        the rows of this object that
        became row `i` of the fused result. Use it to combine the members yourself,
        for example to vote the masks of a cluster at another resolution. When you
        also need the fused detections, call
        :meth:`~supervision.detection.core.Detections.with_fusion` with
        `return_groups=True` to cluster once for both.

        Each group starts with the cluster's highest-confidence member, the one
        whose `class_id`, `tracker_id` and `data` the fused detection takes, then
        lists the other members in the order fusion visits them: descending
        confidence, input order on ties. This differs from the groups of
        :func:`~supervision.detection.overlap.nms.box_non_max_merge`, which orders by
        class and seed confidence and does not specify an input order for ties.
        Fusion groups follow the order of the fused rows by descending confidence.

        Args:
            threshold: Overlap a detection must strictly exceed to join a cluster.
            class_agnostic: Whether to cluster detections of different classes
                together. If True, `class_id` is ignored.
            overlap_metric: Metric used to measure overlap in the selected geometry.
            overlap_on: Geometry to measure overlap on; see
                :meth:`~supervision.detection.core.Detections.with_fusion`.
            num_models: Number of sources; required when `sources` is given.
            sources: One integer id per detection naming the model or pass that
                produced it; a cluster holds at most one detection per source.
            box_weights: Member weighting, `"confidence"` or `"uniform"`.
            source_weights: One positive weight per source id; requires `sources`.
            can_seed: One Boolean per detection indicating whether it may start a
                cluster, as in
                :meth:`~supervision.detection.core.Detections.with_fusion`.
                A row left out is in no group.

        Returns:
            One list of row indices per fused detection, in the order of the rows of
                `with_fusion(...)`; an empty list for empty detections.

        Raises:
            ValueError: In the cases that
                :meth:`~supervision.detection.core.Detections.with_fusion` lists.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array(
            ...         [[0, 0, 10, 10], [50, 50, 60, 60], [1, 1, 11, 11]], dtype=float
            ...     ),
            ...     confidence=np.array([0.7, 0.9, 0.8]),
            ...     class_id=np.array([0, 0, 0]),
            ... )
            >>> detections.fusion_groups()
            [[1], [2, 0]]

            ```
        """
        clusters = self._fusion_clusters(
            threshold,
            class_agnostic,
            overlap_metric,
            overlap_on,
            num_models,
            sources,
            box_weights,
            source_weights,
            can_seed,
        )
        if clusters is None:
            return []
        return self._fusion_member_rows(clusters[2], len(clusters[0]))

    def _fusion_member_rows(
        self, labels: npt.NDArray[np.int64], fused_count: int
    ) -> list[list[int]]:
        """List the input rows behind each fused row.

        Args:
            labels: Fused row of each input row, `-1` for a row left out.
            fused_count: Number of fused rows.

        Returns:
            One list per fused row, its members in the order fusion visits them.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.zeros((3, 4)), confidence=np.array([0.8, 0.9, 0.7])
            ... )
            >>> detections._fusion_member_rows(np.array([0, 0, -1]), 1)
            [[1, 0]]

            ```
        """
        if fused_count == 0:
            return []
        # Members listed by fused row, each row's members in visit order. A stable
        # sort by label keeps the visit order inside every label.
        visit_order = self._fusion_visit_order()
        visit_order = visit_order[labels[visit_order] >= 0]
        by_row = visit_order[np.argsort(labels[visit_order], kind="stable")]
        ends = np.cumsum(np.bincount(labels[visit_order], minlength=fused_count))
        return [group.tolist() for group in np.split(by_row, ends[:-1])]

    def _select_winners_with_united_masks(
        self, winner_rows: npt.NDArray[np.intp], labels: npt.NDArray[np.int64]
    ) -> Detections:
        """Select the winners of fused clusters and unite each cluster's masks.

        Args:
            winner_rows: Input row of each cluster's winner.
            labels: Fused row of each input row, `-1` for a row left out.

        Returns:
            The winners, with the union of its members' masks on each when masks
                are present.
        """
        mask = self.mask
        if type(self) is Detections and isinstance(mask, CompactMask):
            # Compact unions are built separately, so skip copying winner masks.
            without_mask = copy(self)
            without_mask.mask = None
            result = without_mask.select(winner_rows)
        else:
            result = self.select(winner_rows)
        # Fast path: unite dense boolean masks into the winners in place; else below.
        if (
            # The base class only; a subclass's selection may behave differently.
            type(self) is Detections
            # Dense boolean masks; other dtypes keep their legacy promotion below.
            and isinstance(mask, np.ndarray)
            and mask.dtype == np.bool_
            # The selection produced a dense array that it owns and can be written to.
            and isinstance(result.mask, np.ndarray)
        ):
            # select owns the winner masks. Read the other masks one at a time
            # to avoid copying a dense cluster stack.
            members = np.flatnonzero(labels >= 0)
            for row in members[members != winner_rows[labels[members]]]:
                output_mask = result.mask[labels[row]]
                np.logical_or(output_mask, mask[row], out=output_mask)
        elif mask is not None:
            # Keep the union independent of a subclass's selection behavior and
            # preserve the output dtype rules for deprecated non-boolean masks.
            result.mask = _union_cluster_masks(mask, labels, len(winner_rows))
        return result

    def _set_fused_oriented_boxes(
        self,
        result: Detections,
        fused_corners: npt.NDArray[np.float64],
        winner_rows: npt.NDArray[np.intp],
        labels: npt.NDArray[np.int64],
        output_dtype: npt.DTypeLike,
    ) -> None:
        """Write fused oriented boxes into the result of `with_fusion`.

        The corners go to `data[ORIENTED_BOX_COORDINATES]` in the layout of the
        input, `(N, 4, 2)` or flat `(N, 8)`, and `xyxy` is their envelope. A cluster
        of one detection keeps its input `xyxy`, so an unfused detection comes back
        unchanged to the precision of the respective output dtypes.

        Args:
            result: The selected winners, modified in place.
            fused_corners: Fused corners `(m, 4, 2)` in float64, one per cluster.
            winner_rows: Input row of each cluster's winner.
            labels: Fused row of each input row, `-1` for a row left out.
            output_dtype: Floating dtype of the result's `xyxy`.
        """
        input_corners = np.asarray(self.data[ORIENTED_BOX_COORDINATES])
        wide_envelope = np.concatenate(
            [fused_corners.min(axis=1), fused_corners.max(axis=1)], axis=1
        )
        with np.errstate(over="ignore"):
            envelope = wide_envelope.astype(output_dtype)
        unfused = np.bincount(labels[labels >= 0], minlength=len(fused_corners)) == 1
        envelope[unfused] = self.xyxy[winner_rows[unfused]]
        # Marks clusters whose finite envelope overflowed the output dtype, which
        # would leave an invalid `xyxy`.
        overflowed = (
            # The envelope was finite before the cast.
            np.isfinite(wide_envelope).all(axis=1)
            # The cast to the output dtype made it infinite.
            & ~np.isfinite(envelope).all(axis=1)
        )
        if overflowed.any():
            raise ValueError(
                f"The envelope of a fused oriented box does not fit in "
                f"{np.dtype(output_dtype)}. Pass `xyxy` as float64."
            )
        result.xyxy = envelope
        if input_corners.ndim == 2:
            fused_corners = fused_corners.reshape(len(fused_corners), 8)
        result.data[ORIENTED_BOX_COORDINATES] = fused_corners

    def remap_classes(
        self,
        classes: Sequence[str],
        class_name_mapping: Mapping[str, str] | None = None,
    ) -> Detections:
        """Remap class names and keep only the detections of a target class list.

        Use this to line model predictions up with a dataset: class names are
        optionally renamed, detections whose name is not in ``classes`` are
        dropped, and ``class_id`` becomes the index of each name in ``classes``.
        For a different filter, chain :meth:`select` or boolean indexing.

        Args:
            classes: Target class names, for example ``dataset.classes``. Each kept
                detection's ``class_id`` is the index of its name in this sequence,
                so the names must be unique.
            class_name_mapping: Optional mapping from model class names to names
                in ``classes``, for example ``{"dog": "animal"}``. Keys are class
                names, not class ids, and every target must be in ``classes``.

        Returns:
            A new :class:`~supervision.detection.core.Detections` holding the
            detections whose remapped class name is in ``classes``, with
            ``class_id`` and ``data["class_name"]`` rewritten to match. The input
            is not modified.

        Raises:
            ValueError: If ``data`` has no ``class_name`` entry.
            ValueError: If ``classes`` holds duplicate names.
            ValueError: If ``class_name_mapping`` maps to a name that is not in
                ``classes``.
            ValueError: If class names do not have shape ``(N,)`` or ``(N, 1)`` for
                ``N`` detections.
            TypeError: If ``class_name_mapping`` is not a mapping.
            TypeError: If ``class_name_mapping`` has keys that are not strings.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]]),
            ...     class_id=np.array([0, 1, 2]),
            ...     data={"class_name": np.array(["dog", "cat", "car"])},
            ... )
            >>> mapping = {"dog": "animal", "cat": "animal"}
            >>> remapped = detections.remap_classes(["animal", "car"], mapping)
            >>> remapped.class_id.tolist()
            [0, 0, 1]
            >>> remapped["class_name"].tolist()
            ['animal', 'animal', 'car']

            ```
        """
        # Get class names for each detection
        class_names = self.data.get(CLASS_NAME_DATA_FIELD)
        if class_names is None:
            raise ValueError(
                f"Detections must have {CLASS_NAME_DATA_FIELD!r} in .data "
                "to use remap_classes()."
            )
        class_list = list(classes)
        class_index = {name: index for index, name in enumerate(class_list)}
        # Repeated names collapse into one key (last index wins), so a size
        # mismatch means duplicates; this keeps the common unique path linear
        if len(class_index) != len(class_list):
            counts = Counter(class_list)
            duplicates = sorted(name for name, count in counts.items() if count > 1)
            raise ValueError(f"classes holds duplicate names: {duplicates}")
        if class_name_mapping is not None:
            if not isinstance(class_name_mapping, Mapping):
                raise TypeError(
                    "class_name_mapping must be a mapping of class names, "
                    f"got {type(class_name_mapping).__name__}."
                )
            # An id mapping such as {0: 1} would otherwise be ignored silently
            bad_keys = [key for key in class_name_mapping if not isinstance(key, str)]
            if bad_keys:
                raise TypeError(
                    "class_name_mapping keys must be class names (str), "
                    f"class ids are not supported; got {bad_keys}."
                )
            # A misspelled target would otherwise drop its detections without a trace
            unknown_targets = sorted(
                {t for t in class_name_mapping.values() if t not in class_index},
                key=str,
            )
            if unknown_targets:
                raise ValueError(
                    "class_name_mapping maps to names missing from classes: "
                    f"{unknown_targets}"
                )
        class_names = np.asarray(class_names, dtype=str)
        if class_names.shape not in ((len(self),), (len(self), 1)):
            raise ValueError("class_name must have shape (N,) or (N, 1).")
        class_names = class_names.reshape(len(self))
        # Remap and look up the distinct names only, so the Python-level work
        # scales with the number of classes, not with the number of detections
        unique_names, inverse = np.unique(class_names, return_inverse=True)
        if class_name_mapping is not None:
            unique_names = np.array(
                [class_name_mapping.get(name, name) for name in unique_names],
                dtype=str,
            )
        # -1 marks names outside classes; those detections are filtered out
        # Explicit dtype: an empty result would otherwise get float64 ids
        unique_ids = np.array(
            [class_index.get(name, -1) for name in unique_names], dtype=int
        )
        class_id = unique_ids[inverse]
        keep = class_id >= 0
        # select() copies every field, including data of any shape, and handles
        # empty and fully filtered results
        result = self.select(keep)
        result.class_id = class_id[keep]
        result.data[CLASS_NAME_DATA_FIELD] = unique_names[inverse][keep]
        return result


def _divide_box_extents(
    widths: npt.NDArray[np.generic], heights: npt.NDArray[np.generic]
) -> npt.NDArray[np.float64]:
    """Divide box widths by heights, leaving zero-height ratios undefined.

    Examples:
        ```pycon
        >>> _divide_box_extents(np.array([3.0, 1.0]), np.array([2.0, 0.0]))
        array([1.5, nan])

        ```
    """
    ratios = np.full_like(widths, np.nan, dtype=np.float64)
    np.divide(widths, heights, out=ratios, where=heights != 0)
    return ratios


def _union_cluster_masks(
    mask: npt.NDArray[np.bool_] | CompactMask,
    labels: npt.NDArray[np.int64],
    cluster_count: int,
) -> npt.NDArray[np.bool_] | CompactMask:
    """Union compact masks or preserve promotion for legacy dense masks.

    Args:
        mask: Compact or legacy dense masks of all detections.
        labels: Fused row of each detection, shape `(N,)`, `-1` for one in none.
        cluster_count: Number of fused rows.

    Returns:
        Masks aligned with the fused rows, with compact inputs kept compact.
    """
    if cluster_count == 0:
        return mask[np.empty(0, dtype=np.intp)]
    kept = np.flatnonzero(labels >= 0)
    members_by_cluster = np.split(
        kept[np.argsort(labels[kept], kind="stable")],
        np.cumsum(np.bincount(labels[kept], minlength=cluster_count))[:-1],
    )
    unions: list[Any] = []
    for members in members_by_cluster:
        group = mask[members]
        if len(members) == 1:
            unions.append(group)
        elif isinstance(group, CompactMask):
            unions.append(_compact_mask_union([group]))
        else:
            unions.append(np.logical_or.reduce(group)[np.newaxis])
    if isinstance(mask, CompactMask):
        return CompactMask.merge(unions)
    return cast(npt.NDArray[np.bool_], np.concatenate(unions, axis=0))


def _merge_obb_corners(
    corners_list: list[npt.NDArray[np.number]],
) -> npt.NDArray[np.floating]:
    """Merge multiple OBB corner arrays using winner-angle projection.

    The first entry in *corners_list* is the winner. Its orientation angle
    (derived from its first edge) defines the local frame in which the
    tightest enclosing axis-aligned rectangle is computed. That rectangle is
    then rotated back to produce the merged OBB.

    Args:
        corners_list: List of (4, 2) corner arrays. First is the winner.

    Returns:
        Merged OBB corners as a (4, 2) floating-point array. Its dtype matches
        floating inputs and is float64 for integer inputs.
    """
    input_dtype = np.result_type(*[corners.dtype for corners in corners_list])
    output_dtype = (
        input_dtype if np.issubdtype(input_dtype, np.floating) else np.float64
    )
    origin = corners_list[0][0]
    stacked = np.concatenate(corners_list, axis=0)
    # The frame is read off the winner's first edge, and every corner is
    # translated to the winner's first corner before any float math, so large
    # integer coordinates stay exact (see `_obb_frame`).
    cos, sin = seed_frame(corners_list[0])
    local_corners = corners_to_frame(stacked, origin, cos, sin)
    x_min = float(local_corners[:, 0].min())
    x_max = float(local_corners[:, 0].max())
    y_min = float(local_corners[:, 1].min())
    y_max = float(local_corners[:, 1].max())

    # Rotate the enclosing AABB back to world frame
    merged = frame_to_corners(
        np.array(
            [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
            dtype=np.float64,
        ),
        origin,
        cos,
        sin,
    )
    return cast(npt.NDArray[np.floating], merged.astype(output_dtype))


def _has_row_mergeable_mask(mask: npt.NDArray[np.bool_] | CompactMask | None) -> bool:
    """Tell whether merge groups with these masks can be assembled as rows.

    :func:`~supervision.detection.core._merge_box_rows` unions the masks of a
    group into the row of its winner, which it can do for the layouts below.

    Args:
        mask: The masks of the detections, if any.

    Returns:
        `True` when there are no masks, when `mask` is a boolean array of
        exactly the `np.ndarray` type, and when it is exactly a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask` with
        int32 crop shapes and offsets. For these, a union written into the
        selected rows keeps their dtype. `False` for array subclasses, other
        dtypes and other crop geometry dtypes.

    Example:
        ```pycon
        >>> _has_row_mergeable_mask(np.zeros((1, 2, 2), dtype=bool))
        True
        >>> _has_row_mergeable_mask(np.zeros((1, 2, 2), dtype=np.uint8))
        False

        ```
    """
    if mask is None:
        return True
    if type(mask) is np.ndarray:
        return mask.dtype == np.bool_
    return (
        type(mask) is CompactMask
        and mask._crop_shapes.dtype == np.int32
        and mask._offsets.dtype == np.int32
    )


def _merge_box_rows(detections: Detections, groups: list[list[int]]) -> Detections:
    """Assemble ordinary floating-point box groups with one winner selection.

    The greedy kernels put the highest-scoring member first, including ties.
    Preserve the original confidence rounding for area-weighted groups. Masks
    accepted by :func:`~supervision.detection.core._has_row_mergeable_mask` are
    unioned per group into the winner's row, with no single-row
    :class:`~supervision.detection.core.Detections` built on the way.

    Args:
        detections: Axis-aligned boxes with finite scores and coordinates,
            with or without masks.
        groups: Non-empty lists of member indices in greedy order.

    Returns:
        One row per group with the winner's data, the union of its boxes and
        the union of its masks.

    Raises:
        ValueError: If a multi-member group has no confidence scores.

    Example:
        ```pycon
        >>> boxes = np.array([[0., 0., 8., 8.], [1., 0., 9., 8.]])
        >>> batch = Detections(xyxy=boxes, confidence=np.array([0.9, 0.7]))
        >>> _merge_box_rows(batch, [[0, 1]]).xyxy.tolist()
        [[0.0, 0.0, 9.0, 8.0]]

        ```
    """
    winners = np.fromiter((group[0] for group in groups), dtype=np.intp)
    result = detections.select(winners)
    # Match the key iteration order of merge_data.
    if len(result.data) > 1:
        result.data = {key: result.data[key] for key in set(result.data.keys())}
    if result.metadata:
        # Repeated values need not compare equal (for example, scalar NaN).
        # Preserve both levels of validation, within and between groups.
        result.metadata = merge_metadata(
            [
                merge_metadata([result.metadata] * len(group))
                if len(group) > 1
                else result.metadata
                for group in groups
            ]
        )
    merged = np.fromiter((i for i, g in enumerate(groups) if len(g) > 1), dtype=np.intp)
    if not len(merged):
        return result
    sizes = np.fromiter((len(groups[i]) for i in merged), dtype=np.intp)
    indices = np.fromiter(chain.from_iterable(groups[i] for i in merged), dtype=np.intp)
    ends = np.cumsum(sizes)
    starts = ends - sizes
    boxes = detections.xyxy[indices]
    result.xyxy[merged, :2] = np.minimum.reduceat(boxes[:, :2], starts, axis=0)
    result.xyxy[merged, 2:] = np.maximum.reduceat(boxes[:, 2:], starts, axis=0)
    if detections.confidence is None or result.confidence is None:
        raise ValueError("Detections confidence must be given for NMM to be executed.")
    scores = detections.confidence[indices].astype(np.float64, copy=False)
    corners = boxes.astype(np.float64, copy=False)
    areas = (corners[:, 2] - corners[:, 0]) * (corners[:, 3] - corners[:, 1])
    all_weighted = len(merged) == len(groups)
    for pos, start, end in zip(merged, starts, ends):
        weights = areas[start:end]
        total = float(weights.sum())
        if total > 0:
            result.confidence[pos] = np.float32(
                np.dot(weights, scores[start:end]) / total
            )
        else:
            all_weighted = False
    if all_weighted:
        result.confidence = result.confidence.astype(np.float32, copy=False)
    source, target = detections.mask, result.mask
    if isinstance(source, CompactMask) and isinstance(target, CompactMask):
        for pos, start, end in zip(merged, starts, ends):
            members = indices[start:end]
            # The union only reads its inputs, so the run lengths are borrowed.
            union = _compact_mask_union(
                [
                    CompactMask(
                        rles=[source._rles[int(member)] for member in members],
                        crop_shapes=source._crop_shapes[members],
                        offsets=source._offsets[members],
                        image_shape=source.image_shape,
                    )
                ]
            )
            target._rles[pos] = union._rles[0]
            target._crop_shapes[pos] = union._crop_shapes[0]
            target._offsets[pos] = union._offsets[0]
        # Cached crops would still describe the rows as selected.
        target._cached_crops = None
    elif source is not None and target is not None:
        dense_source = cast(npt.NDArray[np.bool_], source)
        dense_target = cast(npt.NDArray[np.bool_], target)
        for pos, start, end in zip(merged, starts, ends):
            # The winner's own mask is already in its row.
            for member in indices[start + 1 : end]:
                dense_target[pos] |= dense_source[member]
    return result


def _draw_degenerate_polygon(
    full_mask: npt.NDArray[np.bool_], polygon: npt.NDArray[np.int32]
) -> None:
    """Paint a one- or two-vertex `(N, 2)` polygon into `full_mask` in place.

    :func:`~supervision.detection.shapes.converters.polygon_to_mask` blanks a
    polygon with fewer than `MIN_POLYGON_POINT_COUNT` vertices, so a single vertex
    marks its pixel and two vertices draw a line. Any other shape is ignored.

    Args:
        full_mask: Boolean `(height, width)` mask to update.
        polygon: Integer vertices with fewer than `MIN_POLYGON_POINT_COUNT` rows, or
            an array that is not `(N, 2)`.

    Example:
        ```pycon
        >>> mask = np.zeros((4, 4), dtype=bool)
        >>> _draw_degenerate_polygon(mask, np.array([[1, 2]], dtype=np.int32))
        >>> np.argwhere(mask).tolist()
        [[2, 1]]

        ```
    """
    from supervision import _cv2 as cv2

    # Only `(N, 2)` vertex lists can be drawn; any other shape is skipped.
    if polygon.ndim != 2 or polygon.shape[1] != 2:
        return
    height, width = full_mask.shape
    # One vertex: mark that single pixel.
    if polygon.shape[0] == 1:
        x, y = polygon[0]
        # Only a vertex inside the frame; a negative index wraps and a large one fails.
        if 0 <= x < width and 0 <= y < height:
            full_mask[y, x] = True
    # Two vertices: draw the line between them.
    elif polygon.shape[0] == 2:
        line_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.line(
            line_mask,
            tuple(polygon[0]),
            tuple(polygon[1]),
            color=(1,),
            thickness=1,
        )
        np.logical_or(full_mask, line_mask.astype(bool), out=full_mask)


def _merge_detection_group(detections: list[Detections]) -> Detections:
    """Merge a group of single-object Detections into one merged detection.

    :meth:`~supervision.detection.core.Detections.with_nmm` uses this fallback
    for groups that cannot be assembled by
    :func:`~supervision.detection.core._merge_box_rows`.
    The highest-confidence detection is the
    "winner" whose class_id, tracker_id, and data fields are preserved. Native
    OBB groups retain that exact observed winner, including its front and
    confidence. Ordinary groups union their boxes and area-weight confidence.
    Merged oriented corners keep the winner's `(1, 4, 2)` or `(1, 8)` layout.
    Box extents are widened before subtraction to keep weights finite and
    avoid integer wraparound. Multi-member axis-aligned unions retain the
    common integer dtype or the common floating dtype widened to at least
    float32. Other dtypes produce float32 unions. Singleton groups are unchanged.

    Args:
        detections: List of Detections, each containing exactly one object.

    Returns:
        A single merged Detections object of length 1.
    """
    if len(detections) == 1:
        return detections[0]

    confidences = np.array(
        [d.confidence[0] if d.confidence is not None else 0.0 for d in detections],
        dtype=np.float64,
    )
    winner_idx = int(np.argmax(confidences))
    winner = detections[winner_idx]

    native_flags = [
        bool(d.data.get(NATIVE_OBB_DATA_FIELD, np.array([False]))[0])
        for d in detections
    ]
    if any(native_flags):
        if not all(native_flags):
            raise ValueError("Native OBB NMM cannot mix ordinary detections")
        if any(
            ORIENTED_BOX_COORDINATES not in d.data or HEADING_DATA_FIELD not in d.data
            for d in detections
        ):
            raise ValueError("Native OBB NMM requires ordered corners and heading")
        capabilities: dict[int, bool] = {}
        for detection in detections:
            if detection.class_id is None:
                raise ValueError("Native OBB NMM requires class identifiers")
            category = int(detection.class_id[0])
            heading = bool(detection.data[HEADING_DATA_FIELD][0])
            if category in capabilities and capabilities[category] != heading:
                raise ValueError("Conflicting native OBB class heading capabilities")
            capabilities[category] = heading
        # Native front belongs to its exact ordered footprint. A union/refit
        # would need a new front policy, so retain the highest-confidence row.
        return winner

    # Area-weighted confidence: each box contributes proportionally to its
    # footprint so large overlapping boxes dominate over small slivers.
    all_xyxy = np.array([d.xyxy[0] for d in detections])
    # Widen before subtracting: casting wrapped or infinite extents afterwards
    # cannot recover their areas. Python integers also preserve narrow boxes at
    # large 64-bit origins, where casting the corners to float64 would lose pixels.
    area_dtype = (
        object
        if np.issubdtype(all_xyxy.dtype, np.integer)
        else np.promote_types(all_xyxy.dtype, np.float64)
    )
    area_coordinates = all_xyxy.astype(area_dtype)
    widths = np.asarray(
        area_coordinates[:, 2] - area_coordinates[:, 0], dtype=np.float64
    )
    heights = np.asarray(
        area_coordinates[:, 3] - area_coordinates[:, 1], dtype=np.float64
    )
    areas = widths * heights

    confidence: npt.NDArray[np.floating] | None
    if winner.confidence is not None:
        total_area = float(areas.sum())
        if total_area > 0:
            confidence = np.array(
                [float(np.dot(areas, confidences) / total_area)],
                dtype=np.float32,
            )
        else:
            confidence = winner.confidence
    else:
        confidence = None

    # OBB path: merge corners via winner-angle projection, then derive xyxy
    # from the merged OBB so both stay consistent.
    has_obb = ORIENTED_BOX_COORDINATES in winner.data
    if has_obb:
        corners_list = []
        for det in detections:
            corners = np.asarray(det.data[ORIENTED_BOX_COORDINATES])
            if corners.shape[1:] not in ((4, 2), (8,)):
                raise ValueError(
                    f"corners must have shape (N, 4, 2) or (N, 8); got {corners.shape}"
                )
            corners_list.append(corners[0].reshape(4, 2))
        merged_corners = _merge_obb_corners(corners_list)
        xyxy = xyxyxyxy_to_xyxy(merged_corners[np.newaxis])
        winner_shape = np.asarray(winner.data[ORIENTED_BOX_COORDINATES]).shape
        data = {
            **winner.data,
            ORIENTED_BOX_COORDINATES: merged_corners.reshape(winner_shape),
        }
    else:
        # Preserve integer coordinates and widen low-precision floating unions.
        union_dtype = all_xyxy.dtype
        if np.issubdtype(union_dtype, np.floating):
            union_dtype = np.promote_types(union_dtype, np.float32)
        elif not np.issubdtype(union_dtype, np.integer):
            union_dtype = np.dtype(np.float32)
        xyxy = np.array(
            [
                [
                    all_xyxy[:, 0].min(),
                    all_xyxy[:, 1].min(),
                    all_xyxy[:, 2].max(),
                    all_xyxy[:, 3].max(),
                ]
            ],
            dtype=union_dtype,
        )
        data = winner.data

    # Mask union via logical OR. Preserve CompactMask outputs without re-cropping
    # to the merged box, because source masks may legitimately extend outside it.
    masks = [d.mask for d in detections if d.mask is not None]
    if masks:
        if all(isinstance(m, CompactMask) for m in masks):
            compact_masks = cast(list[CompactMask], masks)
            mask = _compact_mask_union(compact_masks)
        else:
            dense_masks = [
                m.to_dense()
                if isinstance(m, CompactMask)
                else _as_dense_masks(cast(npt.NDArray[Any], m))
                for m in masks
            ]
            mask = np.logical_or.reduce(np.concatenate(dense_masks, axis=0))[np.newaxis]
    else:
        mask = None

    metadata = merge_metadata([d.metadata for d in detections])

    return Detections(
        xyxy=xyxy,
        mask=mask,
        confidence=confidence,
        class_id=winner.class_id,
        tracker_id=winner.tracker_id,
        data=data,
        metadata=metadata,
    )


def _validate_fields_both_defined_or_none(
    detections_1: Detections, detections_2: Detections
) -> None:
    """Verify that for each optional field in the Detections, both instances either have
    the field set to None or both have it set to non-None values.

    `data` field is ignored.

    Raises:
        ValueError: If one field is None and the other is not, for any of the fields.
    """
    attributes = get_instance_variables(detections_1)
    for attribute in attributes:
        value_1 = getattr(detections_1, attribute)
        value_2 = getattr(detections_2, attribute)

        if (value_1 is None) != (value_2 is None):
            raise ValueError(
                f"Field '{attribute}' should be consistently None or not None in both "
                "Detections."
            )
