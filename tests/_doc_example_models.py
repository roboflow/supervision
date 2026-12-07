"""Deterministic model outputs for the fenced example runner."""

from __future__ import annotations

import base64
import io
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
from PIL import Image

import supervision as sv
from supervision.config import CLASS_NAME_DATA_FIELD
from tests._doc_example_map_pages import (
    Tensor,
    inference_semantic_result,
    semantic_labels,
)
from tests.helpers import (
    _FakeDeepSparseResults,
    _FakeDetectron2Instances,
    _FakeMediapipeHandednessCategory,
    _FakeMediapipeLandmark,
    _FakeMediapipeResults,
    _FakeMMDetPredInstances,
    _FakeMMDetResults,
    _FakeNCNNObject,
    _FakeTensor,
    _FakeUltralyticsBoxes,
    _FakeUltralyticsResults,
    _FakeYoloNasKeyPoint,
    _FakeYoloNasKeyPointResults,
    _FakeYoloNasPrediction,
    _FakeYoloNasResults,
    _FakeYOLOv5Results,
)

_IMAGE_SHAPE = (24, 32)
_BOXES = np.array([[4, 5, 14, 17]], dtype=np.float32)
_CLASSES = np.array([0])
_SCORES = np.array([0.9], dtype=np.float32)
_POINTS = np.array([[[6, 8, 0.9], [8, 12, 0.8]]], dtype=np.float32)
_POLYGON = [[4, 5], [14, 5], [14, 17], [4, 17]]
_SEMANTIC_NAMES = {0: "background", 1: "road", 2: "sky"}
_COCO_POINTS = np.concatenate((_POINTS, np.zeros((1, 15, 3), dtype=np.float32)), axis=1)


def _object_mask(shape: tuple[int, int]) -> np.ndarray:
    """Rasterize the fixture box as a binary foreground mask."""
    mask = np.zeros(shape, dtype=bool)
    mask[5:17, 4:14] = True
    return mask


class _Tensor(_FakeTensor):
    """Keep the tensor operations used by example preprocessing and classification."""

    @property
    def dtype(self) -> np.dtype:
        """Expose the array's numeric type."""
        return self._arr.dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """Expose dimensions used to remove Ultralytics mask padding."""
        return self._arr.shape

    def unsqueeze(self, dim: int) -> _Tensor:
        """Insert the example's batch axis."""
        return _Tensor(np.expand_dims(self._arr, dim))

    def softmax(self, dim: int) -> _Tensor:
        """Convert logits into normalized probabilities along the requested axis."""
        values = np.exp(self._arr - self._arr.max(axis=dim, keepdims=True))
        return _Tensor(values / values.sum(axis=dim, keepdims=True))

    def detach(self) -> _Tensor:
        """Return the tensor, which never tracks gradients."""
        return self

    def to(self, device: str) -> _Tensor:
        """Keep the fixture tensor on its CPU device."""
        assert device == "cpu"
        return self

    def tolist(self) -> list[int]:
        """Expose the fixture dimensions as Python integers."""
        return [int(value) for value in self._arr]


class _YOLO:
    """Return one Ultralytics result whose shape follows the checkpoint task."""

    def __init__(self, checkpoint: str) -> None:
        """Record the checkpoint and expose the model's label mapping."""
        self.checkpoint = checkpoint
        self.names = {0: "person"}
        if "-cls" in checkpoint:
            self.names = {0: "dog", 1: "cat"}
        elif checkpoint == "yolo11s-seg.pt":
            self.names = {16: "dog"}
        self.model = SimpleNamespace(names=self.names)

    def __call__(
        self, image: object, imgsz: int | None = None, verbose: bool = True
    ) -> list[object]:
        """Build a nonempty result in the representation used by the connector."""
        if "-cls" in self.checkpoint:
            return [
                SimpleNamespace(
                    probs=SimpleNamespace(data=np.array([0.9, 0.1])), names=self.names
                )
            ]
        if "-depth" in self.checkpoint:
            depth = _Tensor(np.full(_IMAGE_SHAPE, 2.0, dtype=np.float32))
            return [SimpleNamespace(depth=SimpleNamespace(data=depth))]
        if "-sem" in self.checkpoint:
            shape = image.shape[:2] if isinstance(image, np.ndarray) else _IMAGE_SHAPE
            return [
                SimpleNamespace(
                    names=_SEMANTIC_NAMES,
                    semantic_mask=SimpleNamespace(data=Tensor(semantic_labels(shape))),
                )
            ]

        class_ids = np.array([next(iter(self.names))])
        boxes = _FakeUltralyticsBoxes(_BOXES.copy(), _SCORES.copy(), class_ids)
        if "-obb" in self.checkpoint:
            return [
                SimpleNamespace(
                    names=self.names,
                    obb=SimpleNamespace(
                        **vars(boxes),
                        xyxyxyxy=_FakeTensor(np.array([_POLYGON])),
                    ),
                )
            ]
        if "-pose" in self.checkpoint:
            keypoints = SimpleNamespace(
                xy=_FakeTensor(_COCO_POINTS[..., :2]),
                conf=_FakeTensor(_COCO_POINTS[..., 2]),
            )
            return [SimpleNamespace(boxes=boxes, names=self.names, keypoints=keypoints)]
        if "-seg" in self.checkpoint:
            shape = image.shape[:2] if isinstance(image, np.ndarray) else _IMAGE_SHAPE
            return [
                SimpleNamespace(
                    boxes=boxes,
                    names=self.names,
                    masks=SimpleNamespace(data=_Tensor(_object_mask(shape)[None])),
                    orig_shape=shape,
                )
            ]
        return [_FakeUltralyticsResults(boxes, self.names, length=1)]


class _RFDETR:
    """Return the same nonempty Supervision detection type as RF-DETR."""

    def __init__(self, resolution: int | None = None) -> None:
        """Accept the resolution selected by the tutorial."""
        assert resolution is None or resolution > 0

    def predict(
        self, image: np.ndarray | Image.Image, threshold: float = 0.5
    ) -> sv.Detections:
        """Predict one box with a stable class and confidence."""
        return sv.Detections(
            _BOXES.copy(),
            confidence=_SCORES.copy(),
            class_id=_CLASSES.copy(),
            data={CLASS_NAME_DATA_FIELD: np.array(["person"])},
        )


class _RFDETRSeg(_RFDETR):
    """Return a nonempty segmentation in the input image's resolution."""

    def predict(
        self, image: np.ndarray | Image.Image, threshold: float = 0.5
    ) -> sv.Detections:
        """Predict one COCO dog with a dense binary mask."""
        return sv.Detections(
            _BOXES.copy(),
            mask=_object_mask(np.asarray(image).shape[:2])[None],
            confidence=_SCORES.copy(),
            class_id=np.array([18]),
            data={CLASS_NAME_DATA_FIELD: np.array(["dog"])},
        )


class _RFDETRKeypoints:
    """Return the same nonempty Supervision pose type as RF-DETR's pose model."""

    def predict(self, image: np.ndarray, threshold: float = 0.5) -> sv.KeyPoints:
        """Predict one COCO pose with two visible joints."""
        return sv.KeyPoints(
            _COCO_POINTS[..., :2].copy(),
            keypoint_confidence=_COCO_POINTS[..., 2].copy(),
            class_id=_CLASSES.copy(),
            detection_confidence=_SCORES.copy(),
        )


class _Tracker:
    """Attach a stable track ID so examples run their tracking and drawing paths."""

    def __init__(
        self,
        track_activation_threshold: float,
        minimum_consecutive_frames: int,
        frame_rate: float = 30,
    ) -> None:
        """Accept the documented tracker settings used by the examples."""
        self.frame_rate = frame_rate

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Assign one numeric ID per example detection."""
        detections.tracker_id = np.arange(1, len(detections) + 1)
        return detections


class _Translation:
    """Expose the frame-to-reference coordinate interface used by zones."""

    def __init__(self, dx: float) -> None:
        """Store the horizontal shift relative to the reference frame."""
        self.offset = np.array([dx, 0.0])

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference points into the current frame."""
        return np.asarray(points + self.offset)

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points into the reference frame."""
        return np.asarray(points - self.offset)


class _MotionEstimator:
    """Supply a deterministic camera shift for each tutorial video frame."""

    def __init__(self) -> None:
        """Start at the unshifted reference frame."""
        self.frames = 0

    def update(self, frame: np.ndarray) -> _Translation:
        """Return the transform for the next frame."""
        transform = _Translation(float(self.frames))
        self.frames += 1
        return transform


class _InferenceModel:
    """Produce model-specific response fields consumed by the real adapters."""

    def __init__(self, model_id: str, api_key: str | None = None) -> None:
        """Record the requested model identifier."""
        self.model_id = model_id.lower()

    def infer(self, image: object) -> list[dict[str, Any]]:
        """Return the single-image response format of the selected model."""
        height, width = (
            image.shape[:2] if isinstance(image, np.ndarray) else _IMAGE_SHAPE
        )
        if "depth" in self.model_id:
            depth = np.linspace(0, 1, num=24 * 32, dtype=np.float32).reshape(
                _IMAGE_SHAPE
            )
            return [{"normalized_depth": depth}]
        if "-sem-" in self.model_id or "semantic" in self.model_id:
            return [inference_semantic_result((height, width))]

        prediction: dict[str, Any] = {
            "x": 9,
            "y": 11,
            "width": 10,
            "height": 12,
            "class": "person",
            "class_id": 0,
            "confidence": 0.9,
        }
        if "pose" in self.model_id:
            prediction["keypoints"] = [
                {"class_id": index, "x": x, "y": y, "confidence": score}
                for index, (x, y, score) in enumerate(_POINTS[0])
            ]
        if "seg" in self.model_id:
            prediction["points"] = [{"x": x, "y": y} for x, y in _POLYGON]
        if self.model_id == "yolov11s-seg-640":
            prediction.update({"class": "dog", "class_id": 16})
        return [
            {"image": {"width": width, "height": height}, "predictions": [prediction]}
        ]


class _InferenceHTTPClient:
    """Mimic local decoded Inference SDK results without a transport."""

    def __init__(self, api_url: str, api_key: str) -> None:
        """Accept the SDK connection settings shown in the examples."""
        self.api_url = api_url

    def infer(self, image: object, model_id: str) -> dict[str, Any]:
        """Return the single result directly, like the SDK."""
        return _InferenceModel(model_id).infer(image)[0]

    def depth_estimation(
        self,
        image: object,
        model_id: str,
        depth_map_format: str,
    ) -> dict[str, Any]:
        """Encode a depth result in the requested 16-bit PNG representation."""
        assert depth_map_format == "png16"
        depth = self.infer(image, model_id)["normalized_depth"]
        buffer = io.BytesIO()
        Image.fromarray((depth * 65535).astype(np.uint16)).save(buffer, format="PNG")
        return {"normalized_depth": base64.b64encode(buffer.getvalue()).decode("ascii")}


class _Batch(dict[str, _Tensor]):
    """A processor batch that expands as model arguments and stays on CPU."""

    def to(self, device: str) -> _Batch:
        """Return the CPU batch after verifying the requested device."""
        assert device == "cpu"
        return self


class _TransformerProcessor:
    """Support the example detection and pose postprocessing interfaces."""

    @classmethod
    def from_pretrained(
        cls, model_id: str, use_fast: bool = True
    ) -> _TransformerProcessor:
        """Build a processor without downloading weights or configuration."""
        return cls()

    def __call__(
        self,
        images: Image.Image,
        return_tensors: str,
        boxes: list[np.ndarray] | None = None,
    ) -> _Batch:
        """Prepare one image in a tensor batch."""
        assert return_tensors == "pt"
        return _Batch(pixel_values=_Tensor(np.asarray(images)).unsqueeze(0))

    def post_process_object_detection(
        self,
        outputs: object,
        target_sizes: _Tensor,
        threshold: float = 0.5,
    ) -> list[dict[str, _Tensor]]:
        """Return one detection using the Transformers tensor field names."""
        return [
            {
                "boxes": _Tensor(_BOXES.copy()),
                "scores": _Tensor(_SCORES.copy()),
                "labels": _Tensor(_CLASSES.copy()),
            }
        ]

    def post_process_pose_estimation(
        self,
        outputs: object,
        boxes: list[np.ndarray],
    ) -> list[list[dict[str, _Tensor]]]:
        """Return one image containing a pose result for its box."""
        assert boxes[0].shape == (1, 4)
        return [
            [
                {
                    "keypoints": _Tensor(_POINTS[0, :, :2]),
                    "scores": _Tensor(_POINTS[0, :, 2]),
                    "labels": _Tensor(np.arange(2)),
                }
            ]
        ]

    def post_process_panoptic_segmentation(
        self, outputs: object, target_sizes: list[tuple[int, int]]
    ) -> list[dict[str, Any]]:
        """Return a segment-ID map with one scored foreground object."""
        return [
            {
                "segmentation": _Tensor(_object_mask(shape).astype(np.int32)),
                "segments_info": [{"id": 1, "label_id": 0, "score": 0.9}],
            }
            for shape in target_sizes
        ]

    def post_process_semantic_segmentation(
        self, outputs: object, target_sizes: list[tuple[int, int]]
    ) -> list[Tensor]:
        """Return a class-ID map at each requested image size."""
        return [Tensor(semantic_labels(shape)) for shape in target_sizes]


class _TransformerModel:
    """Expose model configuration and hold model inputs for postprocessing."""

    config = SimpleNamespace(id2label={0: "person", 1: "joint"})

    @classmethod
    def from_pretrained(
        cls, model_id: str, device_map: str = "cpu"
    ) -> _TransformerModel:
        """Build a CPU model without downloading anything."""
        assert device_map == "cpu"
        return cls()

    def parameters(self) -> Iterator[SimpleNamespace]:
        """Locate the CPU device via the model parameter interface."""
        yield SimpleNamespace(device="cpu")

    def eval(self) -> _TransformerModel:
        """Return the model in inference mode."""
        return self

    def __call__(
        self, pixel_values: _Tensor, pixel_mask: _Tensor | None = None
    ) -> SimpleNamespace:
        """Produce a single query with logits and a box prediction."""
        return SimpleNamespace(
            logits=_Tensor(_SCORES[None]), pred_boxes=_Tensor(_BOXES[None])
        )


def metric_model_globals(image: np.ndarray) -> dict[str, object]:
    """Supply one DETR evaluation batch matching the documented loader format."""
    height, width = image.shape[:2]
    center_boxes = np.asarray(sv.xyxy_to_xywh(_BOXES), dtype=np.float32)
    center_boxes[:, :2] += center_boxes[:, 2:] / 2
    center_boxes /= np.array([width, height, width, height])
    return {
        "model": _TransformerModel(),
        "image_processor": _TransformerProcessor(),
        "TEST_DATALOADER": [
            {
                "pixel_values": _Tensor(image.transpose(2, 0, 1)[None]),
                "pixel_mask": _Tensor(np.ones((1, height, width), dtype=bool)),
                "labels": [
                    {
                        "orig_size": _Tensor(np.array([height, width])),
                        "boxes": _Tensor(center_boxes),
                        "class_labels": _Tensor(_CLASSES.copy()),
                    }
                ],
            }
        ],
    }


class _SemanticTransformerModel(_TransformerModel):
    """Expose the label mapping for semantic segmentation results."""

    config = SimpleNamespace(id2label=_SEMANTIC_NAMES)


class _MediaPipeLandmarker:
    """Reproduce the tasks API's context manager and normalized landmark results."""

    result_field: ClassVar[str] = "pose_landmarks"

    @classmethod
    def create_from_options(
        cls,
        options: SimpleNamespace,
    ) -> AbstractContextManager[_MediaPipeLandmarker]:
        """Yield a model instance without accessing its asset or GUI."""
        return nullcontext(cls())

    def detect(self, image: SimpleNamespace) -> _FakeMediapipeResults:
        """Generate one nonempty pose, face or hand in normalized coordinates."""
        landmarks = [
            [
                _FakeMediapipeLandmark(0.2, 0.3, 0.9),
                _FakeMediapipeLandmark(0.4, 0.5, 0.8),
            ]
        ]
        fields: dict[str, Any] = {self.result_field: landmarks}
        if self.result_field == "hand_landmarks":
            fields["handedness"] = [[_FakeMediapipeHandednessCategory("Left", 0.9)]]
        return _FakeMediapipeResults(**fields)


class _FaceLandmarker(_MediaPipeLandmarker):
    """Return face landmarks in the MediaPipe face result field."""

    result_field = "face_landmarks"


class _HandLandmarker(_MediaPipeLandmarker):
    """Return hand landmarks and handedness in the MediaPipe hand result fields."""

    result_field = "hand_landmarks"


def _preprocess(image: Image.Image) -> _Tensor:
    """Convert a PIL image to a channels-first model input."""
    return _Tensor(np.moveaxis(np.asarray(image, dtype=np.float32) / 255, -1, 0))


class _TimmModel:
    """Produce finite logits from a batched image input."""

    pretrained_cfg: ClassVar[dict[str, list[str]]] = {
        "label_names": ["dog", "cat", "rabbit"]
    }

    def eval(self) -> _TimmModel:
        """Return this inference-only model."""
        return self

    def __call__(self, batch: _Tensor) -> _Tensor:
        """Return one row of logits per input image."""
        return _Tensor(np.tile([2.0, 0.1, -0.5], (len(batch.numpy()), 1)))


def _clip_predict(image: _Tensor, text: _Tensor) -> tuple[_Tensor, _Tensor]:
    """Return matrices of image/text similarities in CLIP's output order."""
    logits = np.tile(np.arange(len(text.numpy()), dtype=float), (len(image.numpy()), 1))
    return _Tensor(logits), _Tensor(logits.T)


class _YoloNas:
    """Separate the shapes of the YOLO-NAS detection and pose predictions."""

    def __init__(self, model: str, pretrained_weights: str) -> None:
        """Distinguish the pose model from the detection model by its name."""
        self.pose = "pose" in model

    def to(self, device: str) -> _YoloNas:
        """Return the model on the CPU device."""
        assert device == "cpu"
        return self

    def predict(
        self,
        image: np.ndarray,
        conf: float,
    ) -> _FakeYoloNasKeyPointResults | list[_FakeYoloNasResults]:
        """Return poses or iterable detections as shown by SuperGradients."""
        if self.pose:
            pose = _FakeYoloNasKeyPoint(_POINTS.copy(), _SCORES.copy(), _CLASSES.copy())
            return _FakeYoloNasKeyPointResults(pose, ["person"])
        detection = _FakeYoloNasPrediction(
            _BOXES.copy(), _SCORES.copy(), _CLASSES.copy()
        )
        return [_FakeYoloNasResults(detection)]


def _tensorflow_predict(images: np.ndarray) -> dict[str, list[_Tensor]]:
    """Return normalized TensorFlow boxes with axis order yxyx."""
    height, width = images.shape[1:3]
    boxes = _BOXES[:, [1, 0, 3, 2]] / np.array([height, width, height, width])
    return {
        "detection_boxes": [_Tensor(boxes)],
        "detection_scores": [_Tensor(_SCORES.copy())],
        "detection_classes": [_Tensor(_CLASSES.copy())],
    }


def _detectron2_predict(image: np.ndarray) -> dict[str, _FakeDetectron2Instances]:
    """Provide both boxes and landmarks on the same Detectron2 instance."""
    instances = _FakeDetectron2Instances(_BOXES.copy(), _SCORES.copy(), _CLASSES.copy())
    instances.pred_keypoints = _Tensor(_POINTS.copy())  # type: ignore[attr-defined]
    return {"instances": instances}


class _Sam:
    """Load a synthetic SAM model without touching a checkpoint file."""

    def __init__(self, checkpoint: str) -> None:
        """Record the requested checkpoint path."""
        self.checkpoint = checkpoint

    def to(self, device: str) -> _Sam:
        """Validate the requested device and return the model."""
        assert device == "cpu"
        return self


class _SamMaskGenerator:
    """Generate one nonempty dense SAM mask."""

    def __init__(self, model: _Sam) -> None:
        """Record the model supplied to the mask generator."""
        self.model = model

    def generate(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return SAM's bbox, area and dense segmentation fields."""
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[5:17, 4:14] = True
        return [{"area": int(mask.sum()), "bbox": [4, 5, 10, 12], "segmentation": mask}]


class _Sam3:
    """Generate polygon predictions grouped by prompt like Inference SAM3."""

    def __init__(self, model_id: str, api_key: str) -> None:
        """Record the model name in lieu of initializing an endpoint."""
        self.model_id = model_id

    def segment_image(
        self,
        image: np.ndarray,
        prompts: list[SimpleNamespace],
        output_prob_thresh: float,
        format: str,  # noqa: A002 - parameter name from Inference SAM3
    ) -> dict[str, Any]:
        """Return a polygon mask and confidence for the first prompt."""
        assert prompts[0].type == "text"
        return {
            "prompt_results": [
                {
                    "prompt_index": 0,
                    "predictions": [
                        {"format": format, "masks": [_POLYGON], "confidence": 0.9},
                    ],
                }
            ]
        }


class _PaddleTrainer:
    """Produce PaddleDetection's numeric bbox column layout."""

    def __init__(self, cfg: object, mode: str) -> None:
        """Validate that the trainer is configured for inference."""
        assert mode == "test"

    def load_weights(self, weights: object) -> None:
        """Record the weights argument without opening a file."""
        self.weights = weights

    def predict(self, images: list[str]) -> list[dict[str, np.ndarray]]:
        """Return one nonempty bbox array per input image."""
        boxes = np.column_stack((_CLASSES, _SCORES, _BOXES))
        return [{"bbox": boxes.copy()} for _ in images]


class _Gemini:
    """Answer the VLM examples' content request with a local text response."""

    def generate_content(
        self,
        contents: object,
        generation_config: object = None,
        safety_settings: object = None,
        thinking_config: object = None,
    ) -> SimpleNamespace:
        """Return JSON text in the response's text field."""
        return SimpleNamespace(
            text='[{"box_2d": [100, 100, 400, 400], "label": "person"}]'
        )


_GEMINI_TYPES = SimpleNamespace(
    Part=SimpleNamespace(
        from_bytes=lambda data, mime_type: SimpleNamespace(
            data=data, mime_type=mime_type
        ),
        from_text=lambda text: SimpleNamespace(text=text),
    ),
    ThinkingConfig=SimpleNamespace,
)


def vlm_globals() -> dict[str, object]:
    """Supply the context assumed by the two Gemini request fragments."""
    return {
        "model": _Gemini(),
        "types": _GEMINI_TYPES,
        "prompt": "Locate the person",
        "generation_config": {"temperature": 0},
        "safety_settings": [],
    }


def _ncnn_predict(image: np.ndarray) -> list[_FakeNCNNObject]:
    """Produce one top-left-size rectangle in ncnn's result container."""
    return [_FakeNCNNObject(4, 5, 10, 12, 0.9, 0)]


def _ncnn_model(
    model: str,
    target_size: int,
    prob_threshold: float,
    nms_threshold: float,
    num_threads: int,
    use_gpu: bool,
) -> Callable[[np.ndarray], list[_FakeNCNNObject]]:
    """Provide the ncnn model callable returned by the example configuration."""
    return _ncnn_predict


def _module(modules: dict[str, ModuleType], name: str, **attrs: object) -> ModuleType:
    """Build a fake module and its parent package entries for Python imports."""
    if name not in modules:
        modules[name] = ModuleType(name)
        parent, _, child = name.rpartition(".")
        if parent:
            package = _module(modules, parent)
            package.__path__ = []
            setattr(package, child, modules[name])
    vars(modules[name]).update(attrs)
    return modules[name]


def model_modules() -> dict[str, ModuleType]:
    """Return the model-package replacements imported by fenced examples."""
    modules: dict[str, ModuleType] = {}
    _module(modules, "ultralytics", YOLO=_YOLO)
    _module(
        modules,
        "rfdetr",
        RFDETRSmall=_RFDETR,
        RFDETRMedium=_RFDETR,
        RFDETRKeypointPreview=_RFDETRKeypoints,
    )
    _module(
        modules, "rfdetr.detr", RFDETRSegSmall=_RFDETRSeg, RFDETRSegMedium=_RFDETRSeg
    )
    _module(
        modules, "trackers", ByteTrackTracker=_Tracker, MotionEstimator=_MotionEstimator
    )
    _module(modules, "inference", get_model=_InferenceModel)
    _module(modules, "inference.models.utils", get_roboflow_model=_InferenceModel)
    _module(modules, "inference_sdk", InferenceHTTPClient=_InferenceHTTPClient)
    _module(modules, "inference.models.sam3", SegmentAnything3=_Sam3)
    _module(
        modules, "inference.core.entities.requests.sam3", Sam3Prompt=SimpleNamespace
    )

    _module(
        modules,
        "torch",
        no_grad=nullcontext,
        tensor=lambda values: _Tensor(np.asarray(values)),
        stack=lambda tensors: _Tensor(np.stack([tensor.numpy() for tensor in tensors])),
        cuda=SimpleNamespace(is_available=lambda: False),
        hub=SimpleNamespace(
            load=lambda repository, model: (
                lambda image: _FakeYOLOv5Results(
                    np.column_stack((_BOXES, _SCORES, _CLASSES)),
                )
            )
        ),
    )
    _module(
        modules,
        "transformers",
        AutoImageProcessor=_TransformerProcessor,
        DetrImageProcessor=_TransformerProcessor,
        AutoProcessor=_TransformerProcessor,
        DetrForObjectDetection=_TransformerModel,
        DetrForSegmentation=_TransformerModel,
        RTDetrForObjectDetection=_TransformerModel,
        SegformerForSemanticSegmentation=_SemanticTransformerModel,
        VitPoseForPoseEstimation=_TransformerModel,
        pipeline=lambda task, model: (
            lambda image: {
                "predicted_depth": _Tensor(
                    np.full(_IMAGE_SHAPE, 0.6, dtype=np.float32)
                ),
            }
        ),
    )
    _module(
        modules,
        "mediapipe",
        Image=SimpleNamespace,
        ImageFormat=SimpleNamespace(SRGB=1),
    )
    _module(modules, "mediapipe.tasks", BaseOptions=SimpleNamespace)
    _module(
        modules,
        "mediapipe.tasks.vision",
        RunningMode=SimpleNamespace(IMAGE=1),
        PoseLandmarkerOptions=SimpleNamespace,
        PoseLandmarker=_MediaPipeLandmarker,
        FaceLandmarkerOptions=SimpleNamespace,
        FaceLandmarker=_FaceLandmarker,
        HandLandmarkerOptions=SimpleNamespace,
        HandLandmarker=_HandLandmarker,
    )

    _module(
        modules,
        "clip",
        load=lambda name, device="cpu": (_clip_predict, _preprocess),
        tokenize=lambda texts: _Tensor(np.array([[len(value)] for value in texts])),
    )
    _module(modules, "timm", create_model=lambda model_name, pretrained: _TimmModel())
    _module(
        modules,
        "timm.data",
        resolve_data_config=lambda overrides, model: dict(overrides),
        create_transform=lambda: _preprocess,
    )
    _module(modules, "super_gradients.training", models=SimpleNamespace(get=_YoloNas))
    _module(modules, "tensorflow")
    _module(modules, "tensorflow_hub", load=lambda handle: _tensorflow_predict)
    _module(
        modules,
        "deepsparse",
        Pipeline=SimpleNamespace(
            create=lambda task, model_path: (
                lambda image: _FakeDeepSparseResults(
                    [_BOXES.copy()],
                    [_SCORES.copy()],
                    [_CLASSES.copy()],
                )
            ),
        ),
    )
    _module(
        modules,
        "mmdet.apis",
        init_detector=lambda config, checkpoint, device: SimpleNamespace(device=device),
        inference_detector=lambda model, image: _FakeMMDetResults(
            _FakeMMDetPredInstances(_BOXES.copy(), _SCORES.copy(), _CLASSES.copy()),
        ),
    )
    _module(
        modules,
        "detectron2.model_zoo",
        get_config_file=lambda path: path,
        get_checkpoint_url=lambda path: path,
    )
    _module(
        modules,
        "detectron2.engine",
        DefaultPredictor=lambda config: _detectron2_predict,
    )
    _module(
        modules,
        "detectron2.config",
        get_cfg=lambda: SimpleNamespace(
            MODEL=SimpleNamespace(),
            merge_from_file=lambda path: None,
        ),
    )
    _module(
        modules,
        "segment_anything",
        sam_model_registry={"vit_h": _Sam},
        SamAutomaticMaskGenerator=_SamMaskGenerator,
    )
    _module(modules, "paddle")
    _module(modules, "ppdet.engine", Trainer=_PaddleTrainer)
    _module(
        modules,
        "ppdet.core.workspace",
        load_config=lambda path: SimpleNamespace(path=path),
    )
    _module(
        modules,
        "easyocr",
        Reader=lambda languages: SimpleNamespace(
            readtext=lambda image, paragraph=False: [
                (_POLYGON, "example") if paragraph else (_POLYGON, "example", 0.9)
            ],
        ),
    )
    _module(modules, "ncnn.model_zoo", get_model=_ncnn_model)
    _module(modules, "google.generativeai", types=_GEMINI_TYPES)
    return modules
