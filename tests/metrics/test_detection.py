from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pytest
from matplotlib import pyplot as plt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.dataset.core import DetectionDataset
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.metrics import Precision, Recall
from supervision.metrics.core import MetricTarget
from supervision.metrics.detection import (
    ConfusionMatrix,
    _mask_iou_batch_for_matching,
    _split_detections_by_outcome,
    _validate_input_tensors,
    detections_to_tensor,
)
from tests.helpers import (
    _create_detections,
    create_predictions_with_class_iou_tests,
    peak_traced_bytes,
)


class _MaskSubclass(np.ndarray):
    """Plain ndarray subclass standing in for memory-mapped mask stacks."""


def _required(values: np.ndarray | None) -> np.ndarray:
    """Narrow a ``Detections`` field that the test data always sets."""
    assert values is not None
    return values


def _call_confusion_matrix_from_tensors_masks() -> None:
    ConfusionMatrix.from_tensors(
        predictions=[np.zeros((1, 6), dtype=np.float32)],
        targets=[np.zeros((1, 5), dtype=np.float32)],
        classes=["box"],
        metric_target=MetricTarget.MASKS,
    )


def _call_confusion_matrix_evaluate_detection_batch_masks() -> None:
    ConfusionMatrix.evaluate_detection_batch(
        predictions=np.zeros((1, 6), dtype=np.float32),
        targets=np.zeros((1, 5), dtype=np.float32),
        num_classes=1,
        conf_threshold=0.3,
        iou_threshold=0.5,
        metric_target=MetricTarget.MASKS,
    )


def _call_detections_to_tensor_masks() -> None:
    """Ask ``detections_to_tensor`` for a mask tensor, which does not exist."""
    detections_to_tensor(
        Detections(
            xyxy=np.zeros((1, 4), dtype=np.float32),
            class_id=np.array([0]),
        ),
        metric_target=MetricTarget.MASKS,
    )


def _mask_detections(
    boxes: list[list[int]],
    class_id: list[int],
    confidence: list[float] | None = None,
    resolution: tuple[int, int] = (32, 32),
) -> Detections:
    """Detections whose masks are the filled rectangles given by ``boxes``."""
    masks = np.zeros((len(boxes), *resolution), dtype=bool)
    for index, (x_min, y_min, x_max, y_max) in enumerate(boxes):
        masks[index, y_min:y_max, x_min:x_max] = True
    return Detections(
        xyxy=np.array(boxes, dtype=np.float32),
        mask=masks,
        class_id=np.array(class_id),
        confidence=None if confidence is None else np.array(confidence),
    )


def _empty_detections_with_class_id() -> Detections:
    """Build `Detections.empty()` carrying an empty integer `class_id`."""
    detections = Detections.empty()
    detections.class_id = np.array([], dtype=np.int64)
    return detections


class TestDetectionMetrics:
    """Verify that detection metrics are computed accurately.

    Ensures that detection metrics (mAP, Conf. Matrix, etc.) are computed accurately.
    These metrics are the primary way users evaluate the performance of their models
    within the `supervision` ecosystem.
    """

    CLASSES: ClassVar[list[str]] = [str(class_id) for class_id in range(80)]
    NUM_CLASSES = len(CLASSES)

    PREDICTIONS = np.array(
        [
            [2254, 906, 2447, 1353, 0.90538, 0],
            [2049, 1133, 2226, 1371, 0.59002, 56],
            [727, 1224, 838, 1601, 0.51119, 39],
            [808, 1214, 910, 1564, 0.45287, 39],
            [6, 52, 1131, 2133, 0.45057, 72],
            [299, 1225, 512, 1663, 0.45029, 39],
            [529, 874, 645, 945, 0.31101, 39],
            [8, 47, 1935, 2135, 0.28192, 72],
            [2265, 813, 2328, 901, 0.2714, 62],
        ],
        dtype=np.float32,
    )

    TARGET_TENSORS: ClassVar[list[np.ndarray]] = [
        np.array(
            [
                [2254, 906, 2447, 1353, 0],
                [2049, 1133, 2226, 1371, 56],
                [727, 1224, 838, 1601, 39],
                [808, 1214, 910, 1564, 39],
                [6, 52, 1131, 2133, 72],
                [299, 1225, 512, 1663, 39],
                [529, 874, 645, 945, 39],
                [8, 47, 1935, 2135, 72],
                [2265, 813, 2328, 901, 62],
            ]
        )
    ]

    DETECTIONS = Detections(
        xyxy=PREDICTIONS[:, :4],
        confidence=PREDICTIONS[:, 4],
        class_id=PREDICTIONS[:, 5].astype(int),
    )
    CERTAIN_DETECTIONS = Detections(
        xyxy=PREDICTIONS[:, :4],
        confidence=np.ones(len(PREDICTIONS)),
        class_id=PREDICTIONS[:, 5].astype(int),
    )

    DETECTION_TENSORS: ClassVar[list[np.ndarray]] = [
        np.concatenate(
            [
                det.xyxy,
                np.expand_dims(_required(det.class_id), 1),
                np.expand_dims(_required(det.confidence), 1),
            ],
            axis=1,
        )
        for det in [DETECTIONS]
    ]
    CERTAIN_DETECTION_TENSORS: ClassVar[list[np.ndarray]] = [
        np.concatenate(
            [
                det.xyxy,
                np.expand_dims(_required(det.class_id), 1),
                np.ones((len(det), 1)),
            ],
            axis=1,
        )
        for det in [DETECTIONS]
    ]

    IDEAL_MATCHES = np.stack(
        [
            np.arange(len(PREDICTIONS)),
            np.arange(len(PREDICTIONS)),
            np.ones(len(PREDICTIONS)),
        ],
        axis=1,
    )

    @staticmethod
    def create_empty_conf_matrix(
        num_classes: int, do_add_dummy_class: bool = True
    ) -> np.ndarray:
        if do_add_dummy_class:
            num_classes += 1
        return np.zeros((num_classes, num_classes))

    @staticmethod
    def update_ideal_conf_matrix(
        conf_matrix: np.ndarray, class_ids: np.ndarray
    ) -> np.ndarray:
        for class_id, count in zip(*np.unique(class_ids, return_counts=True)):
            class_id = int(class_id)
            conf_matrix[class_id, class_id] += count
        return conf_matrix

    @staticmethod
    def worsen_ideal_conf_matrix(
        conf_matrix: np.ndarray, class_ids: np.ndarray | list[int]
    ) -> np.ndarray:
        for class_id in class_ids:
            class_id = int(class_id)
            conf_matrix[class_id, class_id] -= 1
            conf_matrix[class_id, 80] += 1
        return conf_matrix

    IDEAL_CONF_MATRIX = create_empty_conf_matrix(NUM_CLASSES)
    IDEAL_CONF_MATRIX = update_ideal_conf_matrix(IDEAL_CONF_MATRIX, PREDICTIONS[:, 5])

    GOOD_CONF_MATRIX = worsen_ideal_conf_matrix(IDEAL_CONF_MATRIX.copy(), [62, 72])

    BAD_CONF_MATRIX = worsen_ideal_conf_matrix(
        IDEAL_CONF_MATRIX.copy(), [62, 72, 72, 39, 39, 39, 39, 56]
    )

    @pytest.mark.parametrize(
        (
            "detections",
            "with_confidence",
            "metric_target",
            "expected_result",
            "exception",
        ),
        [
            (
                Detections.empty(),
                False,
                MetricTarget.BOXES,
                np.empty((0, 5), dtype=np.float32),
                DoesNotRaise(),
            ),  # empty detections; no confidence
            (
                Detections.empty(),
                True,
                MetricTarget.BOXES,
                np.empty((0, 6), dtype=np.float32),
                DoesNotRaise(),
            ),  # empty detections; with confidence
            (
                Detections.empty(),
                False,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                np.empty((0, 9), dtype=np.float32),
                DoesNotRaise(),
            ),  # empty OBB detections; no confidence
            (
                Detections.empty(),
                True,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                np.empty((0, 10), dtype=np.float32),
                DoesNotRaise(),
            ),  # empty OBB detections; with confidence
            (
                _create_detections(
                    xyxy=[[0, 0, 10, 10]], class_id=[0], confidence=[0.5]
                ),
                False,
                MetricTarget.BOXES,
                np.array([[0, 0, 10, 10, 0]], dtype=np.float32),
                DoesNotRaise(),
            ),  # single detection; no confidence
            (
                _create_detections(
                    xyxy=[[0, 0, 10, 10]], class_id=[0], confidence=[0.5]
                ),
                True,
                MetricTarget.BOXES,
                np.array([[0, 0, 10, 10, 0, 0.5]], dtype=np.float32),
                DoesNotRaise(),
            ),  # single detection; with confidence
            (
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.5], dtype=np.float32),
                    data={
                        "xyxyxyxy": np.array(
                            [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32
                        )
                    },
                ),
                False,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                np.array([[0, 0, 10, 0, 10, 10, 0, 10, 0]], dtype=np.float32),
                DoesNotRaise(),
            ),  # single OBB detection; no confidence
            (
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.5], dtype=np.float32),
                    data={
                        "xyxyxyxy": np.array(
                            [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32
                        )
                    },
                ),
                True,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                np.array([[0, 0, 10, 0, 10, 10, 0, 10, 0, 0.5]], dtype=np.float32),
                DoesNotRaise(),
            ),  # single OBB detection; with confidence
            (
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.5], dtype=np.float32),
                ),
                False,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                None,
                pytest.raises(ValueError, match="ORIENTED_BOUNDING_BOXES requested"),
            ),  # OBB requested but data missing
            (
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.5], dtype=np.float32),
                ),
                False,
                MetricTarget.MASKS,
                None,
                pytest.raises(ValueError, match=r"MetricTarget\.MASKS"),
            ),  # MASKS requested but not supported
            (
                _create_detections(
                    xyxy=[[0, 0, 10, 10], [0, 0, 20, 20]],
                    class_id=[0, 1],
                    confidence=[0.5, 0.2],
                ),
                False,
                MetricTarget.BOXES,
                np.array([[0, 0, 10, 10, 0], [0, 0, 20, 20, 1]], dtype=np.float32),
                DoesNotRaise(),
            ),  # multiple detections; no confidence
            (
                _create_detections(
                    xyxy=[[0, 0, 10, 10], [0, 0, 20, 20]],
                    class_id=[0, 1],
                    confidence=[0.5, 0.2],
                ),
                True,
                MetricTarget.BOXES,
                np.array(
                    [[0, 0, 10, 10, 0, 0.5], [0, 0, 20, 20, 1, 0.2]], dtype=np.float32
                ),
                DoesNotRaise(),
            ),  # multiple detections; with confidence
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    data={"xyxyxyxy": np.zeros((1, 4), dtype=np.float32)},
                ),
                False,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                None,
                pytest.raises(ValueError, match="Expected xyxyxyxy to contain"),
                id="obb-malformed-element-count",
            ),  # OBB data present but wrong element count (4 instead of 8)
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                    data={
                        "xyxyxyxy": np.array(
                            [[0, 0, 10, 0, 10, 10, 0, 10]], dtype=np.float32
                        )
                    },
                ),
                True,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                None,
                pytest.raises(ValueError, match="Detections with confidence"),
                id="obb-with-confidence-but-confidence-none",
            ),  # OBB + with_confidence=True but confidence is None
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=None,
                    data={
                        "xyxyxyxy": np.array(
                            [[0, 0, 10, 0, 10, 10, 0, 10]], dtype=np.float32
                        )
                    },
                ),
                False,
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                None,
                pytest.raises(ValueError, match="class_id"),
                id="obb-class-id-none",
            ),  # OBB + class_id=None
        ],
    )
    def test_detections_to_tensor(
        self,
        detections: Detections,
        with_confidence: bool,
        metric_target: MetricTarget,
        expected_result: np.ndarray | None,
        exception: AbstractContextManager[object],
    ) -> None:
        """Verify that Detections objects are correctly converted to NumPy tensors.

        Scenario: Converting Detections objects to NumPy tensors.
        Expected: Tensors are correctly formatted for consumption by metric functions,
        preserving coordinates, class IDs, and optionally confidence scores.
        """
        with exception:
            result = detections_to_tensor(
                detections=detections,
                with_confidence=with_confidence,
                metric_target=metric_target,
            )
            assert expected_result is not None
            np.testing.assert_allclose(result, expected_result, atol=1e-5)

    @pytest.mark.parametrize(
        "confidence_dtype",
        [np.float16, np.float32, np.float64, np.longdouble, np.int64],
    )
    def test_detections_to_tensor_dtype_follows_confidence(
        self, confidence_dtype: type[np.number]
    ) -> None:
        """The confidence column widens the tensor dtype by NumPy promotion."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([1], dtype=confidence_dtype),
        )

        result = detections_to_tensor(detections, with_confidence=True)

        assert result.dtype == np.result_type(np.float32, confidence_dtype)

    @pytest.mark.parametrize(
        (
            "predictions",
            "targets",
            "classes",
            "conf_threshold",
            "iou_threshold",
            "expected_result",
            "exception",
        ),
        [
            (
                DETECTION_TENSORS,
                TARGET_TENSORS,
                CLASSES,
                0.2,
                0.5,
                IDEAL_CONF_MATRIX,
                DoesNotRaise(),
            ),
            (
                [],
                [],
                CLASSES,
                0.2,
                0.5,
                create_empty_conf_matrix(NUM_CLASSES),
                DoesNotRaise(),
            ),
            (
                DETECTION_TENSORS,
                TARGET_TENSORS,
                CLASSES,
                0.3,
                0.5,
                GOOD_CONF_MATRIX,
                DoesNotRaise(),
            ),
            (
                DETECTION_TENSORS,
                TARGET_TENSORS,
                CLASSES,
                0.6,
                0.5,
                BAD_CONF_MATRIX,
                DoesNotRaise(),
            ),
            (
                [
                    np.array(
                        [
                            # correct detection of [0]
                            [0.0, 0.0, 3.0, 3.0, 0, 0.9],
                            # additional detection of [0] - FP
                            [0.1, 0.1, 3.0, 3.0, 0, 0.9],
                            # correct detection with incorrect class
                            [6.0, 1.0, 8.0, 3.0, 1, 0.8],
                            # incorrect detection - FP
                            [1.0, 6.0, 2.0, 7.0, 1, 0.8],
                            # incorrect detection with low IoU - FP
                            [1.0, 2.0, 2.0, 4.0, 1, 0.8],
                        ]
                    )
                ],
                [
                    np.array(
                        [  # [0] detected
                            [0.0, 0.0, 3.0, 3.0, 0],
                            # [1] undetected - FN
                            [2.0, 2.0, 5.0, 5.0, 1],
                            # [2] correct detection with incorrect class
                            [6.0, 1.0, 8.0, 3.0, 2],
                        ]
                    )
                ],
                CLASSES[:3],
                0.6,
                0.5,
                np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [1, 2, 0, 0]]),
                DoesNotRaise(),
            ),
            (
                [
                    np.array(
                        [
                            # correct detection of [0]
                            [0.0, 0.0, 3.0, 3.0, 0, 0.9],
                            # additional detection of [0] - FP
                            [0.1, 0.1, 3.0, 3.0, 0, 0.9],
                            # correct detection with incorrect class
                            [6.0, 1.0, 8.0, 3.0, 1, 0.8],
                            # incorrect detection - FP
                            [1.0, 6.0, 2.0, 7.0, 1, 0.8],
                            # incorrect detection with low IoU - FP
                            [1.0, 2.0, 2.0, 4.0, 1, 0.8],
                        ]
                    )
                ],
                [
                    np.array(
                        [
                            # [0] detected
                            [0.0, 0.0, 3.0, 3.0, 0],
                            # [1] undetected - FN
                            [2.0, 2.0, 5.0, 5.0, 1],
                            # [2] correct detection with incorrect class
                            [6.0, 1.0, 8.0, 3.0, 2],
                        ]
                    )
                ],
                CLASSES[:3],
                0.6,
                1.0,
                # Two predictions equal a target box, so they match at threshold 1.
                np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0], [1, 2, 0, 0]]),
                DoesNotRaise(),
            ),
            pytest.param(
                (DETECTION_TENSORS[0].astype(np.float64),),
                (TARGET_TENSORS[0].astype(np.float64),),
                CLASSES,
                0.2,
                0.5,
                IDEAL_CONF_MATRIX,
                DoesNotRaise(),
                id="tuple-inputs",
            ),
            pytest.param(
                [np.array([[0, 0, 1, 1, 0, 0.5]], dtype=np.float16)],
                [np.empty((0, 5), dtype=np.float16)],
                ["cell"],
                0.5001,
                0.5,
                np.zeros((2, 2), dtype=np.int32),
                DoesNotRaise(),
                id="float16-score-below-unrounded-threshold",
            ),
            pytest.param(
                [np.array([[0, 0, 1, 1, 0, 0.5]], dtype=np.float16)],
                [np.empty((0, 5), dtype=np.float16)],
                ["cell"],
                0.5,
                0.5,
                np.array([[0, 0], [1, 0]]),
                DoesNotRaise(),
                id="float16-score-at-threshold",
            ),
            pytest.param(
                [np.array([[0, 0, 1, 1, 0, 0.4999]], dtype=np.float32)],
                [np.empty((0, 5), dtype=np.float32)],
                ["cell"],
                0.5,
                0.5,
                np.zeros((2, 2), dtype=np.int32),
                DoesNotRaise(),
                id="float32-score-below-float16-rounding-boundary",
            ),
        ],
    )
    def test_from_tensors(
        self,
        predictions: Sequence[np.ndarray],
        targets: Sequence[np.ndarray],
        classes: list[str],
        conf_threshold: float,
        iou_threshold: float,
        expected_result: np.ndarray | None,
        exception: AbstractContextManager[object],
    ) -> None:
        """The confusion matrix matches the expected counts for any input sequence."""
        with exception:
            result = ConfusionMatrix.from_tensors(
                predictions=predictions,
                targets=targets,
                classes=classes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

        assert expected_result is not None
        assert result.matrix.diagonal().sum() == expected_result.diagonal().sum()
        assert np.array_equal(result.matrix, expected_result)

    @pytest.mark.parametrize(
        (
            "predictions",
            "targets",
            "num_classes",
            "conf_threshold",
            "iou_threshold",
            "expected_result",
            "exception",
        ),
        [
            (
                DETECTION_TENSORS[0],
                TARGET_TENSORS[0],
                NUM_CLASSES,
                0.2,
                0.5,
                IDEAL_CONF_MATRIX,
                DoesNotRaise(),
            )
        ],
    )
    def test_evaluate_detection_batch(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        num_classes: int,
        conf_threshold: float,
        iou_threshold: float,
        expected_result: np.ndarray | None,
        exception: AbstractContextManager[object],
    ) -> None:
        with exception:
            result = ConfusionMatrix.evaluate_detection_batch(
                predictions=predictions,
                targets=targets,
                num_classes=num_classes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

        assert expected_result is not None
        assert result.diagonal().sum() == result.sum()
        assert np.array_equal(result, expected_result)

    def test_evaluate_detection_batch_rejects_negative_class_ids(self) -> None:
        """Negative class ids must fail instead of indexing the matrix tail."""
        predictions = np.array([[0, 0, 10, 10, 0, 0.9]], dtype=np.float32)
        targets = np.array([[0, 0, 10, 10, -1]], dtype=np.float32)

        with pytest.raises(ValueError, match="Target class ids"):
            ConfusionMatrix.evaluate_detection_batch(
                predictions=predictions,
                targets=targets,
                num_classes=1,
                conf_threshold=0.3,
                iou_threshold=0.5,
            )

    def test_evaluate_detection_batch_rejects_overflowing_class_ids(self) -> None:
        """Large class ids must fail instead of overflowing through int16 casts."""
        predictions = np.array([[0, 0, 10, 10, 40000, 0.9]], dtype=np.float32)
        targets = np.zeros((0, 5), dtype=np.float32)

        with pytest.raises(ValueError, match="Prediction class ids"):
            ConfusionMatrix.evaluate_detection_batch(
                predictions=predictions,
                targets=targets,
                num_classes=1,
                conf_threshold=0.3,
                iou_threshold=0.5,
            )

    @pytest.mark.parametrize(
        ("matches", "expected_result", "exception"),
        [
            (
                IDEAL_MATCHES,
                IDEAL_MATCHES,
                DoesNotRaise(),
            )
        ],
    )
    def test_drop_extra_matches(
        self,
        matches: np.ndarray,
        expected_result: np.ndarray | None,
        exception: AbstractContextManager[object],
    ) -> None:
        with exception:
            result = ConfusionMatrix._drop_extra_matches(matches)

            assert expected_result is not None
            assert np.array_equal(result, expected_result)

    @pytest.mark.parametrize(
        (
            "predictions",
            "targets",
            "classes",
            "conf_threshold",
            "iou_threshold",
            "expected_result",
            "exception",
        ),
        [
            # Test 1: Class priority over IoU - correct class with lower IoU should win
            (
                [
                    _create_detections(  # Predicted bboxes
                        xyxy=[[0.1, 0.1, 2.1, 2.1], [0.0, 0.0, 2.0, 2.0]],
                        class_id=[0, 1],
                        confidence=[0.9, 0.95],
                    )
                ],
                [_create_detections(xyxy=[[0, 0, 2, 2]], class_id=[0])],  # GT bboxes
                ["0", "1", "2"],  # Class names
                0.5,  # Confidence Threshold
                0.5,  # IOU Threshold
                np.array(  # Expected confusion matrix
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 1.0, 0.0, 0.0],  # 1 FP:
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 2: Multiple overlapping predictions with different classes
            (
                [
                    _create_detections(
                        xyxy=[
                            [0.1, 0.1, 2.1, 2.1],
                            [0.2, 0.2, 2.2, 2.2],
                            [0.3, 0.3, 2.3, 2.3],
                            [4.1, 4.1, 6.1, 6.1],
                        ],
                        class_id=[0, 1, 2, 1],
                        confidence=[0.9, 0.8, 0.7, 0.85],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6]], class_id=[0, 1]
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP
                        [0.0, 1.0, 0.0, 0.0],  # 1 TP
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 1.0, 1.0, 0.0],  # 2 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 3: Confidence threshold filtering with edge cases
            (
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6], [8, 8, 10, 10]],
                        class_id=[0, 1, 2],
                        confidence=[0.6, 0.4, 0.8],  # middle one below threshold
                    )
                ],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6]], class_id=[0, 1]
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP
                        [0.0, 0.0, 0.0, 1.0],  # 1 FN (filtered by conf)
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 0.0, 1.0, 0.0],  # 1 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 4: IoU threshold boundary (IoU = 0.5625, slightly above threshold)
            (
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 1.5, 1.5],
                            [4, 4, 5.5, 5.5],
                        ],  # IoU = 0.5625 for both
                        class_id=[0, 1],
                        confidence=[0.9, 0.8],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6]], class_id=[0, 1]
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP (IoU exceeds threshold)
                        [0.0, 1.0, 0.0, 0.0],  # 1 TP (IoU exceeds threshold)
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 0.0, 0.0, 0.0],  # none
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 5: Chain of overlapping detections
            (
                [
                    _create_detections(
                        xyxy=[[0.1, 0.1, 2.1, 2.1], [1.9, 1.9, 3.9, 3.9]],
                        class_id=[0, 2],
                        confidence=[0.9, 0.8],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [1, 1, 3, 3], [2, 2, 4, 4]],
                        class_id=[0, 1, 2],
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP
                        [0.0, 0.0, 0.0, 1.0],  # 1 FN (no matching label)
                        [0.0, 0.0, 1.0, 0.0],  # 1 TP
                        [0.0, 0.0, 0.0, 0.0],  # none
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 6: All false positives (no ground truth)
            (
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6], [8, 8, 10, 10]],
                        class_id=[0, 1, 2],
                        confidence=[0.9, 0.8, 0.7],
                    )
                ],
                [
                    _create_detections(
                        xyxy=np.empty((0, 4)), class_id=np.array([], dtype=int)
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [0.0, 0.0, 0.0, 0.0],  # none
                        [1.0, 1.0, 1.0, 0.0],  # 3 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 7: Empty predictions and empty ground truth
            (
                [
                    _create_detections(
                        xyxy=np.empty((0, 4)),
                        class_id=np.array([], dtype=int),
                        confidence=np.array([], dtype=float),
                    )
                ],
                [
                    _create_detections(
                        xyxy=np.empty((0, 4)), class_id=np.array([], dtype=int)
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.zeros((4, 4)),
                DoesNotRaise(),
            ),
            # Test 8: Multi-class misclassifications
            (
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6], [10, 10, 12, 12]],
                        class_id=[0, 2, 1],
                        confidence=[0.9, 0.8, 0.7],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [4, 4, 6, 6], [8, 8, 10, 10]],
                        class_id=[0, 1, 2],
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 0.0, 0.0],  # 1 TP
                        [0.0, 0.0, 1.0, 0.0],  # 1 misclassified
                        [0.0, 0.0, 0.0, 1.0],  # 1 FN
                        [0.0, 1.0, 0.0, 0.0],  # 1 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 9: Complex multiple predictions with mixed results
            (
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [4, 4, 6, 6],
                            [8, 8, 10, 10],
                            [12, 12, 14, 14],
                            [16, 16, 18, 18],
                        ],
                        class_id=[0, 1, 1, 2, 2],
                        confidence=[0.9, 0.8, 0.7, 0.6, 0.5],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [4, 4, 6, 6],
                            [8, 8, 10, 10],
                            [12, 12, 14, 14],
                        ],
                        class_id=[0, 1, 2, 0],
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 1.0, 0.0],  # 1 TP and 1 misclassified
                        [0.0, 1.0, 0.0, 0.0],  # 1 TP
                        [0.0, 1.0, 0.0, 0.0],  # 1 misclassified
                        [0.0, 0.0, 1.0, 0.0],  # 1 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 10: Large complex example with confidence filtering
            (
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [4, 4, 6, 6],
                            [8, 8, 10, 10],
                            [12, 12, 14, 14],
                            [16, 16, 18, 18],
                            [18, 18, 20, 20],
                        ],
                        class_id=[0, 0, 1, 2, 1, 2],
                        confidence=[0.9, 0.8, 0.7, 0.6, 0.5, 0.4],  # last one filtered
                    )
                ],
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [4, 4, 6, 6],
                            [8, 8, 10, 10],
                            [12, 12, 14, 14],
                        ],
                        class_id=[0, 1, 2, 0],
                    )
                ],
                ["0", "1", "2"],
                0.5,  # conf_threshold filters out last prediction
                0.5,
                np.array(
                    [
                        [1.0, 0.0, 1.0, 0.0],  # 1 TP and 1 misclassified
                        [1.0, 0.0, 0.0, 0.0],  # 1 misclassified
                        [0.0, 1.0, 0.0, 0.0],  # 1 misclassified
                        [0.0, 1.0, 0.0, 0.0],  # 1 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 11: High counts with multiple TPs and misclassifications
            (
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [0, 3, 2, 5],
                            [0, 6, 2, 8],
                            [4, 0, 6, 2],
                            [4, 3, 6, 5],
                            [8, 0, 10, 2],
                            [12, 0, 14, 2],
                        ],
                        class_id=[0, 0, 0, 2, 2, 2, 0],
                        confidence=[0.95, 0.95, 0.95, 0.9, 0.9, 0.9, 0.8],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [0, 3, 2, 5],
                            [0, 6, 2, 8],
                            [4, 0, 6, 2],
                            [4, 3, 6, 5],
                            [8, 0, 10, 2],
                            [8, 3, 10, 5],
                        ],
                        class_id=[0, 0, 0, 1, 1, 2, 2],
                    )
                ],
                ["0", "1", "2"],
                0.5,
                0.5,
                np.array(
                    [
                        [3.0, 0.0, 0.0, 0.0],  # 3 TP
                        [0.0, 0.0, 2.0, 0.0],  # 2 misclassified
                        [0.0, 0.0, 1.0, 1.0],  # 1 TP, 1 FN
                        [1.0, 0.0, 0.0, 0.0],  # 1 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 12: Symmetric multi-class confusions with higher counts
            (
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [0, 4, 2, 6],
                            [4, 0, 6, 2],
                            [4, 4, 6, 6],
                            [8, 0, 10, 2],
                            [8, 4, 10, 6],
                            [12, 0, 14, 2],
                            [12, 4, 14, 6],
                        ],
                        class_id=[0, 0, 1, 1, 0, 0, 1, 1],
                        confidence=[0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8],
                    )
                ],
                [
                    _create_detections(
                        xyxy=[
                            [0, 0, 2, 2],
                            [0, 4, 2, 6],
                            [4, 0, 6, 2],
                            [4, 4, 6, 6],
                            [8, 0, 10, 2],
                            [8, 4, 10, 6],
                        ],
                        class_id=[0, 0, 1, 1, 2, 2],
                    )
                ],
                ["0", "1", "2"],  # Class names
                0.5,  # Confidence threshold
                0.5,  # IOU threshold
                np.array(
                    [
                        [2.0, 0.0, 0.0, 0.0],  # 2 TP
                        [0.0, 2.0, 0.0, 0.0],  # TP
                        [2.0, 0.0, 0.0, 0.0],  # 2 misclassified
                        [0.0, 2.0, 0.0, 0.0],  # 2 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 13: Empty Ground Truths
            (
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [0, 4, 2, 6]],
                        class_id=[0, 0],
                        confidence=[0.9, 0.9],
                    )
                ],
                [Detections.empty()],
                ["0", "1", "2"],  # Class names
                0.5,  # Confidence threshold
                0.5,  # IOU threshold
                np.array(
                    [
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [2.0, 0.0, 0.0, 0.0],  # 2 FP
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 14: Empty Detections
            (
                [Detections.empty()],
                [
                    _create_detections(
                        xyxy=[[0, 0, 2, 2], [0, 4, 2, 6]], class_id=[0, 0]
                    )
                ],
                ["0", "1", "2"],  # Class names
                0.5,  # Confidence threshold
                0.5,  # IOU threshold
                np.array(
                    [
                        [0.0, 0.0, 0.0, 2.0],  # 2 TP
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ]
                ),
                DoesNotRaise(),
            ),
            # Test 15: Symmetric multi-class confusions with higher counts
            (
                [Detections.empty()],
                [Detections.empty()],
                ["0", "1", "2"],  # Class names
                0.5,  # Confidence threshold
                0.5,  # IOU threshold
                np.array(
                    [
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ]
                ),
                DoesNotRaise(),
            ),
        ],
    )
    def test_confusion_matrix(
        self,
        predictions: list[Detections],
        targets: list[Detections],
        classes: list[str],
        conf_threshold: float,
        iou_threshold: float,
        expected_result: np.ndarray,
        exception: AbstractContextManager[object],
    ) -> None:
        with exception:
            confusion_matrix = ConfusionMatrix.from_detections(
                predictions=predictions,
                targets=targets,
                classes=classes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

        # Verify the confusion matrix matches expected
        # AssertionError if the two arrays are not equal
        np.testing.assert_array_equal(confusion_matrix.matrix, expected_result)

    def test_confusion_matrix_on_yolo_dataset(
        self, yolo_dataset_structure: dict[str, Any]
    ) -> None:
        """Test confusion matrix calculation on a YOLO-format dataset.

        This test verifies that the confusion matrix fix (considering both IoU AND class
        agreement) works correctly when applied to a dataset loaded from roboflow-format
        YOLO data. It creates a synthetic dataset with specific scenarios where
        predictions have high IoU but wrong class, ensuring only predictions with
        correct class are matched.
        """
        dataset_info = yolo_dataset_structure
        classes = ["dog", "cat", "person"]

        # Load dataset using supervision's YOLO loader
        dataset = DetectionDataset.from_yolo(
            images_directory_path=dataset_info["images_dir"],
            annotations_directory_path=dataset_info["labels_dir"],
            data_yaml_path=dataset_info["data_yaml_path"],
        )

        # Verify dataset loaded correctly
        assert len(dataset) == dataset_info["num_images"], (
            f"Dataset should have {dataset_info['num_images']} images, "
            f"but got {len(dataset)}. Dataset loading may have failed."
        )
        assert dataset.classes == classes, (
            f"Dataset classes should be {classes}, but got {dataset.classes}. "
            f"Check data.yaml parsing."
        )

        # Test confusion matrix with the dataset
        # Split the dataset to test split functionality
        train_dataset, test_dataset = dataset.split(
            split_ratio=0.5, random_state=42, shuffle=True
        )

        assert len(train_dataset) + len(test_dataset) == len(dataset), (
            f"Split datasets should sum to original dataset size ({len(dataset)}), "
            f"but got {len(train_dataset)} + {len(test_dataset)} = "
            f"{len(train_dataset) + len(test_dataset)}. Dataset split may be broken."
        )
        assert train_dataset.classes == classes, (
            "Train dataset should preserve class list after split"
        )
        assert test_dataset.classes == classes, (
            "Test dataset should preserve class list after split"
        )

        # Create predictions that test the IoU+class matching fix
        predictions = []
        targets = []

        for img_path, img, gt_detections in test_dataset:
            targets.append(gt_detections)
            predictions.append(
                create_predictions_with_class_iou_tests(gt_detections, len(classes))
            )

        # Calculate confusion matrix
        confusion_matrix = ConfusionMatrix.from_detections(
            predictions=predictions,
            targets=targets,
            classes=classes,
            conf_threshold=0.5,
            iou_threshold=0.5,
        )

        # Verify confusion matrix structure and basic properties
        n = len(classes) + 1
        assert confusion_matrix.matrix.shape == (n, n), (
            f"Expected shape ({n}, {n}), got {confusion_matrix.matrix.shape}"
        )

        # Count TPs (diagonal) and total ground truths
        total_gt = sum(len(t) for t in targets if len(t) > 0)
        total_tp = sum(confusion_matrix.matrix[i, i] for i in range(len(classes)))

        assert total_tp > 0, (
            f"No TPs found (TP={total_tp}, GT={total_gt}), matching is broken"
        )

        # Count FPs (last column) - should include wrong-class predictions
        total_fp = confusion_matrix.matrix[: len(classes), -1].sum()
        assert total_fp >= 0, f"FP count negative ({total_fp}), computation bug"

        # Verify IoU+class fix: wrong-class preds should become FPs,
        # not match GTs
        assert total_fp > 0 or total_tp == total_gt, (
            f"Expected FPs from wrong-class preds (got {total_fp}) or all GTs "
            f"matched (TP={total_tp}, GT={total_gt}). IoU+class fix may be broken: "
            f"wrong-class preds with high IoU might incorrectly match GTs."
        )

    def test_confusion_matrix_benchmark_saves_validation_visualizations(
        self,
        tmp_path: Path,
    ) -> None:
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        targets = Detections(
            xyxy=np.array([[2, 2, 12, 12], [18, 18, 28, 28]], dtype=np.float32),
            class_id=np.array([0, 1]),
        )
        predictions = Detections(
            xyxy=np.array([[2, 2, 12, 12], [4, 18, 12, 28]], dtype=np.float32),
            confidence=np.array([0.95, 0.88]),
            class_id=np.array([0, 1]),
        )

        class Dataset:
            classes: ClassVar[list[str]] = ["cat", "dog"]

            def __iter__(self) -> Iterator[tuple[str, np.ndarray, Detections]]:
                yield "sample.jpg", image, targets

        def callback(_: np.ndarray) -> Detections:
            return predictions

        confusion_matrix = ConfusionMatrix.benchmark(
            dataset=cast(DetectionDataset, Dataset()),
            callback=callback,
            save_directory_path=tmp_path,
        )

        saved_image_path = tmp_path / "sample.jpg"
        assert saved_image_path.exists()

        saved_image = cv2.imread(str(saved_image_path))
        assert saved_image is not None
        assert saved_image.shape[:2] == (64, 64)
        gt_panel = saved_image[:32, :32]
        tp_panel = saved_image[:32, 32:]
        fp_panel = saved_image[32:, :32]
        fn_panel = saved_image[32:, 32:]

        # Assert boxes are rendered in the expected panels, away from borders/dividers.
        assert np.any(gt_panel[2:13, 2:13] != 0)
        assert np.any(tp_panel[2:13, 2:13] != 0)
        # Rows 25-28 are below the panel title text; cols 4-9 are at the left edge
        # of the FP box [4,18,12,28] — non-zero only if the box is rendered.
        assert np.any(fp_panel[25:29, 4:9] != 0)
        # Rows 25-28 are below the panel title text; cols 18-23 are at the left
        # edge of the FN target box [18,18,28,28] — non-zero only if box rendered.
        assert np.any(fn_panel[25:29, 18:23] != 0)

        # Basic sanity that panels differ.
        assert not np.array_equal(gt_panel, tp_panel)
        assert not np.array_equal(gt_panel, fp_panel)
        assert not np.array_equal(gt_panel, fn_panel)
        assert not np.array_equal(tp_panel, fp_panel)
        assert not np.array_equal(tp_panel, fn_panel)
        assert not np.array_equal(fp_panel, fn_panel)

        assert confusion_matrix.matrix.shape == (3, 3)

    @pytest.mark.parametrize(
        ("predictions", "targets", "metric_target", "exception"),
        [
            (
                [np.zeros((1, 10), dtype=np.float32)],
                [np.zeros((1, 9), dtype=np.float32)],
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                DoesNotRaise(),
            ),
            (
                [np.zeros((1, 6), dtype=np.float32)],
                [np.zeros((1, 5), dtype=np.float32)],
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                pytest.raises(ValueError, match="Predictions must have shape"),
            ),
            (
                [np.zeros((1, 10), dtype=np.float32)],
                [np.zeros((1, 9), dtype=np.float32)],
                MetricTarget.BOXES,
                pytest.raises(ValueError, match="Predictions must have shape"),
            ),
            pytest.param(
                [np.zeros((1, 10), dtype=np.float32)],
                [np.zeros((1, 5), dtype=np.float32)],
                MetricTarget.ORIENTED_BOUNDING_BOXES,
                pytest.raises(ValueError, match="Targets must have shape"),
                id="obb-correct-pred-cols-wrong-target-cols",
            ),
        ],
    )
    def test_validate_input_tensors_obb(
        self,
        predictions: list[np.ndarray],
        targets: list[np.ndarray],
        metric_target: MetricTarget,
        exception: AbstractContextManager[object],
    ) -> None:
        with exception:
            _validate_input_tensors(predictions, targets, metric_target=metric_target)

    def test_confusion_matrix_obb(self) -> None:
        """Verify OBB support in ConfusionMatrix.

        Test scenarios:
        1. Perfect OBB overlap (Rotation Match)
        2. Rotation Sensitivity (Same AABB, different rotation)
        3. Regression (BOXES mode)
        """
        classes = ["box"]

        # Perfect OBB overlap
        # 45 degree rotated box
        obb_coords = np.array(
            [[[5, 0], [10, 5], [5, 10], [0, 5]]], dtype=np.float32
        )  # Diamond shape
        gt = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                class_id=np.array([0]),
                data={"xyxyxyxy": obb_coords},
            )
        ]
        pred = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                data={"xyxyxyxy": obb_coords},
            )
        ]

        cm_obb = ConfusionMatrix.from_detections(
            predictions=pred,
            targets=gt,
            classes=classes,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )
        # Expected TP = 1
        assert cm_obb.matrix[0, 0] == 1
        assert cm_obb.matrix.sum() == 1

        # Rotation Sensitivity
        # GT is 45 deg, Pred is axis-aligned box with same AABB
        aabb_coords = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32)
        pred_aabb = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                data={"xyxyxyxy": aabb_coords},
            )
        ]

        # In OBB mode, IoU between diamond and square is 0.5
        cm_sensitivity_obb = ConfusionMatrix.from_detections(
            predictions=pred_aabb,
            targets=gt,
            classes=classes,
            iou_threshold=0.6,  # Threshold higher than 0.5
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )
        # Expected FN=1, FP=1 (no match because IoU=0.5 < 0.6)
        assert cm_sensitivity_obb.matrix[0, 1] == 1  # FN
        assert cm_sensitivity_obb.matrix[1, 0] == 1  # FP

        # In BOXES mode, they match perfectly
        cm_sensitivity_boxes = ConfusionMatrix.from_detections(
            predictions=pred_aabb,
            targets=gt,
            classes=classes,
            iou_threshold=0.6,
            metric_target=MetricTarget.BOXES,
        )
        # Expected TP = 1
        assert cm_sensitivity_boxes.matrix[0, 0] == 1

        # Deterministic comparison: OBB IoU should be less than AABB IoU
        # Here OBB IoU is 0.5, AABB IoU is 1.0
        # We can verify this by checking that a threshold between them
        # differentiates behavior
        assert cm_sensitivity_obb.matrix[0, 0] == 0
        assert cm_sensitivity_boxes.matrix[0, 0] == 1

    def test_confusion_matrix_obb_regression_1760(self) -> None:
        """Regression for #1760: thin OBBs with same AABB must not match.

        Two thin bars (100 px long, 10 px wide) at 45° and -45° share an identical
        AABB (AABB IoU = 1.0), but their actual OBB overlap is only at the crossing
        centre (OBB IoU ≈ 0.05).

        With iou_threshold=0.5:
        - ORIENTED_BOUNDING_BOXES mode: no match → FP + FN (bug before fix: TP)
        - BOXES mode: AABB IoU=1.0 → TP (controls: confirms AABB path unbroken)

        A regression that swaps oriented_box_iou_batch back to box_iou_batch would
        flip the OBB assertion to TP, surfacing the exact bug from issue #1760.
        """
        classes = ["bar"]
        sq2 = np.float32(1.0 / np.sqrt(2))
        cx, cy = np.float32(100.0), np.float32(100.0)
        hl, hw = np.float32(50.0), np.float32(5.0)

        # Bar at 45°: length direction (sq2, sq2), width direction (-sq2, sq2)
        bar_45 = np.array(
            [
                [cx + (hl - hw) * sq2, cy + (hl + hw) * sq2],
                [cx + (hl + hw) * sq2, cy + (hl - hw) * sq2],
                [cx - (hl - hw) * sq2, cy - (hl + hw) * sq2],
                [cx - (hl + hw) * sq2, cy - (hl - hw) * sq2],
            ],
            dtype=np.float32,
        )
        # Bar at -45°: length direction (sq2, -sq2), width direction (sq2, sq2)
        bar_neg45 = np.array(
            [
                [cx + (hl + hw) * sq2, cy - (hl - hw) * sq2],
                [cx + (hl - hw) * sq2, cy - (hl + hw) * sq2],
                [cx - (hl + hw) * sq2, cy + (hl - hw) * sq2],
                [cx - (hl - hw) * sq2, cy + (hl + hw) * sq2],
            ],
            dtype=np.float32,
        )

        # Both bars share the same axis-aligned bounding box
        half_aabb = (hl + hw) * sq2
        shared_xyxy = np.array(
            [[cx - half_aabb, cy - half_aabb, cx + half_aabb, cy + half_aabb]],
            dtype=np.float32,
        )

        gt = [
            Detections(
                xyxy=shared_xyxy,
                class_id=np.array([0]),
                data={"xyxyxyxy": bar_45[np.newaxis]},
            )
        ]
        pred = [
            Detections(
                xyxy=shared_xyxy,
                class_id=np.array([0]),
                confidence=np.array([0.9], dtype=np.float32),
                data={"xyxyxyxy": bar_neg45[np.newaxis]},
            )
        ]

        # OBB mode: orthogonal bars barely overlap → FP and FN, not TP
        cm_obb = ConfusionMatrix.from_detections(
            predictions=pred,
            targets=gt,
            classes=classes,
            iou_threshold=0.5,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )
        assert cm_obb.matrix[0, 0] == 0  # no TP
        assert cm_obb.matrix[0, 1] == 1  # FN
        assert cm_obb.matrix[1, 0] == 1  # FP

        # BOXES mode: identical AABB → TP (controls that AABB path is intact)
        cm_boxes = ConfusionMatrix.from_detections(
            predictions=pred,
            targets=gt,
            classes=classes,
            iou_threshold=0.5,
            metric_target=MetricTarget.BOXES,
        )
        assert cm_boxes.matrix[0, 0] == 1
        assert cm_boxes.matrix.sum() == 1

    @pytest.mark.parametrize(
        ("pred_tensor", "target_tensor", "iou_threshold", "expected_matrix"),
        [
            pytest.param(
                np.array([[5, 0, 10, 5, 5, 10, 0, 5, 0, 0.9]], dtype=np.float32),
                np.array([[5, 0, 10, 5, 5, 10, 0, 5, 0]], dtype=np.float32),
                0.5,
                np.array([[1.0, 0.0], [0.0, 0.0]]),
                id="perfect_match_tp",
            ),
            pytest.param(
                np.array([[0, 0, 10, 0, 10, 10, 0, 10, 0, 0.9]], dtype=np.float32),
                np.array([[5, 0, 10, 5, 5, 10, 0, 5, 0]], dtype=np.float32),
                0.3,
                np.array([[1.0, 0.0], [0.0, 0.0]]),
                id="partial_obb_match_tp_at_threshold_0_3",
            ),
            pytest.param(
                np.array([[0, 0, 10, 0, 10, 10, 0, 10, 0, 0.9]], dtype=np.float32),
                np.array([[5, 0, 10, 5, 5, 10, 0, 5, 0]], dtype=np.float32),
                0.7,
                np.array([[0.0, 1.0], [1.0, 0.0]]),
                id="partial_obb_no_match_at_threshold_0_7",
            ),
        ],
    )
    def test_confusion_matrix_from_tensors_obb(
        self,
        pred_tensor: np.ndarray,
        target_tensor: np.ndarray,
        iou_threshold: float,
        expected_matrix: np.ndarray,
    ) -> None:
        """Direct from_tensors OBB end-to-end coverage with pre-built tensors."""
        cm = ConfusionMatrix.from_tensors(
            predictions=[pred_tensor],
            targets=[target_tensor],
            classes=["box"],
            iou_threshold=iou_threshold,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )
        np.testing.assert_array_equal(cm.matrix, expected_matrix)

    @pytest.mark.parametrize(
        "fn_call",
        [
            pytest.param(
                _call_confusion_matrix_from_tensors_masks,
                id="from_tensors",
            ),
            pytest.param(
                _call_confusion_matrix_evaluate_detection_batch_masks,
                id="evaluate_detection_batch",
            ),
            pytest.param(
                _call_detections_to_tensor_masks,
                id="detections_to_tensor",
            ),
        ],
    )
    def test_confusion_matrix_masks_rejected_by_tensor_entry_points(
        self, fn_call: Callable[[], None]
    ) -> None:
        """Masks have no tensor layout: the tensor entry points raise and point the
        caller at ``from_detections``."""
        with pytest.raises(ValueError, match=r"MetricTarget\.MASKS.*from_detections"):
            fn_call()

    def test_confusion_matrix_multiclass_obb(self) -> None:
        """Multi-class OBB: TP for exact match, FP+FN for rotation mismatch."""
        classes = ["box", "circle"]

        # Ground truth: class-0 diamond at [0,0,10,10], class-1 diamond at [20,20,30,30]
        gt = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
                class_id=np.array([0, 1]),
                data={
                    "xyxyxyxy": np.array(
                        [
                            [[5, 0], [10, 5], [5, 10], [0, 5]],
                            [[25, 20], [30, 25], [25, 30], [20, 25]],
                        ],
                        dtype=np.float32,
                    )
                },
            )
        ]
        # Predictions: class-0 same diamond (OBB IoU=1.0 → TP);
        #              class-1 axis-aligned square (OBB IoU=0.5 < threshold=0.6 → FP+FN)
        pred = [
            Detections(
                xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
                class_id=np.array([0, 1]),
                confidence=np.array([0.9, 0.8], dtype=np.float32),
                data={
                    "xyxyxyxy": np.array(
                        [
                            [[5, 0], [10, 5], [5, 10], [0, 5]],
                            [[20, 20], [30, 20], [30, 30], [20, 30]],
                        ],
                        dtype=np.float32,
                    )
                },
            )
        ]

        cm = ConfusionMatrix.from_detections(
            predictions=pred,
            targets=gt,
            classes=classes,
            iou_threshold=0.6,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )

        assert cm.matrix[0, 0] == 1  # TP class 0
        assert cm.matrix[1, 2] == 1  # FN class 1 (unmatched GT)
        assert cm.matrix[2, 1] == 1  # FP class 1 (unmatched pred)

    def test_confusion_matrix_metric_target_persistence_from_detections(self) -> None:
        """metric_target field reflects the value passed to from_detections."""
        xyxy = np.array([[0, 0, 10, 10]], dtype=np.float32)
        cm = ConfusionMatrix.from_detections(
            predictions=[
                Detections(
                    xyxy=xyxy, class_id=np.array([0]), confidence=np.array([0.9])
                )
            ],
            targets=[Detections(xyxy=xyxy, class_id=np.array([0]))],
            classes=["box"],
            metric_target=MetricTarget.BOXES,
        )
        assert cm.metric_target == MetricTarget.BOXES

    def test_confusion_matrix_metric_target_persistence_from_tensors(self) -> None:
        """metric_target field reflects the value passed to from_tensors."""
        cm = ConfusionMatrix.from_tensors(
            predictions=[np.array([[0, 0, 10, 10, 0, 0.9]], dtype=np.float32)],
            targets=[np.array([[0, 0, 10, 10, 0]], dtype=np.float32)],
            classes=["box"],
            metric_target=MetricTarget.BOXES,
        )
        assert cm.metric_target == MetricTarget.BOXES


class TestSplitDetectionsByOutcome:
    """Tests for _split_detections_by_outcome matching and filtering logic."""

    @pytest.mark.parametrize(
        ("predictions", "targets", "iou_threshold", "expected_counts"),
        [
            # Predictions with no confidence score pass threshold regardless.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=None,
                    class_id=np.array([0]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                0.5,
                (1, 0, 0),
                id="confidence-none-survives",
            ),
            # Predictions below conf_threshold are excluded, leaving only FN.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.2]),
                    class_id=np.array([0]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                0.5,
                (0, 0, 1),
                id="below-confidence-threshold-leaves-fn",
            ),
            # Spatially overlapping but class-mismatched pair gives FP + FN.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.9]),
                    class_id=np.array([0]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([1]),
                ),
                0.0,
                (0, 1, 1),
                id="cross-class-spatial-match-is-fp-and-fn",
            ),
            pytest.param(
                _empty_detections_with_class_id(),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
                    class_id=np.array([0, 1]),
                ),
                0.5,
                (0, 0, 2),
                id="empty-predictions-all-fn",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.9]),
                    class_id=np.array([0]),
                ),
                _empty_detections_with_class_id(),
                0.5,
                (0, 1, 0),
                id="empty-targets-all-fp",
            ),
        ],
    )
    def test_counts_each_outcome(
        self,
        predictions: Detections,
        targets: Detections,
        iou_threshold: float,
        expected_counts: tuple[int, int, int],
    ) -> None:
        """Matching and confidence filtering decide TP, FP and FN counts."""
        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.5, iou_threshold
        )

        assert (len(tp), len(fp), len(fn)) == expected_counts

    @pytest.mark.parametrize(
        ("predictions", "targets"),
        [
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=None,
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                id="predictions-class-id-none",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=None,
                ),
                id="targets-class-id-none",
            ),
        ],
    )
    def test_class_id_none_raises_value_error(
        self, predictions: Detections, targets: Detections
    ) -> None:
        """Missing class_id on either input raises ValueError."""
        with pytest.raises(ValueError, match="class_id"):
            _split_detections_by_outcome(predictions, targets, 0.5, 0.5)


class TestConfusionMatrixPlot:
    """Tests for ConfusionMatrix.plot rendering."""

    @pytest.mark.parametrize(
        "normalize",
        [
            pytest.param(False, id="raw-counts"),
            pytest.param(True, id="normalized"),
        ],
    )
    def test_plot_returns_figure(self, normalize: bool) -> None:
        """Plot() must not crash on the integer matrix produced by from_tensors."""
        targets = [
            np.array(
                [
                    [0.0, 0.0, 3.0, 3.0, 0],
                    [6.0, 1.0, 8.0, 3.0, 1],
                ],
                dtype=np.float32,
            )
        ]
        predictions = [
            np.array(
                [
                    [0.0, 0.0, 3.0, 3.0, 0, 0.9],
                ],
                dtype=np.float32,
            )
        ]
        confusion_matrix = ConfusionMatrix.from_tensors(
            predictions=predictions,
            targets=targets,
            classes=["person", "dog"],
        )

        fig = confusion_matrix.plot(normalize=normalize)

        assert fig is not None
        plt.close(fig)

    @pytest.mark.parametrize(
        ("matrix", "expected"),
        [
            pytest.param(
                # All 10 cats are found, half of the 10 dogs are predicted as cat.
                [[10, 0, 0], [5, 5, 0], [0, 0, 0]],
                [[1.0, np.nan, np.nan], [0.5, 0.5, np.nan], [np.nan, np.nan, np.nan]],
                id="misclassified-targets",
            ),
            pytest.param(
                # Missed targets land in the FN column, unmatched predictions in
                # the FP row.
                [[8, 0, 2], [0, 6, 4], [3, 7, 0]],
                [[0.8, np.nan, 0.2], [np.nan, 0.6, 0.4], [0.3, 0.7, np.nan]],
                id="with-fn-and-fp",
            ),
        ],
    )
    def test_normalized_rows_show_share_of_each_target_class(
        self, matrix: list[list[int]], expected: list[list[float]]
    ) -> None:
        """Non-empty normalized rows are split over predicted columns and sum to 1."""
        confusion_matrix = ConfusionMatrix(
            matrix=np.array(matrix, dtype=np.int32),
            classes=["cat", "dog"],
            conf_threshold=0.3,
            iou_threshold=0.5,
        )

        fig = confusion_matrix.plot(normalize=True)
        plotted = np.asarray(fig.axes[0].images[0].get_array().filled(np.nan))

        np.testing.assert_allclose(plotted, np.array(expected), atol=1e-6)
        plt.close(fig)

    @pytest.mark.parametrize("num_counts", [200, 201])
    def test_normalized_row_keeps_every_small_share_visible(
        self, num_counts: int
    ) -> None:
        """A row of many single counts keeps every positive share in the heatmap."""
        matrix = np.zeros((201, 201), dtype=np.int32)
        matrix[0, :num_counts] = 1
        confusion_matrix = ConfusionMatrix(
            matrix=matrix,
            classes=[f"class-{index}" for index in range(200)],
            conf_threshold=0.3,
            iou_threshold=0.5,
        )

        fig = confusion_matrix.plot(normalize=True)
        plotted = np.asarray(fig.axes[0].images[0].get_array().filled(np.nan))

        np.testing.assert_allclose(plotted[0, :num_counts], 1 / num_counts)
        plt.close(fig)

    def test_normalized_share_below_cutoff_has_no_text(self) -> None:
        """A share too small to print stays in the heatmap without a text label."""
        confusion_matrix = ConfusionMatrix(
            matrix=np.array([[999, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=np.int32),
            classes=["cat", "dog"],
            conf_threshold=0.3,
            iou_threshold=0.5,
        )

        fig = confusion_matrix.plot(normalize=True)
        ax = fig.axes[0]
        plotted = np.asarray(ax.images[0].get_array().filled(np.nan))

        assert plotted[0, 1] == pytest.approx(0.001)
        assert [text.get_text() for text in ax.texts] == ["1.00"]
        plt.close(fig)


class TestConfusionMatrixMatching:
    """Which pairs ``ConfusionMatrix`` matches, and which empty inputs it takes."""

    @pytest.mark.parametrize(
        ("metric_target", "size", "height", "threshold"),
        [
            pytest.param(MetricTarget.BOXES, 32, 10, 0.5, id="box"),
            pytest.param(MetricTarget.MASKS, 32, 10, 0.5, id="mask"),
            pytest.param(MetricTarget.MASKS, 32, 13, 0.65, id="mask-rounds-down"),
            pytest.param(
                MetricTarget.MASKS, 512, 13, 0.65, id="large-mask-rounds-down"
            ),
        ],
    )
    def test_iou_equal_to_threshold_matches(
        self, metric_target: MetricTarget, size: int, height: int, threshold: float
    ) -> None:
        """Exact IoU ties match even when float32 division rounds down."""
        predictions = _mask_detections([[0, 0, 5, height]], [0], [0.9], (size, size))
        targets = _mask_detections([[0, 0, 5, 20]], [0], resolution=(size, size))
        # A looser target box puts box IoU below the mask threshold.
        targets.xyxy[0, 3] = 25 if metric_target == MetricTarget.MASKS else 20

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            iou_threshold=threshold,
            metric_target=metric_target,
        )
        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.3, threshold, metric_target
        )

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])
        assert (len(tp), len(fp), len(fn)) == (1, 0, 0)

    @pytest.mark.parametrize(
        ("metric_target", "prediction_height", "iou_threshold"),
        [
            pytest.param(MetricTarget.BOXES, 7, 0.7, id="box-python-float"),
            pytest.param(MetricTarget.BOXES, 7, np.float64(0.7), id="box-numpy-float"),
            pytest.param(MetricTarget.MASKS, 6, 0.75, id="mask-python-float"),
            pytest.param(
                MetricTarget.MASKS, 6, np.float64(0.75), id="mask-numpy-float"
            ),
        ],
    )
    def test_threshold_type_does_not_change_tie(
        self, metric_target: MetricTarget, prediction_height: int, iou_threshold: float
    ) -> None:
        """A NumPy threshold matches the same computed IoU tie as a Python float."""
        target_height = 10 if metric_target == MetricTarget.BOXES else 8
        predictions = _mask_detections([[0, 0, 10, prediction_height]], [0], [0.9])
        targets = _mask_detections([[0, 0, 10, target_height]], [0])
        # The mask case ties at 6/8 but its boxes overlap by only 6/10.
        targets.xyxy[0, 3] = 10

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            iou_threshold=iou_threshold,
            metric_target=metric_target,
        )

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    def test_cutoff_above_half_overlap_rejects_pair(
        self, metric_target: MetricTarget
    ) -> None:
        """A cutoff just above the actual overlap still rejects the pair."""
        predictions = _mask_detections([[0, 0, 10, 5]], [0], [0.9])
        targets = _mask_detections([[0, 0, 10, 10]], [0])
        threshold = 0.50000001

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            iou_threshold=threshold,
            metric_target=metric_target,
        )
        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.3, threshold, metric_target
        )

        np.testing.assert_array_equal(cm.matrix, [[0, 1], [1, 0]])
        assert (len(tp), len(fp), len(fn)) == (0, 1, 1)

    def test_compact_mask_cutoff_preserves_float64_overlap(self) -> None:
        """A compact mask ratio just below the sweep cutoff stays below it."""
        image_shape = (4097, 4096)
        prediction_mask = CompactMask.from_crops(
            [np.ones((1, 3), dtype=bool)], np.array([[0, 0]]), image_shape
        )
        target_mask = CompactMask.from_crops(
            [np.ones((1, 5), dtype=bool)], np.array([[0, 0]]), image_shape
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, 3, 1]]),
            mask=prediction_mask,
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 5, 1]]), mask=target_mask, class_id=np.array([0])
        )
        threshold = float(np.float32(0.6))

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            iou_threshold=threshold,
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(cm.matrix, [[0, 1], [1, 0]])

    @pytest.mark.parametrize("has_fields", [False, True])
    def test_accepts_empty_detections_subclass(self, has_fields: bool) -> None:
        """Scoring an empty input does not call its subclass constructor again."""

        class EmptyPrediction(Detections):
            """Model an empty prediction whose constructor accepts no field keywords."""

            def __init__(self) -> None:
                """Initialize an empty prediction with optional scoring fields."""
                super().__init__(
                    xyxy=np.empty((0, 4)),
                    class_id=np.empty(0, dtype=int) if has_fields else None,
                    confidence=np.empty(0) if has_fields else None,
                )

        predictions = EmptyPrediction()
        targets = _mask_detections([[0, 0, 10, 10]], [0])

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions], targets=[targets], classes=["box"]
        )

        np.testing.assert_array_equal(cm.matrix, [[0, 1], [0, 0]])
        assert (predictions.class_id is not None) is has_fields
        assert (predictions.confidence is not None) is has_fields

    def test_empty_input_keeps_fields_in_panels(self) -> None:
        """An empty prediction keeps its mask in the validation panel selections."""
        predictions = Detections(
            xyxy=np.empty((0, 4)), mask=np.empty((0, 10, 10), dtype=bool)
        )
        targets = _mask_detections([[0, 0, 10, 10]], [0])

        tp, fp, _ = _split_detections_by_outcome(predictions, targets, 0.3, 0.5)

        assert tp.mask is not None
        assert fp.mask is not None

    def test_panels_round_boxes_like_matrix(self) -> None:
        """Validation panels and matrix agree on a box a hair below the threshold."""
        predictions = Detections(
            xyxy=np.array([[100, 0, 104.999999, 10]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        targets = Detections(
            xyxy=np.array([[100, 0, 110, 10]], dtype=np.float64),
            class_id=np.array([0]),
        )

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions], targets=[targets], classes=["box"]
        )
        tp, fp, fn = _split_detections_by_outcome(predictions, targets, 0.3, 0.5)

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])
        assert (len(tp), len(fp), len(fn)) == (1, 0, 0)

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    def test_zero_overlap_never_matches(self, metric_target: MetricTarget) -> None:
        """A threshold of zero still needs some overlap to match."""
        predictions = _mask_detections([[20, 20, 30, 30]], [0], [0.9])
        targets = _mask_detections([[0, 0, 10, 10]], [0])

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            iou_threshold=0.0,
            metric_target=metric_target,
        )
        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.3, 0.0, metric_target
        )

        np.testing.assert_array_equal(cm.matrix, [[0, 1], [1, 0]])
        assert (len(tp), len(fp), len(fn)) == (0, 1, 1)

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    @pytest.mark.parametrize(
        ("empty_side", "expected"),
        [
            pytest.param("predictions", [[0, 1], [0, 0]], id="empty-predictions"),
            pytest.param("targets", [[0, 0], [1, 0]], id="empty-targets"),
        ],
    )
    def test_accepts_bare_empty_detections(
        self,
        empty_side: str,
        expected: list[list[int]],
        metric_target: MetricTarget,
    ) -> None:
        """An input with no rows needs no `class_id` or `confidence`."""
        inputs = {
            "predictions": _mask_detections([[0, 0, 10, 10]], [0], [0.9]),
            "targets": _mask_detections([[0, 0, 10, 10]], [0]),
        }
        inputs[empty_side] = Detections(xyxy=np.empty((0, 4)))

        cm = ConfusionMatrix.from_detections(
            predictions=[inputs["predictions"]],
            targets=[inputs["targets"]],
            classes=["box"],
            metric_target=metric_target,
        )
        tp, fp, fn = _split_detections_by_outcome(
            inputs["predictions"], inputs["targets"], 0.3, 0.5, metric_target
        )

        np.testing.assert_array_equal(cm.matrix, expected)
        assert [len(tp), len(fp), len(fn)] == [0, expected[1][0], expected[0][1]]


def _crowd_scene(
    predicted: list[list[int]], predicted_class: list[int], flag: str = "iscrowd"
) -> tuple[Detections, Detections]:
    """One plain target and one flagged region, with the given predictions."""
    targets = _mask_detections([[0, 0, 10, 10], [12, 12, 30, 30]], [0, 0])
    targets.data[flag] = np.array([0, 1])
    predictions = _mask_detections(
        predicted, predicted_class, [0.9 - 0.1 * i for i in range(len(predicted))]
    )
    return predictions, targets


class TestConfusionMatrixIgnoredTargets:
    """How ``ConfusionMatrix`` treats crowd and ignored targets."""

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    @pytest.mark.parametrize(
        ("flag", "predicted", "predicted_class", "expected"),
        [
            pytest.param(
                "iscrowd",
                [[0, 0, 10, 10]],
                [0],
                [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
                id="unpredicted-crowd-is-no-miss",
            ),
            pytest.param(
                "iscrowd",
                [[0, 0, 10, 10], [13, 13, 18, 18], [20, 20, 25, 25]],
                [0, 0, 0],
                [[1, 0, 0], [0, 0, 0], [0, 0, 0]],
                id="crowd-absorbs-several-small-predictions",
            ),
            pytest.param(
                "iscrowd",
                [[13, 13, 18, 18]],
                [1],
                [[0, 0, 1], [0, 0, 0], [0, 1, 0]],
                id="other-class-in-crowd-stays-false-positive",
            ),
            pytest.param(
                "ignore",
                [[12, 12, 30, 30], [12, 12, 30, 30]],
                [0, 0],
                [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
                id="ignored-target-absorbs-one-prediction",
            ),
        ],
    )
    def test_flagged_targets_leave_the_counts(
        self,
        flag: str,
        predicted: list[list[int]],
        predicted_class: list[int],
        expected: list[list[int]],
        metric_target: MetricTarget,
    ) -> None:
        """A flagged target is never a miss and absorbs same-class predictions."""
        predictions, targets = _crowd_scene(predicted, predicted_class, flag)

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["a", "b"],
            metric_target=metric_target,
        )

        np.testing.assert_array_equal(cm.matrix, expected)

    def test_column_shaped_flags_are_read_per_row(self) -> None:
        """Flags stored as `(N, 1)` mark the same targets as `(N,)`."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        targets.data["iscrowd"] = np.asarray(targets.data["iscrowd"])[:, None]

        cm = ConfusionMatrix.from_detections([predictions], [targets], ["a"])

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])

    def test_flat_oriented_corners_with_crowd_target(self) -> None:
        """Corners stored flat as `(N, 8)` work beside a crowd target."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10], [13, 13, 18, 18]], [0, 0])
        for rows in (predictions, targets):
            x_min, y_min, x_max, y_max = rows.xyxy.T
            rows.data["xyxyxyxy"] = np.stack(
                [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max], axis=1
            )

        cm = ConfusionMatrix.from_detections(
            [predictions],
            [targets],
            ["a"],
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])

    def test_oriented_crowd_keeps_narrow_integer_region(self) -> None:
        """A narrow integer crowd region can absorb a nearby floating oriented box."""
        origin = 2**54
        predictions, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        targets = targets.select([1])
        targets.data["xyxyxyxy"] = np.array(
            [[origin + 1, 0, origin + 2, 0, origin + 2, 1, origin + 1, 1]],
            dtype=np.int64,
        )
        predictions.data["xyxyxyxy"] = np.array(
            [[origin, 0, origin + 4, 0, origin + 4, 1, origin, 1]],
            dtype=np.longdouble,
        )

        result = ConfusionMatrix.from_detections(
            [predictions],
            [targets],
            ["a"],
            iou_threshold=0.25,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )

        np.testing.assert_array_equal(result.matrix, [[0, 0], [0, 0]])

    def test_ignored_oriented_target_requires_eight_coordinates(self) -> None:
        """A malformed ignored target raises even when predictions are empty."""
        targets = _mask_detections([[0, 0, 10, 10]], [0])
        targets.data = {"ignore": np.array([True]), "xyxyxyxy": targets.xyxy}

        with pytest.raises(ValueError, match="xyxyxyxy to contain 8 elements"):
            ConfusionMatrix.from_detections(
                predictions=[Detections.empty()],
                targets=[targets],
                classes=["a"],
                metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
            )

    def test_mask_resolution_is_checked_before_rows_are_dropped(self) -> None:
        """A mismatch raises even when no prediction passes the threshold."""
        predictions = _mask_detections(
            [[0, 0, 10, 10]], [0], [0.1], resolution=(16, 16)
        )
        _, targets = _crowd_scene([[0, 0, 10, 10]], [0])

        with pytest.raises(ValueError, match="resolution"):
            ConfusionMatrix.from_detections(
                [predictions], [targets], ["a"], metric_target=MetricTarget.MASKS
            )

    @pytest.mark.parametrize("class_id", [-1, 5, 2**32])
    def test_invalid_class_of_an_ignored_target_is_rejected(
        self, class_id: int
    ) -> None:
        """A row that is dropped is still checked against the class list."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        targets.class_id = np.array([0, class_id])

        with pytest.raises(ValueError, match="class ids must be in"):
            ConfusionMatrix.from_detections([predictions], [targets], ["a"])

    def test_longdouble_predictions_beside_integer_crowd(self) -> None:
        """Extended precision boxes are compared with integer crowd boxes."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        big = 2**60
        targets.xyxy = np.array(
            [[0, 0, 10, 10], [big, big, big + 10, big + 10]], dtype=np.int64
        )
        predictions.xyxy = np.asarray(predictions.xyxy, dtype=np.longdouble)

        cm = ConfusionMatrix.from_detections([predictions], [targets], ["a"])

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])

    def test_crowd_does_not_take_a_match_lost_to_rounding(self) -> None:
        """A pair the matrix matches after rounding stays with its plain target."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        edge = 1e8
        targets.xyxy = np.array(
            [[edge, 0, edge + 16, 10], [edge, 0, edge + 40, 20]], dtype=np.float64
        )
        # Below half of the target in float64, exactly half once rounded to float32.
        predictions.xyxy = np.array([[edge, 0, edge + 7, 10]], dtype=np.float64)

        cm = ConfusionMatrix.from_detections([predictions], [targets], ["a"])

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [0, 0]])

    def test_half_precision_crowd_does_not_grow(self) -> None:
        """A prediction touching a half precision crowd region stays counted."""
        predictions, targets = _crowd_scene([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 0])
        # The region is 2051 wide, which half precision rounds up to 2052.
        targets.xyxy = np.array([[0, 0, 10, 10], [3, 0, 2054, 10]], dtype=np.float16)
        predictions.xyxy = np.array(
            [[0, 0, 10, 10], [2054, 0, 2056, 10]], dtype=np.float16
        )

        cm = ConfusionMatrix.from_detections([predictions], [targets], ["a"])

        np.testing.assert_array_equal(cm.matrix, [[1, 0], [1, 0]])

    def test_counts_agree_with_panels_and_recall(self) -> None:
        """Matrix, validation panels and `Recall` count the same outcomes."""
        predictions, targets = _crowd_scene(
            [[0, 0, 10, 10], [13, 13, 18, 18], [0, 20, 8, 28]], [0, 0, 0]
        )

        cm = ConfusionMatrix.from_detections([predictions], [targets], ["a"])
        tp, fp, fn = _split_detections_by_outcome(predictions, targets, 0.3, 0.5)
        recall = Recall().update(predictions, targets).compute()
        precision = Precision().update(predictions, targets).compute()

        assert precision.precision_at_50 == 0.5
        np.testing.assert_array_equal(cm.matrix, [[1, 0], [1, 0]])
        assert [len(tp), len(fp), len(fn)] == [1, 1, 0]
        assert recall.recall_at_50 == 1.0

    @pytest.mark.parametrize("flag", ["iscrowd", "ignore"])
    @pytest.mark.parametrize("ignored", [False, True])
    def test_scalar_region_flags_broadcast(self, flag: str, ignored: bool) -> None:
        """A scalar flag marks both targets in an image."""
        _, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        targets.data = {flag: np.array(ignored)}
        expected = [[0, 0], [0, 0]] if ignored else [[0, 2], [0, 0]]

        result = ConfusionMatrix.from_detections([Detections.empty()], [targets], ["a"])

        np.testing.assert_array_equal(result.matrix, expected)

    @pytest.mark.parametrize(
        ("crowd_box", "prediction_box", "threshold", "expected_fp"),
        [
            pytest.param(
                [1, 0, 2**25, 1], [2**25, 0, 2**25 + 4, 1], 0.25, 1, id="touching"
            ),
            pytest.param([0.1, 0, 1, 1], [0.5, 0, 1, 1], 1.0, 0, id="contained"),
        ],
    )
    def test_crowd_overlap_uses_box_endpoints(
        self,
        crowd_box: list[float],
        prediction_box: list[float],
        threshold: float,
        expected_fp: int,
    ) -> None:
        """Converting boxes must not move either side of the crowd intersection."""
        targets = Detections(
            xyxy=np.array([crowd_box], dtype=np.float32),
            class_id=np.array([0]),
            data={"iscrowd": np.array([True])},
        )
        predictions = Detections(
            xyxy=np.array([prediction_box], dtype=np.float32),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        result = ConfusionMatrix.from_detections(
            [predictions], [targets], ["a"], iou_threshold=threshold
        )

        np.testing.assert_array_equal(result.matrix, [[0, 0], [expected_fp, 0]])

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
        reason="longdouble needs extra precision to represent the unit-width box",
    )
    def test_wide_float_prediction_inside_integer_crowd(self) -> None:
        """Wide floating corners retain width beside a large integer crowd box."""
        origin = 2**54
        _, targets = _crowd_scene([[0, 0, 10, 10]], [0])
        targets = targets.select([1])
        targets.xyxy = np.array([[origin, 0, origin + 1, 1]], dtype=np.int64)
        wide_origin = np.longdouble(origin)
        predictions = Detections(
            xyxy=np.array([[wide_origin, 0, wide_origin + 1, 1]], dtype=np.longdouble),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        result = ConfusionMatrix.from_detections(
            [predictions], [targets], ["a"], iou_threshold=1.0
        )

        np.testing.assert_array_equal(result.matrix, [[0, 0], [0, 0]])

    @pytest.mark.parametrize(
        ("prediction", "threshold", "expected_fp"),
        [
            pytest.param([[False, False], [False, True]], 0.5, 1, id="masked-out"),
            pytest.param([[True, False], [False, False]], 1.0, 0, id="fully-covered"),
            pytest.param([[False, False], [False, False]], 1.0, 1, id="empty"),
        ],
    )
    def test_crowd_mask_counts_visible_pixels(
        self, prediction: list[list[bool]], threshold: float, expected_fp: int
    ) -> None:
        """Only a nonempty prediction covered by visible crowd pixels reaches 1.0."""
        predictions, targets = _crowd_scene([[0, 0, 1, 1]], [0])
        targets = targets.select([1])
        targets.mask = np.ma.array(
            np.ones((1, 2, 2), dtype=bool), mask=[[[False, False], [True, True]]]
        )
        predictions.mask = np.array([prediction])

        result = ConfusionMatrix.from_detections(
            [predictions],
            [targets],
            ["a"],
            iou_threshold=threshold,
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(result.matrix, [[0, 0], [expected_fp, 0]])

    def test_masked_array_masks_match_filled_masks(self) -> None:
        """Hidden entries of masked boolean masks count as background."""
        pixels = np.zeros((1, 4, 4), dtype=bool)
        pixels[0, :2, :2] = True
        hidden = np.zeros_like(pixels)
        hidden[0, 0, 0] = True
        xyxy = np.array([[0, 0, 2, 2]], dtype=np.float32)
        predictions = Detections(
            xyxy=xyxy, mask=pixels, class_id=np.array([0]), confidence=np.array([0.9])
        )
        masked_targets = Detections(
            xyxy=xyxy, mask=np.ma.array(pixels, mask=hidden), class_id=np.array([0])
        )
        filled_targets = Detections(
            xyxy=xyxy, mask=pixels & ~hidden, class_id=np.array([0])
        )

        def matrix(targets: Detections) -> np.ndarray:
            """Return the mask confusion matrix at an IoU the hidden pixel breaks."""
            return ConfusionMatrix.from_detections(
                [predictions],
                [targets],
                ["a"],
                iou_threshold=0.9,
                metric_target=MetricTarget.MASKS,
            ).matrix

        np.testing.assert_array_equal(matrix(masked_targets), matrix(filled_targets))

    @pytest.mark.skipif(
        np.lib.NumpyVersion(np.__version__) < "2.0.0",
        reason="Boxed and packed matching need NumPy popcount.",
    )
    @pytest.mark.parametrize("masks_type", [_MaskSubclass, np.ma.MaskedArray])
    def test_mask_subclasses_skip_dense_float_matching(
        self, masks_type: type[np.ndarray], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Subclassed and masked stacks use the cheap kernels like plain arrays."""

        def fail_dense(*args: Any, **kwargs: Any) -> None:
            """Fail the test if the memory-hungry float kernel runs."""
            raise AssertionError("dense float matching ran")

        monkeypatch.setattr(
            "supervision.metrics.detection._mask_iou_with_jaccard", fail_dense
        )
        pixels = np.zeros((3, 512, 512), dtype=bool)
        for index in range(3):
            pixels[index, 10 * index : 10 * index + 20, :20] = True
        wrapped = pixels.view(masks_type)

        overlaps = _mask_iou_batch_for_matching(wrapped, pixels)

        np.testing.assert_allclose(np.diag(overlaps), 1.0)

    def test_crowd_keeps_ordinary_cross_class_match(self) -> None:
        """An ordinary target claims a misclassification before crowd absorption."""
        box = [0, 0, 10, 10]
        predictions, targets = _crowd_scene([box], [1])
        targets.xyxy = np.array([box, box])
        targets.class_id = np.array([0, 1])

        result = ConfusionMatrix.from_detections([predictions], [targets], ["a", "b"])
        tp, fp, fn = _split_detections_by_outcome(predictions, targets, 0.3, 0.5)

        np.testing.assert_array_equal(result.matrix, [[0, 1, 0], [0, 0, 0], [0, 0, 0]])
        assert (len(tp), len(fp), len(fn)) == (0, 1, 1)

    def test_crowd_keeps_higher_iou_mask_match(self) -> None:
        """The higher native IoU wins when float32 would tie the mask overlaps."""
        plain = np.zeros(24004, dtype=bool)
        plain[:16000] = True
        first = np.zeros_like(plain)
        first[:10002] = first[20001:] = True
        second = np.zeros_like(plain)
        second[5999:20001] = True
        predictions, targets = _crowd_scene([[0, 0, 10, 10]] * 2, [0, 0])
        origins = np.zeros((2, 2), dtype=int)
        # A large canvas uses the float64 count path without dense allocations.
        canvas = (8192, 24576)
        predictions.mask = CompactMask.from_crops(
            [first[None, :], second[None, :]], origins, canvas
        )
        targets.mask = CompactMask.from_crops(
            [plain[None, :], second[None, :]], origins, canvas
        )
        predictions.tracker_id = np.array([3, 7])

        result = ConfusionMatrix.from_detections(
            [predictions], [targets], ["a"], metric_target=MetricTarget.MASKS
        )
        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.3, 0.5, MetricTarget.MASKS
        )

        np.testing.assert_array_equal(result.matrix, [[1, 0], [1, 0]])
        np.testing.assert_array_equal(tp.tracker_id, [7])
        np.testing.assert_array_equal(fp.tracker_id, [3])
        assert len(fn) == 0

    @pytest.mark.parametrize(
        "confidence",
        [
            pytest.param(np.array([0.9, 0.900000001]), id="close-float"),
            pytest.param(np.array([0, 1], dtype=np.uint8), id="unsigned"),
            pytest.param(np.array([False, True]), id="boolean"),
        ],
    )
    def test_ignored_regions_preserve_confidence_order(
        self, confidence: np.ndarray
    ) -> None:
        """The higher confidence prediction keeps its only eligible region."""
        predictions, targets = _crowd_scene([[0, 0, 15, 10], [0, 0, 10, 10]], [0, 0])
        targets.xyxy = np.array([[0, 0, 10, 10], [5, 0, 15, 10]])
        targets.data = {"ignore": np.array([True, True])}
        predictions.confidence = confidence

        result = ConfusionMatrix.from_detections(
            [predictions], [targets], ["a"], conf_threshold=0.0
        )

        np.testing.assert_array_equal(result.matrix, [[0, 0], [0, 0]])

    @pytest.mark.parametrize(
        ("flag", "prediction"),
        [
            pytest.param("ignore", [0, 0, 5, 10], id="ignored-iou"),
            pytest.param("iscrowd", [5, 0, 15, 10], id="crowd-overlap"),
        ],
    )
    @pytest.mark.parametrize("iou_threshold", [0.5, 0.50000001])
    def test_unscored_box_respects_precise_cutoff(
        self, flag: str, prediction: list[int], iou_threshold: float
    ) -> None:
        """An unscored box absorbs a half-overlap only when it meets the cutoff."""
        predictions, targets = _crowd_scene([prediction], [0], flag)
        targets = targets.select([1])
        targets.xyxy = np.array([[0, 0, 10, 10]])

        result = ConfusionMatrix.from_detections(
            [predictions], [targets], ["a"], iou_threshold=iou_threshold
        )

        expected_fp = int(iou_threshold > 0.5)
        np.testing.assert_array_equal(result.matrix, [[0, 0], [expected_fp, 0]])

    @pytest.mark.parametrize("iou_threshold", [0.6, 0.60000001])
    def test_ignored_oriented_box_respects_precise_cutoff(
        self, iou_threshold: float
    ) -> None:
        """An ignored oriented box uses the overlap at its computed precision."""
        predictions, targets = _crowd_scene([[0, 0, 3, 1]], [0], "ignore")
        targets = targets.select([1])
        targets.data["xyxyxyxy"] = np.array([[0, 0, 5, 0, 5, 1, 0, 1]])
        predictions.data["xyxyxyxy"] = np.array([[0, 0, 3, 0, 3, 1, 0, 1]])

        result = ConfusionMatrix.from_detections(
            [predictions],
            [targets],
            ["a"],
            iou_threshold=iou_threshold,
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES,
        )

        expected_fp = int(iou_threshold > 0.6)
        np.testing.assert_array_equal(result.matrix, [[0, 0], [expected_fp, 0]])

    @pytest.mark.parametrize("iou_threshold", [0.6, 0.60000001])
    def test_compact_ignored_mask_respects_precise_cutoff(
        self, iou_threshold: float
    ) -> None:
        """An ignored compact mask absorbs a 3/5 overlap only up to the exact tie."""
        predictions, targets = _crowd_scene([[0, 0, 3, 1]], [0])
        targets = targets.select([1])
        origin = np.array([[0, 0]])
        predictions.mask = CompactMask.from_crops(
            [np.ones((1, 3), dtype=bool)], origin, (4097, 4096)
        )
        targets.mask = CompactMask.from_crops(
            [np.ones((1, 5), dtype=bool)], origin, (4097, 4096)
        )
        targets.data = {"ignore": np.array([True])}

        result = ConfusionMatrix.from_detections(
            [predictions],
            [targets],
            ["a"],
            iou_threshold=iou_threshold,
            metric_target=MetricTarget.MASKS,
        )

        expected_fp = int(iou_threshold > 0.6)
        np.testing.assert_array_equal(result.matrix, [[0, 0], [expected_fp, 0]])

    def test_selected_masks_are_released_between_images(self) -> None:
        """Scoring repeated images keeps counts without retaining every mask copy."""
        resolution = (256, 256)
        predictions = _mask_detections([[0, 0, 10, 10]], [0], [0.9], resolution)
        targets = _mask_detections(
            [[0, 0, 10, 10], [16, 16, 20, 20]], [0, 0], resolution=resolution
        )
        targets.data["ignore"] = np.array([False, True])
        count = 48

        result, peak = peak_traced_bytes(
            lambda: ConfusionMatrix.from_detections(
                predictions=[predictions] * count,
                targets=[targets] * count,
                classes=["a"],
                metric_target=MetricTarget.MASKS,
            )
        )

        np.testing.assert_array_equal(result.matrix, [[count, 0], [0, 0]])
        # Retaining even one selected mask per image would exceed this bound.
        assert peak < count * resolution[0] * resolution[1]


class TestConfusionMatrixMasks:
    """ConfusionMatrix scored on ``MetricTarget.MASKS``."""

    # Two instances that share one bounding box each. The first predicted mask
    # is the target mask; the second is a 10x3 strip of its 10x10 target, so its
    # mask IoU is 0.3 while its box IoU is 1.0.
    TARGET_BOXES: ClassVar[list[list[int]]] = [[2, 2, 12, 12], [18, 18, 28, 28]]
    PREDICTED_BOXES: ClassVar[list[list[int]]] = [[2, 2, 12, 12], [18, 18, 28, 28]]

    @staticmethod
    def _shared_box_pair() -> tuple[Detections, Detections]:
        """Predictions and targets with identical boxes; only the first mask overlaps
        its target."""
        targets = _mask_detections(
            TestConfusionMatrixMasks.TARGET_BOXES, class_id=[0, 0]
        )
        predictions = _mask_detections(
            TestConfusionMatrixMasks.PREDICTED_BOXES,
            class_id=[0, 0],
            confidence=[0.9, 0.8],
        )
        # Keep the box, shrink the second mask to a 10x3 strip of its target.
        assert isinstance(predictions.mask, np.ndarray)
        predictions.mask[1] = False
        predictions.mask[1, 18:28, 18:21] = True
        return predictions, targets

    def test_mask_confidence_threshold_keeps_float64_precision(self) -> None:
        """Only the prediction exactly at the cutoff should match its target."""
        boxes = [[2, 2, 12, 12], [18, 18, 28, 28]]
        predictions = _mask_detections(boxes, [0, 0], [0.49999999, 0.5])
        targets = _mask_detections(boxes, [0, 0])

        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            conf_threshold=0.5,
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(cm.matrix, [[1, 1], [0, 0]])

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    def test_split_confidence_threshold_keeps_float64_precision(
        self, metric_target: MetricTarget
    ) -> None:
        """The validation panels must exclude the prediction below the cutoff."""
        boxes = [[2, 2, 12, 12], [18, 18, 28, 28]]
        predictions = _mask_detections(boxes, [0, 0], [0.49999999, 0.5])
        targets = _mask_detections(boxes, [0, 0])

        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.5, 0.5, metric_target=metric_target
        )

        np.testing.assert_array_equal(tp.xyxy, [boxes[1]])
        assert len(fp) == 0
        np.testing.assert_array_equal(fn.xyxy, [boxes[0]])

    def test_masks_decide_matches_where_boxes_agree(self) -> None:
        """Same boxes, different shapes: boxes see two TPs, masks see one."""
        predictions, targets = self._shared_box_pair()

        cm_boxes = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            metric_target=MetricTarget.BOXES,
        )
        cm_masks = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(cm_boxes.matrix, [[2, 0], [0, 0]])
        np.testing.assert_array_equal(cm_masks.matrix, [[1, 1], [1, 0]])
        assert cm_masks.metric_target == MetricTarget.MASKS

    def test_disjoint_shapes_in_one_box_do_not_match(self) -> None:
        """A lower-left and an upper-right triangle share a box (IoU 1.0) but no pixels,
        so the mask target scores FN + FP where boxes score TP."""
        triangle = np.tril(np.ones((16, 16), dtype=bool))
        target_masks = np.zeros((1, 32, 32), dtype=bool)
        target_masks[0, 4:20, 4:20] = triangle
        predicted_masks = np.zeros((1, 32, 32), dtype=bool)
        predicted_masks[0, 4:20, 4:20] = ~triangle
        box = np.array([[4, 4, 19, 19]], dtype=np.float32)
        targets = Detections(xyxy=box, mask=target_masks, class_id=np.array([0]))
        predictions = Detections(
            xyxy=box,
            mask=predicted_masks,
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        cm_masks = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            metric_target=MetricTarget.MASKS,
        )
        cm_boxes = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["box"],
            metric_target=MetricTarget.BOXES,
        )

        np.testing.assert_array_equal(cm_masks.matrix, [[0, 1], [1, 0]])
        np.testing.assert_array_equal(cm_boxes.matrix, [[1, 0], [0, 0]])

    def test_iou_threshold_applies_to_mask_iou(self) -> None:
        """A 10x3 strip of a 10x10 target has mask IoU 0.3: matched below that
        threshold, unmatched above it."""
        predictions, targets = self._shared_box_pair()

        lenient = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            iou_threshold=0.25,
            metric_target=MetricTarget.MASKS,
        )
        strict = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            iou_threshold=0.35,
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(lenient.matrix, [[2, 0], [0, 0]])
        np.testing.assert_array_equal(strict.matrix, [[1, 1], [1, 0]])

    @pytest.mark.parametrize(
        ("predictions", "targets", "classes", "threshold_kwargs", "expected"),
        [
            # Overlapping masks with different classes count as misclassification,
            # matching mask as TP and mask far from every target as FP.
            pytest.param(
                _mask_detections(
                    [[2, 2, 12, 12], [18, 18, 28, 28], [2, 20, 8, 30]],
                    class_id=[1, 1, 0],
                    confidence=[0.9, 0.8, 0.7],
                ),
                _mask_detections([[2, 2, 12, 12], [18, 18, 28, 28]], class_id=[0, 1]),
                ["cat", "dog"],
                {},
                [
                    [0, 1, 0],  # cat target predicted as dog
                    [0, 1, 0],  # dog target matched
                    [1, 0, 0],  # stray cat prediction
                ],
                id="misclassification-and-stray-prediction",
            ),
            # Prediction below `conf_threshold` is dropped, leaving its target as FN.
            pytest.param(
                _mask_detections([[2, 2, 12, 12]], class_id=[0], confidence=[0.2]),
                _mask_detections([[2, 2, 12, 12]], class_id=[0]),
                ["cell"],
                {"conf_threshold": 0.3},
                [[0, 1], [0, 0]],
                id="low-confidence-prediction-leaves-fn",
            ),
            # Next three cases: `Detections.empty()` without masks is valid empty side.
            pytest.param(
                Detections.empty(),
                _mask_detections([[2, 2, 12, 12], [18, 18, 28, 28]], class_id=[0, 1]),
                ["cat", "dog"],
                {},
                [[0, 0, 1], [0, 0, 1], [0, 0, 0]],
                id="no-predictions",
            ),
            pytest.param(
                _mask_detections([[2, 2, 12, 12]], class_id=[1], confidence=[0.9]),
                Detections.empty(),
                ["cat", "dog"],
                {},
                [[0, 0, 0], [0, 0, 0], [0, 1, 0]],
                id="no-targets",
            ),
            pytest.param(
                Detections.empty(),
                Detections.empty(),
                ["cat", "dog"],
                {},
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                id="empty-image",
            ),
        ],
    )
    def test_mask_target_fills_matrix_from_outcomes(
        self,
        predictions: Detections,
        targets: Detections,
        classes: list[str],
        threshold_kwargs: dict[str, Any],
        expected: list[list[int]],
    ) -> None:
        """Mask matches, misses and empty sides land in their matrix cells."""
        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=classes,
            metric_target=MetricTarget.MASKS,
            **threshold_kwargs,
        )

        np.testing.assert_array_equal(cm.matrix, expected)

    @pytest.mark.parametrize(
        ("predictions", "targets", "message"),
        [
            pytest.param(
                Detections(
                    xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.9]),
                ),
                _mask_detections([[2, 2, 12, 12]], class_id=[0]),
                "requires predictions to include masks",
                id="predictions-without-masks",
            ),
            pytest.param(
                _mask_detections([[2, 2, 12, 12]], class_id=[0], confidence=[0.9]),
                Detections(
                    xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                "requires targets to include masks",
                id="targets-without-masks",
            ),
            pytest.param(
                _mask_detections(
                    [[2, 2, 12, 12]],
                    class_id=[0],
                    confidence=[0.9],
                    resolution=(64, 64),
                ),
                _mask_detections([[2, 2, 12, 12]], class_id=[0]),
                r"share one mask resolution.*\(64, 64\).*\(32, 32\)",
                id="resolution-mismatch",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.1]),
                ),
                _mask_detections([[2, 2, 12, 12]], class_id=[0]),
                "requires predictions to include masks",
                id="predictions-without-masks-below-threshold",
            ),
            pytest.param(
                _mask_detections(
                    [[2, 2, 12, 12]],
                    class_id=[0],
                    confidence=[0.1],
                    resolution=(64, 64),
                ),
                _mask_detections([[2, 2, 12, 12]], class_id=[0]),
                r"share one mask resolution",
                id="resolution-mismatch-below-threshold",
            ),
            pytest.param(
                Detections.empty(),
                Detections(
                    xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                "requires targets to include masks",
                id="targets-without-masks-no-predictions",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                    class_id=np.array([0]),
                    confidence=np.array([0.9]),
                ),
                Detections.empty(),
                "requires predictions to include masks",
                id="predictions-without-masks-no-targets",
            ),
        ],
    )
    def test_invalid_masks_raise(
        self, predictions: Detections, targets: Detections, message: str
    ) -> None:
        """A non-empty side without masks, or masks of two resolutions, is rejected by
        both entry points even when the offending predictions fall below the confidence
        threshold or the other side is empty."""
        with pytest.raises(ValueError, match=message):
            ConfusionMatrix.from_detections(
                predictions=[predictions],
                targets=[targets],
                classes=["cell"],
                metric_target=MetricTarget.MASKS,
            )
        with pytest.raises(ValueError, match=message):
            _split_detections_by_outcome(
                predictions, targets, 0.3, 0.5, metric_target=MetricTarget.MASKS
            )

    @pytest.mark.parametrize(
        "metric_target",
        [MetricTarget.BOXES, MetricTarget.MASKS],
        ids=["boxes", "masks"],
    )
    def test_length_mismatch_raises(self, metric_target: MetricTarget) -> None:
        """More predictions than targets is an error, not a truncated score."""
        detections = _mask_detections([[2, 2, 12, 12]], class_id=[0], confidence=[0.9])

        with pytest.raises(ValueError, match="must be equal"):
            ConfusionMatrix.from_detections(
                predictions=[detections, detections],
                targets=[detections],
                classes=["cell"],
                metric_target=metric_target,
            )

    @pytest.mark.parametrize(
        "compact",
        [
            pytest.param((True, True), id="both-compact"),
            pytest.param((True, False), id="compact-predictions"),
            pytest.param((False, True), id="compact-targets"),
        ],
    )
    def test_compact_masks_match_dense(self, compact: tuple[bool, bool]) -> None:
        """``CompactMask`` on either side scores exactly like dense masks."""
        predictions, targets = self._shared_box_pair()
        dense = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            metric_target=MetricTarget.MASKS,
        )

        compact_predictions, compact_targets = compact
        assert isinstance(predictions.mask, np.ndarray)
        assert isinstance(targets.mask, np.ndarray)
        if compact_predictions:
            predictions.mask = CompactMask.from_dense(
                predictions.mask, predictions.xyxy, image_shape=(32, 32)
            )
        if compact_targets:
            targets.mask = CompactMask.from_dense(
                targets.mask, targets.xyxy, image_shape=(32, 32)
            )
        cm = ConfusionMatrix.from_detections(
            predictions=[predictions],
            targets=[targets],
            classes=["cell"],
            metric_target=MetricTarget.MASKS,
        )

        np.testing.assert_array_equal(cm.matrix, dense.matrix)
        np.testing.assert_array_equal(cm.matrix, [[1, 1], [1, 0]])

    def test_split_detections_by_outcome_uses_mask_iou(self) -> None:
        """The benchmark grid split follows mask IoU: the strip prediction is an FP and
        its target an FN, where boxes would call both TPs."""
        predictions, targets = self._shared_box_pair()

        tp, fp, fn = _split_detections_by_outcome(
            predictions, targets, 0.5, 0.5, metric_target=MetricTarget.MASKS
        )
        tp_boxes, fp_boxes, fn_boxes = _split_detections_by_outcome(
            predictions, targets, 0.5, 0.5, metric_target=MetricTarget.BOXES
        )

        assert (len(tp), len(fp), len(fn)) == (1, 1, 1)
        np.testing.assert_array_equal(tp.xyxy, [[2, 2, 12, 12]])
        np.testing.assert_array_equal(fp.xyxy, [[18, 18, 28, 28]])
        np.testing.assert_array_equal(fn.xyxy, [[18, 18, 28, 28]])
        assert (len(tp_boxes), len(fp_boxes), len(fn_boxes)) == (2, 0, 0)

    @pytest.mark.parametrize(
        "names",
        [
            pytest.param(("frame", "frame.jpg"), id="extensionless-first"),
            pytest.param(("frame.jpg", "frame"), id="jpeg-first"),
        ],
    )
    def test_benchmark_preserves_distinct_grids_for_shared_stem(
        self, tmp_path: Path, names: tuple[str, str]
    ) -> None:
        """An extensionless input and its JPEG namesake each keep their own grid."""
        Image.new("RGB", (32, 32), "black").save(tmp_path / "frame", format="JPEG")
        Image.new("RGB", (32, 32), "white").save(tmp_path / "frame.jpg")
        paths = [str(tmp_path / name) for name in names]
        detection = _mask_detections([[2, 2, 12, 12]], [0], [0.9])
        dataset = DetectionDataset(
            classes=["cell"],
            images=paths,
            annotations=dict.fromkeys(paths, detection),
        )
        output = tmp_path / "grids"

        matrix = ConfusionMatrix.benchmark(
            dataset=dataset,
            callback=lambda _: detection,
            metric_target=MetricTarget.MASKS,
            save_directory_path=output,
        )

        np.testing.assert_array_equal(matrix.matrix, [[2, 0], [0, 0]])
        assert {path.name for path in output.iterdir()} == {"frame.jpg", "frame.1.jpg"}
        # Title text and boxes are identical in both grids, so the white source
        # image makes the mean brightness differ clearly on every backend.
        with Image.open(output / "frame.jpg") as jpeg:
            white_mean = np.asarray(jpeg).mean()
        with Image.open(output / "frame.1.jpg") as plain:
            black_mean = np.asarray(plain).mean()
        assert white_mean - black_mean > 60

    def test_benchmark_masks_fills_validation_panels(self, tmp_path: Path) -> None:
        """``benchmark`` scores masks and the saved grid fills each mask, so the
        interior of a region is painted, not just its box outline."""
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        # Boxes sit below the panel title. Box outlines are 4 px thick and labels
        # are drawn above each box, so rows 50-69 of a box are outline-free.
        targets = _mask_detections(
            [[10, 40, 50, 80], [56, 40, 86, 80]], class_id=[0, 0], resolution=(96, 96)
        )
        predictions = _mask_detections(
            [[10, 40, 50, 80], [56, 40, 86, 80]],
            class_id=[0, 0],
            confidence=[0.9, 0.8],
            resolution=(96, 96),
        )
        # Second prediction keeps its box but its mask is the left 9 px of the
        # 30 px wide target: mask IoU 0.3, box IoU 1.0.
        assert isinstance(predictions.mask, np.ndarray)
        predictions.mask[1] = False
        predictions.mask[1, 40:80, 56:65] = True

        class Dataset:
            """One-image dataset shaped like ``DetectionDataset`` for ``benchmark``."""

            classes: ClassVar[list[str]] = ["cell"]

            def __iter__(self) -> Iterator[tuple[str, np.ndarray, Detections]]:
                """Yield the single ``(name, image, annotation)`` entry."""
                yield "sample.jpg", image, targets

        def callback(_: np.ndarray) -> Detections:
            """Stand in for a model: return the prepared predictions."""
            return predictions

        cm = ConfusionMatrix.benchmark(
            dataset=cast(DetectionDataset, Dataset()),
            callback=callback,
            metric_target=MetricTarget.MASKS,
            save_directory_path=tmp_path,
        )

        np.testing.assert_array_equal(cm.matrix, [[1, 1], [1, 0]])
        assert cm.metric_target == MetricTarget.MASKS

        saved_image = cv2.imread(str(tmp_path / "sample.jpg"))
        assert saved_image is not None
        assert saved_image.shape[:2] == (192, 192)
        gt_panel = saved_image[:96, :96]
        fp_panel = saved_image[96:, :96]

        def painted(panel: np.ndarray) -> np.ndarray:
            """Pixels the mask fill touched: fills read >= 120 on a black scene, JPEG
            ringing stays below 10."""
            filled: np.ndarray = panel.max(axis=-1) > 32
            return filled

        # The interior of the first target is filled in the Ground Truth panel.
        assert np.all(painted(gt_panel[50:70, 20:40]))
        # In the False Positives panel the strip is filled (columns 59-62 lie in
        # the strip and clear of the box outline at x 54-58) and the rest of the
        # box interior is left black.
        assert np.all(painted(fp_panel[50:70, 59:63]))
        assert not np.any(painted(fp_panel[50:70, 70:80]))
