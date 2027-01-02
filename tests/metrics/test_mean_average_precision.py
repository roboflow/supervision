import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import supervision.metrics.mean_average_precision as mean_average_precision
from supervision.config import (
    AREA_DATA_FIELD,
    ISCROWD_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.dataset.core import DetectionDataset
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import mask_to_xyxy
from supervision.metrics.core import MetricTarget
from supervision.metrics.mean_average_precision import (
    COCOEvaluator,
    EvaluationDataset,
    MeanAveragePrecision,
    MeanAveragePrecisionResult,
    _TypeCocoDict,
)
from tests.metrics.coco_reference import evaluate_detections


@pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
def test_missing_annotation_area_scores_perfect_predictions(
    metric_target: MetricTarget, tmp_path: Path
) -> None:
    """COCO masks without annotated area remain evaluable in the right bucket."""
    Image.new("RGB", (100, 100)).save(tmp_path / "image.png")
    annotation_path = tmp_path / "annotations.json"
    coco = {
        "images": [{"id": 1, "file_name": "image.png", "height": 100, "width": 100}],
        "categories": [{"id": 1, "name": "object"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 100, 100],
                "segmentation": [[0, 0, 49, 0, 49, 49, 0, 49]],
            }
        ],
    }
    annotation_path.write_text(json.dumps(coco), encoding="utf-8")
    dataset = DetectionDataset.from_coco(
        images_directory_path=str(tmp_path),
        annotations_path=str(annotation_path),
        mask_rasterizer="supervision",
    )
    targets = next(iter(dataset.annotations.values()))
    predictions = targets.select(slice(None))
    predictions.confidence = np.array([0.9])
    metric = MeanAveragePrecision(metric_target=metric_target)

    result = metric.update(predictions, targets).compute()

    assert result.medium_objects is not None
    assert result.large_objects is not None
    assert result.map50_95 == pytest.approx(1.0)
    assert result.medium_objects.map50_95 == pytest.approx(1.0)
    assert result.large_objects.map50_95 == -1


def _mask_detections(
    row_slice: slice, confidence: bool = False, mask_shape: tuple[int, int] = (32, 32)
) -> Detections:
    """Build single-detection `Detections` with a mask filling the given rows."""
    mask = np.zeros((1, *mask_shape), dtype=bool)
    mask[0, row_slice, :] = True
    return Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
        class_id=np.array([0]),
        confidence=np.array([0.9]) if confidence else None,
        mask=mask,
    )


def _obb_detections(corners: list[list[int]], confidence: bool = False) -> Detections:
    """Build single-detection `Detections` with the given oriented box corners."""
    return Detections(
        xyxy=np.array([[0, 0, 30, 30]], dtype=np.float64),
        class_id=np.array([0]),
        confidence=np.array([0.9]) if confidence else None,
        data={ORIENTED_BOX_COORDINATES: np.array([corners], dtype=np.float32)},
    )


def _agnostic_pair(
    prediction_class_id: int | None, target_class_id: int | None
) -> tuple[Detections, Detections]:
    """Build a perfectly matching prediction and target with optional class IDs.

    Boxes, masks and oriented boxes all describe the same square, so any metric target
    can evaluate the pair. Each call returns fresh arrays, so a second call yields an
    untouched reference copy.
    """
    prediction_class_ids = (
        np.array([prediction_class_id]) if prediction_class_id is not None else None
    )
    target_class_ids = (
        np.array([target_class_id]) if target_class_id is not None else None
    )
    oriented_boxes = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32)
    predictions = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
        confidence=np.array([0.9]),
        class_id=prediction_class_ids,
        mask=np.ones((1, 10, 10), dtype=bool),
        data={ORIENTED_BOX_COORDINATES: oriented_boxes},
    )
    targets = Detections(
        xyxy=predictions.xyxy.copy(),
        class_id=target_class_ids,
        mask=np.ones((1, 10, 10), dtype=bool),
        data={ORIENTED_BOX_COORDINATES: oriented_boxes.copy()},
    )
    return predictions, targets


def _square_detections(
    offsets: tuple[int, int, int],
    class_id: np.ndarray | None,
    confidence: np.ndarray | None,
) -> Detections:
    """Build one 10x10 square whose box, mask and oriented box shift independently.

    `offsets` holds the shift in pixels of the box, the mask and the oriented box, so a
    test can break only the geometry that its metric target reads.
    """
    box_offset, mask_offset, oriented_box_offset = offsets
    mask = np.zeros((1, 40, 40), dtype=bool)
    mask[0, mask_offset : mask_offset + 10, mask_offset : mask_offset + 10] = True
    corners = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32)
    return Detections(
        xyxy=np.array(
            [[box_offset, box_offset, box_offset + 10, box_offset + 10]],
            dtype=np.float64,
        ),
        class_id=class_id,
        confidence=confidence,
        mask=mask,
        data={ORIENTED_BOX_COORDINATES: corners + oriented_box_offset},
    )


def _unlabeled_box_pair() -> tuple[Detections, Detections]:
    """Build one perfectly matching box without any class ID."""
    predictions = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
        confidence=np.array([0.9]),
    )
    return predictions, Detections(xyxy=predictions.xyxy.copy())


def _crossed_labeling_images() -> tuple[list[Detections], list[Detections]]:
    """Build two images which label opposite sides of their matching pair."""
    first_predictions, first_targets = _agnostic_pair(None, 1)
    second_predictions, second_targets = _agnostic_pair(5, None)
    return [first_predictions, second_predictions], [first_targets, second_targets]


def _multiple_detections_pair() -> tuple[Detections, Detections]:
    """Build several unlabeled predictions matching differently labeled targets."""
    xyxy = np.array(
        [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]], dtype=np.float64
    )
    predictions = Detections(xyxy=xyxy, confidence=np.array([0.9, 0.8, 0.7]))
    return predictions, Detections(xyxy=xyxy.copy(), class_id=np.array([1, 2, 3]))


def _pair_without_confidence() -> tuple[Detections, Detections]:
    """Build mixed-label matching pair whose predictions lack confidence."""
    predictions, targets = _agnostic_pair(None, 3)
    predictions.confidence = None
    return predictions, targets


class TestMeanAveragePrecision:
    def test_rejects_too_few_image_indices_across_updates(self) -> None:
        """Every accumulated image needs its own entry in `image_indices`."""
        prediction, target = _agnostic_pair(0, 0)
        metric = MeanAveragePrecision(image_indices=[7])
        metric.update(prediction, Detections.empty())
        metric.update(Detections.empty(), target)

        with pytest.raises(ValueError, match="Not enough image_indices"):
            metric.compute()

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_repeated_image_indices_still_match_across_images(self) -> None:
        """Deprecated repeated IDs keep matching boxes of different images."""
        prediction, target = _agnostic_pair(0, 0)
        metric = MeanAveragePrecision(image_indices=[7, 7])
        metric.update(prediction, Detections.empty())
        metric.update(Detections.empty(), target)

        result = metric.compute()

        assert result.map50_95 == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "indices",
        [
            pytest.param([-1, 1], id="ordinary-ids"),
            pytest.param([-1, 2**63 + 1], id="mixed-signed-and-unsigned-range"),
        ],
    )
    def test_keeps_matches_for_distinct_integer_image_indices(
        self, indices: list[int]
    ) -> None:
        """A perfect match on the second image contributes to average precision."""
        prediction, target = _agnostic_pair(0, 0)
        metric = MeanAveragePrecision(image_indices=indices)
        metric.update([Detections.empty(), prediction], [Detections.empty(), target])

        result = metric.compute()

        assert result.map50_95 == pytest.approx(1.0)

    def test_uses_only_image_indices_for_accumulated_images(self) -> None:
        """Sparse IDs keep images separate even if an unused ID repeats."""
        prediction, target = _agnostic_pair(0, 0)
        metric = MeanAveragePrecision(image_indices=[7, 42, 7])
        metric.update([prediction, Detections.empty()], [Detections.empty(), target])

        result = metric.compute()

        assert result.map50_95 == pytest.approx(0.0)

    @pytest.mark.parametrize(
        (
            "predictions",
            "targets",
            "metric_options",
            "expected_map",
            "expected_classes",
        ),
        [
            # Unused class mappings do not change all-unlabeled evaluation.
            pytest.param(
                *_unlabeled_box_pair(),
                {"class_agnostic": True, "class_mapping": {0: 4}},
                1.0,
                [0],
                id="agnostic-unlabeled-with-unused-mapping",
            ),
            # Images which label opposite sides still share one class in one update.
            pytest.param(
                *_crossed_labeling_images(),
                {"class_agnostic": True},
                1.0,
                [-1],
                id="agnostic-crossed-labeling-across-images",
            ),
            # Custom image indices do not change how mixed labeling is normalized.
            pytest.param(
                *_crossed_labeling_images(),
                {"class_agnostic": True, "image_indices": [5, 9]},
                1.0,
                [-1],
                id="agnostic-crossed-labeling-with-image-indices",
            ),
            # Labeled but empty predictions do not move unlabeled targets to class -1.
            pytest.param(
                Detections.empty(),
                _agnostic_pair(None, None)[1],
                {"class_agnostic": True},
                0.0,
                [0],
                id="agnostic-empty-predictions-keep-targets-unlabeled",
            ),
            # Without `class_agnostic`, unlabeled predictions stay unmatched.
            pytest.param(
                *_agnostic_pair(None, 3),
                {},
                0.0,
                [3],
                id="class-aware-unlabeled-predictions-unmatched",
            ),
            # Several detections per image merge into one class.
            pytest.param(
                *_multiple_detections_pair(),
                {"class_agnostic": True},
                1.0,
                [-1],
                id="agnostic-multiple-detections-with-mixed-labeling",
            ),
            # Predictions without confidence still merge into the labeled class.
            pytest.param(
                *_pair_without_confidence(),
                {"class_agnostic": True},
                1.0,
                [-1],
                id="agnostic-mixed-labeling-without-confidence",
            ),
        ],
    )
    def test_single_update_scores_expected_map_and_classes(
        self,
        predictions: Detections | list[Detections],
        targets: Detections | list[Detections],
        metric_options: dict[str, Any],
        expected_map: float,
        expected_classes: list[int],
    ) -> None:
        """Class handling decides score and matched classes for partial labeling."""
        metric = MeanAveragePrecision(**metric_options)

        result = metric.update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(expected_map)
        np.testing.assert_array_equal(result.matched_classes, expected_classes)

    @pytest.mark.parametrize(
        ("prediction_class_id", "target_class_id", "class_mapping", "expected_class"),
        [
            pytest.param(None, 3, None, -1, id="unlabeled-predictions"),
            pytest.param(7, None, None, -1, id="unlabeled-targets"),
            pytest.param(None, None, None, 0, id="both-unlabeled"),
            pytest.param(7, 3, None, -1, id="both-labeled"),
            pytest.param(None, 3, {-1: 9}, 9, id="mapped-unlabeled-predictions"),
            pytest.param(7, None, {-1: 9}, 9, id="mapped-unlabeled-targets"),
            pytest.param(None, None, {-1: 9}, 0, id="both-unlabeled-unused-mapping"),
            pytest.param(7, 3, {-1: 9}, 9, id="mapped-labeled"),
        ],
    )
    @pytest.mark.parametrize(
        "metric_target",
        [
            pytest.param(MetricTarget.BOXES, id="boxes"),
            pytest.param(MetricTarget.MASKS, id="masks"),
            pytest.param(MetricTarget.ORIENTED_BOUNDING_BOXES, id="oriented-boxes"),
        ],
    )
    def test_class_agnostic_missing_class_ids(
        self,
        prediction_class_id: int | None,
        target_class_id: int | None,
        metric_target: MetricTarget,
        class_mapping: dict[int, int] | None,
        expected_class: int,
    ) -> None:
        """Perfect geometry scores full mAP regardless of class ID presence."""
        predictions, targets = _agnostic_pair(prediction_class_id, target_class_id)
        original_predictions, original_targets = _agnostic_pair(
            prediction_class_id, target_class_id
        )
        metric = MeanAveragePrecision(
            metric_target=metric_target,
            class_agnostic=True,
            class_mapping=class_mapping,
        )

        result = metric.update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(1.0)
        np.testing.assert_array_equal(result.matched_classes, [expected_class])
        np.testing.assert_array_equal(
            predictions.class_id, original_predictions.class_id
        )
        np.testing.assert_array_equal(targets.class_id, original_targets.class_id)

    def test_class_agnostic_normalizes_across_updates(self) -> None:
        """Labeled and unlabeled images share one class across update calls."""
        unlabeled = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
            confidence=np.array([0.9]),
        )
        labeled = Detections(
            xyxy=unlabeled.xyxy.copy(),
            class_id=np.array([3]),
            confidence=np.array([0.9]),
        )
        metric = MeanAveragePrecision(class_agnostic=True)
        metric.update(unlabeled, unlabeled).update(labeled, labeled)

        result = metric.compute()

        assert result.map50_95 == pytest.approx(1.0)
        np.testing.assert_array_equal(result.matched_classes, [-1])

    def test_class_agnostic_state_sequence(self) -> None:
        """Repeated compute, update after compute and reset keep the right class."""
        unlabeled_predictions, unlabeled_targets = _agnostic_pair(None, None)
        labeled_predictions, labeled_targets = _agnostic_pair(3, 4)
        metric = MeanAveragePrecision(class_agnostic=True)

        unlabeled_result = metric.update(
            unlabeled_predictions, unlabeled_targets
        ).compute()
        mixed_result = metric.update(labeled_predictions, labeled_targets).compute()
        repeated_result = metric.compute()
        metric.reset()
        reset_result = metric.update(unlabeled_predictions, unlabeled_targets).compute()

        np.testing.assert_array_equal(unlabeled_result.matched_classes, [0])
        np.testing.assert_array_equal(mixed_result.matched_classes, [-1])
        assert mixed_result.map50_95 == pytest.approx(1.0)
        np.testing.assert_array_equal(repeated_result.matched_classes, [-1])
        assert repeated_result.map50_95 == pytest.approx(mixed_result.map50_95)
        np.testing.assert_array_equal(reset_result.matched_classes, [0])
        assert unlabeled_predictions.class_id is None
        assert unlabeled_targets.class_id is None

    @pytest.mark.parametrize(
        "class_id_dtype",
        [
            pytest.param(np.uint8, id="uint8"),
            pytest.param(np.uint32, id="uint32"),
        ],
    )
    def test_class_agnostic_unsigned_class_ids(self, class_id_dtype: type) -> None:
        """Unsigned class IDs are relabeled to -1 without overflow or wrap-around."""
        predictions = _square_detections(
            (0, 0, 0), np.array([3], dtype=class_id_dtype), np.array([0.9])
        )
        targets = _square_detections(
            (0, 0, 0), np.array([4], dtype=class_id_dtype), None
        )
        metric = MeanAveragePrecision(class_agnostic=True)

        result = metric.update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(1.0)
        np.testing.assert_array_equal(result.matched_classes, [-1])
        assert predictions.class_id is not None
        assert predictions.class_id.dtype == class_id_dtype
        np.testing.assert_array_equal(predictions.class_id, [3])

    @pytest.mark.parametrize(
        ("prediction_class_id", "target_class_id"),
        [
            pytest.param(None, np.array([3]), id="unlabeled-predictions"),
            pytest.param(np.array([7]), None, id="unlabeled-targets"),
        ],
    )
    @pytest.mark.parametrize(
        ("metric_target", "target_offsets"),
        [
            pytest.param(MetricTarget.BOXES, (20, 0, 0), id="boxes"),
            pytest.param(MetricTarget.MASKS, (0, 20, 0), id="masks"),
            pytest.param(
                MetricTarget.ORIENTED_BOUNDING_BOXES, (0, 0, 20), id="oriented-boxes"
            ),
        ],
    )
    def test_class_agnostic_mismatched_geometry_scores_zero(
        self,
        prediction_class_id: np.ndarray | None,
        target_class_id: np.ndarray | None,
        metric_target: MetricTarget,
        target_offsets: tuple[int, int, int],
    ) -> None:
        """Mixed-label detections that miss the target geometry score zero mAP."""
        predictions = _square_detections(
            (0, 0, 0), prediction_class_id, np.array([0.9])
        )
        targets = _square_detections(target_offsets, target_class_id, None)
        metric = MeanAveragePrecision(metric_target=metric_target, class_agnostic=True)

        result = metric.update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(0.0)
        np.testing.assert_array_equal(result.matched_classes, [-1])

    def test_single_perfect_detection(
        self, detections_50_50: Detections, targets_50_50: Detections
    ) -> None:
        """Test that single perfect detection gets 1.0 mAP (not 0.0 due to ID=0 bug)"""
        metric = MeanAveragePrecision()
        metric.update([detections_50_50], [targets_50_50])
        result = metric.compute()

        # Should be perfect 1.0 mAP, not 0.0 due to ID=0 bug
        assert abs(result.map50_95 - 1.0) < 1e-6

    def test_multiple_perfect_detections(self) -> None:
        """Test that multiple perfect detections get 1.0 mAP."""
        # Multiple perfect detections in one image
        detections = Detections(
            xyxy=np.array(
                [[10, 10, 50, 50], [100, 100, 140, 140], [200, 200, 240, 240]],
                dtype=np.float64,
            ),
            class_id=np.array([0, 0, 0]),
            confidence=np.array([0.9, 0.9, 0.9]),
        )

        metric = MeanAveragePrecision()
        metric.update([detections], [detections])
        result = metric.compute()

        # Should be perfect 1.0 mAP
        assert abs(result.map50_95 - 1.0) < 1e-6

    def test_perfect_non_square_oriented_boxes_get_full_map(self) -> None:
        """Perfect non-square OBB predictions score full mAP via OBB IoU."""
        obb = np.array(
            [[[10, 0], [0, 1], [30, 4], [40, 3]]],
            dtype=np.float32,
        )
        detections = Detections(
            xyxy=np.array([[0, 0, 40, 4]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            data={ORIENTED_BOX_COORDINATES: obb},
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 40, 4]], dtype=np.float64),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: obb},
        )

        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )
        metric.update([detections], [targets])
        result = metric.compute()

        assert abs(result.map50_95 - 1.0) < 1e-6

    def test_batch_updates_perfect_detections(
        self, detections_50_50: Detections, targets_50_50: Detections
    ) -> None:
        """Test that batch updates with perfect detections get 1.0 mAP."""
        metric = MeanAveragePrecision()
        # Add 3 batch updates
        metric.update([detections_50_50], [targets_50_50])
        metric.update([detections_50_50], [targets_50_50])
        metric.update([detections_50_50], [targets_50_50])
        result = metric.compute()

        # Should be perfect 1.0 mAP across all batches
        assert abs(result.map50_95 - 1.0) < 1e-6

    def test_scenario_1_success_case_imperfect_match(self) -> None:
        """Scenario 1: Success Case with imperfect match."""
        # Small object (class 0) - area = 30*30 = 900 < 1024
        small_perfect = Detections(
            xyxy=np.array([[10, 10, 40, 40]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.95]),
            data={"area": np.array([900])},
        )

        # Medium object (class 1) - area = 50*50 = 2500 (between 1024 and 9216)
        medium_target = Detections(
            xyxy=np.array([[10, 10, 60, 60]], dtype=np.float64),
            class_id=np.array([1]),
            data={"area": np.array([2500])},
        )
        medium_pred = Detections(
            xyxy=np.array([[12, 12, 60, 60]], dtype=np.float64),  # Slightly off
            class_id=np.array([1]),
            confidence=np.array([0.9]),
            data={"area": np.array([2304])},  # 48*48
        )

        # Large objects (classes 0, 1, 2) - area = 100*100 = 10000 > 9216
        large_targets = Detections(
            xyxy=np.array(
                [[10, 10, 110, 110], [120, 120, 220, 220], [230, 230, 330, 330]],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0, 1]),
            data={"area": np.array([10000, 10000, 10000])},
        )
        large_preds = Detections(
            xyxy=np.array(
                [[10, 10, 110, 110], [120, 120, 220, 220], [230, 230, 330, 330]],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0, 1]),
            confidence=np.array([0.9, 0.9, 0.9]),
            data={"area": np.array([10000, 10000, 10000])},
        )

        metric = MeanAveragePrecision()
        metric.update([small_perfect], [small_perfect])
        metric.update([medium_pred], [medium_target])
        metric.update([large_preds], [large_targets])
        result = metric.compute()

        # Should be close to 0.9 (slightly less than perfect due to medium object)
        assert 0.85 < result.map50_95 < 0.98  # Adjusted upper bound
        assert result.medium_objects is not None
        assert (
            result.medium_objects.map50_95 < 1.0
        )  # Medium should be less than perfect

    def test_scenario_2_missed_detection(self) -> None:
        """Scenario 2: GT Present, No Prediction (Missed Detection)"""
        # Small object - area = 30*30 = 900 < 1024
        small_detection = Detections(
            xyxy=np.array([[10, 10, 40, 40]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.95]),
            data={"area": np.array([900])},
        )

        # Medium object - area = 50*50 = 2500 (between 1024 and 9216) - missed
        medium_target = Detections(
            xyxy=np.array([[10, 10, 60, 60]], dtype=np.float64),
            class_id=np.array([1]),
            data={"area": np.array([2500])},
        )
        no_medium_pred = Detections.empty()

        # Large objects - area = 100*100 = 10000 > 9216
        large_detections = Detections(
            xyxy=np.array(
                [[10, 10, 110, 110], [120, 120, 220, 220], [230, 230, 330, 330]],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0, 1]),
            confidence=np.array([0.9, 0.9, 0.9]),
            data={"area": np.array([10000, 10000, 10000])},
        )

        metric = MeanAveragePrecision()
        metric.update([small_detection], [small_detection])
        metric.update([no_medium_pred], [medium_target])
        metric.update([large_detections], [large_detections])
        result = metric.compute()

        # Medium objects should have 0.0 mAP (missed detection)
        assert result.medium_objects is not None
        assert abs(result.medium_objects.map50_95 - 0.0) < 1e-6

    def test_scenario_3_false_positive(self) -> None:
        """Scenario 3: No GT, Prediction Present (False Positive)"""
        # Small object - area = 30*30 = 900 < 1024
        small_detection = Detections(
            xyxy=np.array([[10, 10, 40, 40]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.95]),
            data={"area": np.array([900])},
        )

        # Medium object - area = 50*50 = 2500 - false positive (no GT)
        medium_pred = Detections(
            xyxy=np.array([[12, 12, 62, 62]], dtype=np.float64),
            class_id=np.array([1]),
            confidence=np.array([0.9]),
            data={"area": np.array([2500])},
        )
        no_medium_target = Detections.empty()

        # Large objects - area = 100*100 = 10000 > 9216
        large_detections = Detections(
            xyxy=np.array(
                [[10, 10, 110, 110], [120, 120, 220, 220], [230, 230, 330, 330]],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0, 1]),
            confidence=np.array([0.9, 0.9, 0.9]),
            data={"area": np.array([10000, 10000, 10000])},
        )

        metric = MeanAveragePrecision()
        metric.update([small_detection], [small_detection])
        metric.update([medium_pred], [no_medium_target])
        metric.update([large_detections], [large_detections])
        result = metric.compute()

        reference = evaluate_detections(
            [small_detection, medium_pred, large_detections],
            [small_detection, no_medium_target, large_detections],
        )
        assert result.medium_objects is not None
        assert result.medium_objects.map50_95 == reference.stats[4]

    def test_scenario_4_no_data(self) -> None:
        """Scenario 4: No GT, No Prediction (Category has no data)"""
        # Small object - area = 30*30 = 900 < 1024
        small_detection = Detections(
            xyxy=np.array([[10, 10, 40, 40]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.95]),
            data={"area": np.array([900])},
        )

        # Medium object - no data at all
        no_medium = Detections.empty()

        # Large objects - area = 100*100 = 10000 > 9216
        # only classes 0 and 2 (no class 1)
        large_targets = Detections(
            xyxy=np.array(
                [
                    [10, 10, 110, 110],
                    [120, 120, 220, 220],
                ],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0]),
            data={"area": np.array([10000, 10000])},
        )
        large_preds = Detections(
            xyxy=np.array(
                [
                    [10, 10, 110, 110],
                    [120, 120, 220, 220],
                ],
                dtype=np.float64,
            ),
            class_id=np.array([2, 0]),
            confidence=np.array([0.9, 0.9]),
            data={"area": np.array([10000, 10000])},
        )

        metric = MeanAveragePrecision()
        metric.update([small_detection], [small_detection])
        metric.update([no_medium], [no_medium])
        metric.update([large_preds], [large_targets])
        result = metric.compute()

        # Should NOT have negative mAP values for overall
        assert result.map50_95 >= 0.0
        reference = evaluate_detections(
            [small_detection, no_medium, large_preds],
            [small_detection, no_medium, large_targets],
        )
        assert result.medium_objects is not None
        assert result.medium_objects.map50_95 == reference.stats[4]

    def test_scenario_5_only_one_class_present(self) -> None:
        """Scenario 5: Only 1 of 3 Classes Present (Perfect Match)"""
        # Only class 0 objects with perfect matches
        detections_class_0 = [
            Detections(
                xyxy=np.array([[10, 10, 40, 40]], dtype=np.float64),
                class_id=np.array([0]),
                confidence=np.array([0.95]),
            ),
            Detections(
                xyxy=np.array([[20, 20, 230, 130]], dtype=np.float64),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
            ),
        ]

        metric = MeanAveragePrecision()
        for det in detections_class_0:
            metric.update([det], [det])

        result = metric.compute()

        # Should be 1.0 mAP (perfect match for the only class present)
        assert abs(result.map50_95 - 1.0) < 1e-6
        assert abs(result.map50 - 1.0) < 1e-6
        assert abs(result.map75 - 1.0) < 1e-6

    def test_mixed_classes_with_missing_detections(
        self, detections_50_50: Detections, targets_50_50: Detections
    ) -> None:
        """Test mixed scenario with some classes having no detections."""
        # Class 1: GT exists but no prediction
        class_1_target = Detections(
            xyxy=np.array([[60, 60, 100, 100]], dtype=np.float64),
            class_id=np.array([1]),
        )
        class_1_pred = Detections.empty()

        # Class 2: Prediction exists but no GT (false positive)
        class_2_pred = Detections(
            xyxy=np.array([[110, 110, 150, 150]], dtype=np.float64),
            class_id=np.array([2]),
            confidence=np.array([0.8]),
        )
        class_2_target = Detections.empty()

        metric = MeanAveragePrecision()
        metric.update([detections_50_50], [targets_50_50])
        metric.update([class_1_pred], [class_1_target])
        metric.update([class_2_pred], [class_2_target])
        result = metric.compute()

        # Should not have negative mAP
        assert result.map50_95 >= 0.0
        # Should be less than 1.0 due to missed detection and false positive
        assert result.map50_95 < 1.0

    def test_empty_predictions_and_targets(self) -> None:
        """Test completely empty predictions and targets."""
        metric = MeanAveragePrecision()
        metric.update([Detections.empty()], [Detections.empty()])
        result = metric.compute()

        reference = evaluate_detections(Detections.empty(), Detections.empty())
        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        np.testing.assert_array_equal(
            [
                result.map50_95,
                result.map50,
                result.map75,
                result.small_objects.map50_95,
                result.medium_objects.map50_95,
                result.large_objects.map50_95,
            ],
            reference.stats[:6],
        )

    def test_coco_reference_handles_empty_predictions_without_class_id(self) -> None:
        """An empty prediction without class IDs still yields a zero-score reference."""
        predictions = Detections(xyxy=np.empty((0, 4)))
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=float), class_id=np.array([0])
        )

        reference = evaluate_detections(predictions, targets)

        assert reference.stats[0] == pytest.approx(0.0)

    def test_box_map_uses_100_max_detections_by_default(self) -> None:
        """Box mAP reads the 100-detection slice, so a match ranked 12th counts.

        Eleven higher-scored false positives push the only true positive past the 1 and
        10 detection limits, so AP is `1/12` only at 100 max detections.
        """
        false_positives = np.array(
            [[200 + 20 * i, 0, 210 + 20 * i, 10] for i in range(11)], dtype=float
        )
        predictions = Detections(
            xyxy=np.vstack([false_positives, [[0, 0, 50, 50]]]),
            class_id=np.zeros(12, dtype=int),
            confidence=np.r_[np.linspace(0.99, 0.9, 11), 0.5],
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 50, 50]], dtype=float), class_id=np.array([0])
        )

        result = MeanAveragePrecision().update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(1 / 12, abs=1e-6)
        assert result.map50 == pytest.approx(1 / 12, abs=1e-6)

    def test_box_map_plot_shows_figure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Box mAP `plot` draws the bars and hands them to `plt.show` once."""
        from matplotlib import pyplot as plt

        shown: list[bool] = []
        monkeypatch.setattr(plt, "show", lambda: shown.append(True))
        detections = Detections(
            xyxy=np.array([[0, 0, 50, 50]], dtype=float),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        result = MeanAveragePrecision().update(detections, detections).compute()

        result.plot()
        plt.close("all")

        assert shown == [True]


class TestMeanAveragePrecisionMasks:
    @pytest.mark.parametrize(
        ("metric_options", "prediction_rows", "target_rows", "expected_map50"),
        [
            pytest.param(
                {"metric_target": MetricTarget.MASKS},
                slice(0, 16),
                slice(0, 16),
                1.0,
                id="matching-masks",
            ),
            pytest.param(
                {"metric_target": MetricTarget.MASKS},
                slice(0, 16),
                slice(16, 32),
                0.0,
                id="disjoint-masks",
            ),
            pytest.param(
                {},
                slice(0, 16),
                slice(16, 32),
                1.0,
                id="default-boxes-target-ignores-disjoint-masks",
            ),
        ],
    )
    def test_map50_follows_geometry_of_metric_target(
        self,
        metric_options: dict[str, Any],
        prediction_rows: slice,
        target_rows: slice,
        expected_map50: float,
    ) -> None:
        """MASKS target reflects mask IoU; default BOXES target ignores masks."""
        predictions = _mask_detections(prediction_rows, confidence=True)
        targets = _mask_detections(target_rows)
        metric = MeanAveragePrecision(**metric_options)

        result = metric.update([predictions], [targets]).compute()

        assert result.map50 == pytest.approx(expected_map50, abs=1e-6)

    def test_missing_masks_raise(self) -> None:
        """With MASKS target, detections without masks must raise ValueError."""
        predictions = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        targets = _mask_detections(slice(0, 16))
        metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)
        metric.update([predictions], [targets])

        with pytest.raises(ValueError, match="MASKS"):
            metric.compute()

    def test_mask_pixel_count_drives_size_buckets(self) -> None:
        """With MASKS target, object size buckets use mask area, not bbox area."""
        # bbox area is 100*100 = 10000 (large), mask area is 30*30 = 900 (small)
        mask = np.zeros((1, 120, 120), dtype=bool)
        mask[0, 10:40, 10:40] = True
        predictions = Detections(
            xyxy=np.array([[0, 0, 100, 100]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            mask=mask,
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 100, 100]], dtype=np.float64),
            class_id=np.array([0]),
            mask=mask.copy(),
        )
        metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)

        result = metric.update([predictions], [targets]).compute()

        assert result.small_objects is not None
        assert result.large_objects is not None
        assert result.small_objects.map50 == pytest.approx(1.0, abs=1e-6)
        assert result.large_objects.map50 == -1


class TestMeanAveragePrecisionOrientedBoundingBoxes:
    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.float32, 100_000, id="float32"),
            pytest.param(np.float64, 1_000_000_000, id="float64"),
            pytest.param(np.int64, 2**55, id="int64"),
            pytest.param(np.uint64, 2**55, id="uint64"),
        ],
    )
    def test_rotated_boxes_keep_their_size_bucket_at_large_origins(
        self, dtype: type, origin: int
    ) -> None:
        """A rotated 100x50 rectangle remains medium, despite its large envelope."""
        corners: np.ndarray = np.array(
            [[[40, 0], [100, 80], [60, 110], [0, 30]]], dtype=dtype
        )
        corners += dtype(origin)
        targets = Detections(
            xyxy=np.array([[origin, origin, origin + 100, origin + 110]], dtype=dtype),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )
        predictions = Detections(
            xyxy=targets.xyxy.copy(),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            data={ORIENTED_BOX_COORDINATES: corners.copy()},
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        result = metric.update(predictions, targets).compute()

        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        assert result.map50_95 == pytest.approx(1.0)
        assert result.medium_objects.map50_95 == pytest.approx(1.0)
        assert result.small_objects.map50_95 == -1
        assert result.large_objects.map50_95 == -1

    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.float32, 100_000, id="float32"),
            pytest.param(np.float64, 1_000_000_000, id="float64"),
            pytest.param(np.int64, 2**55, id="int64"),
            pytest.param(np.uint64, 2**55, id="uint64"),
        ],
    )
    @pytest.mark.parametrize(
        ("prediction_offset", "expected_map"),
        [
            pytest.param(0, 1.0, id="perfect"),
            pytest.param(30, 0.1, id="partial"),
            pytest.param(200, 0.0, id="disjoint"),
        ],
    )
    def test_scores_preserve_overlap_at_large_origins(
        self, dtype: type, origin: int, prediction_offset: int, expected_map: float
    ) -> None:
        """Translated OBBs retain perfect, partial and disjoint overlap scores."""
        corners: np.ndarray = np.array(
            [[[0, 0], [100, 0], [100, 100], [0, 100]]], dtype=dtype
        )
        target_corners = corners + dtype(origin)
        prediction_corners = target_corners + np.array(
            [prediction_offset, 0], dtype=dtype
        )
        targets = Detections(
            xyxy=np.array([[origin, origin, origin + 100, origin + 100]], dtype=dtype),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: target_corners},
        )
        predictions = Detections(
            xyxy=targets.xyxy
            + np.array([prediction_offset, 0, prediction_offset, 0], dtype=dtype),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            data={ORIENTED_BOX_COORDINATES: prediction_corners},
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        result = metric.update(predictions, targets).compute()

        assert result.map50_95 == pytest.approx(expected_map)

    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.float32, 100_000, id="float32"),
            pytest.param(np.float64, 1_000_000_000, id="float64"),
            pytest.param(np.int64, 2**55, id="int64"),
            pytest.param(np.uint64, 2**55, id="uint64"),
        ],
    )
    @pytest.mark.parametrize(
        ("size", "expected_scores"),
        [
            pytest.param(31, [1.0, -1.0, -1.0], id="small"),
            pytest.param(95, [-1.0, 1.0, -1.0], id="medium"),
            pytest.param(100, [-1.0, -1.0, 1.0], id="large"),
        ],
    )
    def test_size_buckets_preserve_area_at_large_origins(
        self, dtype: type, origin: int, size: int, expected_scores: list[float]
    ) -> None:
        """OBB size buckets depend on polygon area rather than its absolute origin."""
        corners: np.ndarray = np.array(
            [[[0, 0], [size, 0], [size, size], [0, size]]], dtype=dtype
        )
        corners += dtype(origin)
        targets = Detections(
            xyxy=np.array(
                [[origin, origin, origin + size, origin + size]], dtype=dtype
            ),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )
        predictions = Detections(
            xyxy=targets.xyxy.copy(),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            data={ORIENTED_BOX_COORDINATES: corners.copy()},
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        result = metric.update(predictions, targets).compute()

        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        scores = [
            result.small_objects.map50_95,
            result.medium_objects.map50_95,
            result.large_objects.map50_95,
        ]
        assert scores == pytest.approx(expected_scores)

    @pytest.mark.parametrize(
        ("prediction_corners", "target_corners", "expected_map50"),
        [
            pytest.param(
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                1.0,
                id="matching-obb",
            ),
            pytest.param(
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[20, 20], [30, 20], [30, 30], [20, 30]],
                0.0,
                id="disjoint-obb",
            ),
        ],
    )
    def test_map50_follows_oriented_box_overlap(
        self,
        prediction_corners: list[list[int]],
        target_corners: list[list[int]],
        expected_map50: float,
    ) -> None:
        """With OBB target, map50 must reflect OBB IoU, not identical boxes."""
        predictions = _obb_detections(prediction_corners, confidence=True)
        targets = _obb_detections(target_corners)
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        result = metric.update([predictions], [targets]).compute()

        assert result.map50 == pytest.approx(expected_map50, abs=1e-6)

    def test_missing_oriented_boxes_raise(self) -> None:
        """With OBB target, detections without OBB data must raise ValueError."""
        predictions = Detections(
            xyxy=np.array([[0, 0, 30, 30]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        targets = _obb_detections([[0, 0], [10, 0], [10, 10], [0, 10]])
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )
        metric.update([predictions], [targets])

        with pytest.raises(ValueError, match=ORIENTED_BOX_COORDINATES):
            metric.compute()

    def test_asymmetric_oriented_boxes_match_higher_score(self) -> None:
        """Transposing the asymmetric OBB IoU changes which prediction is a hit."""
        box_tl = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=np.float32)
        box_br = np.array([[20, 20], [30, 20], [30, 30], [20, 30]], dtype=np.float32)
        partial_box = np.array(
            [[20, 20], [25, 20], [25, 25], [20, 25]], dtype=np.float32
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64),
            class_id=np.array([0, 0]),
            data={ORIENTED_BOX_COORDINATES: np.stack([box_tl, box_br])},
        )
        # Only the higher-scoring prediction meets the IoU threshold for target1.
        predictions = Detections(
            xyxy=np.array([[20, 20, 30, 30], [20, 20, 25, 25]], dtype=np.float64),
            class_id=np.array([0, 0]),
            confidence=np.array([0.9, 0.8]),
            data={ORIENTED_BOX_COORDINATES: np.stack([box_br, partial_box])},
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        result = metric.update([predictions], [targets]).compute()

        assert result.map50 == pytest.approx(51 / 101)


def test_crowd_gt_ignores_contained_detection() -> None:
    """Detection inside a crowd GT is ignored (not FP) with Jaccard crowd IoU.

    Without Jaccard: small pred's standard IoU with crowd GT is 0.25 < 0.5,
    so pred0 is a FP, which reduces map50. With Jaccard: IoU = 1.0, pred0 is
    matched to crowd and ignored, so only pred1 (perfect TP) is scored -> map50=1.0.
    """
    mask_normal = np.zeros((1, 32, 32), dtype=bool)
    mask_normal[0, :16, :] = True  # normal GT: top half
    mask_crowd = np.ones((1, 32, 32), dtype=bool)  # crowd GT: full image

    targets = Detections(
        xyxy=np.array([[0, 0, 32, 16], [0, 0, 32, 32]], dtype=np.float64),
        class_id=np.array([0, 0]),
        mask=np.concatenate([mask_normal, mask_crowd]),
        data={"iscrowd": np.array([0, 1], dtype=np.int64)},
    )
    # pred0 (conf=0.9): bottom quarter - inside crowd, no overlap with normal GT
    mask_pred0 = np.zeros((1, 32, 32), dtype=bool)
    mask_pred0[0, 16:24, :] = True
    # pred1 (conf=0.8): exact match with normal GT
    mask_pred1 = np.zeros((1, 32, 32), dtype=bool)
    mask_pred1[0, :16, :] = True

    predictions = Detections(
        xyxy=np.array([[0, 16, 32, 24], [0, 0, 32, 16]], dtype=np.float64),
        class_id=np.array([0, 0]),
        confidence=np.array([0.9, 0.8]),
        mask=np.concatenate([mask_pred0, mask_pred1]),
    )
    metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)

    result = metric.update([predictions], [targets]).compute()

    assert result.map50 == pytest.approx(1.0, abs=1e-6)


class TestMeanAveragePrecisionCompactMasks:
    @pytest.mark.parametrize(
        ("compact_targets", "compact_predictions"),
        [
            pytest.param(True, True, id="both-compact"),
            pytest.param(True, False, id="compact-targets"),
            pytest.param(False, True, id="compact-predictions"),
        ],
    )
    def test_keeps_mask_scores_without_densifying(
        self,
        compact_targets: bool,
        compact_predictions: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Match dense threshold and crowd scores using compact mask crops."""
        target_masks = np.zeros((2, 64, 128), dtype=bool)
        target_masks[0, 5:10, 5:25] = True
        target_masks[1, 20:50, 20:80] = True
        pred_masks = np.zeros((2, 64, 128), dtype=bool)
        pred_masks[0, 25:30, 25:40] = True
        pred_masks[1, 5:10, 5:18] = True  # Exactly 0.65 IoU.
        targets = Detections(
            xyxy=mask_to_xyxy(target_masks),
            mask=target_masks,
            class_id=np.array([0, 0]),
            data={ISCROWD_DATA_FIELD: np.array([0, 1])},
        )
        predictions = Detections(
            xyxy=mask_to_xyxy(pred_masks),
            mask=pred_masks,
            class_id=np.array([0, 0]),
            confidence=np.array([0.9, 0.8]),
        )
        dense = (
            MeanAveragePrecision(metric_target=MetricTarget.MASKS)
            .update(predictions, targets)
            .compute()
        )
        if compact_targets:
            targets.mask = CompactMask.from_dense(
                target_masks, targets.xyxy, image_shape=(64, 128)
            )
        if compact_predictions:
            predictions.mask = CompactMask.from_dense(
                pred_masks, predictions.xyxy, image_shape=(64, 128)
            )

        def reject_densification(*args: object, **kwargs: object) -> None:
            """Fail if evaluation expands a compact mask to the full image."""
            pytest.fail("CompactMask.to_dense() was called during mAP evaluation")

        monkeypatch.setattr(CompactMask, "to_dense", reject_densification)
        result = (
            MeanAveragePrecision(metric_target=MetricTarget.MASKS)
            .update(predictions, targets)
            .compute()
        )

        np.testing.assert_array_equal(result.mAP_scores, dense.mAP_scores)
        assert result.mAP_scores[3] == pytest.approx(1.0)
        assert result.mAP_scores[4] == 0.0

    def test_overlapping_crops_with_disjoint_pixels_do_not_match(self) -> None:
        """Identical crop boxes can still have zero foreground overlap."""
        target_mask = (np.indices((8, 8)).sum(axis=0) % 2 == 0)[np.newaxis]
        prediction_mask = ~target_mask
        boxes = np.array([[0, 0, 7, 7]])
        targets = Detections(
            xyxy=boxes,
            mask=CompactMask.from_dense(target_mask, boxes, (8, 8)),
            class_id=np.array([0]),
        )
        predictions = Detections(
            xyxy=boxes,
            mask=CompactMask.from_dense(prediction_mask, boxes, (8, 8)),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        result = (
            MeanAveragePrecision(metric_target=MetricTarget.MASKS)
            .update(predictions, targets)
            .compute()
        )

        assert result.map50_95 == 0.0


def _boxes_with_corners(
    xyxy: list[list[float]],
    confidence: list[float] | None = None,
    iscrowd: list[int] | None = None,
) -> Detections:
    """Build class 0 `Detections` whose oriented boxes are their axis-aligned boxes."""
    boxes = np.array(xyxy, dtype=np.float64)
    x_min, y_min, x_max, y_max = boxes.T
    corners = np.stack(
        [
            np.stack([x_min, y_min], axis=1),
            np.stack([x_max, y_min], axis=1),
            np.stack([x_max, y_max], axis=1),
            np.stack([x_min, y_max], axis=1),
        ],
        axis=1,
    )
    data: dict[str, Any] = {ORIENTED_BOX_COORDINATES: corners}
    if iscrowd is not None:
        data["iscrowd"] = np.array(iscrowd)
    return Detections(
        xyxy=boxes,
        class_id=np.zeros(len(xyxy), dtype=int),
        confidence=None if confidence is None else np.array(confidence),
        data=data,
    )


class TestMeanAveragePrecisionOrientedBoxesCrowdBranch:
    """Crowd targets use the COCO crowd IoU for oriented boxes, as for boxes."""

    @pytest.mark.parametrize(
        "metric_target", [MetricTarget.BOXES, MetricTarget.ORIENTED_BOUNDING_BOXES]
    )
    def test_exact_threshold_crowd_overlap_is_ignored(
        self, metric_target: MetricTarget
    ) -> None:
        """A crowd overlap exactly at 0.5 does not lower mAP at 0.5."""
        # Arrange
        targets = _boxes_with_corners([[2, 0, 3, 1], [0, 0, 0.5, 1]], iscrowd=[0, 1])
        predictions = _boxes_with_corners(
            [[0, 0, 1, 1], [2, 0, 3, 1]], confidence=[0.9, 0.8]
        )
        metric = MeanAveragePrecision(metric_target=metric_target)

        # Act
        result = metric.update(predictions, targets).compute()

        # Assert
        assert result.map50 == pytest.approx(1.0)

    def test_small_contained_crowd_overlap_uses_detection_area(self) -> None:
        """A tiny positive detection area does not reduce crowd overlap."""
        # Arrange
        corners = np.array([[[0, 0], [1e-8, 0], [1e-8, 1e-8], [0, 1e-8]]])

        # Act
        iou = mean_average_precision._oriented_box_iou_with_jaccard(
            corners, corners, is_crowd=[True]
        )

        # Assert
        np.testing.assert_allclose(iou, [[1.0]], rtol=1e-6)

    def test_zero_area_detection_has_zero_crowd_overlap(self) -> None:
        """A zero-area detection produces zero crowd overlap."""
        # Arrange
        crowd = np.array([[[0, 0], [2, 0], [2, 2], [0, 2]]], dtype=float)
        detection = np.array([[[0, 0], [0.5, 0.5], [1, 1], [1.5, 1.5]]])

        # Act
        with np.errstate(divide="raise", invalid="raise"):
            iou = mean_average_precision._oriented_box_iou_with_jaccard(
                crowd, detection, is_crowd=[True]
            )

        # Assert
        np.testing.assert_array_equal(iou, [[0.0]])

    def test_oriented_crowd_iou_divides_by_detection_area(self) -> None:
        """Crowd overlap is the intersection over the detection area."""
        # Arrange
        square = [[0, 0], [10, 0], [10, 10], [0, 10]]
        shifted = [[5, 0], [15, 0], [15, 10], [5, 10]]
        boxes_true = np.array([square, square], dtype=np.float64)
        boxes_detection = np.array([shifted], dtype=np.float64)

        # Act
        iou = mean_average_precision._oriented_box_iou_with_jaccard(
            boxes_true, boxes_detection, is_crowd=[True, False]
        )

        # Assert
        np.testing.assert_allclose(iou, [[0.5, 1 / 3]])

    def test_wide_float16_crowd_iou_divides_by_detection_area(self) -> None:
        """Wide float16 boxes keep the crowd score at 2/3, not the plain IoU of 1/2."""
        # Arrange
        true_box = [[-60000, -10], [30000, -10], [30000, 10], [-60000, 10]]
        shifted = [[-30000, -10], [60000, -10], [60000, 10], [-30000, 10]]
        boxes_true = np.array([true_box, true_box], dtype=np.float16)
        boxes_detection = np.array([shifted], dtype=np.float16)

        # Act
        iou = mean_average_precision._oriented_box_iou_with_jaccard(
            boxes_true, boxes_detection, is_crowd=[True, False]
        )

        # Assert
        np.testing.assert_allclose(iou, [[2 / 3, 1 / 2]], rtol=1e-3)

    def test_axis_aligned_crowd_scores_match_pycocotools_boxes(self) -> None:
        """Axis-aligned oriented boxes with a crowd target score like COCO boxes."""
        # Arrange
        # One prediction lies inside the crowd target, and one covers it at a
        # crowd IoU of 0.5625, which matches only at the thresholds 0.5 and 0.55.
        targets = _boxes_with_corners(
            [[100, 100, 140, 140], [0, 0, 64, 64]], iscrowd=[0, 1]
        )
        predictions = _boxes_with_corners(
            [[8, 8, 40, 40], [40, 40, 72, 72], [100, 100, 140, 140]],
            confidence=[0.9, 0.85, 0.8],
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        # Act
        result = metric.update(predictions, targets).compute()

        # Assert
        reference = evaluate_detections(predictions, targets)
        assert result.small_objects is not None
        assert result.medium_objects is not None
        assert result.large_objects is not None
        scores = [
            result.map50_95,
            result.map50,
            result.map75,
            result.small_objects.map50_95,
            result.medium_objects.map50_95,
            result.large_objects.map50_95,
        ]
        np.testing.assert_allclose(scores, reference.stats[:6])

    def test_rotated_crowd_target_ignores_contained_detection(self) -> None:
        """A detection inside a rotated crowd target is ignored, not a false positive.

        The square lies inside the diamond, so its crowd IoU is 1.0. Its standard IoU is
        0.08, which made it a false positive above the perfect match.
        """
        # Arrange
        diamond = [[100, 50], [150, 100], [100, 150], [50, 100]]
        target_box = [[200, 200], [240, 200], [240, 240], [200, 240]]
        inside_square = [[90, 90], [110, 90], [110, 110], [90, 110]]
        targets = Detections(
            xyxy=np.array([[50, 50, 150, 150], [200, 200, 240, 240]], dtype=float),
            class_id=np.array([0, 0]),
            data={
                ORIENTED_BOX_COORDINATES: np.array([diamond, target_box], dtype=float),
                "iscrowd": np.array([1, 0]),
            },
        )
        predictions = Detections(
            xyxy=np.array([[90, 90, 110, 110], [200, 200, 240, 240]], dtype=float),
            class_id=np.array([0, 0]),
            confidence=np.array([0.9, 0.8]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [inside_square, target_box], dtype=float
                )
            },
        )
        metric = MeanAveragePrecision(
            metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES
        )

        # Act
        result = metric.update(predictions, targets).compute()

        # Assert
        assert result.map50_95 == pytest.approx(1.0)


class TestMaskIouWithJaccard:
    """Tests for dense-mask IoU validation and temporary-buffer bounds."""

    def test_rejects_equal_area_masks_with_different_shapes(self) -> None:
        """Masks with equal pixel counts but different height and width must fail."""
        predictions = Detections(
            xyxy=np.array([[0, 0, 6, 2]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            mask=np.ones((1, 2, 6), dtype=bool),
        )
        targets = Detections(
            xyxy=np.array([[0, 0, 4, 3]], dtype=np.float64),
            class_id=np.array([0]),
            mask=np.ones((1, 3, 4), dtype=bool),
        )
        metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)

        with pytest.raises(ValueError, match="spatial dimensions"):
            metric.update(predictions, targets).compute()

    def test_does_not_stack_all_ground_truth_masks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The evaluator must materialize ground truths in bounded chunks."""
        masks_true = [
            np.ones((4, 4), dtype=bool),
            np.zeros((4, 4), dtype=bool),
        ]
        masks_detection = [np.ones((4, 4), dtype=bool)]
        original_asarray = np.asarray
        ground_truth_mask_ids = {id(mask) for mask in masks_true}
        chunk_sizes: list[int] = []

        def track_ground_truth_chunks(
            masks: object, *args: Any, **kwargs: Any
        ) -> np.ndarray:
            """Record each materialized ground-truth chunk."""
            # Only non-empty ground-truth mask lists; `np.asarray` has other callers.
            if (
                isinstance(masks, list)
                and masks
                and all(id(mask) in ground_truth_mask_ids for mask in masks)
            ):
                chunk_sizes.append(len(masks))
            chunk: np.ndarray = original_asarray(masks, *args, **kwargs)
            return chunk

        monkeypatch.setattr(mean_average_precision, "_MASK_IOU_GT_BUFFER_BYTES", 176)
        monkeypatch.setattr(np, "asarray", track_ground_truth_chunks)

        iou = mean_average_precision._mask_iou_with_jaccard(
            masks_true, masks_detection, [False, False]
        )

        assert chunk_sizes == [1, 1]
        np.testing.assert_allclose(iou, np.array([[1.0, 0.0]]))

    def test_crowd_iou_is_applied_in_each_ground_truth_chunk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Crowd columns retain their special denominator across GT chunks."""
        masks_true = [
            np.array([[True, False], [False, False]]),
            np.ones((2, 2), dtype=bool),
        ]
        masks_detection = [np.array([[False, False], [False, True]])]
        monkeypatch.setattr(mean_average_precision, "_MASK_IOU_GT_BUFFER_BYTES", 56)

        iou = mean_average_precision._mask_iou_with_jaccard(
            masks_true, masks_detection, [False, True]
        )

        np.testing.assert_allclose(iou, np.array([[0.0, 1.0]]))


class TestMeanAveragePrecisionIgnoreFlag:
    """Tests for explicit target ignore flags in COCO-style evaluation."""

    def test_user_ignore_flag_excludes_target_from_scoring(self) -> None:
        """Targets marked ignored by the user must not count as normal GT."""
        targets = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
            class_id=np.array([0]),
            data={"ignore": np.array([1], dtype=np.int64)},
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )
        metric = MeanAveragePrecision()

        result = metric.update([predictions], [targets]).compute()

        assert result.map50 == pytest.approx(-1.0, abs=1e-6)

    def test_normal_gt_matched_correctly_alongside_crowd_gt(self) -> None:
        """Normal GT is matched and scored when a crowd GT is also present."""
        mask_normal = np.zeros((1, 32, 32), dtype=bool)
        mask_normal[0, :16, :] = True
        mask_crowd = np.ones((1, 32, 32), dtype=bool)

        targets = Detections(
            xyxy=np.array([[0, 0, 32, 16], [0, 0, 32, 32]], dtype=np.float64),
            class_id=np.array([0, 0]),
            mask=np.concatenate([mask_normal, mask_crowd]),
            data={"iscrowd": np.array([0, 1], dtype=np.int64)},
        )
        mask_pred = np.zeros((1, 32, 32), dtype=bool)
        mask_pred[0, :16, :] = True  # exact match with normal GT

        predictions = Detections(
            xyxy=np.array([[0, 0, 32, 16]], dtype=np.float64),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            mask=mask_pred,
        )
        metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)

        result = metric.update([predictions], [targets]).compute()

        assert result.map50 == pytest.approx(1.0, abs=1e-6)


def test_asymmetric_masks_orient_iou_correctly() -> None:
    """Transposing the asymmetric mask IoU changes which prediction is a hit."""
    top_mask = np.zeros((1, 32, 32), dtype=bool)
    top_mask[0, :16, :] = True
    bottom_mask = np.zeros((1, 32, 32), dtype=bool)
    bottom_mask[0, 16:, :] = True

    # target0 = top half, target1 = bottom half
    targets = Detections(
        xyxy=np.array([[0, 0, 32, 16], [0, 16, 32, 32]], dtype=np.float64),
        class_id=np.array([0, 0]),
        mask=np.concatenate([top_mask, bottom_mask]),
    )
    partial_mask = np.zeros_like(bottom_mask)
    partial_mask[0, 16:, :8] = True
    # Only the bottom-half prediction meets the IoU threshold for target1.
    predictions = Detections(
        xyxy=np.array([[0, 16, 32, 32], [0, 16, 8, 32]], dtype=np.float64),
        class_id=np.array([0, 0]),
        confidence=np.array([0.9, 0.8]),
        mask=np.concatenate([bottom_mask, partial_mask]),
    )
    metric = MeanAveragePrecision(metric_target=MetricTarget.MASKS)

    result = metric.update([predictions], [targets]).compute()

    assert result.map50 == pytest.approx(51 / 101)


class TestEvaluationDatasetLoadPredictions:
    """Tests for `EvaluationDataset.load_predictions` input validation."""

    @pytest.mark.parametrize(
        ("known_image_ids", "prediction_image_ids"),
        [
            pytest.param([1], [999], id="all-unknown-ids"),
            pytest.param([1, 2], [1, 999], id="mixed-known-and-unknown-ids"),
            pytest.param([], [1], id="empty-dataset-with-nonempty-predictions"),
        ],
    )
    def test_unknown_image_id_raises_value_error(
        self, known_image_ids: list[int], prediction_image_ids: list[int]
    ) -> None:
        """Predictions referencing any unknown image id raise ValueError."""
        dataset = EvaluationDataset(
            targets={
                "images": [{"id": image_id} for image_id in known_image_ids],
                "annotations": [],
                "categories": [{"id": 1}],
            }
        )
        predictions: list[_TypeCocoDict] = [
            {"image_id": image_id, "category_id": 1, "bbox": [0, 0, 1, 1]}
            for image_id in prediction_image_ids
        ]

        with pytest.raises(ValueError, match="current coco set"):
            dataset.load_predictions(predictions)

    def test_predictions_subset_of_known_ids_does_not_raise(self) -> None:
        """Predictions referencing only a subset of known image ids are accepted."""
        dataset = EvaluationDataset(
            targets={
                "images": [{"id": 1}, {"id": 2}],
                "annotations": [],
                "categories": [{"id": 1}],
            }
        )
        predictions: list[_TypeCocoDict] = [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]}
        ]

        result = dataset.load_predictions(predictions)

        loaded_annotations = result.get_annotations([1])
        assert len(loaded_annotations) == 1
        assert loaded_annotations[0]["image_id"] == 1
        assert loaded_annotations[0]["category_id"] == 1
        assert loaded_annotations[0]["bbox"] == [0, 0, 1, 1]


def test_size_bucket_scores_are_unchanged() -> None:
    """One imperfect box per size bucket keeps its pinned bucket and overall mAP."""
    # Arrange
    targets = Detections(
        xyxy=np.array(
            [[0, 0, 20, 20], [100, 100, 150, 150], [200, 200, 320, 320]],
            dtype=np.float32,
        ),
        class_id=np.array([0, 0, 0]),
    )
    predictions = Detections(
        xyxy=np.array(
            [
                [1, 1, 21, 21],
                [105, 100, 155, 150],
                [200, 200, 320, 330],
                [400, 400, 450, 450],
            ],
            dtype=np.float32,
        ),
        confidence=np.array([0.9, 0.8, 0.7, 0.95]),
        class_id=np.array([0, 0, 0, 0]),
    )

    # Act
    result = MeanAveragePrecision().update(predictions, targets).compute()

    # Assert
    # Every bucket scores differently, so reading one bucket's precision
    # slice for another fails here.
    assert result.small_objects is not None
    assert result.medium_objects is not None
    assert result.large_objects is not None
    scores = [
        result.map50_95,
        result.small_objects.map50_95,
        result.medium_objects.map50_95,
        result.large_objects.map50_95,
    ]
    assert scores == pytest.approx([0.5418316831683168, 0.7, 0.35, 0.9], abs=1e-6)


def test_sizes_outside_evaluated_area_ranges_score_sentinel() -> None:
    """Without the small range, medium keeps its score and small scores -1."""
    # Arrange
    # One medium target and a prediction at IoU 0.82, which matches at the
    # thresholds 0.5 to 0.8.
    targets = EvaluationDataset(
        targets={
            "images": [{"id": 0}],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 0,
                    "category_id": 0,
                    "bbox": [100, 100, 50, 50],
                    "area": 2500.0,
                    "iscrowd": 0,
                }
            ],
            "categories": [{"id": 0}],
        }
    )
    predictions = targets.load_predictions(
        [
            {
                "image_id": 0,
                "category_id": 0,
                "bbox": [105, 100, 50, 50],
                "score": 0.8,
            }
        ]
    )
    evaluator = COCOEvaluator(targets, predictions)
    evaluator.params.area_range = [
        [0, mean_average_precision.MAX_ALL_OBJECT_AREA],
        [
            mean_average_precision.SMALL_OBJECT_AREA,
            mean_average_precision.MEDIUM_OBJECT_AREA,
        ],
        [
            mean_average_precision.MEDIUM_OBJECT_AREA,
            mean_average_precision.MAX_ALL_OBJECT_AREA,
        ],
    ]

    # Act
    evaluator.evaluate()

    # Assert
    matched = [1.0] * 7 + [0.0] * 3
    np.testing.assert_allclose(
        np.asarray(evaluator.results["mAP_scores_all_sizes"]), matched
    )
    np.testing.assert_allclose(
        np.asarray(evaluator.results["mAP_scores_medium"]), matched
    )
    np.testing.assert_allclose(
        np.asarray(evaluator.results["mAP_scores_small"]), [-1.0] * 10
    )
    np.testing.assert_allclose(
        np.asarray(evaluator.results["mAP_scores_large"]), [-1.0] * 10
    )
    np.testing.assert_allclose(
        np.asarray(evaluator.results["ap_per_class_small"]), [[-1.0] * 10]
    )


class TestMeanAveragePrecisionPycocotoolsParity:
    """Scores match pycocotools where float32 rounding would move a threshold."""

    @pytest.mark.parametrize("num_objects", [1, 2])
    def test_perfect_predictions_score_exactly_one(self, num_objects: int) -> None:
        """Perfect predictions score 1.0, not 1.0 minus the precision epsilon."""
        # Arrange
        xyxy = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(num_objects)])
        targets = Detections(xyxy=xyxy, class_id=np.zeros(num_objects, dtype=int))
        predictions = Detections(
            xyxy=xyxy,
            class_id=np.zeros(num_objects, dtype=int),
            confidence=np.full(num_objects, 0.9),
        )

        # Act
        result = MeanAveragePrecision().update(predictions, targets).compute()

        # Assert
        reference = evaluate_detections(predictions, targets)
        np.testing.assert_allclose(
            [result.map50_95, result.map50, result.map75],
            reference.stats[:3],
            atol=3e-16,
            rtol=0,
        )
        assert result.map50_95 == 1.0
        assert result.map50 == 1.0
        assert result.map75 == 1.0

    def test_recall_landing_on_recall_threshold_matches_pycocotools(self) -> None:
        """Recall 0.7 of 10 targets samples precision where pycocotools does."""
        targets_xyxy = np.array([[i * 20, 0, i * 20 + 10, 10] for i in range(10)])
        false_positives_xyxy = np.array(
            [[i * 20, 100, i * 20 + 10, 110] for i in range(10)]
        )
        # Seven hits, ten misses, then an eighth hit: recall reaches exactly 0.7
        # before the precision drops.
        predictions_xyxy = np.vstack(
            [targets_xyxy[:7], false_positives_xyxy, targets_xyxy[7:8]]
        )
        targets = Detections(xyxy=targets_xyxy, class_id=np.zeros(10, dtype=int))
        predictions = Detections(
            xyxy=predictions_xyxy,
            class_id=np.zeros(len(predictions_xyxy), dtype=int),
            confidence=np.linspace(0.99, 0.5, len(predictions_xyxy)),
        )

        result = MeanAveragePrecision().update(predictions, targets).compute()

        reference = evaluate_detections(predictions, targets)
        assert result.map50 == pytest.approx(reference.stats[1], abs=1e-6)

    @pytest.mark.parametrize(
        "scale", [pytest.param(1, id="pixels"), pytest.param(0.01, id="normalized")]
    )
    @pytest.mark.parametrize("prediction_width", [65, 70, 90, 95])
    def test_iou_landing_on_iou_threshold_matches_pycocotools(
        self, prediction_width: int, scale: float
    ) -> None:
        """An IoU equal to a threshold counts as a match at it, as in pycocotools."""
        targets = Detections(
            xyxy=np.array([[0, 0, 100, 10]]) * scale, class_id=np.array([0])
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, prediction_width, 10]]) * scale,
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        result = MeanAveragePrecision().update(predictions, targets).compute()

        reference = evaluate_detections(predictions, targets)
        assert result.map50_95 == pytest.approx(reference.stats[0])

    @pytest.mark.parametrize("prediction_width", [65, 70, 90, 95])
    def test_mask_iou_landing_on_iou_threshold_matches_pycocotools(
        self, prediction_width: int
    ) -> None:
        """A mask IoU equal to a threshold matches at it, as in pycocotools."""
        target_mask = np.zeros((1, 20, 120), dtype=bool)
        target_mask[0, :10, :100] = True
        prediction_mask = np.zeros((1, 20, 120), dtype=bool)
        prediction_mask[0, :10, :prediction_width] = True
        targets = Detections(
            xyxy=np.array([[0, 0, 100, 10]]), mask=target_mask, class_id=np.array([0])
        )
        predictions = Detections(
            xyxy=np.array([[0, 0, prediction_width, 10]]),
            mask=prediction_mask,
            class_id=np.array([0]),
            confidence=np.array([0.9]),
        )

        result = (
            MeanAveragePrecision(metric_target=MetricTarget.MASKS)
            .update(predictions, targets)
            .compute()
        )

        reference = evaluate_detections(predictions, targets, MetricTarget.MASKS)
        assert result.map50_95 == pytest.approx(reference.stats[0])


def _sparse_category_detections() -> tuple[list[Detections], list[Detections]]:
    """Build predictions and targets where each image holds few of the 40 classes.

    Scores repeat across images, so the result depends on the image order too.
    """
    rng = np.random.default_rng(0)
    predictions, targets = [], []
    for _ in range(12):
        xyxy = np.array([[0, 0, 20, 20], [50, 0, 110, 60], [0, 150, 120, 270]])
        class_id = rng.integers(0, 40, len(xyxy))
        targets.append(Detections(xyxy=xyxy, class_id=class_id))
        # Move one box off its target and give another one a random class.
        shifted = xyxy + np.array([[0], [30], [2]])
        predicted_class_id = class_id.copy()
        predicted_class_id[2] = rng.choice([class_id[2], rng.integers(0, 40)])
        predictions.append(
            Detections(
                xyxy=np.vstack([xyxy, shifted]),
                class_id=np.concatenate([class_id, predicted_class_id]),
                confidence=rng.choice([0.3, 0.6, 0.9], 2 * len(xyxy)),
            )
        )
    return predictions, targets


class TestMeanAveragePrecisionSparseCategories:
    """Images hold few of the categories, as in LVIS and other long-tailed sets."""

    def test_scores_match_pycocotools(self) -> None:
        """Every headline and per-class score equals the pycocotools one."""
        predictions, targets = _sparse_category_detections()

        result = MeanAveragePrecision().update(predictions, targets).compute()

        reference = evaluate_detections(predictions, targets)
        np.testing.assert_allclose(_size_bucket_scores(result), reference.stats[3:6])
        # The reference also has rows for classes that only predictions name.
        rows = np.isin(reference.params.catIds, result.matched_classes)
        reference_precision = reference.eval["precision"][:, :, rows, 0, -1]
        np.testing.assert_allclose(
            result.ap_per_class, reference_precision.mean(axis=1).T
        )

    def test_evaluates_only_pairs_with_annotations(self) -> None:
        """Image and category pairs without any box cost no IoU and no result."""
        # Arrange
        predictions, targets = _sparse_category_detections()
        metric = MeanAveragePrecision()
        dataset = EvaluationDataset(metric._prepare_targets(targets))
        evaluator = COCOEvaluator(
            dataset, dataset.load_predictions(metric._prepare_predictions(predictions))
        )
        annotations = [
            *dataset.dataset["annotations"],
            *evaluator.coco_predictions.dataset["annotations"],
        ]
        # Classes without any target are not scored, so their boxes do not count.
        expected_pairs = {
            (annotation["image_id"], annotation["category_id"])
            for annotation in annotations
            if annotation["category_id"] in evaluator.params.cat_ids
        }

        # Act
        evaluator.evaluate()

        # Assert
        assert set(evaluator.ious) == expected_pairs
        assert len(evaluator.eval_imgs) == 4 * len(expected_pairs)


def _rectangle_detections(
    xyxy: list[list[int]],
    confidence: list[float] | None = None,
    area: list[float] | None = None,
) -> Detections:
    """Build class 0 `Detections` whose masks fill their integer boxes."""
    masks = np.zeros((len(xyxy), 128, 128), dtype=bool)
    for index, (x_min, y_min, x_max, y_max) in enumerate(xyxy):
        masks[index, y_min:y_max, x_min:x_max] = True
    return Detections(
        xyxy=np.array(xyxy, dtype=np.float64),
        mask=masks,
        class_id=np.zeros(len(xyxy), dtype=int),
        confidence=None if confidence is None else np.array(confidence),
        data={} if area is None else {AREA_DATA_FIELD: np.array(area)},
    )


def _size_bucket_scores(result: MeanAveragePrecisionResult) -> list[float]:
    """Read the small, medium and large mAP@[.50:.95] of a result."""
    scores = []
    for bucket in (result.small_objects, result.medium_objects, result.large_objects):
        assert bucket is not None
        scores.append(bucket.map50_95)
    return scores


class TestMeanAveragePrecisionSizeBucketParity:
    """Objects fall in the size buckets that pycocotools gives them."""

    @pytest.mark.parametrize("metric_target", [MetricTarget.BOXES, MetricTarget.MASKS])
    def test_prediction_area_metadata_keeps_geometry_bucket(
        self, metric_target: MetricTarget
    ) -> None:
        """A prediction is sized by its geometry, not by its area metadata."""
        # Arrange
        # A small target with a perfect prediction, and a higher-scored medium
        # false positive whose area metadata says it is small.
        targets = _rectangle_detections([[0, 0, 20, 20]])
        predictions = _rectangle_detections(
            [[0, 0, 20, 20], [60, 60, 100, 100]],
            confidence=[0.5, 0.9],
            area=[400.0, 300.0],
        )

        # Act
        result = (
            MeanAveragePrecision(metric_target=metric_target)
            .update(predictions, targets)
            .compute()
        )

        # Assert
        reference = evaluate_detections(predictions, targets, metric_target)
        np.testing.assert_allclose(_size_bucket_scores(result), reference.stats[3:6])

    @pytest.mark.parametrize(
        ("side", "target_area"),
        [
            pytest.param(32, 1023.99998, id="just-below-small-limit"),
            pytest.param(32, 1024.00003, id="just-above-small-limit"),
            pytest.param(96, 9215.9997, id="just-below-medium-limit"),
            pytest.param(96, 9216.0004, id="just-above-medium-limit"),
        ],
    )
    def test_target_area_near_limit_stays_in_one_bucket(
        self, side: int, target_area: float
    ) -> None:
        """A target area near 32² or 96² falls in one bucket, not in both."""
        # Arrange
        # float32 rounds each of these areas onto the limit, which both
        # neighbouring buckets include.
        targets = _rectangle_detections([[0, 0, side, side]], area=[target_area])
        predictions = _rectangle_detections([[0, 0, side, side]], confidence=[0.9])

        # Act
        result = MeanAveragePrecision().update(predictions, targets).compute()

        # Assert
        reference = evaluate_detections(predictions, targets)
        np.testing.assert_allclose(_size_bucket_scores(result), reference.stats[3:6])


class _DtypeOnlyAstypeArray(np.ndarray[Any, np.dtype[np.bool_]]):
    """Provide Boolean backing storage with a dtype-only cast method."""

    def astype(  # type: ignore[override]
        self, dtype: type[bool]
    ) -> np.ndarray[Any, np.dtype[np.bool_]]:
        """Cast the backing data using only a dtype argument."""
        return np.asarray(self).astype(dtype)


@pytest.mark.parametrize(
    ("use_subclass", "match_visible", "expected_map50"),
    [
        pytest.param(False, False, 0.0, id="hidden-pixels-do-not-match"),
        pytest.param(False, True, 1.0, id="visible-pixels-match"),
        pytest.param(True, True, 1.0, id="subclass-visible-pixels-match"),
    ],
)
def test_mask_map_treats_masked_array_entries_as_background(
    use_subclass: bool, match_visible: bool, expected_map50: float
) -> None:
    """Score only the visible foreground of a masked target."""
    # Arrange
    pixels = np.ones((1, 100, 100), dtype=bool)
    hidden = np.zeros_like(pixels)
    hidden[:, 10:90, 10:90] = True
    target_pixels = pixels.view(_DtypeOnlyAstypeArray) if use_subclass else pixels
    prediction_pixels = ~hidden if match_visible else pixels

    prediction = Detections(
        xyxy=np.array([[0, 0, 100, 100]], dtype=np.float32),
        mask=prediction_pixels,
        class_id=np.array([0]),
        confidence=np.array([0.9]),
    )
    target = Detections(
        xyxy=np.array([[0, 0, 100, 100]], dtype=np.float32),
        mask=np.ma.array(target_pixels, mask=hidden),
        class_id=np.array([0]),
    )

    # Act
    result = (
        MeanAveragePrecision(MetricTarget.MASKS).update(prediction, target).compute()
    )

    # Assert
    assert result.map50 == pytest.approx(expected_map50)
