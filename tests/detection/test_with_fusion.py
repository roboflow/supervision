"""Exercise the public detection fusion API across supported geometries."""

from __future__ import annotations

import threading
from copy import deepcopy
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.overlap._fusion import _box_weighted_box_fusion
from supervision.detection.overlap.iou import OverlapMetric, OverlapOn
from supervision.detection.overlap.nms import FusionBoxWeights
from supervision.detection.shapes.compact_mask import CompactMask


def _pair(**overrides: object) -> Detections:
    """Two overlapping boxes of class 0 that fuse into one detection."""
    fields: dict[str, object] = {
        "xyxy": np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float64),
        "confidence": np.array([0.9, 0.8]),
        "class_id": np.array([0, 0]),
    }
    fields.update(overrides)
    return Detections(**fields)  # type: ignore[arg-type]


def _axis_corners(xyxy: np.ndarray) -> np.ndarray:
    """Corners (top-left, top-right, bottom-right, bottom-left) of axis-aligned
    boxes."""
    x1, y1, x2, y2 = xyxy.T
    return np.stack(
        [
            np.stack([x1, y1], axis=1),
            np.stack([x2, y1], axis=1),
            np.stack([x2, y2], axis=1),
            np.stack([x1, y2], axis=1),
        ],
        axis=1,
    )


def _rotated_box(
    width: float,
    height: float,
    degrees: float,
    origin: tuple[float, float],
    shift: float = 0.0,
) -> np.ndarray:
    """Corners of a `width` x `height` box turned by `degrees` around `origin`.

    `shift` moves the box along its own first edge before the rotation.
    """
    angle = np.deg2rad(degrees)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    base = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
    shifted = base + np.array([shift, 0.0])
    return np.asarray(shifted @ rotation.T + np.asarray(origin))


def _oriented(
    corners: np.ndarray, confidence: list[float], **overrides: object
) -> Detections:
    """Oriented-box detections of class 0 whose `xyxy` is the corners' envelope."""
    points = corners.reshape(len(corners), 4, 2)
    xyxy = np.concatenate([points.min(axis=1), points.max(axis=1)], axis=1)
    fields: dict[str, object] = {
        "xyxy": xyxy,
        "confidence": np.array(confidence),
        "class_id": np.zeros(len(corners), dtype=int),
        "data": {ORIENTED_BOX_COORDINATES: corners},
    }
    fields.update(overrides)
    return Detections(**fields)  # type: ignore[arg-type]


def _rect_masks(
    shape: tuple[int, int], rectangles: list[tuple[int, int, int, int]]
) -> np.ndarray:
    """Boolean masks, one filled `(x_min, y_min, x_max, y_max)` rectangle each."""
    masks = np.zeros((len(rectangles), *shape), dtype=bool)
    for index, (x_min, y_min, x_max, y_max) in enumerate(rectangles):
        masks[index, y_min:y_max, x_min:x_max] = True
    return masks


def _with_masks(
    masks: npt.NDArray[np.bool_] | CompactMask,
    confidence: list[float],
    **overrides: object,
) -> Detections:
    """Detections of class 0 whose boxes are the bounds of the given masks."""
    boxes = []
    for mask in masks:
        rows, columns = np.nonzero(mask)
        boxes.append([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1])
    fields: dict[str, object] = {
        "xyxy": np.array(boxes, dtype=np.float64),
        "mask": masks,
        "confidence": np.array(confidence),
        "class_id": np.zeros(len(masks), dtype=int),
    }
    fields.update(overrides)
    return Detections(**fields)  # type: ignore[arg-type]


def _masked_pair() -> Detections:
    """Two overlapping boxes with rectangular masks on a 20x20 image."""
    masks = np.zeros((2, 20, 20), dtype=bool)
    masks[0, 0:10, 0:10] = True
    masks[1, 1:11, 1:11] = True
    return _pair(mask=masks)


class TestWithFusion:
    """`Detections.with_fusion` fuses overlapping detections into one."""

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            pytest.param(
                {"confidence": np.array([0.9, -0.4])},
                "Confidences .* must be finite and non-negative",
                id="negative-confidence",
            ),
            pytest.param(
                {"confidence": np.array([0.9, np.nan])},
                "Confidences .* must be finite and non-negative",
                id="nonfinite-confidence",
            ),
            pytest.param(
                {"xyxy": np.array([[10.0, 0, 0, 10], [1.0, 1, 11, 11]])},
                "Boxes .* must have finite",
                id="reversed-corners",
            ),
            pytest.param(
                {"class_id": np.array([0, np.nan])},
                "Class ids .* must be finite",
                id="nonfinite-class-id",
            ),
            # Fusion weights by confidence, so it cannot run without it.
            pytest.param(
                {"confidence": None},
                "confidence must be given",
                id="missing-confidence",
            ),
            # Class-aware fusion needs class ids and names the escape hatch.
            pytest.param({"class_id": None}, "class_agnostic=True", id="no-class-id"),
        ],
    )
    def test_rejects_invalid_operands(
        self, overrides: dict[str, np.ndarray | None], message: str
    ) -> None:
        """Reject inputs the legacy array fusion API cannot cluster."""
        detections = _pair(**overrides)

        with pytest.raises(ValueError, match=message):
            detections.with_fusion()

    def test_fuses_overlapping_boxes_with_confidence_weights(self) -> None:
        """The fused box is the confidence-weighted mean; the score is the mean."""
        detections = _pair()

        fused = detections.with_fusion(threshold=0.5)

        weighted_corner = 0.8 / 1.7
        assert len(fused) == 1
        assert np.allclose(
            fused.xyxy,
            [
                [
                    weighted_corner,
                    weighted_corner,
                    10 + weighted_corner,
                    10 + weighted_corner,
                ]
            ],
        )
        assert fused.confidence is not None
        assert np.allclose(fused.confidence, [0.85])

    def test_matches_box_weighted_box_fusion_on_stacked_predictions(self) -> None:
        """The method reproduces the array kernel's rows for the same inputs."""
        xyxy = np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [2, 2, 12, 12]],
            dtype=np.float64,
        )
        confidence = np.array([0.9, 0.8, 0.7, 0.6])
        class_id = np.array([0, 0, 1, 1])
        detections = Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
        predictions = np.column_stack([xyxy, confidence, class_id])

        fused = detections.with_fusion(num_models=2)
        expected = _box_weighted_box_fusion(predictions, num_models=2)

        assert np.array_equal(fused.xyxy, expected[:, :4])
        assert fused.confidence is not None
        assert np.array_equal(fused.confidence, expected[:, 4])
        assert fused.class_id is not None
        assert np.array_equal(fused.class_id, expected[:, 5].astype(int))

    def test_class_aware_fusion_keeps_classes_apart(self) -> None:
        """Overlapping boxes of different classes stay separate detections."""
        detections = _pair(class_id=np.array([0, 1]))

        fused = detections.with_fusion()

        assert len(fused) == 2
        assert fused.class_id is not None
        assert fused.class_id.tolist() == [0, 1]

    def test_class_agnostic_fusion_ignores_class_id(self) -> None:
        """Overlapping boxes of different classes fuse; the winner names the class."""
        detections = _pair(class_id=np.array([3, 5]))

        fused = detections.with_fusion(class_agnostic=True)

        assert len(fused) == 1
        assert fused.class_id is not None
        assert fused.class_id.tolist() == [3]

    def test_class_agnostic_fusion_needs_no_class_id(self) -> None:
        """Without `class_id`, class-agnostic fusion still runs."""
        detections = _pair(class_id=None)

        fused = detections.with_fusion(class_agnostic=True)

        assert len(fused) == 1
        assert fused.class_id is None

    def test_winner_metadata_comes_from_highest_confidence_member(self) -> None:
        """`tracker_id` and `data` are the cluster seed's, not the later member's."""
        detections = _pair(
            confidence=np.array([0.5, 0.9]),
            tracker_id=np.array([7, 8]),
            data={"class_name": np.array(["low", "high"])},
        )

        fused = detections.with_fusion()

        assert fused.tracker_id is not None
        assert fused.tracker_id.tolist() == [8]
        class_names = fused.data["class_name"]
        assert isinstance(class_names, np.ndarray)
        assert class_names.tolist() == ["high"]

    def test_tied_confidences_pick_first_member_as_winner(self) -> None:
        """With equal confidence the earlier input row supplies the metadata."""
        detections = _pair(
            confidence=np.array([0.7, 0.7]),
            data={"class_name": np.array(["first", "second"])},
        )

        fused = detections.with_fusion()

        class_names = fused.data["class_name"]
        assert isinstance(class_names, np.ndarray)
        assert class_names.tolist() == ["first"]

    def test_returns_rows_ordered_by_descending_confidence(self) -> None:
        """The fused detections are sorted by fused confidence, not input order."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float64),
            confidence=np.array([0.4, 0.9]),
            class_id=np.array([0, 0]),
        )

        fused = detections.with_fusion()

        assert fused.confidence is not None
        assert fused.confidence.tolist() == [0.9, 0.4]
        assert fused.xyxy[0].tolist() == [50, 50, 60, 60]

    def test_num_models_demotes_boxes_missed_by_some_models(self) -> None:
        """A cluster backed by fewer detections than models is scaled down."""
        detections = Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float64
            ),
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.array([0, 0, 0]),
        )

        fused = detections.with_fusion(num_models=2)

        assert fused.confidence is not None
        assert np.allclose(fused.confidence, [0.85, 0.35])

    def test_overlap_metric_accepts_strings(self) -> None:
        """IoS fuses a small box nested in a large one that IoU keeps apart."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [0, 0, 4, 4]], dtype=np.float64),
            confidence=np.array([0.9, 0.8]),
            class_id=np.array([0, 0]),
        )

        by_iou = detections.with_fusion(overlap_metric=OverlapMetric.IOU)
        by_ios = detections.with_fusion(overlap_metric="ios")

        assert len(by_iou) == 2
        assert len(by_ios) == 1

    @pytest.mark.parametrize(
        ("class_agnostic", "class_id", "expected_dtype"),
        [
            pytest.param(
                True, np.array([0, 0]), np.float32, id="agnostic-float32-stays-float32"
            ),
            pytest.param(
                False,
                np.array([0, 0], dtype=np.int64),
                np.float64,
                id="class-aware-int64-class-id",
            ),
            pytest.param(
                False,
                np.array([0, 0], dtype=np.int16),
                np.float32,
                id="class-aware-int16-class-id",
            ),
        ],
    )
    def test_output_dtype_follows_stacked_predictions(
        self,
        class_agnostic: bool,
        class_id: np.ndarray,
        expected_dtype: type[np.floating],
    ) -> None:
        """Only class-aware fusion lets wide class IDs promote float32 inputs."""
        detections = _pair(
            xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=class_id,
        )

        fused = detections.with_fusion(class_agnostic=class_agnostic)

        assert fused.xyxy.dtype == expected_dtype
        assert fused.confidence is not None
        assert fused.confidence.dtype == expected_dtype

    def test_oriented_envelope_beyond_float32_raises(self) -> None:
        """A fused oriented envelope that float32 cannot hold raises, not `inf`."""
        scale = 2.0**123
        diamond = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)], dtype=np.float64)
        square = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float64)
        corners = (np.stack([diamond, square]) + np.array([30.75, 0])) * scale
        xyxy = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
        detections = Detections(
            xyxy=xyxy.astype(np.float32),
            confidence=np.ones(2, dtype=np.float32),
            class_id=np.zeros(2, dtype=np.int16),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        with pytest.raises(ValueError, match="does not fit in float32"):
            detections.with_fusion(0.25)

        detections.xyxy = detections.xyxy.astype(np.float64)
        assert np.isfinite(detections.with_fusion(0.25).xyxy).all()

    def test_integer_boxes_become_floating_point(self) -> None:
        """Fused coordinates are averages, so integer input widens to float."""
        detections = _pair(xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]]))

        fused = detections.with_fusion()

        assert np.issubdtype(fused.xyxy.dtype, np.floating)

    def test_empty_detections_are_returned_unchanged(self) -> None:
        """Empty input has nothing to fuse."""
        detections = Detections.empty()

        fused = detections.with_fusion()

        assert fused is detections

    def test_empty_detections_still_validate_arguments(self) -> None:
        """An invalid `overlap_on` raises even when there is nothing to fuse."""
        with pytest.raises(ValueError, match="Invalid value: polygon"):
            Detections.empty().with_fusion(overlap_on="polygon")

    @pytest.mark.parametrize(
        ("keyword", "value", "match"),
        [
            pytest.param("threshold", 1.5, "iou_threshold|threshold", id="threshold"),
            pytest.param("num_models", 0, "num_models", id="num-models"),
        ],
    )
    def test_rejects_invalid_arguments(
        self, keyword: str, value: float, match: str
    ) -> None:
        """Out-of-range `threshold` and `num_models` raise `ValueError`."""
        with pytest.raises(ValueError, match=match):
            _pair().with_fusion(**{keyword: value})  # type: ignore[call-overload]


class TestWithFusionGeometry:
    """`with_fusion` rejects detections whose geometry is ambiguous or missing."""

    def test_mask_overlap_without_masks_raises(self) -> None:
        """`overlap_on='mask'` needs masks, as for the other methods."""
        with pytest.raises(ValueError, match=r"requires `Detections\.mask`"):
            _pair().with_fusion(overlap_on="mask")

    def test_masks_and_oriented_boxes_together_raise(self) -> None:
        """Carrying both geometries is ambiguous and always rejected."""
        corners = np.zeros((2, 4, 2), dtype=np.float64)
        detections = _masked_pair()
        detections.data[ORIENTED_BOX_COORDINATES] = corners

        with pytest.raises(ValueError, match="both masks and oriented boxes"):
            detections.with_fusion(overlap_on="box")


class TestWithFusionMasks:
    """With `overlap_on='box'`, a fused detection carries the union of its masks."""

    def test_dense_masks_are_united(self) -> None:
        """The fused mask is the logical OR of the cluster's masks."""
        detections = _masked_pair()

        fused = detections.with_fusion(overlap_on="box")

        assert detections.mask is not None
        expected = np.logical_or(detections.mask[0], detections.mask[1])
        assert fused.mask is not None
        assert fused.mask.shape == (1, 20, 20)
        assert np.array_equal(fused.mask[0], expected)

    def test_compact_masks_stay_compact_and_match_dense(self) -> None:
        """`CompactMask` input yields a `CompactMask` equal to the dense union."""
        dense = _masked_pair()
        compact = dense.to_compact_masks()

        fused = compact.with_fusion(overlap_on="box")

        assert isinstance(fused.mask, CompactMask)
        expected = dense.with_fusion(overlap_on="box").mask
        assert isinstance(expected, np.ndarray)
        assert np.array_equal(fused.mask.to_dense(), expected)

    def test_compact_mask_subclass_keeps_its_selection_path(self) -> None:
        """Fuse compact masks without reconstructing a Detections subclass."""

        class CompactDetections(Detections):
            def __init__(self, source: Detections) -> None:
                """Initialize a compact detection subclass from existing rows."""
                compact = source.to_compact_masks()
                super().__init__(
                    xyxy=compact.xyxy,
                    mask=compact.mask,
                    confidence=compact.confidence,
                    class_id=compact.class_id,
                )

        dense = _masked_pair()
        detections = CompactDetections(dense)

        fused = detections.with_fusion(overlap_on="box")

        assert isinstance(fused.mask, CompactMask)
        expected = dense.with_fusion(overlap_on="box").mask
        assert isinstance(expected, np.ndarray)
        assert np.array_equal(fused.mask.to_dense(), expected)

    def test_unfused_detection_keeps_its_mask(self) -> None:
        """A detection that fuses with nothing keeps its mask unchanged."""
        masks = np.zeros((2, 20, 20), dtype=bool)
        masks[0, 0:5, 0:5] = True
        masks[1, 10:15, 10:15] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 5, 5], [10, 10, 15, 15]], dtype=np.float64),
            mask=masks,
            confidence=np.array([0.9, 0.8]),
            class_id=np.array([0, 0]),
        )

        fused = detections.with_fusion(overlap_on="box")

        assert fused.mask is not None
        assert np.array_equal(fused.mask, masks)

    @pytest.mark.parametrize("compact", [False, True])
    def test_reordered_clusters_keep_their_masks(self, compact: bool) -> None:
        """Keep each union with its output row and leave input masks unchanged."""
        masks = np.zeros((3, 20, 20), dtype=bool)
        masks[0, :10, :10] = True
        masks[1, 1:11, 1:11] = True
        masks[2, 15:20, 15:20] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11], [15, 15, 20, 20]]),
            mask=masks.copy(),
            confidence=np.array([0.9, 0.5, 0.8]),
            class_id=np.zeros(3, dtype=int),
        )
        detections = detections.to_compact_masks() if compact else detections

        fused = detections.with_fusion(overlap_on="box")

        output_masks = (
            fused.mask.to_dense() if isinstance(fused.mask, CompactMask) else fused.mask
        )
        input_masks = (
            detections.mask.to_dense()
            if isinstance(detections.mask, CompactMask)
            else detections.mask
        )
        assert fused.confidence is not None
        np.testing.assert_allclose(fused.confidence, [0.8, 0.7])
        np.testing.assert_array_equal(output_masks, [masks[2], masks[0] | masks[1]])
        np.testing.assert_array_equal(input_masks, masks)


class TestWithFusionOrientedBoxes:
    """Oriented boxes fuse in the frame of each cluster's highest-confidence member."""

    @pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
    def test_angle_zero_boxes_match_axis_aligned_fusion(self, threshold: float) -> None:
        """Unrotated boxes fuse to the same boxes and scores as without corners."""
        rng = np.random.default_rng(0)
        centers = rng.uniform(0, 300, (40, 2))
        sizes = rng.uniform(30, 90, (40, 2))
        # Duplicate each box with a small jitter so clusters have 2 or more members.
        xyxy = np.concatenate([centers - sizes / 2, centers + sizes / 2], axis=1)
        xyxy = np.concatenate([xyxy, xyxy + rng.normal(0, 2, xyxy.shape)])
        confidence = rng.uniform(0.1, 1.0, len(xyxy))
        class_id = np.zeros(len(xyxy), dtype=int)
        axis = Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)
        oriented = _oriented(_axis_corners(xyxy), list(confidence))

        expected = axis.with_fusion(threshold=threshold)
        result = oriented.with_fusion(threshold=threshold)

        np.testing.assert_allclose(result.xyxy, expected.xyxy, rtol=1e-6, atol=1e-6)
        assert result.confidence is not None
        assert expected.confidence is not None
        np.testing.assert_allclose(result.confidence, expected.confidence)

    def test_threshold_tie_follows_float32_corner_rounding(self) -> None:
        """A pair whose overlap equals the threshold in float64 fuses as oriented boxes.

        Oriented overlap rounds each pair's local corner coordinates to float32 before
        clipping them in float64, so a pair that the axis-aligned float64 path leaves
        apart (overlap equal to the threshold) can end just above it. The fusion of the
        two paths is only equal away from ties.
        """
        xyxy = np.array([[27.2, 0.1, 41.8, 47.8], [36.5, 1.7, 43.9, 9.8]])
        threshold = 0.06017408855809258
        axis = Detections(
            xyxy=xyxy, confidence=np.array([0.9, 0.8]), class_id=np.array([0, 0])
        )
        oriented = _oriented(_axis_corners(xyxy), [0.9, 0.8])

        axis_count = len(axis.with_fusion(threshold=threshold))
        oriented_count = len(oriented.with_fusion(threshold=threshold))

        assert (axis_count, oriented_count) == (2, 1)

    def test_rotated_boxes_are_fused_in_seed_frame(self) -> None:
        """The fused box is the weighted mean of the extremes along the seed's axes."""
        seed = _rotated_box(100, 40, 30, (500, 500))
        other = _rotated_box(100, 40, 30, (500, 500), shift=6)
        detections = _oriented(np.stack([seed, other]), [0.9, 0.6])
        angle = np.deg2rad(30)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        # Local x extremes: (0 * 0.9 + 6 * 0.6) / 1.5 and (100 * 0.9 + 106 * 0.6) / 1.5.
        local = np.array([[2.4, 0], [102.4, 0], [102.4, 40], [2.4, 40]])
        expected = local @ rotation.T + 500

        result = detections.with_fusion()

        assert len(result) == 1
        np.testing.assert_allclose(
            result.data[ORIENTED_BOX_COORDINATES][0], expected, atol=1e-9
        )
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.75])
        envelope = np.concatenate([expected.min(axis=0), expected.max(axis=0)])
        np.testing.assert_allclose(result.xyxy[0], envelope)

    def test_fused_corners_form_rectangle(self) -> None:
        """A cluster of rotated boxes fuses into a rectangle with right angles."""
        corners = np.stack(
            [
                _rotated_box(80, 30, 20, (100, 100)),
                _rotated_box(84, 28, 20, (102, 99), shift=3),
                _rotated_box(78, 32, 20, (99, 101), shift=-2),
            ]
        )
        detections = _oriented(corners, [0.9, 0.7, 0.5])

        result = detections.with_fusion()

        assert len(result) == 1
        fused = result.data[ORIENTED_BOX_COORDINATES][0]
        assert not np.allclose(fused, corners[0])
        edges = np.roll(fused, -1, axis=0) - fused
        dots = (edges * np.roll(edges, -1, axis=0)).sum(axis=1)
        np.testing.assert_allclose(dots, 0, atol=1e-9)

    @pytest.mark.parametrize(
        "corners",
        [
            pytest.param(_rotated_box(60, 20, 35, (50, 50)), id="rotated"),
            pytest.param(
                np.array([[40, 10], [40, 50], [10, 50], [10, 10]], dtype=float),
                id="unrotated-other-corner-order",
            ),
            pytest.param(
                np.array([[0, 0], [30, 0], [24, 10], [6, 10]], dtype=float),
                id="non-rectangular-quad",
            ),
        ],
    )
    def test_unfused_box_comes_back_unchanged(self, corners: np.ndarray) -> None:
        """A detection that joins no cluster keeps its corners and `xyxy`."""
        far_away = _axis_corners(np.array([[500.0, 500, 520, 520]]))[0]
        detections = _oriented(np.stack([corners, far_away]), [0.9, 0.8])

        result = detections.with_fusion()

        np.testing.assert_array_equal(result.data[ORIENTED_BOX_COORDINATES][0], corners)
        np.testing.assert_array_equal(result.xyxy[0], detections.xyxy[0])

    @pytest.mark.parametrize(
        ("dtype", "offset"),
        [
            pytest.param(np.float32, 1000, id="float32"),
            pytest.param(np.float64, 10**9, id="float64-large"),
            pytest.param(np.int64, 2**53 - 1000, id="int64-near-2-pow-53"),
        ],
    )
    def test_unfused_corners_keep_their_value_in_float64(
        self, dtype: type, offset: int
    ) -> None:
        """Float inputs and integers up to 2**53 round-trip into a float64 array."""
        corners: np.ndarray = (
            _axis_corners(np.array([[0.0, 0, 40, 30]])) + offset
        ).astype(dtype)
        xyxy = np.concatenate([corners.min(axis=1), corners.max(axis=1)], axis=1)
        detections = Detections(
            xyxy=xyxy.astype(np.float64),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        result = detections.with_fusion()

        fused = result.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(fused, np.ndarray)
        assert fused.dtype == np.float64
        np.testing.assert_array_equal(fused, corners.astype(np.float64))

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((4, 2), id="corner-layout"),
            pytest.param((8,), id="flat-layout"),
        ],
    )
    def test_fused_corners_keep_input_layout(self, shape: tuple[int, ...]) -> None:
        """Corners come back as `(N, 4, 2)` or flat `(N, 8)`, as they went in."""
        corners = np.stack(
            [
                _rotated_box(80, 30, 20, (100, 100)),
                _rotated_box(80, 30, 20, (101, 100)),
                _rotated_box(80, 30, 20, (400, 400)),
            ]
        )
        detections = _oriented(corners.reshape(3, *shape), [0.9, 0.8, 0.7])

        result = detections.with_fusion()

        fused = result.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(fused, np.ndarray)
        assert fused.shape == (2, *shape)

    def test_large_coordinates_stay_finite_and_match_local_result(self) -> None:
        """Coordinates near 1e9 give the same fused box as near the origin."""
        local = np.stack(
            [_rotated_box(80, 30, 20, (0, 0)), _rotated_box(80, 30, 20, (2, 1))]
        )
        near_origin = _oriented(local, [0.9, 0.8]).with_fusion()

        far = _oriented(local + 1e9, [0.9, 0.8]).with_fusion()

        fused = far.data[ORIENTED_BOX_COORDINATES]
        expected = near_origin.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(fused, np.ndarray)
        assert isinstance(expected, np.ndarray)
        assert np.isfinite(fused).all()
        np.testing.assert_allclose(fused - 1e9, expected, atol=1e-6)  # type: ignore[operator, arg-type]

    def test_zero_confidence_cluster_uses_plain_average(self) -> None:
        """When every confidence is zero the extents are averaged without weights."""
        xyxy = np.array([[0.0, 0, 100, 100], [4, 2, 104, 98], [2, 6, 102, 106]])
        detections = _oriented(_axis_corners(xyxy), [0.0, 0.0, 0.0])

        result = detections.with_fusion()

        assert len(result) == 1
        np.testing.assert_allclose(result.xyxy[0], xyxy.mean(axis=0))

    def test_winner_metadata_and_class_handling(self) -> None:
        """The fused detection takes class, tracker and data from the best member."""
        corners = np.stack(
            [_rotated_box(80, 30, 20, (100, 100)), _rotated_box(80, 30, 20, (101, 100))]
        )
        detections = _oriented(
            corners,
            [0.5, 0.9],
            class_id=np.array([3, 7]),
            tracker_id=np.array([11, 22]),
        )
        detections.data["name"] = np.array(["low", "high"])

        class_agnostic = detections.with_fusion(class_agnostic=True)
        class_aware = detections.with_fusion()

        assert class_agnostic.class_id is not None
        assert class_agnostic.class_id.tolist() == [7]
        assert class_agnostic.tracker_id is not None
        assert class_agnostic.tracker_id.tolist() == [22]
        names = class_agnostic.data["name"]
        assert isinstance(names, np.ndarray)
        assert names.tolist() == ["high"]
        assert len(class_aware) == 2

    def test_num_models_rescales_confidence(self) -> None:
        """A cluster backed by fewer detections than models is demoted."""
        corners = np.stack(
            [_rotated_box(80, 30, 20, (100, 100)), _rotated_box(80, 30, 20, (101, 100))]
        )
        detections = _oriented(corners, [0.9, 0.7])

        result = detections.with_fusion(num_models=4)

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.8 * 2 / 4])

    def test_explicit_box_overlap_matches_default(self) -> None:
        """`overlap_on="box"` fuses oriented detections the same way as `None`."""
        corners = np.stack(
            [_rotated_box(80, 30, 20, (100, 100)), _rotated_box(80, 30, 20, (101, 100))]
        )
        detections = _oriented(corners, [0.9, 0.7])

        default = detections.with_fusion()
        explicit = detections.with_fusion(overlap_on="box")

        np.testing.assert_array_equal(
            default.data[ORIENTED_BOX_COORDINATES],
            explicit.data[ORIENTED_BOX_COORDINATES],
        )

    @pytest.mark.parametrize(
        ("corners", "message"),
        [
            pytest.param(
                np.full((2, 4, 2), np.nan),
                "finite corner coordinates",
                id="nan",
            ),
            pytest.param(
                np.full((2, 4, 2), np.inf),
                "finite corner coordinates",
                id="inf",
            ),
            pytest.param(np.zeros((2, 3, 2)), r"shape \(n, 4, 2\)", id="three-corners"),
        ],
    )
    def test_invalid_corners_raise(self, corners: np.ndarray, message: str) -> None:
        """Non-finite or wrongly shaped corners are rejected."""
        detections = _pair(data={ORIENTED_BOX_COORDINATES: corners})

        with pytest.raises(ValueError, match=message):
            detections.with_fusion()

    @pytest.mark.parametrize(
        ("width", "shift", "threshold", "expected"),
        [
            pytest.param(1, 0, 0.5, 1, id="identical-unit-boxes"),
            pytest.param(2, 1, 0.4, 2, id="one-pixel-overlap"),
            pytest.param(2, 1, 0.3, 1, id="overlap-above-threshold"),
        ],
    )
    def test_integer_overlap_survives_large_origin(
        self, width: int, shift: int, threshold: float, expected: int
    ) -> None:
        """Integer translation does not change cluster membership."""
        local = np.array([[0, 0, width, 2], [shift, 0, width + shift, 2]])
        corners = _axis_corners(local + np.array([2**53, 0, 2**53, 0]))

        result = _oriented(corners, [0.9, 0.8]).with_fusion(threshold=threshold)

        assert len(result) == expected

    def test_reversed_oriented_bounds_raise(self) -> None:
        """Oriented fusion rejects malformed axis-aligned bounds."""
        corners = _axis_corners(np.array([[0, 0, 10, 10]]))
        detections = _oriented(corners, [0.9], xyxy=np.array([[10, 0, 0, 10]]))

        with pytest.raises(ValueError, match="x1 <= x2"):
            detections.with_fusion()

    def test_fused_integer_corners_keep_representable_edge(self) -> None:
        """World coordinates round after the local offsets are added."""
        origin = 2**53 + 1
        xyxy = np.array([[origin, 0, origin + 1, 2]] * 2)
        detections = _oriented(_axis_corners(xyxy), [0.9, 0.8])

        result = detections.with_fusion()

        assert len(result) == 1
        assert result.xyxy[0, 2] == float(origin + 1)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
        reason="requires extended precision",
    )
    def test_singleton_and_nmm_keep_extended_origin(self) -> None:
        """The output cast and NMM frame preserve an extended-precision origin."""
        origin = np.longdouble(2**53) + 1
        xyxy = np.array([[origin, 0, origin + 8, 8]], dtype=np.longdouble)
        corners = _axis_corners(xyxy)
        singleton = _oriented(corners, [0.9])
        pair = _oriented(np.repeat(corners, 2, axis=0), [0.9, 0.8])

        fused = singleton.with_fusion()
        merged = pair.with_nmm()

        np.testing.assert_array_equal(fused.xyxy, xyxy)
        np.testing.assert_array_equal(merged.data[ORIENTED_BOX_COORDINATES], corners)

    @pytest.mark.parametrize(
        ("winner", "extent", "expected"),
        [
            pytest.param(
                0,
                3.25,
                [[-3.25, -3.25], [3.25, -3.25], [3.25, 3.25], [-3.25, 3.25]],
                id="square-wins",
            ),
            pytest.param(
                1, 4.5, [[0, -4.5], [4.5, 0], [0, 4.5], [-4.5, 0]], id="diamond-wins"
            ),
        ],
    )
    def test_mixed_angle_extrema_follow_winner(
        self, winner: int, extent: float, expected: list[list[float]]
    ) -> None:
        """Mixed angles produce the weighted extents measured in the winner's frame."""
        square = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3]])
        diamond = np.array([[0, -4], [4, 0], [0, 4], [-4, 0]])
        corners = np.stack([square, diamond])[[1 - winner, winner]]

        result = _oriented(corners, [0.25, 0.75]).with_fusion()

        assert len(result) == 1
        np.testing.assert_allclose(
            result.data[ORIENTED_BOX_COORDINATES][0], expected, atol=1e-12
        )
        np.testing.assert_allclose(result.xyxy, [[-extent, -extent, extent, extent]])


class EncodedMasks(CompactMask):
    """Count materializations of the original stored masks."""

    decodes = 0

    def crop(self, index: int) -> npt.NDArray[np.bool_]:
        """Count reads through the decoded crop API."""
        self.decodes += 1
        return super().crop(index)


class TestWithFusionMaskOverlap:
    """Masks are fused by overlap of the masks, with a confidence-weighted vote."""

    def test_equal_confidence_pair_fuses_to_union(self) -> None:
        """Two members of equal confidence keep every pixel that either covers."""
        masks = _rect_masks((20, 30), [(0, 0, 10, 10), (4, 0, 14, 10)])
        detections = _with_masks(masks, [0.8, 0.8])

        result = detections.with_fusion(threshold=0.3)

        assert len(result) == 1
        assert result.mask is not None
        np.testing.assert_array_equal(result.mask[0], masks.any(axis=0))
        np.testing.assert_allclose(result.xyxy[0], [2, 0, 12, 10])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.8])

    def test_unequal_confidence_pair_keeps_winner_mask(self) -> None:
        """A pixel only the weaker member covers has too little weight to stay."""
        masks = _rect_masks((20, 30), [(0, 0, 10, 10), (4, 0, 14, 10)])
        detections = _with_masks(masks, [0.9, 0.6])

        result = detections.with_fusion(threshold=0.3)

        assert result.mask is not None
        np.testing.assert_array_equal(result.mask[0], masks[0])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.75])

    def test_pixel_at_exactly_half_weight_is_kept(self) -> None:
        """Votes equal to half the total weight keep the pixel."""
        masks = _rect_masks((10, 10), [(0, 0, 5, 5), (3, 0, 8, 5), (3, 0, 8, 5)])
        detections = _with_masks(masks, [0.5, 0.3, 0.2])

        result = detections.with_fusion(threshold=0.2)

        assert len(result) == 1
        assert result.mask is not None
        np.testing.assert_array_equal(result.mask[0], masks.any(axis=0))

    @pytest.mark.parametrize("compact", [False, True])
    @pytest.mark.parametrize(
        ("scores", "expected"),
        [
            pytest.param([0.75, 0.75, 0.1, 0.1], [True, True, True], id="tie"),
            pytest.param(
                [0.75, 0.75, 0.1, 0.1, 0.05],
                [True, True, False],
                id="later-member-joins",
            ),
        ],
    )
    def test_rounded_total_does_not_drop_exact_ties(
        self, compact: bool, scores: list[float], expected: list[bool]
    ) -> None:
        """Equal weighted fringes survive and admit a later mask by overlap."""
        masks = _rect_masks((1, 3), [(0, 0, 2, 1), (1, 0, 3, 1)] * 2 + [(0, 0, 1, 1)])[
            : len(scores)
        ]
        stored_masks = (
            CompactMask.from_dense(
                masks, np.tile([0, 0, 2, 0], (len(scores), 1)), (1, 3)
            )
            if compact
            else masks
        )
        detections = _with_masks(masks, scores, mask=stored_masks)

        result = detections.with_fusion(threshold=0.25)

        np.testing.assert_array_equal(np.asarray(result.mask), [[expected]])

    def test_adjacent_confidences_do_not_create_false_tie(self) -> None:
        """A runner-up-only pixel stays below half even for adjacent floats."""
        masks = _rect_masks((1, 3), [(0, 0, 2, 1), (1, 0, 3, 1)])
        detections = _with_masks(masks, [float(np.nextafter(0.75, 1.0)), 0.75])

        result = detections.with_fusion(threshold=0.25)

        np.testing.assert_array_equal(result.mask, masks[:1])

    @pytest.mark.parametrize("compact", [False, True])
    def test_subnormal_confidence_can_break_half_weight_tie(
        self, compact: bool
    ) -> None:
        """A positive subnormal vote breaks a tie across multiple vote batches."""
        masks = _rect_masks((70, 100), [(0, 0, 70, 70)] + [(30, 0, 100, 70)] * 3)
        stored_masks = (
            CompactMask.from_dense(masks, np.tile([0, 0, 99, 69], (4, 1)), (70, 100))
            if compact
            else masks
        )
        scores = [1.0, 0.5, 0.5, float(np.nextafter(0.0, 1.0))]
        detections = _with_masks(masks, scores, mask=stored_masks)

        result = detections.with_fusion(threshold=0.25)

        np.testing.assert_array_equal(np.asarray(result.mask), masks[1:2])

    def test_finite_extreme_boxes_have_finite_weighted_mean(self) -> None:
        """Mask overlap allows finite boxes whose coordinate difference overflows."""
        masks = np.ones((2, 1, 1), dtype=bool)
        detections = _with_masks(
            masks,
            [1.0, 1.0],
            xyxy=np.array([[-1e308, 0, -1e308, 1], [1e308, 0, 1e308, 1]]),
        )

        result = detections.with_fusion()

        np.testing.assert_array_equal(result.xyxy, [[0.0, 0.0, 0.0, 1.0]])

    def test_maximum_threshold_keeps_compact_singletons_without_decoding(self) -> None:
        """A threshold of one admits no merge and needs no decoded masks."""
        masks = np.ones((2, 4, 4), dtype=bool)
        compact = EncodedMasks.from_dense(masks, np.tile([0, 0, 3, 3], (2, 1)), (4, 4))
        detections = _with_masks(masks, [0.6, 0.8], mask=compact)

        result = detections.with_fusion(threshold=1.0)

        assert isinstance(compact, EncodedMasks)
        assert compact.decodes == 0
        np.testing.assert_array_equal(result.confidence, [0.8, 0.6])
        np.testing.assert_array_equal(np.asarray(result.mask), masks)

    def test_compact_singleton_overlaps_do_not_redecode_seeds(self) -> None:
        """Overlapping bounds with disjoint foreground keep independent encoded rows."""
        masks = np.zeros((4, 10, 10), dtype=bool)
        ids = np.arange(4)
        masks[ids, ids, ids] = True
        masks[ids, ids + 6, ids + 6] = True
        compact = EncodedMasks.from_dense(
            masks, np.tile([0, 0, 9, 9], (4, 1)), (10, 10)
        )
        detections = _with_masks(masks, [0.9, 0.8, 0.7, 0.6], mask=compact)

        result = detections.with_fusion()

        assert isinstance(compact, EncodedMasks)
        assert compact.decodes <= 4
        np.testing.assert_array_equal(np.asarray(result.mask), masks)

    def test_subclass_select_receives_original_masks(self) -> None:
        """Selection overrides can use input masks and contribute metadata."""

        class MaskAwareDetections(Detections):
            """Record the source mask area during winner selection."""

            def select(
                self,
                index: int | np.integer | slice | list[int] | npt.NDArray[np.generic],
            ) -> Detections:
                """Read masks before delegating to the base selection."""
                assert self.mask is not None
                result = super().select(index)
                result.metadata["selected_mask_area"] = int(np.asarray(self.mask).sum())
                return result

        masks = np.ones((2, 4, 4), dtype=bool)
        detections = MaskAwareDetections(
            xyxy=np.tile([0, 0, 4, 4], (2, 1)),
            mask=masks,
            confidence=np.array([0.8, 0.6]),
            class_id=np.zeros(2, dtype=int),
        )

        result = detections.with_fusion()

        assert result.metadata["selected_mask_area"] == 32
        np.testing.assert_array_equal(result.mask, masks[:1])

    def test_zero_confidence_members_vote_equally(self) -> None:
        """With every confidence zero a pixel needs at least half of the members."""
        masks = _rect_masks((10, 10), [(0, 0, 6, 10), (2, 0, 8, 10), (2, 0, 8, 10)])
        detections = _with_masks(masks, [0.0, 0.0, 0.0])

        result = detections.with_fusion(threshold=0.3)

        assert result.mask is not None
        np.testing.assert_array_equal(
            result.mask[0], _rect_masks((10, 10), [(2, 0, 8, 10)])[0]
        )

    def test_unfused_detection_keeps_its_mask_and_box(self) -> None:
        """A detection that joins no cluster comes back unchanged."""
        masks = _rect_masks((20, 20), [(0, 0, 6, 6), (12, 12, 18, 18)])
        detections = _with_masks(masks, [0.9, 0.8])

        result = detections.with_fusion()

        np.testing.assert_array_equal(result.mask, masks)
        np.testing.assert_array_equal(result.xyxy, detections.xyxy)

    def test_masks_decide_overlap_not_boxes(self) -> None:
        """Overlapping boxes of disjoint masks stay apart, unlike box fusion."""
        masks = _rect_masks((10, 10), [(0, 0, 5, 10), (5, 0, 10, 10)])
        detections = _with_masks(masks, [0.9, 0.8])
        detections.xyxy = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)

        by_mask = detections.with_fusion()
        by_box = detections.with_fusion(overlap_on="box")

        assert (len(by_mask), len(by_box)) == (2, 1)

    @pytest.mark.parametrize(
        ("metric", "expected_count"),
        [
            pytest.param(OverlapMetric.IOU, 2, id="iou"),
            pytest.param(OverlapMetric.IOS, 1, id="ios"),
        ],
    )
    def test_overlap_metric_applies_to_masks(
        self, metric: OverlapMetric, expected_count: int
    ) -> None:
        """A small mask inside a large one joins it under IoS but not under IoU."""
        masks = _rect_masks((20, 20), [(0, 0, 20, 20), (2, 2, 6, 6)])
        detections = _with_masks(masks, [0.9, 0.8])

        result = detections.with_fusion(overlap_metric=metric)

        assert len(result) == expected_count

    def test_explicit_mask_overlap_matches_default(self) -> None:
        """`overlap_on="mask"` fuses masked detections the way `None` does."""
        masks = _rect_masks((20, 30), [(0, 0, 10, 10), (4, 0, 14, 10)])
        detections = _with_masks(masks, [0.8, 0.8])

        default = detections.with_fusion(threshold=0.3)
        explicit = detections.with_fusion(threshold=0.3, overlap_on=OverlapOn.MASK)

        np.testing.assert_array_equal(default.mask, explicit.mask)
        np.testing.assert_array_equal(default.xyxy, explicit.xyxy)

    def test_winner_metadata_class_agnostic_and_num_models(self) -> None:
        """Metadata comes from the best member, and `num_models` demotes the score."""
        masks = _rect_masks((20, 30), [(0, 0, 10, 10), (4, 0, 14, 10)])
        detections = _with_masks(
            masks,
            [0.5, 0.9],
            class_id=np.array([3, 7]),
            tracker_id=np.array([11, 22]),
        )

        agnostic = detections.with_fusion(
            threshold=0.3, class_agnostic=True, num_models=4
        )
        class_aware = detections.with_fusion(threshold=0.3)

        assert agnostic.class_id is not None
        assert agnostic.class_id.tolist() == [7]
        assert agnostic.tracker_id is not None
        assert agnostic.tracker_id.tolist() == [22]
        assert agnostic.confidence is not None
        np.testing.assert_allclose(agnostic.confidence, [0.7 * 2 / 4])
        assert len(class_aware) == 2

    def test_compact_masks_stay_compact_and_match_dense(self) -> None:
        """A `CompactMask` input gives a `CompactMask` holding the dense result."""
        masks = _rect_masks(
            (40, 40), [(2, 2, 14, 14), (6, 2, 18, 14), (28, 28, 38, 38)]
        )
        dense = _with_masks(masks, [0.9, 0.7, 0.6])
        compact = _with_masks(
            CompactMask.from_dense(masks, dense.xyxy - [0, 0, 1, 1], (40, 40)),
            [0.9, 0.7, 0.6],
        )

        expected = dense.with_fusion(threshold=0.3)
        result = compact.with_fusion(threshold=0.3)

        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), expected.mask)
        np.testing.assert_array_equal(result.xyxy, expected.xyxy)

    def test_masks_touching_image_border_are_painted_in_place(self) -> None:
        """A fused mask at the image corner keeps its position and shape."""
        masks = _rect_masks((12, 12), [(0, 0, 6, 6), (0, 0, 6, 6), (0, 0, 6, 6)])
        detections = _with_masks(masks, [0.9, 0.8, 0.7])

        result = detections.with_fusion()

        assert result.mask is not None
        assert result.mask.shape == (1, 12, 12)
        np.testing.assert_array_equal(result.mask[0], masks[0])

    def test_masks_and_oriented_boxes_still_raise(self) -> None:
        """Carrying both geometries stays ambiguous, whatever `overlap_on` says."""
        masks = _rect_masks((10, 10), [(0, 0, 6, 6), (1, 1, 7, 7)])
        detections = _with_masks(
            masks, [0.9, 0.8], data={ORIENTED_BOX_COORDINATES: np.zeros((2, 4, 2))}
        )

        with pytest.raises(ValueError, match="both masks and oriented boxes"):
            detections.with_fusion(overlap_on="mask")


def _fusion_detections(
    kind: str,
    rectangles: list[tuple[int, int, int, int]],
    confidence: list[float],
    **overrides: object,
) -> Detections:
    """Detections of one geometry (`box`, `oriented` or `mask`) from rectangles."""
    boxes = np.array(rectangles, dtype=np.float64)
    if kind == "oriented":
        return _oriented(_axis_corners(boxes), confidence, **overrides)
    if kind == "mask":
        return _with_masks(_rect_masks((30, 30), rectangles), confidence, **overrides)
    fields: dict[str, object] = {
        "xyxy": boxes,
        "confidence": np.array(confidence),
        "class_id": np.zeros(len(boxes), dtype=int),
    }
    fields.update(overrides)
    return Detections(**fields)  # type: ignore[arg-type]


class _LegacyDetections(Detections):
    """Use the `with_fusion` signature from before `can_seed` was added."""

    def with_fusion(  # type: ignore[override]
        self,
        threshold: float = 0.5,
        class_agnostic: bool = False,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        overlap_on: OverlapOn | str | None = None,
        num_models: int | None = None,
        sources: npt.ArrayLike | None = None,
        box_weights: FusionBoxWeights | str = FusionBoxWeights.CONFIDENCE,
        source_weights: npt.ArrayLike | None = None,
    ) -> Detections:
        """Delegate using the previous positional argument layout."""
        return super().with_fusion(
            threshold,
            class_agnostic,
            overlap_metric,
            overlap_on,
            num_models,
            sources,
            box_weights,
            source_weights,
        )


def _typed_empty(kind: str) -> Detections:
    """Empty detections of one geometry that carry every optional field."""
    detections = _fusion_detections(
        kind, [(0, 0, 10, 10)], [0.9], tracker_id=np.array([1])
    )
    detections.data["class_name"] = np.array(["a"])
    detections.metadata = {"source": "a"}
    empty = detections[:0]
    assert isinstance(empty, Detections)
    return empty


_GEOMETRIES = [
    pytest.param("box", id="box"),
    pytest.param("oriented", id="oriented"),
    pytest.param("mask", id="mask"),
]

#: Two models: model 0 found the object twice, model 1 once; the second copy of
#: model 0 cannot join the cluster that already holds model 0's box.
_TWO_MODELS = [(0, 0, 10, 10), (1, 1, 11, 11), (0, 0, 10, 10)]


class TestWithFusionSources:
    """`sources` keeps one detection per model in a cluster."""

    def test_near_copies_of_one_model_do_not_inflate_cluster(self) -> None:
        """Four models with a 0.02 near-copy each fuse to 0.8, not the 0.41 mean."""
        boxes = np.tile([0.0, 0.0, 10.0, 10.0], (8, 1))
        confidence = np.array([0.8, 0.02] * 4)
        detections = Detections(
            xyxy=boxes, confidence=confidence, class_id=np.zeros(8, dtype=int)
        )

        without_sources = detections.with_fusion(num_models=4)
        with_sources = detections.with_fusion(
            num_models=4, sources=np.repeat(np.arange(4), 2)
        )

        assert without_sources.confidence is not None
        np.testing.assert_allclose(without_sources.confidence, [0.41])
        assert with_sources.confidence is not None
        np.testing.assert_allclose(with_sources.confidence, [0.8, 0.02])

    def test_model_missed_object_counts_as_zero(self) -> None:
        """Three of four models seeing an object give the sum over four models."""
        detections = Detections(
            xyxy=np.tile([0.0, 0.0, 10.0, 10.0], (3, 1)),
            confidence=np.array([0.9, 0.6, 0.3]),
            class_id=np.zeros(3, dtype=int),
        )

        result = detections.with_fusion(sources=[0, 1, 2], num_models=4)

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.45])

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_each_geometry_keeps_one_detection_per_model(self, kind: str) -> None:
        """Boxes, oriented boxes and masks all leave the near-copy of a model apart."""
        detections = _fusion_detections(kind, _TWO_MODELS, [0.9, 0.8, 0.05])

        result = detections.with_fusion(sources=[0, 1, 0], num_models=2)

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.85, 0.025])

    def test_sources_may_be_list_and_class_agnostic(self) -> None:
        """A plain list of ids works, and `class_agnostic` ignores class ids."""
        detections = _pair(class_id=np.array([0, 1]))

        result = detections.with_fusion(
            class_agnostic=True, sources=[0, 1], num_models=2
        )

        assert len(result) == 1
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.85])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            pytest.param(
                {"sources": [0, 1]}, "num_models is required", id="without-num-models"
            ),
            pytest.param(
                {"sources": [0, 2], "num_models": 2},
                "must lie in",
                id="id-out-of-range",
            ),
            pytest.param(
                {"sources": [-1, 0], "num_models": 2}, "must lie in", id="negative-id"
            ),
            pytest.param(
                {"sources": [0, 1, 1], "num_models": 2},
                "one id per detection",
                id="wrong-length",
            ),
            pytest.param(
                {"sources": [0.0, 1.0], "num_models": 2},
                "must be integers",
                id="float-ids",
            ),
        ],
    )
    def test_invalid_sources_raise(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Ids must be integers in `[0, num_models)`, one per detection."""
        with pytest.raises(ValueError, match=message):
            _pair().with_fusion(**kwargs)  # type: ignore[call-overload]

    def test_sources_of_empty_detections_are_still_checked(self) -> None:
        """An empty input still rejects a `sources` array that is not empty."""
        with pytest.raises(ValueError, match="one id per detection"):
            Detections.empty().with_fusion(sources=[0], num_models=1)


class TestWithFusionBoxWeights:
    """`box_weights` chooses how the members of a cluster are averaged."""

    @pytest.mark.parametrize(
        "box_weights",
        [
            pytest.param("uniform", id="string"),
            pytest.param("UNIFORM", id="upper-case-string"),
            pytest.param(FusionBoxWeights.UNIFORM, id="enum"),
        ],
    )
    def test_uniform_weights_average_boxes_and_keep_mean_score(
        self, box_weights: FusionBoxWeights | str
    ) -> None:
        """Equal weights give the plain mean box, and the score stays the mean."""
        detections = _fusion_detections(
            "box", [(0, 0, 10, 10), (2, 0, 12, 10)], [0.9, 0.1]
        )

        result = detections.with_fusion(box_weights=box_weights)

        np.testing.assert_allclose(result.xyxy, [[1, 0, 11, 10]])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.5])

    def test_confidence_weights_are_default(self) -> None:
        """Without `box_weights` the boxes are averaged by their confidence."""
        detections = _fusion_detections(
            "box", [(0, 0, 10, 10), (2, 0, 12, 10)], [0.9, 0.1]
        )

        result = detections.with_fusion()

        np.testing.assert_allclose(result.xyxy, [[0.2, 0, 10.2, 10]])

    def test_unknown_box_weights_raise(self) -> None:
        """A string that names no member is rejected, even for empty input."""
        with pytest.raises(ValueError, match="Invalid value"):
            Detections.empty().with_fusion(box_weights="median")

    def test_enum_members_are_listed(self) -> None:
        """The enum lists its string values."""
        assert FusionBoxWeights.list() == ["confidence", "uniform"]


class TestWithFusionSourceWeights:
    """`source_weights` makes a model count more or less in the fused result."""

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_weights_scale_confidence(self, kind: str) -> None:
        """The fused confidence is the weighted sum over the sum of the weights."""
        detections = _fusion_detections(kind, _TWO_MODELS, [0.9, 0.8, 0.05])

        result = detections.with_fusion(
            sources=[0, 1, 0], num_models=2, source_weights=[3.0, 1.0]
        )

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.875, 0.0375])

    def test_weights_scale_box_mean(self) -> None:
        """Each member counts by its confidence times its source's weight."""
        detections = _pair()

        result = detections.with_fusion(
            sources=[0, 1], num_models=2, source_weights=[3.0, 1.0]
        )

        # weights 0.9 and 0.8 / 3: x1 = (0.8 / 3) / (0.9 + 0.8 / 3)
        np.testing.assert_allclose(result.xyxy[0, 0], 0.8 / 3 / (0.9 + 0.8 / 3))

    def test_uniform_boxes_use_only_source_weights(self) -> None:
        """With uniform weights the box mean is weighted by the source weights."""
        result = _pair().with_fusion(
            sources=[0, 1],
            num_models=2,
            box_weights="uniform",
            source_weights=[3.0, 1.0],
        )

        np.testing.assert_allclose(result.xyxy[0, 0], 0.25)
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.875])

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_equal_weights_match_no_weights(self, kind: str) -> None:
        """Equal weights, whatever their size, give the unweighted result."""
        detections = _fusion_detections(kind, _TWO_MODELS, [0.9, 0.8, 0.05])
        expected = detections.with_fusion(sources=[0, 1, 0], num_models=2)

        result = detections.with_fusion(
            sources=[0, 1, 0], num_models=2, source_weights=[2.5, 2.5]
        )

        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        np.testing.assert_array_equal(result.confidence, expected.confidence)

    def test_down_weighted_model_loses_its_mask_pixels(self) -> None:
        """A weak model's own pixels leave the vote, so the fused mask is the strong
        one."""
        masks = _rect_masks((20, 20), [(0, 0, 10, 10), (2, 0, 12, 10)])
        detections = _with_masks(masks, [0.6, 0.6])

        union = detections.with_fusion(sources=[0, 1], num_models=2)
        weighted = detections.with_fusion(
            sources=[0, 1], num_models=2, source_weights=[1.0, 0.2]
        )

        assert union.mask is not None
        np.testing.assert_array_equal(union.mask[0], masks.any(axis=0))
        assert weighted.mask is not None
        np.testing.assert_array_equal(weighted.mask[0], masks[0])

    def test_oriented_boxes_match_axis_aligned_boxes_at_angle_zero(self) -> None:
        """Unrotated oriented boxes fuse like boxes under source weights."""
        rectangles = [(0, 0, 10, 10), (2, 0, 12, 10), (1, 1, 11, 11)]
        confidence = [0.9, 0.7, 0.4]
        options: dict[str, Any] = {
            "sources": [0, 1, 2],
            "num_models": 3,
            "source_weights": [1.0, 4.0, 2.0],
        }

        boxes = _fusion_detections("box", rectangles, confidence).with_fusion(**options)
        oriented = _fusion_detections("oriented", rectangles, confidence).with_fusion(
            **options
        )

        np.testing.assert_allclose(oriented.xyxy, boxes.xyxy, atol=1e-9)
        assert oriented.confidence is not None
        assert boxes.confidence is not None
        np.testing.assert_allclose(oriented.confidence, boxes.confidence)

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_zero_confidence_clusters_ignore_weights(self, kind: str) -> None:
        """Members that all have zero confidence stay equal, so the box is their
        mean."""
        detections = _fusion_detections(
            kind, [(0, 0, 10, 10), (2, 0, 12, 10)], [0.0, 0.0]
        )

        result = detections.with_fusion(
            sources=[0, 1], num_models=2, source_weights=[3.0, 1.0]
        )

        np.testing.assert_allclose(result.xyxy, [[1, 0, 11, 10]])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.0])

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize(
        ("score", "weights"),
        [
            pytest.param(
                float(np.finfo(np.float64).max), [2.0, 1.0], id="finite-maximum"
            ),
            pytest.param(float(np.nextafter(0.0, 1.0)), [1.0, 0.75], id="subnormal"),
        ],
    )
    def test_equal_extreme_confidences_keep_their_value(
        self, kind: str, score: float, weights: list[float]
    ) -> None:
        """A weighted mean of equal confidences keeps their exact value."""
        detections = _fusion_detections(kind, [(0, 0, 10, 10)] * 2, [score] * 2)

        result = detections.with_fusion(
            sources=[0, 1], num_models=2, source_weights=weights
        )

        np.testing.assert_array_equal(result.confidence, [score])

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_uniform_zero_confidence_clusters_vote_equally(self, kind: str) -> None:
        """A zero-score seed makes both geometry and mask votes uniform."""
        rectangles = [(0, 0, 10, 10), (2, 0, 12, 10)]
        detections = _fusion_detections(kind, rectangles, [0.0, 0.0])

        result = detections.with_fusion(
            sources=[0, 1],
            num_models=2,
            source_weights=[3.0, 1.0],
            box_weights="uniform",
        )

        np.testing.assert_allclose(result.xyxy, [[1, 0, 11, 10]])
        if_mask = _rect_masks((30, 30), [(0, 0, 12, 10)]) if kind == "mask" else None
        np.testing.assert_array_equal(result.mask, if_mask)

    @pytest.mark.parametrize("compact", [False, True])
    def test_exact_weight_tie_keeps_pixels_and_attracts_later_member(
        self, compact: bool
    ) -> None:
        """Tied fringe pixels participate in overlap with the next detection."""
        masks = np.array(
            [[[1, 1, 0]], [[1, 1, 0]], [[0, 1, 1]], [[1, 0, 0]]], dtype=bool
        )
        detections = _with_masks(masks, [1.0, 1.0, 1.0, 0.5])
        detections = detections.to_compact_masks() if compact else detections
        options = {
            "threshold": 0.3,
            "sources": [0, 1, 2, 3],
            "num_models": 4,
            "source_weights": [1, 2, 3, 1],
        }

        groups = detections.fusion_groups(**options)  # type: ignore[arg-type]
        fused = detections.with_fusion(**options)  # type: ignore[call-overload]

        assert groups == [[0, 1, 2, 3]]
        np.testing.assert_array_equal(np.asarray(fused.mask), [[[True, True, False]]])

    @pytest.mark.parametrize("compact", [False, True])
    def test_wide_vote_preserves_exact_ties(self, compact: bool) -> None:
        """Two exact products wider than int64 keep both masks' fringes."""
        masks = _rect_masks((12, 14), [(0, 0, 10, 10), (2, 0, 12, 10)])
        detections = _with_masks(masks, [0.9, 0.8])
        detections = detections.to_compact_masks() if compact else detections

        result = detections.with_fusion(
            sources=[0, 1], num_models=2, source_weights=[0.8, 0.9]
        )

        assert result.mask is not None
        np.testing.assert_array_equal(
            np.asarray(result.mask), masks.any(axis=0, keepdims=True)
        )

    def test_widest_allowed_ratio_stays_finite(self) -> None:
        """A weight 2**100 times smaller barely moves the result and stays finite."""
        result = _pair().with_fusion(
            sources=[0, 1], num_models=2, source_weights=[1.0, 2.0**-100]
        )

        assert np.isfinite(result.xyxy).all()
        np.testing.assert_allclose(result.xyxy, [[0, 0, 10, 10]], atol=1e-9)
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.9])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            pytest.param(
                {"sources": None, "source_weights": [1.0, 2.0]},
                "requires sources",
                id="without-sources",
            ),
            pytest.param(
                {"source_weights": [1.0]}, "one weight per source", id="wrong-length"
            ),
            pytest.param(
                {"source_weights": [1.0, 0.0]}, "strictly positive", id="zero"
            ),
            pytest.param(
                {"source_weights": [1.0, -1.0]}, "strictly positive", id="negative"
            ),
            pytest.param({"source_weights": [1.0, np.nan]}, "finite", id="nan"),
            pytest.param({"source_weights": [1.0, np.inf]}, "finite", id="infinite"),
            pytest.param(
                {"source_weights": [1.0, 2.0**-101]}, "2\\*\\*100", id="ratio-too-large"
            ),
        ],
    )
    def test_invalid_source_weights_raise(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Weights must be one finite positive value per source, within the ratio."""
        options: dict[str, object] = {"sources": [0, 1], "num_models": 2}
        options.update(kwargs)

        with pytest.raises(ValueError, match=message):
            _pair().with_fusion(**options)  # type: ignore[call-overload]


class TestFusionGroups:
    """`fusion_groups` lists the members of each fused detection, seed first."""

    @pytest.mark.parametrize(
        ("detections", "expected"),
        [
            # Each group lists its seed, then the other members best first.
            pytest.param(
                _fusion_detections(
                    "box",
                    [(0, 0, 10, 10), (50, 50, 60, 60), (1, 1, 11, 11)],
                    [0.7, 0.9, 0.8],
                ),
                [[1], [2, 0]],
                id="fused-row-order-with-seed-first",
            ),
            # On a confidence tie the earlier row is the seed.
            pytest.param(
                _fusion_detections("box", [(0, 0, 10, 10)] * 3, [0.5, 0.5, 0.5]),
                [[0, 1, 2]],
                id="equal-confidence-keeps-input-order",
            ),
            # Nothing to fuse gives no groups.
            pytest.param(Detections.empty(), [], id="empty-detections"),
        ],
    )
    def test_lists_members_of_each_fused_row(
        self, detections: Detections, expected: list[list[int]]
    ) -> None:
        """Groups follow fused rows, each led by its seed."""
        assert detections.fusion_groups() == expected

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize(
        "options",
        [
            pytest.param({}, id="default"),
            pytest.param({"box_weights": "uniform"}, id="uniform"),
            pytest.param({"sources": [0, 1, 0], "num_models": 2}, id="sources"),
            pytest.param(
                {"sources": [0, 1, 0], "num_models": 2, "source_weights": [3.0, 1.0]},
                id="source-weights",
            ),
        ],
    )
    def test_groups_describe_rows_with_fusion_returns(
        self, kind: str, options: dict[str, object]
    ) -> None:
        """Group `i` holds the members of fused row `i`, led by its winner."""
        detections = _fusion_detections(
            kind, _TWO_MODELS, [0.9, 0.8, 0.05], tracker_id=np.arange(3)
        )

        groups = detections.fusion_groups(**options)  # type: ignore[arg-type]
        fused = detections.with_fusion(**options)  # type: ignore[call-overload]

        assert len(groups) == len(fused)
        assert fused.tracker_id is not None
        assert [group[0] for group in groups] == fused.tracker_id.tolist()
        assert sorted(row for group in groups for row in group) == [0, 1, 2]

    def test_groups_reject_what_with_fusion_rejects(self) -> None:
        """Both methods share one validation."""
        with pytest.raises(ValueError, match="requires sources"):
            _pair().fusion_groups(source_weights=[1.0, 2.0])


class TestDetectionsFuse:
    """`Detections.fuse` labels each input as a source and fuses them."""

    def test_matches_merging_with_explicit_sources(self) -> None:
        """Fusing the list equals `merge` plus `with_fusion` with the sources."""
        model_a = _fusion_detections("box", [(0, 0, 10, 10)], [0.9])
        model_b = _fusion_detections(
            "box", [(1, 1, 11, 11), (50, 50, 60, 60)], [0.8, 0.7]
        )
        expected = Detections.merge([model_a, model_b]).with_fusion(
            sources=[0, 1, 1], num_models=2
        )

        result = Detections.fuse(model_a, model_b)

        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        np.testing.assert_array_equal(result.confidence, expected.confidence)

    def test_empty_input_counts_as_model_found_nothing(self) -> None:
        """An empty input still lowers the confidence, unlike in `merge`."""
        model = _fusion_detections("box", [(0, 0, 10, 10)], [0.9])

        result = Detections.fuse(model, Detections.empty())

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.45])

    def test_source_weights_are_given_per_input(self) -> None:
        """One weight per input list reaches the fusion."""
        model_a = _fusion_detections("box", [(0, 0, 10, 10)], [0.9])
        model_b = _fusion_detections("box", [(1, 1, 11, 11)], [0.8])

        result = Detections.fuse(model_a, model_b, source_weights=[3.0, 1.0])

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.875])

    def test_fields_missing_from_one_input_are_dropped_from_all(self) -> None:
        """Optional fields and `data` keys survive only if every input has them."""
        model_a = _fusion_detections(
            "box",
            [(0, 0, 10, 10)],
            [0.9],
            tracker_id=np.array([7]),
            data={"name": np.array(["a"]), "extra": np.array([1])},
        )
        model_b = _fusion_detections(
            "box", [(1, 1, 11, 11)], [0.8], data={"name": np.array(["b"])}
        )

        result = Detections.fuse(model_a, model_b)

        assert result.tracker_id is None
        assert list(result.data) == ["name"]
        names = result.data["name"]
        assert isinstance(names, np.ndarray)
        assert names.tolist() == ["a"]

    @pytest.mark.parametrize("ragged_first", [False, True])
    def test_mixed_ragged_metadata_preserves_selected_rows(
        self, ragged_first: bool
    ) -> None:
        """Fusion keeps ragged and uniform metadata in either input order."""
        ragged = _fusion_detections(
            "box", [(0, 0, 10, 10), (20, 20, 30, 30)], [0.9, 0.8]
        )
        uniform = _fusion_detections(
            "box", [(0, 0, 10, 10), (60, 60, 70, 70)], [0.7, 0.6]
        )
        ragged["tags"] = [[1], [2, 3]]
        uniform["tags"] = [[4], [5]]
        inputs = (ragged, uniform) if ragged_first else (uniform, ragged)

        result = Detections.fuse(*inputs)

        assert len(result.data["tags"]) == 3
        np.testing.assert_array_equal(result.data["tags"][0], [1])
        np.testing.assert_array_equal(result.data["tags"][1], [2, 3])
        np.testing.assert_array_equal(result.data["tags"][2], [5])

    def test_masks_are_fused_when_every_input_has_them(self) -> None:
        """Mask detections fuse by mask overlap."""
        masks = _rect_masks((20, 20), [(0, 0, 10, 10), (2, 0, 12, 10)])
        model_a = _with_masks(masks[:1], [0.6])
        model_b = _with_masks(masks[1:], [0.6])

        result = Detections.fuse(model_a, model_b)

        assert result.mask is not None
        np.testing.assert_array_equal(result.mask[0], masks.any(axis=0))

    def test_mixed_masks_preserve_foreground_outside_detector_boxes(self) -> None:
        """The representation does not affect pixels, membership, or confidence."""
        masks = np.array([[[False, False, True]]])
        dense = _with_masks(masks, [1.0], xyxy=np.array([[0.0, 0.0, 1.0, 1.0]]))
        compact = dense.to_compact_masks()

        result = Detections.fuse(dense, compact)

        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), masks)
        np.testing.assert_array_equal(result.confidence, [1.0])

    @pytest.mark.parametrize("flat_first", [False, True])
    def test_fuse_aligns_shared_data_and_oriented_corner_layouts(
        self, flat_first: bool
    ) -> None:
        """Both oriented layouts can be mixed while preserving the first layout."""
        corners = _axis_corners(np.array([[0.0, 0.0, 10.0, 10.0]]))
        flat = corners.reshape(1, 8)
        first, second = (flat, corners) if flat_first else (corners, flat)
        a = _oriented(
            first, [0.9], data={ORIENTED_BOX_COORDINATES: first, "name": ["a"]}
        )
        b = _oriented(
            second,
            [0.8],
            data={ORIENTED_BOX_COORDINATES: second, "name": np.array(["b"])},
        )

        result = Detections.fuse(a, b)

        actual_corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert actual_corners.shape == first.shape
        np.testing.assert_allclose(actual_corners, first, atol=1e-12)
        np.testing.assert_array_equal(result.data["name"], ["a"])

    @pytest.mark.parametrize(
        ("list_value", "array_value", "expected_shape"),
        [
            pytest.param(
                [np.array([[0, 0], [10, 0], [10, 10]])],
                np.array([[[1, 1], [11, 1], [11, 11], [1, 11]]]),
                (3, 2),
                id="mismatched-inner-shape",
            ),
            pytest.param(
                [np.array([1, 2, 3])],
                np.array([4]),
                (3,),
                id="mismatched-ndim",
            ),
        ],
    )
    def test_fuse_preserves_ragged_list_for_incompatible_list_and_array_data(
        self,
        list_value: list[np.ndarray],
        array_value: np.ndarray,
        expected_shape: tuple[int, ...],
    ) -> None:
        """Shape-incompatible list and ndarray data stay lists instead of crashing."""
        first = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0], dtype=np.int16),
            data={"poly": list_value},
        )
        second = Detections(
            xyxy=np.array([[1, 1, 11, 11]], dtype=np.float32),
            confidence=np.array([0.8], dtype=np.float32),
            class_id=np.array([0], dtype=np.int16),
            data={"poly": array_value},
        )

        result = Detections.fuse(first, second)

        assert isinstance(result.data["poly"], list)
        assert len(result.data["poly"]) == 1
        assert result.data["poly"][0].shape == expected_shape

    def test_fuse_retains_only_shared_equal_collection_metadata(self) -> None:
        """Unequal or one-sided metadata is dropped without modifying the inputs."""
        a = _pair(metadata={"image": "scene", "model": "a", "extra": 1})
        b = _pair(metadata={"image": "scene", "model": "b"})

        result = Detections.fuse(a, b)

        assert result.metadata == {"image": "scene"}
        assert a.metadata == {"image": "scene", "model": "a", "extra": 1}
        assert b.metadata == {"image": "scene", "model": "b"}

    @pytest.mark.parametrize("kind", ["plain", "box", "oriented", "mask"])
    def test_all_empty_inputs_keep_their_shared_schema(self, kind: str) -> None:
        """Nothing to fuse is empty, but keeps the first input's shared fields."""
        first = Detections.empty() if kind == "plain" else _typed_empty(kind)
        first.xyxy = first.xyxy.astype(np.float32)
        first.confidence = np.asarray(first.confidence, dtype=np.float32)
        second = deepcopy(first)
        second.xyxy = second.xyxy.astype(np.float64)
        second.confidence = np.asarray(second.confidence, dtype=np.float64)

        result = Detections.fuse(first, second)

        assert type(result) is Detections
        assert len(result) == 0
        _assert_same_detections(result, first)
        assert result.xyxy.dtype == np.float32
        assert result.confidence is not None
        assert result.confidence.dtype == np.float32
        assert getattr(result.tracker_id, "dtype", None) == getattr(
            first.tracker_id, "dtype", None
        )
        assert result.metadata == first.metadata
        assert result.xyxy is not first.xyxy
        assert result.data is not first.data
        assert result.metadata is not first.metadata

    @pytest.mark.parametrize("first_is_compact", [False, True])
    def test_all_empty_inputs_take_the_first_mask_type(
        self, first_is_compact: bool
    ) -> None:
        """The empty result keeps the mask type of the first input."""
        dense = _typed_empty("mask")
        compact = deepcopy(dense)
        compact.mask = CompactMask.from_dense(
            np.zeros((0, 30, 30), dtype=bool), compact.xyxy, image_shape=(30, 30)
        )
        inputs = (compact, dense) if first_is_compact else (dense, compact)

        result = Detections.fuse(*inputs)

        assert result.mask is not None
        assert type(result.mask) is type(inputs[0].mask)
        assert result.mask is not inputs[0].mask
        assert result.mask.shape == (0, 30, 30)

    def test_all_empty_inputs_keep_the_first_data_container(self) -> None:
        """An empty list stays a list when an empty array follows."""
        first = _typed_empty("box")
        first.data["tags"] = []
        second = _typed_empty("box")
        second.data["tags"] = np.empty((0, 3), dtype=np.int32)

        result = Detections.fuse(first, second)

        assert result.data["tags"] == []

    def test_all_empty_inputs_drop_fields_one_input_lacks(self) -> None:
        """A key or field missing from one empty input is missing from the result."""
        typed = _typed_empty("box")

        result = Detections.fuse(typed, Detections.empty())

        assert result.data == {}
        assert result.tracker_id is None
        assert result.metadata == {}

    def test_uncomparable_metadata_is_dropped_not_raised(self) -> None:
        """Object-array metadata that cannot be compared drops its key in `fuse`."""
        first = Detections.empty()
        first.metadata = {"calib": np.array([1, np.array([1, 2, 3])], dtype=object)}
        second = Detections.empty()
        second.metadata = {"calib": np.array([1, np.array([1, 2, 3])], dtype=object)}

        result = Detections.fuse(first, second)

        assert result.metadata == {}

    def test_all_empty_inputs_accept_flat_empty_corners(self) -> None:
        """Empty corners of shape `(0,)` need no reshape and raise no error."""
        empty = _typed_empty("box")
        empty.data[ORIENTED_BOX_COORDINATES] = np.empty(0, dtype=np.float32)

        result = Detections.fuse(empty, empty)

        assert np.shape(result.data[ORIENTED_BOX_COORDINATES]) == (0,)

    @pytest.mark.parametrize(
        ("inputs", "match"),
        [
            # At least one input is needed to count the models.
            pytest.param((), "at least one", id="no-inputs"),
            # Confidence is kept only when every input has it, and fusion needs it.
            pytest.param(
                (
                    _fusion_detections("box", [(0, 0, 10, 10)], [0.9]),
                    Detections(
                        xyxy=np.array([[0.0, 0.0, 10.0, 10.0]]),
                        class_id=np.array([0]),
                    ),
                ),
                "confidence must be given",
                id="one-input-without-confidence",
            ),
            # Corners that are neither `(N, 8)` nor `(N, 4, 2)` are rejected.
            pytest.param(
                (
                    _fusion_detections(
                        "box",
                        [(0, 0, 10, 10)],
                        [0.9],
                        data={ORIENTED_BOX_COORDINATES: np.zeros((1, 3))},
                    ),
                    _fusion_detections(
                        "box",
                        [(1, 1, 11, 11)],
                        [0.8],
                        data={ORIENTED_BOX_COORDINATES: np.zeros((1, 3))},
                    ),
                ),
                r"\(N, 8\) or \(N, 4, 2\)",
                id="wrong-oriented-corner-shape",
            ),
        ],
    )
    def test_rejects_unfusable_inputs(
        self, inputs: tuple[Detections, ...], match: str
    ) -> None:
        """Inputs that cannot be fused raise `ValueError` naming the problem."""
        with pytest.raises(ValueError, match=match):
            Detections.fuse(*inputs)

    def test_input_without_class_id_drops_it_for_all(self) -> None:
        """Class ids kept only when every input has them; class-agnostic fusion runs."""
        with_class = _fusion_detections("box", [(0, 0, 10, 10)], [0.9])
        without_class = _fusion_detections(
            "box", [(1, 1, 11, 11)], [0.8], class_id=None
        )

        result = Detections.fuse(with_class, without_class, class_agnostic=True)

        assert len(result) == 1
        assert result.class_id is None

    def test_unpacking_list_equals_listing_inputs(self) -> None:
        """`fuse(*inputs)` is the way to fuse a list, with the keyword arguments."""
        model_a = _fusion_detections("box", [(0, 0, 10, 10)], [0.9])
        model_b = _fusion_detections("box", [(1, 1, 11, 11)], [0.8])
        expected = Detections.fuse(model_a, model_b, threshold=0.7)

        result = Detections.fuse(*[model_a, model_b], threshold=0.7)

        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        np.testing.assert_array_equal(result.confidence, expected.confidence)
        np.testing.assert_array_equal(result.xyxy, [[0, 0, 10, 10], [1, 1, 11, 11]])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.45, 0.4])

    @pytest.mark.parametrize(
        "argument",
        [
            pytest.param([Detections.empty()], id="list"),
            pytest.param(0.6, id="positional-threshold"),
        ],
    )
    def test_non_detections_argument_raises_with_hint(self, argument: object) -> None:
        """A list or a positional option is rejected, naming how to unpack a list."""
        with pytest.raises(TypeError, match=r"fuse\(\*detections_list\)"):
            Detections.fuse(Detections.empty(), argument)  # type: ignore[call-overload]


#: Two objects the seeds cover, a low second view of the first one, and a low row
#: of its own: seeds, seeds, joins, left out.
_SEEDED_RECTANGLES = [(0, 0, 10, 10), (15, 15, 25, 25), (0, 0, 10, 11), (20, 0, 28, 8)]
_SEEDED_CONFIDENCE = [0.9, 0.8, 0.5, 0.3]
_SEEDS = np.array([True, True, False, False])


def _assert_same_detections(first: Detections, second: Detections) -> None:
    """Both results hold the same boxes, scores, masks and data, bit for bit."""
    np.testing.assert_array_equal(first.xyxy, second.xyxy)
    np.testing.assert_array_equal(first.confidence, second.confidence)
    np.testing.assert_array_equal(first.class_id, second.class_id)
    if first.mask is not None or second.mask is not None:
        np.testing.assert_array_equal(np.asarray(first.mask), np.asarray(second.mask))
    assert first.data.keys() == second.data.keys()
    for key in first.data:
        np.testing.assert_array_equal(first.data[key], second.data[key])


class TestReturnGroups:
    """`return_groups` gives the fused detections and their groups from one run."""

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize(
        "can_seed",
        [
            pytest.param(None, id="every-row-seeds"),
            pytest.param((True, False, False), id="one-seed"),
            pytest.param((False, False, False), id="no-seed"),
        ],
    )
    def test_equals_the_two_separate_calls(
        self, kind: str, can_seed: tuple[bool, ...] | None
    ) -> None:
        """The pair is what `with_fusion` and `fusion_groups` return one by one."""
        detections = _fusion_detections(kind, _TWO_MODELS, [0.9, 0.5, 0.7])
        options: dict[str, Any] = {"num_models": 2, "sources": [0, 1, 0]}
        if can_seed is not None:
            options["can_seed"] = np.array(can_seed)

        fused, groups = detections.with_fusion(return_groups=True, **options)

        _assert_same_detections(fused, detections.with_fusion(**options))
        assert groups == detections.fusion_groups(**options)
        assert len(groups) == len(fused)

    def test_clusters_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Asking for the groups does not run the clustering a second time."""
        original = Detections._fusion_clusters
        runs: list[int] = []

        def record(detections: Detections, *args: Any) -> Any:
            """Note every clustering run."""
            runs.append(len(detections))
            return original(detections, *args)

        monkeypatch.setattr(Detections, "_fusion_clusters", record)

        Detections.fuse(_pair(), _pair(), return_groups=True)

        assert runs == [4]

    def test_fuse_numbers_rows_across_all_inputs(self) -> None:
        """Group indices run over the inputs in argument order, empty ones included."""
        first = _fusion_detections(
            "box", [(0, 0, 10, 10), (20, 20, 30, 30)], [0.9, 0.4]
        )
        second = _fusion_detections("box", [(20, 20, 30, 30)], [0.8])

        fused, groups = Detections.fuse(
            first, Detections.empty(), second, return_groups=True
        )

        assert groups == [[2, 1], [0]]
        _assert_same_detections(
            fused, Detections.fuse(first, Detections.empty(), second)
        )

    @pytest.mark.parametrize("entry_point", ["with_fusion", "fuse"])
    def test_empty_input_gives_empty_groups(self, entry_point: str) -> None:
        """Empty detections come back with an empty list of groups."""
        empty = Detections.empty()

        if entry_point == "fuse":
            fused, groups = Detections.fuse(empty, empty, return_groups=True)
        else:
            fused, groups = empty.with_fusion(return_groups=True)

        assert len(fused) == 0
        assert groups == []


class TestCanSeed:
    """`can_seed` limits which detections may start a cluster."""

    def test_fuse_without_mask_supports_previous_override_signature(self) -> None:
        """An inherited fuse call binds to an override written before can_seed."""
        detections = _LegacyDetections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=float),
            confidence=np.array([0.75]),
            class_id=np.array([0]),
        )

        fused = _LegacyDetections.fuse(detections)

        np.testing.assert_array_equal(fused.confidence, [0.75])

    def test_all_empty_fuse_supports_previous_override_signature(self) -> None:
        """An all-empty fuse with groups needs no `return_groups` in the override."""
        empty = _LegacyDetections.empty()

        fused, groups = _LegacyDetections.fuse(empty, return_groups=True)

        assert type(fused) is Detections
        assert len(fused) == 0
        assert groups == []

    def test_all_empty_fuse_ignores_subclass_attributes(self) -> None:
        """Attributes a subclass adds are not copied, so they cannot break the copy."""
        empty = _LegacyDetections.empty()
        empty.lock = threading.Lock()  # type: ignore[attr-defined]

        fused = _LegacyDetections.fuse(empty)

        assert len(fused) == 0

    def test_all_empty_fuse_copies_mutable_metadata_values(self) -> None:
        """Changing a nested metadata value of the result leaves the input alone."""
        empty = Detections.empty()
        empty.metadata = {"camera": {"fx": 500}}

        fused = Detections.fuse(empty)
        fused.metadata["camera"]["fx"] = 1

        assert empty.metadata["camera"]["fx"] == 500

    def test_all_empty_fuse_shallow_copies_metadata_with_lock(self) -> None:
        """A nested lock stays shared while the containing dictionary is copied."""
        empty = Detections.empty()
        lock = threading.Lock()
        empty.metadata = {"camera": {"lock": lock, "fx": 500}}

        fused = Detections.fuse(empty)
        fused.metadata["camera"]["fx"] = 1

        assert empty.metadata["camera"]["fx"] == 500
        assert fused.metadata["camera"]["lock"] is lock

    def test_all_empty_fuse_shares_uncopyable_metadata(self) -> None:
        """Values that reject both deep and shallow copying remain shared."""
        empty = Detections.empty()
        camera = MappingProxyType({"fx": 500})
        lock = threading.Lock()
        empty.metadata = {"camera": camera, "lock": lock}

        fused = Detections.fuse(empty)

        assert fused.metadata["camera"] is camera
        assert fused.metadata["lock"] is lock

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_non_seeds_count_in_confidence_only_when_matched(self, kind: str) -> None:
        """A matched non-seed contributes to the fused confidence."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)

        fused = detections.with_fusion(can_seed=_SEEDS)

        np.testing.assert_allclose(np.asarray(fused.confidence), [0.8, 0.7])

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_non_seeds_appear_in_groups_only_when_matched(self, kind: str) -> None:
        """A matched non-seed joins a group and the unmatched one is absent."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)

        groups = detections.fusion_groups(can_seed=_SEEDS)

        assert groups == [[1], [0, 2]]

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize(
        "options",
        [
            pytest.param({}, id="plain"),
            pytest.param(
                {
                    "sources": [0, 0, 1, 1],
                    "num_models": 2,
                    "source_weights": [2.0, 1.0],
                },
                id="source-weights",
            ),
        ],
    )
    def test_removing_unmatched_row_preserves_these_clusters(
        self, kind: str, options: dict[str, Any]
    ) -> None:
        """For these ordinary-sized inputs, both variants produce the same result."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)
        without = detections.select(np.array([0, 1, 2]))
        reduced = dict(options)
        if "sources" in reduced:
            reduced["sources"] = reduced["sources"][:3]

        fused = detections.with_fusion(can_seed=_SEEDS, **options)
        expected = without.with_fusion(can_seed=_SEEDS[:3], **reduced)

        _assert_same_detections(fused, expected)

    def test_compact_masks_fused_by_mask_overlap_skip_rows_left_out(self) -> None:
        """Compact masks drop the left-out row under the default mask overlap."""
        detections = _fusion_detections(
            "mask", _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE
        ).to_compact_masks()
        without = detections.select(np.array([0, 1, 2]))

        fused = detections.with_fusion(can_seed=_SEEDS)

        assert isinstance(fused.mask, CompactMask)
        _assert_same_detections(fused, without.with_fusion(can_seed=_SEEDS[:3]))

    @pytest.mark.parametrize("overlap_on", [None, "box"])
    def test_no_seed_with_compact_masks_gives_empty_compact_result(
        self, overlap_on: str | None
    ) -> None:
        """Nothing seeds, and the result is an empty stack of compact masks."""
        detections = _fusion_detections(
            "mask", _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE
        ).to_compact_masks()

        fused = detections.with_fusion(
            can_seed=np.zeros(4, dtype=bool), overlap_on=overlap_on
        )

        assert len(fused) == 0
        assert isinstance(fused.mask, CompactMask)
        assert fused.mask.shape == (0, 30, 30)

    @pytest.mark.parametrize("compact", [False, True])
    def test_row_left_out_adds_nothing_to_united_masks(self, compact: bool) -> None:
        """With box overlap on masks, the unions hold only cluster members."""
        detections = _fusion_detections("mask", _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)
        if compact:
            detections = detections.to_compact_masks()
        without = detections.select(np.array([0, 1, 2]))

        fused = detections.with_fusion(can_seed=_SEEDS, overlap_on="box")
        expected = without.with_fusion(can_seed=_SEEDS[:3], overlap_on="box")

        _assert_same_detections(fused, expected)

    def test_row_left_out_does_not_shift_exact_mask_boxes(self) -> None:
        """The exact box mean of masks with huge boxes reads only the members."""
        detections = _fusion_detections("mask", _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)
        base = 6e307
        step = np.spacing(base)
        detections.xyxy = base + step * detections.xyxy.astype(np.float64)
        without = detections.select(np.array([0, 1, 2]))

        fused = detections.with_fusion(can_seed=_SEEDS)
        expected = without.with_fusion(can_seed=_SEEDS[:3])

        _assert_same_detections(fused, expected)

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize("threshold", [0.5, 1.0])
    def test_every_row_seeding_equals_no_mask(
        self, kind: str, threshold: float
    ) -> None:
        """An all-true mask gives the default result, bit for bit."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)
        options: dict[str, Any] = {
            "threshold": threshold,
            "sources": [0, 0, 1, 1],
            "num_models": 2,
            "source_weights": [2.0, 1.0],
        }

        fused = detections.with_fusion(can_seed=np.ones(4, dtype=bool), **options)

        _assert_same_detections(fused, detections.with_fusion(**options))

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_at_threshold_one_only_seeds_remain(self, kind: str) -> None:
        """Nothing exceeds a threshold of one, so the other rows are left out."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)

        groups = detections.fusion_groups(threshold=1.0, can_seed=_SEEDS)

        assert groups == [[0], [1]]

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize("overlap_on", [None, "box"])
    def test_no_seed_gives_empty_result_keeps_its_fields(
        self, kind: str, overlap_on: str | None
    ) -> None:
        """With no row allowed to seed, nothing remains and the schema stays."""
        detections = _fusion_detections(kind, _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)
        detections.data["name"] = np.array(["a", "b", "c", "d"])
        nothing = np.zeros(4, dtype=bool)

        fused = detections.with_fusion(can_seed=nothing, overlap_on=overlap_on)

        assert len(fused) == 0
        assert fused.xyxy.shape == (0, 4)
        assert fused.data.keys() == detections.data.keys()
        if kind == "mask":
            assert fused.mask is not None
            assert fused.mask.shape == (0, 30, 30)
        if kind == "oriented":
            assert np.shape(fused.data[ORIENTED_BOX_COORDINATES]) == (0, 4, 2)

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    @pytest.mark.parametrize("overlap_on", [None, "box"])
    @pytest.mark.parametrize("count", [1, 4])
    def test_no_seed_gives_no_groups(
        self, kind: str, overlap_on: str | None, count: int
    ) -> None:
        """Valid detections with no permitted seed are in no group."""
        detections = _fusion_detections(
            kind, _SEEDED_RECTANGLES[:count], _SEEDED_CONFIDENCE[:count]
        )

        groups = detections.fusion_groups(
            can_seed=np.zeros(count, dtype=bool), overlap_on=overlap_on
        )

        assert groups == []

    @pytest.mark.parametrize("kind", _GEOMETRIES)
    def test_class_without_seed_disappears(self, kind: str) -> None:
        """A class whose rows may not seed contributes no cluster of its own."""
        detections = _fusion_detections(
            kind,
            [(0, 0, 10, 10), (15, 15, 25, 25)],
            [0.9, 0.8],
            class_id=np.array([3, 1]),
        )

        fused = detections.with_fusion(can_seed=np.array([True, False]))

        assert fused.class_id is not None
        assert fused.class_id.tolist() == [3]

    def test_row_visited_before_any_matching_seed_is_left_out(self) -> None:
        """Rows are matched at their turn, so a higher one cannot wait for a seed."""
        detections = _fusion_detections(
            "box", [(0, 0, 10, 10), (0, 0, 10, 10)], [0.9, 0.5]
        )

        groups = detections.fusion_groups(can_seed=np.array([False, True]))

        assert groups == [[1]]

    def test_fuse_numbers_rows_across_inputs_in_order(self) -> None:
        """The mask of `fuse` covers all inputs concatenated, empty ones included."""
        first = _fusion_detections("box", _SEEDED_RECTANGLES[:2], [0.9, 0.8])
        last = _fusion_detections("box", _SEEDED_RECTANGLES[2:], [0.5, 0.3])

        fused = Detections.fuse(first, Detections.empty(), last, can_seed=_SEEDS)

        np.testing.assert_allclose(
            np.asarray(fused.confidence), [(0.9 + 0.5) / 3, 0.8 / 3]
        )

    @pytest.mark.parametrize(
        "can_seed",
        [
            pytest.param(np.array([True, False]), id="too-short"),
            pytest.param(np.array([1, 0, 1, 0]), id="integers"),
            pytest.param(np.ones((4, 1), dtype=bool), id="two-dimensional"),
        ],
    )
    def test_anything_but_one_boolean_per_row_raises(
        self, can_seed: np.ndarray
    ) -> None:
        """A mask of the wrong shape or type is rejected."""
        detections = _fusion_detections("box", _SEEDED_RECTANGLES, _SEEDED_CONFIDENCE)

        with pytest.raises(ValueError, match="can_seed must be one boolean"):
            detections.with_fusion(can_seed=can_seed)

    def test_empty_detections_accept_empty_mask(self) -> None:
        """An empty Boolean sequence is a valid mask for zero input rows."""
        empty = Detections.empty()

        fused = empty.with_fusion(can_seed=[])

        assert len(fused) == 0

    def test_empty_detections_reject_nonempty_mask(self) -> None:
        """A mask for rows that do not exist is rejected."""
        empty = Detections.empty()

        with pytest.raises(ValueError, match="can_seed must be one boolean"):
            empty.with_fusion(can_seed=[True])
