"""Characterize overlap boundaries through the detection entry points."""

from collections.abc import Callable
from typing import cast

import numpy as np
import pytest

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.overlap.matching import match_detections
from supervision.detection.shapes.compact_mask import CompactMask

#: IoU immediately below 0.5 in float32.
_HALF_BELOW = float(np.nextafter(np.float32(0.5), np.float32(0)))

#: IoU immediately above 0.5 in float32.
_HALF_ABOVE = float(np.nextafter(np.float32(0.5), np.float32(1)))

#: Horizontal spans of the second rectangle and their IoU with the first.
_PIXEL_PAIRS = (
    ("disjoint", (5.0, 8.0), 0.0),
    ("edge-touching", (3.0, 6.0), 0.0),
    ("half", (1.0, 4.0), 0.5),
    ("duplicate", (0.0, 3.0), 1.0),
)

#: The union has width 4 and the intersection has width 3 minus the second left edge.
_NEAR_HALF_PAIRS = (
    ("half-below", (3 - 4 * _HALF_BELOW, 4.0), _HALF_BELOW),
    ("half-above", (3 - 4 * _HALF_ABOVE, 4.0), _HALF_ABOVE),
)

#: Mask rasters use the small integral spans. Boxes also resolve subpixel shifts.
_GEOMETRY_PAIRS = [
    pytest.param(geometry, span, iou, id=f"{geometry}-{name}")
    for geometry, pairs in (
        ("box", (*_PIXEL_PAIRS, *_NEAR_HALF_PAIRS)),
        ("dense-mask", _PIXEL_PAIRS),
        ("compact-mask", _PIXEL_PAIRS),
        ("obb", (*_PIXEL_PAIRS, *_NEAR_HALF_PAIRS)),
    )
    for name, span, iou in pairs
]

#: Distinct scores make the first detection the winner without tie-breaking.
_SCORES = (0.875, 0.75)


def _detection_pair(geometry: str, second_span: tuple[float, float]) -> Detections:
    """Build two same-class rectangles with stable row identities.

    The rectangles have unit height and the first spans x=0 to x=3. Masks
    and edge-touching OBBs carry padded boxes to distinguish overlap paths.

    Args:
        geometry: Geometry representation used to measure overlap.
        second_span: Horizontal endpoints of the second rectangle.

    Returns:
        Two detections in descending score order.

    Example:
        >>> _detection_pair("box", (1.0, 4.0)).xyxy.tolist()
        [[0.0, 0.0, 3.0, 1.0], [1.0, 0.0, 4.0, 1.0]]
    """
    left, right = second_span
    boxes = np.array([[0, 0, 3, 1], [left, 0, right, 1]], dtype=np.float64)
    detections = Detections(
        xyxy=boxes,
        confidence=np.array(_SCORES),
        class_id=np.zeros(2, dtype=np.int64),
        tracker_id=np.arange(2),
    )
    if geometry == "obb":
        detections.data[ORIENTED_BOX_COORDINATES] = boxes[
            :, [[0, 1], [2, 1], [2, 3], [0, 3]]
        ]
        if left == 3:
            detections.xyxy[0, 2] += 1
    elif geometry in ("dense-mask", "compact-mask"):
        masks = np.zeros((2, 2, 10), dtype=bool)
        masks[0, 0, :3] = True
        masks[1, 0, int(left) : int(right)] = True
        detections.xyxy[:, 2] += 1
        if geometry == "compact-mask":
            detections.mask = CompactMask.from_dense(
                masks, detections.xyxy, image_shape=(2, 10)
            )
        else:
            detections.mask = masks
    return detections


@pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
@pytest.mark.parametrize(("geometry", "second_span", "iou"), _GEOMETRY_PAIRS)
class TestDetectionsOverlapThresholds:
    """Pin the pair outcomes for the three operations with an IoU cutoff."""

    def test_nms_suppresses_strictly_above_threshold(
        self,
        geometry: str,
        second_span: tuple[float, float],
        iou: float,
        threshold: float,
    ) -> None:
        """Only overlaps exceeding the cutoff lose the lower-scoring row."""
        detections = _detection_pair(geometry, second_span)
        kept_indices = [0] if iou > threshold else [0, 1]

        result = detections.with_nms(threshold=threshold)

        assert result.tracker_id is not None
        np.testing.assert_array_equal(result.tracker_id, kept_indices)

    def test_nmm_unites_positive_overlap_at_or_above_threshold(
        self,
        geometry: str,
        second_span: tuple[float, float],
        iou: float,
        threshold: float,
    ) -> None:
        """Positive overlaps reaching the cutoff produce the union box."""
        detections = _detection_pair(geometry, second_span)
        boxes = detections.xyxy.copy()
        union = np.array([[boxes[:, 0].min(), 0, boxes[:, 2].max(), 1]])
        expected = union if iou > 0 and iou >= threshold else boxes

        result = detections.with_nmm(threshold=threshold)

        np.testing.assert_array_equal(result.xyxy, expected)

    def test_fusion_combines_strictly_above_threshold(
        self,
        geometry: str,
        second_span: tuple[float, float],
        iou: float,
        threshold: float,
    ) -> None:
        """Only overlaps exceeding the cutoff yield an averaged box."""
        detections = _detection_pair(geometry, second_span)
        boxes = detections.xyxy.copy()
        expected = boxes.mean(axis=0, keepdims=True) if iou > threshold else boxes

        result = detections.with_fusion(threshold=threshold, box_weights="uniform")

        np.testing.assert_array_equal(result.xyxy, expected)


class TestDetectionsSoftNmsThresholds:
    """Pin Gaussian score decay followed by score filtering."""

    @pytest.mark.parametrize("score_threshold", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize(("geometry", "second_span", "iou"), _GEOMETRY_PAIRS)
    def test_score_cutoff_filters_after_overlap_decay(
        self,
        geometry: str,
        second_span: tuple[float, float],
        iou: float,
        score_threshold: float,
    ) -> None:
        """Zero IoU leaves scores exact and positive IoU decays the lower score."""
        detections = _detection_pair(geometry, second_span)
        scores = np.array([_SCORES[0], _SCORES[1] * np.exp(-(iou**2) / 0.5)])
        kept_indices = np.flatnonzero(scores > score_threshold)
        rtol = 0.0 if iou == 0 else 2e-7

        result = detections.with_soft_nms(sigma=0.5, score_threshold=score_threshold)

        assert result.tracker_id is not None
        assert result.confidence is not None
        np.testing.assert_array_equal(result.tracker_id, kept_indices)
        np.testing.assert_allclose(
            result.confidence, scores[kept_indices], rtol=rtol, atol=0
        )

    @pytest.mark.parametrize("geometry", ["box", "dense-mask", "compact-mask", "obb"])
    def test_accepts_negative_score_cutoff(self, geometry: str) -> None:
        """A negative score cutoff keeps both detections after decay."""
        detections = _detection_pair(geometry, (0.0, 3.0))

        result = detections.with_soft_nms(score_threshold=-0.1)

        assert result.tracker_id is not None
        np.testing.assert_array_equal(result.tracker_id, [0, 1])

    @pytest.mark.parametrize("geometry", ["box", "dense-mask", "compact-mask", "obb"])
    def test_rejects_nonpositive_sigma(self, geometry: str) -> None:
        """Zero sigma is invalid for Gaussian decay."""
        detections = _detection_pair(geometry, (0.0, 3.0))

        with pytest.raises(ValueError, match="Value of `sigma` must be greater than 0"):
            detections.with_soft_nms(sigma=0.0)


class TestDetectionsInvalidOverlapThreshold:
    """Pin argument validation for nonempty detections."""

    @pytest.mark.parametrize("geometry", ["box", "dense-mask", "compact-mask", "obb"])
    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(Detections.with_nms, id="nms"),
            pytest.param(Detections.with_nmm, id="nmm"),
            pytest.param(Detections.with_fusion, id="fusion"),
        ],
    )
    def test_rejects_negative_iou_cutoff(
        self, geometry: str, operation: Callable[[Detections, float], Detections]
    ) -> None:
        """Negative IoU cutoffs raise for populated inputs."""
        detections = _detection_pair(geometry, (0.0, 3.0))

        with pytest.raises(ValueError, match="must be in the closed range from 0 to 1"):
            operation(detections, -0.1)


class TestMatchDetectionsOverlapThresholds:
    """Pin matching on positive axis-aligned box IoU."""

    @pytest.mark.parametrize("threshold", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize(
        ("second_span", "iou"),
        [
            pytest.param(span, iou, id=name)
            for name, span, iou in (*_PIXEL_PAIRS, *_NEAR_HALF_PAIRS)
        ],
    )
    def test_matches_positive_overlap_at_or_above_threshold(
        self, second_span: tuple[float, float], iou: float, threshold: float
    ) -> None:
        """Only positive overlaps reaching the cutoff form a pair."""
        detections = _detection_pair("box", second_span)
        first = cast(Detections, detections[:1])
        second = cast(Detections, detections[1:])
        qualifies = iou > 0 and iou >= threshold
        expected_pairs = [[0, 0]] if qualifies else []
        unmatched = [] if qualifies else [0]

        pairs, unmatched_a, unmatched_b = match_detections(
            first, second, iou_threshold=threshold
        )

        np.testing.assert_array_equal(pairs, np.reshape(expected_pairs, (-1, 2)))
        np.testing.assert_array_equal(unmatched_a, unmatched)
        np.testing.assert_array_equal(unmatched_b, unmatched)

    def test_rejects_negative_iou_cutoff(self) -> None:
        """Negative IoU cutoffs raise before matching."""
        detections = _detection_pair("box", (0.0, 3.0))
        first = cast(Detections, detections[:1])
        second = cast(Detections, detections[1:])

        with pytest.raises(ValueError, match="must be in the closed range from 0 to 1"):
            match_detections(first, second, iou_threshold=-0.1)
