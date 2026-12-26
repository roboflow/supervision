"""Tests for supervision.detection.overlap.matching — greedy one-to-one IoU matching."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from supervision.detection.core import Detections
from supervision.detection.overlap.matching import (
    _greedy_match,
    _match_detection_batch_with_target_indices,
    match_detections,
)
from supervision.detection.shapes.converters import mask_to_xyxy


class TestGreedyMatch:
    """Verify greedy highest-IoU-first one-to-one assignment."""

    def test_empty_inputs_yield_no_matches(self) -> None:
        """Empty candidate-index arrays yield an empty match sequence."""
        iou = np.zeros((0, 0), dtype=np.float32)
        matched_indices = (
            np.array([], dtype=np.intp),
            np.array([], dtype=np.intp),
        )
        assert list(_greedy_match(iou, matched_indices)) == []

    @pytest.mark.parametrize(
        ("iou_rows", "expected_pairs"),
        [
            pytest.param(
                [[0.1, 0.2], [0.05, 0.3]], [], id="no-candidates-above-threshold"
            ),
            pytest.param([[0.9]], [(0, 0)], id="single-candidate-pair"),
            # target 0 and target 1 both only candidate-match prediction 0 at equal
            # IoU; stable ordering means target 0 (appears first) wins prediction 0.
            pytest.param(
                [[0.7, 0.0], [0.7, 0.0]], [(0, 0)], id="ties-keep-stable-index-order"
            ),
            pytest.param(
                [[0.6, 0.0], [0.9, 0.0]],
                [(1, 0)],
                id="higher-iou-wins-contested-prediction",
            ),
            pytest.param(
                [[0.9, 0.8], [0.85, 0.0], [0.0, 0.7]],
                [(0, 0), (2, 1)],
                id="two-non-conflicting-pairs",
            ),
            pytest.param(
                [[1.0, 0.667], [0.333, 0.538]],
                [(0, 0), (1, 1)],
                id="function-docstring-example",
            ),
        ],
    )
    def test_assigns_thresholded_candidates_one_to_one(
        self, iou_rows: list[list[float]], expected_pairs: list[tuple[int, int]]
    ) -> None:
        """Candidates at IoU 0.5 or more are assigned one-to-one, highest first."""
        iou = np.array(iou_rows, dtype=np.float32)
        matched_indices = np.where(iou >= 0.5)

        assert list(_greedy_match(iou, matched_indices)) == expected_pairs


def _classified(xyxy: list[list[int]], class_id: list[int]) -> Detections:
    """Build float32 box detections carrying class IDs."""
    return Detections(
        xyxy=np.array(xyxy, dtype=np.float32), class_id=np.array(class_id)
    )


def _diagonal_masks() -> Detections:
    """Two disjoint diagonals have identical bounding boxes."""
    diagonal = np.eye(4, dtype=bool)
    masks = np.stack([diagonal, np.fliplr(diagonal)])
    return Detections(xyxy=mask_to_xyxy(masks), mask=masks, class_id=np.array([0, 0]))


class TestMatchDetections:
    """Verify the public ``match_detections`` primitive."""

    @pytest.mark.parametrize(
        (
            "detections_a",
            "detections_b",
            "kwargs",
            "expected_pairs",
            "expected_unmatched_a",
            "expected_unmatched_b",
        ),
        [
            pytest.param(
                _classified([[10, 10, 50, 50]], [0]),
                _classified([[10, 10, 50, 50]], [0]),
                {},
                [[0, 0]],
                [],
                [],
                id="identical-same-class-pair",
            ),
            pytest.param(
                _classified([[10, 10, 50, 50]], [0]),
                _classified([[10, 10, 50, 50], [100, 100, 110, 110]], [0, 0]),
                {},
                [[0, 0]],
                [],
                [1],
                id="partnerless-detection-reported-unmatched",
            ),
            pytest.param(
                _classified([[10, 10, 50, 50]], [0]),
                _classified([[10, 10, 50, 50]], [1]),
                {},
                [],
                [0],
                [0],
                id="class-mismatch-blocks-pairing-by-default",
            ),
            pytest.param(
                _classified([[10, 10, 50, 50]], [0]),
                _classified([[10, 10, 50, 50]], [1]),
                {"class_agnostic": True},
                [[0, 0]],
                [],
                [],
                id="class-agnostic-ignores-class-id",
            ),
            # At threshold 0, overlapping boxes pair and non-overlapping ones do not.
            pytest.param(
                _classified([[0, 0, 10, 10], [200, 200, 210, 210]], [0, 0]),
                _classified([[100, 100, 110, 110], [205, 205, 215, 215]], [0, 0]),
                {"iou_threshold": 0.0},
                [[1, 1]],
                [0],
                [0],
                id="zero-threshold-skips-disjoint-detections",
            ),
            # Two targets clear the cutoff (IoU 0.8 and 1.0).
            # The prediction goes to the higher IoU.
            # That target comes second, so index order alone cannot pick it.
            pytest.param(
                _classified([[0, 0, 5, 4], [0, 0, 5, 5]], [0, 0]),
                _classified([[0, 0, 5, 5]], [0]),
                {},
                [[1, 0]],
                [0],
                [],
                id="contested-assignment-stays-one-to-one",
            ),
            pytest.param(
                _diagonal_masks(),
                _diagonal_masks()[::-1],
                {},
                [[0, 0], [1, 1]],
                [],
                [],
                id="box-ties-keep-input-order-by-default",
            ),
            pytest.param(
                _diagonal_masks(),
                _diagonal_masks()[::-1],
                {"use_shared_geometry": True},
                [[0, 1], [1, 0]],
                [],
                [],
                id="masks-resolve-box-ties",
            ),
            pytest.param(
                _diagonal_masks(),
                _classified([[0, 0, 3, 3]], [0]),
                {"use_shared_geometry": True},
                [[0, 0]],
                [1],
                [],
                id="one-sided-masks-fall-back-to-boxes",
            ),
        ],
    )
    def test_reports_matched_and_unmatched_indices(
        self,
        detections_a: Detections,
        detections_b: Detections,
        kwargs: dict[str, Any],
        expected_pairs: list[list[int]],
        expected_unmatched_a: list[int],
        expected_unmatched_b: list[int],
    ) -> None:
        """Matching returns the paired indices and the leftovers of each side."""
        matched_pairs, unmatched_a, unmatched_b = match_detections(
            detections_a, detections_b, **kwargs
        )

        assert matched_pairs.tolist() == expected_pairs
        assert unmatched_a.tolist() == expected_unmatched_a
        assert unmatched_b.tolist() == expected_unmatched_b

    def test_incompatible_mask_sizes_raise(self) -> None:
        """Shared masks must be in the same image dimensions."""
        first = _diagonal_masks()
        second = Detections(
            xyxy=np.array([[0, 0, 3, 3]]),
            mask=np.ones((1, 4, 5), dtype=bool),
            class_id=np.array([0]),
        )

        with pytest.raises(ValueError, match="must share the same"):
            match_detections(first, second, use_shared_geometry=True)

    def test_iou_threshold_filters_pairs(self) -> None:
        """Partial overlap below the threshold is not paired."""
        a = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0]),
        )
        b = Detections(
            xyxy=np.array([[0, 0, 6, 6]], dtype=np.float32),
            class_id=np.array([0]),
        )
        matched_pairs, _, _ = match_detections(a, b, iou_threshold=0.9)
        assert matched_pairs.tolist() == []
        matched_pairs, _, _ = match_detections(a, b, iou_threshold=0.3)
        assert matched_pairs.tolist() == [[0, 0]]

    def test_empty_detections(self) -> None:
        """An empty side yields no pairs and leaves the other side unmatched."""
        empty = Detections(xyxy=np.empty((0, 4), dtype=np.float32))
        single = Detections(
            xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
            class_id=np.array([0]),
        )
        matched_pairs, unmatched_a, unmatched_b = match_detections(
            empty, single, class_agnostic=True
        )
        assert matched_pairs.shape == (0, 2)
        assert unmatched_a.tolist() == []
        assert unmatched_b.tolist() == [0]

    @pytest.mark.parametrize(
        "iou_threshold",
        [
            pytest.param(-0.1, id="negative"),
            pytest.param(1.1, id="greater-than-one"),
            pytest.param(float("nan"), id="nan"),
        ],
    )
    def test_invalid_iou_threshold_raises_value_error(
        self, iou_threshold: float
    ) -> None:
        """Reject thresholds outside the valid IoU domain before matching."""
        empty = Detections(xyxy=np.empty((0, 4), dtype=np.float32))

        with pytest.raises(ValueError, match="closed range from 0 to 1"):
            match_detections(empty, empty, iou_threshold=iou_threshold)

    def test_class_agnostic_matching_allows_missing_class_id(self) -> None:
        """Class-agnostic matching permits detections without class IDs."""
        a = Detections(xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32))
        b = Detections(xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32))
        matched_pairs, _, _ = match_detections(a, b, class_agnostic=True)
        assert matched_pairs.tolist() == [[0, 0]]

    @pytest.mark.parametrize(
        ("detections_a", "detections_b"),
        [
            pytest.param(
                Detections(xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32)),
                Detections(
                    xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                id="first-collection-missing-class-id",
            ),
            pytest.param(
                Detections(
                    xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32),
                    class_id=np.array([0]),
                ),
                Detections(xyxy=np.array([[10, 10, 50, 50]], dtype=np.float32)),
                id="second-collection-missing-class-id",
            ),
            # Empty detections without class IDs are rejected as well.
            pytest.param(
                Detections(xyxy=np.empty((0, 4), dtype=np.float32)),
                Detections(
                    xyxy=np.empty((0, 4), dtype=np.float32),
                    class_id=np.empty(0, dtype=np.int32),
                ),
                id="empty-first-collection-missing-class-id",
            ),
        ],
    )
    def test_class_aware_matching_requires_class_ids(
        self, detections_a: Detections, detections_b: Detections
    ) -> None:
        """Class-aware matching rejects an input that lacks class IDs."""
        with pytest.raises(ValueError, match="class_id"):
            match_detections(detections_a, detections_b)

    def test_match_detection_batch_multi_threshold_greedy_assignment(self) -> None:
        """Pre-sorted multi-threshold matching assigns each target at most once."""
        predictions_classes = np.array([0, 0, 0], dtype=np.int32)
        target_classes = np.array([0, 0], dtype=np.int32)
        # Shape (num_targets=2, num_predictions=3)
        iou = np.array(
            [
                [0.9, 0.85, 0.4],
                [0.6, 0.7, 0.3],
            ],
            dtype=np.float32,
        )
        thresholds = np.array([0.5, 0.75, 0.95], dtype=np.float32)

        matches, target_indices = _match_detection_batch_with_target_indices(
            predictions_classes=predictions_classes,
            target_classes=target_classes,
            iou=iou,
            iou_thresholds=thresholds,
        )

        expected_matches = np.array(
            [
                [True, True, False],
                [True, False, False],
                [False, False, False],
            ]
        )
        expected_targets = np.array(
            [
                [0, 0, -1],
                [1, -1, -1],
                [-1, -1, -1],
            ],
            dtype=np.int32,
        )
        np.testing.assert_array_equal(matches, expected_matches)
        np.testing.assert_array_equal(target_indices, expected_targets)
