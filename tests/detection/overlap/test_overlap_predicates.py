"""Pin the threshold boundaries of the detection overlap predicates."""

import numpy as np
import pytest

from supervision.detection.overlap.iou import (
    _is_mergeable_overlap,
    _is_suppressing_overlap,
)


class TestOverlapPredicates:
    """Cover overlap decisions at and around the threshold."""

    @pytest.mark.parametrize(
        ("threshold", "expected"),
        [
            pytest.param(0.0, [False, True, True, True, True], id="positive-only"),
            pytest.param(0.5, [False, False, False, True, True], id="excludes-half"),
            pytest.param(1.0, [False, False, False, False, False], id="excludes-one"),
        ],
    )
    def test_suppression_requires_overlap_strictly_above_threshold(
        self, threshold: float, expected: list[bool]
    ) -> None:
        """Overlaps strictly above the threshold qualify for suppression."""
        overlaps = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

        result = _is_suppressing_overlap(overlaps, threshold)

        assert isinstance(result, np.ndarray)
        assert result.dtype == np.dtype(bool)
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("threshold", "expected"),
        [
            pytest.param(0.0, [False, True, True, True, True], id="positive-only"),
            pytest.param(0.5, [False, False, True, True, True], id="includes-half"),
            pytest.param(1.0, [False, False, False, False, True], id="includes-one"),
        ],
    )
    def test_merging_requires_positive_overlap_at_or_above_threshold(
        self, threshold: float, expected: list[bool]
    ) -> None:
        """Positive overlaps at the threshold qualify for merging."""
        overlaps = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

        result = _is_mergeable_overlap(overlaps, threshold)

        assert isinstance(result, np.ndarray)
        assert result.dtype == np.dtype(bool)
        np.testing.assert_array_equal(result, expected)
