"""Cover confusion-matrix column extraction and formula validation."""

import re
from collections.abc import Callable
from math import prod

import numpy as np
import numpy.typing as npt
import pytest

from supervision.metrics._confusion_matrix_metric import _split_confusion_matrix
from supervision.metrics.f1_score import F1Score
from supervision.metrics.mean_average_recall import MeanAverageRecall
from supervision.metrics.precision import Precision
from supervision.metrics.recall import Recall


class TestSplitConfusionMatrix:
    """Check that triplets split into views of the original counts."""

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((3,), id="single-triplet"),
            pytest.param((2, 3), id="classes"),
            pytest.param((2, 4, 3), id="thresholds-and-classes"),
        ],
    )
    def test_returns_views_in_count_order(self, shape: tuple[int, ...]) -> None:
        """Each count view contains the corresponding column of every triplet."""
        confusion_matrix = np.arange(prod(shape), dtype=np.float64).reshape(shape)

        true_positives, false_positives, false_negatives = _split_confusion_matrix(
            confusion_matrix
        )

        assert (true_positives.shape, false_positives.shape, false_negatives.shape) == (
            shape[:-1],
            shape[:-1],
            shape[:-1],
        )
        np.testing.assert_array_equal(true_positives, confusion_matrix[..., 0])
        np.testing.assert_array_equal(false_positives, confusion_matrix[..., 1])
        np.testing.assert_array_equal(false_negatives, confusion_matrix[..., 2])
        assert np.shares_memory(true_positives, confusion_matrix)
        assert np.shares_memory(false_positives, confusion_matrix)
        assert np.shares_memory(false_negatives, confusion_matrix)


class TestConfusionMatrixValidation:
    """Pin the shape errors raised by the metric formulas."""

    @pytest.mark.parametrize(
        "compute_score",
        [
            pytest.param(Precision._compute_precision, id="precision"),
            pytest.param(Recall._compute_recall, id="recall"),
            pytest.param(F1Score._compute_f1, id="f1"),
            pytest.param(MeanAverageRecall._compute_recall, id="mean-average-recall"),
        ],
    )
    @pytest.mark.parametrize(
        ("shape", "error_type", "message"),
        [
            pytest.param(
                (2, 4),
                ValueError,
                "Confusion matrix must have shape (..., 3), got (2, 4)",
                id="four-columns",
            ),
            pytest.param((), IndexError, "tuple index out of range", id="no-last-axis"),
        ],
    )
    def test_rejects_malformed_input(
        self,
        compute_score: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
        shape: tuple[int, ...],
        error_type: type[Exception],
        message: str,
    ) -> None:
        """Malformed confusion matrices raise the existing shape errors."""
        confusion_matrix = np.zeros(shape, dtype=np.float64)

        with pytest.raises(error_type, match=rf"\A{re.escape(message)}\Z"):
            compute_score(confusion_matrix)
