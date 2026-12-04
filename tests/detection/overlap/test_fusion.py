"""Verify the one-against-many overlap used by Weighted Box Fusion."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from supervision.detection.overlap import _fusion
from supervision.detection.overlap._fusion import (
    _box_overlap_one_to_many,
    _box_weighted_fusion_clusters,
    _oriented_box_weighted_fusion_clusters,
)
from supervision.detection.overlap.iou import OverlapMetric, _box_overlap_float64


def _random_boxes(count: int, seed: int) -> np.ndarray:
    """Random float64 `[x1, y1, x2, y2]` boxes with positive size."""
    rng = np.random.default_rng(seed)
    corners = rng.uniform(0, 500, (count, 2))
    sizes = rng.uniform(1, 150, (count, 2))
    return np.concatenate([corners, corners + sizes], axis=1)


class TestBoxOverlapOneToMany:
    """The fast path returns exactly what the general overlap function returns."""

    @pytest.mark.parametrize("overlap_metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize("count", [1, 7, 120])
    def test_equals_general_function_bit_for_bit(
        self, overlap_metric: OverlapMetric, count: int
    ) -> None:
        """Random boxes give identical float64 overlaps, with no tolerance."""
        boxes = _random_boxes(count, seed=count)
        box = _random_boxes(1, seed=100 + count)[0]
        expected = _box_overlap_float64(boxes, box[np.newaxis, :], overlap_metric)[:, 0]

        result = _box_overlap_one_to_many(boxes, box, overlap_metric)

        assert np.array_equal(result, expected)
        assert result.dtype == np.float64

    @pytest.mark.parametrize("overlap_metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((0.0, 0.0, 10.0, 10.0), id="identical-to-a-row"),
            pytest.param((10.0, 0.0, 20.0, 10.0), id="touching-edge"),
            pytest.param((100.0, 100.0, 110.0, 110.0), id="disjoint"),
            pytest.param((2.0, 2.0, 4.0, 4.0), id="contained"),
            pytest.param((5.0, 5.0, 5.0, 5.0), id="zero-area-point"),
            pytest.param((5.0, 0.0, 5.0, 10.0), id="zero-width-line"),
            pytest.param((-3.5, -3.5, 6.25, 6.25), id="negative-and-fractional"),
        ],
    )
    def test_equals_general_function_on_edge_cases(
        self, box: tuple[float, float, float, float], overlap_metric: OverlapMetric
    ) -> None:
        """Ties, touching edges, containment and zero-area boxes match exactly."""
        boxes = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 5.0, 5.0, 5.0],
                [5.0, 0.0, 5.0, 10.0],
                [1e9, 1e9, 1e9 + 3.0, 1e9 + 7.0],
            ]
        )
        candidate = np.array(box, dtype=np.float64)
        expected = _box_overlap_float64(
            boxes, candidate[np.newaxis, :], overlap_metric
        )[:, 0]

        result = _box_overlap_one_to_many(boxes, candidate, overlap_metric)

        assert np.array_equal(result, expected)

    def test_zero_area_pair_has_zero_overlap(self) -> None:
        """A normalising area of zero gives overlap zero, not NaN."""
        boxes = np.array([[5.0, 5.0, 5.0, 5.0]])
        box = np.array([5.0, 5.0, 5.0, 5.0])

        result = _box_overlap_one_to_many(boxes, box, OverlapMetric.IOU)

        assert result.tolist() == [0.0]

    def test_empty_boxes_give_an_empty_result(self) -> None:
        """No boxes to compare with gives an empty overlap array."""
        boxes = np.empty((0, 4), dtype=np.float64)
        box = np.array([0.0, 0.0, 1.0, 1.0])

        result = _box_overlap_one_to_many(boxes, box, OverlapMetric.IOU)

        assert result.shape == (0,)

    def test_empty_boxes_with_large_candidate_do_not_overflow(self) -> None:
        """An empty comparison avoids arithmetic on a large candidate."""
        boxes = np.empty((0, 4), dtype=np.float64)
        box = np.array([0.0, 0.0, 1e200, 1e200])

        with np.errstate(over="raise"):
            result = _box_overlap_one_to_many(boxes, box, OverlapMetric.IOU)

        assert result.shape == (0,)

    def test_empty_boxes_reject_unsupported_metric_without_overflow(self) -> None:
        """An invalid metric is rejected before arithmetic on an empty comparison."""
        boxes = np.empty((0, 4), dtype=np.float64)
        box = np.array([0.0, 0.0, 1e200, 1e200])

        with (
            np.errstate(over="raise"),
            pytest.raises(ValueError, match="not supported"),
        ):
            _box_overlap_one_to_many(boxes, box, "giou")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("overlap_metric", "expected"),
        [
            pytest.param(OverlapMetric.IOU, 8 / 29, id="iou"),
            pytest.param(OverlapMetric.IOS, 0.5, id="ios"),
        ],
    )
    def test_large_origin_partial_overlap(
        self, overlap_metric: OverlapMetric, expected: float
    ) -> None:
        """Partially overlapping boxes at a large origin preserve their overlap."""
        boxes = np.array([[1e9, 1e9, 1e9 + 3, 1e9 + 7]])
        box = np.array([1e9 + 1, 1e9 + 2, 1e9 + 5, 1e9 + 6])
        reference = _box_overlap_float64(boxes, box[np.newaxis, :], overlap_metric)[
            :, 0
        ]

        result = _box_overlap_one_to_many(boxes, box, overlap_metric)

        assert result.tolist() == [expected]
        assert np.array_equal(result, reference)

    def test_does_not_modify_its_inputs(self) -> None:
        """The in-place arithmetic works on temporaries, never on the caller's boxes."""
        boxes = _random_boxes(10, seed=3)
        box = _random_boxes(1, seed=4)[0]
        boxes_before, box_before = boxes.copy(), box.copy()

        _box_overlap_one_to_many(boxes, box, OverlapMetric.IOU)

        assert np.array_equal(boxes, boxes_before)
        assert np.array_equal(box, box_before)

    def test_rejects_an_unsupported_metric(self) -> None:
        """Any metric other than IOU or IOS raises, as the general function does."""
        boxes = _random_boxes(2, seed=5)
        box = _random_boxes(1, seed=6)[0]

        with pytest.raises(ValueError, match="not supported"):
            _box_overlap_one_to_many(boxes, box, "giou")  # type: ignore[arg-type]


def _exact_mean(values: list[float]) -> float:
    """Mean of floats computed in exact arithmetic, rounded once."""
    return float(sum(Fraction(value) for value in values) / len(values))


class TestExactArithmeticPath:
    """Coordinates near the float64 limit take the exact path and stay finite."""

    @staticmethod
    def _huge_pair() -> np.ndarray:
        """Two overlapping boxes near 6e307 whose areas are still finite."""
        base = 6e307
        step = float(np.spacing(base))
        return np.array(
            [
                [base, 0.0, base + 8 * step, 100.0],
                [base + step, 0.0, base + 9 * step, 100.0],
            ]
        )

    def test_uniform_weights_give_the_exact_mean_box(self) -> None:
        """Uniform members average with equal weight, without overflowing."""
        boxes = self._huge_pair()

        fused, _, labels = _box_weighted_fusion_clusters(
            boxes,
            np.array([0.9, 0.8]),
            None,
            0.5,
            OverlapMetric.IOU,
            box_weights="uniform",
        )

        assert labels.tolist() == [0, 0]
        expected = [_exact_mean(boxes[:, column].tolist()) for column in range(4)]
        assert fused[0].tolist() == expected

    def test_an_all_zero_cluster_averages_its_boxes_equally(self) -> None:
        """Confidence weights of zero fall back to the plain exact mean."""
        boxes = self._huge_pair()

        fused, scores, labels = _box_weighted_fusion_clusters(
            boxes, np.array([0.0, 0.0]), None, 0.5, OverlapMetric.IOU
        )

        assert labels.tolist() == [0, 0]
        assert scores.tolist() == [0.0]
        expected = [_exact_mean(boxes[:, column].tolist()) for column in range(4)]
        assert fused[0].tolist() == expected


def test_source_weights_without_num_models_raises() -> None:
    """One weight per source needs the number of sources."""
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])

    with pytest.raises(ValueError, match="requires num_models"):
        _box_weighted_fusion_clusters(
            boxes,
            np.array([0.9, 0.8]),
            None,
            0.5,
            OverlapMetric.IOU,
            sources=np.array([0, 1]),
            source_weights=[1.0, 2.0],
        )


class TestSeededShortcut:
    """Skipping late rows that can join nothing changes no result."""

    def test_rejected_visit_does_not_refresh_a_cluster(self) -> None:
        """A yielded row can be rejected without invalidating later eligibility."""
        rows = np.arange(2, dtype=np.intp)
        labels = np.full(2, -1, dtype=np.int64)
        calls: list[int] = []

        def can_join(cluster: int, start: int) -> np.ndarray:
            """Record each refreshed cluster and keep all rows eligible."""
            calls.append(cluster)
            return np.ones(len(rows) - start, dtype=bool)

        visits = list(_fusion._rows_with_open_cluster(rows, 1, can_join, labels))

        assert visits == [0, 1]
        assert calls == [0]

    def test_sparse_tail_yields_only_the_rows_that_join(self) -> None:
        """Many joins in one cluster never force a visit to a row that cannot join."""
        rows = np.arange(4096, dtype=np.intp)
        labels = np.full(len(rows), -1, dtype=np.int64)
        eligible: np.ndarray = rows % 10 == 5

        def can_join(cluster: int, start: int) -> np.ndarray:
            """Keep every tenth row eligible."""
            return eligible[start:]

        visits = []
        for row in _fusion._rows_with_open_cluster(rows, 1, can_join, labels):
            labels[row] = 0
            visits.append(row)

        np.testing.assert_array_equal(visits, rows[eligible])

    def test_matching_tail_bounds_eligibility_work(self) -> None:
        """A tail in which every row joins stops refreshing within a linear bound."""
        rows = np.arange(4096, dtype=np.intp)
        labels = np.zeros(len(rows), dtype=np.int64)
        suffix_sizes: list[int] = []

        def can_join(cluster: int, start: int) -> np.ndarray:
            """Record the number of row comparisons in each cache refresh."""
            size = len(rows) - start
            suffix_sizes.append(size)
            return np.ones(size, dtype=bool)

        visits = list(_fusion._rows_with_open_cluster(rows, 1, can_join, labels))

        np.testing.assert_array_equal(visits, rows)
        allowance = len(rows) * (_fusion._SEEDED_SHORTCUT_CALL_PAIRS + 1) // 4
        assert sum(suffix_sizes) <= len(rows) + allowance

    @pytest.mark.parametrize("overlap_metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize(
        "variant",
        [
            pytest.param("plain", id="plain"),
            pytest.param("sources", id="sources"),
            pytest.param("source-weights", id="source-weights"),
            pytest.param("tiny-scores", id="exact-arithmetic"),
        ],
    )
    @pytest.mark.parametrize("seed", range(8))
    def test_equals_matching_every_row(
        self,
        monkeypatch: pytest.MonkeyPatch,
        overlap_metric: OverlapMetric,
        variant: str,
        seed: int,
    ) -> None:
        """The same clusters, boxes and scores as when no row is ever skipped."""
        rng = np.random.default_rng(seed)
        objects = rng.uniform(0, 100, (4, 2))
        corners = objects[rng.integers(0, 4, 160)] + rng.normal(0, 4, (160, 2))
        boxes = np.hstack([corners, corners + rng.uniform(15, 25, (160, 2))])
        scores = np.round(rng.uniform(0, 1, 160), 2)
        if variant == "tiny-scores":
            scores[::7] = 5e-324
        sources = rng.integers(0, 8, 160)
        options: dict[str, Any] = {}
        if variant != "plain":
            options = {"sources": sources, "num_models": 8}
        if variant == "source-weights":
            options["source_weights"] = rng.uniform(0.5, 2.0, 8)
        # Half of the masks are a score threshold, half pick rows at random.
        can_seed = scores > 0.8 if seed % 2 else rng.uniform(0, 1, 160) < 0.05

        results = []
        for rows_per_cluster in (0, 10**9):
            monkeypatch.setattr(
                _fusion, "_SEEDED_SHORTCUT_MIN_ROWS_PER_CLUSTER", rows_per_cluster
            )
            results.append(
                _box_weighted_fusion_clusters(
                    boxes,
                    scores,
                    None,
                    0.5,
                    overlap_metric,
                    can_seed=can_seed,
                    **options,
                )
            )

        for shortcut, every_row in zip(*results):
            np.testing.assert_array_equal(shortcut, every_row)
        assert np.any(results[0][2] < 0)

    def test_a_table_above_the_size_limit_matches_every_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Beyond the allocation limit the rows are matched one by one."""
        boxes = _random_boxes(200, seed=3)
        scores = np.linspace(1.0, 0.0, 200)
        can_seed = scores > 0.9
        expected = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.3, OverlapMetric.IOU, can_seed=can_seed
        )
        monkeypatch.setattr(_fusion, "_SEEDED_SHORTCUT_MAX_CELLS", 0)

        result = _box_weighted_fusion_clusters(
            boxes, scores, None, 0.3, OverlapMetric.IOU, can_seed=can_seed
        )

        for first, second in zip(expected, result):
            np.testing.assert_array_equal(first, second)

    @pytest.mark.parametrize("seed", range(6))
    def test_equals_matching_every_row_for_uniform_class_aware_views(
        self, monkeypatch: pytest.MonkeyPatch, seed: int
    ) -> None:
        """Eight views, several classes, uniform boxes and a strict threshold."""
        rng = np.random.default_rng(seed)
        objects = rng.uniform(0, 200, (6, 2))
        corners = objects[rng.integers(0, 6, 480)] + rng.normal(0, 1.5, (480, 2))
        boxes = np.hstack([corners, corners + 30])
        scores = rng.uniform(0, 1, 480)
        categories = rng.integers(0, 3, 480)
        sources = np.repeat(np.arange(8), 60)

        results = []
        for rows_per_cluster in (0, 10**9):
            monkeypatch.setattr(
                _fusion, "_SEEDED_SHORTCUT_MIN_ROWS_PER_CLUSTER", rows_per_cluster
            )
            results.append(
                _box_weighted_fusion_clusters(
                    boxes,
                    scores,
                    categories,
                    0.6,
                    OverlapMetric.IOU,
                    num_models=8,
                    sources=sources,
                    box_weights="uniform",
                    can_seed=scores > 0.9,
                )
            )

        for shortcut, every_row in zip(*results):
            np.testing.assert_array_equal(shortcut, every_row)
        assert np.any(results[0][2] < 0)


class TestRowsLeftOutOfOtherPaths:
    """Rows left out stay out of the special arithmetic paths."""

    def test_huge_integer_oriented_corners_keep_the_last_cluster(self) -> None:
        """A left-out row does not overwrite a single-box cluster near `2**60`."""
        square = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.int64) * 1024
        far = np.int64(2**60)
        corners = np.stack(
            [far + square, far + square + 10**6, far + square + 2 * 10**6]
        )
        scores = np.array([0.9, 0.8, 0.3])
        can_seed = np.array([True, True, False])

        fused, fused_scores, labels = _oriented_box_weighted_fusion_clusters(
            corners, scores, None, 0.5, OverlapMetric.IOU, can_seed=can_seed
        )

        np.testing.assert_array_equal(fused, corners[:2].astype(np.float64))
        np.testing.assert_array_equal(fused_scores, [0.9, 0.8])
        assert labels.tolist() == [0, 1, -1]

    def test_exact_weighted_scores_count_members_only(self) -> None:
        """With a subnormal score, the exact weighted sum skips the row left out."""
        boxes = np.array(
            [[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10], [50, 50, 60, 60]],
            dtype=np.float64,
        )
        scores = np.array([0.9, 0.8, 5e-324, 0.3])
        options: dict[str, Any] = {"num_models": 2, "source_weights": [1.0, 0.5]}
        sources = np.array([0, 0, 1, 1])

        result = _box_weighted_fusion_clusters(
            boxes,
            scores,
            None,
            0.5,
            OverlapMetric.IOU,
            sources=sources,
            can_seed=np.array([True, True, False, False]),
            **options,
        )
        expected = _box_weighted_fusion_clusters(
            boxes[:3],
            scores[:3],
            None,
            0.5,
            OverlapMetric.IOU,
            sources=sources[:3],
            can_seed=np.array([True, True, False]),
            **options,
        )

        np.testing.assert_array_equal(result[0], expected[0])
        np.testing.assert_array_equal(result[1], expected[1])
        assert result[2].tolist() == [*expected[2].tolist(), -1]
