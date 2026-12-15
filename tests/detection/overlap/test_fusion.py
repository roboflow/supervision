"""Verify the one-against-many overlap used by Weighted Box Fusion."""

from __future__ import annotations

import tracemalloc
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.overlap import _fusion
from supervision.detection.overlap._fusion import (
    _box_overlap_one_to_many,
    _box_weighted_fusion_clusters,
    _oriented_box_weighted_fusion_clusters,
)
from supervision.detection.overlap._mask_fusion import _mask_weighted_fusion_clusters
from supervision.detection.overlap.iou import OverlapMetric, _box_overlap_float64
from supervision.detection.shapes.compact_mask import CompactMask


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
            pytest.param((0.0, 0.0, 10.0, 10.0), id="identical-to-row"),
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

    def test_empty_boxes_give_empty_result(self) -> None:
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

    def test_rejects_unsupported_metric(self) -> None:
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

    def test_uniform_weights_give_exact_mean_box(self) -> None:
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

    def test_all_zero_cluster_averages_its_boxes_equally(self) -> None:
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

    def test_rejected_visit_does_not_refresh_cluster(self) -> None:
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

    def test_rejected_visits_exhaust_cache_budget(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated rejections fall back to plain matching once the budget is spent."""
        monkeypatch.setattr(_fusion, "_SEEDED_SHORTCUT_CALL_PAIRS", 400)
        rows = np.arange(4096, dtype=np.intp)
        labels = np.full(len(rows), -1, dtype=np.int64)
        eligible: np.ndarray = rows % 2 == 0
        suffix_sizes: list[int] = []

        def can_join(cluster: int, start: int) -> np.ndarray:
            """Record cache comparisons and return eligibility for the suffix."""
            suffix_sizes.append(len(rows) - start)
            return eligible[start:]

        visits = list(_fusion._rows_with_open_cluster(rows, 1, can_join, labels))

        # Cached visit c reaches row 2c - 2 and leaves the credit
        # 4096 * 401 // 4 + 401 * (c - 1) - sum(4497 - 2k for k in 1..c), that is
        # c**2 - 4095c + 410223. It first turns negative at c = 103, after row 204,
        # so the cache skips odd rows up to there and plain matching resumes at 205.
        np.testing.assert_array_equal(
            visits, np.concatenate((rows[:205:2], rows[205:]))
        )
        assert suffix_sizes == [len(rows)]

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

    def test_table_above_size_limit_matches_every_row(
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


class TestMatchingInPythonFloats:
    """Comparing few clusters in Python floats picks what the NumPy call picks."""

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((0.0, 0.0, 10.0, 10.0), id="tie-between-identical-clusters"),
            pytest.param((10.0, 0.0, 20.0, 10.0), id="touching-edge"),
            pytest.param((100.0, 100.0, 110.0, 110.0), id="disjoint"),
            pytest.param((5.0, 5.0, 5.0, 5.0), id="zero-area-point"),
            pytest.param((0.0, 0.0, 1e200, 1e200), id="overflowing-area"),
        ],
    )
    @pytest.mark.parametrize("iou_threshold", [0.0, 0.5, 1.0])
    @pytest.mark.parametrize(
        "eligible",
        [
            pytest.param(None, id="all-eligible"),
            pytest.param((False, True, True, True), id="first-full"),
            pytest.param((False, False, False, False), id="none-eligible"),
        ],
    )
    def test_picks_the_same_cluster_on_edge_cases(
        self,
        monkeypatch: pytest.MonkeyPatch,
        box: tuple[float, float, float, float],
        iou_threshold: float,
        eligible: tuple[bool, ...] | None,
    ) -> None:
        """Ties, empty intersections, overflow and full clusters give the same pick."""
        clusters = np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [0.0, 0.0, 10.0, 10.0],
                [5.0, 5.0, 5.0, 5.0],
                [0.0, 0.0, 1e200, 1e200],
            ]
        )
        candidate = np.array(box)
        allowed = None if eligible is None else np.array(eligible)

        picks = []
        for max_clusters in (0, len(clusters)):
            monkeypatch.setattr(_fusion, "_SCALAR_MATCH_MAX_CLUSTERS", max_clusters)
            with np.errstate(over="ignore", invalid="ignore"):
                picks.append(
                    _fusion._best_matching_cluster(
                        clusters, candidate, iou_threshold, OverlapMetric.IOU, allowed
                    )
                )

        assert picks[0] == picks[1]

    @pytest.mark.parametrize("box_weights", ["confidence", "uniform"])
    @pytest.mark.parametrize("seed", range(6))
    def test_fuses_the_same_as_the_numpy_call(
        self, monkeypatch: pytest.MonkeyPatch, box_weights: str, seed: int
    ) -> None:
        """Clusters, boxes and scores are bit-identical whichever way boxes match."""
        rng = np.random.default_rng(seed)
        objects = rng.uniform(0, 200, (12, 2))
        corners = objects[rng.integers(0, 12, 240)] + rng.normal(0, 2, (240, 2))
        boxes = np.hstack([corners, corners + rng.uniform(25, 35, (240, 2))])
        scores = rng.uniform(0, 1, 240)
        sources = rng.integers(0, 8, 240)

        results = []
        for max_clusters in (0, len(boxes)):
            monkeypatch.setattr(_fusion, "_SCALAR_MATCH_MAX_CLUSTERS", max_clusters)
            results.append(
                _box_weighted_fusion_clusters(
                    boxes,
                    scores,
                    None,
                    0.5,
                    OverlapMetric.IOU,
                    num_models=8,
                    sources=sources,
                    box_weights=box_weights,  # type: ignore[arg-type]
                )
            )

        for numpy_result, float_result in zip(*results):
            np.testing.assert_array_equal(float_result, numpy_result)


class TestSeedlessClasses:
    """A class in which no row may seed is left out without being fused."""

    def test_kernel_runs_only_for_classes_with_a_seed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Classes without a seed never reach the single-class kernel."""
        kernel = _fusion._fuse_single_class_boxes
        class_sizes: list[int] = []

        def record(boxes: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            """Note the size of every class that is fused."""
            class_sizes.append(len(boxes))
            return kernel(boxes, *args, **kwargs)

        monkeypatch.setattr(_fusion, "_fuse_single_class_boxes", record)
        categories = np.array([0, 1, 1, 2, 2, 2])
        can_seed = np.array([False, True, False, False, False, False])

        _, _, labels = _box_weighted_fusion_clusters(
            _random_boxes(6, seed=0),
            np.linspace(0.9, 0.4, 6),
            categories,
            0.5,
            OverlapMetric.IOU,
            can_seed=can_seed,
        )

        assert class_sizes == [2]
        assert labels[[0, 3, 4, 5]].tolist() == [-1, -1, -1, -1]

    @pytest.mark.parametrize(
        ("geometry_shape", "expected_shape"),
        [
            pytest.param((2,), (0, 4), id="mask-row-ids"),
            pytest.param((2, 4), (0, 4), id="boxes"),
            pytest.param((2, 4, 2), (0, 4, 2), id="oriented-boxes"),
        ],
    )
    def test_all_seedless_classes_skip_kernel(
        self, geometry_shape: tuple[int, ...], expected_shape: tuple[int, ...]
    ) -> None:
        """All-false seeds return empty outputs without calling the class kernel."""

        def unexpected_kernel(*args: Any, **kwargs: Any) -> Any:
            """Fail if the driver invokes the class kernel."""
            raise AssertionError("seedless class kernel was called")

        geometry, scores, labels, order = _fusion._fuse_by_class(
            np.zeros(geometry_shape),
            np.array([0.9, 0.8]),
            np.array([0, 1]),
            0.5,
            OverlapMetric.IOU,
            None,
            np.float32,
            np.float64,
            None,
            "confidence",
            unexpected_kernel,
            can_seed=np.array([False, False]),
        )

        assert geometry.shape == expected_shape
        assert geometry.dtype == np.float64
        assert scores.shape == (0,)
        assert scores.dtype == np.float32
        np.testing.assert_array_equal(labels, [-1, -1])
        assert order.shape == (0,)

    def test_seedless_masks_return_empty_boxes_and_masks(self) -> None:
        """All-false mask seeds return empty boxes and leave every row out."""
        boxes, scores, labels, masks = _mask_weighted_fusion_clusters(
            np.array([[0.0, 0.0, 2.0, 2.0], [1.0, 1.0, 3.0, 3.0]]),
            np.array([0.9, 0.8]),
            np.array([0, 1]),
            0.5,
            OverlapMetric.IOU,
            np.ones((2, 4, 4), dtype=bool),
            can_seed=np.array([False, False]),
        )

        assert boxes.shape == (0, 4)
        assert scores.shape == (0,)
        np.testing.assert_array_equal(labels, [-1, -1])
        assert masks == []

    @pytest.mark.parametrize("geometry", ["boxes", "oriented"])
    @pytest.mark.parametrize(
        "seeded_class",
        [
            pytest.param(None, id="no-class-seeded"),
            pytest.param(1, id="middle-class-seeded"),
        ],
    )
    def test_equals_fusing_only_the_seeded_classes(
        self, geometry: str, seeded_class: int | None
    ) -> None:
        """Seedless classes are left out and change nothing in the others."""
        boxes = np.tile([[0.0, 0.0, 10.0, 10.0]], (9, 1))
        scores = np.linspace(0.9, 0.1, 9)
        categories = np.repeat([0, 1, 2], 3)
        can_seed = categories == seeded_class
        kernel: Any = _box_weighted_fusion_clusters
        if geometry == "oriented":
            boxes = boxes[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]
            kernel = _oriented_box_weighted_fusion_clusters
        kept = np.flatnonzero(can_seed)

        fused, fused_scores, labels = kernel(
            boxes, scores, categories, 0.5, OverlapMetric.IOU, can_seed=can_seed
        )
        expected = kernel(
            boxes[kept], scores[kept], categories[kept], 0.5, OverlapMetric.IOU
        )

        assert fused.shape == (len(expected[1]), *boxes.shape[1:])
        np.testing.assert_array_equal(fused, expected[0])
        np.testing.assert_array_equal(fused_scores, expected[1])
        np.testing.assert_array_equal(labels[kept], expected[2])
        assert np.all(labels[~can_seed] == -1)


class TestRowsLeftOutOfOtherPaths:
    """Rows left out stay out of the special arithmetic paths."""

    def test_huge_integer_oriented_corners_keep_last_cluster(self) -> None:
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


def _disjoint_grid_detections(count: int, geometry: str) -> Detections:
    """Build `count` disjoint 2x2 detections of one class on a 64-column grid."""
    rows = np.arange(count)
    offsets = np.column_stack((rows % 64, rows // 64)).astype(np.int32) * 3
    xyxy = np.column_stack((offsets, offsets + 2)).astype(np.float64)
    detections = Detections(
        xyxy=xyxy,
        confidence=np.linspace(0.9, 0.1, count),
        class_id=np.zeros(count, dtype=int),
    )
    if geometry == "oriented":
        corners = xyxy[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(count, 4, 2)
        detections.payload[ORIENTED_BOX_COORDINATES] = corners
    if geometry == "mask":
        detections.mask = CompactMask(
            [np.array([0, 4], dtype=np.int32)] * count,
            np.full((count, 2), 2, dtype=np.int32),
            offsets,
            (192, 192),
        )
    return detections


def _traced_fusion(
    detections: Detections, sources: np.ndarray, **options: Any
) -> tuple[Detections, int]:
    """Fuse `detections` by `sources`; return the result and its peak traced bytes."""
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        baseline, _ = tracemalloc.get_traced_memory()
        result = detections.with_fusion(sources=sources, **options)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()
    return result, peak - baseline


@pytest.mark.parametrize("geometry", ["box", "oriented", "mask"])
@pytest.mark.parametrize(
    "source_count",
    [pytest.param(4000, id="distinct"), pytest.param(3999, id="repeated")],
)
def test_one_seed_fusion_keeps_membership_table_small(
    geometry: str, source_count: int
) -> None:
    """Many sources and one seedable row use little memory and keep one cluster."""
    count = 4000
    rows = np.arange(count)
    detections = _disjoint_grid_detections(count, geometry)

    expected = detections[:1]
    assert isinstance(expected, Detections)

    result, peak = _traced_fusion(
        detections, rows % source_count, num_models=source_count, can_seed=rows == 0
    )

    assert peak < 8 * 2**20
    np.testing.assert_allclose(result.xyxy, expected.xyxy)
    # Each geometry keeps its own payload for the single cluster, not only a box.
    np.testing.assert_equal(
        None if result.mask is None else np.asarray(result.mask),
        None if expected.mask is None else np.asarray(expected.mask),
    )
    np.testing.assert_equal(
        result.payload.get(ORIENTED_BOX_COORDINATES),
        expected.payload.get(ORIENTED_BOX_COORDINATES),
    )


@pytest.mark.parametrize("geometry", ["box", "oriented", "mask"])
def test_one_repeated_source_keeps_membership_linear(geometry: str) -> None:
    """One repeated source among seedable rows adds no clusters-by-sources table."""
    count = 2000
    detections = _disjoint_grid_detections(count, geometry)
    distinct = np.arange(count)
    repeated = distinct.copy()
    repeated[1] = 0

    distinct_result, distinct_peak = _traced_fusion(
        detections, distinct, num_models=count
    )
    repeated_result, repeated_peak = _traced_fusion(
        detections, repeated, num_models=count
    )

    # A boolean table of every cluster by every source took count * (count - 1)
    # bytes, 4 MB here; the extra bookkeeping of one repeated source stays small.
    assert repeated_peak - distinct_peak < 2**20
    np.testing.assert_array_equal(repeated_result.xyxy, distinct_result.xyxy)
