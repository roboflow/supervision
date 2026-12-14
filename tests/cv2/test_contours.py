"""Tests for private contour fallbacks."""

from __future__ import annotations

import importlib
from collections.abc import Sequence

import numpy as np
import pytest

from supervision import _cv2
from supervision._cv2 import _contours
from supervision._cv2._components import (
    _connected_components,
    _connected_components_with_stats,
)
from supervision._cv2._contours import _find_contours
from supervision._cv2._drawing import _fill_poly
from supervision._cv2.constants import _CHAIN_APPROX_SIMPLE, _RETR_TREE
from supervision.detection.overlap.iou import oriented_box_iou_batch
from supervision.detection.shapes.converters import mask_to_polygons, polygon_to_mask
from supervision.detection.shapes.masks import (
    _within_edge_distance,
    contains_multiple_segments,
    filter_segments_by_distance,
)

try:
    cv2 = importlib.import_module("cv2")
except (ImportError, OSError):
    pytest.skip(
        "OpenCV is required as the reference implementation for this test module",
        allow_module_level=True,
    )


@pytest.mark.parametrize(
    ("source", "expected_count"),
    [
        pytest.param(
            np.pad(np.ones((4, 4), dtype=np.uint8), 2),
            1,
            id="rectangle",
        ),
        pytest.param(
            np.pad(
                np.array(
                    [[1, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 1, 1, 1]],
                    dtype=np.uint8,
                ),
                2,
            ),
            2,
            id="nested-hole",
        ),
        pytest.param(
            np.indices((4, 4)).sum(axis=0).astype(np.uint8) % 2,
            3,
            id="checkerboard",
        ),
        pytest.param(np.zeros((4, 4), dtype=np.uint8), 0, id="empty"),
    ],
)
def test_find_contours_matches_opencv(source: np.ndarray, expected_count: int) -> None:
    """Match required contour vertices without constructing unused hierarchy."""
    actual_contours, actual_hierarchy = _find_contours(
        source, _RETR_TREE, _CHAIN_APPROX_SIMPLE
    )
    expected_contours, expected_hierarchy = cv2.findContours(
        source.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    assert len(actual_contours) == expected_count
    assert len(actual_contours) == len(expected_contours)
    actual_geometry = sorted(
        tuple(map(tuple, contour.reshape(-1, 2))) for contour in actual_contours
    )
    expected_geometry = sorted(
        tuple(map(tuple, contour.reshape(-1, 2))) for contour in expected_contours
    )
    assert actual_geometry == expected_geometry
    assert actual_hierarchy is None
    assert expected_hierarchy is None or len(expected_hierarchy) == 1


def test_facade_find_contours_returns_geometry_list() -> None:
    """Expose the same geometry-only list contract on the native backend."""
    source = np.pad(np.ones((4, 4), dtype=np.uint8), 2)

    contours = _cv2.find_contours(source)

    assert isinstance(contours, list)
    assert len(contours) == 1


def _contour_points(contours: list[np.ndarray]) -> list[list[list[int]]]:
    """Flatten contours to nested point lists that keep their order."""
    return [contour.reshape(-1, 2).tolist() for contour in contours]


class TestFindContoursMatchesOpenCVOrder:
    @pytest.mark.parametrize(
        "source",
        [
            pytest.param(np.pad(np.ones((1, 1), dtype=np.uint8), 1), id="single-pixel"),
            pytest.param(np.pad(np.ones((1, 2), dtype=np.uint8), 1), id="two-pixels"),
            pytest.param(
                np.pad(np.eye(2, dtype=np.uint8), 1), id="two-diagonal-pixels"
            ),
            pytest.param(np.array([[1, 0, 1, 0]], dtype=np.uint8), id="two-blobs"),
            pytest.param(np.ones((2, 1024), dtype=np.uint8), id="wide-filled"),
            pytest.param(
                np.tile([1, 0], 512).reshape(1, -1).astype(np.uint8),
                id="wide-fragmented",
            ),
            pytest.param(
                np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8),
                id="hole-touching-frame",
            ),
            pytest.param(
                np.pad(
                    np.array(
                        [
                            [1, 1, 1, 1, 1, 1, 1],
                            [1, 0, 0, 0, 0, 0, 1],
                            [1, 0, 1, 0, 1, 0, 1],
                            [1, 0, 0, 0, 0, 0, 1],
                            [1, 1, 1, 1, 1, 1, 1],
                        ],
                        dtype=np.uint8,
                    ),
                    1,
                ),
                id="two-islands-in-hole",
            ),
        ],
    )
    def test_matches_opencv_order_and_dtype(self, source: np.ndarray) -> None:
        """Return the same contours, order and int32 dtype as OpenCV."""
        expected, _ = cv2.findContours(
            source.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        actual, _ = _find_contours(source, _RETR_TREE, _CHAIN_APPROX_SIMPLE)

        assert _contour_points(actual) == _contour_points(expected)
        assert all(contour.dtype == np.int32 for contour in actual)

    def test_matches_opencv_order_on_seeded_masks(self) -> None:
        """Match OpenCV's tree order exactly on seeded random masks."""
        rng = np.random.default_rng(7)

        for _ in range(200):
            height, width = rng.integers(1, 24, 2)
            source = (rng.random((height, width)) < rng.uniform(0.1, 0.9)).astype(
                np.uint8
            )
            expected, _ = cv2.findContours(
                source.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
            )

            actual, _ = _find_contours(source, _RETR_TREE, _CHAIN_APPROX_SIMPLE)

            assert _contour_points(actual) == _contour_points(expected)
            assert all(contour.dtype == np.int32 for contour in actual)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(np.ones((2, 1024), dtype=np.uint8), id="filled"),
        pytest.param(
            np.tile([1, 0], 512).reshape(1, -1).astype(np.uint8), id="fragmented"
        ),
    ],
)
def test_wide_contour_row_scans_remain_linear(
    monkeypatch: pytest.MonkeyPatch, source: np.ndarray
) -> None:
    """Avoid repeatedly scanning wide contour rows as borders are traced."""
    flatnonzero = np.flatnonzero
    any_nonzero = np.any
    scanned_sizes: list[int] = []

    def record_scan(values: np.ndarray) -> np.ndarray:
        """Count elements examined while preserving the NumPy result."""
        scanned_sizes.append(values.size)
        return flatnonzero(values)

    def record_any(values: np.ndarray) -> np.bool_:
        """Count elements inspected by row and block emptiness checks."""
        scanned_sizes.append(values.size)
        return any_nonzero(values)

    def counting_range(*args: int) -> range:
        """Count iterations available to the fallback's Python loops."""
        indices = range(*args)
        scanned_sizes.append(len(indices))
        return indices

    def counting_any(values: Sequence[int]) -> bool:
        """Count elements available to Python emptiness checks."""
        scanned_sizes.append(len(values))
        return any(values)

    monkeypatch.setattr(np, "flatnonzero", record_scan)
    monkeypatch.setattr(np, "any", record_any)
    monkeypatch.setattr(_contours, "range", counting_range, raising=False)
    monkeypatch.setattr(_contours, "any", counting_any, raising=False)

    _find_contours(source, _RETR_TREE, _CHAIN_APPROX_SIMPLE)

    # Allow for border tracing and block checks while bounding total scan work.
    assert sum(scanned_sizes) <= 16 * source.size


def test_randomized_contours_preserve_opencv_geometry() -> None:
    """Preserve the OpenCV contour geometry set on seeded binary masks."""
    rng = np.random.default_rng(2026)

    for _ in range(100):
        source = (rng.random((16, 19)) < rng.uniform(0.1, 0.8)).astype(np.uint8)
        actual, _ = _find_contours(source, _RETR_TREE, _CHAIN_APPROX_SIMPLE)
        expected, _ = cv2.findContours(
            source.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
        )

        actual_geometry = sorted(
            tuple(map(tuple, contour.reshape(-1, 2))) for contour in actual
        )
        expected_geometry = sorted(
            tuple(map(tuple, contour.reshape(-1, 2))) for contour in expected
        )
        assert actual_geometry == expected_geometry


def test_within_edge_distance_matches_opencv_on_seeded_masks() -> None:
    """Match OpenCV's exact L2 distance transform, not its 3x3 approximation."""
    rng = np.random.default_rng(20260717)

    for _ in range(100):
        shape = (int(rng.integers(2, 40)), int(rng.integers(2, 40)))
        main_mask = rng.random(shape) < 0.15
        if not np.any(main_mask):
            main_mask[0, 0] = True
        # No threshold equals the square root of a whole number, so float32
        # rounding of OpenCV's distances cannot move a pixel across it.
        threshold = float(rng.choice([0.5, 1.2, 2.5, 3.7, 6.1]))
        distances = cv2.distanceTransform(
            (~main_mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )

        actual = _within_edge_distance(main_mask, threshold)

        np.testing.assert_array_equal(actual, distances <= threshold)


def test_geometry_consumers_use_fallback_bindings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise production geometry consumers with private fallback bindings."""
    monkeypatch.setattr(_cv2, "connectedComponents", _connected_components)
    monkeypatch.setattr(
        _cv2, "connectedComponentsWithStats", _connected_components_with_stats
    )
    monkeypatch.setattr(_cv2, "fillPoly", _fill_poly)
    monkeypatch.setattr(
        _cv2,
        "find_contours",
        lambda image: _find_contours(image, _RETR_TREE, _CHAIN_APPROX_SIMPLE)[0],
    )
    assert isinstance(_cv2.find_contours(np.ones((2, 2), dtype=np.uint8)), list)

    mask = np.zeros((10, 10), dtype=bool)
    mask[2:7, 2:7] = True
    mask[3:5, 3:5] = False
    assert len(mask_to_polygons(mask)) == 2
    assert not contains_multiple_segments(mask)
    equal_area = np.zeros((6, 10), dtype=bool)
    equal_area[1:3, 1:3] = True
    equal_area[1:3, 7:9] = True
    expected_equal_area = np.zeros_like(equal_area)
    expected_equal_area[1:3, 1:3] = True
    np.testing.assert_array_equal(
        filter_segments_by_distance(
            equal_area,
            absolute_distance=0,
            mode="centroid",
        ),
        expected_equal_area,
    )
    assert (
        polygon_to_mask(
            np.array([[2, 2], [6, 2], [6, 6], [2, 6]], dtype=np.int32),
            (10, 10),
        ).sum()
        == 25
    )

    boxes = np.array(
        [
            [[0, 0], [4, 0], [4, 4], [0, 4]],
            [[2, 0], [6, 0], [6, 4], [2, 4]],
        ],
        dtype=np.float32,
    )
    assert oriented_box_iou_batch(boxes, boxes)[0, 1] == 1 / 3


@pytest.mark.parametrize(
    ("threshold", "keep_diagonal_pixel"),
    [
        pytest.param(2.8, False, id="below-two-root-two"),
        pytest.param(2.83, True, id="above-two-root-two"),
    ],
)
def test_edge_distance_measures_diagonal_gap_without_distance_transform(
    threshold: float, keep_diagonal_pixel: bool
) -> None:
    """Measure a two-pixel diagonal gap as 2 * sqrt(2) without distanceTransform."""
    assert not hasattr(_cv2, "distanceTransform")
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:3, 1:3] = True
    mask[4, 4] = True
    expected = mask.copy()
    expected[4, 4] = keep_diagonal_pixel

    actual = filter_segments_by_distance(mask, absolute_distance=threshold, mode="edge")

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("threshold", "keep_all"),
    [
        pytest.param(float("inf"), True, id="positive-infinity"),
        pytest.param(float("nan"), False, id="nan"),
        pytest.param(float("-inf"), False, id="negative-infinity"),
    ],
)
def test_edge_distance_handles_non_finite_thresholds(
    threshold: float, keep_all: bool
) -> None:
    """Handle non-finite edge thresholds without unsafe allocations."""
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:3, 1:3] = True
    mask[5, 5] = True
    expected = mask.copy()
    if not keep_all:
        expected[5, 5] = False

    actual = filter_segments_by_distance(mask, absolute_distance=threshold, mode="edge")

    np.testing.assert_array_equal(actual, expected)


def test_tight_crop_contours_restore_global_coordinates_and_holes() -> None:
    """Tight-bbox contour cropping restores exact global offsets, borders, and holes."""
    source = np.zeros((100, 120), dtype=np.uint8)
    source[40:55, 60:80] = 1
    source[44:50, 65:74] = 0

    contours, hierarchy = _find_contours(source, _RETR_TREE, _CHAIN_APPROX_SIMPLE)

    assert len(contours) == 2
    assert hierarchy is None
    outer_xs = contours[0][:, 0, 0]
    outer_ys = contours[0][:, 0, 1]
    assert (int(outer_xs.min()), int(outer_xs.max())) == (60, 79)
    assert (int(outer_ys.min()), int(outer_ys.max())) == (40, 54)
    hole_xs = contours[1][:, 0, 0]
    hole_ys = contours[1][:, 0, 1]
    assert (int(hole_xs.min()), int(hole_xs.max())) == (64, 74)
    assert (int(hole_ys.min()), int(hole_ys.max())) == (43, 50)
