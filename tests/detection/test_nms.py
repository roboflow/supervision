"""Tests for `Detections.with_nms`, `with_soft_nms` and `with_nmm`."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest

import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection import core
from supervision.detection.core import (
    Detections,
)
from supervision.detection.overlap import nms
from supervision.detection.overlap.iou import OverlapMetric, OverlapOn
from supervision.detection.shapes import compact_mask
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.utils.internal import SupervisionWarnings
from tests.detection.helpers import _make_obb_detections, _rotated_rect

_SINGLE_MASK = np.ones((1, 10, 10), dtype=bool)
_SINGLE_ORIENTED_BOX = np.array(
    [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32
)


def _make_masked_array_detections(split_classes: bool = False) -> Detections:
    """Create overlapping masks whose first detection hides one True pixel."""
    masks = np.ma.array(
        [[[True, True, False]], [[True, False, False]]],
        mask=[[[False, True, False]], [[False, False, False]]],
    )
    second_class = 1 if split_classes else 0
    return Detections(
        xyxy=np.array([[0.0, 0.0, 2.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32),
        mask=masks,
        confidence=np.array([0.9, 0.8], dtype=np.float32),
        class_id=np.array([0, second_class]),
    )


class _NoUfuncArray(np.ndarray):
    """Represent an array subclass that disables NumPy ufuncs."""

    __array_ufunc__ = None  # type: ignore[assignment]


@pytest.mark.parametrize(
    "name",
    [
        "mask_non_max_merge",
        "mask_non_max_suppression",
        "mask_soft_non_max_suppression",
        "oriented_box_non_max_merge",
        "oriented_box_non_max_suppression",
        "oriented_box_soft_non_max_suppression",
    ],
)
def test_legacy_overlap_kernel_is_direct_alias(name: str) -> None:
    """An existing import from detection.core resolves to the original kernel."""
    expected = getattr(nms, name)

    actual = getattr(core, name)

    assert actual is expected


class TestDetectionsOverlapValidation:
    """Validate confidence and class IDs for suppression and merging."""

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    @pytest.mark.parametrize("class_agnostic", [False, True])
    @pytest.mark.parametrize(
        ("method", "expected_boxes", "expected_scores"),
        [
            pytest.param("with_nms", [[0, 0, 10, 10]], [np.nan], id="suppress"),
            pytest.param(
                "with_soft_nms",
                [[0, 0, 10, 10], [1, 1, 11, 11]],
                [np.nan, 0.31670863],
                id="decay",
            ),
            pytest.param("with_nmm", [[0, 0, 11, 11]], [np.nan], id="merge"),
        ],
    )
    def test_warns_and_preserves_nan_confidence_results(
        self,
        method: str,
        expected_boxes: list[list[int]],
        expected_scores: list[float],
        kind: str,
        class_agnostic: bool,
    ) -> None:
        """A NaN confidence warns and retains the legacy overlap results."""
        rectangles = [[0, 0, 10, 10], [1, 1, 11, 11]]
        detections = replace(
            _make_rectangle_detections(kind, rectangles),
            confidence=np.array([np.nan, 0.8]),
        )

        with pytest.warns(SupervisionWarnings, match="NaN confidence"):
            result: Detections = getattr(detections, method)(
                class_agnostic=class_agnostic
            )

        assert result.confidence is not None
        np.testing.assert_array_equal(result.xyxy, expected_boxes)
        np.testing.assert_allclose(result.confidence, expected_scores, rtol=1e-6)

    @pytest.mark.parametrize(
        ("method", "class_agnostic", "expected_box", "expected_score"),
        [
            pytest.param("with_nms", False, [0, 0, 10, 10], 0.9, id="class-aware-nms"),
            pytest.param("with_nms", True, [0, 0, 10, 10], 0.9, id="agnostic-nms"),
            pytest.param("with_nmm", False, [0, 0, 11, 11], 0.85, id="nmm"),
        ],
    )
    def test_accepts_confidence_without_ufuncs(
        self,
        method: str,
        class_agnostic: bool,
        expected_box: list[int],
        expected_score: float,
    ) -> None:
        """Box suppression and merging accept finite confidences without ufuncs."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32),
            confidence=np.array([0.9, 0.8]).view(_NoUfuncArray),
            class_id=np.array([0, 0]),
        )

        result: Detections = getattr(detections, method)(class_agnostic=class_agnostic)

        np.testing.assert_array_equal(result.xyxy, [expected_box])
        np.testing.assert_allclose(np.asarray(result.confidence), [expected_score])

    def test_warns_for_nan_confidence_without_ufuncs(self) -> None:
        """A NaN confidence without ufuncs warns and keeps the original NaN row."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32),
            confidence=np.array([np.nan, 0.8]).view(_NoUfuncArray),
            class_id=np.array([0, 0]),
        )

        with pytest.warns(SupervisionWarnings, match="NaN confidence"):
            result = detections.with_nms()

        np.testing.assert_array_equal(result.xyxy, [[0, 0, 10, 10]])
        np.testing.assert_array_equal(np.asarray(result.confidence), [np.nan])

    @pytest.mark.parametrize("method", ["with_nms", "with_soft_nms", "with_nmm"])
    def test_keeps_infinite_confidences_for_disjoint_boxes(self, method: str) -> None:
        """Disjoint detections retain both signs of infinity in their confidence."""
        rectangles = [[0, 0, 10, 10], [10, 0, 20, 10]]
        detections = _make_rectangle_detections("box", rectangles)
        detections.confidence = np.array([-np.inf, np.inf])

        result: Detections = getattr(detections, method)()

        assert result.confidence is not None
        np.testing.assert_array_equal(np.sort(result.confidence), [-np.inf, np.inf])

    @pytest.mark.parametrize(
        "method",
        [
            pytest.param("with_nms", id="with_nms"),
            pytest.param("with_nmm", id="with_nmm"),
        ],
    )
    def test_requires_confidence(self, method: str) -> None:
        """Missing confidence raises a descriptive `ValueError`."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([0], dtype=int),
        )

        with pytest.raises(ValueError, match="Detections confidence must be given"):
            getattr(detections, method)(threshold=0.5)

    @pytest.mark.parametrize(
        "method",
        [
            pytest.param("with_nms", id="with_nms"),
            pytest.param("with_nmm", id="with_nmm"),
        ],
    )
    def test_requires_class_id_when_not_class_agnostic(self, method: str) -> None:
        """Missing class IDs raise a descriptive `ValueError`."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
        )

        with pytest.raises(ValueError, match="Detections class_id must be given"):
            getattr(detections, method)(threshold=0.5)


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize("columns", [5, 6])
@pytest.mark.parametrize(
    ("algorithm", "expected"),
    [
        pytest.param("non_max_suppression", [True], id="suppress"),
        pytest.param("soft_non_max_suppression", [np.nan], id="decay"),
        pytest.param("non_max_merge", [[0]], id="merge"),
    ],
)
@pytest.mark.parametrize(
    ("geometry", "extra_args"),
    [
        pytest.param("box", (), id="box"),
        pytest.param("mask", (_SINGLE_MASK,), id="mask"),
        pytest.param("oriented_box", (_SINGLE_ORIENTED_BOX,), id="oriented-box"),
    ],
)
def test_array_overlap_warns_and_preserves_nan_confidence_results(
    algorithm: str,
    expected: list[bool] | list[float] | list[list[int]],
    geometry: str,
    extra_args: tuple[npt.NDArray[Any], ...],
    columns: int,
) -> None:
    """An unclassed or classed NaN prediction warns and keeps its legacy result."""
    predictions = np.array([[0, 0, 10, 10, np.nan, 0]])[:, :columns]
    kernel = getattr(sv, f"{geometry}_{algorithm}")

    with pytest.warns(SupervisionWarnings, match="NaN confidence"):
        result = kernel(predictions, *extra_args)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize(
    ("kernel", "extra_args", "expected"),
    [
        pytest.param("box_non_max_merge", (), [[0]], id="box-nmm"),
        pytest.param("mask_non_max_merge", (_SINGLE_MASK,), [[0]], id="mask-nmm"),
        pytest.param(
            "mask_non_max_suppression", (_SINGLE_MASK,), [True], id="mask-nms"
        ),
        pytest.param(
            "mask_soft_non_max_suppression", (_SINGLE_MASK,), [0.8], id="mask-soft-nms"
        ),
        pytest.param(
            "oriented_box_non_max_merge", (_SINGLE_ORIENTED_BOX,), [[0]], id="obb-nmm"
        ),
        pytest.param(
            "oriented_box_non_max_suppression",
            (_SINGLE_ORIENTED_BOX,),
            [True],
            id="obb-nms",
        ),
        pytest.param(
            "oriented_box_soft_non_max_suppression",
            (_SINGLE_ORIENTED_BOX,),
            [0.8],
            id="obb-soft-nms",
        ),
    ],
)
def test_array_overlap_accepts_predictions_without_ufuncs(
    kernel: str,
    extra_args: tuple[npt.NDArray[Any], ...],
    expected: list[bool] | list[float] | list[list[int]],
) -> None:
    """Array overlap accepts the supported classless inputs without ufuncs."""
    predictions = np.array([[0, 0, 10, 10, 0.8]]).view(_NoUfuncArray)

    result = getattr(sv, kernel)(predictions, *extra_args)

    np.testing.assert_array_equal(result, expected)


def _masked_edge_touching_obb_detections() -> Detections:
    """Build edge-touching oriented boxes which also carry two identical masks."""
    quad_a = _rotated_rect(0, 0, 10 * np.sqrt(2), 10 * np.sqrt(2), 45)
    quad_b = _rotated_rect(10, 10, 10 * np.sqrt(2), 10 * np.sqrt(2), 45)
    detections = _make_obb_detections([quad_a, quad_b], [0.9, 0.8], [0, 0])
    detections.mask = np.ones((2, 4, 4), dtype=bool)
    return detections


class TestReturnSuppressed:
    """Partition the original rows using the same NMS decision for both outputs."""

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    def test_preserves_rows_in_input_order(self, kind: str) -> None:
        """Both subsets retain geometry, tracker IDs, data and metadata."""
        a, b = [0, 0, 8, 8], [10, 10, 18, 18]
        detections = _make_rectangle_detections(kind, [a, b, b, a])
        detections.confidence = np.array([0.5, 0.8, 0.6, 0.9])
        detections.tracker_id = np.array([10, 11, 12, 13])
        detections.data["label"] = np.array(["a", "b", "c", "d"])
        detections.metadata["frame"] = 5

        kept, suppressed = detections.with_nms(return_suppressed=True)

        assert kept == detections.select([1, 3])
        assert suppressed == detections.select([0, 2])

    @pytest.mark.parametrize(
        ("class_agnostic", "kept_rows", "suppressed_rows"),
        [
            pytest.param(False, [0, 1], [], id="different-classes"),
            pytest.param(True, [0], [1], id="ignore-classes"),
        ],
    )
    def test_class_filter(
        self, class_agnostic: bool, kept_rows: list[int], suppressed_rows: list[int]
    ) -> None:
        """Only class-agnostic NMS suppresses a match of a different class."""
        box = [0, 0, 10, 10]
        detections = _make_rectangle_detections("box", [box, box])
        detections.class_id = np.array([0, 1])

        kept, suppressed = detections.with_nms(
            class_agnostic=class_agnostic, return_suppressed=True
        )

        assert kept == detections.select(kept_rows)
        assert suppressed == detections.select(suppressed_rows)

    def test_empty_input(self) -> None:
        """An empty input yields two independent empty results with metadata."""
        detections = Detections.empty()
        detections.metadata["frame"] = 5

        kept, suppressed = detections.with_nms(return_suppressed=True)

        assert kept == suppressed == detections
        assert kept is not suppressed


class TestDetectionsWithSoftNms:
    """`Detections.with_soft_nms` — decay semantics, dispatch, non-mutation."""

    @pytest.mark.parametrize(
        ("detections", "options", "message"),
        [
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([0], dtype=int),
                ),
                {},
                "Detections confidence must be given",
                id="missing-confidence",
            ),
            # Class IDs are required when not class agnostic.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.9], dtype=np.float32),
                ),
                {},
                "Detections class_id must be given",
                id="missing-class-id",
            ),
            # `sigma` must be strictly greater than 0.
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    confidence=np.array([0.9], dtype=np.float32),
                    class_id=np.array([0], dtype=int),
                ),
                {"sigma": 0},
                "sigma",
                id="non-positive-sigma",
            ),
        ],
    )
    def test_rejects_invalid_input(
        self, detections: Detections, options: dict[str, Any], message: str
    ) -> None:
        """Missing required fields or invalid sigma raise descriptive `ValueError`."""
        with pytest.raises(ValueError, match=message):
            detections.with_soft_nms(**options)

    def test_returns_self_for_empty_detections(self) -> None:
        """Empty input short-circuits without dispatching to Soft-NMS."""
        detections = Detections.empty()

        result = detections.with_soft_nms()

        assert result is detections

    def test_does_not_mutate_original(self) -> None:
        """The source `Detections` confidence is untouched after the call."""
        detections = Detections(
            xyxy=np.array([[10, 10, 40, 40], [15, 15, 40, 40]], dtype=np.float32),
            confidence=np.array([0.8, 0.9], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
        )
        assert detections.confidence is not None
        original_confidence = detections.confidence.copy()

        result = detections.with_soft_nms(sigma=0.2)

        assert result is not detections
        np.testing.assert_array_equal(detections.confidence, original_confidence)
        assert result.confidence is not None
        np.testing.assert_almost_equal(result.confidence, [0.07176137, 0.9], decimal=5)

    @pytest.mark.parametrize(
        ("detections", "options", "expected_confidence", "decimal"),
        [
            # `class_agnostic=True` skips class_id requirement for boxes.
            pytest.param(
                Detections(
                    xyxy=np.array(
                        [[10, 10, 40, 40], [15, 15, 40, 40]], dtype=np.float32
                    ),
                    confidence=np.array([0.8, 0.9], dtype=np.float32),
                ),
                {"sigma": 0.2, "class_agnostic": True},
                [0.07176137, 0.9],
                5,
                id="class-agnostic-boxes",
            ),
            # Single class-agnostic mask detection is left undecayed (no peer).
            pytest.param(
                Detections(
                    xyxy=np.array([[0, 0, 4, 4]], dtype=np.float32),
                    confidence=np.array([0.8], dtype=np.float32),
                    mask=np.pad(
                        np.ones((1, 2, 2), dtype=bool), ((0, 0), (0, 2), (0, 2))
                    ),
                ),
                {"sigma": 0.5, "class_agnostic": True},
                [0.8],
                5,
                id="class-agnostic-single-mask",
            ),
            # OBBs whose rotated bodies overlap are still decayed.
            pytest.param(
                _make_obb_detections(
                    [_rotated_rect(50, 50, 100, 10, 30)] * 2, [0.9, 0.8], [0, 0]
                ),
                {"sigma": 0.5},
                [0.9, 0.10826823],
                4,
                id="overlapping-obbs",
            ),
            # With both mask and OBB corners, mask IoU drives decay.
            pytest.param(
                _masked_edge_touching_obb_detections(),
                {"sigma": 0.5},
                [0.9, 0.10826823],
                4,
                id="mask-over-oriented-box",
            ),
        ],
    )
    def test_decays_confidence_by_selected_geometry(
        self,
        detections: Detections,
        options: dict[str, Any],
        expected_confidence: list[float],
        decimal: int,
    ) -> None:
        """Overlap on selected geometry decides how far confidence decays."""
        result = detections.with_soft_nms(**options)

        assert result.confidence is not None
        np.testing.assert_almost_equal(
            result.confidence, expected_confidence, decimal=decimal
        )

    def test_mask_path_dispatch(self) -> None:
        """Mask data present routes through `mask_soft_non_max_suppression`."""
        masks = np.zeros((2, 4, 4), dtype=bool)
        masks[:, :2, :2] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 4, 4], [0, 0, 4, 4]], dtype=np.float32),
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
            mask=masks,
        )

        result = detections.with_soft_nms(sigma=0.5)

        assert result.confidence is not None
        np.testing.assert_almost_equal(result.confidence, [0.9, 0.10826823], decimal=5)
        assert result.mask is not detections.mask

    def test_score_threshold_filters_to_subset(self) -> None:
        """`score_threshold` drops decayed detections, producing a real subset."""
        detections = Detections(
            xyxy=np.array([[10, 10, 40, 40], [15, 15, 40, 40]], dtype=np.float32),
            confidence=np.array([0.8, 0.9], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
        )

        result = detections.with_soft_nms(sigma=0.2, score_threshold=0.5)

        assert len(result) == 1
        assert result.confidence is not None
        np.testing.assert_almost_equal(result.confidence, [0.9], decimal=5)

    def test_uses_obb_iou_when_oriented_box_coordinates_present(self) -> None:
        """Edge-touching OBBs keep their score although their envelopes overlap."""
        quad_a = _rotated_rect(0, 0, 10 * np.sqrt(2), 10 * np.sqrt(2), 45)
        quad_b = _rotated_rect(10, 10, 10 * np.sqrt(2), 10 * np.sqrt(2), 45)
        detections = _make_obb_detections([quad_a, quad_b], [0.9, 0.8], [0, 0])

        result = detections.with_soft_nms(sigma=0.5)

        assert result.confidence is not None
        np.testing.assert_almost_equal(result.confidence, [0.9, 0.8], decimal=4)
        assert len(detections.with_soft_nms(sigma=0.5, score_threshold=0.79)) == 2

    def test_none_score_threshold_keeps_all_detections(self) -> None:
        """Default `score_threshold=None` never drops a detection."""
        detections = Detections(
            xyxy=np.array([[10, 10, 40, 40], [15, 15, 40, 40]], dtype=np.float32),
            confidence=np.array([0.8, 0.9], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
        )

        result = detections.with_soft_nms(sigma=0.2)

        assert len(result) == 2

    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.int64, 2**60, id="int64-2pow60"),
            pytest.param(np.uint64, 2**60, id="uint64-2pow60"),
        ],
    )
    def test_narrow_boxes_at_large_64bit_integer_origin(
        self, dtype: type[np.integer], origin: int
    ) -> None:
        """Soft-NMS decays scores identically to origin=0 and keeps integer xyxy."""
        boxes_zero = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=dtype)
        boxes_large = np.array(
            [
                [origin, origin, origin + 10, origin + 10],
                [origin + 1, origin + 1, origin + 11, origin + 11],
            ],
            dtype=dtype,
        )
        confidence = np.array([0.9, 0.7], dtype=np.float32)
        class_id = np.array([0, 0], dtype=int)

        expected = Detections(
            xyxy=boxes_zero, confidence=confidence, class_id=class_id
        ).with_soft_nms(sigma=0.5)
        result = Detections(
            xyxy=boxes_large, confidence=confidence, class_id=class_id
        ).with_soft_nms(sigma=0.5)

        assert len(result) == 2
        assert result.confidence is not None
        assert expected.confidence is not None
        np.testing.assert_allclose(result.confidence, expected.confidence)
        assert result.xyxy.dtype == dtype
        np.testing.assert_array_equal(result.xyxy, boxes_large)

    @pytest.mark.parametrize("class_agnostic", [False, True])
    def test_float32_boxes_and_scores_with_int64_class_id_keep_float64_decay_precision(
        self, class_agnostic: bool
    ) -> None:
        """Float32 boxes/scores with int64 class_id retain float64 decay precision."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.9, 0.01], dtype=np.float32),
            class_id=np.array([0, 0], dtype=np.int64),
        )

        result = detections.with_soft_nms(
            sigma=0.01, score_threshold=0, class_agnostic=class_agnostic
        )

        assert len(result) == 2
        assert result.confidence is not None
        assert result.confidence.dtype == np.float64
        assert result.confidence[1] > 0.0

    @pytest.mark.parametrize("count", [1, 2])
    def test_float32_scores_with_uint8_class_ids_are_excluded_at_equal_threshold(
        self, count: int
    ) -> None:
        """Retain threshold precision with or without decay."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=np.float32)[:count],
            confidence=np.full(count, 0.8, dtype=np.float32),
            class_id=np.ones(count, dtype=np.uint8),
        )

        result = detections.with_soft_nms(score_threshold=0.8)

        assert result.confidence is not None
        assert result.confidence.dtype == np.float32
        assert len(result) == 0

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    @pytest.mark.parametrize(
        ("score_threshold", "kept", "expected_scores"),
        [
            pytest.param(None, [0, 1, 2], [0.90, -np.inf, 0.75], id="unfiltered"),
            pytest.param(0.7, [0, 2], [0.90, 0.75], id="thresholded"),
        ],
    )
    def test_negative_infinity_bridge_cannot_suppress_finite_neighbor(
        self,
        kind: str,
        score_threshold: float | None,
        kept: list[int],
        expected_scores: list[float],
    ) -> None:
        """Keep the finite neighbor when the bridge's decay factor underflows."""
        rectangles = [[0, 0, 10, 10], [0, 4, 10, 14], [0, 10, 10, 20]]
        detections = _make_rectangle_detections(kind, rectangles)
        detections.confidence = np.array([0.90, -np.inf, 0.75])

        result = detections.with_soft_nms(sigma=0.0001, score_threshold=score_threshold)

        np.testing.assert_array_equal(result.xyxy, detections.xyxy[kept])
        np.testing.assert_array_equal(result.confidence, expected_scores)

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    def test_decayed_bridge_detection_does_not_suppress_higher_neighbor(
        self, kind: str
    ) -> None:
        """Decaying B below C keeps C above score_threshold across geometries."""
        rectangles = [[0, 0, 10, 10], [0, 4, 10, 14], [0, 10, 10, 20]]
        detections = _make_rectangle_detections(kind, rectangles)
        detections.confidence = np.array([0.90, 0.80, 0.75], dtype=np.float32)

        result = detections.with_soft_nms(sigma=0.5, score_threshold=0.7)

        assert len(result) == 2
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.90, 0.75], rtol=1e-6)


@pytest.mark.parametrize(
    ("dtype", "origin"),
    [
        pytest.param(np.int64, 2**60, id="int64-2pow60"),
        pytest.param(np.uint64, 2**60, id="uint64-2pow60"),
    ],
)
def test_narrow_boxes_at_large_64bit_integer_origin(
    dtype: type[np.integer], origin: int
) -> None:
    """NMS suppresses overlapping narrow 64-bit boxes and keeps exact xyxy."""
    boxes = np.array(
        [
            [origin, origin, origin + 10, origin + 10],
            [origin + 1, origin + 1, origin + 11, origin + 11],
        ],
        dtype=dtype,
    )
    detections = Detections(
        xyxy=boxes,
        confidence=np.array([0.9, 0.7], dtype=np.float32),
        class_id=np.array([0, 0], dtype=int),
    )

    result = detections.with_nms(threshold=0.5)

    assert len(result) == 1
    assert result.xyxy.dtype == dtype
    np.testing.assert_array_equal(result.xyxy, boxes[:1])


@pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
@pytest.mark.parametrize("method", ["with_nms", "with_nmm", "with_soft_nms"])
def test_class_ids_beyond_float64_integer_range_stay_distinct(
    kind: str, method: str
) -> None:
    """Identical boxes of classes `2**53` and `2**53 + 1` neither suppress nor merge."""
    detections = _make_rectangle_detections(kind, [[0, 0, 10, 10], [0, 0, 10, 10]])
    detections.class_id = np.array([2**53, 2**53 + 1], dtype=np.int64)

    result = getattr(detections, method)()

    np.testing.assert_array_equal(result.class_id, detections.class_id)
    np.testing.assert_array_equal(result.confidence, detections.confidence)


def _make_rectangle_detections(kind: str, rectangles: list[list[int]]) -> Detections:
    """Build same-class detections of `kind` from `[x1, y1, x2, y2]` pixel rectangles.

    Rectangles cover pixels `x1:x2` by `y1:y2`. `kind` selects the geometry: `box`,
    `dense-mask`, `compact-mask` or `obb`. Confidences descend with the index.
    """
    boxes = np.array(rectangles, dtype=np.float32)
    detections = Detections(
        xyxy=boxes,
        confidence=np.linspace(0.9, 0.5, len(rectangles), dtype=np.float32),
        class_id=np.zeros(len(rectangles), dtype=int),
    )
    if kind == "box":
        return detections
    if kind == "obb":
        x1, y1, x2, y2 = boxes.T
        detections.data[ORIENTED_BOX_COORDINATES] = np.stack(
            [
                np.stack([x1, y1], axis=1),
                np.stack([x2, y1], axis=1),
                np.stack([x2, y2], axis=1),
                np.stack([x1, y2], axis=1),
            ],
            axis=1,
        )
        return detections

    height = width = int(boxes.max()) + 1
    masks = np.zeros((len(rectangles), height, width), dtype=bool)
    for index, (left, top, right, bottom) in enumerate(rectangles):
        masks[index, top:bottom, left:right] = True
    if kind == "dense-mask":
        detections.mask = masks
    else:
        detections.mask = CompactMask.from_dense(
            masks=masks,
            xyxy=np.tile([0, 0, width - 1, height - 1], (len(rectangles), 1)),
            image_shape=(height, width),
        )
    return detections


class TestMergeBoxRows:
    """Check exceptional groups passed directly to the row assembler."""

    def test_missing_confidence(self) -> None:
        """Reject a multi-member group without scores."""
        detections = Detections(
            xyxy=np.array([[0.0, 0.0, 2.0, 2.0], [1.0, 0.0, 3.0, 2.0]])
        )

        with pytest.raises(ValueError, match="confidence must be given"):
            core._merge_box_rows(detections, [[0, 1]])

    def test_zero_area_keeps_winner_score(self) -> None:
        """Preserve the winning confidence and precision when weights sum to zero."""
        scores = np.array([0.9123456789, 0.7])
        detections = Detections(
            xyxy=np.array([[0.0, 0.0, 0.0, 2.0], [1.0, 0.0, 1.0, 2.0]]),
            confidence=scores,
        )

        result = core._merge_box_rows(detections, [[0, 1]])

        assert result.confidence is not None
        assert result.confidence.dtype == scores.dtype
        np.testing.assert_array_equal(result.confidence, scores[:1])


def _mask_scene(kind: str, seed: int) -> tuple[Detections, npt.NDArray[np.bool_]]:
    """Build random detections with repeated masks of the given kind.

    Args:
        kind: `compact`, `bool` or `uint8`.
        seed: Seed of the scene.

    Returns:
        The detections and their masks as a dense boolean stack.
    """
    rng = np.random.default_rng(seed)
    count, size = int(rng.integers(3, 9)), 16
    dense = np.zeros((count, size, size), dtype=bool)
    boxes = np.zeros((count, 4), dtype=np.float32)
    for index in range(count):
        if index and rng.random() < 0.6:
            # A copy of an earlier row, at times moved by one pixel.
            source = int(rng.integers(index))
            dense[index] = np.roll(dense[source], int(rng.integers(0, 2)), axis=1)
            boxes[index] = boxes[source]
            continue
        left, top = (int(value) for value in rng.integers(0, size - 4, size=2))
        width, height = (int(value) for value in rng.integers(1, 5, size=2))
        dense[index, top : top + height, left : left + width] = True
        boxes[index] = [left, top, left + width, top + height]
    mask: npt.NDArray[Any] | CompactMask
    if kind == "compact":
        crops, offsets = [], []
        for layer in dense:
            rows, columns = np.nonzero(layer)
            crops.append(
                layer[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
            )
            offsets.append([columns.min(), rows.min()])
        mask = CompactMask.from_crops(crops, np.array(offsets), (size, size))
    else:
        mask = dense.astype(np.uint8) if kind == "uint8" else dense.copy()
    detections = Detections(
        xyxy=boxes,
        mask=mask,
        confidence=np.round(rng.random(count), 1).astype(np.float32),
        class_id=rng.integers(0, 2, size=count),
        tracker_id=np.arange(count),
        data={"name": [f"n{index}" for index in range(count)]},
    )
    return detections, dense


def _stored(values: npt.NDArray[Any] | list[Any] | None) -> Any:
    """Return an array as its dtype name and values, and anything else as it is."""
    if isinstance(values, np.ndarray):
        return str(values.dtype), values.tolist()
    return values


def _snapshot(detections: Detections) -> dict[str, Any]:
    """Return every field of the detections as plain values that compare exactly.

    Arrays keep their dtype, and compact masks are given as stored: run lengths, crop
    shapes and offsets.
    """
    mask = detections.mask
    if isinstance(mask, CompactMask):
        stored_mask: Any = (
            [_stored(rle) for rle in mask._rles],
            _stored(mask._crop_shapes),
            _stored(mask._offsets),
            mask.image_shape,
        )
    else:
        stored_mask = _stored(mask)
    return {
        "xyxy": _stored(detections.xyxy),
        "mask": (type(mask).__name__, stored_mask),
        "confidence": _stored(detections.confidence),
        "class_id": _stored(detections.class_id),
        "tracker_id": _stored(detections.tracker_id),
        "data": {key: _stored(value) for key, value in detections.data.items()},
        "metadata": detections.metadata,
    }


class TestMaskedArrayNmm:
    """NMM outputs treat masked dense pixels as background."""

    @pytest.mark.parametrize("overlap_on", [None, "box"])
    def test_multi_member_group_hides_masked_pixels(
        self, overlap_on: str | None
    ) -> None:
        """A merged mask keeps visible foreground and excludes hidden pixels."""
        detections = _make_masked_array_detections()
        source_mask_array = detections.mask
        assert isinstance(source_mask_array, np.ma.MaskedArray)
        source_data = np.ma.getdata(source_mask_array).copy()
        source_mask = np.ma.getmaskarray(source_mask_array).copy()

        result = detections.with_nmm(threshold=0.5, overlap_on=overlap_on)

        assert len(result) == 1
        assert isinstance(result.mask, np.ndarray)
        np.testing.assert_array_equal(result.mask, [[[True, False, False]]])
        np.testing.assert_array_equal(np.ma.getdata(source_mask_array), source_data)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(source_mask_array), source_mask
        )

    def test_singleton_groups_hide_masked_pixels(self) -> None:
        """Singleton masks are normalized while NMM stacks its group results."""
        detections = _make_masked_array_detections(split_classes=True)
        source_mask_array = detections.mask
        assert isinstance(source_mask_array, np.ma.MaskedArray)
        source_data = np.ma.getdata(source_mask_array).copy()
        source_mask = np.ma.getmaskarray(source_mask_array).copy()

        result = detections.with_nmm(threshold=0.5)

        assert len(result) == 2
        assert isinstance(result.mask, np.ndarray)
        np.testing.assert_array_equal(
            result.mask,
            [[[True, False, False]], [[True, False, False]]],
        )
        np.testing.assert_array_equal(np.ma.getdata(source_mask_array), source_data)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(source_mask_array), source_mask
        )


class TestMergeMaskRows:
    """Merge groups with masks are assembled in rows, with the same result."""

    @pytest.mark.parametrize(
        ("kind", "row_calls"),
        [
            pytest.param("compact", 1, id="compact"),
            pytest.param("bool", 1, id="dense-bool"),
            pytest.param("uint8", 0, id="dense-uint8"),
        ],
    )
    @pytest.mark.parametrize("seed", range(12))
    @pytest.mark.parametrize("overlap_on", [OverlapOn.MASK, OverlapOn.BOX])
    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_rows_match_group_by_group_merge(
        self, kind: str, row_calls: int, seed: int, overlap_on: OverlapOn
    ) -> None:
        """The row assembler returns what merging one group at a time returns."""
        detections, _ = _mask_scene(kind, seed)
        with patch.object(core, "_has_row_mergeable_mask", return_value=False):
            expected = detections.with_nmm(threshold=0.3, overlap_on=overlap_on)

        with patch.object(core, "_merge_box_rows", wraps=core._merge_box_rows) as rows:
            result = detections.with_nmm(threshold=0.3, overlap_on=overlap_on)

        assert rows.call_count == row_calls
        assert _snapshot(result) == _snapshot(expected)

    @pytest.mark.parametrize("kind", ["compact", "bool"])
    def test_merged_rows_hold_the_union_of_their_group(self, kind: str) -> None:
        """Each merged row holds every pixel of its group and nothing else."""
        detections, dense = _mask_scene(kind, seed=3)
        groups = [[0, 2], [1], [3, 4, 5]]

        result = core._merge_box_rows(detections, groups)

        assert result.mask is not None
        merged = np.stack([result.mask[row] for row in range(len(groups))])
        expected = np.stack([dense[group].any(axis=0) for group in groups])
        np.testing.assert_array_equal(merged, expected)

    def test_compact_inputs_stay_unchanged_and_unshared(self) -> None:
        """Unions of compact masks go to the result only, also for read-only runs."""
        detections, dense = _mask_scene("compact", seed=3)
        assert isinstance(detections.mask, CompactMask)
        for rle in detections.mask._rles:
            rle.flags.writeable = False

        result = detections.with_nmm(threshold=0.3)

        assert 0 < len(result) < len(detections)
        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(detections.mask.to_dense(), dense)
        assert not any(
            np.shares_memory(result_rle, rle)
            for result_rle in result.mask._rles
            for rle in detections.mask._rles
        )

    def test_boolean_inputs_stay_unchanged_and_unshared(self) -> None:
        """Unions of boolean masks go to the result only, also for a read-only array."""
        detections, dense = _mask_scene("bool", seed=3)
        assert isinstance(detections.mask, np.ndarray)
        detections.mask.flags.writeable = False

        result = detections.with_nmm(threshold=0.3)

        assert 0 < len(result) < len(detections)
        assert isinstance(result.mask, np.ndarray)
        np.testing.assert_array_equal(detections.mask, dense)
        assert not np.shares_memory(result.mask, detections.mask)

    def test_fragmented_group_settles_its_union_on_the_first_member(self) -> None:
        """Choosing how to union a merged row reads one fragmented mask, not all."""
        dense = np.zeros((3, 48, 48), dtype=bool)
        dense[:, 4:44, 4:44] = np.indices((40, 40)).sum(axis=0) % 2 == 0
        boxes = np.tile([4.0, 4.0, 43.0, 43.0], (3, 1))
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.zeros(3, dtype=int),
            mask=CompactMask.from_dense(dense, boxes, (48, 48)),
        )

        with patch.object(
            compact_mask,
            "_foreground_column_spans",
            wraps=compact_mask._foreground_column_spans,
        ) as spans:
            result = core._merge_box_rows(detections, [[0, 1, 2]])

        assert spans.call_count == 1
        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), dense[:1])

    def test_compact_offsets_of_other_dtype_use_group_merge(self) -> None:
        """Crop geometry that is not int32 keeps the group-by-group route."""
        detections, _ = _mask_scene("compact", seed=3)
        assert isinstance(detections.mask, CompactMask)
        detections.mask._offsets = detections.mask._offsets.astype(np.int64)

        with patch.object(core, "_merge_box_rows", wraps=core._merge_box_rows) as rows:
            result = detections.with_nmm(threshold=0.3)

        assert rows.call_count == 0
        assert isinstance(result.mask, CompactMask)
        assert len(result) < len(detections)


@pytest.mark.parametrize(
    "dtype",
    [pytest.param(np.float16, id="float16"), pytest.param(np.float32, id="float32")],
)
def test_box_non_max_merge_skips_infinite_self_overlap(
    dtype: type[np.floating],
) -> None:
    """An infinite box has zero IoU with the other boxes and needs no self-IoU."""
    predictions = np.array(
        [[0, 0, 1, 1, 0.9], [2, 0, np.inf, 1, 0.8], [0, 2, 1, 3, 0.7]], dtype=dtype
    )

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        groups = sv.box_non_max_merge(predictions)

    assert groups == [[0], [1], [2]]


class TestDetectionsWithNMM:
    """NMM-specific behaviour tests for `Detections.with_nmm`."""

    @pytest.mark.parametrize("dtype", [np.float64, np.complex128])
    def test_large_coordinates_skip_unused_self_overlap(self, dtype: type) -> None:
        """A finite union of distinct boxes must not overflow on the diagonal."""
        boxes: npt.NDArray[np.number] = np.array(
            [[0, 0, 1, 1], [0, 0, 1e154, 1e154], [2, 2, 3, 3]], dtype=dtype
        )
        detections = Detections(xyxy=boxes, confidence=np.array([0.9, 0.8, 0.7]))

        with np.errstate(over="raise", under="ignore"):
            result = detections.with_nmm(class_agnostic=True)

        np.testing.assert_array_equal(result.xyxy, boxes)

    @pytest.mark.parametrize(
        ("class_agnostic", "offset", "expected"),
        [
            pytest.param(False, 20, [[0, 0, 10, 10], [20, 0, 30, 10]], id="disjoint"),
            pytest.param(True, 2, [[0, 0, 12, 10]], id="class-agnostic-union"),
        ],
    )
    def test_score_subclass_preserves_all_rows(
        self, class_agnostic: bool, offset: int, expected: list[list[int]]
    ) -> None:
        """Group every physical score row even if an array overrides its length."""

        class Scores(np.ndarray):
            """Report a single logical item for any nonempty group."""

            def __len__(self) -> int:
                """Distinguish empty groups from populated ones."""
                return int(self.shape[0] > 0)

        boxes = np.array([[0, 0, 10, 10], [offset, 0, offset + 10, 10]], dtype=float)
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.8]).view(Scores),
            class_id=np.array([0, 0]),
        )

        result = detections.with_nmm(class_agnostic=class_agnostic)

        np.testing.assert_array_equal(result.xyxy, expected)

    @pytest.mark.parametrize(
        ("masks", "row_calls"),
        [
            pytest.param(None, 1, id="boxes"),
            pytest.param(np.ones((2, 4, 4), dtype=bool), 1, id="bool-masks"),
            pytest.param(np.ones((2, 4, 4), dtype=np.uint8), 0, id="uint8-masks"),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_row_assembly_dispatch(
        self, masks: npt.NDArray[Any] | None, row_calls: int
    ) -> None:
        """Use the row assembler for box groups, with boolean masks or none."""
        detections = Detections(
            xyxy=np.array([[0.0, 0.0, 3.0, 3.0], [0.0, 0.0, 3.0, 3.0]]),
            confidence=np.array([0.9, 0.8]),
            mask=masks,
        )

        with patch.object(core, "_merge_box_rows", wraps=core._merge_box_rows) as rows:
            result = detections.with_nmm(class_agnostic=True)

        assert rows.call_count == row_calls
        assert len(result) == 1
        assert (result.mask is None) == (masks is None)

    @pytest.mark.parametrize(
        "offset",
        [pytest.param(1, id="one-group"), pytest.param(50, id="separate-groups")],
    )
    def test_metadata_conflicts(self, offset: int) -> None:
        """Preserve scalar NaN conflicts within and across groups."""
        boxes = np.array([[0.0, 0.0, 10.0, 10.0], [offset, 0.0, offset + 10.0, 10.0]])
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.8]),
            metadata={"frame": float("nan")},
        )

        with pytest.raises(ValueError, match="Conflicting metadata for key: 'frame'"):
            detections.with_nmm(class_agnostic=True)

    @pytest.mark.parametrize(
        "count", [pytest.param(2, id="merged-only"), pytest.param(3, id="mixed")]
    )
    def test_merge_winner_fields_and_precision(self, count: int) -> None:
        """Preserve score promotion, row ownership, labels and embeddings."""
        boxes = np.array(
            [[0, 0, 10, 10], [0, 0, 12, 10], [20, 20, 30, 30]], dtype=np.float64
        )
        scores = np.array([0.6, 0.9, 0.3278912345678])
        vectors = np.arange(6).reshape(3, 2)
        detections = Detections(
            xyxy=boxes[:count],
            confidence=scores[:count],
            class_id=np.arange(count),
            tracker_id=np.arange(count) + 20,
            data={"name": ["a", "b", "c"][:count], "vec": vectors[:count]},
            metadata={"frame": 7},
        )
        expected_scores = np.array(
            [np.float32((100 * 0.6 + 120 * 0.9) / 220), scores[2]][: count - 1],
            dtype=np.float32 if count == 2 else np.float64,
        )

        actual = detections.with_nmm(class_agnostic=True)

        assert actual.confidence is not None
        assert actual.confidence.dtype == expected_scores.dtype
        np.testing.assert_array_equal(actual.confidence, expected_scores)
        np.testing.assert_array_equal(actual.xyxy, boxes[1:count])
        np.testing.assert_array_equal(actual.tracker_id, np.arange(1, count) + 20)
        np.testing.assert_array_equal(actual.class_id, np.arange(1, count))
        assert actual.metadata == {"frame": 7}
        assert actual.data["name"] == ["b", "c"][: count - 1]
        np.testing.assert_array_equal(actual.data["vec"], vectors[1:count])
        assert not np.shares_memory(actual.xyxy, boxes)
        assert not np.shares_memory(actual.data["vec"], vectors)

    @pytest.mark.parametrize(
        "origin",
        [
            pytest.param(1e9, id="large-origin"),
            pytest.param(0.123456789123, id="decimal-extrema"),
        ],
    )
    @pytest.mark.parametrize(
        "class_agnostic",
        [
            pytest.param(False, id="class-aware"),
            pytest.param(True, id="class-agnostic"),
        ],
    )
    def test_float64_union(self, origin: float, class_agnostic: bool) -> None:
        """Merging retains representable extrema and leaves singleton groups intact."""
        boxes = np.array(
            [
                [origin, origin, origin + 20, origin + 20],
                [origin + 2, origin + 2, origin + 22, origin + 22],
                [origin + 100, origin + 100, origin + 120, origin + 120],
            ],
            dtype=np.float64,
        )
        before = boxes.copy()
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.array([1, 2 if class_agnostic else 1, 3]),
            tracker_id=np.array([10, 20, 30]),
        )
        result = detections.with_nmm(class_agnostic=class_agnostic)
        assert len(result) == 2
        assert result.xyxy.dtype == np.float64
        assert result.tracker_id is not None
        assert result.class_id is not None
        merged = result[result.tracker_id == 10]
        singleton = result[result.tracker_id == 30]
        assert isinstance(merged, Detections)
        assert isinstance(singleton, Detections)
        assert len(merged) == len(singleton) == 1
        np.testing.assert_array_equal(
            merged.xyxy, [[origin, origin, origin + 22, origin + 22]]
        )
        np.testing.assert_array_equal(singleton.xyxy, boxes[2:])
        np.testing.assert_array_equal(merged.class_id, [1])
        np.testing.assert_array_equal(singleton.class_id, [3])
        np.testing.assert_array_equal(detections.xyxy, before)

    def test_float32_union_unchanged(self) -> None:
        """Ordinary float32 boxes keep exact union coordinates and output dtype."""
        boxes = np.array([[0, 0, 20, 20], [2, 2, 22, 22]], dtype=np.float32)
        result = Detections(
            xyxy=boxes, confidence=np.array([0.9, 0.8]), class_id=np.array([1, 1])
        ).with_nmm()
        assert len(result) == 1
        assert result.xyxy.dtype == np.float32
        np.testing.assert_array_equal(result.xyxy, [[0, 0, 22, 22]])

    def test_class_aware_keeps_different_classes(self) -> None:
        """Overlapping detections in different classes remain separate."""
        boxes = np.array(
            [[1e9, 1e9, 1e9 + 20, 1e9 + 20], [1e9 + 2, 1e9 + 2, 1e9 + 22, 1e9 + 22]]
        )
        result = Detections(
            xyxy=boxes, confidence=np.array([0.9, 0.8]), class_id=np.array([1, 2])
        ).with_nmm()
        assert len(result) == 2
        np.testing.assert_array_equal(result.xyxy, boxes)

    @pytest.mark.parametrize(
        "compact", [pytest.param(False, id="dense"), pytest.param(True, id="compact")]
    )
    def test_mask_union_retains_float64_boxes(self, compact: bool) -> None:
        """Dense and compact masks keep their union alongside float64 coordinates."""
        boxes = np.array([[2, 2, 12, 12], [3, 3, 13, 13]], dtype=np.float64)
        masks = np.zeros((2, 16, 16), dtype=bool)
        masks[0, 2:12, 2:12] = True
        masks[1, 3:13, 3:13] = True
        mask = (
            CompactMask.from_dense(masks, boxes, image_shape=(16, 16))
            if compact
            else masks
        )
        result = Detections(
            xyxy=boxes,
            mask=mask,
            confidence=np.array([0.9, 0.8]),
            class_id=np.array([1, 1]),
        ).with_nmm()
        assert len(result) == 1
        assert result.xyxy.dtype == np.float64
        np.testing.assert_array_equal(result.xyxy, [[2, 2, 13, 13]])
        assert result.mask is not None
        actual = (
            result.mask.to_dense()
            if isinstance(result.mask, CompactMask)
            else result.mask
        )
        np.testing.assert_array_equal(actual, masks.any(axis=0, keepdims=True))
        np.testing.assert_array_equal(result.class_id, [1])
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.85])

    @pytest.mark.parametrize(
        ("dtype", "extent"),
        [
            pytest.param(np.int8, 100, id="int8"),
            pytest.param(np.int16, 30000, id="int16"),
            pytest.param(np.int32, 2000000000, id="int32"),
            pytest.param(np.int64, 2**62, id="int64"),
            pytest.param(np.float16, 60000, id="float16"),
            pytest.param(np.float32, 3e38, id="float32"),
            pytest.param(np.float64, 60000, id="float64"),
        ],
    )
    @pytest.mark.parametrize("vertical", [False, True])
    def test_confidence_uses_unwrapped_box_extents(
        self, dtype: type[np.number], extent: float, vertical: bool
    ) -> None:
        """NMM weights scores by geometric areas even for narrow coordinate dtypes."""
        boxes = np.array(
            [[-extent, 0, extent, 1], [-extent / 2, 0, extent, 1]], dtype=dtype
        )
        if vertical:
            boxes = boxes[:, [1, 0, 3, 2]]
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.6]),
            class_id=np.array([0, 0]),
        )

        with np.errstate(over="raise", invalid="raise"):
            result = detections.with_nmm(threshold=0.5)

        assert len(result) == 1
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [(2 * 0.9 + 1.5 * 0.6) / 3.5])
        np.testing.assert_array_equal(detections.xyxy, boxes)

    @pytest.mark.parametrize(
        (
            "corners",
            "confidence",
            "class_ids",
            "iou_threshold",
            "class_agnostic",
            "overlap_metric",
            "expected_corners",
            "expected_confidence",
        ),
        [
            pytest.param(
                [
                    [[10, 10], [50, 10], [50, 30], [10, 30]],
                    [[11, 11], [51, 11], [51, 31], [11, 31]],
                ],
                [0.9, 0.85],
                [0, 0],
                0.5,
                False,
                OverlapMetric.IOU,
                [[[10, 10], [51, 10], [51, 31], [10, 31]]],
                [0.875],
                id="axis-aligned-merge",
            ),
            pytest.param(
                [
                    _rotated_rect(50, 50, 40, 10, 45).tolist(),
                    _rotated_rect(55, 55, 40, 10, 45).tolist(),
                ],
                [0.9, 0.8],
                [0, 0],
                0.3,
                False,
                OverlapMetric.IOU,
                [[[39.39, 32.32], [72.68, 65.61], [65.61, 72.68], [32.32, 39.39]]],
                [0.85],
                id="rotated-45deg-merge",
            ),
            pytest.param(
                [
                    [[0, 0], [20, 0], [20, 10], [0, 10]],
                    [[5, 5], [25, 5], [25, 15], [5, 15]],
                    [[10, 0], [30, 0], [30, 10], [10, 10]],
                ],
                [0.9, 0.8, 0.7],
                [0, 0, 0],
                0.2,
                False,
                OverlapMetric.IOU,
                [[[0, 0], [30, 0], [30, 15], [0, 15]]],
                [0.8],
                id="three-group-merge",
            ),
            pytest.param(
                [
                    [[10, 10], [50, 10], [50, 30], [10, 30]],
                ],
                [0.9],
                [0],
                0.5,
                False,
                OverlapMetric.IOU,
                [[[10, 10], [50, 10], [50, 30], [10, 30]]],
                [0.9],
                id="single-passthrough",
            ),
            pytest.param(
                [
                    [[0, 0], [30, 0], [30, 20], [0, 20]],
                    [[5, 5], [35, 5], [35, 25], [5, 25]],
                ],
                [0.9, 0.8],
                [0, 1],
                0.3,
                True,
                OverlapMetric.IOU,
                [[[0, 0], [35, 0], [35, 25], [0, 25]]],
                [0.85],
                id="class-agnostic",
            ),
            pytest.param(
                [
                    [[0, 0], [40, 0], [40, 30], [0, 30]],
                    [[10, 10], [30, 10], [30, 20], [10, 20]],
                ],
                [0.9, 0.8],
                [0, 0],
                0.3,
                False,
                OverlapMetric.IOS,
                [[[0, 0], [40, 0], [40, 30], [0, 30]]],
                [0.885714],
                id="ios-metric",
            ),
            pytest.param(
                [
                    _rotated_rect(50, 50, 40, 15, 30).tolist(),
                    _rotated_rect(55, 50, 40, 15, -15).tolist(),
                ],
                [0.9, 0.7],
                [0, 0],
                0.2,
                False,
                OverlapMetric.IOU,
                [[[43.65, 20.99], [81.56, 42.88], [62.12, 76.56], [24.21, 54.68]]],
                [0.813652],
                id="mixed-angle-merge",
            ),
            pytest.param(
                [
                    [[0, 0], [30, 0], [30, 20], [0, 20]],
                    [[5, 5], [35, 5], [35, 25], [5, 25]],
                    [[200, 200], [240, 200], [240, 220], [200, 220]],
                    [[205, 205], [245, 205], [245, 225], [205, 225]],
                ],
                [0.9, 0.7, 0.85, 0.6],
                [0, 0, 0, 0],
                0.2,
                False,
                OverlapMetric.IOU,
                [
                    [[0, 0], [35, 0], [35, 25], [0, 25]],
                    [[200, 200], [245, 200], [245, 225], [200, 225]],
                ],
                [0.8, 0.725],
                id="two-separate-groups",
            ),
            pytest.param(
                [
                    [[0, 0], [30, 0], [30, 20], [0, 20]],
                    [[5, 10], [25, 10], [25, 10], [5, 10]],
                ],
                [0.9, 0.7],
                [0, 0],
                0.01,
                False,
                OverlapMetric.IOU,
                # A zero-area (collinear) OBB scores IoU 0 (see
                # test_scores_zero_without_body_overlap), so it cannot group and the
                # two detections are not merged.
                [
                    [[0, 0], [30, 0], [30, 20], [0, 20]],
                    [[5, 10], [25, 10], [25, 10], [5, 10]],
                ],
                [0.9, 0.7],
                id="degenerate-collinear-obb",
            ),
            pytest.param(
                [[0, 0, 30, 0, 30, 20, 0, 20], [5, 5, 35, 5, 35, 25, 5, 25]],
                [0.9, 0.8],
                [0, 0],
                0.4,
                False,
                OverlapMetric.IOU,
                [[0, 0, 35, 0, 35, 25, 0, 25]],
                [0.85],
                id="flat-n8-merge",
            ),
        ],
    )
    def test_obb_nmm_merge(
        self,
        corners: list[list[float]] | list[list[list[float]]],
        confidence: list[float],
        class_ids: list[int],
        iou_threshold: float,
        class_agnostic: bool,
        overlap_metric: OverlapMetric,
        expected_corners: list[list[float]] | list[list[list[float]]],
        expected_confidence: list[float],
    ) -> None:
        """OBB NMM merges geometry and confidence while preserving corner layout."""
        input_corners = np.array(corners, dtype=np.float32)
        detections = Detections(
            xyxy=sv.xyxyxyxy_to_xyxy(input_corners.reshape(-1, 4, 2)),
            confidence=np.array(confidence, dtype=np.float32),
            class_id=np.array(class_ids),
            data={ORIENTED_BOX_COORDINATES: input_corners},
        )
        overlap_on = "box" if input_corners.ndim == 2 else None

        result = detections.with_nmm(
            threshold=iou_threshold,
            class_agnostic=class_agnostic,
            overlap_metric=overlap_metric,
            overlap_on=overlap_on,
        )

        assert len(result) == len(expected_confidence)
        assert result.confidence is not None
        np.testing.assert_allclose(
            result.confidence, expected_confidence, rtol=0, atol=1e-3
        )
        result_corners = result.data[ORIENTED_BOX_COORDINATES]
        expected_corner_array = np.array(expected_corners, dtype=np.float32)
        assert isinstance(result_corners, np.ndarray)
        assert result_corners.shape == expected_corner_array.shape
        assert np.allclose(result_corners, expected_corner_array, atol=0.5)

    def test_obb_nmm_matches_aabb_for_axis_aligned(self) -> None:
        """Axis-aligned OBB NMM produces same envelope as AABB NMM."""
        xyxy = np.array([[0, 0, 30, 20], [5, 5, 35, 25]], dtype=np.float32)
        confidence = np.array([0.9, 0.5], dtype=np.float32)
        class_id = np.array([0, 0])

        aabb_detections = Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=class_id,
        )
        obb_detections = _make_obb_detections(
            [
                np.array(
                    [[0, 0], [30, 0], [30, 20], [0, 20]],
                    dtype=np.float32,
                ),
                np.array(
                    [[5, 5], [35, 5], [35, 25], [5, 25]],
                    dtype=np.float32,
                ),
            ],
            confidence.tolist(),
            class_id.tolist(),
        )

        aabb_result = aabb_detections.with_nmm(threshold=0.4)
        obb_result = obb_detections.with_nmm(threshold=0.4)

        assert len(aabb_result) == 1
        assert len(obb_result) == 1
        assert np.allclose(aabb_result.xyxy, obb_result.xyxy, atol=1e-4)

    def test_staircase_obb_merge_within_union(self) -> None:
        """Diagonal staircase OBBs: merged AABB equals axis-aligned union."""
        quads = [
            np.array(
                [[0, 0], [20, 0], [20, 20], [0, 20]],
                dtype=np.float32,
            ),
            np.array(
                [[12, 12], [32, 12], [32, 32], [12, 32]],
                dtype=np.float32,
            ),
            np.array(
                [[24, 24], [44, 24], [44, 44], [24, 44]],
                dtype=np.float32,
            ),
        ]
        detections = _make_obb_detections(quads, [0.7, 0.9, 0.8], [0, 0, 0])

        result = detections.with_nmm(threshold=0.05)

        assert len(result) == 1
        assert np.allclose(result.xyxy, [[0.0, 0.0, 44.0, 44.0]], atol=0.5)

    def test_obb_nmm_empty_detections(self) -> None:
        """Empty OBB detections return empty result."""
        dets = Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.array([], dtype=np.float32),
            class_id=np.array([], dtype=int),
            data={ORIENTED_BOX_COORDINATES: np.empty((0, 4, 2), dtype=np.float32)},
        )

        result = dets.with_nmm(threshold=0.5)

        assert len(result) == 0

    def test_compact_mask_nmm_preserves_full_frame_union(self) -> None:
        """CompactMask NMM keeps full-frame mask pixels after merging."""
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 1, 1] = True
        masks[0, 8, 8] = True
        masks[1, 1, 1] = True
        masks[1, 7, 7] = True
        compact_mask = CompactMask.from_dense(
            masks=masks,
            xyxy=np.array([[0, 0, 9, 9], [0, 0, 9, 9]], dtype=np.float32),
            image_shape=(10, 10),
        )
        detections = Detections(
            xyxy=np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.float32),
            mask=compact_mask,
            confidence=np.array([0.9, 0.8], dtype=np.float32),
            class_id=np.array([0, 0]),
        )

        result = detections.with_nmm(threshold=0.1)

        assert len(result) == 1
        assert isinstance(result.mask, CompactMask)
        assert result.mask.bbox_xyxy.tolist() == [[1, 1, 8, 8]]
        result_mask = result.mask.to_dense()[0]
        assert result_mask[1, 1]
        assert result_mask[7, 7]
        assert result_mask[8, 8]

    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.int64, 2**60, id="int64-2pow60"),
            pytest.param(np.int64, -(2**63), id="int64-min"),
            pytest.param(np.uint64, 2**60, id="uint64-2pow60"),
            pytest.param(np.uint64, 2**64 - 20, id="uint64-max"),
        ],
    )
    @pytest.mark.parametrize(
        "class_agnostic",
        [
            pytest.param(False, id="class-aware"),
            pytest.param(True, id="class-agnostic"),
        ],
    )
    @pytest.mark.parametrize(
        "overlap_metric",
        [
            pytest.param(OverlapMetric.IOU, id="iou"),
            pytest.param(OverlapMetric.IOS, id="ios"),
        ],
    )
    def test_narrow_boxes_at_large_64bit_integer_origins(
        self,
        dtype: type[np.integer],
        origin: int,
        class_agnostic: bool,
        overlap_metric: OverlapMetric,
    ) -> None:
        """NMM merges overlapping narrow 64-bit boxes identically to origin=0."""
        boxes_zero = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=dtype)
        boxes_large = np.array(
            [
                [origin, origin, origin + 10, origin + 10],
                [origin + 1, origin + 1, origin + 11, origin + 11],
            ],
            dtype=dtype,
        )
        confidence = np.array([0.9, 0.7], dtype=np.float32)
        class_id = np.array([0, 0], dtype=int)

        expected = Detections(
            xyxy=boxes_zero, confidence=confidence, class_id=class_id
        ).with_nmm(
            threshold=0.5,
            class_agnostic=class_agnostic,
            overlap_metric=overlap_metric,
        )
        result = Detections(
            xyxy=boxes_large, confidence=confidence, class_id=class_id
        ).with_nmm(
            threshold=0.5,
            class_agnostic=class_agnostic,
            overlap_metric=overlap_metric,
        )

        assert len(result) == 1
        assert result.confidence is not None
        assert expected.confidence is not None
        np.testing.assert_allclose(result.confidence, expected.confidence)
        assert result.xyxy.dtype == dtype
        np.testing.assert_array_equal(
            result.xyxy,
            np.array([[origin, origin, origin + 11, origin + 11]], dtype=dtype),
        )

    @pytest.mark.parametrize(
        ("dtype", "origin"),
        [
            pytest.param(np.int64, 2**60, id="int64"),
            pytest.param(np.uint64, 2**60, id="uint64"),
        ],
    )
    def test_distinct_area_narrow_boxes_merge_with_exact_area_weights(
        self, dtype: type[np.integer], origin: int
    ) -> None:
        """Distinct-area narrow 64-bit boxes merge with exact area-weighted score."""
        boxes = np.array(
            [
                [origin, origin, origin + 20, origin + 10],
                [origin, origin, origin + 10, origin + 10],
            ],
            dtype=dtype,
        )
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.6], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
        )

        result = detections.with_nmm(threshold=0.5)

        assert len(result) == 1
        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, [0.8])
        assert result.xyxy.dtype == dtype
        np.testing.assert_array_equal(result.xyxy, boxes[:1])

    def test_multi_origin_int64_clusters_merge_separately(self) -> None:
        """Clusters at negative and positive large int64 origins merge separately."""
        neg = -(2**60)
        pos = 2**60
        boxes = np.array(
            [
                [neg, 0, neg + 10, 10],
                [neg + 1, 1, neg + 11, 11],
                [pos, 0, pos + 10, 10],
                [pos + 1, 1, pos + 11, 11],
            ],
            dtype=np.int64,
        )
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.7, 0.85, 0.65], dtype=np.float32),
            class_id=np.array([0, 0, 0, 0], dtype=int),
        )

        result = detections.with_nmm(threshold=0.5)

        assert len(result) == 2
        assert result.xyxy.dtype == np.int64
        np.testing.assert_array_equal(
            result.xyxy,
            np.array(
                [[neg, 0, neg + 11, 11], [pos, 0, pos + 11, 11]],
                dtype=np.int64,
            ),
        )

    @pytest.mark.parametrize(
        "dtype",
        [pytest.param(np.int64, id="int64"), pytest.param(np.uint64, id="uint64")],
    )
    @pytest.mark.parametrize(
        "shift_x",
        [
            pytest.param(10, id="edge-touching"),
            pytest.param(20, id="disjoint"),
        ],
    )
    def test_disjoint_and_edge_touching_narrow_boxes_do_not_merge(
        self, dtype: type[np.integer], shift_x: int
    ) -> None:
        """Edge-touching and disjoint narrow 64-bit boxes stay separate."""
        origin = 2**60
        boxes = np.array(
            [
                [origin, origin, origin + 10, origin + 10],
                [origin + shift_x, origin, origin + shift_x + 10, origin + 10],
            ],
            dtype=dtype,
        )
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.7], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
        )

        result = detections.with_nmm(threshold=0.5)

        assert len(result) == 2
        assert result.xyxy.dtype == dtype
        np.testing.assert_array_equal(result.xyxy, boxes)

    @pytest.mark.parametrize(
        "dtype",
        [pytest.param(np.int64, id="int64"), pytest.param(np.uint64, id="uint64")],
    )
    def test_merged_pair_and_singleton_at_large_origin_preserve_integer_xyxy(
        self, dtype: type[np.integer]
    ) -> None:
        """Merged pairs and disjoint singletons both keep exact 64-bit integer xyxy."""
        origin = 2**60
        boxes = np.array(
            [
                [origin, origin, origin + 10, origin + 10],
                [origin + 1, origin + 1, origin + 11, origin + 11],
                [origin + 100, origin + 100, origin + 110, origin + 110],
            ],
            dtype=dtype,
        )
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.7, 0.5], dtype=np.float32),
            class_id=np.array([0, 0, 0], dtype=int),
        )

        result = detections.with_nmm(threshold=0.5)

        expected_xyxy = np.array(
            [
                [origin, origin, origin + 11, origin + 11],
                [origin + 100, origin + 100, origin + 110, origin + 110],
            ],
            dtype=dtype,
        )
        assert len(result) == 2
        assert result.xyxy.dtype == dtype
        np.testing.assert_array_equal(result.xyxy, expected_xyxy)

    @pytest.mark.parametrize(
        "dtype",
        [pytest.param(np.int64, id="int64"), pytest.param(np.uint64, id="uint64")],
    )
    @pytest.mark.parametrize(
        ("class_agnostic", "expected_len"),
        [
            pytest.param(False, 2, id="class-aware"),
            pytest.param(True, 1, id="class-agnostic"),
        ],
    )
    def test_different_class_overlapping_narrow_boxes_at_large_origin(
        self,
        dtype: type[np.integer],
        class_agnostic: bool,
        expected_len: int,
    ) -> None:
        """Different-class narrow 64-bit boxes merge only when class-agnostic."""
        origin = 2**60
        boxes = np.array(
            [
                [origin, origin, origin + 10, origin + 10],
                [origin + 1, origin + 1, origin + 11, origin + 11],
            ],
            dtype=dtype,
        )
        detections = Detections(
            xyxy=boxes,
            confidence=np.array([0.9, 0.7], dtype=np.float32),
            class_id=np.array([0, 1], dtype=int),
        )

        result = detections.with_nmm(threshold=0.5, class_agnostic=class_agnostic)

        assert len(result) == expected_len

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    def test_zero_threshold_keeps_disjoint_detections_unchanged(
        self, kind: str
    ) -> None:
        """Disjoint same-class detections are not merged at threshold 0."""
        detections = _make_rectangle_detections(
            kind, [[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210]]
        )

        result = detections.with_nmm(threshold=0.0)

        assert len(result) == 3
        np.testing.assert_array_equal(result.xyxy, detections.xyxy)
        assert result.confidence is not None
        assert detections.confidence is not None
        np.testing.assert_allclose(result.confidence, detections.confidence)

    @pytest.mark.parametrize("kind", ["box", "dense-mask", "compact-mask", "obb"])
    def test_zero_threshold_merges_detections_with_any_overlap(self, kind: str) -> None:
        """A pair sharing a single pixel of area is still merged at threshold 0."""
        detections = _make_rectangle_detections(
            kind, [[0, 0, 10, 10], [9, 9, 19, 19], [100, 100, 110, 110]]
        )

        result = detections.with_nmm(threshold=0.0)

        assert len(result) == 2
        assert [0, 0, 19, 19] in result.xyxy.tolist()
        assert [100, 100, 110, 110] in result.xyxy.tolist()


def _disjoint_mask_detections() -> Detections:
    """Two heavily overlapping boxes whose masks do not touch."""
    masks = np.zeros((2, 20, 20), dtype=bool)
    masks[0, 0:10, 0:5] = True
    masks[1, 0:10, 6:11] = True
    return Detections(
        xyxy=np.array([[0, 0, 10, 10], [1, 0, 11, 10]], dtype=np.float32),
        mask=masks,
        confidence=np.array([0.9, 0.8], dtype=np.float32),
        class_id=np.array([0, 0], dtype=int),
    )


def _x_pattern_obb_detections() -> Detections:
    """Two crossed oriented boxes whose envelopes overlap heavily."""
    return _make_obb_detections(
        [_rotated_rect(50, 50, 100, 10, +45), _rotated_rect(50, 50, 100, 10, -45)],
        [0.9, 0.85],
        [0, 0],
    )


def _masked_x_pattern_obb_detections() -> Detections:
    """Give crossed oriented boxes identical masks inside their coincident envelopes."""
    detections = _x_pattern_obb_detections()
    masks = np.zeros((2, 100, 100), dtype=bool)
    masks[:, 45:55, 45:55] = True
    detections.mask = masks
    return detections


def _nested_detections(kind: str) -> Detections:
    """A 5x5 box inside a 10x10 box, as boxes, masks or oriented boxes."""
    arguments: dict[str, object] = {
        "xyxy": np.array([[0, 0, 10, 10], [0, 0, 5, 5]], dtype=np.float32),
        "confidence": np.array([0.9, 0.8], dtype=np.float32),
        "class_id": np.array([0, 0], dtype=int),
    }
    if kind == "mask":
        masks = np.zeros((2, 20, 20), dtype=bool)
        masks[0, :10, :10] = True
        masks[1, :5, :5] = True
        arguments["mask"] = masks
    elif kind == "obb":
        arguments["data"] = {
            ORIENTED_BOX_COORDINATES: np.stack(
                [_rotated_rect(5, 5, 10, 10, 0), _rotated_rect(2.5, 2.5, 5, 5, 0)]
            )
        }
    return Detections(**arguments)  # type: ignore[arg-type]


class TestOverlapOn:
    """`overlap_on` picks the geometry `with_nms`, `with_soft_nms`, `with_nmm` use."""

    @pytest.mark.parametrize("method", ["with_nms", "with_nmm"])
    @pytest.mark.parametrize(
        ("build_detections", "overlap_on", "expected_len"),
        [
            # Disjoint masks inside overlapping boxes: mask overlap keeps both
            # detections, box overlap collapses them.
            pytest.param(_disjoint_mask_detections, None, 2, id="disjoint-masks-auto"),
            pytest.param(
                _disjoint_mask_detections, "mask", 2, id="disjoint-masks-mask"
            ),
            pytest.param(
                _disjoint_mask_detections, "MASK", 2, id="disjoint-masks-upper-mask"
            ),
            pytest.param(
                _disjoint_mask_detections,
                OverlapOn.MASK,
                2,
                id="disjoint-masks-enum-mask",
            ),
            pytest.param(_disjoint_mask_detections, "box", 1, id="disjoint-masks-box"),
            pytest.param(
                _disjoint_mask_detections, "BOX", 1, id="disjoint-masks-upper-box"
            ),
            pytest.param(
                _disjoint_mask_detections,
                OverlapOn.BOX,
                1,
                id="disjoint-masks-enum-box",
            ),
            # Crossed oriented boxes both survive, as box overlap is oriented.
            pytest.param(_x_pattern_obb_detections, None, 2, id="crossed-obb-auto"),
            pytest.param(_x_pattern_obb_detections, "box", 2, id="crossed-obb-box"),
            pytest.param(
                _x_pattern_obb_detections,
                OverlapOn.BOX,
                2,
                id="crossed-obb-enum-box",
            ),
            # Only oriented overlap keeps both when masks and envelopes coincide.
            pytest.param(
                _masked_x_pattern_obb_detections, None, 1, id="masked-obb-auto"
            ),
            pytest.param(
                _masked_x_pattern_obb_detections, "mask", 1, id="masked-obb-mask"
            ),
            pytest.param(
                _masked_x_pattern_obb_detections, "box", 2, id="masked-obb-box"
            ),
        ],
    )
    def test_overlap_geometry_determines_survivors(
        self,
        method: str,
        build_detections: Callable[[], Detections],
        overlap_on: OverlapOn | str | None,
        expected_len: int,
    ) -> None:
        """`overlap_on` geometry decides how many detections survive."""
        detections = build_detections()

        result = getattr(detections, method)(threshold=0.5, overlap_on=overlap_on)

        assert len(result) == expected_len

    @pytest.mark.parametrize(
        ("overlap_on", "expected_decay"),
        [(None, False), ("mask", False), ("box", True), (OverlapOn.BOX, True)],
    )
    def test_soft_nms_selects_overlap_geometry(
        self, overlap_on: OverlapOn | str | None, expected_decay: bool
    ) -> None:
        """Soft-NMS decays the lower score only when overlap is measured on boxes."""
        detections = _disjoint_mask_detections()

        result = detections.with_soft_nms(overlap_on=overlap_on)

        assert result.confidence is not None
        assert bool(result.confidence[1] < 0.8 - 1e-6) is expected_decay

    def test_box_overlap_keeps_masks_of_survivors(self) -> None:
        """NMS on boxes carries the surviving detection's mask through."""
        detections = _disjoint_mask_detections()

        result = detections.with_nms(threshold=0.5, overlap_on="box")

        assert detections.mask is not None
        assert result.mask is not None
        np.testing.assert_array_equal(result.mask, detections.mask[:1])

    def test_nmm_on_boxes_unions_masks_of_merge_group(self) -> None:
        """NMM grouped on boxes still unions the masks of each merge group."""
        detections = _disjoint_mask_detections()

        result = detections.with_nmm(threshold=0.5, overlap_on="box")

        assert detections.mask is not None
        assert result.mask is not None
        np.testing.assert_array_equal(
            result.mask, (detections.mask[0] | detections.mask[1])[None]
        )

    @pytest.mark.parametrize(
        ("overlap_on", "overlap"),
        [
            pytest.param(None, 1.0, id="auto-uses-mask"),
            pytest.param("mask", 1.0, id="mask-ignores-boxes"),
            pytest.param("box", 1 / 19, id="box-uses-oriented-boxes"),
        ],
    )
    def test_mixed_geometry_selection_decays_scores_by_expected_overlap(
        self, overlap_on: str | None, overlap: float
    ) -> None:
        """Crossed 100-by-10 boxes share a 10-by-10 square and identical masks."""
        detections = _masked_x_pattern_obb_detections()
        expected_scores = [0.9, 0.85 * np.exp(-(overlap**2) / 0.5)]

        result = detections.with_soft_nms(overlap_on=overlap_on)

        assert result.confidence is not None
        np.testing.assert_allclose(result.confidence, expected_scores, rtol=1e-5)

    @pytest.mark.parametrize("method", ["with_nms", "with_soft_nms", "with_nmm"])
    @pytest.mark.parametrize("overlap_on", ["mask", OverlapOn.MASK])
    def test_mask_overlap_requires_masks(
        self, method: str, overlap_on: OverlapOn | str
    ) -> None:
        """Asking for mask overlap on mask-less detections raises."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0], dtype=int),
        )

        with pytest.raises(ValueError, match=r"requires `Detections\.mask`"):
            getattr(detections, method)(overlap_on=overlap_on)

    @pytest.mark.parametrize("method", ["with_nms", "with_soft_nms", "with_nmm"])
    def test_rejects_unknown_value_even_for_empty_detections(self, method: str) -> None:
        """An invalid `overlap_on` raises before the empty-input early return."""
        detections = Detections.empty()

        with pytest.raises(ValueError, match="Invalid value"):
            getattr(detections, method)(overlap_on="polygon")

    @pytest.mark.parametrize("method", ["with_nms", "with_soft_nms", "with_nmm"])
    def test_empty_detections_skip_missing_mask_error(self, method: str) -> None:
        """Mask overlap on empty detections returns them, as the default does."""
        detections = Detections.empty()

        result = getattr(detections, method)(overlap_on="mask")

        assert result is detections


class TestSoftNmsOverlapMetric:
    """`with_soft_nms(overlap_metric=...)` measures overlap on every geometry."""

    @pytest.mark.parametrize("kind", ["box", "mask", "obb"])
    @pytest.mark.parametrize(
        ("overlap_metric", "overlap"),
        [
            (OverlapMetric.IOU, 0.25),
            ("ios", 1.0),
            (OverlapMetric.IOS, 1.0),
        ],
    )
    def test_decay_follows_overlap_metric(
        self, kind: str, overlap_metric: OverlapMetric | str, overlap: float
    ) -> None:
        """A box inside a larger one has IoU 0.25 and IoS 1.0, so decays differ."""
        detections = _nested_detections(kind)

        result = detections.with_soft_nms(sigma=0.5, overlap_metric=overlap_metric)

        assert result.confidence is not None
        assert result.confidence[0] == pytest.approx(0.9)
        assert result.confidence[1] == pytest.approx(
            0.8 * np.exp(-(overlap**2) / 0.5), rel=1e-4
        )

    def test_default_metric_is_iou(self) -> None:
        """Omitting `overlap_metric` keeps the IoU decay of earlier releases."""
        detections = _nested_detections("box")

        result = detections.with_soft_nms(sigma=0.5)

        assert result.confidence is not None
        assert result.confidence[1] == pytest.approx(
            0.8 * np.exp(-(0.25**2) / 0.5), rel=1e-4
        )


@pytest.mark.parametrize("method", ["with_nms", "with_nmm"])
@pytest.mark.parametrize("kind", ["box", "mask", "obb"])
@pytest.mark.parametrize(
    ("overlap_metric", "expected_len"),
    [("iou", 2), ("IOU", 2), ("ios", 1), ("IOS", 1)],
)
def test_string_metric_selects_overlap_measure(
    method: str, kind: str, overlap_metric: str, expected_len: int
) -> None:
    """A box inside a larger one survives IoU 0.25 but not IoS 1.0."""
    detections = _nested_detections(kind)

    result = getattr(detections, method)(threshold=0.5, overlap_metric=overlap_metric)

    assert len(result) == expected_len
