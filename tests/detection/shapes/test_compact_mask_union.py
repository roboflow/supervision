"""Exact compact unions and NMM without full-frame mask materialization."""

from collections.abc import Callable
from typing import NoReturn
from unittest.mock import Mock, patch

import numpy as np
import pytest

from supervision import Detections, InferenceSlicer, OverlapFilter, OverlapMetric
from supervision.detection.core import _merge_detection_group
from supervision.detection.shapes.compact_mask import (
    CompactMask,
    _compact_mask_union,
    _dense_union,
    _foreground_column_spans,
    _should_union_densely,
)
from supervision.detection.shapes.converters import _rle_counts_to_mask, mask_to_xyxy


def _fail_on_decode(*_args: object, **_kwargs: object) -> NoReturn:
    """Fail the test when a path that must stay sparse decodes pixels."""
    raise AssertionError("unexpected mask decode")


_forbid_to_dense = patch.object(CompactMask, "to_dense", new=_fail_on_decode)
_forbid_crop = patch.object(CompactMask, "crop", new=_fail_on_decode)
_forbid_rle_decode = patch(
    "supervision.detection.shapes.compact_mask._rle_counts_to_mask", new=_fail_on_decode
)
_spy_dense_union = patch(
    "supervision.detection.shapes.compact_mask._dense_union", wraps=_dense_union
)
_spy_rle_decode = patch(
    "supervision.detection.shapes.compact_mask._rle_counts_to_mask",
    wraps=_rle_counts_to_mask,
)


class TestCompactMaskUnion:
    """Union sparse crop RLEs without decoding, matching a dense reference.

    Fragmented (checkerboard) cases in this class exercise the dense fallback, which
    does decode bounded crop-local buffers by design; the guards below prevent decoding
    the entire collection into an N-mask dense stack.
    """

    @pytest.mark.parametrize(
        "forced_dense",
        [
            pytest.param(False, id="interval"),
            pytest.param(True, id="dense"),
            pytest.param(None, id="auto"),
        ],
    )
    @pytest.mark.parametrize("count", [0, 1, 7])
    @pytest.mark.parametrize(
        "density", [0.0, 0.1, 0.5, 1.0, pytest.param(None, id="checkerboard")]
    )
    @pytest.mark.parametrize("loose_crops", [False, True])
    @pytest.mark.parametrize(
        "block_offset",
        [
            pytest.param(None, id="random-position"),
            pytest.param((0, 0), id="top-left-edge"),
            pytest.param((0, 26), id="top-right-edge"),
            pytest.param((20, 0), id="bottom-left-edge"),
            pytest.param((20, 26), id="bottom-right-edge"),
        ],
    )
    @_spy_dense_union
    def test_matches_dense_reference(
        self,
        dense_union: Mock,
        forced_dense: bool | None,
        count: int,
        density: float | None,
        loose_crops: bool,
        block_offset: tuple[int, int] | None,
    ) -> None:
        """Match NumPy unions on forced interval, forced dense and natural dispatch.

        Natural dispatch picks one path per input from its estimated interval work and
        the 16 Mi-pixel cap. Forcing each strategy covers both paths for every input,
        while ``None`` keeps the natural decision.
        """
        rng = np.random.default_rng(104)
        dense = np.zeros((count, 31, 43), dtype=bool)
        for index in range(count):
            y, x = rng.integers(0, 20, size=2) if block_offset is None else block_offset
            if density is None:
                crop = (np.indices((11, 17)).sum(axis=0) + index) % 2 == 0
            else:
                crop = rng.random((11, 17)) < density
            dense[index, y : y + 11, x : x + 17] = crop
        boxes = mask_to_xyxy(dense)
        if loose_crops:
            boxes = np.tile([0, 0, 42, 30], (count, 1))
        compact = CompactMask.from_dense(dense, boxes, (31, 43))
        original_rles = [rle.copy() for rle in compact._rles]
        expected = np.any(dense, axis=0, keepdims=True)
        dispatch_patch = (
            {"wraps": _should_union_densely}
            if forced_dense is None
            else {"return_value": forced_dense}
        )

        with (
            _forbid_to_dense,
            _forbid_crop,
            patch(
                "supervision.detection.shapes.compact_mask._should_union_densely",
                **dispatch_patch,
            ),
        ):
            result = _compact_mask_union([compact])

        if forced_dense is not None:
            assert dense_union.call_count == int(forced_dense)
        np.testing.assert_array_equal(result.to_dense(), expected)
        assert result.image_shape == (31, 43)
        assert len(result) == 1
        assert result._rles[0].dtype == np.int32
        for original, current in zip(original_rles, compact._rles):
            np.testing.assert_array_equal(current, original)
        if expected.any():
            np.testing.assert_array_equal(result.bbox_xyxy, mask_to_xyxy(expected))

    @pytest.mark.parametrize(
        ("rectangles", "expected_crop_shapes"),
        [
            pytest.param(
                [(2, 3, 3, 4), (8, 6, 9, 7)],
                [[1, 1], [1, 1]],
                id="single-pixel-crops",
            ),
            pytest.param(
                [(2, 1, 5, 3), (4, 2, 7, 7), (1, 6, 4, 9)],
                [[2, 3], [5, 3], [3, 3]],
                id="different-crop-heights",
            ),
            pytest.param(
                [(2, 1, 5, 3), None, (4, 2, 7, 7)],
                [[2, 3], [1, 1], [5, 3]],
                id="foreground-with-all-background-mask",
            ),
        ],
    )
    def test_matches_dense_reference_for_explicit_crops(
        self,
        rectangles: list[tuple[int, int, int, int] | None],
        expected_crop_shapes: list[list[int]],
    ) -> None:
        """Match NumPy unions for single pixels, unequal heights and empty masks."""
        dense = np.zeros((len(rectangles), 10, 12), dtype=bool)
        for index, rectangle in enumerate(rectangles):
            if rectangle is not None:
                x1, y1, x2, y2 = rectangle
                dense[index, y1:y2, x1:x2] = True
        compact = CompactMask.from_dense(dense, mask_to_xyxy(dense), (10, 12))
        np.testing.assert_array_equal(compact._crop_shapes, expected_crop_shapes)
        expected = np.any(dense, axis=0, keepdims=True)

        with _forbid_to_dense, _forbid_crop:
            result = _compact_mask_union([compact])

        np.testing.assert_array_equal(result.to_dense(), expected)
        np.testing.assert_array_equal(result.bbox_xyxy, mask_to_xyxy(expected))
        np.testing.assert_array_equal(result.area, expected.sum(axis=(1, 2)))

    @_forbid_to_dense
    @_forbid_crop
    def test_encodes_distant_pixels_with_long_background_runs(self) -> None:
        """A union crop larger than int32 stays sparse and preserves RLE parity."""
        compact = CompactMask(
            rles=[np.array([0, 1], dtype=np.int32)] * 2,
            crop_shapes=np.ones((2, 2), dtype=np.int32),
            offsets=np.array([[0, 0], [99_999, 99_999]], dtype=np.int32),
            image_shape=(100_000, 100_000),
        )

        result = _compact_mask_union([compact])

        rle = result._rles[0]
        assert rle.dtype == np.int32
        assert np.all(rle >= 0)
        assert int(rle.sum(dtype=np.int64)) == 10_000_000_000
        assert result.area.tolist() == [2]
        assert len(rle) < 20
        ends = np.cumsum(rle, dtype=np.int64)
        nonempty_foreground = (np.arange(len(rle)) % 2 == 1) & (rle > 0)
        np.testing.assert_array_equal(ends[nonempty_foreground], [1, 10_000_000_000])

    @_forbid_to_dense
    @_forbid_crop
    def test_splits_foreground_run_larger_than_int32(self) -> None:
        """Adjacent solid crops form a huge foreground run without pixel allocation."""
        compact = CompactMask(
            rles=[np.array([0, 1_250_000_000], dtype=np.int32)] * 2,
            crop_shapes=np.array([[50_000, 25_000]] * 2, dtype=np.int32),
            offsets=np.array([[0, 0], [25_000, 0]], dtype=np.int32),
            image_shape=(50_000, 50_000),
        )

        result = _compact_mask_union([compact])

        assert result.area.tolist() == [2_500_000_000]
        assert result._rles[0].tolist() == [0, 2_147_483_647, 0, 352_516_353]
        assert result._crop_shapes.tolist() == [[50_000, 50_000]]

    @pytest.mark.parametrize("operation", ["to_dense", "crop", "repack"])
    @pytest.mark.parametrize(
        ("rle", "expected_crop"),
        [
            pytest.param(
                [0, 5, 0, 5, 0, 2],
                [[True] * 4] * 3,
                id="split-foreground",
            ),
            pytest.param(
                [0, 1, 5, 0, 5, 1],
                [
                    [True, False, False, False],
                    [False, False, False, False],
                    [False, False, False, True],
                ],
                id="split-background",
            ),
        ],
    )
    def test_preserves_split_run_pixels(
        self, operation: str, rle: list[int], expected_crop: list[list[bool]]
    ) -> None:
        """Zero-length separators preserve pixels across decoding and repacking."""
        compact = CompactMask(
            rles=[np.array(rle, dtype=np.int32)],
            crop_shapes=np.array([[3, 4]], dtype=np.int32),
            offsets=np.array([[2, 1]], dtype=np.int32),
            image_shape=(6, 8),
        )
        expected = np.zeros((1, 6, 8), dtype=bool)
        expected[0, 1:4, 2:6] = expected_crop
        if operation == "crop":
            expected = np.array(expected_crop, dtype=bool)

        if operation == "crop":
            result = compact.crop(0)
        elif operation == "repack":
            result = compact.repack().to_dense()
        else:
            result = compact.to_dense()

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.bool_

    @pytest.mark.parametrize(
        ("second_offset_y", "expected_rle"),
        [
            pytest.param(1, [0, 2], id="exact-touch"),
            pytest.param(2, [0, 1, 1, 1], id="one-pixel-gap"),
        ],
    )
    @patch(
        "supervision.detection.shapes.compact_mask._should_union_densely",
        new=Mock(return_value=False),
    )
    def test_canonicalizes_interval_boundaries(
        self, second_offset_y: int, expected_rle: list[int]
    ) -> None:
        """Merge touching intervals while retaining a real one-pixel background gap.

        Two 1x1 crops give four runs over at most three bbox pixels, which would
        otherwise dispatch to the dense fallback and never exercise this function's
        interval boundary-merge logic at all. Pin the interval path explicitly so the
        test still means what it says.
        """
        compact = CompactMask(
            rles=[np.array([0, 1], dtype=np.int32)] * 2,
            crop_shapes=np.ones((2, 2), dtype=np.int32),
            offsets=np.array([[0, 0], [0, second_offset_y]], dtype=np.int32),
            image_shape=(3, 1),
        )

        result = _compact_mask_union([compact])

        assert result._rles[0].tolist() == expected_rle
        assert result._crop_shapes.tolist() == [[second_offset_y + 1, 1]]


class TestUnionDenseFallback:
    """Choose between interval and bounded dense unions using estimated work."""

    @staticmethod
    def _make_compact(
        pattern: str, size: int, image_size: int | None = None
    ) -> CompactMask:
        """Build a single (size, size) mask, either fully solid or checkerboard."""
        crop = np.ones((size, size), dtype=bool)
        if pattern == "checkerboard":
            crop = np.indices(crop.shape).sum(axis=0) % 2 == 0
        image_size = image_size or size
        return CompactMask.from_dense(
            crop[None], np.array([[0, 0, size - 1, size - 1]]), (image_size, image_size)
        )

    @pytest.mark.parametrize(
        ("pattern", "expected"),
        [
            pytest.param("solid", False, id="solid-stays-interval"),
            pytest.param("checkerboard", True, id="checkerboard-goes-dense"),
        ],
    )
    def test_should_union_densely_reads_fragmentation(
        self, pattern: str, expected: bool
    ) -> None:
        """A 40x40 checkerboard favors dense union; its solid control favors intervals.

        Both crops fit the pixel cap. RLE length plus crop width exceeds one sixteenth
        of the bbox area for the checkerboard, but not the solid crop.
        """
        compact = self._make_compact(pattern, size=40, image_size=42)

        result = _should_union_densely([compact], bbox_width=40, bbox_height=40)

        assert result is expected

    @pytest.mark.parametrize(("budget", "expected"), [(1599, False), (1600, True)])
    def test_should_union_densely_respects_memory_cap(
        self, budget: int, expected: bool
    ) -> None:
        """A fragmented union uses dense storage only when it fits the pixel budget."""
        compact = self._make_compact("checkerboard", size=40)

        with patch(
            "supervision.detection.shapes.compact_mask._DENSE_FALLBACK_MAX_PIXELS",
            budget,
        ):
            result = _should_union_densely([compact], bbox_width=40, bbox_height=40)

        assert result is expected

    def test_should_union_densely_counts_one_interval_per_line_crop(self) -> None:
        """Loose crops holding one full-height line each stay on the interval path.

        Each 64x64 crop costs 64 decoded pixels per column in the dense path but yields
        one interval, so 32 of them stay far below 64 * 64 / 16 intervals.
        """
        dense = np.zeros((32, 64, 64), dtype=bool)
        dense[np.arange(32), :, np.arange(32)] = True
        boxes = np.tile([0, 0, 63, 63], (32, 1)).astype(np.float32)
        compact = CompactMask.from_dense(dense, boxes, (64, 64))

        result = _should_union_densely([compact], bbox_width=64, bbox_height=64)

        assert result is False

    @pytest.mark.parametrize(
        "layout",
        [
            pytest.param(list, id="one-per-compact-mask"),
            pytest.param(lambda masks: [CompactMask.merge(masks)], id="rows-of-one"),
        ],
    )
    @pytest.mark.parametrize(
        ("patterns", "expected", "exact_counts"),
        [
            pytest.param(("solid", "solid"), False, 0, id="estimate-stays-below"),
            pytest.param(("solid", "solid", "solid"), True, 3, id="settled-by-last"),
            pytest.param(
                ("solid", "checkerboard", "solid"), True, 2, id="settled-by-second"
            ),
            pytest.param(
                ("checkerboard", "checkerboard", "checkerboard"),
                True,
                1,
                id="settled-by-first",
            ),
        ],
    )
    def test_should_union_densely_stops_at_the_mask_that_settles_it(
        self,
        patterns: tuple[str, ...],
        expected: bool,
        exact_counts: int,
        layout: Callable[[list[CompactMask]], list[CompactMask]],
    ) -> None:
        """The exact count ends with the first mask that reaches the threshold.

        A 40x40 bbox allows 100 intervals. A solid crop adds 40 and a checkerboard 800,
        counted in list order, whether each mask is its own CompactMask or all of them
        are the rows of one.
        """
        masks = layout([self._make_compact(pattern, size=40) for pattern in patterns])

        with patch(
            "supervision.detection.shapes.compact_mask._foreground_column_spans",
            wraps=_foreground_column_spans,
        ) as spans:
            result = _should_union_densely(masks, bbox_width=40, bbox_height=40)

        assert result is expected
        assert spans.call_count == exact_counts

    def test_should_union_densely_sums_crop_widths_without_overflow(self) -> None:
        """128 crops of width 2**24 reach dense even where int32 sums would wrap."""
        rles = [np.array([0, 2**24], dtype=np.int32) for _ in range(128)]
        compact = CompactMask(
            rles,
            np.tile([1, 2**24], (128, 1)).astype(np.int32),
            np.zeros((128, 2), dtype=np.int32),
            (1, 2**24),
        )
        int32_widths = compact._crop_shapes[:, 1].sum(dtype=np.int32)

        result = _should_union_densely([compact], bbox_width=2**24, bbox_height=1)

        assert int32_widths < 0
        assert result is True

    def test_should_union_densely_accepts_bounded_full_image_bbox(self) -> None:
        """A bounded full-image checkerboard avoids expensive interval expansion."""
        compact = self._make_compact("checkerboard", size=40)

        result = _should_union_densely([compact], bbox_width=40, bbox_height=40)

        assert result is True

    @_spy_dense_union
    def test_loose_sparse_crop_stays_on_interval_path(self, dense_union: Mock) -> None:
        """A 4x4096 crop holding one pixel must not be sent to the dense fallback.

        The crop width alone exceeds one sixteenth of the bbox area, but a single
        foreground pixel can emit only one interval, so interval union stays cheap.
        """
        dense = np.zeros((1, 4, 4096), dtype=bool)
        dense[0, 2, 1000] = True
        loose_box = np.array([[0, 0, 4095, 3]], dtype=np.float32)
        compact = CompactMask.from_dense(dense, loose_box, (4, 4096))
        assert compact._crop_shapes.tolist() == [[4, 4096]]

        result = _compact_mask_union([compact])

        dense_union.assert_not_called()
        np.testing.assert_array_equal(result.to_dense(), dense)

    @pytest.mark.parametrize(("area_offset", "expected"), [(0, True), (1, False)])
    @patch(
        "supervision.detection.shapes.compact_mask._DENSE_FALLBACK_WORK_PER_BBOX_PIXEL",
        new=1.0,
    )
    def test_should_union_densely_threshold_is_inclusive(
        self, area_offset: int, expected: bool
    ) -> None:
        """Interval work equal to the threshold goes dense; one pixel more stays.

        With the ratio patched to 1 the threshold equals the bbox area. The solid crop
        yields one interval per column, so the exact count sits on the threshold at
        offset 0, while the cheap pass (RLE length plus crop width) exceeds it.
        """
        compact = self._make_compact("solid", size=40)
        work = int(compact._crop_shapes[0, 1])

        result = _should_union_densely(
            [compact], bbox_width=work + area_offset, bbox_height=1
        )

        assert result is expected

    def test_full_image_bbox_uses_bounded_dense_union(self) -> None:
        """An image-sized checkerboard retains exact pixels without an N-mask stack."""
        compact = self._make_compact("checkerboard", size=40)
        expected = compact.to_dense()

        with _forbid_to_dense, _spy_rle_decode as decode_spy:
            result = _compact_mask_union([compact])

        decode_spy.assert_called_once()
        np.testing.assert_array_equal(result.to_dense(), expected)

    def test_dense_fallback_matches_interval_result(self) -> None:
        """Dense and interval paths agree on a checkerboard union's pixels and crop.

        Forces each path in turn via monkeypatching so a future change to the dispatch
        threshold cannot silently make both paths run the same way without anyone
        noticing the comparison stopped being meaningful. A spy on the dense path's own
        decode call proves each branch actually ran as forced, rather than both patches
        being inert and the comparison passing vacuously.
        """
        compact = self._make_compact("checkerboard", size=20)
        expected_dense = compact.to_dense()

        with (
            patch(
                "supervision.detection.shapes.compact_mask._should_union_densely",
                return_value=True,
            ),
            patch(
                "supervision.detection.shapes.compact_mask._rle_counts_to_mask",
                wraps=_rle_counts_to_mask,
            ) as decode_spy,
        ):
            via_dense = _compact_mask_union([compact])
            decode_spy.assert_called_once()
        with (
            patch(
                "supervision.detection.shapes.compact_mask._should_union_densely",
                return_value=False,
            ),
            patch(
                "supervision.detection.shapes.compact_mask._rle_counts_to_mask",
                wraps=_rle_counts_to_mask,
            ) as decode_spy,
        ):
            via_interval = _compact_mask_union([compact])
            decode_spy.assert_not_called()

        np.testing.assert_array_equal(via_dense.to_dense(), expected_dense)
        np.testing.assert_array_equal(via_interval.to_dense(), expected_dense)
        np.testing.assert_array_equal(via_dense.bbox_xyxy, via_interval.bbox_xyxy)
        assert via_dense._crop_shapes.tolist() == via_interval._crop_shapes.tolist()


class TestCompactMaskNmmUnion:
    """Compact and dense NMM produce identical groups, masks and metadata."""

    @pytest.mark.parametrize("height", [1, 8, 32])
    @_spy_dense_union
    def test_shallow_solid_masks_use_bounded_dense_union(
        self, dense_union: Mock, height: int
    ) -> None:
        """Wide foreground runs avoid expensive per-column interval expansion."""
        dense = np.ones((3, height, 8192), dtype=bool)
        detections = Detections(
            xyxy=mask_to_xyxy(dense).astype(float),
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.zeros(3, dtype=int),
            mask=CompactMask.from_dense(dense, mask_to_xyxy(dense), (height, 8192)),
        )

        with _forbid_to_dense:
            result = detections.with_nmm(threshold=0.5)

        # Only the final reduction: matching holds its union on a dense canvas.
        assert dense_union.call_count == 1
        assert isinstance(result.mask, CompactMask)
        assert isinstance(detections.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), dense[:1])
        np.testing.assert_array_equal(detections.mask.to_dense(), dense)

    @pytest.mark.parametrize("band_height", [1, 4, 8])
    @_spy_dense_union
    def test_mixed_complexity_uses_bounded_dense_union(
        self, dense_union: Mock, band_height: int
    ) -> None:
        """Solid masks cannot hide a fragmented member's interval allocation cost."""
        dense = np.ones((3, 32, 32), dtype=bool)
        dense[1] = ((np.arange(32) // band_height) % 2 == 0)[:, None]
        detections = Detections(
            xyxy=mask_to_xyxy(dense).astype(float),
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.zeros(3, dtype=int),
            mask=CompactMask.from_dense(dense, mask_to_xyxy(dense), (32, 32)),
        )

        with _forbid_to_dense:
            result = detections.with_nmm(threshold=0.5)

        # Only the final reduction: matching holds its union on a dense canvas.
        assert dense_union.call_count == 1
        assert isinstance(result.mask, CompactMask)
        assert isinstance(detections.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), dense[:1])
        np.testing.assert_array_equal(detections.mask.to_dense(), dense)

    @pytest.mark.parametrize("overlap_metric", [OverlapMetric.IOU, OverlapMetric.IOS])
    @pytest.mark.parametrize("class_agnostic", [False, True])
    @pytest.mark.parametrize("threshold", [0.0, 0.25, 0.5, 1.0])
    def test_matches_dense_public_output(
        self, overlap_metric: OverlapMetric, class_agnostic: bool, threshold: float
    ) -> None:
        """NMM preserves groups and metadata, including an all-background mask."""
        dense = np.zeros((6, 14, 25), dtype=bool)
        dense[0, 2:8, 2:8] = True
        dense[1, 2:8, 5:11] = True
        dense[2, 2:8, 8:14] = True
        dense[3, 2:8, 5:11] = True
        dense[4, 9:12, 19:23] = True
        # Intentionally smaller detector boxes must not clip the stored masks.
        detections = Detections(
            xyxy=np.array([[3, 3, 5, 5]] * 6, dtype=np.float32),
            confidence=np.array([0.9, 0.8, 0.7, 0.8, 0.6, 0.5]),
            class_id=np.array([0, 0, 0, 1, 1, 0]),
            tracker_id=np.arange(6),
            mask=dense,
            payload={"label": np.array(["a", "b", "c", "d", "e", "all-background"])},
            metadata={"camera": "north"},
        )
        expected = detections.with_nmm(
            threshold=threshold,
            class_agnostic=class_agnostic,
            overlap_metric=overlap_metric,
        )
        compact = detections.to_compact_masks()

        with _forbid_to_dense:
            result = compact.with_nmm(
                threshold=threshold,
                class_agnostic=class_agnostic,
                overlap_metric=overlap_metric,
            )

        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(result.mask.to_dense(), expected.mask)
        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        np.testing.assert_array_equal(result.class_id, expected.class_id)
        np.testing.assert_array_equal(result.tracker_id, expected.tracker_id)
        np.testing.assert_array_equal(result.confidence, expected.confidence)
        np.testing.assert_array_equal(
            result.payload["label"], expected.payload["label"]
        )
        assert result.metadata == expected.metadata
        assert isinstance(compact.mask, CompactMask)
        np.testing.assert_array_equal(compact.mask.to_dense(), dense)
        np.testing.assert_array_equal(compact.xyxy, detections.xyxy)

    def test_final_detection_union_never_decodes(self) -> None:
        """Final group reduction independently avoids full-frame and crop decoding."""
        dense = np.zeros((2, 80, 96), dtype=bool)
        dense[0, 16:40, 8:48] = True
        dense[1, 24:56, 24:72] = True
        detections = Detections(
            xyxy=mask_to_xyxy(dense).astype(float),
            confidence=np.array([0.9, 0.8]),
            class_id=np.array([0, 0]),
            mask=CompactMask.from_dense(dense, mask_to_xyxy(dense), (80, 96)),
        )

        with _forbid_to_dense, _forbid_rle_decode:
            first = detections[0]
            second = detections[1]
            assert isinstance(first, Detections)
            assert isinstance(second, Detections)
            result = _merge_detection_group([first, second])

        assert isinstance(result.mask, CompactMask)
        np.testing.assert_array_equal(
            result.mask.to_dense(), np.any(dense, axis=0)[None]
        )

    def test_large_canvas_keeps_only_local_mask_storage(self) -> None:
        """Tiny duplicates on a 100000-square canvas merge without full images."""
        compact = CompactMask(
            rles=[np.array([0, 64], dtype=np.int32)] * 3,
            crop_shapes=np.array([[8, 8]] * 3, dtype=np.int32),
            offsets=np.array(
                [[90_000, 80_000], [90_002, 80_000], [12, 20]], dtype=np.int32
            ),
            image_shape=(100_000, 100_000),
        )
        detections = Detections(
            xyxy=compact.bbox_xyxy.astype(float),
            confidence=np.array([0.9, 0.8, 0.7]),
            class_id=np.array([0, 0, 0]),
            mask=compact,
        )

        with _forbid_to_dense:
            result = detections.with_nmm(threshold=0.5)

        assert isinstance(result.mask, CompactMask)
        assert result.mask.image_shape == (100_000, 100_000)
        assert result.mask.area.tolist() == [80, 64]
        assert result.mask._crop_shapes.tolist() == [[8, 10], [8, 8]]

    def test_slicer_preserves_compact_masks_through_nmm(self) -> None:
        """Duplicate tile predictions are relocated and merged without dense images."""
        image = np.zeros((16, 24, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(24)

        def callback(tile: np.ndarray) -> Detections:
            """Detect the same world-space object in each overlapping tile."""
            origin_x = int(tile[0, 0, 0])
            mask = np.zeros((1, *tile.shape[:2]), dtype=bool)
            mask[0, 4:9, 10 - origin_x : 14 - origin_x] = True
            return Detections(
                xyxy=mask_to_xyxy(mask).astype(float),
                mask=mask,
                confidence=np.array([0.9]),
                class_id=np.array([0]),
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=(16, 16),
            overlap_wh=(8, 0),
            overlap_filter=OverlapFilter.NON_MAX_MERGE,
            compact_masks=True,
            thread_workers=1,
        )
        expected = np.zeros((1, 16, 24), dtype=bool)
        expected[0, 4:9, 10:14] = True

        with _forbid_to_dense:
            result = slicer(image)

        assert isinstance(result.mask, CompactMask)
        assert len(result) == 1
        np.testing.assert_array_equal(result.mask.to_dense(), expected)
