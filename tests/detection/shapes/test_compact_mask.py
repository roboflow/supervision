"""Unit tests for CompactMask and its private RLE helpers."""

from collections.abc import Callable, Sequence
from contextlib import ExitStack as DoesNotRaise
from typing import Any

import numpy as np
import pytest

from supervision import _cv2 as cv2
from supervision.detection.core import Detections
from supervision.detection.shapes import compact_mask
from supervision.detection.shapes.compact_mask import (
    CompactMask,
    _coco_rle_counts_to_array,
    _crop_coco_rle_counts,
    _foreground_column_spans,
    _nearest_source_index,
    _resize_crop,
    _rle_area,
    _rle_counts_int32,
    _rle_split_cols,
)
from supervision.detection.shapes.converters import (
    _mask_to_rle_counts,
    _rle_counts_to_mask,
    mask_to_rle,
    mask_to_xyxy,
)
from supervision.detection.shapes.masks import (
    calculate_masks_centroids,
    contains_holes,
    contains_multiple_segments,
    move_masks,
)
from tests.helpers import peak_traced_bytes

_INT32_LIMIT = np.iinfo(np.int32).max


def _make_cm(masks: np.ndarray, image_shape: tuple[int, int]) -> CompactMask:
    """Build a CompactMask whose crops equal the full bounding-box extents."""
    num_masks = len(masks)
    img_h, img_w = image_shape
    xyxy = np.tile(np.array([0, 0, img_w, img_h], dtype=np.float32), (num_masks, 1))
    return CompactMask.from_dense(masks, xyxy, image_shape=image_shape)


def _single_rle_mask(
    counts: Sequence[int] | np.ndarray,
    crop_shape: tuple[int, int],
    offset: tuple[int, int] = (0, 0),
    image_shape: tuple[int, int] | None = None,
) -> CompactMask:
    """Build a one-mask compact mask straight from its run lengths.

    Returns a :class:`~supervision.detection.shapes.compact_mask.CompactMask`.
    """
    return CompactMask(
        rles=[np.asanyarray(counts, dtype=np.int32)],
        crop_shapes=np.array([crop_shape], dtype=np.int32),
        offsets=np.array([offset], dtype=np.int32),
        image_shape=crop_shape if image_shape is None else image_shape,
    )


def _repacked_offsets(masks: CompactMask) -> np.ndarray:
    """Return the offsets of the repacked masks."""
    return masks.repack().offsets


def _diagonal_block_masks() -> np.ndarray:
    """Build four 20x20 masks with one 2x2 block each along the diagonal."""
    masks = np.zeros((4, 20, 20), dtype=bool)
    for mask_idx in range(4):
        masks[
            mask_idx,
            mask_idx * 2 : mask_idx * 2 + 2,
            mask_idx * 2 : mask_idx * 2 + 2,
        ] = True
    return masks


def _noise_masks(seed: int, shape: tuple[int, int, int]) -> np.ndarray:
    """Draw boolean noise masks from a seeded generator private to the call."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=shape).astype(bool)


class TestRleHelpers:
    """Tests for _mask_to_rle_counts, _rle_counts_to_mask, and _rle_area.

    Verifies that the private RLE encoding round-trips correctly for a range of mask
    shapes (all-False, all-True, diagonal, L-shape, checkerboard, single-pixel, and
    empty), and that _rle_area matches np.sum on the original boolean array.
    """

    @pytest.mark.parametrize(
        ("options", "stop", "span"),
        [
            pytest.param({}, 12, 3, id="unbounded"),
            pytest.param({"crop_width": 2}, 10, 2, id="clipped"),
        ],
    )
    def test_foreground_column_spans(
        self, options: dict[str, int], stop: int, span: int
    ) -> None:
        """Only an explicit crop width clips a run crossing the right edge."""
        counts = np.array([3, 9], dtype=np.int32)

        starts, stops, columns, spans = _foreground_column_spans(
            rle=counts, crop_height=5, **options
        )

        np.testing.assert_array_equal(starts, [3])
        np.testing.assert_array_equal(stops, [stop])
        np.testing.assert_array_equal(columns, [0])
        np.testing.assert_array_equal(spans, [span])

    @pytest.mark.parametrize(
        ("mask_2d", "description"),
        [
            pytest.param(np.zeros((5, 5), dtype=bool), "all-False", id="all-false"),
            pytest.param(np.ones((5, 5), dtype=bool), "all-True", id="all-true"),
            pytest.param(np.eye(4, dtype=bool), "diagonal", id="diagonal"),
            pytest.param(
                np.array([[True, True, False], [True, False, False]], dtype=bool),
                "L-shape",
                id="l-shape",
            ),
            pytest.param(
                np.indices((4, 4)).sum(axis=0) % 2 == 0,
                "checkerboard",
                id="checkerboard",
            ),
            pytest.param(
                np.zeros((1, 1), dtype=bool),
                "single-pixel-False",
                id="single-pixel-false",
            ),
            pytest.param(
                np.ones((1, 1), dtype=bool), "single-pixel-True", id="single-pixel-true"
            ),
            pytest.param(np.zeros((0, 0), dtype=bool), "empty", id="empty"),
        ],
    )
    def test_encode_decode_round_trip(
        self, mask_2d: np.ndarray, description: str
    ) -> None:
        """_mask_to_rle_counts -> _rle_counts_to_mask round-trip is lossless."""
        if mask_2d.size == 0:
            rle = _mask_to_rle_counts(mask_2d)
            assert _rle_area(rle) == 0
            return

        rle = _mask_to_rle_counts(mask_2d)
        assert rle.dtype == np.int32, "RLE must be int32"
        reconstructed = _rle_counts_to_mask(rle, mask_2d.shape[0], mask_2d.shape[1])
        np.testing.assert_array_equal(
            reconstructed, mask_2d, err_msg=f"Round-trip failed for: {description}"
        )

    @pytest.mark.parametrize(
        "mask_2d",
        [
            pytest.param(np.zeros((6, 6), dtype=bool), id="all-false"),
            pytest.param(np.ones((6, 6), dtype=bool), id="all-true"),
            pytest.param(np.eye(6, dtype=bool), id="diagonal"),
            pytest.param(
                np.array([[True, False, True], [False, True, False]], dtype=bool),
                id="mixed",
            ),
        ],
    )
    def test_area_matches_numpy_sum(self, mask_2d: np.ndarray) -> None:
        """_rle_area must equal np.sum on the original boolean array."""
        rle = _mask_to_rle_counts(mask_2d)
        assert _rle_area(rle) == int(np.sum(mask_2d))

    def test_area_preserves_foreground_total_above_int32_limit(self) -> None:
        """Split foreground runs retain their area beyond the int32 range."""
        rle = np.array([0, _INT32_LIMIT, 0, _INT32_LIMIT, 0, 2], dtype=np.int32)

        area = _rle_area(rle)

        assert area == 2**32

    @pytest.mark.parametrize(
        ("mask_2d", "expected_rle"),
        [
            # 2x3; F-order flat: [F,T,T,F,T,F] -> 1F,2T,1F,1T,1F
            pytest.param(
                np.array([[False, True, True], [True, False, False]]),
                [1, 2, 1, 1, 1],
                id="2x3-mixed",
            ),
            # 3x3 all-False -> single run of 9
            pytest.param(np.zeros((3, 3), dtype=bool), [9], id="3x3-all-false"),
            # 3x1 all-True; F-order scan starts True -> leading zero prepended
            pytest.param(np.ones((3, 1), dtype=bool), [0, 3], id="3x1-all-true"),
            # 2x2; F-order flat: [F,T,F,T] -> alternating single-pixel runs
            pytest.param(
                np.array([[False, False], [True, True]]),
                [1, 1, 1, 1],
                id="2x2-alternating",
            ),
        ],
    )
    def test_encode_matches_coco_f_order(
        self, mask_2d: np.ndarray, expected_rle: list[int]
    ) -> None:
        """_mask_to_rle_counts produces COCO-compatible F-order RLE for known masks."""
        assert _mask_to_rle_counts(mask_2d).tolist() == expected_rle

    @pytest.mark.parametrize(
        "mask_2d",
        [
            pytest.param(
                np.array([[False, True, True], [True, False, False]]), id="l-shape"
            ),
            pytest.param(np.zeros((4, 4), dtype=bool), id="all-false"),
            pytest.param(np.array([[False, False], [True, True]]), id="alternating"),
            pytest.param(np.ones((3, 1), dtype=bool), id="all-true"),
        ],
    )
    def test_encode_agrees_with_mask_to_rle(self, mask_2d: np.ndarray) -> None:
        """_mask_to_rle_counts output matches the public mask_to_rle encoder."""
        assert _mask_to_rle_counts(mask_2d).tolist() == mask_to_rle(mask_2d)


class TestRleCountsInt32:
    """Tests for _rle_counts_int32's oversized-run splitting.

    Verifies that runs within the int32 limit pass through as a plain cast, that a
    single oversized run splits into limit/zero pairs plus a remainder wherever it sits
    in the array, that an exact multiple of the limit leaves a full-limit remainder
    rather than a zero one, that a run needing more than one split produces the right
    number of limit/zero pairs, and that multiple oversized runs each split
    independently while the runs between and around them survive untouched.
    """

    def test_returns_unchanged_when_no_run_exceeds_limit(self) -> None:
        """Runs within the limit round-trip through a plain int32 cast."""
        counts = np.array([1, _INT32_LIMIT, 3, _INT32_LIMIT - 1], dtype=np.int64)

        result = _rle_counts_int32(counts)

        np.testing.assert_array_equal(result, counts.astype(np.int32))
        assert result.dtype == np.int32

    @pytest.mark.parametrize(
        ("counts", "expected"),
        [
            pytest.param(
                [1, _INT32_LIMIT + 5, 3],
                [1, _INT32_LIMIT, 0, 5, 3],
                id="oversized-run-in-middle",
            ),
            pytest.param(
                [_INT32_LIMIT + 5, 3],
                [_INT32_LIMIT, 0, 5, 3],
                id="oversized-run-first",
            ),
            pytest.param(
                [3, _INT32_LIMIT + 5],
                [3, _INT32_LIMIT, 0, 5],
                id="oversized-run-last",
            ),
            pytest.param(
                [2, 2 * _INT32_LIMIT, 4],
                [2, _INT32_LIMIT, 0, _INT32_LIMIT, 4],
                id="exact-multiple-of-limit-keeps-full-remainder",
            ),
            pytest.param(
                [3 * _INT32_LIMIT + 7],
                [_INT32_LIMIT, 0, _INT32_LIMIT, 0, _INT32_LIMIT, 0, 7],
                id="run-needs-two-splits",
            ),
            pytest.param(
                [1, _INT32_LIMIT + 1, 2, _INT32_LIMIT + 2, 3],
                [1, _INT32_LIMIT, 0, 1, 2, _INT32_LIMIT, 0, 2, 3],
                id="multiple-oversized-runs-preserve-runs-between",
            ),
        ],
    )
    def test_splits_oversized_runs_with_zero_parity(
        self, counts: list[int], expected: list[int]
    ) -> None:
        """Oversized runs split into limit/zero pairs plus a remainder in place."""
        result = _rle_counts_int32(np.array(counts, dtype=np.int64))

        assert result.tolist() == expected
        assert result.dtype == np.int32


class TestFromDenseToDense:
    """Tests for CompactMask.from_dense and to_dense.

    Verifies that the from_dense → to_dense round-trip is lossless when the bounding
    boxes span the full image (no True pixels fall outside the crop). Covers N=0
    (empty), N=1 (single mask), and N=5 (several random masks).
    """

    @pytest.mark.parametrize(
        ("num_masks", "image_shape"),
        [
            pytest.param(0, (50, 50), id="zero-masks"),
            pytest.param(1, (50, 50), id="single-mask"),
            pytest.param(5, (50, 50), id="five-masks"),
        ],
    )
    def test_round_trip(self, num_masks: int, image_shape: tuple[int, int]) -> None:
        """from_dense -> to_dense round-trips losslessly for N=0, 1, and 5 masks."""
        rng = np.random.default_rng(42)
        img_h, img_w = image_shape
        masks = rng.integers(0, 2, size=(num_masks, img_h, img_w)).astype(bool)
        cm = _make_cm(masks, image_shape)
        np.testing.assert_array_equal(cm.to_dense(), masks)

    def test_round_trip_with_mask_to_xyxy(self) -> None:
        """Round-trip must be lossless with inclusive xyxy from mask_to_xyxy."""
        img_h, img_w = 12, 14
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 3:7, 4:9] = True  # non-full-image object

        xyxy = mask_to_xyxy(masks).astype(np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        np.testing.assert_array_equal(cm.to_dense(), masks)


class TestFromCrops:
    """Check crop placement, optional pixel reuse and input validation."""

    @pytest.mark.parametrize("cache_crops", [False, True])
    def test_from_crops(self, cache_crops: bool) -> None:
        """Preserve overlap, input order, padding and non-contiguous crops."""
        padded = np.array([[0, 0, 0], [0, 1, 1], [0, 0, 1]], dtype=bool)
        crops = [padded[:, ::-1], np.ones((2, 4), dtype=bool)]
        offsets = np.array([[1, 2], [0, 3]])
        expected = np.zeros((2, 5, 4), dtype=bool)
        expected[0, 2:, 1:] = crops[0]
        expected[1, 3:] = crops[1]

        masks = CompactMask.from_crops(
            crops=crops, offsets=offsets, image_shape=(5, 4), cache_crops=cache_crops
        )

        np.testing.assert_array_equal(masks.to_dense(), expected)
        np.testing.assert_array_equal(masks.offsets, offsets)
        np.testing.assert_array_equal(masks.crop(0), crops[0])
        np.testing.assert_array_equal(masks.crop(-1), crops[1])
        np.testing.assert_array_equal(masks.area, [3, 8])
        assert (masks._cached_crops is not None) == cache_crops

    def test_cached_crop_owns_pixels(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Changing inputs or a returned crop cannot alter later reads."""
        pixels = np.eye(3, dtype=bool)
        offsets = np.array([[1, 1]], dtype=np.int32)
        masks = CompactMask.from_crops([pixels], offsets, (4, 4), cache_crops=True)
        pixels[:] = False
        offsets[:] = 0
        monkeypatch.setattr(
            "supervision.detection.shapes.compact_mask._rle_counts_to_mask",
            lambda *_: pytest.fail("decoded a cached crop"),
        )
        masks.crop(0)[:] = False

        actual = masks.crop(0)

        np.testing.assert_array_equal(actual, np.eye(3, dtype=bool))
        np.testing.assert_array_equal(masks.offsets, [[1, 1]])

    def test_noncanonical_bool_bytes(self) -> None:
        """Adjacent nonzero bytes represent one continuous foreground run."""
        pixels = np.array([[1, 255, 0]], dtype=np.uint8).view(bool)

        masks = CompactMask.from_crops(
            crops=[pixels],
            offsets=np.array([[0, 0]]),
            image_shape=(1, 3),
            cache_crops=True,
        )

        np.testing.assert_array_equal(masks.area, [2])
        np.testing.assert_array_equal(masks.to_dense()[0], masks.crop(0))

    def test_from_crops_empty_batch(self) -> None:
        """Preserve the image grid without any masks."""
        offsets = np.empty((0, 2), dtype=np.int32)

        masks = CompactMask.from_crops([], offsets, (3, 4))

        assert masks.shape == (0, 3, 4)

    @pytest.mark.parametrize(
        ("pixels", "offsets"),
        [
            pytest.param(
                np.eye(2, dtype=bool),
                np.array([[0, 0]], dtype="timedelta64[D]"),
                id="timedelta",
            ),
            pytest.param(np.ones((2, 2)), np.array([[0, 0]]), id="numeric"),
            pytest.param(np.ones(3, bool), np.array([[0, 0]]), id="vector"),
            pytest.param(np.ones((0, 3), bool), np.array([[0, 0]]), id="zero-height"),
            pytest.param(np.eye(2, dtype=bool), np.array([0, 0]), id="missing-axis"),
            pytest.param(np.eye(2, dtype=bool), np.array([[0.5, 0]]), id="fraction"),
            pytest.param(np.eye(2, dtype=bool), np.array([[0, -1]]), id="negative"),
            pytest.param(np.eye(2, dtype=bool), np.array([[0, 3]]), id="bottom"),
            pytest.param(
                np.eye(2, dtype=bool),
                np.array([[2**64 - 1, 0]], dtype=np.uint64),
                id="unsigned-overflow",
            ),
        ],
    )
    def test_from_crops_invalid(self, pixels: np.ndarray, offsets: np.ndarray) -> None:
        """Reject invalid inputs before narrowing coordinates to int32."""
        with pytest.raises(ValueError, match=r"[Cc]rop|offsets"):
            CompactMask.from_crops([pixels], offsets, (4, 4))


class TestFromCocoRle:
    """Tests for CompactMask.from_coco_rle."""

    def test_empty_collection_has_dense_empty_shape(self) -> None:
        """Empty COCO RLE input should return an empty CompactMask."""
        compact = CompactMask.from_coco_rle(
            rles=[],
            xyxy=np.empty((0, 4), dtype=np.float32),
            image_shape=(3, 5),
        )

        assert len(compact) == 0
        assert compact.shape == (0, 3, 5)
        assert compact.area.shape == (0,)
        np.testing.assert_array_equal(
            compact.to_dense(), np.zeros((0, 3, 5), dtype=bool)
        )

    @pytest.mark.parametrize(
        ("masks", "xyxy"),
        [
            pytest.param(
                np.array(
                    [
                        [
                            [False, True, False, False, False],
                            [False, True, True, False, False],
                            [False, False, False, True, False],
                        ]
                    ],
                    dtype=bool,
                ),
                np.array([[1, 0, 3, 2]], dtype=np.float32),
                id="non-square-crop",
            ),
            pytest.param(
                np.ones((1, 4, 5), dtype=bool),
                np.array([[-2, 1, 8, 3]], dtype=np.float32),
                id="clipped-box",
            ),
            pytest.param(
                np.zeros((1, 4, 5), dtype=bool),
                np.array([[0, 0, 4, 3]], dtype=np.float32),
                id="all-false",
            ),
            pytest.param(
                np.ones((1, 4, 5), dtype=bool),
                np.array([[0, 0, 4, 3]], dtype=np.float32),
                id="all-true-full-image",
            ),
            pytest.param(
                np.ones((1, 4, 5), dtype=bool),
                np.array([[1, 1, 3, 2]], dtype=np.float32),
                id="all-true-crop",
            ),
            pytest.param(
                np.ones((1, 4, 5), dtype=bool),
                np.array([[3, 2, 1, 2]], dtype=np.float32),
                id="invalid-box",
            ),
            pytest.param(
                np.array([[[True]]], dtype=bool),
                np.array([[0, 0, 0, 0]], dtype=np.float32),
                id="single-pixel-image",
            ),
        ],
    )
    def test_matches_dense_reference(self, masks: np.ndarray, xyxy: np.ndarray) -> None:
        """COCO RLE construction should match dense decode plus from_dense."""
        image_shape = masks.shape[1:]
        rles = [
            {
                "size": list(image_shape),
                "counts": mask_to_rle(mask, compressed=True),
            }
            for mask in masks
        ]

        compact = CompactMask.from_coco_rle(
            rles=rles, xyxy=xyxy, image_shape=image_shape
        )

        reference = CompactMask.from_dense(masks, xyxy, image_shape=image_shape)
        np.testing.assert_array_equal(compact.to_dense(), reference.to_dense())
        np.testing.assert_array_equal(compact.area, reference.area)
        np.testing.assert_array_equal(compact.bbox_xyxy, reference.bbox_xyxy)

    def test_matches_dense_reference_for_multiple_masks(self) -> None:
        """COCO RLE construction handles N>1 batches."""
        masks = np.zeros((2, 5, 6), dtype=bool)
        masks[0, 1:3, 1:4] = True
        masks[1, 3:5, 4:6] = True
        xyxy = np.array([[1, 1, 3, 2], [4, 3, 5, 4]], dtype=np.float32)
        image_shape = masks.shape[1:]
        rles = [
            {"size": list(image_shape), "counts": mask_to_rle(mask)} for mask in masks
        ]

        compact = CompactMask.from_coco_rle(
            rles=rles, xyxy=xyxy, image_shape=image_shape
        )

        reference = CompactMask.from_dense(masks, xyxy, image_shape=image_shape)
        np.testing.assert_array_equal(compact.to_dense(), reference.to_dense())

    def test_out_of_frame_box_returns_empty_crop(self) -> None:
        """Boxes with no image intersection do not collapse onto edge pixels."""
        mask = np.zeros((4, 5), dtype=bool)
        mask[2, 4] = True
        rles = [{"size": [4, 5], "counts": mask_to_rle(mask)}]
        xyxy = np.array([[5, 2, 6, 2]], dtype=np.float32)

        compact = CompactMask.from_coco_rle(rles=rles, xyxy=xyxy, image_shape=(4, 5))

        assert compact.area.tolist() == [0]
        np.testing.assert_array_equal(compact.to_dense(), np.zeros((1, 4, 5), bool))

    @pytest.mark.parametrize(
        ("rles", "xyxy_arr", "image_shape", "err_match"),
        [
            pytest.param(
                [{"size": [0, 4], "counts": [0]}],
                np.array([[0, 0, 3, 3]], dtype=np.float32),
                (0, 4),
                "positive",
                id="zero-height",
            ),
            pytest.param(
                [{"size": [4, 0], "counts": [0]}],
                np.array([[0, 0, 3, 3]], dtype=np.float32),
                (4, 0),
                "positive",
                id="zero-width",
            ),
            pytest.param(
                [{"size": [4, 4], "counts": [16]}],
                np.array([[0, 0, 3, 3, 0]], dtype=np.float32),
                (4, 4),
                "shape",
                id="xyxy-shape-mismatch",
            ),
            pytest.param(
                [42],
                np.array([[0, 0, 3, 3]], dtype=np.float32),
                (4, 4),
                "mapping",
                id="non-mapping-rle-item",
            ),
            pytest.param(
                [{"size": [4, 4]}],
                np.array([[0, 0, 3, 3]], dtype=np.float32),
                (4, 4),
                "'size' and 'counts'",
                id="missing-counts-key",
            ),
            pytest.param(
                [{"size": [4, 4], "counts": [1, 2, 3]}],
                np.array([[0, 0, 3, 3]], dtype=np.float32),
                (4, 4),
                "sum",
                id="counts-sum-mismatch",
            ),
            pytest.param(
                [],
                np.empty((0, 4), dtype=np.float32),
                (32769, 4),
                "maximum",
                id="max-image-dimension-exceeded",
            ),
            # COCO RLE size should match the explicit image shape.
            pytest.param(
                [{"size": [2, 2], "counts": [4]}],
                np.array([[0, 0, 1, 1]], dtype=np.float32),
                (3, 2),
                "RLE size",
                id="rle-size-mismatch",
            ),
        ],
    )
    def test_raises_on_invalid_input(
        self,
        rles: list[Any],
        xyxy_arr: np.ndarray,
        image_shape: tuple[int, int],
        err_match: str,
    ) -> None:
        """from_coco_rle raises ValueError for each documented invalid-input path."""
        with pytest.raises(ValueError, match=err_match):
            CompactMask.from_coco_rle(rles=rles, xyxy=xyxy_arr, image_shape=image_shape)

    def test_transcodes_without_dense_decode_helpers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """COCO RLE construction should avoid full-mask dense decode helpers."""
        rles = [{"size": [4, 4], "counts": "52203"}]
        xyxy = np.array([[0, 0, 3, 3]], dtype=np.float32)

        def fail_dense_helper(*args: object, **kwargs: object) -> None:
            raise AssertionError("dense helper should not be called")

        monkeypatch.setattr(
            "supervision.detection.shapes.compact_mask._mask_to_rle_counts",
            fail_dense_helper,
        )
        monkeypatch.setattr(
            "supervision.detection.shapes.compact_mask._rle_counts_to_mask",
            fail_dense_helper,
        )

        compact = CompactMask.from_coco_rle(rles=rles, xyxy=xyxy, image_shape=(4, 4))

        assert compact.shape == (1, 4, 4)

    def test_large_fragmented_image_matches_from_dense(self) -> None:
        """from_coco_rle equals from_dense on a large image with a run per pixel."""
        H, W = 720, 1280
        rng = np.random.default_rng(42)
        mask = rng.integers(0, 2, (H, W), dtype=np.uint8).astype(bool)
        xyxy = np.array([[0, 0, W - 1, H - 1]], dtype=np.float32)
        rle = {"size": [H, W], "counts": mask_to_rle(mask, compressed=True)}

        compact = CompactMask.from_coco_rle(rles=[rle], xyxy=xyxy, image_shape=(H, W))
        reference = CompactMask.from_dense(mask[np.newaxis], xyxy, image_shape=(H, W))

        np.testing.assert_array_equal(compact.to_dense(), reference.to_dense())

    def test_bytes_counts_match_string_counts(self) -> None:
        """from_coco_rle accepts bytes-encoded compressed counts."""
        # Both encodings of "52203" should produce identical crops.
        rle_str = {"size": [4, 4], "counts": "52203"}
        rle_bytes = {"size": [4, 4], "counts": b"52203"}
        xyxy = np.array([[0, 0, 3, 3]], dtype=np.float32)

        cm_str = CompactMask.from_coco_rle(
            rles=[rle_str], xyxy=xyxy, image_shape=(4, 4)
        )
        cm_bytes = CompactMask.from_coco_rle(
            rles=[rle_bytes], xyxy=xyxy, image_shape=(4, 4)
        )

        np.testing.assert_array_equal(cm_str.to_dense(), cm_bytes.to_dense())


class TestCocoRleCountsToArray:
    """Tests for _coco_rle_counts_to_array input-format decoding."""

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param("52203", id="str-input"),
            pytest.param(b"52203", id="bytes-input"),
        ],
    )
    def test_str_and_bytes_decode_identically(self, counts: object) -> None:
        """Str and bytes inputs decode to the same run-length array."""
        result = _coco_rle_counts_to_array(counts)
        assert result.dtype == np.int32
        assert result.sum() == 16  # total pixels in a 4x4 image

    @pytest.mark.parametrize(
        ("counts", "err_match"),
        [
            pytest.param([2**31], "Invalid", id="int32-overflow"),
            pytest.param([[4, 8], [3, 5]], "one-dimensional", id="two-dimensional"),
            pytest.param([4, -1, 8], "non-negative", id="negative-count"),
            pytest.param(None, "Invalid", id="none"),
            pytest.param("", "empty", id="empty-string"),
        ],
    )
    def test_invalid_counts_raise_value_error(
        self, counts: object, err_match: str
    ) -> None:
        """Invalid COCO RLE counts raise ValueError."""
        with pytest.raises(ValueError, match=err_match):
            _coco_rle_counts_to_array(counts)


class TestCropCocoRleCounts:
    """Tests for _crop_coco_rle_counts cropping full-image runs to a box."""

    def test_tiny_box_limits_memory_to_run_boundaries(self) -> None:
        """A two-pixel crop needs only one full array of cumulative run ends."""
        counts = np.ones(1024 * 1024, dtype=np.int32)
        box = np.array([100, 101, 101, 101])

        (runs, shape, offset), peak = peak_traced_bytes(
            lambda: _crop_coco_rle_counts(counts, box, (1024, 1024))
        )

        assert runs.tolist() == [0, 2]
        assert shape == (1, 2)
        assert offset == (100, 101)
        assert peak < 3 * counts.nbytes

    @pytest.mark.parametrize(
        ("mask", "box"),
        [
            pytest.param(
                np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=bool),
                (0, 0, 2, 2),
                id="whole-image",
            ),
            pytest.param(
                np.array([[1], [1], [0], [0], [0]], dtype=bool),
                (0, 0, 0, 2),
                id="starts-at-row-zero",
            ),
            pytest.param(
                np.array([[0], [0], [1], [0], [0]], dtype=bool),
                (0, 2, 0, 2),
                id="single-row-crop",
            ),
            pytest.param(
                np.array([[0], [1], [1], [1], [0], [0]], dtype=bool),
                (0, 2, 0, 4),
                id="straddles-both-bounds",
            ),
            pytest.param(
                np.array([[0], [0], [0], [1], [1], [0]], dtype=bool),
                (0, 4, 0, 5),
                id="starts-inside-true-run",
            ),
            pytest.param(
                np.ones((6, 1), dtype=bool), (0, 1, 0, 4), id="all-true-interior-crop"
            ),
            pytest.param(
                np.array([[0, 1, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool),
                (1, 0, 2, 1),
                id="inner-columns-and-rows",
            ),
            pytest.param(
                np.array([[0, 1, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool),
                (3, 0, 3, 1),
                id="no-foreground-in-box",
            ),
            pytest.param(
                np.array([[0, 1, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1]], dtype=bool),
                (-2, -1, 9, 7),
                id="box-larger-than-image",
            ),
        ],
    )
    def test_matches_decode_slice_encode(
        self, mask: np.ndarray, box: tuple[int, int, int, int]
    ) -> None:
        """Cropped runs equal the encoding of the dense mask sliced to the box."""
        height, width = mask.shape
        x1, y1 = max(box[0], 0), max(box[1], 0)
        x2, y2 = min(box[2], width - 1), min(box[3], height - 1)
        expected = _mask_to_rle_counts(mask[y1 : y2 + 1, x1 : x2 + 1])

        counts, crop_shape, offset = _crop_coco_rle_counts(
            _mask_to_rle_counts(mask), np.array(box), (height, width)
        )

        assert counts.dtype == np.int32
        assert counts.tolist() == expected.tolist()
        assert crop_shape == (y2 - y1 + 1, x2 - x1 + 1)
        assert offset == (x1, y1)

    @pytest.mark.parametrize("seed", list(range(20)))
    def test_matches_decode_slice_encode_random(self, seed: int) -> None:
        """Random masks and boxes crop to the encoding of the dense slice."""
        rng = np.random.default_rng(seed + 9000)
        height, width = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        mask = rng.random((height, width)) < rng.choice([0.1, 0.5, 0.9])
        x1, x2 = sorted(int(x) for x in rng.integers(0, width, 2))
        y1, y2 = sorted(int(y) for y in rng.integers(0, height, 2))
        expected = _mask_to_rle_counts(mask[y1 : y2 + 1, x1 : x2 + 1])

        counts, crop_shape, offset = _crop_coco_rle_counts(
            _mask_to_rle_counts(mask), np.array([x1, y1, x2, y2]), (height, width)
        )

        assert counts.tolist() == expected.tolist()
        assert crop_shape == (y2 - y1 + 1, x2 - x1 + 1)
        assert offset == (x1, y1)

    def test_columns_of_foreground_merge_into_one_run(self) -> None:
        """Foreground that continues into the next column stays one run.

        A zero-length background run at the column junction would inflate the run count
        that later density-based dispatch reads.
        """
        counts, _, _ = _crop_coco_rle_counts(
            np.array([0, 6], dtype=np.int32), np.array([0, 0, 1, 2]), (3, 2)
        )

        assert counts.tolist() == [0, 6]

    def test_zero_length_runs_in_source_are_merged(self) -> None:
        """Empty runs in the source counts leave no empty run inside the crop."""
        counts, _, _ = _crop_coco_rle_counts(
            np.array([1, 2, 0, 1, 0, 0, 2], dtype=np.int32),
            np.array([0, 0, 1, 2]),
            (3, 2),
        )

        assert counts.tolist() == [1, 3, 2]

    def test_box_outside_image_is_an_empty_pixel(self) -> None:
        """A box that covers no pixel yields an all-background 1x1 crop."""
        counts, crop_shape, offset = _crop_coco_rle_counts(
            np.array([0, 6], dtype=np.int32), np.array([5, 0, 7, 2]), (3, 2)
        )

        assert counts.tolist() == [1]
        assert crop_shape == (1, 1)
        assert offset == (1, 0)


class TestGetItem:
    """Tests for CompactMask.__getitem__.

    Covers four indexing modes:
    - Integer index → dense (H, W) np.ndarray with correct shape and dtype.
    - List of indices → new CompactMask with the selected detections.
    - Slice → new CompactMask with the sliced detections.
    - Boolean ndarray → new CompactMask filtered by the boolean selector.
    """

    def test_int_returns_2d_dense(self) -> None:
        """Integer index returns a dense (H, W) array matching the source mask."""
        img_h, img_w = 30, 40
        rng = np.random.default_rng(0)
        masks = rng.integers(0, 2, size=(3, img_h, img_w)).astype(bool)
        cm = _make_cm(masks, (img_h, img_w))

        result = cm[1]
        assert isinstance(result, np.ndarray)
        assert result.shape == (img_h, img_w)
        assert result.dtype == bool
        np.testing.assert_array_equal(result, masks[1])

    @pytest.mark.parametrize(
        "index",
        [
            pytest.param(np.array(1), id="int64-1"),
            pytest.param(np.array(1, dtype=np.uint8), id="uint8-1"),
            pytest.param(np.array(-1, dtype=np.int32), id="int32-negative-1"),
        ],
    )
    def test_zero_dimensional_int_array_returns_2d_dense(
        self, index: np.ndarray
    ) -> None:
        """A 0-d integer array indexes like the equivalent int, as in NumPy."""
        img_h, img_w = 30, 40
        rng = np.random.default_rng(1)
        masks = rng.integers(0, 2, size=(3, img_h, img_w)).astype(bool)
        cm = _make_cm(masks, (img_h, img_w))

        result = cm[index]

        assert isinstance(result, np.ndarray)
        assert result.shape == (img_h, img_w)
        np.testing.assert_array_equal(result, masks[index])

    @pytest.mark.parametrize(
        ("masks", "selector"),
        [
            pytest.param(_diagonal_block_masks(), [0, 2], id="int-list"),
            # Boolean ndarray selector filters like NumPy boolean masking.
            pytest.param(
                _noise_masks(7, (4, 15, 15)),
                np.array([True, False, True, False]),
                id="bool-ndarray",
            ),
            # Python list[bool] should behave like boolean masking.
            pytest.param(
                _noise_masks(8, (4, 15, 15)), [True, False, True, False], id="bool-list"
            ),
        ],
    )
    def test_multi_row_selector_returns_compact_mask(
        self, masks: np.ndarray, selector: list[int] | list[bool] | np.ndarray
    ) -> None:
        """List and boolean selectors return a CompactMask holding the chosen rows."""
        cm = _make_cm(masks, masks.shape[1:])

        subset = cm[selector]

        assert isinstance(subset, CompactMask)
        assert len(subset) == 2
        np.testing.assert_array_equal(subset[0], masks[0])
        np.testing.assert_array_equal(subset[1], masks[2])

    def test_slice_returns_compact_mask(self) -> None:
        """Slice indexing returns a new CompactMask with the sliced detections."""
        img_h, img_w = 20, 20
        masks = np.zeros((5, img_h, img_w), dtype=bool)
        cm = _make_cm(masks, (img_h, img_w))

        subset = cm[1:4]
        assert isinstance(subset, CompactMask)
        assert len(subset) == 3


class TestProperties:
    """Tests for len, shape, dtype, and area properties.

    Verifies that the shape tuple follows the (N, H, W) dense convention, dtype is
    always bool, and area returns per-mask True-pixel counts that match np.sum on the
    corresponding dense masks.
    """

    def test_len(self) -> None:
        """Len() returns the number of masks in the collection."""
        masks = np.zeros((3, 10, 10), dtype=bool)
        cm = _make_cm(masks, (10, 10))
        assert len(cm) == 3

    def test_shape(self) -> None:
        """Shape follows the (N, H, W) dense array convention."""
        masks = np.zeros((3, 10, 10), dtype=bool)
        cm = _make_cm(masks, (10, 10))
        assert cm.shape == (3, 10, 10)

    def test_shape_empty(self) -> None:
        """Shape reports N=0 for an empty CompactMask while keeping (H, W)."""
        cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (480, 640),
        )
        assert cm.shape == (0, 480, 640)

    def test_dtype(self) -> None:
        """Dtype is always bool regardless of the input mask dtype."""
        cm = _make_cm(np.zeros((1, 5, 5), dtype=bool), (5, 5))
        assert cm.dtype == np.dtype(bool)

    def test_area_matches_dense(self) -> None:
        """Area returns per-mask True-pixel counts matching np.sum on dense masks."""
        img_h, img_w = 20, 20
        rng = np.random.default_rng(3)
        masks = rng.integers(0, 2, size=(4, img_h, img_w)).astype(bool)
        cm = _make_cm(masks, (img_h, img_w))

        expected = np.array([mask.sum() for mask in masks])
        np.testing.assert_array_equal(cm.area, expected)

    def test_area_empty(self) -> None:
        """Area is an empty (0,) array for an empty CompactMask."""
        cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (10, 10),
        )
        assert cm.area.shape == (0,)


_AREA_IMAGE_SHAPE = (6, 8)


def _rectangle_masks(
    boxes: list[tuple[int, int, int, int]],
    rectangles: list[tuple[int, int, int, int] | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Build 6x8 masks with one inclusive-xyxy foreground rectangle (or none) each."""
    masks = np.zeros((len(boxes), *_AREA_IMAGE_SHAPE), dtype=bool)
    for mask_idx, rectangle in enumerate(rectangles):
        if rectangle is not None:
            x1, y1, x2, y2 = rectangle
            masks[mask_idx, y1 : y2 + 1, x1 : x2 + 1] = True
    return masks, np.array(boxes, dtype=np.float32).reshape(-1, 4)


class TestArea:
    """Tests for CompactMask.area against per-mask RLE sums and dense pixel counts.

    Boxes are the crops stored by from_dense, so a rectangle at a box corner makes the
    crop's RLE start with an empty background run or end with a foreground run.
    """

    @pytest.mark.parametrize(
        ("boxes", "rectangles"),
        [
            pytest.param([], [], id="empty-collection"),
            pytest.param([(0, 0, 7, 5)], [None], id="all-false"),
            pytest.param([(0, 0, 7, 5)], [(0, 0, 7, 5)], id="all-true"),
            pytest.param([(1, 1, 5, 4)], [(3, 2, 3, 2)], id="single-pixel"),
            pytest.param([(2, 1, 6, 4)], [(2, 1, 3, 2)], id="crop-starts-true"),
            pytest.param([(2, 1, 7, 4)], [(6, 3, 7, 4)], id="crop-ends-true"),
            pytest.param(
                [(1, 1, 6, 4), (0, 0, 7, 5), (3, 2, 3, 2), (0, 0, 7, 5), (5, 0, 7, 1)],
                [(2, 2, 5, 3), None, (3, 2, 3, 2), (0, 0, 7, 5), (5, 0, 7, 1)],
                id="mixed-crop-sizes",
            ),
        ],
    )
    def test_matches_rle_and_dense_counts(
        self,
        boxes: list[tuple[int, int, int, int]],
        rectangles: list[tuple[int, int, int, int] | None],
    ) -> None:
        """Each area equals its RLE foreground sum and its dense pixel count."""
        masks, xyxy = _rectangle_masks(boxes, rectangles)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=_AREA_IMAGE_SHAPE)

        area = cm.area

        assert area.dtype == np.int64
        assert area.shape == (len(boxes),)
        np.testing.assert_array_equal(area, [_rle_area(rle) for rle in cm._rles])
        np.testing.assert_array_equal(area, masks.sum(axis=(1, 2)))

    @pytest.mark.parametrize("chunk_runs", [1, 7, 100, 65536])
    def test_random_masks_match_rle_and_dense_counts(
        self, chunk_runs: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Seeded masks with loose, empty and all-True crops match both references.

        The collection holds about 3,400 runs, so small chunk sizes put chunk bounds
        between masks, after empty masks and around masks larger than one chunk.
        """
        monkeypatch.setattr(
            "supervision.detection.shapes.compact_mask._AREA_CHUNK_RUNS", chunk_runs
        )
        rng = np.random.default_rng(0)
        num_masks, img_h, img_w = 64, 40, 60
        corners = rng.integers(0, (img_w, img_h), size=(num_masks, 2, 2))
        xyxy = np.sort(corners, axis=1).reshape(num_masks, 4).astype(np.float32)
        x1, y1, x2, y2 = xyxy.T[:, :, None, None]
        rows, cols = np.ogrid[:img_h, :img_w]
        inside = (x1 <= cols) & (cols <= x2) & (y1 <= rows) & (rows <= y2)
        density = rng.choice([0.0, 0.1, 0.5, 1.0], size=(num_masks, 1, 1))
        masks = inside & (rng.random((num_masks, img_h, img_w)) < density)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        area = cm.area

        assert area.dtype == np.int64
        np.testing.assert_array_equal(area, [_rle_area(rle) for rle in cm._rles])
        np.testing.assert_array_equal(area, masks.sum(axis=(1, 2)))

    def test_counts_split_runs_beyond_int32_range(self) -> None:
        """A foreground run split at the int32 limit sums past it without overflow."""
        foreground = _INT32_LIMIT + 5
        rles = [
            np.array([3], dtype=np.int32),
            _rle_counts_int32(np.array([0, foreground], dtype=np.int64)),
        ]
        crop_shapes = np.array([[1, 3], [2, foreground // 2]], dtype=np.int32)
        cm = CompactMask(
            rles, crop_shapes, np.zeros((2, 2), dtype=np.int32), (2, foreground // 2)
        )

        area = cm.area

        assert area.tolist() == [0, foreground]


def test_crop_returns_crop_shape() -> None:
    """Cropping a compact mask returns only its bounding-box pixels."""
    img_h, img_w = 50, 60
    masks = np.zeros((1, img_h, img_w), dtype=bool)
    masks[0, 10:30, 5:25] = True  # 20 x 20 region
    xyxy = np.array([[5, 10, 24, 29]], dtype=np.float32)
    cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

    crop = cm.crop(0)
    assert crop.shape == (20, 20)
    assert crop.all()  # the entire crop should be True


class TestArrayProtocol:
    """Tests for the __array__ protocol.

    Verifies that np.asarray(cm) materialises the full (N, H, W) dense array and that
    optional dtype casting (e.g. to uint8) is correctly applied.
    """

    def test_array_protocol(self) -> None:
        img_h, img_w = 10, 10
        rng = np.random.default_rng(9)
        masks = rng.integers(0, 2, size=(2, img_h, img_w)).astype(bool)
        cm = _make_cm(masks, (img_h, img_w))

        arr = np.asarray(cm)
        assert arr.shape == (2, img_h, img_w)
        np.testing.assert_array_equal(arr, masks)

    def test_dtype_cast(self) -> None:
        masks = np.ones((1, 5, 5), dtype=bool)
        cm = _make_cm(masks, (5, 5))
        arr = np.asarray(cm, dtype=np.uint8)
        assert arr.dtype == np.uint8
        assert arr.sum() == 25

    @pytest.mark.parametrize(
        ("fn_converter", "kwargs"),
        [
            pytest.param(np.array, {}, id="array-default"),
            pytest.param(np.array, {"copy": True}, id="array-copy"),
            pytest.param(np.asarray, {}, id="asarray-default"),
            pytest.param(
                np.asarray,
                {"copy": True},
                id="asarray-copy",
                marks=pytest.mark.skipif(
                    np.lib.NumpyVersion(np.__version__) < "2.0.0",
                    reason="np.asarray gained copy in NumPy 2",
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "dtype",
        [
            None,
            pytest.param(np.dtype(bool), id="bool"),
            pytest.param(np.dtype(np.uint8), id="uint8"),
        ],
    )
    def test_returns_dense_pixels_without_warnings(
        self,
        fn_converter: Callable[..., np.ndarray],
        kwargs: dict[str, bool],
        dtype: np.dtype | None,
    ) -> None:
        """Default and explicit copies retain the mask pixels and requested dtype."""
        masks = np.eye(3, dtype=bool)[None, ...]
        cm = _make_cm(masks, (3, 3))

        result = fn_converter(cm, dtype=dtype, **kwargs)

        np.testing.assert_array_equal(result, masks)
        assert result.dtype == (np.dtype(bool) if dtype is None else dtype)

    @pytest.mark.skipif(
        np.lib.NumpyVersion(np.__version__) < "2.0.0",
        reason="NumPy 1 allows allocation when copy=False",
    )
    @pytest.mark.parametrize(
        "fn_converter",
        [pytest.param(np.array, id="array"), pytest.param(np.asarray, id="asarray")],
    )
    def test_rejects_zero_copy_before_materializing(
        self, fn_converter: Callable[..., np.ndarray], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A zero-copy request fails before allocating the dense mask tensor."""
        cm = _make_cm(np.ones((1, 3, 3), dtype=bool), (3, 3))
        monkeypatch.setattr(
            CompactMask, "to_dense", lambda self: pytest.fail("Unexpected allocation")
        )

        with pytest.raises(ValueError, match="copy=False"):
            fn_converter(cm, copy=False)

    def test_copies_empty_masks(self) -> None:
        """Explicit copies retain the spatial dimensions of empty mask collections."""
        masks = np.empty((0, 3, 4), dtype=bool)
        cm = _make_cm(masks, (3, 4))

        result = np.array(cm, copy=True)

        np.testing.assert_array_equal(result, masks)
        assert result.dtype == bool

    def test_copy_mutation_leaves_compact_masks_unchanged(self) -> None:
        """Mutating the copied dense array leaves the source RLE masks intact."""
        masks = np.ones((1, 3, 3), dtype=bool)
        cm = _make_cm(masks, (3, 3))
        result = np.array(cm, copy=True)

        result[:] = False

        np.testing.assert_array_equal(cm.to_dense(), masks)


class TestMerge:
    """Tests for CompactMask.merge.

    Verifies that multiple CompactMask instances with the same image_shape can be
    concatenated into a single CompactMask, that merging with an empty instance works,
    that an empty input list raises ValueError, and that mismatched image shapes raise
    ValueError.
    """

    def test_merge(self) -> None:
        img_h, img_w = 20, 20
        masks1 = np.zeros((2, img_h, img_w), dtype=bool)
        masks2 = np.zeros((3, img_h, img_w), dtype=bool)
        cm1 = _make_cm(masks1, (img_h, img_w))
        cm2 = _make_cm(masks2, (img_h, img_w))

        merged = CompactMask.merge([cm1, cm2])
        assert len(merged) == 5
        assert merged.shape == (5, img_h, img_w)
        np.testing.assert_array_equal(
            merged.to_dense(), np.concatenate([masks1, masks2], axis=0)
        )

    def test_merge_with_empty(self) -> None:
        img_h, img_w = 10, 10
        empty_cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (img_h, img_w),
        )
        masks = np.zeros((2, img_h, img_w), dtype=bool)
        cm = _make_cm(masks, (img_h, img_w))

        merged = CompactMask.merge([empty_cm, cm])
        assert len(merged) == 2

    def test_merge_empty_list_raises(self) -> None:
        with pytest.raises(ValueError, match="empty list"):
            CompactMask.merge([])

    def test_merge_mismatched_image_shape_raises(self) -> None:
        cm1 = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (10, 10),
        )
        cm2 = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (20, 20),
        )
        with pytest.raises(ValueError, match="image shapes"):
            CompactMask.merge([cm1, cm2])


class TestEquality:
    """Tests for CompactMask.__eq__.

    Verifies element-wise equality between two CompactMask instances and between a
    CompactMask and an equivalent dense (N, H, W) boolean array.
    """

    def test_eq_identical(self) -> None:
        masks = np.zeros((2, 10, 10), dtype=bool)
        masks[0, 2:5, 2:5] = True
        cm1 = _make_cm(masks, (10, 10))
        cm2 = _make_cm(masks, (10, 10))
        assert cm1 == cm2

    def test_eq_different(self) -> None:
        masks_a = np.zeros((2, 10, 10), dtype=bool)
        masks_a[0, 2:5, 2:5] = True
        masks_b = np.zeros((2, 10, 10), dtype=bool)
        masks_b[1, 6:9, 6:9] = True
        cm1 = _make_cm(masks_a, (10, 10))
        cm2 = _make_cm(masks_b, (10, 10))
        assert not (cm1 == cm2)

    def test_eq_with_dense_array(self) -> None:
        masks = np.zeros((1, 8, 8), dtype=bool)
        masks[0, 1:4, 1:4] = True
        cm = _make_cm(masks, (8, 8))
        assert cm == masks


class TestEdgeCases:
    """Tests for boundary conditions and unusual inputs.

    Covers: zero-area bounding box (x1 == x2), masks that reach the image
    edge, xyxy values beyond image dimensions (clamped silently), empty
    CompactMask (N=0), sum axis compatibility with area, and with_offset for
    use by InferenceSlicer.
    """

    def test_zero_area_mask_clipped_to_1x1(self) -> None:
        """An invalid bounding box should not crash from_dense."""
        masks = np.zeros((1, 10, 10), dtype=bool)
        xyxy = np.array([[6, 5, 5, 8]], dtype=np.float32)
        with DoesNotRaise():
            cm = CompactMask.from_dense(masks, xyxy, image_shape=(10, 10))
        assert len(cm) == 1

    def test_mask_at_image_boundary(self) -> None:
        img_h, img_w = 20, 20
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 15:20, 15:20] = True
        xyxy = np.array([[15, 15, 19, 19]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        np.testing.assert_array_equal(cm.to_dense(), masks)

    def test_xyxy_beyond_image_clipped(self) -> None:
        """Xyxy values beyond the image boundary should be clipped silently."""
        img_h, img_w = 10, 10
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 5:10, 5:10] = True
        xyxy = np.array([[5, 5, 999, 999]], dtype=np.float32)
        with DoesNotRaise():
            cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        np.testing.assert_array_equal(cm.to_dense(), masks)

    def test_empty_compact_mask_to_dense(self) -> None:
        cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (50, 60),
        )
        dense = cm.to_dense()
        assert dense.shape == (0, 50, 60)
        assert dense.dtype == bool

    def test_sum_axis_1_2_equals_area(self) -> None:
        rng = np.random.default_rng(11)
        masks = rng.integers(0, 2, size=(4, 15, 15)).astype(bool)
        cm = _make_cm(masks, (15, 15))
        np.testing.assert_array_equal(cm.sum(axis=(1, 2)), cm.area)

    def test_with_offset(self) -> None:
        img_h, img_w = 20, 20
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 5:10, 5:10] = True
        xyxy = np.array([[5, 5, 9, 9]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        cm2 = cm.with_offset(100, 200, new_image_shape=(400, 400))
        assert cm2.offsets[0].tolist() == [105, 205]
        assert cm2._image_shape == (400, 400)
        np.testing.assert_array_equal(cm2.crop(0), cm.crop(0))

    def test_with_offset_clips_partial_overlap_like_move_masks(self) -> None:
        """with_offset must clip partial out-of-frame translations like move_masks."""
        img_h, img_w = 10, 10
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 2:6, 3:8] = True
        xyxy = np.array([[3, 2, 7, 5]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        dx, dy = -4, 3
        cm_shifted = cm.with_offset(dx=dx, dy=dy, new_image_shape=(img_h, img_w))
        expected = move_masks(
            masks=masks,
            offset=np.array([dx, dy], dtype=np.int32),
            resolution_wh=(img_w, img_h),
        )

        np.testing.assert_array_equal(cm_shifted.to_dense(), expected)

    def test_with_offset_clips_full_outside_like_move_masks(self) -> None:
        """Masks shifted fully outside should remain valid and decode to all-False."""
        img_h, img_w = 10, 10
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 2:6, 2:6] = True
        xyxy = np.array([[2, 2, 5, 5]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        dx, dy = 100, 100
        cm_shifted = cm.with_offset(dx=dx, dy=dy, new_image_shape=(img_h, img_w))
        expected = move_masks(
            masks=masks,
            offset=np.array([dx, dy], dtype=np.int32),
            resolution_wh=(img_w, img_h),
        )

        np.testing.assert_array_equal(cm_shifted.to_dense(), expected)

    def test_repack_tightens_loose_bbox(self) -> None:
        """Repack() shrinks the crop to the minimal True-pixel rectangle."""
        img_h, img_w = 20, 20
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 5:10, 6:12] = True  # True block at (5,6)-(9,11)

        # Deliberately loose bbox covers full image.
        xyxy = np.array([[0, 0, img_w - 1, img_h - 1]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        # Before repack: crop is the full 20x20 image.
        assert cm._crop_shapes[0].tolist() == [20, 20]

        repacked = cm.repack()

        # After repack: crop is exactly the True block.
        assert repacked.offsets[0].tolist() == [6, 5]  # (x1, y1)
        assert repacked._crop_shapes[0].tolist() == [5, 6]  # (h, w)
        # Pixel content must be identical to the original.
        np.testing.assert_array_equal(repacked.to_dense(), masks)

    @pytest.mark.parametrize(
        ("counts", "expected", "shape", "origin"),
        [
            pytest.param([7, 6, 7], [2, 6, 2], (5, 2), (3, 3), id="wraps-columns"),
            pytest.param([6, 3, 2, 3, 6], [0, 6], (3, 2), (3, 4), id="joins-runs"),
            pytest.param(
                [0, 0, 7, 1, 0, 1], [0, 2], (2, 1), (3, 5), id="short-with-zeros"
            ),
            pytest.param([18, 8], [0, 2], (2, 1), (5, 6), id="clips-last-run"),
            pytest.param([20, 1], [1], (1, 1), (2, 3), id="empty-keeps-origin"),
        ],
    )
    def test_repack_run_boundaries(
        self,
        counts: list[int],
        expected: list[int],
        shape: tuple[int, int],
        origin: tuple[int, int],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repack sparse runs canonically without decoding a crop."""
        masks = _single_rle_mask(counts, (5, 4), offset=(2, 3), image_shape=(8, 6))
        monkeypatch.setattr(CompactMask, "crop", lambda *_: pytest.fail("decoded crop"))

        result = masks.repack()

        np.testing.assert_array_equal(result._crop_shapes[0], shape)
        np.testing.assert_array_equal(result.offsets[0], origin)
        np.testing.assert_array_equal(result._rles[0], expected)
        np.testing.assert_array_equal(masks.offsets, [[2, 3]])

    def test_repack_empty_fragmented_runs(self) -> None:
        """Zero-length foreground runs keep the empty mask at its original origin."""
        counts = np.tile(np.array([1, 0], dtype=np.int32), 64)
        masks = _single_rle_mask(counts, (8, 8), offset=(2, 3), image_shape=(11, 10))

        result = masks.repack()

        np.testing.assert_array_equal(result._crop_shapes, [[1, 1]])
        np.testing.assert_array_equal(result.offsets, [[2, 3]])
        np.testing.assert_array_equal(result._rles[0], [1])

    def test_repack_offset_overflow(self) -> None:
        """Reject a new crop origin that would wrap to a negative offset."""
        masks = _single_rle_mask(
            [1, 1],
            (1, 2),
            offset=(int(_INT32_LIMIT), 0),
            image_shape=(1, int(_INT32_LIMIT) + 2),
        )

        with pytest.raises(OverflowError, match="offset"):
            masks.repack()

    def test_repack_fragmented_mask(self) -> None:
        """Tighten a padded checkerboard without changing its foreground."""
        pixels = np.indices((29, 37)).sum(axis=0) % 2 == 0
        padded = np.pad(pixels, ((3, 4), (5, 2)))
        masks = _make_cm(padded[None], padded.shape)

        result = masks.repack()

        np.testing.assert_array_equal(result.offsets, [[5, 3]])
        np.testing.assert_array_equal(result._rles[0], _mask_to_rle_counts(pixels))
        np.testing.assert_array_equal(result.to_dense(), padded[None])

    def test_repack_preserves_all_false_mask(self) -> None:
        """Repack() normalises an all-False mask to a 1x1 crop."""
        img_h, img_w = 10, 10
        masks = np.zeros((2, img_h, img_w), dtype=bool)
        masks[1, 3:6, 3:6] = True  # only mask 1 is non-empty

        xyxy = np.array([[0, 0, 9, 9], [0, 0, 9, 9]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        repacked = cm.repack()

        assert repacked._crop_shapes[0].tolist() == [1, 1]  # normalised
        assert repacked._crop_shapes[1].tolist() == [3, 3]  # tight True block
        np.testing.assert_array_equal(repacked.to_dense(), masks)

    def test_repack_empty_collection(self) -> None:
        """Repack() on an empty CompactMask returns another empty CompactMask."""
        cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (10, 10),
        )
        repacked = cm.repack()
        assert len(repacked) == 0
        assert repacked._image_shape == (10, 10)

    def test_repack_already_tight(self) -> None:
        """Repack() is a no-op when bboxes are already tight."""
        img_h, img_w = 15, 15
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, 4:9, 3:8] = True

        # Tight bbox.
        xyxy = np.array([[3, 4, 7, 8]], dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        repacked = cm.repack()

        np.testing.assert_array_equal(repacked.offsets, cm.offsets)
        np.testing.assert_array_equal(repacked._crop_shapes, cm._crop_shapes)
        np.testing.assert_array_equal(repacked.to_dense(), masks)


def _centroid_noise_masks() -> np.ndarray:
    """Build five seeded 30x30 noise masks, none of them empty."""
    masks = _noise_masks(42, (5, 30, 30))
    # Ensure each mask has at least one True pixel.
    for mask_idx in range(5):
        masks[mask_idx, mask_idx * 5, mask_idx * 5] = True
    return masks


class TestCalculateMasksCentroidsCompact:
    """Verify calculate_masks_centroids gives identical results for CompactMask.

    The function has a dedicated CompactMask branch that computes centroids per-crop.
    Results must match the dense path to within integer rounding.
    """

    @pytest.mark.parametrize(
        ("masks", "xyxy"),
        [
            pytest.param(
                _centroid_noise_masks(),
                np.tile(np.array([0, 0, 30, 30], dtype=np.float32), (5, 1)),
                id="noise-masks-full-image-boxes",
            ),
            # All-zero masks should return centroid (0, 0), same as dense.
            pytest.param(
                np.zeros((3, 10, 10), dtype=bool),
                np.tile(np.array([0, 0, 10, 10], dtype=np.float32), (3, 1)),
                id="empty-masks-full-image-boxes",
            ),
            # All-zero tight crops must still return centroid (0, 0).
            pytest.param(
                np.zeros((1, 10, 10), dtype=bool),
                np.array([[3, 4, 7, 8]], dtype=np.float32),
                id="empty-mask-tight-box",
            ),
            pytest.param(
                np.pad(
                    np.ones((1, 3, 2), dtype=bool),
                    ((0, 0), (3, 2), (4, 3)),
                ),
                np.array([[4, 3, 5, 5]], dtype=np.float32),
                id="full-crop-crosses-column-boundary",
            ),
            pytest.param(
                np.pad(
                    np.ones((1, 1, 5), dtype=bool),
                    ((0, 0), (4, 3), (3, 4)),
                ),
                np.array([[3, 4, 7, 4]], dtype=np.float32),
                id="wide-single-row-crop",
            ),
        ],
    )
    def test_centroids_compact_matches_dense(
        self, masks: np.ndarray, xyxy: np.ndarray
    ) -> None:
        """Centroid coordinates must be numerically identical for dense and compact."""
        cm = CompactMask.from_dense(masks, xyxy, image_shape=masks.shape[1:])

        centroids_dense = calculate_masks_centroids(masks)
        centroids_compact = calculate_masks_centroids(cm)

        np.testing.assert_array_equal(centroids_compact, centroids_dense)

    @pytest.mark.parametrize(
        "counts",
        [
            pytest.param([1, 10, 4], id="crosses-several-columns"),
            pytest.param([4, 1, 0, 2, 1, 0, 3, 1], id="zero-runs-and-short-tail"),
            pytest.param([13, 9, 3, 6], id="truncated-at-crop-boundary"),
            pytest.param([15, 2], id="foreground-outside-crop"),
            pytest.param([0, 15], id="ends-at-column-boundary"),
        ],
    )
    def test_centroid_run_boundaries(self, counts: list[int]) -> None:
        """Compute the same pixel centers as a decoded crop at a nonzero offset."""
        masks = _single_rle_mask(counts, (3, 5), offset=(3, 2), image_shape=(5, 8))
        expected = calculate_masks_centroids(masks.to_dense())

        actual = calculate_masks_centroids(masks)

        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((0, 3), id="zero-height"),
            pytest.param((3, 0), id="zero-width"),
        ],
    )
    def test_centroid_zero_extent(self, shape: tuple[int, int]) -> None:
        """A crop with no pixels has a zero center regardless of its offset."""
        masks = _single_rle_mask([0], shape, offset=(2, 1), image_shape=(5, 5))

        result = calculate_masks_centroids(masks)

        np.testing.assert_array_equal(result, [[0, 0]])

    def test_centroid_multiple_blocks(self) -> None:
        """Keep the absolute position across blocks of foreground runs."""
        pixels = np.indices((263, 307)).sum(axis=0) % 2 == 0
        masks = _make_cm(pixels[None], pixels.shape)
        expected = calculate_masks_centroids(pixels[None])

        actual = calculate_masks_centroids(masks)

        np.testing.assert_array_equal(actual, expected)

    def test_centroid_wide_crop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test :func:`~supervision.detection.shapes.masks._rle_centroid` past int64."""
        monkeypatch.setattr(CompactMask, "crop", lambda *_: pytest.fail("decoded crop"))
        masks = _single_rle_mask(
            [0, 2_000_000_000, 0, 2_000_000_000, 0, 2_000_000_000], (3, 2_000_000_000)
        )

        actual = calculate_masks_centroids(masks)

        np.testing.assert_array_equal(actual, [[1_000_000_000, 1]])

    def test_centroids_zero_masks_returns_empty(self) -> None:
        """Empty CompactMask (0 objects) must return shape (0, 2)."""
        empty_cm = CompactMask(
            [],
            np.empty((0, 2), dtype=np.int32),
            np.empty((0, 2), dtype=np.int32),
            (10, 10),
        )
        result = calculate_masks_centroids(empty_cm)
        assert result.shape == (0, 2)

    @pytest.mark.parametrize(
        ("crop_shape", "offset", "expected"),
        [
            pytest.param(
                (5_000_001, 2),
                (2_000_000_000, 0),
                (2_000_000_001, 2_500_000),
                id="large-x-offset-preserves-pixel",
            ),
            pytest.param(
                (2_000_000_000, 1),
                (0, 2_000_000_000),
                (0, 3_000_000_000),
                id="large-y-moment-avoids-integer-overflow",
                marks=pytest.mark.skipif(
                    np.dtype(int).itemsize < 8,
                    reason="expected centroid exceeds 32-bit integer range",
                ),
            ),
        ],
    )
    def test_centroids_large_solid_crops(
        self,
        crop_shape: tuple[int, int],
        offset: tuple[int, int],
        expected: tuple[int, int],
    ) -> None:
        """Compute huge solid-crop centers without dense allocation or offset loss."""
        height, width = crop_shape
        cm = _single_rle_mask(
            [0, height * width],
            crop_shape,
            offset=offset,
            image_shape=(offset[1] + height, offset[0] + width),
        )

        result = calculate_masks_centroids(cm)

        np.testing.assert_array_equal(result, [expected])


class TestRunLengthOperations:
    """Run-length reads shared by repacking and centroids.

    Covers :meth:`~supervision.detection.shapes.compact_mask.CompactMask.repack`.
    """

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(_repacked_offsets, id="repack"),
            pytest.param(calculate_masks_centroids, id="centroids"),
        ],
    )
    def test_array_subclass(
        self, operation: Callable[[CompactMask], np.ndarray]
    ) -> None:
        """Read the underlying run lengths of a masked array."""
        masks = _single_rle_mask(
            np.ma.array([1, 1], dtype=np.int32, mask=False), (1, 2)
        )

        result = operation(masks)

        np.testing.assert_array_equal(result, [[1, 0]])

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(_repacked_offsets, id="repack"),
            pytest.param(calculate_masks_centroids, id="centroids"),
        ],
    )
    def test_negative_run(self, operation: Callable[[CompactMask], np.ndarray]) -> None:
        """Reject a negative run length before accumulating positions."""
        masks = _single_rle_mask([2, -1, 3], (2, 2))

        with pytest.raises(ValueError, match="non-negative"):
            operation(masks)


@pytest.mark.parametrize(
    ("mask_2d", "expected"),
    [
        # simple foreground blob — no holes
        (
            np.array(
                [[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]],
                dtype=bool,
            ),
            False,
        ),
        # ring shape — has one hole
        (
            np.array(
                [[1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]],
                dtype=bool,
            ),
            True,
        ),
        # all-False — no holes
        (np.zeros((6, 6), dtype=bool), False),
        # all-True — no holes
        (np.ones((6, 6), dtype=bool), False),
    ],
)
def test_contains_holes_compact_roundtrip(mask_2d: np.ndarray, expected: bool) -> None:
    """contains_holes must agree after CompactMask encode→decode."""
    img_h, img_w = mask_2d.shape
    masks = mask_2d[np.newaxis]  # (1, H, W)
    cm = _make_cm(masks, (img_h, img_w))

    decoded = cm.to_dense()[0]
    assert contains_holes(decoded) == expected
    assert contains_holes(decoded) == contains_holes(mask_2d)


@pytest.mark.parametrize(
    ("mask_2d", "connectivity", "expected"),
    [
        # single contiguous blob — not multi-segment
        (
            np.array(
                [[0, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 0]],
                dtype=bool,
            ),
            4,
            False,
        ),
        # two separate blobs — multi-segment
        (
            np.array(
                [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
                dtype=bool,
            ),
            4,
            True,
        ),
        # diagonal touch — single segment under 8-connectivity
        (
            np.array(
                [[1, 1, 0, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 0, 1, 1]],
                dtype=bool,
            ),
            8,
            False,
        ),
        # all-False — not multi-segment
        (np.zeros((6, 6), dtype=bool), 4, False),
    ],
)
def test_contains_multiple_segments_compact_roundtrip(
    mask_2d: np.ndarray, connectivity: int, expected: bool
) -> None:
    """contains_multiple_segments must agree after CompactMask encode→decode."""
    img_h, img_w = mask_2d.shape
    masks = mask_2d[np.newaxis]  # (1, H, W)
    cm = _make_cm(masks, (img_h, img_w))

    decoded = cm.to_dense()[0]
    result = contains_multiple_segments(decoded, connectivity=connectivity)
    assert result == expected
    assert result == contains_multiple_segments(mask_2d, connectivity=connectivity)


# ---------------------------------------------------------------------------
# Random scenario helpers
# ---------------------------------------------------------------------------

# Varying (N, image_h, image_w) combinations for random tests.
_RANDOM_CONFIGS = [
    (1, 50, 50),
    (5, 50, 50),
    (5, 200, 300),
    (20, 100, 150),
    (20, 200, 300),
    (50, 50, 50),
    (5, 1080, 1920),
    (1, 1080, 1920),
    (20, 480, 640),
    (50, 100, 100),
]


def _random_masks_and_xyxy(
    rng: np.random.Generator,
    num_masks: int,
    img_h: int,
    img_w: int,
    fill_prob: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate *num_masks* random boolean masks with matching tight xyxy boxes.

    Each mask is built by filling a random sub-rectangle with Bernoulli noise at
    ``fill_prob``, then computing tight bounding boxes via ``mask_to_xyxy``. This
    guarantees every mask has at least one True pixel (for non-degenerate bounding
    boxes).
    """
    masks = np.zeros((num_masks, img_h, img_w), dtype=bool)
    for mask_idx in range(num_masks):
        y1 = rng.integers(0, img_h)
        y2 = rng.integers(y1, img_h)
        x1 = rng.integers(0, img_w)
        x2 = rng.integers(x1, img_w)
        region = rng.random((y2 - y1 + 1, x2 - x1 + 1)) < fill_prob
        # Ensure at least one True pixel.
        if not region.any():
            region[0, 0] = True
        masks[mask_idx, y1 : y2 + 1, x1 : x2 + 1] = region

    xyxy = mask_to_xyxy(masks).astype(np.float32)
    return masks, xyxy


class TestCompactMaskRoundtripRandom:
    """from_dense -> to_dense pixel equality across 10 random seeds.

    Uses tight bounding boxes so the round-trip must be lossless (all True pixels lie
    strictly within the crop).
    """

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_parity_seed(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        np.testing.assert_array_equal(
            cm.to_dense(),
            masks,
            err_msg=(
                f"Round-trip failed for seed={seed}, "
                f"N={num_masks}, shape=({img_h},{img_w})"
            ),
        )

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_shape_and_len(self, seed: int) -> None:
        """Len() and .shape must agree with the dense array."""
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        assert len(cm) == num_masks
        assert cm.shape == (num_masks, img_h, img_w)

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_individual_mask_access(self, seed: int) -> None:
        """Cm[i] must equal masks[i] for every index."""
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        for mask_idx in range(num_masks):
            np.testing.assert_array_equal(
                cm[mask_idx],
                masks[mask_idx],
                err_msg=f"cm[{mask_idx}] mismatch for seed={seed}",
            )


class TestCompactMaskAreaRandom:
    """Area from CompactMask equals dense .sum(axis=(1,2)) across 10 seeds."""

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_parity_seed(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        expected_area = masks.sum(axis=(1, 2))
        np.testing.assert_array_equal(
            cm.area,
            expected_area,
            err_msg=(
                f"Area mismatch for seed={seed}, N={num_masks}, shape=({img_h},{img_w})"
            ),
        )

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_sum_axis_matches_area(self, seed: int) -> None:
        """cm.sum(axis=(1,2)) must equal cm.area (the fast path)."""
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        np.testing.assert_array_equal(cm.sum(axis=(1, 2)), cm.area)


class TestCompactMaskFilterRandom:
    """Boolean filter on CompactMask matches dense fancy indexing across 10 seeds."""

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_parity_seed(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        selector = rng.random(num_masks) > 0.5
        # Guarantee at least one True in the selector so we test non-empty subsets.
        if not selector.any():
            selector[0] = True

        subset_cm = cm[selector]
        subset_dense = masks[selector]

        assert isinstance(subset_cm, CompactMask)
        assert len(subset_cm) == int(selector.sum())
        np.testing.assert_array_equal(
            subset_cm.to_dense(),
            subset_dense,
            err_msg=f"Boolean filter mismatch for seed={seed}",
        )

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_list_index(self, seed: int) -> None:
        """Integer list indexing must match dense fancy indexing."""
        rng = np.random.default_rng(seed)
        num_masks, img_h, img_w = _RANDOM_CONFIGS[seed]
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        num_selected = min(num_masks, max(1, int(rng.integers(1, num_masks + 1))))
        indices = sorted(
            rng.choice(num_masks, size=num_selected, replace=False).tolist()
        )

        subset_cm = cm[indices]
        subset_dense = masks[indices]
        np.testing.assert_array_equal(
            subset_cm.to_dense(),
            subset_dense,
            err_msg=f"List index mismatch for seed={seed}, indices={indices}",
        )


class TestCompactMaskWithOffsetRandom:
    """with_offset roundtrip matches move_masks across 10 random seeds."""

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_parity_seed(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        # Use smaller images to keep move_masks fast.
        num_masks = int(rng.integers(1, 10))
        img_h, img_w = int(rng.integers(30, 80)), int(rng.integers(30, 80))
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        # Random offset that may push some masks partially or fully off-frame.
        dx = int(rng.integers(-img_w, img_w))
        dy = int(rng.integers(-img_h, img_h))

        cm_shifted = cm.with_offset(dx=dx, dy=dy, new_image_shape=(img_h, img_w))
        expected = move_masks(
            masks=masks,
            offset=np.array([dx, dy], dtype=np.int32),
            resolution_wh=(img_w, img_h),
        )

        np.testing.assert_array_equal(
            cm_shifted.to_dense(),
            expected,
            err_msg=(
                f"with_offset mismatch for seed={seed}, "
                f"dx={dx}, dy={dy}, shape=({img_h},{img_w})"
            ),
        )

    @pytest.mark.parametrize("seed", list(range(10)))
    def test_offset_into_larger_canvas(self, seed: int) -> None:
        """Offset into a larger destination image must preserve pixels."""
        rng = np.random.default_rng(seed + 100)
        num_masks = int(rng.integers(1, 8))
        img_h, img_w = int(rng.integers(20, 50)), int(rng.integers(20, 50))
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        new_h, new_w = img_h * 2, img_w * 2
        dx = int(rng.integers(0, img_w))
        dy = int(rng.integers(0, img_h))

        cm_shifted = cm.with_offset(dx=dx, dy=dy, new_image_shape=(new_h, new_w))
        dense_shifted = cm_shifted.to_dense()

        assert dense_shifted.shape == (num_masks, new_h, new_w)
        # Manually place each original mask into the larger canvas.
        expected = np.zeros((num_masks, new_h, new_w), dtype=bool)
        for mask_idx in range(num_masks):
            expected[mask_idx, dy : dy + img_h, dx : dx + img_w] |= masks[mask_idx]

        np.testing.assert_array_equal(
            dense_shifted,
            expected,
            err_msg=f"Larger canvas offset mismatch for seed={seed}",
        )


class TestRleSplitCols:
    """Tests for _rle_split_cols: splitting F-order RLE into per-column lists."""

    @pytest.mark.parametrize(
        ("mask", "expected"),
        [
            pytest.param(
                np.ones((2, 2), dtype=bool), [[0, 2], [0, 2]], id="all-true-2x2"
            ),
            pytest.param(
                np.zeros((3, 3), dtype=bool), [[3], [3], [3]], id="all-false-3x3"
            ),
            pytest.param(
                np.array([[True, False], [True, True]], dtype=bool),
                [[0, 2], [1, 1]],
                id="mixed-2x2",
            ),
        ],
    )
    def test_splits_runs_per_column(
        self, mask: np.ndarray, expected: list[list[int]]
    ) -> None:
        """F-order RLE splits into one run list for each mask column."""
        crop_h, crop_w = mask.shape
        rle = _mask_to_rle_counts(mask)

        result = _rle_split_cols(rle, crop_h, crop_w)

        assert result == expected

    @pytest.mark.parametrize("seed", list(range(20)))
    def test_round_trip_random(self, seed: int) -> None:
        """Split columns must reconstruct the original mask for random inputs."""
        rng = np.random.default_rng(seed + 8000)
        crop_h = int(rng.integers(1, 30))
        crop_w = int(rng.integers(1, 30))
        mask = rng.random((crop_h, crop_w)) < 0.4
        rle = _mask_to_rle_counts(mask)
        per_col = _rle_split_cols(rle, crop_h, crop_w)

        assert len(per_col) == crop_w
        for c in range(crop_w):
            assert sum(per_col[c]) == crop_h, f"col {c} sum mismatch"

        # Decode each column and verify pixel equality.
        decoded = np.column_stack(
            [
                _rle_counts_to_mask(np.array(col, dtype=np.int32), crop_h, 1)
                for col in per_col
            ]
        )
        np.testing.assert_array_equal(
            decoded,
            mask,
            err_msg=f"Split round-trip failed for seed={seed}",
        )


class TestCompactMaskResize:
    """Tests for CompactMask.resize method.

    Verifies scaling behaviour, coordinate arithmetic, identity resize, empty
    collections, invalid dimensions, and dense parity with cv2.
    """

    @pytest.mark.parametrize("foreground", [True, False])
    @pytest.mark.parametrize(
        ("shape", "expected"),
        [
            pytest.param(
                (30_000, 80_000),
                [_INT32_LIMIT, 0, 2_400_000_000 - _INT32_LIMIT],
                id="single-split",
            ),
            pytest.param(
                (32_768, 131_072),
                [_INT32_LIMIT, 0, _INT32_LIMIT, 0, 2],
                id="split-across-blocks",
            ),
        ],
    )
    def test_split_runs_preserve_pixels_beyond_int32(
        self, foreground: bool, shape: tuple[int, int], expected: list[int]
    ) -> None:
        """Uniform crops keep canonical counts and pixel values across int32 splits."""
        source = _make_cm(np.full((1, 1, 1), foreground), (1, 1))
        pixels = shape[0] * shape[1]
        probes = [0, _INT32_LIMIT - 1, _INT32_LIMIT, pixels - 1]

        result = source.resize(shape)

        counts = result._rles[0]
        assert counts.dtype == np.int32
        assert counts.tolist() == ([0] if foreground else []) + expected
        assert np.all(counts >= 0)
        ends = counts.cumsum(dtype=np.int64)
        assert ends[-1] == pixels
        assert result.area.tolist() == [pixels * foreground]
        assert np.all(ends.searchsorted(probes, side="right") % 2 == foreground)

    @pytest.mark.parametrize("num_masks", [1, 8])
    @pytest.mark.parametrize("pattern", ["solid", "checkerboard"])
    @pytest.mark.parametrize(
        ("src_shape", "crop", "target_shape"),
        [
            pytest.param((10, 10), (2, 3, 3, 4), (100, 100), id="singleton-upscale"),
            pytest.param((10, 10), (0, 10, 0, 10), (100, 100), id="full-upscale"),
            pytest.param((4, 4), (1, 2, 1, 2), (2, 2), id="unsampled-singleton"),
            pytest.param((7, 9), (1, 6, 2, 8), (13, 5), id="offset-anisotropic"),
            pytest.param((6, 6), (1, 5, 2, 6), (34, 34), id="fractional-upscale"),
        ],
    )
    def test_image_grid_sampling(
        self,
        src_shape: tuple[int, int],
        crop: tuple[int, int, int, int],
        target_shape: tuple[int, int],
        pattern: str,
        num_masks: int,
    ) -> None:
        """Resize compact crops on the same sampling grid as the full image."""
        masks = np.zeros((num_masks, *src_shape), dtype=bool)
        y1, y2, x1, x2 = crop
        rows, cols = np.indices((y2 - y1, x2 - x1))
        region = np.ones(rows.shape, dtype=bool)
        if pattern == "checkerboard":
            region = (rows + cols) % 2 == 0
        crop_h, crop_w = y2 - y1, x2 - x1
        origins = [(y1, x1)] + [
            (row, col)
            for row in range(src_shape[0] - crop_h + 1)
            for col in range(src_shape[1] - crop_w + 1)
            if (row, col) != (y1, x1)
        ]
        for mask_index in range(num_masks):
            origin_y, origin_x = origins[mask_index % len(origins)]
            mask_region = region
            if mask_index >= len(origins):
                mask_region = region.copy()
                row, col = divmod(mask_index - len(origins), crop_w)
                mask_region[row, col] = not mask_region[row, col]
            masks[
                mask_index,
                origin_y : origin_y + crop_h,
                origin_x : origin_x + crop_w,
            ] = mask_region
        cm = CompactMask.from_dense(masks, mask_to_xyxy(masks), src_shape)
        original = cm.to_dense()
        expected = np.stack(
            [
                cv2.resize(
                    mask.astype(np.uint8),
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                for mask in masks
            ]
        )

        resized = cm.resize(target_shape)

        np.testing.assert_array_equal(resized.to_dense(), expected)
        np.testing.assert_array_equal(resized.area, expected.sum(axis=(1, 2)))
        np.testing.assert_array_equal(cm.to_dense(), original)

    @pytest.mark.parametrize("num_masks", [1, 8])
    def test_sparse_image_grid_sampling(self, num_masks: int) -> None:
        """Sparse crops follow full-image sampling in serial and threaded batches."""
        image_shape = (17, 19)
        masks = np.zeros((num_masks, *image_shape), dtype=bool)
        region = np.zeros((9, 10), dtype=bool)
        region[1:5, 1:4] = True
        region[6:8, 7:9] = True
        for mask_index in range(num_masks):
            row_offset, col_offset = divmod(mask_index, 4)
            masks[
                mask_index,
                row_offset : row_offset + region.shape[0],
                col_offset : col_offset + region.shape[1],
            ] = region

        cm = CompactMask.from_dense(masks, mask_to_xyxy(masks), image_shape)
        for rle, crop_shape in zip(cm._rles, cm._crop_shapes):
            crop_area = int(crop_shape[0] * crop_shape[1])
            assert len(rle) / crop_area < 0.25

        target_shape = (11, 13)
        expected = np.stack(
            [
                cv2.resize(
                    mask.astype(np.uint8),
                    (target_shape[1], target_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                for mask in masks
            ]
        )

        resized = cm.resize(target_shape)

        np.testing.assert_array_equal(resized.to_dense(), expected)
        np.testing.assert_array_equal(resized.area, expected.sum(axis=(1, 2)))

    @pytest.mark.parametrize(
        ("src_shape", "mask_slice", "target_shape", "description"),
        [
            (
                (10, 10),
                (slice(2, 5), slice(2, 5)),
                (100, 100),
                "10x upscale 10x10 to 100x100",
            ),
            (
                (480, 640),
                (slice(100, 200), slice(150, 300)),
                (240, 320),
                "HD halve 480x640 to 240x320",
            ),
            (
                (100, 200),
                (slice(20, 40), slice(50, 100)),
                (50, 400),
                "asymmetric: shrink H, grow W",
            ),
        ],
    )
    def test_scale_shape_and_offsets(
        self,
        src_shape: tuple[int, int],
        mask_slice: tuple[slice, slice],
        target_shape: tuple[int, int],
        description: str,
    ) -> None:
        """Resize scales shape and offsets proportionally."""
        img_h, img_w = src_shape
        masks = np.zeros((1, img_h, img_w), dtype=bool)
        masks[0, mask_slice[0], mask_slice[1]] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=src_shape)

        resized = cm.resize(target_shape)

        assert resized.shape == (1, target_shape[0], target_shape[1]), description

        sx = target_shape[1] / src_shape[1]
        sy = target_shape[0] / src_shape[0]
        orig_offset_x = int(cm.offsets[0, 0])
        orig_offset_y = int(cm.offsets[0, 1])
        expected_x = round(orig_offset_x * sx)
        expected_y = round(orig_offset_y * sy)
        assert abs(int(resized.offsets[0, 0]) - expected_x) <= 1, description
        assert abs(int(resized.offsets[0, 1]) - expected_y) <= 1, description

    def test_identity_preserves_rle(self) -> None:
        """Resize to same shape returns identical RLE, offsets, and crop shapes."""
        masks = np.zeros((1, 80, 80), dtype=bool)
        masks[0, 10:30, 15:45] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(80, 80))

        resized = cm.resize((80, 80))

        assert resized.shape == cm.shape
        np.testing.assert_array_equal(resized.offsets, cm.offsets)
        np.testing.assert_array_equal(resized._crop_shapes, cm._crop_shapes)
        for orig_rle, new_rle in zip(cm._rles, resized._rles):
            np.testing.assert_array_equal(orig_rle, new_rle)

    def test_empty_n0(self) -> None:
        """Resize of an empty CompactMask returns empty with new image_shape."""
        masks = np.zeros((0, 50, 50), dtype=bool)
        xyxy = np.empty((0, 4), dtype=np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(50, 50))

        resized = cm.resize((100, 200))

        assert len(resized) == 0
        assert resized.shape == (0, 100, 200)

    @pytest.mark.parametrize(
        "bad_shape",
        [
            (0, 50),
            (-1, 50),
            (50, 0),
            (50, -1),
        ],
    )
    def test_invalid_dimensions_raises(self, bad_shape: tuple[int, int]) -> None:
        """Resize with non-positive dimensions raises ValueError."""
        masks = np.zeros((1, 50, 50), dtype=bool)
        masks[0, 10:20, 10:20] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(50, 50))

        with pytest.raises(ValueError, match="positive"):
            cm.resize(bad_shape)

    def test_multi_mask_each_scales_independently(self) -> None:
        """N=4 masks at different positions all scale correctly after resize."""
        img_h, img_w = 100, 100
        target_h, target_w = 50, 50
        masks = np.zeros((4, img_h, img_w), dtype=bool)
        masks[0, 10:20, 10:20] = True
        masks[1, 30:50, 30:50] = True
        masks[2, 60:80, 60:80] = True
        masks[3, 5:10, 80:90] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        resized = cm.resize((target_h, target_w))

        assert resized.shape == (4, target_h, target_w)
        sx = target_w / img_w
        sy = target_h / img_h
        for i in range(4):
            expected_x = round(int(cm.offsets[i, 0]) * sx)
            expected_y = round(int(cm.offsets[i, 1]) * sy)
            assert abs(int(resized.offsets[i, 0]) - expected_x) <= 1, f"mask {i} x"
            assert abs(int(resized.offsets[i, 1]) - expected_y) <= 1, f"mask {i} y"

    def test_zero_extent_extreme_downscale(self) -> None:
        """Extreme downscale that collapses a 1px bbox returns valid 1x1 crop."""
        masks = np.zeros((1, 1000, 1000), dtype=bool)
        masks[0, 500, 500] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(1000, 1000))

        resized = cm.resize((2, 2))

        assert resized.shape == (1, 2, 2)
        assert int(resized._crop_shapes[0, 0]) >= 1
        assert int(resized._crop_shapes[0, 1]) >= 1
        dense = resized.to_dense()
        assert dense.shape == (1, 2, 2)

    @pytest.mark.parametrize(
        ("src_shape", "box", "new_shape"),
        [
            pytest.param(
                (640, 640), (100, 120, 100, 120), (1920, 1920), id="upscale-3x"
            ),
            pytest.param((100, 100), (10, 50, 20, 60), (50, 50), id="downscale-2x"),
            pytest.param(
                (100, 100), (13, 47, 22, 71), (137, 61), id="non-integer-ratio"
            ),
            pytest.param((90, 160), (10, 60, 30, 130), (200, 70), id="non-square"),
            pytest.param((100, 100), (10, 11, 10, 90), (200, 200), id="one-pixel-line"),
            pytest.param((100, 100), (60, 100, 70, 100), (250, 150), id="touches-edge"),
            pytest.param(
                (101, 99), (0, 101, 0, 99), (50, 33), id="full-image-odd-size"
            ),
        ],
    )
    def test_matches_dense_nearest_resize(
        self,
        src_shape: tuple[int, int],
        box: tuple[int, int, int, int],
        new_shape: tuple[int, int],
    ) -> None:
        """Resized mask equals the dense INTER_NEAREST resize pixel for pixel."""
        y1, y2, x1, x2 = box
        mask = np.zeros(src_shape, dtype=bool)
        mask[y1:y2, x1:x2] = True
        xyxy = np.array([[x1, y1, x2 - 1, y2 - 1]], dtype=np.float32)
        cm = CompactMask.from_dense(mask[np.newaxis], xyxy, image_shape=src_shape)
        expected = cv2.resize(
            mask.astype(np.uint8),
            (new_shape[1], new_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        actual = cm.resize(new_shape).to_dense()[0]

        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize("seed", list(range(20)))
    def test_matches_dense_nearest_resize_random(self, seed: int) -> None:
        """Random masks, loose boxes, and scales match the dense nearest resize."""
        rng = np.random.default_rng(seed + 500)
        img_h, img_w = (int(v) for v in rng.integers(20, 150, size=2))
        new_h, new_w = (int(v) for v in rng.integers(5, 300, size=2))
        num_masks = int(rng.integers(1, 5))
        masks, xyxy = _random_masks_and_xyxy(rng, num_masks, img_h, img_w)
        xyxy[:, :2] = np.maximum(xyxy[:, :2] - 3, 0)
        xyxy[:, 2] = np.minimum(xyxy[:, 2] + 3, img_w - 1)
        xyxy[:, 3] = np.minimum(xyxy[:, 3] + 3, img_h - 1)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))
        expected = np.stack(
            [
                cv2.resize(
                    mask.astype(np.uint8),
                    (new_w, new_h),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                for mask in masks
            ]
        )

        actual = cm.resize((new_h, new_w)).to_dense()

        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize("pixel", [503, 999])
    def test_unsampled_crop_becomes_empty_1x1_crop(self, pixel: int) -> None:
        """A mask no output pixel samples becomes an in-bounds 1x1 all-False crop."""
        masks = np.zeros((1, 1000, 1000), dtype=bool)
        masks[0, pixel, pixel] = True
        xyxy = mask_to_xyxy(masks)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(1000, 1000))

        resized = cm.resize((10, 10))

        assert resized._crop_shapes.tolist() == [[1, 1]]
        assert not resized.crop(0).any()
        assert not resized.to_dense().any()
        assert (resized.offsets >= 0).all()
        assert (resized.offsets <= 9).all()

    def test_resized_crops_stay_inside_image(self) -> None:
        """Every resized crop lies within the new image for non-uniform scaling."""
        rng = np.random.default_rng(7)
        masks, xyxy = _random_masks_and_xyxy(rng, 12, 83, 117)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(83, 117))

        resized = cm.resize((211, 29))

        crop_hs, crop_ws = resized._crop_shapes[:, 0], resized._crop_shapes[:, 1]
        assert (crop_hs >= 1).all()
        assert (crop_ws >= 1).all()
        assert (resized.offsets[:, 1] + crop_hs <= 211).all()
        assert (resized.offsets[:, 0] + crop_ws <= 29).all()


class TestNearestSourceIndex:
    """Tests for _nearest_source_index, the per-axis INTER_NEAREST sampling map."""

    @pytest.mark.parametrize(
        ("src_size", "dst_size"),
        [(1, 7), (7, 1), (5, 5), (2, 98), (3, 10), (10, 3), (101, 33), (640, 1920)],
    )
    def test_matches_resized_ramp(self, src_size: int, dst_size: int) -> None:
        """Map equals the source column each pixel of a resized column ramp takes."""
        ramp = np.arange(src_size, dtype=np.int32).reshape(1, src_size)
        expected = cv2.resize(ramp, (dst_size, 1), interpolation=cv2.INTER_NEAREST)[0]

        actual = _nearest_source_index(src_size, dst_size)

        assert np.array_equal(actual, expected)

    @pytest.mark.parametrize(
        ("src_size", "dst_size"), [(640, 1920), (1000, 10), (97, 211)]
    )
    def test_is_non_decreasing_and_in_range(self, src_size: int, dst_size: int) -> None:
        """Map is non-decreasing and only references valid source indices."""
        result = _nearest_source_index(src_size, dst_size)

        assert len(result) == dst_size
        assert (np.diff(result) >= 0).all()
        assert result.min() >= 0
        assert result.max() <= src_size - 1


class TestResizeCrop:
    """Tests for _resize_crop, which gathers source rows and columns of one crop."""

    def test_fragmented_source_cannot_force_oversized_dense_resize(self) -> None:
        """A large source run count cannot bypass the int32 output limit."""
        runs = np.broadcast_to(np.int32(1), (2**27,))

        decode = compact_mask._decodes_to_resize(runs, target_area=46_341**2)

        assert not decode

    def test_gathers_rows_and_columns(self) -> None:
        """Output pixel (r, c) copies source pixel (row_idx[r], col_idx[c])."""
        mask = np.array(
            [[True, False, False], [False, True, False], [False, False, True]]
        )
        rle = _mask_to_rle_counts(mask)
        row_idx = np.array([0, 0, 2], dtype=np.int32)
        col_idx = np.array([1, 0], dtype=np.int32)

        result_rle = _resize_crop(rle, 3, 3, row_idx, col_idx)

        result = _rle_counts_to_mask(result_rle, 3, 2)
        assert np.array_equal(result, mask[row_idx[:, None], col_idx])

    def test_all_false_crop_stays_all_false(self) -> None:
        """An all-False crop resizes to a single all-False run of the new size."""
        rle = _mask_to_rle_counts(np.zeros((4, 4), dtype=bool))
        row_idx = np.arange(6, dtype=np.int32) // 2
        col_idx = np.arange(5, dtype=np.int32) // 2

        result_rle = _resize_crop(rle, 4, 4, row_idx, col_idx)

        assert result_rle.tolist() == [30]

    @pytest.mark.parametrize(
        "pixels_per_run",
        [pytest.param(0, id="runs"), pytest.param(10**9, id="pixels")],
    )
    @pytest.mark.parametrize("density", [0.02, 0.5, 1.0])
    @pytest.mark.parametrize("target", [(5, 4), (13, 40), (60, 70)])
    def test_both_routes_match_indexing(
        self,
        target: tuple[int, int],
        density: float,
        pixels_per_run: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Sampling runs and decoding pixels both equal indexing the dense mask."""
        monkeypatch.setattr(compact_mask, "_RESIZE_DECODE_PIXELS", 0)
        monkeypatch.setattr(compact_mask, "_RESIZE_PIXELS_PER_RUN", pixels_per_run)
        mask = np.random.default_rng(0).random((23, 31)) < density
        row_idx = (np.arange(target[0]) * 23 // target[0]).astype(np.int32)
        col_idx = (np.arange(target[1]) * 31 // target[1]).astype(np.int32)

        result = _resize_crop(_mask_to_rle_counts(mask), 23, 31, row_idx, col_idx)

        expected = _mask_to_rle_counts(mask[row_idx[:, None], col_idx])
        np.testing.assert_array_equal(result, expected)


class TestResizeParallelPath:
    """Tests for CompactMask.resize() thread-pool code path (N >= 8 masks)."""

    @pytest.fixture(autouse=True)
    def _thread_small_crops(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Let the small crops of these tests reach the thread pool."""
        monkeypatch.setattr(compact_mask, "_RESIZE_PARALLEL_PIXELS", 0)

    def test_parallel_resize_correctness(self) -> None:
        """Resize() with N=10 masks exercises ThreadPoolExecutor; output is correct."""
        img_h, img_w = 80, 80
        n = 10  # above _PARALLEL_THRESHOLD = 8
        masks = np.zeros((n, img_h, img_w), dtype=bool)
        for i in range(n):
            r = 10 + i * 3
            masks[i, r : r + 8, r : r + 8] = True
        xyxy = mask_to_xyxy(masks).astype(np.float32)
        cm = CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        target = (40, 40)
        resized = cm.resize(target)

        assert resized.shape == (n, target[0], target[1])
        assert len(resized) == n
        # Each resized mask must be non-empty (the small squares survive downscale).
        for i in range(n):
            assert resized[i].any(), f"Mask {i} is empty after parallel resize"

    def test_parallel_matches_sequential(self) -> None:
        """Thread-pool path produces the same result as the sequential path."""
        img_h, img_w = 60, 60
        n_parallel = 10  # triggers thread pool
        n_sequential = 4  # stays sequential
        rng = np.random.default_rng(0)

        def _make_masks(n: int) -> CompactMask:
            masks = np.zeros((n, img_h, img_w), dtype=bool)
            for i in range(n):
                r, c = int(rng.integers(5, 30)), int(rng.integers(5, 30))
                masks[i, r : r + 10, c : c + 10] = True
            xyxy = mask_to_xyxy(masks).astype(np.float32)
            return CompactMask.from_dense(masks, xyxy, image_shape=(img_h, img_w))

        cm_par = _make_masks(n_parallel)
        cm_seq = _make_masks(n_sequential)

        target = (30, 30)
        resized_par = cm_par.resize(target)
        resized_seq = cm_seq.resize(target)

        # Both return correct shapes.
        assert resized_par.shape == (n_parallel, target[0], target[1])
        assert resized_seq.shape == (n_sequential, target[0], target[1])


class TestCompactMaskSum:
    """Tests that sum reductions on a CompactMask match the equivalent dense mask."""

    @staticmethod
    def _masks() -> np.ndarray:
        """Return dense masks whose sums differ on every axis combination."""
        masks = np.zeros((3, 6, 8), dtype=bool)
        masks[0, 1:3, 1:3] = True
        masks[1, 2:6, 2:7] = True
        masks[2, 0, 0] = True
        return masks

    @pytest.mark.parametrize(
        "axis",
        [
            None,
            0,
            1,
            2,
            -1,
            -2,
            -3,
            pytest.param((), id="no-axes"),
            pytest.param((0,), id="tuple-0"),
            pytest.param((0, 1), id="0-1"),
            pytest.param((0, 2), id="0-2"),
            pytest.param((1, 2), id="1-2-area"),
            pytest.param((2, 1), id="2-1"),
            pytest.param((-2, -1), id="negative-2-1"),
            pytest.param((0, 1, 2), id="0-1-2"),
            pytest.param(np.int64(0), id="np-int64-0"),
            pytest.param(np.int64(-1), id="np-int64-negative-1"),
            pytest.param(np.array(1), id="zero-dim-array-1"),
            pytest.param((np.int64(1), np.int64(2)), id="np-int64-tuple-area"),
        ],
    )
    def test_np_sum_matches_dense_on_every_axis(self, axis: Any) -> None:
        """np.sum on a CompactMask matches the dense values, shape and dtype."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))

        result = np.sum(cm, axis=axis)

        expected = np.sum(masks, axis=axis)
        np.testing.assert_array_equal(result, expected)
        assert np.shape(result) == np.shape(expected)
        assert result.dtype == expected.dtype

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"axis": (1, 2), "dtype": np.float32}, id="area-axis-dtype"),
            pytest.param({"dtype": np.uint8}, id="total-dtype"),
            pytest.param({"axis": (1, 2), "keepdims": True}, id="area-axis-keepdims"),
            pytest.param({"keepdims": True}, id="total-keepdims"),
            pytest.param({"axis": (1, 2), "initial": 5}, id="area-axis-initial"),
            pytest.param({"initial": 5}, id="total-initial"),
            pytest.param(
                {"axis": (1, 2), "where": np.arange(8) < 2}, id="area-axis-where"
            ),
            pytest.param({"axis": 0, "where": np.arange(8) < 2}, id="axis-0-where"),
        ],
    )
    def test_np_sum_honours_reduction_keywords(self, kwargs: dict[str, Any]) -> None:
        """Reduction keywords reach the result, including on the fast-path axis."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))

        result = np.sum(cm, **kwargs)

        expected = np.sum(masks, **kwargs)
        np.testing.assert_array_equal(result, expected)
        assert np.shape(result) == np.shape(expected)
        assert result.dtype == expected.dtype

    @pytest.mark.parametrize(
        ("axis", "shape"),
        [
            pytest.param((1, 2), (3,), id="per-mask"),
            pytest.param(0, (6, 8), id="per-pixel"),
        ],
    )
    def test_np_sum_writes_into_out(
        self, axis: int | tuple[int, ...], shape: tuple[int, ...]
    ) -> None:
        """An out array receives the result and is returned, as NumPy does."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))
        out = np.zeros(shape, dtype=np.int64)

        result = np.sum(cm, axis=axis, out=out)

        assert result is out
        np.testing.assert_array_equal(out, masks.sum(axis=axis))

    def test_positional_arguments_follow_ndarray_sum_order(self) -> None:
        """cm.sum accepts axis, dtype and out positionally, like ndarray.sum."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))
        out = np.zeros(3, dtype=np.float64)

        result = cm.sum((1, 2), np.float64, out)

        assert result is out
        np.testing.assert_array_equal(out, masks.sum(axis=(1, 2)))

    def test_np_sum_per_mask_area_does_not_materialise_dense(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """np.sum(cm, axis=(1, 2)) keeps the RLE area fast path."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))

        def fail_to_dense(self: CompactMask) -> np.ndarray:
            """Fail the test if the dense masks are built."""
            raise AssertionError("to_dense must not be called")

        monkeypatch.setattr(CompactMask, "to_dense", fail_to_dense)

        result = np.sum(cm, axis=(1, 2))

        np.testing.assert_array_equal(result, masks.sum(axis=(1, 2)))

    def test_array_axis_raises_type_error_like_dense(self) -> None:
        """A 1-D array axis raises TypeError as dense does, not ValueError."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))
        axis: Any = np.array([1, 2])

        with pytest.raises(TypeError):
            masks.sum(axis=axis)
        with pytest.raises(TypeError):
            cm.sum(axis=axis)

    @pytest.mark.parametrize(
        "axis",
        [
            pytest.param((1.0, 2.0), id="float-axes"),
            pytest.param((True, 2), id="boolean-axis"),
        ],
    )
    def test_invalid_tuple_axes_raise_type_error(self, axis: Any) -> None:
        """Invalid tuple axes raise the same error for compact and dense masks."""
        masks = self._masks()
        cm = _make_cm(masks, (6, 8))

        with pytest.raises(TypeError):
            np.sum(masks, axis=axis)
        with pytest.raises(TypeError):
            np.sum(cm, axis=axis)

    def test_rejects_unknown_keyword(self) -> None:
        """An unknown keyword raises TypeError instead of being ignored."""
        cm = _make_cm(self._masks(), (6, 8))

        with pytest.raises(TypeError, match="not_a_keyword"):
            cm.sum(axis=(1, 2), not_a_keyword=True)

    @pytest.mark.parametrize("axis", [None, 0, pytest.param((1, 2), id="1-2-area")])
    def test_np_sum_matches_dense_when_empty(
        self, axis: int | tuple[int, ...] | None
    ) -> None:
        """np.sum on a CompactMask with no masks matches an empty dense mask."""
        masks = np.zeros((0, 6, 8), dtype=bool)
        cm = _make_cm(masks, (6, 8))

        result = np.sum(cm, axis=axis)

        expected = np.sum(masks, axis=axis)
        np.testing.assert_array_equal(result, expected)
        assert np.shape(result) == np.shape(expected)
        assert result.dtype == expected.dtype


class TestFromDenseTight:
    """Tests for lossless tight-bbox encoding via CompactMask._from_dense_tight."""

    def test_encodes_minimal_crops_and_round_trips_losslessly(self) -> None:
        """Tight encoding stores minimal foreground crops, empty masks, and edges."""
        img_h, img_w = 40, 50
        masks = np.zeros((4, img_h, img_w), dtype=bool)
        masks[0, 10:15, 20:28] = True
        masks[2, 0, 0] = True
        masks[3, img_h - 2 : img_h, img_w - 3 : img_w] = True

        cm = CompactMask._from_dense_tight(masks, (img_h, img_w))

        assert cm.offsets.tolist() == [[20, 10], [0, 0], [0, 0], [47, 38]]
        assert cm._crop_shapes.tolist() == [[5, 8], [1, 1], [1, 1], [2, 3]]
        np.testing.assert_array_equal(cm.to_dense(), masks)

    def test_empty_stack_preserves_image_shape(self) -> None:
        """Encoding an empty (0, H, W) dense stack returns an empty CompactMask."""
        masks = np.zeros((0, 12, 18), dtype=bool)

        cm = CompactMask._from_dense_tight(masks, (12, 18))

        assert len(cm) == 0
        assert cm.image_shape == (12, 18)
        assert cm.to_dense().shape == (0, 12, 18)

    def test_detections_to_compact_masks_uses_tight_crops(self) -> None:
        """to_compact_masks() preserves pixels outside xyxy inside tight crops."""
        img_h, img_w = 32, 48
        masks = np.zeros((2, img_h, img_w), dtype=bool)
        masks[0, 4:10, 8:14] = True
        masks[1, 20:25, 30:36] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 5, 5], [20, 20, 22, 22]], dtype=np.float32),
            mask=masks,
        )

        compact = detections.to_compact_masks()

        assert isinstance(compact.mask, CompactMask)
        assert compact.mask.offsets.tolist() == [[8, 4], [30, 20]]
        assert compact.mask._crop_shapes.tolist() == [[6, 6], [5, 6]]
        np.testing.assert_array_equal(compact.mask.to_dense(), masks)

    def test_clips_padded_masks_before_computing_tight_bounds(self) -> None:
        """Padded callback masks larger than image_shape keep in-canvas foreground."""
        padded = np.zeros((1, 16, 14), dtype=bool)
        padded[0, 6:9, 3:7] = True
        padded[0, 14, 13] = True

        cm = CompactMask._from_dense_tight(padded, (12, 12))

        assert cm.offsets.tolist() == [[3, 6]]
        assert cm._crop_shapes.tolist() == [[3, 4]]
        np.testing.assert_array_equal(cm.to_dense(), padded[:, :12, :12])


@pytest.mark.parametrize("path", ["from_dense", "to_compact_masks"])
def test_masked_array_hidden_pixels_stay_background(path: str) -> None:
    """Hidden pixels of a `MaskedArray` must not turn back into foreground."""
    masks = np.ma.array(
        [[[True, True], [True, False]], [[True, True], [True, True]]],
        mask=[[[False, True], [True, False]], [[True, True], [True, True]]],
    )
    xyxy = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])

    if path == "from_dense":
        compact = CompactMask.from_dense(masks, xyxy, image_shape=(2, 2))
    else:
        detections = Detections(xyxy=xyxy, mask=masks).to_compact_masks()
        assert isinstance(detections.mask, CompactMask)
        compact = detections.mask

    np.testing.assert_array_equal(compact.to_dense(), masks.filled(False))
