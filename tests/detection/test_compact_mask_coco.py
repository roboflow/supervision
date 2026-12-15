"""Reduced-grid COCO RLE resizing and compact mask export."""

import tracemalloc
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.detection.inference import adapters
from supervision.detection.shapes import compact_mask
from supervision.detection.shapes.converters import _base48_encode, _delta_encode


def _mask(shape: tuple[int, int], pattern: str) -> np.ndarray:
    """Build masks including full frames, checkerboards and edge-touching foreground."""
    height, width = shape
    if pattern == "full":
        return np.ones(shape, dtype=bool)
    if pattern == "checkerboard":
        rows, columns = np.indices(shape)
        return ((rows + columns) % 2).astype(bool)
    mask = np.zeros(shape, dtype=bool)
    if pattern == "rectangle":
        mask[
            height // 4 : max(height // 4 + 1, 3 * height // 4),
            width // 4 : max(width // 4 + 1, 3 * width // 4),
        ] = True
    elif pattern == "edge":
        mask[-1, :] = True
        mask[:, -1] = True
    elif pattern == "fragmented":
        mask = np.random.default_rng(42).random(shape) > 0.7
    return mask


def _rle(mask: np.ndarray, kind: str = "str") -> dict[str, Any]:
    """Encode a fixture into one of the supported COCO count representations."""
    counts: list[int] | str | bytes = sv.mask_to_rle(mask, compressed=kind != "list")
    if kind == "bytes" and isinstance(counts, str):
        counts = counts.encode()
    return {"size": list(mask.shape), "counts": counts}


def _alternating_rows_counts(height: int) -> np.ndarray:
    """Return the counts of a one-column mask whose even rows are foreground."""
    mask = np.zeros((height, 1), dtype=bool)
    mask[::2] = True
    return np.array(_rle(mask, "list")["counts"], dtype=np.int32)


def _peak_traced_bytes(function: Callable[[], np.ndarray]) -> tuple[np.ndarray, int]:
    """Run a call and return its result with the peak memory it allocated."""
    was_tracing = tracemalloc.is_tracing()
    tracemalloc.start()
    baseline, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    try:
        result = function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return result, peak - baseline


def _response(mask: np.ndarray, shape: tuple[int, int], kind: str) -> dict[str, Any]:
    """Wrap a mask with a detector box deliberately smaller than its foreground."""
    return {
        "image": {"height": shape[0], "width": shape[1]},
        "predictions": [
            {
                "x": 20,
                "y": 20,
                "width": 4,
                "height": 4,
                "class": "object",
                "class_id": 0,
                "confidence": 0.9,
                "rle": _rle(mask, kind),
            }
        ],
    }


class TestCompactMaskFromCocoRleResize:
    """Full-image resizing preserves source sampling and mask boundaries."""

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((1, 1), id="single-pixel"),
            pytest.param((3, 5), id="tiny"),
            pytest.param((12, 16), id="small"),
            pytest.param((178, 218), id="model-grid"),
        ],
    )
    @pytest.mark.parametrize(
        "pattern", ["empty", "full", "rectangle", "edge", "fragmented"]
    )
    @pytest.mark.parametrize("scale", ["same", "four", "uneven", "down"])
    def test_matches_nearest_neighbor_pixels(
        self, shape: tuple[int, int], pattern: str, scale: str
    ) -> None:
        """Identity, integer, fractional and downscaled grids retain exact pixels."""
        height, width = shape
        target = {
            "same": shape,
            "four": (4 * height, 4 * width),
            "uneven": (max(1, 3 * height - 1), 3 * width + 1),
            "down": (max(1, height // 2), max(1, width // 2)),
        }[scale]
        mask = _mask(shape, pattern)
        expected = cv2.resize(
            mask.astype(np.uint8),
            (target[1], target[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        result = sv.CompactMask.from_coco_rle(
            [_rle(mask)], image_shape=target, resize=True
        )

        np.testing.assert_array_equal(result.to_dense()[0], expected)
        assert result.shape == (1, *target)
        np.testing.assert_array_equal(result.offsets, [[0, 0]])

    @pytest.mark.parametrize(
        ("source", "target"),
        [
            pytest.param((12, 16), (34, 64), id="12x16-to-34x64"),
            pytest.param((136, 240), (1080, 1920), id="136x240-to-1080x1920"),
        ],
    )
    def test_matches_backend_resize_on_every_edge(
        self, source: tuple[int, int], target: tuple[int, int]
    ) -> None:
        """Rows or columns sampled unlike the dense resize flip checkerboard pixels."""
        mask = _mask(source, "checkerboard")
        expected = cv2.resize(
            mask.astype(np.uint8),
            (target[1], target[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

        result = sv.CompactMask.from_coco_rle(
            [_rle(mask)], image_shape=target, resize=True
        )

        np.testing.assert_array_equal(result.to_dense()[0], expected)

    def test_accepts_empty_batch(self) -> None:
        """An empty carrier retains its declared target canvas."""
        result = sv.CompactMask.from_coco_rle([], image_shape=(48, 64), resize=True)

        assert result.shape == (0, 48, 64)
        assert result.to_coco_rle() == []

    def test_handles_mixed_source_grids(self) -> None:
        """Each RLE is resized from its own grid while preserving row order."""
        masks = [_mask((12, 16), "rectangle"), _mask((7, 9), "edge")]
        expected = np.stack(
            [
                cv2.resize(
                    m.astype(np.uint8), (64, 48), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                for m in masks
            ]
        )

        result = sv.CompactMask.from_coco_rle(
            [_rle(m) for m in masks], image_shape=(48, 64), resize=True
        )

        np.testing.assert_array_equal(result.to_dense(), expected)

    @pytest.mark.parametrize(
        ("bad", "message"),
        [
            pytest.param(
                {"size": [0, 4], "counts": [0]},
                "positive integers",
                id="zero-dimension",
            ),
            pytest.param(
                {"size": [12, 16], "counts": [-1, 193]},
                "non-negative",
                id="negative-run",
            ),
            pytest.param(
                {"size": [12, 16], "counts": [1]},
                "sum of COCO RLE counts",
                id="wrong-area",
            ),
            pytest.param(
                {"size": [12, 16], "counts": []}, "cannot be empty", id="empty-counts"
            ),
            pytest.param(
                {"size": [12, 16]}, "'size' and 'counts'", id="missing-counts"
            ),
            pytest.param(
                {"size": [1.5, 4], "counts": [6]},
                "positive integers",
                id="fractional-dimension",
            ),
            pytest.param(
                {"size": None, "counts": [6]}, "integer dimensions", id="missing-shape"
            ),
            pytest.param(
                {"size": [2, 3], "counts": [2**32 + 6]},
                "Invalid COCO RLE counts",
                id="run-overflow",
            ),
            pytest.param(
                {"size": [2, 2], "counts": [0.5, 4]},
                "Invalid COCO RLE counts",
                id="fractional-count",
            ),
            pytest.param(
                {"size": [2, 2], "counts": np.array([0.5, 4], dtype=object)},
                "Invalid COCO RLE counts",
                id="fractional-object-count",
            ),
            pytest.param(
                {"size": [2, 2], "counts": np.array([np.inf, 4])},
                "Invalid COCO RLE counts",
                id="nonfinite-count",
                marks=pytest.mark.filterwarnings(
                    "error:invalid value encountered in cast:RuntimeWarning"
                ),
            ),
        ],
    )
    def test_rejects_invalid_rle(self, bad: dict[str, Any], message: str) -> None:
        """Malformed dimensions and counts cannot enter the resize path."""
        with pytest.raises(ValueError, match=message):
            sv.CompactMask.from_coco_rle([bad], image_shape=(48, 64), resize=True)

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((0, 4), id="zero"),
            pytest.param((-1, 4), id="negative"),
            pytest.param((32769, 4), id="oversized"),
            pytest.param((True, 4), id="boolean"),
        ],
    )
    def test_rejects_invalid_target(self, shape: tuple[int, int]) -> None:
        """Even empty batches validate target dimensions before construction."""
        with pytest.raises(ValueError, match="positive integers"):
            sv.CompactMask.from_coco_rle([], image_shape=shape, resize=True)

    @pytest.mark.parametrize(
        "target",
        [
            pytest.param((48, 64), id="dense-crop-path"),
            pytest.param((150, 200), id="column-crop-path"),
        ],
    )
    def test_crops_resized_mask_to_boxes(self, target: tuple[int, int]) -> None:
        """Boxes address the target grid and crop the mask after it is resized."""
        height, width = target
        mask = _mask((12, 16), "fragmented")
        boxes = np.array([[width // 4, height // 4, width // 2, height // 2]])
        resized = cv2.resize(
            mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        expected = sv.CompactMask.from_dense(resized[None], boxes, target)

        result = sv.CompactMask.from_coco_rle([_rle(mask)], boxes, target, resize=True)

        np.testing.assert_array_equal(result.to_dense(), expected.to_dense())
        np.testing.assert_array_equal(result.offsets, expected.offsets)


class TestResizeRleCounts:
    """Run-space resizing keeps exact counts and memory close to its output."""

    def test_rows_joined_by_downscale_stay_below_dense_mask(self) -> None:
        """A downscale that joins every foreground row never expands per row."""
        counts = _alternating_rows_counts(2048)

        result, peak = _peak_traced_bytes(
            lambda: compact_mask._resize_rle_counts(counts, (2048, 1), (1024, 1024))
        )

        assert result.tolist() == [0, 1024 * 1024]
        assert peak < 1024 * 1024

    def test_fragmented_output_peak_stays_near_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Blocks of target columns keep temporaries small beside a large output."""
        monkeypatch.setattr(compact_mask, "_RESIZE_BLOCK_INTERVALS", 4096)
        counts = _alternating_rows_counts(1024)

        result, peak = _peak_traced_bytes(
            lambda: compact_mask._resize_rle_counts(counts, (1024, 1), (1024, 1024))
        )

        np.testing.assert_array_equal(result, np.r_[0, np.ones(1024 * 1024)])
        assert peak < 2 * result.nbytes

    @pytest.mark.parametrize(
        "pattern", ["empty", "full", "edge", "checkerboard", "fragmented"]
    )
    @pytest.mark.parametrize(
        "target",
        [pytest.param((29, 37), id="upscale"), pytest.param((5, 7), id="downscale")],
    )
    @pytest.mark.parametrize("block_intervals", [1, 2, 3])
    def test_block_seams_keep_canonical_counts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        pattern: str,
        target: tuple[int, int],
        block_intervals: int,
    ) -> None:
        """Any block size gives the counts of the dense nearest-neighbor resize."""
        monkeypatch.setattr(compact_mask, "_RESIZE_BLOCK_INTERVALS", block_intervals)
        mask = _mask((12, 16), pattern)
        expected = cv2.resize(
            mask.astype(np.uint8),
            (target[1], target[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        counts = np.array(_rle(mask, "list")["counts"], dtype=np.int32)

        result = compact_mask._resize_rle_counts(counts, (12, 16), target)

        assert result.tolist() == sv.mask_to_rle(expected, compressed=False)


class TestCompactMaskFromCocoRleWithoutBoxes:
    """Omitting boxes keeps each mask on the whole image canvas."""

    def test_keeps_full_frame(self) -> None:
        """Image-sized RLE without boxes retains every pixel at zero offset."""
        mask = _mask((12, 16), "edge")

        result = sv.CompactMask.from_coco_rle([_rle(mask)], image_shape=(12, 16))

        np.testing.assert_array_equal(result.to_dense()[0], mask)
        np.testing.assert_array_equal(result.offsets, [[0, 0]])

    def test_accepts_whole_number_float_counts(self) -> None:
        """Whole-number float counts decode to the full foreground mask."""
        rle = {"size": [2, 2], "counts": [0.0, 4.0]}

        result = sv.CompactMask.from_coco_rle([rle], image_shape=(2, 2))

        np.testing.assert_array_equal(result.to_dense(), np.ones((1, 2, 2), dtype=bool))

    def test_rejects_other_grid_without_resize(self) -> None:
        """A mismatched RLE size stays an error unless resizing is requested."""
        mask = _mask((12, 16), "edge")

        with pytest.raises(ValueError, match="RLE size"):
            sv.CompactMask.from_coco_rle([_rle(mask)], image_shape=(48, 64))

    def test_requires_image_shape(self) -> None:
        """The image canvas cannot be omitted along with the boxes."""
        with pytest.raises(TypeError, match="image_shape"):
            sv.CompactMask.from_coco_rle([])


class TestCompactMaskToCocoRle:
    """COCO export includes crop offsets and requires no dense materialization."""

    @pytest.mark.parametrize(
        "pattern", ["empty", "full", "rectangle", "edge", "fragmented"]
    )
    @pytest.mark.parametrize(
        "box",
        [
            pytest.param([0, 0, 15, 11], id="full-frame"),
            pytest.param([3, 2, 13, 9], id="offset-crop"),
            pytest.param([15, 11, 15, 11], id="corner-pixel"),
        ],
    )
    @pytest.mark.parametrize("compressed", [True, False])
    def test_round_trips_stored_foreground(
        self, pattern: str, box: list[int], compressed: bool
    ) -> None:
        """Exported masks match stored pixels, including zeros outside the crop."""
        mask = _mask((12, 16), pattern)
        compact = sv.CompactMask.from_dense(mask[None], np.array([box]), (12, 16))
        expected = compact.to_dense()[0]

        with patch.object(
            sv.CompactMask, "to_dense", side_effect=AssertionError("dense export")
        ):
            encoded = compact.to_coco_rle(compressed=compressed)[0]

        assert encoded["size"] == [12, 16]
        np.testing.assert_array_equal(
            sv.rle_to_mask(encoded["counts"], (16, 12)), expected
        )

    @pytest.mark.parametrize("stripes", [10, 47, 48, 400])
    def test_text_matches_scalar_encoder(self, stripes: int) -> None:
        """Short and long run lists export as the scalar encoder writes them."""
        mask = np.zeros((20, 900), dtype=bool)
        # One pixel per stripe gives two run lengths, plus the trailing background.
        mask[3, 1 : 2 * stripes : 2] = True
        box = np.array([[0, 0, 899, 19]])
        compact = sv.CompactMask.from_dense(mask[None], box, (20, 900))

        text = compact.to_coco_rle()[0]["counts"]
        counts = compact.to_coco_rle(compressed=False)[0]["counts"]

        assert counts == _rle(mask, "list")["counts"]
        assert len(counts) == 2 * stripes + 1
        assert text == _base48_encode(_delta_encode(counts))

    def test_preserves_sliced_detection_order(self) -> None:
        """Filtering and reordering masks keeps exports aligned with detections."""
        masks = np.stack([_mask((12, 16), "rectangle"), _mask((12, 16), "edge")])
        compact = sv.CompactMask.from_coco_rle(
            [_rle(m) for m in masks], image_shape=(12, 16)
        )
        selected = compact[[1, 0, 1]]

        encoded = selected.to_coco_rle()

        actual = np.stack([sv.rle_to_mask(r["counts"], (16, 12)) for r in encoded])
        np.testing.assert_array_equal(actual, masks[[1, 0, 1]])

    def test_emits_known_coco_counts(self) -> None:
        """Offset export follows COCO column-major order independently of decoding."""
        compact = sv.CompactMask(
            [np.array([0, 1], dtype=np.int32)],
            np.array([[1, 1]], dtype=np.int32),
            np.array([[2, 1]], dtype=np.int32),
            (4, 5),
        )

        encoded = compact.to_coco_rle(compressed=False)

        assert encoded == [{"size": [4, 5], "counts": [9, 1, 10]}]

    @pytest.mark.parametrize(
        "offset",
        [
            pytest.param((5, 0), id="past-right"),
            pytest.param((0, 4), id="past-bottom"),
            pytest.param((-1, 0), id="negative-x"),
            pytest.param((0, -1), id="negative-y"),
        ],
    )
    def test_rejects_crop_outside_canvas(self, offset: tuple[int, int]) -> None:
        """A crop outside the image canvas cannot be exported."""
        compact = sv.CompactMask(
            [np.array([0, 1], dtype=np.int32)],
            np.array([[1, 1]], dtype=np.int32),
            np.array([offset], dtype=np.int32),
            (4, 5),
        )

        with pytest.raises(ValueError, match="fit inside the image canvas"):
            compact.to_coco_rle()

    @pytest.mark.parametrize(
        "build",
        [
            pytest.param(
                lambda: sv.CompactMask.from_dense(
                    np.tile([False, True, True, False], (6, 1))[None],
                    np.array([[1, 0, 2, 5]]),
                    (6, 4),
                ),
                id="full-height-crop",
            ),
            pytest.param(
                lambda: sv.CompactMask.from_dense(
                    _mask((12, 16), "fragmented")[None],
                    np.array([[3, 2, 13, 9]]),
                    (12, 16),
                ),
                id="fragmented-crop",
            ),
            pytest.param(
                lambda: sv.CompactMask.from_coco_rle(
                    [{"size": [4, 4], "counts": [0, 0, 16]}], image_shape=(4, 4)
                ),
                id="stored-empty-foreground-run",
            ),
            pytest.param(
                lambda: sv.CompactMask.from_coco_rle(
                    [{"size": [4, 4], "counts": [2, 3, 0, 4, 7]}], image_shape=(4, 4)
                ),
                id="stored-empty-background-run",
            ),
            pytest.param(
                lambda: sv.CompactMask.from_coco_rle(
                    [{"size": [4, 1], "counts": [0, 1, 1, 2]}],
                    image_shape=(2, 1),
                    resize=True,
                ),
                id="downscale-closes-gap",
            ),
        ],
    )
    def test_matches_pycocotools_encoding(
        self, build: Callable[[], sv.CompactMask]
    ) -> None:
        """Exported bytes, area and box equal pycocotools' encoding of the pixels."""
        mask_utils = pytest.importorskip("pycocotools.mask")
        compact = build()
        dense = compact.to_dense()[0].astype(np.uint8)
        expected = mask_utils.encode(np.asfortranarray(dense))

        encoded = compact.to_coco_rle()[0]

        actual = {"size": encoded["size"], "counts": encoded["counts"].encode()}
        assert actual["counts"] == expected["counts"]
        assert mask_utils.area(actual) == mask_utils.area(expected)
        np.testing.assert_array_equal(
            mask_utils.toBbox(actual), mask_utils.toBbox(expected)
        )


class TestDetectionsFromReducedRle:
    """Compact parsing preserves masks and overlays without dense conversion."""

    @pytest.mark.parametrize("kind", ["str", "bytes", "list"])
    @pytest.mark.parametrize(
        "target",
        [
            pytest.param((48, 64), id="integer-scale"),
            pytest.param((43, 61), id="fractional-scale"),
        ],
    )
    def test_avoids_dense_materialization(
        self, kind: str, target: tuple[int, int]
    ) -> None:
        """Reduced RLE stays compact and keeps pixels outside the detector box."""
        result = _response(_mask((12, 16), "edge"), target, kind)
        expected = sv.Detections.from_inference(result)

        with (
            patch.object(
                adapters, "rle_to_mask", side_effect=AssertionError("dense decode")
            ),
            patch.object(
                compact_mask,
                "_rle_counts_to_mask",
                side_effect=AssertionError("dense crop decode"),
            ),
            patch.object(
                sv.CompactMask, "from_dense", side_effect=AssertionError("dense encode")
            ),
        ):
            actual = sv.Detections.from_inference(result, compact_masks=True)

        assert isinstance(actual.mask, sv.CompactMask)
        np.testing.assert_array_equal(actual.xyxy, expected.xyxy)
        np.testing.assert_array_equal(actual.mask.to_dense(), expected.mask)

    @pytest.mark.parametrize(
        ("rle_shape", "image_shape"),
        [
            pytest.param((1, 2), (1, 32769), id="wide-image"),
            pytest.param((2, 1), (32769, 1), id="tall-image"),
            pytest.param((1, 32769), (2, 4), id="wide-rle-grid"),
            pytest.param((32769, 1), (2, 4), id="tall-rle-grid"),
            pytest.param((1, 32769), (1, 32769), id="wide-image-sized-rle"),
            pytest.param((32769, 1), (32769, 1), id="tall-image-sized-rle"),
        ],
    )
    def test_keeps_masks_beyond_run_space_ceiling(
        self, rle_shape: tuple[int, int], image_shape: tuple[int, int]
    ) -> None:
        """A side above 32768 on the grid or image decodes densely and keeps masks."""
        rle_prediction = {
            "x": 0.5,
            "y": 0.5,
            "width": 1,
            "height": 1,
            "class": "object",
            "class_id": 0,
            "confidence": 0.9,
            "rle": {
                "size": list(rle_shape),
                "counts": [0, rle_shape[0] * rle_shape[1]],
            },
        }
        polygon_prediction = {
            "x": 0.5,
            "y": 0.5,
            "width": 1,
            "height": 1,
            "class": "object",
            "class_id": 0,
            "confidence": 0.8,
            "points": [
                {"x": 0, "y": 0},
                {"x": 1, "y": 0},
                {"x": 1, "y": 1},
                {"x": 0, "y": 1},
            ],
        }
        result = {
            "image": {"height": image_shape[0], "width": image_shape[1]},
            "predictions": [rle_prediction, polygon_prediction],
        }
        expected = sv.Detections.from_inference(result)

        actual = sv.Detections.from_inference(result, compact_masks=True)

        assert isinstance(actual.mask, sv.CompactMask)
        assert actual.mask.shape == (2, *image_shape)
        np.testing.assert_array_equal(actual.mask.to_dense(), expected.mask)

    def test_preserves_mask_annotation(self) -> None:
        """Compact and dense masks produce identical full-frame overlays."""
        result = _response(_mask((12, 16), "edge"), (48, 64), "str")
        dense = sv.Detections.from_inference(result)
        compact = sv.Detections.from_inference(result, compact_masks=True)
        scene = np.zeros((48, 64, 3), dtype=np.uint8)
        expected = sv.MaskAnnotator().annotate(scene.copy(), dense)

        actual = sv.MaskAnnotator().annotate(scene.copy(), compact)

        np.testing.assert_array_equal(actual, expected)
