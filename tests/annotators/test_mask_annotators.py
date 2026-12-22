"""Tests for mask and polygon annotators, including BGRA/single-channel paths."""

from collections.abc import Callable
from functools import partial
from typing import Any, NoReturn, cast
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision._cv2._image as image_module
from supervision import _cv2 as cv2
from supervision.annotators import core
from supervision.annotators.base import BaseAnnotator
from supervision.annotators.core import (
    BackgroundOverlayAnnotator,
    BoxAnnotator,
    BoxCornerAnnotator,
    CircleAnnotator,
    ColorAnnotator,
    ComparisonAnnotator,
    DotAnnotator,
    EllipseAnnotator,
    HaloAnnotator,
    LabelAnnotator,
    MaskAnnotator,
    OrientedBoxAnnotator,
    PercentageBarAnnotator,
    PolygonAnnotator,
    RoundBoxAnnotator,
    TriangleAnnotator,
    _blend_sparse_masks,
    _paint_masks_by_area,
)
from supervision.annotators.utils import ColorLookup
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.masks import _masks_to_roi
from supervision.draw.color import Color, ColorPalette
from supervision.image.ops import (
    _composite_coverage_over_bgra,
    _composite_over_bgra,
    _opacity_alpha,
)
from tests.helpers import (
    _create_detections,
    assert_image_mostly_same,
    peak_traced_bytes,
)


@pytest.mark.parametrize(
    ("annotator_factory", "detections"),
    [
        pytest.param(MaskAnnotator, Detections.empty(), id="mask-empty"),
        pytest.param(
            partial(MaskAnnotator, color_lookup=ColorLookup.INDEX),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="mask-without-masks",
        ),
        pytest.param(PolygonAnnotator, Detections.empty(), id="polygon-empty"),
        pytest.param(
            partial(PolygonAnnotator, color_lookup=ColorLookup.INDEX),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="polygon-without-masks",
        ),
    ],
)
def test_nothing_to_draw_leaves_scene_unchanged(
    annotator_factory: Callable[..., Any],
    detections: Detections,
    test_image: np.ndarray,
) -> None:
    """Empty or mask-less detections leave the scene unchanged."""
    annotator = annotator_factory()

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    assert np.array_equal(test_image, result)


class _StrictFloat(float):
    """Float that refuses comparisons, as some opacity wrappers do."""

    def __ge__(self, other: object) -> NoReturn:
        """Refuse comparisons."""
        raise TypeError("no comparisons")

    def __le__(self, other: object) -> NoReturn:
        """Refuse comparisons."""
        raise TypeError("no comparisons")


def _bgra_scene(kind: str) -> npt.NDArray[np.uint8]:
    """Return a 62x80 BGRA scene of mixed alpha stored as `kind` describes."""
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, (62, 80, 4), dtype=np.uint8)
    frame[..., 3] = rng.choice([0, 7, 128, 255], (62, 80))
    if kind == "flipped":
        return frame[:, ::-1]
    if kind == "shared-rows":
        return np.lib.stride_tricks.as_strided(
            frame[:1], shape=frame.shape, strides=(0, *frame.strides[1:])
        )
    if kind == "masked":
        return np.ma.MaskedArray(frame, mask=False)
    return frame


def _corner_masks() -> npt.NDArray[np.bool_]:
    """Return two 200x300 masks filling 3x3 squares in opposite corners."""
    masks = np.zeros((2, 200, 300), dtype=bool)
    masks[0, :3, :3] = masks[1, -3:, -3:] = True
    return masks


def _expected_bgra(
    scene: npt.NDArray[np.uint8],
    overlay: npt.NDArray[np.uint8],
    union: npt.NDArray[np.bool_],
    opacity: float,
) -> npt.NDArray[np.uint8]:
    """Composite `overlay` over BGRA `scene` at `opacity` where `union` is set."""
    alpha = _opacity_alpha(union.shape, opacity, where=union)
    return _composite_over_bgra(scene, overlay, alpha)


def _corner_pixel_frame() -> tuple[npt.NDArray[np.uint8], Detections]:
    """Return a gray BGRA frame and two detections marking its opposite corners."""
    frame = np.full((40, 40, 4), 200, dtype=np.uint8)
    masks = np.zeros((2, 40, 40), dtype=bool)
    masks[0, 0, 0] = True
    masks[1, 39, 39] = True
    detections = Detections(
        xyxy=np.array([[0, 0, 0, 0], [39, 39, 39, 39]], dtype=float),
        mask=masks,
        class_id=np.array([0, 0]),
    )
    return frame, detections


class TestMaskAnnotator:
    """Tests for MaskAnnotator class."""

    @pytest.mark.parametrize(
        ("make_masks", "shared"),
        [
            pytest.param(np.asarray, True, id="dense"),
            pytest.param(np.asfortranarray, True, id="column-major"),
            pytest.param(np.ma.asarray, False, id="subclass"),
            pytest.param(np.ones_like, False, id="full-frame"),
            pytest.param(
                lambda _: np.zeros((4, 256, 256), dtype=bool),
                True,
                id="all-empty",
            ),
            pytest.param(
                lambda masks: np.pad(masks, ((0, 0), (0, 136), (0, 96))),
                True,
                id="coincident-crops",
            ),
        ],
    )
    def test_only_eligible_masks_share_foreground_bounds(
        self, make_masks: Callable[[np.ndarray], np.ndarray], shared: bool
    ) -> None:
        """Only eligible dense foregrounds share bounds across the two stages."""
        data = np.zeros((4, 120, 160), dtype=bool)
        data[:, 12:27, 33:57] = True
        masks = make_masks(data)
        boxes = np.tile([33, 12, 56, 26], (4, 1))
        detections = Detections(xyxy=boxes, mask=masks)
        scene = np.zeros((*masks.shape[1:], 3), dtype=np.uint8)
        expected = scene.copy()
        expected[masks[0].astype(bool)] = Color.RED.as_bgr()
        annotator = MaskAnnotator(
            color=Color.RED, opacity=1.0, color_lookup=ColorLookup.INDEX
        )
        # Coincident crops reject the sparse NumPy blend after it checks the bounds.
        with (
            patch.object(cv2, "_IS_CV2_AVAILABLE", False),
            patch.object(core, "_mask_boxes", wraps=core._mask_boxes) as bounds,
            patch.object(core, "_masks_to_roi", wraps=_masks_to_roi) as roi,
        ):
            result = annotator.annotate(scene, detections)

        assert result is scene
        np.testing.assert_array_equal(result, expected)
        assert bounds.call_count == int(shared)
        assert (roi.call_args.args[3] is not None) == shared

    def test_overlapping_masks_follow_custom_area_order(self) -> None:
        """A custom area ranking can put the larger mask on top."""

        class ReversedArea(Detections):
            """Reverse the default mask ranking."""

            @property
            def area(self) -> npt.NDArray[np.generic]:
                """Give larger masks a lower sort key."""
                return -super().area.astype(np.int64)

        masks = np.zeros((2, 192, 192), dtype=bool)
        masks[0, 5:60, 5:60] = True
        masks[1, 15:24, 15:24] = True
        detections = ReversedArea(
            xyxy=np.array([[5, 5, 59, 59], [15, 15, 23, 23]]), mask=masks
        )
        scene = np.zeros((192, 192, 3), dtype=np.uint8)
        annotator = MaskAnnotator(
            color=ColorPalette(colors=[Color.RED, Color.BLUE]),
            color_lookup=ColorLookup.INDEX,
            opacity=1.0,
        )

        result = annotator.annotate(scene, detections)

        assert result[16, 16].tolist() == [0, 0, 255]

    def test_small_foreground_needs_less_memory_than_a_full_frame_union(self) -> None:
        """Coincident masks keep their holes without a scene-sized foreground map."""
        masks = np.zeros((6, 480, 800), dtype=bool)
        masks[:, 12:27, 33:57] = True
        masks[:, 17:20, 42:44] = False
        detections = Detections(xyxy=np.tile([33, 12, 56, 26], (6, 1)), mask=masks)
        scene = np.full((480, 800), 23, dtype=np.uint8)
        annotated = scene.copy()
        annotator = MaskAnnotator(
            color=Color.WHITE, opacity=1.0, color_lookup=ColorLookup.INDEX
        )

        with patch.object(core, "_can_reuse_mask_bounds", return_value=False):
            expected, baseline = peak_traced_bytes(
                lambda: annotator.annotate(scene, detections)
            )

        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(annotated, detections)
        )

        np.testing.assert_array_equal(result, expected)
        assert result[12, 33] == 255
        assert result[17, 42] == 23
        assert peak < baseline * 3 // 4

    def test_loose_detections_keep_the_smaller_mask_on_top(self) -> None:
        """Count occupied pixels even if boxes miss a mask or cover a hole."""
        masks = np.zeros((4, 120, 160), dtype=bool)
        masks[0, 10:41, 20:61] = True
        masks[1, 8:50, 15:68] = True
        masks[1, 12:49, 16:65] = False
        masks[2, 70:76, 80:85] = True
        detections = Detections(
            xyxy=np.tile([21, 20, 30, 25], (4, 1)),
            mask=masks,
            class_id=np.array([0, 1, 0, 1]),
        )
        scene = np.zeros((120, 160, 3), dtype=np.uint8)
        palette = ColorPalette(colors=[Color.RED, Color.BLUE])
        expected = scene.copy()
        expected[masks[0] | masks[2]] = Color.RED.as_bgr()
        expected[masks[1]] = Color.BLUE.as_bgr()

        result = MaskAnnotator(color=palette, opacity=1.0).annotate(scene, detections)

        np.testing.assert_array_equal(result, expected)
        assert result[10, 20].tolist() == [255, 0, 0]

    @pytest.mark.parametrize(
        "compact", [pytest.param(False, id="dense"), pytest.param(True, id="compact")]
    )
    def test_strided_bgr_paint(self, compact: bool) -> None:
        """Draw a crop with holes while preserving the original row stride."""
        scene = np.arange(54 * 86 * 3, dtype=np.uint8).reshape(54, 86, 3)
        mask = np.zeros((54, 43), dtype=bool)
        mask[3:42, 7:41] = True
        mask[10:30, 13:31] = False
        detections = Detections(
            xyxy=np.array([[7, 3, 40, 41]]), mask=mask[None], class_id=np.array([0])
        )
        if compact:
            detections = detections.to_compact_masks()
        color = Color(r=123, g=230, b=255)
        expected = scene.copy()
        expected[:, ::2][mask] = color.as_bgr()
        view = scene[:, ::2]

        result = MaskAnnotator(color=color, opacity=1.0).annotate(view, detections)

        assert result is view
        np.testing.assert_array_equal(scene, expected)

    def test_annotate_with_single_mask(
        self, test_image: np.ndarray, test_mask: np.ndarray
    ) -> None:
        """Test that annotate method correctly draws a single mask."""
        detections = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        annotator = MaskAnnotator(
            color=Color.RED, opacity=1.0, color_lookup=ColorLookup.INDEX
        )
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert_image_mostly_same(test_image, result, similarity_threshold=0.6)

    @pytest.mark.parametrize("compact", [False, True])
    @pytest.mark.parametrize("opacity", [0.0, 0.48, 0.5, 1.0])
    def test_sparse_overlays_use_original_pixels(
        self, compact: bool, opacity: float
    ) -> None:
        """Blend the top color once through a strided view with holes."""
        height, width = 224, 371
        data = np.random.default_rng(42).integers(
            0, 256, size=(height, width * 2, 3), dtype=np.uint8
        )
        scene = data[:, ::2]
        expected = data.copy()
        painted = scene.copy()
        masks = np.zeros((4, height, width), dtype=bool)
        masks[0, :32, :38] = True
        masks[1, -32:, -38:] = True
        # The largest box has less foreground than mask 0, so it paints last.
        masks[2, 3:39, 19:58] = True
        masks[2, 5:36, 21:56] = False
        boxes = np.array(
            [[0, 0, 37, 31], [333, 192, 370, 223], [19, 3, 57, 38], [0, 0, 0, 0]]
        )
        detections = Detections(
            xyxy=boxes,
            mask=CompactMask.from_dense(masks, boxes, (height, width))
            if compact
            else masks,
        )
        palette = ColorPalette(colors=[Color.RED, Color.BLUE, Color.GREEN])
        lookup = np.array([1, 0, 2, 1])
        for i in [0, 1, 2]:
            painted[masks[i]] = palette.by_idx(lookup[i]).as_bgr()
        expected[:, ::2] = image_module._add_weighted(
            painted, opacity, scene, 1 - opacity, 0
        )

        applied = _blend_sparse_masks(scene, detections, palette, lookup, opacity)

        assert applied
        np.testing.assert_array_equal(data, expected)

    @pytest.mark.parametrize("compact", [False, True])
    def test_sparse_annotation_preserves_backend_rounding(self, compact: bool) -> None:
        """Use the active backend's rounding across the original mask union."""
        image = np.random.default_rng(5).integers(0, 256, (221, 370, 3), dtype=np.uint8)
        masks = np.zeros((2, 221, 370), dtype=bool)
        masks[0, :12, :18] = True
        masks[1, -19:, -9:] = True
        boxes = np.array([[0, 0, 17, 11], [361, 202, 369, 220]])
        detections = Detections(
            xyxy=boxes,
            mask=CompactMask.from_dense(masks, boxes, (221, 370)) if compact else masks,
        )
        painted = image.copy()
        painted[masks.any(axis=0)] = Color.BLUE.as_bgr()
        annotator = MaskAnnotator(
            color=Color.BLUE, opacity=0.3, color_lookup=ColorLookup.INDEX
        )

        # The sparse NumPy path requires underflow to be ignored.
        with np.errstate(under="ignore"):
            expected = cv2.addWeighted(painted, 0.3, image, 0.7, 0)
            with patch.object(cv2, "addWeighted", wraps=cv2.addWeighted) as blend:
                result = annotator.annotate(image, detections)

        np.testing.assert_array_equal(result, expected)
        assert blend.call_count == int(cv2._IS_CV2_AVAILABLE)

    @pytest.mark.parametrize(
        ("masks", "xyxy"),
        [
            pytest.param(
                np.ma.array(_corner_masks()),
                [[0, 0, 2, 2], [297, 197, 299, 199]],
                id="custom-mask-array",
            ),
            pytest.param(
                np.ones((2, 200, 300), dtype=bool),
                [[0, 0, 299, 199]] * 2,
                id="crowded-crops",
            ),
        ],
    )
    def test_masks_unfit_for_sparse_blend_leave_scene_to_general_path(
        self, masks: npt.NDArray[np.bool_], xyxy: list[list[int]]
    ) -> None:
        """Array subclasses and crops filling the frame are left to the region path."""
        scene = np.zeros((200, 300, 3), dtype=np.uint8)
        detections = Detections(xyxy=np.array(xyxy), mask=masks)

        applied = _blend_sparse_masks(
            scene, detections, Color.RED, ColorLookup.INDEX, 1.0
        )

        assert not applied
        np.testing.assert_array_equal(scene, 0)

    def test_annotate_uint8_mask_matches_bool_mask(
        self, test_image: np.ndarray, test_mask: np.ndarray
    ) -> None:
        """Test that uint8 and bool masks produce identical overlays."""
        detections_bool = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        detections_uint8 = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        assert isinstance(detections_uint8.mask, np.ndarray)
        detections_uint8.mask = detections_uint8.mask.astype(np.uint8)

        annotator = MaskAnnotator(
            color=Color.RED, opacity=1.0, color_lookup=ColorLookup.INDEX
        )
        result_bool = annotator.annotate(
            scene=test_image.copy(), detections=detections_bool
        )
        result_uint8 = annotator.annotate(
            scene=test_image.copy(), detections=detections_uint8
        )
        assert np.array_equal(result_bool, result_uint8)

    def test_annotate_blends_only_dense_mask_roi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dense mask annotation should blend only the touched ROI."""
        height, width = 80, 90
        scene = np.random.default_rng(1).integers(
            0, 256, (height, width, 3), dtype=np.uint8
        )
        masks = np.zeros((2, height, width), dtype=bool)
        masks[0, 10:20, 15:25] = True
        masks[1, 45:55, 60:75] = True
        # inclusive xyxy; floor(x2)+1 gives union ROI (15,10,75,55) → shape (45,60,3)
        detections = _create_detections(
            xyxy=[[15.0, 10.0, 24.0, 19.0], [60.0, 45.0, 74.0, 54.0]],
            mask=masks,
            class_id=[0, 1],
        )
        original_add_weighted = cv2.addWeighted
        blended_shapes = []

        def add_weighted_spy(
            src1: np.ndarray,
            alpha: float,
            src2: np.ndarray,
            beta: float,
            gamma: float,
            dst: np.ndarray | None = None,
            dtype: int | None = None,
        ) -> np.ndarray:
            """Record the blended region and delegate to the backend."""
            blended_shapes.append(src1.shape)
            result: np.ndarray = original_add_weighted(
                src1, alpha, src2, beta, gamma, dst, dtype
            )
            return result

        monkeypatch.setattr(cv2, "addWeighted", add_weighted_spy)

        result = MaskAnnotator(
            opacity=0.5, color=Color.RED, color_lookup=ColorLookup.INDEX
        ).annotate(scene=scene.copy(), detections=detections)

        assert not np.array_equal(result, scene)
        assert blended_shapes == [(45, 60, 3)]

    def test_annotate_blends_only_compact_mask_roi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CompactMask annotation should blend only the touched ROI."""
        height, width = 80, 90
        scene = np.random.default_rng(2).integers(
            0, 256, (height, width, 3), dtype=np.uint8
        )
        masks = np.zeros((2, height, width), dtype=bool)
        masks[0, 10:20, 15:25] = True
        masks[1, 45:55, 60:75] = True
        xyxy = np.array([[15.0, 10.0, 24.0, 19.0], [60.0, 45.0, 74.0, 54.0]])
        detections = _create_detections(xyxy=xyxy.tolist(), mask=masks, class_id=[0, 1])
        detections.mask = CompactMask.from_dense(
            masks, detections.xyxy, (height, width)
        )
        original_add_weighted = cv2.addWeighted
        blended_shapes = []

        def add_weighted_spy(
            src1: np.ndarray,
            alpha: float,
            src2: np.ndarray,
            beta: float,
            gamma: float,
            dst: np.ndarray | None = None,
            dtype: int | None = None,
        ) -> np.ndarray:
            """Record the blended region and delegate to the backend."""
            blended_shapes.append(src1.shape)
            result: np.ndarray = original_add_weighted(
                src1, alpha, src2, beta, gamma, dst, dtype
            )
            return result

        monkeypatch.setattr(cv2, "addWeighted", add_weighted_spy)

        result = MaskAnnotator(opacity=0.5, color_lookup=ColorLookup.INDEX).annotate(
            scene=scene.copy(), detections=detections
        )

        assert not np.array_equal(result, scene)
        assert blended_shapes == [(45, 60, 3)]

    @pytest.mark.parametrize("compact_masks", [False, True])
    def test_annotate_skips_all_false_mask_blend(
        self, monkeypatch: pytest.MonkeyPatch, compact_masks: bool
    ) -> None:
        """All-false masks must skip blending — addWeighted must not be called."""
        height, width = 30, 40
        scene = np.random.default_rng(3).integers(
            0, 256, (height, width, 3), dtype=np.uint8
        )
        mask = np.zeros((height, width), dtype=bool)
        detections = _create_detections(
            xyxy=[[5.0, 5.0, 20.0, 20.0]], mask=[mask], class_id=[0]
        )
        if compact_masks:
            detections.mask = CompactMask.from_dense(
                np.array([mask]), detections.xyxy, (height, width)
            )

        call_count = []

        def add_weighted_spy(
            src1: np.ndarray,
            alpha: float,
            src2: np.ndarray,
            beta: float,
            gamma: float,
            dst: np.ndarray | None = None,
            dtype: int | None = None,
        ) -> np.ndarray:
            """Record unexpected blending without changing the destination."""
            call_count.append(1)
            return src2

        monkeypatch.setattr(cv2, "addWeighted", add_weighted_spy)

        result = MaskAnnotator(
            opacity=0.5, color=Color.RED, color_lookup=ColorLookup.INDEX
        ).annotate(scene=scene.copy(), detections=detections)

        assert np.array_equal(result, scene)
        assert len(call_count) == 0, "addWeighted called for all-false masks"

    @pytest.mark.parametrize("compact_masks", [False, True])
    @patch.object(cv2, "addWeighted", wraps=cv2.addWeighted)
    def test_empty_mask_does_not_expand_blend(
        self, blend: MagicMock, compact_masks: bool
    ) -> None:
        """An empty full-frame mask does not enlarge a sparse mask's blend region."""
        scene = np.zeros((60, 80, 3), dtype=np.uint8)
        masks = np.zeros((2, 60, 80), dtype=bool)
        masks[1, 40:45, 60:65] = True
        xyxy = np.array([[0, 0, 79, 59], [60, 40, 64, 44]], dtype=np.float32)
        mask = (
            CompactMask.from_dense(masks, xyxy, image_shape=(60, 80))
            if compact_masks
            else masks
        )
        detections = Detections(xyxy=xyxy, mask=mask)
        annotator = MaskAnnotator(color=Color.RED, color_lookup=ColorLookup.INDEX)

        result = annotator.annotate(scene=scene, detections=detections)

        blend.assert_called_once()
        assert blend.call_args.args[0].shape == (5, 5, 3)
        np.testing.assert_array_equal(result.any(axis=2), masks[1])
        assert result is scene

    def test_annotate_pixels_outside_roi_unchanged(self) -> None:
        """Pixels outside the blended ROI must be unchanged from the original scene."""
        height, width = 80, 90
        rng = np.random.default_rng(42)
        scene = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        # Two masks in the top-left region — ROI should be [10:55, 15:75]
        masks = np.zeros((2, height, width), dtype=bool)
        masks[0, 10:20, 15:25] = True
        masks[1, 45:55, 60:75] = True
        # inclusive xyxy; floor(x2)+1 gives ROI (15,10,75,55)
        xyxy = np.array([[15.0, 10.0, 24.0, 19.0], [60.0, 45.0, 74.0, 54.0]])
        detections = _create_detections(xyxy=xyxy.tolist(), mask=masks, class_id=[0, 1])
        result = MaskAnnotator(opacity=0.5, color_lookup=ColorLookup.INDEX).annotate(
            scene=scene.copy(), detections=detections
        )
        # Pixels strictly below ROI row-bound (y2=55) must be unchanged
        assert np.array_equal(result[55:, :], scene[55:, :])
        # Pixels strictly right of ROI col-bound (x2=75) must be unchanged
        assert np.array_equal(result[:, 75:], scene[:, 75:])

    def test_annotate_roi_parity_with_full_frame_blend(self) -> None:
        """ROI blend must match reference blend within ±1 (uint8 rounding)."""
        height, width = 60, 80
        rng = np.random.default_rng(99)
        scene = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        opacity = 0.5
        # Single mask in bottom-right quadrant
        masks = np.zeros((1, height, width), dtype=bool)
        masks[0, 40:55, 50:70] = True
        # inclusive xyxy; floor(x2)+1 gives ROI scene[40:55, 50:70]
        xyxy = np.array([[50.0, 40.0, 69.0, 54.0]])
        detections = _create_detections(xyxy=xyxy.tolist(), mask=masks, class_id=[0])

        # ROI-only result (new optimized behavior)
        result_roi = MaskAnnotator(
            opacity=opacity, color=Color.RED, color_lookup=ColorLookup.INDEX
        ).annotate(scene=scene.copy(), detections=detections)

        # Reference: manually compute expected blend for masked pixels only
        # RED in BGR = (0, 0, 255); blend = opacity*color + (1-opacity)*scene
        roi_mask = masks[0]
        colored = scene.copy()
        colored[roi_mask] = (0, 0, 255)  # BGR RED
        ref_blend = np.clip(
            opacity * colored.astype(np.float32)
            + (1 - opacity) * scene.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

        # Masked pixels must match reference within ±1 (uint8 rounding)
        diff = np.abs(
            result_roi[roi_mask].astype(np.int16) - ref_blend[roi_mask].astype(np.int16)
        )
        assert np.all(diff <= 1), f"Max pixel diff: {diff.max()}"

    @pytest.mark.parametrize(
        ("height", "width"),
        [
            pytest.param(5, 5, id="sparse"),
            pytest.param(31, 19, id="just-under-quarter"),
            pytest.param(31, 20, id="exactly-quarter"),
            pytest.param(31, 21, id="just-over-quarter"),
            pytest.param(40, 40, id="crowded"),
        ],
    )
    @pytest.mark.parametrize(
        "opacity",
        [
            pytest.param(0.5, id="half"),
            pytest.param(np.float64(0.37), id="numpy-scalar"),
            pytest.param(1.0, id="opaque"),
            pytest.param(0.0, id="transparent"),
            pytest.param(
                float("nan"),
                id="nan",
                # Casting NaN to uint8 warns on the NumPy backend, as on develop.
                marks=pytest.mark.filterwarnings(
                    "ignore:invalid value encountered in cast:RuntimeWarning"
                ),
            ),
            pytest.param(np.array([0.5]), id="one-element-array"),
            pytest.param(_StrictFloat(0.5), id="float-subclass"),
        ],
    )
    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param("contiguous", id="contiguous"),
            pytest.param("flipped", id="flipped-view"),
            pytest.param("shared-rows", id="rows-sharing-memory"),
            pytest.param("masked", id="masked-array"),
        ],
    )
    def test_bgra_matches_whole_region_composite(
        self, height: int, width: int, opacity: float, kind: str
    ) -> None:
        """BGRA output equals compositing the whole mask region at any coverage."""
        # given
        masks = np.zeros((2, 62, 80), dtype=bool)
        masks[0, :height, :width] = True
        masks[1, 62 - height :, 80 - width :] = True
        detections = Detections(
            xyxy=np.array(
                [[0, 0, width - 1, height - 1], [80 - width, 62 - height, 79, 61]]
            ),
            mask=masks,
            class_id=np.array([0, 0]),
        )
        union = masks[0] | masks[1]
        overlay = np.zeros((62, 80, 3), dtype=np.uint8)
        overlay[union] = Color.RED.as_bgr()
        expected = _bgra_scene(kind)
        expected[:] = _expected_bgra(expected, overlay, union, opacity)
        scene = _bgra_scene(kind)

        # when
        result = MaskAnnotator(color=Color.RED, opacity=opacity).annotate(
            scene, detections
        )

        # then
        assert np.array_equal(np.asarray(result), np.asarray(expected))

    @pytest.mark.parametrize("compact", [False, True])
    def test_bgra_overlapping_blobs_match_whole_region_composite(
        self, compact: bool
    ) -> None:
        """Overlapping irregular masks of several classes composite as one region."""
        # given
        rng = np.random.default_rng(5)
        scene = rng.integers(0, 256, (90, 160, 4), dtype=np.uint8)
        boxes = np.array([[2, 2, 41, 31], [20, 10, 49, 39], [120, 60, 159, 89]])
        masks = np.zeros((3, 90, 160), dtype=bool)
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            blob = rng.random((y2 - y1 + 1, x2 - x1 + 1)) < 0.6
            masks[index, y1 : y2 + 1, x1 : x2 + 1] = blob
        class_id = np.array([0, 1, 2])
        # smaller masks are painted over larger ones
        overlay = np.zeros((90, 160, 3), dtype=np.uint8)
        for index in np.argsort(-masks.sum(axis=(1, 2)), kind="stable"):
            overlay[masks[index]] = ColorPalette.DEFAULT.by_idx(index).as_bgr()
        union = masks[0] | masks[1] | masks[2]
        expected = _expected_bgra(scene, overlay, union, 0.5)
        stored: npt.NDArray[np.bool_] | CompactMask = masks
        if compact:
            stored = CompactMask.from_dense(masks, boxes.astype(float), (90, 160))
        detections = Detections(
            xyxy=boxes.astype(float), mask=stored, class_id=class_id
        )

        # when
        result = MaskAnnotator(opacity=0.5).annotate(scene.copy(), detections)

        # then
        assert np.array_equal(result, expected)

    @pytest.mark.parametrize(
        ("opacity", "writable"),
        [
            pytest.param(0.5, True, id="writable"),
            pytest.param(
                float("nan"),
                True,
                id="nan-opacity",
                marks=pytest.mark.filterwarnings(
                    "ignore:invalid value encountered in cast:RuntimeWarning"
                ),
            ),
            pytest.param(0.5, False, id="read-only"),
        ],
    )
    def test_bgra_clipped_crop_without_visible_mask_matches_whole_region(
        self, opacity: float, writable: bool
    ) -> None:
        """A crop whose only pixel is off the scene acts like the whole-region path."""
        dense = np.zeros((1, 10, 10), dtype=bool)
        dense[0, 9, 9] = True
        compact = CompactMask.from_dense(
            dense, np.array([[0.0, 0.0, 9.0, 9.0]]), image_shape=(10, 10)
        )
        clipped = CompactMask(
            compact._rles, compact._crop_shapes, compact._offsets, (5, 5)
        )
        detections = Detections(
            xyxy=np.array([[0.0, 0.0, 9.0, 9.0]]), mask=clipped, class_id=np.array([0])
        )
        scene = np.full((5, 5, 4), 100, dtype=np.uint8)
        expected = _expected_bgra(
            scene, np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5), dtype=bool), opacity
        )
        target = scene.copy()
        target.flags.writeable = writable
        annotator = MaskAnnotator(opacity=opacity)

        if not writable:
            with pytest.raises(ValueError, match="read-only"):
                annotator.annotate(scene=target, detections=detections)
            return
        result = annotator.annotate(scene=target, detections=detections)

        assert np.array_equal(result, expected)

    def test_bgra_composites_covered_pixels_once(self) -> None:
        """Equal-area overlap keeps the first mask once; hidden pixels keep bytes."""
        # given
        scene = np.full((40, 40, 4), 200, dtype=np.uint8)
        scene[20, 20] = (9, 8, 7, 0)
        masks = np.zeros((3, 40, 40), dtype=bool)
        masks[0, 0:4, 0:4] = True
        masks[1, 2:6, 2:6] = True
        masks[2, 39, 39] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 3], [2, 2, 5, 5], [39, 39, 39, 39]], dtype=float),
            mask=masks,
            class_id=np.array([0, 1, 0]),
        )
        palette = ColorPalette([Color.RED, Color.BLUE])

        # when
        result = MaskAnnotator(color=palette, opacity=0.5).annotate(scene, detections)

        # then
        assert result[3, 3].tolist() == [88, 88, 231, 228]
        assert result[5, 5].tolist() == [231, 88, 88, 228]
        assert result[20, 20].tolist() == [9, 8, 7, 0]
        assert result[30, 30].tolist() == [200, 200, 200, 200]

    def test_bgra_annotates_caller_view_in_place(self) -> None:
        """A flipped view of the caller's frame is returned and written through."""
        # given
        frame, detections = _corner_pixel_frame()
        view = frame[:, ::-1]

        # when
        result = MaskAnnotator(color=Color.RED, opacity=0.5).annotate(view, detections)

        # then
        assert result is view
        assert frame[0, 39].tolist() == [88, 88, 231, 228]
        assert frame[0, 0].tolist() == [200, 200, 200, 200]

    def test_bgra_read_only_view_raises_unchanged(self) -> None:
        """A read-only BGRA view raises and keeps its bytes."""
        # given
        frame, detections = _corner_pixel_frame()
        view = frame[:, ::-1]
        view.flags.writeable = False

        # when / then
        with pytest.raises(ValueError, match="read-only"):
            MaskAnnotator().annotate(view, detections)
        assert np.all(frame == 200)

    @pytest.mark.parametrize(
        "dense", [pytest.param(False, id="distant"), pytest.param(True, id="dense")]
    )
    def test_bgra_masks_use_less_memory_than_one_composite(self, dense: bool) -> None:
        """Dense masks save memory and sparse masks retain their existing saving."""
        scene = np.full((480, 800, 4), (20, 90, 30, 127), dtype=np.uint8)
        masks = np.zeros((2, 480, 800), dtype=bool)
        height, width = (300, 500) if dense else (60, 90)
        masks[0, :height, :width] = masks[1, -height:, -width:] = True
        boxes = [[0, 0, width - 1, height - 1], [800 - width, 480 - height, 799, 479]]
        detections = Detections(
            xyxy=np.array(boxes, dtype=float), mask=masks, class_id=np.array([0, 0])
        )
        annotator = MaskAnnotator(color=Color.RED, opacity=0.5)

        def whole_region() -> npt.NDArray[np.uint8]:
            """Blend the same foreground over the full BGRA region."""
            layer = scene.copy()
            union = np.logical_or.reduce(masks, axis=0)
            layer[union, :3] = Color.RED.as_bgr()
            return _expected_bgra(scene.copy(), layer[..., :3], union, 0.5)

        expected, reference_peak = peak_traced_bytes(whole_region)

        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene=scene.copy(), detections=detections)
        )

        np.testing.assert_array_equal(result, expected)
        assert not np.array_equal(result, scene)
        assert peak < reference_peak // 2


class TestPolygonAnnotator:
    """Tests for PolygonAnnotator class."""

    def test_annotate_with_single_mask(
        self, test_image: np.ndarray, test_mask: np.ndarray
    ) -> None:
        """Test that annotate method correctly draws a single polygon from mask."""
        detections = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        annotator = PolygonAnnotator(
            color=Color.WHITE, thickness=2, color_lookup=ColorLookup.INDEX
        )
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert_image_mostly_same(test_image, result, similarity_threshold=0.85)

    def test_compact_mask_uses_crops_and_matches_dense_mask(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CompactMask polygons use crops without full-frame mask indexing."""
        height, width = 80, 90
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        masks = np.zeros((3, height, width), dtype=bool)
        masks[0, 10:20, 15:30] = True
        masks[0, 32:45, 40:55] = True
        masks[1] = False
        masks[2, 50:70, 5:25] = True
        xyxy = np.array(
            [[15, 10, 54, 44], [60, 5, 70, 15], [5, 50, 24, 69]],
            dtype=np.float32,
        )
        dense = Detections(xyxy=xyxy, mask=masks, class_id=np.array([0, 1, 2]))
        compact = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(masks, xyxy, (height, width)),
            class_id=np.array([0, 1, 2]),
        )
        annotator = PolygonAnnotator(
            color=Color.WHITE, thickness=1, color_lookup=ColorLookup.INDEX
        )
        expected = annotator.annotate(scene=scene.copy(), detections=dense)

        original_getitem = CompactMask.__getitem__

        def fail_int_index(
            self: CompactMask,
            index: int
            | np.integer
            | slice
            | list[int]
            | list[bool]
            | npt.NDArray[np.int_]
            | npt.NDArray[np.bool_],
        ) -> npt.NDArray[np.bool_] | CompactMask:
            """Reject dense integer indexing while allowing compact selections."""
            if isinstance(index, (int, np.integer)):
                raise AssertionError("PolygonAnnotator must use CompactMask.crop")
            return original_getitem(self, index)

        def fail_to_dense(self: CompactMask) -> NoReturn:
            """Reject materialization of the complete compact mask stack."""
            raise AssertionError("PolygonAnnotator must not call CompactMask.to_dense")

        monkeypatch.setattr(CompactMask, "__getitem__", fail_int_index)
        monkeypatch.setattr(CompactMask, "to_dense", fail_to_dense)
        result = annotator.annotate(scene=scene.copy(), detections=compact)

        assert not np.array_equal(result, scene), "annotator painted nothing"
        np.testing.assert_array_equal(result, expected)

    def test_annotate_with_empty_compact_mask(self) -> None:
        """N=0 CompactMask returns scene unchanged without error."""
        height, width = 60, 80
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        empty_masks = np.zeros((0, height, width), dtype=bool)
        xyxy = np.zeros((0, 4), dtype=np.float32)
        detections = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(empty_masks, xyxy, (height, width)),
            class_id=np.array([], dtype=int),
        )
        annotator = PolygonAnnotator(color=Color.WHITE, color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(scene=scene.copy(), detections=detections)
        np.testing.assert_array_equal(result, scene)

    def test_annotate_with_all_false_compact_mask_unchanged(self) -> None:
        """All-False CompactMask crop (no contours) leaves scene pixels unchanged.

        A detection whose mask is entirely False produces no polygons; the annotator
        must not paint any pixels for that detection.
        """
        height, width = 60, 80
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        masks = np.zeros((1, height, width), dtype=bool)
        xyxy = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)
        detections = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(masks, xyxy, (height, width)),
            class_id=np.array([0]),
        )
        annotator = PolygonAnnotator(color=Color.WHITE, color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(scene=scene.copy(), detections=detections)
        np.testing.assert_array_equal(result, scene)

    def test_annotate_with_single_compact_mask_detection(self) -> None:
        """N=1 CompactMask detection annotates the same as dense mask."""
        height, width = 60, 80
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=bool)
        mask[20:40, 15:55] = True
        xyxy = np.array([[15.0, 20.0, 54.0, 39.0]], dtype=np.float32)
        dense = Detections(xyxy=xyxy, mask=np.array([mask]), class_id=np.array([0]))
        compact = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(np.array([mask]), xyxy, (height, width)),
            class_id=np.array([0]),
        )
        annotator = PolygonAnnotator(
            color=Color.WHITE, thickness=1, color_lookup=ColorLookup.INDEX
        )
        expected = annotator.annotate(scene=scene.copy(), detections=dense)
        result = annotator.annotate(scene=scene.copy(), detections=compact)
        np.testing.assert_array_equal(result, expected)

    def test_annotate_compact_mask_float_xyxy_truncation(self) -> None:
        """Float xyxy with sub-pixel values are truncated to int before crop decode.

        CompactMask stores bbox origins as int32 (via truncation); PolygonAnnotator must
        produce the same output whether xyxy is integral or has fractional parts.
        """
        height, width = 60, 80
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=bool)
        mask[10:30, 5:45] = True
        xyxy_int = np.array([[5.0, 10.0, 44.0, 29.0]], dtype=np.float32)
        xyxy_float = np.array([[5.7, 10.9, 44.3, 29.1]], dtype=np.float32)
        compact_int = Detections(
            xyxy=xyxy_int,
            mask=CompactMask.from_dense(np.array([mask]), xyxy_int, (height, width)),
            class_id=np.array([0]),
        )
        compact_float = Detections(
            xyxy=xyxy_float,
            mask=CompactMask.from_dense(np.array([mask]), xyxy_float, (height, width)),
            class_id=np.array([0]),
        )
        annotator = PolygonAnnotator(
            color=Color.WHITE, thickness=1, color_lookup=ColorLookup.INDEX
        )
        result_int = annotator.annotate(scene=scene.copy(), detections=compact_int)
        result_float = annotator.annotate(scene=scene.copy(), detections=compact_float)
        np.testing.assert_array_equal(result_int, result_float)

    def test_compact_mask_disjoint_contours_offset_correct(self) -> None:
        """Disjoint-contour mask: both polygon blobs translate to correct image coords.

        Verifies coordinate-level correctness of crop→image offset for a mask with two
        separate blobs. After annotation, boundary pixels of each blob must be painted;
        pixels between the blobs must remain unpainted.
        """
        height, width = 80, 90
        scene = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=bool)
        mask[10:20, 15:30] = True
        mask[32:45, 40:55] = True
        xyxy = np.array([[15.0, 10.0, 54.0, 44.0]], dtype=np.float32)
        detections = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(np.array([mask]), xyxy, (height, width)),
            class_id=np.array([0]),
        )
        annotator = PolygonAnnotator(
            color=Color.WHITE, thickness=1, color_lookup=ColorLookup.INDEX
        )
        result = annotator.annotate(scene=scene.copy(), detections=detections)

        # Boundary of blob 1 in image space — must be painted
        assert np.any(result[10:20, 15:30] != 0), "blob 1 boundary not painted"
        # Boundary of blob 2 in image space — must be painted
        assert np.any(result[32:45, 40:55] != 0), "blob 2 boundary not painted"
        # Gap between blobs — no polygon pixels expected here
        assert np.all(result[21:31, :] == 0), "gap between blobs has stray pixels"


class TestSingleChannelMaskAnnotators:
    """Verify mask-painting annotators on grayscale scenes."""

    @staticmethod
    def _detections(compact: bool = False) -> Detections:
        """Return one square mask detection inside a 30x40 scene."""
        mask = np.zeros((1, 30, 40), dtype=bool)
        mask[0, 8:20, 10:26] = True
        xyxy = np.array([[10, 8, 25, 19]], dtype=np.float32)
        masks = CompactMask.from_dense(mask, xyxy, (30, 40)) if compact else mask
        return Detections(xyxy=xyxy, mask=masks, class_id=np.array([0]))

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(
                MaskAnnotator(color=Color(r=180, g=180, b=180), opacity=0.6),
                id="mask",
            ),
            pytest.param(
                HaloAnnotator(color=Color(r=180, g=180, b=180), kernel_size=5),
                id="halo",
            ),
        ],
    )
    @pytest.mark.parametrize("channel_axis", [False, True])
    @pytest.mark.parametrize("compact", [False, True])
    def test_grayscale_matches_color_scene(
        self,
        annotator: MaskAnnotator | HaloAnnotator,
        channel_axis: bool,
        compact: bool,
    ) -> None:
        """A grayscale scene is annotated like each channel of its BGR copy."""
        gray = np.arange(30 * 40, dtype=np.uint8).reshape(30, 40)
        scene = gray[..., None].copy() if channel_axis else gray.copy()
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        detections = self._detections(compact=compact)
        expected = annotator.annotate(scene=color_scene, detections=detections)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result is scene
        assert result.shape == scene.shape
        np.testing.assert_array_equal(result.reshape(30, 40), expected[..., 0])
        assert not np.array_equal(result.reshape(30, 40), gray)

    def test_halo_grayscale_uses_blue_color_component(self) -> None:
        """A grayscale halo responds to changes in the BGR blue component."""
        scene = np.zeros((30, 40), dtype=np.uint8)
        detections = self._detections()
        blue_halo = HaloAnnotator(
            color=Color(r=20, g=40, b=220), kernel_size=5
        ).annotate(scene=scene.copy(), detections=detections)
        dim_blue_halo = HaloAnnotator(
            color=Color(r=20, g=40, b=20), kernel_size=5
        ).annotate(scene=scene.copy(), detections=detections)

        assert blue_halo[7, 15] > dim_blue_halo[7, 15]

    @pytest.mark.parametrize(
        "annotator_type",
        [
            pytest.param(MaskAnnotator, id="mask"),
            pytest.param(PolygonAnnotator, id="polygon"),
            pytest.param(ColorAnnotator, id="color"),
        ],
    )
    def test_grayscale_draws_first_color_channel(
        self,
        annotator_type: type[MaskAnnotator]
        | type[PolygonAnnotator]
        | type[ColorAnnotator],
    ) -> None:
        """Masks take the same gray value as other annotators' OpenCV drawing."""
        color = Color(r=10, g=20, b=200)
        if annotator_type is PolygonAnnotator:
            annotator: MaskAnnotator | PolygonAnnotator | ColorAnnotator = (
                PolygonAnnotator(color=color)
            )
        elif annotator_type is MaskAnnotator:
            annotator = MaskAnnotator(color=color, opacity=1.0)
        else:
            annotator = ColorAnnotator(color=color, opacity=1.0)
        scene = np.zeros((30, 40), dtype=np.uint8)

        result = annotator.annotate(scene=scene, detections=self._detections())

        assert result[8, 18] == color.b

    def test_grayscale_pillow_image(self) -> None:
        """A Pillow grayscale image is annotated and returned as one."""
        image = Image.new("L", (40, 30), color=50)

        result = MaskAnnotator(color=Color.WHITE, opacity=1.0).annotate(
            scene=image, detections=self._detections()
        )

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.getpixel((18, 12)) == 255
        assert result.getpixel((2, 2)) == 50


class TestBgraSceneAnnotators:
    """Verify OpenCV-drawn annotators on transparent BGRA scenes."""

    @staticmethod
    def _detections() -> Detections:
        """Return one tracked, scored mask detection inside a 60x80 scene."""
        mask = np.zeros((1, 60, 80), dtype=bool)
        mask[0, 10:45, 10:50] = True
        return Detections(
            xyxy=np.array([[10, 10, 50, 45]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
            confidence=np.array([0.5]),
            tracker_id=np.array([1]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [[[10, 10], [50, 10], [50, 45], [10, 45]]], dtype=np.float32
                )
            },
        )

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(BoxAnnotator(), id="box"),
            pytest.param(BoxCornerAnnotator(), id="box-corner"),
            pytest.param(CircleAnnotator(), id="circle"),
            pytest.param(ColorAnnotator(opacity=1.0), id="color"),
            pytest.param(DotAnnotator(), id="dot"),
            pytest.param(EllipseAnnotator(), id="ellipse"),
            pytest.param(MaskAnnotator(opacity=1.0), id="mask"),
            pytest.param(OrientedBoxAnnotator(), id="oriented-box"),
            pytest.param(
                PercentageBarAnnotator(border_color=Color.WHITE), id="percentage-bar"
            ),
            pytest.param(PolygonAnnotator(), id="polygon"),
            pytest.param(RoundBoxAnnotator(), id="round-box"),
            pytest.param(TriangleAnnotator(), id="triangle"),
        ],
    )
    def test_drawn_pixels_are_opaque(self, annotator: BaseAnnotator) -> None:
        """Pixels drawn on a transparent scene match a BGR scene and are opaque."""
        detections = self._detections()
        expected_bgr = annotator.annotate(
            scene=np.zeros((60, 80, 3), dtype=np.uint8), detections=detections
        )
        drawn = np.any(expected_bgr != 0, axis=-1)

        result = annotator.annotate(
            scene=np.zeros((60, 80, 4), dtype=np.uint8), detections=detections
        )

        np.testing.assert_array_equal(result[..., :3], expected_bgr)
        assert drawn.any()
        np.testing.assert_array_equal(result[..., 3], np.where(drawn, 255, 0))

    def test_opacity_scales_drawn_alpha(self) -> None:
        """A translucent annotator makes its pixels equally translucent."""
        scene = np.zeros((60, 80, 4), dtype=np.uint8)

        result = ColorAnnotator(opacity=0.5).annotate(
            scene=scene, detections=self._detections()
        )

        assert result[20, 20, 3] == 128
        assert result[55, 70, 3] == 0

    def test_translucent_boxes_ignore_hidden_scene_color(self) -> None:
        """Translucent boxes over transparent green keep their own color."""
        scene = np.zeros((60, 80, 4), dtype=np.uint8)
        scene[..., 1] = 200

        result = ColorAnnotator(color=Color.RED, opacity=0.5).annotate(
            scene=scene, detections=self._detections()
        )

        np.testing.assert_array_equal(result[20, 20], (0, 0, 255, 128))
        np.testing.assert_array_equal(result[55, 70], (0, 200, 0, 0))

    def test_label_background_is_opaque(self) -> None:
        """A label's background box is opaque on a transparent scene."""
        scene = np.zeros((60, 80, 4), dtype=np.uint8)

        result = LabelAnnotator(text_padding=4).annotate(
            scene=scene, detections=self._detections(), labels=["a"]
        )

        assert result[6, 12, 3] == 255

    def test_color_underflow_leaves_scene_unchanged(self) -> None:
        """A failure below the first band leaves transparent pixels intact."""
        scene = np.zeros((64, 1, 4), dtype=np.uint8)
        scene[:32] = (10, 90, 210, 0)
        scene[32:, 0, 3] = 1
        original = scene.copy()
        detections = Detections(
            xyxy=np.array([[0, 0, 0, 63]], dtype=float),
            class_id=np.array([0]),
        )
        # Box coverage divides opacity by 255 before scaling it back.
        opacity = 255 * 2.0**-149
        annotator = ColorAnnotator(color=Color(r=131, g=1, b=27), opacity=opacity)

        with (
            np.errstate(under="raise"),
            pytest.raises(FloatingPointError, match="underflow"),
        ):
            annotator.annotate(scene=scene, detections=detections)

        np.testing.assert_array_equal(scene, original)

    @pytest.mark.parametrize(
        "boxes",
        [
            pytest.param([[5, 5, 20, 12], [70, 80, 90, 99]], id="spread-out"),
            pytest.param([[5, 5, 60, 60], [30, 20, 90, 70]], id="overlapping"),
            pytest.param([[30, 20, 90, 70], [40, 30, 50, 40]], id="nested"),
            pytest.param([[-20, -5, 10, 10], [90, 60, 300, 70]], id="clipped"),
            pytest.param([[40, 40, 20, 10], [7, 31, 7, 32]], id="reversed-and-thin"),
        ],
    )
    @pytest.mark.parametrize(
        "opacity",
        [
            pytest.param(0.0, id="transparent"),
            pytest.param(0.3, id="translucent"),
            pytest.param(1.0, id="opaque"),
        ],
    )
    def test_box_colors_match_whole_scene_blend(
        self, boxes: list[list[int]], opacity: float
    ) -> None:
        """Boxes get the pixels of compositing one full color layer, last box on top."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (100, 100, 4), dtype=np.uint8)
        scene[:, ::4, 3] = 0
        detections = Detections(
            xyxy=np.array(boxes, dtype=np.float32), class_id=np.array([0, 1])
        )
        layer = np.zeros((100, 100, 3), dtype=np.uint8)
        coverage = np.zeros((100, 100), dtype=np.uint8)
        for (x1, y1, x2, y2), color in zip(boxes, [Color.RED, Color.GREEN]):
            cv2.rectangle(layer, (x1, y1), (x2, y2), color.as_bgr(), -1)
            cv2.rectangle(coverage, (x1, y1), (x2, y2), 255, -1)
        expected = _composite_coverage_over_bgra(scene.copy(), layer, coverage, opacity)
        annotator = ColorAnnotator(
            color=ColorPalette([Color.RED, Color.GREEN]), opacity=opacity
        )

        result = annotator.annotate(scene=scene, detections=detections)

        assert result is scene
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        "boxes",
        [pytest.param([], id="empty"), pytest.param([[200, 5, 220, 12]], id="outside")],
    )
    def test_invisible_boxes_leave_scene_unchanged(
        self, boxes: list[list[int]]
    ) -> None:
        """Empty or off-screen boxes leave the scene untouched without a blend."""
        scene = np.full((20, 20, 4), 100, dtype=np.uint8)
        detections = Detections(
            xyxy=np.array(boxes, dtype=np.float32).reshape(-1, 4),
            class_id=np.zeros(len(boxes), dtype=int),
        )

        with patch("supervision.annotators.core._composite_bands_over_bgra") as bands:
            result = ColorAnnotator().annotate(scene, detections)

        bands.assert_not_called()
        assert (result == 100).all()

    @pytest.mark.parametrize(
        ("opacity", "pixel", "expected_pixel"),
        [
            # Multiplying by opacity directly rounds blue down to 164.
            pytest.param(0.013, (197, 0, 0, 17), [165, 0, 0, 20], id="coverage-scale"),
            # Rounding this opacity to 0.5 can change green by one.
            pytest.param(
                np.float64(0.5 - 1e-9), (30, 131, 1, 7), [1, 4, 0, 131], id="float64"
            ),
        ],
    )
    def test_single_pixel_boxes_preserve_color_rounding(
        self,
        opacity: float,
        pixel: tuple[int, int, int, int],
        expected_pixel: list[int],
    ) -> None:
        """One-pixel boxes are rounded as in a composite of the whole region."""
        scene = np.full((70, 20, 4), pixel, dtype=np.uint8)
        coverage = np.zeros((70, 20), dtype=np.uint8)
        coverage[[2, 60], [3, 15]] = 255
        expected = _composite_coverage_over_bgra(
            scene.copy(), Color.BLACK.as_bgr(), coverage, opacity
        )
        detections = _create_detections(xyxy=[[3, 2, 3, 2], [15, 60, 15, 60]])

        result = ColorAnnotator(
            color=Color.BLACK, opacity=opacity, color_lookup=ColorLookup.INDEX
        ).annotate(scene, detections)

        np.testing.assert_array_equal(result, expected)
        assert result[2, 3].tolist() == expected_pixel

    def test_spread_out_boxes_use_less_memory_than_one_composite(self) -> None:
        """Distant boxes match a single composite with a lower peak allocation."""
        scene = np.full((480, 800, 4), (21, 50, 90, 127), dtype=np.uint8)
        boxes = [[5, 5, 25, 25], [770, 450, 790, 470]]
        detections = _create_detections(xyxy=boxes, class_id=[0, 0])
        annotator = ColorAnnotator(color=Color.RED, opacity=0.5)

        def whole_region() -> npt.NDArray[np.uint8]:
            """Paint the same boxes and composite their entire bounding region."""
            layer = np.zeros((*scene.shape[:2], 3), dtype=np.uint8)
            coverage = np.zeros(scene.shape[:2], dtype=np.uint8)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(layer, (x1, y1), (x2, y2), Color.RED.as_bgr(), -1)
                cv2.rectangle(coverage, (x1, y1), (x2, y2), 255, -1)
            return _composite_coverage_over_bgra(scene.copy(), layer, coverage, 0.5)

        expected, reference_peak = peak_traced_bytes(whole_region)

        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene=scene.copy(), detections=detections)
        )

        np.testing.assert_array_equal(result, expected)
        assert not np.array_equal(result, scene)
        assert peak < reference_peak

    @pytest.mark.parametrize(
        ("dtype", "opacity"),
        [
            pytest.param(np.int8, 0.5, id="int8"),
            pytest.param(np.uint16, 0.5, id="uint16"),
            pytest.param(np.uint8, float("nan"), id="nan-opacity"),
            pytest.param(np.uint8, 1.5, id="opacity-above-one"),
        ],
    )
    def test_other_dtypes_and_opacities_preserve_box_colors(
        self, dtype: type[np.generic], opacity: float
    ) -> None:
        """Other dtypes and out-of-range opacities retain whole-scene rounding."""
        scene = np.full((20, 20, 4), 100, dtype=dtype)
        detections = _create_detections(xyxy=[[2, 2, 8, 8]], class_id=[0])

        coverage = np.zeros((20, 20), dtype=np.uint8)
        coverage[2:9, 2:9] = 255
        expected = _composite_coverage_over_bgra(
            scene=cast(Any, scene.copy()),
            colors=Color.RED.as_bgr(),
            coverage=coverage,
            opacity=opacity,
        )

        with patch("supervision.annotators.core._composite_bands_over_bgra") as bands:
            result = ColorAnnotator(color=Color.RED, opacity=opacity).annotate(
                scene=cast(Any, scene), detections=detections
            )

        bands.assert_not_called()
        np.testing.assert_array_equal(result, expected)


class TestBgraMaskAnnotators:
    """Verify mask-painting annotators on BGRA scenes."""

    @staticmethod
    def _detections() -> Detections:
        """Return one square mask detection inside a 30x40 scene."""
        mask = np.zeros((1, 30, 40), dtype=bool)
        mask[0, 8:20, 10:26] = True
        xyxy = np.array([[10, 8, 25, 19]], dtype=np.float32)
        return Detections(xyxy=xyxy, mask=mask, class_id=np.array([0]))

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(MaskAnnotator(opacity=0.6), id="mask"),
            pytest.param(HaloAnnotator(kernel_size=5), id="halo"),
            pytest.param(BackgroundOverlayAnnotator(), id="background-overlay"),
        ],
    )
    def test_opaque_bgra_matches_bgr_scene(
        self, annotator: MaskAnnotator | HaloAnnotator | BackgroundOverlayAnnotator
    ) -> None:
        """An opaque BGRA scene gets the colors of its BGR copy and stays opaque."""
        bgr = (np.arange(30 * 40 * 3) % 251).astype(np.uint8).reshape(30, 40, 3)
        scene = np.dstack([bgr, np.full((30, 40), 255, dtype=np.uint8)])
        detections = self._detections()
        expected = annotator.annotate(scene=bgr.copy(), detections=detections)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result is scene
        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        assert (result[..., 3] == 255).all()

    def test_comparison_opaque_bgra_matches_bgr_scene(self) -> None:
        """Compared masks get the colors of the BGR copy on an opaque BGRA scene."""
        bgr = np.full((30, 40, 3), 50, dtype=np.uint8)
        scene = np.dstack([bgr, np.full((30, 40), 255, dtype=np.uint8)])
        detections = self._detections()
        annotator = ComparisonAnnotator()
        expected = annotator.annotate(bgr.copy(), detections, Detections.empty())

        result = annotator.annotate(scene, detections, Detections.empty())

        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        assert (result[..., 3] == 255).all()

    def test_mask_makes_transparent_bgra_scene_more_opaque(self) -> None:
        """A mask blended over a transparent BGRA scene raises the alpha it covers."""
        scene = np.zeros((30, 40, 4), dtype=np.uint8)

        result = MaskAnnotator(opacity=0.5).annotate(
            scene=scene, detections=self._detections()
        )

        assert result[12, 18, 3] == 128
        assert result[2, 2, 3] == 0

    @pytest.mark.parametrize(
        ("annotator", "pixel"),
        [
            pytest.param(
                MaskAnnotator(color=Color.RED, opacity=0.5), (12, 18), id="mask"
            ),
            pytest.param(
                BackgroundOverlayAnnotator(color=Color.RED, opacity=0.5),
                (2, 2),
                id="background",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("background_alpha", "expected"),
        [
            pytest.param(0, [0, 0, 255, 128], id="transparent"),
            pytest.param(128, [0, 67, 170, 192], id="translucent"),
        ],
    )
    def test_transparent_background_does_not_tint_color(
        self,
        annotator: MaskAnnotator | BackgroundOverlayAnnotator,
        pixel: tuple[int, int],
        background_alpha: int,
        expected: list[int],
    ) -> None:
        """Paint colors weight the destination RGB by its alpha."""
        scene = np.full((30, 40, 4), (0, 200, 0, background_alpha), dtype=np.uint8)

        result = annotator.annotate(scene, self._detections())

        np.testing.assert_array_equal(result[pixel], expected)

    def test_comparison_composites_transparent_background(self) -> None:
        """Comparison colors retain their intensity over transparent pixels."""
        scene = np.full((30, 40, 4), (0, 200, 0, 0), dtype=np.uint8)
        annotator = ComparisonAnnotator(color_1=Color.RED, opacity=0.5)

        result = annotator.annotate(scene, self._detections(), Detections.empty())

        np.testing.assert_array_equal(result[12, 18], [0, 0, 255, 128])

    def test_halo_ignores_hidden_background_color(self) -> None:
        """Halo pixels do not contain colors hidden by zero destination alpha."""
        scene = np.full((30, 40, 4), (0, 200, 0, 0), dtype=np.uint8)
        annotator = HaloAnnotator(color=Color.RED, opacity=0.5, kernel_size=5)

        result = annotator.annotate(scene, self._detections())

        assert result[7, 12, 3] > 0
        assert result[7, 12, 1] == 0
        assert result[7, 12, 2] > 0

    def test_comparison_labels_preserve_opaque_alpha(self) -> None:
        """Comparison legends remain visible on an opaque BGRA scene."""
        scene = np.full((200, 400, 4), 255, dtype=np.uint8)
        annotator = ComparisonAnnotator(label_1="first")
        detections = Detections(xyxy=np.array([[0, 0, 10, 10]]))

        result = annotator.annotate(scene, detections, Detections.empty())

        assert (result[..., 3] == 255).all()

    def test_comparison_labels_cover_transparent_scene(self) -> None:
        """A legend becomes visible without changing unrelated transparent pixels."""
        scene = np.zeros((200, 400, 4), dtype=np.uint8)
        annotator = ComparisonAnnotator(label_1="first")
        detections = Detections(xyxy=np.array([[0, 0, 10, 10]]))

        result = annotator.annotate(scene, detections, Detections.empty())

        assert result[70, 70, 3] == 255
        assert result[199, 399, 3] == 0

    def test_comparison_label_ink_outside_tiny_legend_is_visible(self) -> None:
        """Label ink spilling past a tiny legend is visible on a transparent scene."""
        scene = np.zeros((60, 200, 4), dtype=np.uint8)
        scene[..., :3] = 255
        annotator = ComparisonAnnotator(label_1="gjpqy", label_scale=0.1)
        detections = Detections(xyxy=np.array([[150, 40, 160, 50]]))

        result = annotator.annotate(scene, detections, Detections.empty())

        darkened = np.any(result[:35, 10:100, :3] != 255, axis=2)
        assert np.any(darkened)
        assert not np.any(darkened & (result[:35, 10:100, 3] == 0))

    def test_mask_underflow_leaves_scene_unchanged(self) -> None:
        """A failure below the first band leaves transparent pixels intact."""
        scene = np.zeros((64, 1, 4), dtype=np.uint8)
        scene[:32] = (10, 90, 210, 0)
        scene[32:, 0, 3] = 1
        original = scene.copy()
        detections = Detections(
            xyxy=np.array([[0, 0, 0, 63]], dtype=float),
            class_id=np.array([0]),
            mask=np.ones((1, 64, 1), dtype=bool),
        )
        # The smallest positive float32 makes the second band underflow.
        opacity = 2.0**-149
        annotator = MaskAnnotator(color=Color(r=131, g=1, b=27), opacity=opacity)

        with (
            np.errstate(under="raise"),
            pytest.raises(FloatingPointError, match="underflow"),
        ):
            annotator.annotate(scene=scene, detections=detections)

        np.testing.assert_array_equal(scene, original)

    @pytest.mark.parametrize(
        "compact", [pytest.param(False, id="dense"), pytest.param(True, id="compact")]
    )
    @pytest.mark.parametrize(
        "opacity",
        [
            pytest.param(0.0, id="transparent"),
            pytest.param(0.3, id="translucent"),
            pytest.param(1.0, id="opaque"),
        ],
    )
    def test_overlapping_masks_match_whole_scene_blend(
        self, compact: bool, opacity: float
    ) -> None:
        """Overlapping masks with holes get the pixels of one whole composite."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (70, 50, 4), dtype=np.uint8)
        scene[:, ::4, 3] = 0
        masks = np.zeros((3, 70, 50), dtype=bool)
        masks[0, :60] = True
        masks[0, 10:20, 10:20] = False
        masks[1, 25:40, :30] = True
        masks[1, 31:34, 5:8] = False
        masks[2, 31:34, 45:] = True
        boxes = np.array([[0, 0, 49, 59], [0, 25, 29, 39], [45, 31, 49, 33]], float)
        layer = np.zeros((70, 50, 3), dtype=np.uint8)
        colors = [Color.RED, Color.GREEN, Color.BLUE]
        for mask, color in zip(masks, colors):
            layer[mask] = color.as_bgr()
        covered = np.logical_or.reduce(masks, axis=0)
        expected = _expected_bgra(scene, layer, covered, opacity)
        detections = Detections(
            xyxy=boxes,
            mask=CompactMask.from_dense(masks, boxes, (70, 50)) if compact else masks,
            class_id=np.arange(3),
        )

        result = MaskAnnotator(color=ColorPalette(colors), opacity=opacity).annotate(
            scene, detections
        )

        assert result is scene
        np.testing.assert_array_equal(result, expected)

    def test_full_mask_reaches_last_pixel_with_bounded_buffers(self) -> None:
        """The painted layer has no alpha and no composite is taller than a band."""
        scene = np.zeros((100, 60, 4), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[0, 0, 59, 99]], dtype=np.float32),
            mask=np.ones((1, 100, 60), dtype=bool),
            class_id=np.array([0]),
        )

        with (
            patch(
                "supervision.annotators.core._paint_masks_by_area",
                wraps=core._paint_masks_by_area,
            ) as paint,
            patch(
                "supervision.image.ops._composite_over_bgra", wraps=_composite_over_bgra
            ) as composite,
        ):
            MaskAnnotator(color=Color.RED, opacity=0.5).annotate(scene, detections)

        assert scene[-1, -1].tolist() == [0, 0, 255, 128]
        assert paint.call_args.args[0].shape == (100, 60, 3)
        heights = [call.args[0].shape[0] for call in composite.call_args_list]
        assert heights == [32, 32, 32, 4]

    @pytest.mark.parametrize(
        ("size", "preserves_sign"),
        [pytest.param(2, True, id="sparse"), pytest.param(6, False, id="dense")],
    )
    def test_uncovered_signed_pixels_keep_their_sign_only_for_sparse_masks(
        self, size: int, preserves_sign: bool
    ) -> None:
        """An int8 scene keeps its other pixels only where the mask is sparse."""
        scene = np.full((8, 8, 4), (-7, -7, -7, 120), dtype=np.int8)
        mask = np.zeros((1, 8, 8), dtype=bool)
        mask[0, :size, :size] = True
        # The far corner stretches the painted region over the whole scene.
        mask[0, 7, 7] = True
        detections = Detections(
            xyxy=np.array([[0, 0, 7, 7]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
        )

        MaskAnnotator().annotate(cast(Any, scene), detections)

        assert scene[0, 0, 3] != 120
        # The whole composite converts through uint8, which drops the sign.
        assert scene[7, 0].tolist() == [-7 if preserves_sign else 7] * 3 + [120]

    @pytest.mark.skipif(
        np.lib.NumpyVersion(np.__version__) < "1.24.0",
        reason="NumPy < 1.24 does not report invalid casts",
    )
    def test_nan_scene_raises_before_any_mask_is_painted(self) -> None:
        """Converting a float scene to uint8 can report NaN, so it is not skipped."""
        scene = np.full((10, 10, 4), np.nan, dtype=np.float32)
        detections = Detections(
            xyxy=np.array([[0, 0, 9, 9]], dtype=np.float32),
            mask=np.ones((1, 10, 10), dtype=bool),
            class_id=np.array([0]),
        )

        with (
            np.errstate(invalid="raise"),
            pytest.raises(FloatingPointError, match="cast"),
        ):
            MaskAnnotator().annotate(cast(Any, scene), detections)

        assert np.isnan(scene).all()


class TestBgraMaskAnnotatorsParity:
    """Verify mask-painting annotators on four-channel BGRA scenes."""

    @staticmethod
    def _detections(compact: bool = False) -> Detections:
        """Return one square mask detection inside a 30x40 scene."""
        mask = np.zeros((1, 30, 40), dtype=bool)
        mask[0, 8:20, 10:26] = True
        xyxy = np.array([[10, 8, 25, 19]], dtype=np.float32)
        masks = CompactMask.from_dense(mask, xyxy, (30, 40)) if compact else mask
        return Detections(xyxy=xyxy, mask=masks, class_id=np.array([0]))

    @staticmethod
    def _annotate(
        annotator: MaskAnnotator
        | HaloAnnotator
        | BackgroundOverlayAnnotator
        | ComparisonAnnotator,
        scene: npt.NDArray[np.uint8],
        detections: Detections,
    ) -> npt.NDArray[np.uint8]:
        """Annotate `scene`, comparing `detections` with an empty set if needed."""
        if isinstance(annotator, ComparisonAnnotator):
            result = annotator.annotate(scene, detections, Detections.empty())
        else:
            result = annotator.annotate(scene=scene, detections=detections)
        return np.asarray(result, dtype=np.uint8)

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(MaskAnnotator(opacity=0.6), id="mask"),
            pytest.param(HaloAnnotator(kernel_size=5), id="halo"),
            pytest.param(BackgroundOverlayAnnotator(), id="background-overlay"),
            pytest.param(ComparisonAnnotator(), id="comparison"),
        ],
    )
    @pytest.mark.parametrize("compact", [False, True])
    def test_bgra_matches_color_scene_and_stays_opaque(
        self,
        annotator: MaskAnnotator
        | HaloAnnotator
        | BackgroundOverlayAnnotator
        | ComparisonAnnotator,
        compact: bool,
    ) -> None:
        """An opaque BGRA scene gets the BGR result and keeps an opaque alpha.

        BGRA compositing rounds where some BGR blends truncate, so colors may differ by
        one level.
        """
        bgr = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
        scene = np.dstack([bgr, np.full((30, 40), 255, dtype=np.uint8)])
        detections = self._detections(compact=compact)
        expected = self._annotate(annotator, bgr.copy(), detections)

        result = self._annotate(annotator, scene, detections)

        assert result is scene
        assert result.shape == (30, 40, 4)
        np.testing.assert_allclose(
            result[..., :3].astype(np.int16), expected.astype(np.int16), atol=1
        )
        assert not np.array_equal(result[..., :3], bgr)
        np.testing.assert_array_equal(result[..., 3], 255)

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(MaskAnnotator(opacity=0.4), id="mask"),
            pytest.param(HaloAnnotator(kernel_size=5), id="halo"),
            pytest.param(
                BackgroundOverlayAnnotator(opacity=0.4), id="background-overlay"
            ),
            pytest.param(ComparisonAnnotator(opacity=0.4), id="comparison"),
        ],
    )
    def test_hidden_colors_of_transparent_bgra_scene_do_not_show(
        self,
        annotator: MaskAnnotator
        | HaloAnnotator
        | BackgroundOverlayAnnotator
        | ComparisonAnnotator,
    ) -> None:
        """On a fully transparent scene, its hidden colors do not tint annotations."""
        detections = self._detections()
        black = np.zeros((30, 40, 4), dtype=np.uint8)
        white = black.copy()
        white[..., :3] = 255

        on_black = self._annotate(annotator, black, detections)
        on_white = self._annotate(annotator, white, detections)

        drawn = on_black[..., 3] > 0
        assert drawn.any()
        np.testing.assert_array_equal(on_black[drawn], on_white[drawn])

    @pytest.mark.parametrize(
        "scene_alpha",
        [pytest.param(0, id="transparent"), pytest.param(128, id="translucent")],
    )
    def test_mask_composites_fractional_opacity_over_bgra_scene(
        self, scene_alpha: int
    ) -> None:
        """A translucent mask composites over the scene's alpha ("over" operator)."""
        scene = np.full((30, 40, 4), (0, 0, 0, scene_alpha), dtype=np.uint8)
        color = Color(r=10, g=20, b=200)
        opacity = 0.4
        scene_weight = (1 - opacity) * scene_alpha / 255
        output_alpha = opacity + scene_weight
        expected = [
            *(opacity * value / output_alpha for value in (color.b, color.g, color.r)),
            255 * output_alpha,
        ]

        result = MaskAnnotator(color=color, opacity=opacity).annotate(
            scene=scene, detections=self._detections()
        )

        np.testing.assert_allclose(result[12, 18], expected, atol=1)
        assert result[2, 2].tolist() == [0, 0, 0, scene_alpha]

    def test_mask_composites_over_transparent_bgra_scene(self) -> None:
        """A fully opaque mask makes its pixels opaque and leaves the rest as is."""
        scene = np.zeros((30, 40, 4), dtype=np.uint8)
        color = Color(r=10, g=20, b=200)

        result = MaskAnnotator(color=color, opacity=1.0).annotate(
            scene=scene, detections=self._detections()
        )

        assert result[12, 18].tolist() == [color.b, color.g, color.r, 255]
        assert result[2, 2].tolist() == [0, 0, 0, 0]


class TestPaintMasksByArea:
    """Tests for the _paint_masks_by_area helper function."""

    @pytest.mark.parametrize(
        ("shape", "channel_copies"),
        [
            pytest.param((15, 17), 0, id="255-pixels"),
            pytest.param((16, 16), 3, id="256-pixels"),
        ],
    )
    def test_bgr_crop_threshold(
        self, shape: tuple[int, int], channel_copies: int
    ) -> None:
        """Switch to per-channel copies at the crop threshold, including holes."""
        height, width = shape
        canvas = np.zeros((*shape, 3), dtype=np.uint8)
        mask = np.ones(shape, dtype=bool)
        mask[1:-1, 1:-1] = False
        detections = Detections(
            xyxy=np.array([[0, 0, width - 1, height - 1]]), mask=mask[None]
        )
        expected = canvas.copy()
        expected[mask] = Color.RED.as_bgr()

        with (
            patch.object(core, "_paint_crop", wraps=core._paint_crop) as paint,
            patch.object(np, "copyto", wraps=np.copyto) as copyto,
        ):
            _paint_masks_by_area(canvas, detections, Color.RED, ColorLookup.INDEX)

        paint.assert_called_once()
        assert copyto.call_count == channel_copies
        np.testing.assert_array_equal(canvas, expected)

    def test_paint_masks_by_area_is_noop_without_masks(self) -> None:
        """_paint_masks_by_area is a no-op when detections carry no mask."""
        canvas = np.full((10, 10, 3), 7, dtype=np.uint8)
        detections = _create_detections(xyxy=[[1, 1, 8, 8]], class_id=[0])
        _paint_masks_by_area(canvas, detections, Color.RED, ColorLookup.INDEX)
        assert np.array_equal(canvas, np.full((10, 10, 3), 7, dtype=np.uint8))

    def test_union_accumulation_dense(self) -> None:
        """Dense path: collect_union=True returns array covering all painted pixels."""
        height, width = 50, 60
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        masks = [np.zeros((height, width), dtype=bool)]
        masks[0][5:20, 10:40] = True
        detections = _create_detections(
            xyxy=[[10.0, 5.0, 40.0, 20.0]], mask=masks, class_id=[0]
        )
        result_union = _paint_masks_by_area(
            canvas, detections, Color.RED, ColorLookup.INDEX, collect_union=True
        )
        assert result_union is not None
        # every painted pixel must be in the union (RED is BGR (0, 0, 255),
        # so detect painted pixels via any non-zero channel)
        painted = canvas.any(axis=-1)
        assert np.array_equal(painted, result_union)

    def test_union_accumulation_compact(self) -> None:
        """CompactMask path: collect_union=True returns array matching dense."""
        height, width = 50, 60
        mask = np.zeros((height, width), dtype=bool)
        mask[5:20, 10:40] = True
        xyxy = np.array([[10.0, 5.0, 40.0, 20.0]])

        canvas_dense = np.zeros((height, width, 3), dtype=np.uint8)
        dense = _create_detections(xyxy=xyxy.tolist(), mask=[mask], class_id=[0])
        union_dense = _paint_masks_by_area(
            canvas_dense, dense, Color.RED, ColorLookup.INDEX, collect_union=True
        )

        canvas_compact = np.zeros((height, width, 3), dtype=np.uint8)
        compact = _create_detections(xyxy=xyxy.tolist(), mask=[mask], class_id=[0])
        compact.mask = CompactMask.from_dense(
            np.array([mask]), compact.xyxy, (height, width)
        )
        union_compact = _paint_masks_by_area(
            canvas_compact, compact, Color.RED, ColorLookup.INDEX, collect_union=True
        )

        assert union_dense is not None
        assert union_compact is not None
        # compact union must cover exactly the same pixels as dense union
        assert np.array_equal(union_dense, union_compact)

    def test_compact_mask_drops_pixels_outside_bbox(self) -> None:
        """CompactMask is lossy: True pixels outside xyxy bbox are silently dropped.

        This test documents that compact and dense paths diverge when a mask has True
        pixels outside its bounding box — the 'bit-identical' claim holds only for bbox-
        contained masks.
        """
        height, width = 50, 60
        mask = np.zeros((height, width), dtype=bool)
        mask[5:25, 10:40] = True  # mask extends 5 rows beyond bbox bottom

        bbox = [[10.0, 5.0, 40.0, 20.0]]  # y2=20 clips the mask at row 20

        canvas_dense = np.zeros((height, width, 3), dtype=np.uint8)
        dense = _create_detections(xyxy=bbox, mask=[mask], class_id=[0])
        _paint_masks_by_area(canvas_dense, dense, Color.RED, ColorLookup.INDEX)

        canvas_compact = np.zeros((height, width, 3), dtype=np.uint8)
        compact = _create_detections(xyxy=bbox, mask=[mask], class_id=[0])
        compact.mask = CompactMask.from_dense(
            np.array([mask]), compact.xyxy, (height, width)
        )
        _paint_masks_by_area(canvas_compact, compact, Color.RED, ColorLookup.INDEX)

        # Dense paints all True pixels incl. rows 21-24; compact only within bbox.
        assert not np.array_equal(canvas_dense, canvas_compact), (
            "Expected divergence: compact mask drops True pixels outside bbox"
        )
        # Compact subset: every pixel painted by compact is also painted by dense.
        compact_painted = canvas_compact.any(axis=-1)
        dense_painted = canvas_dense.any(axis=-1)
        assert isinstance(dense_painted, np.ndarray)
        assert np.all(dense_painted[compact_painted])

    def test_canvas_origin_nonzero_paints_at_correct_position(self) -> None:
        """Non-zero canvas_origin should offset mask coordinates into canvas."""
        height, width = 30, 40
        # Subcanvas covering region [10:25, 15:30] of the full image (15x15 px).
        canvas = np.zeros((15, 15, 3), dtype=np.uint8)
        # Mask in full-image coords: True at rows 12:18, cols 17:22.
        # In canvas coords (origin=(15, 10)): rows 2:8, cols 2:7.
        full_mask = np.zeros((height, width), dtype=bool)
        full_mask[12:18, 17:22] = True
        detections = Detections(
            xyxy=np.array([[17.0, 12.0, 21.0, 17.0]]),
            mask=full_mask[np.newaxis],
            class_id=np.array([0]),
        )
        _paint_masks_by_area(
            canvas,
            detections,
            Color.RED,
            ColorLookup.INDEX,
            canvas_origin=(15, 10),
        )
        # Pixels inside the mapped region should be BGR red (0, 0, 255)
        assert np.all(canvas[2:8, 2:7] == (0, 0, 255))
        # Pixels outside the painted region must remain zero
        assert canvas[0, 0].tolist() == [0, 0, 0]


class TestCompactMaskParity:
    """Tests that CompactMask and dense mask produce identical annotator output."""

    @pytest.mark.parametrize(
        "annotator_factory",
        [
            pytest.param(
                lambda: MaskAnnotator(opacity=1.0, color_lookup=ColorLookup.INDEX),
                id="mask",
            ),
            pytest.param(
                lambda: PolygonAnnotator(
                    color=Color.WHITE, thickness=1, color_lookup=ColorLookup.INDEX
                ),
                id="polygon",
            ),
            pytest.param(
                lambda: HaloAnnotator(kernel_size=15, color_lookup=ColorLookup.INDEX),
                id="halo",
            ),
        ],
    )
    def test_annotator_compact_mask_matches_dense_mask(
        self,
        annotator_factory: Callable[
            [], MaskAnnotator | PolygonAnnotator | HaloAnnotator
        ],
    ) -> None:
        """CompactMask detections annotate identically to dense bool masks."""
        height, width = 120, 160
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        boxes = [[10, 10, 70, 60], [40, 30, 150, 110], [90, 70, 140, 115]]
        masks = []
        for x1, y1, x2, y2 in boxes:
            mask = np.zeros((height, width), dtype=bool)
            mask[y1 : y2 + 1, x1 : x2 + 1] = True
            masks.append(mask)
        class_id = [0, 1, 2]
        xyxy = [[float(value) for value in box] for box in boxes]

        dense = _create_detections(xyxy=xyxy, mask=masks, class_id=class_id)
        compact = _create_detections(xyxy=xyxy, mask=masks, class_id=class_id)
        compact.mask = CompactMask.from_dense(
            np.array(masks), compact.xyxy, (height, width)
        )

        result_dense = annotator_factory().annotate(
            scene=scene.copy(), detections=dense
        )
        result_compact = annotator_factory().annotate(
            scene=scene.copy(), detections=compact
        )

        assert not np.array_equal(result_dense, scene), "annotator painted nothing"
        assert np.array_equal(result_dense, result_compact)

    def test_annotator_compact_mask_handles_edge_clipping(self) -> None:
        """CompactMask detection straddling image edge paints via NumPy clip."""
        height, width = 50, 60
        rng = np.random.default_rng(42)
        scene = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)

        # Box extends 10 pixels beyond right/bottom edges
        mask = np.zeros((height, width), dtype=bool)
        mask[40:height, 50:width] = True
        bbox = [[50.0, 40.0, width + 10.0, height + 10.0]]

        detections = _create_detections(xyxy=bbox, mask=[mask], class_id=[0])
        detections.mask = CompactMask.from_dense(
            np.array([mask]), detections.xyxy, (height, width)
        )

        annotator = MaskAnnotator(opacity=1.0, color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(scene=scene.copy(), detections=detections)
        # Result must differ from scene (something was painted) and must not raise
        assert not np.array_equal(result, scene), "Expected pixels to be painted"
