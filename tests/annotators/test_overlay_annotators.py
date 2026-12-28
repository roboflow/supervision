"""Tests for overlay, effect, crop, icon and comparison annotators."""

import warnings
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision.annotators.core as annotators_core
from supervision import _cv2 as cv2
from supervision.annotators._masked_regions import (
    blur_inside_mask,
    pixelate_inside_mask,
)
from supervision.annotators.core import (
    BackgroundOverlayAnnotator,
    BlurAnnotator,
    ComparisonAnnotator,
    CropAnnotator,
    HaloAnnotator,
    HeatMapAnnotator,
    IconAnnotator,
    MaskAnnotator,
    PixelateAnnotator,
    PolygonAnnotator,
)
from supervision.annotators.utils import ColorLookup
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import xyxy_to_mask, xyxy_to_polygons
from supervision.draw.color import Color
from supervision.geometry.core import Position
from supervision.image.ops import _composite_over_bgra, _opacity_alpha, crop_image
from tests.helpers import (
    _create_detections,
    peak_traced_bytes,
    requires_opencv,
    run_python_source,
    run_without_opencv,
)


@pytest.fixture
def gradient_image() -> np.ndarray:
    """Create a gradient test image fixture."""
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    for i in range(100):
        for j in range(100):
            image[i, j] = [i, j, (i + j) // 2]
    return image


class TestHeatMapAnnotator:
    """Tests for HeatMapAnnotator class."""

    def test_annotate_with_no_detections_does_not_warn(
        self, test_image: np.ndarray
    ) -> None:
        """Empty detections must not trigger a divide-by-zero RuntimeWarning."""
        detections = Detections.empty()
        annotator = HeatMapAnnotator()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert np.array_equal(test_image, result)

    def test_annotate_with_single_detection(self, test_image: np.ndarray) -> None:
        """Single detection must produce visible heat — result differs from input."""
        annotator = HeatMapAnnotator()
        detections = _create_detections(xyxy=[[20, 20, 60, 60]])
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert not np.array_equal(test_image, result)

    def test_annotate_state_preserved_after_empty_call(
        self, test_image: np.ndarray
    ) -> None:
        """Empty call must not poison accumulated heat."""
        annotator = HeatMapAnnotator()
        detections = _create_detections(xyxy=[[20, 20, 60, 60]])
        annotator.annotate(scene=test_image.copy(), detections=Detections.empty())
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert not np.array_equal(test_image, result)

    def test_annotate_empty_after_real_does_not_warn(
        self, test_image: np.ndarray
    ) -> None:
        """Empty call after heat accumulated must not trigger RuntimeWarning."""
        annotator = HeatMapAnnotator()
        detections = _create_detections(xyxy=[[20, 20, 60, 60]])
        annotator.annotate(scene=test_image.copy(), detections=detections)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            annotator.annotate(scene=test_image.copy(), detections=Detections.empty())

    def test_annotate_resets_when_resolution_changes(self) -> None:
        """Changing frame resolution must reset heat state instead of crashing."""
        annotator = HeatMapAnnotator()
        detections = _create_detections(xyxy=[[20, 20, 60, 60]])
        first_scene = np.zeros((100, 100, 3), dtype=np.uint8)
        second_scene = np.zeros((120, 80, 3), dtype=np.uint8)

        annotator.annotate(scene=first_scene.copy(), detections=detections)
        result = annotator.annotate(scene=second_scene.copy(), detections=detections)

        assert result.shape == second_scene.shape
        assert annotator.heat_mask is not None
        assert annotator.heat_mask.shape == second_scene.shape[:2]

    def test_annotate_hottest_region_survives_uint8_wrap(
        self, test_image: np.ndarray
    ) -> None:
        """Heat count at 2^8=256 must not wrap uint8 to zero and blank the region."""
        annotator = HeatMapAnnotator()
        detections = _create_detections(xyxy=[[20, 20, 60, 60]])
        for _ in range(256):
            result = annotator.annotate(scene=test_image.copy(), detections=detections)
        region_painted = np.count_nonzero(
            np.any(result[20:60, 20:60] != test_image[20:60, 20:60], axis=2)
        )
        assert region_painted > 100

    def test_reset_clears_accumulated_heat(self, test_image: np.ndarray) -> None:
        """Reset() must zero accumulation so a reused annotator matches a fresh one.

        The heatmap colours each pixel by its heat *relative to the current maximum*, so
        a single uniformly-painted region always renders identically regardless of its
        absolute count. To make the assertion actually depend on reset having zeroed the
        buffer, heat is first built up on region A alone, then after reset both region A
        and a fresh region B are annotated together. If reset truly zeroed the buffer, A
        and B carry equal heat and the frame matches a never-used annotator; if reset
        were a no-op, A's carried-over count would dominate the max-normalisation and B
        would render a different hue — so byte-equality with the fresh annotator can
        only hold when the accumulation was genuinely discarded.
        """
        region_a = _create_detections(xyxy=[[10, 10, 30, 30]])
        region_a_and_b = _create_detections(xyxy=[[10, 10, 30, 30], [60, 60, 90, 90]])
        reused = HeatMapAnnotator()
        for _ in range(5):
            reused.annotate(scene=test_image.copy(), detections=region_a)
        reused.reset()
        reused_result = reused.annotate(
            scene=test_image.copy(), detections=region_a_and_b
        )

        fresh = HeatMapAnnotator()
        fresh_result = fresh.annotate(
            scene=test_image.copy(), detections=region_a_and_b
        )

        assert np.array_equal(reused_result, fresh_result)

    @pytest.mark.parametrize("channel_axis", [False, True])
    def test_grayscale_matches_color_scene(self, channel_axis: bool) -> None:
        """A grayscale scene is annotated like the gray luminance of its BGR copy.

        The two paths round at different steps (blend then convert, or convert then
        blend), so pixels may differ by one gray level.
        """
        gray = np.arange(60 * 80, dtype=np.uint8).reshape(60, 80)
        scene = gray[..., None].copy() if channel_axis else gray.copy()
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])
        expected = cv2.cvtColor(
            HeatMapAnnotator().annotate(scene=color_scene, detections=detections),
            cv2.COLOR_BGR2GRAY,
        )

        result = HeatMapAnnotator().annotate(scene=scene, detections=detections)

        assert result is scene
        assert result.shape == scene.shape
        np.testing.assert_allclose(
            result.reshape(60, 80).astype(np.int16),
            expected.astype(np.int16),
            atol=1,
        )
        assert not np.array_equal(result.reshape(60, 80), gray)

    def test_grayscale_pillow_image(self) -> None:
        """A Pillow grayscale image is annotated and returned as one."""
        image = Image.new("L", (80, 60), color=100)
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])

        result = HeatMapAnnotator().annotate(scene=image, detections=detections)

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.size == image.size
        assert result.getpixel((40, 40)) != 100
        assert result.getpixel((2, 2)) == 100

    def test_bgra_matches_color_scene_and_stays_opaque(self) -> None:
        """An opaque BGRA scene gets the BGR heat map and keeps an opaque alpha."""
        bgr = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        scene = np.dstack([bgr, np.full((60, 80), 255, dtype=np.uint8)])
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])
        expected = HeatMapAnnotator().annotate(scene=bgr.copy(), detections=detections)

        result = HeatMapAnnotator().annotate(scene=scene, detections=detections)

        assert result is scene
        assert result.shape == (60, 80, 4)
        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        np.testing.assert_array_equal(result[..., 3], 255)

    def test_bgra_spread_out_heat_needs_no_frame_sized_floats(self) -> None:
        """Sparse heat matches whole-region compositing with a lower memory peak."""
        scene = np.full((600, 800, 4), 255, dtype=np.uint8)
        detections = _create_detections(xyxy=[[10, 10, 20, 20], [780, 580, 790, 590]])
        annotator = HeatMapAnnotator(radius=12)
        reference = HeatMapAnnotator(radius=12)
        annotator.annotate(scene=scene.copy(), detections=detections)
        reference.annotate(scene=scene.copy(), detections=detections)

        def composite_whole_region(
            canvas: np.ndarray, overlay: np.ndarray, mask: np.ndarray, alpha: np.ndarray
        ) -> None:
            """Reproduce the previous whole-region composite for comparison."""
            full_alpha = _opacity_alpha(canvas.shape[:2], float(alpha.item()))
            blended = _composite_over_bgra(canvas, overlay, full_alpha)
            canvas[mask] = blended[mask]

        with patch.object(
            annotators_core, "_composite_bands_over_bgra", composite_whole_region
        ):
            expected, reference_peak = peak_traced_bytes(
                lambda: reference.annotate(scene=scene.copy(), detections=detections)
            )

        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene=scene.copy(), detections=detections)
        )

        np.testing.assert_array_equal(result, expected)
        assert not np.array_equal(result, scene)
        assert peak < reference_peak

    def test_bgra_heat_composites_over_transparent_scene(self) -> None:
        """Opaque heat on a transparent scene is opaque; other pixels stay clear."""
        scene = np.zeros((60, 80, 4), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])
        annotator = HeatMapAnnotator(opacity=1.0)

        result = annotator.annotate(scene=scene, detections=detections)

        assert annotator.heat_mask is not None
        heat = annotator.heat_mask > 0
        assert heat.any()
        np.testing.assert_array_equal(result[..., 3][heat], 255)
        np.testing.assert_array_equal(result[..., 3][~heat], 0)

    def test_bgra_hidden_colors_of_transparent_scene_do_not_show(self) -> None:
        """On a fully transparent scene, its hidden colors do not tint the heat."""
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])
        black = np.zeros((60, 80, 4), dtype=np.uint8)
        white = black.copy()
        white[..., :3] = 255

        on_black = HeatMapAnnotator().annotate(scene=black, detections=detections)
        on_white = HeatMapAnnotator().annotate(scene=white, detections=detections)

        heat = on_black[..., 3] > 0
        assert heat.any()
        np.testing.assert_array_equal(on_black[heat], on_white[heat])

    @pytest.mark.parametrize(
        "scene_alpha",
        [pytest.param(0, id="transparent"), pytest.param(128, id="translucent")],
    )
    def test_bgra_fractional_opacity_composites_over_scene(
        self, scene_alpha: int
    ) -> None:
        """Heat at fractional opacity composites over the scene's alpha ("over")."""
        detections = _create_detections(xyxy=[[20, 20, 60, 40]])
        bgr = np.zeros((60, 80, 3), dtype=np.uint8)
        opacity = 0.2
        heat_on_black = (
            HeatMapAnnotator(opacity=1.0)
            .annotate(scene=bgr, detections=detections)[30, 40]
            .astype(np.float64)
        )
        scene = np.full((60, 80, 4), (0, 0, 0, scene_alpha), dtype=np.uint8)
        scene_weight = (1 - opacity) * scene_alpha / 255
        output_alpha = opacity + scene_weight
        expected = [*(opacity * heat_on_black / output_alpha), 255 * output_alpha]

        result = HeatMapAnnotator(opacity=opacity).annotate(
            scene=scene, detections=detections
        )

        np.testing.assert_allclose(result[30, 40], expected, atol=1)
        assert result[2, 2].tolist() == [0, 0, 0, scene_alpha]


@pytest.mark.parametrize(
    ("annotator_factory", "detections"),
    [
        pytest.param(BlurAnnotator, Detections.empty(), id="blur-empty"),
        # Zero-area boxes are silently skipped, not a crash.
        pytest.param(
            partial(BlurAnnotator, kernel_size=5),
            _create_detections(xyxy=[[10, 10, 10, 50]], class_id=[0]),
            id="blur-zero-area-box",
        ),
        pytest.param(PixelateAnnotator, Detections.empty(), id="pixelate-empty"),
        pytest.param(
            partial(PixelateAnnotator, pixel_size=5),
            _create_detections(xyxy=[[10, 10, 10, 50]], class_id=[0]),
            id="pixelate-zero-area-box",
        ),
        pytest.param(CropAnnotator, Detections.empty(), id="crop-empty"),
    ],
)
def test_nothing_to_draw_leaves_scene_unchanged(
    annotator_factory: Callable[..., Any],
    detections: Detections,
    test_image: np.ndarray,
) -> None:
    """Empty detections and zero-area boxes leave the scene unchanged."""
    annotator = annotator_factory()

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    assert np.array_equal(test_image, result)


@pytest.mark.parametrize(
    ("annotator_factory", "detections"),
    [
        pytest.param(
            partial(BlurAnnotator, kernel_size=15),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="blur",
        ),
        pytest.param(
            partial(PixelateAnnotator, pixel_size=10),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="pixelate",
        ),
        pytest.param(
            partial(CropAnnotator, border_color_lookup=ColorLookup.INDEX),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="crop",
        ),
        # Degenerate box does not prevent valid boxes from being drawn.
        pytest.param(
            CropAnnotator,
            _create_detections(
                xyxy=[[150, 150, 200, 200], [10, 10, 90, 90]], class_id=[0, 1]
            ),
            id="crop-valid-beside-degenerate-box",
        ),
    ],
)
def test_drawable_detections_change_scene(
    annotator_factory: Callable[..., Any],
    detections: Detections,
    gradient_image: np.ndarray,
) -> None:
    """Drawable detections visibly change the scene."""
    annotator = annotator_factory()

    result = annotator.annotate(scene=gradient_image.copy(), detections=detections)

    assert not np.array_equal(gradient_image, result)


@pytest.mark.parametrize("bad_size", [0, -1, -10])
def test_blur_annotator_invalid_kernel_size_raises(bad_size: int) -> None:
    """BlurAnnotator must reject kernel_size < 1 at construction time."""
    with pytest.raises(ValueError, match="kernel_size must be >= 1"):
        BlurAnnotator(kernel_size=bad_size)


class TestPixelateAnnotator:
    """Tests for PixelateAnnotator class."""

    @pytest.mark.parametrize(
        ("shape", "xyxy", "pixel_size"),
        [
            # Regression for https://github.com/roboflow/supervision/issues/703: a 5x5
            # box under a larger pixel_size takes the avg-fill fallback instead of
            # raising an OpenCV assertion error in cv2.resize.
            pytest.param(
                (100, 100, 3), [10, 10, 15, 15], 50, id="color-box-under-pixel-size"
            ),
            # Normal-size detection exercises the resize path on a grayscale frame.
            pytest.param((100, 100), [10, 10, 90, 90], 10, id="grayscale-normal-box"),
            # Exercises the ndim-aware scalar avg fill of the small-ROI fallback,
            # which once sliced cv2.mean()[:3] into a 2-D array (broadcast error).
            pytest.param(
                (100, 100), [10, 10, 15, 15], 50, id="grayscale-box-under-pixel-size"
            ),
        ],
    )
    def test_annotate_keeps_frame_shape(
        self, shape: tuple[int, ...], xyxy: list[int], pixel_size: int
    ) -> None:
        """Color and grayscale frames pixelate without raising and keep shape."""
        image = np.random.randint(0, 255, shape, dtype=np.uint8)
        detections = _create_detections(xyxy=[xyxy], class_id=[0])
        annotator = PixelateAnnotator(pixel_size=pixel_size)

        result = annotator.annotate(scene=image.copy(), detections=detections)

        assert result.shape == image.shape

    @pytest.mark.parametrize("bad_size", [0, -1, -10])
    def test_invalid_pixel_size_raises(self, bad_size: int) -> None:
        """PixelateAnnotator must reject pixel_size < 1 at construction time."""
        with pytest.raises(ValueError, match="pixel_size must be >= 1"):
            PixelateAnnotator(pixel_size=bad_size)


@pytest.mark.parametrize(
    "annotator_type",
    [
        pytest.param(BlurAnnotator, id="blur"),
        pytest.param(PixelateAnnotator, id="pixelate"),
    ],
)
@pytest.mark.parametrize(
    "box",
    [
        pytest.param([2, 3, 22, 19], id="normal-roi"),
        pytest.param([2, 3, 4, 5], id="small-roi"),
        pytest.param([2, 3, 22, 4], id="single-row-roi"),
        pytest.param([2, 3, 3, 19], id="single-column-roi"),
    ],
)
def test_explicit_channel_matches_grayscale(
    annotator_type: type[BlurAnnotator] | type[PixelateAnnotator],
    box: list[int],
) -> None:
    """An explicit grayscale channel must survive filtering without broadcasting."""
    gray = np.arange(30 * 40, dtype=np.uint8).reshape(30, 40)
    scene = gray[..., None].copy()
    detections = Detections(xyxy=np.asarray([box], dtype=np.float32))
    if annotator_type is BlurAnnotator:
        annotator: BlurAnnotator | PixelateAnnotator = BlurAnnotator(kernel_size=3)
    else:
        annotator = PixelateAnnotator(pixel_size=4)
    expected = annotator.annotate(scene=gray.copy(), detections=detections)

    result = annotator.annotate(scene=scene, detections=detections)

    assert result is scene
    assert result.shape == (30, 40, 1)
    np.testing.assert_array_equal(result[..., 0], expected)
    assert not np.array_equal(result[..., 0], gray)


class TestCropAnnotator:
    """Tests for CropAnnotator class."""

    def test_annotate_emits_no_deprecation_warning(
        self, gradient_image: np.ndarray
    ) -> None:
        """Internal overlay must not surface any deprecation warning."""
        detections = _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0])
        annotator = CropAnnotator(border_color_lookup=ColorLookup.INDEX)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            annotator.annotate(scene=gradient_image.copy(), detections=detections)
        deprecations = [
            w
            for w in caught
            if issubclass(w.category, (DeprecationWarning, FutureWarning))
        ]
        assert deprecations == []

    def test_annotate_with_partially_out_of_bounds_detection(
        self, gradient_image: np.ndarray
    ) -> None:
        """Partially-OOB box is clipped and rendered; scene must change."""
        detections = _create_detections(xyxy=[[-10, -10, 30, 30]], class_id=[0])
        annotator = CropAnnotator(
            position=Position.CENTER, border_color_lookup=ColorLookup.INDEX
        )
        result = annotator.annotate(scene=gradient_image.copy(), detections=detections)
        assert result.shape == gradient_image.shape
        assert not np.array_equal(gradient_image, result)

    def test_annotate_with_box_too_small_for_scale_factor(
        self, gradient_image: np.ndarray
    ) -> None:
        """A box whose scaled crop rounds below one pixel is rendered, not fatal."""
        detections = _create_detections(xyxy=[[30, 30, 33, 33]], class_id=[0])
        annotator = CropAnnotator(scale_factor=0.3)

        result = annotator.annotate(scene=gradient_image.copy(), detections=detections)

        assert result.shape == gradient_image.shape
        assert not np.array_equal(gradient_image, result)

    def test_annotate_with_fully_out_of_bounds_detection(
        self, gradient_image: np.ndarray
    ) -> None:
        """A box fully outside the scene collapses to zero area and is skipped."""
        detections = _create_detections(xyxy=[[-50, -50, -10, -10]], class_id=[0])
        annotator = CropAnnotator(border_color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(scene=gradient_image.copy(), detections=detections)
        assert np.array_equal(gradient_image, result)

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([-5, 20, 40, 60], id="negative-x-min"),
            pytest.param([20, -5, 60, 40], id="negative-y-min"),
            pytest.param([-10, -10, 30, 30], id="negative-x-and-y-min"),
            pytest.param([60, 20, 140, 60], id="past-right-edge"),
            pytest.param([-20, -20, 140, 140], id="larger-than-scene"),
        ],
    )
    def test_annotate_with_box_crossing_scene_border(
        self, gradient_image: np.ndarray, xyxy: list[int]
    ) -> None:
        """Boxes extending past the scene border are clipped instead of raising."""
        detections = _create_detections(xyxy=[xyxy], class_id=[0])
        annotator = CropAnnotator()

        result = annotator.annotate(scene=gradient_image.copy(), detections=detections)

        assert result.shape == gradient_image.shape

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([150, 150, 200, 200], id="fully-outside"),
            pytest.param([-50, -50, -10, -10], id="fully-negative"),
            pytest.param([30, 20, 30, 60], id="zero-width"),
            pytest.param([30, 30, 30, 30], id="zero-area"),
        ],
    )
    def test_annotate_skips_boxes_empty_after_clipping(
        self, gradient_image: np.ndarray, xyxy: list[int]
    ) -> None:
        """Boxes with no visible area are skipped instead of raising cv2.error."""
        detections = _create_detections(xyxy=[xyxy], class_id=[0])
        annotator = CropAnnotator()

        result = annotator.annotate(scene=gradient_image.copy(), detections=detections)

        assert np.array_equal(gradient_image, result)

    def test_annotate_overlapping_crops_sample_from_original_scene(self) -> None:
        """Later crops must sample the original un-annotated scene.

        box1 is pasted into the region that box2 crops from. Without the source_scene =
        scene.copy() fix, box2 reads box1's paste value instead of the original pixel —
        the aliasing regression.
        """
        # Arrange: two distinct pixel bands; box1's paste region overlaps box2's crop
        scene = np.full((80, 80, 3), 50, dtype=np.uint8)
        scene[0:20, 0:20] = 10  # band A — box1 crops here (value 10)
        scene[20:40, 20:40] = 200  # band B — box2 crops here; box1 pastes here

        detections = _create_detections(
            xyxy=[[0, 0, 20, 20], [20, 20, 40, 40]], class_id=[0, 1]
        )
        # BOTTOM_RIGHT: each crop is pasted at its (x2, y2) corner.
        # box1 pastes band A (value 10) at rows 20-39, cols 20-39 — exactly
        # where box2 will crop.
        annotator = CropAnnotator(
            position=Position.BOTTOM_RIGHT,
            scale_factor=1.0,
        )

        # Act
        result = annotator.annotate(scene=scene.copy(), detections=detections)

        # Assert: box2's crop is pasted at rows 40-59, cols 40-59.
        # Interior (rows 42-57, cols 42-57) avoids the 2-pixel default border
        # and must equal 200 — the original band B value. Without the fix,
        # box2 samples 10 from the painted scene instead of 200 from original.
        interior = result[42:58, 42:58]
        assert np.all(interior == 200), (
            f"box2 crop paste region should contain original pixel 200, "
            f"got {np.unique(interior).tolist()!r}. "
            "Regression: crops must be copied before any crop is pasted."
        )

    @pytest.mark.parametrize(
        ("size", "left"),
        [
            pytest.param(20, 0, id="small-crops"),
            pytest.param(50, 0, id="large-crops"),
            pytest.param(20, -8, id="clipped-crop"),
        ],
    )
    @pytest.mark.parametrize("channels", [3, 4])
    def test_every_crop_matches_the_original_scene(
        self, size: int, left: int, channels: int
    ) -> None:
        """Each crop shows the scene before any crop was pasted, however large."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (80, 80, channels), dtype=np.uint8)
        # Pasting repaints the whole scene, so a crop taken later would show it.
        detections = _create_detections(
            xyxy=[[left, 0, size, size], [5, size - 5, size + 5, 2 * size - 5]],
            class_id=[0, 1],
        )
        annotator = CropAnnotator(
            position=Position.BOTTOM_CENTER, scale_factor=1.0, border_thickness=1
        )
        pasted: list[npt.NDArray[np.uint8]] = []

        def record(image: Any, overlay: Any, anchor: tuple[int, int]) -> Any:
            pasted.append(overlay.copy())
            image[:] = 7
            return image

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(annotators_core, "_overlay_image", record)
            annotator.annotate(scene=scene.copy(), detections=detections)

        assert len(pasted) == 2
        np.testing.assert_array_equal(pasted[0], scene[:size, :size])
        np.testing.assert_array_equal(
            pasted[1], scene[size - 5 : 2 * size - 5, 5 : size + 5]
        )

    @pytest.mark.parametrize(
        ("height", "copies_scene"),
        [
            pytest.param(39, False, id="under-half"),
            pytest.param(40, True, id="exactly-half"),
        ],
    )
    def test_crops_covering_half_the_scene_copy_it(
        self, height: int, copies_scene: bool
    ) -> None:
        """Crops are copied one by one only while they cover less than half."""
        scene = np.zeros((80, 80, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[0, 0, 80, height]], class_id=[0])

        with patch("supervision.annotators.core.crop_image", wraps=crop_image) as crop:
            CropAnnotator().annotate(scene=scene, detections=detections)

        crop.assert_called_once()
        assert (crop.call_args.kwargs["image"] is not scene) == copies_scene

    def test_boxes_outside_the_scene_are_not_cropped(self) -> None:
        """Detections that left the frame cost no crop, and others keep their own."""
        scene = np.zeros((60, 60, 3), dtype=np.uint8)
        scene[30:34, 30:34] = 200
        detections = _create_detections(
            xyxy=[[-20, -20, -10, -10], [30, 30, 34, 34], [70, 5, 80, 15]],
            class_id=[0, 1, 2],
        )
        annotator = CropAnnotator(position=Position.TOP_LEFT, scale_factor=2)

        with patch("supervision.annotators.core.crop_image", wraps=crop_image) as crop:
            result = annotator.annotate(scene=scene, detections=detections)

        assert crop.call_count == 1
        assert (result[25:28, 25:28] == 200).all()

    def test_small_crops_do_not_copy_the_scene(self) -> None:
        """Pasting a small crop needs far less memory than a copy of the scene."""
        scene = np.zeros((1000, 1000, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[500, 500, 520, 520]], class_id=[0])
        annotator = CropAnnotator()
        annotator.annotate(scene=scene, detections=detections)

        _, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene=scene, detections=detections)
        )

        assert peak < scene.nbytes / 10

    def test_bgra_scene_matches_color_scene(self) -> None:
        """A BGRA scene gets the BGR crops and keeps its alpha under the crop.

        The 2x crop of the 20x15 box is pasted at columns 20-60, rows 0-30; alpha is
        checked inside it, away from the border `cv2.rectangle` draws around it.
        """
        bgr = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
        scene = np.dstack([bgr, np.full((60, 80), 255, dtype=np.uint8)])
        detections = _create_detections(xyxy=[[30, 30, 50, 45]], class_id=[0])
        annotator = CropAnnotator()
        expected = annotator.annotate(scene=bgr.copy(), detections=detections)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result.shape == (60, 80, 4)
        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        np.testing.assert_array_equal(result[3:27, 23:57, 3], 255)


class TestBgraOverlayAnnotators:
    """Verify annotators that paste an overlay onto BGRA scenes."""

    @staticmethod
    def _scenes() -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
        """Return a 48x48 BGR scene and its opaque BGRA copy."""
        bgr = (np.arange(48 * 48 * 3) % 251).astype(np.uint8).reshape(48, 48, 3)
        bgra = np.dstack([bgr, np.full((48, 48), 255, dtype=np.uint8)])
        return bgr, bgra

    def test_heat_map_opaque_bgra_matches_bgr_scene(self) -> None:
        """A heat map on an opaque BGRA scene has the BGR colors and stays opaque."""
        bgr, scene = self._scenes()
        detections = _create_detections(xyxy=[[8, 16, 40, 40]], class_id=[0])
        expected = HeatMapAnnotator(radius=6).annotate(bgr.copy(), detections)

        result = HeatMapAnnotator(radius=6).annotate(scene, detections)

        assert result is scene
        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        assert (result[..., 3] == 255).all()

    def test_crop_opaque_bgra_matches_bgr_scene(self) -> None:
        """A crop pasted onto an opaque BGRA scene has the colors of the BGR copy."""
        bgr, scene = self._scenes()
        detections = _create_detections(xyxy=[[8, 16, 24, 32]], class_id=[0])
        expected = CropAnnotator().annotate(bgr.copy(), detections)

        result = CropAnnotator().annotate(scene, detections)

        assert result.shape == (48, 48, 4)
        # Resizing a four-channel crop can round one level away from the BGR resize.
        np.testing.assert_allclose(
            result[..., :3].astype(int), expected.astype(int), atol=1
        )
        assert not np.array_equal(result[..., :3], bgr)
        assert (result[..., 3] == 255).all()

    def test_heat_map_on_transparent_scene_preserves_overlay_color(self) -> None:
        """A translucent heat map does not mix in hidden destination colors."""
        scene = np.zeros((48, 48, 4), dtype=np.uint8)
        scene[..., 0] = 255
        detections = _create_detections(xyxy=[[8, 8, 24, 24]], class_id=[0])
        annotator = HeatMapAnnotator(opacity=0.5, radius=4, kernel_size=None)

        result = annotator.annotate(scene, detections)

        np.testing.assert_array_equal(result[24, 16], [0, 0, 255, 128])

    def test_translucent_icon_on_transparent_scene_preserves_color(
        self, tmp_path: Path
    ) -> None:
        """A translucent icon keeps its straight color over a transparent scene."""
        icon_path = tmp_path / "translucent.png"
        Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(icon_path)
        scene = np.zeros((48, 48, 4), dtype=np.uint8)
        scene[..., 0] = 255
        detections = _create_detections(xyxy=[[8, 8, 24, 24]], class_id=[0])
        annotator = IconAnnotator(icon_resolution_wh=(16, 16))

        result = annotator.annotate(scene, detections, icon_path=str(icon_path))

        np.testing.assert_array_equal(result[8, 16], [0, 0, 255, 128])

    def test_icon_opaque_bgra_matches_bgr_scene(self, tmp_path: Path) -> None:
        """An icon drawn on an opaque BGRA scene has the BGR colors and stays opaque."""
        icon_path = tmp_path / "icon.png"
        Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8)).save(icon_path)
        bgr, scene = self._scenes()
        detections = _create_detections(xyxy=[[8, 16, 40, 40]], class_id=[0])
        annotator = IconAnnotator(icon_resolution_wh=(16, 16))
        expected = annotator.annotate(bgr.copy(), detections, icon_path=str(icon_path))

        result = annotator.annotate(scene, detections, icon_path=str(icon_path))

        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        assert (result[..., 3] == 255).all()

    def test_scaled_crop_hides_color_of_transparent_pixels(self) -> None:
        """Scaling a crop does not bleed the color hidden under transparent pixels."""
        scene = np.zeros((64, 64, 4), dtype=np.uint8)
        scene[..., 2] = 255
        scene[16:32, 16:32] = (0, 255, 0, 255)
        detections = _create_detections(xyxy=[[8, 8, 24, 24]], class_id=[0])
        annotator = CropAnnotator(
            position=Position.BOTTOM_RIGHT, border_color=Color.GREEN
        )

        result = annotator.annotate(scene, detections)

        visible = result[..., 3] > 0
        assert np.any(visible & (result[..., 3] < 255))
        assert np.all(result[..., 2][visible] == 0)

    def test_resized_icon_hides_color_of_transparent_pixels(
        self, tmp_path: Path
    ) -> None:
        """Resizing an icon does not bleed the color hidden under its transparency."""
        icon_path = tmp_path / "half-transparent.png"
        icon = np.zeros((8, 8, 4), dtype=np.uint8)
        icon[..., 0] = 255
        icon[:, 4:] = (0, 255, 0, 255)
        Image.fromarray(icon).save(icon_path)
        scene = np.zeros((48, 48, 4), dtype=np.uint8)
        detections = _create_detections(xyxy=[[8, 8, 40, 40]], class_id=[0])
        annotator = IconAnnotator(icon_resolution_wh=(16, 16))

        result = annotator.annotate(scene, detections, icon_path=str(icon_path))

        visible = result[..., 3] > 0
        assert np.any(visible & (result[..., 3] < 255))
        assert np.all(result[..., 2][visible] == 0)


def _annotate_icon(icon_path: Path, background: int = 0) -> np.ndarray:
    """Draw a 16x16 icon for one box on a uniform 48x48 BGR scene."""
    result: np.ndarray = IconAnnotator(icon_resolution_wh=(16, 16)).annotate(
        scene=np.full((48, 48, 3), background, dtype=np.uint8),
        detections=_create_detections(xyxy=[[8, 16, 40, 40]], class_id=[0]),
        icon_path=str(icon_path),
    )
    return result


class TestIconAnnotator:
    """Tests for IconAnnotator class."""

    def test_bgra_scene_composites_icon_alpha(self, tmp_path: Path) -> None:
        """A BGRA scene gets the BGR icon colors; icon alpha composites over its own."""
        icon = np.zeros((16, 16, 4), dtype=np.uint8)
        icon[4:12, 4:12] = (255, 0, 0, 255)
        icon_path = tmp_path / "icon.png"
        Image.fromarray(icon[..., [2, 1, 0, 3]]).save(icon_path)
        detections = _create_detections(xyxy=[[8, 16, 40, 40]], class_id=[0])
        annotator = IconAnnotator(icon_resolution_wh=(16, 16))
        # The icon covers rows 8:24 and columns 16:32, so its opaque square lands at
        # rows 12:20 and columns 20:28; its transparent pixels leave the scene as is.
        expected = np.zeros((48, 48, 4), dtype=np.uint8)
        expected[12:20, 20:28] = (255, 0, 0, 255)

        result = annotator.annotate(
            scene=np.zeros((48, 48, 4), dtype=np.uint8),
            detections=detections,
            icon_path=str(icon_path),
        )

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("icon", "background", "expected_slice", "expected_color"),
        [
            pytest.param(
                np.full((16, 16), 200, dtype=np.uint8),
                0,
                np.s_[8:24, 16:32],
                200,
                id="gray-matches-resolution-pad-only",
            ),
            pytest.param(
                np.full((4, 8), 200, dtype=np.uint8),
                0,
                np.s_[12:20, 16:32],
                200,
                id="gray-smaller-than-resolution-resize-and-pad",
            ),
            # letterbox padding of an opaque icon must leave the scene as is
            pytest.param(
                np.full((4, 8, 3), (255, 0, 0), dtype=np.uint8),
                100,
                np.s_[12:20, 16:32],
                (0, 0, 255),
                id="color-non-square-keeps-scene-around",
            ),
        ],
    )
    def test_draws_icon_without_alpha(
        self,
        tmp_path: Path,
        icon: np.ndarray,
        background: int,
        expected_slice: tuple[slice, slice],
        expected_color: int | tuple[int, int, int],
    ) -> None:
        """A PNG icon without alpha is drawn as its own pixels and nothing else.

        When the icon's own shape does not match `icon_resolution_wh`, the post-
        GRAY2BGR-conversion array must still go through the letterbox resize and padding
        correctly, not just an already-matching pad-only case.
        """
        icon_path = tmp_path / "icon.png"
        Image.fromarray(icon).save(icon_path)
        expected = np.full((48, 48, 3), background, dtype=np.uint8)
        expected[expected_slice] = expected_color

        result = _annotate_icon(icon_path, background=background)

        np.testing.assert_array_equal(result, expected)

    def test_draws_16_bit_grayscale_icon(self, tmp_path: Path) -> None:
        """Draw a 16-bit grayscale PNG icon using the high byte of each sample."""
        # given
        values = np.array(
            [0, 127, 128, 129, 255, 256, 511, 32767, 32768, 65280, 65535],
            dtype=np.uint16,
        )
        icon = np.full((16, 16), 60000, dtype=np.uint16)
        icon[0, : values.size] = values
        icon_path = tmp_path / "gray16.png"
        Image.fromarray(icon).save(icon_path)
        expected = np.zeros((48, 48, 3), dtype=np.uint8)
        expected[8:24, 16:32] = 234
        high_bytes = np.array([0, 0, 0, 0, 0, 1, 1, 127, 128, 255, 255], dtype=np.uint8)
        expected[8, 16 : 16 + values.size] = high_bytes[:, np.newaxis]

        # when
        result = _annotate_icon(icon_path)

        # then
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("channels", [3, 4])
    def test_draws_16_bit_color_icon(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, channels: int
    ) -> None:
        """Draw 16-bit colors and treat alpha samples in the top byte as opaque."""
        icon = np.empty((16, 16, channels), dtype=np.uint16)
        icon[...] = (255, 511, 65535, 65280)[:channels]
        icon[8:, ...] = (255, 511, 65535, 65534)[:channels]
        monkeypatch.setattr(cv2, "imread", lambda path, flags: icon)
        expected = np.full((48, 48, 3), 73, dtype=np.uint8)
        expected[8:24, 16:32] = (0, 1, 255)

        result = _annotate_icon(tmp_path / "color16.png", background=73)

        np.testing.assert_array_equal(result, expected)

    def test_draws_cmyk_jpeg_icon(self, tmp_path: Path) -> None:
        """A CMYK JPEG icon is drawn in its colors, not with its black ink as alpha."""
        icon_path = tmp_path / "cmyk.jpg"
        icon_rgb = np.full((16, 16, 3), (200, 30, 90), dtype=np.uint8)
        Image.fromarray(icon_rgb).convert("CMYK").save(icon_path)
        expected = np.zeros((48, 48, 3), dtype=np.uint8)
        expected[8:24, 16:32] = (90, 30, 200)

        result = _annotate_icon(icon_path)

        np.testing.assert_allclose(result.astype(np.int16), expected, atol=2)

    def test_rejects_icon_of_unsupported_pixel_type(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """An icon that is neither 8-bit nor 16-bit is rejected by path and type."""
        icon = np.zeros((16, 16, 3), dtype=np.float32)
        monkeypatch.setattr(cv2, "imread", lambda path, flags: icon)

        with pytest.raises(ValueError, match=r"float32\.tiff.*'float32'"):
            _annotate_icon(tmp_path / "float32.tiff")

    def test_annotate_emits_no_deprecation_warning(
        self, test_image: np.ndarray, tmp_path: Path
    ) -> None:
        """Internal overlay must not surface any deprecation warning."""
        icon_path = str(tmp_path / "icon.png")
        icon = np.full((20, 20, 4), (0, 255, 0, 255), dtype=np.uint8)
        cv2.imwrite(icon_path, icon)
        detections = _create_detections(xyxy=[[20, 20, 60, 60]], class_id=[0])
        annotator = IconAnnotator()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            annotator.annotate(
                scene=test_image.copy(), detections=detections, icon_path=icon_path
            )
        deprecations = [
            w
            for w in caught
            if issubclass(w.category, (DeprecationWarning, FutureWarning))
        ]
        assert deprecations == []

    def test_icon_cache_is_shared_by_path_and_resolution(
        self, monkeypatch: pytest.MonkeyPatch, test_image: np.ndarray, tmp_path: Path
    ) -> None:
        """Equal path/resolution icon loads are cached across annotator instances."""
        icon_path = str(tmp_path / "icon.png")
        icon = np.full((20, 20, 4), (0, 255, 0, 255), dtype=np.uint8)
        cv2.imwrite(icon_path, icon)
        detections = _create_detections(xyxy=[[20, 20, 60, 60]], class_id=[0])
        imread_calls = 0
        original_imread = cv2.imread

        def count_imread(path: str, flags: int) -> np.ndarray | None:
            """Count disk reads while preserving the image loader result."""
            nonlocal imread_calls
            imread_calls += 1
            image: np.ndarray | None = original_imread(path, flags)
            return image

        monkeypatch.setattr(cv2, "imread", count_imread)

        for _ in range(2):
            IconAnnotator(icon_resolution_wh=(16, 16)).annotate(
                scene=test_image.copy(), detections=detections, icon_path=icon_path
            )

        assert imread_calls == 1

    def test_draws_grayscale_icon_with_alpha(self, tmp_path: Path) -> None:
        """A grayscale PNG icon with alpha is drawn only where it is opaque."""
        icon = np.zeros((16, 16, 2), dtype=np.uint8)
        icon[4:12, 4:12] = (200, 255)
        icon_path = tmp_path / "gray_alpha.png"
        Image.fromarray(icon).save(icon_path)
        expected = np.zeros((48, 48, 3), dtype=np.uint8)
        expected[12:20, 20:28] = 200

        result = _annotate_icon(icon_path)

        np.testing.assert_array_equal(result, expected)

    def test_icon_cache_converts_grayscale_icon_only_once(
        self, test_image: np.ndarray, tmp_path: Path
    ) -> None:
        """The GRAY2BGR conversion for a cached grayscale icon runs once per
        path+resolution.

        `_load_icon_from_path` is `@lru_cache`-wrapped, so its own `cache_info()`
        hit/miss counters prove the `cv2.cvtColor(GRAY2BGR)` conversion — which only
        executes on a cache miss — runs exactly once across repeated `annotate()` calls
        sharing the same icon path and resolution.
        """
        icon_path = str(tmp_path / "gray_icon.png")
        Image.fromarray(np.full((20, 20), 128, dtype=np.uint8)).save(icon_path)
        detections = _create_detections(xyxy=[[20, 20, 60, 60]], class_id=[0])
        load_icon = annotators_core._load_icon_from_path
        info_before = load_icon.cache_info()

        for _ in range(2):
            IconAnnotator(icon_resolution_wh=(16, 16)).annotate(
                scene=test_image.copy(), detections=detections, icon_path=icon_path
            )

        info_after = load_icon.cache_info()
        assert info_after.misses - info_before.misses == 1
        assert info_after.hits - info_before.hits == 1


class TestSingleChannelOverlayAnnotators:
    """Verify crop and icon overlays on grayscale scenes."""

    @pytest.mark.parametrize("channel_axis", [False, True])
    def test_crop_grayscale_matches_color_scene(self, channel_axis: bool) -> None:
        """A grayscale crop is drawn like each channel of its BGR copy."""
        gray = (np.arange(60 * 80) % 256).astype(np.uint8).reshape(60, 80)
        scene = gray[..., None].copy() if channel_axis else gray.copy()
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        detections = _create_detections(xyxy=[[30, 30, 50, 50]], class_id=[0])
        annotator = CropAnnotator(border_color=Color(r=10, g=20, b=200))
        expected = annotator.annotate(scene=color_scene, detections=detections)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result is scene
        assert result.shape == scene.shape
        np.testing.assert_array_equal(result.reshape(60, 80), expected[..., 0])
        assert not np.array_equal(result.reshape(60, 80), gray)

    def test_crop_grayscale_pillow_image(self) -> None:
        """A Pillow grayscale image gets its crop and is returned as one."""
        image = Image.new("L", (80, 60), color=50)
        image.paste(200, (30, 30, 50, 50))
        detections = _create_detections(xyxy=[[30, 30, 50, 50]], class_id=[0])

        result = CropAnnotator(position=Position.TOP_LEFT, scale_factor=1.0).annotate(
            scene=image, detections=detections
        )

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.getpixel((20, 20)) == 200
        assert result.getpixel((5, 5)) == 50

    @pytest.mark.parametrize("channel_axis", [False, True])
    def test_icon_grayscale_draws_icon_luminance(
        self, tmp_path: Path, channel_axis: bool
    ) -> None:
        """A BGRA icon is drawn as its gray luminance where it is opaque."""
        icon = np.zeros((16, 16, 4), dtype=np.uint8)
        icon[4:12, 4:12] = (200, 100, 50, 255)
        icon_path = tmp_path / "icon.png"
        cv2.imwrite(str(icon_path), icon)
        icon_gray = cv2.cvtColor(icon[..., :3], cv2.COLOR_BGR2GRAY)[8, 8]
        expected = np.full((48, 48), 30, dtype=np.uint8)
        expected[12:20, 20:28] = icon_gray
        scene_shape = (48, 48, 1) if channel_axis else (48, 48)
        scene = np.full(scene_shape, 30, dtype=np.uint8)
        detections = _create_detections(xyxy=[[8, 16, 40, 40]], class_id=[0])

        result = IconAnnotator(icon_resolution_wh=(16, 16)).annotate(
            scene=scene, detections=detections, icon_path=str(icon_path)
        )

        assert result.shape == scene_shape
        np.testing.assert_array_equal(result.reshape(48, 48), expected)


def _masked_detections(compact: bool = False) -> Detections:
    """Return one detection whose mask has a hole and does not fill its box."""
    mask = np.zeros((1, 40, 60), dtype=bool)
    mask[0, 5:30, 8:40] = True
    mask[0, 12:18, 14:20] = False
    xyxy = np.array([[8, 5, 40, 30]], dtype=np.float32)
    if compact:
        return Detections(xyxy=xyxy, mask=CompactMask.from_dense(mask, xyxy, (40, 60)))
    return Detections(xyxy=xyxy, mask=mask)


def _blur_and_pixelate(kernel_size: int, pixel_size: int, **kwargs: Any) -> list[Any]:
    """Return the blur and pixelate annotator factories as parametrize cases."""
    return [
        pytest.param(
            partial(BlurAnnotator, kernel_size=kernel_size, **kwargs), id="blur"
        ),
        pytest.param(
            partial(PixelateAnnotator, pixel_size=pixel_size, **kwargs), id="pixelate"
        ),
    ]


_MASKED_ANNOTATORS = [
    *_blur_and_pixelate(kernel_size=5, pixel_size=6, use_mask=True),
    pytest.param(
        partial(BlurAnnotator, kernel_size=4, use_mask=True), id="blur-even-kernel"
    ),
]


class TestMaskedBlurAndPixelate:
    """`use_mask=True` on the blur and pixelate annotators.

    See :class:`~supervision.annotators.core.BlurAnnotator` and
    :class:`~supervision.annotators.core.PixelateAnnotator`.
    """

    @pytest.fixture
    def noise_scene(self) -> npt.NDArray[np.uint8]:
        """Return a seeded random BGR scene as large as `_masked_detections` expects."""
        return np.random.default_rng(0).integers(0, 256, (40, 60, 3), dtype=np.uint8)

    @pytest.mark.parametrize(
        ("annotator_class", "size_name"),
        [
            pytest.param(BlurAnnotator, "kernel_size", id="blur"),
            pytest.param(PixelateAnnotator, "pixel_size", id="pixelate"),
        ],
    )
    def test_size_is_required_with_use_mask(
        self, annotator_class: type[Any], size_name: str
    ) -> None:
        """A mask has no box to derive the dynamic size from."""
        with pytest.raises(ValueError, match=f"{size_name} is required"):
            annotator_class(use_mask=True)

    @pytest.mark.parametrize("annotator", _blur_and_pixelate(5, 6))
    def test_default_ignores_mask(
        self, annotator: Callable[..., Any], noise_scene: npt.NDArray[np.uint8]
    ) -> None:
        """Without `use_mask` a detection with a mask is processed by box, as before."""
        scene = noise_scene
        detections = _masked_detections()
        box_only = Detections(xyxy=detections.xyxy)

        result = annotator().annotate(scene.copy(), detections)

        np.testing.assert_array_equal(
            result, annotator().annotate(scene.copy(), box_only)
        )

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    def test_missing_mask_falls_back_to_box(
        self, annotator: Callable[..., Any], noise_scene: npt.NDArray[np.uint8]
    ) -> None:
        """Detections without a mask are processed by box."""
        scene = noise_scene
        detections = Detections(xyxy=np.array([[8, 5, 40, 30]], dtype=np.float32))
        box_annotator = type(annotator())(
            **{
                name: value
                for name, value in vars(annotator()).items()
                if name != "use_mask"
            }
        )

        result = annotator().annotate(scene.copy(), detections)

        np.testing.assert_array_equal(
            result, box_annotator.annotate(scene.copy(), detections)
        )

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    @pytest.mark.parametrize(
        "compact",
        [pytest.param(False, id="dense"), pytest.param(True, id="compact")],
    )
    @pytest.mark.parametrize(
        "scene_shape",
        [
            pytest.param((40, 60, 3), id="bgr"),
            pytest.param((40, 60, 4), id="bgra"),
            pytest.param((40, 60), id="gray"),
            pytest.param((40, 60, 1), id="gray-channel-axis"),
        ],
    )
    def test_only_mask_pixels_change_and_use_only_mask_pixels(
        self,
        annotator: Callable[..., Any],
        compact: bool,
        scene_shape: tuple[int, ...],
    ) -> None:
        """Pixels outside the mask stay and never influence the pixels inside it."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, scene_shape, dtype=np.uint8)
        detections = _masked_detections(compact)
        inside = np.asarray(detections.mask)[0]
        other_outside = scene.copy()
        other_outside[~inside] = rng.integers(
            0, 256, other_outside[~inside].shape, dtype=np.uint8
        )

        result = annotator().annotate(scene.copy(), detections)
        result_other = annotator().annotate(other_outside, detections)

        np.testing.assert_array_equal(result[~inside], scene[~inside])
        np.testing.assert_array_equal(result[inside], result_other[inside])
        assert not np.array_equal(result[inside], scene[inside])

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    def test_flat_region_keeps_its_value_next_to_bright_background(
        self, annotator: Callable[..., Any]
    ) -> None:
        """A mean of only mask pixels leaves a flat region flat, with no halo."""
        scene = np.full((40, 60, 3), 255, dtype=np.uint8)
        detections = _masked_detections()
        inside = np.asarray(detections.mask)[0]
        scene[inside] = 100

        result = annotator().annotate(scene.copy(), detections)

        np.testing.assert_array_equal(result, scene)

    @pytest.mark.parametrize(
        "annotator", _blur_and_pixelate(10_000, 10_000, use_mask=True)
    )
    def test_size_far_beyond_mask_averages_whole_mask_in_bounded_memory(
        self, annotator: Callable[..., Any], noise_scene: npt.NDArray[np.uint8]
    ) -> None:
        """A window or block larger than the mask holds the whole mask, at no extra
        cost."""
        scene = noise_scene
        detections = _masked_detections()
        inside = np.asarray(detections.mask)[0]
        expected = np.rint(scene[inside].mean(axis=0)).astype(np.uint8)

        result, peak = peak_traced_bytes(
            lambda: annotator().annotate(scene.copy(), detections)
        )

        assert peak < 5_000_000
        np.testing.assert_array_equal(
            result[inside], np.tile(expected, (inside.sum(), 1))
        )
        np.testing.assert_array_equal(result[~inside], scene[~inside])

    def test_huge_blur_on_complement_uses_image_sized_buffers(self) -> None:
        """A huge window gives the complement mean at the clamped memory cost."""
        scene = np.random.default_rng(42).integers(
            0, 256, (128, 192, 3), dtype=np.uint8
        )
        objects = Detections(xyxy=np.array([[30, 40, 100, 90]], dtype=np.float32))
        background = objects.complement(resolution_wh=(192, 128))
        outside = np.asarray(background.mask)[0]
        expected = scene.copy()
        expected[outside] = np.rint(scene[outside].mean(axis=0)).astype(np.uint8)
        clamped = BlurAnnotator(kernel_size=2 * max(scene.shape[:2]), use_mask=True)
        annotator = BlurAnnotator(kernel_size=10_000, use_mask=True)

        reference, clamped_peak = peak_traced_bytes(
            lambda: clamped.annotate(scene.copy(), background)
        )
        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene.copy(), background)
        )

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result, reference)
        # Allow tracing noise smaller than one extra copy of the scene.
        assert peak < clamped_peak + scene.nbytes
        # The fallback holds float32 pixels plus float64 filter output during the cast.
        assert peak < 20 * scene.nbytes

    @pytest.mark.parametrize(
        ("annotator", "scene", "region", "xyxy", "expected"),
        [
            pytest.param(
                partial(BlurAnnotator, kernel_size=2, use_mask=True),
                [[10, 20, 30, 40, 50]],
                [[True, True, True, False, True]],
                [0, 0, 5, 1],
                [[10, 15, 25, 40, 50]],
                id="blur-even-kernel-looks-back",
            ),
            pytest.param(
                partial(PixelateAnnotator, pixel_size=2, use_mask=True),
                [[0, 10, 30, 50]],
                [[False, True, True, True]],
                [0, 0, 4, 1],
                [[0, 10, 40, 40]],
                id="pixelate-grid-anchored-at-scene-corner",
            ),
            pytest.param(
                partial(PixelateAnnotator, pixel_size=2, use_mask=True),
                [[10, 30, 100, 200], [50, 70, 0, 255]],
                [[True, True, True, False], [True, False, True, False]],
                [0, 0, 4, 2],
                [[30, 30, 50, 200], [30, 70, 50, 255]],
                id="pixelate-block-means-mask-pixels",
            ),
            pytest.param(
                partial(BlurAnnotator, kernel_size=3, use_mask=True),
                [
                    [10, 20, 30, 40, 50],
                    [60, 70, 250, 90, 100],
                    [110, 120, 130, 140, 150],
                ],
                [
                    [True, True, True, True, False],
                    [True, True, False, True, False],
                    [True, True, True, True, False],
                ],
                [0, 0, 4, 3],
                [
                    [40, 38, 50, 53, 50],
                    [65, 69, 250, 86, 100],
                    [90, 98, 110, 120, 150],
                ],
                id="blur-window-means-mask-pixels",
            ),
        ],
    )
    def test_pinned_values_on_small_scenes(
        self,
        annotator: Callable[..., Any],
        scene: list[list[int]],
        region: list[list[bool]],
        xyxy: list[int],
        expected: list[list[int]],
    ) -> None:
        """Small scenes pin the window offset, the block grid and mask-only means."""
        pixels = np.array(scene, dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([xyxy], dtype=np.float32), mask=np.array([region])
        )

        result = annotator().annotate(pixels.copy(), detections)

        assert result.tolist() == expected

    def test_bgra_alpha_is_filtered_like_a_color_channel(self) -> None:
        """The alpha channel takes the mean of its mask pixels like the colors do."""
        scene = np.zeros((1, 3, 4), dtype=np.uint8)
        scene[0, :, 3] = [0, 100, 200]
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 1]], dtype=np.float32),
            mask=np.ones((1, 1, 3), dtype=bool),
        )

        result = BlurAnnotator(kernel_size=3, use_mask=True).annotate(
            scene.copy(), detections
        )

        assert result[0, :, 3].tolist() == [50, 100, 150]

    @pytest.mark.parametrize(
        "run",
        [
            pytest.param(run_python_source, marks=requires_opencv, id="opencv"),
            pytest.param(run_without_opencv, id="fallback"),
        ],
    )
    def test_blur_rounds_halfway_means_to_even(
        self, run: Callable[[str], CompletedProcess[str]]
    ) -> None:
        """A clipped three-by-two window keeps exact half ties in both directions."""
        completed = run(
            """
import numpy as np
import supervision as sv

scene = np.array([[3, 4, 99, 2, 3]], dtype=np.uint8)
detections = sv.Detections(
    xyxy=np.array([[0, 0, 5, 1]], dtype=np.float32),
    mask=np.array([[[True, True, False, True, True]]]),
)

result = sv.BlurAnnotator(kernel_size=3, use_mask=True).annotate(scene, detections)

np.testing.assert_array_equal(result, [[4, 4, 99, 2, 2]])
"""
        )

        assert completed.returncode == 0, completed.stderr

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    def test_adjacent_detections_share_one_mean(
        self, annotator: Callable[..., Any]
    ) -> None:
        """Adjacent single-pixel detections contribute to the same window or block."""
        scene = np.array([[10, 30, 200]], dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[0, 0, 1, 1], [1, 0, 2, 1]], dtype=np.float32),
            mask=np.array([[[True, False, False]], [[False, True, False]]]),
        )

        result = annotator().annotate(scene.copy(), detections)

        np.testing.assert_array_equal(result, [[20, 20, 200]])

    @pytest.mark.parametrize(
        "effect",
        [
            pytest.param(blur_inside_mask, id="blur"),
            pytest.param(pixelate_inside_mask, id="pixelate"),
        ],
    )
    def test_hidden_region_entries_are_background(
        self, effect: Callable[..., None]
    ) -> None:
        """A hidden true entry neither contributes to nor receives the mean."""
        scene = np.array([[10, 100, 30]], dtype=np.uint8)
        region = np.ma.array([[True, True, True]], mask=[[False, True, False]])

        effect(scene, region, 5)

        np.testing.assert_array_equal(scene, [[20, 100, 20]])

    @pytest.mark.parametrize("annotator", _blur_and_pixelate(5, 4, use_mask=True))
    def test_hidden_detection_mask_entries_are_background(
        self, annotator: Callable[..., Any]
    ) -> None:
        """Hidden foreground entries stay outside the union of detection masks."""
        scene = np.array([[10, 100, 30]], dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 1]], dtype=np.float32),
            mask=np.ma.array([[[True, True, True]]], mask=[[[False, True, False]]]),
        )

        result = annotator().annotate(scene, detections)

        np.testing.assert_array_equal(result, [[20, 100, 20]])

    @pytest.mark.parametrize("annotator", _blur_and_pixelate(5, 4))
    @pytest.mark.parametrize("include_hidden", [False, True])
    def test_masked_array_hidden_values_do_not_leak(
        self, annotator: Callable[..., Any], include_hidden: bool
    ) -> None:
        """Hidden scene values never contribute, even inside the detection."""
        scene = np.ma.masked_array(
            np.array([[10, 100, 30]], dtype=np.uint8), mask=[[False, True, False]]
        )
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 1]], dtype=np.float32),
            mask=np.array([[[True, include_hidden, True]]]),
        )

        result = annotator(use_mask=True).annotate(scene, detections)

        assert np.asarray(result).tolist() == [[20, 100, 20]]
        np.testing.assert_array_equal(
            np.ma.getmaskarray(result), [[False, True, False]]
        )

    @pytest.mark.parametrize("annotator", _blur_and_pixelate(5, 4, use_mask=True))
    def test_hidden_channels_are_excluded_individually(
        self, annotator: Callable[..., Any]
    ) -> None:
        """Visible channels at a partly hidden pixel still enter their own means."""
        pixels = np.array([[[10, 20, 30], [100, 40, 50]]], dtype=np.uint8)
        hidden = np.array([[[False, False, False], [True, False, False]]])
        scene = np.ma.array(pixels, mask=hidden.copy())
        detections = Detections(
            xyxy=np.array([[0, 0, 2, 1]]), mask=np.ones((1, 1, 2), dtype=bool)
        )

        result = annotator().annotate(scene, detections)

        np.testing.assert_array_equal(
            np.asarray(result), [[[10, 30, 40], [100, 30, 40]]]
        )
        np.testing.assert_array_equal(np.ma.getmaskarray(result), hidden)

    def test_overlapping_scene_pixels_are_rejected(self) -> None:
        """Pixels sharing memory would be rewritten through one another."""
        windows = np.lib.stride_tricks.sliding_window_view(
            np.array([0, 100, 200], dtype=np.uint8), 2
        )
        detections = Detections(
            xyxy=np.array([[0, 0, 2, 1]], dtype=np.float32),
            mask=np.array([[[True, True], [False, False]]]),
        )

        with pytest.raises(ValueError, match="overlapping"):
            BlurAnnotator(kernel_size=3, use_mask=True).annotate(windows, detections)

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    @pytest.mark.parametrize(
        "mask",
        [
            pytest.param(np.zeros((0, 40, 60), dtype=bool), id="no-detections"),
            pytest.param(np.zeros((1, 40, 60), dtype=bool), id="empty-mask"),
        ],
    )
    def test_no_mask_pixels_leaves_scene_unchanged(
        self,
        annotator: Callable[..., Any],
        mask: npt.NDArray[np.bool_],
        noise_scene: npt.NDArray[np.uint8],
    ) -> None:
        """A mask with nothing set changes no pixel."""
        scene = noise_scene
        detections = Detections(
            xyxy=np.tile(np.array([8, 5, 40, 30], dtype=np.float32), (len(mask), 1)),
            mask=mask,
        )

        result = annotator().annotate(scene.copy(), detections)

        np.testing.assert_array_equal(result, scene)

    @pytest.mark.parametrize("annotator", _MASKED_ANNOTATORS)
    @pytest.mark.parametrize("layout", ["transposed", "fortran", "pillow"])
    def test_scene_layout_matches_contiguous_array(
        self,
        annotator: Callable[..., Any],
        layout: str,
        noise_scene: npt.NDArray[np.uint8],
    ) -> None:
        """Views, Fortran-order arrays and Pillow images give the same pixels."""
        scene = noise_scene
        detections = _masked_detections()
        expected = annotator().annotate(scene.copy(), detections)

        if layout == "transposed":
            view = np.ascontiguousarray(scene.transpose(1, 0, 2)).transpose(1, 0, 2)
            result = annotator().annotate(view, detections)
        elif layout == "fortran":
            result = annotator().annotate(np.asfortranarray(scene), detections)
        else:
            result = np.asarray(
                annotator().annotate(Image.fromarray(scene[..., ::-1]), detections)
            )[..., ::-1]

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("annotator", _blur_and_pixelate(9, 8, use_mask=True))
    def test_complement_blurs_background_only(
        self, annotator: Callable[..., Any], noise_scene: npt.NDArray[np.uint8]
    ) -> None:
        """On the complement the objects stay sharp and the background changes."""
        scene = noise_scene
        detections = Detections(xyxy=np.array([[8, 5, 40, 30]], dtype=np.float32))

        result = annotator().annotate(
            scene.copy(), detections.complement(resolution_wh=(60, 40))
        )

        np.testing.assert_array_equal(result[5:30, 8:40], scene[5:30, 8:40])
        assert not np.array_equal(result[:5], scene[:5])


class TestAnnotatorsOnComplement:
    """Annotators applied to :meth:`Detections.complement`."""

    @pytest.mark.parametrize("use_mask", [False, True])
    @pytest.mark.parametrize(
        "scene_shape",
        [
            pytest.param((40, 60, 3), id="bgr"),
            pytest.param((40, 60, 4), id="bgra"),
            pytest.param((40, 60), id="gray"),
            pytest.param((40, 60, 1), id="gray-channel-axis"),
        ],
    )
    def test_mask_annotator_matches_background_overlay(
        self, scene_shape: tuple[int, ...], use_mask: bool
    ) -> None:
        """A masked fill of the complement equals the background overlay."""
        scene = np.random.default_rng(0).integers(0, 256, scene_shape, dtype=np.uint8)
        xyxy = np.array([[5, 5, 25, 30], [15, 10, 50, 35]], dtype=np.float32)
        mask = xyxy_to_mask(xyxy, (60, 40)) if use_mask else None
        detections = Detections(xyxy=xyxy, mask=mask, class_id=np.array([1, 2]))
        color = Color(r=200, g=30, b=100)
        expected = BackgroundOverlayAnnotator(color=color, opacity=0.6).annotate(
            scene.copy(), detections
        )

        result = MaskAnnotator(color=color, opacity=0.6).annotate(
            scene.copy(), detections.complement(resolution_wh=(60, 40))
        )

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("annotator_class", "painted_pixel"),
        [
            pytest.param(partial(HaloAnnotator, kernel_size=5), (5, 10), id="halo"),
            pytest.param(PolygonAnnotator, (0, 0), id="polygon"),
        ],
    )
    def test_other_mask_annotators_accept_complement(
        self,
        annotator_class: Callable[[], HaloAnnotator | PolygonAnnotator],
        painted_pixel: tuple[int, int],
    ) -> None:
        """Drawing the complement leaves the object beyond the stroke or halo intact."""
        scene = np.zeros((40, 60, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[5, 5, 25, 30]], class_id=[1])

        result = annotator_class().annotate(
            scene.copy(), detections.complement(resolution_wh=(60, 40))
        )

        np.testing.assert_array_equal(result[8:27, 8:22], scene[8:27, 8:22])
        assert result[painted_pixel].any()


def _single_run_mask(run: npt.NDArray[Any]) -> CompactMask:
    """Build a one-pixel crop without normalizing its run array.

    Example:
        ```pycon
        >>> mask = _single_run_mask(np.array([0, 1], dtype=np.int64))
        >>> mask.crop(0).tolist()
        [[True]]

        ```
    """
    return CompactMask(
        rles=[run],
        crop_shapes=np.ones((1, 2), dtype=np.int32),
        offsets=np.array([[1, 1]], dtype=np.int32),
        image_shape=(8, 10),
    )


class _IndexedRuns(list[npt.NDArray[np.int32]]):
    """Expose the stored runs only through indexed access.

    Example:
        ```pycon
        >>> runs = _IndexedRuns([np.array([0, 1], dtype=np.int32)])
        >>> runs[0].tolist(), list(runs)
        ([0, 1], [])

        ```
    """

    def __iter__(self) -> Iterator[npt.NDArray[np.int32]]:
        """Yield no runs even when indexed entries exist."""
        return iter(())


class TestBackgroundOverlayAnnotator:
    """Tests for BackgroundOverlayAnnotator class."""

    @pytest.mark.parametrize(
        "mask_factory",
        [
            pytest.param(np.asarray, id="dense"),
            pytest.param(
                lambda masks: CompactMask.from_crops(
                    crops=[masks[0, 2:6, 1:6], masks[1, 4:, 4:], masks[2, :1, :1]],
                    offsets=np.array([[1, 2], [4, 4], [0, 0]], dtype=np.int32),
                    image_shape=masks.shape[1:],
                ),
                id="compact",
            ),
        ],
    )
    def test_only_foreground_keeps_original_color_and_alpha(
        self,
        mask_factory: Callable[
            [npt.NDArray[np.bool_]], CompactMask | npt.NDArray[np.bool_]
        ],
    ) -> None:
        """Overlaps and edges keep their pixels while holes and empty masks do not."""
        scene = np.arange(9 * 12 * 4).astype(np.uint8).reshape(9, 12, 4)[:, ::-1]
        masks = np.zeros((3, 9, 12), dtype=bool)
        masks[0, 2:6, 1:6] = True
        masks[0, 3, 2] = False
        masks[1, 4:, 4:] = True
        # The boxes omit foreground pixels, including the bottom right corner.
        boxes = np.array([[1, 2, 3, 4], [4, 4, 8, 7], [0, 0, 1, 1]], dtype=float)
        detections = Detections(xyxy=boxes, mask=mask_factory(masks))
        expected = np.full_like(scene, (0, 0, 0, 255))
        foreground = masks.any(axis=0)
        expected[foreground] = scene[foreground]
        annotator = BackgroundOverlayAnnotator(opacity=1.0)

        result = annotator.annotate(scene, detections)

        assert result is scene
        np.testing.assert_array_equal(scene, expected)

    @pytest.mark.parametrize(
        ("make_scene", "make_mask", "expected_calls"),
        [
            pytest.param(
                lambda: np.zeros((8, 10, 3), np.uint8),
                lambda m: CompactMask.from_dense(
                    m, np.array([[1, 1, 2, 2]]), (np.int64(8), np.int64(10))
                ),
                1,
                id="int64-dimensions",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), np.uint8),
                lambda _: _single_run_mask(np.ma.array([0, 1], dtype=np.int32)),
                0,
                id="run-subclass",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 4), dtype=np.float32),
                np.asarray,
                0,
                id="float32",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8), np.asarray, 1, id="bgr"
            ),
            pytest.param(
                lambda: Image.new("La", (10, 8)), np.asarray, 0, id="grayscale-alpha"
            ),
            pytest.param(
                lambda: np.ma.zeros((8, 10, 3), dtype=np.uint8),
                np.asarray,
                0,
                id="subclass",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                np.ma.asarray,
                0,
                id="mask-subclass",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda masks: masks[:, :-1],
                0,
                id="different-mask-height",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: CompactMask(
                    rles=[np.array([0, 4], dtype=np.int32)],
                    crop_shapes=np.empty((0, 2), dtype=np.int32),
                    offsets=np.array([[1, 1]], dtype=np.int32),
                    image_shape=(8, 10),
                ),
                0,
                id="missing-crop-shape",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: CompactMask(
                    rles=[np.array([0, 4], dtype=np.int32)],
                    crop_shapes=np.array([[2, 2]], dtype=np.int32),
                    offsets=np.array([[1, 1]], dtype=np.int64),
                    image_shape=(8, 10),
                ),
                0,
                id="non-int32-offsets",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: CompactMask(
                    rles=[np.array([0, 1], dtype=np.int32)] * 2,
                    crop_shapes=np.ones((2, 2), dtype=np.int32).view(np.matrix),
                    offsets=np.array([[1, 1], [4, 4]], dtype=np.int32),
                    image_shape=(8, 10),
                ),
                0,
                id="matrix-crop-shapes",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: CompactMask(
                    rles=_IndexedRuns([np.array([0, 1], dtype=np.int32)] * 2),
                    crop_shapes=np.ones((2, 2), dtype=np.int32),
                    offsets=np.array([[1, 1], [4, 4]], dtype=np.int32),
                    image_shape=(8, 10),
                ),
                0,
                id="indexed-runs",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: _single_run_mask(np.array(1, dtype=np.int32)),
                0,
                id="scalar-runs",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: _single_run_mask(np.array([[0], [1]], dtype=np.int32)),
                0,
                id="column-runs",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: _single_run_mask(np.array([0, 1], dtype=float)),
                0,
                id="float-runs",
            ),
            pytest.param(
                lambda: np.zeros((8, 10, 3), dtype=np.uint8),
                lambda _: _single_run_mask(np.array([0, 1], dtype=np.int64)),
                0,
                id="int64-runs",
            ),
        ],
    )
    def test_only_eligible_scenes_get_bounded_restoration(
        self,
        make_scene: Callable[[], npt.NDArray[np.uint8 | np.float32] | Image.Image],
        make_mask: Callable[
            [npt.NDArray[np.bool_]], CompactMask | npt.NDArray[np.bool_]
        ],
        expected_calls: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Only ordinary color scenes with compatible masks use bounded restoration."""
        scene = make_scene()
        masks = np.zeros((1, 8, 10), dtype=bool)
        masks[0, 1:3, 1:3] = True
        mask = make_mask(masks)
        detections = Detections(xyxy=np.tile([1, 1, 3, 3], (len(mask), 1)), mask=mask)
        restore = Mock(wraps=annotators_core._restore_mask_crops)
        monkeypatch.setattr(annotators_core, "_restore_mask_crops", restore)
        annotator = BackgroundOverlayAnnotator(color=Color.WHITE, opacity=1.0)

        def annotate(
            image: npt.NDArray[np.uint8 | np.float32] | Image.Image,
        ) -> tuple[type[Exception], str] | None:
            """Capture dense indexing errors and check successful in-place results."""
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    result = annotator.annotate(image, detections)
                except (IndexError, TypeError, ValueError) as error:
                    return type(error), str(error)
            assert result is image
            assert np.all(np.asarray(result)[1, 1] == 0)
            assert np.all(np.asarray(result)[0, 0] == 255)
            return None

        reference = make_scene()
        with patch.object(annotators_core, "_restores_mask_crops", return_value=False):
            expected_error = annotate(reference)

        error = annotate(scene)

        assert restore.call_count == expected_calls
        assert error == expected_error
        np.testing.assert_array_equal(np.asarray(scene), np.asarray(reference))

    def test_invalid_runs_raise_before_changing_scene(self) -> None:
        """A negative run still fails even when the mask has no foreground."""
        scene = np.full((8, 10, 3), 100, dtype=np.uint8)
        masks = CompactMask(
            rles=[np.array([2, -1, 2], dtype=np.int32)],
            crop_shapes=np.array([[2, 2]], dtype=np.int32),
            offsets=np.array([[1, 1]], dtype=np.int32),
            image_shape=scene.shape[:2],
        )
        detections = Detections(xyxy=np.array([[1, 1, 3, 3]]), mask=masks)
        annotator = BackgroundOverlayAnnotator()

        with pytest.raises(ValueError, match="negative"):
            annotator.annotate(scene, detections)

        assert np.all(scene == 100)

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((8.0, 10), id="float-height"),
            pytest.param((np.float64(8), 10), id="numpy-height"),
            pytest.param((8, 10.0), id="float-width"),
            pytest.param((True, 10), id="bool-height"),
        ],
    )
    def test_invalid_dimensions_still_raise(self, shape: tuple[Any, Any]) -> None:
        """Dimensions equal to the scene size must still be valid array indices."""
        scene = np.zeros((int(shape[0]), int(shape[1]), 3), np.uint8)
        boxes = np.array([[0, 0, 1, 0]])
        masks = CompactMask.from_dense(
            np.ones((1, *scene.shape[:2]), bool), boxes, shape
        )
        detections = Detections(xyxy=boxes, mask=masks)
        annotator = BackgroundOverlayAnnotator()

        with (
            patch.object(annotators_core, "_restore_mask_crops") as restore,
            pytest.raises(TypeError),
        ):
            annotator.annotate(scene, detections)

        restore.assert_not_called()
        assert not scene.any()

    @pytest.mark.parametrize(
        ("x", "y"),
        [
            pytest.param(-1, 2, id="negative-origin"),
            pytest.param(8, 2, id="one-pixel-past-right"),
            pytest.param(10, 2, id="fully-outside"),
            pytest.param(5, 6, id="one-pixel-past-bottom"),
            pytest.param(2**31 - 1, 2, id="reversed-after-int32-overflow"),
        ],
    )
    def test_invalid_crop_raises_before_changing_scene(self, x: int, y: int) -> None:
        """A second crop outside either edge fails before copy-back."""
        scene = np.full((8, 10, 3), 100, dtype=np.uint8)
        masks = CompactMask.from_crops(
            crops=[np.ones((3, 3), dtype=bool)] * 2,
            offsets=np.array([[0, 0], [5, 2]], dtype=np.int32),
            image_shape=scene.shape[:2],
        )
        masks.offsets[1] = (x, y)
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 3], [x, y, x + 3, y + 3]]), mask=masks
        )
        annotator = BackgroundOverlayAnnotator()

        restore = Mock(wraps=annotators_core._restore_mask_crops)
        with (
            patch.object(annotators_core, "_restore_mask_crops", restore),
            pytest.raises(ValueError, match="broadcast"),
        ):
            annotator.annotate(scene, detections)

        restore.assert_not_called()
        assert np.all(scene == 100)

    def test_distant_masks_keep_the_same_pixels_with_less_memory(self) -> None:
        """Small compact masks match whole-frame restoration at lower peak memory."""
        scene = np.full((480, 800, 3), 100, dtype=np.uint8)
        masks = CompactMask.from_crops(
            crops=[np.ones((20, 30), dtype=bool)] * 2,
            offsets=np.array([[0, 0], [770, 460]], dtype=np.int32),
            image_shape=scene.shape[:2],
        )
        detections = Detections(xyxy=masks.bbox_xyxy, mask=masks)
        annotator = BackgroundOverlayAnnotator()

        def whole_frame() -> npt.NDArray[np.uint8]:
            """Restore each mask on a full copy of the same tinted frame."""
            source: npt.NDArray[np.uint8] = scene.copy()
            overlay = np.zeros_like(source)
            cv2.addWeighted(source, 0.5, overlay, 0.5, 0, dst=overlay)
            for mask in masks:
                overlay[mask] = source[mask]
            np.copyto(source, overlay)
            return source

        # Warm both paths before tracing the NumPy backend's cached blend.
        whole_frame()
        annotator.annotate(scene=scene.copy(), detections=detections)
        expected, reference_peak = peak_traced_bytes(whole_frame)

        result, peak = peak_traced_bytes(
            lambda: annotator.annotate(scene=scene.copy(), detections=detections)
        )

        np.testing.assert_array_equal(result, expected)
        assert result[0, 0].tolist() == [100, 100, 100]
        assert result[240, 400].tolist() == [50, 50, 50]
        # Save at least one full boolean mask, independent of object overhead.
        assert peak + scene.shape[0] * scene.shape[1] < reference_peak

    def test_background_overlay_without_detections_dims_whole_scene(self) -> None:
        """Without detections, the default overlay dims every pixel."""
        scene = np.full((100, 100, 3), 100, dtype=np.uint8)
        annotator = BackgroundOverlayAnnotator()
        detections = Detections.empty()

        result = annotator.annotate(scene.copy(), detections)

        assert (result == 50).all()

    def test_blends_higher_rank_single_channel_scene_without_opencv(self) -> None:
        """Preserve the fallback's blue-channel blend for higher-rank scenes."""
        completed = run_without_opencv(
            """
import numpy as np
import supervision as sv

scene = np.full((2, 2, 1, 1), 20, dtype=np.uint8)
annotator = sv.BackgroundOverlayAnnotator(color=sv.Color(r=5, g=30, b=100), opacity=0.5)

result = annotator.annotate(scene, sv.Detections.empty())

assert result is scene
np.testing.assert_array_equal(result, np.full((2, 2, 1, 1), 60, dtype=np.uint8))
"""
        )

        assert completed.returncode == 0, completed.stderr

    def test_annotate_with_single_detection(self) -> None:
        """Test that annotate method correctly draws background overlay."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        detections = _create_detections(xyxy=[[10, 10, 90, 90]])
        annotator = BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5)
        result = annotator.annotate(scene=image.copy(), detections=detections)
        assert not np.array_equal(image, result)

    @pytest.mark.parametrize(
        ("xyxy", "inside_xy", "outside_xy"),
        [
            pytest.param([-5, 20, 40, 60], (20, 30), (60, 80), id="crosses-left-edge"),
            pytest.param([20, -5, 60, 40], (30, 20), (80, 60), id="crosses-top-edge"),
            pytest.param(
                [-10, -10, 40, 40], (20, 20), (70, 70), id="crosses-both-edges"
            ),
        ],
    )
    def test_annotate_preserves_detection_crossing_scene_border(
        self, xyxy: list[int], inside_xy: tuple[int, int], outside_xy: tuple[int, int]
    ) -> None:
        """The visible part of a box crossing the border keeps original pixels."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        detections = _create_detections(xyxy=[xyxy])
        annotator = BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5)

        result = annotator.annotate(scene=image.copy(), detections=detections)

        x_in, y_in = inside_xy
        x_out, y_out = outside_xy
        assert np.array_equal(result[y_in, x_in], np.array([200, 200, 200]))
        assert np.array_equal(result[y_out, x_out], np.array([100, 100, 100]))

    def test_annotate_fully_out_negative_box_does_not_corrupt(self) -> None:
        """Both-negative OOB box must not restore an in-bounds region via wrap-
        around."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        detections = _create_detections(xyxy=[[-30, -30, -5, -5]])
        annotator = BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5)

        result = annotator.annotate(scene=image.copy(), detections=detections)

        assert np.array_equal(result[80, 80], np.array([100, 100, 100]))

    def test_annotate_force_box_preserves_detection_crossing_scene_border(self) -> None:
        """force_box with a border-crossing box keeps the visible detection region."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        mask = np.zeros((100, 100), dtype=bool)
        mask[20:60, 0:40] = True
        detections = _create_detections(xyxy=[[-5, 20, 40, 60]], mask=[mask])
        annotator = BackgroundOverlayAnnotator(
            color=Color.BLACK, opacity=0.5, force_box=True
        )

        result = annotator.annotate(scene=image.copy(), detections=detections)

        assert np.array_equal(result[30, 20], np.array([200, 200, 200]))
        assert np.array_equal(result[80, 60], np.array([100, 100, 100]))

    def test_annotate_with_fully_out_of_bounds_detection(self) -> None:
        """A box fully outside the scene leaves the whole scene tinted."""
        image = np.full((100, 100, 3), 200, dtype=np.uint8)
        detections = _create_detections(xyxy=[[150, 150, 200, 200]])
        annotator = BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5)

        result = annotator.annotate(scene=image.copy(), detections=detections)

        assert np.all(result == 100)

    def test_annotate_uint8_mask_matches_bool_mask(self) -> None:
        """Test that uint8 and bool masks produce identical overlays."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        mask = np.zeros((100, 100), dtype=bool)
        mask[10:90, 10:90] = True

        detections_bool = _create_detections(xyxy=[[10, 10, 90, 90]], mask=[mask])
        detections_uint8 = _create_detections(xyxy=[[10, 10, 90, 90]], mask=[mask])
        assert isinstance(detections_uint8.mask, np.ndarray)
        detections_uint8.mask = detections_uint8.mask.astype(np.uint8)

        annotator = BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5)
        result_bool = annotator.annotate(scene=image.copy(), detections=detections_bool)
        result_uint8 = annotator.annotate(
            scene=image.copy(), detections=detections_uint8
        )
        assert np.array_equal(result_bool, result_uint8)

    @pytest.mark.parametrize("use_mask", [False, True])
    @pytest.mark.parametrize("channel_axis", [False, True])
    def test_grayscale_matches_color_scene(
        self, use_mask: bool, channel_axis: bool
    ) -> None:
        """A grayscale scene is annotated like the first channel of its BGR copy."""
        gray = np.arange(30 * 40, dtype=np.uint8).reshape(30, 40)
        scene = gray[..., None].copy() if channel_axis else gray.copy()
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        mask = np.zeros((30, 40), dtype=bool)
        mask[8:20, 10:26] = True
        detections = _create_detections(
            xyxy=[[10, 8, 26, 20]], mask=[mask] if use_mask else None
        )
        annotator = BackgroundOverlayAnnotator(
            color=Color(r=10, g=20, b=200), opacity=0.5
        )
        expected = annotator.annotate(scene=color_scene, detections=detections)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result is scene
        assert result.shape == scene.shape
        np.testing.assert_array_equal(result.reshape(30, 40), expected[..., 0])
        assert not np.array_equal(result.reshape(30, 40), gray)

    def test_grayscale_pillow_image(self) -> None:
        """A Pillow grayscale image is annotated and returned as one."""
        image = Image.new("L", (40, 30), color=200)
        detections = _create_detections(xyxy=[[10, 8, 26, 20]])
        annotator = BackgroundOverlayAnnotator(
            color=Color(r=10, g=20, b=0), opacity=0.5
        )

        result = annotator.annotate(scene=image, detections=detections)

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.getpixel((18, 12)) == 200
        assert result.getpixel((2, 2)) == 100


class TestComparisonAnnotator:
    """Tests for ComparisonAnnotator class."""

    def test_annotate_with_no_detections(self, test_image: np.ndarray) -> None:
        """Test that annotate method returns unmodified image when no detections."""
        detections1 = Detections.empty()
        detections2 = Detections.empty()
        annotator = ComparisonAnnotator()
        result = annotator.annotate(
            scene=test_image.copy(), detections_1=detections1, detections_2=detections2
        )
        assert np.array_equal(test_image, result)

    def test_annotate_draws_legend_with_no_detections(self) -> None:
        """The legend is drawn as usual when neither set has a detection."""
        scene = np.zeros((200, 400, 3), dtype=np.uint8)
        annotator = ComparisonAnnotator(label_1="first", label_2="second")
        corner_detection = _create_detections(xyxy=[[380, 180, 390, 190]])
        expected = annotator.annotate(
            scene=scene.copy(),
            detections_1=corner_detection,
            detections_2=Detections.empty(),
        )

        result = annotator.annotate(
            scene=scene.copy(),
            detections_1=Detections.empty(),
            detections_2=Detections.empty(),
        )

        assert np.any(expected[:150] != 0)
        assert np.array_equal(result[:150], expected[:150])

    def test_annotate_with_single_detection_each(self) -> None:
        """Test that annotate method correctly compares two detections."""
        image = np.ones((100, 100, 3), dtype=np.uint8) * 255
        detections1 = _create_detections(xyxy=[[10, 10, 50, 50]])
        detections2 = _create_detections(xyxy=[[30, 30, 70, 70]])
        annotator = ComparisonAnnotator()
        result = annotator.annotate(
            scene=image.copy(), detections_1=detections1, detections_2=detections2
        )
        assert not np.array_equal(image, result)

    def test_annotate_with_overlapping_dense_masks(self) -> None:
        """Dense mask overlap receives the configured overlap color."""
        scene = np.zeros((6, 6, 3), dtype=np.uint8)
        masks_1 = np.zeros((1, 6, 6), dtype=bool)
        masks_2 = np.zeros((1, 6, 6), dtype=bool)
        masks_1[0, 1:4, 1:4] = True
        masks_2[0, 2:5, 2:5] = True
        detections_1 = Detections(
            xyxy=np.array([[1, 1, 3, 3]], dtype=np.float32), mask=masks_1
        )
        detections_2 = Detections(
            xyxy=np.array([[2, 2, 4, 4]], dtype=np.float32), mask=masks_2
        )
        annotator = ComparisonAnnotator(opacity=1.0)

        result = annotator.annotate(
            scene=scene.copy(), detections_1=detections_1, detections_2=detections_2
        )

        expected = scene.copy()
        expected[1:4, 1:4] = annotator.color_1.as_bgr()
        expected[2:5, 2:5] = annotator.color_2.as_bgr()
        expected[2:4, 2:4] = annotator.color_overlap.as_bgr()
        np.testing.assert_array_equal(result, expected)

    def test_annotate_with_disjoint_dense_masks(self) -> None:
        """Disjoint dense masks retain their respective colors."""
        scene = np.zeros((6, 6, 3), dtype=np.uint8)
        masks_1 = np.zeros((1, 6, 6), dtype=bool)
        masks_2 = np.zeros((1, 6, 6), dtype=bool)
        masks_1[0, 1:3, 1:3] = True
        masks_2[0, 3:5, 3:5] = True
        detections_1 = Detections(
            xyxy=np.array([[1, 1, 2, 2]], dtype=np.float32), mask=masks_1
        )
        detections_2 = Detections(
            xyxy=np.array([[3, 3, 4, 4]], dtype=np.float32), mask=masks_2
        )
        annotator = ComparisonAnnotator(opacity=1.0)

        result = annotator.annotate(
            scene=scene.copy(), detections_1=detections_1, detections_2=detections_2
        )

        expected = scene.copy()
        expected[1:3, 1:3] = annotator.color_1.as_bgr()
        expected[3:5, 3:5] = annotator.color_2.as_bgr()
        np.testing.assert_array_equal(result, expected)

    def test_annotate_with_multiple_dense_masks_in_one_detection_set(self) -> None:
        """Union separated dense masks before coloring the first detection set."""
        scene = np.zeros((6, 6, 3), dtype=np.uint8)
        masks_1 = np.zeros((2, 6, 6), dtype=bool)
        masks_1[0, 1:3, 1:3] = True
        masks_1[1, 3:5, 3:5] = True
        detections_1 = Detections(
            xyxy=np.array([[1, 1, 2, 2], [3, 3, 4, 4]], dtype=np.float32),
            mask=masks_1,
        )
        annotator = ComparisonAnnotator(opacity=1.0)

        result = annotator.annotate(
            scene=scene.copy(),
            detections_1=detections_1,
            detections_2=Detections.empty(),
        )

        expected = scene.copy()
        expected[1:3, 1:3] = annotator.color_1.as_bgr()
        expected[3:5, 3:5] = annotator.color_1.as_bgr()
        np.testing.assert_array_equal(result, expected)

    def test_annotate_with_compact_masks_avoids_full_stack_materialization(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CompactMask comparison matches dense output without calling to_dense."""
        scene = np.zeros((6, 6, 3), dtype=np.uint8)
        masks_1 = np.zeros((2, 6, 6), dtype=bool)
        masks_2 = np.zeros((1, 6, 6), dtype=bool)
        masks_1[0, 0, 0:3] = True
        masks_1[0, 2, 0] = True
        masks_1[1, 3, 3:5] = True
        masks_1[1, 4, 3] = True
        masks_2[0, 2, 2:5] = True
        masks_2[0, 4, 2] = True
        xyxy_1 = np.array([[0, 0, 2, 2], [3, 3, 4, 4]], dtype=np.float32)
        xyxy_2 = np.array([[2, 2, 4, 4]], dtype=np.float32)
        dense_1 = Detections(xyxy=xyxy_1, mask=masks_1)
        dense_2 = Detections(xyxy=xyxy_2, mask=masks_2)
        compact_1 = Detections(
            xyxy=xyxy_1,
            mask=CompactMask.from_dense(masks_1, xyxy_1, scene.shape[:2]),
        )
        compact_2 = Detections(
            xyxy=xyxy_2,
            mask=CompactMask.from_dense(masks_2, xyxy_2, scene.shape[:2]),
        )
        annotator = ComparisonAnnotator(opacity=1.0)
        expected = annotator.annotate(
            scene=scene.copy(), detections_1=dense_1, detections_2=dense_2
        )

        def fail_to_dense(self: CompactMask) -> npt.NDArray[np.bool_]:
            """Fail if comparison annotation materializes compact masks."""
            raise AssertionError(
                "ComparisonAnnotator must not call CompactMask.to_dense"
            )

        monkeypatch.setattr(CompactMask, "to_dense", fail_to_dense)
        result = annotator.annotate(
            scene=scene.copy(), detections_1=compact_1, detections_2=compact_2
        )

        np.testing.assert_array_equal(result, expected)


class TestSingleChannelComparisonAnnotator:
    """Verify ComparisonAnnotator on grayscale scenes."""

    @staticmethod
    def _detection_pair(geometry: str) -> tuple[Detections, Detections]:
        """Return two overlapping detections inside a 30x40 scene."""
        detection_pair = []
        for xyxy in ([[4, 3, 20, 18]], [[12, 10, 34, 26]]):
            boxes = np.array(xyxy, dtype=np.float32)
            detections = Detections(xyxy=boxes, class_id=np.array([0]))
            if geometry == "mask":
                detections.mask = xyxy_to_mask(boxes, resolution_wh=(40, 30))
            elif geometry == "oriented_box":
                detections.data[ORIENTED_BOX_COORDINATES] = xyxy_to_polygons(boxes)
            detection_pair.append(detections)
        return detection_pair[0], detection_pair[1]

    @pytest.mark.parametrize("geometry", ["box", "mask", "oriented_box"])
    @pytest.mark.parametrize("channel_axis", [False, True])
    def test_grayscale_matches_color_scene(
        self, geometry: str, channel_axis: bool
    ) -> None:
        """A grayscale scene is annotated like the first channel of its BGR copy."""
        gray = np.arange(30 * 40, dtype=np.uint8).reshape(30, 40)
        scene = gray[..., None].copy() if channel_axis else gray.copy()
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        detections_1, detections_2 = self._detection_pair(geometry)
        annotator = ComparisonAnnotator(
            color_1=Color(r=10, g=20, b=60),
            color_2=Color(r=10, g=20, b=120),
            color_overlap=Color(r=10, g=20, b=240),
        )
        expected = annotator.annotate(
            scene=color_scene, detections_1=detections_1, detections_2=detections_2
        )

        result = annotator.annotate(
            scene=scene, detections_1=detections_1, detections_2=detections_2
        )

        assert result is scene
        assert result.shape == scene.shape
        np.testing.assert_array_equal(result.reshape(30, 40), expected[..., 0])
        assert not np.array_equal(result.reshape(30, 40), gray)

    def test_grayscale_draws_labels(self) -> None:
        """Legend labels on a grayscale scene match the first BGR channel."""
        gray = np.full((60, 160), 90, dtype=np.uint8)
        color_scene = np.repeat(gray[..., None], 3, axis=2)
        detections_1, detections_2 = self._detection_pair("box")
        annotator = ComparisonAnnotator(
            label_1="model", label_2="truth", label_overlap="both", label_scale=0.4
        )
        expected = annotator.annotate(
            scene=color_scene, detections_1=detections_1, detections_2=detections_2
        )

        result = annotator.annotate(
            scene=gray.copy(), detections_1=detections_1, detections_2=detections_2
        )

        np.testing.assert_array_equal(result, expected[..., 0])

    def test_grayscale_pillow_image(self) -> None:
        """A Pillow grayscale image is annotated and returned as one."""
        image = Image.new("L", (40, 30), color=200)
        detections_1, detections_2 = self._detection_pair("box")
        annotator = ComparisonAnnotator(color_1=Color(r=0, g=0, b=0), opacity=1.0)

        result = annotator.annotate(
            scene=image, detections_1=detections_1, detections_2=detections_2
        )

        assert isinstance(result, Image.Image)
        assert result.mode == "L"
        assert result.getpixel((6, 5)) == 0
        assert result.getpixel((38, 28)) == 200
