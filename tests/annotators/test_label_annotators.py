"""Tests for `LabelAnnotator` and `RichLabelAnnotator`."""

import copy
import importlib
import pickle
import sys
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont, features

import supervision.annotators.core as annotators_core
from supervision import _cv2 as cv2
from supervision._cv2 import _text
from supervision.annotators.core import (
    LabelAnnotator,
    RichLabelAnnotator,
)
from supervision.annotators.utils import ColorLookup
from supervision.detection.core import Detections
from supervision.detection.shapes.boxes import spread_out_boxes
from supervision.draw.color import Color, ColorPalette
from supervision.geometry.core import Position
from tests.helpers import (
    _create_detections,
    assert_image_mostly_same,
    peak_traced_bytes,
)


def _transparent_palette_scene(mode: str) -> Image.Image:
    """Create a transparent black palette scene in the requested mode."""
    scene = Image.new("P", (100, 100), 0)
    scene.putpalette([0, 0, 0, 255, 255, 255])
    if mode == "P":
        scene.info["transparency"] = 0
        return scene
    return Image.merge("PA", (scene, Image.new("L", scene.size, 0)))


class TestLabelAnnotator:
    """Tests for LabelAnnotator class."""

    def test_annotate_reuses_repeated_lines(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rasterize each distinct label once in a fallback annotation call."""
        scene = np.zeros((100, 260, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[5, 50, 55, 90], [90, 50, 140, 90], [175, 50, 225, 90]]),
            class_id=np.array([0, 1, 2]),
        )
        monkeypatch.setattr(cv2, "getTextSize", _text._get_text_size)
        monkeypatch.setattr(cv2, "putText", _text._put_text)
        annotator = LabelAnnotator()

        with patch.object(_text, "_render_line", wraps=_text._render_line) as render:
            annotator.annotate(scene, detections, labels=["cat", "dog", "cat"])

        assert [call.args[0] for call in render.call_args_list] == ["cat", "dog"]

    @pytest.mark.parametrize(
        ("x_max", "border_radius"),
        [
            pytest.param(90, 0, id="radius-zero"),
            # A negative radius previously raised cv2.error: radius >= 0 in function
            # 'circle'; fast path now silently draws square corners instead.
            pytest.param(90, -3, id="radius-negative"),
            # 1px-wide box: min(10, 1 // 2) = min(10, 0) = 0, so the fast path fires
            # even though the caller passed a positive radius.
            pytest.param(11, 10, id="radius-clamped-to-zero-by-narrow-box"),
        ],
    )
    def test_draw_rounded_rectangle_square_matches_plain_rectangle(
        self, x_max: int, border_radius: int
    ) -> None:
        """Radius that is or clamps to non-positive fills plain rectangle pixels."""
        scene = np.full((100, 120, 3), 9, dtype=np.uint8)

        result = LabelAnnotator.draw_rounded_rectangle(
            scene=scene.copy(),
            xyxy=(10, 20, x_max, 70),
            color=(0, 0, 255),
            border_radius=border_radius,
        )

        expected = scene.copy()
        expected[20:71, 10 : x_max + 1] = (0, 0, 255)
        assert np.array_equal(result, expected)

    def test_annotate_with_no_detections(self, test_image: np.ndarray) -> None:
        """Test that annotate method returns unmodified image when no detections."""
        detections = Detections.empty()
        annotator = LabelAnnotator()
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert np.array_equal(test_image, result)

    def test_annotate_with_single_detection(self, test_image: np.ndarray) -> None:
        """Test that annotate method correctly draws a label."""
        detections = _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0])
        annotator = LabelAnnotator(color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(
            scene=test_image.copy(), detections=detections, labels=["test"]
        )
        assert_image_mostly_same(test_image, result, similarity_threshold=0.93)

    def test_smart_position_spreads_boxes_once(
        self, monkeypatch: pytest.MonkeyPatch, test_image: np.ndarray
    ) -> None:
        """smart_position should spread labels once per annotate call."""
        calls = 0
        original_spread_out_boxes = spread_out_boxes

        def counting_spread_out_boxes(boxes: np.ndarray, **kwargs: Any) -> np.ndarray:
            """Count label-placement calls while retaining the original behavior."""
            nonlocal calls
            calls += 1
            return original_spread_out_boxes(boxes, **kwargs)

        monkeypatch.setattr(
            annotators_core, "spread_out_boxes", counting_spread_out_boxes
        )

        detections = _create_detections(
            xyxy=[[10, 10, 90, 90], [15, 15, 85, 85]], class_id=[0, 1]
        )
        annotator = LabelAnnotator(color_lookup=ColorLookup.INDEX, smart_position=True)

        annotator.annotate(
            scene=test_image.copy(), detections=detections, labels=["one", "two"]
        )

        assert calls == 1

    @pytest.mark.parametrize(
        "label",
        [
            pytest.param("car\n\n0.95", id="blank-middle-line"),
            pytest.param("car\n\n\n0.95", id="two-blank-lines"),
            pytest.param("\ncar", id="blank-first-line"),
        ],
    )
    def test_background_covers_label_with_blank_line(self, label: str) -> None:
        """Label text with a blank line is drawn inside its background box."""
        scene = np.zeros((200, 200, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 100, 120, 140]], class_id=[0])
        annotator = LabelAnnotator(
            color=Color.BLUE, text_color=Color.WHITE, text_padding=10
        )

        result = annotator.annotate(scene=scene, detections=detections, labels=[label])

        background_rows = np.where(
            np.all(result == Color.BLUE.as_bgr(), axis=-1).any(axis=1)
        )[0]
        text_rows = np.where((result[..., 2] > 128).any(axis=1))[0]
        assert np.min(background_rows) < np.min(text_rows)
        assert np.max(text_rows) < np.max(background_rows)

    @pytest.mark.parametrize("annotator_class", [LabelAnnotator, RichLabelAnnotator])
    @pytest.mark.parametrize("max_line_length", [None, 80])
    def test_trailing_newline_adds_no_blank_line_to_background(
        self,
        annotator_class: type[LabelAnnotator | RichLabelAnnotator],
        max_line_length: int | None,
    ) -> None:
        """A label ending in a newline is drawn like the same label without it."""
        scene = np.zeros((200, 200, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 100, 120, 140]], class_id=[0])
        annotator = annotator_class(max_line_length=max_line_length)

        expected = annotator.annotate(
            scene=scene.copy(), detections=detections, labels=["car"]
        )
        result = annotator.annotate(
            scene=scene.copy(), detections=detections, labels=["car\n"]
        )

        assert np.array_equal(result, expected)

    @pytest.mark.parametrize("annotator_class", [LabelAnnotator, RichLabelAnnotator])
    def test_integer_zero_label_is_drawn_like_its_text(
        self, annotator_class: type[LabelAnnotator | RichLabelAnnotator]
    ) -> None:
        """Integer label `0` is drawn the same as the string label `"0"`."""
        scene = np.zeros((80, 100, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[10, 40, 90, 70]], class_id=[0])
        annotator = annotator_class()

        result = annotator.annotate(
            scene=scene.copy(), detections=detections, labels=cast(list[str], [0])
        )

        expected = annotator.annotate(
            scene=scene.copy(), detections=detections, labels=["0"]
        )
        assert np.array_equal(result, expected)


class TestBgraLabelText:
    """Verify text that `LabelAnnotator` composites on BGRA images."""

    @pytest.mark.parametrize(
        "origin",
        [
            pytest.param((30, 40), id="inside"),
            pytest.param((-12, 8), id="top-left-edge"),
            pytest.param((100, 82), id="bottom-right-edge"),
            pytest.param((300, 40), id="outside-right"),
            pytest.param((30, 300), id="outside-below"),
        ],
    )
    @pytest.mark.parametrize("offset", [(0, 0), (40, 20)])
    @pytest.mark.parametrize(("scale", "thickness"), [(0.3, 1), (1.2, 4)])
    def test_bounded_text_matches_whole_image(
        self,
        origin: tuple[int, int],
        offset: tuple[int, int],
        scale: float,
        thickness: int,
    ) -> None:
        """Text drawn through a buffer of its own size has the same pixels."""
        line = "gjpqy|_ Wm"
        annotator = LabelAnnotator(text_scale=scale, text_thickness=thickness)
        image = np.random.default_rng(0).integers(0, 256, (80, 120, 4), dtype=np.uint8)
        expected = image.copy()
        annotator._draw_text_line(line, origin, Color.RED, expected, offset)
        (width, height), baseline = cv2.getTextSize(
            line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness
        )
        x, y = origin
        extent = ((x, x + width), (y - height, y), height + baseline + thickness + 2)

        annotator._draw_text_line(line, origin, Color.RED, image, offset, extent)

        np.testing.assert_array_equal(image, expected)

    def test_text_inside_the_image_is_drawn(self) -> None:
        """Text with a known extent leaves its color on the image."""
        image = np.zeros((80, 120, 4), dtype=np.uint8)

        LabelAnnotator()._draw_text_line(
            "label", (30, 40), Color.RED, image, (0, 0), ((30, 70), (25, 40), 10)
        )

        text = image[25:41, 30:70]
        drawn = text[..., 3] > 0
        # Anti-aliased glyphs reach full opacity on OpenCV 5 but not on 4.x.
        assert drawn.sum() > 50
        assert (text[drawn][:, :3] == (0, 0, 255)).all()

    @pytest.mark.parametrize(
        ("text", "scale"),
        [
            pytest.param("i" + "\u0301" * 8, 1.0, id="stacked-marks"),
            pytest.param(
                "label",
                -1.2,
                id="mirrored",
                marks=pytest.mark.skipif(
                    getattr(cv2, "_NEGATIVE_TEXT_SCALE_ABORTS", False),
                    reason="OpenCV 5.0 rejects negative text scales",
                ),
            ),
        ],
    )
    def test_text_beyond_its_reported_size_is_not_bounded(
        self, text: str, scale: float
    ) -> None:
        """Text OpenCV may draw outside its reported size gets no extent."""
        scene = np.zeros((200, 200, 4), dtype=np.uint8)
        detections = _create_detections(xyxy=[[90, 120, 140, 150]], class_id=[0])
        annotator = LabelAnnotator(text_scale=scale)
        extents = []

        def record(*args: Any, extent: Any) -> None:
            extents.append(extent)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(annotator, "_draw_text_line", record)
            annotator.annotate(scene=scene, detections=detections, labels=[text])

        assert extents == [None]

    def test_text_does_not_allocate_the_frame(self) -> None:
        """A short label on a large BGRA scene needs no buffer of the scene's size."""
        scene = np.zeros((1000, 1000, 4), dtype=np.uint8)
        detections = _create_detections(xyxy=[[500, 500, 600, 600]], class_id=[0])
        annotator = LabelAnnotator()
        annotator.annotate(scene=scene, detections=detections, labels=["person"])

        _, peak = peak_traced_bytes(
            lambda: annotator.annotate(
                scene=scene, detections=detections, labels=["person"]
            )
        )

        assert scene[..., 3].any()
        assert peak < scene.shape[0] * scene.shape[1] / 4


class TestRichLabelAnnotator:
    """Tests for RichLabelAnnotator class."""

    @pytest.mark.parametrize(
        "label",
        [
            pytest.param("مرحبا بالعالم " * 4, id="arabic"),
            pytest.param("שלום עולם " * 4, id="hebrew"),
            pytest.param(
                "Long Latin label " * 4 + "\n" + "مرحبا بالعالم " * 4, id="mixed"
            ),
        ],
    )
    def test_oversized_rtl_label_keeps_leading_text_in_frame(
        self, monkeypatch: pytest.MonkeyPatch, label: str
    ) -> None:
        """Keep the leading edge of oversized shaped text visible."""
        khatt = pytest.importorskip("khatt")
        original_draw = khatt.draw_text
        right_edges: list[float] = []

        def record_draw(image: Image.Image, xy: Any, text: str, **kwargs: Any) -> Any:
            """Record the rendered ink boundary while drawing the text."""
            options = {key: value for key, value in kwargs.items() if key != "fill"}
            right_edges.append(xy[0] + khatt.text_bbox(text, **options)[2])
            return original_draw(image, xy, text, **kwargs)

        monkeypatch.setattr(khatt, "draw_text", record_draw)
        scene = np.zeros((100, 100, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[10, 40, 20, 70]], class_id=[0])
        annotator = RichLabelAnnotator(
            font_size=24, smart_position=True, text_position=Position.TOP_LEFT
        )

        result = annotator.annotate(scene=scene, detections=detections, labels=[label])

        assert right_edges
        assert all(0 < edge <= scene.shape[1] for edge in right_edges)
        assert np.any(np.all(result == 255, axis=-1))

    @pytest.mark.parametrize(
        "duplicate",
        [
            pytest.param(copy.deepcopy, id="deepcopy"),
            pytest.param(
                lambda annotator: pickle.loads(pickle.dumps(annotator)),  # noqa: S301
                id="pickle",
            ),
        ],
    )
    def test_duplicate_draws_the_same_label(
        self,
        test_image: np.ndarray,
        duplicate: Callable[[RichLabelAnnotator], RichLabelAnnotator],
    ) -> None:
        """A copy keeps the default font, and can itself be copied."""
        detections = _create_detections(xyxy=[[10, 40, 60, 80]], class_id=[0])
        annotator = RichLabelAnnotator(font_size=17)
        expected = annotator.annotate(test_image.copy(), detections, labels=["label"])

        duplicated = duplicate(duplicate(annotator))
        result = duplicated.annotate(test_image.copy(), detections, labels=["label"])

        assert not np.array_equal(expected, test_image)
        np.testing.assert_array_equal(result, expected)

    def test_annotate_with_no_detections(self, test_image: np.ndarray) -> None:
        """Test that annotate method returns unmodified image when no detections."""
        detections = Detections.empty()
        annotator = RichLabelAnnotator()
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert np.array_equal(test_image, result)

    def test_annotate_with_single_detection(self, test_image: np.ndarray) -> None:
        """Test that annotate method correctly draws a rich label."""
        detections = _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0])
        annotator = RichLabelAnnotator(color_lookup=ColorLookup.INDEX)
        result = annotator.annotate(
            scene=test_image.copy(), detections=detections, labels=["test"]
        )
        assert_image_mostly_same(test_image, result, similarity_threshold=0.95)

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((100, 100), id="two-dimensional"),
            pytest.param((100, 100, 1), id="singleton-channel"),
        ],
    )
    def test_array_grayscale_scene_draws_blue_channel(
        self, shape: tuple[int, ...]
    ) -> None:
        """A grayscale array gets the blue channel of the background, in its shape."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        color = Color(r=10, g=20, b=200)
        scene = np.zeros(shape, dtype=np.uint8)

        result = RichLabelAnnotator(color=color).annotate(
            scene=scene, detections=detections, labels=["a"]
        )

        assert result is scene
        assert result.shape == shape
        assert 200 in result

    def test_array_bgra_scene_matches_color_scene_and_stays_opaque(self) -> None:
        """An opaque BGRA array gets the BGR labels in place and keeps its alpha."""
        bgr = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
        scene = np.dstack([bgr, np.full((100, 100), 255, dtype=np.uint8)])
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        annotator = RichLabelAnnotator()
        expected = annotator.annotate(
            scene=bgr.copy(), detections=detections, labels=["a"]
        )

        result = annotator.annotate(scene=scene, detections=detections, labels=["a"])

        assert result is scene
        assert result.shape == (100, 100, 4)
        np.testing.assert_array_equal(result[..., :3], expected)
        assert not np.array_equal(result[..., :3], bgr)
        np.testing.assert_array_equal(result[..., 3], 255)

    def test_array_bgra_scene_draws_opaque_label_on_transparent_scene(self) -> None:
        """Label pixels on a transparent BGRA array become opaque; the rest stays."""
        scene = np.zeros((100, 100, 4), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        color = Color(r=10, g=20, b=200)

        result = RichLabelAnnotator(color=color).annotate(
            scene=scene, detections=detections, labels=["a"]
        )

        drawn = result[..., 3] > 0
        assert drawn.any()
        assert not drawn.all()
        np.testing.assert_array_equal(result[..., 3][drawn], 255)
        np.testing.assert_array_equal(result[..., :3][~drawn], 0)
        assert [color.b, color.g, color.r, 255] in result.reshape(-1, 4).tolist()

    def test_array_bgra_scene_matches_bgr_scene(self) -> None:
        """A BGRA array gets the label colors of its BGR copy and keeps its alpha."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        bgr = np.full((100, 100, 3), 50, dtype=np.uint8)
        alpha = (np.arange(10000).reshape(100, 100) % 200).astype(np.uint8)
        scene = np.dstack([bgr, alpha])
        expected = RichLabelAnnotator().annotate(
            scene=bgr.copy(), detections=detections, labels=["a"]
        )

        result = RichLabelAnnotator().annotate(
            scene=scene, detections=detections, labels=["a"]
        )

        assert result is scene
        np.testing.assert_array_equal(result[..., :3], expected)
        drawn = np.any(expected != bgr, axis=2)
        assert np.any(drawn)
        np.testing.assert_array_equal(result[..., 3][~drawn], alpha[~drawn])
        assert np.all(result[..., 3][drawn] == 255)

    @pytest.mark.parametrize(
        "label",
        [".", "a", pytest.param("a\n.", id="two-lines")],
    )
    def test_unpadded_label_ink_stays_on_opaque_background(self, label: str) -> None:
        """Without padding, glyph ink lands on the opaque box, not around it."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        scene = np.zeros((100, 100, 4), dtype=np.uint8)
        annotator = RichLabelAnnotator(
            text_padding=0, font_size=20, color=Color.BLACK, text_color=Color.WHITE
        )

        result = annotator.annotate(scene=scene, detections=detections, labels=[label])

        alpha = result[..., 3]
        assert np.any(alpha == 255)
        assert np.any(result[..., :3] > 0)
        assert np.all((alpha == 0) | (alpha == 255))

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [
            pytest.param("1", 255, id="one-bit"),
            pytest.param("L", 200, id="eight-bit"),
            pytest.param("LA", (200, 255), id="eight-bit-alpha"),
            pytest.param("La", (200, 255), id="eight-bit-premultiplied-alpha"),
            pytest.param("I", 200 * 257, id="signed-32-bit"),
            pytest.param("I;16", 200 * 257, id="sixteen-bit"),
            pytest.param("F", 200.0, id="float"),
        ],
    )
    def test_pillow_grayscale_scene_draws_label_background(
        self, mode: str, expected: float | tuple[int, ...]
    ) -> None:
        """Every Pillow grayscale mode draws the background in its own value range."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        annotator = RichLabelAnnotator(
            color=Color(r=10, g=20, b=200), text_position=Position.TOP_LEFT
        )
        scene = Image.new(mode, (100, 100))

        result = annotator.annotate(scene=scene, detections=detections, labels=["a"])

        assert result is scene
        assert result.mode == mode
        assert result.getpixel((21, 39)) == expected

    @pytest.mark.parametrize("mode", ["CMYK", "YCbCr", "LAB", "HSV"])
    def test_pillow_color_space_scene_draws_label_background_as_rgb_scene(
        self, mode: str
    ) -> None:
        """A non-RGB color space gets the background of an RGB scene, converted."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        annotator = RichLabelAnnotator(
            color=Color(r=10, g=20, b=200), text_position=Position.TOP_LEFT
        )
        rgb_result = annotator.annotate(
            scene=Image.new("RGB", (100, 100)), detections=detections, labels=["a"]
        )
        expected = rgb_result.convert(mode).getpixel((21, 39))
        scene = Image.new(mode, (100, 100))

        result = annotator.annotate(scene=scene, detections=detections, labels=["a"])

        assert result.mode == mode
        assert result.getpixel((21, 39)) == expected

    @pytest.mark.parametrize("mode", ["P", "PA"])
    def test_palette_label_makes_same_color_background_opaque(self, mode: str) -> None:
        """Paint matching a transparent palette pixel still makes it opaque."""
        scene = _transparent_palette_scene(mode)
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])

        result = RichLabelAnnotator(
            color=Color.BLACK, text_position=Position.TOP_LEFT
        ).annotate(scene=scene, detections=detections, labels=["a"])

        assert result is scene
        assert result.convert("RGBA").getpixel((21, 39)) == (0, 0, 0, 255)
        assert result.convert("RGBA").getpixel((0, 0)) == (0, 0, 0, 0)

    @pytest.mark.parametrize("mode", ["P", "PA"])
    def test_full_palette_scene_draws_label_background_in_nearest_entry(
        self, mode: str
    ) -> None:
        """A palette whose every entry is in use draws the nearest opaque entry."""
        detections = _create_detections(xyxy=[[20, 40, 90, 90]], class_id=[0])
        annotator = RichLabelAnnotator(
            color=Color.BLUE, text_position=Position.TOP_LEFT
        )
        gray_indices = np.resize(np.arange(256, dtype=np.uint8), (100, 100))
        scene = Image.fromarray(gray_indices).convert(mode)

        result = annotator.annotate(scene=scene, detections=detections, labels=["a"])

        assert result is scene
        assert result.mode == mode
        assert result.convert("RGBA").getpixel((21, 39)) == (85, 85, 85, 255)

    @pytest.mark.parametrize("mode", ["P", "PA"])
    @pytest.mark.parametrize(
        ("palette_mode", "palette", "used_entries"),
        [
            pytest.param(
                "RGBA", [0, 0, 0, 255, 255, 255, 255, 128], 3, id="grow-rgba-palette"
            ),
            pytest.param("RGB", None, 1, id="reuse-unused-full-palette"),
            pytest.param(
                "RGB", None, 253, id="prioritize-background-with-one-free-slot"
            ),
        ],
    )
    def test_palette_label_allocates_exact_background_color(
        self, mode: str, palette_mode: str, palette: list[int] | None, used_entries: int
    ) -> None:
        """The dominant label color gets an opaque slot without recoloring the scene."""
        color = Color(200, 30, 60)
        detections = _create_detections(xyxy=[[20, 40, 90, 75]], class_id=[0])
        annotator = RichLabelAnnotator(
            color=color,
            text_color=Color.BLACK,
            font_size=14,
            text_position=Position.TOP_LEFT,
        )
        indices = np.resize(np.arange(used_entries, dtype=np.uint8), (80, 120))
        scene = Image.fromarray(indices).convert(mode)
        palette = palette or scene.getpalette(palette_mode)
        assert palette is not None
        scene.putpalette(palette, rawmode=palette_mode)
        scene.info.update(background=254, transparency=253)
        reference = annotator.annotate(
            scene=Image.new("RGBA", scene.size), detections=detections, labels=["abc"]
        )
        untouched = np.asarray(reference.getchannel("A")) == 0
        before = np.asarray(scene.convert("RGBA"))
        reserved = scene.getpalette("RGBA")[253 * 4 : 255 * 4]

        result = annotator.annotate(scene=scene, detections=detections, labels=["abc"])

        assert result is scene
        assert result.mode == mode
        assert result.palette.mode == palette_mode
        displayed = result.convert("RGBA")
        assert displayed.getpixel((21, 39)) == (*color.as_rgb(), 255)
        assert result.getpalette("RGBA")[253 * 4 : 255 * 4] == reserved
        np.testing.assert_array_equal(
            np.asarray(displayed)[untouched], before[untouched]
        )

    def test_smart_position_spreads_boxes_once(
        self, monkeypatch: pytest.MonkeyPatch, test_image: np.ndarray
    ) -> None:
        """smart_position should spread rich labels once per annotate call."""
        calls = 0
        original_spread_out_boxes = spread_out_boxes

        def counting_spread_out_boxes(boxes: np.ndarray, **kwargs: Any) -> np.ndarray:
            """Count label-placement calls while retaining the original behavior."""
            nonlocal calls
            calls += 1
            return original_spread_out_boxes(boxes, **kwargs)

        monkeypatch.setattr(
            annotators_core, "spread_out_boxes", counting_spread_out_boxes
        )

        detections = _create_detections(
            xyxy=[[10, 10, 90, 90], [15, 15, 85, 85]], class_id=[0, 1]
        )
        annotator = RichLabelAnnotator(
            color_lookup=ColorLookup.INDEX, smart_position=True
        )

        annotator.annotate(
            scene=Image.fromarray(test_image.copy()),
            detections=detections,
            labels=["one", "two"],
        )

        assert calls == 1

    @pytest.mark.parametrize("mode", ["RGB", "P", "PA"])
    @pytest.mark.parametrize(
        ("label", "expected_khatt_calls"),
        [
            pytest.param("سيارة 0.92", 1, id="arabic"),
            pytest.param("מכונית 0.92", 1, id="hebrew"),
            pytest.param("car 0.92", 0, id="latin"),
        ],
    )
    def test_right_to_left_labels_are_drawn_with_khatt(
        self,
        monkeypatch: pytest.MonkeyPatch,
        test_image: np.ndarray,
        label: str,
        expected_khatt_calls: int,
        mode: str,
    ) -> None:
        """Arabic and Hebrew lines are shaped by khatt; other lines stay with Pillow."""
        khatt = pytest.importorskip("khatt")
        drawn: list[str] = []
        original_draw_text = khatt.draw_text

        def recording_draw_text(
            image: Image.Image, xy: Any, text: str, **kw: Any
        ) -> Image.Image:
            """Record the drawn text while retaining the original behavior."""
            drawn.append(text)
            return original_draw_text(image, xy, text, **kw)

        monkeypatch.setattr(khatt, "draw_text", recording_draw_text)
        detections = _create_detections(xyxy=[[10, 40, 90, 90]], class_id=[0])
        scene = Image.fromarray(test_image).convert(mode)

        RichLabelAnnotator(font_size=16).annotate(
            scene=scene, detections=detections, labels=[label]
        )

        assert drawn == [label] * expected_khatt_calls

    def test_right_to_left_labels_keep_font_pillow_resolved(
        self, monkeypatch: pytest.MonkeyPatch, test_image: np.ndarray
    ) -> None:
        """A font Pillow found by name, e.g. in a system font directory, is used."""
        khatt = pytest.importorskip("khatt")
        resolved = str(khatt.fonts.font_path("noto-naskh"))
        original_truetype = ImageFont.truetype

        def resolving_truetype(font: Any, size: float = 10, **kw: Any) -> Any:
            """Load the font from another path, as Pillow does for system fonts."""
            return original_truetype(resolved, size, **kw)

        fonts: list[str] = []
        original_draw_text = khatt.draw_text

        def recording_draw_text(
            image: Image.Image, xy: Any, text: str, **kw: Any
        ) -> Image.Image:
            """Record the font khatt draws with."""
            fonts.append(kw["font"])
            return original_draw_text(image, xy, text, **kw)

        monkeypatch.setattr(ImageFont, "truetype", resolving_truetype)
        monkeypatch.setattr(khatt, "draw_text", recording_draw_text)
        detections = _create_detections(xyxy=[[10, 40, 90, 90]], class_id=[0])

        RichLabelAnnotator(
            font_path="NotoNaskhArabic-Regular.ttf", font_size=16
        ).annotate(scene=test_image.copy(), detections=detections, labels=["سيارة"])

        assert fonts == [resolved]

    @pytest.mark.parametrize(
        ("label", "max_line_length"),
        [
            pytest.param("سيارة 0.92", None, id="one-line"),
            pytest.param("سيارة إسعاف مسرعة 0.92", 6, id="wrapped"),
        ],
    )
    def test_right_to_left_label_stays_inside_background(
        self, label: str, max_line_length: int | None
    ) -> None:
        """Shaped Arabic text is drawn inside the background box sized for it."""
        pytest.importorskip("khatt")
        scene = np.zeros((300, 300, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 200, 280, 280]], class_id=[0])
        annotator = RichLabelAnnotator(
            color=Color.BLUE,
            text_color=Color.WHITE,
            font_size=24,
            max_line_length=max_line_length,
        )

        result = annotator.annotate(scene=scene, detections=detections, labels=[label])

        background = np.all(result == Color.BLUE.as_bgr(), axis=-1)
        text = result[..., 1] > 128
        rows, cols = np.where(background)
        text_rows, text_cols = np.where(text)
        assert text_rows.size > 0
        assert rows.min() < text_rows.min()
        assert text_rows.max() < rows.max()
        assert cols.min() < text_cols.min()
        assert text_cols.max() < cols.max()

    def test_right_to_left_label_falls_back_to_pillow_without_rtl_extra(
        self, monkeypatch: pytest.MonkeyPatch, test_image: np.ndarray
    ) -> None:
        """Without khatt installed, Arabic labels are still drawn (by Pillow)."""
        monkeypatch.setitem(sys.modules, "khatt", None)
        detections = _create_detections(xyxy=[[10, 40, 90, 90]], class_id=[0])

        result = RichLabelAnnotator(font_size=16).annotate(
            scene=test_image.copy(), detections=detections, labels=["سيارة"]
        )

        assert not np.array_equal(test_image, result)

    def test_grayscale_rtl_warns_when_raqm_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Warn when a grayscale image cannot use khatt or Pillow shaping."""
        warnings_seen: list[str] = []
        monkeypatch.setattr(features, "check", lambda _: False)
        monkeypatch.setattr(annotators_core.logger, "warning", warnings_seen.append)
        annotators_core._warn_unshaped_rtl_text.cache_clear()
        draw = ImageDraw.Draw(Image.new("L", (20, 20)))

        RichLabelAnnotator()._rtl_engine(draw, "سيارة")

        assert len(warnings_seen) == 1
        assert "Convert the image to RGB or RGBA" in warnings_seen[0]
        annotators_core._warn_unshaped_rtl_text.cache_clear()

    def test_rtl_engine_propagates_nested_import_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expose a broken khatt dependency instead of treating it as absent."""

        def broken_import(name: str) -> Any:
            """Simulate a missing dependency inside khatt."""
            raise ModuleNotFoundError("missing dependency", name="dependency")

        monkeypatch.setattr(importlib, "import_module", broken_import)
        draw = ImageDraw.Draw(Image.new("RGB", (20, 20)))

        with pytest.raises(ModuleNotFoundError, match="missing dependency"):
            RichLabelAnnotator()._rtl_engine(draw, "سيارة")


@pytest.mark.parametrize("annotator_class", [LabelAnnotator, RichLabelAnnotator])
def test_smart_position_keeps_label_at_frame_edge_uncovered(
    annotator_class: type[LabelAnnotator | RichLabelAnnotator],
) -> None:
    """A label snapped into the frame corner is not covered by its neighbor."""
    palette = ColorPalette.from_hex(["#ff0000", "#0000ff"])
    # Text in its background color draws each label as one solid rectangle.
    annotator = annotator_class(
        color=palette,
        text_color=palette,
        color_lookup=ColorLookup.INDEX,
        smart_position=True,
    )
    detections = _create_detections(xyxy=[[5, 10, 105, 200], [30, 15, 130, 210]])
    first = cast(Detections, detections[:1])
    labels = ["person 0.91", "person 0.88"]
    scene = np.zeros((480, 640, 3), dtype=np.uint8)

    alone = annotator.annotate(scene.copy(), first, labels=labels[:1])
    both = annotator.annotate(scene.copy(), detections, labels=labels)

    red = np.array([0, 0, 255], dtype=np.uint8)
    assert np.all(both == red, axis=-1).sum() == np.all(alone == red, axis=-1).sum()
