from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image, ImageChops

from supervision.draw.color import Color
from supervision.image.conversion import (
    _palette_index_patch,
    cv2_to_pillow,
    ensure_cv2_image_for_standalone_function,
    images_to_cv2,
    pillow_to_cv2,
)


def test_ensure_cv2_image_for_processing_when_pillow_image_submitted(
    empty_cv2_image: np.ndarray, empty_pillow_image: Image.Image
) -> None:
    """Pillow input is processed as an array and returned without content changes."""
    # given
    param_a_value = 3
    param_b_value = "some"

    @ensure_cv2_image_for_standalone_function
    def my_custom_processing_function(
        image: npt.NDArray[np.uint8] | Image.Image,
        param_a: int,
        param_b: str,
    ) -> npt.NDArray[np.uint8] | Image.Image:
        """Verify conversion and argument forwarding before returning the array."""
        assert isinstance(image, np.ndarray)
        assert np.allclose(image, empty_cv2_image), (
            "Expected conversion to OpenCV image to happen"
        )
        assert param_a == param_a_value, (
            f"Parameter a expected to be {param_a_value} in target function"
        )
        assert param_b == param_b_value, (
            f"Parameter b expected to be {param_b_value} in target function"
        )
        return image

    # when
    result = my_custom_processing_function(
        empty_pillow_image,
        param_a_value,
        param_b=param_b_value,
    )

    # then
    assert isinstance(result, Image.Image)
    difference = ImageChops.difference(result, empty_pillow_image)
    assert difference.getbbox() is None, (
        "Wrapper is expected to convert-back the OpenCV image "
        "into Pillow format without changes to content"
    )


def test_ensure_cv2_image_for_processing_when_cv2_image_submitted(
    empty_cv2_image: np.ndarray,
) -> None:
    # given
    param_a_value = 3
    param_b_value = "some"

    @ensure_cv2_image_for_standalone_function
    def my_custom_processing_function(
        image: np.ndarray,
        param_a: int,
        param_b: str,
    ) -> np.ndarray:
        assert np.allclose(image, empty_cv2_image), (
            "Expected conversion to OpenCV image to happen"
        )
        assert param_a == param_a_value, (
            f"Parameter a expected to be {param_a_value} in target function"
        )
        assert param_b == param_b_value, (
            f"Parameter b expected to be {param_b_value} in target function"
        )
        return image

    # when
    result = my_custom_processing_function(
        empty_cv2_image,
        param_a_value,
        param_b=param_b_value,
    )

    # then
    assert result is empty_cv2_image, "Expected to return OpenCV image without changes"


def test_cv2_to_pillow(
    empty_cv2_image: np.ndarray, empty_pillow_image: Image.Image
) -> None:
    # when
    result = cv2_to_pillow(image=empty_cv2_image)

    # then
    difference = ImageChops.difference(result, empty_pillow_image)
    assert difference.getbbox() is None, (
        "Conversion to PIL.Image expected not to change the content of image"
    )


def test_cv2_to_pillow_bgr_reorders_channels_to_rgb() -> None:
    """A BGR array is converted to an RGB-mode image with swapped channels."""
    # given
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, :, 0] = 10  # B
    image[:, :, 1] = 20  # G
    image[:, :, 2] = 30  # R

    # when
    result = cv2_to_pillow(image)

    # then
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (30, 20, 10)


def test_cv2_to_pillow_bgr_without_pixels_gives_empty_image() -> None:
    """A BGR array with no pixels becomes an empty RGB image instead of raising."""
    # given
    image = np.zeros((0, 5, 3), dtype=np.uint8)

    # when
    result = cv2_to_pillow(image)

    # then
    assert result.mode == "RGB"
    assert result.size == (5, 0)


def test_cv2_to_pillow_grayscale_passes_through() -> None:
    """A 2-D grayscale array becomes an L-mode image of the same size."""
    # given
    image = np.zeros((4, 5), dtype=np.uint8)

    # when
    result = cv2_to_pillow(image)

    # then
    assert result.mode == "L"
    assert result.size == (5, 4)


def test_cv2_to_pillow_bgra_reorders_channels_to_rgba() -> None:
    """A BGRA array is converted to an RGBA-mode image with swapped channels."""
    # given
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    image[:, :, 0] = 10  # B
    image[:, :, 1] = 20  # G
    image[:, :, 2] = 30  # R
    image[:, :, 3] = 255  # A

    # when
    result = cv2_to_pillow(image)

    # then
    assert result.mode == "RGBA"
    assert result.getpixel((0, 0)) == (30, 20, 10, 255)


def test_cv2_to_pillow_invalid_shape_raises() -> None:
    """An unsupported channel count raises ValueError."""
    # given
    image = np.zeros((2, 2, 2), dtype=np.uint8)

    # when / then
    with pytest.raises(ValueError, match="Expected shape"):
        cv2_to_pillow(image)


def test_pillow_to_cv2(
    empty_cv2_image: np.ndarray, empty_pillow_image: Image.Image
) -> None:
    # when
    result = pillow_to_cv2(image=empty_pillow_image)

    # then
    assert np.allclose(result, empty_cv2_image), (
        "Conversion to OpenCV image expected not to change the content of image"
    )


def _red_palette_pixel() -> Image.Image:
    """Return a one-pixel `P` image whose index points at a red palette entry."""
    image = Image.new("P", (1, 1))
    image.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)
    image.putdata([1])
    return image


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        # Palette images must resolve their palette colors before BGR conversion.
        pytest.param(
            _red_palette_pixel(),
            np.array([[[0, 0, 255]]], dtype=np.uint8),
            id="palette-resolves-colors",
        ),
        # RGBA images drop alpha and reorder color channels like OpenCV.
        pytest.param(
            Image.new("RGBA", (1, 1), color=(10, 20, 30, 40)),
            np.array([[[30, 20, 10]]], dtype=np.uint8),
            id="rgba-drops-alpha",
        ),
        # A PA image resolves its palette like P and drops the alpha plane.
        pytest.param(
            _red_palette_pixel().convert("PA"),
            np.array([[[0, 0, 255]]], dtype=np.uint8),
            id="palette-with-alpha-drops-alpha",
        ),
    ],
)
def test_pillow_to_cv2_gives_bgr_colors(
    image: Image.Image, expected: np.ndarray
) -> None:
    """Palette and alpha images come back as plain BGR colors."""
    result = pillow_to_cv2(image=image)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        pytest.param(
            Image.new("1", (2, 1)).point(lambda _: 0),
            np.array([[0, 0]], dtype=np.uint8),
            id="1-bit-black",
        ),
        pytest.param(
            Image.new("1", (2, 1), color=1),
            np.array([[255, 255]], dtype=np.uint8),
            id="1-bit-white",
        ),
        pytest.param(
            Image.new("LA", (1, 1), color=(200, 7)),
            np.array([[200]], dtype=np.uint8),
            id="grayscale-alpha-drops-alpha",
        ),
        pytest.param(
            Image.frombytes("La", (2, 1), bytes([40, 51, 200, 255])),
            np.array([[200, 200]], dtype=np.uint8),
            id="premultiplied-grayscale-alpha-restores-luminance",
        ),
        pytest.param(
            Image.fromarray(np.array([[0, 255, 256, 30000, 65535]], dtype=np.uint16)),
            np.array([[0, 0, 1, 117, 255]], dtype=np.uint8),
            id="16-bit-high-byte-not-wrapped",
        ),
        pytest.param(
            Image.frombytes(
                "I;16B",
                (5, 1),
                np.array([[0, 255, 256, 30000, 65535]], dtype=">u2").tobytes(),
            ),
            np.array([[0, 0, 1, 117, 255]], dtype=np.uint8),
            id="16-bit-big-endian-high-byte",
        ),
        pytest.param(
            Image.fromarray(np.array([[-5, 0, 300, 70000, 2**31 - 1]], dtype=np.int32)),
            np.array([[0, 0, 1, 255, 255]], dtype=np.uint8),
            id="32-bit-int-scaled-and-clipped",
        ),
        pytest.param(
            Image.fromarray(np.array([[-1.0, 0.0, 12.7, 300.0]], dtype=np.float32)),
            np.array([[0, 0, 12, 255]], dtype=np.uint8),
            id="float-clipped",
        ),
        pytest.param(
            Image.new("RGB", (1, 1), color=(10, 20, 30)).convert("CMYK"),
            np.array([[[30, 20, 10]]], dtype=np.uint8),
            id="cmyk-converted-to-color",
        ),
        pytest.param(
            Image.new("RGB", (1, 1), color=(10, 20, 30)).convert("HSV"),
            np.array([[[30, 20, 10]]], dtype=np.uint8),
            id="hsv-converted-to-color",
        ),
        pytest.param(
            Image.new("RGB", (1, 1), color=(10, 20, 30)).convert("RGBX"),
            np.array([[[30, 20, 10]]], dtype=np.uint8),
            id="rgbx-drops-padding",
        ),
    ],
)
def test_pillow_to_cv2_reduces_every_mode_to_8_bit(
    image: Image.Image, expected: np.ndarray
) -> None:
    """Modes beyond RGB/RGBA/L/P come back as the 8-bit grayscale or BGR array OpenCV
    would produce, instead of raw mode bytes, wrapped values or an error."""
    result = pillow_to_cv2(image=image)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


def test_pillow_to_cv2_ycbcr_converted_to_color() -> None:
    """YCbCr is converted through Pillow, whose round trip is lossy by a level or two,
    rather than having its luma and chroma planes drawn as BGR."""
    image = Image.new("RGB", (1, 1), color=(10, 20, 30)).convert("YCbCr")

    result = pillow_to_cv2(image=image)

    assert result.shape == (1, 1, 3)
    np.testing.assert_allclose(result, [[[30, 20, 10]]], atol=2)


def test_pillow_to_cv2_matches_opencv_reads_of_same_file(tmp_path: Path) -> None:
    """With OpenCV installed, each converted mode equals ``cv2.imread`` of the same
    picture written to disk (the 16-bit case keeps the high byte, as libpng's
    ``png_set_strip_16`` does)."""
    cv2 = pytest.importorskip("cv2")

    rgb = Image.new("RGB", (4, 3))
    pixels = rgb.load()
    assert pixels is not None
    for y in range(3):
        for x in range(4):
            pixels[x, y] = (10 + x * 40, 200 - y * 50, 30 + x * 10 + y * 5)
    depth = Image.fromarray(np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000)
    cases = {
        "1": (rgb.convert("1"), ".png"),
        "LA": (rgb.convert("LA"), ".png"),
        "P": (rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=8), ".png"),
        "CMYK": (rgb.convert("CMYK"), ".tif"),  # PNG has no CMYK color type
        "I;16": (depth, ".png"),
    }

    for mode, (image, suffix) in cases.items():
        path = tmp_path / f"{mode.replace(';', '_')}{suffix}"
        image.save(path)
        from_disk = cv2.imread(str(path), cv2.IMREAD_COLOR)
        from_memory = pillow_to_cv2(image=image)

        assert from_disk is not None, mode
        if from_memory.ndim == 2:
            np.testing.assert_array_equal(from_disk[..., 0], from_disk[..., 2], mode)
            from_disk = from_disk[..., 0]
        np.testing.assert_array_equal(from_memory, from_disk, mode)


@pytest.mark.parametrize("mode", ["LA", "La"])
def test_annotators_accept_grayscale_alpha_scenes(mode: str) -> None:
    """A box is drawn on a grayscale scene with straight or premultiplied alpha."""
    from supervision.annotators.core import BoxAnnotator
    from supervision.detection.core import Detections

    scene = Image.new(mode, (20, 20), color=(0, 255))
    detections = Detections(
        xyxy=np.array([[2, 2, 17, 17]], dtype=np.float32), class_id=np.array([0])
    )

    annotated = BoxAnnotator(thickness=1).annotate(scene=scene, detections=detections)

    assert annotated is scene
    assert annotated.mode == mode
    edge_pixel = annotated.getpixel((2, 10))
    interior_pixel = annotated.getpixel((10, 10))
    assert isinstance(edge_pixel, tuple)
    assert isinstance(interior_pixel, tuple)
    assert edge_pixel[0] != 0  # box edge drawn
    assert interior_pixel[0] == 0  # interior untouched


class TestAnnotatePillowScene:
    def test_empty_annotation_keeps_transparent_la_pixels(self) -> None:
        """An empty annotation preserves transparent and translucent pixels."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 128))

        BoxAnnotator(color=Color.BLACK, thickness=1).annotate(scene, Detections.empty())

        assert scene.getpixel((2, 7)) == (0, 128)
        assert scene.getpixel((18, 18)) == (0, 128)

    def test_zero_opacity_mask_keeps_transparent_la_pixels(self) -> None:
        """A zero-opacity mask leaves its covered pixels unchanged."""
        from supervision.annotators.core import MaskAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 128))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
            mask=np.ones((1, 20, 20), dtype=bool),
            class_id=np.array([0]),
        )

        MaskAnnotator(color=Color.BLACK, opacity=0).annotate(scene, detections)

        assert scene.getpixel((2, 7)) == (0, 128)
        assert scene.getpixel((18, 18)) == (0, 128)

    def test_mask_blending_keeps_existing_la_result(self) -> None:
        """A half-opacity mask keeps the existing grayscale blending result."""
        from supervision.annotators.core import MaskAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(50, 128))
        detections = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            mask=np.ones((1, 20, 20), dtype=bool),
            class_id=np.array([0]),
        )

        MaskAnnotator(color=Color.BLACK, opacity=0.5).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == (50, 255)

    def test_tiny_opacity_mask_preserves_rounded_noop_on_la(self) -> None:
        """A blend rounded to the original luminance keeps the original alpha."""
        from supervision.annotators.core import MaskAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(50, 128))
        detections = Detections(
            xyxy=np.array([[0, 0, 20, 20]], dtype=np.float32),
            mask=np.ones((1, 20, 20), dtype=bool),
            class_id=np.array([0]),
        )

        MaskAnnotator(color=Color.BLACK, opacity=0.0001).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == (50, 128)

    @pytest.mark.parametrize("kind", ["area", "halo"])
    def test_same_luminance_covariance_is_visible_on_la(self, kind: str) -> None:
        """Covariance marks paint matching luminance and preserve distant pixels."""
        from supervision.config import KEYPOINT_COVARIANCE_DATA_FIELD
        from supervision.key_points.annotators import (
            VertexEllipseAreaAnnotator,
            VertexEllipseHaloAnnotator,
        )
        from supervision.key_points.core import KeyPoints

        annotators = {
            "area": VertexEllipseAreaAnnotator(sigma=1.0, color=Color.BLACK),
            "halo": VertexEllipseHaloAnnotator(sigma=1.0, color=Color.BLACK),
        }
        scene = Image.new("La", (20, 20), color=(0, 0))
        key_points = KeyPoints(
            xy=np.array([[[8, 8]]], dtype=np.float32),
            data={
                KEYPOINT_COVARIANCE_DATA_FIELD: np.array(
                    [[[[9, 0], [0, 9]]]], dtype=np.float32
                )
            },
        )

        annotators[kind].annotate(scene, key_points)

        assert scene.getpixel((8, 8)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    @pytest.mark.parametrize(
        ("region", "expected"),
        [
            pytest.param(np.s_[:, :], (3, 3), id="full-scene"),
            pytest.param(np.s_[2:18:2, 2:18:2], (8, 8), id="strided-view"),
        ],
    )
    def test_custom_opencv_coverage_is_visible_on_la(
        self, region: tuple[slice, slice], expected: tuple[int, int]
    ) -> None:
        """Explicit coverage exposes same-luminance OpenCV paint on scene views."""
        from supervision import _cv2 as cv2
        from supervision import mark_annotation_coverage
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class CustomAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Draw on a copied view and report the exact footprint."""
                view = scene[region]
                drawable = view.copy()
                footprint = np.zeros(view.shape, dtype=np.uint8)
                cv2.circle(drawable, (3, 3), 1, (0,), -1)
                cv2.circle(footprint, (3, 3), 1, (255,), -1)
                view[:] = drawable
                mark_annotation_coverage(view, footprint)
                return scene

        scene = Image.new("La", (20, 20), color=(0, 0))
        CustomAnnotator().annotate(scene)

        assert scene.getpixel(expected) == (0, 255)
        assert scene.getpixel((19, 19)) == (0, 0)

    def test_custom_coverage_ignores_unrelated_scratch(self) -> None:
        """A scratch array cannot mark pixels in the active Pillow scene."""
        from supervision import mark_annotation_coverage
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class CustomAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Report a footprint for a separate scratch image."""
                scratch = np.zeros_like(scene)
                mark_annotation_coverage(scratch, np.ones_like(scratch))
                return scene

        scene = Image.new("La", (10, 10), color=(0, 0))
        CustomAnnotator().annotate(scene)

        assert scene.getpixel((3, 3)) == (0, 0)

    def test_custom_coverage_leaves_numpy_scene_unchanged(self) -> None:
        """Reporting coverage outside a Pillow annotation does not modify the scene."""
        from supervision import mark_annotation_coverage

        scene = np.zeros((4, 4), dtype=np.uint8)
        mask = np.ones((4, 4), dtype=bool)

        mark_annotation_coverage(scene, mask)

        np.testing.assert_array_equal(scene, np.zeros((4, 4), dtype=np.uint8))

    def test_custom_coverage_restores_outer_context_after_failure(self) -> None:
        """A failed nested annotation does not lose the outer coverage context."""
        from supervision import mark_annotation_coverage
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class FailingAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Fail after recording nested coverage."""
                mark_annotation_coverage(scene, np.ones(scene.shape, dtype=bool))
                raise RuntimeError("nested failure")

        class OuterAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Record an outer footprint after a nested failure."""
                try:
                    FailingAnnotator().annotate(Image.new("La", (2, 2), (0, 0)))
                except RuntimeError:
                    mask = np.zeros(scene.shape, dtype=bool)
                    mask[1, 1] = True
                    mark_annotation_coverage(scene, mask)
                return scene

        scene = Image.new("La", (4, 4), color=(0, 0))
        OuterAnnotator().annotate(scene)

        assert scene.getpixel((1, 1)) == (0, 255)
        assert scene.getpixel((2, 2)) == (0, 0)

    @pytest.mark.parametrize(
        "mask",
        [
            pytest.param(np.zeros((2, 3), dtype=np.uint8), id="wrong-shape"),
            pytest.param(np.zeros((2, 2), dtype=np.float32), id="wrong-dtype"),
        ],
    )
    def test_custom_coverage_rejects_invalid_mask(self, mask: np.ndarray) -> None:
        """Coverage rejects masks with the wrong size or dtype."""
        from supervision import mark_annotation_coverage

        scene = np.zeros((2, 2), dtype=np.uint8)

        with pytest.raises(ValueError, match="Coverage mask"):
            mark_annotation_coverage(scene, mask)

    def test_same_luminance_vertex_is_visible_on_la(self) -> None:
        """Keypoint vertices paint matching luminance and preserve distant pixels."""
        from supervision.key_points.annotators import VertexAnnotator
        from supervision.key_points.core import KeyPoints

        scene = Image.new("La", (20, 20), color=(0, 0))
        key_points = KeyPoints(xy=np.array([[[5, 5], [12, 5]]], dtype=np.float32))

        VertexAnnotator(color=Color.BLACK, radius=2).annotate(scene, key_points)

        assert scene.getpixel((5, 5)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_edge_is_visible_on_la(self) -> None:
        """Keypoint edges paint matching luminance without touching distant pixels."""
        from supervision.key_points.annotators import EdgeAnnotator
        from supervision.key_points.core import KeyPoints

        scene = Image.new("La", (20, 20), color=(0, 0))
        key_points = KeyPoints(xy=np.array([[[5, 5], [12, 5]]], dtype=np.float32))

        EdgeAnnotator(color=Color.BLACK, edges=[(1, 2)], thickness=1).annotate(
            scene, key_points
        )

        assert scene.getpixel((5, 5)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    @pytest.mark.parametrize("kind", ["rectangle", "filled", "rounded", "polygon"])
    def test_same_luminance_shapes_are_visible_on_la(self, kind: str) -> None:
        """Drawing primitives paint matching luminance and preserve distant pixels."""
        from supervision.draw.primitives import (
            draw_filled_polygon,
            draw_filled_rectangle,
            draw_rectangle,
            draw_rounded_rectangle,
        )
        from supervision.geometry.core import Rect
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class ShapeAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Draw one black shape into the scene."""
                rect = Rect(2, 2, 4, 4)
                polygon = np.array([[2, 2], [6, 2], [6, 6], [2, 6]])
                actions = {
                    "rectangle": lambda: draw_rectangle(scene, rect, Color.BLACK),
                    "filled": lambda: draw_filled_rectangle(scene, rect, Color.BLACK),
                    "rounded": lambda: draw_rounded_rectangle(
                        scene, rect, Color.BLACK, 1
                    ),
                    "polygon": lambda: draw_filled_polygon(scene, polygon, Color.BLACK),
                }
                return actions[kind]()

        scene = Image.new("La", (10, 10), color=(0, 0))
        ShapeAnnotator().annotate(scene)

        assert scene.getpixel((4, 2)) == (0, 255)
        assert scene.getpixel((8, 8)) == (0, 0)

    def test_same_luminance_line_is_visible_on_la(self) -> None:
        """A primitive line paints matching luminance and preserves distant pixels."""
        from supervision.draw.primitives import draw_line
        from supervision.geometry.core import Point
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class LineAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Draw a black line into the scene."""
                return draw_line(scene, Point(2, 2), Point(6, 2), Color.BLACK)

        scene = Image.new("La", (10, 10), color=(0, 0))
        LineAnnotator().annotate(scene)

        assert scene.getpixel((4, 2)) == (0, 255)
        assert scene.getpixel((8, 8)) == (0, 0)

    def test_same_luminance_icon_overlay_respects_alpha_on_la(self) -> None:
        """An icon paints matching luminance only where its alpha is nonzero."""
        from supervision.image.conversion import ensure_cv2_image_for_class_method
        from supervision.image.ops import _overlay_image

        class OverlayAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Draw an icon with one opaque pixel."""
                icon = np.zeros((2, 2, 4), dtype=np.uint8)
                icon[0, 0, 3] = 255
                return _overlay_image(scene, icon, (2, 2))

        scene = Image.new("La", (10, 10), color=(0, 0))
        OverlayAnnotator().annotate(scene)

        assert scene.getpixel((2, 2)) == (0, 255)
        assert scene.getpixel((3, 3)) == (0, 0)

    def test_same_luminance_overlay_is_visible_on_la(self) -> None:
        """An opaque image overlay paints matching luminance within its rectangle."""
        from supervision.draw.primitives import draw_image
        from supervision.geometry.core import Rect
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class OverlayAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
                """Draw a black overlay into the scene."""
                return draw_image(
                    scene, np.zeros((4, 4, 3), dtype=np.uint8), 1.0, Rect(2, 2, 4, 4)
                )

        scene = Image.new("La", (10, 10), color=(0, 0))
        OverlayAnnotator().annotate(scene)

        assert scene.getpixel((3, 3)) == (0, 255)
        assert scene.getpixel((8, 8)) == (0, 0)

    def test_same_luminance_crop_border_is_visible_on_la(self) -> None:
        """A crop border paints beyond the overlay without touching distant pixels."""
        from supervision.annotators.core import CropAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (24, 24), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[10, 10, 14, 14]], dtype=np.float32),
            class_id=np.array([0]),
        )

        CropAnnotator(scale_factor=1, border_color=Color.BLACK).annotate(
            scene, detections
        )

        assert scene.getpixel((9, 8)) == (0, 255)
        assert scene.getpixel((20, 20)) == (0, 0)

    def test_same_luminance_comparison_is_visible_on_la(self) -> None:
        """Comparison paints matching luminance without touching the background."""
        from supervision.annotators.core import ComparisonAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32))

        ComparisonAnnotator(color_1=Color.BLACK).annotate(
            scene, detections, Detections.empty()
        )

        assert scene.getpixel((7, 7)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_percentage_bar_is_visible_on_la(self) -> None:
        """A matching percentage bar paints its interior and border only."""
        from supervision.annotators.core import PercentageBarAnnotator
        from supervision.detection.core import Detections
        from supervision.geometry.core import Position

        scene = Image.new("La", (30, 30), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=np.float32),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
        )

        PercentageBarAnnotator(
            width=8, height=4, color=Color.BLACK, position=Position.TOP_LEFT
        ).annotate(scene, detections)

        assert scene.getpixel((5, 8)) == (0, 255)
        assert scene.getpixel((25, 25)) == (0, 0)

    def test_same_luminance_mask_is_visible_on_la(self) -> None:
        """A painted mask is visible even when its luminance matches the scene."""
        from supervision.annotators.core import MaskAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 2:12, 2:12] = True
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
        )

        MaskAnnotator(color=Color.BLACK, opacity=0.5).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_color_boxes_preserve_gaps_on_la(self) -> None:
        """Box color coverage excludes gaps between separate detections."""
        from supervision.annotators.core import ColorAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[1, 1, 4, 4], [12, 12, 15, 15]], dtype=np.float32),
            class_id=np.array([0, 0]),
        )

        ColorAnnotator(color=Color.BLACK, opacity=0.5).annotate(scene, detections)

        assert scene.getpixel((2, 2)) == (0, 255)
        assert scene.getpixel((13, 13)) == (0, 255)
        assert scene.getpixel((8, 8)) == (0, 0)

    def test_same_luminance_dot_is_visible_on_la(self) -> None:
        """A black dot is visible while pixels outside it remain transparent."""
        from supervision.annotators.core import DotAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        DotAnnotator(color=Color.BLACK, radius=2).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    @pytest.mark.parametrize(
        ("annotator_name", "painted_pixel"),
        [
            pytest.param("CircleAnnotator", (14, 7), id="circle"),
            pytest.param("BoxCornerAnnotator", (2, 2), id="box-corners"),
        ],
    )
    def test_same_luminance_outline_is_visible_on_la(
        self, annotator_name: str, painted_pixel: tuple[int, int]
    ) -> None:
        """Outline strokes are visible without changing distant pixels."""
        import supervision.annotators.core as annotators
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )
        annotator = getattr(annotators, annotator_name)(color=Color.BLACK, thickness=1)

        annotator.annotate(scene, detections)

        assert scene.getpixel(painted_pixel) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_oriented_box_is_visible_on_la(self) -> None:
        """An oriented box stroke makes only its covered pixels opaque."""
        from supervision.annotators.core import OrientedBoxAnnotator
        from supervision.config import ORIENTED_BOX_COORDINATES
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
            class_id=np.array([0]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [[[2, 2], [12, 2], [12, 12], [2, 12]]]
                )
            },
        )

        OrientedBoxAnnotator(color=Color.BLACK, thickness=1).annotate(scene, detections)

        assert scene.getpixel((2, 7)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, 0)

    def test_same_luminance_triangle_is_visible_on_la(self) -> None:
        """A triangle fill makes its covered pixels opaque."""
        from supervision.annotators.core import TriangleAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[5, 10, 15, 15]], dtype=np.float32), class_id=np.array([0])
        )

        TriangleAnnotator(color=Color.BLACK, base=6, height=6).annotate(
            scene, detections
        )

        assert scene.getpixel((10, 7)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_ellipse_is_visible_on_la(self) -> None:
        """An ellipse stroke is visible on a transparent scene."""
        from supervision.annotators.core import EllipseAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (24, 24), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[4, 4, 14, 14]], dtype=np.float32), class_id=np.array([0])
        )

        EllipseAnnotator(
            color=Color.BLACK, thickness=1, start_angle=0, end_angle=360
        ).annotate(scene, detections)

        assert scene.getpixel((19, 14)) == (0, 255)
        assert scene.getpixel((22, 22)) == (0, 0)

    def test_same_luminance_polygon_is_visible_on_la(self) -> None:
        """A mask polygon outline is visible on a transparent scene."""
        from supervision.annotators.core import PolygonAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 2:13, 2:13] = True
        detections = Detections(
            xyxy=np.array([[2, 2, 13, 13]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
        )

        PolygonAnnotator(color=Color.BLACK, thickness=1).annotate(scene, detections)

        assert scene.getpixel((2, 7)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, 0)

    def test_same_luminance_label_is_visible_on_la(self) -> None:
        """A label's black background paints the same footprint as a white one."""
        from supervision.annotators.core import LabelAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (60, 60), color=(0, 0))
        reference = Image.new("L", (60, 60), color=0)
        detections = Detections(
            xyxy=np.array([[10, 30, 40, 50]], dtype=np.float32), class_id=np.array([0])
        )

        LabelAnnotator(color=Color.BLACK, text_color=Color.BLACK).annotate(
            scene, detections, labels=["A"]
        )
        LabelAnnotator(color=Color.WHITE, text_color=Color.WHITE).annotate(
            reference, detections, labels=["A"]
        )

        expected = np.asarray(reference) > 0
        assert expected.any()
        np.testing.assert_array_equal(np.asarray(scene)[..., 1] > 0, expected)

    def test_same_luminance_round_box_is_visible_on_la(self) -> None:
        """A rounded box stroke is visible on a transparent scene."""
        from supervision.annotators.core import RoundBoxAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        RoundBoxAnnotator(color=Color.BLACK, thickness=1).annotate(scene, detections)

        assert scene.getpixel((7, 2)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, 0)

    def test_same_luminance_trace_is_visible_on_la(self) -> None:
        """A stateful trace is drawn once per frame on a transparent scene."""
        from supervision.annotators.core import TraceAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        first = Detections(
            xyxy=np.array([[1, 1, 3, 3]], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([1]),
        )
        second = Detections(
            xyxy=np.array([[9, 1, 11, 3]], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([1]),
        )
        annotator = TraceAnnotator(color=Color.BLACK, thickness=1)

        annotator.annotate(scene, first)
        annotator.annotate(scene, second)

        assert scene.getpixel((5, 2)) == (0, 255)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_same_luminance_background_overlay_keeps_box_transparent(self) -> None:
        """The background overlay paints only outside the protected box."""
        from supervision.annotators.core import BackgroundOverlayAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[4, 4, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        BackgroundOverlayAnnotator(color=Color.BLACK, opacity=0.5).annotate(
            scene, detections
        )

        assert scene.getpixel((2, 2)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, 0)

    def test_same_luminance_heat_map_is_visible_on_la(self) -> None:
        """A heat-map overlay marks its active area without replaying the frame."""
        from supervision.annotators.core import HeatMapAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(51, 170))
        detections = Detections(xyxy=np.array([[6, 6, 10, 10]], dtype=np.float32))
        annotator = HeatMapAnnotator(
            opacity=0.5, radius=2, kernel_size=None, top_hue=0, low_hue=0
        )

        annotator.annotate(scene, detections)

        assert scene.getpixel((8, 10)) == (76, 255)
        assert scene.getpixel((18, 18)) == (51, 170)
        assert annotator.heat_mask is not None
        assert annotator.heat_mask[10, 8] == 1

    def test_same_luminance_halo_excludes_detection_mask_on_la(self) -> None:
        """The halo paints outside its detection without changing the mask interior."""
        from supervision.annotators.core import HaloAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 0))
        mask = np.zeros((1, 20, 20), dtype=bool)
        mask[0, 6:10, 6:10] = True
        detections = Detections(
            xyxy=np.array([[6, 6, 10, 10]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0]),
        )

        HaloAnnotator(color=Color.RED, opacity=0.5, kernel_size=3).annotate(
            scene, detections
        )

        assert scene.getpixel((5, 7)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, 0)
        assert scene.getpixel((18, 18)) == (0, 0)

    def test_nested_scratch_drawing_does_not_change_la(self) -> None:
        """Drawing on an unrelated array does not mark the Pillow scene."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class ScratchAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: np.ndarray, detections: Detections) -> np.ndarray:
                """Draw on a separate scratch image and return the input scene."""
                scratch = np.zeros((20, 20), dtype=np.uint8)
                BoxAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scratch, detections
                )
                return scene

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        ScratchAnnotator().annotate(scene, detections)

        assert scene.getpixel((2, 7)) == (0, 0)

    def test_nested_view_drawing_marks_offset_la_pixels(self) -> None:
        """Nested drawing on a scene view marks the corresponding source pixels."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class ViewAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: np.ndarray, detections: Detections) -> np.ndarray:
                """Draw on a view and return the original scene."""
                BoxAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scene[5:, 5:], detections
                )
                return scene

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 10, 10]], dtype=np.float32), class_id=np.array([0])
        )

        ViewAnnotator().annotate(scene, detections)

        assert scene.getpixel((7, 10)) == (0, 255)
        assert scene.getpixel((2, 5)) == (0, 0)

    def test_nested_strided_view_marks_la_pixels(self) -> None:
        """Drawing on a strided view marks the corresponding source pixels."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections
        from supervision.image.conversion import ensure_cv2_image_for_class_method

        class ViewAnnotator:
            @ensure_cv2_image_for_class_method
            def annotate(self, scene: np.ndarray, detections: Detections) -> np.ndarray:
                """Draw on a strided view and return the original scene."""
                BoxAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scene[::2, ::2], detections
                )
                return scene

        scene = Image.new("La", (20, 20), color=(0, 0))
        detections = Detections(
            xyxy=np.array([[2, 2, 7, 7]], dtype=np.float32), class_id=np.array([0])
        )

        ViewAnnotator().annotate(scene, detections)

        assert scene.getpixel((4, 8)) == (0, 255)
        assert scene.getpixel((5, 8)) == (0, 0)

    def test_uniform_blur_keeps_transparent_la_pixels(self) -> None:
        """Blurring uniform luminance leaves its alpha unchanged."""
        from supervision.annotators.core import BlurAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, 128))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        BlurAnnotator(kernel_size=3).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == (0, 128)
        assert scene.getpixel((18, 18)) == (0, 128)

    @pytest.mark.parametrize("alpha", [0, 128])
    def test_same_luminance_box_is_visible_on_la(self, alpha: int) -> None:
        """Drawing black makes the box opaque without changing untouched pixels."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections

        scene = Image.new("La", (20, 20), color=(0, alpha))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        BoxAnnotator(color=Color.BLACK, thickness=1).annotate(scene, detections)

        assert scene.getpixel((2, 7)) == (0, 255)
        assert scene.getpixel((7, 7)) == (0, alpha)
        assert scene.getpixel((18, 18)) == (0, alpha)

    @pytest.mark.parametrize(
        ("make_scene", "background"),
        [
            pytest.param(
                lambda: Image.new("RGBA", (20, 20), color=(0, 0, 0, 0)),
                (0, 0, 0, 0),
                id="transparent-rgba",
            ),
            pytest.param(
                lambda: Image.new("LA", (20, 20), color=(0, 0)),
                (0, 0),
                id="transparent-la",
            ),
            pytest.param(
                lambda: Image.new("La", (20, 20), color=(0, 0)),
                (0, 0),
                id="transparent-premultiplied-la",
            ),
            pytest.param(
                lambda: Image.fromarray(np.full((20, 20), 40000, dtype=np.uint16)),
                40000,
                id="16-bit",
            ),
            pytest.param(
                lambda: Image.fromarray(np.full((20, 20), 40000, dtype=np.int32)),
                40000,
                id="32-bit-integer",
            ),
        ],
    )
    def test_keeps_pixels_outside_annotation(
        self,
        make_scene: Callable[[], Image.Image],
        background: tuple[int, ...] | int,
    ) -> None:
        """Pixels the annotator does not draw on keep their original value."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections

        scene = make_scene()
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        BoxAnnotator(thickness=1).annotate(scene=scene, detections=detections)

        assert scene.getpixel((18, 18)) == background
        assert scene.getpixel((7, 7)) == background

    def test_scales_drawn_pixels_back_to_16_bits(self) -> None:
        """A white box drawn on a 16-bit scene is stored at the 16-bit maximum."""
        from supervision.annotators.core import BoxAnnotator
        from supervision.detection.core import Detections

        scene = Image.fromarray(np.full((20, 20), 40000, dtype=np.uint16))
        detections = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
        )

        BoxAnnotator(color=Color.WHITE, thickness=1).annotate(
            scene=scene, detections=detections
        )

        assert scene.getpixel((2, 7)) == 65535


def _indexed_scene(palette: list[int], index: int = 0) -> Image.Image:
    """Return a 20x20 `P` image filled with one index of the given RGB palette."""
    scene = Image.new("P", (20, 20), color=index)
    scene.putpalette(palette)
    return scene


def _draw_box(scene: Image.Image, color: Color) -> None:
    """Draw a one-pixel box from (2, 2) to (12, 12) on `scene` in place."""
    from supervision.annotators.core import BoxAnnotator
    from supervision.detection.core import Detections

    detections = Detections(
        xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32), class_id=np.array([0])
    )
    BoxAnnotator(color=color, thickness=1).annotate(scene=scene, detections=detections)


class TestAnnotatePalettePillowScene:
    @pytest.mark.parametrize("mode", ["P", "PA"])
    def test_preserves_undefined_indices_outside_drawing(self, mode: str) -> None:
        """Adding a color preserves the appearance of undefined background indices."""
        scene = _indexed_scene([10, 20, 30, 200, 100, 50], index=2)
        scene = scene.convert(mode)
        background = scene.convert("RGBA").getpixel((18, 18))

        _draw_box(scene, Color.GREEN)

        assert scene.convert("RGBA").getpixel((18, 18)) == background
        assert scene.convert("RGBA").getpixel((2, 7)) == (0, 255, 0, 255)

    @pytest.mark.parametrize(
        "transparency",
        [
            pytest.param(2, id="reserved-gif-index"),
            pytest.param(b"\xff\xff\x00\x80", id="reserved-png-alpha"),
        ],
    )
    def test_skips_transparent_slots_beyond_palette(
        self, transparency: int | bytes
    ) -> None:
        """New colors use an opaque slot beyond transparency metadata."""
        scene = _indexed_scene([10, 20, 30, 200, 100, 50])
        scene.info["transparency"] = transparency

        _draw_box(scene, Color.GREEN)

        assert scene.convert("RGBA").getpixel((2, 7)) == (0, 255, 0, 255)
        assert scene.convert("RGBA").getpixel((18, 18)) == (10, 20, 30, 255)

    def test_matches_exact_nearest_color_with_first_index_ties(self) -> None:
        """A full palette matches brute-force distances, including duplicate colors."""
        rng = np.random.default_rng(123)
        palette = rng.integers(0, 256, (256, 3), dtype=np.uint8)
        palette[1] = palette[0]
        scene = Image.new("P", (80, 80))
        scene.putpalette(palette.tobytes())
        annotated = rng.integers(0, 256, (80, 80, 3), dtype=np.uint8)
        annotated[0, 0] = palette[0, ::-1]
        changed = np.ones((80, 80), dtype=bool)
        rgb = annotated[:, :, ::-1].astype(np.int32)
        expected = (
            ((rgb[:, :, np.newaxis] - palette.astype(np.int32)) ** 2)
            .sum(axis=3)
            .argmin(axis=2)
        )

        patch = _palette_index_patch(scene, annotated, changed)

        np.testing.assert_array_equal(np.asarray(patch), expected)
        assert patch.getpixel((0, 0)) == 0

    def test_rgba_palette_uses_existing_opaque_entries(self) -> None:
        """RGBA palettes retain their entries and match the nearest opaque color."""
        scene = Image.new("P", (20, 20))
        palette = bytes([10, 20, 30, 255, 0, 255, 0, 0, 0, 250, 0, 255])
        scene.putpalette(palette, rawmode="RGBA")

        _draw_box(scene, Color.GREEN)

        assert scene.palette.mode == "RGBA"
        assert scene.getpalette("RGBA") == list(palette)
        assert scene.convert("RGBA").getpixel((2, 7)) == (0, 250, 0, 255)

    @pytest.mark.parametrize(
        "palette",
        [
            pytest.param([10, 20, 30, 0, 255, 0, 200, 100, 50], id="color-in-palette"),
            pytest.param([10, 20, 30, 200, 100, 50], id="color-added-to-palette"),
        ],
    )
    def test_draws_requested_color(self, palette: list[int]) -> None:
        """A green box stays green and the background keeps its index."""
        scene = _indexed_scene(palette)

        _draw_box(scene, Color.GREEN)

        assert scene.mode == "P"
        assert scene.convert("RGB").getpixel((2, 7)) == (0, 255, 0)
        assert scene.getpixel((18, 18)) == 0

    def test_full_palette_without_opaque_entries_raises(self) -> None:
        """A palette that can only hide a drawing raises instead of hiding it."""
        scene = _indexed_scene([0, 0, 0] * 256)
        scene.info["transparency"] = bytes(256)

        with pytest.raises(ValueError, match="no opaque entry"):
            _draw_box(scene, Color.GREEN)

    def test_more_colors_than_matching_batch_take_their_nearest_entries(self) -> None:
        """Colors past the first matching batch still get their nearest entry."""
        palette = [value for gray in range(256) for value in (gray, gray, gray)]
        scene = Image.new("P", (80, 80))
        scene.putpalette(palette)
        grid = np.arange(6400, dtype=np.uint32).reshape(80, 80)
        annotated = np.dstack([grid & 255, (grid >> 8) & 255, (grid * 7) & 255]).astype(
            np.uint8
        )
        changed = np.ones((80, 80), dtype=bool)
        rgb = annotated[:, :, ::-1].astype(np.int32)
        expected = (rgb.sum(axis=2) + 1) // 3

        patch = _palette_index_patch(scene, annotated, changed)

        indices = np.asarray(patch).astype(np.int32)
        gray_error = ((rgb - indices[:, :, np.newaxis]) ** 2).sum(axis=2)
        best_error = ((rgb - expected[:, :, np.newaxis]) ** 2).sum(axis=2)
        assert np.array_equal(gray_error, best_error)

    def test_full_palette_takes_nearest_entry(self) -> None:
        """Without room for a new color, the closest existing entry is drawn."""
        palette = [value for gray in range(255) for value in (gray, gray, gray)]
        palette += [0, 250, 0]
        scene = _indexed_scene(palette)

        _draw_box(scene, Color.GREEN)

        assert scene.getpixel((2, 7)) == 255
        assert len(scene.getpalette()) == 768

    @pytest.mark.parametrize(
        "transparency",
        [
            pytest.param(1, id="gif-index"),
            pytest.param(b"\xff\x00", id="png-alpha-per-index"),
        ],
    )
    def test_avoids_transparent_entries(self, transparency: int | bytes) -> None:
        """A drawn color matching a transparent entry does not disappear."""
        scene = _indexed_scene([10, 20, 30, 0, 255, 0])
        scene.info["transparency"] = transparency

        _draw_box(scene, Color.GREEN)

        assert scene.getpixel((2, 7)) not in (0, 1)
        assert scene.convert("RGB").getpixel((2, 7)) == (0, 255, 0)

    def test_palette_with_alpha_channel(self) -> None:
        """A `PA` scene shows the drawn color opaque and keeps the rest."""
        scene = _indexed_scene([10, 20, 30, 200, 100, 50]).convert("PA")
        background = scene.getpixel((18, 18))

        _draw_box(scene, Color.GREEN)

        assert scene.convert("RGBA").getpixel((2, 7)) == (0, 255, 0, 255)
        assert scene.getpixel((18, 18)) == background

    def test_annotation_survives_saving(self, tmp_path: Path) -> None:
        """The drawn color is still there after a PNG round trip."""
        path = tmp_path / "indexed.png"
        _indexed_scene([10, 20, 30, 200, 100, 50]).save(path)
        scene = Image.open(path)

        _draw_box(scene, Color.GREEN)
        scene.save(path)

        assert Image.open(path).convert("RGB").getpixel((2, 7)) == (0, 255, 0)


def test_images_to_cv2_when_empty_input_provided() -> None:
    # when
    result = images_to_cv2(images=[])

    # then
    assert result == [], "Expected empty output when empty input provided"


def test_images_to_cv2_when_only_cv2_images_provided(
    empty_cv2_image: np.ndarray,
) -> None:
    """Array-only input preserves every image object."""
    # given
    images: list[npt.NDArray[np.uint8] | Image.Image] = [empty_cv2_image] * 5

    # when
    result = images_to_cv2(images=images)

    # then
    assert len(result) == 5, "Expected the same number of output element as input ones"
    for result_element in result:
        assert result_element is empty_cv2_image, (
            "Expected CV images not to be touched by conversion"
        )


def test_images_to_cv2_when_only_pillow_images_provided(
    empty_pillow_image: Image.Image,
    empty_cv2_image: np.ndarray,
) -> None:
    """Pillow-only input produces an array for every supplied image."""
    # given
    images: list[npt.NDArray[np.uint8] | Image.Image] = [empty_pillow_image] * 5

    # when
    result = images_to_cv2(images=images)

    # then
    assert len(result) == 5, "Expected the same number of output element as input ones"
    for result_element in result:
        assert np.allclose(result_element, empty_cv2_image), (
            "Output images expected to be equal to empty OpenCV image"
        )


def test_images_to_cv2_when_mixed_input_provided(
    empty_pillow_image: Image.Image,
    empty_cv2_image: np.ndarray,
) -> None:
    """Mixed input converts Pillow images and preserves existing arrays in order."""
    # given
    images: list[npt.NDArray[np.uint8] | Image.Image] = [
        empty_pillow_image,
        empty_cv2_image,
    ]

    # when
    result = images_to_cv2(images=images)

    # then
    assert len(result) == 2, "Expected the same number of output element as input ones"
    assert np.allclose(result[0], empty_cv2_image), (
        "PIL image should be converted to OpenCV one, equal to example empty image"
    )
    assert result[1] is empty_cv2_image, (
        "Expected CV images not to be touched by conversion"
    )
