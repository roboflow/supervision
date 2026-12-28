from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image, ImageChops

from supervision import _cv2 as cv2
from supervision import mark_annotation_coverage
from supervision.annotators.core import (
    BackgroundOverlayAnnotator,
    BlurAnnotator,
    BoxAnnotator,
    BoxCornerAnnotator,
    CircleAnnotator,
    ColorAnnotator,
    ComparisonAnnotator,
    CropAnnotator,
    DotAnnotator,
    EllipseAnnotator,
    HaloAnnotator,
    HeatMapAnnotator,
    LabelAnnotator,
    MaskAnnotator,
    OrientedBoxAnnotator,
    PercentageBarAnnotator,
    PolygonAnnotator,
    RoundBoxAnnotator,
    TraceAnnotator,
    TriangleAnnotator,
)
from supervision.config import (
    KEYPOINT_COVARIANCE_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
)
from supervision.detection.core import Detections
from supervision.draw.color import Color
from supervision.draw.primitives import (
    draw_filled_polygon,
    draw_filled_rectangle,
    draw_image,
    draw_line,
    draw_rectangle,
    draw_rounded_rectangle,
    draw_text,
)
from supervision.geometry.core import Point, Position, Rect
from supervision.image.conversion import (
    _palette_index_patch,
    cv2_to_pillow,
    ensure_cv2_image_for_class_method,
    ensure_cv2_image_for_standalone_function,
    images_to_cv2,
    pillow_to_cv2,
)
from supervision.image.ops import _overlay_image
from supervision.key_points.annotators import (
    EdgeAnnotator,
    VertexAnnotator,
    VertexEllipseAreaAnnotator,
    VertexEllipseHaloAnnotator,
)
from supervision.key_points.core import KeyPoints


def _make_detections(*boxes: tuple[int, int, int, int], **fields: Any) -> Detections:
    """Build float32 detections, one (2, 2, 12, 12) box of class 0 by default."""
    boxes = boxes or ((2, 2, 12, 12),)
    fields.setdefault("class_id", np.zeros(len(boxes), dtype=int))
    return Detections(xyxy=np.array(boxes, dtype=np.float32), **fields)


def _make_mask(region: tuple[slice, slice]) -> npt.NDArray[np.bool_]:
    """Build one 20x20 mask that is set inside `region`."""
    mask = np.zeros((1, 20, 20), dtype=bool)
    mask[0][region] = True
    return mask


def _make_key_points() -> KeyPoints:
    """Build one skeleton with two points on a horizontal line."""
    return KeyPoints(xy=np.array([[[5, 5], [12, 5]]], dtype=np.float32))


def _make_one_pixel_icon() -> npt.NDArray[np.uint8]:
    """Build a 2x2 BGRA icon with a single opaque pixel."""
    icon = np.zeros((2, 2, 4), dtype=np.uint8)
    icon[0, 0, 3] = 255
    return icon


def _annotate_custom(
    scene: Image.Image | npt.NDArray[np.uint8],
    draw: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
) -> None:
    """Run `draw` on `scene` the way a user-defined annotator would."""

    class _CustomAnnotator:
        @ensure_cv2_image_for_class_method
        def annotate(self, scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
            """Forward the converted scene to `draw`."""
            return draw(scene)

    _CustomAnnotator().annotate(scene)


def _draw_covariance(
    scene: npt.NDArray[np.uint8] | Image.Image,
    annotator_type: type[VertexEllipseAreaAnnotator | VertexEllipseHaloAnnotator],
    count: int = 1,
    center: tuple[int, int] = (8, 8),
) -> None:
    """Draw `count` round covariance ellipses at `center` in one annotation call."""
    annotator_type(sigma=1.0, color=Color.BLACK).annotate(
        scene, _covariance_key_points(count, center)
    )


def _covariance_key_points(count: int, center: tuple[int, int]) -> KeyPoints:
    """Build `count` key points at `center`, each with a round 3-pixel covariance."""
    return KeyPoints(
        xy=np.tile(np.array(center, dtype=np.float32), (1, count, 1)),
        data={
            KEYPOINT_COVARIANCE_DATA_FIELD: np.tile(
                np.array([[9, 0], [0, 9]], dtype=np.float32), (1, count, 1, 1)
            )
        },
    )


def _draw_translucent_layers(scene: Image.Image) -> None:
    """Draw a 0.6-opacity band, then a 0.4-opacity ellipse on a transposed view.

    OpenCV draws the ellipse through a copy; the NumPy backend draws into the view.

    The ellipse is drawn at `(4, 14)` of the transposed scene, so it lands at `(14, 4)`
    inside the band, while its mirror image `(4, 14)` stays unpainted.
    """

    def draw(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Paint the band directly and the ellipse on the transposed view."""
        ColorAnnotator(color=Color.BLACK, opacity=0.6).annotate(
            array, _make_detections((0, 0, 20, 7))
        )
        _draw_covariance(array.T, VertexEllipseAreaAnnotator, center=(4, 14))
        return array

    _annotate_custom(scene, draw)


def _fill_faint_layers(scene: Image.Image, copy_last_two: bool) -> None:
    """Fill black at opacities 1/255, 1/255 and 128/255, maybe the last two on a copy.

    With `copy_last_two`, a custom annotator nested on a flipped view fills the last two
    layers, which OpenCV draws on one copy written back afterwards.
    """

    def fill(array: npt.NDArray[np.uint8], opacities: tuple[float, ...]) -> None:
        """Fill the whole `array` black once per opacity."""
        for opacity in opacities:
            draw_filled_rectangle(array, Rect(0, 0, 19, 19), Color.BLACK, opacity)

    def fill_later(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Fill the last two layers."""
        fill(array, (1 / 255, 128 / 255))
        return array

    def draw(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Fill the first layer, then the last two directly or on a flipped view."""
        fill(array, (1 / 255,))
        if copy_last_two:
            _annotate_custom(array[:, ::-1], fill_later)
        else:
            fill_later(array)
        return array

    _annotate_custom(scene, draw)


def _mark_from_nested_channel_view(scene: Image.Image) -> None:
    """Mark paint from a custom annotator nested on a strided `(H, W, 1)` view."""

    def mark(view: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Paint view pixel `(3, 3)` black and report it."""
        footprint = np.zeros(view.shape[:2], dtype=np.uint8)
        footprint[3, 3] = 255
        view[3, 3] = 0
        mark_annotation_coverage(view, footprint)
        return view

    def draw(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Run `mark` in a nested annotation on every second column of `array`."""
        _annotate_custom(array[:, ::2, np.newaxis], mark)
        return array

    _annotate_custom(scene, draw)


def _draw_black_image_on_channel_view(
    array: npt.NDArray[np.uint8],
) -> npt.NDArray[np.uint8]:
    """Overlay an opaque black image through an `(H, W, 1)` view of `array`."""
    draw_image(
        array[..., np.newaxis],
        np.zeros((4, 4, 3), dtype=np.uint8),
        1.0,
        Rect(2, 2, 4, 4),
    )
    return array


def _draw_two_frame_trace(scene: Image.Image) -> None:
    """Trace one tracked box that moves right between two frames."""
    annotator = TraceAnnotator(color=Color.BLACK, thickness=1)
    for box in ((1, 1, 3, 3), (9, 1, 11, 3)):
        annotator.annotate(scene, _make_detections(box, tracker_id=np.array([1])))


def _draw_nested_box(
    scene: Image.Image,
    select_view: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
    end: int,
) -> None:
    """Draw a box on `select_view(array)` from inside a custom annotator."""

    def draw(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Box the selected array and return the converted scene."""
        BoxAnnotator(color=Color.BLACK, thickness=1).annotate(
            select_view(array), _make_detections((2, 2, end, end))
        )
        return array

    _annotate_custom(scene, draw)


def _draw_on_view(
    scene: Image.Image,
    select_view: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
    draw: Callable[[npt.NDArray[np.uint8]], object],
) -> None:
    """Run `draw` on `select_view(array)` from inside a custom annotator."""

    def annotate(array: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """Draw on the selected view and return the converted scene."""
        draw(select_view(array))
        return array

    _annotate_custom(scene, annotate)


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


def test_pillow_to_cv2_matches_opencv_pixels_of_same_file(tmp_path: Path) -> None:
    """Match ``cv2.imread`` pixel values on disk for each tested Pillow mode.

    Grayscale comparisons use one of the three equal OpenCV channels. The 16-bit case
    keeps the high byte, as libpng's ``png_set_strip_16`` does.
    """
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
    scene = Image.new(mode, (20, 20), color=(0, 255))
    detections = _make_detections((2, 2, 17, 17))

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
    @pytest.mark.parametrize(
        ("draw", "pixels"),
        [
            pytest.param(
                lambda scene: BoxAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scene, Detections.empty()
                ),
                [(2, 7), (18, 18)],
                id="empty-annotation",
            ),
            pytest.param(
                lambda scene: MaskAnnotator(color=Color.BLACK, opacity=0).annotate(
                    scene, _make_detections(mask=_make_mask(np.s_[:, :]))
                ),
                [(2, 7), (18, 18)],
                id="zero-opacity-mask",
            ),
            pytest.param(
                lambda scene: BlurAnnotator(kernel_size=3).annotate(
                    scene, _make_detections()
                ),
                [(7, 7), (18, 18)],
                id="uniform-blur",
            ),
        ],
    )
    def test_keeps_translucent_la_pixels(
        self,
        draw: Callable[[Image.Image], object],
        pixels: list[tuple[int, int]],
    ) -> None:
        """Annotations that paint nothing new keep luminance and alpha."""
        scene = Image.new("La", (20, 20), color=(0, 128))

        draw(scene)

        assert [scene.getpixel(pixel) for pixel in pixels] == [(0, 128)] * len(pixels)

    @pytest.mark.parametrize(
        ("background", "opacity", "expected"),
        [
            pytest.param(
                (50, 128), 0.5, (50, 255), id="half-opacity-changed-turns-opaque"
            ),
            pytest.param((50, 128), 0.0001, (50, 128), id="rounded-noop-keeps-alpha"),
            pytest.param(
                (0, 128), 0.5, (0, 192), id="half-opacity-same-luminance-composites"
            ),
            pytest.param(
                (0, 128), 0.0001, (0, 128), id="rounded-same-luminance-keeps-alpha"
            ),
        ],
    )
    def test_blends_mask_on_la(
        self, background: tuple[int, int], opacity: float, expected: tuple[int, int]
    ) -> None:
        """A changed pixel turns opaque; a same-luminance one composites the opacity."""
        scene = Image.new("La", (20, 20), color=background)
        detections = _make_detections((0, 0, 20, 20), mask=_make_mask(np.s_[:, :]))

        MaskAnnotator(color=Color.BLACK, opacity=opacity).annotate(scene, detections)

        assert scene.getpixel((7, 7)) == expected

    @pytest.mark.parametrize(
        ("size", "draw", "painted", "alpha", "untouched"),
        [
            pytest.param(
                20,
                lambda scene: _draw_covariance(scene, VertexEllipseAreaAnnotator),
                [(8, 8)],
                102,
                [(18, 18)],
                id="covariance-area",
            ),
            pytest.param(
                20,
                lambda scene: _draw_covariance(scene, VertexEllipseHaloAnnotator),
                [(8, 8)],
                153,
                [(18, 18)],
                id="covariance-halo",
            ),
            pytest.param(
                20,
                lambda scene: _draw_covariance(scene, VertexEllipseAreaAnnotator, 2),
                [(8, 8)],
                102,
                [(18, 18)],
                id="stacked-areas-share-one-blend",
            ),
            pytest.param(
                20,
                lambda scene: _draw_covariance(scene, VertexEllipseHaloAnnotator, 2),
                [(8, 8)],
                214,
                [(18, 18)],
                id="stacked-halos-composite",
            ),
            pytest.param(
                20,
                _draw_translucent_layers,
                [(14, 4)],
                194,
                [(4, 14), (18, 18)],
                id="copied-paint-composites-over-earlier-paint",
            ),
            pytest.param(
                20,
                lambda scene: _fill_faint_layers(scene, copy_last_two=False),
                [(4, 4)],
                129,
                [],
                id="faint-layers-composite-directly",
            ),
            pytest.param(
                20,
                lambda scene: _fill_faint_layers(scene, copy_last_two=True),
                [(4, 4)],
                129,
                [],
                id="faint-layers-composite-alike-through-copy",
            ),
            pytest.param(
                20,
                _mark_from_nested_channel_view,
                [(6, 3)],
                255,
                [(18, 18)],
                id="nested-mark-on-strided-channel-view",
            ),
            pytest.param(
                20,
                lambda scene: VertexAnnotator(color=Color.BLACK, radius=2).annotate(
                    scene, _make_key_points()
                ),
                [(5, 5)],
                255,
                [(18, 18)],
                id="vertex",
            ),
            pytest.param(
                20,
                lambda scene: EdgeAnnotator(
                    color=Color.BLACK, edges=[(1, 2)], thickness=1
                ).annotate(scene, _make_key_points()),
                [(5, 5)],
                255,
                [(18, 18)],
                id="edge",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_rectangle(array, Rect(2, 2, 4, 4), Color.BLACK),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="rectangle-primitive",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_filled_rectangle(
                        array, Rect(2, 2, 4, 4), Color.BLACK
                    ),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="filled-rectangle-primitive",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_rounded_rectangle(
                        array, Rect(2, 2, 4, 4), Color.BLACK, 1
                    ),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="rounded-rectangle-primitive",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_filled_polygon(
                        array,
                        np.array([[2, 2], [6, 2], [6, 6], [2, 6]]),
                        Color.BLACK,
                    ),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="polygon-primitive",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_line(
                        array, Point(2, 2), Point(6, 2), Color.BLACK
                    ),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="line-primitive",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: draw_image(
                        array,
                        np.zeros((4, 4, 3), dtype=np.uint8),
                        1.0,
                        Rect(2, 2, 4, 4),
                    ),
                ),
                [(3, 3)],
                255,
                [(8, 8)],
                id="opaque-image-overlay",
            ),
            pytest.param(
                10,
                lambda scene: _annotate_custom(
                    scene, _draw_black_image_on_channel_view
                ),
                [(3, 3)],
                255,
                [(8, 8)],
                id="opaque-image-overlay-on-channel-view",
            ),
            pytest.param(
                10,
                # only the single opaque icon pixel may be painted
                lambda scene: _annotate_custom(
                    scene,
                    lambda array: _overlay_image(array, _make_one_pixel_icon(), (2, 2)),
                ),
                [(2, 2)],
                255,
                [(3, 3)],
                id="icon-overlay-respects-alpha",
            ),
            pytest.param(
                24,
                # the border reaches beyond the overlaid crop
                lambda scene: CropAnnotator(
                    scale_factor=1, border_color=Color.BLACK
                ).annotate(scene, _make_detections((10, 10, 14, 14))),
                [(9, 8)],
                255,
                [(20, 20)],
                id="crop-border",
            ),
            pytest.param(
                20,
                lambda scene: ComparisonAnnotator(color_1=Color.BLACK).annotate(
                    scene, _make_detections(class_id=None), Detections.empty()
                ),
                [(7, 7)],
                191,
                [(18, 18)],
                id="comparison",
            ),
            pytest.param(
                30,
                lambda scene: PercentageBarAnnotator(
                    width=8, height=4, color=Color.BLACK, position=Position.TOP_LEFT
                ).annotate(
                    scene,
                    _make_detections((10, 10, 20, 20), confidence=np.array([1.0])),
                ),
                [(5, 8)],
                255,
                [(25, 25)],
                id="percentage-bar",
            ),
            pytest.param(
                20,
                lambda scene: MaskAnnotator(color=Color.BLACK, opacity=0.5).annotate(
                    scene, _make_detections(mask=_make_mask(np.s_[2:12, 2:12]))
                ),
                [(7, 7)],
                128,
                [(18, 18)],
                id="mask",
            ),
            pytest.param(
                20,
                # the gap between the two boxes stays transparent
                lambda scene: ColorAnnotator(color=Color.BLACK, opacity=0.5).annotate(
                    scene, _make_detections((1, 1, 4, 4), (12, 12, 15, 15))
                ),
                [(2, 2), (13, 13)],
                128,
                [(8, 8)],
                id="color-boxes-preserve-gap",
            ),
            pytest.param(
                20,
                lambda scene: DotAnnotator(color=Color.BLACK, radius=2).annotate(
                    scene, _make_detections()
                ),
                [(7, 7)],
                255,
                [(18, 18)],
                id="dot",
            ),
            pytest.param(
                20,
                lambda scene: CircleAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scene, _make_detections()
                ),
                [(14, 7)],
                255,
                [(18, 18)],
                id="circle",
            ),
            pytest.param(
                20,
                lambda scene: BoxCornerAnnotator(
                    color=Color.BLACK, thickness=1
                ).annotate(scene, _make_detections()),
                [(2, 2)],
                255,
                [(18, 18)],
                id="box-corners",
            ),
            pytest.param(
                20,
                lambda scene: OrientedBoxAnnotator(
                    color=Color.BLACK, thickness=1
                ).annotate(
                    scene,
                    _make_detections(
                        data={
                            ORIENTED_BOX_COORDINATES: np.array(
                                [[[2, 2], [12, 2], [12, 12], [2, 12]]]
                            )
                        }
                    ),
                ),
                [(2, 7)],
                255,
                [(7, 7)],
                id="oriented-box",
            ),
            pytest.param(
                20,
                lambda scene: TriangleAnnotator(
                    color=Color.BLACK, base=6, height=6
                ).annotate(scene, _make_detections((5, 10, 15, 15))),
                [(10, 7)],
                255,
                [(18, 18)],
                id="triangle",
            ),
            pytest.param(
                24,
                lambda scene: EllipseAnnotator(
                    color=Color.BLACK, thickness=1, start_angle=0, end_angle=360
                ).annotate(scene, _make_detections((4, 4, 14, 14))),
                [(19, 14)],
                255,
                [(22, 22)],
                id="ellipse",
            ),
            pytest.param(
                20,
                lambda scene: PolygonAnnotator(color=Color.BLACK, thickness=1).annotate(
                    scene,
                    _make_detections(
                        (2, 2, 13, 13), mask=_make_mask(np.s_[2:13, 2:13])
                    ),
                ),
                [(2, 7)],
                255,
                [(7, 7)],
                id="mask-polygon",
            ),
            pytest.param(
                20,
                lambda scene: RoundBoxAnnotator(
                    color=Color.BLACK, thickness=1
                ).annotate(scene, _make_detections()),
                [(7, 2)],
                255,
                [(7, 7)],
                id="round-box",
            ),
            pytest.param(
                20,
                _draw_two_frame_trace,
                [(5, 2)],
                255,
                [(18, 18)],
                id="two-frame-trace",
            ),
            pytest.param(
                20,
                # only the outside of the protected box is painted
                lambda scene: BackgroundOverlayAnnotator(
                    color=Color.BLACK, opacity=0.5
                ).annotate(scene, _make_detections((4, 4, 12, 12))),
                [(2, 2)],
                128,
                [(7, 7)],
                id="background-overlay",
            ),
            pytest.param(
                20,
                lambda scene: BackgroundOverlayAnnotator().annotate(
                    scene,
                    _make_detections(mask=_make_mask(np.s_[6:10, 6:10])),
                ),
                [(2, 2), (5, 7)],
                128,
                [(7, 7)],
                id="background-overlay-mask",
            ),
            pytest.param(
                20,
                # the halo surrounds the mask and leaves its interior alone
                lambda scene: HaloAnnotator(
                    color=Color.RED, opacity=0.5, kernel_size=3
                ).annotate(
                    scene,
                    _make_detections(
                        (6, 6, 10, 10), mask=_make_mask(np.s_[6:10, 6:10])
                    ),
                ),
                [(5, 7)],
                128,
                [(7, 7), (18, 18)],
                id="halo",
            ),
            pytest.param(
                20,
                lambda scene: _draw_nested_box(scene, lambda array: array[5:, 5:], 10),
                [(7, 10)],
                255,
                [(2, 5)],
                id="nested-offset-view",
            ),
            pytest.param(
                20,
                lambda scene: _draw_nested_box(scene, lambda array: array[::2, ::2], 7),
                [(4, 8)],
                255,
                [(5, 8)],
                id="nested-strided-view",
            ),
            pytest.param(
                20,
                lambda scene: _draw_nested_box(
                    scene, lambda array: np.zeros((20, 20), dtype=np.uint8), 12
                ),
                [],
                255,
                [(2, 7)],
                id="nested-unrelated-scratch",
            ),
            pytest.param(
                10,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: draw_rectangle(view, Rect(2, 2, 4, 4), Color.BLACK),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="rectangle-primitive-on-channel-view",
            ),
            pytest.param(
                10,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array.reshape(*array.shape, 1),
                    lambda view: draw_rectangle(view, Rect(2, 2, 4, 4), Color.BLACK),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="rectangle-primitive-on-reshaped-channel-view",
            ),
            pytest.param(
                10,
                # odd columns are outside the view and stay transparent
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, ::2, np.newaxis],
                    lambda view: draw_rectangle(view, Rect(2, 2, 4, 4), Color.BLACK),
                ),
                [(4, 2)],
                255,
                [(3, 2), (8, 8)],
                id="rectangle-primitive-on-strided-channel-view",
            ),
            pytest.param(
                10,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array.reshape(*array.shape, 1),
                    lambda view: draw_filled_rectangle(
                        view, Rect(2, 2, 4, 4), Color.BLACK, opacity=0.5
                    ),
                ),
                [(4, 4)],
                128,
                [(8, 8)],
                id="translucent-fill-on-channel-view",
            ),
            pytest.param(
                10,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: draw_rounded_rectangle(
                        view, Rect(2, 2, 4, 4), Color.BLACK, 1
                    ),
                ),
                [(4, 2)],
                255,
                [(8, 8)],
                id="rounded-rectangle-primitive-on-channel-view",
            ),
            pytest.param(
                10,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: _overlay_image(
                        view, np.zeros((4, 4, 3), dtype=np.uint8), (2, 2)
                    ),
                ),
                [(3, 3)],
                255,
                [(8, 8)],
                id="image-overlay-on-channel-view",
            ),
            pytest.param(
                10,
                # only the single opaque icon pixel may be painted
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: _overlay_image(view, _make_one_pixel_icon(), (2, 2)),
                ),
                [(2, 2)],
                255,
                [(3, 3)],
                id="icon-overlay-on-channel-view-respects-alpha",
            ),
            pytest.param(
                20,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: MaskAnnotator(color=Color.BLACK, opacity=0.5).annotate(
                        view, _make_detections(mask=_make_mask(np.s_[2:12, 2:12]))
                    ),
                ),
                [(7, 7)],
                128,
                [(18, 18)],
                id="mask-on-channel-view",
            ),
            pytest.param(
                20,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: ColorAnnotator(
                        color=Color.BLACK, opacity=0.5
                    ).annotate(view, _make_detections((1, 1, 4, 4), (12, 12, 15, 15))),
                ),
                [(2, 2), (13, 13)],
                128,
                [(8, 8)],
                id="color-boxes-on-channel-view",
            ),
            pytest.param(
                20,
                lambda scene: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: ComparisonAnnotator(color_1=Color.BLACK).annotate(
                        view, _make_detections(class_id=None), Detections.empty()
                    ),
                ),
                [(7, 7)],
                191,
                [(18, 18)],
                id="comparison-on-channel-view",
            ),
        ],
    )
    def test_paints_same_luminance_on_la(
        self,
        size: int,
        draw: Callable[[Image.Image], object],
        painted: list[tuple[int, int]],
        alpha: int,
        untouched: list[tuple[int, int]],
    ) -> None:
        """Black paint on a black scene gives only covered pixels the paint's alpha."""
        scene = Image.new("La", (size, size), color=(0, 0))

        draw(scene)

        pixels = [scene.getpixel(pixel) for pixel in [*painted, *untouched]]
        assert pixels == [(0, alpha)] * len(painted) + [(0, 0)] * len(untouched)

    @pytest.mark.parametrize(
        ("region", "expected"),
        [
            pytest.param(np.s_[:, :], (3, 3), id="full-scene"),
            pytest.param(np.s_[2:18:2, 2:18:2], (8, 8), id="strided-view"),
            pytest.param(np.s_[:, :, np.newaxis], (3, 3), id="singleton-channel-view"),
        ],
    )
    def test_custom_opencv_coverage_is_visible_on_la(
        self, region: tuple[slice | None, ...], expected: tuple[int, int]
    ) -> None:
        """Explicit coverage exposes same-luminance OpenCV paint on scene views."""

        def draw(scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
            """Draw on a copied view and report the exact footprint."""
            view = scene[region]
            drawable = view.copy()
            footprint = np.zeros(view.shape[:2], dtype=np.uint8)
            cv2.circle(drawable, (3, 3), 1, (0,), -1)
            cv2.circle(footprint, (3, 3), 1, (255,), -1)
            view[:] = drawable
            mark_annotation_coverage(view, footprint)
            return scene

        scene = Image.new("La", (20, 20), color=(0, 0))

        _annotate_custom(scene, draw)

        assert scene.getpixel(expected) == (0, 255)
        assert scene.getpixel((19, 19)) == (0, 0)

    def test_stacked_area_edges_composite_on_la(self) -> None:
        """Antialiased edges of stacked areas in one overlay composite like paint."""
        annotator = VertexEllipseAreaAnnotator(
            sigma=1.0, color=Color.BLACK, opacity=1.0
        )
        single = Image.new("La", (20, 20), color=(0, 0))
        annotator.annotate(single, _covariance_key_points(1, (8, 8)))
        one = np.asarray(single.getchannel("a"), dtype=np.float64)
        stacked = Image.new("La", (20, 20), color=(0, 0))

        annotator.annotate(stacked, _covariance_key_points(2, (8, 8)))

        expected = np.rint(255 - (255 - one) ** 2 / 255)
        np.testing.assert_array_equal(np.asarray(stacked.getchannel("a")), expected)

    def test_custom_coverage_ignores_unrelated_scratch(self) -> None:
        """A scratch array cannot mark pixels in the active Pillow scene."""

        def draw(scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
            """Report a footprint for a separate scratch image."""
            scratch = np.zeros_like(scene)
            mark_annotation_coverage(scratch, np.ones_like(scratch))
            return scene

        scene = Image.new("La", (10, 10), color=(0, 0))

        _annotate_custom(scene, draw)

        assert scene.getpixel((3, 3)) == (0, 0)

    def test_custom_coverage_leaves_numpy_scene_unchanged(self) -> None:
        """Reporting coverage outside a Pillow annotation does not modify the scene."""
        scene = np.zeros((4, 4), dtype=np.uint8)
        mask = np.ones((4, 4), dtype=bool)

        mark_annotation_coverage(scene, mask)

        np.testing.assert_array_equal(scene, np.zeros((4, 4), dtype=np.uint8))

    def test_custom_coverage_restores_outer_context_after_failure(self) -> None:
        """A failed nested annotation does not lose the outer coverage context."""

        def fail(scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
            """Fail after recording nested coverage."""
            mark_annotation_coverage(scene, np.ones(scene.shape, dtype=bool))
            raise RuntimeError("nested failure")

        def draw(scene: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
            """Record an outer footprint after a nested failure."""
            try:
                _annotate_custom(Image.new("La", (2, 2), (0, 0)), fail)
            except RuntimeError:
                mask = np.zeros(scene.shape, dtype=bool)
                mask[1, 1] = True
                mark_annotation_coverage(scene, mask)
            return scene

        scene = Image.new("La", (4, 4), color=(0, 0))

        _annotate_custom(scene, draw)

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
        scene = np.zeros((2, 2), dtype=np.uint8)

        with pytest.raises(ValueError, match="Coverage mask"):
            mark_annotation_coverage(scene, mask)

    @pytest.mark.parametrize(
        "draw",
        [
            pytest.param(
                lambda scene, color: LabelAnnotator(
                    color=color, text_color=color
                ).annotate(scene, _make_detections((10, 30, 40, 50)), labels=["A"]),
                id="label",
            ),
            pytest.param(
                lambda scene, color: _annotate_custom(
                    scene,
                    lambda array: draw_text(
                        array, "A", Point(30, 30), text_color=color
                    ),
                ),
                id="text-primitive",
            ),
            pytest.param(
                lambda scene, color: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: draw_text(view, "A", Point(30, 30), text_color=color),
                ),
                id="text-primitive-on-channel-view",
            ),
        ],
    )
    def test_same_luminance_text_is_visible_on_la(
        self, draw: Callable[[Image.Image, Color], object]
    ) -> None:
        """Black text on transparent black has the opacity of white ink on black."""
        scene = Image.new("La", (60, 60), color=(0, 0))
        reference = Image.new("L", (60, 60), color=0)

        draw(scene, Color.BLACK)
        draw(reference, Color.WHITE)

        expected = np.asarray(reference)
        assert expected.any()
        np.testing.assert_array_equal(np.asarray(scene)[..., 1], expected)

    @pytest.mark.parametrize(
        "annotate",
        [
            pytest.param(
                lambda annotator, scene, detections: annotator.annotate(
                    scene, detections
                ),
                id="scene",
            ),
            pytest.param(
                lambda annotator, scene, detections: _draw_on_view(
                    scene,
                    lambda array: array[:, :, np.newaxis],
                    lambda view: annotator.annotate(view, detections),
                ),
                id="channel-view",
            ),
        ],
    )
    def test_same_luminance_heat_map_is_visible_on_la(
        self, annotate: Callable[[HeatMapAnnotator, Image.Image, Detections], object]
    ) -> None:
        """A heat-map overlay marks its active area without replaying the frame."""
        scene = Image.new("La", (20, 20), color=(51, 170))
        detections = _make_detections((6, 6, 10, 10), class_id=None)
        annotator = HeatMapAnnotator(
            opacity=0.5, radius=2, kernel_size=None, top_hue=0, low_hue=0
        )

        annotate(annotator, scene, detections)

        assert scene.getpixel((8, 10)) == (63, 213)
        assert scene.getpixel((18, 18)) == (51, 170)
        assert annotator.heat_mask is not None
        assert annotator.heat_mask[10, 8] == 1

    @pytest.mark.parametrize("alpha", [0, 128])
    def test_same_luminance_box_is_visible_on_la(self, alpha: int) -> None:
        """Drawing black makes the box opaque without changing untouched pixels."""
        scene = Image.new("La", (20, 20), color=(0, alpha))

        _draw_box(scene, Color.BLACK)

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
        scene = make_scene()
        detections = _make_detections()

        BoxAnnotator(thickness=1).annotate(scene=scene, detections=detections)

        assert scene.getpixel((18, 18)) == background
        assert scene.getpixel((7, 7)) == background

    def test_scales_drawn_pixels_back_to_16_bits(self) -> None:
        """A white box drawn on a 16-bit scene is stored at the 16-bit maximum."""
        scene = Image.fromarray(np.full((20, 20), 40000, dtype=np.uint16))
        detections = _make_detections()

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
    detections = _make_detections()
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
