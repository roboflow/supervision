"""Characterize contiguous NumPy scene layouts across drawing operations."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision as sv
from supervision import _cv2 as cv2
from supervision.annotators.base import BaseAnnotator
from supervision.config import KEYPOINT_COVARIANCE_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.draw.primitives import (
    draw_filled_polygon,
    draw_filled_rectangle,
    draw_image,
    draw_polygon,
    draw_text,
)
from supervision.image.ops import _overlay_image
from supervision.key_points.angles import JointAngle
from supervision.key_points.annotators import BaseKeyPointAnnotator

Scene = npt.NDArray[np.uint8]
Draw = Callable[[Scene], Scene]

SIZE = 64
LAYOUTS = (
    "gray-2d",
    "gray-3d",
    "bgr",
    "bgra-opaque",
    "bgra-transparent",
    "bgra-mixed-alpha",
)
COLOR = sv.Color(r=230, g=150, b=205)
SECOND_COLOR = sv.Color(r=130, g=228, b=175)
PALETTE = sv.ColorPalette([COLOR, SECOND_COLOR])
BOXES = np.array([[12, 17, 26, 32], [36, 33, 50, 48]])
POLYGON = np.array([[0, 0], [13, 1], [10, 11], [1, 13]], dtype=np.int_)


class _Factory(Protocol):
    """Construct a fresh draw function, defaulting to full opacity."""

    def __call__(self, opacity: float = 1.0, /) -> Draw:
        """Bind the fixed payload at the selected opacity."""
        ...


@dataclass(frozen=True)
class _Drawer:
    """Store the measured contract and construct a fresh drawer for each run."""

    factory: _Factory
    returns_same_object: bool = True
    opacities: tuple[float, ...] = (1.0,)
    gray_atol: int = 0
    opaque_atol: int = 0
    opaque_alpha_atol: int = 0
    output_hw: tuple[int, int] = (SIZE, SIZE)
    gray_to_bgr: bool = False
    pad_x: int = 0


def _detections(dx: int = 0, dy: int = 0) -> sv.Detections:
    """Provide two labeled boxes with masks, oriented corners, and track IDs."""
    boxes = BOXES + np.array([dx, dy, dx, dy])
    masks = np.zeros((len(boxes), SIZE, SIZE), dtype=bool)
    for mask, (x1, y1, x2, y2) in zip(masks, boxes):
        mask[y1:y2, x1:x2] = True
    corners = boxes[:, [0, 1, 2, 1, 2, 3, 0, 3]].reshape(-1, 4, 2)
    corners[:, 0, 0] += 2
    corners[:, 2, 0] -= 2
    return sv.Detections(
        xyxy=boxes.astype(float),
        mask=masks,
        class_id=np.array([0, 1]),
        confidence=np.array([0.75, 0.5]),
        tracker_id=np.array([1, 2]),
        data={ORIENTED_BOX_COORDINATES: corners},
    )


def _detection_draw(annotator: BaseAnnotator) -> Draw:
    """Bind the fixed detections to an annotator."""
    return partial(annotator.annotate, detections=_detections())


def _keypoint_draw(annotator: BaseKeyPointAnnotator | sv.VertexLabelAnnotator) -> Draw:
    """Bind a three-point skeleton with visible vertices and covariances."""
    points = sv.KeyPoints(
        xy=np.array([[[13.0, 22.0], [30.0, 31.0], [44.0, 17.0]]]),
        class_id=np.array([0]),
        visible=np.array([[True, True, True]]),
        data={
            KEYPOINT_COVARIANCE_DATA_FIELD: np.tile(
                [[16.0, 2.0], [2.0, 9.0]], (1, 3, 1, 1)
            )
        },
    )
    return partial(annotator.annotate, key_points=points)


def _trace() -> Draw:
    """Seed each track with a prior position so the next frame draws a trail."""
    annotator = sv.TraceAnnotator(color=PALETTE, thickness=2)
    annotator.annotate(_layout("bgr"), _detections(dx=-5, dy=-4))
    return _detection_draw(annotator)


def _comparison(opacity: float = 1.0) -> Draw:
    """Compare two overlapping sets of detections at the given opacity."""
    annotator = sv.ComparisonAnnotator(
        color_1=COLOR,
        color_2=SECOND_COLOR,
        color_overlap=sv.Color(201, 202, 220),
        opacity=opacity,
    )
    return partial(
        annotator.annotate, detections_1=_detections(), detections_2=_detections(dx=5)
    )


def _line_zone() -> Draw:
    """Draw a line zone after one tracked box crosses it."""
    counter = sv.LineZone(
        sv.Point(7, 34), sv.Point(57, 34), triggering_anchors=(sv.Position.CENTER,)
    )
    counter.trigger(_detections())
    counter.trigger(_detections(dy=12))
    assert counter.in_count + counter.out_count == 1
    annotator = sv.LineZoneAnnotator(
        color=COLOR,
        text_color=SECOND_COLOR,
        thickness=1,
        text_thickness=1,
        text_scale=0.35,
        text_padding=2,
        custom_in_text="I",
        custom_out_text="O",
    )
    return partial(annotator.annotate, line_counter=counter)


def _icon(_opacity: float = 1.0, *, path: Path | None = None) -> Draw:
    """Bind the generated RGBA icon and detections to the annotator."""
    assert path is not None
    annotator = sv.IconAnnotator(icon_resolution_wh=(8, 8))
    return partial(annotator.annotate, detections=_detections(), icon_path=str(path))


def _draw_twice(draw: Callable[[Scene, int, int], Scene]) -> Draw:
    """Apply a primitive in two disjoint regions inside the scene."""

    def draw_pair(scene: Scene) -> Scene:
        """Return the scene after drawing the second region."""
        scene = draw(scene, 12, 17)
        return draw(scene, 36, 33)

    return draw_pair


OVERLAY = np.full((8, 8, 4), (*COLOR.as_bgr(), 192), dtype=np.uint8)
OPACITIES = (1.0, 0.5)
DRAWERS = [
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.BoxAnnotator(color=PALETTE))), id="box"
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.OrientedBoxAnnotator(color=PALETTE))),
        id="oriented-box",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.OrientedBoxAnnotator(color=PALETTE, show_chevron=True)
            )
        ),
        id="oriented-box-chevron",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _detection_draw(
                sv.MaskAnnotator(color=PALETTE, opacity=opacity)
            ),
            opacities=OPACITIES,
        ),
        id="mask",
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.PolygonAnnotator(color=PALETTE))),
        id="polygon",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _detection_draw(
                sv.ColorAnnotator(color=PALETTE, opacity=opacity)
            ),
            opacities=OPACITIES,
        ),
        id="color",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _detection_draw(
                sv.HaloAnnotator(color=PALETTE, opacity=opacity, kernel_size=7)
            ),
            opacities=OPACITIES,
        ),
        id="halo",
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.EllipseAnnotator(color=PALETTE))),
        id="ellipse",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.BoxCornerAnnotator(color=PALETTE, corner_length=5)
            )
        ),
        id="box-corner",
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.CircleAnnotator(color=PALETTE))),
        id="circle",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.DotAnnotator(
                    color=PALETTE, outline_thickness=1, outline_color=SECOND_COLOR
                )
            )
        ),
        id="dot",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.LabelAnnotator(
                    color=PALETTE, text_color=COLOR, text_scale=0.4, text_padding=2
                )
            )
        ),
        id="label",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.RichLabelAnnotator(
                    color=PALETTE, text_color=COLOR, font_size=10, text_padding=2
                )
            )
        ),
        id="rich-label",
    ),
    # Alpha compositing and the BGR paste round differently by one unit.
    pytest.param(_Drawer(_icon, opaque_atol=1), id="icon"),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.BlurAnnotator(kernel_size=3))),
        id="blur",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.BlurAnnotator(kernel_size=3, use_mask=True)
            )
        ),
        id="blur-use-mask",
    ),
    pytest.param(_Drawer(lambda _=1.0: _trace()), id="trace"),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _detection_draw(
                sv.HeatMapAnnotator(opacity=opacity, radius=8, kernel_size=5)
            ),
            opacities=OPACITIES,
        ),
        id="heat-map",
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.PixelateAnnotator(pixel_size=3))),
        id="pixelate",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.PixelateAnnotator(pixel_size=3, use_mask=True)
            )
        ),
        id="pixelate-use-mask",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.TriangleAnnotator(color=PALETTE, base=10, height=8)
            )
        ),
        id="triangle",
    ),
    pytest.param(
        _Drawer(lambda _=1.0: _detection_draw(sv.RoundBoxAnnotator(color=PALETTE))),
        id="round-box",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.PercentageBarAnnotator(
                    color=PALETTE,
                    border_color=SECOND_COLOR,
                    height=5,
                    width=16,
                    border_thickness=1,
                )
            )
        ),
        id="percentage-bar",
    ),
    # Linear interpolation can round differently for different channel counts.
    pytest.param(
        _Drawer(
            lambda _=1.0: _detection_draw(
                sv.CropAnnotator(border_color=PALETTE, scale_factor=1.5)
            ),
            gray_atol=1,
            opaque_atol=1,
        ),
        id="crop",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _detection_draw(
                sv.BackgroundOverlayAnnotator(color=COLOR, opacity=opacity)
            ),
            opacities=OPACITIES,
        ),
        id="background-overlay",
    ),
    pytest.param(_Drawer(_comparison, opacities=OPACITIES), id="comparison"),
    pytest.param(
        _Drawer(lambda _=1.0: _keypoint_draw(sv.VertexAnnotator(color=COLOR))),
        id="vertex",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _keypoint_draw(
                sv.EdgeAnnotator(color=COLOR, edges=[(1, 2), (2, 3)])
            )
        ),
        id="edge",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _keypoint_draw(
                sv.VertexEllipseAreaAnnotator(color=COLOR, sigma=2.0, opacity=opacity)
            ),
            opacities=OPACITIES,
        ),
        id="vertex-ellipse-area",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _keypoint_draw(
                sv.VertexEllipseOutlineAnnotator(color=COLOR, sigma=2.0)
            )
        ),
        id="vertex-ellipse-outline",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _keypoint_draw(
                sv.VertexEllipseHaloAnnotator(color=COLOR, sigma=2.0, opacity=opacity)
            ),
            opacities=OPACITIES,
        ),
        id="vertex-ellipse-halo",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _keypoint_draw(
                sv.VertexLabelAnnotator(
                    color=COLOR,
                    text_color=SECOND_COLOR,
                    text_padding=2,
                    text_scale=0.35,
                )
            )
        ),
        id="vertex-label",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _keypoint_draw(
                sv.JointAngleAnnotator(
                    angles=[JointAngle("elbow", 0, 1, 2)],
                    color=COLOR,
                    radius=8,
                    show_value=False,
                )
            )
        ),
        id="joint-angle",
    ),
    # Drawing the count text can round differently at antialiased edges.
    pytest.param(_Drawer(lambda _=1.0: _line_zone(), opaque_atol=1), id="line-zone"),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _draw_twice(
                lambda scene, x, y: draw_filled_rectangle(
                    scene, sv.Rect(x, y, 12, 10), COLOR, opacity=opacity
                )
            ),
            opacities=OPACITIES,
        ),
        id="draw-filled-rectangle",
    ),
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _draw_twice(
                lambda scene, x, y: draw_filled_polygon(
                    scene,
                    POLYGON + np.array([x, y], dtype=np.int_),
                    COLOR,
                    opacity=opacity,
                )
            ),
            opacities=OPACITIES,
        ),
        id="draw-filled-polygon",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _draw_twice(
                lambda scene, x, y: draw_polygon(
                    scene, POLYGON + np.array([x, y], dtype=np.int_), COLOR
                )
            )
        ),
        id="draw-polygon",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: _draw_twice(
                lambda scene, x, y: draw_text(
                    scene,
                    "Ab",
                    sv.Point(x, y),
                    text_color=COLOR,
                    text_scale=0.4,
                    text_padding=2,
                )
            )
        ),
        id="draw-text",
    ),
    # Image paste writes into the original scene and retains its channel layout.
    pytest.param(
        _Drawer(
            lambda opacity=1.0: _draw_twice(
                lambda scene, x, y: draw_image(
                    scene, OVERLAY, opacity, sv.Rect(x, y, 8, 8)
                )
            ),
            opacities=OPACITIES,
        ),
        id="draw-image",
    ),
    # Tint allocates a new array and expands either gray layout to BGR.
    pytest.param(
        _Drawer(
            lambda opacity=1.0: partial(sv.tint_image, color=COLOR, opacity=opacity),
            returns_same_object=False,
            opacities=OPACITIES,
            gray_to_bgr=True,
        ),
        id="tint-image",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: partial(sv.scale_image, scale_factor=0.5),
            returns_same_object=False,
            gray_atol=1,
            opaque_atol=1,
            output_hw=(32, 32),
        ),
        id="scale-image",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: partial(sv.resize_image, resolution_wh=(32, 32)),
            returns_same_object=False,
            gray_atol=1,
            opaque_atol=1,
            output_hw=(32, 32),
        ),
        id="resize-image",
    ),
    pytest.param(
        _Drawer(
            lambda _=1.0: partial(sv.letterbox_image, resolution_wh=(40, 32)),
            returns_same_object=False,
            gray_atol=1,
            opaque_atol=1,
            output_hw=(32, 40),
            pad_x=4,
        ),
        id="letterbox-image",
    ),
    # Direct overlay retains the input object and layout. Its two blends can round
    # differently by one unit.
    pytest.param(
        _Drawer(
            lambda _=1.0: _draw_twice(
                lambda scene, x, y: _overlay_image(scene, OVERLAY, (x, y))
            ),
            opaque_atol=1,
        ),
        id="overlay-image",
    ),
]

# These cells have dedicated tests for behavior that differs from the indicated
# general invariant.
DEDICATED_CONTRACTS = {
    # Heat map, icon, and image pastes draw in luminance (TestGrayUsesLuminance).
    "gray": {
        ("heat-map", 1.0),
        ("heat-map", 0.5),
        ("icon", 1.0),
        ("draw-image", 1.0),
        ("draw-image", 0.5),
        ("overlay-image", 1.0),
    },
    # Filtering preserves zero alpha (TestFilterAlpha). Crop interiors inherit
    # source alpha while borders paint (TestCropAlpha).
    "transparent-gain": {
        ("blur", 1.0),
        ("blur-use-mask", 1.0),
        ("pixelate", 1.0),
        ("pixelate-use-mask", 1.0),
        ("crop", 1.0),
    },
    # Equal faint coverage rounds to different BGR changes depending on the
    # backdrop, so the halo is checked against two backdrops (TestHaloCoverage).
    "transparent-untouched": {("vertex-ellipse-halo", 1.0)},
    # Filtering can lower alpha by averaging nearby pixels (TestFilterAlpha).
    "mixed-gain": {
        ("blur", 1.0),
        ("blur-use-mask", 1.0),
        ("pixelate", 1.0),
        ("pixelate-use-mask", 1.0),
    },
}


def _cases(
    invariant: str = "",
    *,
    resized: bool | None = None,
    allocated: bool = False,
    only: Iterable[str] | None = None,
) -> list[object]:
    """Expand each drawer's opacity cases for a general invariant.

    With ``only`` set, select the listed drawers' cells with a dedicated contract for
    ``invariant``.
    """
    cases: list[object] = []
    dedicated = DEDICATED_CONTRACTS.get(invariant, set())
    for parameter in DRAWERS:
        (drawer,) = parameter.values
        assert isinstance(drawer, _Drawer)
        if only is not None and str(parameter.id) not in only:
            continue
        if resized is not None and (drawer.output_hw != (SIZE, SIZE)) != resized:
            continue
        if allocated and drawer.returns_same_object:
            continue
        for opacity in drawer.opacities:
            if only is not None:
                if (parameter.id, opacity) not in dedicated:
                    continue
            elif (parameter.id, opacity) in dedicated:
                continue
            case_id = parameter.id
            if len(drawer.opacities) > 1:
                case_id = f"{case_id}-opacity-{opacity:g}"
            cases.append(pytest.param(drawer, opacity, id=case_id))
    return cases


def _layout(layout: str) -> Scene:
    """Build a contiguous scene with reproducible, nonzero hidden colors."""
    bgr = np.random.default_rng(42).integers(
        5, 105, size=(SIZE, SIZE, 3), dtype=np.uint8
    )
    if layout == "bgr":
        return bgr
    if layout == "gray-2d":
        return cast(Scene, bgr[..., 0].copy())
    if layout == "gray-3d":
        return cast(Scene, bgr[..., :1].copy())

    if layout == "bgra-mixed-alpha":
        alpha = np.linspace(0, 255, SIZE, dtype=np.uint8)
        alpha[[1, 31, 32, -2]] = (1, 127, 128, 254)
    else:
        alpha = np.full(SIZE, 255 if layout == "bgra-opaque" else 0, dtype=np.uint8)
    return np.dstack((bgr, np.broadcast_to(alpha, (SIZE, SIZE))))


def _run(drawer: _Drawer, layout: str, opacity: float) -> tuple[Scene, Scene]:
    """Draw on a fresh scene and return the input object and the output."""
    scene = _layout(layout)
    return scene, drawer.factory(opacity)(scene)


def _bgr_reference(drawer: _Drawer, opacity: float) -> Scene:
    """Draw the same payload with a fresh drawer on the BGR reference."""
    return _run(drawer, "bgr", opacity)[1]


def _touched(drawer: _Drawer, opacity: float) -> npt.NDArray[np.bool_]:
    """Locate drawn pixels using the difference between the two BGR scenes."""
    touched = np.any(_bgr_reference(drawer, opacity) != _layout("bgr"), axis=-1)
    assert touched.any(), "The fixed payload must draw on the BGR reference"
    return cast(npt.NDArray[np.bool_], touched)


@pytest.fixture
def drawer(drawer_case: _Drawer, tmp_path_factory: pytest.TempPathFactory) -> _Drawer:
    """Supply the icon drawer with a PNG created in pytest's temporary directory."""
    if drawer_case.factory is not _icon:
        return drawer_case
    path = tmp_path_factory.mktemp("scene-icon") / "icon.png"
    Image.new("RGBA", (8, 8), (*COLOR.as_rgb(), 192)).save(path)
    return replace(drawer_case, factory=partial(_icon, path=path))


class TestSameObjectShapeDtype:
    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases())
    def test_return_contract(
        self, drawer: _Drawer, opacity: float, layout: str
    ) -> None:
        """Return the expected object, channel layout, dimensions, and dtype."""
        # given
        channels = _layout(layout).shape[2:]
        if drawer.gray_to_bgr and layout.startswith("gray-"):
            channels = (3,)

        # when
        scene, result = _run(drawer, layout, opacity)

        # then
        assert result.shape == (*drawer.output_hw, *channels)
        assert result.dtype == scene.dtype == np.uint8
        assert (result is scene) is drawer.returns_same_object

    @pytest.mark.parametrize("layout", LAYOUTS)
    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases(allocated=True))
    def test_allocated_outputs_preserve_input(
        self, drawer: _Drawer, opacity: float, layout: str
    ) -> None:
        """Keep the input identical whenever the drawer returns a new array."""
        # given
        original = _layout(layout)

        # when
        scene, _ = _run(drawer, layout, opacity)

        # then
        np.testing.assert_array_equal(scene, original)


class TestGrayEqualsBlueChannel:
    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases("gray"))
    def test_gray_2d_matches_blue(self, drawer: _Drawer, opacity: float) -> None:
        """Draw the same blue values on a two-dimensional gray scene."""
        # given
        expected = _bgr_reference(drawer, opacity)[..., 0]

        # when
        _, result = _run(drawer, "gray-2d", opacity)

        # then
        blue = result[..., 0] if drawer.gray_to_bgr else result
        np.testing.assert_allclose(blue, expected, rtol=0, atol=drawer.gray_atol)

    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases("gray"))
    def test_gray_3d_matches_blue(self, drawer: _Drawer, opacity: float) -> None:
        """Draw the same blue values on a single-channel three-dimensional scene."""
        # given
        expected = _bgr_reference(drawer, opacity)[..., 0]

        # when
        _, result = _run(drawer, "gray-3d", opacity)

        # then
        np.testing.assert_allclose(
            result[..., 0], expected, rtol=0, atol=drawer.gray_atol
        )


class TestOpaqueBgraMatchesBgr:
    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases("opaque-color"))
    def test_matches_bgr_colors(self, drawer: _Drawer, opacity: float) -> None:
        """Match drawing colors when the BGRA input is fully opaque."""
        # given
        expected = _bgr_reference(drawer, opacity)

        # when
        _, result = _run(drawer, "bgra-opaque", opacity)

        # then
        np.testing.assert_allclose(
            result[..., :3], expected, rtol=0, atol=drawer.opaque_atol
        )

    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases())
    def test_keeps_opaque_content(self, drawer: _Drawer, opacity: float) -> None:
        """Preserve opaque content to rounding precision and keep borders clear."""
        # given
        height, width = drawer.output_hw
        expected = np.zeros((height, width), dtype=np.uint8)
        expected[:, drawer.pad_x : width - drawer.pad_x] = 255

        # when
        _, result = _run(drawer, "bgra-opaque", opacity)

        # then
        alpha = result[..., 3]
        np.testing.assert_array_equal(alpha == 0, expected == 0)
        np.testing.assert_allclose(
            alpha, expected, rtol=0, atol=drawer.opaque_alpha_atol
        )


class TestTransparentBgra:
    @pytest.mark.parametrize(
        ("drawer_case", "opacity"), _cases("transparent-gain", resized=False)
    )
    def test_drawn_pixels_gain_alpha(self, drawer: _Drawer, opacity: float) -> None:
        """Give visible alpha to pixels changed by the BGR draw."""
        # given
        touched = _touched(drawer, opacity)

        # when
        _, result = _run(drawer, "bgra-transparent", opacity)

        # then
        assert np.all(result[..., 3][touched] > 0)

    @pytest.mark.parametrize(
        ("drawer_case", "opacity"), _cases("transparent-untouched", resized=False)
    )
    def test_untouched_pixels_keep_alpha_and_hidden_color(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Preserve zero alpha and hidden colors outside the BGR draw."""
        # given
        untouched = ~_touched(drawer, opacity)
        original = _layout("bgra-transparent")

        # when
        _, result = _run(drawer, "bgra-transparent", opacity)

        # then
        np.testing.assert_array_equal(result[untouched], original[untouched])

    @pytest.mark.parametrize(
        ("drawer_case", "opacity"), _cases("transparent-hidden", resized=False)
    )
    def test_hidden_colors_do_not_affect_visible_pixels(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Keep visible draw colors independent of the hidden source colors."""
        # given
        _, expected = _run(drawer, "bgra-transparent", opacity)
        scene = _layout("bgra-transparent")
        scene[..., :3] = 249 - scene[..., :3]

        # when
        result = drawer.factory(opacity)(scene)

        # then
        visible = (expected[..., 3] > 0) | (result[..., 3] > 0)
        np.testing.assert_array_equal(result[visible], expected[visible])

    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases(resized=True))
    def test_resizing_keeps_alpha_zero(self, drawer: _Drawer, opacity: float) -> None:
        """Keep resized colors hidden while interpolating them as usual."""
        # given
        expected = _bgr_reference(drawer, opacity)

        # when
        _, result = _run(drawer, "bgra-transparent", opacity)

        # then
        np.testing.assert_array_equal(result[..., 3], 0)
        np.testing.assert_allclose(
            result[..., :3], expected, rtol=0, atol=drawer.opaque_atol
        )


class TestMixedAlphaBgra:
    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases(resized=False))
    def test_untouched_pixels_are_bit_identical(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Preserve all channels outside both BGR changes and transparent coverage."""
        # given
        _, transparent = _run(drawer, "bgra-transparent", opacity)
        untouched = ~_touched(drawer, opacity) & (transparent[..., 3] == 0)
        original = _layout("bgra-mixed-alpha")

        # when
        _, result = _run(drawer, "bgra-mixed-alpha", opacity)

        # then
        np.testing.assert_array_equal(result[untouched], original[untouched])

    @pytest.mark.parametrize(
        ("drawer_case", "opacity"), _cases("mixed-gain", resized=False)
    )
    def test_drawn_pixels_keep_or_gain_alpha(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Keep or increase alpha in the region changed by the BGR draw."""
        # given
        touched = _touched(drawer, opacity)
        original = _layout("bgra-mixed-alpha")

        # when
        _, result = _run(drawer, "bgra-mixed-alpha", opacity)

        # then
        assert np.all(result[..., 3][touched] >= original[..., 3][touched])

    @pytest.mark.parametrize(("drawer_case", "opacity"), _cases(resized=True))
    def test_resizing_interpolates_alpha(self, drawer: _Drawer, opacity: float) -> None:
        """Average alpha over each two-by-two input block and zero the padding."""
        # given
        source_alpha = _layout("bgra-mixed-alpha")[..., 3]
        blocks = source_alpha.reshape(SIZE // 2, 2, SIZE // 2, 2)
        expected = np.pad(
            blocks.mean(axis=(1, 3)), ((0, 0), (drawer.pad_x, drawer.pad_x))
        )

        # when
        _, result = _run(drawer, "bgra-mixed-alpha", opacity)

        # then
        # Half-integer means can round either way after float32 normalization.
        np.testing.assert_allclose(result[..., 3], expected, atol=0.5, rtol=0)


class TestGrayUsesLuminance:
    @pytest.mark.parametrize("layout", ["gray-2d", "gray-3d"])
    @pytest.mark.parametrize(
        ("drawer_case", "opacity"),
        _cases("gray", only=("heat-map", "icon", "draw-image", "overlay-image")),
    )
    def test_matches_luminance_of_bgr_run(
        self, drawer: _Drawer, opacity: float, layout: str
    ) -> None:
        """Match the luminance of a BGR run on a scene whose channels equal the gray."""
        # given
        gray = _layout(layout)
        replicated = np.repeat(gray.reshape(SIZE, SIZE, 1), 3, axis=2)
        expected = cv2.cvtColor(drawer.factory(opacity)(replicated), cv2.COLOR_BGR2GRAY)

        # when
        _, result = _run(drawer, layout, opacity)

        # then
        np.testing.assert_allclose(
            result.reshape(SIZE, SIZE), expected, rtol=0, atol=max(drawer.gray_atol, 1)
        )


class TestFilterAlpha:
    @pytest.mark.parametrize(
        ("drawer_case", "opacity"),
        _cases(
            "transparent-gain",
            only=("blur", "blur-use-mask", "pixelate", "pixelate-use-mask"),
        ),
    )
    def test_transparent_scene_stays_transparent(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Keep alpha at zero, because filtering never makes a pixel visible."""
        # given
        scene = _layout("bgra-transparent")

        # when
        result = drawer.factory(opacity)(scene)

        # then
        np.testing.assert_array_equal(result[..., 3], 0)

    @pytest.mark.parametrize(
        ("drawer_case", "opacity"),
        _cases(
            "mixed-gain",
            only=("blur", "blur-use-mask", "pixelate", "pixelate-use-mask"),
        ),
    )
    def test_alpha_stays_within_input_range(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Average alpha inside the filtered region, never leaving its input range."""
        # given
        touched = _touched(drawer, opacity)
        original = _layout("bgra-mixed-alpha")[..., 3][touched]

        # when
        _, result = _run(drawer, "bgra-mixed-alpha", opacity)

        # then
        filtered = result[..., 3][touched]
        assert original.min() <= filtered.min()
        assert filtered.max() <= original.max()


class TestCropAlpha:
    @pytest.mark.parametrize(
        ("drawer_case", "opacity"), _cases("transparent-gain", only=("crop",))
    )
    def test_transparent_scene_keeps_copied_pixels_transparent(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Paint only the border visible; copied pixels keep their source alpha."""
        # given
        touched = _touched(drawer, opacity)

        # when
        _, result = _run(drawer, "bgra-transparent", opacity)

        # then
        alpha = result[..., 3]
        assert np.all(alpha[~touched] == 0)
        assert 0 < np.count_nonzero(alpha[touched]) < np.count_nonzero(touched)


class TestHaloCoverage:
    @pytest.mark.parametrize(
        ("drawer_case", "opacity"),
        _cases("transparent-untouched", only=("vertex-ellipse-halo",)),
    )
    def test_pixels_outside_every_bgr_draw_are_untouched(
        self, drawer: _Drawer, opacity: float
    ) -> None:
        """Keep pixels that the BGR draw leaves alone on two different backdrops."""
        # given
        inverted = 249 - _layout("bgr")
        touched = _touched(drawer, opacity) | np.any(
            drawer.factory(opacity)(inverted.copy()) != inverted, axis=-1
        )
        original = _layout("bgra-transparent")

        # when
        _, result = _run(drawer, "bgra-transparent", opacity)

        # then
        np.testing.assert_array_equal(result[~touched], original[~touched])
