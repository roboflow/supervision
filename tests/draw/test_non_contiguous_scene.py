import tracemalloc
from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.draw.utils import (
    _color_for_canvas,
    _covers_half_of_scene,
    draw_filled_polygon,
    draw_filled_rectangle,
    draw_line,
    draw_polygon,
    draw_rectangle,
    draw_rounded_rectangle,
    draw_text,
)
from supervision.geometry.core import Point, Rect

Scene = npt.NDArray[np.uint8]

LAYOUTS = [
    pytest.param(3, lambda image: image[:, ::2], id="column-step"),
    pytest.param(3, lambda image: image[::-1], id="row-flip"),
    pytest.param(3, lambda image: image[:, ::-1], id="column-flip"),
    pytest.param(3, lambda image: image[..., ::-1], id="channel-flip"),
    pytest.param(3, lambda image: image.transpose(1, 0, 2), id="transpose"),
    pytest.param(4, lambda image: image[..., :3], id="bgra-color-channels"),
    pytest.param(4, lambda image: image[:, ::2], id="bgra-column-step"),
    pytest.param(1, lambda image: image[:, ::2], id="grayscale-column-step"),
]

TRIANGLE = np.array([[6, 6], [40, 8], [20, 30]], dtype=np.int64)
LINE_ZONE = sv.LineZone(start=Point(4, 20), end=Point(28, 20))

HALF_OPACITY_FILLS = [
    pytest.param(
        lambda scene: draw_filled_rectangle(
            scene, Rect(1, 1, 2, 2), sv.Color.RED, opacity=0.5
        ),
        id="rectangle",
    ),
    pytest.param(
        lambda scene: draw_filled_polygon(
            scene,
            np.array([[1, 1], [3, 1], [3, 3], [1, 3]], dtype=np.int32),
            sv.Color.RED,
            opacity=0.5,
        ),
        id="polygon",
    ),
]

DRAWINGS = [
    pytest.param(
        lambda scene: draw_line(scene, Point(2, 3), Point(30, 25), sv.Color.RED),
        id="line",
    ),
    pytest.param(
        lambda scene: draw_rectangle(scene, Rect(4, 4, 20, 16), sv.Color.RED),
        id="rectangle",
    ),
    pytest.param(
        lambda scene: draw_filled_rectangle(scene, Rect(4, 4, 20, 16), sv.Color.RED),
        id="filled-rectangle",
    ),
    pytest.param(
        lambda scene: draw_filled_rectangle(
            scene, Rect(4, 4, 20, 16), sv.Color.RED, opacity=0.5
        ),
        id="filled-rectangle-half-opacity",
    ),
    pytest.param(
        lambda scene: draw_rounded_rectangle(
            scene, Rect(4, 4, 20, 16), sv.Color.RED, border_radius=4
        ),
        id="rounded-rectangle",
    ),
    pytest.param(
        lambda scene: draw_polygon(scene, TRIANGLE, sv.Color.RED), id="polygon"
    ),
    pytest.param(
        lambda scene: draw_filled_polygon(scene, TRIANGLE, sv.Color.RED),
        id="filled-polygon",
    ),
    pytest.param(
        lambda scene: draw_filled_polygon(scene, TRIANGLE, sv.Color.RED, opacity=0.5),
        id="filled-polygon-half-opacity",
    ),
    pytest.param(
        lambda scene: draw_text(
            scene, "ab", Point(16, 16), text_color=sv.Color.WHITE, text_scale=0.4
        ),
        id="text",
    ),
    pytest.param(
        lambda scene: sv.PolygonZoneAnnotator(
            sv.PolygonZone(TRIANGLE), sv.Color.RED, thickness=1, text_scale=0.3
        ).annotate(scene),
        id="polygon-zone-annotator",
    ),
    pytest.param(
        lambda scene: sv.LineZoneAnnotator(thickness=1, text_scale=0.3).annotate(
            scene, LINE_ZONE
        ),
        id="line-zone-annotator",
    ),
    pytest.param(
        lambda scene: sv.LineZoneAnnotatorMulticlass(text_scale=0.3).annotate(
            scene, [LINE_ZONE]
        ),
        id="line-zone-annotator-multiclass",
    ),
]


def _parent(channels: int) -> Scene:
    """Build a seeded random 48x48 image with 1, 3 or 4 channels."""
    shape = (48, 48) if channels == 1 else (48, 48, channels)
    return np.random.default_rng(0).integers(0, 255, size=shape, dtype=np.uint8)


class _ReadOnlyBlendError(Exception):
    """Stands in for OpenCV's error on a read-only blend destination."""


class TestDrawNonContiguousScene:
    @pytest.mark.parametrize(("channels", "layout"), LAYOUTS)
    @pytest.mark.parametrize("draw", DRAWINGS)
    def test_view_is_drawn_in_place_like_contiguous_copy(
        self,
        draw: Callable[[Scene], Scene],
        channels: int,
        layout: Callable[[Scene], Scene],
    ) -> None:
        """Drawing on a non-contiguous view draws the same pixels into the view only."""
        # given
        parent = _parent(channels)
        view = layout(parent)
        expected_parent = parent.copy()
        expected_view = layout(expected_parent)
        expected_view[...] = draw(np.ascontiguousarray(expected_view))

        # when
        result = draw(view)

        # then
        assert result is view
        assert not np.array_equal(parent, _parent(channels))
        np.testing.assert_array_equal(parent, expected_parent)

    @pytest.mark.parametrize("draw", HALF_OPACITY_FILLS)
    def test_opaque_bgra_view_matches_contiguous_fill(
        self, draw: Callable[[Scene], Scene]
    ) -> None:
        """Half-opacity fills preserve pixels outside an opaque BGRA view."""
        # given
        parent = np.full((8, 16, 4), 255, dtype=np.uint8)
        view = parent[:, ::2]
        expected = parent.copy()
        expected[:, ::2] = draw(view.copy())

        # when
        result = draw(view)

        # then
        assert result is view
        assert not np.array_equal(parent, np.full_like(parent, 255))
        np.testing.assert_array_equal(parent, expected)

    @pytest.mark.parametrize("draw", HALF_OPACITY_FILLS)
    def test_translucent_fill_updates_overlapping_bgra_view(
        self, draw: Callable[[Scene], Scene]
    ) -> None:
        """Half-opacity fills update the shared pixels of a broadcast BGRA view."""
        # given
        parent = np.zeros((8, 1, 4), dtype=np.uint8)
        view = np.broadcast_to(parent, (8, 8, 4))
        view.setflags(write=True)
        expected = parent.copy()
        expected[1:4, 0] = [0, 0, 255, 128]

        # when
        result = draw(view)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected)

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV copy-back only")
    def test_overlapping_view_is_rejected_before_copy_back(self) -> None:
        """Reject a writable broadcast view before it can lose a drawing."""
        # given
        parent = np.zeros((8, 1, 3), dtype=np.uint8)
        view = np.broadcast_to(parent, (8, 8, 3))
        view.setflags(write=True)

        # when / then
        with pytest.raises(ValueError, match="overlapping"):
            draw_line(view, Point(1, 2), Point(2, 2), sv.Color.RED, thickness=1)
        np.testing.assert_array_equal(parent, np.zeros_like(parent))

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV addWeighted only")
    @pytest.mark.parametrize("draw", HALF_OPACITY_FILLS)
    def test_translucent_fill_on_overlapping_rows_is_rejected(
        self, draw: Callable[[Scene], Scene], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject rows that share memory before OpenCV blends into them."""
        # given
        parent = np.zeros(128, dtype=np.uint8)
        view = np.lib.stride_tricks.as_strided(parent, shape=(15, 15), strides=(4, 1))
        blend = Mock(side_effect=AssertionError("Unsafe native blend reached"))
        monkeypatch.setattr(cv2, "addWeighted", blend)

        # when / then
        with pytest.raises(ValueError, match="overlapping"):
            draw(view)
        assert not parent.any()
        blend.assert_not_called()

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV addWeighted only")
    def test_translucent_fill_on_read_only_overlapping_rows_fails_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A read-only view with overlapping rows reaches OpenCV, which rejects it."""
        # given
        parent = np.zeros(128, dtype=np.uint8)
        view = np.lib.stride_tricks.as_strided(
            parent, shape=(15, 15), strides=(4, 1), writeable=False
        )
        # The real call would raise OpenCV's read-only error; the stub stands in for
        # it, so a regression can never reach the unsafe native blend.
        blend = Mock(side_effect=_ReadOnlyBlendError)
        monkeypatch.setattr(cv2, "addWeighted", blend)

        # when / then
        with pytest.raises(_ReadOnlyBlendError):
            draw_filled_rectangle(view, Rect(8, 2, 2, 2), sv.Color.WHITE, opacity=0.37)
        blend.assert_called_once()
        assert not parent.any()

    @pytest.mark.skipif(cv2._IS_CV2_AVAILABLE, reason="NumPy backend only")
    def test_translucent_fill_on_uncertain_layout_blends_on_numpy_backend(
        self,
    ) -> None:
        """A view the overlap check can't prove distinct still blends without OpenCV."""
        # given
        parent = np.zeros(11, dtype=np.uint8)
        view = np.ndarray((3, 3), np.uint8, buffer=parent, strides=(3, 2))

        # when
        result = draw_filled_rectangle(
            view, Rect(0, 0, 1, 1), sv.Color.WHITE, opacity=0.5
        )

        # then
        assert result is view
        np.testing.assert_array_equal(view, [[128, 128, 0], [128, 128, 0], [0, 0, 0]])

    def test_read_only_view_is_left_unchanged(self) -> None:
        """A read-only view is passed through and never written to."""
        # given
        parent = _parent(3)
        parent.setflags(write=False)
        view = parent[:, ::-1]
        before = parent.copy()

        # when
        # OpenCV raises its own error type and the NumPy backend a ValueError.
        with pytest.raises(Exception):  # noqa: PT011
            draw_rectangle(view, Rect(4, 4, 20, 16), sv.Color.RED)

        # then
        np.testing.assert_array_equal(parent, before)

    def test_contiguous_scene_is_drawn_in_place(self) -> None:
        """A contiguous scene is drawn into and returned as is."""
        # given
        scene = np.zeros((48, 48, 3), dtype=np.uint8)
        expected = scene.copy()
        expected[4:21, 4] = sv.Color.RED.as_bgr()

        # when
        result = draw_line(scene, Point(4, 4), Point(4, 20), sv.Color.RED, thickness=1)

        # then
        assert result is scene
        np.testing.assert_array_equal(scene, expected)

    def test_view_passed_by_keyword_is_drawn_in_place(self) -> None:
        """A view passed by keyword is drawn into like a positional one."""
        # given
        parent = _parent(3)
        view = parent[..., ::-1]
        expected_parent = parent.copy()
        expected_parent[..., ::-1] = draw_rectangle(
            np.ascontiguousarray(expected_parent[..., ::-1]),
            Rect(4, 4, 20, 16),
            sv.Color.RED,
        )

        # when
        result = draw_rectangle(scene=view, rect=Rect(4, 4, 20, 16), color=sv.Color.RED)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected_parent)

    def test_flipped_one_pixel_wide_image_is_drawn(self) -> None:
        """A flipped one-pixel-wide image, which NumPy calls contiguous, is drawn."""
        # given
        parent = np.zeros((8, 1, 3), dtype=np.uint8)
        view = parent[:, ::-1]
        expected = draw_line(parent.copy(), Point(0, 2), Point(0, 5), sv.Color.RED)

        # when
        result = draw_line(view, Point(0, 2), Point(0, 5), sv.Color.RED)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected)

    def test_polygon_zone_with_opacity_returns_new_image(self) -> None:
        """A translucent polygon zone returns a new image and leaves the view alone."""
        # given
        parent = _parent(3)
        view = parent[..., ::-1]
        before = parent.copy()
        annotator = sv.PolygonZoneAnnotator(
            sv.PolygonZone(TRIANGLE), sv.Color.RED, thickness=1, opacity=0.5
        )
        expected = annotator.annotate(np.ascontiguousarray(view))

        # when
        result = annotator.annotate(view)

        # then
        assert result is not view
        np.testing.assert_array_equal(parent, before)
        np.testing.assert_array_equal(result, expected)


EDGE_SHAPES = [
    pytest.param(
        lambda scene: draw_line(scene, Point(-500, 20), Point(900, 25), thickness=4),
        id="line-crossing-frame",
    ),
    pytest.param(
        lambda scene: draw_rectangle(scene, Rect(40, 30, -25, -20), thickness=3),
        id="inverted-rectangle",
    ),
    pytest.param(
        lambda scene: draw_rounded_rectangle(
            scene, Rect(30, 20, 40, 40), sv.Color.RED, border_radius=1000
        ),
        id="rounded-radius-larger-than-box",
    ),
    pytest.param(
        lambda scene: draw_polygon(
            scene, np.array([[-3000, -3000], [3000, -2000], [0, 3000]]), thickness=30
        ),
        id="polygon-far-outside",
    ),
    pytest.param(
        lambda scene: draw_filled_polygon(
            scene, np.array([[0, 0], [40, 30], [40, 0], [0, 30]]), opacity=0.5
        ),
        id="self-intersecting-translucent-polygon",
    ),
]


FRAME_SIZED_AND_LARGER = [
    pytest.param(Rect(0, 0, 47, 47), id="exactly-frame"),
    pytest.param(Rect(-1, -1, 49, 49), id="one-pixel-beyond-frame"),
    pytest.param(Rect(-100000, -100000, 200000, 200000), id="far-larger-than-frame"),
    pytest.param(Rect(-20, 10, 200, 5), id="wider-than-frame-band"),
]

BOX_DRAWINGS = [
    pytest.param(
        lambda scene, rect: draw_rectangle(scene, rect, sv.Color.RED, thickness=3),
        id="outline",
    ),
    pytest.param(
        lambda scene, rect: draw_filled_rectangle(scene, rect, sv.Color.RED),
        id="opaque-fill",
    ),
    pytest.param(
        lambda scene, rect: draw_filled_rectangle(
            scene, rect, sv.Color.RED, opacity=0.4
        ),
        id="translucent-fill",
    ),
    pytest.param(
        lambda scene, rect: draw_rounded_rectangle(
            scene, rect, sv.Color.RED, border_radius=6
        ),
        id="rounded",
    ),
]


def _peak_traced_bytes(function: Callable[[], object]) -> int:
    """Return the peak traced allocation, in bytes, while `function` runs."""
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    start_bytes = tracemalloc.get_traced_memory()[0]
    try:
        function()
        return tracemalloc.get_traced_memory()[1] - start_bytes
    finally:
        if not was_tracing:
            tracemalloc.stop()


TRIANGLE_SMALL = np.array([[2, 3], [25, 9], [12, 27]], dtype=np.int32)


def _scene_pattern(shape: tuple[int, ...]) -> Scene:
    """Return a deterministic, non-uniform uint8 scene of `shape`."""
    return (
        (np.arange(np.prod(shape), dtype=np.uint32) * 37 % 251)
        .astype(np.uint8)
        .reshape(shape)
    )


def _opaque_bgra(bgr: Scene) -> Scene:
    """Return `bgr` with an opaque alpha channel."""
    return np.dstack([bgr, np.full(bgr.shape[:2], 255, dtype=np.uint8)])


def _fill_poly_accepts_out_of_range_vertices() -> bool:
    """Check whether the backend draws int64 vertices outside int32 instead of raising.

    OpenCV 5.0 narrows such vertices to 32 bits; OpenCV 5.1 rejects them.
    """
    scene = np.zeros((4, 4), dtype=np.uint8)
    vertices = np.array([[[2**32, 1], [2, 1], [2, 2]]], dtype=np.int64)
    try:
        cv2.fillPoly(scene, vertices, 255)
    except Exception:
        return False
    return True


OUT_OF_RANGE_VERTICES_ACCEPTED = _fill_poly_accepts_out_of_range_vertices()
OUT_OF_RANGE_POLYGON = np.array([[2**32 + 2, 5], [30, 5], [30, 15]], dtype=np.int64)
POLYGON_DRAWINGS = [
    pytest.param(lambda s, p: draw_polygon(s, p, sv.Color.WHITE), id="outline"),
    pytest.param(lambda s, p: draw_filled_polygon(s, p, sv.Color.WHITE), id="fill"),
    pytest.param(
        lambda s, p: draw_filled_polygon(s, p, sv.Color.WHITE, opacity=0.5),
        id="translucent-fill",
    ),
]


class TestDrawTouchedRegion:
    @pytest.mark.parametrize("draw", EDGE_SHAPES)
    @pytest.mark.parametrize(("channels", "layout"), LAYOUTS)
    def test_shape_reaching_frame_edge_matches_contiguous_copy(
        self,
        draw: Callable[[Scene], Scene],
        channels: int,
        layout: Callable[[Scene], Scene],
    ) -> None:
        """Clipped or inverted shapes are drawn like on a contiguous copy."""
        # given
        parent = _parent(channels)
        view = layout(parent)
        expected_parent = parent.copy()
        expected_view = layout(expected_parent)
        expected_view[...] = draw(np.ascontiguousarray(expected_view))

        # when
        result = draw(view)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected_parent)

    @pytest.mark.parametrize(
        "make_scene",
        [
            pytest.param(lambda: _scene_pattern((30, 40, 3)), id="bgr"),
            pytest.param(lambda: _scene_pattern((30, 40)), id="grayscale"),
            pytest.param(lambda: _scene_pattern((30, 40, 1)), id="single-channel"),
            pytest.param(lambda: _opaque_bgra(_scene_pattern((30, 40, 3))), id="bgra"),
        ],
    )
    @pytest.mark.parametrize(
        ("shape", "fill_reference", "draw"),
        [
            pytest.param(
                Rect(-3, -2, 10, 8),
                lambda image, color: cv2.rectangle(image, (-3, -2), (7, 6), color, -1),
                lambda scene: draw_filled_rectangle(
                    scene, Rect(-3, -2, 10, 8), sv.Color.RED, opacity=0.37
                ),
                id="rectangle-at-edge",
            ),
            pytest.param(
                Rect(30, 20, 9, 9),
                lambda image, color: cv2.rectangle(
                    image, (30, 20), (39, 29), color, -1
                ),
                lambda scene: draw_filled_rectangle(
                    scene, Rect(30, 20, 9, 9), sv.Color.RED, opacity=0.37
                ),
                id="rectangle-at-corner",
            ),
            pytest.param(
                None,
                lambda image, color: cv2.fillPoly(image, [TRIANGLE_SMALL], color),
                lambda scene: draw_filled_polygon(
                    scene, TRIANGLE_SMALL, sv.Color.RED, opacity=0.37
                ),
                id="polygon",
            ),
        ],
    )
    def test_translucent_fill_matches_whole_frame_reference(
        self,
        make_scene: Callable[[], Scene],
        shape: Rect | None,
        fill_reference: Callable[[Scene, tuple[int, ...]], object],
        draw: Callable[[Scene], Scene],
    ) -> None:
        """A translucent fill equals filling a copy and blending the whole frame."""
        # given
        scene = make_scene()
        filled = scene.copy()
        fill_reference(filled, _color_for_canvas(sv.Color.RED.as_bgr(), scene))
        expected = cv2.addWeighted(filled, 0.37, scene, 0.63, 0).reshape(scene.shape)

        # when
        result = draw(scene)

        # then
        assert result is scene
        np.testing.assert_array_equal(scene, expected)

    def test_translucent_fill_on_float_image_matches_whole_frame_blend(self) -> None:
        """A float image is blended over the whole frame, so its rounding is kept."""
        # given
        scene = np.arange(300, dtype=np.float64).reshape(15, 20) / 13
        view = scene[:, ::-1].copy()[:, ::-1]
        filled = np.ascontiguousarray(view).copy()
        cv2.rectangle(filled, (8, 8), (10, 10), sv.Color.WHITE.as_bgr()[0], -1)
        expected = cv2.addWeighted(filled, 0.13, np.ascontiguousarray(view), 0.87, 0)

        # when
        draw_filled_rectangle(view, Rect(8, 8, 2, 2), sv.Color.WHITE, opacity=0.13)

        # then
        np.testing.assert_array_equal(view, expected)

    def test_translucent_fill_on_masked_array_keeps_mask(self) -> None:
        """A translucent fill on a masked array leaves its mask unchanged."""
        # given
        mask = np.zeros((48, 48, 3), dtype=bool)
        mask[..., 0] = True
        scene = np.ma.masked_array(_parent(3), mask=mask)  # type: ignore[no-untyped-call, unused-ignore]

        # when
        draw_filled_rectangle(scene, Rect(4, 4, 20, 16), sv.Color.RED, opacity=0.5)

        # then
        mask_after = np.ma.getmaskarray(scene)  # type: ignore[no-untyped-call, unused-ignore]
        np.testing.assert_array_equal(mask_after, mask)

    def test_translucent_fill_on_large_frame_allocates_less_than_frame(self) -> None:
        """A small translucent fill blends its own region, not a copy of the frame."""
        # given
        scene = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # when
        peak = _peak_traced_bytes(
            lambda: draw_filled_rectangle(
                scene, Rect(100, 100, 60, 40), sv.Color.RED, opacity=0.5
            )
        )

        # then
        # A copy of the frame would allocate at least `scene.nbytes`.
        assert peak < scene.nbytes // 4
        assert scene[120, 130].any()
        assert not scene[300, 300].any()

    def test_translucent_fill_on_contiguous_frame_blends_only_its_box(self) -> None:
        """A small translucent fill on an ordinary frame blends exactly its box."""
        # given
        scene = np.zeros((20, 30, 3), dtype=np.uint8)
        expected = np.zeros_like(scene)
        expected[4:8, 5:12] = [0, 0, 128]

        # when
        result = draw_filled_rectangle(
            scene, Rect(5, 4, 6, 3), sv.Color.RED, opacity=0.5
        )

        # then
        assert result is scene
        np.testing.assert_array_equal(scene, expected)

    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE,
        reason="Only OpenCV rejects coordinates outside int32",
    )
    @pytest.mark.parametrize(
        "draw",
        [
            pytest.param(
                lambda s: draw_line(s, Point(15, 14), Point(2**31, 16), sv.Color.WHITE),
                id="line",
            ),
            pytest.param(
                lambda s: draw_rectangle(s, Rect(2**31, 3, 5, 5), sv.Color.WHITE),
                id="rectangle",
            ),
            pytest.param(
                lambda s: draw_filled_rectangle(
                    s, Rect(2**31, 3, 5, 5), sv.Color.WHITE, opacity=0.5
                ),
                id="translucent-rectangle",
            ),
        ],
    )
    def test_coordinate_outside_int32_fails_like_contiguous_copy(
        self, draw: Callable[[Scene], Scene]
    ) -> None:
        """A coordinate OpenCV rejects is not shifted into one it would draw."""
        # given
        parent = np.zeros((65, 75, 3), dtype=np.uint8)
        with pytest.raises(Exception) as contiguous_error:  # noqa: PT011
            draw(np.ascontiguousarray(parent[..., ::-1]))

        # when / then
        with pytest.raises(type(contiguous_error.value)):
            draw(parent[..., ::-1])
        assert not parent.any()

    @pytest.mark.parametrize("opacity", [1e20, 1.5, -0.5])
    def test_opacity_outside_unit_range_matches_whole_frame_blend(
        self, opacity: float
    ) -> None:
        """An opacity outside [0, 1] blends the whole frame, as develop does."""
        # given
        scene = np.full((30, 40, 3), 100, dtype=np.uint8)
        filled = scene.copy()
        cv2.rectangle(filled, (10, 10), (13, 13), sv.Color.WHITE.as_bgr(), -1)
        expected = cv2.addWeighted(filled, opacity, scene, 1 - opacity, 0)

        # when
        draw_filled_rectangle(scene, Rect(10, 10, 3, 3), sv.Color.WHITE, opacity)

        # then
        np.testing.assert_array_equal(scene, expected)

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV in-place blend")
    def test_translucent_fill_on_crop_matches_in_place_blend(self) -> None:
        """A crop OpenCV blends in place rounds exactly as the whole-crop blend."""
        # given
        parent = np.full((68, 67, 1), 132, dtype=np.uint8)
        expected_parent = parent.copy()
        expected_crop = expected_parent[1:-2, 2:-3]
        filled = expected_crop.copy()
        cv2.rectangle(filled, (54, 2), (58, 5), (202,), -1)
        cv2.addWeighted(filled, 0.65, expected_crop, 0.35, 0, dst=expected_crop)
        color = sv.Color(r=228, g=186, b=202)

        # when
        draw_filled_rectangle(parent[1:-2, 2:-3], Rect(54, 2, 4, 3), color, 0.65)

        # then
        np.testing.assert_array_equal(parent, expected_parent)

    def test_opaque_shape_on_large_view_allocates_less_than_frame(self) -> None:
        """An opaque shape on a view copies its own region, not the frame."""
        # given
        parent = np.zeros((1080, 1920, 3), dtype=np.uint8)
        view = parent[..., ::-1]

        # when
        peak = _peak_traced_bytes(
            lambda: draw_rectangle(view, Rect(100, 100, 60, 40), sv.Color.RED)
        )

        # then
        assert peak < parent.nbytes // 4
        assert parent[100, 130].any()

    @pytest.mark.parametrize("opacity", [float("nan"), float("inf")])
    @pytest.mark.parametrize(
        "fill",
        [
            pytest.param(
                lambda scene, opacity: draw_filled_rectangle(
                    scene, Rect(8, 7, 4, 5), sv.Color.WHITE, opacity=opacity
                ),
                id="rectangle",
            ),
            pytest.param(
                lambda scene, opacity: draw_filled_polygon(
                    scene,
                    np.array([[8, 7], [12, 7], [12, 12]], dtype=np.int32),
                    sv.Color.WHITE,
                    opacity=opacity,
                ),
                id="polygon",
            ),
        ],
    )
    def test_non_finite_opacity_blends_whole_frame_as_before(
        self, fill: Callable[[Scene, float], Scene], opacity: float
    ) -> None:
        """A NaN or infinite opacity changes the whole frame, as the full blend did."""
        # given
        scene = np.full((30, 40, 3), 100, dtype=np.uint8)

        # when
        fill(scene, opacity)

        # then
        np.testing.assert_array_equal(scene[0, 0], [0, 0, 0])

    @pytest.mark.parametrize(
        ("region", "expected"),
        [
            pytest.param((0, 0, 10, 10), True, id="exactly-half"),
            pytest.param((0, 0, 9, 10), False, id="just-under-half"),
            pytest.param((-5, -5, 10, 10), True, id="clipped-to-half"),
            pytest.param((30, 0, 40, 10), True, id="outside-frame"),
            pytest.param(None, True, id="no-region"),
        ],
    )
    def test_half_frame_rule_switches_to_whole_scene_blend(
        self, region: tuple[int, int, int, int] | None, expected: bool
    ) -> None:
        """Regions covering at least half the frame use the whole-scene blend."""
        # given
        scene = np.zeros((10, 20, 3), dtype=np.uint8)

        # when
        covers_half = _covers_half_of_scene(scene, region)

        # then
        assert covers_half is expected

    @pytest.mark.parametrize("rect", FRAME_SIZED_AND_LARGER)
    @pytest.mark.parametrize("draw", BOX_DRAWINGS)
    @pytest.mark.parametrize(("channels", "layout"), LAYOUTS)
    def test_box_as_large_as_frame_matches_contiguous_copy(
        self,
        rect: Rect,
        draw: Callable[[Scene, Rect], Scene],
        channels: int,
        layout: Callable[[Scene], Scene],
    ) -> None:
        """A box the size of the frame or larger is drawn like on a contiguous copy."""
        # given
        parent = _parent(channels)
        view = layout(parent)
        expected_parent = parent.copy()
        expected_view = layout(expected_parent)
        expected_view[...] = draw(np.ascontiguousarray(expected_view), rect)

        # when
        result = draw(view, rect)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected_parent)

    @pytest.mark.parametrize(
        "polygon",
        [
            pytest.param(
                OUT_OF_RANGE_POLYGON,
                id="int64-vertex-narrowed-by-opencv",
                marks=pytest.mark.skipif(
                    not OUT_OF_RANGE_VERTICES_ACCEPTED,
                    reason="This backend rejects vertices outside int32",
                ),
            ),
            pytest.param(
                np.array([[2, 5], [30, 5], [30, 15]], dtype=">i4"),
                id="big-endian-vertices",
            ),
        ],
    )
    @pytest.mark.parametrize("draw", POLYGON_DRAWINGS)
    def test_unusual_polygon_vertices_match_contiguous_copy(
        self,
        polygon: npt.NDArray[np.int_],
        draw: Callable[[Scene, npt.NDArray[np.int_]], Scene],
    ) -> None:
        """Vertices OpenCV narrows or reorders are drawn like on a contiguous copy."""
        # given
        parent = np.zeros((30, 40, 3), dtype=np.uint8)
        view = parent[..., ::-1]
        expected_parent = parent.copy()
        expected_view = expected_parent[..., ::-1]
        expected_view[...] = draw(np.ascontiguousarray(expected_view), polygon)

        # when
        result = draw(view, polygon)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected_parent)

    @pytest.mark.parametrize("draw", POLYGON_DRAWINGS)
    def test_polygon_with_three_coordinates_fails_like_contiguous_copy(
        self, draw: Callable[[Scene, npt.NDArray[np.int_]], Scene]
    ) -> None:
        """Vertices that are not (x, y) pairs fail as on a contiguous copy."""
        # given
        parent = np.zeros((30, 40, 3), dtype=np.uint8)
        polygon = np.array([[5, 5, 1], [30, 5, 1], [30, 15, 1]], dtype=np.int32)
        with pytest.raises(Exception) as contiguous_error:  # noqa: PT011
            draw(np.ascontiguousarray(parent[..., ::-1]), polygon)

        # when / then
        with pytest.raises(type(contiguous_error.value)):
            draw(parent[..., ::-1], polygon)
        assert not parent.any()

    @pytest.mark.skipif(
        OUT_OF_RANGE_VERTICES_ACCEPTED,
        reason="This backend narrows vertices outside int32 instead of rejecting them",
    )
    @pytest.mark.parametrize("draw", POLYGON_DRAWINGS)
    def test_out_of_range_vertex_fails_like_contiguous_copy(
        self, draw: Callable[[Scene, npt.NDArray[np.int_]], Scene]
    ) -> None:
        """A rejected vertex fails as on a contiguous copy and draws nothing."""
        # given
        parent = np.zeros((30, 40, 3), dtype=np.uint8)
        with pytest.raises(Exception) as contiguous_error:  # noqa: PT011
            draw(np.ascontiguousarray(parent[..., ::-1]), OUT_OF_RANGE_POLYGON)

        # when / then
        with pytest.raises(type(contiguous_error.value)):
            draw(parent[..., ::-1], OUT_OF_RANGE_POLYGON)
        assert not parent.any()

    @pytest.mark.skipif(
        not (cv2._IS_CV2_AVAILABLE and OUT_OF_RANGE_VERTICES_ACCEPTED),
        reason="Only OpenCV versions that narrow int64 vertices to 32 bits (5.0)",
    )
    def test_polygon_vertex_narrowed_by_opencv_is_drawn(self) -> None:
        """A vertex OpenCV narrows to 32 bits is drawn where OpenCV puts it."""
        # given
        scene = np.zeros((30, 40, 3), dtype=np.uint8)
        polygon = np.array([[2**32 + 2, 5], [30, 5], [30, 15]], dtype=np.int64)

        # when
        draw_filled_polygon(scene[..., ::-1], polygon, sv.Color.WHITE)

        # then
        np.testing.assert_array_equal(scene[5, 3], [255, 255, 255])

    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE,
        reason="the NumPy backend blends through float temporaries",
    )
    def test_frame_sized_translucent_fill_allocates_about_one_frame(self) -> None:
        """A translucent fill covering the frame makes one frame copy, as before."""
        # given
        scene = np.zeros((1080, 1920, 3), dtype=np.uint8)
        rect = Rect(-10, -10, 2000, 1200)

        # when
        peak = _peak_traced_bytes(
            lambda: draw_filled_rectangle(scene, rect, sv.Color.RED, opacity=0.5)
        )

        # then
        # One whole-frame copy, plus small temporaries; two copies would exceed this.
        assert peak < scene.nbytes * 1.25
        assert scene[540, 960].any()
