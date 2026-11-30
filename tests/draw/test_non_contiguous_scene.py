from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.draw.utils import (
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
