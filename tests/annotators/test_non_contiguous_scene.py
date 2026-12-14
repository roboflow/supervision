import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision as sv
from supervision import _cv2 as cv2
from supervision.annotators.base import BaseAnnotator
from supervision.image.conversion import _opencv_can_draw_into

LAYOUTS = [
    pytest.param(3, lambda image: image[:, ::2], id="column-step"),
    pytest.param(3, lambda image: image[::-1], id="row-flip"),
    pytest.param(3, lambda image: image[:, ::-1], id="column-flip"),
    pytest.param(3, lambda image: image[..., ::-1], id="channel-flip"),
    pytest.param(3, lambda image: image.transpose(1, 0, 2), id="transpose"),
    pytest.param(4, lambda image: image[..., :3], id="bgra-color-channels"),
    pytest.param(1, lambda image: image[:, ::2], id="grayscale-column-step"),
    pytest.param(1, lambda image: image.T, id="grayscale-transpose"),
]

ANNOTATORS = [
    pytest.param(sv.BoxAnnotator, id="box"),
    pytest.param(sv.RoundBoxAnnotator, id="round-box"),
    pytest.param(sv.BoxCornerAnnotator, id="box-corner"),
    pytest.param(sv.ColorAnnotator, id="color"),
    pytest.param(sv.CircleAnnotator, id="circle"),
    pytest.param(sv.DotAnnotator, id="dot"),
    pytest.param(sv.TriangleAnnotator, id="triangle"),
    pytest.param(sv.EllipseAnnotator, id="ellipse"),
    pytest.param(sv.MaskAnnotator, id="mask"),
    pytest.param(sv.PolygonAnnotator, id="polygon"),
    pytest.param(sv.HaloAnnotator, id="halo"),
    pytest.param(sv.LabelAnnotator, id="label"),
    pytest.param(sv.BlurAnnotator, id="blur"),
    pytest.param(lambda: sv.BlurAnnotator(5, use_mask=True), id="blur-use-mask"),
    pytest.param(sv.PixelateAnnotator, id="pixelate"),
    pytest.param(
        lambda: sv.PixelateAnnotator(5, use_mask=True), id="pixelate-use-mask"
    ),
    pytest.param(sv.PercentageBarAnnotator, id="percentage-bar"),
    pytest.param(sv.TraceAnnotator, id="trace"),
    pytest.param(sv.HeatMapAnnotator, id="heat-map"),
    pytest.param(sv.BackgroundOverlayAnnotator, id="background-overlay"),
]


def _parent(channels: int) -> npt.NDArray[np.uint8]:
    """Build a seeded random 64x64 image with 1, 3 or 4 channels."""
    shape = (64, 64) if channels == 1 else (64, 64, channels)
    return np.random.default_rng(0).integers(0, 255, size=shape, dtype=np.uint8)


def _detections_for(scene: npt.NDArray[np.uint8]) -> sv.Detections:
    """Build one detection with a mask that matches the scene's height and width."""
    height, width = scene.shape[:2]
    mask = np.zeros((1, height, width), dtype=bool)
    mask[0, 8:24, 6:20] = True
    return sv.Detections(
        xyxy=np.array([[6.0, 8.0, 20.0, 24.0]]),
        mask=mask,
        class_id=np.array([0]),
        confidence=np.array([0.5]),
        tracker_id=np.array([1]),
    )


class TestAnnotateNonContiguousScene:
    @pytest.mark.parametrize(("channels", "layout"), LAYOUTS)
    @pytest.mark.parametrize("make_annotator", ANNOTATORS)
    def test_view_is_annotated_in_place_like_contiguous_copy(
        self,
        make_annotator: Callable[[], BaseAnnotator],
        channels: int,
        layout: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
    ) -> None:
        """Annotating a non-contiguous view draws the same pixels into the view only."""
        # given
        parent = _parent(channels)
        view = layout(parent)
        detections = _detections_for(view)
        expected_parent = parent.copy()
        expected_view = layout(expected_parent)
        expected_view[...] = make_annotator().annotate(
            np.ascontiguousarray(expected_view), detections
        )

        # when
        result = make_annotator().annotate(view, detections)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected_parent)

    def test_flipped_one_pixel_wide_image_is_annotated(self) -> None:
        """A flipped one-pixel-wide image, which NumPy calls contiguous, is drawn."""
        # given
        parent = np.zeros((8, 1, 3), dtype=np.uint8)
        view = parent[:, ::-1]
        detections = sv.Detections(
            xyxy=np.array([[0.0, 2.0, 0.0, 5.0]]), class_id=np.array([0])
        )
        expected = sv.BoxAnnotator().annotate(parent.copy(), detections)

        # when
        result = sv.BoxAnnotator().annotate(view, detections)

        # then
        assert result is view
        np.testing.assert_array_equal(parent, expected)

    def test_read_only_view_is_left_unchanged(self) -> None:
        """A read-only view is passed through and never written to."""
        # given
        parent = _parent(3)
        parent.setflags(write=False)
        view = parent[:, ::-1]
        before = parent.copy()

        # when: the error type depends on the backend (OpenCV vs NumPy fallback)
        with pytest.raises(Exception):  # noqa: PT011
            sv.BoxAnnotator().annotate(view, _detections_for(view))

        # then
        np.testing.assert_array_equal(parent, before)

    def test_masked_array_keeps_its_mask(self) -> None:
        """A masked-array view keeps the parent's mask when nothing is drawn."""
        # given
        mask = np.zeros((64, 64, 3), bool)
        mask[..., 0] = True
        parent = np.ma.masked_array(_parent(3), mask=mask)
        mask_before = mask.copy()

        # when
        sv.BoxAnnotator().annotate(parent[:, ::2], sv.Detections.empty())

        # then
        np.testing.assert_array_equal(parent.mask, mask_before)

    @pytest.mark.parametrize(
        "scene",
        [
            pytest.param(np.array(7), id="scalar"),
            pytest.param(np.zeros(5, np.uint8), id="one-dim"),
            pytest.param(np.zeros((2, 4, 4, 3), np.uint8)[:, :, ::-1], id="four-dim"),
        ],
    )
    def test_non_image_array_is_returned_unchanged(
        self, scene: npt.NDArray[np.generic]
    ) -> None:
        """Arrays that aren't 2D or 3D images reach the annotator as before."""
        # given
        before = scene.copy()

        # when
        result = sv.BoxAnnotator().annotate(scene, sv.Detections.empty())

        # then
        assert result is scene
        np.testing.assert_array_equal(scene, before)


NUMPY_WRITING_ANNOTATORS = [
    pytest.param(sv.BlurAnnotator, id="blur"),
    pytest.param(lambda: sv.BlurAnnotator(5, use_mask=True), id="blur-use-mask"),
    pytest.param(sv.PixelateAnnotator, id="pixelate"),
    pytest.param(
        lambda: sv.PixelateAnnotator(5, use_mask=True), id="pixelate-use-mask"
    ),
    pytest.param(sv.MaskAnnotator, id="mask"),
    pytest.param(sv.ColorAnnotator, id="color"),
    pytest.param(sv.BackgroundOverlayAnnotator, id="background-overlay"),
]

VIEW_LAYOUTS = [
    pytest.param(3, lambda image: image[..., ::-1], id="channel-flip"),
    pytest.param(3, lambda image: image[:, ::2], id="column-step"),
    pytest.param(4, lambda image: image[::-1], id="bgra-row-flip"),
    pytest.param(3, lambda image: image.transpose(1, 0, 2), id="transpose"),
]


def _peak_bytes(annotate: Callable[[], object]) -> int:
    """Return the peak traced allocation, in bytes, while `annotate` runs."""
    tracemalloc.start()
    try:
        annotate()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class TestAnnotateViewWithoutFrameCopy:
    @pytest.mark.parametrize(("channels", "layout"), VIEW_LAYOUTS)
    def test_icon_on_view_costs_no_more_memory_than_contiguous_image(
        self,
        tmp_path: Path,
        channels: int,
        layout: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
    ) -> None:
        """The icon annotator pastes identical pixels into a view without a copy."""
        # given
        icon_path = tmp_path / "icon.png"
        Image.new("RGBA", (16, 16), (255, 0, 0, 255)).save(icon_path)
        shape = (256, 512) if channels == 1 else (256, 512, channels)
        view = layout(
            np.random.default_rng(0).integers(0, 255, size=shape, dtype=np.uint8)
        )
        contiguous = np.ascontiguousarray(view)
        detections = _detections_for(view)
        annotator = sv.IconAnnotator(icon_resolution_wh=(16, 16))
        contiguous_peak = _peak_bytes(
            lambda: annotator.annotate(contiguous, detections, icon_path=str(icon_path))
        )

        expected = annotator.annotate(
            np.ascontiguousarray(view), detections, icon_path=str(icon_path)
        )

        # when
        view_peak = _peak_bytes(
            lambda: annotator.annotate(view, detections, icon_path=str(icon_path))
        )

        # then
        assert view_peak <= contiguous_peak + view.nbytes // 10
        np.testing.assert_array_equal(view, expected)

    @pytest.mark.parametrize(("channels", "layout"), VIEW_LAYOUTS)
    @pytest.mark.parametrize("make_annotator", NUMPY_WRITING_ANNOTATORS)
    def test_view_costs_no_more_memory_than_contiguous_image(
        self,
        make_annotator: Callable[[], BaseAnnotator],
        channels: int,
        layout: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
    ) -> None:
        """Annotators writing only through NumPy draw on a view without a frame copy."""
        # given
        shape = (256, 512) if channels == 1 else (256, 512, channels)
        view = layout(
            np.random.default_rng(0).integers(0, 255, size=shape, dtype=np.uint8)
        )
        contiguous = np.ascontiguousarray(view)
        detections = _detections_for(view)
        annotator = make_annotator()
        contiguous_peak = _peak_bytes(
            lambda: annotator.annotate(contiguous, detections)
        )

        # when
        view_peak = _peak_bytes(lambda: annotator.annotate(view, detections))

        # then
        # OpenCV copies a non-contiguous input once when the background overlay blends
        # a BGR scene with `cv2.addWeighted`; this predates the annotate decorator.
        opencv_input_copy = (
            view.nbytes
            if make_annotator is sv.BackgroundOverlayAnnotator and channels == 3
            else 0
        )
        # A frame copy by the decorator would add `view.nbytes`; allow a tenth as slack.
        assert view_peak <= contiguous_peak + opencv_input_copy + view.nbytes // 10

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="Checks OpenCV blend input")
    def test_background_overlay_blends_view_without_decorator_copy(self) -> None:
        """The background overlay passes the original view to OpenCV's blend."""
        view = np.zeros((64, 96, 3), dtype=np.uint8)[..., ::-1]
        annotator = sv.BackgroundOverlayAnnotator()
        detections = _two_boxes()

        with patch.object(cv2, "addWeighted", wraps=cv2.addWeighted) as blend:
            annotator.annotate(view, detections)

        assert np.shares_memory(blend.call_args.args[0], view)


REGION_DRAWING_ANNOTATORS = [
    pytest.param(sv.BoxAnnotator, id="box"),
    pytest.param(lambda: sv.DotAnnotator(outline_thickness=2), id="dot"),
    pytest.param(lambda: sv.TriangleAnnotator(outline_thickness=2), id="triangle"),
    pytest.param(sv.LabelAnnotator, id="label"),
]


def _grid_detections(count: int) -> sv.Detections:
    """Build `count` 40-pixel detections spread diagonally over a 540x960 frame."""
    xy = np.array([(60 + 40 * i, 40 + 22 * i) for i in range(count)], dtype=float)
    return sv.Detections(
        xyxy=np.hstack([xy, xy + 40]),
        class_id=np.arange(count),
        tracker_id=np.arange(count),
    )


def _annotate(
    annotator: BaseAnnotator,
    scene: npt.NDArray[np.uint8],
    detections: sv.Detections,
    **kwargs: object,
) -> object:
    """Annotate `scene`, passing one label per detection to label annotators."""
    if isinstance(annotator, sv.LabelAnnotator) and "labels" not in kwargs:
        kwargs["labels"] = [f"car {index}" for index in range(len(detections))]
    return annotator.annotate(scene, detections, **kwargs)


MARGIN_STRESS_ANNOTATORS = [
    pytest.param(lambda: sv.BoxAnnotator(thickness=9), id="thick-box-outline"),
    pytest.param(lambda: sv.BoxAnnotator(thickness=-1), id="filled-box"),
    pytest.param(
        lambda: sv.DotAnnotator(radius=7, outline_thickness=5), id="thick-dot-outline"
    ),
    pytest.param(
        lambda: sv.TriangleAnnotator(base=21, height=17, outline_thickness=5),
        id="thick-triangle-outline",
    ),
    pytest.param(
        lambda: sv.LabelAnnotator(text_scale=2.0, text_thickness=4, text_padding=0),
        id="large-label-text",
    ),
    pytest.param(
        lambda: sv.LabelAnnotator(text_padding=12, border_radius=8),
        id="label-padding-and-radius",
    ),
    pytest.param(lambda: sv.DotAnnotator(radius=150), id="dots-over-half-frame"),
]


class TestAnnotateTouchedRegion:
    @pytest.mark.parametrize("alpha", [0, 128, 255])
    def test_labels_on_bgra_view_match_contiguous_image(self, alpha: int) -> None:
        """Labels composited on a flipped BGRA view match drawing on a copy."""
        # given
        parent = np.random.default_rng(2).integers(0, 255, (120, 160, 4), np.uint8)
        parent[..., 3] = alpha
        view = parent[::-1]
        detections = sv.Detections(
            xyxy=np.array([[20.0, 30.0, 70.0, 80.0], [90.0, 60.0, 150.0, 110.0]]),
            class_id=np.array([0, 1]),
        )
        annotator = sv.LabelAnnotator(text_padding=4)
        expected = annotator.annotate(
            np.ascontiguousarray(view), detections, labels=["gjpqy", "car 1"]
        )
        before = parent.copy()

        # when
        annotator.annotate(view, detections, labels=["gjpqy", "car 1"])

        # then
        np.testing.assert_array_equal(view, expected)
        assert (parent != before).any()

    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE,
        reason="the NumPy backend's circles allocate their own buffers",
    )
    def test_shapes_over_half_frame_copy_frame_once(self) -> None:
        """Regions covering half of the frame fall back to one whole-frame copy."""
        # given
        view = np.zeros((240, 320, 3), dtype=np.uint8)[..., ::-1]
        detections = sv.Detections(
            xyxy=np.array([[60.0, 60.0, 80.0, 80.0], [240.0, 160.0, 260.0, 180.0]]),
            class_id=np.array([0, 1]),
        )
        annotator = sv.DotAnnotator(radius=150)

        # when
        peak = _peak_bytes(lambda: annotator.annotate(view, detections))

        # then
        # Copying each region and keeping its original would take about 3 frames.
        assert peak < view.nbytes * 1.5
        assert view.any()

    @pytest.mark.parametrize("make_annotator", MARGIN_STRESS_ANNOTATORS)
    def test_shapes_at_their_margins_match_contiguous_image(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Thick, filled, large and frame-covering shapes on a view match a copy."""
        # given
        parent = np.random.default_rng(1).integers(0, 255, (240, 320, 3), np.uint8)
        original = parent.copy()
        view = parent[..., ::-1]
        detections = sv.Detections(
            xyxy=np.array([[40.0, 60.0, 130.0, 150.0], [150.0, 90.0, 290.0, 200.0]]),
            class_id=np.array([0, 1]),
        )
        annotator = make_annotator()
        # Descenders and underscores reach furthest below the text box.
        kwargs = (
            {"labels": ["gjpqy", "Ag_|"]}
            if isinstance(annotator, sv.LabelAnnotator)
            else {}
        )
        expected = _annotate(
            annotator, np.ascontiguousarray(view), detections, **kwargs
        )

        # when
        _annotate(annotator, view, detections, **kwargs)

        # then
        np.testing.assert_array_equal(view, expected)
        assert (parent != original).any()

    @pytest.mark.parametrize("make_annotator", REGION_DRAWING_ANNOTATORS)
    def test_view_copies_less_than_frame(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Shapes drawn on a view copy only the regions they touch."""
        # given
        parent = np.random.default_rng(0).integers(0, 255, (540, 960, 3), np.uint8)
        view = parent[..., ::-1]
        detections = _grid_detections(20)
        annotator = make_annotator()
        contiguous = np.ascontiguousarray(view)
        expected = contiguous.copy()
        _annotate(annotator, expected, detections)
        contiguous_peak = _peak_bytes(
            lambda: _annotate(annotator, contiguous, detections)
        )

        # when
        peak = _peak_bytes(lambda: _annotate(annotator, view, detections))

        # then
        # A copy of the frame would add `view.nbytes`. The regions, and the originals
        # kept to restore them after a failed draw, stay within the half-frame budget.
        assert peak <= contiguous_peak + view.nbytes // 2
        np.testing.assert_array_equal(view, expected)

    @pytest.mark.parametrize("make_annotator", REGION_DRAWING_ANNOTATORS)
    def test_shapes_covering_frame_match_contiguous_image(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Frame-sized and off-frame shapes on a view match a contiguous image."""
        # given
        parent = np.random.default_rng(1).integers(0, 255, (60, 80, 3), np.uint8)
        view = parent[:, ::-1]
        detections = sv.Detections(
            xyxy=np.array(
                [[0, 0, 80, 60], [10, 10, 30, 30], [-50, -50, -20, -20]], dtype=float
            ),
            class_id=np.array([0, 1, 2]),
        )
        expected = np.ascontiguousarray(view)
        _annotate(make_annotator(), expected, detections)

        # when
        result = _annotate(make_annotator(), view, detections)

        # then
        assert result is view
        np.testing.assert_array_equal(view, expected)

    def test_box_on_channel_flipped_view_writes_parent_pixels(self) -> None:
        """A box drawn on an RGB view of a frame lands in the parent's channels."""
        # given
        parent = np.zeros((8, 8, 3), dtype=np.uint8)
        view = parent[..., ::-1]
        detections = sv.Detections(
            xyxy=np.array([[2.0, 2.0, 5.0, 5.0]]), class_id=np.array([0])
        )
        annotator = sv.BoxAnnotator(color=sv.Color.RED, thickness=1)

        # when
        annotator.annotate(view, detections)

        # then
        expected = np.zeros((8, 8), dtype=bool)
        expected[2:6, 2:6] = True
        expected[3:5, 3:5] = False
        np.testing.assert_array_equal(parent.any(axis=2), expected)
        np.testing.assert_array_equal(parent[2, 2], [255, 0, 0])

    def test_dot_on_column_step_view_writes_only_its_region(self) -> None:
        """A dot on a column-step view changes only the stepped parent columns."""
        # given
        parent = np.zeros((10, 20, 3), dtype=np.uint8)
        view = parent[:, ::2]
        detections = sv.Detections(
            xyxy=np.array([[4.0, 4.0, 6.0, 6.0]]), class_id=np.array([0])
        )
        annotator = sv.DotAnnotator(color=sv.Color.WHITE, radius=1)

        # when
        annotator.annotate(view, detections)

        # then
        assert not parent[:, 1::2].any()
        np.testing.assert_array_equal(
            parent[4:7, 8:13:2, 0], [[0, 255, 0], [255, 255, 255], [0, 255, 0]]
        )

    def test_label_with_stacked_combining_marks_on_view_matches_contiguous(
        self,
    ) -> None:
        """Marks OpenCV draws beyond the reported text size are kept on a view."""
        # given
        view = np.full((200, 400, 3), 100, dtype=np.uint8)[:, ::2]
        detections = sv.Detections(
            xyxy=np.array([[40.0, 120.0, 140.0, 150.0]]), class_id=np.array([0])
        )
        annotator = sv.LabelAnnotator(text_scale=1, text_padding=0)
        expected = annotator.annotate(
            np.ascontiguousarray(view), detections, labels=["i" + "\u0301" * 8]
        )

        # when
        annotator.annotate(view, detections, labels=["i" + "\u0301" * 8])

        # then
        np.testing.assert_array_equal(view, expected)

    @pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV copies views only")
    @pytest.mark.parametrize("make_annotator", REGION_DRAWING_ANNOTATORS)
    def test_overlapping_view_is_rejected_without_detections(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """A view OpenCV must copy whose rows overlap is rejected even when nothing
        would be drawn."""
        # given
        parent = np.zeros(128, dtype=np.uint8)
        view = np.lib.stride_tricks.as_strided(
            parent, shape=(15, 15, 3), strides=(4, 3, 1)
        )[..., ::-1]

        # when / then
        with pytest.raises(ValueError, match="overlapping"):
            _annotate(make_annotator(), view, sv.Detections.empty())

    @pytest.mark.parametrize("make_annotator", REGION_DRAWING_ANNOTATORS)
    def test_packed_overlapping_rows_are_accepted_without_detections(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Empty detections leave a view with packed overlapping rows unchanged."""
        parent = np.zeros(128, dtype=np.uint8)
        view = np.lib.stride_tricks.as_strided(
            parent, shape=(15, 15, 3), strides=(4, 3, 1)
        )
        annotator = make_annotator()
        detections = sv.Detections.empty()

        _annotate(annotator, view, detections)

        assert not parent.any()


LATE_FAILURES = [
    pytest.param({"class_id": np.array([0.0, np.nan])}, {}, "NaN", id="nan-class-id"),
    pytest.param({"class_id": None}, {}, "class_id", id="missing-class-id"),
    pytest.param(
        {"class_id": np.array([0, 1])},
        {"custom_color_lookup": np.array([0])},
        "color lookup",
        id="short-custom-color-lookup",
    ),
]

SOLID_COLOR_WITH_PALETTE_OUTLINE = [
    pytest.param(
        lambda: sv.DotAnnotator(
            color=sv.Color.RED,
            outline_thickness=2,
            outline_color=sv.ColorPalette.DEFAULT,
        ),
        id="dot",
    ),
    pytest.param(
        lambda: sv.TriangleAnnotator(
            color=sv.Color.RED,
            outline_thickness=2,
            outline_color=sv.ColorPalette.DEFAULT,
        ),
        id="triangle",
    ),
    pytest.param(
        lambda: sv.LabelAnnotator(
            color=sv.Color.RED, text_color=sv.ColorPalette.DEFAULT
        ),
        id="label",
    ),
]

TRACK_LOOKUP_ANNOTATORS = [
    pytest.param(lambda: sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK), id="box"),
    pytest.param(
        lambda: sv.DotAnnotator(
            outline_thickness=2,
            outline_color=sv.ColorPalette.DEFAULT,
            color_lookup=sv.ColorLookup.TRACK,
        ),
        id="dot",
    ),
    pytest.param(
        lambda: sv.LabelAnnotator(color_lookup=sv.ColorLookup.TRACK), id="label"
    ),
]


def _two_boxes(**fields: Any) -> sv.Detections:
    """Build two boxes on a 64x64 frame, overriding detection fields."""
    xyxy = np.array([[2.0, 2.0, 20.0, 20.0], [30.0, 30.0, 50.0, 50.0]])
    return sv.Detections(**{"xyxy": xyxy, **fields})


@pytest.mark.skipif(
    not cv2._IS_CV2_AVAILABLE,
    reason="the NumPy backend draws into views directly, as it did before",
)
class TestAnnotateViewLateFailure:
    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE, reason="OpenCV validates drawing arguments"
    )
    def test_first_failing_shape_raises_like_contiguous_image(self) -> None:
        """An earlier shape's draw error wins over a later shape's color error."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[5.0, 5.0, 20.0, 20.0], [30.0, 30.0, 50.0, 50.0]]),
            class_id=np.array([0.0, np.nan]),
        )
        annotator = sv.TriangleAnnotator(outline_thickness=-1)
        with pytest.raises(Exception) as expected:  # noqa: PT011
            annotator.annotate(np.zeros_like(parent), detections)

        # when / then
        with pytest.raises(expected.type):
            annotator.annotate(parent[..., ::-1], detections)
        assert not parent.any()

    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE, reason="OpenCV validates drawing arguments"
    )
    @pytest.mark.parametrize(
        "make_annotator",
        [
            pytest.param(lambda: sv.DotAnnotator(radius=-1), id="negative-radius"),
            pytest.param(lambda: sv.BoxAnnotator(thickness=40000), id="huge-thickness"),
            pytest.param(
                lambda: sv.TriangleAnnotator(outline_thickness=-1),
                id="negative-outline",
            ),
        ],
    )
    def test_invalid_shape_outside_view_raises_like_contiguous_image(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Arguments OpenCV rejects still raise when the shape is off the view."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[1e5, 1e5, 1e5 + 20, 1e5 + 20]]), class_id=np.array([0])
        )
        with pytest.raises(Exception) as expected:  # noqa: PT011
            make_annotator().annotate(np.zeros_like(parent), detections)

        # when / then
        with pytest.raises(expected.type):
            make_annotator().annotate(parent[..., ::-1], detections)
        assert not parent.any()

    @pytest.mark.skipif(
        not cv2._IS_CV2_AVAILABLE, reason="stubs OpenCV's rectangle drawing"
    )
    def test_failure_drawing_later_region_restores_written_regions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A draw failing after earlier regions were written leaves the view as is."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        rectangle = cv2.rectangle
        region_draws = []
        written_before_failure = False

        def fail_on_second_region(*args: Any, **kwargs: Any) -> Any:
            """Draw like OpenCV, but fail on the second region draw."""
            nonlocal written_before_failure
            image = kwargs["img"] if "img" in kwargs else args[0]
            region_draws.append(image.shape)
            if len(region_draws) == 2:
                written_before_failure = bool(parent.any())
                raise MemoryError("injected")
            return rectangle(*args, **kwargs)

        monkeypatch.setattr(cv2, "rectangle", fail_on_second_region)

        # when / then
        with pytest.raises(MemoryError, match="injected"):
            sv.BoxAnnotator(thickness=1).annotate(
                parent[..., ::-1], _two_boxes(class_id=np.array([0, 1]))
            )
        assert len(region_draws) == 2
        assert written_before_failure
        assert all(shape[:2] != (64, 64) for shape in region_draws)
        assert not parent.any()

    @pytest.mark.parametrize(("fields", "kwargs", "message"), LATE_FAILURES)
    @pytest.mark.parametrize("make_annotator", REGION_DRAWING_ANNOTATORS)
    def test_color_error_leaves_parent_unchanged(
        self,
        make_annotator: Callable[[], BaseAnnotator],
        fields: dict[str, object],
        kwargs: dict[str, object],
        message: str,
    ) -> None:
        """A color error on any detection raises before a view pixel changes."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)

        # when / then
        with pytest.raises(ValueError, match=message):
            _annotate(
                make_annotator(), parent[..., ::-1], _two_boxes(**fields), **kwargs
            )
        assert not parent.any()

    @pytest.mark.parametrize("make_annotator", SOLID_COLOR_WITH_PALETTE_OUTLINE)
    def test_second_color_error_leaves_parent_unchanged(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """A failing second color of a detection raises before a view pixel changes."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = _two_boxes(class_id=np.array([0.0, np.nan]))

        # when / then
        with pytest.raises(ValueError, match="NaN"):
            _annotate(make_annotator(), parent[..., ::-1], detections)
        assert not parent.any()

    @pytest.mark.parametrize("make_annotator", TRACK_LOOKUP_ANNOTATORS)
    def test_missing_tracker_id_leaves_parent_unchanged(
        self, make_annotator: Callable[[], BaseAnnotator]
    ) -> None:
        """Track colors without tracker ids raise before a view pixel changes."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)

        # when / then
        with pytest.raises(ValueError, match="tracker_id"):
            _annotate(
                make_annotator(),
                parent[..., ::-1],
                _two_boxes(class_id=np.array([0, 1])),
            )
        assert not parent.any()

    def test_label_count_mismatch_leaves_parent_unchanged(self) -> None:
        """Fewer labels than detections raise before a view pixel changes."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = _two_boxes(class_id=np.array([0, 1]))

        # when / then
        with pytest.raises(ValueError, match="number of labels"):
            sv.LabelAnnotator().annotate(parent[..., ::-1], detections, labels=["a"])
        assert not parent.any()

    def test_opencv_error_on_later_box_leaves_parent_unchanged(self) -> None:
        """A box OpenCV rejects raises before a view pixel changes."""
        # given
        parent = np.zeros((64, 64, 3), dtype=np.uint8)
        detections = sv.Detections(
            xyxy=np.array([[2.0, 2.0, 20.0, 20.0], [3e9, 3e9, 4e9, 4e9]]),
            class_id=np.array([0, 1]),
        )

        # when / then: OpenCV raises its own `cv2.error`
        with pytest.raises(Exception):  # noqa: PT011
            sv.BoxAnnotator().annotate(parent[..., ::-1], detections)
        assert not parent.any()


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        pytest.param(np.zeros((8, 8, 3), np.uint8), True, id="contiguous"),
        pytest.param(np.zeros((8, 8, 3), np.uint8)[2:6, 1:5], True, id="crop"),
        pytest.param(np.zeros((8, 8, 3), np.uint8)[::2], True, id="row-step"),
        pytest.param(np.zeros((8, 8), np.uint8)[1:5, 2:6], True, id="gray-crop"),
        pytest.param(np.zeros((8, 8, 3), np.uint8)[:, ::2], False, id="col-step"),
        pytest.param(np.zeros((8, 8, 3), np.uint8)[::-1], False, id="row-flip"),
        pytest.param(np.zeros((8, 8, 3), np.uint8)[..., ::-1], False, id="bgr-rgb"),
        pytest.param(np.zeros((8, 8, 4), np.uint8)[..., :3], False, id="subset"),
        pytest.param(np.zeros((2, 8, 8, 3), np.uint8), False, id="four-dims"),
        pytest.param(
            np.ndarray(
                (8, 8, 3),
                np.float32,
                buffer=np.zeros(8 * 97 + 96, np.uint8),
                strides=(97, 12, 4),
            ),
            False,
            id="padded-float-rows",
        ),
    ],
)
def test_opencv_can_draw_into_layout(
    image: npt.NDArray[np.generic], expected: bool
) -> None:
    """Only layouts OpenCV can draw into directly are accepted."""
    # when
    result = _opencv_can_draw_into(image)

    # then
    assert result is expected


@pytest.mark.skipif(not cv2._IS_CV2_AVAILABLE, reason="OpenCV checks empty images")
@pytest.mark.parametrize(
    "x_min",
    [
        pytest.param(1.0, id="near"),
        pytest.param(2e6, id="beyond-coordinate-range"),
    ],
)
@pytest.mark.parametrize(
    "make_annotator",
    [
        pytest.param(sv.BoxAnnotator, id="box"),
        pytest.param(sv.DotAnnotator, id="dot"),
        pytest.param(sv.TriangleAnnotator, id="triangle"),
        pytest.param(sv.LabelAnnotator, id="label"),
    ],
)
class TestAnnotateEmptyScene:
    """Empty scenes get OpenCV's verdict on a copy, without recursion."""

    @pytest.mark.parametrize(
        "scene",
        [
            pytest.param(np.zeros((0, 10, 3), np.uint8), id="no-rows"),
            pytest.param(np.zeros((10, 0, 3), np.uint8), id="no-columns"),
            pytest.param(np.zeros((10, 10, 0), np.uint8), id="no-channels"),
            pytest.param(np.zeros((0, 10, 3), np.uint8)[..., ::-1], id="flip"),
            pytest.param(np.zeros((9, 9, 3), np.uint8)[::-1][5:5], id="flip-crop"),
        ],
    )
    def test_rejected_scene_raises_opencv_error(
        self,
        make_annotator: Callable[[], BaseAnnotator],
        x_min: float,
        scene: npt.NDArray[np.uint8],
    ) -> None:
        """A scene whose copy OpenCV rejects raises OpenCV's error."""
        # given
        detections = sv.Detections(
            xyxy=np.array([[x_min, 0.0, x_min + 10, 10.0]]), class_id=np.array([0])
        )

        # when / then
        # OpenCV names the rejected "img"; a RecursionError would not match.
        with pytest.raises(Exception, match="img"):
            make_annotator().annotate(scene, detections)

    def test_accepted_scene_is_returned(
        self, make_annotator: Callable[[], BaseAnnotator], x_min: float
    ) -> None:
        """An empty crop whose copy OpenCV accepts is returned without an error."""
        # given
        scene = np.zeros((40, 40), dtype=np.uint8)[::-1][:, 5:5]
        detections = sv.Detections(
            xyxy=np.array([[x_min, 0.0, x_min + 10, 10.0]]), class_id=np.array([0])
        )

        # when
        result = make_annotator().annotate(scene, detections)

        # then
        assert result is scene
