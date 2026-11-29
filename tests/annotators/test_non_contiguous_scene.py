import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

import supervision as sv
from supervision.annotators.base import BaseAnnotator
from supervision.utils.conversion import _opencv_can_draw_into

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
    pytest.param(sv.PixelateAnnotator, id="pixelate"),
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
    pytest.param(sv.PixelateAnnotator, id="pixelate"),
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


class TestOpencvCanDrawInto:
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
    def test_layout(self, image: npt.NDArray[np.generic], expected: bool) -> None:
        """Only layouts OpenCV can draw into directly are accepted."""
        # when
        result = _opencv_can_draw_into(image)

        # then
        assert result is expected
