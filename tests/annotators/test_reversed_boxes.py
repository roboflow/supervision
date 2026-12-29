"""Test rendering equivalence and input preservation for reversed boxes."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import supervision as sv


def _make_detections(box: list[int]) -> sv.Detections:
    """Build a single detection from one box."""
    return sv.Detections(
        xyxy=np.array([box], dtype=float),
        class_id=np.array([0]),
        confidence=np.array([0.5]),
        tracker_id=np.array([1]),
    )


class TestReversedBoxes:
    """Annotators treat a box with swapped corners like a normal box."""

    @pytest.mark.parametrize(
        "annotator_class",
        [
            sv.EllipseAnnotator,
            sv.RoundBoxAnnotator,
            sv.BlurAnnotator,
            sv.PixelateAnnotator,
            sv.CropAnnotator,
            sv.TriangleAnnotator,
            sv.LabelAnnotator,
            sv.RichLabelAnnotator,
            sv.PercentageBarAnnotator,
            sv.BackgroundOverlayAnnotator,
            sv.HeatMapAnnotator,
            pytest.param(
                partial(sv.DotAnnotator, position=sv.Position.BOTTOM_CENTER),
                id="DotAnnotator-bottom-center",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "swapped_box",
        [
            pytest.param([42, 24, 12, 69], id="x-reversed"),
            pytest.param([12, 69, 42, 24], id="y-reversed"),
            pytest.param([42, 69, 12, 24], id="both-reversed"),
        ],
    )
    def test_reversed_box_draws_like_normal_box(
        self, annotator_class: Callable[[], Any], swapped_box: list[int]
    ) -> None:
        """Swapped corners give the same image and leave the input untouched."""
        image = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
        normal = _make_detections([12, 24, 42, 69])
        reversed_box = _make_detections(swapped_box)
        expected = annotator_class().annotate(image.copy(), normal)

        result = annotator_class().annotate(image.copy(), reversed_box)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(reversed_box.xyxy, [swapped_box])

    @pytest.mark.parametrize(
        ("annotator_class", "box", "swapped_box"),
        [
            pytest.param(
                sv.BoxCornerAnnotator,
                [30, 30, 90, 90],
                [90, 90, 30, 30],
                id="BoxCornerAnnotator",
            ),
            pytest.param(
                sv.CircleAnnotator,
                [30, 30, 61, 61],
                [61, 61, 30, 30],
                id="CircleAnnotator",
            ),
        ],
    )
    def test_reversed_box_keeps_shape_size(
        self,
        annotator_class: Callable[[], Any],
        box: list[int],
        swapped_box: list[int],
    ) -> None:
        """Swapped corners keep the corner gaps and the circle radius."""
        image = np.zeros((100, 100, 3), np.uint8)
        normal = _make_detections(box)
        reversed_box = _make_detections(swapped_box)
        expected = annotator_class().annotate(image.copy(), normal)

        result = annotator_class().annotate(image.copy(), reversed_box)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(reversed_box.xyxy, [swapped_box])

    def test_reversed_box_places_icon_like_normal_box(self, tmp_path: Path) -> None:
        """Swapped corners put the icon in the same place."""
        image = np.zeros((100, 100, 3), np.uint8)
        icon_path = str(tmp_path / "icon.png")
        sv.cv2_to_pillow(np.full((16, 16, 3), 200, np.uint8)).save(icon_path)
        normal = _make_detections([10, 10, 40, 40])
        reversed_box = _make_detections([40, 40, 10, 10])
        expected = sv.IconAnnotator().annotate(image.copy(), normal, icon_path)

        result = sv.IconAnnotator().annotate(image.copy(), reversed_box, icon_path)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(reversed_box.xyxy, [[40, 40, 10, 10]])

    def test_reversed_box_extends_trace_like_normal_box(self) -> None:
        """Swapped corners give the same trace and leave the input untouched."""
        image = np.zeros((100, 100, 3), np.uint8)
        start = _make_detections([50, 50, 80, 80])
        normal = _make_detections([10, 10, 40, 40])
        reversed_box = _make_detections([40, 40, 10, 10])
        normal_trace = sv.TraceAnnotator(position=sv.Position.BOTTOM_CENTER)
        reversed_trace = sv.TraceAnnotator(position=sv.Position.BOTTOM_CENTER)
        normal_trace.annotate(image.copy(), start)
        reversed_trace.annotate(image.copy(), start)
        expected = normal_trace.annotate(image.copy(), normal)

        result = reversed_trace.annotate(image.copy(), reversed_box)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(reversed_box.xyxy, [[40, 40, 10, 10]])


class _NoncopyableDetections(sv.Detections):
    """Model detections that cannot be copied by consumers."""

    def __copy__(self) -> "_NoncopyableDetections":
        """Reject consumer copy requests."""
        raise TypeError("detections cannot be copied")


class _IdentityCopyDetections(sv.Detections):
    """Model detections whose copy hook returns the original object."""

    def __copy__(self) -> "_IdentityCopyDetections":
        """Return the existing instance."""
        return self


class _NoncopyableCoordinates(np.ma.MaskedArray):
    """Model masked coordinates with a caller-specific copy method."""

    def copy(self, order: str | None = "C") -> "_NoncopyableCoordinates":
        """Reject consumer copy requests."""
        raise TypeError("coordinates cannot be copied")


class _FixedAnchorDetections(sv.Detections):
    """Return a custom rendering anchor independent of the stored corners."""

    def get_anchors_coordinates(self, anchor: sv.Position) -> npt.NDArray[np.generic]:
        """Place each detection at the center of the test scene."""
        return np.tile([32, 32], (len(self), 1))


def _make_instance_anchored_detections(**fields: Any) -> sv.Detections:
    """Build plain detections whose anchor method is replaced on the instance."""
    detections = sv.Detections(**fields)
    anchors = np.tile([32, 32], (len(detections), 1))
    vars(detections)["get_anchors_coordinates"] = lambda anchor: anchors
    return detections


class TestCornerOrderingCompatibility:
    """Check that corner ordering preserves behavior of supported inputs."""

    @pytest.mark.parametrize("hidden_x", [5.0, np.nan])
    def test_masked_endpoint_does_not_change_visible_dot(self, hidden_x: float) -> None:
        """Ignore hidden x and order the fully visible y coordinates."""
        xyxy = np.ma.array(
            [[20.0, 40.0, hidden_x, 20.0]], mask=[[False, False, True, False]]
        )
        detections = sv.Detections(xyxy=xyxy, class_id=np.array([0]))
        expected_xyxy = [[20.0, 40.0, hidden_x, 20.0]]
        expected_mask = [[False, False, True, False]]
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        annotator = sv.DotAnnotator(color=sv.Color.RED, position=sv.Position.TOP_LEFT)
        expected = annotator.annotate(image.copy(), _make_detections([20, 20, 30, 40]))

        result = annotator.annotate(image.copy(), detections)

        assert expected[20, 20].any()
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(xyxy.data, expected_xyxy)
        np.testing.assert_array_equal(xyxy.mask, expected_mask)
        assert detections.xyxy is xyxy

    @pytest.mark.parametrize(
        ("detection_type", "box"),
        [
            pytest.param(_NoncopyableDetections, [20, 20, 30, 40], id="copy-raises"),
            pytest.param(
                _IdentityCopyDetections, [30, 40, 20, 20], id="copy-returns-self"
            ),
        ],
    )
    def test_dot_draws_without_copy_hook(
        self, detection_type: type[sv.Detections], box: list[int]
    ) -> None:
        """Render the ordered geometry while preserving caller-owned coordinates."""
        xyxy = np.array([box])
        detections = detection_type(xyxy=xyxy, class_id=np.array([0]))
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        annotator = sv.DotAnnotator(color=sv.Color.RED, position=sv.Position.TOP_LEFT)
        expected = annotator.annotate(image.copy(), _make_detections([20, 20, 30, 40]))

        result = annotator.annotate(image.copy(), detections)

        np.testing.assert_array_equal(result, expected)
        assert detections.xyxy is xyxy
        np.testing.assert_array_equal(detections.xyxy, [box])

    def test_masked_coordinate_subclass_draws_without_copy_method(self) -> None:
        """Order visible pairs without invoking a coordinate subtype's copy method."""
        data = [[20.0, 40.0, 5.0, 20.0]]
        mask = [[False, False, True, False]]
        xyxy = np.ma.array(data, mask=mask).view(_NoncopyableCoordinates)
        detections = sv.Detections(xyxy=xyxy, class_id=np.array([0]))
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        annotator = sv.DotAnnotator(color=sv.Color.RED, position=sv.Position.TOP_LEFT)
        expected = annotator.annotate(image.copy(), _make_detections([20, 20, 30, 40]))

        result = annotator.annotate(image.copy(), detections)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(xyxy.data, data)
        np.testing.assert_array_equal(xyxy.mask, mask)

    @pytest.mark.parametrize(
        "make_detections",
        [
            pytest.param(_FixedAnchorDetections, id="subclass"),
            pytest.param(_make_instance_anchored_detections, id="instance"),
        ],
    )
    def test_reversed_box_preserves_custom_dot_anchor(
        self, make_detections: Callable[..., sv.Detections]
    ) -> None:
        """Draw the caller's custom anchor for reversed boxes."""
        box = [[30, 40, 20, 20]]
        detections = make_detections(xyxy=np.array(box), class_id=np.array([0]))
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        annotator = sv.DotAnnotator(color=sv.Color.RED, position=sv.Position.TOP_LEFT)
        expected = annotator.annotate(image.copy(), _make_detections([32, 32, 40, 40]))

        result = annotator.annotate(image.copy(), detections)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(detections.xyxy, box)

    @pytest.mark.parametrize(
        "make_detections",
        [
            pytest.param(_FixedAnchorDetections, id="subclass"),
            pytest.param(_make_instance_anchored_detections, id="instance"),
        ],
    )
    def test_reversed_box_preserves_custom_crop_anchor(
        self, make_detections: Callable[..., sv.Detections]
    ) -> None:
        """Place the crop of a reversed box where the custom anchor puts it.

        The custom anchor, (32, 32), is the lower right corner of the enlarged crop.
        """
        image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
        ordered_box = make_detections(
            xyxy=np.array([[4, 4, 14, 14]]), class_id=np.array([0])
        )
        reversed_box = make_detections(
            xyxy=np.array([[14, 14, 4, 4]]), class_id=np.array([0])
        )
        annotator = sv.CropAnnotator(position=sv.Position.TOP_LEFT)
        expected = annotator.annotate(image.copy(), ordered_box)
        enlarged_crop = sv.scale_image(image[4:14, 4:14], scale_factor=2)

        result = annotator.annotate(image.copy(), reversed_box)

        np.testing.assert_array_equal(result, expected)
        # The border covers the outermost pixels of the crop.
        np.testing.assert_array_equal(result[15:30, 15:30], enlarged_crop[3:18, 3:18])
