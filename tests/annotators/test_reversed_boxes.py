from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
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
    def test_reversed_box_draws_like_normal_box(
        self, annotator_class: Callable[[], Any]
    ) -> None:
        """Swapped corners give the same image and leave the input untouched."""
        image = np.random.default_rng(0).integers(0, 255, (100, 100, 3), np.uint8)
        normal = _make_detections([10, 10, 40, 40])
        reversed_box = _make_detections([40, 40, 10, 10])
        expected = annotator_class().annotate(image.copy(), normal)

        result = annotator_class().annotate(image.copy(), reversed_box)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(reversed_box.xyxy, [[40, 40, 10, 10]])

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
