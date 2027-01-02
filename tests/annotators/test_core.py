"""Tests for supervision/annotators/core.py."""

import math
import warnings
from collections.abc import Callable, Iterator
from fractions import Fraction
from functools import partial
from typing import Any, NoReturn, cast
from unittest.mock import MagicMock, patch

import numpy as np
import numpy.typing as npt
import pytest

from supervision import _cv2 as cv2
from supervision.annotators.base import BaseAnnotator
from supervision.annotators.core import (
    BackgroundOverlayAnnotator,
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
    IconAnnotator,
    LabelAnnotator,
    MaskAnnotator,
    OrientedBoxAnnotator,
    PercentageBarAnnotator,
    PolygonAnnotator,
    RichLabelAnnotator,
    RoundBoxAnnotator,
    TraceAnnotator,
    TriangleAnnotator,
    _blend_64_bit_exactly,
    _heatmap_hsv_to_bgr_luts,
)
from supervision.annotators.utils import (
    PENDING_TRACK_COLOR,
    PENDING_TRACK_ID,
    ColorLookup,
    Trace,
)
from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.draw.color import Color, ColorPalette
from supervision.geometry.core import Position
from tests.helpers import _create_detections, assert_image_mostly_same


def _get_concrete_annotator_subclasses(
    cls: type,
) -> Iterator[type[BaseAnnotator]]:
    """Recursively yield non-abstract BaseAnnotator subclasses."""
    assert issubclass(cls, BaseAnnotator)
    for sub in cls.__subclasses__():
        if not getattr(sub, "__abstractmethods__", None):
            yield sub
        yield from _get_concrete_annotator_subclasses(sub)


class TestAnnotatorMaskPolicy:
    """Tests for annotator mask materialization policy metadata."""

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(MaskAnnotator(), id="mask"),
            pytest.param(PolygonAnnotator(), id="polygon"),
            pytest.param(HaloAnnotator(), id="halo"),
        ],
    )
    def test_mask_required_annotators_declare_mask_requirement(
        self, annotator: BaseAnnotator
    ) -> None:
        """Annotators that require detections.mask expose the requirement."""
        assert type(annotator).requires_mask is True

    @pytest.mark.parametrize(
        "annotator",
        [
            pytest.param(BoxAnnotator(), id="box"),
            pytest.param(LabelAnnotator(), id="label"),
            pytest.param(CircleAnnotator(), id="circle"),
            pytest.param(EllipseAnnotator(), id="ellipse"),
            pytest.param(IconAnnotator(), id="icon"),
            pytest.param(TraceAnnotator(), id="trace"),
            pytest.param(BackgroundOverlayAnnotator(), id="overlay"),
            pytest.param(BackgroundOverlayAnnotator(force_box=True), id="overlay-box"),
            pytest.param(ComparisonAnnotator(), id="comparison"),
        ],
    )
    def test_mask_optional_annotators_declare_no_mask_requirement(
        self, annotator: BaseAnnotator | ComparisonAnnotator
    ) -> None:
        """Mask-optional annotators do not require mask materialization."""
        assert type(annotator).requires_mask is False

    @pytest.mark.parametrize(
        "annotator_class",
        [
            pytest.param(cls, id=cls.__name__)
            for cls in _get_concrete_annotator_subclasses(BaseAnnotator)
        ],
    )
    def test_all_subclasses_have_bool_requires_mask(
        self, annotator_class: type[BaseAnnotator]
    ) -> None:
        """Every concrete BaseAnnotator subclass declares requires_mask as a bool."""
        assert isinstance(annotator_class.requires_mask, bool)

    def test_exact_mask_requiring_annotator_set(self) -> None:
        """Only MaskAnnotator, PolygonAnnotator, HaloAnnotator require masks."""
        mask_true = {
            cls
            for cls in _get_concrete_annotator_subclasses(BaseAnnotator)
            if cls.requires_mask is True
        }
        assert mask_true == {MaskAnnotator, PolygonAnnotator, HaloAnnotator}


@pytest.mark.parametrize(
    ("factory", "expected_colors"),
    [
        (lambda: BoxAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: OrientedBoxAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: MaskAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: PolygonAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: ColorAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: HaloAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: EllipseAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: BoxCornerAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (lambda: CircleAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (
            lambda: DotAnnotator(color="#010203", outline_color="#040506"),
            {"color": (1, 2, 3), "outline_color": (4, 5, 6)},
        ),
        (
            lambda: LabelAnnotator(color="#010203", text_color="#040506"),
            {"color": (1, 2, 3), "text_color": (4, 5, 6)},
        ),
        (
            lambda: RichLabelAnnotator(color="#010203", text_color="#040506"),
            {"color": (1, 2, 3), "text_color": (4, 5, 6)},
        ),
        (lambda: TraceAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (
            lambda: TriangleAnnotator(color="#010203", outline_color="#040506"),
            {"color": (1, 2, 3), "outline_color": (4, 5, 6)},
        ),
        (lambda: RoundBoxAnnotator(color="#010203"), {"color": (1, 2, 3)}),
        (
            lambda: PercentageBarAnnotator(color="#010203", border_color="#040506"),
            {"color": (1, 2, 3), "border_color": (4, 5, 6)},
        ),
        (lambda: CropAnnotator(border_color="#010203"), {"border_color": (1, 2, 3)}),
    ],
)
def test_hex_color_support_across_annotators(
    factory: Callable[[], BaseAnnotator],
    expected_colors: dict[str, tuple[int, int, int]],
) -> None:
    """Hex inputs become the expected colors for each annotator."""
    annotator = factory()
    for attribute_name, expected_rgb in expected_colors.items():
        color = getattr(annotator, attribute_name)
        assert isinstance(color, Color)
        assert color.as_rgb() == expected_rgb


@pytest.mark.parametrize("hex_color", ["#f0f", "f0f", "#f0f8", "#FFF"])
def test_short_hex_color_matches_color_from_hex(hex_color: str) -> None:
    """Annotators accept the short hex forms that Color.from_hex documents."""
    annotator = BoxAnnotator(color=hex_color)

    assert isinstance(annotator.color, Color)
    assert annotator.color.as_rgb() == Color.from_hex(hex_color).as_rgb()


class TestBoxAnnotator:
    """Verify that BoxAnnotator correctly draws bounding boxes on an image.

    Ensures that `BoxAnnotator` correctly draws bounding boxes on an image, which is
    essential for users to visualize detection results.
    """

    def test_track_lookup_explains_missing_tracker(
        self, test_image: np.ndarray
    ) -> None:
        """Missing track IDs explain how to populate detections before annotation."""
        detections = _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0])
        annotator = BoxAnnotator(color_lookup=ColorLookup.TRACK)

        with pytest.raises(
            ValueError, match="Could not resolve color by track"
        ) as exc_info:
            annotator.annotate(scene=test_image, detections=detections)

        assert str(exc_info.value) == (
            "Could not resolve color by track because "
            "Detections do not have tracker_id. Did you run a tracker's "
            "update(...) method (e.g. ByteTrackTracker) before annotating?"
        )

    def test_annotate_with_numpy_color_lookup(self, test_image: np.ndarray) -> None:
        """Verify that annotation respects custom NumPy color lookup array.

        Scenario: Providing a custom NumPy array for color lookup instead of class IDs.
        Expected: Annotator respects the custom mapping, giving users flexible control
        over box colors (e.g., coloring by tracking ID or custom criteria).
        """
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20], [30, 30, 40, 40]], dtype=np.float32),
            confidence=np.array([0.38, 0.21], dtype=np.float32),
            class_id=np.array([0, 0], dtype=np.int64),
            tracker_id=None,
        )

        lookup = np.array([1, 0], dtype=np.int16)

        annotator = BoxAnnotator(
            color=Color.WHITE, thickness=2, color_lookup=ColorLookup.INDEX
        )

        result = annotator.annotate(
            scene=test_image.copy(),
            detections=detections,
            # Preserve int16 coverage despite the narrower public type hint.
            custom_color_lookup=lookup,  # type: ignore[arg-type]
        )
        assert_image_mostly_same(test_image, result, similarity_threshold=0.85)


@pytest.mark.parametrize(
    ("annotator_factory", "detections"),
    [
        # No ghost boxes: empty set of detections must not touch the scene.
        pytest.param(BoxAnnotator, Detections.empty(), id="box-empty"),
        pytest.param(OrientedBoxAnnotator, Detections.empty(), id="oriented-box-empty"),
        pytest.param(
            OrientedBoxAnnotator,
            Detections(xyxy=np.empty((0, 4)), data={ORIENTED_BOX_COORDINATES: []}),
            id="oriented-box-empty-with-corners",
        ),
        pytest.param(
            OrientedBoxAnnotator,
            _create_detections(xyxy=[[10, 10, 90, 90]]),
            id="oriented-box-without-obb-data",
        ),
        pytest.param(ColorAnnotator, Detections.empty(), id="color-empty"),
        pytest.param(HaloAnnotator, Detections.empty(), id="halo-empty"),
        pytest.param(
            partial(HaloAnnotator, color_lookup=ColorLookup.INDEX),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            id="halo-without-masks",
        ),
        pytest.param(EllipseAnnotator, Detections.empty(), id="ellipse-empty"),
        pytest.param(BoxCornerAnnotator, Detections.empty(), id="box-corner-empty"),
        pytest.param(CircleAnnotator, Detections.empty(), id="circle-empty"),
        pytest.param(DotAnnotator, Detections.empty(), id="dot-empty"),
        pytest.param(TriangleAnnotator, Detections.empty(), id="triangle-empty"),
        pytest.param(RoundBoxAnnotator, Detections.empty(), id="round-box-empty"),
        pytest.param(
            PercentageBarAnnotator, Detections.empty(), id="percentage-bar-empty"
        ),
    ],
)
def test_nothing_to_draw_leaves_scene_unchanged(
    annotator_factory: Callable[..., Any],
    detections: Detections,
    test_image: np.ndarray,
) -> None:
    """Empty detections, or ones lacking required data, leave the scene unchanged."""
    annotator = annotator_factory()

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    assert np.array_equal(test_image, result)


@pytest.mark.parametrize(
    ("annotator_factory", "detections", "similarity_threshold"),
    [
        pytest.param(
            partial(
                BoxAnnotator,
                color=Color.WHITE,
                thickness=2,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.85,
            id="box-single",
        ),
        # Every box of a multi-class scene is drawn.
        pytest.param(
            partial(
                BoxAnnotator,
                color=Color.WHITE,
                thickness=2,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(
                xyxy=[[10, 10, 40, 40], [60, 60, 90, 90], [10, 60, 40, 90]],
                class_id=[0, 1, 2],
            ),
            0.85,
            id="box-multiple",
        ),
        pytest.param(
            partial(
                ColorAnnotator,
                color=Color.RED,
                opacity=1.0,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.3,
            id="color",
        ),
        pytest.param(
            partial(
                EllipseAnnotator,
                color=Color.YELLOW,
                thickness=2,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.95,
            id="ellipse",
        ),
        pytest.param(
            partial(
                BoxCornerAnnotator,
                color=Color.WHITE,
                thickness=3,
                corner_length=10,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.95,
            id="box-corner",
        ),
        pytest.param(
            partial(
                CircleAnnotator,
                color=Color.GREEN,
                thickness=2,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.95,
            id="circle",
        ),
        pytest.param(
            partial(
                DotAnnotator,
                color=Color.RED,
                radius=5,
                position=Position.CENTER,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.95,
            id="dot",
        ),
        pytest.param(
            partial(
                TriangleAnnotator,
                color=Color.RED,
                base=20,
                height=20,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.95,
            id="triangle",
        ),
        pytest.param(
            partial(
                RoundBoxAnnotator,
                color=Color.BLUE,
                thickness=2,
                roundness=0.5,
                color_lookup=ColorLookup.INDEX,
            ),
            _create_detections(xyxy=[[10, 10, 90, 90]], class_id=[0]),
            0.9,
            id="round-box",
        ),
        pytest.param(
            partial(PercentageBarAnnotator, color_lookup=ColorLookup.INDEX),
            _create_detections(
                xyxy=[[10, 10, 90, 90]], confidence=[0.75], class_id=[0]
            ),
            0.93,
            id="percentage-bar",
        ),
    ],
)
def test_drawn_detections_keep_scene_mostly_similar(
    annotator_factory: Callable[..., Any],
    detections: Detections,
    similarity_threshold: float,
    test_image: np.ndarray,
) -> None:
    """Drawn detections stay within each annotator's scene similarity threshold."""
    annotator = annotator_factory()

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    assert_image_mostly_same(
        test_image, result, similarity_threshold=similarity_threshold
    )


def _spread_boxes(count: int) -> list[tuple[int, int, int, int]]:
    """Return `count` one-pixel boxes spread along a 400-pixel-wide row."""
    return [(x, 5, x + 1, 6) for x in np.linspace(0, 399, count).astype(int).tolist()]


def _scene_view(scene: npt.NDArray[np.uint8], flipped: bool) -> npt.NDArray[np.uint8]:
    """Return a fresh copy of `scene`, as a left-right flipped view if `flipped`."""
    view: npt.NDArray[np.uint8] = (
        scene[:, ::-1].copy()[:, ::-1] if flipped else scene.copy()
    )
    return view


class _ColorCalls:
    """Record which class indices a custom palette or its colors are asked for."""

    def __init__(self) -> None:
        """Start with no recorded calls."""
        self.indices: list[int] = []

    def _record(self, index: int) -> tuple[int, int, int]:
        """Record one lookup and return a color for it."""
        self.indices.append(index)
        return (0, 0, 255)

    def color(self, custom: str) -> ColorPalette:
        """Return a palette subclass, or a palette of color subclasses."""
        if custom == "palette":
            palette = MagicMock(spec=ColorPalette)
            palette.by_idx.side_effect = lambda index: self._record(index) and Color.RED
            return palette
        if custom == "indexed-list":
            indexed = _IndexedColors(Color.RED for _ in range(8))
            indexed.calls = self
            return ColorPalette(indexed)
        colors: list[Color] = []
        for index in range(8):
            color = MagicMock(spec=Color)
            color.as_bgr.side_effect = lambda index=index: self._record(index)
            colors.append(color)
        return ColorPalette(colors)


class _IndexedColors(list[Color]):
    """A color list that supports indexing only, recording each index read."""

    calls: _ColorCalls

    def __iter__(self) -> NoReturn:
        """Refuse iteration, as an indexed-only container would."""
        raise TypeError("indexed access only")

    def __getitem__(self, index: Any) -> Any:
        """Record the index and return the stored color."""
        self.calls._record(index)
        return super().__getitem__(index)


class _RecordedLookup(np.ndarray):
    """An integer array that records which positions are read one at a time."""

    reads: list[int]

    def __new__(
        cls, values: npt.NDArray[np.int_], reads: list[int]
    ) -> "_RecordedLookup":
        """Wrap `values` and record scalar reads into `reads`."""
        array = np.asarray(values).view(cls)
        array.reads = reads
        return array

    def __array_finalize__(self, obj: object) -> None:
        """Share the record with views of the array."""
        self.reads = getattr(obj, "reads", [])

    def __getitem__(self, key: Any) -> Any:
        """Record integer reads, then read as a plain array."""
        if isinstance(key, (int, np.integer)):
            self.reads.append(int(key))
        return super().__getitem__(key)


def _two_area_detections(class_id: npt.NDArray[np.int_]) -> Detections:
    """Return two masks of unequal area, the larger one second, with `class_id`."""
    mask = np.zeros((2, 60, 200), dtype=bool)
    mask[0, 5:10, 5:10] = True
    mask[1, 5:15, 150:160] = True
    return Detections(
        xyxy=np.array([[5, 5, 9, 9], [150, 5, 159, 14]], dtype=float),
        mask=mask,
        class_id=class_id,
    )


def _blurred_shapes(detections: Detections) -> list[tuple[int, ...]]:
    """Return the height and width of every region halo blurring covers on a scene."""
    with patch.object(
        HaloAnnotator,
        "_blur_masks",
        autospec=True,
        side_effect=HaloAnnotator._blur_masks,
    ) as blur:
        HaloAnnotator(kernel_size=5).annotate(
            np.zeros((100, 400, 3), dtype=np.uint8), detections
        )
    return [call.args[1].shape[:2] for call in blur.call_args_list]


class TestHaloAnnotator:
    """Tests for HaloAnnotator class."""

    def test_annotate_with_single_mask(
        self, test_image: np.ndarray, test_mask: np.ndarray
    ) -> None:
        """Test that annotate method correctly draws a single halo."""
        detections = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        annotator = HaloAnnotator(
            color=Color.BLUE,
            opacity=0.8,
            kernel_size=10,
            color_lookup=ColorLookup.INDEX,
        )
        result = annotator.annotate(scene=test_image.copy(), detections=detections)
        assert_image_mostly_same(test_image, result, similarity_threshold=0.85)

    def test_annotate_uint8_mask_matches_bool_mask(
        self, test_image: np.ndarray, test_mask: np.ndarray
    ) -> None:
        """Test that uint8 and bool masks produce identical halos."""
        detections_bool = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        detections_uint8 = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=[test_mask], class_id=[0]
        )
        assert isinstance(detections_uint8.mask, np.ndarray)
        detections_uint8.mask = detections_uint8.mask.astype(np.uint8)

        annotator = HaloAnnotator(
            color=Color.BLUE,
            opacity=0.8,
            kernel_size=10,
            color_lookup=ColorLookup.INDEX,
        )
        result_bool = annotator.annotate(
            scene=test_image.copy(), detections=detections_bool
        )
        result_uint8 = annotator.annotate(
            scene=test_image.copy(), detections=detections_uint8
        )
        assert np.array_equal(result_bool, result_uint8)

    def test_annotate_with_all_false_mask_preserves_scene(self) -> None:
        """Test that an all-False mask leaves the scene unchanged, not corrupted."""
        scene = np.full((100, 100, 3), 127, dtype=np.uint8)
        masks = [np.zeros((100, 100), dtype=bool)]
        detections = _create_detections(
            xyxy=[[10, 10, 90, 90]], mask=masks, class_id=[0]
        )
        result = HaloAnnotator().annotate(scene=scene.copy(), detections=detections)
        assert np.array_equal(result, scene)

    @pytest.mark.parametrize(
        "boxes",
        [
            pytest.param([(10, 10, 30, 40), (120, 70, 150, 90)], id="apart"),
            pytest.param([(10, 10, 30, 40), (34, 12, 50, 30)], id="halos-meet"),
            pytest.param(
                [(10, 10, 30, 30), (36, 10, 56, 30), (62, 10, 82, 30)], id="chain"
            ),
            pytest.param([(0, 0, 12, 9), (188, 91, 200, 100)], id="frame-corners"),
            pytest.param([(10, 10, 40, 40), (25, 25, 60, 60)], id="overlapping"),
            pytest.param([(10, 10, 60, 60), (20, 20, 30, 30)], id="nested"),
            pytest.param([(20, 20, 30, 30), (10, 10, 60, 60)], id="nested-small-first"),
        ],
    )
    @pytest.mark.parametrize("kernel_size", [1, 6, 9, 31])
    @pytest.mark.parametrize("channels", [None, 1, 3, 4])
    @pytest.mark.parametrize("compact", [False, True])
    @pytest.mark.parametrize("flipped", [False, True])
    def test_regions_match_whole_frame(
        self,
        boxes: list[tuple[int, int, int, int]],
        kernel_size: int,
        channels: int | None,
        compact: bool,
        flipped: bool,
    ) -> None:
        """Halos drawn region by region match halos drawn on the whole frame."""
        # given
        rng = np.random.default_rng(0)
        shape = (100, 200) if channels is None else (100, 200, channels)
        scene = rng.integers(0, 256, shape, dtype=np.uint8)
        if channels == 4:
            scene[..., 3] = np.where(rng.random((100, 200)) < 0.5, 255, 90)
        mask = np.zeros((len(boxes), 100, 200), dtype=bool)
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            mask[index, y1:y2, x1:x2] = rng.random((y2 - y1, x2 - x1)) < 0.8
        xyxy = np.array(boxes, dtype=float)
        masks: npt.NDArray[np.bool_] | CompactMask = mask
        if compact:
            masks = CompactMask.from_dense(mask, xyxy - [0, 0, 1, 1], (100, 200))
        detections = Detections(xyxy=xyxy, mask=masks, class_id=np.arange(len(boxes)))
        annotator = HaloAnnotator(kernel_size=kernel_size, opacity=0.9)
        # The whole frame with no stored mask boxes is drawn exactly as before.
        whole_frame = ([((0, 0, 200, 100), None)], None)
        with patch(
            "supervision.annotators.core._plan_halo_regions", return_value=whole_frame
        ):
            expected = annotator.annotate(_scene_view(scene, flipped), detections)

        # when
        result = annotator.annotate(_scene_view(scene, flipped), detections)

        # then
        assert np.array_equal(result, expected)

    @pytest.mark.parametrize(
        ("boxes", "whole_frame"),
        [
            pytest.param([(10, 5, 20, 15), (300, 5, 310, 15)], False, id="apart"),
            pytest.param([(20, 7, 205, 93)], False, id="just-under-half"),
            pytest.param([(20, 7, 206, 93)], True, id="exactly-half"),
            pytest.param(_spread_boxes(64), False, id="most-masks"),
            pytest.param(_spread_boxes(65), True, id="too-many-masks"),
        ],
    )
    def test_blurs_regions_unless_crowded(
        self, boxes: list[tuple[int, int, int, int]], whole_frame: bool
    ) -> None:
        """Masks are blurred in regions under half the frame and the mask cap."""
        # given
        mask = np.zeros((len(boxes), 100, 400), dtype=bool)
        for index, (x1, y1, x2, y2) in enumerate(boxes):
            mask[index, y1:y2, x1:x2] = True
        detections = Detections(
            xyxy=np.array(boxes, dtype=float) - [0, 0, 1, 1],
            mask=mask,
            class_id=np.zeros(len(boxes), dtype=int),
        )

        # when
        shapes = _blurred_shapes(detections)

        # then
        assert shapes
        assert ((100, 400) in shapes) == whole_frame
        assert len(shapes) == 1 or not whole_frame

    def test_empty_compact_mask_blurs_whole_frame(self) -> None:
        """A compact mask with no foreground takes the whole-frame path."""
        # given
        mask = np.zeros((2, 100, 400), dtype=bool)
        mask[1, 60:70, 300:310] = True
        xyxy = np.array([[10, 10, 19, 19], [300, 60, 309, 69]], dtype=float)
        detections = Detections(
            xyxy=xyxy,
            mask=CompactMask.from_dense(mask, xyxy, (100, 400)),
            class_id=np.zeros(2, dtype=int),
        )

        # when
        shapes = _blurred_shapes(detections)

        # then
        assert shapes == [(100, 400)]

    @pytest.mark.parametrize(
        ("second_mask", "kernel_size", "off_frame"),
        [
            pytest.param(False, 5, False, id="empty-mask"),
            pytest.param(True, 0, False, id="zero-kernel"),
            pytest.param(True, 5, True, id="compact-crop-off-frame"),
        ],
    )
    def test_invalid_color_raises_first(
        self, second_mask: bool, kernel_size: int, off_frame: bool
    ) -> None:
        """An invalid color raises before anything else, and leaves the scene."""
        # given
        mask = np.zeros((2, 80, 100), dtype=bool)
        mask[0, 10:20, 10:20] = True
        mask[1, 50:60, 50:60] = second_mask
        masks: npt.NDArray[np.bool_] | CompactMask = mask
        if off_frame:
            # Public constructors clip crops to the image, so only the raw
            # constructor can place the second crop past the frame's edges.
            compact = CompactMask.from_dense(
                mask, np.array([[10, 10, 19, 19], [50, 50, 59, 59]]), (80, 100)
            )
            offsets = compact.offsets.copy()
            offsets[1] = (200, 200)
            masks = CompactMask(compact._rles, compact._crop_shapes, offsets, (80, 100))
        detections = Detections(
            xyxy=np.array([[10, 10, 19, 19], [50, 50, 60, 60]], dtype=float),
            mask=masks,
            class_id=np.zeros(2, dtype=int),
            tracker_id=np.array([PENDING_TRACK_ID, 5]),
        )
        annotator = HaloAnnotator(
            color=ColorPalette([]),
            color_lookup=ColorLookup.TRACK,
            kernel_size=kernel_size,
        )
        scene = np.zeros((80, 100, 3), dtype=np.uint8)

        # when
        with pytest.raises(ValueError, match="must contain at least one color"):
            annotator.annotate(scene, detections)

        # then
        assert not scene.any()

    @pytest.mark.parametrize("custom", ["palette", "colors", "indexed-list"])
    def test_colors_are_looked_up_in_area_order(self, custom: str) -> None:
        """A custom palette or color is asked once per mask, largest mask first."""
        # given
        detections = _two_area_detections(np.array([3, 7]))
        calls = _ColorCalls()
        annotator = HaloAnnotator(color=calls.color(custom), kernel_size=5)

        # when
        annotator.annotate(np.zeros((60, 200, 3), dtype=np.uint8), detections)

        # then
        assert calls.indices == [7, 3]

    @pytest.mark.parametrize("source", ["custom_color_lookup", "class_id"])
    def test_lookup_array_subclass_is_read_in_area_order(self, source: str) -> None:
        """A lookup array subclass is read from the largest mask down."""
        # given
        reads: list[int] = []
        lookup = _RecordedLookup(np.array([3, 7]), reads)
        detections = _two_area_detections(
            lookup if source == "class_id" else np.array([3, 7])
        )
        custom_lookup = lookup if source == "custom_color_lookup" else None
        annotator = HaloAnnotator(kernel_size=5)

        # when
        annotator.annotate(
            np.zeros((60, 200, 3), dtype=np.uint8),
            detections,
            custom_color_lookup=custom_lookup,
        )

        # then
        assert reads[-2:] == [1, 0]

    def test_regions_share_the_brightest_halo(self) -> None:
        """A dim halo far from a bright one is scaled by the bright one, as before."""
        # given
        scene = np.zeros((60, 200, 3), dtype=np.uint8)
        mask = np.zeros((2, 60, 200), dtype=bool)
        mask[0, 20:40, 10:30] = True
        mask[1, 20:40, 170:190] = True
        detections = Detections(
            xyxy=np.array([[10, 20, 29, 39], [170, 20, 189, 39]], dtype=float),
            mask=mask,
            class_id=np.array([0, 1]),
        )
        palette = ColorPalette([Color(255, 255, 255), Color(40, 40, 40)])
        annotator = HaloAnnotator(color=palette, kernel_size=5, opacity=1.0)

        # when
        result = annotator.annotate(scene, detections)

        # then
        # Next to each mask the blur window holds 2 of 5 mask columns: 102 for white
        # and 16 for the dim color. White is the brightest halo, so it is drawn fully
        # and the dim one at 16 / 102 opacity: 16 * 16 / 102 = 2.5. Alone it is 16.
        assert result[30, 30].tolist() == [102, 102, 102]
        assert result[30, 190].tolist() == [2, 2, 2]

    @pytest.fixture
    def halo_detections(self) -> Detections:
        """Create a single square mask for a 100-by-300 scene."""
        mask = np.zeros((100, 300), dtype=bool)
        mask[20:30, 20:30] = True
        return _create_detections(xyxy=[[20, 20, 30, 30]], mask=[mask], class_id=[0])

    @pytest.mark.parametrize(
        ("dtype", "channels", "value", "opacity", "halo_pixel"),
        [
            pytest.param(np.uint16, 3, 1000, 0.8, [212, 203, 207], id="uint16"),
            pytest.param(np.uint16, 0, 1000, 0.8, 212, id="uint16-gray"),
            pytest.param(
                np.uint16,
                4,
                [1000, 1000, 1000, 500],
                0.8,
                [212, 203, 207, 500],
                id="uint16-bgra",
            ),
            pytest.param(np.int16, 3, -5, 0.8, [11, 3, 7], id="int16-negative"),
            pytest.param(np.float32, 3, 10.7, 0.8, [14.94, 6.14, 10.14], id="float32"),
            pytest.param(np.int64, 3, 2**63 - 1, 1.0, [16, 5, 10], id="int64-full"),
            pytest.param(np.uint64, 3, 2**64 - 1, 1.0, [16, 5, 10], id="uint64-full"),
            pytest.param(np.uint16, 3, 2**16 - 1, 1.0, [16, 5, 10], id="uint16-full"),
        ],
    )
    def test_non_uint8_scene_blends_only_halo_pixels(
        self,
        dtype: npt.DTypeLike,
        channels: int,
        value: float | list[int],
        opacity: float,
        halo_pixel: float | list[float],
        halo_detections: Detections,
    ) -> None:
        """Non-uint8 scenes keep their dtype and every pixel outside the halo."""
        shape = (100, 300, channels) if channels else (100, 300)
        scene: npt.NDArray[Any] = np.full(shape, value, dtype=dtype)

        result = HaloAnnotator(opacity=opacity).annotate(
            scene=scene.copy(), detections=halo_detections
        )

        assert result.dtype == dtype
        assert np.allclose(result[25, 15], halo_pixel, atol=1e-5)
        assert np.array_equal(result[:, 100:], scene[:, 100:])
        assert np.array_equal(result[20:30, 20:30], scene[20:30, 20:30])

    @pytest.mark.parametrize(
        ("dtype", "value"),
        [
            pytest.param(np.int64, 2**63 - 1, id="int64-max"),
            pytest.param(np.int64, 2**63 - 2, id="int64-below-max"),
            pytest.param(np.int64, 2**53 + 3, id="int64-above-float-precision"),
            pytest.param(np.int64, 2**53 + 1, id="int64-rounds-into-float-range"),
            pytest.param(np.int64, 2**53 - 1, id="int64-just-below-float-exact"),
            pytest.param(np.int64, -(2**53 + 1), id="int64-below-float-precision"),
            pytest.param(np.int64, -(2**53) + 1, id="int64-just-inside-negative-exact"),
            pytest.param(np.int64, -(2**63), id="int64-min"),
            pytest.param(np.uint64, 2**64 - 1, id="uint64-max"),
            pytest.param(np.uint64, 2**64 - 2, id="uint64-below-max"),
            pytest.param(np.uint64, 2**53 + 3, id="uint64-above-float-precision"),
            pytest.param(np.uint64, 2**53 + 1, id="uint64-rounds-into-float-range"),
            pytest.param(np.uint64, 2**53 - 1, id="uint64-just-below-float-exact"),
            pytest.param(np.uint64, 0, id="uint64-min"),
        ],
    )
    def test_faint_halo_keeps_64_bit_values(
        self, dtype: npt.DTypeLike, value: int, halo_detections: Detections
    ) -> None:
        """A faint halo keeps 64-bit values exactly, including the dtype limits."""
        scene: npt.NDArray[Any] = np.full((100, 300, 3), value, dtype=dtype)

        with np.errstate(invalid="raise"):
            result = HaloAnnotator(opacity=1e-20).annotate(
                scene=scene.copy(), detections=halo_detections
            )

        assert np.array_equal(result, scene)

    @pytest.mark.parametrize("opacity", [0.8, 1.0, 1.5])
    @pytest.mark.parametrize(
        ("dtype", "reference_dtype", "low", "high"),
        [
            pytest.param(np.int64, np.int32, -1000, 1000, id="signed"),
            pytest.param(np.uint64, np.uint16, 0, 256, id="unsigned"),
        ],
    )
    def test_small_64_bit_values_match_narrower_integer_blend(
        self,
        dtype: npt.DTypeLike,
        reference_dtype: npt.DTypeLike,
        low: int,
        high: int,
        opacity: float,
        halo_detections: Detections,
    ) -> None:
        """Small 64-bit pixel values blend the same way as narrower integers."""
        scene = np.random.default_rng(0).integers(low, high, (100, 300, 3))
        annotator = HaloAnnotator(opacity=opacity)

        result = annotator.annotate(
            scene=scene.astype(dtype), detections=halo_detections
        )
        reference = annotator.annotate(
            scene=scene.astype(reference_dtype), detections=halo_detections
        )

        assert np.array_equal(result, reference)

    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_huge_opacity_saturates_64_bit_scene(
        self, dtype: npt.DTypeLike, halo_detections: Detections
    ) -> None:
        """An opacity far above 1 saturates 64-bit pixels without an invalid cast."""
        with np.errstate(invalid="raise"):
            result = HaloAnnotator(opacity=1e20).annotate(
                scene=np.zeros((100, 300, 3), dtype=dtype), detections=halo_detections
            )

        assert result.max() == np.iinfo(dtype).max

    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param(np.uint8, id="uint8"),
            pytest.param(np.int64, id="int64"),
            pytest.param(np.float32, id="float32"),
        ],
    )
    def test_extreme_opacity_matches_default_under_strict_errors(
        self, dtype: npt.DTypeLike, halo_detections: Detections
    ) -> None:
        """Strict NumPy error handling preserves the default blend for huge opacity."""
        scene: npt.NDArray[Any] = np.zeros((100, 300, 3), dtype=dtype)
        annotator = HaloAnnotator(opacity=1e308)
        expected = annotator.annotate(scene=scene.copy(), detections=halo_detections)

        with np.errstate(all="raise"):
            result = annotator.annotate(scene=scene, detections=halo_detections)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("dtype", "value"),
        [
            pytest.param(np.int64, -(2**63), id="signed-min"),
            pytest.param(np.uint64, 2**64 - 1, id="unsigned-max"),
        ],
    )
    @pytest.mark.parametrize(
        "weight",
        [
            0.75,
            0.8,
            pytest.param(2.0**-11, id="shift-63"),
            pytest.param(2.0**-12, id="shift-64"),
            pytest.param(2.0**-13, id="shift-65"),
            pytest.param(float.fromhex("0x0.0000000000001p-1022"), id="subnormal"),
            pytest.param(1.5, id="overshoot"),
        ],
    )
    def test_exact_64_bit_blend_matches_fraction(
        self, dtype: npt.DTypeLike, value: int, weight: float
    ) -> None:
        """Large integer pixels move by the exact truncated fractional change."""
        halo_color = 16
        pixels = np.array([[value]], dtype=dtype)
        colors = np.array([[halo_color]], dtype=np.uint8)
        weights = np.array([[weight]])
        limits = np.iinfo(dtype)
        blended = value + int(Fraction(weight) * (halo_color - value))
        expected = min(max(blended, limits.min), limits.max)

        result = _blend_64_bit_exactly(pixels, colors, weights, limits)

        assert result.tolist() == [[expected]]


@pytest.mark.parametrize(
    ("annotator_class", "position_argument"),
    [
        pytest.param(CropAnnotator, "position", id="crop"),
        pytest.param(DotAnnotator, "position", id="dot"),
        pytest.param(HeatMapAnnotator, "position", id="heat-map"),
        pytest.param(IconAnnotator, "icon_position", id="icon"),
        pytest.param(LabelAnnotator, "text_position", id="label"),
        pytest.param(PercentageBarAnnotator, "position", id="percentage-bar"),
        pytest.param(RichLabelAnnotator, "text_position", id="rich-label"),
        pytest.param(TriangleAnnotator, "position", id="triangle"),
    ],
)
def test_empty_detections_leave_scene_unchanged(
    annotator_class: Callable[..., Any],
    position_argument: str,
    test_image: np.ndarray,
) -> None:
    """A frame with no detections has no anchors, so it must not demand a mask."""
    annotator = annotator_class(**{position_argument: Position.CENTER_OF_MASS})

    result = annotator.annotate(scene=test_image.copy(), detections=Detections.empty())

    assert np.array_equal(result, test_image)


class TestBoxCornerAnnotator:
    """Tests for BoxCornerAnnotator class."""

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([50, 40, 58, 46], id="shorter-on-both-axes"),
            pytest.param([50, 40, 58, 90], id="narrow"),
            pytest.param([50, 40, 100, 46], id="flat"),
            pytest.param([50.2, 40, 50.9, 60], id="sub-pixel-width"),
        ],
    )
    def test_corners_stay_inside_box_shorter_than_corner_length(
        self, xyxy: list[float]
    ) -> None:
        """Corner lines of a box shorter than `corner_length` stop at its edges."""
        scene = np.zeros((140, 200, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[xyxy], class_id=[0])
        annotator = BoxCornerAnnotator(color=Color.WHITE, thickness=4, corner_length=15)

        result = annotator.annotate(scene=scene, detections=detections)

        rows, columns = np.nonzero(result.any(axis=-1))
        x1, y1, x2, y2 = np.asarray(xyxy).astype(int)
        half_thickness = 2
        assert columns.min() >= x1 - half_thickness
        assert columns.max() <= x2 + half_thickness
        assert rows.min() >= y1 - half_thickness
        assert rows.max() <= y2 + half_thickness

    def test_short_box_has_complete_outline(self) -> None:
        """Short corner segments meet to form the complete box outline."""
        scene = np.zeros((30, 30, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[5, 7, 13, 13]], class_id=[0])
        annotator = BoxCornerAnnotator(color=Color.WHITE, thickness=1, corner_length=15)

        result = annotator.annotate(scene=scene, detections=detections)

        expected = np.zeros_like(scene)
        expected[7, 5:14] = 255
        expected[13, 5:14] = 255
        expected[7:14, 5] = 255
        expected[7:14, 13] = 255
        np.testing.assert_array_equal(result, expected)

    def test_keeps_corner_length_for_box_longer_than_it(self) -> None:
        """A box longer than `corner_length` keeps full lines and the gap between."""
        scene = np.zeros((140, 200, 3), dtype=np.uint8)
        detections = _create_detections(xyxy=[[20, 20, 120, 90]], class_id=[0])
        annotator = BoxCornerAnnotator(color=Color.WHITE, thickness=1, corner_length=15)

        result = annotator.annotate(scene=scene, detections=detections)

        top_edge_columns = np.nonzero(result[20].any(axis=-1))[0]
        expected = np.r_[np.arange(20, 36), np.arange(105, 121)]
        np.testing.assert_array_equal(top_edge_columns, expected)


@pytest.mark.parametrize(
    ("helper", "args"),
    [
        pytest.param(
            PercentageBarAnnotator.calculate_border_coordinates,
            ((10, 10), (4, 4), cast(Position, "invalid")),
            id="percentage-bar",
        ),
        pytest.param(
            CropAnnotator.calculate_crop_coordinates,
            ((10, 10), (4, 4), cast(Position, "invalid")),
            id="crop",
        ),
    ],
)
def test_position_helpers_unknown_position_raises(
    helper: Any, args: tuple[Any, Any, Any]
) -> None:
    """Unsupported positions must raise instead of returning None."""
    with pytest.raises(ValueError, match="Unsupported position"):
        helper(*args)


class TestTraceAnnotatorReset:
    """Tests for TraceAnnotator.reset() clearing accumulated trace history."""

    def test_reset_empties_trace_buffers(self, test_image: np.ndarray) -> None:
        """Reset() must clear the underlying Trace buffers to their empty state."""
        annotator = TraceAnnotator(trace_length=10)
        detections = _create_detections(
            xyxy=[[10, 10, 30, 30]], class_id=[1], tracker_id=[7]
        )
        annotator.annotate(scene=test_image.copy(), detections=detections)

        annotator.reset()

        assert annotator.trace.frame_id.shape == (0,)
        assert annotator.trace.xy.shape == (0, 2)
        assert annotator.trace.tracker_id.shape == (0,)
        assert annotator.trace.current_frame_id == 0

    def test_reset_matches_fresh_annotator(self, test_image: np.ndarray) -> None:
        """After reset() a reused annotator must render identically to a fresh one.

        The two streams reuse the same ``tracker_id`` but follow spatially distinct
        paths. If reset were a no-op, ``Trace.get`` would return the first stream's
        points concatenated with the second's and draw a spurious polyline bridging the
        two paths; only a genuine reset leaves solely the second stream's points, so
        byte-equality with a never-used annotator can hold only when the prior history
        was actually discarded. ``trace_length`` is large enough that no windowing
        prunes away the stale points that a broken reset would leave behind.
        """
        first_stream = [
            _create_detections(
                xyxy=[[10 + step * 6, 10 + step * 6, 20 + step * 6, 20 + step * 6]],
                class_id=[1],
                tracker_id=[7],
            )
            for step in range(5)
        ]
        second_stream = [
            _create_detections(
                xyxy=[[80 - step * 6, 10 + step * 6, 90 - step * 6, 20 + step * 6]],
                class_id=[1],
                tracker_id=[7],
            )
            for step in range(5)
        ]
        reused = TraceAnnotator(trace_length=30)
        reused_scene = test_image.copy()
        for detections in first_stream:
            reused_scene = reused.annotate(scene=reused_scene, detections=detections)
        reused.reset()
        reused_scene = test_image.copy()
        for detections in second_stream:
            reused_scene = reused.annotate(scene=reused_scene, detections=detections)

        fresh = TraceAnnotator(trace_length=30)
        fresh_scene = test_image.copy()
        for detections in second_stream:
            fresh_scene = fresh.annotate(scene=fresh_scene, detections=detections)

        assert np.array_equal(reused_scene, fresh_scene)


def test_trace_annotator_joins_no_points_of_one_frame(
    test_image: np.ndarray,
) -> None:
    """Two boxes sharing a `tracker_id` draw no line on their first frame."""
    detections = _create_detections(
        xyxy=[[10, 10, 20, 20], [60, 60, 80, 80]],
        class_id=[1, 1],
        tracker_id=[7, 7],
    )

    scene = TraceAnnotator().annotate(scene=test_image.copy(), detections=detections)

    np.testing.assert_array_equal(scene, test_image)


def test_trace_get_returns_first_position_of_each_frame() -> None:
    """Trace lookup returns the first anchor per frame for a repeated tracker ID."""
    trace = Trace()
    for offset in (0, 10):
        trace.put(
            _create_detections(
                xyxy=[
                    [offset, 0, offset + 2, 2],
                    [50, 50, 60, 60],
                ],
                tracker_id=[7, 7],
            )
        )

    np.testing.assert_array_equal(trace.get(tracker_id=7), [[1, 1], [11, 1]])


class TestTraceAnnotatorSmoothStationary:
    """Regression tests for TraceAnnotator(smooth=True) on stationary tracker ids."""

    @pytest.mark.parametrize(
        ("smooth", "xyxy", "tracker_id", "frame_count"),
        [
            # Identical anchors fill the trace buffer with duplicate points, and
            # `scipy.splprep` rejects a zero-length curve with
            # `ValueError: Invalid inputs.`
            pytest.param(True, [100, 100, 120, 120], 42, 6, id="smooth-stationary"),
            # With len(xy) == 1 the drawing guard skips cv2.polylines; the dedup path
            # runs on an empty np.diff result.
            pytest.param(True, [50, 50, 70, 70], 1, 1, id="smooth-single-frame"),
            # Regression guard: smoothing refactor must not alter smooth=False path.
            pytest.param(False, [100, 100, 120, 120], 42, 6, id="raw-stationary"),
        ],
    )
    def test_fixed_position_track_keeps_scene_shape(
        self,
        test_image: np.ndarray,
        smooth: bool,
        xyxy: list[int],
        tracker_id: int,
        frame_count: int,
    ) -> None:
        """Track held at one anchor annotates without crashing, smoothed or not."""
        detections = _create_detections(
            xyxy=[xyxy], class_id=[1], tracker_id=[tracker_id]
        )
        annotator = TraceAnnotator(smooth=smooth, trace_length=10)
        scene = test_image.copy()
        for _ in range(frame_count):
            scene = annotator.annotate(scene=scene, detections=detections)
        assert scene.shape == test_image.shape

    def test_smooth_trace_still_renders_for_moving_tracker(
        self, test_image: np.ndarray
    ) -> None:
        """Moving tracker must produce a spline trace distinct from the raw polyline.

        Compares smooth=True output against smooth=False for the same movement path to
        confirm the smoothing path is actually exercised (not just that some pixels
        changed).
        """
        smooth_annotator = TraceAnnotator(smooth=True, trace_length=10, thickness=2)
        raw_annotator = TraceAnnotator(smooth=False, trace_length=10, thickness=2)
        scene_smooth = test_image.copy()
        scene_raw = test_image.copy()
        for offset in range(6):
            detections = _create_detections(
                xyxy=[
                    [10 + offset * 5, 10 + offset * 5, 30 + offset * 5, 30 + offset * 5]
                ],
                class_id=[1],
                tracker_id=[7],
            )
            scene_smooth = smooth_annotator.annotate(
                scene=scene_smooth, detections=detections
            )
            scene_raw = raw_annotator.annotate(scene=scene_raw, detections=detections)
        # After 4+ unique anchor positions the spline path fires and diverges from the
        # raw polyline — the two output images must differ.
        assert not np.array_equal(scene_smooth, scene_raw)

    @pytest.mark.parametrize(
        "unique_positions",
        [1, 2, 3, 4],
    )
    def test_smooth_does_not_crash_for_unique_point_counts(
        self, test_image: np.ndarray, unique_positions: int
    ) -> None:
        """Smooth=True must not crash for any unique-position count from 1 to 4.

        Each position is repeated twice to simulate brief holds between moves. Covers
        the boundary at len(unique_xy) == 4 where splprep first fires.
        """
        annotator = TraceAnnotator(smooth=True, trace_length=10, thickness=2)
        scene = test_image.copy()
        for pos_idx in range(unique_positions):
            for _ in range(2):
                x = 10 + pos_idx * 15
                detections = _create_detections(
                    xyxy=[[x, x, x + 15, x + 15]],
                    class_id=[1],
                    tracker_id=[99],
                )
                scene = annotator.annotate(scene=scene, detections=detections)
        assert scene.shape == test_image.shape

    def test_smooth_fallback_matches_raw_when_fewer_than_four_unique_points(
        self, test_image: np.ndarray
    ) -> None:
        """With <4 unique positions smooth=True output must match smooth=False.

        Verifies the dedup-then-fallback path: when unique_xy has ≤3 points,
        both branches use the same raw-polyline draw.
        """
        annotator_smooth = TraceAnnotator(smooth=True, trace_length=10, thickness=2)
        annotator_raw = TraceAnnotator(smooth=False, trace_length=10, thickness=2)
        scene_smooth = test_image.copy()
        scene_raw = test_image.copy()
        for pos_idx in range(3):
            for _ in range(2):
                x = 10 + pos_idx * 15
                detections = _create_detections(
                    xyxy=[[x, x, x + 15, x + 15]],
                    class_id=[1],
                    tracker_id=[99],
                )
                scene_smooth = annotator_smooth.annotate(
                    scene=scene_smooth, detections=detections
                )
                scene_raw = annotator_raw.annotate(
                    scene=scene_raw, detections=detections
                )
        assert np.array_equal(scene_smooth, scene_raw)


class TestTraceAnnotatorEmptyDetections:
    """Tests for TraceAnnotator on frames in which nothing was detected."""

    def test_empty_detections_annotate_without_raising(
        self, test_image: np.ndarray
    ) -> None:
        """A frame that detected nothing is not a missing-tracker error."""
        annotator = TraceAnnotator()
        detections = _create_detections(
            xyxy=[[10, 10, 30, 30]], class_id=[0], tracker_id=[1]
        )
        annotator.annotate(scene=test_image.copy(), detections=detections)

        scene = annotator.annotate(
            scene=test_image.copy(), detections=Detections.empty()
        )

        assert scene.shape == test_image.shape

    def test_empty_detections_leave_scene_untouched(
        self, test_image: np.ndarray
    ) -> None:
        """With nothing to trace there is nothing to draw."""
        annotator = TraceAnnotator()

        scene = annotator.annotate(
            scene=test_image.copy(), detections=Detections.empty()
        )

        assert np.array_equal(scene, test_image)

    def test_empty_detections_advance_trace_window(
        self, test_image: np.ndarray
    ) -> None:
        """An empty frame counts toward trace_length like any other frame."""
        annotator = TraceAnnotator()

        annotator.annotate(scene=test_image.copy(), detections=Detections.empty())

        assert annotator.trace.current_frame_id == 1

    def test_populated_detections_without_tracker_id_still_raise(
        self, test_image: np.ndarray
    ) -> None:
        """Forgetting to plug in a tracker remains an error worth reporting."""
        annotator = TraceAnnotator()
        detections = _create_detections(xyxy=[[10, 10, 30, 30]], class_id=[0])

        with pytest.raises(ValueError, match="tracker_id"):
            annotator.annotate(scene=test_image.copy(), detections=detections)

    def test_center_of_mass_position_annotates_empty_detections_without_raising(
        self, test_image: np.ndarray
    ) -> None:
        """`CENTER_OF_MASS` must not demand a mask from an empty batch.

        `Position.CENTER_OF_MASS` normally requires a detection mask, but an empty frame
        carries no anchors to compute, so `annotate` must not raise even though
        `TraceAnnotator` was configured for that anchor.
        """
        annotator = TraceAnnotator(position=Position.CENTER_OF_MASS)

        scene = annotator.annotate(
            scene=test_image.copy(), detections=Detections.empty()
        )

        assert scene.shape == test_image.shape

    def test_track_reappearing_after_long_gap_drops_its_stale_trail(
        self, test_image: np.ndarray
    ) -> None:
        """Points older than trace_length elapsed frames are pruned on reappearance.

        Mirrors `TestTraceEmptyFrames.
        test_track_reappearing_after_long_gap_drops_its_stale_trail` in
        `tests/annotators/test_utils.py`, but drives the scenario through the
        public `annotate()` entry point instead of calling `Trace.put`
        directly, so the annotator-level integration path is covered too.
        """
        annotator = TraceAnnotator(trace_length=3)
        for x in (10, 20, 30):
            annotator.annotate(
                scene=test_image.copy(),
                detections=_create_detections(
                    xyxy=[[x, 0, x + 5, 5]], class_id=[0], tracker_id=[1]
                ),
            )
        for _ in range(5):
            annotator.annotate(scene=test_image.copy(), detections=Detections.empty())

        annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[90, 0, 95, 5]], class_id=[0], tracker_id=[1]
            ),
        )

        assert np.array_equal(
            annotator.trace.get(tracker_id=1), np.array([[92.5, 2.5]])
        )


@pytest.mark.parametrize(
    "annotator_factory",
    [
        pytest.param(LabelAnnotator, id="label-text"),
        pytest.param(RichLabelAnnotator, id="rich-label-text"),
        pytest.param(partial(DotAnnotator, outline_thickness=2), id="dot-outline"),
        pytest.param(
            partial(TriangleAnnotator, outline_thickness=2), id="triangle-outline"
        ),
    ],
)
def test_pending_track_greys_only_the_main_color(
    annotator_factory: Callable[..., Any], test_image: np.ndarray
) -> None:
    """A pending track keeps its label text and outline colors on the grey fill."""
    detections = _create_detections(
        xyxy=[[20, 40, 80, 90]], class_id=[0], tracker_id=[PENDING_TRACK_ID]
    )
    grey_annotator = annotator_factory(
        color=PENDING_TRACK_COLOR, color_lookup=ColorLookup.INDEX
    )
    expected = grey_annotator.annotate(scene=test_image.copy(), detections=detections)
    annotator = annotator_factory(color_lookup=ColorLookup.TRACK)

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("annotator_factory", "color_argument"),
    [
        pytest.param(LabelAnnotator, "text_color", id="label-text"),
        pytest.param(RichLabelAnnotator, "text_color", id="rich-label-text"),
        pytest.param(
            partial(DotAnnotator, outline_thickness=2),
            "outline_color",
            id="dot-outline",
        ),
        pytest.param(
            partial(TriangleAnnotator, outline_thickness=2),
            "outline_color",
            id="triangle-outline",
        ),
    ],
)
def test_pending_track_accepts_empty_secondary_palette(
    annotator_factory: Callable[..., Any], color_argument: str, test_image: np.ndarray
) -> None:
    """An empty secondary palette retains the pending-track grey fallback."""
    detections = _create_detections(
        xyxy=[[20, 40, 80, 90]], class_id=[0], tracker_id=[PENDING_TRACK_ID]
    )
    expected_annotator = annotator_factory(
        color=PENDING_TRACK_COLOR,
        color_lookup=ColorLookup.INDEX,
        **{color_argument: PENDING_TRACK_COLOR},
    )
    expected = expected_annotator.annotate(
        scene=test_image.copy(), detections=detections
    )
    annotator = annotator_factory(
        color_lookup=ColorLookup.TRACK, **{color_argument: ColorPalette(colors=[])}
    )

    result = annotator.annotate(scene=test_image.copy(), detections=detections)

    np.testing.assert_array_equal(result, expected)


class TestTraceAnnotatorPendingTracks:
    """Tests for frames that carry negative tracker IDs."""

    def test_rejects_lookup_not_sized_to_original_detections(
        self, test_image: np.ndarray
    ) -> None:
        """A lookup cannot become valid only after pending tracks are removed."""
        annotator = TraceAnnotator()
        detections = _create_detections(
            xyxy=[[0, 0, 10, 10], [40, 40, 60, 60]],
            class_id=[0, 0],
            tracker_id=[-1, 7],
        )

        with pytest.raises(
            ValueError,
            match="Length of color lookup 1 does not match length of detections 2",
        ):
            annotator.annotate(
                scene=test_image.copy(),
                detections=detections,
                custom_color_lookup=np.array([1]),
            )

    def test_custom_color_lookup_stays_aligned_when_track_is_pending(
        self, test_image: np.ndarray
    ) -> None:
        """Only confirmed tracks enter history and draw in their assigned colour."""
        palette = ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
        annotator = TraceAnnotator(color=palette, thickness=1)
        custom_color_lookup = np.array([0, 1, 2])
        annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[0, 0, 10, 10], [0, 20, 10, 30], [40, 40, 60, 60]],
                class_id=[0, 0, 0],
                tracker_id=[-2, -1, 0],
            ),
            custom_color_lookup=custom_color_lookup,
        )

        scene = annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[20, 0, 30, 10], [20, 20, 30, 30], [60, 40, 80, 60]],
                class_id=[0, 0, 0],
                tracker_id=[-2, -1, 0],
            ),
            custom_color_lookup=custom_color_lookup,
        )

        expected = test_image.copy()
        expected[50, 50:71] = Color.BLUE.as_bgr()
        np.testing.assert_array_equal(annotator.trace.tracker_id, [0, 0])
        np.testing.assert_array_equal(scene, expected)

    def test_ignores_negative_ids_held_in_object_arrays(
        self, test_image: np.ndarray
    ) -> None:
        """A negative number in an object array is unconfirmed like any other."""
        annotator = TraceAnnotator(thickness=1)
        for xyxy in (
            [[0, 0, 10, 10], [40, 40, 60, 60]],
            [[0, 0, 10, 10], [60, 40, 80, 60]],
        ):
            detections = _create_detections(
                xyxy=xyxy, class_id=[0, 0], tracker_id=[-2, 7]
            )
            detections.tracker_id = np.array([-2, 7], dtype=object)
            annotator.annotate(scene=test_image.copy(), detections=detections)

        np.testing.assert_array_equal(annotator.trace.tracker_id, [7, 7])

    @pytest.mark.parametrize("last_tracker_id", [8, 7])
    def test_index_color_lookup_keeps_input_row_of_confirmed_track(
        self, test_image: np.ndarray, last_tracker_id: int
    ) -> None:
        """A confirmed track keeps the color of its first input row."""
        palette = ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
        annotator = TraceAnnotator(
            color=palette, color_lookup=ColorLookup.INDEX, thickness=1
        )
        annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[0, 0, 10, 10], [40, 40, 60, 60]],
                class_id=[0, 0],
                tracker_id=[-2, 7],
            ),
        )

        scene = annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[0, 0, 10, 10], [60, 40, 80, 60], [80, 40, 90, 60]],
                class_id=[0, 0, 0],
                tracker_id=[-2, 7, last_tracker_id],
            ),
        )

        assert tuple(scene[50, 60]) == palette.by_idx(1).as_bgr()
        np.testing.assert_array_equal(scene[50, 80], test_image[50, 80])


class TestTraceAnnotatorUnusableTrackerIds:
    """Tests for TraceAnnotator ignoring unusable tracker IDs cleanly."""

    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([None, 7], dtype=object), id="object-none"),
            pytest.param(np.array([np.nan, 7.0]), id="float-nan"),
            pytest.param(np.array([np.nan, 7], dtype=object), id="object-nan"),
            pytest.param(np.array([np.inf, 7.0]), id="float-pos-inf"),
            pytest.param(np.array([-np.inf, 7.0]), id="float-neg-inf"),
            pytest.param(
                np.ma.masked_array([1, 7], mask=[True, False]),
                id="masked-array",
            ),
            pytest.param(np.array([1e20, 7.0]), id="float-overflow"),
            pytest.param(
                np.array([2**63, 7], dtype=np.uint64),
                id="uint64-overflow",
            ),
            pytest.param(np.array([1.2, 7.0]), id="fractional-float"),
            pytest.param(np.array([True, 7], dtype=object), id="object-bool"),
            pytest.param(np.array(["2", 7], dtype=object), id="numeric-string"),
            pytest.param(np.array(["bad", 7], dtype=object), id="non-numeric-string"),
        ],
    )
    def test_ignores_unusable_tracker_ids_without_warnings_or_mutation(
        self, test_image: np.ndarray, tracker_id: np.ndarray
    ) -> None:
        """Unusable IDs are skipped without raising, warning, or mutating inputs."""
        annotator = TraceAnnotator()
        original = tracker_id.copy()
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 40, 60, 60]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=tracker_id,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scene = annotator.annotate(scene=test_image.copy(), detections=detections)

        assert caught == []
        assert scene.shape == test_image.shape
        np.testing.assert_array_equal(annotator.trace.tracker_id, [7])
        assert detections.tracker_id is tracker_id
        if np.ma.isMaskedArray(original):
            np.testing.assert_array_equal(
                np.ma.getmaskarray(detections.tracker_id),
                np.ma.getmaskarray(original),
            )
            np.testing.assert_array_equal(
                np.asarray(detections.tracker_id),
                np.asarray(original),
            )
        elif original.dtype.kind == "O":
            assert detections.tracker_id.dtype == original.dtype
            for actual, expected in zip(
                detections.tracker_id.tolist(), original.tolist()
            ):
                if isinstance(actual, float) and isinstance(expected, float):
                    both_nan = math.isnan(actual) and math.isnan(expected)
                    assert both_nan or actual == expected
                else:
                    assert type(actual) is type(expected)
                    assert actual == expected
        else:
            np.testing.assert_array_equal(detections.tracker_id, original)

    @pytest.mark.parametrize(
        "bad_tracker_id",
        [
            pytest.param(np.array([1.0, np.nan]), id="float-nan"),
            pytest.param(np.array([1.0, np.inf]), id="float-pos-inf"),
            pytest.param(
                np.ma.masked_array([1, 2], mask=[False, True]),
                id="masked-array",
            ),
            pytest.param(np.array([1.0, 1e20]), id="float-overflow"),
            pytest.param(np.array([1, 2**63], dtype=np.uint64), id="uint64-overflow"),
        ],
    )
    def test_unusable_frame_does_not_corrupt_existing_trace_state(
        self, test_image: np.ndarray, bad_tracker_id: np.ndarray
    ) -> None:
        """A frame mixing valid and unusable IDs keeps history free of INT64_MIN."""
        annotator = TraceAnnotator(trace_length=2)
        for x in (10, 20):
            annotator.annotate(
                scene=test_image.copy(),
                detections=_create_detections(
                    xyxy=[[x, 10, x + 10, 20], [x, 30, x + 10, 40]],
                    class_id=[0, 0],
                    tracker_id=[1, 2],
                ),
            )
        mixed = Detections(
            xyxy=np.array([[30, 10, 40, 20], [30, 30, 40, 40]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=bad_tracker_id,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            annotator.annotate(scene=test_image.copy(), detections=mixed)

        assert caught == []
        assert annotator.trace.current_frame_id == 3
        np.testing.assert_array_equal(annotator.trace.frame_id, [1, 1, 2])
        np.testing.assert_array_equal(annotator.trace.tracker_id, [1, 2, 1])

    @pytest.mark.parametrize(
        ("color_lookup", "expected_color", "custom_lookup"),
        [
            pytest.param(ColorLookup.INDEX, Color.GREEN, None, id="index-lookup"),
            pytest.param(ColorLookup.TRACK, Color.GREEN, None, id="track-lookup"),
            pytest.param(ColorLookup.CLASS, Color.GREEN, None, id="class-lookup"),
            pytest.param(
                ColorLookup.CLASS,
                Color.BLUE,
                np.array([0, 2]),
                id="custom-lookup",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([None, 1], dtype=object), id="object-none"),
            pytest.param(np.array([np.nan, 1.0]), id="float-nan"),
        ],
    )
    def test_color_lookup_stays_aligned_when_unusable_id_precedes_track(
        self,
        test_image: np.ndarray,
        color_lookup: ColorLookup,
        expected_color: Color,
        custom_lookup: np.ndarray | None,
        tracker_id: np.ndarray,
    ) -> None:
        """Skipping an unusable ID at index 0 preserves the surviving track's color."""
        palette = ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
        annotator = TraceAnnotator(
            color=palette, color_lookup=color_lookup, thickness=1
        )
        annotator.annotate(
            scene=test_image.copy(),
            detections=Detections(
                xyxy=np.array([[0, 0, 10, 10], [40, 40, 60, 60]], dtype=np.float32),
                class_id=np.array([0, 1]),
                tracker_id=tracker_id,
            ),
            custom_color_lookup=custom_lookup,
        )

        scene = annotator.annotate(
            scene=test_image.copy(),
            detections=Detections(
                xyxy=np.array([[0, 0, 10, 10], [60, 40, 80, 60]], dtype=np.float32),
                class_id=np.array([0, 1]),
                tracker_id=tracker_id,
            ),
            custom_color_lookup=custom_lookup,
        )

        assert tuple(scene[50, 60]) == expected_color.as_bgr()
        np.testing.assert_array_equal(annotator.trace.tracker_id, [1, 1])

    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([1.0, 2.0]), id="all-valid-float"),
            pytest.param(np.array([1, 2], dtype=object), id="all-valid-object"),
        ],
    )
    def test_track_color_lookup_normalizes_all_valid_non_int_ids(
        self, test_image: np.ndarray, tracker_id: np.ndarray
    ) -> None:
        """All-valid float or object IDs work with TRACK lookup without mutation."""
        palette = ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
        annotator = TraceAnnotator(
            color=palette, color_lookup=ColorLookup.TRACK, thickness=1
        )
        original = tracker_id.copy()
        for xyxy in (
            [[10, 10, 20, 20], [40, 40, 60, 60]],
            [[30, 10, 40, 20], [60, 40, 80, 60]],
        ):
            detections = Detections(
                xyxy=np.array(xyxy, dtype=np.float32),
                class_id=np.array([0, 0]),
                tracker_id=tracker_id,
            )
            scene = annotator.annotate(scene=test_image.copy(), detections=detections)
            assert detections.tracker_id is tracker_id
            assert detections.tracker_id.dtype == original.dtype

        assert tuple(scene[50, 60]) == Color.BLUE.as_bgr()
        assert annotator.trace.tracker_id.dtype == np.int64
        np.testing.assert_array_equal(tracker_id, original)

    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([None, np.nan], dtype=object), id="object-none-nan"),
            pytest.param(np.array(["2", "7"]), id="all-numeric-strings"),
        ],
    )
    def test_all_unusable_frame_advances_frame_counter(
        self, test_image: np.ndarray, tracker_id: np.ndarray
    ) -> None:
        """A frame containing only unusable IDs behaves like an empty frame."""
        annotator = TraceAnnotator()
        annotator.annotate(
            scene=test_image.copy(),
            detections=_create_detections(
                xyxy=[[10, 10, 20, 20]], class_id=[0], tracker_id=[1]
            ),
        )
        before_ids = annotator.trace.tracker_id.copy()
        detections = Detections(
            xyxy=np.array([[20, 20, 30, 30], [40, 40, 50, 50]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=tracker_id,
        )

        scene = annotator.annotate(scene=test_image.copy(), detections=detections)

        assert annotator.trace.current_frame_id == 2
        np.testing.assert_array_equal(annotator.trace.tracker_id, before_ids)
        np.testing.assert_array_equal(scene, test_image)

    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([None, 7], dtype=object), id="object-none"),
            pytest.param(np.array([np.nan, 7.0]), id="float-nan"),
        ],
    )
    def test_center_of_mass_skips_unusable_ids_with_masks(
        self, test_image: np.ndarray, tracker_id: np.ndarray
    ) -> None:
        """CENTER_OF_MASS anchors stay aligned when unusable IDs are dropped."""
        annotator = TraceAnnotator(position=Position.CENTER_OF_MASS)
        mask = np.zeros((2, *test_image.shape[:2]), dtype=bool)
        mask[0, 10:20, 10:20] = True
        mask[1, 40:60, 30:70] = True
        detections = Detections(
            xyxy=np.array([[10, 10, 20, 20], [30, 40, 70, 60]], dtype=np.float32),
            mask=mask,
            class_id=np.array([0, 0]),
            tracker_id=tracker_id,
        )

        annotator.annotate(scene=test_image.copy(), detections=detections)

        np.testing.assert_array_equal(annotator.trace.tracker_id, [7])
        assert annotator.trace.xy.shape == (1, 2)
        np.testing.assert_allclose(annotator.trace.xy[0], [50.0, 50.0])


class TestAnnotatorRoiAndStripOptimizations:
    """Tests covering ROI blending, strip halo, trace caching, and heatmap LUT."""

    def test_halo_empty_mask_keeps_scene_unchanged(self) -> None:
        """An empty detection mask leaves every scene pixel unchanged."""
        scene = np.full((130, 8, 3), 42, dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[0, 0, 1, 1]], dtype=np.float32),
            mask=np.zeros((1, 130, 8), dtype=bool),
            class_id=np.array([0]),
        )

        result = HaloAnnotator(kernel_size=3).annotate(scene.copy(), detections)

        np.testing.assert_array_equal(result, scene)

    def test_heatmap_accumulates_across_frames(self) -> None:
        """Repeated frames add heat to the same positions."""
        annotator = HeatMapAnnotator(radius=2)
        detections = _create_detections(xyxy=[[3, 3, 7, 7]])
        first = np.zeros((12, 12, 3), dtype=np.uint8)
        annotator.annotate(first.copy(), detections)
        assert annotator.heat_mask is not None
        previous = annotator.heat_mask.copy()
        assert previous[7, 5] == 1

        annotator.annotate(first.copy(), detections)

        np.testing.assert_array_equal(annotator.heat_mask, previous * 2)

    @pytest.mark.parametrize(
        ("shape", "center", "edge"),
        [
            pytest.param((12, 12), 86, 75, id="gray"),
            pytest.param((12, 12, 3), [88, 37, 13], [236, 183, 161], id="bgr"),
        ],
    )
    def test_heatmap_blends_only_heat_pixels(
        self, shape: tuple[int, ...], center: int | list[int], edge: int | list[int]
    ) -> None:
        """Heat pixels blend at the given opacity; the rest of the scene is kept."""
        # Heat is a radius-2 disc centred on the box's bottom-center anchor (x=5, y=7).
        scene = (np.arange(np.prod(shape)) % 251).astype(np.uint8).reshape(shape)
        detections = _create_detections(xyxy=[[3, 3, 7, 7]])

        result = HeatMapAnnotator(radius=2, opacity=0.3).annotate(
            scene.copy(), detections
        )

        changed = np.atleast_3d(result != scene).any(axis=-1)
        rows, columns = np.ogrid[:12, :12]
        disc = (rows - 7) ** 2 + (columns - 5) ** 2 <= 2**2
        np.testing.assert_array_equal(changed, disc)
        assert result[7, 5].tolist() == center
        assert result[6, 4].tolist() == edge

    def test_heatmap_resets_on_resolution_change(self) -> None:
        """A new frame size starts a fresh heat mask."""
        annotator = HeatMapAnnotator(radius=2)
        detections = _create_detections(xyxy=[[3, 3, 7, 7]])
        annotator.annotate(np.zeros((12, 12, 3), dtype=np.uint8), detections)
        assert annotator.heat_mask is not None
        previous = annotator.heat_mask.copy()
        assert previous[7, 5] == 1

        annotator.annotate(np.zeros((14, 14, 3), dtype=np.uint8), detections)

        np.testing.assert_array_equal(annotator.heat_mask[:12, :12], previous)
        assert annotator.heat_mask.shape == (14, 14)

    @pytest.mark.parametrize("channels", [3, 4])
    def test_halo_annotator_spans_multiple_strips_with_empty_middle(
        self, channels: int
    ) -> None:
        """HaloAnnotator draws top and bottom strips and skips empty middle rows."""
        scene = np.full((160, 80, channels), 100, dtype=np.uint8)
        if channels == 4:
            scene[:, :, 3] = 255
        masks = np.zeros((2, 160, 80), dtype=bool)
        masks[0, 10:25, 10:25] = True
        masks[1, 130:145, 50:65] = True
        detections = Detections(
            xyxy=np.array([[10, 10, 25, 25], [50, 130, 65, 145]], dtype=np.float32),
            mask=masks,
            class_id=np.array([0, 1]),
        )

        result = HaloAnnotator(kernel_size=5).annotate(
            scene=scene.copy(), detections=detections
        )

        assert np.array_equal(result[10:25, 10:25], scene[10:25, 10:25])
        assert not np.array_equal(result[7:28, 7:28], scene[7:28, 7:28])
        assert not np.array_equal(result[127:148, 47:68], scene[127:148, 47:68])
        assert np.array_equal(result[64:96, :], scene[64:96, :])

    def test_halo_strip_blend_preserves_uint8_rounding(self) -> None:
        """The halo preserves the original operation order before truncation."""
        scene = np.full((9, 9), 8, dtype=np.uint8)
        mask = np.zeros((1, 9, 9), dtype=bool)
        mask[0, 4, 4] = True
        detections = Detections(
            xyxy=np.array([[4, 4, 4, 4]], dtype=float),
            mask=mask,
            class_id=np.array([0]),
        )
        annotator = HaloAnnotator(Color(27, 27, 27), opacity=0.8, kernel_size=3)

        result = annotator.annotate(scene=scene, detections=detections)

        assert result[4, 5] == 3

    @pytest.mark.parametrize("width", [16, 17, 31, 32, 33])
    def test_heatmap_matches_full_frame_hsv_at_vector_boundaries(
        self, width: int
    ) -> None:
        """Heat colors match the active backend at different frame widths."""
        scene = np.zeros((3, width, 3), dtype=np.uint8)
        annotator = HeatMapAnnotator(opacity=1, low_hue=180, kernel_size=None)
        heat = np.full((3, width), 179, dtype=np.float32)
        heat[0, 0] = 180
        annotator.heat_mask = heat
        hsv = np.full_like(scene, 255)
        hsv[..., 0] = 1
        hsv[0, 0, 0] = 0
        expected = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        result = annotator.annotate(scene=scene, detections=Detections.empty())

        np.testing.assert_array_equal(result, expected)

    def test_trace_annotator_smooth_spline_cache_updates_as_track_moves(self) -> None:
        """TraceAnnotator smooth mode skips mask copies and updates spline caches."""
        scene = np.zeros((120, 120, 3), dtype=np.uint8)
        annotator = TraceAnnotator(trace_length=10, smooth=True)
        spline_points = []
        with patch.object(
            Detections,
            "__getitem__",
            autospec=True,
            side_effect=AssertionError("mask rows copied"),
        ):
            for step in range(5):
                x = 10 + step * 20
                y = 20 + (step % 2) * 30
                mask = np.zeros((2, 120, 120), dtype=bool)
                mask[0, y : y + 10, x : x + 10] = True
                mask[1, 3:8, 3:8] = True
                det = Detections(
                    xyxy=np.array(
                        [[x, y, x + 10, y + 10], [3, 3, 8, 8]], dtype=np.float32
                    ),
                    mask=mask,
                    class_id=np.array([0, 0]),
                    tracker_id=np.array([1, PENDING_TRACK_ID]),
                )

                annotated = annotator.annotate(scene=scene.copy(), detections=det)

                cache_key, points = annotator._spline_cache[1]
                assert cache_key == annotator.trace.get(tracker_id=1).tobytes()
                spline_points.append(points.copy())

        assert not np.array_equal(spline_points[3], spline_points[4])
        assert np.any(annotated)
        assert len(annotator.trace.get(tracker_id=1)) == 5
        assert len(annotator.trace.get(tracker_id=PENDING_TRACK_ID)) == 0

    def test_heatmap_annotator_lut_matches_cvtcolor_for_all_hues(self) -> None:
        """Cached block and tail HSV-to-BGR LUTs match cv2.cvtColor for every hue."""
        hues = np.arange(256, dtype=np.uint8)
        hsv_block = np.full((1, 256, 3), 255, dtype=np.uint8)
        hsv_block[0, :, 0] = hues
        expected_block = cv2.cvtColor(hsv_block, cv2.COLOR_HSV2BGR)[0]
        hsv_tail = np.full((256, 1, 3), 255, dtype=np.uint8)
        hsv_tail[:, 0, 0] = hues
        expected_tail = cv2.cvtColor(hsv_tail, cv2.COLOR_HSV2BGR)[:, 0]

        actual_block, actual_tail = _heatmap_hsv_to_bgr_luts()

        np.testing.assert_array_equal(actual_block, expected_block)
        np.testing.assert_array_equal(actual_tail, expected_tail)

    def test_heatmap_exact_hue_and_non_block_width_parity(self) -> None:
        """Preserve float32 hue rounding (153/225) and trailing-column HSV parity."""
        width, height = 33, 6
        scene = np.full((height, width, 3), 20, dtype=np.uint8)
        annotator = HeatMapAnnotator(opacity=1.0, kernel_size=None)
        heat = np.zeros((height, width), dtype=np.float32)
        heat[2, 5] = 153.0
        heat[2, 32] = 223.2  # maps to hue 1 on column 32 (scalar tail)
        heat[4, 10] = 225.0
        annotator.heat_mask = heat.copy()

        expected_hue = (125 - heat / heat.max() * 125).astype(np.uint8)
        hsv = np.full((height, width, 3), 255, dtype=np.uint8)
        hsv[..., 0] = expected_hue
        expected_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        expected_scene = scene.copy()
        expected_scene[heat > 0] = expected_bgr[heat > 0]

        result = annotator.annotate(scene=scene.copy(), detections=Detections.empty())

        assert expected_hue[2, 5] == 40
        np.testing.assert_array_equal(result, expected_scene)

    def test_trace_annotator_preserves_obb_anchors_with_pending_tracks(self) -> None:
        """Confirmed tracks keep oriented-box anchors when pending tracks coexist."""
        obb_corners = np.array(
            [
                [[0, 0], [10, 0], [10, 10], [0, 10]],
                [[50, 20], [90, 40], [70, 80], [30, 60]],
            ],
            dtype=np.float32,
        )
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [30, 20, 90, 80]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=np.array([-1, 7]),
            data={ORIENTED_BOX_COORDINATES: obb_corners},
        )
        confirmed_only = Detections(
            xyxy=np.array([[30, 20, 90, 80]], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([7]),
            data={ORIENTED_BOX_COORDINATES: obb_corners[1:2]},
        )
        mixed_annotator = TraceAnnotator(position=Position.TOP_LEFT)
        clean_annotator = TraceAnnotator(position=Position.TOP_LEFT)

        mixed_annotator.annotate(
            scene=np.zeros((100, 100, 3), dtype=np.uint8), detections=detections
        )
        clean_annotator.annotate(
            scene=np.zeros((100, 100, 3), dtype=np.uint8), detections=confirmed_only
        )

        np.testing.assert_array_equal(
            mixed_annotator.trace.get(tracker_id=7),
            clean_annotator.trace.get(tracker_id=7),
        )

    def test_trace_annotator_evicts_pruned_spline_cache_and_clears_on_reset(
        self,
    ) -> None:
        """Smooth spline cache drops pruned tracks and clears on reset()."""
        scene = np.zeros((100, 100, 3), dtype=np.uint8)
        annotator = TraceAnnotator(trace_length=2, smooth=True)
        det = Detections(
            xyxy=np.array([[10, 10, 20, 20]], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([42]),
        )
        annotator.annotate(scene=scene.copy(), detections=det)
        cache = getattr(annotator, "_spline_cache", {})
        assert 42 in cache

        other = Detections(
            xyxy=np.array([[30, 30, 40, 40]], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([99]),
        )
        for _ in range(3):
            annotator.annotate(scene=scene.copy(), detections=other)
        assert len(annotator.trace.get(tracker_id=42)) == 0
        assert 42 not in cache
        assert 99 in cache

        annotator.reset()
        assert len(cache) == 0

    def test_heatmap_annotator_skips_offscreen_anchors_cleanly(self) -> None:
        """Anchors whose heat disk lies wholly outside the frame leave the scene
        untouched."""
        scene = np.full((40, 40, 3), 50, dtype=np.uint8)
        detections = _create_detections(xyxy=[[500, 500, 520, 520]])

        result = HeatMapAnnotator(radius=10).annotate(
            scene=scene.copy(), detections=detections
        )

        assert np.array_equal(result, scene)

    def test_heatmap_annotator_paints_disk_overlapping_frame_from_offscreen_anchor(
        self,
    ) -> None:
        """An offscreen anchor paints the part of its heat disk inside the frame."""
        scene = np.full((40, 40, 3), 50, dtype=np.uint8)
        detections = _create_detections(xyxy=[[10, 30, 30, 41]])

        result = HeatMapAnnotator(radius=10).annotate(
            scene=scene.copy(), detections=detections
        )

        assert (result != scene).any()

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((0, 40, 3), id="zero-height"),
            pytest.param((40, 0, 3), id="zero-width"),
        ],
    )
    def test_heat_map_returns_zero_size_scene_unchanged(
        self, shape: tuple[int, int, int]
    ) -> None:
        """A scene with zero height or width bypasses heatmap blending."""
        scene = np.zeros(shape, dtype=np.uint8)
        detections = Detections(xyxy=np.array([[10.0, 10.0, 20.0, 20.0]]))

        result = HeatMapAnnotator().annotate(scene=scene, detections=detections)

        assert result.shape == shape


class TestOrientedBoxAnnotatorCornerLayouts:
    """`OrientedBoxAnnotator` reads the corners from each supported layout."""

    @pytest.mark.parametrize(
        "layout",
        [
            pytest.param((4, 2), id="nested"),
            pytest.param((8,), id="flat"),
            pytest.param((4, 1, 2), id="column-contour"),
            pytest.param((1, 4, 2), id="row-contour"),
            pytest.param(
                (2, 2, 2),
                id="deprecated-grid",
                marks=pytest.mark.filterwarnings(
                    "ignore::supervision.utils.internal.SupervisionWarnings"
                ),
            ),
        ],
    )
    def test_draws_ordered_corners(self, layout: tuple[int, ...]) -> None:
        """Every corner layout draws the same asymmetric outline."""
        scene = np.zeros((60, 90, 3), dtype=np.uint8)
        corners = np.array([[35, 12], [59, 24], [49, 44], [25, 32]], dtype=np.float32)
        detections = Detections(
            xyxy=np.array([[25, 12, 59, 44]], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners.reshape(1, *layout)},
        )
        annotator = OrientedBoxAnnotator(color=Color.WHITE, thickness=1)
        expected = cv2.drawContours(
            scene.copy(), [corners.astype(int)], 0, (255, 255, 255), 1
        )

        result = annotator.annotate(scene=scene, detections=detections)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(result[12, 35], [255, 255, 255])
        np.testing.assert_array_equal(result[12, 25], [0, 0, 0])
        np.testing.assert_array_equal(result[28, 42], [0, 0, 0])

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize("corner_count", [2, 3, 4, 5])
    @pytest.mark.parametrize(
        "layout",
        [
            pytest.param((-1, 2), id="nested"),
            pytest.param((-1, 1, 2), id="column-contour"),
            pytest.param((1, -1, 2), id="row-contour"),
            pytest.param((-1, 2, 1), id="single-channel-contour"),
        ],
    )
    def test_draws_contours_of_any_corner_count(
        self, layout: tuple[int, ...], corner_count: int
    ) -> None:
        """Every contour layout draws its closed outline, also deprecated counts."""
        scene = np.zeros((60, 90, 3), dtype=np.uint8)
        points = [[35, 12], [59, 24], [49, 44], [25, 32], [20, 20]]
        corners = np.array(points[:corner_count], dtype=np.float32)
        detections = Detections(
            xyxy=np.array([[20, 12, 59, 44]], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: corners.reshape(layout)[np.newaxis]},
        )
        annotator = OrientedBoxAnnotator(color=Color.WHITE, thickness=1)
        expected = cv2.drawContours(
            scene.copy(), [corners.astype(int)], 0, (255, 255, 255), 1
        )

        result = annotator.annotate(scene=scene, detections=detections)

        assert expected.any()
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("corners", "contour"),
        [
            pytest.param(
                [
                    [[35, 12], [59, 24], [49, 44], [25, 32]],
                    [[5, 5], [15, 5], [15, 15], [5, 15]],
                ],
                [[35, 12], [59, 24], [49, 44], [25, 32]],
                id="more-rows-than-detections",
            ),
            pytest.param([[35, 12]], [[35, 12]], id="one-point-per-box"),
            pytest.param([[35, 12], [5, 7]], [[35, 12]], id="more-points-than-boxes"),
        ],
    )
    def test_draws_first_rows_and_single_points(
        self, corners: list[Any], contour: list[list[int]]
    ) -> None:
        """Deprecated corners that OpenCV can draw give the outline of the first row."""
        scene = np.zeros((60, 90, 3), dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[20, 12, 59, 44]], dtype=np.float32), class_id=np.array([0])
        )
        detections.data[ORIENTED_BOX_COORDINATES] = np.array(corners, dtype=np.float32)
        annotator = OrientedBoxAnnotator(color=Color.WHITE, thickness=1)
        expected = cv2.drawContours(
            scene.copy(), [np.array(contour)], 0, (255, 255, 255), 1
        )

        result = annotator.annotate(scene=scene, detections=detections)

        np.testing.assert_array_equal(result[12, 35], [255, 255, 255])
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "layout",
        [
            pytest.param((0,), id="flat"),
            pytest.param((0, 2), id="nested"),
            pytest.param((0, 1, 2), id="contour"),
        ],
    )
    def test_draws_nothing_without_corners(self, layout: tuple[int, ...]) -> None:
        """A detection with an empty corner array leaves the scene unchanged."""
        scene = np.full((60, 90, 3), 7, dtype=np.uint8)
        detections = Detections(
            xyxy=np.array([[20, 12, 59, 44]], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: np.empty((1, *layout), dtype=np.float32)},
        )

        result = OrientedBoxAnnotator().annotate(scene=scene, detections=detections)

        assert (result == 7).all()

    @pytest.mark.parametrize(
        "layout",
        [
            pytest.param((6,), id="flat-triangle"),
            pytest.param((3, 3), id="three-coordinates"),
            pytest.param((2, 1, 2, 2), id="four-axes"),
        ],
    )
    def test_rejects_layouts_that_are_no_contour(self, layout: tuple[int, ...]) -> None:
        """Corners that no drawing backend read as one contour raise an error."""
        detections = Detections(
            xyxy=np.array([[0, 0, 9, 9]], dtype=np.float32),
            class_id=np.array([0]),
            data={ORIENTED_BOX_COORDINATES: np.zeros((1, *layout))},
        )
        scene = np.zeros((20, 20, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="must have shape"):
            OrientedBoxAnnotator().annotate(scene=scene, detections=detections)
