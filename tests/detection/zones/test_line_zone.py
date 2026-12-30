import sys
import warnings
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from typing import Any, NoReturn
from unittest import mock

import numpy as np
import pytest
from PIL import Image

from supervision import (
    CompactMask,
    Detections,
    LineZone,
    LineZoneAnnotator,
    LineZoneAnnotatorMulticlass,
    _cv2,
)
from supervision.detection.zones.line_zone import (
    _exact_anchor_signs,
    cross_product,
)
from supervision.draw.color import Color
from supervision.geometry.core import Point, Position, Vector
from supervision.utils.internal import SupervisionWarnings
from tests.helpers import (
    _ConstantTransform,
    _create_detections,
    _MoveBeyondX,
    _NanBeyondX,
    _ShearXTransform,
    _ShiftTransform,
    _WrongShapeTransform,
)

WHITE = [255, 255, 255]
BLACK = [0, 0, 0]

_requires_wide_longdouble = pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="longdouble has no extra exponent range beyond float64",
)


class _TiltTransform:
    """A camera motion that moves each point down by `factor` times its x."""

    def __init__(self, factor: float) -> None:
        """Store how much y shifts per unit of x."""
        self.factor = factor

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Map reference-frame points to the current frame."""
        tilted = np.array(points, dtype=np.float64)
        tilted[:, 1] += self.factor * tilted[:, 0]
        return tilted

    def rel_to_abs(self, points: np.ndarray) -> np.ndarray:
        """Map current-frame points to the reference frame."""
        level = np.array(points, dtype=np.float64)
        level[:, 1] -= self.factor * level[:, 0]
        return level


def _oriented_label_pixels(
    line_zone: LineZone,
    coord_transform: _ShiftTransform | _ConstantTransform | _TiltTransform | None,
    text_centered: bool = True,
) -> np.ndarray:
    """Return a mask of the pixels the oriented "in" count label changes.

    The same line is drawn with and without its label on a black frame, so the mask
    holds the label box alone, whatever text backend sizes it.
    """
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    with_label = LineZoneAnnotator(
        text_orient_to_line=True, text_centered=text_centered, display_out_count=False
    )
    without_label = LineZoneAnnotator(
        text_orient_to_line=True,
        text_centered=text_centered,
        display_in_count=False,
        display_out_count=False,
    )

    labeled = with_label.annotate(
        frame.copy(), line_zone, coord_transform=coord_transform
    )
    bare = without_label.annotate(
        frame.copy(), line_zone, coord_transform=coord_transform
    )

    return np.asarray((labeled != bare).any(axis=2))


def _descending_vector(dtype: type = np.uint16, offset: int = 0) -> Vector:
    """Build a line whose two coordinate differences are negative."""
    start, end = np.array([[400, 500], [100, 100]], dtype=dtype) + offset
    return Vector(Point(*start), Point(*end))


@pytest.mark.parametrize(
    ("vector", "expected_result", "exception"),
    [
        pytest.param(
            _descending_vector(),
            (
                Vector(Point(400, 500), Point(400.8, 499.4)),
                Vector(Point(100, 100), Point(99.2, 100.6)),
            ),
            DoesNotRaise(),
            id="uint16-descending-unit-perpendiculars",
        ),
        (
            Vector(start=Point(x=0.0, y=0.0), end=Point(x=0.0, y=0.0)),
            None,
            pytest.raises(ValueError, match="magnitude of the vector"),
        ),
        (
            Vector(start=Point(x=1.0, y=1.0), end=Point(x=1.0, y=1.0)),
            None,
            pytest.raises(ValueError, match="cannot be zero"),
        ),
        (
            Vector(start=Point(x=0.0, y=0.0), end=Point(x=0.0, y=4.0)),
            (
                Vector(start=Point(x=0.0, y=0.0), end=Point(x=-1.0, y=0.0)),
                Vector(start=Point(x=0.0, y=4.0), end=Point(x=1.0, y=4.0)),
            ),
            DoesNotRaise(),
        ),
        (
            Vector(Point(0.0, 0.0), Point(4.0, 0.0)),
            (
                Vector(start=Point(x=0.0, y=0.0), end=Point(x=0.0, y=1.0)),
                Vector(start=Point(x=4.0, y=0.0), end=Point(x=4.0, y=-1.0)),
            ),
            DoesNotRaise(),
        ),
        (
            Vector(Point(0.0, 0.0), Point(3.0, 4.0)),
            (
                Vector(start=Point(x=0, y=0), end=Point(x=-0.8, y=0.6)),
                Vector(start=Point(x=3, y=4), end=Point(x=3.8, y=3.4)),
            ),
            DoesNotRaise(),
        ),
        (
            Vector(Point(0.0, 0.0), Point(4.0, 3.0)),
            (
                Vector(start=Point(x=0, y=0), end=Point(x=-0.6, y=0.8)),
                Vector(start=Point(x=4, y=3), end=Point(x=4.6, y=2.2)),
            ),
            DoesNotRaise(),
        ),
        (
            Vector(Point(0.0, 0.0), Point(3.0, -4.0)),
            (
                Vector(start=Point(x=0, y=0), end=Point(x=0.8, y=0.6)),
                Vector(start=Point(x=3, y=-4), end=Point(x=2.2, y=-4.6)),
            ),
            DoesNotRaise(),
        ),
    ],
)
def test_calculate_region_of_interest_limits(
    vector: Vector,
    expected_result: tuple[Vector, Vector] | None,
    exception: AbstractContextManager[object],
) -> None:
    """Region-of-interest limits are derived from the line vector, or raise."""
    with exception:
        result = LineZone._calculate_region_of_interest_limits(vector=vector)
        assert result == expected_result


@pytest.mark.parametrize(
    (
        "vector",
        "zone_options",
        "xyxy_sequence",
        "expected_crossed_in",
        "expected_crossed_out",
    ),
    [
        pytest.param(
            Vector(Point(0, 0), Point(0, 10)),
            {},
            [
                [4, 4, 6, 6],
                [4 - 10, 4, 6 - 10, 6],
                [4, 4, 6, 6],
                [4 - 10, 4, 6 - 10, 6],
            ],
            [False, False, True, False],
            [False, True, False, True],
            id="vertical-line-simple-crossing",
        ),
        pytest.param(
            _descending_vector(),
            {"triggering_anchors": (Position.CENTER,)},
            [[245, 285, 255, 295], [245, 305, 255, 315], [245, 285, 255, 295]],
            [False, True, False],
            [False, False, True],
            id="uint16-descending-crossing-both-directions",
        ),
        pytest.param(
            Vector(Point(0, 10), Point(0, 0)),
            {},
            [
                [4, 4, 6, 6],
                [4 - 10, 4, 6 - 10, 6],
                [4, 4, 6, 6],
                [4 - 10, 4, 6 - 10, 6],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="vertical-line-reversed-simple-crossing",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="horizontal-line-simple-crossing",
        ),
        pytest.param(
            Vector(Point(10, 0), Point(0, 0)),
            {},
            [
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
            ],
            [False, False, True, False],
            [False, True, False, True],
            id="horizontal-line-reversed-simple-crossing",
        ),
        pytest.param(
            Vector(Point(5, 0), Point(0, 5)),
            {},
            [
                [0, 0, 2, 2],
                [0 + 10, 0 + 10, 2 + 10, 2 + 10],
                [0, 0, 2, 2],
                [0 + 10, 0 + 10, 2 + 10, 2 + 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="diagonal-line-simple-crossing",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [20, 4, 24, 6],
                [20, 4 - 10, 24, 6 - 10],
                [20, 4, 24, 6],
                [20, 4 - 10, 24, 6 - 10],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="crossing-beside-right-side",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [4, 1e32, 6, 1e32 + 2],
                [4, -1e32, 6, -1e32 + 2],
                [4, 1e32, 6, 1e32 + 2],
                [4, -1e32, 6, -1e32 + 2],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="horizontal-line-simple-crossing-far-away",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [-20, 4, -24, 6],
                [-20, 4 - 10, -24, 6 - 10],
                [-20, 4, -24, 6],
                [-20, 4 - 10, -24, 6 - 10],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="crossing-beside-left-side",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [-4, 4, -2, 6],
                [-4 + 20, 4, -2 + 20, 6],
                [-4, 4, -2, 6],
                [-4 + 20, 4, -2 + 20, 6],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="move-above",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [-4, -6, -2, -4],
                [-4 + 20, -6, -2 + 20, -4],
                [-4, -6, -2, -4],
                [-4 + 20, -6, -2 + 20, -4],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="move-below",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [4, 4, 6, 6],
                [4 + 5, 4, 6 + 5, 6],
                [4, 4, 6, 6],
                [4 + 5, 4, 6 + 5, 6],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="move-into-line-partway",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [[-3, 6, -1, 8], [4, -6, 6, -4], [11, 6, 13, 8]],
            [False, False, False],
            [False, False, False],
            id="v-shaped-crossing-from-outside-limits-not-supported",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [[4, 1, 6, 3], [11, 1 - 20, 13, 3 - 20]],
            [False, False],
            [False, False],
            id="diagonal-movement-from-within-limits-to-outside-not-supported",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [11, 21, 13, 23],
                [4, -3, 6, -1],
            ],
            [False, False],
            [False, False],
            id="diagonal-movement-from-outside-limits-to-within-not-supported",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {},
            [
                [-4, 4, -2, 8],
                [-4 + 16, -4, -2 + 16, -6],
                [-4, 4, -2, 8],
                [-4 + 16, -4, -2 + 16, -6],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="diagonal-crossing-from-outside-to-outside-limits-not-supported",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                    Position.BOTTOM_LEFT,
                    Position.TOP_RIGHT,
                    Position.BOTTOM_RIGHT,
                ]
            },
            [
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="scrape-line-left-side-corner-anchors",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.TOP_RIGHT, Position.BOTTOM_RIGHT]},
            [
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="scrape-line-left-side-right-anchors",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.CENTER]},
            [
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="scrape-line-left-side-center-anchor-along-line-point",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.CENTER]},
            [
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
                [-2, 4, 2, 6],
                [-2, 4 - 10, 2, 6 - 10],
                [-2, 4 - 10, 2, 6 - 10],
            ],
            [False, True, False, True, False],
            [False, False, True, False, False],
            id="scrape-line-left-side-center-anchor-along-line-point-extra-trailing-frame",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                    Position.BOTTOM_LEFT,
                    Position.TOP_RIGHT,
                    Position.BOTTOM_RIGHT,
                ]
            },
            [
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
            ],
            [False, False, False, False],
            [False, False, False, False],
            id="scrape-line-right-side-corner-anchors",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.TOP_LEFT, Position.BOTTOM_LEFT]},
            [
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="scrape-line-right-side-left-anchors",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.CENTER]},
            [
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
                [8, 4, 12, 6],
                [8, 4 - 10, 12, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="scrape-line-right-side-center-anchor-along-line-point",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {"triggering_anchors": [Position.CENTER]},
            [
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="simple-crossing-one-anchor",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.CENTER,
                    Position.CENTER_LEFT,
                    Position.CENTER_RIGHT,
                    Position.TOP_CENTER,
                    Position.TOP_LEFT,
                    Position.TOP_RIGHT,
                    Position.BOTTOM_LEFT,
                    Position.BOTTOM_CENTER,
                    Position.BOTTOM_RIGHT,
                ]
            },
            [
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
                [4, 4, 6, 6],
                [4, 4 - 10, 6, 6 - 10],
            ],
            [False, True, False, True],
            [False, False, True, False],
            id="simple-crossing-all-box-anchors",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                ],
                "minimum_crossing_threshold": 1,
            },
            [
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
            ],
            [False, True, False, True, False],
            [False, False, True, False, False],
            id="detection-lingers-around-line-all-crosses-counted",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                ],
                "minimum_crossing_threshold": 2,
            },
            [
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
            ],
            [False, False, False, False, True],
            [False, False, False, False, False],
            id="detection-lingers-around-line-only-final-cross-counted",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                ],
                "minimum_crossing_threshold": 2,
            },
            [
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
            ],
            [False] * 12 + [True],
            [False] * 13,
            id="detection-lingers-around-line-for-long-time",
        ),
        pytest.param(
            Vector(Point(0, 0), Point(10, 0)),
            {
                "triggering_anchors": [
                    Position.TOP_LEFT,
                ],
                "minimum_crossing_threshold": 4,
            },
            [
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4, 3, 6],
                [2, 4, 3, 6],
                [2, 4, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
                [2, 4 - 10, 3, 6],
            ],
            [False] * 8 + [True],
            [False] * 9,
            id="detection-lingers-around-line-longer-cycle",
        ),
    ],
)
def test_line_zone_one_detection(
    vector: Vector,
    zone_options: dict[str, Any],
    xyxy_sequence: list[list[float]],
    expected_crossed_in: list[bool],
    expected_crossed_out: list[bool],
) -> None:
    """Per-frame in and out crossing flags of one tracked box match expectations."""
    line_zone = LineZone(start=vector.start, end=vector.end, **zone_options)

    crossed_in_list = []
    crossed_out_list = []
    for i, bbox in enumerate(xyxy_sequence):
        detections = _create_detections(
            xyxy=[bbox],
            tracker_id=[0],
        )
        crossed_in, crossed_out = line_zone.trigger(detections)
        crossed_in_list.append(crossed_in[0])
        crossed_out_list.append(crossed_out[0])

    assert crossed_in_list == expected_crossed_in, (
        f"expected {expected_crossed_in}, got {crossed_in_list}"
    )
    assert crossed_out_list == expected_crossed_out, (
        f"expected {expected_crossed_out}, got {crossed_out_list}"
    )


@pytest.mark.parametrize(
    (
        "vector",
        "xyxy_sequence",
        "anchors",
        "expected_crossed_in",
        "expected_crossed_out",
        "exception",
    ),
    [
        (  # One stays, one crosses
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
                Position.TOP_RIGHT,
                Position.BOTTOM_LEFT,
                Position.BOTTOM_RIGHT,
            ],
            [[False, False], [False, True], [False, False], [False, True]],
            [[False, False], [False, False], [False, True], [False, False]],
            DoesNotRaise(),
        ),
        (  # Both cross at the same time
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4 - 10, 6, 6 - 10], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4 - 10, 6, 6 - 10], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
                Position.TOP_RIGHT,
                Position.BOTTOM_LEFT,
                Position.BOTTOM_RIGHT,
            ],
            [[False, False], [True, True], [False, False], [True, True]],
            [[False, False], [False, False], [True, True], [False, False]],
            DoesNotRaise(),
        ),
    ],
)
def test_line_zone_multiple_detections(
    vector: Vector,
    xyxy_sequence: list[list[list[float]]],
    anchors: list[Position],
    expected_crossed_in: list[list[bool]],
    expected_crossed_out: list[list[bool]],
    exception: AbstractContextManager[object],
) -> None:
    """Line crossings and counts follow the tracked anchors frame by frame."""
    with exception:
        line_zone = LineZone(
            start=vector.start, end=vector.end, triggering_anchors=anchors
        )
        crossed_in_list = []
        crossed_out_list = []
        for bboxes in xyxy_sequence:
            detections = _create_detections(
                xyxy=bboxes,
                tracker_id=[i for i in range(0, len(bboxes))],
            )
            crossed_in, crossed_out = line_zone.trigger(detections)
            crossed_in_list.append(list(crossed_in))
            crossed_out_list.append(list(crossed_out))

        assert crossed_in_list == expected_crossed_in
        assert crossed_out_list == expected_crossed_out


_ABOVE_LINE_BOX = [2.0, -6.0, 3.0, -4.0]
_BELOW_LINE_BOX = [2.0, 4.0, 3.0, 6.0]
_STRADDLING_LINE_BOX = [2.0, -1.0, 3.0, 1.0]
_SIDE_TO_BOX = {"A": _ABOVE_LINE_BOX, "B": _BELOW_LINE_BOX, "S": _STRADDLING_LINE_BOX}


def _boxes_from_sides(sides: str) -> list[list[float]]:
    """Map a side string like `"AABSAA"` to boxes above, below, or straddling `y=0`.

    `"A"` is above the line, `"B"` is below it, and `"S"` straddles both sides at once
    (top corners above, bottom corners below) — one character encodes a single frame of
    a tracker's trajectory and the whole string encodes the sequence.
    """
    return [_SIDE_TO_BOX[side] for side in sides]


class TestLineZoneSubThresholdFlicker:
    """Sub-threshold side changes must not be counted as crossings (#2598)."""

    @staticmethod
    def _line_zone(
        minimum_crossing_threshold: int, max_absent_frames: int = 30
    ) -> LineZone:
        """Build a horizontal line zone driven by the TOP_LEFT anchor alone."""
        return LineZone(
            start=Point(0, 0),
            end=Point(10, 0),
            triggering_anchors=[Position.TOP_LEFT],
            minimum_crossing_threshold=minimum_crossing_threshold,
            max_absent_frames=max_absent_frames,
        )

    @pytest.mark.parametrize(
        ("sides", "minimum_crossing_threshold", "expected_counts"),
        [
            pytest.param("AAAAAA", 2, (0, 0), id="never-leaves-side"),
            pytest.param("AAABAAA", 2, (0, 0), id="one-frame-flicker"),
            pytest.param("AAABAAABAAABAAA", 2, (0, 0), id="three-separated-flickers"),
            pytest.param("AAABBAAA", 3, (0, 0), id="two-frame-flicker-under-threshold"),
            pytest.param("AAABBB", 2, (0, 1), id="sustained-crossing"),
            pytest.param("AAABBBAAA", 2, (1, 1), id="crossing-then-return"),
            pytest.param("AAABAAABBB", 2, (0, 1), id="crossing-after-flicker"),
            pytest.param("AB", 1, (0, 1), id="threshold-one-unchanged"),
            pytest.param("BBBABBB", 2, (0, 0), id="one-frame-flicker-from-other-side"),
            pytest.param("AAABBB", 3, (0, 1), id="sustained-crossing-threshold-three"),
        ],
    )
    def test_counts_only_sustained_side_changes(
        self,
        sides: str,
        minimum_crossing_threshold: int,
        expected_counts: tuple[int, int],
    ) -> None:
        """An excursion shorter than the threshold is noise, not a crossing."""
        line_zone = self._line_zone(minimum_crossing_threshold)

        for box in _boxes_from_sides(sides):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))

        assert (line_zone.in_count, line_zone.out_count) == expected_counts

    def test_straddling_frame_is_skipped_with_default_anchors(self) -> None:
        """A straddling box is invisible to the sustain-window gate, not a flicker.

        With the default four-corner anchors, a box that straddles the line makes
        `_compute_anchor_sides` report both `has_any_left_trigger` and
        `has_any_right_trigger` as True for that frame, so it is skipped before ever
        reaching the crossing history (the ambiguous-straddle guard). A straddle
        sandwiched inside a sustained crossing must therefore count exactly as if that
        frame were omitted from the sequence.
        """
        line_zone = LineZone(
            start=Point(0, 0), end=Point(10, 0), minimum_crossing_threshold=2
        )

        for box in _boxes_from_sides("AAASBBB"):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))

        assert (line_zone.in_count, line_zone.out_count) == (0, 1)

    def test_flicker_does_not_leak_between_trackers(self) -> None:
        """One tracker's flicker must not disturb another tracker's real crossing."""
        line_zone = self._line_zone(minimum_crossing_threshold=2)
        flickering_boxes = _boxes_from_sides("AAABAAA")
        crossing_boxes = _boxes_from_sides("AAABBBB")

        for flickering_box, crossing_box in zip(
            flickering_boxes, crossing_boxes, strict=True
        ):
            line_zone.trigger(
                _create_detections(
                    xyxy=[flickering_box, crossing_box], tracker_id=[1, 2]
                )
            )

        assert (line_zone.in_count, line_zone.out_count) == (0, 1)

    @pytest.mark.parametrize("copies", [2, 3])
    def test_repeated_tracker_id_is_one_observation(self, copies: int) -> None:
        """Copies of one id in a frame cannot satisfy the threshold on their own."""
        line_zone = self._line_zone(minimum_crossing_threshold=copies)
        line_zone.trigger(
            _create_detections(xyxy=_boxes_from_sides("A"), tracker_id=[0])
        )
        duplicates = _create_detections(
            xyxy=_boxes_from_sides("B" * copies), tracker_id=[0] * copies
        )

        line_zone.trigger(duplicates)

        assert (line_zone.in_count, line_zone.out_count) == (0, 0)

    def test_repeated_tracker_id_on_both_sides_keeps_first_copy(self) -> None:
        """Copies of one id on both sides of the line give one crossing, not two."""
        line_zone = self._line_zone(minimum_crossing_threshold=1)
        line_zone.trigger(
            _create_detections(xyxy=_boxes_from_sides("A"), tracker_id=[0])
        )
        split_copies = _create_detections(
            xyxy=_boxes_from_sides("BA"), tracker_id=[0, 0]
        )

        line_zone.trigger(split_copies)

        assert (line_zone.in_count, line_zone.out_count) == (0, 1)

    def test_dropped_frame_inside_excursion_is_coasted_through(self) -> None:
        """A single dropped frame mid-excursion is coasted through, not reset.

        The sustain-window deque records only observed sides, with no notion of a gap,
        so a flicker excursion that straddles one dropped frame (the tracker entirely
        absent from that frame's detections, per the coasting-tolerance eviction design)
        is judged purely on the sides recorded either side of the gap. This documents
        the resulting current behavior — one still-spurious crossing from the flicker,
        plus the eventual genuine crossing — rather than asserting it is the intended
        fix.
        """
        line_zone = self._line_zone(minimum_crossing_threshold=2)

        for box in _boxes_from_sides("AAAB"):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))
        line_zone.trigger(Detections.empty())
        for box in _boxes_from_sides("BAAA"):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))

        assert (line_zone.in_count, line_zone.out_count) == (1, 1)

    def test_concurrent_flicker_does_not_leak_between_trackers(self) -> None:
        """Two independently flickering trackers must not cross-contaminate counts.

        Companion to `test_flicker_does_not_leak_between_trackers`, which pairs a
        flicker with a real crossing; here both trackers are noisy at once, with
        different flicker shapes (one single-frame excursion vs. two), to confirm per-
        tracker isolation holds under concurrent noise, not only under a concurrent real
        crossing.
        """
        line_zone = self._line_zone(minimum_crossing_threshold=2)
        single_flicker_boxes = _boxes_from_sides("AAABAAA")
        double_flicker_boxes = _boxes_from_sides("AABAABA")

        for single_box, double_box in zip(
            single_flicker_boxes, double_flicker_boxes, strict=True
        ):
            line_zone.trigger(
                _create_detections(xyxy=[single_box, double_box], tracker_id=[1, 2])
            )

        assert (line_zone.in_count, line_zone.out_count) == (0, 0)

    def test_evicted_tracker_does_not_inherit_confirmed_side(self) -> None:
        """Eviction clears the reference side, so a reused tracker ID starts fresh."""
        line_zone = self._line_zone(minimum_crossing_threshold=2, max_absent_frames=3)
        for box in _boxes_from_sides("BBB"):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))
        for _ in range(line_zone.max_absent_frames):
            line_zone.trigger(Detections.empty())

        for box in _boxes_from_sides("AAA"):
            line_zone.trigger(_create_detections(xyxy=[box], tracker_id=[0]))

        assert (line_zone.in_count, line_zone.out_count) == (0, 0)


@pytest.mark.parametrize(
    (
        "vector",
        "xyxy_sequence",
        "anchors",
        "minimum_crossing_threshold",
        "expected_crossed_in",
        "expected_crossed_out",
        "expected_count_in",
        "expected_count_out",
        "exception",
    ),
    [
        (  # One stays, one crosses, one disappears before crossing
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
            ],
            1,
            [
                [False, False, False],
                [False, True, False],
                [False, False],
                [False, True],
                [False, False],
            ],
            [
                [False, False, False],
                [False, False, False],
                [False, True],
                [False, False],
                [False, False],
            ],
            [0, 1, 1, 2, 2],
            [0, 0, 1, 1, 1],
            DoesNotRaise(),
        ),
        (  # One stays, one crosses, one disappears immediately after crossing
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
            ],
            1,
            [
                [False, False, False],
                [False, True, False],
                [False, False, True],
                [False, True],
                [False, False],
            ],
            [
                [False, False, False],
                [False, False, False],
                [False, True, False],
                [False, False],
                [False, False],
            ],
            [0, 1, 2, 3, 3],
            [0, 0, 1, 1, 1],
            DoesNotRaise(),
        ),
        (  # One stays, one crosses, one disappears before crossing
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
            ],
            2,
            [
                [False, False, False],
                [False, False, False],
                [False, False],
                [False, False],
                [False, True],
            ],
            [
                [False, False, False],
                [False, False, False],
                [False, False],
                [False, False],
                [False, False],
            ],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            DoesNotRaise(),
        ),
        (  # One stays, one crosses, one disappears immediately after crossing
            Vector(Point(0, 0), Point(10, 0)),
            [
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10], [4, 4, 6, 6]],
                [[4, 4, 6, 6], [4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
                [[4, 4, 6, 6], [4, 4 - 10, 6, 6 - 10]],
            ],
            [
                Position.TOP_LEFT,
            ],
            2,
            [
                [False, False, False],
                [False, False, False],
                [False, False, False],
                [False, False],
                [False, True],
            ],
            [
                [False, False, False],
                [False, False, False],
                [False, False, False],
                [False, False],
                [False, False],
            ],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            DoesNotRaise(),
        ),
    ],
)
def test_line_zone_long_horizon_disappearing_detections(
    vector: Vector,
    xyxy_sequence: list[list[list[float]]],
    anchors: list[Position],
    minimum_crossing_threshold: int,
    expected_crossed_in: list[list[bool]],
    expected_crossed_out: list[list[bool]],
    expected_count_in: list[int],
    expected_count_out: list[int],
    exception: AbstractContextManager[object],
) -> None:
    """Crossings and counts stay consistent when detections leave for many frames."""
    with exception:
        line_zone = LineZone(
            start=vector.start,
            end=vector.end,
            triggering_anchors=anchors,
            minimum_crossing_threshold=minimum_crossing_threshold,
        )
        crossed_in_list = []
        crossed_out_list = []
        count_in_list = []
        count_out_list = []
        for bboxes in xyxy_sequence:
            detections = _create_detections(
                xyxy=bboxes,
                tracker_id=[i for i in range(0, len(bboxes))],
            )
            crossed_in, crossed_out = line_zone.trigger(detections)
            crossed_in_list.append(list(crossed_in))
            crossed_out_list.append(list(crossed_out))
            count_in_list.append(line_zone.in_count)
            count_out_list.append(line_zone.out_count)

        assert crossed_in_list == expected_crossed_in
        assert crossed_out_list == expected_crossed_out
        assert count_in_list == expected_count_in
        assert count_out_list == expected_count_out


@pytest.mark.parametrize(
    (
        "xyxy_sequence",
        "tracker_id_sequence",
        "class_id_sequence",
        "expected_in_count_per_class",
        "expected_out_count_per_class",
    ),
    [
        pytest.param(
            [
                [[4, 4, 6, 6]],  # frame 0: object 0, class 0, position 4,4,6,6
                [[4, -6, 6, -4]],  # frame 1: object 0, class 0, position 4,-6,6,-4
                [[4, 4, 6, 6]],  # frame 2: object 0, class 0, position 4,4,6,6
                [[4, 4, 6, 6]],  # frame 3: object 0, class 1, position 4,4,6,6
                [[4, -6, 6, -4]],  # frame 4: object 0, class 1, position 4,-6,6,-4
                [[4, 4, 6, 6]],  # frame 5: object 0, class 1, position 4,4,6,6
            ],
            # tracker_id_sequence
            [[0], [0], [0], [0], [0], [0]],
            # class_id_sequence
            [[0], [0], [0], [1], [1], [1]],
            # expected_in_count_per_class
            {0: 1, 1: 1},
            # expected_out_count_per_class
            {0: 1, 1: 1},
            id="single_object_tracker_id_reuse_with_different_classes",
        ),
        pytest.param(
            [
                # frame 0: objects 0&1 cross IN
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                # frame 1
                [[4, -6, 6, -4], [4, -6, 6, -4]],
                # frame 2: objects 0&1 cross OUT
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                # frame 3: objects 2&3 cross IN
                [[4, 4, 6, 6], [4, 4, 6, 6]],
                # frame 4
                [[4, -6, 6, -4], [4, -6, 6, -4]],
                # frame 5: objects 2&3 cross OUT
                [[4, 4, 6, 6], [4, 4, 6, 6]],
            ],
            # tracker_id_sequence
            [[0, 1], [0, 1], [0, 1], [2, 3], [2, 3], [2, 3]],
            # class_id_sequence
            [[0, 1], [0, 1], [0, 1], [4, 5], [4, 5], [4, 5]],
            # expected_in_count_per_class
            {0: 1, 1: 1, 4: 1, 5: 1},
            # expected_out_count_per_class
            {0: 1, 1: 1, 4: 1, 5: 1},
            id="multiple_objects_tracker_id_reuse_with_different_classes",
        ),
    ],
)
def test_line_zone_tracker_id_reuse_with_different_classes(
    xyxy_sequence: list[list[list[float]]],
    tracker_id_sequence: list[list[int]],
    class_id_sequence: list[list[int]],
    expected_in_count_per_class: dict[int, int],
    expected_out_count_per_class: dict[int, int],
) -> None:
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))

    for xyxy, tracker_id, class_id in zip(
        xyxy_sequence, tracker_id_sequence, class_id_sequence
    ):
        detections = _create_detections(
            xyxy=xyxy, tracker_id=tracker_id, class_id=class_id
        )
        line_zone.trigger(detections)

    assert line_zone.in_count_per_class == expected_in_count_per_class
    assert line_zone.out_count_per_class == expected_out_count_per_class


def test_line_zone_trigger_does_not_call_np_cross(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against reintroducing np.cross, deprecated for 2-D input in NumPy 2.0."""

    def _raise(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("np.cross must not be called on 2-D vectors")

    monkeypatch.setattr(np, "cross", _raise)

    line_zone = LineZone(start=Point(0, 0), end=Point(0, 10))
    for xyxy in [[4, 4, 6, 6], [-6, 4, -4, 6]]:
        detections = _create_detections(xyxy=[xyxy], tracker_id=[0])
        crossed_in, crossed_out = line_zone.trigger(detections)

    assert not crossed_in[0]
    assert crossed_out[0]
    assert line_zone.out_count == 1


@pytest.mark.parametrize(
    "make_anchors",
    [
        pytest.param(
            lambda: (
                anchor
                for anchor in (
                    Position.TOP_LEFT,
                    Position.TOP_RIGHT,
                    Position.BOTTOM_LEFT,
                    Position.BOTTOM_RIGHT,
                )
            ),
            id="generator",
        ),
        pytest.param(
            lambda: map(
                lambda name: Position[name],
                ["TOP_LEFT", "TOP_RIGHT", "BOTTOM_LEFT", "BOTTOM_RIGHT"],
            ),
            id="map",
        ),
        pytest.param(
            lambda: filter(
                lambda _: True,
                (
                    Position.TOP_LEFT,
                    Position.TOP_RIGHT,
                    Position.BOTTOM_LEFT,
                    Position.BOTTOM_RIGHT,
                ),
            ),
            id="filter",
        ),
    ],
)
def test_line_zone_counts_crossing_with_single_pass_triggering_anchors(
    make_anchors: Callable[[], Iterable[Position]],
) -> None:
    """A single-pass anchors iterable survives construction and counts a crossing.

    Covers the three single-pass iterable shapes named in the PR #2561 bug report —
    generator expression, `map`, and `filter` — none of which must be exhausted by the
    constructor's emptiness check before `trigger()` iterates them.
    """
    line_zone = LineZone(
        start=Point(0, 100), end=Point(200, 100), triggering_anchors=make_anchors()
    )

    line_zone.trigger(_create_detections(xyxy=[[10, 110, 20, 150]], tracker_id=[1]))
    line_zone.trigger(_create_detections(xyxy=[[10, 50, 20, 90]], tracker_id=[1]))

    assert (line_zone.in_count, line_zone.out_count) == (1, 0)


def test_line_zone_trigger_evicts_stale_crossing_history() -> None:
    """History for tracker IDs absent from the current frame is evicted."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0), max_absent_frames=2)
    first_detections = _create_detections(
        xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[1]
    )
    second_detections = _create_detections(
        xyxy=[[4, 4, 6, 6]], tracker_id=[1], class_id=[2]
    )

    line_zone.trigger(first_detections)
    # Trigger twice with second_detections so tracker_id=0 accumulates
    # max_absent_frames absent frames and is evicted.
    line_zone.trigger(second_detections)
    line_zone.trigger(second_detections)

    assert set(line_zone.crossing_state_history) == {1}


def test_line_zone_trigger_evicts_stale_crossing_history_on_empty_frames() -> None:
    """Empty frames age out tracker crossing history."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0), max_absent_frames=2)
    detections = _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[1])

    line_zone.trigger(detections)
    for _ in range(line_zone.max_absent_frames):
        line_zone.trigger(Detections.empty())

    assert not line_zone.crossing_state_history


@pytest.mark.parametrize(
    ("untracked_frames", "expected_crossing"), [(1, True), (2, False)]
)
def test_line_zone_ages_history_on_untracked_frames(
    untracked_frames: int, expected_crossing: bool
) -> None:
    """Missing tracker IDs preserve short gaps but expire stale crossing state."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0), max_absent_frames=2)
    below = _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[7])
    above = _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[7])
    untracked = _create_detections(xyxy=[[4, 4, 6, 6]])

    line_zone.trigger(below)
    for _ in range(untracked_frames):
        with pytest.warns(SupervisionWarnings, match="requires tracker_id"):
            line_zone.trigger(untracked)
    crossed_in, crossed_out = line_zone.trigger(above)

    assert crossed_in.tolist() == [expected_crossing]
    assert crossed_out.tolist() == [False]
    assert line_zone.in_count == int(expected_crossing)


@pytest.mark.parametrize(
    ("occluded_frames", "expected_crossing"),
    [(1, True), (2, True), (5, True), (29, True), (30, False)],
)
def test_line_zone_counts_crossing_through_occlusion(
    occluded_frames: int, expected_crossing: bool
) -> None:
    """A tracker hidden while it crosses keeps its side for `max_absent_frames`."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
    below = _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[7])
    above = _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[7])

    line_zone.trigger(below)
    for _ in range(occluded_frames):
        line_zone.trigger(Detections.empty())
    crossed_in, _ = line_zone.trigger(above)

    assert crossed_in.tolist() == [expected_crossing]
    assert line_zone.in_count == int(expected_crossing)


def _count_crossing_after_high_threshold_occlusion(line_zone: LineZone) -> int:
    """Count a crossing after a 30-frame gap and 30 opposite-side frames."""
    below = _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[7])
    above = _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[7])
    line_zone.trigger(below)
    for _ in range(30):
        line_zone.trigger(Detections.empty())
    for _ in range(30):
        line_zone.trigger(above)
    return line_zone.in_count


def test_line_zone_high_threshold_default_preserves_crossing_history() -> None:
    """Default retention preserves a crossing after the prior 30-frame gap."""
    line_zone = LineZone(
        start=Point(0, 0), end=Point(10, 0), minimum_crossing_threshold=30
    )

    assert _count_crossing_after_high_threshold_occlusion(line_zone) == 1


def test_line_zone_high_threshold_honors_explicit_retention() -> None:
    """An explicit limit expires crossing history at its specified boundary."""
    line_zone = LineZone(
        start=Point(0, 0),
        end=Point(10, 0),
        minimum_crossing_threshold=30,
        max_absent_frames=30,
    )

    assert _count_crossing_after_high_threshold_occlusion(line_zone) == 0


def test_line_zone_occlusion_with_other_trackers_visible() -> None:
    """Another visible tracker does not shorten an occluded tracker's retention."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
    below = _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[7])
    other = _create_detections(xyxy=[[1, 4, 2, 6]], tracker_id=[8])
    above = _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[7])

    line_zone.trigger(below)
    for _ in range(5):
        line_zone.trigger(other)
    crossed_in, _ = line_zone.trigger(above)

    assert crossed_in.tolist() == [True]


def test_line_zone_rejects_nonpositive_max_absent_frames() -> None:
    """A retention below one frame has no meaning and is refused."""
    with pytest.raises(ValueError, match="max_absent_frames"):
        LineZone(start=Point(0, 0), end=Point(10, 0), max_absent_frames=0)


def test_line_zone_trigger_evicts_stale_crossing_history_on_class_change() -> None:
    """Class changes must not split a tracker crossing history."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
    first_detections = _create_detections(
        xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[1]
    )
    second_detections = _create_detections(
        xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[2]
    )

    line_zone.trigger(first_detections)
    for _ in range(line_zone.crossing_history_length):
        line_zone.trigger(second_detections)

    assert set(line_zone.crossing_state_history) == {0}


def test_line_zone_class_flicker_keeps_crossing_counts_continuous() -> None:
    """A tracker's class change must not suppress a real crossing."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
    detections_sequence = [
        _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[0]),
        _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[0], class_id=[1]),
        _create_detections(xyxy=[[4, -6, 6, -4]], tracker_id=[0], class_id=[1]),
        _create_detections(xyxy=[[4, 4, 6, 6]], tracker_id=[0], class_id=[1]),
    ]

    crossed_in = []
    crossed_out = []
    for detections in detections_sequence:
        crossed_in_frame, crossed_out_frame = line_zone.trigger(detections)
        crossed_in.append(bool(crossed_in_frame[0]))
        crossed_out.append(bool(crossed_out_frame[0]))

    assert crossed_in == [False, True, False, False]
    assert crossed_out == [False, False, False, True]
    assert line_zone.in_count_per_class == {1: 1}
    assert line_zone.out_count_per_class == {1: 1}
    assert set(line_zone.crossing_state_history) == {0}


def test_line_zone_per_class_keys_are_plain_ints() -> None:
    """Per-class counts and class names are keyed by `int`, not NumPy scalars."""
    line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
    for xyxy in [[4, 4, 6, 6], [4, -6, 6, -4], [4, 4, 6, 6]]:
        detections = _create_detections(xyxy=[xyxy], tracker_id=[0], class_id=[3])
        line_zone.trigger(detections)

    keys = [
        *line_zone.in_count_per_class,
        *line_zone.out_count_per_class,
        *line_zone.class_id_to_name,
    ]

    assert [type(key) for key in keys] == [int, int, int]


def test_line_zone_counts_class_names_without_class_id() -> None:
    """Detections with class names but no class ids are counted under `None`."""
    line_zone = LineZone(start=Point(0, 0), end=Point(0, 10))
    for xyxy in [[4, 4, 6, 6], [-6, 4, -4, 6]]:
        detections = _create_detections(
            xyxy=[xyxy], tracker_id=[0], data={"class_name": ["car"]}
        )
        line_zone.trigger(detections)

    assert line_zone.out_count_per_class == {None: 1}


def test_line_zone_annotator_draws_in_text_with_line_break() -> None:
    """A newline in custom_in_text is drawn without raising."""
    line_zone = LineZone(start=Point(10, 100), end=Point(190, 100))
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    annotator = LineZoneAnnotator(
        custom_in_text="in\nx",
        display_out_count=False,
        display_text_box=False,
        color=Color.BLACK,
        text_color=Color.WHITE,
    )

    result = annotator.annotate(frame=frame.copy(), line_counter=line_zone)

    assert result.shape == frame.shape
    rows = np.flatnonzero(np.any(result[:, 40:160], axis=(1, 2)))
    assert np.count_nonzero(np.diff(rows) > 1) == 1


def test_line_zone_annotator_multiclass_supports_none_class_id() -> None:
    line_zone = LineZone(start=Point(0, 0), end=Point(0, 10))
    for xyxy in [[4, 4, 6, 6], [-6, 4, -4, 6]]:
        detections = _create_detections(xyxy=[xyxy], tracker_id=[0])
        line_zone.trigger(detections)

    assert line_zone.out_count_per_class == {None: 1}

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    annotator = LineZoneAnnotatorMulticlass(force_draw_class_ids=False)
    annotated_frame = annotator.annotate(frame=frame.copy(), line_zones=[line_zone])

    assert annotated_frame.shape == frame.shape
    assert not np.array_equal(annotated_frame, frame)


@pytest.mark.parametrize(
    ("triggering_anchors", "exception"),
    [
        pytest.param([Position.CENTER], DoesNotRaise(), id="non-empty-list"),
        pytest.param(
            [],
            pytest.raises(ValueError, match="Triggering anchors cannot be empty"),
            id="empty-list",
        ),
        pytest.param(
            (anchor for anchor in list[Position]()),
            pytest.raises(ValueError, match="Triggering anchors cannot be empty"),
            id="empty-generator",
        ),
    ],
)
def test_line_zone_init_empty_anchors_raises(
    triggering_anchors: Iterable[Position],
    exception: AbstractContextManager[object],
) -> None:
    """LineZone rejects an anchors iterable that is empty, generator included.

    Mirrors `TestPolygonZoneInit::test_empty_anchors_raises`. The empty-generator
    case is the regression guard for #2561: the constructor must materialize a
    single-pass iterable before checking it, or an empty generator would reach
    the check unconsumed and slip past it.
    """
    with exception:
        LineZone(
            start=Point(0, 0),
            end=Point(10, 0),
            triggering_anchors=triggering_anchors,
        )


def test_line_zone_label_rotation_uses_pillow_canvas() -> None:
    """Render a rotated BGRA count label through the domain-specific Pillow path."""
    upright = LineZoneAnnotator._make_label_image(
        "out: 7",
        text_scale=0.75,
        text_thickness=1,
        text_padding=4,
        text_color=Color.WHITE,
        text_box_show=True,
        text_box_color=Color.BLACK,
        line_angle_degrees=0,
    )
    label = LineZoneAnnotator._make_label_image(
        "out: 7",
        text_scale=0.75,
        text_thickness=1,
        text_padding=4,
        text_color=Color.WHITE,
        text_box_show=True,
        text_box_color=Color.BLACK,
        line_angle_degrees=37,
    )

    assert label.ndim == 3
    assert label.shape[2] == 4
    assert np.any(label[..., 3])
    assert not np.array_equal(label[..., 3], upright[..., 3])


class TestLineZoneAnnotatorOrientedLabel:
    """Oriented count labels on lines whose text would otherwise be upside down."""

    @pytest.fixture(autouse=True)
    def _clear_label_cache(self) -> None:
        """Drop cached label images so every test renders and flips its own."""
        LineZoneAnnotator._make_label_image.cache_clear()

    @staticmethod
    def _make_label(line_angle_degrees: float) -> np.ndarray:
        """Render the "out: 7" count label for a line at the given angle."""
        return LineZoneAnnotator._make_label_image(
            "out: 7",
            text_scale=0.75,
            text_thickness=1,
            text_padding=4,
            text_color=Color.WHITE,
            text_box_show=True,
            text_box_color=Color.BLACK,
            line_angle_degrees=line_angle_degrees,
        )

    @pytest.mark.parametrize("line_count", [2, 8])
    def test_multiline_label_keeps_each_line(self, line_count: int) -> None:
        """Keep every text line inside the oriented label canvas."""
        text = "\n".join(["X"] * line_count)

        label = LineZoneAnnotator._make_label_image(
            text,
            text_scale=1.0,
            text_thickness=1,
            text_padding=0,
            text_color=Color.WHITE,
            text_box_show=False,
            text_box_color=Color.BLACK,
            line_angle_degrees=0,
        )

        rows = np.flatnonzero(np.any(label[..., 3], axis=1))
        assert np.count_nonzero(np.diff(rows) > 1) + 1 == line_count

    def test_rotated_multiline_label_keeps_glyph_pixels(self) -> None:
        """Keep the rotated glyph coverage inside the oriented canvas."""
        text = "\n".join(["XXXXXXXX"] * 4)
        options = dict(
            text_scale=1.0,
            text_thickness=1,
            text_padding=0,
            text_color=Color.WHITE,
            text_box_show=False,
            text_box_color=Color.BLACK,
        )
        upright = LineZoneAnnotator._make_label_image(
            text, line_angle_degrees=0, **options
        )
        expected = np.asarray(
            Image.fromarray(upright).rotate(
                -45, resample=Image.Resampling.BILINEAR, expand=True
            )
        )

        rotated = LineZoneAnnotator._make_label_image(
            text, line_angle_degrees=45, **options
        )

        assert rotated[..., 3].sum() >= 0.99 * expected[..., 3].sum()

    @pytest.mark.parametrize("is_mapped", [False, True])
    def test_multiline_label_stays_near_line_at_frame_edge(
        self, is_mapped: bool
    ) -> None:
        """Keep the first line near its anchor when the canvas exceeds the frame."""
        annotator = LineZoneAnnotator(
            text_scale=1.0,
            text_padding=0,
            text_offset=0,
            display_text_box=False,
            text_color=Color.WHITE,
        )
        frame = np.zeros((500, 500, 3), dtype=np.uint8)
        vector = Vector(start=Point(10, 40), end=Point(90, 40))

        result = annotator._draw_oriented_label(
            frame,
            vector,
            0,
            "\n".join(["X"] * 8),
            is_in_count=True,
            is_mapped=is_mapped,
        )

        rows, columns = np.nonzero(np.any(result, axis=2))
        assert rows.min() < 40
        assert columns.min() < 50

    def test_annotate_draws_labels_for_right_to_left_line(self) -> None:
        """Draw both counts on a line drawn right to left without raising."""
        line_zone = LineZone(start=Point(170, 100), end=Point(30, 100))
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        line_only = LineZoneAnnotator(
            display_in_count=False, display_out_count=False
        ).annotate(frame=frame.copy(), line_counter=line_zone)
        annotator = LineZoneAnnotator(text_orient_to_line=True)

        annotated_frame = annotator.annotate(frame=frame.copy(), line_counter=line_zone)

        assert not np.array_equal(annotated_frame, line_only)

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            pytest.param(Point(100, 30), Point(100, 170), id="vertical"),
            pytest.param(Point(30, 40), Point(170, 160), id="sloped"),
        ],
    )
    def test_annotate_without_text_box_draws_no_dark_outline(
        self, start: Point, end: Point
    ) -> None:
        """White labels without a box leave a white frame white at the glyph edges."""
        frame = np.full((200, 200, 3), 255, dtype=np.uint8)
        annotator = LineZoneAnnotator(
            color=Color.WHITE,
            text_color=Color.WHITE,
            display_text_box=False,
            text_orient_to_line=True,
        )

        annotated_frame = annotator.annotate(
            frame=frame.copy(), line_counter=LineZone(start=start, end=end)
        )

        # Rotating the label rounds its colors by up to one level.
        np.testing.assert_allclose(annotated_frame, frame, rtol=0, atol=1)

    def test_label_at_180_degrees_reads_upright(self) -> None:
        """Render the label of a right-to-left line the way an upright label reads.

        A 180 degree rotation alone leaves the text upside down; the flip ahead of it
        cancels that, so the result equals the 0 degree label. For an odd-sized label it
        sits one pixel up and left, because PIL rotates about a pixel corner while the
        flip mirrors about pixel centres. A missing or single-axis flip breaks this
        equality.
        """
        upright = self._make_label(0.0)
        size = upright.shape[0]
        offset = size % 2

        flipped = self._make_label(180.0)

        np.testing.assert_array_equal(
            flipped[: size - offset, : size - offset], upright[offset:, offset:]
        )

    @pytest.mark.parametrize(
        ("line_angle_degrees", "expected_flips"),
        [
            pytest.param(0.0, 0, id="0-degrees-upright"),
            pytest.param(45.0, 0, id="45-degrees-upright"),
            pytest.param(90.0, 0, id="90-degrees-upright-boundary"),
            pytest.param(90.0001, 1, id="just-past-90-flipped"),
            pytest.param(135.0, 1, id="135-degrees-flipped"),
            pytest.param(225.0, 1, id="225-degrees-flipped"),
            pytest.param(269.9, 1, id="just-before-270-flipped"),
            pytest.param(270.0, 0, id="270-degrees-upright-boundary"),
            pytest.param(315.0, 0, id="315-degrees-upright"),
        ],
    )
    def test_label_is_flipped_only_between_90_and_270_degrees(
        self,
        monkeypatch: pytest.MonkeyPatch,
        line_angle_degrees: float,
        expected_flips: int,
    ) -> None:
        """Flip the label only for lines pointing left, strictly past 90 and below 270.

        Lines pointing left would otherwise show upside-down text. The bounds are
        exclusive, so exactly 90 and 270 degrees stay unflipped.
        """
        flip_spy = mock.Mock(wraps=_cv2.flip)
        monkeypatch.setattr(_cv2, "flip", flip_spy)

        self._make_label(line_angle_degrees)

        assert flip_spy.call_count == expected_flips


class TestLineZoneUnconfirmedTracks:
    """Detections with a negative `tracker_id` are unconfirmed and must not count.

    Trackers such as `trackers.ByteTrackTracker` report `-1` until a track is confirmed,
    so several distinct objects can share that placeholder id in the same frame.
    Regression tests for #2578.
    """

    def test_fractional_ids_leave_no_crossing_state(self) -> None:
        """Fractional IDs sharing a truncated key neither start nor count a track."""
        zone = LineZone(start=Point(0, 100), end=Point(200, 100))
        above = np.array([[10, 50, 20, 60], [50, 50, 60, 60]], dtype=float)
        below = above + np.array([0, 100, 0, 100])
        tracker_id = np.array([3.2, 3.7])

        zone.trigger(Detections(xyxy=above, tracker_id=tracker_id))
        zone.trigger(Detections(xyxy=below, tracker_id=tracker_id))

        assert (zone.in_count, zone.out_count) == (0, 0)

    def test_ignores_unconfirmed_objects_trade_sides(self) -> None:
        """Two -1 objects swapping sides every frame produce no crossings."""
        line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
        below, above = [4, 4, 6, 6], [4, -6, 6, -4]
        detections_sequence = [
            _create_detections(xyxy=[below, above], tracker_id=[-1, -1]),
            _create_detections(xyxy=[above, below], tracker_id=[-1, -1]),
        ] * 3

        results = [line_zone.trigger(detections) for detections in detections_sequence]

        assert not any(crossed_in.any() for crossed_in, _ in results)
        assert not any(crossed_out.any() for _, crossed_out in results)
        assert (line_zone.in_count, line_zone.out_count) == (0, 0)

    def test_counts_confirmed_track_despite_unconfirmed_flicker(self) -> None:
        """A confirmed track crossing once is counted once beside a -1 flicker."""
        line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
        below, above = [4, 4, 6, 6], [4, -6, 6, -4]
        detections_sequence = [
            _create_detections(xyxy=[below, below], tracker_id=[7, -1]),
            _create_detections(xyxy=[above, above], tracker_id=[7, -1]),
            _create_detections(xyxy=[above, below], tracker_id=[7, -1]),
            _create_detections(xyxy=[above, above], tracker_id=[7, -1]),
        ]

        results = [line_zone.trigger(detections) for detections in detections_sequence]

        crossed_in = [list(frame_in) for frame_in, _ in results]
        assert crossed_in == [
            [False, False],
            [True, False],
            [False, False],
            [False, False],
        ]
        assert not any(crossed_out.any() for _, crossed_out in results)
        assert (line_zone.in_count, line_zone.out_count) == (1, 0)

    def test_keeps_no_crossing_state_for_unconfirmed_ids(self) -> None:
        """Only confirmed ids get a crossing history; -1 never does."""
        line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
        detections = _create_detections(
            xyxy=[[4, 4, 6, 6], [4, -6, 6, -4]], tracker_id=[3, -1]
        )

        for _ in range(line_zone.crossing_history_length):
            line_zone.trigger(detections)

        assert set(line_zone.crossing_state_history) == {3}

    def test_counts_once_when_object_is_confirmed_after_unconfirmed_frames(
        self,
    ) -> None:
        """An object tracked as -1 before it gets an id counts once, when it crosses."""
        line_zone = LineZone(start=Point(0, 0), end=Point(10, 0))
        below, above = [4, 4, 6, 6], [4, -6, 6, -4]
        detections_sequence = [
            _create_detections(xyxy=[below, above], tracker_id=[-1, -1]),
            _create_detections(xyxy=[below, above], tracker_id=[-1, -1]),
            _create_detections(xyxy=[below], tracker_id=[5]),
            _create_detections(xyxy=[above], tracker_id=[5]),
            _create_detections(xyxy=[above], tracker_id=[5]),
        ]

        crossed_in = [
            bool(line_zone.trigger(detections)[0][0])
            for detections in detections_sequence
        ]

        assert crossed_in == [False, False, False, True, False]
        assert (line_zone.in_count, line_zone.out_count) == (1, 0)


# Bottom centre y = 80, 95, 150, 165, 180: crosses y = 100 downwards at frame 2.
TRACK_CROSSING_DOWN = [
    [140.0, 40.0, 160.0, 80.0],
    [140.0, 55.0, 160.0, 95.0],
    [140.0, 110.0, 160.0, 150.0],
    [140.0, 125.0, 160.0, 165.0],
    [140.0, 140.0, 160.0, 180.0],
]


class TestLineZoneTriggerWithCoordTransform:
    """`LineZone.trigger` with a per-frame `coord_transform`."""

    def test_counts_crossing_in_reference_coordinates(self) -> None:
        """A track the camera follows still crosses the line in the reference frame."""
        line_zone = LineZone(Point(0, 100), Point(300, 100), (Position.BOTTOM_CENTER,))
        # The camera tilts with the object, so its box never moves in the frame,
        # while it moves as TRACK_CROSSING_DOWN in the line's reference frame.
        box_in_frame = _create_detections(
            xyxy=[[140.0, 40.0, 160.0, 80.0]], tracker_id=[1]
        )
        camera_shifts = [_ShiftTransform(0, dy) for dy in (0, -15, -70, -85, -100)]

        results = [
            line_zone.trigger(box_in_frame, coord_transform=shift)
            for shift in camera_shifts
        ]

        assert [bool(crossed_in[0]) for crossed_in, _ in results] == [False] * 5
        assert [bool(crossed_out[0]) for _, crossed_out in results] == [
            False,
            False,
            True,
            False,
            False,
        ]
        assert (line_zone.in_count, line_zone.out_count) == (0, 1)

    @pytest.mark.parametrize(
        ("use_transform", "expected_counts"),
        [
            pytest.param(True, (0, 0), id="camera-motion-removed"),
            pytest.param(False, (0, 1), id="camera-motion-ignored"),
        ],
    )
    def test_stationary_object_under_moving_line(
        self, use_transform: bool, expected_counts: tuple[int, int]
    ) -> None:
        """A parked object is counted only when the camera motion is ignored."""
        line_zone = LineZone(Point(0, 100), Point(300, 100))
        # The camera tilts, so the parked object appears 0, 20, 40 and 60 px
        # lower in each frame and ends below the line drawn on the first frame.
        # Its top and bottom (y = 61 + dy and 91 + dy) never lie exactly on y = 100.
        camera_tilts = (0, 20, 40, 60)
        frames = [
            _create_detections(
                xyxy=[[140.0, 61.0 + dy, 160.0, 91.0 + dy]], tracker_id=[7]
            )
            for dy in camera_tilts
        ]
        transforms = [
            _ShiftTransform(0, dy) if use_transform else None for dy in camera_tilts
        ]

        for frame, transform in zip(frames, transforms):
            line_zone.trigger(frame, coord_transform=transform)

        assert (line_zone.in_count, line_zone.out_count) == expected_counts

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        "invalid_point",
        [
            pytest.param((np.nan, np.nan), id="nan"),
            pytest.param((np.inf, 150.0), id="inf"),
            pytest.param((1e30, 150.0), id="far-beyond-line-end"),
        ],
    )
    @pytest.mark.parametrize(
        ("invalid_frames", "expected_crossed_out", "expected_has_history"),
        [
            pytest.param({0, 1, 2, 3, 4}, [False] * 5, False, id="all-frames"),
            pytest.param({0, 1}, [False] * 5, True, id="frames-above-line"),
            pytest.param(
                {2}, [False, False, False, True, False], True, id="first-below"
            ),
        ],
    )
    def test_frames_mapped_outside_limits_are_skipped(
        self,
        invalid_point: tuple[float, float],
        invalid_frames: set[int],
        expected_crossed_out: list[bool],
        expected_has_history: bool,
    ) -> None:
        """Frames whose anchors map to non-finite or far points leave no state."""
        line_zone = LineZone(Point(0, 100), Point(300, 100), (Position.BOTTOM_CENTER,))
        invalid = _ConstantTransform(*invalid_point)
        identity = _ShiftTransform(0, 0)

        crossed_out = []
        for index, box in enumerate(TRACK_CROSSING_DOWN):
            transform = invalid if index in invalid_frames else identity
            _, frame_crossed_out = line_zone.trigger(
                _create_detections(xyxy=[box], tracker_id=[1]),
                coord_transform=transform,
            )
            crossed_out.append(bool(frame_crossed_out[0]))

        assert crossed_out == expected_crossed_out
        assert line_zone.out_count == sum(expected_crossed_out)
        assert line_zone.in_count == 0
        assert (1 in line_zone.crossing_state_history) == expected_has_history

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    def test_detection_with_one_non_finite_anchor_is_skipped(self) -> None:
        """One non-finite mapped anchor skips the detection even if others are fine."""
        line_zone = LineZone(
            Point(0, 100),
            Point(300, 100),
            (Position.BOTTOM_LEFT, Position.BOTTOM_RIGHT),
        )
        # Track 1 has both bottom corners at x <= 150; track 2 has its bottom-left
        # corner at x = 140 and its bottom-right corner at x = 170, which maps to NaN.
        frames = [
            _create_detections(
                xyxy=[
                    [10.0, y_min, 30.0, y_min + 40.0],
                    [140.0, y_min, 170.0, y_min + 40.0],
                ],
                tracker_id=[1, 2],
            )
            for y_min in (40.0, 55.0, 110.0, 125.0, 140.0)
        ]

        results = [
            line_zone.trigger(frame, coord_transform=_NanBeyondX(150.0))
            for frame in frames
        ]

        assert [crossed_out.tolist() for _, crossed_out in results] == [
            [False, False],
            [False, False],
            [True, False],
            [False, False],
            [False, False],
        ]
        assert all(not crossed_in.any() for crossed_in, _ in results)
        assert (line_zone.in_count, line_zone.out_count) == (0, 1)
        assert 2 not in line_zone.crossing_state_history

    def test_rejects_transform_returning_wrong_shape(self) -> None:
        """A transform that does not return one point per input point raises."""
        line_zone = LineZone(Point(0, 100), Point(300, 100))
        detections = _create_detections(
            xyxy=[[140.0, 40.0, 160.0, 80.0]], tracker_id=[1]
        )

        with pytest.raises(ValueError, match="coord_transform must return"):
            line_zone.trigger(detections, coord_transform=_WrongShapeTransform())


class TestLineZoneAnnotatorWithCoordTransform:
    """`LineZoneAnnotator.annotate` with a per-frame `coord_transform`."""

    def test_draws_line_at_mapped_position(self) -> None:
        """The line is drawn where the camera shift moved it, not where defined."""
        line_zone = LineZone(Point(10, 20), Point(190, 20))
        annotator = LineZoneAnnotator(display_in_count=False, display_out_count=False)
        frame = np.zeros((120, 200, 3), dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_ShiftTransform(0, 60)
        )

        assert annotated[80, 100].tolist() == WHITE
        assert annotated[20, 100].tolist() == BLACK

    @pytest.mark.parametrize(
        ("text_orient_to_line", "text_centered"),
        [
            pytest.param(False, True, id="level-label-at-center"),
            pytest.param(True, True, id="oriented-label-at-center"),
            pytest.param(True, False, id="oriented-label-near-end"),
        ],
    )
    def test_count_labels_follow_mapped_line(
        self, text_orient_to_line: bool, text_centered: bool
    ) -> None:
        """Count labels are drawn next to the mapped line, not the defined one.

        The frame must match drawing the line, already at its mapped position, with no
        transform, whatever size the text backend gives the labels.
        """
        line_zone = LineZone(Point(20, 30), Point(180, 50))
        annotator = LineZoneAnnotator(
            text_orient_to_line=text_orient_to_line, text_centered=text_centered
        )
        frame = np.zeros((300, 200, 3), dtype=np.uint8)
        expected = annotator.annotate(
            frame.copy(), LineZone(Point(20, 230), Point(180, 250))
        )

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_ShiftTransform(0, 200)
        )

        assert not annotated[:150].any()
        np.testing.assert_array_equal(annotated, expected)

    @pytest.mark.parametrize("text_orient_to_line", [False, True])
    @pytest.mark.parametrize(
        "shift",
        [
            pytest.param((-400, 0), id="off-left"),
            pytest.param((0, -400), id="off-top"),
        ],
    )
    def test_line_mapped_off_frame_draws_nothing(
        self, shift: tuple[int, int], text_orient_to_line: bool
    ) -> None:
        """A line mapped wholly off the frame leaves no labels on its edge."""
        line_zone = LineZone(Point(20, 30), Point(180, 50))
        annotator = LineZoneAnnotator(text_orient_to_line=text_orient_to_line)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_ShiftTransform(*shift)
        )

        assert not annotated.any()

    @pytest.mark.parametrize(
        ("start", "end", "text_centered", "shift", "offset"),
        [
            pytest.param(
                Point(20, 30),
                Point(180, 50),
                True,
                (-120, 0),
                (20, 0),
                id="center-x-20",
            ),
            pytest.param(
                Point(20, 30),
                Point(181, 50),
                True,
                (-101, 0),
                (1, 0),
                id="center-x-half-pixel",
            ),
            pytest.param(
                Point(20, 30),
                Point(180, 50),
                True,
                (0, -50),
                (0, 10),
                id="center-y-10",
            ),
            pytest.param(
                Point(180, 50),
                Point(5, 40),
                False,
                (-10, 0),
                (5, 0),
                id="uncentered-end-x-5",
            ),
        ],
    )
    def test_labels_anchored_off_frame_are_cut_not_pushed_into_frame(
        self,
        start: Point,
        end: Point,
        text_centered: bool,
        shift: tuple[int, int],
        offset: tuple[int, int],
    ) -> None:
        """A label whose line point is off-frame is cut by the edge, not pulled in.

        Drawn without a transform at its mapped endpoints, the same line has its label
        pulled to the frame edge. With the transform the label sits `offset` pixels
        further out, where its line point is, so it is that label moved back by `offset`
        and cut by the edge.
        """
        mapped_start = Point(start.x + shift[0], start.y + shift[1])
        mapped_end = Point(end.x + shift[0], end.y + shift[1])
        offset_x, offset_y = offset

        mapped = _oriented_label_pixels(
            LineZone(start, end), _ShiftTransform(*shift), text_centered
        )
        pulled_in = _oriented_label_pixels(
            LineZone(mapped_start, mapped_end), None, text_centered
        )

        mapped_right = np.flatnonzero(mapped.any(axis=0))[-1]
        mapped_bottom = np.flatnonzero(mapped.any(axis=1))[-1]
        pulled_in_right = np.flatnonzero(pulled_in.any(axis=0))[-1]
        pulled_in_bottom = np.flatnonzero(pulled_in.any(axis=1))[-1]
        assert (mapped_right, mapped_bottom) == (
            pulled_in_right - offset_x,
            pulled_in_bottom - offset_y,
        )

    @pytest.mark.parametrize(
        ("shift_before", "shift_after"),
        [
            pytest.param(-100.1, -100.3, id="inside-to-inside"),
            pytest.param(-100.3, -100.7, id="inside-to-outside"),
            pytest.param(-100.7, -100.9, id="outside-to-outside"),
            pytest.param(-100.1, -100.9, id="inside-to-outside-sub-pixel"),
        ],
    )
    def test_label_moves_continuously_as_line_point_crosses_left_edge(
        self, shift_before: float, shift_after: float
    ) -> None:
        """Sub-pixel camera motion across the left edge shifts a label by a pixel.

        The line's midpoint crosses x = 0 between the two shifts. A label that is
        pulled into view only while its anchor is on-screen would jump by about a
        label width there, which is what a nearly static camera must not cause.
        """
        line_zone = LineZone(Point(20, 30), Point(181, 50))

        before = _oriented_label_pixels(line_zone, _ShiftTransform(shift_before, 0))
        after = _oriented_label_pixels(line_zone, _ShiftTransform(shift_after, 0))

        right_edge_before = np.flatnonzero(before.any(axis=0))[-1]
        right_edge_after = np.flatnonzero(after.any(axis=0))[-1]
        assert abs(right_edge_before - right_edge_after) <= 1

    @pytest.mark.parametrize("custom_out_text", [None, "X\nX\nX"])
    @pytest.mark.parametrize(
        ("start", "end", "text_centered"),
        [
            pytest.param(Point(10, 10), Point(10, 90), True, id="vertical-near-left"),
            pytest.param(Point(1, 10), Point(1, 90), True, id="vertical-at-left"),
            pytest.param(Point(20, 5), Point(180, 8), True, id="horizontal-near-top"),
            pytest.param(
                Point(180, 50), Point(5, 40), False, id="uncentered-end-near-left"
            ),
        ],
    )
    def test_identity_keeps_labels_of_on_screen_line_in_view(
        self,
        start: Point,
        end: Point,
        text_centered: bool,
        custom_out_text: str | None,
    ) -> None:
        """Labels of an on-screen line are pushed into view as without a transform."""
        annotator = LineZoneAnnotator(
            text_orient_to_line=True,
            text_centered=text_centered,
            custom_out_text=custom_out_text,
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        expected = annotator.annotate(frame.copy(), LineZone(start, end))

        annotated = annotator.annotate(
            frame, LineZone(start, end), coord_transform=_ShiftTransform(0, 0)
        )

        np.testing.assert_array_equal(annotated, expected)

    @pytest.mark.parametrize("shear", [1e-6, -1e-6])
    def test_sub_pixel_jitter_does_not_flip_vertical_line_label(
        self, shear: float
    ) -> None:
        """Jitter that tips a vertical line either way draws it as without jitter."""
        line_zone = LineZone(Point(150, 10), Point(150, 190))
        annotator = LineZoneAnnotator(text_orient_to_line=True, display_out_count=False)
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        expected = annotator.annotate(
            frame.copy(), line_zone, coord_transform=_ShiftTransform(0, 0)
        )

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_ShearXTransform(shear)
        )

        np.testing.assert_array_equal(annotated, expected)

    def test_zero_length_mapped_line_draws_labels_vertically(self) -> None:
        """Both endpoints mapped to one point draw labels as for a vertical line.

        A label turned to a vertical line is taller than wide, the other way round from
        a level one.
        """
        line_zone = LineZone(Point(20, 30), Point(180, 50))

        label = _oriented_label_pixels(line_zone, _ConstantTransform(50, 50))

        rows = np.flatnonzero(label.any(axis=1))
        columns = np.flatnonzero(label.any(axis=0))
        assert rows[-1] - rows[0] > columns[-1] - columns[0]

    def test_one_pixel_tilt_keeps_near_end_label_in_place(self) -> None:
        """A level line tilted by one pixel keeps its near-end label where it was.

        Level lines drew a plain label, centered even with `text_centered=False`, so a
        one-pixel camera tilt moved the label from the center to the line's end.
        """
        line_zone = LineZone(Point(10, 50), Point(190, 50))

        level = _oriented_label_pixels(line_zone, _ShiftTransform(0, 0), False)
        tilted = _oriented_label_pixels(line_zone, _TiltTransform(1 / 180), False)

        level_rows, level_columns = np.nonzero(level)
        tilted_rows, tilted_columns = np.nonzero(tilted)
        assert level_rows.size > 0
        assert abs(level_columns.min() - tilted_columns.min()) <= 3
        assert abs(level_columns.max() - tilted_columns.max()) <= 3
        assert abs(level_rows.min() - tilted_rows.min()) <= 3

    @pytest.mark.parametrize(
        "new_x",
        [
            pytest.param(50.0, id="drawn"),
            pytest.param(np.nan, id="skipped"),
        ],
    )
    def test_draws_on_input_frame(self, new_x: float) -> None:
        """Drawn or skipped, the input frame itself is returned."""
        line_zone = LineZone(Point(10, 50), Point(90, 50))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        annotated = LineZoneAnnotator().annotate(
            frame, line_zone, coord_transform=_MoveBeyondX(80, new_x)
        )

        assert annotated is frame

    def test_partially_off_screen_line_draws_visible_part(self) -> None:
        """A line mapped partly beyond the frame edge draws its visible part."""
        line_zone = LineZone(Point(10, 50), Point(190, 50))
        annotator = LineZoneAnnotator(display_in_count=False, display_out_count=False)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_ShiftTransform(-50, 0)
        )

        assert annotated[50, [0, 50, 99]].tolist() == [WHITE, WHITE, WHITE]

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        "new_x",
        [
            pytest.param(np.nan, id="nan"),
            pytest.param(np.inf, id="inf"),
            pytest.param(-np.inf, id="negative-inf"),
            pytest.param(2**20 + 1, id="just-beyond-limit"),
            pytest.param(-(2**20) - 1, id="just-beyond-negative-limit"),
        ],
    )
    def test_line_with_undrawable_endpoint_is_skipped(self, new_x: float) -> None:
        """One endpoint that is non-finite or beyond 2**20 px skips line and labels."""
        line_zone = LineZone(Point(10, 50), Point(90, 50))
        annotator = LineZoneAnnotator()
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_MoveBeyondX(80, new_x)
        )

        assert not annotated.any()

    @pytest.mark.parametrize(
        ("new_x", "column"),
        [
            pytest.param(2**20, 50, id="at-limit"),
            pytest.param(-(2**20), 2, id="at-negative-limit"),
        ],
    )
    def test_line_with_endpoint_at_drawing_limit_is_drawn(
        self, new_x: float, column: int
    ) -> None:
        """An endpoint mapped exactly to 2**20 px is still drawn, not skipped."""
        line_zone = LineZone(Point(10, 50), Point(90, 50))
        annotator = LineZoneAnnotator(display_in_count=False, display_out_count=False)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=_MoveBeyondX(80, new_x)
        )

        assert annotated[50, column].tolist() == WHITE

    @pytest.mark.parametrize(
        "coord_transform",
        [
            pytest.param(None, id="none"),
            pytest.param(_ShiftTransform(0, 0), id="identity"),
        ],
    )
    def test_unmapped_or_identity_drawing_stays_in_place(
        self, coord_transform: _ShiftTransform | None
    ) -> None:
        """No transform, or an identity one, draws the line where it was defined."""
        line_zone = LineZone(Point(10, 50), Point(90, 50))
        annotator = LineZoneAnnotator(display_in_count=False, display_out_count=False)
        frame = np.full((100, 100, 3), 128, dtype=np.uint8)

        annotated = annotator.annotate(
            frame, line_zone, coord_transform=coord_transform
        )

        assert annotated[50, 50].tolist() == WHITE
        assert annotated[50, 10].tolist() == BLACK
        assert annotated[50, 90].tolist() == BLACK
        assert annotated[10, 50].tolist() == [128, 128, 128]

    def test_rejects_transform_returning_wrong_shape(self) -> None:
        """A transform that does not return one point per input point raises."""
        line_zone = LineZone(Point(10, 50), Point(90, 50))
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="coord_transform must return"):
            LineZoneAnnotator().annotate(
                frame, line_zone, coord_transform=_WrongShapeTransform()
            )


class TestLineZoneAnnotatorsOnBgraScene:
    """Line zone annotators on transparent BGRA frames."""

    @pytest.mark.parametrize(
        "annotate",
        [
            pytest.param(
                lambda frame: LineZoneAnnotator().annotate(
                    frame, LineZone(Point(10, 60), Point(190, 60))
                ),
                id="line",
            ),
            pytest.param(
                lambda frame: LineZoneAnnotatorMulticlass(
                    text_color=Color.RED
                ).annotate(frame, [LineZone(Point(10, 60), Point(190, 60))]),
                id="multiclass-table",
            ),
        ],
    )
    def test_drawn_pixels_are_visible(
        self, annotate: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """Every pixel drawn on a transparent frame gets a non-zero alpha."""
        expected_bgr = annotate(np.zeros((120, 200, 3), dtype=np.uint8))
        drawn = np.any(expected_bgr != 0, axis=-1)

        result = annotate(np.zeros((120, 200, 4), dtype=np.uint8))

        composited = result[..., :3].astype(np.float32) * (result[..., 3:] / 255.0)
        np.testing.assert_allclose(composited, expected_bgr, atol=2)
        assert drawn.any()
        assert np.all(result[..., 3][drawn] > 0)

    @pytest.mark.skipif(
        not _cv2._IS_CV2_AVAILABLE, reason="OpenCV antialiasing required"
    )
    def test_antialiased_line_ignores_hidden_scene_color(self) -> None:
        """Antialiased line edges retain their color on a transparent scene."""
        annotator = LineZoneAnnotator(
            color=Color.RED,
            text_color=Color.RED,
            display_in_count=False,
            display_out_count=False,
        )
        scene = np.zeros((120, 200, 4), dtype=np.uint8)
        scene[..., 1] = 200

        result = annotator.annotate(scene, LineZone(Point(10, 20), Point(190, 100)))

        edge = (result[..., 3] > 0) & (result[..., 3] < 255)
        assert edge.any()
        np.testing.assert_array_equal(
            result[..., :3][edge], np.tile((0, 0, 255), (edge.sum(), 1))
        )

    def test_opaque_frame_matches_bgr_rendering(self) -> None:
        """Antialiased drawing preserves opaque alpha and BGR appearance."""
        annotator = LineZoneAnnotator(
            color=Color.RED,
            text_color=Color.RED,
            display_in_count=False,
            display_out_count=False,
        )
        bgr = np.full((120, 200, 3), 80, dtype=np.uint8)
        bgra = np.dstack((bgr.copy(), np.full((120, 200), 255, dtype=np.uint8)))
        zone = LineZone(Point(10, 20), Point(190, 100))

        expected = annotator.annotate(bgr, zone)
        result = annotator.annotate(bgra, zone)

        np.testing.assert_allclose(result[..., :3], expected, atol=2)
        assert np.all(result[..., 3] == 255)

    def test_line_and_endpoints_are_opaque(self) -> None:
        """The line and its endpoint markers are opaque on a transparent frame."""
        annotator = LineZoneAnnotator(display_in_count=False, display_out_count=False)
        frame = np.zeros((120, 200, 4), dtype=np.uint8)

        result = annotator.annotate(frame, LineZone(Point(10, 60), Point(190, 60)))

        assert result[60, 100, 3] == 255
        assert result[60, 10, 3] == 255
        assert result[0, 0, 3] == 0


@pytest.mark.parametrize("compact", [False, True])
def test_stationary_object_with_empty_mask_is_not_counted(compact: bool) -> None:
    """An object that never moves is not counted when one frame's mask is empty."""
    line_zone = LineZone(
        Point(0, 50), Point(160, 50), triggering_anchors=[Position.CENTER_OF_MASS]
    )
    xyxy = np.array([[90.0, 80.0, 110.0, 100.0]], dtype=np.float32)
    full_mask = np.zeros((1, 120, 160), dtype=bool)
    full_mask[0, 80:100, 90:110] = True
    empty_mask = np.zeros((1, 120, 160), dtype=bool)
    frames = []
    for dense_mask in (full_mask, full_mask, empty_mask, full_mask, full_mask):
        mask = (
            CompactMask.from_dense(dense_mask, xyxy, (120, 160))
            if compact
            else dense_mask
        )
        frames.append(Detections(xyxy=xyxy, mask=mask, tracker_id=np.array([7])))

    for frame in frames:
        line_zone.trigger(frame)

    assert (line_zone.in_count, line_zone.out_count) == (0, 0)


def test_cross_product_no_deprecation_warning() -> None:
    """Regression for #2384: cross_product must not fire DeprecationWarning."""
    anchors = np.array([[[5.0, 5.0]]])
    v = Vector(start=Point(0, 0), end=Point(10, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        cross_product(anchors, v)


@pytest.mark.parametrize(
    ("anchors", "vector", "expected_sign"),
    [
        pytest.param(
            np.array([[[5.0, 5.0]]]),
            Vector(Point(0, 0), Point(10, 0)),
            1,
            id="above",
        ),
        pytest.param(
            np.array([[[5.0, -5.0]]]),
            Vector(Point(0, 0), Point(10, 0)),
            -1,
            id="below",
        ),
        pytest.param(
            np.array([[[5.0, 0.0]]]),
            Vector(Point(0, 0), Point(10, 0)),
            0,
            id="on-line",
        ),
        pytest.param(
            np.array([[[3.0, 3.0]]]),
            Vector(Point(1, 1), Point(5, 1)),
            1,
            id="offset-start",
        ),
        pytest.param(
            np.array([[[250.0, 290.0]]]),
            _descending_vector(),
            1,
            id="uint16-descending-positive-side",
        ),
        pytest.param(
            np.array([[[250, 310]]], dtype=np.uint16),
            _descending_vector(),
            -1,
            id="uint16-anchor-before-line-origin",
        ),
        pytest.param(
            np.array([[[250, 310]]], dtype=np.uint64) + 2**63,
            _descending_vector(np.uint64, offset=2**63),
            -1,
            id="uint64-anchor-at-large-origin",
        ),
        pytest.param(
            np.array([[[2**53, 2**53 + 1]]], dtype=np.uint64),
            Vector(
                Point(*np.zeros(2, dtype=np.uint64)),
                Point(*np.ones(2, dtype=np.uint64)),
            ),
            1,
            id="uint64-nearly-collinear",
        ),
        pytest.param(
            np.array(
                [[[2**53, 2**53 + 1]]], dtype=np.dtype(np.uint64).newbyteorder("S")
            ),
            Vector(
                Point(*np.zeros(2, dtype=np.uint16)),
                Point(*np.ones(2, dtype=np.uint16)),
            ),
            1,
            id="uint64-anchor-with-uint16-line",
        ),
        pytest.param(
            np.array([[[0, 2**32 - 1]]], dtype=np.uint32),
            Vector(
                Point(*np.zeros(2, dtype=np.uint32)),
                Point(*np.array([2**32 - 1, 0], dtype=np.uint32)),
            ),
            1,
            id="uint32-determinant-above-int64",
        ),
    ],
)
def test_cross_product_sign(
    anchors: np.ndarray, vector: Vector, expected_sign: int
) -> None:
    """Verify cross_product returns correct sign for known anchor/vector pairs."""
    result = cross_product(anchors, vector)
    assert int(np.sign(result[0, 0])) == expected_sign


@pytest.mark.parametrize(
    ("anchors", "vector", "expected"),
    [
        pytest.param(
            np.array([[[0, 2**53 + 1]]], dtype=np.uint64),
            Vector(
                Point(np.uint64(0), np.uint64(0)),
                Point(np.uint64(1), np.uint64(0)),
            ),
            2**53 + 1,
            id="uint64-exact-value-above-float64-precision",
        ),
        pytest.param(
            np.array([[[1, 1]]], dtype=np.uint16),
            Vector(
                Point(np.uint16(0), np.uint16(0)),
                Point(np.uint64(2**63 + 1), np.uint64(2**63)),
            ),
            1,
            id="wide-unsigned-endpoint-with-narrow-origin-and-anchors",
        ),
        pytest.param(
            np.array([[[0, 2**32 - 1]]], dtype=np.uint32),
            Vector(
                Point(np.uint32(0), np.uint32(0)),
                Point(np.uint32(2**32 - 1), np.uint32(0)),
            ),
            (2**32 - 1) ** 2,
            id="uint32-product-above-int64-range",
        ),
        pytest.param(
            np.array([[[0, 2**53 + 1]]], dtype=np.uint64),
            Vector(
                Point(np.uint64(0), np.uint64(2**53)),
                Point(-1.0, np.uint64(2**53)),
            ),
            -1,
            id="float-endpoint-with-nearby-large-unsigned-anchor",
        ),
        pytest.param(
            np.array([[[1, 0]]], dtype=np.int64),
            Vector(Point(0, 10**200), Point(10**200, 10**200)),
            -(10**400),
            id="signed-determinant-above-float64-range",
        ),
    ],
)
def test_cross_product_exact_values(
    anchors: np.ndarray, vector: Vector, expected: int
) -> None:
    """Preserve exact determinants across integer coordinate ranges."""
    result = cross_product(anchors, vector)
    assert result.item() == expected


@pytest.mark.parametrize(
    ("anchor_dtype", "line_dtype", "x", "y", "expected_dtype"),
    [
        pytest.param(np.uint64, int, 3, 5, np.float64, id="small-unsigned"),
        pytest.param(np.uint64, int, 2**53, 0, np.float64, id="negative-exact-limit"),
        pytest.param(np.uint64, int, 0, 2**53, np.float64, id="positive-exact-limit"),
        pytest.param(np.uint64, int, 0, 2**54, np.float64, id="exact-large-signed"),
        pytest.param(np.uint64, int, 0, 2**63, np.float64, id="exact-large-unsigned"),
        pytest.param(np.uint64, np.uint64, 0, 2**63, np.uint64, id="unsigned-only"),
        pytest.param(
            np.uint64, int, 2**53, 2**53 + 1, np.float64, id="large-cancellation"
        ),
        pytest.param(np.uint64, int, 0, 2**53 + 1, np.int64, id="beyond-exact-limit"),
        pytest.param(np.uint32, int, 3, 5, np.int64, id="narrow-unsigned"),
        pytest.param(np.int64, int, 3, 5, np.int64, id="signed"),
        pytest.param(np.int64, np.uint64, 3, 5, np.float64, id="unsigned-line"),
        pytest.param(np.int16, np.uint64, 3, 5, np.float64, id="narrow-signed-anchor"),
    ],
)
def test_cross_product_integer_line_dtype(
    anchor_dtype: type[np.integer],
    line_dtype: type[int] | type[np.integer],
    x: int,
    y: int,
    expected_dtype: type[np.number],
) -> None:
    """Keep float promotion for unsigned anchors or endpoints when exact."""
    anchors = np.array([[[x, y]]], dtype=anchor_dtype)
    vector = Vector(
        Point(line_dtype(0), line_dtype(0)), Point(line_dtype(1), line_dtype(1))
    )

    result = cross_product(anchors, vector)

    assert result.dtype == expected_dtype
    assert result.item() == y - x


def test_cross_product_keeps_inexact_interior_determinant() -> None:
    """Exactly representable extrema do not guarantee lossless float promotion."""
    anchors = np.array([[[0, 0], [0, 2**53 + 1], [0, 2**54]]], dtype=np.uint64)
    vector = Vector(Point(0, 0), Point(1, 0))

    result = cross_product(anchors, vector)

    assert result.dtype == np.int64
    assert result.tolist() == [[0, 2**53 + 1, 2**54]]


@pytest.mark.skipif(
    np.finfo(np.longdouble).minexp >= -1100,
    reason="longdouble must represent a value below float64 range",
)
def test_cross_product_preserves_longdouble_sign() -> None:
    """Keep the side of a line with an extended-precision endpoint."""
    delta = np.ldexp(np.longdouble(1), -1100)
    vector = Vector(Point(0, 1), Point(delta, 0))
    anchors = np.array([[[0, 0]]], dtype=np.uint32)

    result = cross_product(anchors, vector)

    assert result.item() == -delta


@_requires_wide_longdouble
def test_exact_anchor_signs_preserves_anchors_beyond_float64() -> None:
    """Finite longdouble anchors beyond float64 range retain their exact sides."""
    large = np.ldexp(np.longdouble(1), np.finfo(np.float64).maxexp)
    anchors = np.array([[0, large], [0, -large], [large, 0]])

    signs = _exact_anchor_signs(anchors, Point(0, 0), Point(1, 0))

    np.testing.assert_array_equal(signs, [1.0, -1.0, 0.0])


@pytest.mark.parametrize(
    ("dtype", "exponent", "start", "end", "initial", "past"),
    [
        pytest.param(
            np.longdouble,
            np.finfo(np.longdouble).maxexp // 2 + 10,
            (0.0, 0.0),
            (1.0, 1.0),
            (0.25, 0.75),
            (4.0, 0.5),
            id="direction-exceeds-float64",
            marks=_requires_wide_longdouble,
        ),
        pytest.param(
            np.longdouble,
            np.finfo(np.longdouble).maxexp - 1,
            (-1.0, -1.0),
            (0.5, 0.5),
            (-0.75, -0.5),
            (31 / 16, -7 / 8),
            id="longdouble-projection-overflow",
            marks=_requires_wide_longdouble,
        ),
        pytest.param(
            np.float64,
            np.finfo(np.float64).maxexp - 1,
            (-1.0, -1.0),
            (0.5, 0.5),
            (-0.75, -0.5),
            (31 / 16, -7 / 8),
            id="float64-projection-overflow",
        ),
    ],
)
def test_line_zone_skips_observation_past_endpoint_near_type_limit(
    dtype: type[np.floating],
    exponent: int,
    start: tuple[float, float],
    end: tuple[float, float],
    initial: tuple[float, float],
    past: tuple[float, float],
) -> None:
    """A side change beyond an endpoint does not count, one within the segment does."""
    large = np.ldexp(dtype(1), exponent)
    zone = LineZone(
        start=Point(start[0] * large, start[1] * large),
        end=Point(end[0] * large, end[1] * large),
        triggering_anchors=[Position.TOP_LEFT],
    )
    tracker_id = np.array([1])
    first = Detections(
        xyxy=np.array([[*initial, *initial]], dtype=dtype) * large,
        tracker_id=tracker_id,
    )
    beyond = Detections(
        xyxy=np.array([[*past, *past]], dtype=dtype) * large,
        tracker_id=tracker_id,
    )
    # Swapping x and y mirrors the first anchor across the diagonal line.
    mirrored = Detections(
        xyxy=np.array([[*initial[::-1]] * 2], dtype=dtype) * large,
        tracker_id=tracker_id,
    )
    zone.trigger(first)

    crossed_beyond = zone.trigger(beyond)
    crossed_within = zone.trigger(mirrored)

    assert not np.any(crossed_beyond)
    assert np.count_nonzero(crossed_within) == 1
    assert zone.in_count + zone.out_count == 1


@pytest.mark.parametrize(
    ("end", "initial", "crossing"),
    [
        pytest.param(
            1e200,
            [2e199, 1e199, 3e199, 2e199],
            [1e199, 2e199, 2e199, 3e199],
            id="overflowing-products",
        ),
        pytest.param(
            1.6e308,
            [1e307, 0, 2e307, 1e307],
            [1.1e308, 1.2e308, 1.2e308, 1.3e308],
            id="near-float-limit",
        ),
    ],
)
def test_line_zone_large_diagonal_counts_only_changed_side(
    end: float, initial: list[float], crossing: list[float]
) -> None:
    """Only the second track crosses, even when both products overflow."""
    zone = LineZone(
        Point(0.0, 0.0), Point(end, end), triggering_anchors=[Position.TOP_LEFT]
    )
    before = Detections(xyxy=np.array([initial] * 2), tracker_id=np.array([1, 2]))
    after = Detections(
        xyxy=np.array([[2e199, 0.0, 3e199, 1e199], crossing]),
        tracker_id=np.array([1, 2]),
    )
    zone.trigger(before)

    crossed_in, crossed_out = zone.trigger(after)

    assert crossed_in.tolist() == [False, False]
    assert crossed_out.tolist() == [False, True]
    assert zone.out_count == 1


@pytest.mark.parametrize(
    "ys",
    [
        pytest.param([-10, 3], id="approach-from-above"),
        pytest.param([3, -10], id="leave-towards-above"),
    ],
)
def test_line_zone_exact_touch_near_float_limit_counts_nothing(ys: list[int]) -> None:
    """An anchor exactly on a huge line is on neither side, whatever rounds off."""
    scale = 2.0**600
    offset = 2.0**53 * scale
    # (scale, 3 * scale) lies exactly on this line, but float offsets round it away.
    zone = LineZone(
        Point(-offset, -3 * offset),
        Point(2 * scale, 6 * scale),
        triggering_anchors=[Position.TOP_LEFT],
    )

    for y in ys:
        xyxy = np.array([[scale, y * scale, 2 * scale, (y + 1) * scale]])
        zone.trigger(Detections(xyxy=xyxy, tracker_id=np.array([1])))

    assert (zone.in_count, zone.out_count) == (0, 0)


def test_line_zone_float32_endpoint_touch_counts_nothing() -> None:
    """A float32 anchor reaching the line end is on neither side of the line."""
    zone = LineZone(
        Point(np.float32(0.1), np.float32(0.2)),
        Point(np.float32(3), np.float32(4)),
        triggering_anchors=[Position.TOP_LEFT],
    )

    for x, y in [(1, 3), (3, 4), (1, 3)]:
        xyxy = np.array([[x, y, x + 1, y + 1]], dtype=np.float32)
        zone.trigger(Detections(xyxy=xyxy, tracker_id=np.array([1])))

    assert (zone.in_count, zone.out_count) == (0, 0)


@pytest.mark.parametrize("anchor_dtype", [np.float32, np.int16])
def test_cross_product_float32_endpoints_are_evaluated_in_float64(
    anchor_dtype: type[np.generic],
) -> None:
    """Float32 endpoints give float64 on every NumPy, not only on NumPy 2."""
    anchors = np.array([[[0, 1]]], dtype=anchor_dtype)
    vector = Vector(Point(np.float32(0), np.float32(0)), Point(np.float32(3e30), 0))

    result = cross_product(anchors, vector)

    assert result.dtype == np.float64
    assert result.item() == pytest.approx(float(np.float32(3e30)))


def _count_boxes_at(
    positions: list[tuple[int, int]], minimum_crossing_threshold: int = 1
) -> tuple[int, int]:
    """Count one tracked 10 px box centered at each position, on a 200 px line."""
    zone = LineZone(
        start=Point(0, 100),
        end=Point(200, 100),
        minimum_crossing_threshold=minimum_crossing_threshold,
    )
    for x, y in positions:
        box = np.array([[x - 5, y - 5, x + 5, y + 5]], dtype=float)
        zone.trigger(Detections(xyxy=box, tracker_id=np.array([1])))
    return zone.in_count, zone.out_count


class TestLineZoneAroundEndpoint:
    """A track that passes an endpoint does not cross the segment."""

    @pytest.mark.parametrize("minimum_crossing_threshold", [1, 3])
    @pytest.mark.parametrize(
        "beyond_x", [pytest.param(300, id="end"), pytest.param(-100, id="start")]
    )
    def test_walk_around_is_not_counted(
        self, beyond_x: int, minimum_crossing_threshold: int
    ) -> None:
        """Passing an endpoint to the other side counts nothing."""
        path = [(100, 150), (beyond_x, 150), (beyond_x, 50), (100, 50)]
        positions = [position for position in path for _ in range(4)]

        assert _count_boxes_at(positions, minimum_crossing_threshold) == (0, 0)

    @pytest.mark.parametrize("minimum_crossing_threshold", [1, 3])
    def test_crossing_after_walk_around_counts(
        self, minimum_crossing_threshold: int
    ) -> None:
        """The side reached around the end is where the next crossing starts."""
        path = [(100, 150), (300, 150), (300, 50), (100, 50), (100, 150)]
        positions = [position for position in path for _ in range(4)]

        assert _count_boxes_at(positions, minimum_crossing_threshold) == (0, 1)

    def test_stray_frame_past_endpoint_adds_no_count(self) -> None:
        """One frame past an endpoint on the other side leaves the side unchanged."""
        positions = [(100, 150), (300, 50), (100, 150), (100, 150)]

        assert _count_boxes_at(positions) == (0, 0)

    def test_stray_frame_past_endpoint_keeps_real_crossing(self) -> None:
        """One frame past an endpoint between both sides does not hide a crossing."""
        positions = [(100, 150), (300, 50), (100, 50)]

        assert _count_boxes_at(positions) == (1, 0)

    def test_visit_past_other_endpoint_keeps_walk_around(self) -> None:
        """Passing the far endpoint does not erase what was seen past the near one."""
        positions = [(100, 150), (300, 150), (-100, 150), (300, 50), (100, 50)]

        assert _count_boxes_at(positions, minimum_crossing_threshold=1) == (0, 0)

    def test_history_read_after_eviction_does_not_raise(self) -> None:
        """Reading the public history of an evicted track leaves counting usable."""
        zone = LineZone(Point(0, 100), Point(200, 100), max_absent_frames=1)
        seen = Detections(
            xyxy=np.array([[95.0, 145, 105, 155]]), tracker_id=np.array([1])
        )
        zone.trigger(seen)
        zone.trigger(Detections.empty())
        assert not zone.crossing_state_history[1]

        for y in (150, 50):
            box = np.array([[295, y - 5, 305, y + 5]], dtype=float)
            zone.trigger(Detections(xyxy=box, tracker_id=np.array([1])))

        assert (zone.in_count, zone.out_count) == (0, 0)

    def test_walk_around_with_huge_threshold_stays_small(self) -> None:
        """Taking over a side does not allocate memory for the whole threshold."""
        positions = [(100, 150), (300, 150), (300, 50)]

        # A list this long cannot be built at all, so a regression fails at once.
        counts = _count_boxes_at(positions, minimum_crossing_threshold=sys.maxsize - 1)

        assert counts == (0, 0)

    @pytest.mark.parametrize(
        ("start", "end", "positions", "dtype", "expected"),
        [
            pytest.param(
                Point(0, 100),
                Point(4_000_000_000, 100),
                [(100, 150), (-100, 150), (-100, 50), (100, 50)],
                np.float64,
                (0, 0),
                id="long-integer-line",
            ),
            pytest.param(
                Point(np.uint16(200), np.uint16(100)),
                Point(np.uint16(100), np.uint16(100)),
                [(150, 150), (250, 150), (250, 50), (150, 50)],
                np.float64,
                (0, 0),
                id="descending-unsigned-line",
            ),
            pytest.param(
                Point(np.uint16(100), np.uint16(100)),
                Point(np.uint16(200), np.uint16(100)),
                [(150, 150), (50, 150), (250, 50), (150, 50)],
                np.uint16,
                (1, 0),
                id="unsigned-anchors-at-opposite-endpoints",
            ),
            pytest.param(
                Point(0, 100),
                Point(np.uint64(2**53), 100),
                [(100, 150), (2**53 + 1, 150), (2**53 + 1, 50), (100, 50)],
                np.uint64,
                (0, 0),
                id="wide-unsigned-anchor-beyond-end",
            ),
            pytest.param(
                Point(0.0, 100.0),
                Point(1e200, 100.0),
                [(1e199, 150), (2e200, 150), (2e200, 50), (1e199, 50)],
                np.float64,
                (0, 0),
                id="large-finite-float-line",
            ),
            pytest.param(
                Point(0.0, 0.0),
                Point(1.6e308, 5e-16),
                [(0, -1), (0, -1), (0, 1), (0, 1)],
                np.float64,
                (0, 0),
                id="tiny-slope-before-start",
            ),
            pytest.param(
                Point(2**52 + 100, 2**52 + 100),
                Point(2**52 + 104, 2**52 + 103),
                [
                    (2**52 + 100, 2**52 + 101),
                    (2**52 + 99, 2**52 + 100),
                    (2**52 + 130, 2**52 + 69),
                    (2**52 + 101, 2**52 + 100),
                ],
                np.float64,
                (1, 0),
                id="large-offset-diagonal-opposite-endpoints",
            ),
        ],
    )
    def test_endpoint_observations_preserve_counts_across_dtypes(
        self,
        start: Point,
        end: Point,
        positions: list[tuple[float, float]],
        dtype: type[np.generic],
        expected: tuple[int, int],
    ) -> None:
        """Only observations past the same endpoint can suppress a crossing."""
        zone = LineZone(start, end, triggering_anchors=[Position.TOP_LEFT])
        initial, first_outside, second_outside, final = (
            Detections(
                xyxy=np.array([[x, y, x + 1, y + 1]], dtype=dtype),
                tracker_id=np.array([1]),
            )
            for x, y in positions
        )
        zone.trigger(initial)
        zone.trigger(first_outside)
        zone.trigger(second_outside)

        zone.trigger(final)

        assert (zone.in_count, zone.out_count) == expected

    def test_crossing_started_within_limits_still_counts(self) -> None:
        """Going round an endpoint does not discard a crossing under way."""
        around = [(300, 50), (300, 150), (300, 50)]
        positions = [(100, 150)] * 4 + [(100, 50)] + around + [(100, 50)] * 2

        assert _count_boxes_at(positions, minimum_crossing_threshold=3) == (1, 0)


@pytest.mark.parametrize(
    ("ys", "expected"),
    [
        pytest.param([99, 100, 99], (0, 0), id="touch-from-above"),
        pytest.param([101, 100, 101], (0, 0), id="touch-from-below"),
        pytest.param([99, 100, 101], (0, 1), id="pause-going-down"),
        pytest.param([101, 100, 99], (1, 0), id="pause-going-up"),
    ],
)
def test_line_zone_anchor_on_line_is_on_neither_side(
    ys: list[int], expected: tuple[int, int]
) -> None:
    """Touching the line counts nothing, and pausing on it counts one crossing."""
    zone = LineZone(
        start=Point(0, 100),
        end=Point(200, 100),
        triggering_anchors=[Position.BOTTOM_CENTER],
    )

    for y in ys:
        box = np.array([[50, y - 10, 60, y]], dtype=float)
        zone.trigger(Detections(xyxy=box, tracker_id=np.array([1])))

    assert (zone.in_count, zone.out_count) == expected


@pytest.mark.parametrize(
    ("y", "expected_out"),
    [
        pytest.param(2**32, 1, id="signed-determinant-overflow"),
        pytest.param(0, 0, id="true-zero"),
    ],
)
def test_line_zone_distinguishes_large_signed_offset_from_touch(
    y: int, expected_out: int
) -> None:
    """A signed anchor determinant that wraps to zero still has a side."""
    zone = LineZone(
        Point(0, 0), Point(2**32, 0), triggering_anchors=[Position.TOP_LEFT]
    )
    before = Detections(
        xyxy=np.array([[1, -1, 2, 0]], dtype=np.int64), tracker_id=np.array([1])
    )
    after = Detections(
        xyxy=np.array([[1, y, 2, y + 1]], dtype=np.int64), tracker_id=np.array([1])
    )
    zone.trigger(before)

    _, crossed_out = zone.trigger(after)

    assert crossed_out.tolist() == [bool(expected_out)]
    assert zone.out_count == expected_out
