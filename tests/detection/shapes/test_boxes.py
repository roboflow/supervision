from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from supervision.detection.core import Detections
from supervision.detection.overlap.iou import box_iou_batch
from supervision.detection.shapes.boxes import (
    _box_midpoint as box_midpoint,
)
from supervision.detection.shapes.boxes import (
    _oriented_box_anchors as oriented_box_anchors,
)
from supervision.detection.shapes.boxes import (
    clip_boxes,
    denormalize_boxes,
    move_boxes,
    move_oriented_boxes,
    obb_polygon_area,
    pad_boxes,
    scale_boxes,
    spread_out_boxes,
    xyxyxyxy_to_xyxy,
)
from supervision.geometry.core import Position

_ALL_ANCHORS = [
    Position.CENTER,
    Position.CENTER_LEFT,
    Position.CENTER_RIGHT,
    Position.TOP_CENTER,
    Position.BOTTOM_CENTER,
    Position.TOP_LEFT,
    Position.TOP_RIGHT,
    Position.BOTTOM_LEFT,
    Position.BOTTOM_RIGHT,
]

_requires_precise_longdouble = pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble has no extra precision beyond float64",
)


def _rotate(corners: np.ndarray, angle_deg: float, about: np.ndarray) -> np.ndarray:
    """Rotate points counterclockwise by ``angle_deg`` around ``about``."""
    angle = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated: np.ndarray = (corners - about) @ rot.T + about
    return rotated


@pytest.mark.parametrize(
    ("xyxy", "resolution_wh", "expected_result"),
    [
        (
            np.empty(shape=(0, 4)),
            (1280, 720),
            np.empty(shape=(0, 4)),
        ),
        (
            np.array([[1.0, 1.0, 1279.0, 719.0]]),
            (1280, 720),
            np.array([[1.0, 1.0, 1279.0, 719.0]]),
        ),
        (
            np.array([[-1.0, 1.0, 1279.0, 719.0]]),
            (1280, 720),
            np.array([[0.0, 1.0, 1279.0, 719.0]]),
        ),
        (
            np.array([[1.0, -1.0, 1279.0, 719.0]]),
            (1280, 720),
            np.array([[1.0, 0.0, 1279.0, 719.0]]),
        ),
        (
            np.array([[1.0, 1.0, 1281.0, 719.0]]),
            (1280, 720),
            np.array([[1.0, 1.0, 1280.0, 719.0]]),
        ),
        (
            np.array([[1.0, 1.0, 1279.0, 721.0]]),
            (1280, 720),
            np.array([[1.0, 1.0, 1279.0, 720.0]]),
        ),
    ],
)
def test_clip_boxes(
    xyxy: np.ndarray,
    resolution_wh: tuple[int, int],
    expected_result: np.ndarray,
) -> None:
    result = clip_boxes(xyxy=xyxy, resolution_wh=resolution_wh)
    assert np.array_equal(result, expected_result)


@pytest.mark.parametrize(
    ("xyxy", "offset", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 4)),
            np.array([0, 0]),
            np.empty(shape=(0, 4)),
            DoesNotRaise(),
        ),  # empty xyxy array
        (
            np.array([[0, 0, 10, 10]]),
            np.array([0, 0]),
            np.array([[0, 0, 10, 10]]),
            DoesNotRaise(),
        ),  # single box with zero offset
        (
            np.array([[0, 0, 10, 10]]),
            np.array([10, 10]),
            np.array([[10, 10, 20, 20]]),
            DoesNotRaise(),
        ),  # single box with non-zero offset
        (
            np.array([[0, 0, 10, 10], [0, 0, 10, 10]]),
            np.array([10, 10]),
            np.array([[10, 10, 20, 20], [10, 10, 20, 20]]),
            DoesNotRaise(),
        ),  # two boxes with non-zero offset
        (
            np.array([[0, 0, 10, 10], [0, 0, 10, 10]]),
            np.array([-10, -10]),
            np.array([[-10, -10, 0, 0], [-10, -10, 0, 0]]),
            DoesNotRaise(),
        ),  # two boxes with negative offset
    ],
)
def test_move_boxes(
    xyxy: np.ndarray,
    offset: np.ndarray,
    expected_result: np.ndarray,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = move_boxes(xyxy=xyxy, offset=offset)
        assert np.array_equal(result, expected_result)


class TestMoveBoxesIntegerCoordinates:
    """Integer translations preserve coordinates beyond the input dtype bounds."""

    @pytest.mark.parametrize(
        ("dtype", "xyxy", "offset", "offset_dtype", "expected"),
        [
            pytest.param(
                np.uint8,
                [[250, 0, 255, 10]],
                [10, 0],
                np.uint8,
                [[260, 0, 265, 10]],
                id="uint8-positive-overflow",
            ),
            pytest.param(
                np.int8,
                [[-120, 0, -100, 10]],
                [-10, 0],
                np.int8,
                [[-130, 0, -110, 10]],
                id="int8-negative-underflow",
            ),
            pytest.param(
                np.uint64,
                [[2**63, 0, 2**63 + 2, 10]],
                [-(2**63), 0],
                np.int64,
                [[0, 0, 2, 10]],
                id="uint64-signed-cancellation",
            ),
        ],
    )
    def test_move_boxes_promotes_integer_coordinates(
        self,
        dtype: type[np.integer],
        xyxy: list[list[int]],
        offset: list[int],
        offset_dtype: type[np.integer],
        expected: list[list[int]],
    ) -> None:
        """Translations do not wrap signed or unsigned integer coordinates."""
        boxes = np.array(xyxy, dtype=dtype)
        displacement = np.array(offset, dtype=offset_dtype)

        result = move_boxes(xyxy=boxes, offset=displacement)

        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, np.array(expected, dtype=np.int64))

    @pytest.mark.parametrize(
        ("corners_data", "expected_data"),
        [
            pytest.param(
                [[[250, 0], [255, 0], [255, 10], [250, 10]]],
                [[[260, 0], [265, 0], [265, 10], [260, 10]]],
                id="corners-4x2",
            ),
            pytest.param(
                [[250, 0, 255, 0, 255, 10, 250, 10]],
                [[260, 0, 265, 0, 265, 10, 260, 10]],
                id="flat-8",
            ),
        ],
    )
    def test_move_oriented_boxes_promotes_integer_coordinates(
        self,
        corners_data: list[list[int]] | list[list[list[int]]],
        expected_data: list[list[int]] | list[list[list[int]]],
    ) -> None:
        """Oriented-box translations preserve shape and avoid overflow."""
        corners = np.array(corners_data, dtype=np.uint8)
        offset = np.array([10, 0], dtype=np.uint8)

        result = move_oriented_boxes(xyxyxyxy=corners, offset=offset)

        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, np.array(expected_data, dtype=np.int64))

    def test_move_oriented_boxes_preserves_empty_flat_shape(self) -> None:
        """Empty (0, 8) float32 boxes plus int32 offsets yield (0, 8) float64."""
        corners = np.empty((0, 8), dtype=np.float32)

        result = move_oriented_boxes(
            xyxyxyxy=corners, offset=np.array([5, 5], dtype=np.int32)
        )

        assert result.shape == (0, 8)
        assert result.dtype == np.float64

    def test_move_boxes_uses_float_when_result_exceeds_int64(self) -> None:
        """Translations beyond int64 use float64 after exact integer addition."""
        maximum = np.iinfo(np.int64).max
        boxes = np.array([[maximum, 0, maximum, 10]], dtype=np.int64)

        result = move_boxes(xyxy=boxes, offset=np.array([1, 0], dtype=np.int64))

        assert result.dtype == np.float64
        np.testing.assert_array_equal(
            result, np.array([[float(2**63), 0, float(2**63), 10]], dtype=np.float64)
        )


@pytest.mark.parametrize(
    ("xyxy", "factor", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 4)),
            2.0,
            np.empty(shape=(0, 4)),
            DoesNotRaise(),
        ),  # empty xyxy array
        (
            np.array([[0, 0, 10, 10]]),
            1.0,
            np.array([[0, 0, 10, 10]]),
            DoesNotRaise(),
        ),  # single box with factor equal to 1.0
        (
            np.array([[0, 0, 10, 10]]),
            2.0,
            np.array([[-5, -5, 15, 15]]),
            DoesNotRaise(),
        ),  # single box with factor equal to 2.0
        (
            np.array([[0, 0, 10, 10]]),
            0.5,
            np.array([[2.5, 2.5, 7.5, 7.5]]),
            DoesNotRaise(),
        ),  # single box with factor equal to 0.5
        (
            np.array([[0, 0, 10, 10], [10, 10, 30, 30]]),
            2.0,
            np.array([[-5, -5, 15, 15], [0, 0, 40, 40]]),
            DoesNotRaise(),
        ),  # two boxes with factor equal to 2.0
    ],
)
def test_scale_boxes(
    xyxy: np.ndarray,
    factor: float,
    expected_result: np.ndarray,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = scale_boxes(xyxy=xyxy, factor=factor)
        assert np.array_equal(result, expected_result)


@pytest.mark.parametrize(
    ("xyxy", "factor", "expected_result"),
    [
        pytest.param(
            np.array(
                [[1_500_000_000, 1_500_000_000, 1_600_000_000, 1_600_000_000]],
                dtype=np.int32,
            ),
            1.0,
            np.array(
                [[1_500_000_000.0, 1_500_000_000.0, 1_600_000_000.0, 1_600_000_000.0]]
            ),
            id="int32-large-coords",
        ),
        pytest.param(
            np.array([[20000, 20000, 25000, 25000]], dtype=np.int16),
            1.0,
            np.array([[20000.0, 20000.0, 25000.0, 25000.0]]),
            id="int16-near-dtype-max",
        ),
        pytest.param(
            np.array([[40000, 40000, 50000, 50000]], dtype=np.uint16),
            1.0,
            np.array([[40000.0, 40000.0, 50000.0, 50000.0]]),
            id="uint16-near-dtype-max",
        ),
        pytest.param(
            np.array(
                [[2_500_000_000, 2_500_000_000, 2_600_000_000, 2_600_000_000]],
                dtype=np.uint32,
            ),
            1.0,
            np.array(
                [[2_500_000_000.0, 2_500_000_000.0, 2_600_000_000.0, 2_600_000_000.0]]
            ),
            id="uint32-large-coords",
        ),
        pytest.param(
            np.array(
                [[1_000_000_000, 1_000_000_000, 1_200_000_000, 1_200_000_000]],
                dtype=np.int32,
            ),
            2.0,
            np.array(
                [[900_000_000.0, 900_000_000.0, 1_300_000_000.0, 1_300_000_000.0]]
            ),
            id="int32-scaled-factor-2",
        ),
    ],
)
def test_scale_boxes_does_not_overflow_integer_dtypes(
    xyxy: np.ndarray,
    factor: float,
    expected_result: np.ndarray,
) -> None:
    """Integer boxes scale without coordinate overflow or wrap-around."""
    result = scale_boxes(xyxy=xyxy, factor=factor)

    assert result.dtype == np.float64
    np.testing.assert_allclose(result, expected_result)


@pytest.mark.skipif(
    np.lib.NumpyVersion(np.__version__) < "1.24.0",
    reason="NumPy before 1.24 does not signal overflow in casts.",
)
def test_scale_boxes_keeps_caller_overflow_policy() -> None:
    """A caller who asked NumPy to raise on overflow still sees the error."""
    xyxy = np.array([[0, 0, 60000, 60000]], dtype=np.float16)

    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        scale_boxes(xyxy=xyxy, factor=10.0)


@pytest.mark.parametrize(
    "xyxy",
    [
        pytest.param(
            np.array([[2**53, 0, 2**53 + 1, 1]], dtype=np.int64),
            id="int64-above-float64-exact-integer-limit",
        ),
        pytest.param(
            np.array([[2**53, 0, 2**53 + 1, 1]], dtype=np.uint64),
            id="uint64-above-float64-exact-integer-limit",
        ),
    ],
)
def test_scale_boxes_rounds_final_64_bit_integer_coordinates(
    xyxy: np.ndarray,
) -> None:
    """Rounds exact 64-bit scaled corners only after their final calculation."""
    result = scale_boxes(xyxy=xyxy, factor=2.0)

    expected_result = np.array([[2**53, -0.5, 2**53 + 2, 1.5]], dtype=np.float64)
    np.testing.assert_array_equal(result, expected_result)


@pytest.mark.parametrize(
    ("xyxy", "factor", "expected_dtype"),
    [
        pytest.param(
            np.array([[10.0, 10.0, 20.0, 20.0]], dtype=np.float32),
            1.5,
            np.float32,
            id="preserves-float32",
        ),
        pytest.param(
            np.array([[10.0, 10.0, 20.0, 20.0]], dtype=np.float64),
            1.5,
            np.float64,
            id="preserves-float64",
        ),
        pytest.param(
            np.array([[10, 10, 20, 20]], dtype=np.int32),
            1.5,
            np.float64,
            id="promotes-int32-to-float64",
        ),
        pytest.param(
            np.array([[10, 10, 20, 20]], dtype=np.uint16),
            1.5,
            np.float64,
            id="promotes-uint16-to-float64",
        ),
    ],
)
def test_scale_boxes_returns_expected_dtype(
    xyxy: np.ndarray,
    factor: float,
    expected_dtype: type,
) -> None:
    """Preserves floating precision and promotes integer dtypes to float64."""
    result = scale_boxes(xyxy=xyxy, factor=factor)

    assert result.dtype == expected_dtype


def test_large_float16_boxes_keep_finite_midpoints() -> None:
    """A representable midpoint never overflows the sum of its two corners.

    Averaging corners through their sum overflows `float16` for a finite box at
    `32000`-`64000`: `scale_boxes(factor=1.0)` returned `inf` corners and
    `Position.CENTER` returned an `inf` anchor.
    """
    xyxy = np.array([[32000, 0, 64000, 10]], dtype=np.float16)

    np.testing.assert_array_equal(scale_boxes(xyxy=xyxy, factor=1.0), xyxy)
    np.testing.assert_array_equal(
        box_midpoint(xyxy[:, 0], xyxy[:, 2]),
        np.array([48000], dtype=np.float16),
    )
    assert np.isfinite(spread_out_boxes(xyxy=np.tile(xyxy, (2, 1)))).all()


def test_subnormal_float16_boxes_keep_exact_midpoints() -> None:
    """A midpoint keeps its exact value when the result is subnormal.

    `s = 2**-24` is the smallest positive `float16`; halving before adding rounds
    `s` to zero and `5*s` to `2*s`, moving the midpoint from `3*s` to `2*s` and
    shifting a box that `scale_boxes(factor=1.0)` must leave untouched.
    """
    s = np.float16(2.0**-24)
    xyxy = np.array([[s, 0, np.float16(5) * s, 1]], dtype=np.float16)

    np.testing.assert_array_equal(
        box_midpoint(xyxy[:, 0], xyxy[:, 2]),
        np.array([np.float16(3) * s], dtype=np.float16),
    )
    np.testing.assert_array_equal(scale_boxes(xyxy=xyxy, factor=1.0), xyxy)


@pytest.mark.parametrize(
    ("xyxy", "resolution_wh", "normalization_factor", "expected_result", "exception"),
    [
        (
            np.empty(shape=(0, 4)),
            (1280, 720),
            1.0,
            np.empty(shape=(0, 4)),
            DoesNotRaise(),
        ),  # empty array
        (
            np.array([[0.1, 0.2, 0.5, 0.6]]),
            (1280, 720),
            1.0,
            np.array([[128.0, 144.0, 640.0, 432.0]]),
            DoesNotRaise(),
        ),  # single box with default normalization
        (
            np.array([[0.1, 0.2, 0.5, 0.6], [0.3, 0.4, 0.7, 0.8]]),
            (1280, 720),
            1.0,
            np.array([[128.0, 144.0, 640.0, 432.0], [384.0, 288.0, 896.0, 576.0]]),
            DoesNotRaise(),
        ),  # two boxes with default normalization
        (
            np.array(
                [[0.1, 0.2, 0.5, 0.6], [0.3, 0.4, 0.7, 0.8], [0.2, 0.1, 0.6, 0.5]]
            ),
            (1280, 720),
            1.0,
            np.array(
                [
                    [128.0, 144.0, 640.0, 432.0],
                    [384.0, 288.0, 896.0, 576.0],
                    [256.0, 72.0, 768.0, 360.0],
                ]
            ),
            DoesNotRaise(),
        ),  # three boxes - regression test for issue #1959
        (
            np.array([[10.0, 20.0, 50.0, 60.0]]),
            (100, 200),
            100.0,
            np.array([[10.0, 40.0, 50.0, 120.0]]),
            DoesNotRaise(),
        ),  # single box with custom normalization factor
        (
            np.array([[10.0, 20.0, 50.0, 60.0], [30.0, 40.0, 70.0, 80.0]]),
            (100, 200),
            100.0,
            np.array([[10.0, 40.0, 50.0, 120.0], [30.0, 80.0, 70.0, 160.0]]),
            DoesNotRaise(),
        ),  # two boxes with custom normalization factor
        (
            np.array([[0.0, 0.0, 1.0, 1.0]]),
            (1920, 1080),
            1.0,
            np.array([[0.0, 0.0, 1920.0, 1080.0]]),
            DoesNotRaise(),
        ),  # full frame box
        (
            np.array([[0.5, 0.5, 0.5, 0.5]]),
            (640, 480),
            1.0,
            np.array([[320.0, 240.0, 320.0, 240.0]]),
            DoesNotRaise(),
        ),  # zero-area box (point)
        (
            np.array([[101, 201, 301, 401]]),
            (1280, 720),
            1000.0,
            np.array([[129.28, 144.72, 385.28, 288.72]]),
            DoesNotRaise(),
        ),  # integer input must not truncate fractional pixel coordinates
    ],
)
def test_denormalize_boxes(
    xyxy: np.ndarray,
    resolution_wh: tuple[int, int],
    normalization_factor: float,
    expected_result: np.ndarray,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = denormalize_boxes(
            xyxy=xyxy,
            resolution_wh=resolution_wh,
            normalization_factor=normalization_factor,
        )
        assert np.allclose(result, expected_result)


@pytest.mark.parametrize(
    (
        "xyxy",
        "resolution_wh",
        "normalization_factor",
        "expected_result",
    ),
    [
        pytest.param(
            np.array([[0.1, 0.1, 0.5, 0.5]], dtype=np.float16),
            (70000, 480),
            1.0,
            np.array([[6998.291015625, 47.98828125, 35000.0, 240.0]], dtype=np.float32),
            id="promotes-float16-for-wide-image",
        ),
        pytest.param(
            np.array([[0, 0, 500, 500]], dtype=np.float16),
            (1004, 480),
            1000.0,
            np.array([[0.0, 0.0, 502.0, 240.0]], dtype=np.float32),
            id="float16-keeps-exact-pixel-with-normalization-factor",
        ),
        pytest.param(
            np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float16),
            (640, 480),
            1.0,
            np.array([[0.0, 0.0, 640.0, 480.0]], dtype=np.float32),
            id="float16-returns-float32-for-ordinary-image",
        ),
        pytest.param(
            np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float32),
            (1280, 720),
            1.0,
            np.array([[128.0, 144.0, 640.0, 432.0]], dtype=np.float32),
            id="preserves-float32",
        ),
        pytest.param(
            np.array([[0.1, 0.2, 0.5, 0.6]], dtype=np.float64),
            (1280, 720),
            1.0,
            np.array([[128.0, 144.0, 640.0, 432.0]], dtype=np.float64),
            id="preserves-float64",
        ),
        pytest.param(
            np.array([[101, 201, 301, 401]]),
            (1280, 720),
            1000.0,
            np.array([[129.28, 144.72, 385.28, 288.72]], dtype=np.float64),
            id="promotes-integer-to-float64",
        ),
    ],
)
def test_denormalize_boxes_returns_expected_dtype(
    xyxy: npt.NDArray[np.number],
    resolution_wh: tuple[int, int],
    normalization_factor: float,
    expected_result: npt.NDArray[np.floating],
) -> None:
    """Return scaled coordinates in the required dtype for each input type."""
    result = denormalize_boxes(
        xyxy=xyxy,
        resolution_wh=resolution_wh,
        normalization_factor=normalization_factor,
    )

    assert result.dtype == expected_result.dtype
    np.testing.assert_allclose(result, expected_result, rtol=1e-6)


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        pytest.param(
            np.array([[[0, 0], [10, 0], [10, 5], [0, 5]]], dtype=np.float32),
            np.array([[0, 0, 10, 5]], dtype=np.float32),
            id="single-axis-aligned",
        ),
        pytest.param(
            np.array(
                [
                    [[0, 0], [10, 0], [10, 5], [0, 5]],
                    [[5, 5], [15, 5], [15, 10], [5, 10]],
                ],
                dtype=np.float32,
            ),
            np.array([[0, 0, 10, 5], [5, 5, 15, 10]], dtype=np.float32),
            id="batch-axis-aligned",
        ),
        pytest.param(
            np.array([[[5, 0], [10, 5], [5, 10], [0, 5]]], dtype=np.float32),
            np.array([[0, 0, 10, 10]], dtype=np.float32),
            id="rotated-diamond",
        ),
        pytest.param(
            np.empty((0, 4, 2), dtype=np.float32),
            np.empty((0, 4), dtype=np.float32),
            id="empty-input",
        ),
    ],
)
def test_xyxyxyxy_to_xyxy(corners: np.ndarray, expected: np.ndarray) -> None:
    """Converts OBB corners to axis-aligned bounding boxes."""
    result = xyxyxyxy_to_xyxy(corners)
    assert np.allclose(result, expected, atol=1e-5)


@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        pytest.param(Position.CENTER, [5.0, 2.0], id="center"),
        pytest.param(Position.CENTER_LEFT, [0.0, 2.0], id="center-left"),
        pytest.param(Position.CENTER_RIGHT, [10.0, 2.0], id="center-right"),
        pytest.param(Position.TOP_CENTER, [5.0, 0.0], id="top-center"),
        pytest.param(Position.BOTTOM_CENTER, [5.0, 4.0], id="bottom-center"),
        pytest.param(Position.TOP_LEFT, [0.0, 0.0], id="top-left"),
        pytest.param(Position.TOP_RIGHT, [10.0, 0.0], id="top-right"),
        pytest.param(Position.BOTTOM_LEFT, [0.0, 4.0], id="bottom-left"),
        pytest.param(Position.BOTTOM_RIGHT, [10.0, 4.0], id="bottom-right"),
    ],
)
def test_oriented_box_anchors_axis_aligned_matches_envelope(
    anchor: Position, expected: list[float]
) -> None:
    """On an axis-aligned box the anchor equals the plain envelope anchor."""
    corners = np.array([[[0, 0], [10, 0], [10, 4], [0, 4]]], dtype=np.float32)
    result = oriented_box_anchors(corners, anchor)
    assert np.allclose(result, [expected])


@pytest.mark.parametrize(
    "anchor",
    [pytest.param(anchor, id=anchor.value.lower()) for anchor in _ALL_ANCHORS],
)
def test_oriented_box_anchors_are_rotation_covariant(anchor: Position) -> None:
    """Rotating the box rotates each anchor by the same angle about the center."""
    base = np.array([[[0, 0], [10, 0], [10, 4], [0, 4]]], dtype=np.float64)
    center = np.array([5.0, 2.0])
    rotated = _rotate(base[0], 30, center)[np.newaxis]

    expected = _rotate(oriented_box_anchors(base, anchor)[0], 30, center)
    result = oriented_box_anchors(rotated, anchor)[0]

    assert np.allclose(result, expected)


def test_oriented_box_anchors_are_points_of_rotated_rectangle() -> None:
    """Each anchor of a rotated box is one of its corners, side midpoints or center."""
    base = np.array([[0, 0], [10, 0], [10, 4], [0, 4]], dtype=np.float64)
    corners = _rotate(base, 30, np.array([5.0, 2.0]))
    rectangle_points = np.vstack(
        [corners, (corners + np.roll(corners, -1, axis=0)) / 2, corners.mean(axis=0)]
    )

    anchors = np.array(
        [oriented_box_anchors(corners[np.newaxis], a)[0] for a in _ALL_ANCHORS]
    )

    distances = np.linalg.norm(rectangle_points[None] - anchors[:, None], axis=2)
    assert np.all(distances.min(axis=1) < 1e-6)


def test_oriented_box_anchors_empty_returns_expected_shape() -> None:
    """An empty batch yields an empty `(0, 2)` array."""
    result = oriented_box_anchors(np.empty((0, 4, 2)), Position.BOTTOM_CENTER)
    assert result.shape == (0, 2)


@pytest.mark.parametrize(
    "corners",
    [
        pytest.param(np.zeros((4, 2)), id="missing-batch-axis"),
        pytest.param(np.zeros((1, 4)), id="not-corner-pairs"),
        pytest.param(np.zeros((1, 3, 2)), id="wrong-corner-count"),
    ],
)
def test_oriented_box_anchors_bad_shape_raises(corners: np.ndarray) -> None:
    """A batch that is not `(N, 4, 2)` is rejected."""
    with pytest.raises(ValueError, match="must have shape"):
        oriented_box_anchors(corners, Position.CENTER)


def test_oriented_box_anchors_center_of_mass_unsupported() -> None:
    """`CENTER_OF_MASS` is a mask anchor and has no box definition."""
    with pytest.raises(ValueError, match="not supported"):
        oriented_box_anchors(np.zeros((1, 4, 2)), Position.CENTER_OF_MASS)


@pytest.mark.parametrize(
    "anchor",
    [pytest.param(anchor, id=anchor.value.lower()) for anchor in _ALL_ANCHORS],
)
def test_oriented_box_anchors_at_90_degrees_on_box(anchor: Position) -> None:
    """All anchors of a 90-deg-rotated box lie on the box (exercises is_width=False)."""
    base = np.array([[0, 0], [10, 0], [10, 4], [0, 4]], dtype=np.float64)
    center = np.array([5.0, 2.0])
    corners = _rotate(base, 90, center)[np.newaxis]

    result = oriented_box_anchors(corners, anchor)[0]

    rectangle_points = np.vstack(
        [corners[0], (corners[0] + np.roll(corners[0], -1, axis=0)) / 2, center]
    )
    distances = np.linalg.norm(rectangle_points - result, axis=1)
    assert distances.min() < 1e-6


@pytest.mark.parametrize("shift", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        pytest.param(Position.TOP_LEFT, [10, 10], id="top-left"),
        pytest.param(Position.TOP_CENTER, [60, 10], id="top-center"),
        pytest.param(Position.TOP_RIGHT, [110, 10], id="top-right"),
        pytest.param(Position.CENTER_LEFT, [20, 30], id="center-left"),
        pytest.param(Position.CENTER, [60, 30], id="center"),
        pytest.param(Position.CENTER_RIGHT, [100, 30], id="center-right"),
        pytest.param(Position.BOTTOM_LEFT, [30, 50], id="bottom-left"),
        pytest.param(Position.BOTTOM_CENTER, [60, 50], id="bottom-center"),
        pytest.param(Position.BOTTOM_RIGHT, [90, 50], id="bottom-right"),
    ],
)
def test_oriented_box_anchors_trapezoid_all_permutations(
    shift: int, reverse: bool, anchor: Position, expected: list[int]
) -> None:
    """Map trapezoid anchors to their vertices, edge midpoints, or center."""
    base = np.array([[10, 10], [110, 10], [90, 50], [30, 50]], dtype=np.float64)
    quad = np.roll(base[::-1] if reverse else base, shift, axis=0)[np.newaxis]

    actual = oriented_box_anchors(quad, anchor)

    np.testing.assert_array_equal(actual, [expected])


@pytest.mark.parametrize(
    "dtype",
    [
        "int64",
        "uint64",
        pytest.param("longdouble", marks=_requires_precise_longdouble),
        pytest.param(
            np.dtype(np.longdouble).newbyteorder("S"),
            id="byte-swapped-longdouble",
            marks=_requires_precise_longdouble,
        ),
    ],
)
@pytest.mark.parametrize("shift", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("anchor", "expected"),
    [
        pytest.param(Position.TOP_LEFT, [2**53, 0], id="top-left"),
        pytest.param(Position.TOP_CENTER, [2**53, 0], id="top-center"),
        pytest.param(Position.CENTER_LEFT, [2**53, 5], id="center-left"),
        pytest.param(Position.CENTER_RIGHT, [2**53, 5], id="center-right"),
        pytest.param(Position.BOTTOM_CENTER, [2**53, 10], id="bottom-center"),
        pytest.param(Position.BOTTOM_RIGHT, [2**53, 10], id="bottom-right"),
    ],
)
def test_oriented_box_anchors_separate_adjacent_large_coordinates(
    dtype: npt.DTypeLike,
    shift: int,
    reverse: bool,
    anchor: Position,
    expected: list[int],
) -> None:
    """A one-pixel-wide box keeps its sides where float64 merges its x coordinates."""
    base = np.array(
        [[2**53, 0], [2**53 + 1, 0], [2**53 + 1, 10], [2**53, 10]], dtype=dtype
    )
    quad = np.roll(base[::-1] if reverse else base, shift, axis=0)[np.newaxis]

    actual = oriented_box_anchors(quad, anchor)

    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, [expected])


@pytest.mark.parametrize(
    "anchor", [pytest.param(anchor, id=anchor.value.lower()) for anchor in _ALL_ANCHORS]
)
def test_oriented_box_anchors_unequal_bases_invariance(anchor: Position) -> None:
    """Anchors agree across valid orders for a trapezoid with unequal bases."""
    base = np.array([[0, 0], [120, 0], [75, 40], [45, 40]], dtype=np.float64)
    batch = np.stack(
        [
            np.roll(base[::-1] if rev else base, shift, axis=0)
            for rev in (False, True)
            for shift in range(4)
        ]
    )

    actual = oriented_box_anchors(batch, anchor)

    np.testing.assert_array_equal(actual, np.broadcast_to(actual[0], actual.shape))


@pytest.mark.parametrize("dtype", [np.float64, np.longdouble])
@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        pytest.param(
            [[-2, 0], [0, -1], [2, 0], [0, 2]], [1, -0.5], id="projection-tie"
        ),
        pytest.param(
            [[0, 0], [4, 4], [7, 4], [1, 0]], [2, 2], id="zero-height-projection"
        ),
        pytest.param(
            [[0, 0], [4, 4], [7, 4], [1, -(2**-54)]],
            [4, 2],
            id="tiny-height-projection",
        ),
        pytest.param(
            [[30, 10], [50, 30], [30, 50], [10, 30]], [40, 20], id="documented-diamond"
        ),
        pytest.param(
            [[0, 0], [2**-54, 0], [4, 4], [0, 2**-54]],
            [2**-55, 0],
            id="rounded-vector-tie",
        ),
    ],
)
def test_oriented_box_top_center_is_invariant_at_axis_ties(
    corners: list[list[float]],
    expected: list[float],
    dtype: type[np.floating],
) -> None:
    """Select the same physical edge across all eight valid corner orders."""
    base = np.asarray(corners, dtype=dtype)
    batch = np.stack(
        [
            np.roll(base[::-1] if rev else base, shift, axis=0)
            for rev in (False, True)
            for shift in range(4)
        ]
    )

    actual = oriented_box_anchors(batch, Position.TOP_CENTER)

    assert actual.shape == (8, 2)
    np.testing.assert_array_equal(actual, np.broadcast_to(expected, (8, 2)))


def test_oriented_box_axes_avoid_intermediate_overflow() -> None:
    """Compare finite axis projections even when adding full edges would overflow."""
    scale = float.fromhex("0x1p+1023")
    corners = scale * np.array(
        [[[-1.25, 0.25], [-0.25, 1.25], [1.25, -0.25], [0.25, -1.25]]]
    )

    with np.errstate(over="raise"):
        actual = oriented_box_anchors(corners, Position.TOP_CENTER)

    np.testing.assert_array_equal(actual, [[-0.5 * scale, -0.5 * scale]])


@pytest.mark.parametrize(
    ("anchor", "expected_y_units"),
    [
        pytest.param(Position.TOP_CENTER, 1, id="edge"),
        pytest.param(Position.CENTER, 2, id="center"),
    ],
)
def test_oriented_box_anchors_preserve_subnormal_midpoints(
    anchor: Position, expected_y_units: int
) -> None:
    """Keep midpoint coordinates inside an axis-aligned subnormal rectangle."""
    step = np.nextafter(0.0, 1.0)
    corners = np.array([[[0, step], [2, step], [2, 2 * step], [0, 2 * step]]])

    actual = oriented_box_anchors(corners, anchor)

    np.testing.assert_array_equal(actual, [[1.0, expected_y_units * step]])


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        pytest.param(
            [[-(2**56), 0], [2**56, 0], [4, 2], [0, 2]], [1, 1], id="mixed-magnitude"
        ),
        pytest.param(
            [[0, 0], [2, 0], [2, 5e-324], [0, 25e-324]], [1, 10e-324], id="subnormal"
        ),
        pytest.param(
            [[-(2**56), 0], [2**55, 0], [2**54 + 4, 2], [2**54, 2]],
            [1, 1],
            id="rounded-pair-sums-cancel",
        ),
        pytest.param(
            [
                [2.0**1023, 0],
                [1.5 * 2.0**1023, 0],
                [1.5 * 2.0**1023, 2],
                [2.0**1023, 2],
            ],
            [1.25 * 2.0**1023, 1],
            id="overflowing-sum",
        ),
        pytest.param(
            [[0, 0], [np.inf, 0], [np.inf, 2], [0, 2]], [np.inf, 1], id="infinite-edge"
        ),
    ],
)
def test_oriented_box_center_averages_before_rounding(
    corners: list[list[float]], expected: list[float]
) -> None:
    """Retain the center of convex quadrilaterals with uneven coordinate scales."""
    base = np.asarray(corners, dtype=np.float64)
    batch = np.stack([np.roll(base, shift, axis=0) for shift in range(4)])

    actual = oriented_box_anchors(batch, Position.CENTER)

    np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))


# ---------------------------------------------------------------------------
# pad_boxes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("xyxy", "px", "py", "expected"),
    [
        pytest.param(
            np.array([[10, 20, 30, 40]]),
            5,
            None,
            np.array([[5, 15, 35, 45]]),
            id="single-box-uniform",
        ),
        pytest.param(
            np.array([[10, 20, 30, 40]]),
            5,
            10,
            np.array([[5, 10, 35, 50]]),
            id="single-box-asymmetric",
        ),
        pytest.param(
            np.array([[10, 20, 30, 40], [15, 25, 35, 45]]),
            5,
            10,
            np.array([[5, 10, 35, 50], [10, 15, 40, 55]]),
            id="two-boxes",
        ),
        pytest.param(
            np.empty((0, 4), dtype=np.float32),
            5,
            None,
            np.empty((0, 4), dtype=np.float32),
            id="empty",
        ),
    ],
)
def test_pad_boxes(
    xyxy: np.ndarray,
    px: int,
    py: int | None,
    expected: np.ndarray,
) -> None:
    """pad_boxes expands each box by px horizontally and py (or px) vertically."""
    result = pad_boxes(xyxy=xyxy, px=px, py=py)
    np.testing.assert_array_equal(result, expected)


class TestPadBoxes:
    """Padding handles integer arithmetic without changing floating input dtypes."""

    @pytest.mark.parametrize(
        "dtype",
        ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"],
    )
    def test_pads_beyond_integer_dtype_bounds(self, dtype: str) -> None:
        """Padding may cross either bound of the input integer dtype."""
        upper = int(np.iinfo(dtype).max)
        xyxy = np.array([[1, 2, upper - 1, upper]], dtype=dtype)
        original = xyxy.copy()
        expected_dtype = np.float64 if upper + 20 > np.iinfo(np.int64).max else np.int64
        expected = np.array([[-9, -18, upper + 9, upper + 20]], dtype=expected_dtype)

        result = pad_boxes(xyxy, px=10, py=20)

        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(xyxy, original)
        assert result.dtype == expected_dtype

    @pytest.mark.parametrize(
        ("dtype", "px", "py", "expected"),
        [
            pytest.param("int64", True, None, [[9, 9, 21, 21]], id="bool-px"),
            pytest.param(
                "float64", 2, np.bool_(False), [[8, 10, 22, 20]], id="bool-py"
            ),
            pytest.param("int64", "5", None, [[5, 5, 25, 25]], id="integer-string"),
            pytest.param(
                "int64",
                np.complex128(2 + 3j),
                None,
                [[8, 8, 22, 22]],
                id="numpy-complex-to-integer",
            ),
            pytest.param(
                "int64",
                2,
                np.timedelta64(5, "ns"),
                [[8, 5, 22, 25]],
                id="duration-integer-count-py",
            ),
            pytest.param(
                "float64", np.array(5), None, [[5, 5, 25, 25]], id="scalar-array"
            ),
            pytest.param(
                "float64",
                float("inf"),
                None,
                [[-np.inf, -np.inf, np.inf, np.inf]],
                id="infinite-float-padding",
            ),
            pytest.param(
                "float64", 2, float("nan"), [[8, np.nan, 22, np.nan]], id="nan-py"
            ),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_preserves_legacy_padding_results(
        self, dtype: str, px: Any, py: Any, expected: list[list[float]]
    ) -> None:
        """Previously working legacy padding retains its values and output dtype."""
        xyxy = np.array([[10, 10, 20, 20]], dtype=dtype)

        result = pad_boxes(xyxy, px=px, py=py)

        np.testing.assert_array_equal(result, np.array(expected, dtype=dtype))
        assert result.dtype == xyxy.dtype

    @pytest.mark.parametrize(
        ("dtype", "px", "py", "name"),
        [
            pytest.param("int64", 1 + 1j, None, "px", id="complex-px"),
            pytest.param("int64", "five", None, "px", id="invalid-string-px"),
            pytest.param("int64", float("nan"), None, "px", id="nan-px"),
            pytest.param("int64", 10, float("inf"), "py", id="inf-py"),
            pytest.param(
                "int64", np.longdouble("inf"), None, "px", id="longdouble-inf"
            ),
            pytest.param(
                "int64", np.timedelta64(5, "D"), None, "px", id="duration-days"
            ),
            pytest.param(
                "int64", 10, np.timedelta64("NaT", "ns"), "py", id="duration-nat-py"
            ),
            pytest.param(
                "float64",
                np.timedelta64(5, "ns"),
                None,
                "px",
                id="duration-float-boxes",
            ),
            pytest.param("float64", 10, "5", "py", id="string-float-boxes"),
        ],
    )
    def test_rejects_invalid_padding_values(
        self, dtype: str, px: Any, py: Any, name: str
    ) -> None:
        """Unusable padding reports the argument name in a ValueError."""
        xyxy = np.array([[10, 10, 20, 20]], dtype=dtype)

        with pytest.raises(ValueError, match=rf"{name}.*finite real number"):
            pad_boxes(xyxy, px=px, py=py)

    def test_float_boxes_keep_oversized_integer_error_with_boolean_padding(
        self,
    ) -> None:
        """A usable Boolean argument does not hide an oversized integer error."""
        xyxy = np.zeros((1, 4), dtype=np.float64)

        # NumPy words this casting error differently across versions (1.21 vs 2.x).
        with pytest.raises(TypeError, match=r"Cannot cast|could not be coerced"):
            pad_boxes(xyxy, px=True, py=2**65)

    @pytest.mark.parametrize("dtype", ["int64", "uint64"])
    def test_preserves_large_integer_coordinates(self, dtype: str) -> None:
        """Integer coordinates beyond 2**53 retain their exact padded values."""
        origin = 2**53 + 1
        xyxy = np.array([[origin, origin, origin + 6, origin + 8]], dtype=dtype)
        expected = np.array(
            [[origin - 1, origin - 3, origin + 7, origin + 11]], dtype=np.int64
        )

        result = pad_boxes(xyxy, px=1, py=3)

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.int64

    @pytest.mark.parametrize(
        ("dtype", "origin", "px", "py", "expected"),
        [
            pytest.param(
                "uint64",
                2**63 + 1,
                2**63 + 1,
                -(2**63),
                [[0, 2**64 + 1, 2**64 + 2, 1]],
                id="unsigned-cancellation",
            ),
            pytest.param(
                "int64",
                -(2**63),
                -(2**63),
                2**63 + 1,
                [[0, -(2**64) - 1, -(2**64), 1]],
                id="signed-cancellation",
            ),
        ],
    )
    def test_preserves_integer_cancellation(
        self, dtype: str, origin: int, px: int, py: int, expected: list[list[int]]
    ) -> None:
        """Large positive and negative padding cancel without prior float rounding."""
        xyxy = np.full((1, 4), origin, dtype=dtype)

        result = pad_boxes(xyxy, px=px, py=py)

        np.testing.assert_array_equal(result, np.asarray(expected, dtype=np.float64))

    def test_accepts_numpy_integer_padding_at_its_lower_bound(self) -> None:
        """NumPy padding scalars do not overflow while selecting the safe path."""
        xyxy = np.zeros((1, 4), dtype=np.int64)
        padding = np.int64(-(2**63))
        expected = np.array([[2**63, 0, -(2**63), 0]], dtype=np.float64)

        result = pad_boxes(xyxy, px=cast(int, padding), py=0)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("padding", [-5, 0, 5])
    def test_accepts_signed_padding_for_unsigned_coordinates(
        self, padding: int
    ) -> None:
        """Unsigned coordinates accept expansion, shrinking, and zero padding."""
        xyxy = np.array([[10, 20, 30, 40]], dtype=np.uint16)
        expected = np.array(
            [[10 - padding, 20 - padding, 30 + padding, 40 + padding]], dtype=np.float64
        )

        result = pad_boxes(xyxy, px=padding)

        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
    def test_preserves_floating_dtype(self, dtype: str) -> None:
        """Floating coordinates retain their dtype and fractional values."""
        xyxy = np.array([[1.5, 2.5, 30.5, 40.5]], dtype=dtype)
        expected = np.array([[-3.5, -7.5, 35.5, 50.5]], dtype=dtype)

        result = pad_boxes(xyxy, px=5, py=10)

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == xyxy.dtype

    @pytest.mark.parametrize("dtype", ["int16", "uint64"])
    def test_preserves_empty_batch_shape(self, dtype: str) -> None:
        """Empty integer batches return an empty array with four coordinates."""
        xyxy = np.empty((0, 4), dtype=dtype)

        result = pad_boxes(xyxy, px=5)

        assert result.shape == (0, 4)
        assert result.dtype == np.int64


@pytest.mark.parametrize(
    ("dtype", "x_origin", "y_origin", "width", "height", "expected"),
    [
        # Regression: the shoelace formula was evaluated on absolute coordinates,
        # so large cross-products rounded once the origin grew. A 100x50 box at
        # origin 1e10 was reported as ~16384 px^2 instead of 5000.
        pytest.param(np.int64, 0, 0, 100, 50, 5000.0, id="origin-0"),
        pytest.param(np.int64, 10**8, 10**8, 100, 50, 5000.0, id="origin-1e8"),
        pytest.param(np.int64, 10**9, 10**9, 100, 50, 5000.0, id="origin-1e9"),
        pytest.param(np.int64, 10**10, 10**10, 100, 50, 5000.0, id="origin-1e10"),
        # Translation-before-cast preserves unit differences of signed int64 at 2**53.
        pytest.param(
            np.int64, -(2**53), -(2**53) + 1, 2, 2, 4.0, id="signed-negative-2pow53"
        ),
        pytest.param(
            np.int64, 2**53, 2**53 + 1, 2, 2, 4.0, id="signed-positive-2pow53"
        ),
        # Unsigned coordinates translate without wrapping before float conversion.
        pytest.param(
            np.uint64,
            np.iinfo(np.uint64).max - 10,
            0,
            2,
            2,
            4.0,
            id="uint64-near-maximum-avoids-underflow",
        ),
    ],
)
def test_obb_polygon_area_is_exact_at_large_origins(
    dtype: type[np.integer],
    x_origin: int,
    y_origin: int,
    width: int,
    height: int,
    expected: float,
) -> None:
    """Area of integer boxes stays exact at large coordinate origins.

    The corners start at the far corner, so the offsets from the first corner are
    negative and unsigned inputs must avoid wrapping.
    """
    corners = np.array(
        [
            [x_origin + width, y_origin + height],
            [x_origin, y_origin + height],
            [x_origin, y_origin],
            [x_origin + width, y_origin],
        ],
        dtype=dtype,
    )

    result = obb_polygon_area(corners[None])

    np.testing.assert_array_equal(result, np.array([expected]))


class TestObbPolygonAreaFlatCorners:
    """Check area results and validation for flat oriented-box corners."""

    def test_accepts_flat_corners(self) -> None:
        """Return one area per flat row in input order."""
        corners = np.array(
            [
                [10, 10, 30, 10, 30, 30, 10, 30],
                [0, 5, 5, 10, 10, 5, 5, 0],
            ],
            dtype=np.float32,
        )

        result = obb_polygon_area(corners)

        np.testing.assert_array_equal(result, np.array([400.0, 50.0]))

    def test_accepts_empty_flat_corners(self) -> None:
        """Return an empty one-dimensional float64 array for zero flat rows."""
        corners = np.empty((0, 8), dtype=np.float32)

        result = obb_polygon_area(corners)

        assert result.shape == (0,)
        assert result.dtype == np.float64

    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param((1, 6), id="wrong-width"),
            pytest.param((8,), id="missing-batch-axis"),
        ],
    )
    def test_rejects_invalid_corner_shapes(self, shape: tuple[int, ...]) -> None:
        """Reject a wrong row width or a missing batch axis."""
        corners = np.zeros(shape, dtype=np.float32)

        with pytest.raises(ValueError, match=r"\(N, 4, 2\) or \(N, 8\)"):
            obb_polygon_area(corners)


def test_detections_area_accepts_flat_oriented_box_corners() -> None:
    """Detections.area computes OBB area for flat (N, 8) xyxyxyxy arrays."""
    corners = np.array([[[0, 5], [5, 10], [10, 5], [5, 0]]], dtype=np.float32)
    flat_detections = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        data={"xyxyxyxy": corners.reshape(1, 8)},
    )
    nested_detections = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        data={"xyxyxyxy": corners},
    )

    np.testing.assert_array_equal(flat_detections.area, np.array([50.0]))
    np.testing.assert_array_equal(flat_detections.area, nested_detections.area)


@pytest.mark.parametrize(
    ("dtype", "first", "second", "expected", "expected_dtype"),
    [
        pytest.param(np.int16, [20000], [22000], [21000.0], np.float64, id="int16"),
        pytest.param(np.uint8, [1], [4], [2.5], np.float64, id="uint8-odd-sum"),
        pytest.param(
            np.int64,
            [-(2**62) - 2**20],
            [-(2**62)],
            [-(2**62) - 2**19],
            np.float64,
            id="int64-negative-overflow",
        ),
        pytest.param(
            np.uint64,
            [2**63],
            [2**63 + 2**20],
            [2**63 + 2**19],
            np.float64,
            id="uint64-overflow",
        ),
        pytest.param(np.float32, [1.0], [4.0], [2.5], np.float32, id="float32"),
        pytest.param(np.int64, [], [], [], np.float64, id="empty-int64"),
    ],
)
def test_box_midpoint_returns_expected_values_and_dtype(
    dtype: type[np.generic],
    first: list[float],
    second: list[float],
    expected: list[float],
    expected_dtype: type[np.floating],
) -> None:
    """Midpoints never wrap integer dtypes and floats keep their own dtype."""
    result = box_midpoint(np.array(first, dtype=dtype), np.array(second, dtype=dtype))

    assert result.dtype == expected_dtype
    np.testing.assert_array_equal(result, np.array(expected, dtype=np.float64))


class TestSpreadOutBoxes:
    """Overlapping boxes are moved apart until they no longer overlap."""

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param([[10, 10, 40, 20]] * 2, id="two-identical"),
            pytest.param([[10, 10, 40, 20]] * 3, id="three-identical"),
            pytest.param([[10, 10, 40, 20], [5, 5, 45, 25]], id="nested-same-center"),
        ],
    )
    def test_separates_boxes_sharing_center(self, xyxy: list[list[int]]) -> None:
        """Boxes with a common center end up with no overlap between any pair."""
        boxes = np.array(xyxy, dtype=np.float64)

        result = spread_out_boxes(boxes)

        iou = box_iou_batch(result, result)
        np.fill_diagonal(iou, 0)
        assert np.all(iou == 0)

    def test_moves_earlier_of_two_identical_boxes_up(self) -> None:
        """Of two identical boxes, the first moves up and the second moves down."""
        xyxy = np.array([[10, 10, 40, 20], [10, 10, 40, 20]], dtype=np.float64)

        result = spread_out_boxes(xyxy)

        np.testing.assert_array_equal(result[:, [0, 2]], xyxy[:, [0, 2]])
        assert result[0, 1] < xyxy[0, 1] < result[1, 1]

    def test_box_against_frame_edge_stays_while_neighbor_moves(self) -> None:
        """Only the overlapping neighbor moves, leaving unrelated boxes in place."""
        xyxy = np.array(
            [
                [0, 0, 100, 34],
                [25, 0, 125, 34],
                [-210, 60, -190, 80],
                [640, 50, 660, 70],
                [70, -20, 90, 0],
                [70, 480, 90, 500],
                [-5, 120, 25, 140],
            ],
            dtype=np.float64,
        )

        result = spread_out_boxes(xyxy, resolution_wh=(640, 480))

        np.testing.assert_array_equal(result[0], xyxy[0])
        assert result[1, 0] > xyxy[0, 2]
        assert result[1, 2] <= 640
        np.testing.assert_array_equal(result[2:], xyxy[2:])

    def test_off_frame_boxes_do_not_push_visible_box(self) -> None:
        """Overlaps outside the frame leave all three boxes in place."""
        xyxy = np.array([[-30, 0, -2, 20], [-25, 0, -1, 20], [-5, 0, 15, 20]])

        result = spread_out_boxes(xyxy, resolution_wh=(300, 150))

        np.testing.assert_array_equal(result, xyxy)

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_separates_boxes_with_distant_centers(self, dtype: type) -> None:
        """Separate overlapping boxes even when the squared distance exceeds float16."""
        boxes: npt.NDArray[np.floating] = np.array(
            [[0, 0, 400, 100], [300, 0, 700, 100]], dtype=dtype
        )

        with np.errstate(over="raise"):
            result = spread_out_boxes(boxes)

        assert result.dtype == boxes.dtype
        assert result[0, 2] <= result[1, 0]

    @pytest.mark.parametrize(
        ("coordinates", "expected"),
        [
            pytest.param(
                [[0, 0, 15, 10], [3, 0, 18, 10]],
                [[-7, 0, 8, 10], [10, 0, 25, 10]],
                id="force-rounds-to-seven",
            ),
            pytest.param(
                [[10.3, 10.3, 20.7, 20.7], [12.1, 12.1, 22.9, 22.9]],
                [
                    [3.296875, 3.296875, 13.703125, 13.703125],
                    [19.09375, 19.09375, 29.90625, 29.90625],
                ],
                id="fractional-corners",
            ),
        ],
    )
    def test_unbounded_float16_keeps_rounding(
        self, coordinates: list[list[float]], expected: list[list[float]]
    ) -> None:
        """Preserve float16 forces and rounded corners while boxes retain extent."""
        boxes = np.array(coordinates, dtype=np.float16)

        result = spread_out_boxes(boxes)

        assert result.dtype == np.float16
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize(
        ("coordinates", "expected", "dtype"),
        [
            pytest.param(
                [[3500, 0, 4208, 10], [4204, 0, 4208, 10]],
                [[3498, 0, 4206, 10], [4206, 0, 4210, 10]],
                np.float64,
                id="collapsed-width",
            ),
            pytest.param(
                [[0, 0, 10, 65504]] * 3,
                [[0, -20, 10, 65484], [0, 0, 10, 65504], [0, 20, 10, 65524]],
                np.float64,
                id="corner-beyond-float16",
            ),
            pytest.param(
                [[-65504, 0, -64992, 10], [64992, 0, 65504, 10], [64992, 0, 65504, 10]],
                [
                    [-65504, 0, -64992, 10],
                    [64992, -10, 65504, 0],
                    [64992, 10, 65504, 20],
                ],
                np.float16,
                id="distant-nonoverlapping-neighbor",
            ),
            pytest.param(
                [[-60000, 0, 10, 10], [0, 0, 60000, 10], [0, 0, 60000, 10]],
                [[-60000, 0, 8, 10], [10, -2, 60000, 8], [10, 2, 60000, 12]],
                np.float16,
                id="overflowing-center-sum",
            ),
        ],
    )
    def test_float16_push_preserves_extent(
        self, coordinates: list[list[int]], expected: list[list[int]], dtype: type
    ) -> None:
        """A push must keep finite, distinct corners even at four-pixel spacing."""
        boxes = np.array(coordinates, dtype=np.float16)

        with np.errstate(over="raise", invalid="raise"):
            result = spread_out_boxes(boxes, max_iterations=1)

        assert result.dtype == dtype
        np.testing.assert_array_equal(result, expected)

    def test_float16_boxes_remain_inside_frame(self) -> None:
        """Float16 padding does not move frame-edge boxes outside the frame."""
        xyxy = np.array([[2000, 10, 2050, 30]] * 2, dtype=np.float16)

        result = spread_out_boxes(xyxy, max_iterations=1, resolution_wh=(2050, 480))

        assert np.all(result[:, 2] <= 2050)


class TestScaleBoxesWideFloatingSpans:
    """Scaling finite corners must not overflow an intermediate box width."""

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    @pytest.mark.parametrize("factor", [0.0, 0.5, 1.0])
    def test_preserves_representable_scaled_corners(
        self, dtype: type, factor: float
    ) -> None:
        """Opposite-sign finite corners scale without an overflowing span."""
        extent = np.finfo(dtype).max * 0.75
        boxes: npt.NDArray[np.floating] = np.array(
            [[-extent, -extent, extent, extent]], dtype=dtype
        )
        expected = boxes * factor

        with np.errstate(over="raise", invalid="raise"):
            result = scale_boxes(boxes, factor)

        assert result.dtype == boxes.dtype
        np.testing.assert_allclose(result, expected, rtol=0.002, atol=0)

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
    def test_finite_boxes_are_independent_of_nonfinite_siblings(
        self, invalid: float
    ) -> None:
        """An unrelated invalid box does not disable finite-span recovery."""
        boxes = np.array(
            [[-40000, -40000, 40000, 40000], [invalid, 0, 1, 1]], dtype=np.float16
        )

        with np.errstate(invalid="ignore"):
            result = scale_boxes(boxes, 0.5)

        np.testing.assert_array_equal(result[0], [-20000, -20000, 20000, 20000])

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
    def test_keeps_representable_corners_when_scaled_span_overflows(
        self, dtype: type
    ) -> None:
        """A finite width can overflow when enlarged although both corners fit."""
        extent = np.finfo(dtype).max * 0.6
        boxes: npt.NDArray[np.floating] = np.array(
            [[0, 0, extent, extent]], dtype=dtype
        )
        extent = float(boxes[0, 2])
        expected = np.array([[-extent / 2, -extent / 2, extent * 1.5, extent * 1.5]])

        with np.errstate(over="raise", invalid="raise"):
            result = scale_boxes(boxes, 2.0)

        assert result.dtype == boxes.dtype
        np.testing.assert_allclose(result, expected, rtol=0.002, atol=0)

    @pytest.mark.parametrize(
        "boxes",
        [
            np.array([[-32768, 0, 65504, 1]], dtype=np.float16),
            np.array([[-65504, 0, 32768, 1]], dtype=np.float16),
        ],
    )
    def test_identity_scaling_keeps_asymmetric_near_limit_corners(
        self, boxes: npt.NDArray[np.floating]
    ) -> None:
        """Recovery must not round a representable corner past the dtype limit."""
        with np.errstate(over="raise", invalid="raise"):
            result = scale_boxes(boxes, 1.0)

        assert result.dtype == boxes.dtype
        np.testing.assert_array_equal(result, boxes)

    @pytest.mark.parametrize(
        ("boxes", "factor"),
        [
            (np.array([[1e300, 0, 1.7e308, 1]], dtype=np.float64), 1e10),
            (np.array([[1e30, 0, 3e38, 1]], dtype=np.float32), 1e300),
        ],
    )
    def test_out_of_range_corners_stay_infinite_instead_of_nan(
        self, boxes: npt.NDArray[np.floating], factor: float
    ) -> None:
        """Weighted terms overflowing with opposite signs must not produce NaN."""
        with np.errstate(over="ignore"):
            result = scale_boxes(boxes, factor)

        assert not np.isnan(result).any()
        assert result[0, 0] == -np.inf
        assert result[0, 2] == np.inf

    def test_keeps_representable_corner_when_weighted_terms_overflow(self) -> None:
        """A corner can fit although both of its weighted terms overflow."""
        limit = float(np.finfo(np.float64).max)
        boxes: npt.NDArray[np.floating] = np.array(
            [[0.6 * limit, 0, 0.9 * limit, 1]], dtype=np.float64
        )

        with np.errstate(over="ignore"):
            result = scale_boxes(boxes, 3.4)

        np.testing.assert_allclose(result[0, 0], 0.24 * limit, rtol=1e-12)
        assert result[0, 2] == np.inf

    @pytest.mark.parametrize(
        ("boxes", "factor", "error"),
        [
            pytest.param(
                np.array([[8e307, 0, 1.6e308, 1]], dtype=np.float64),
                2.0,
                "overflow encountered in add",
                id="direct-corner-overflow",
            ),
            pytest.param(
                np.array([[0, 0, np.inf, 1]], dtype=np.float64),
                1.0,
                "invalid value encountered in subtract",
                id="direct-corner-invalid",
            ),
        ],
    )
    def test_direct_corner_errors_follow_numpy_settings(
        self, boxes: npt.NDArray[np.float64], factor: float, error: str
    ) -> None:
        """Direct corner errors propagate when NumPy is configured to raise."""
        with (
            np.errstate(over="raise", invalid="raise"),
            pytest.raises(FloatingPointError, match=error),
        ):
            scale_boxes(boxes, factor)

    @pytest.mark.parametrize(
        ("dtype", "value", "factor"),
        [
            pytest.param(np.float16, 60000.0, 10.0, id="float16-cast-overflow"),
            pytest.param(np.float32, 1e38, 10.0, id="float32-cast-overflow"),
        ],
    )
    def test_overflow_cast_emits_no_runtime_warning(
        self,
        dtype: type[np.floating],
        value: float,
        factor: float,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Casting promoted overflow corners back to narrow floats emits no warning."""
        boxes: npt.NDArray[np.floating] = np.array([[0, 0, value, value]], dtype=dtype)

        result = scale_boxes(boxes, factor)

        assert result.dtype == dtype
        np.testing.assert_array_equal(result, [[-np.inf, -np.inf, np.inf, np.inf]])
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
