from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from decimal import Decimal
from fractions import Fraction
from typing import Any, Literal, cast
from unittest.mock import Mock

import numpy as np
import numpy.typing as npt
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import (
    _BASE48_ARRAY_MIN_CHARS,
    _BASE48_ARRAY_MIN_VALUES,
    _RLE_BOX_DECODE_MIN_PIXELS,
    MIN_POLYGON_POINT_COUNT,
    _base48_decode,
    _base48_decode_array,
    _base48_encode,
    _base48_encode_array,
    _compressed_rle_to_counts,
    _contour_search_box,
    _counts_to_compressed_rle,
    _delta_decode,
    _delta_decode_array,
    _delta_encode,
    _image_mask_to_rle_counts,
    _mask_to_rle_counts,
    _rle_counts_to_image_mask,
    _rle_counts_to_mask,
    is_compressed_rle,
    mask_to_polygons,
    mask_to_rle,
    mask_to_xyxy,
    polygon_to_mask,
    polygon_to_xyxy,
    rle_to_mask,
    xcycwh_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_mask,
    xyxy_to_polygons,
    xyxy_to_xcycarh,
    xyxy_to_xywh,
)
from supervision.image.ops import _true_bounds
from supervision.utils.internal import SupervisionWarnings
from tests.helpers import peak_traced_bytes


@pytest.mark.parametrize(
    ("xywh", "expected_result"),
    [
        (np.array([[10, 20, 30, 40]]), np.array([[10, 20, 40, 60]])),  # standard case
        (np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]])),  # zero size bounding box
        (
            np.array([[50, 50, 100, 100]]),
            np.array([[50, 50, 150, 150]]),
        ),  # large bounding box
        (
            np.array([[-10, -20, 30, 40]]),
            np.array([[-10, -20, 20, 20]]),
        ),  # negative coordinates
        (np.array([[50, 50, 0, 30]]), np.array([[50, 50, 50, 80]])),  # zero width
        (np.array([[50, 50, 20, 0]]), np.array([[50, 50, 70, 50]])),  # zero height
        (np.array([]).reshape(0, 4), np.array([]).reshape(0, 4)),  # empty array
    ],
)
def test_xywh_to_xyxy(xywh: np.ndarray, expected_result: np.ndarray) -> None:
    result = xywh_to_xyxy(xywh)
    np.testing.assert_array_equal(result, expected_result)


class TestXywhToXyxy:
    @pytest.mark.parametrize(
        ("xywh", "expected"),
        [
            pytest.param(
                np.array([[200, 20, 100, 40]], dtype=np.uint8),
                [[200, 20, 300, 60]],
                id="unsigned-overflow",
            ),
            pytest.param(
                np.array([[100, 10, 60, 20]], dtype=np.int8),
                [[100, 10, 160, 30]],
                id="signed-overflow",
            ),
            pytest.param(
                np.array([[200, 220, 100, 80], [10, 20, 0, 0]], dtype=np.uint8),
                [[200, 220, 300, 300], [10, 20, 10, 20]],
                id="multiple-rows-both-axes-and-zero-extents",
            ),
            pytest.param(
                np.array([[-100, -20, 120, 40]], dtype=np.int8),
                [[-100, -20, 20, 20]],
                id="negative-origins",
            ),
            pytest.param(
                np.array([[2**53 + 1, 2**63 - 2, 3, 1]], dtype=np.int64),
                [[2**53 + 1, 2**63 - 2, 2**53 + 4, 2**63 - 1]],
                id="exact-int64-beyond-float-precision",
            ),
            pytest.param(
                np.array([[2**63 - 5, 0, 4, 0]], dtype=np.uint64),
                [[2**63 - 5, 0, 2**63 - 1, 0]],
                id="uint64-corners-fit-int64",
            ),
        ],
    )
    def test_preserves_integer_geometry(
        self, xywh: np.ndarray, expected: list[list[int]]
    ) -> None:
        """Integer corners remain exact and the source array stays unchanged."""
        original = xywh.copy()

        result = xywh_to_xyxy(xywh)

        np.testing.assert_array_equal(result, np.array(expected, dtype=np.int64))
        assert result.dtype == np.int64
        np.testing.assert_array_equal(xywh, original)
        assert not np.shares_memory(result, xywh)

    @pytest.mark.parametrize(
        ("xywh", "expected"),
        [
            pytest.param(
                np.array([[2**63 - 1, 0, 1, 0]], dtype=np.int64),
                [[2**63 - 1, 0, 2**63, 0]],
                id="above-int64-maximum",
            ),
            pytest.param(
                np.array([[-(2**63), 0, -1, 0]], dtype=np.int64),
                [[-(2**63), 0, -(2**63) - 1, 0]],
                id="below-int64-minimum",
            ),
            pytest.param(
                np.array([[2**64 - 1, 0, 2**64 - 1, 0]], dtype=np.uint64),
                [[2**64 - 1, 0, 2**65 - 2, 0]],
                id="uint64-maximum-does-not-wrap",
            ),
        ],
    )
    def test_returns_float64_outside_int64(
        self, xywh: np.ndarray, expected: list[list[int]]
    ) -> None:
        """Corners outside int64 use float64 instead of wrapping."""
        original = xywh.copy()

        result = xywh_to_xyxy(xywh)

        np.testing.assert_array_equal(result, np.array(expected, dtype=np.float64))
        assert result.dtype == np.float64
        np.testing.assert_array_equal(xywh, original)

    @pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
    def test_preserves_floating_dtype(self, dtype: str) -> None:
        """Floating boxes retain their dtype, fractions, and source values."""
        xywh = np.array([[10.5, -20.25, 30.25, 40.5]], dtype=dtype)
        original = xywh.copy()
        expected = np.array([[10.5, -20.25, 40.75, 20.25]], dtype=dtype)

        result = xywh_to_xyxy(xywh)

        np.testing.assert_array_equal(result, expected)
        assert result.dtype == xywh.dtype
        np.testing.assert_array_equal(xywh, original)
        assert not np.shares_memory(result, xywh)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_preserves_non_native_floating_byte_order(self, dtype: str) -> None:
        """Floating boxes retain their non-native byte order and coordinates."""
        non_native_dtype = np.dtype(dtype).newbyteorder("S")
        xywh = np.array([[10.5, -20.25, 30.25, 40.5]], dtype=non_native_dtype)

        result = xywh_to_xyxy(xywh)

        np.testing.assert_array_equal(result, [[10.5, -20.25, 40.75, 20.25]])
        assert result.dtype == non_native_dtype

    @pytest.mark.parametrize(
        ("dtype", "expected_dtype"),
        [
            pytest.param("uint8", "int64", id="empty-uint8"),
            pytest.param("int64", "int64", id="empty-int64"),
            pytest.param("uint64", "int64", id="empty-uint64"),
            pytest.param("float32", "float32", id="empty-float32"),
        ],
    )
    def test_preserves_empty_shape(self, dtype: str, expected_dtype: str) -> None:
        """Empty batches keep four coordinate columns and the documented dtype."""
        xywh = np.empty((0, 4), dtype=dtype)

        result = xywh_to_xyxy(xywh)

        assert result.shape == (0, 4)
        assert result.dtype == np.dtype(expected_dtype)

    def test_keeps_full_crop(self) -> None:
        """A valid uint8 box yields its full 100-pixel-wide public image crop."""
        image = np.arange(80 * 320, dtype=np.uint16).astype(np.uint8).reshape(80, 320)
        xywh = np.array([[200, 20, 100, 40]], dtype=np.uint8)

        crop = sv.crop_image(image, sv.xywh_to_xyxy(xywh)[0])

        np.testing.assert_array_equal(crop, image[20:60, 200:300])
        assert crop.shape == (40, 100)

    def test_matches_expected_box_overlap(self) -> None:
        """Public IoU sees the converted uint8 box as the expected rectangle."""
        xywh = np.array([[200, 20, 100, 40]], dtype=np.uint8)
        expected = np.array([[200, 20, 300, 60]], dtype=np.int64)

        overlap = sv.box_iou_batch(sv.xywh_to_xyxy(xywh), expected)

        np.testing.assert_array_equal(overlap, [[1.0]])


@pytest.mark.parametrize(
    ("xyxy", "expected_result"),
    [
        (np.array([[10, 20, 40, 60]]), np.array([[10, 20, 30, 40]])),  # standard case
        (np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]])),  # zero size bounding box
        (
            np.array([[50, 50, 150, 150]]),
            np.array([[50, 50, 100, 100]]),
        ),  # large bounding box
        (
            np.array([[-10, -20, 20, 20]]),
            np.array([[-10, -20, 30, 40]]),
        ),  # negative coordinates
        (np.array([[50, 50, 50, 80]]), np.array([[50, 50, 0, 30]])),  # zero width
        (np.array([[50, 50, 70, 50]]), np.array([[50, 50, 20, 0]])),  # zero height
        (np.array([]).reshape(0, 4), np.array([]).reshape(0, 4)),  # empty array
    ],
)
def test_xyxy_to_xywh(xyxy: np.ndarray, expected_result: np.ndarray) -> None:
    result = xyxy_to_xywh(xyxy)
    np.testing.assert_array_equal(result, expected_result)


class TestXyxyToXywhIntegerGeometry:
    """Tests for exact box extents without integer wraparound."""

    def test_preserves_small_extents_above_int64_range(self) -> None:
        """Unsigned corners retain their small separation before float conversion."""
        xyxy = np.array([[2**64 - 5, 0, 2**64 - 1, 2]], dtype=np.uint64)

        result = xyxy_to_xywh(xyxy)

        np.testing.assert_array_equal(
            result, np.array([[2**64 - 5, 0, 4, 2]], dtype=np.float64)
        )
        assert result.dtype == np.float64

    @pytest.mark.parametrize("dtype", ["int8", "int16", "int32"])
    def test_preserves_extents_across_zero(self, dtype: str) -> None:
        """Ordered signed corners can span more than the source dtype allows."""
        limits = np.iinfo(dtype)
        lower, upper = int(limits.min) + 1, int(limits.max) - 1
        xyxy = np.array([[lower, lower, upper, upper]], dtype=dtype)
        original = xyxy.copy()

        result = xyxy_to_xywh(xyxy)

        np.testing.assert_array_equal(
            result, [[lower, lower, upper - lower, upper - lower]]
        )
        assert result.dtype == np.int64
        np.testing.assert_array_equal(xyxy, original)

    @pytest.mark.parametrize(
        ("coordinates", "expected", "expected_dtype"),
        [
            pytest.param(
                [-(2**63), 0, 2**63 - 1, 1],
                [-(2**63), 0, 2**64 - 1, 1],
                "float64",
                id="span-exceeds-int64",
            ),
            pytest.param(
                [2**53 + 1, 0, 2**53 + 4, 1],
                [2**53 + 1, 0, 3, 1],
                "int64",
                id="exact-large-origin",
            ),
            pytest.param(
                [-(2**63), 0, -(2**63) + 3, 1],
                [-(2**63), 0, 3, 1],
                "int64",
                id="minimum-origin",
            ),
        ],
    )
    def test_handles_int64_boundaries(
        self, coordinates: list[int], expected: list[int], expected_dtype: str
    ) -> None:
        """Extreme corners avoid wraparound and preserve exact int64 results."""
        xyxy = np.array([coordinates], dtype=np.int64)
        original = xyxy.copy()

        result = xyxy_to_xywh(xyxy)

        np.testing.assert_array_equal(
            result, np.array([expected], dtype=expected_dtype)
        )
        assert result.dtype == np.dtype(expected_dtype)
        np.testing.assert_array_equal(xyxy, original)

    @pytest.mark.parametrize(
        "dtype", ["uint8", "int16", "uint64", "float16", "float32", "float64"]
    )
    def test_preserves_regular_and_empty_inputs(self, dtype: str) -> None:
        """Ordinary and empty inputs preserve geometry and documented output types."""
        xyxy = np.array([[10, 20, 30, 40], [5, 5, 5, 5]], dtype=dtype)
        original = xyxy.copy()

        result = xyxy_to_xywh(xyxy)
        empty = xyxy_to_xywh(xyxy[:0])

        np.testing.assert_array_equal(result, [[10, 20, 20, 20], [5, 5, 0, 0]])
        expected_dtype = (
            np.dtype(dtype) if dtype.startswith("float") else np.dtype("int64")
        )
        assert result.dtype == expected_dtype
        assert empty.shape == (0, 4)
        assert empty.dtype == expected_dtype
        np.testing.assert_array_equal(xyxy, original)
        assert not np.shares_memory(result, xyxy)


@pytest.mark.parametrize(
    ("xyxy", "expected_result"),
    [
        # Empty and zero cases
        (np.array([]).reshape(0, 4), np.array([]).reshape(0, 4)),  # empty array
        (
            np.array([[0, 0, 0, 0]]),
            np.array([[0, 0, 0.0, 0]]),
        ),  # zero size bounding box
        (
            np.array([[10, 10, 10, 10]]),
            np.array([[10, 10, 0.0, 0]]),
        ),  # point (x1=x2, y1=y2)
        # Zero width/height cases
        (np.array([[50, 50, 80, 50]]), np.array([[65, 50, 0.0, 0]])),  # zero height
        (np.array([[50, 50, 50, 80]]), np.array([[50, 65, 0.0, 30]])),  # zero width
        # Standard cases
        (np.array([[10, 20, 40, 60]]), np.array([[25, 40, 0.75, 40]])),  # standard case
        (
            np.array([[-30, -40, -10, -20]]),
            np.array([[-20, -30, 1.0, 20]]),
        ),  # all negative values
        (
            np.array([[0.1, 0.2, 0.4, 0.6]]),
            np.array([[0.25, 0.4, 0.75, 0.4]]),
        ),  # values between 0-1
        # Different aspect ratios
        (
            np.array([[10, 20, 50, 100]]),
            np.array([[30, 60, 0.5, 80]]),
        ),  # tall rectangle (height > width)
        (
            np.array([[20, 10, 100, 50]]),
            np.array([[60, 30, 2.0, 40]]),
        ),  # wide rectangle (width > height)
        (
            np.array([[50, 50, 150, 150]]),
            np.array([[100, 100, 1.0, 100]]),
        ),  # height == width
        # Multiple boxes in one array
        (
            np.array([[0, 0, 0, 0], [10, 20, 40, 60]]),
            np.array([[0, 0, 0.0, 0], [25, 40, 0.75, 40]]),
        ),  # one zero-sized box and one normal box
    ],
)
def test_xyxy_to_xcycarh(xyxy: np.ndarray, expected_result: np.ndarray) -> None:
    result = xyxy_to_xcycarh(xyxy)
    np.testing.assert_allclose(result, expected_result)


@pytest.mark.parametrize(
    ("dtype", "box", "expected"),
    [
        # Valid box spanning both signs retains its center and ratio.
        pytest.param(
            np.int8,
            [-127, -127, 127, 127],
            [0, 0, 1, 254.0],
            id="int8-signed-full-span",
        ),
        pytest.param(
            np.int16,
            [-32767, -32767, 32767, 32767],
            [0, 0, 1, 65534.0],
            id="int16-signed-full-span",
        ),
        pytest.param(
            np.int32,
            [-(2**31 - 1), -(2**31 - 1), 2**31 - 1, 2**31 - 1],
            [0, 0, 1, float(2**32 - 2)],
            id="int32-signed-full-span",
        ),
        pytest.param(
            np.int64,
            [-(2**63 - 1), -(2**63 - 1), 2**63 - 1, 2**63 - 1],
            [0, 0, 1, float(2**64 - 2)],
            id="int64-signed-full-span",
        ),
        # Widths and heights retain unit precision above float64's exact range.
        pytest.param(
            np.uint64,
            [2**63, 2**63, 2**63 + 2, 2**63 + 4],
            [float(2**63 + 1), float(2**63 + 2), 0.5, 4],
            id="uint64-small-extent-at-large-origin",
        ),
        # Zero-height integer box keeps the documented zero-ratio behavior.
        pytest.param(
            np.int8,
            [-100, 10, 100, 10],
            [0, 10, 0, 0],
            id="int8-zero-height-zero-ratio",
        ),
    ],
)
def test_xyxy_to_xcycarh_measures_integer_boxes_without_overflow(
    dtype: type[np.integer], box: list[int], expected: list[float]
) -> None:
    """Extreme integer boxes never overflow or wrap; results round once to float64."""
    boxes: npt.NDArray[Any] = np.array([box], dtype=dtype)

    result = xyxy_to_xcycarh(boxes)

    np.testing.assert_array_equal(result, [expected])


@pytest.mark.parametrize(
    ("xcycwh", "expected_result"),
    [
        pytest.param(
            np.array([[50, 50, 20, 30]]),
            np.array([[40, 35, 60, 65]]),
            id="standard-case",
        ),
        pytest.param(
            np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]]), id="zero-size"
        ),
        pytest.param(
            np.array([[50, 50, 100, 100]]),
            np.array([[0, 0, 100, 100]]),
            id="large-centered-box",
        ),
        pytest.param(
            np.array([[-10, -10, 20, 30]]),
            np.array([[-20, -25, 0, 5]]),
            id="negative-coordinates",
        ),
        pytest.param(
            np.array([[50, 50, 0, 30]]), np.array([[50, 35, 50, 65]]), id="zero-width"
        ),
        pytest.param(
            np.array([[50, 50, 20, 0]]), np.array([[40, 50, 60, 50]]), id="zero-height"
        ),
        pytest.param(
            np.array([[50, 50, 21, 31]]),
            np.array([[39.5, 34.5, 60.5, 65.5]]),
            id="integer-odd-dimensions-preserve-fractional-half-extents",
        ),
        pytest.param(
            np.array([]).reshape(0, 4), np.array([]).reshape(0, 4), id="empty-input"
        ),
    ],
)
def test_xcycwh_to_xyxy(xcycwh: np.ndarray, expected_result: np.ndarray) -> None:
    result = xcycwh_to_xyxy(xcycwh)
    np.testing.assert_array_equal(result, expected_result)


@pytest.mark.parametrize(
    ("boxes", "resolution_wh", "expected"),
    [
        # 0) Empty input
        (
            np.array([], dtype=float).reshape(0, 4),
            (5, 4),
            np.array([], dtype=bool).reshape(0, 4, 5),
        ),
        # 1) Single pixel box
        (
            np.array([[2, 1, 2, 1]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, False, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 2) Horizontal line, inclusive bounds
        (
            np.array([[1, 2, 3, 2]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 3) Vertical line, inclusive bounds
        (
            np.array([[3, 0, 3, 2]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, True, False],
                        [False, False, False, True, False],
                        [False, False, False, True, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 4) Proper rectangle fill
        (
            np.array([[1, 1, 3, 2]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, True, True, True, False],
                        [False, True, True, True, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 5) Negative coordinates clipped to [0, 0]
        (
            np.array([[-2, -1, 1, 1]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [True, True, False, False, False],
                        [True, True, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 6) Overflow coordinates clipped to width-1 and height-1
        (
            np.array([[3, 2, 10, 10]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, True, True],
                        [False, False, False, True, True],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 7) Invalid box where max < min after ints, mask stays empty
        (
            np.array([[3, 2, 1, 4]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 8) Fractional coordinates are floored by int conversion
        #    (0.2,0.2)-(2.8,1.9) -> (0,0)-(2,1)
        (
            np.array([[0.2, 0.2, 2.8, 1.9]], dtype=float),
            (5, 4),
            np.array(
                [
                    [
                        [True, True, True, False, False],
                        [True, True, True, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ]
                ],
                dtype=bool,
            ),
        ),
        # 9) Multiple boxes, separate masks
        (
            np.array([[0, 0, 1, 0], [2, 1, 4, 3]], dtype=float),
            (5, 4),
            np.array(
                [
                    # Box 0: row 0, cols 0..1
                    [
                        [True, True, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                        [False, False, False, False, False],
                    ],
                    # Box 1: rows 1..3, cols 2..4
                    [
                        [False, False, False, False, False],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                        [False, False, True, True, True],
                    ],
                ],
                dtype=bool,
            ),
        ),
    ],
)
def test_xyxy_to_mask(
    boxes: np.ndarray, resolution_wh: tuple[int, int], expected: np.ndarray
) -> None:
    """Boxes are rasterized into boolean masks of the requested resolution."""
    result = xyxy_to_mask(boxes, resolution_wh)
    assert result.dtype == np.bool_
    assert result.shape == expected.shape
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("coordinate_convention", ["inclusive", "exclusive"])
@pytest.mark.parametrize(
    "box",
    [
        pytest.param([-2, 1, -0.2, 2], id="left-of-frame"),
        pytest.param([1, -2, 2, -0.2], id="above-frame"),
    ],
)
def test_fully_outside_fractional_box_has_empty_mask(
    box: list[float],
    coordinate_convention: Literal["inclusive", "exclusive"],
) -> None:
    """A box wholly outside the image must not fill an edge pixel."""
    boxes = np.array([box], dtype=float)

    result = xyxy_to_mask(boxes, (5, 5), coordinate_convention)

    assert not result.any()


def _mask_to_xyxy_reference(
    masks: np.ndarray, coordinate_convention: str = "inclusive"
) -> np.ndarray:
    """Per-mask `np.where` loop used as a ground-truth oracle."""
    xyxy = np.zeros((masks.shape[0], 4), dtype=int)
    for i, mask in enumerate(masks):
        rows, cols = np.where(mask)
        if len(rows) > 0 and len(cols) > 0:
            if coordinate_convention == "exclusive":
                x_max = int(cols.max()) + 1
                y_max = int(rows.max()) + 1
            else:
                x_max = int(cols.max())
                y_max = int(rows.max())
            xyxy[i, :] = [
                int(cols.min()),
                int(rows.min()),
                x_max,
                y_max,
            ]
    return xyxy


class TestMaskToXyxy:
    @pytest.mark.parametrize(
        ("masks", "expected"),
        [
            pytest.param(
                np.zeros((0, 5, 5), dtype=bool),
                np.zeros((0, 4), dtype=int),
                id="no-masks",
            ),
            pytest.param(
                np.zeros((2, 5, 5), dtype=bool),
                np.zeros((2, 4), dtype=int),
                id="all-empty-masks",
            ),
            pytest.param(
                np.array([[[False, False], [False, True]]], dtype=bool),
                np.array([[1, 1, 1, 1]], dtype=int),
                id="single-pixel-bottom-right",
            ),
            pytest.param(
                np.array([[[True, False], [False, False]]], dtype=bool),
                np.array([[0, 0, 0, 0]], dtype=int),
                id="single-pixel-top-left",
            ),
            pytest.param(
                np.array([[[False, True], [False, False]]], dtype=bool),
                np.array([[1, 0, 1, 0]], dtype=int),
                id="single-pixel-top-right",
            ),
            pytest.param(
                np.array([[[False, False], [True, False]]], dtype=bool),
                np.array([[0, 1, 0, 1]], dtype=int),
                id="single-pixel-bottom-left",
            ),
            pytest.param(
                np.ones((1, 4, 6), dtype=bool),
                np.array([[0, 0, 5, 3]], dtype=int),
                id="full-mask",
            ),
        ],
    )
    def test_mask_to_xyxy_known_values(
        self, masks: np.ndarray, expected: np.ndarray
    ) -> None:
        """Known boxes for empty, single-pixel, and full masks."""
        result = mask_to_xyxy(masks)

        assert result.dtype == expected.dtype
        assert result.shape == expected.shape
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
    def test_mask_to_xyxy_matches_reference(self, seed: int) -> None:
        """Vectorized output is bit-identical to the per-mask scalar loop."""
        rng = np.random.default_rng(seed)
        masks = rng.random((6, 30, 40)) < 0.1
        masks[0] = False  # include an empty mask in the batch

        result = mask_to_xyxy(masks)
        reference = _mask_to_xyxy_reference(masks)

        assert result.dtype == reference.dtype
        np.testing.assert_array_equal(result, reference)

    def test_mask_to_xyxy_exclusive_matches_reference(self) -> None:
        """Exclusive bounds should return one-past-the-end coordinates."""
        masks = np.array(
            [
                [[False, False], [False, True]],
                [[True, True], [True, True]],
            ],
            dtype=bool,
        )

        result = mask_to_xyxy(masks, coordinate_convention="exclusive")
        reference = _mask_to_xyxy_reference(masks, coordinate_convention="exclusive")

        np.testing.assert_array_equal(result, reference)

    @pytest.mark.parametrize("coordinate_convention", ["inclusive", "exclusive"])
    @pytest.mark.parametrize(
        "count", [pytest.param(0, id="no-masks"), pytest.param(6, id="several-masks")]
    )
    def test_compact_masks_match_dense(
        self, count: int, coordinate_convention: Literal["inclusive", "exclusive"]
    ) -> None:
        """Compact masks give the dense boxes, even when their crops are loose."""
        rng = np.random.default_rng(0)
        masks = np.zeros((count, 30, 40), dtype=bool)
        # Row 0 stays empty, the others are noise inside a region of their own.
        for index in range(1, count):
            masks[index, index : 2 * index + 3, 3 * index : 4 * index + 9] = (
                rng.random((index + 3, index + 9)) < 0.3
            )
        loose_boxes = np.tile([0.0, 0.0, 39.0, 29.0], (count, 1))
        compact = CompactMask.from_dense(masks, loose_boxes, image_shape=(30, 40))

        result = mask_to_xyxy(compact, coordinate_convention=coordinate_convention)
        expected = mask_to_xyxy(masks, coordinate_convention=coordinate_convention)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result, expected)

    def test_compact_masks_reject_unknown_convention(self) -> None:
        """An unknown convention is reported for compact masks too."""
        compact = CompactMask.from_dense(
            np.ones((1, 4, 4), dtype=bool), np.array([[0, 0, 3, 3]]), image_shape=(4, 4)
        )

        with pytest.raises(ValueError, match="coordinate_convention must be"):
            mask_to_xyxy(compact, coordinate_convention=cast(Any, "half-open"))

    def test_xyxy_to_mask_exclusive_round_trip(self) -> None:
        """Exclusive boxes should round-trip through `xyxy_to_mask`."""
        boxes = np.array([[1, 1, 3, 3], [0, 0, 2, 1]], dtype=float)

        result = xyxy_to_mask(
            boxes=boxes,
            resolution_wh=(4, 4),
            coordinate_convention="exclusive",
        )

        expected = np.array(
            [
                [
                    [False, False, False, False],
                    [False, True, True, False],
                    [False, True, True, False],
                    [False, False, False, False],
                ],
                [
                    [True, True, False, False],
                    [False, False, False, False],
                    [False, False, False, False],
                    [False, False, False, False],
                ],
            ],
            dtype=bool,
        )

        assert result.dtype == np.bool_
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("mask", "compressed", "expected_rle", "exception"),
    [
        (
            np.zeros((3, 3)).astype(bool),
            False,
            [9],
            DoesNotRaise(),
        ),  # mask with background only (mask with only False values)
        (
            np.ones((3, 3)).astype(bool),
            False,
            [0, 9],
            DoesNotRaise(),
        ),  # mask with foreground only (mask with only True values)
        (
            np.array(
                [
                    [0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0],
                    [0, 1, 0, 1, 0],
                    [0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0],
                ]
            ).astype(bool),
            False,
            [6, 3, 2, 1, 1, 1, 2, 3, 6],
            DoesNotRaise(),
        ),  # mask where foreground object has hole
        (
            np.array(
                [
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                ]
            ).astype(bool),
            False,
            [0, 5, 5, 5, 5, 5],
            DoesNotRaise(),
        ),  # mask where foreground consists of 3 separate components
        (
            np.array(
                [
                    [False, False, False, False],
                    [False, True, True, False],
                    [False, True, True, False],
                    [False, False, False, False],
                ]
            ),
            True,
            "52203",
            DoesNotRaise(),
        ),  # compressed RLE string
        (
            np.array([[[]]]).astype(bool),
            False,
            None,
            pytest.raises(ValueError, match="Input mask must be 2D"),
        ),  # raises ValueError because mask dimensionality is not 2D
        (
            np.array([[]]).astype(bool),
            False,
            None,
            pytest.raises(ValueError, match="Input mask cannot be empty"),
        ),  # raises ValueError because mask is empty
    ],
)
def test_mask_to_rle(
    mask: npt.NDArray[np.bool_],
    compressed: bool,
    expected_rle: list[int] | str | None,
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = mask_to_rle(mask=mask, compressed=compressed)
        assert result == expected_rle


@pytest.mark.parametrize(
    ("rle", "resolution_wh", "expected_mask", "exception"),
    [
        pytest.param(
            [Decimal("0.0"), Fraction(4)],
            (2, 2),
            np.ones((2, 2), dtype=bool),
            DoesNotRaise(),
            id="whole-decimal-and-fraction",
        ),
        pytest.param(
            [Decimal("1.0000000000000000001"), 3],
            (2, 2),
            None,
            pytest.raises(ValueError, match="finite whole numbers"),
            id="decimal-fraction-below-float-precision",
        ),
        pytest.param(
            np.array([1, Fraction(7, 2)], dtype=object),
            (2, 2),
            None,
            pytest.raises(ValueError, match="finite whole numbers"),
            id="fraction-in-object-array",
        ),
        (
            np.array([9]),
            [3, 3],
            np.zeros((3, 3)).astype(bool),
            DoesNotRaise(),
        ),  # mask with background only (mask with only False values); rle as array
        (
            [9],
            [3, 3],
            np.zeros((3, 3)).astype(bool),
            DoesNotRaise(),
        ),  # mask with background only (mask with only False values); rle as list
        (
            np.array([0, 9]),
            [3, 3],
            np.ones((3, 3)).astype(bool),
            DoesNotRaise(),
        ),  # mask with foreground only (mask with only True values)
        (
            np.array([6, 3, 2, 1, 1, 1, 2, 3, 6]),
            [5, 5],
            np.array(
                [
                    [0, 0, 0, 0, 0],
                    [0, 1, 1, 1, 0],
                    [0, 1, 0, 1, 0],
                    [0, 1, 1, 1, 0],
                    [0, 0, 0, 0, 0],
                ]
            ).astype(bool),
            DoesNotRaise(),
        ),  # mask where foreground object has hole
        (
            np.array([0, 5, 5, 5, 5, 5]),
            [5, 5],
            np.array(
                [
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                    [1, 0, 1, 0, 1],
                ]
            ).astype(bool),
            DoesNotRaise(),
        ),  # mask where foreground consists of 3 separate components
        (
            np.array([0, 5, 5, 5, 5, 5]),
            [2, 2],
            None,
            pytest.raises(ValueError, match="sum of the number of pixels in the RLE"),
        ),  # raises ValueError because number of pixels in RLE does not match
        # number of pixels in expected mask (width x height).
        (
            b"3124OM1",
            [4, 4],
            np.array(
                [
                    [0, 0, 1, 1],
                    [0, 0, 1, 1],
                    [0, 1, 1, 0],
                    [1, 1, 0, 0],
                ]
            ).astype(bool),
            DoesNotRaise(),
        ),  # compressed RLE bytes
        (
            "52203",
            [4, 4],
            np.array(
                [
                    [0, 0, 0, 0],
                    [0, 1, 1, 0],
                    [0, 1, 1, 0],
                    [0, 0, 0, 0],
                ]
            ).astype(bool),
            DoesNotRaise(),
        ),  # compressed RLE string
        (
            "!",
            [4, 4],
            None,
            pytest.raises(ValueError, match="Malformed compressed RLE string"),
        ),  # malformed compressed RLE string with invalid character
        (
            "52P",
            [4, 4],
            None,
            pytest.raises(ValueError, match="Malformed compressed RLE string"),
        ),  # malformed compressed RLE: unterminated continuation byte
        (
            b"\xff\xfe",
            [4, 4],
            None,
            pytest.raises(UnicodeDecodeError),
        ),  # bytes with invalid UTF-8 sequence raises UnicodeDecodeError
    ],
)
def test_rle_to_mask(
    rle: npt.NDArray[np.int_],
    resolution_wh: tuple[int, int],
    expected_mask: npt.NDArray[np.bool_],
    exception: AbstractContextManager[object],
) -> None:
    """Decode valid runs and reject malformed counts before rasterization."""
    with exception:
        result = rle_to_mask(rle=rle, resolution_wh=resolution_wh)
        assert np.all(result == expected_mask)


def test_mask_rle_compressed_round_trip() -> None:
    mask = np.array(
        [
            [False, False, False, False],
            [False, True, True, False],
            [False, True, True, False],
            [False, False, False, False],
        ]
    )
    compressed = mask_to_rle(mask, compressed=True)
    recovered = rle_to_mask(compressed, (4, 4))
    np.testing.assert_array_equal(mask, recovered)


def _image_mask(kind: str) -> npt.NDArray[np.bool_]:
    """Build a 200x240 mask, large enough for the decoder to locate its foreground."""
    mask = np.zeros((200, 240), dtype=bool)
    if kind == "one-object":
        mask[40:90, 100:160] = True
        mask[60:70, 120:130] = False
    elif kind == "object-and-far-speck":
        mask[40:90, 100:160] = True
        mask[190:193, 3:5] = True
    elif kind == "rectangle":
        mask[40:90, 100:160] = True
    elif kind == "full-height-columns":
        mask[:, 50:53] = True
        mask[:, 54] = True
    elif kind == "full-width-row":
        mask[120, :] = True
    elif kind == "corners":
        mask[0, 0] = mask[-1, 0] = mask[0, -1] = mask[-1, -1] = True
    elif kind == "full":
        mask[:] = True
    elif kind == "fragmented":
        mask[:] = np.random.default_rng(7).random(mask.shape) < 0.5
    return mask


@pytest.mark.parametrize(
    "kind",
    [
        "empty",
        "one-object",
        "object-and-far-speck",
        "rectangle",
        "full-height-columns",
        "full-width-row",
        "corners",
        "full",
        "fragmented",
    ],
)
@pytest.mark.parametrize("compressed", [True, False])
def test_rle_to_mask_decodes_image_sized_masks(kind: str, compressed: bool) -> None:
    """Every foreground layout decodes to the encoded mask, laid out in rows."""
    mask = _image_mask(kind)
    assert mask.size > _RLE_BOX_DECODE_MIN_PIXELS

    result = rle_to_mask(mask_to_rle(mask, compressed=compressed), (240, 200))

    assert result.dtype == np.bool_
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, mask)


@pytest.mark.parametrize(
    "kind",
    [
        "one-object",
        "object-and-far-speck",
        "rectangle",
        "full-height-columns",
        "fragmented",
    ],
)
@pytest.mark.parametrize("empty_runs", [False, True])
def test_rle_counts_to_image_mask_matches_run_expansion(
    kind: str, empty_runs: bool
) -> None:
    """The image decoder equals expanding every run, with or without empty runs."""
    counts = _mask_to_rle_counts(_image_mask(kind))
    if empty_runs:
        counts = np.concatenate((counts[:1], [0, 0], counts[1:], [0, 0])).astype(
            np.int32
        )

    result = _rle_counts_to_image_mask(counts, 200, 240)

    np.testing.assert_array_equal(result, _rle_counts_to_mask(counts, 200, 240))


class TestRleToMask:
    """Check run validation and memory use on wide masks."""

    @pytest.mark.parametrize(
        ("counts", "resolution", "message"),
        [
            pytest.param([-2, 2, 16], (4, 4), "non-negative", id="negative"),
            pytest.param(
                _base48_encode(_delta_encode([-2, 2, 16])),
                (4, 4),
                "non-negative",
                id="compressed-negative",
            ),
            pytest.param([[0, 40_000]], (200, 200), "one-dimensional", id="nested"),
            pytest.param(np.array(4), (2, 2), "one-dimensional", id="scalar"),
            pytest.param(
                np.array([-(2**32), 2**32 + 4], dtype=np.int64),
                (2, 2),
                "non-negative",
                id="negative-wraps-to-zero",
            ),
            pytest.param(
                np.array([0, 2**32 + 4], dtype=np.uint64),
                (2, 2),
                "int32 range",
                id="unsigned-wraps-to-area",
            ),
            pytest.param([0, 2**32 + 4], (2, 2), "int32 range", id="oversized-list"),
        ],
    )
    def test_rejects_invalid_counts(
        self, counts: Any, resolution: tuple[int, int], message: str
    ) -> None:
        """Invalid runs cannot become valid by summing or narrowing them."""
        with pytest.raises(ValueError, match=message):
            rle_to_mask(counts, resolution)

    @pytest.mark.parametrize(
        ("counts", "resolution"),
        [
            pytest.param([0, 262_144], (262_144, 1), id="solid-row"),
            pytest.param([1, 262_140, 2, 1], (131_072, 2), id="partial-columns"),
            pytest.param([0, 6, 262_132, 6], (131_072, 2), id="separated-strips"),
            pytest.param(
                [0, 12_000] + [3_982_000, 12_000] * 2, (2_000, 4_000), id="tall-strips"
            ),
            pytest.param(
                [0, 3_000] + [17_000, 3_000] * 8, (163, 1_000), id="many-strips"
            ),
        ],
    )
    def test_wide_runs_keep_peak_near_output_size(
        self, counts: list[int], resolution: tuple[int, int]
    ) -> None:
        """Long foreground runs decode without per-column interval arrays."""
        width, height = resolution
        expected = _rle_counts_to_mask(np.array(counts, dtype=np.int32), height, width)

        result, peak = peak_traced_bytes(lambda: rle_to_mask(counts, resolution))

        np.testing.assert_array_equal(result, expected)
        assert result.flags.c_contiguous
        assert peak < 3 * result.nbytes


# ---------------------------------------------------------------------------
# is_compressed_rle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rle", "expected"),
    [
        ("52203", True),  # str is compressed
        (b"52203", True),  # bytes is compressed
        ("", True),  # empty str still str
        (b"", True),  # empty bytes still bytes
        ([5, 2, 2, 2, 5], False),  # list is not compressed
        (np.array([5, 2, 2, 2, 5]), False),  # ndarray is not compressed
        (42, False),  # int is not compressed
        (None, False),  # None is not compressed
    ],
)
def test_is_compressed_rle(rle: object, expected: bool) -> None:
    """is_compressed_rle returns True for str/bytes, False otherwise."""
    assert is_compressed_rle(rle) == expected


# ---------------------------------------------------------------------------
# _base48_decode / _base48_encode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("s", "expected"),
    [
        ("", []),  # empty string
        ("0", [0]),  # single zero
        ("5", [5]),  # single small value
        ("52203", [5, 2, 2, 0, 3]),  # raw delta values (NOT absolute counts)
        ("09", [0, 9]),  # two values, no continuation needed
    ],
)
def test_base48_decode(s: str, expected: list[int]) -> None:
    """_base48_decode returns raw delta-encoded integers from base-48 string."""
    assert _base48_decode(s) == expected


@pytest.mark.parametrize(
    "s",
    [
        "!",  # ord('!')-48 triggers continuation, string ends immediately
        "52P",  # 'P' sets continuation bit but string ends
    ],
)
def test_base48_decode_malformed(s: str) -> None:
    """_base48_decode raises ValueError on truncated continuation sequences."""
    with pytest.raises(ValueError, match="Malformed compressed RLE string"):
        _base48_decode(s)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], ""),  # empty list
        ([0], "0"),  # single zero
        ([5], "5"),  # single small value
        ([5, 2, 2, 0, 3], "52203"),  # raw deltas encode to known string
        ([0, 9], "09"),  # two values
    ],
)
def test_base48_encode(values: list[int], expected: str) -> None:
    """_base48_encode converts raw delta integers to base-48 string."""
    assert _base48_encode(values) == expected


@pytest.mark.parametrize(
    "values",
    [
        [],
        [5, 2, 2, 0, 3],
        [0, 9],
        [6, 3, 2, 1, 1, 1, 2, 3, 6],
        [100],  # value >= 32 requires multi-byte continuation characters
        [1000],  # value requiring 3 continuation bytes
        [-3],  # negative delta: sign bit at bit 4 of final character
        [-1, 0, -100],  # multiple negative values
    ],
)
def test_base48_round_trip(values: list[int]) -> None:
    """_base48_decode(_base48_encode(v)) == v for any valid delta list."""
    assert _base48_decode(_base48_encode(values)) == values


# ---------------------------------------------------------------------------
# _delta_decode / _delta_encode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([], []),  # empty
        ([5], [5]),  # single element unchanged
        ([5, 2], [5, 2]),  # two elements unchanged
        ([5, 2, 2], [5, 2, 2]),  # three elements unchanged
        ([5, 2, 2, 0, 3], [5, 2, 2, 2, 5]),  # delta applied from index 3
        ([0, 9], [0, 9]),  # two elements, no delta needed
        ([0, 16], [0, 16]),  # two elements, larger values
    ],
)
def test_delta_decode(values: list[int], expected: list[int]) -> None:
    """_delta_decode undoes COCO delta: counts[i] += counts[i-2] for i > 2."""
    assert _delta_decode(values) == expected


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ([], []),  # empty
        ([5], [5]),  # single element unchanged
        ([5, 2], [5, 2]),  # two elements unchanged
        ([5, 2, 2], [5, 2, 2]),  # three elements unchanged
        ([5, 2, 2, 2, 5], [5, 2, 2, 0, 3]),  # delta applied from index 3
        ([0, 9], [0, 9]),  # two elements, no delta needed
    ],
)
def test_delta_encode(counts: list[int], expected: list[int]) -> None:
    """_delta_encode applies COCO delta: d[i] = counts[i] - counts[i-2] for i > 2."""
    assert _delta_encode(counts) == expected


@pytest.mark.parametrize(
    "counts",
    [
        [5, 2, 2, 2, 5],
        [0, 9],
        [6, 3, 2, 1, 1, 1, 2, 3, 6],
        [0, 5, 5, 5, 5, 5],
    ],
)
def test_delta_round_trip(counts: list[int]) -> None:
    """_delta_decode(_delta_encode(counts)) == counts for any count list."""
    assert _delta_decode(_delta_encode(counts)) == counts


# ---------------------------------------------------------------------------
# _base48_decode_array / _delta_decode_array / _compressed_rle_to_counts
# ---------------------------------------------------------------------------


def _long_delta_values(seed: int) -> list[int]:
    """Return enough mixed-sign values to encode past the array decoder's floor."""
    rng = np.random.default_rng(seed)
    magnitudes = 2 ** rng.integers(0, 40, size=_BASE48_ARRAY_MIN_CHARS)
    return [int(v) for v in rng.integers(-magnitudes, magnitudes + 1)]


@pytest.mark.parametrize("seed", list(range(10)))
def test_base48_decode_array_matches_scalar_decoder(seed: int) -> None:
    """The array decoder returns the scalar decoder's values for long texts."""
    values = _long_delta_values(seed)
    text = _base48_encode(values)
    assert len(text) >= _BASE48_ARRAY_MIN_CHARS

    result = _base48_decode_array(text)

    assert result.dtype == np.int64
    assert result.tolist() == _base48_decode(text) == values


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("52203", id="short"),
        pytest.param("5\u4e00" * _BASE48_ARRAY_MIN_CHARS, id="non-ascii"),
        pytest.param("5!~ " * _BASE48_ARRAY_MIN_CHARS + "0", id="outside-alphabet"),
        pytest.param(
            "5" * _BASE48_ARRAY_MIN_CHARS + "o" * 12 + "0", id="thirteen-characters"
        ),
    ],
)
def test_base48_decode_array_matches_scalar_decoder_on_any_text(text: str) -> None:
    """Texts outside the usual alphabet or value length still decode alike."""
    assert _base48_decode_array(text).tolist() == _base48_decode(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("52P", id="short"),
        pytest.param("5" * _BASE48_ARRAY_MIN_CHARS + "P", id="long"),
        pytest.param("P" * _BASE48_ARRAY_MIN_CHARS, id="never-ends"),
    ],
)
def test_base48_decode_array_malformed(text: str) -> None:
    """A text that ends inside a value is rejected like in the scalar decoder."""
    with pytest.raises(ValueError, match=f"unexpected end at position {len(text)}"):
        _base48_decode_array(text)


def test_base48_decode_array_rejects_values_beyond_int64() -> None:
    """A value too long for int64 raises instead of wrapping."""
    text = "5" * _BASE48_ARRAY_MIN_CHARS + "o" * 13 + "0"

    with pytest.raises(OverflowError):
        _base48_decode_array(text)


def test_delta_decode_array_decodes_in_place() -> None:
    """The array decoder overwrites its input with the absolute counts."""
    values = np.array([5, 2, 2, 0, 3], dtype=np.int64)

    result = _delta_decode_array(values)

    assert result is values
    assert values.tolist() == _delta_decode([5, 2, 2, 0, 3])


@pytest.mark.parametrize("seed", list(range(10)))
def test_compressed_rle_to_counts_matches_scalar_decoders(seed: int) -> None:
    """Compressed text decodes to the counts of the scalar decoder pair."""
    mask = np.random.default_rng(seed).random((40, 50)) < 0.3
    text = mask_to_rle(mask, compressed=True)
    assert isinstance(text, str)
    assert len(text) >= _BASE48_ARRAY_MIN_CHARS

    result = _compressed_rle_to_counts(text)

    assert result.dtype == np.int32
    assert result.tolist() == _delta_decode(_base48_decode(text))
    assert result.tolist() == _mask_to_rle_counts(mask).tolist()


@pytest.mark.parametrize("count", [2**31, -(2**31) - 1, 2**40])
def test_compressed_rle_to_counts_rejects_counts_beyond_int32(count: int) -> None:
    """A run length outside int32 raises instead of wrapping."""
    text = _base48_encode(_delta_encode([3, count, 5]))

    with pytest.raises(OverflowError, match="int32"):
        _compressed_rle_to_counts(text)


# ---------------------------------------------------------------------------
# _base48_encode_array / _counts_to_compressed_rle / _image_mask_to_rle_counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0], id="zero"),
        pytest.param([15, 16, -16, -17], id="one-or-two-characters"),
        pytest.param([511, 512, -512, -513], id="two-or-three-characters"),
        pytest.param([2**31, -(2**31) - 1], id="beyond-int32"),
        pytest.param([2**63 - 1, -(2**63)], id="int64-limits"),
    ],
)
def test_base48_encode_array_matches_scalar_encoder(values: list[int]) -> None:
    """The array encoder writes the scalar encoder's text at every length limit."""
    text = _base48_encode_array(np.array(values, dtype=np.int64))

    assert text == _base48_encode(values)
    assert _base48_decode(text) == values


@pytest.mark.parametrize("seed", list(range(10)))
def test_base48_encode_array_matches_scalar_encoder_random(seed: int) -> None:
    """Mixed signs and magnitudes encode to the scalar encoder's text."""
    rng = np.random.default_rng(seed)
    magnitudes = 2 ** rng.integers(0, 40, size=200)
    values = rng.integers(-magnitudes, magnitudes + 1)

    assert _base48_encode_array(values) == _base48_encode(values.tolist())


@pytest.mark.parametrize(
    "length",
    [1, 2, 3, 4, _BASE48_ARRAY_MIN_VALUES - 1, _BASE48_ARRAY_MIN_VALUES, 500],
)
def test_counts_to_compressed_rle_matches_scalar_encoders(length: int) -> None:
    """Counts encode to the text of the scalar pair on both sides of the floor."""
    counts = np.random.default_rng(length).integers(0, 5000, length).astype(np.int32)
    before = counts.copy()

    text = _counts_to_compressed_rle(counts)

    assert text == _base48_encode(_delta_encode(counts.tolist()))
    np.testing.assert_array_equal(counts, before)


@pytest.mark.parametrize("compressed", [False, True])
def test_mask_to_rle_reads_data_of_masked_array(compressed: bool) -> None:
    """Foreground that a masked array hides is still encoded."""
    pixels = np.zeros((6, 8), dtype=bool)
    pixels[1:3, 2:5] = True
    hidden = np.ma.array(pixels, mask=pixels)

    result = mask_to_rle(hidden, compressed=compressed)

    assert result == mask_to_rle(pixels, compressed=compressed)


@pytest.mark.parametrize(
    ("rows", "columns"),
    [
        pytest.param(slice(0, 0), slice(0, 0), id="empty"),
        pytest.param(slice(None), slice(None), id="full"),
        pytest.param(slice(2, 5), slice(3, 6), id="inside"),
        pytest.param(slice(0, 1), slice(0, 1), id="first-pixel"),
        pytest.param(slice(-1, None), slice(-1, None), id="last-pixel"),
        pytest.param(slice(-1, None), slice(3, 6), id="touches-bottom"),
        pytest.param(slice(None), slice(3, 6), id="full-height-columns"),
        pytest.param(slice(2, 5), slice(None, None, 4), id="separate-columns"),
    ],
)
@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.float32])
def test_image_mask_to_rle_counts_matches_full_scan(
    rows: slice, columns: slice, dtype: type[np.generic]
) -> None:
    """Scanning only the foreground columns gives the counts of the whole image."""
    mask = np.zeros((7, 9), dtype=dtype)
    mask[rows, columns] = 1

    counts = _image_mask_to_rle_counts(mask)

    assert counts.tolist() == _mask_to_rle_counts(mask).tolist()
    assert int(counts.sum()) == mask.size


# ---------------------------------------------------------------------------
# _mask_to_rle_counts / _rle_counts_to_mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mask_2d", "expected_counts"),
    [
        (
            np.zeros((3, 3), dtype=bool),
            [9],
        ),  # all-False: one run of 9 background pixels
        (
            np.ones((3, 3), dtype=bool),
            [0, 9],
        ),  # all-True: 0 background then 9 foreground
        pytest.param(
            np.array([[0, 1, 255, 0]], dtype=np.uint8).view(bool),
            [1, 2, 1],
            id="nonzero-bytes-share-one-foreground-run",
        ),
        (
            np.array([[False, True], [True, False]]),
            [1, 2, 1],
        ),  # F-order [F,T,T,F] → starts with False, no leading-zero prepend
        (
            np.array([[True, False], [False, True]]),
            [0, 1, 2, 1],
        ),  # F-order [T,F,F,T] → starts with True, prepend 0
        (
            np.array(
                [
                    [False, False, False, False],
                    [False, True, True, False],
                    [False, True, True, False],
                    [False, False, False, False],
                ]
            ),
            [5, 2, 2, 2, 5],
        ),  # 2x2 centre block in 4x4 grid
        (
            np.zeros((0, 4), dtype=bool),
            [0],
        ),  # empty mask → sentinel [0]
    ],
)
def test_mask_to_rle_counts(
    mask_2d: npt.NDArray[np.bool_], expected_counts: list[int]
) -> None:
    """_mask_to_rle_counts produces correct COCO F-order run lengths."""
    assert _mask_to_rle_counts(mask_2d).tolist() == expected_counts


@pytest.mark.parametrize(
    ("rle", "height", "width", "expected_mask"),
    [
        (
            np.array([9], dtype=np.int32),
            3,
            3,
            np.zeros((3, 3), dtype=bool),
        ),  # all-False
        (
            np.array([0, 9], dtype=np.int32),
            3,
            3,
            np.ones((3, 3), dtype=bool),
        ),  # all-True
        (
            np.array([1, 2, 1], dtype=np.int32),
            2,
            2,
            np.array([[False, True], [True, False]]),
        ),  # F-order [F,T,T,F]
        (
            np.array([0, 1, 2, 1], dtype=np.int32),
            2,
            2,
            np.array([[True, False], [False, True]]),
        ),  # F-order [T,F,F,T]
        (
            np.array([5, 2, 2, 2, 5], dtype=np.int32),
            4,
            4,
            np.array(
                [
                    [False, False, False, False],
                    [False, True, True, False],
                    [False, True, True, False],
                    [False, False, False, False],
                ]
            ),
        ),  # 2x2 centre block in 4x4 grid
        (
            np.array([3], dtype=np.int32),
            2,
            3,
            np.zeros((2, 3), dtype=bool),
        ),  # RLE encodes only 3 of 6 pixels; remainder padded False
        (
            np.array([0, 10], dtype=np.int32),
            2,
            3,
            np.ones((2, 3), dtype=bool),
        ),  # RLE sum (10) > h*w (6); excess truncated via flat[:num_pixels]
    ],
)
def test_rle_counts_to_mask(
    rle: npt.NDArray[np.int32],
    height: int,
    width: int,
    expected_mask: npt.NDArray[np.bool_],
) -> None:
    """_rle_counts_to_mask reconstructs the correct boolean mask from run lengths."""
    result = _rle_counts_to_mask(rle, height, width)
    np.testing.assert_array_equal(result, expected_mask)


@pytest.mark.parametrize(
    "mask_2d",
    [
        np.zeros((3, 3), dtype=bool),
        np.ones((4, 4), dtype=bool),
        np.array([[False, True], [True, False]]),
        np.array(
            [
                [False, False, False, False],
                [False, True, True, False],
                [False, True, True, False],
                [False, False, False, False],
            ]
        ),
    ],
)
def test_mask_rle_counts_round_trip(mask_2d: npt.NDArray[np.bool_]) -> None:
    """_rle_counts_to_mask(_mask_to_rle_counts(m)) == m for non-empty masks."""
    h, w = mask_2d.shape
    rle = _mask_to_rle_counts(mask_2d)
    recovered = _rle_counts_to_mask(rle, h, w)
    np.testing.assert_array_equal(recovered, mask_2d)


# ---------------------------------------------------------------------------
# xyxy_to_polygons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("box", "expected_shape"),
    [
        pytest.param(
            np.array([[0, 0, 10, 20]], dtype=np.float32),
            (1, 4, 2),
            id="single-box",
        ),
        pytest.param(
            np.array([[0, 0, 10, 20], [5, 5, 15, 25]], dtype=np.float32),
            (2, 4, 2),
            id="two-boxes",
        ),
        pytest.param(
            np.empty((0, 4), dtype=np.float32),
            (0, 4, 2),
            id="empty",
        ),
    ],
)
def test_xyxy_to_polygons_shape(
    box: npt.NDArray[np.float32], expected_shape: tuple[int, ...]
) -> None:
    """xyxy_to_polygons returns (N, 4, 2) with correct dtype and corner ordering."""
    result = xyxy_to_polygons(box)
    assert result.shape == expected_shape
    assert result.dtype == box.dtype


def test_xyxy_to_polygons_corners() -> None:
    """The four polygon corners match the four corners of the input box."""
    box = np.array([[2, 3, 8, 11]], dtype=np.int32)
    result = xyxy_to_polygons(box)
    # corners: TL, TR, BR, BL
    expected = np.array([[[2, 3], [8, 3], [8, 11], [2, 11]]], dtype=np.int32)
    np.testing.assert_array_equal(result, expected)


# ---------------------------------------------------------------------------
# polygon_to_mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("offset", "dtype"),
    [
        pytest.param(0, np.int32, id="integer"),
        pytest.param(0.75, np.float16, id="half-precision-fractions"),
    ],
)
def test_polygon_to_mask_fills_interior(offset: float, dtype: npt.DTypeLike) -> None:
    """A square polygon fills the pixels inside its truncated coordinates."""
    polygon = np.array([[1, 1], [5, 1], [5, 5], [1, 5]], dtype=dtype) + offset
    expected = np.zeros((8, 8), dtype=np.uint8)
    expected[1:6, 1:6] = 1

    with np.errstate(over="raise"):
        mask = polygon_to_mask(polygon, resolution_wh=(8, 8))

    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize(
    ("xyxy", "painted"),
    [
        pytest.param([-5.0, 0.0, -0.5, 4.0], 0, id="wholly-left"),
        pytest.param([0.0, -5.0, 4.0, -0.5], 0, id="wholly-above"),
        pytest.param([-0.5, -0.5, 4.0, 4.0], 25, id="partly-inside"),
    ],
)
def test_polygon_to_mask_off_image_box(xyxy: list[float], painted: int) -> None:
    """A polygon wholly left of or above the image paints nothing."""
    polygon = xyxy_to_polygons(np.array([xyxy]))[0]

    mask = polygon_to_mask(polygon, resolution_wh=(8, 8))

    assert mask.sum() == painted


class _UnorderableCoordinate(float):
    """Provide a finite coordinate that can be converted without ordering."""

    def __lt__(self, value: float, /) -> bool:
        """Reject ordering while preserving the inherited numeric conversions."""
        raise TypeError("Coordinate does not support ordering")


class _InvalidComparisonCoordinate(float):
    """Provide a finite coordinate that rejects ordering with a value error."""

    def __lt__(self, value: float, /) -> bool:
        """Keep numeric conversions available while rejecting comparison."""
        raise ValueError("Invalid comparison")


class _UnorderableFraction(Fraction):
    """Provide an exact rational coordinate without an ordering operation."""

    def __lt__(self, value: object, /) -> bool:
        """Reject comparisons so rasterization must preserve the exact sign."""
        raise TypeError("Coordinate does not support ordering")


@pytest.mark.parametrize(
    ("left", "right", "painted"),
    [
        pytest.param(Fraction(1), np.longdouble(5), 25, id="mixed-object-numeric"),
        pytest.param(Fraction(-(10**400), 3), -1, 0, id="fraction-beyond-float64"),
        pytest.param(_UnorderableCoordinate(1), 5, 25, id="unorderable-inside"),
        pytest.param(-1.5, _UnorderableCoordinate(-0.5), 0, id="unorderable-left"),
        pytest.param(
            -1.5, _InvalidComparisonCoordinate(-0.5), 0, id="invalid-comparison-left"
        ),
        pytest.param(
            Fraction(-1, 10**400), Fraction(-1, 10**401), 0, id="tiny-fractions"
        ),
        pytest.param(
            _UnorderableFraction(-1, 10**400),
            _UnorderableFraction(-1, 10**401),
            0,
            id="unorderable-tiny-fractions",
        ),
    ],
)
def test_polygon_to_mask_object_coordinates(
    left: float | Fraction | np.longdouble,
    right: float | Fraction | np.longdouble,
    painted: int,
) -> None:
    """Numeric objects preserve their sign even when conversion or ordering is lossy."""
    polygon = np.array([[left, 1], [right, 1], [right, 5], [left, 5]], dtype=object)

    mask = polygon_to_mask(polygon, resolution_wh=(8, 8))

    assert mask.sum() == painted


def test_polygon_to_mask_full_canvas() -> None:
    """A polygon covering the entire canvas yields an all-ones mask."""
    w, h = 10, 10
    polygon = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32)
    mask = polygon_to_mask(polygon, resolution_wh=(w, h))
    assert mask.sum() == w * h


@pytest.mark.parametrize(
    ("right", "dtype"),
    [
        pytest.param(1e10, np.float64, id="huge-float"),
        pytest.param(2**40, np.int64, id="huge-integer"),
        pytest.param(2**80, object, id="integer-beyond-uint64"),
        pytest.param(10**400, object, id="integer-beyond-float64"),
        pytest.param(2**31, np.float32, id="float32-past-max"),
    ],
)
def test_polygon_to_mask_clips_large_vertices(
    right: float, dtype: npt.DTypeLike
) -> None:
    """A sloped edge from a distant vertex reaches the frame at its true angle."""
    polygon = np.array([[1, 1], [right, 1], [5, 5], [1, 5]], dtype=dtype)
    expected = np.zeros((10, 10), dtype=np.uint8)
    expected[1:5, 1:] = 1
    expected[5, 1:8] = 1

    with np.errstate(invalid="raise"):
        mask = polygon_to_mask(polygon, resolution_wh=(10, 10))

    np.testing.assert_array_equal(mask, expected)


class TestPolygonToMask:
    """Check masks for polygons that extend above the frame."""

    @pytest.mark.parametrize(
        ("top", "expected_calls"),
        [
            pytest.param(-32, 1, id="one-height-above"),
            pytest.param(-33, 0, id="past-one-height"),
            pytest.param(-(2**28), 0, id="distant"),
            pytest.param(-(2**31), 0, id="int32-min"),
            pytest.param(-(2**40), 0, id="below-int32-min"),
        ],
    )
    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_preserves_mask_with_bounded_offscreen_scan(
        self, monkeypatch: pytest.MonkeyPatch, top: int, expected_calls: int, seed: int
    ) -> None:
        """Preserve visible pixels even when vertices lie far above the frame."""
        rng = np.random.default_rng(seed)
        polygon = rng.integers(-30, 70, size=(9, 2), dtype=np.int64)
        polygon[:3] = [[5, 15], [5, top], [28, top]]
        polygon[3] = [28, 20]
        polygon[4, 0] = -(2**40)
        polygon[6, 0] = 2**40
        polygon[7, 1] = 2**40
        limits = np.iinfo(np.int32)
        reference = polygon.clip(limits.min, limits.max).astype(np.int32)
        # Shortening the two vertical sides above the frame preserves every crossing.
        reference[1:3, 1] = -32
        expected = np.zeros((32, 40), dtype=np.uint8)
        cv2.fillPoly(expected, [reference], color=(1,))
        fill_poly = Mock(wraps=cv2.fillPoly if expected_calls else None)
        monkeypatch.setattr(cv2, "fillPoly", fill_poly)

        mask = polygon_to_mask(polygon, resolution_wh=(40, 32))

        assert fill_poly.call_count == expected_calls
        np.testing.assert_array_equal(mask, expected)

    def test_distant_diagonal_matches_opencv(self) -> None:
        """Match OpenCV along both edges from a distant vertex."""
        native_cv2 = pytest.importorskip("cv2")
        polygon = np.array([[-(2**40), -(2**40)], [30, 29], [70, 30]], dtype=np.int64)
        limits = np.iinfo(np.int32)
        far, left, right = polygon.clip(limits.min, limits.max).astype(np.int32)
        frame = (0, 0, 100, 100)
        # Preserve edge direction for rounding and fill only the visible polygon.
        _, start, _ = native_cv2.clipLine(frame, far, left)
        _, _, end = native_cv2.clipLine(frame, right, far)
        cropped = np.array([start, left, right, end], dtype=np.int32)
        expected = np.zeros((100, 100), dtype=np.uint8)
        native_cv2.fillPoly(expected, [cropped], color=(1,))

        mask = polygon_to_mask(polygon, resolution_wh=(100, 100))

        np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("vertex", [np.nan, np.inf, -np.inf])
def test_polygon_to_mask_retains_nonfinite_vertex_raster(vertex: float) -> None:
    """Warn while retaining the legacy raster for a non-finite vertex."""
    polygon = np.array([[1, 1], [5, 1], [5, 5], [vertex, 5]])
    expected = np.zeros((10, 10), dtype=np.uint8)
    with np.errstate(invalid="ignore"):
        cv2.fillPoly(expected, [polygon.astype(np.int32)], color=(1,))

    with (
        np.errstate(invalid="ignore"),
        pytest.warns(SupervisionWarnings, match=r"0\.34\.0.*ValueError.*0\.37\.0"),
    ):
        mask = polygon_to_mask(polygon, resolution_wh=(10, 10))

    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("vertex", [np.nan, np.inf, -np.inf])
def test_short_nonfinite_polygon_warns_and_returns_empty(vertex: float) -> None:
    """Short non-finite polygons warn without attempting an invalid cast."""
    polygon = np.array([[vertex, 1.0]])

    with (
        np.errstate(invalid="raise"),
        pytest.warns(SupervisionWarnings, match=r"0\.34\.0.*ValueError.*0\.37\.0"),
    ):
        mask = polygon_to_mask(polygon, resolution_wh=(8, 8))

    np.testing.assert_array_equal(mask, np.zeros((8, 8), dtype=np.uint8))


def test_polygon_to_mask_accepts_list_of_vertices() -> None:
    """A Python list of [x, y] vertices produces the same mask as an ndarray.

    Uses an asymmetric polygon on a non-square canvas so a mask with the right pixel
    count but wrong placement (or a swapped x/y axis) would fail.
    """
    vertices = [[1, 2], [7, 2], [7, 5], [1, 5]]
    list_mask = polygon_to_mask(vertices, resolution_wh=(9, 6))
    ndarray_mask = polygon_to_mask(np.array(vertices), resolution_wh=(9, 6))
    assert list_mask.shape == (6, 9)
    assert list_mask.dtype == np.uint8
    np.testing.assert_array_equal(list_mask, ndarray_mask)


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param([], id="empty-vertex-list"),
        # Every internal caller passes ndarrays, so this pins the (0, 2) shape the
        # literal `[]` case does not cover.
        pytest.param(np.empty((0, 2)), id="empty-ndarray"),
        # A 1- or 2-vertex "polygon" encloses no area; without the
        # MIN_POLYGON_POINT_COUNT guard it drew a stray pixel or a bare line instead
        # of the documented empty result.
        pytest.param(np.array([[3, 3]]), id="single-vertex"),
        pytest.param(np.array([[3, 3], [5, 5]]), id="two-vertices"),
    ],
)
def test_polygon_to_mask_with_fewer_than_three_vertices_returns_zeros(
    polygon: Any,
) -> None:
    """Polygons of fewer than three vertices return an all-zero mask of that size."""
    mask = polygon_to_mask(polygon, resolution_wh=(8, 8))
    assert mask.shape == (8, 8)
    assert mask.dtype == np.uint8
    assert mask.sum() == 0


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param(((1, 1), (5, 1), (5, 5), (1, 5)), id="tuple-of-tuples"),
        pytest.param(
            np.array([[1, 1], [5, 1], [5, 5], [1, 5]], dtype=np.float64),
            id="float-dtype-ndarray",
        ),
    ],
)
def test_polygon_to_mask_accepts_non_list_array_like(
    polygon: npt.NDArray[np.number],
) -> None:
    """Tuple input and non-default numeric dtypes are accepted, not just plain list.

    The widened type hint's whole purpose is non-ndarray, non-int input; a regression
    narrowing back to list-only or int-only would leave CI green if only list input were
    tested.
    """
    mask = polygon_to_mask(polygon, resolution_wh=(8, 8))
    assert mask.sum() == 25


@pytest.mark.parametrize(
    ("polygon", "match"),
    [
        pytest.param(5, "Polygon must have shape", id="scalar"),
        pytest.param([1, 2, 3, 4], "Polygon must have shape", id="flat-1d-list"),
        pytest.param(np.zeros((3, 3)), "Polygon must have shape", id="n-by-3-array"),
        pytest.param(
            [[1, 2], [3]],
            "inhomogeneous shape|Polygon must have shape",
            id="ragged-nested-list",
        ),
        pytest.param(
            [["a", "b"], ["c", "d"]],
            "Polygon must have shape",
            id="non-numeric-strings",
        ),
    ],
)
def test_polygon_to_mask_rejects_malformed_input(polygon: Any, match: str) -> None:
    """Malformed polygon input raises ValueError instead of a raw OpenCV/NumPy error.

    A scalar, flat 1-D list, wrong-width array, ragged nested list, or non-numeric dtype
    is not a valid (N, 2) polygon and must fail loud with a clear message rather than an
    opaque assertion or crash.
    """
    with pytest.raises(ValueError, match=match):
        polygon_to_mask(polygon, resolution_wh=(8, 8))


# ---------------------------------------------------------------------------
# mask_to_polygons
# ---------------------------------------------------------------------------


def _region_mask(
    shape: tuple[int, int],
    filled: list[tuple[slice, slice]],
    cleared: tuple[tuple[slice, slice], ...] = (),
) -> npt.NDArray[np.bool_]:
    """Build boolean mask with `filled` regions set and `cleared` regions unset."""
    mask = np.zeros(shape, dtype=bool)
    for region in filled:
        mask[region] = True
    for region in cleared:
        mask[region] = False
    return mask


@pytest.mark.parametrize(
    ("mask", "expected_count"),
    [
        pytest.param(_region_mask((20, 20), []), 0, id="all-false-mask"),
        pytest.param(
            _region_mask((20, 20), [(slice(4, 16), slice(4, 16))]),
            1,
            id="single-connected-region",
        ),
        pytest.param(
            _region_mask(
                (30, 60),
                [(slice(2, 8), slice(2, 8)), (slice(2, 8), slice(30, 36))],
            ),
            2,
            id="two-disconnected-blobs",
        ),
        # Outer contour plus one polygon for the hole.
        pytest.param(
            _region_mask(
                (20, 20),
                [(slice(2, 18), slice(2, 18))],
                cleared=((slice(7, 13), slice(7, 13)),),
            ),
            2,
            id="hole-contour-as-extra-polygon",
        ),
    ],
)
def test_mask_to_polygons_returns_one_polygon_per_contour_of_three_points(
    mask: npt.NDArray[np.bool_], expected_count: int
) -> None:
    """Each contour of at least three points becomes one (N, 2) polygon."""
    result = mask_to_polygons(mask)

    assert isinstance(result, list)
    assert len(result) == expected_count
    assert all(polygon.shape[1] == 2 for polygon in result)


@pytest.fixture
def crop_small_masks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the small test masks use the contour-search crop."""
    monkeypatch.setattr(
        "supervision.detection.shapes.converters._CONTOUR_CROP_MIN_PIXELS", 0
    )


def _whole_frame_polygons(mask: npt.NDArray[Any]) -> list[list[list[int]]]:
    """Return the polygons of a contour search over the whole frame, as lists."""
    return [
        np.squeeze(contour, axis=1).tolist()
        for contour in cv2.find_contours(mask.astype(np.uint8))
        if contour.shape[0] >= MIN_POLYGON_POINT_COUNT
    ]


class TestMaskToPolygonsContourCrop:
    """Contour search limited to a padded box around large masks."""

    @pytest.mark.usefixtures("crop_small_masks")
    @pytest.mark.parametrize(
        "mask",
        [
            pytest.param(
                _region_mask((40, 50), [(slice(8, 20), slice(12, 30))]), id="interior"
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(0, 6), slice(0, 9))]),
                id="top-left-corner",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(10, 20), slice(44, 50))]),
                id="right-edge",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(34, 40), slice(10, 20))]),
                id="bottom-edge",
            ),
            # Box origin has exactly one zero component: x on the left, y on top.
            pytest.param(
                _region_mask((40, 50), [(slice(10, 20), slice(0, 6))]),
                id="left-edge",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(0, 6), slice(20, 30))]),
                id="top-edge",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(5, 6), slice(7, 8))]), id="one-pixel"
            ),
            pytest.param(
                _region_mask(
                    (40, 50),
                    [(slice(10, 30), slice(10, 30))],
                    cleared=((slice(15, 25), slice(15, 25)),),
                ),
                id="hole",
            ),
            pytest.param(
                _region_mask(
                    (40, 50),
                    [(slice(1, 5), slice(2, 6)), (slice(33, 38), slice(40, 47))],
                ),
                id="two-far-apart",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(0, 40), slice(0, 50))]), id="whole-frame"
            ),
            pytest.param(
                _region_mask(
                    (40, 50),
                    [(slice(8, 12), slice(10, 14)), (slice(8, 12), slice(20, 24))],
                ),
                id="two-nearby",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(8, 20), slice(12, 30))])[::-1, ::-1],
                id="flipped-view",
            ),
            pytest.param(
                _region_mask((40, 100), [(slice(8, 20), slice(24, 60))])[:, ::2],
                id="strided-view",
            ),
            pytest.param(
                np.ma.array(
                    _region_mask((40, 50), [(slice(8, 12), slice(20, 25))]),
                    mask=_region_mask((40, 50), [(slice(8, 12), slice(20, 25))]),
                ),
                id="masked-array",
            ),
            pytest.param(np.zeros((0, 5), dtype=bool), id="zero-height"),
            pytest.param(np.zeros((5, 0), dtype=bool), id="zero-width"),
            pytest.param(
                _region_mask((40, 50), [(slice(8, 20), slice(12, 30))]).astype(np.uint8)
                * 255,
                id="uint8",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(8, 20), slice(12, 30))])[
                    ..., np.newaxis
                ],
                id="single-channel-3d",
                # The NumPy fallback rejects 3-D masks, as it did before the crop.
                marks=pytest.mark.skipif(
                    not cv2._IS_CV2_AVAILABLE, reason="3-D masks need OpenCV"
                ),
            ),
        ],
    )
    def test_matches_whole_frame_search(
        self,
        mask: npt.NDArray[np.bool_],
    ) -> None:
        """Polygons equal a whole-frame contour search, in frame coordinates."""
        expected = _whole_frame_polygons(mask)

        result = mask_to_polygons(mask)

        assert [polygon.tolist() for polygon in result] == expected
        assert all(polygon.dtype == np.int32 for polygon in result)

    @pytest.mark.parametrize(
        ("mask", "min_pixels", "searched_shape"),
        [
            pytest.param(
                _region_mask((40, 50), [(slice(8, 12), slice(20, 25))]),
                0,
                (6, 7),
                id="crop",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(0, 30), slice(0, 40))]),
                0,
                (40, 50),
                id="over-half-frame",
            ),
            pytest.param(
                _region_mask((40, 50), [(slice(8, 12), slice(20, 25))]),
                2001,
                (40, 50),
                id="small-frame",
            ),
            pytest.param(
                _region_mask((256, 256), [(slice(1, 127), slice(None))]),
                None,
                (128, 256),
                id="real-cutoff-exactly-half-frame",
            ),
            pytest.param(
                _region_mask((256, 256), [(slice(1, 128), slice(None))]),
                None,
                (256, 256),
                id="real-cutoff-one-row-over-half",
            ),
        ],
    )
    def test_searches_only_padded_box_when_it_pays(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mask: npt.NDArray[np.bool_],
        min_pixels: int | None,
        searched_shape: tuple[int, int],
    ) -> None:
        """The search sees the padded box, or the whole frame when a crop can't pay."""
        find_contours = Mock(wraps=cv2.find_contours)
        monkeypatch.setattr(cv2, "find_contours", find_contours)
        # None keeps the real thresholds: a 256x256 frame is exactly the minimum size.
        if min_pixels is not None:
            monkeypatch.setattr(
                "supervision.detection.shapes.converters._CONTOUR_CROP_MIN_PIXELS",
                min_pixels,
            )

        mask_to_polygons(mask)

        find_contours.assert_called_once()
        assert find_contours.call_args.args[0].shape == searched_shape

    @pytest.mark.usefixtures("crop_small_masks")
    def test_mask_on_every_edge_is_searched_whole(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A mask touching all four edges is searched whole without the bounds scan."""
        mask = _region_mask(
            (40, 50),
            [
                (slice(0, 1), slice(0, 50)),
                (slice(39, 40), slice(0, 50)),
                (slice(0, 40), slice(0, 1)),
                (slice(0, 40), slice(49, 50)),
            ],
        )
        true_bounds = Mock(wraps=_true_bounds)
        monkeypatch.setattr(
            "supervision.detection.shapes.converters._true_bounds", true_bounds
        )
        expected = _whole_frame_polygons(mask)

        result = mask_to_polygons(mask)

        true_bounds.assert_not_called()
        assert [polygon.tolist() for polygon in result] == expected

    @pytest.mark.usefixtures("crop_small_masks")
    def test_cropped_polygon_keeps_frame_coordinates(
        self,
    ) -> None:
        """A rectangle away from the origin keeps its frame coordinates."""
        mask = _region_mask((40, 50), [(slice(8, 12), slice(20, 25))])

        result = mask_to_polygons(mask)

        assert [polygon.tolist() for polygon in result] == [
            [[20, 8], [20, 11], [24, 11], [24, 8]]
        ]


@pytest.mark.parametrize(
    ("mask", "expected_box"),
    [
        pytest.param(
            _region_mask((300, 400), [(slice(80, 120), slice(200, 250))]),
            (199, 79, 251, 121),
            id="interior-padded",
        ),
        pytest.param(
            _region_mask((300, 400), [(slice(0, 40), slice(0, 50))]),
            (0, 0, 51, 41),
            id="clamped-top-left",
        ),
        pytest.param(
            _region_mask((300, 400), [(slice(260, 300), slice(350, 400))]),
            (349, 259, 400, 300),
            id="clamped-bottom-right",
        ),
        pytest.param(
            _region_mask((300, 400), [(slice(0, 300), slice(0, 40))]),
            (0, 0, 41, 300),
            id="three-edges-cropped",
        ),
        pytest.param(
            _region_mask(
                (300, 400),
                [
                    (slice(0, 1), slice(200, 201)),
                    (slice(299, 300), slice(200, 201)),
                    (slice(150, 151), slice(0, 1)),
                    (slice(150, 151), slice(399, 400)),
                ],
            ),
            (0, 0, 400, 300),
            id="all-four-edges",
        ),
        pytest.param(
            _region_mask((300, 400), [(slice(10, 250), slice(10, 300))]),
            (0, 0, 400, 300),
            id="box-over-half-frame",
        ),
        pytest.param(_region_mask((300, 400), []), None, id="large-empty"),
        pytest.param(_region_mask((30, 40), []), (0, 0, 40, 30), id="small-empty"),
    ],
)
def test_contour_search_box(
    mask: npt.NDArray[np.bool_], expected_box: tuple[int, int, int, int] | None
) -> None:
    """The box is the padded crop, the whole frame, or None for a large empty mask."""
    result = _contour_search_box(mask)

    assert result == expected_box


def test_mask_to_polygons_polygon_to_mask_round_trip() -> None:
    """mask_to_polygons -> polygon_to_mask recovers most of the original mask area."""
    h, w = 20, 20
    mask = np.zeros((h, w), dtype=bool)
    mask[3:14, 3:14] = True
    polygons = mask_to_polygons(mask)
    assert len(polygons) == 1
    recovered = polygon_to_mask(polygons[0], resolution_wh=(w, h)).astype(bool)
    intersection = (mask & recovered).sum()
    union = (mask | recovered).sum()
    iou = intersection / union
    assert iou > 0.9


# ---------------------------------------------------------------------------
# polygon_to_xyxy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("polygon", "expected"),
    [
        pytest.param(
            np.array([[1, 2], [5, 2], [5, 8], [1, 8]]),
            np.array([1, 2, 5, 8]),
            id="rectangle",
        ),
        pytest.param(
            np.array([[3, 3], [7, 1], [10, 6], [5, 9]]),
            np.array([3, 1, 10, 9]),
            id="irregular-quad",
        ),
        pytest.param(
            np.array([[4, 4]]),
            np.array([4, 4, 4, 4]),
            id="single-point",
        ),
        pytest.param(
            np.empty((0, 2), dtype=int),
            np.array([0, 0, 0, 0]),
            id="empty-polygon-int",
        ),
        pytest.param(
            np.empty((0, 2), dtype=np.float32),
            np.zeros(4, dtype=np.float32),
            id="empty-polygon-float32",
        ),
        pytest.param(
            [],
            np.array([0, 0, 0, 0]),
            id="empty-polygon-list",
        ),
    ],
)
def test_polygon_to_xyxy(
    polygon: npt.NDArray[np.number], expected: npt.NDArray[np.number]
) -> None:
    """polygon_to_xyxy returns the tight axis-aligned bounding box."""
    result = polygon_to_xyxy(polygon)
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
