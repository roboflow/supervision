"""Tests for image resizing, cropping, and pixel operations."""

from __future__ import annotations

from collections import UserList, deque
from collections.abc import Callable
from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
from functools import partial
from inspect import unwrap
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image, ImageChops

from supervision import _cv2 as cv2
from supervision._cv2._image import _resize
from supervision.draw.color import Color
from supervision.image.ops import (
    _blend_colors_inside_mask,
    _clip_xyxy_to_size,
    _color_for_canvas,
    _composite_bands_over_bgra,
    _composite_masked_over_bgra,
    _composite_over_bgra,
    _keep_single_channel_axis,
    _match_overlay_to_scene_channels,
    _opacity_alpha,
    _overlay_image,
    _python_size_wh,
    _true_bounds,
    _uint16_to_uint8_high_byte,
    crop_image,
    get_image_resolution_wh,
    grayscale_image,
    letterbox_image,
    resize_image,
    scale_image,
    tint_image,
)
from supervision.image.types import _is_bgra
from tests.helpers import (
    BrokenIterationList,
    ClassProxy,
    EndlessSequence,
    SelfNestingSequence,
    UnreadableClassArray,
    UnreadableDtypeArray,
    object_box_with_cell,
    peak_traced_bytes,
)


def _object_wrapped(value: Any) -> npt.NDArray[np.object_]:
    """Wrap a value in a zero-dimensional object array without NumPy unpacking it."""
    wrapper = np.empty((), dtype=object)
    wrapper[()] = value
    return wrapper


class _NoUfuncArray(np.ndarray):
    """Array subclass that refuses NumPy arithmetic."""

    __array_ufunc__ = None  # type: ignore[assignment]


class _Complex128Subclass(np.complex128):
    """Subclass of the NumPy complex scalar."""


class _EqualsComplex128(type):
    """Metaclass whose classes compare equal to `np.complex128`."""

    def __eq__(cls, other: object) -> bool:
        """Claim equality with `np.complex128`."""
        return other is np.complex128 or type.__eq__(cls, other)

    __hash__ = type.__hash__


class _EqualityArray(np.ndarray, metaclass=_EqualsComplex128):
    """Array subclass whose type passes an equality test for a complex scalar."""

    __array_ufunc__ = None  # type: ignore[assignment]


@pytest.mark.parametrize(
    ("input_shape", "result_shape", "expected_shape"),
    [
        pytest.param((2, 4, 1), (2, 4), (2, 4, 1), id="restore-singleton"),
        pytest.param((2, 4, 1), (2, 4, 1), (2, 4, 1), id="already-present"),
        pytest.param((2, 4), (2, 4), (2, 4), id="two-dimensional"),
        pytest.param((2, 4, 3), (2, 4, 3), (2, 4, 3), id="bgr"),
    ],
)
def test_keep_single_channel_axis_preserves_layout(
    input_shape: tuple[int, ...],
    result_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
) -> None:
    """Restore a dropped singleton channel while preserving values and storage."""
    image = np.zeros(input_shape, dtype=np.uint8)
    result = np.arange(np.prod(result_shape), dtype=np.uint8).reshape(result_shape)

    restored = _keep_single_channel_axis(result, image)

    assert restored.shape == expected_shape
    assert np.shares_memory(restored, result)
    np.testing.assert_array_equal(restored, result.reshape(expected_shape))


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        pytest.param((2, 4), False, id="grayscale"),
        pytest.param((2, 4, 1), False, id="grayscale-channel"),
        pytest.param((2, 4, 3), False, id="bgr"),
        pytest.param((2, 4, 4), True, id="bgra"),
        pytest.param((2, 4, 4, 1), False, id="higher-rank"),
    ],
)
def test_is_bgra_requires_three_axes_and_four_channels(
    shape: tuple[int, ...], expected: bool
) -> None:
    """Only a three-dimensional four-channel array has BGRA layout."""
    image = np.zeros(shape, dtype=np.uint8)

    result = _is_bgra(image)

    assert result is expected


class TestOpacityAlpha:
    @pytest.mark.parametrize("opacity", [0.0, -0.0, 0.1, 0.5, 1.0])
    def test_constant_matches_float32_fill(self, opacity: float) -> None:
        """Uniform coverage matches the original float32 fill bit for bit."""
        expected = np.full((2, 3, 1), opacity, dtype=np.float32)

        result = _opacity_alpha((2, 3), opacity)

        assert result.shape == expected.shape
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))

    @pytest.mark.parametrize("opacity", [0.0, -0.0, 0.1, 0.5, 1.0])
    def test_masked_matches_float32_multiply(self, opacity: float) -> None:
        """Boolean coverage matches the original float32 multiply bit for bit."""
        where = np.array([[True, False, True], [False, True, False]])
        expected = where[..., None].astype(np.float32) * opacity

        result = _opacity_alpha((2, 3), opacity, where=where)

        assert result.shape == expected.shape
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))

    def test_masked_preserves_numpy_scalar_promotion(self) -> None:
        """A NumPy scalar retains the original multiplication dtype and bits."""
        where = np.array([[True, False]])
        opacity = np.float64(0.1)
        expected = where[..., None].astype(np.float32) * opacity

        result = _opacity_alpha((1, 2), opacity, where=where)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result.view(np.uint8), expected.view(np.uint8))


def test_python_size_wh_converts_numpy_integer_dimensions() -> None:
    """Signed and unsigned NumPy dimensions become Python integers in width order."""
    resolution_wh = cast(tuple[int, int], (np.int16(640), np.uint64(427)))

    result = _python_size_wh(resolution_wh)

    assert result == (640, 427)
    assert type(result[0]) is type(result[1]) is int


@pytest.mark.parametrize(
    ("xyxy", "expected"),
    [
        pytest.param((1, 1, 4, 3), (1, 1, 4, 3), id="inside"),
        pytest.param((-2, -1, 4, 3), (0, 0, 4, 3), id="negative"),
        pytest.param((1, 1, 8, 6), (1, 1, 6, 4), id="beyond-edge"),
        pytest.param((-0.9, 1.9, 6.9, 3.9), (0, 1, 6, 3), id="fractional"),
        pytest.param((5, 3, 1, 0), (5, 3, 1, 0), id="reversed"),
    ],
)
def test_clip_xyxy_to_size_clips_and_truncates_each_coordinate(
    xyxy: tuple[float, float, float, float], expected: tuple[int, int, int, int]
) -> None:
    """Clipping preserves coordinate order and truncates after bounds checks."""
    resolution_wh = (6, 4)

    result = _clip_xyxy_to_size(xyxy, resolution_wh)

    assert result == expected


@pytest.mark.parametrize(
    ("pixels", "expected"),
    [
        pytest.param([(0, 0)], (0, 0, 1, 1), id="top-left-corner"),
        pytest.param([(3, 5)], (5, 3, 6, 4), id="bottom-right-corner"),
        pytest.param([(1, 2), (2, 4)], (2, 1, 5, 3), id="scattered-pixels"),
        pytest.param([(0, 0), (3, 5)], (0, 0, 6, 4), id="full-frame"),
    ],
)
def test_true_bounds_slices_non_zero_pixels(
    pixels: list[tuple[int, int]], expected: tuple[int, int, int, int]
) -> None:
    """The box has exclusive right and bottom edges, so it slices the pixels."""
    mask = np.zeros((4, 6), dtype=np.uint8)
    for row, column in pixels:
        mask[row, column] = 200

    result = _true_bounds(mask)

    assert result == expected
    assert result is not None
    x_min, y_min, x_max, y_max = result
    assert np.count_nonzero(mask[y_min:y_max, x_min:x_max]) == len(pixels)


def test_true_bounds_is_none_without_non_zero_pixels() -> None:
    """An empty mask has no box."""
    assert _true_bounds(np.zeros((4, 6), dtype=bool)) is None


class TestBlendColorsInsideMask:
    """Check in-place color blending across scene layouts."""

    @pytest.mark.parametrize("opacity", [0.5, 1.0])
    @pytest.mark.parametrize(
        "where",
        [
            pytest.param(np.ones((4, 6), dtype=bool), id="full-mask"),
            pytest.param(np.indices((4, 6)).sum(axis=0) % 2 == 0, id="partial-mask"),
            pytest.param(np.zeros((4, 6), dtype=bool), id="empty-mask"),
        ],
    )
    @pytest.mark.parametrize(
        ("backing_shape", "layout"),
        [
            pytest.param((4, 6, 3), lambda array: array, id="contiguous"),
            pytest.param((4, 6, 3), lambda array: array[::-1], id="flipped"),
            pytest.param((4, 12, 3), lambda array: array[:, ::2], id="strided"),
        ],
    )
    def test_writes_masked_pixels_through_scene_layout(
        self,
        backing_shape: tuple[int, int, int],
        layout: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]],
        where: npt.NDArray[np.bool_],
        opacity: float,
    ) -> None:
        """Only the selected pixels change in the scene and its backing array."""
        # Even values make the half-opacity blend exact, so it needs no rounding rule.
        backing_values = (np.arange(np.prod(backing_shape)) % 100) * 2
        backing = backing_values.astype(np.uint8).reshape(backing_shape)
        scene = layout(backing)
        color_values = (np.arange(scene.size) * 7 % 100) * 2
        colors = color_values.astype(np.uint8).reshape(scene.shape)
        blended = colors if opacity >= 1 else (scene // 2 + colors // 2)
        expected_scene = np.where(where[..., None], blended, scene).astype(np.uint8)
        expected_backing = backing.copy()
        layout(expected_backing)[...] = expected_scene

        _blend_colors_inside_mask(scene, where, colors, opacity)

        assert np.array_equal(scene, expected_scene)
        assert np.array_equal(backing, expected_backing)

    @pytest.mark.parametrize("opacity", [0.5, 1.0])
    @pytest.mark.parametrize("masked_scene", [True, False])
    def test_rejects_overlapping_masked_pixels_before_writing(
        self, opacity: float, masked_scene: bool
    ) -> None:
        """A visible pixel must never change a hidden pixel sharing its bytes."""
        backing = np.zeros(3, dtype=np.uint8)
        pixels = np.ndarray(
            shape=(1, 2, 3), dtype=np.uint8, buffer=backing, strides=(3, 0, 1)
        )
        masked = np.ma.array(pixels, mask=[[[False] * 3, [True] * 3]])
        scene = masked if masked_scene else pixels
        where = np.array([[True, masked_scene]])
        colors = np.full(scene.shape, 200, dtype=np.uint8)

        with pytest.raises(ValueError, match="overlapping"):
            _blend_colors_inside_mask(scene, where, colors, opacity)

        np.testing.assert_array_equal(backing, [0, 0, 0])

    @pytest.mark.parametrize("opacity", [0.5, 1.0])
    def test_rejects_scene_sharing_bytes_with_mask(self, opacity: float) -> None:
        """Writing a visible channel must never change the scene mask."""
        pixels = np.zeros((1, 2, 3), dtype=np.uint8)
        scene = np.ma.array(pixels, mask=pixels.view(bool))
        where = np.ones((1, 2), dtype=bool)
        colors = np.full(scene.shape, 200, dtype=np.uint8)

        with pytest.raises(ValueError, match="overlapping"):
            _blend_colors_inside_mask(scene, where, colors, opacity)

        assert not pixels.any()
        assert not scene.mask.any()


@pytest.mark.parametrize("scene_alpha", [0, 6, 127, 130, 255])
@pytest.mark.parametrize("opacity", [0.0, 0.1, 0.5, 0.75, 1.0])
def test_sparse_bgra_matches_full_region_rounding(
    scene_alpha: int, opacity: float
) -> None:
    """A sparse mask uses the full BGRA region when alpha promotes to float64."""
    scene = np.full((1, 16, 4), (30, 40, 1, scene_alpha), dtype=np.uint8)
    overlay = np.full((1, 16, 3), (150, 100, 50), dtype=np.uint8)
    mask = np.zeros((1, 16), dtype=bool)
    mask[0, 0] = True
    coverage = np.float64(opacity)
    alpha = mask[..., None].astype(np.float32) * coverage
    weight = (1 - alpha) * (scene[..., 3:].astype(np.float32) / 255.0)
    combined = alpha + weight
    colors = scene[..., :3].astype(np.float32)
    np.divide(
        alpha * overlay + weight * colors, combined, out=colors, where=combined > 0
    )
    expected = cv2.convertScaleAbs(np.dstack([colors, combined * 255.0]))
    # NumPy 1.x can keep a float64 scalar times a float32 array in float32.
    expected_shape = scene.shape if alpha.dtype == np.float64 else (1, 1, 4)

    with patch.object(cv2, "convertScaleAbs", wraps=cv2.convertScaleAbs) as convert:
        _composite_masked_over_bgra(scene, overlay, mask, coverage)

    convert.assert_called_once()
    assert convert.call_args.args[0].shape == expected_shape
    np.testing.assert_array_equal(scene, expected)


def test_uint16_to_uint8_keeps_high_byte_across_full_range() -> None:
    """Each block of 256 consecutive samples reduces to the same 8-bit value."""
    values = np.arange(65536, dtype=np.uint16)
    expected = np.repeat(np.arange(256, dtype=np.uint8), 256)

    result = _uint16_to_uint8_high_byte(values)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("channels", "expected"),
    [
        pytest.param(1, (22,), id="gray-luminance"),
        pytest.param(3, (10, 20, 30), id="bgr-identity"),
        pytest.param(4, (10, 20, 30, 255), id="bgra-opaque"),
    ],
)
def test_match_overlay_to_scene_channels_with_draw_image_layouts(
    channels: int, expected: tuple[int, ...]
) -> None:
    """A BGR view from a BGRA overlay retains pixels in each drawing layout."""
    image = np.full((2, 3, 4), (10, 20, 30, 0), dtype=np.uint8)
    roi = np.empty((2, 3, channels), dtype=np.uint8)
    expected_pixels = np.full(roi.shape, expected, dtype=np.uint8)

    result = _match_overlay_to_scene_channels(image[..., :3], roi)

    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, expected_pixels)


def test_resize_image_for_opencv_image() -> None:
    """Resizing a NumPy image with kept aspect ratio fits it within the target."""
    # given
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    expected_result = np.zeros((768, 1024, 3), dtype=np.uint8)

    # when
    result = resize_image(
        image=image,
        resolution_wh=(1024, 1024),
        keep_aspect_ratio=True,
    )

    # then
    assert result.shape == expected_result.shape, (
        "Expected output shape to be (w, h): (1024, 768)"
    )
    assert np.allclose(result, expected_result)


def test_resize_image_for_pillow_image() -> None:
    # given
    image = Image.new(mode="RGB", size=(640, 480), color=(0, 0, 0))
    expected_result = Image.new(mode="RGB", size=(1024, 768), color=(0, 0, 0))

    # when
    result = resize_image(
        image=image,
        resolution_wh=(1024, 1024),
        keep_aspect_ratio=True,
    )

    # then
    assert result.size == (1024, 768), "Expected output shape to be (w, h): (1024, 768)"
    difference = ImageChops.difference(result, expected_result)
    assert difference.getbbox() is None, (
        "Expected no difference in resized image content as the image is all zeros"
    )


@pytest.mark.parametrize(
    ("image_hw", "resolution_wh", "expected_hw"),
    [
        pytest.param((480, 640), (1024, 1024), (768, 1024), id="landscape"),
        pytest.param((640, 480), (1024, 1024), (1024, 768), id="portrait"),
        pytest.param(
            (1080, 1920), (1000, 1000), (562, 1000), id="positive-fraction-truncates"
        ),
        pytest.param((8, 1200), (100, 100), (1, 100), id="height-would-round-to-zero"),
        pytest.param((1200, 8), (100, 100), (100, 1), id="width-would-round-to-zero"),
    ],
)
def test_resize_image_keeps_at_least_one_pixel_per_axis(
    image_hw: tuple[int, int],
    resolution_wh: tuple[int, int],
    expected_hw: tuple[int, int],
) -> None:
    """Aspect-ratio fitting never derives a zero-sized target."""
    # given
    image = np.zeros((*image_hw, 3), dtype=np.uint8)

    # when
    result = resize_image(
        image=image, resolution_wh=resolution_wh, keep_aspect_ratio=True
    )

    # then
    assert result.shape == (*expected_hw, 3)


class TestResizeImageKeepAspectRatio:
    @pytest.mark.parametrize("dtype", [np.uint8, np.int16])
    @pytest.mark.parametrize(
        ("image_hw", "expected_hw"),
        [
            pytest.param((200, 400), (60, 120), id="landscape"),
            pytest.param((400, 200), (120, 60), id="portrait"),
        ],
    )
    def test_numpy_integer_resolution_does_not_overflow(
        self, dtype: Any, image_hw: tuple[int, int], expected_hw: tuple[int, int]
    ) -> None:
        """NumPy integer target dimensions fit the image like Python integers."""
        image = np.zeros((*image_hw, 3), dtype=np.uint8)
        resolution = (dtype(120), dtype(120))

        result = resize_image(image, resolution, keep_aspect_ratio=True)

        assert result.shape == (*expected_hw, 3)

    def test_numpy_integer_resolution_without_aspect_ratio(self) -> None:
        """A NumPy integer target also works without aspect-ratio fitting."""
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        resolution = (np.uint8(120), np.uint8(100))

        result = resize_image(image, resolution)

        assert result.shape == (100, 120, 3)

    @pytest.mark.parametrize(
        ("image_hw", "resolution_wh", "expected_hw"),
        [
            pytest.param((427, 640), (640, 427), (427, 640), id="same-resolution"),
            pytest.param((427, 640), (640, 640), (427, 640), id="width-already-fits"),
            pytest.param((427, 640), (1280, 854), (854, 1280), id="double-resolution"),
            pytest.param((480, 245), (480, 480), (480, 245), id="height-already-fits"),
            pytest.param((93, 1), (1, 93), (93, 1), id="thin-strip"),
        ],
    )
    def test_keeps_whole_pixel_size_of_fitted_axis(
        self,
        image_hw: tuple[int, int],
        resolution_wh: tuple[int, int],
        expected_hw: tuple[int, int],
    ) -> None:
        """A target that fits the aspect ratio exactly loses no pixel on either axis."""
        # given
        image = np.zeros((*image_hw, 3), dtype=np.uint8)

        # when
        result = resize_image(
            image=image, resolution_wh=resolution_wh, keep_aspect_ratio=True
        )

        # then
        assert result.shape == (*expected_hw, 3)

    @pytest.mark.parametrize(
        "image_hw",
        [
            pytest.param((0, 0), id="zero-by-zero"),
            pytest.param((0, 10), id="zero-height"),
            pytest.param((10, 0), id="zero-width"),
        ],
    )
    def test_empty_image_raises_value_error(self, image_hw: tuple[int, int]) -> None:
        """Aspect-preserving resize rejects zero source width or height."""
        image = np.zeros((*image_hw, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="Resize dimensions must be positive"):
            resize_image(image=image, resolution_wh=(10, 10), keep_aspect_ratio=True)


@pytest.mark.parametrize(
    ("image_hw", "scale_factor", "expected_hw"),
    [
        pytest.param((100, 100), 0.5, (50, 50), id="shrink"),
        pytest.param((100, 100), 2.0, (200, 200), id="enlarge"),
        pytest.param((3, 3), 0.3, (1, 1), id="both-axes-would-round-to-zero"),
        pytest.param((40, 2), 0.25, (10, 1), id="one-axis-would-round-to-zero"),
    ],
)
def test_scale_image_keeps_at_least_one_pixel_per_axis(
    image_hw: tuple[int, int], scale_factor: float, expected_hw: tuple[int, int]
) -> None:
    """Scaling down never derives a zero-sized target."""
    # given
    image = np.zeros((*image_hw, 3), dtype=np.uint8)

    # when
    result = scale_image(image=image, scale_factor=scale_factor)

    # then
    assert result.shape == (*expected_hw, 3)


class TestScaleImage:
    @pytest.mark.parametrize(
        ("image_hw", "scale_factor", "expected_hw"),
        [
            pytest.param((720, 1280), 0.7, (504, 896), id="720p-at-0.7"),
            pytest.param((720, 1280), 0.35, (252, 448), id="720p-at-0.35"),
            pytest.param((100, 100), 0.29, (29, 29), id="square-at-0.29"),
            pytest.param((600, 600), 0.57, (342, 342), id="square-at-0.57"),
            pytest.param((100, 100), 0.255, (25, 25), id="fractional-rounds-down"),
            pytest.param((100, 100), 0.58, (58, 58), id="float-recovers-pixel"),
        ],
    )
    def test_keeps_whole_product_size(
        self,
        image_hw: tuple[int, int],
        scale_factor: float,
        expected_hw: tuple[int, int],
    ) -> None:
        """A whole product of size and factor is kept despite float error."""
        # given
        image = np.zeros((*image_hw, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=scale_factor)

        # then
        assert result.shape == (*expected_hw, 3)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("scale_factor", "expected_hw"),
        [
            pytest.param(np.complex128(0.58), (57, 115), id="complex128-scalar"),
            pytest.param(np.array(0.58 + 0j), (57, 115), id="complex128-zero-dim"),
            pytest.param(
                np.complex64(0.58),
                # Legacy promotion widens to complex128 and loses the pixel.
                (57, 115)
                if (1 * np.complex64(1)).dtype == np.complex128
                else (58, 116),
                id="complex64-scalar-promotion",
            ),
            pytest.param(np.array([0.58 + 0j]), (58, 116), id="one-element"),
            pytest.param(
                np.array([np.complex128(0.58)], dtype=object),
                (58, 116),
                id="object-one-element",
            ),
            pytest.param(
                _object_wrapped(np.array([0.58 + 0j])),
                (58, 116),
                id="object-wrapped-one-element",
            ),
            pytest.param(
                np.array(0.58 + 0j).view(_NoUfuncArray),
                (58, 116),
                id="subclass-zero-dim",
            ),
            pytest.param(
                np.array(0.58 + 0j).view(_EqualityArray),
                (58, 116),
                id="type-equals-complex128",
            ),
            pytest.param(_Complex128Subclass(0.58), (58, 116), id="scalar-subclass"),
        ],
    )
    def test_complex_factor_size(
        self, scale_factor: Any, expected_hw: tuple[int, int]
    ) -> None:
        """Skip rounding correction for plain NumPy complex factors."""
        # given
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=scale_factor)

        # then
        assert result.shape == (*expected_hw, 3)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(np.float16(1), id="float16"),
            pytest.param(np.float32(1), id="float32"),
        ],
    )
    def test_preserves_size_at_numpy_unity(
        self, scale_factor: np.float16 | np.float32
    ) -> None:
        """A NumPy scalar factor of one preserves each axis."""
        # given
        image = np.zeros((9, 13, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=cast(float, scale_factor))

        # then
        assert result.shape == (9, 13, 3)

    def test_truncates_genuine_fraction_near_integer(self) -> None:
        """A genuinely fractional size below a whole pixel is truncated."""
        # given
        image = np.zeros((720, 1280, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=0.9999999999999)

        # then
        assert result.shape == (719, 1279, 3)

    @pytest.mark.parametrize(
        "factor",
        [
            pytest.param(np.float16(0.5), id="float16"),
            pytest.param(np.float32(0.5), id="float32"),
        ],
    )
    def test_fractional_numpy_scale_factor(
        self, factor: np.float16 | np.float32
    ) -> None:
        """Fractional NumPy scalar factors scale each dimension without error."""
        # given
        image = np.zeros((9, 13, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=cast(float, factor))

        # then
        assert result.shape == (4, 6, 3)

    def test_truncates_exact_product_one_step_below_integer(self) -> None:
        """An exact product one binary64 step below a whole pixel is truncated."""
        # given
        image = np.zeros((2, 2, 3), dtype=np.uint8)

        # when
        result = scale_image(image=image, scale_factor=0.9999999999999999)

        # then
        assert result.shape == (1, 1, 3)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(False, id="bool-false"),
            pytest.param(np.bool_(False), id="numpy-bool-false"),
            pytest.param(1 + 1j, id="complex"),
            pytest.param(np.complex64(1 + 1j), id="numpy-complex-imaginary"),
            pytest.param("2.0", id="string"),
            pytest.param(np.array("2"), id="text-array"),
            pytest.param(np.timedelta64(1, "s"), id="timedelta-seconds"),
            pytest.param(np.timedelta64("NaT", "ns"), id="timedelta-nat"),
            pytest.param(np.ma.masked, id="masked-constant"),
            pytest.param(np.ma.array(2.0, mask=True), id="masked-scalar"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="pos-inf"),
            pytest.param(float("-inf"), id="neg-inf"),
            pytest.param(Decimal("NaN"), id="decimal-nan"),
            pytest.param(Decimal("sNaN"), id="decimal-snan"),
            pytest.param(Decimal("Infinity"), id="decimal-inf"),
            pytest.param(Decimal("-1"), id="decimal-negative"),
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0, id="negative"),
        ],
    )
    def test_rejects_invalid_scale_factor(self, scale_factor: Any) -> None:
        """Non-real, boolean, non-finite, and non-positive factors raise ValueError."""
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="Scale factor must be"):
            scale_image(image=image, scale_factor=scale_factor)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(np.timedelta64(0, "ns"), id="zero-nanoseconds"),
            pytest.param(np.timedelta64(-2, "ns"), id="negative-nanoseconds"),
            pytest.param(np.bool_(False), id="numpy-false"),
        ],
    )
    def test_invalid_deprecated_type_raises_without_warning(
        self, scale_factor: Any, recwarn: pytest.WarningsRecorder
    ) -> None:
        """A non-positive factor of a deprecated type fails and warns of nothing."""
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="Scale factor must be"):
            scale_image(image=image, scale_factor=scale_factor)

        assert list(recwarn) == []

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(True, id="bool"),
            pytest.param(np.bool_(True), id="numpy-bool"),
            pytest.param(np.array(True), id="zero-dim-bool-array"),
            pytest.param(np.array([True]), id="one-element-bool-array"),
            pytest.param(np.complex64(1), id="numpy-complex"),
            pytest.param(np.timedelta64(1, "ns"), id="timedelta-nanosecond"),
            pytest.param(np.timedelta64(1, "ps"), id="timedelta-picosecond"),
            pytest.param(np.timedelta64(1, "Y"), id="timedelta-year"),
            pytest.param(np.timedelta64(1), id="timedelta-generic"),
            pytest.param(
                np.timedelta64(1, cast(Any, "2ns")), id="timedelta-multiple-ticks"
            ),
            pytest.param(np.array(np.timedelta64(1, "ns")), id="timedelta-array"),
        ],
    )
    def test_deprecated_scale_factors_keep_scaling_like_one(
        self, scale_factor: Any
    ) -> None:
        """Boolean, real NumPy complex and nanosecond factors scale as in 0.34.1."""
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)

        result = scale_image(image=image, scale_factor=scale_factor)

        np.testing.assert_array_equal(result, image)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(Decimal("0.5"), id="decimal-half"),
            pytest.param(Fraction(1, 2), id="fraction-half"),
            pytest.param(_object_wrapped(np.array(0.5)), id="object-wrapped-array"),
        ],
    )
    def test_accepts_exact_real_scale_factors(self, scale_factor: Any) -> None:
        """Positive finite Decimal and Fraction factors scale cleanly."""
        image = np.zeros((8, 6, 3), dtype=np.uint8)

        result = scale_image(image=image, scale_factor=scale_factor)

        assert result.shape == (4, 3, 3)

    @pytest.mark.parametrize(
        "scale_factor",
        [
            pytest.param(10**1000, id="huge-int"),
            pytest.param(Decimal("1e10000"), id="huge-decimal"),
            pytest.param(Fraction(10**1000, 1), id="huge-fraction"),
        ],
    )
    def test_huge_finite_arbitrary_precision_factor_passes_validation(
        self, scale_factor: Any
    ) -> None:
        """Large finite int, Decimal, and Fraction factors are not rejected as inf."""
        from supervision.image.ops import _is_positive_finite_scale_factor

        assert _is_positive_finite_scale_factor(scale_factor)


def test_letterbox_image_for_extreme_aspect_ratio() -> None:
    """A strip too thin to scale into the target still fills the target resolution."""
    # given
    image = np.zeros((8, 1200, 3), dtype=np.uint8)

    # when
    result = letterbox_image(
        image=image, resolution_wh=(100, 100), color=(255, 255, 255)
    )

    # then
    assert result.shape == (100, 100, 3)
    assert np.array_equal(result[49], np.zeros((100, 3), dtype=np.uint8))
    assert np.all(result[:49] == 255)
    assert np.all(result[50:] == 255)


def test_letterbox_image_for_opencv_image() -> None:
    # given
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    expected_result = np.concatenate(
        [
            np.ones((128, 1024, 3), dtype=np.uint8) * 255,
            np.zeros((768, 1024, 3), dtype=np.uint8),
            np.ones((128, 1024, 3), dtype=np.uint8) * 255,
        ],
        axis=0,
    )

    # when
    result = letterbox_image(
        image=image, resolution_wh=(1024, 1024), color=(255, 255, 255)
    )

    # then
    assert np.allclose(result, expected_result), (
        "Expected output shape to be (w, h): "
        "(1024, 1024) with padding added top and bottom"
    )


def test_letterbox_image_for_grayscale_opencv_image() -> None:
    image = np.zeros((4, 6), dtype=np.uint8)
    expected_result = np.concatenate(
        [
            np.ones((2, 10), dtype=np.uint8) * 255,
            np.zeros((6, 10), dtype=np.uint8),
            np.ones((2, 10), dtype=np.uint8) * 255,
        ],
        axis=0,
    )

    result = letterbox_image(image=image, resolution_wh=(10, 10), color=(255, 255, 255))

    assert result.shape == (10, 10)
    assert np.array_equal(result, expected_result)


def test_letterbox_image_for_rgba_opencv_image() -> None:
    """RGBA input: padded alpha=0, interior alpha preserved, input array not mutated."""
    # given
    image = np.zeros((4, 6, 4), dtype=np.uint8)
    image[:, :, 3] = 128
    image_before = image.copy()

    # when
    result = letterbox_image(image=image, resolution_wh=(10, 10), color=(0, 0, 0))

    # then
    assert result.shape == (10, 10, 4)
    assert np.all(result[:2, :, 3] == 0), "padded top rows must have alpha=0"
    assert np.all(result[8:, :, 3] == 0), "padded bottom rows must have alpha=0"
    assert np.all(result[2:8, :, 3] == 128), "interior rows must preserve alpha"
    assert np.array_equal(image, image_before), "input must not be mutated"


def test_letterbox_image_for_pillow_image() -> None:
    # given
    image = Image.new(mode="RGB", size=(640, 480), color=(0, 0, 0))
    expected_result = Image.fromarray(
        np.concatenate(
            [
                np.ones((128, 1024, 3), dtype=np.uint8) * 255,
                np.zeros((768, 1024, 3), dtype=np.uint8),
                np.ones((128, 1024, 3), dtype=np.uint8) * 255,
            ],
            axis=0,
        )
    )

    # when
    result = letterbox_image(
        image=image, resolution_wh=(1024, 1024), color=(255, 255, 255)
    )

    # then
    assert result.size == (
        1024,
        1024,
    ), "Expected output shape to be (w, h): (1024, 1024)"
    difference = ImageChops.difference(result, expected_result)
    assert difference.getbbox() is None, (
        "Expected padding to be added top and bottom with padding added top and bottom"
    )


class TestLetterboxImage:
    def test_numpy_integer_resolution_preserves_fitted_image(self) -> None:
        """Letterboxing a landscape image keeps its expected central region."""
        image = np.full((100, 200, 3), 255, dtype=np.uint8)
        resolution = (np.uint8(120), np.uint8(120))

        result = letterbox_image(image, resolution)

        assert result.shape == (120, 120, 3)
        assert np.all(result[30:90] == 255)
        assert np.all(result[:30] == 0)
        assert np.all(result[90:] == 0)

    def test_keeps_source_pixels_when_width_already_fits(self) -> None:
        """A 640x427 image letterboxed to 640x640 is padded, not resampled."""
        # given
        image = np.random.default_rng(0).integers(
            0, 256, size=(427, 640, 3), dtype=np.uint8
        )

        # when
        result = letterbox_image(
            image=image, resolution_wh=(640, 640), color=(255, 255, 255)
        )

        # then
        assert np.array_equal(result[106:533], image)
        assert np.all(result[:106] == 255)
        assert np.all(result[533:] == 255)

    def test_numpy_integer_resolution_pads_with_python_ints(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NumPy integer target sizes reach the border backend as Python ints."""
        # given
        padding_types: list[type] = []
        original_copy_make_border = cv2.copyMakeBorder

        def recording_copy_make_border(
            image: npt.NDArray[np.uint8], *paddings: Any, **kwargs: Any
        ) -> Any:
            """Record the four padding types while retaining the original behavior."""
            padding_types.extend(type(padding) for padding in paddings[:4])
            return original_copy_make_border(image, *paddings, **kwargs)

        monkeypatch.setattr(cv2, "copyMakeBorder", recording_copy_make_border)
        image = np.zeros((100, 200, 3), dtype=np.uint8)

        # when
        letterbox_image(image, (np.uint64(120), np.uint64(120)))

        # then
        assert padding_types == [int] * 4


@pytest.mark.parametrize(
    "resize",
    [
        pytest.param(partial(resize_image, keep_aspect_ratio=True), id="resize-fit"),
        pytest.param(partial(resize_image, keep_aspect_ratio=False), id="resize-exact"),
        pytest.param(letterbox_image, id="letterbox"),
    ],
)
@pytest.mark.parametrize(
    "size_type",
    [
        pytest.param(int, id="python-int"),
        pytest.param(np.int16, id="int16"),
        pytest.param(np.int32, id="int32"),
        pytest.param(np.int64, id="int64"),
        pytest.param(np.uint64, id="uint64"),
    ],
)
@pytest.mark.parametrize(
    "image_shape",
    [
        pytest.param((20, 30), id="gray-2d"),
        pytest.param((20, 30, 1), id="gray-3d"),
        pytest.param((20, 30, 3), id="bgr"),
        pytest.param((20, 30, 4), id="bgra"),
    ],
)
def test_resize_and_letterbox_match_python_integer_sizes(
    resize: Callable[[npt.NDArray[np.uint8], tuple[int, int]], npt.NDArray[np.uint8]],
    size_type: Callable[[int], Any],
    image_shape: tuple[int, ...],
) -> None:
    """Integer size pairs produce identical pixels, shape, and dtype."""
    # given
    image = np.random.default_rng(42).integers(0, 256, size=image_shape, dtype=np.uint8)
    width, height = 40, 30
    expected = resize(image, (width, height))
    resolution_wh = (size_type(width), size_type(height))

    # when
    result = resize(image, resolution_wh)

    # then
    assert result.shape == expected.shape
    assert tuple(map(type, result.shape)) == tuple(map(type, expected.shape))
    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)


class TestResizeTranslucentBgraImage:
    def test_fallback_float_resize_keeps_rows_across_blocks(self) -> None:
        """A float resize preserves each row across the block boundary."""
        image = np.arange(600 * 512 * 4, dtype=np.float32).reshape(600, 512, 4)

        result = _resize(image, (512, 600))

        np.testing.assert_array_equal(result, image)

    def test_zero_alpha_output_keeps_plain_resized_color(self) -> None:
        """Pixels whose alpha rounds to zero retain their plain-resized color."""
        image = np.array([[(0, 0, 255, 0), (0, 255, 0, 1)]], dtype=np.uint8)
        plain = cv2.resize(image, (4, 2), interpolation=cv2.INTER_LINEAR)

        result = resize_image(image, (4, 2))

        transparent = result[..., 3] == 0
        np.testing.assert_array_equal(result[transparent, :3], plain[transparent, :3])

    def test_identity_resize_preserves_all_pixels(self) -> None:
        """A same-size resize preserves even colors under transparent pixels."""
        image = np.array([[(10, 20, 30, 0), (40, 50, 60, 1)]], dtype=np.uint8)

        result = resize_image(image, (2, 1))

        np.testing.assert_array_equal(result, image)

    @pytest.mark.parametrize(
        "resize",
        [
            pytest.param(lambda image: scale_image(image, 2.0), id="scale-image"),
            pytest.param(
                lambda image: resize_image(image, (16, 16)), id="resize-image"
            ),
        ],
    )
    def test_edges_keep_visible_color(
        self, resize: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]]
    ) -> None:
        """Edge pixels blend visible colors, not the one under transparent pixels."""
        # given
        image = np.zeros((8, 8, 4), dtype=np.uint8)
        image[..., 2] = 255
        image[:, 4:] = (0, 255, 0, 255)

        # when
        result = resize(image)

        # then
        visible = result[..., 3] > 0
        assert np.any(visible & (result[..., 3] < 255))
        assert np.all(result[visible][:, :3] == (0, 255, 0))


def test_tint_image_leaves_numpy_input_unchanged() -> None:
    """Tinting a NumPy image returns a tinted copy and leaves the input untouched."""
    # given
    image = np.full((4, 4, 3), 200, dtype=np.uint8)
    original = image.copy()

    # when
    result = tint_image(image=image, color=Color.RED, opacity=0.5)

    # then
    assert np.array_equal(image, original)
    assert not np.array_equal(result, original)


def test_tint_image_leaves_pillow_input_unchanged() -> None:
    """Tinting a Pillow image returns a tinted copy and leaves the input untouched."""
    # given
    image = Image.new(mode="RGB", size=(4, 4), color=(200, 200, 200))
    original = image.copy()

    # when
    result = tint_image(image=image, color=Color.RED, opacity=0.5)

    # then
    assert ImageChops.difference(image, original).getbbox() is None
    assert ImageChops.difference(result, original).getbbox() is not None


def test_tint_image_blends_towards_color() -> None:
    """Tinting at 0.5 opacity averages the image with the tint colour."""
    # given
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    # when
    result = tint_image(image=image, color=Color.WHITE, opacity=0.5)

    # then
    assert np.array_equal(result, np.full((2, 2, 3), 128, dtype=np.uint8))


def test_tint_image_accepts_grayscale_array() -> None:
    """A single-channel array is tinted in color instead of failing to broadcast the BGR
    overlay."""
    # given
    image = np.zeros((2, 2), dtype=np.uint8)

    # when
    result = tint_image(image=image, color=Color.WHITE, opacity=0.5)

    # then
    np.testing.assert_array_equal(result, np.full((2, 2, 3), 128, dtype=np.uint8))


@pytest.mark.parametrize(
    ("pixel", "opacity", "expected"),
    [
        pytest.param((0, 0, 0, 0), 0.25, (40, 100, 200, 64), id="transparent-black"),
        pytest.param(
            (255, 20, 90, 0), 0.25, (40, 100, 200, 64), id="transparent-hidden-color"
        ),
        pytest.param((20, 60, 100, 128), 0.25, (28, 76, 140, 160), id="translucent"),
        pytest.param((20, 60, 100, 255), 0.25, (25, 70, 125, 255), id="opaque"),
        pytest.param((20, 60, 100, 0), 0.0, (20, 60, 100, 0), id="zero-opacity"),
        pytest.param((20, 60, 100, 128), 1.0, (40, 100, 200, 255), id="full-opacity"),
    ],
)
def test_tint_image_accepts_bgra_array(
    pixel: tuple[int, ...], opacity: float, expected: tuple[int, ...]
) -> None:
    """Tint BGRA pixels using their alpha and preserve the input."""
    # given
    image = np.array([[pixel]], dtype=np.uint8)
    original = image.copy()

    # when
    result = tint_image(
        image=image, color=Color(r=200, g=100, b=40, a=17), opacity=opacity
    )

    # then
    np.testing.assert_array_equal(result, np.array([[expected]], dtype=np.uint8))
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize(
    "image",
    [
        pytest.param(Image.new("L", (2, 2), color=0), id="L-image"),
        pytest.param(Image.new("LA", (2, 2), color=(0, 255)), id="LA-image"),
    ],
)
def test_tint_image_accepts_grayscale_pillow_image(image: Image.Image) -> None:
    """A single-channel Pillow image is tinted in color and returned as RGB."""
    # when
    result = tint_image(image=image, color=Color.WHITE, opacity=0.5)

    # then
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (128, 128, 128)


@pytest.mark.parametrize(
    "opacity",
    [
        pytest.param(0.5 + 0j, id="complex"),
        pytest.param(np.complex64(0.5j), id="numpy-complex-imaginary"),
        pytest.param(np.timedelta64(1, "ns"), id="timedelta-nanoseconds"),
        pytest.param(np.timedelta64(1, "s"), id="timedelta-seconds"),
        pytest.param(np.timedelta64("NaT"), id="timedelta-nat"),
        pytest.param("0.5", id="string"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="pos-inf"),
        pytest.param(float("-inf"), id="neg-inf"),
        pytest.param(Decimal("NaN"), id="decimal-nan"),
        pytest.param(Decimal("sNaN"), id="decimal-snan"),
        pytest.param(Decimal("Infinity"), id="decimal-inf"),
        pytest.param(Decimal("1.00000000000000000001"), id="decimal-above-one"),
        pytest.param(-0.1, id="negative"),
        pytest.param(1.1, id="above-one"),
    ],
)
def test_tint_image_rejects_invalid_opacity(opacity: Any) -> None:
    """Opacities outside the supported real range raise ValueError."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="opacity must be"):
        tint_image(image=image, color=Color.RED, opacity=opacity)


@pytest.mark.parametrize(
    ("opacity", "expected"),
    [
        pytest.param(0, 0, id="integer-zero"),
        pytest.param(1, 255, id="integer-one"),
        pytest.param(Fraction(1, 2), 128, id="fraction"),
        pytest.param(Decimal("0.5"), 128, id="decimal"),
    ],
)
def test_tint_image_blends_exact_opacity(opacity: Any, expected: int) -> None:
    """Integer, Fraction, and Decimal opacities produce the expected blend."""
    image = np.zeros((1, 1, 3), dtype=np.uint8)

    result = tint_image(image=image, color=Color.WHITE, opacity=opacity)

    np.testing.assert_array_equal(result, np.full_like(image, expected))


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize(
    ("opacity", "expected_alpha"),
    [
        pytest.param(False, 0, id="boolean-zero"),
        pytest.param(True, 255, id="boolean-one"),
        pytest.param(np.bool_(True), 255, id="numpy-boolean"),
        pytest.param(np.complex64(0.5), 128, id="numpy-real-complex"),
        pytest.param(np.array(0.5), 128, id="zero-dimensional-array"),
        pytest.param(np.array([0.5]), 128, id="one-element-array"),
        pytest.param(Fraction(1, 2), 128, id="fraction"),
        pytest.param(Decimal("0.5"), 128, id="decimal"),
    ],
)
def test_tint_image_blends_exact_bgra_opacity(
    opacity: Any, expected_alpha: int
) -> None:
    """Exact and legacy BGRA opacities preserve transparent-pixel coverage."""
    image = np.zeros((1, 1, 4), dtype=np.uint8)

    result = tint_image(image=image, color=Color.BLACK, opacity=opacity)

    np.testing.assert_array_equal(result, [[[0, 0, 0, expected_alpha]]])


def test_tint_image_preserves_decimal_complement_under_low_precision() -> None:
    """The BGR blend does not depend on the caller's Decimal arithmetic context."""
    image = np.full((1, 1, 3), 100, dtype=np.uint8)
    opacity: Any = Decimal("0.15")

    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = True
        result = tint_image(image=image, color=Color.BLACK, opacity=opacity)

    np.testing.assert_array_equal(result, np.full_like(image, 85))


@pytest.mark.parametrize(
    ("opacity", "scale"),
    [
        pytest.param(Fraction(2**54 - 1, 2**54), 2**54, id="fraction"),
        pytest.param(Decimal("0.99999999999999999"), 10**17, id="decimal"),
    ],
)
def test_tint_image_preserves_exact_bgr_complement(opacity: Any, scale: int) -> None:
    """A positive original-image weight survives opacity rounding to one."""
    image = np.full((1, 1, 3), scale, dtype=np.float64)

    result = tint_image(image=image, color=Color.BLACK, opacity=opacity)

    np.testing.assert_array_equal(result, np.ones_like(image))


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant < 60,
    reason="This test needs a longdouble mantissa wide enough to cross the midpoint.",
)
def test_tint_image_rounds_wide_bgra_opacity_directly_to_float32() -> None:
    """Wide opacity just below the float32 midpoint yields alpha 127."""
    image = np.zeros((1, 1, 4), dtype=np.uint8)
    opacity = np.longdouble(0.5) - np.longdouble(2**-26) - np.longdouble(2**-60)

    result = tint_image(image=image, color=Color.BLACK, opacity=opacity)

    np.testing.assert_array_equal(result, [[[0, 0, 0, 127]]])


def test_grayscale_image_accepts_grayscale_array() -> None:
    """A single-channel array is broadcast to three channels instead of being fed to
    ``COLOR_BGR2GRAY``."""
    # given
    image = np.full((2, 2), 77, dtype=np.uint8)

    # when
    result = grayscale_image(image=image)

    # then
    np.testing.assert_array_equal(result, np.full((2, 2, 3), 77, dtype=np.uint8))


@pytest.mark.parametrize(
    "image",
    [
        pytest.param(Image.new("L", (2, 2), color=77), id="L-image"),
        pytest.param(Image.new("LA", (2, 2), color=(77, 255)), id="LA-image"),
    ],
)
def test_grayscale_image_accepts_grayscale_pillow_image(image: Image.Image) -> None:
    """A single-channel Pillow image is broadcast to three channels as RGB."""
    # when
    result = grayscale_image(image=image)

    # then
    assert result.mode == "RGB"
    assert result.getpixel((0, 0)) == (77, 77, 77)


def test_overlay_image_blends_rgba_with_float32_rounding() -> None:
    """RGBA overlay uses current float32 blend semantics."""
    # given
    image = np.full((1, 1, 3), 22, dtype=np.uint8)
    overlay = np.array([[[39, 39, 39, 60]]], dtype=np.uint8)
    expected = np.full((1, 1, 3), 26, dtype=np.uint8)

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(0, 0))

    # then
    np.testing.assert_array_equal(result, expected)


def test_overlay_image_crops_rgba_overlay_at_scene_boundary() -> None:
    """RGBA overlay is cropped when anchored outside scene bounds."""
    # given
    image = np.zeros((3, 3, 3), dtype=np.uint8)
    overlay = np.array(
        [
            [[1, 11, 21, 255], [2, 12, 22, 255], [3, 13, 23, 255]],
            [[4, 14, 24, 255], [5, 15, 25, 255], [6, 16, 26, 255]],
            [[7, 17, 27, 255], [8, 18, 28, 255], [9, 19, 29, 255]],
        ],
        dtype=np.uint8,
    )
    expected = np.zeros((3, 3, 3), dtype=np.uint8)
    expected[:2, :2] = overlay[1:, 1:, :3]

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(-1, -1))

    # then
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("image_shape", "overlay_shape"),
    [
        pytest.param((3, 3), (2, 2), id="2d-scene-2d-overlay"),
        pytest.param((3, 3, 1), (2, 2), id="channel-scene-2d-overlay"),
        pytest.param((3, 3, 1), (2, 2, 1), id="channel-scene-channel-overlay"),
    ],
)
def test_overlay_image_pastes_grayscale_overlay_on_grayscale_scene(
    image_shape: tuple[int, ...], overlay_shape: tuple[int, ...]
) -> None:
    """A grayscale overlay is pasted into a grayscale scene in the scene's layout."""
    # given
    image = np.zeros(image_shape, dtype=np.uint8)
    overlay = np.full(overlay_shape, 9, dtype=np.uint8)
    expected = np.zeros((3, 3), dtype=np.uint8)
    expected[1:, 1:] = 9

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(1, 1))

    # then
    assert result.shape == image_shape
    np.testing.assert_array_equal(result.reshape(3, 3), expected)


@pytest.mark.parametrize(
    "image_shape",
    [
        pytest.param((2, 2), id="2d-scene"),
        pytest.param((2, 2, 1), id="channel-scene"),
    ],
)
def test_overlay_image_blends_bgra_overlay_as_gray_on_grayscale_scene(
    image_shape: tuple[int, ...],
) -> None:
    """A BGRA overlay is blended into a grayscale scene as its gray luminance."""
    # given
    image = np.full(image_shape, 100, dtype=np.uint8)
    overlay = np.zeros((2, 2, 4), dtype=np.uint8)
    overlay[0] = (255, 255, 255, 255)
    overlay[1] = (255, 255, 255, 0)
    expected = np.array([[255, 255], [100, 100]], dtype=np.uint8)

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(0, 0))

    # then
    assert result.shape == image_shape
    np.testing.assert_array_equal(result.reshape(2, 2), expected)


@pytest.mark.parametrize(
    ("scene_alpha", "overlay_alpha", "expected"),
    [
        pytest.param(255, 60, (26, 255), id="opaque-scene-blends-like-bgr"),
        pytest.param(0, 60, (39, 60), id="transparent-scene-keeps-overlay-color"),
        pytest.param(100, 0, (22, 100), id="transparent-overlay-keeps-scene"),
        pytest.param(100, 255, (39, 255), id="opaque-overlay-is-opaque"),
    ],
)
def test_overlay_image_composites_bgra_overlay_over_bgra_scene(
    scene_alpha: int, overlay_alpha: int, expected: tuple[int, int]
) -> None:
    """A BGRA overlay composites over a BGRA scene with the "over" operator.

    The scene's hidden color counts only as far as the scene is opaque, so an overlay on
    a transparent scene keeps its own color.
    """
    # given
    image = np.full((1, 1, 4), (22, 22, 22, scene_alpha), dtype=np.uint8)
    overlay = np.array([[[39, 39, 39, overlay_alpha]]], dtype=np.uint8)
    expected_color, expected_alpha = expected

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(0, 0))

    # then
    assert result[0, 0].tolist() == [*(expected_color,) * 3, expected_alpha]


def test_overlay_image_on_opaque_bgra_scene_matches_bgr_scene() -> None:
    """On an opaque BGRA scene, colors equal the BGR-scene blend within rounding."""
    # given
    bgr = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    image = np.dstack([bgr, np.full((4, 4), 255, dtype=np.uint8)])
    overlay = np.full((4, 4, 4), (200, 100, 50, 0), dtype=np.uint8)
    overlay[..., 3] = np.arange(16, dtype=np.uint8).reshape(4, 4) * 17
    expected = _overlay_image(image=bgr.copy(), overlay=overlay, anchor=(0, 0))

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(0, 0))

    # then
    np.testing.assert_allclose(
        result[..., :3].astype(np.int16), expected.astype(np.int16), atol=1
    )
    np.testing.assert_array_equal(result[..., 3], 255)


@pytest.mark.parametrize(
    ("overlay_shape", "overlay_value", "expected_pixel"),
    [
        pytest.param((2, 2), 9, (9, 9, 9, 255), id="2d-overlay"),
        pytest.param((2, 2, 1), 9, (9, 9, 9, 255), id="channel-overlay"),
        pytest.param((2, 2, 3), (10, 20, 30), (10, 20, 30, 255), id="bgr-overlay"),
    ],
)
def test_overlay_image_pastes_overlay_without_alpha_opaque_on_bgra_scene(
    overlay_shape: tuple[int, ...],
    overlay_value: int | tuple[int, int, int],
    expected_pixel: tuple[int, int, int, int],
) -> None:
    """Grayscale and BGR overlays are pasted into BGRA scene with opaque alpha."""
    # given
    image = np.zeros((3, 3, 4), dtype=np.uint8)
    overlay = np.full(overlay_shape, overlay_value, dtype=np.uint8)
    expected = np.zeros((3, 3, 4), dtype=np.uint8)
    expected[1:, 1:] = expected_pixel

    # when
    result = _overlay_image(image=image, overlay=overlay, anchor=(1, 1))

    # then
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("image", "xyxy", "expected_size"),
    [
        # NumPy RGB
        (
            np.zeros((4, 6, 3), dtype=np.uint8),
            (2, 1, 5, 3),
            (3, 2),  # width = 5-2, height = 3-1
        ),
        # NumPy grayscale
        (
            np.zeros((5, 5), dtype=np.uint8),
            (1, 1, 4, 4),
            (3, 3),
        ),
        # Pillow RGB
        (
            Image.new("RGB", (6, 4), color=0),
            (2, 1, 5, 3),
            (3, 2),
        ),
        # Pillow grayscale
        (
            Image.new("L", (5, 5), color=0),
            (1, 1, 4, 4),
            (3, 3),
        ),
    ],
)
def test_crop_image(
    image: npt.NDArray[np.uint8] | Image.Image,
    xyxy: tuple[int, int, int, int],
    expected_size: tuple[int, int],
) -> None:
    """Cropping keeps the input image type and yields the expected size."""
    if isinstance(image, np.ndarray):
        cropped_array = crop_image(image=image, xyxy=xyxy)
        assert isinstance(cropped_array, np.ndarray)
        assert cropped_array.shape[1] == expected_size[0]  # width
        assert cropped_array.shape[0] == expected_size[1]  # height
    else:
        cropped_image = crop_image(image=image, xyxy=xyxy)
        assert isinstance(cropped_image, Image.Image)
        assert cropped_image.size == expected_size


class _UnmaskedBox(np.ndarray):
    """Represent a plain array that uses the mask attribute for other purposes."""

    _mask = None


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize(
    ("xyxy", "expected_yx"),
    [
        pytest.param((1, 1, 3, 2), (slice(1, 2), slice(1, 3)), id="inside"),
        pytest.param(
            np.array([1, 2, 5, 6]).view(_UnmaskedBox),
            (slice(2, 4), slice(1, 5)),
            id="unrelated-mask-attribute",
        ),
        pytest.param(
            np.ma.array([1, 1, 3, 2], mask=False),
            (slice(1, 2), slice(1, 3)),
            id="unmasked-array",
        ),
        pytest.param((-2, -1, 3, 3), (slice(0, 3), slice(0, 3)), id="negative"),
        pytest.param((2, 1, 9, 7), (slice(1, 4), slice(2, 6)), id="beyond-edge"),
        pytest.param(
            (1.5, 0.5, 3.5, 2.5), (slice(0, 2), slice(2, 4)), id="half-integer"
        ),
        pytest.param(
            np.array([[[1, 1, 3, 2]]]), (slice(1, 2), slice(1, 3)), id="rank-three"
        ),
        pytest.param(
            np.array([0, 0, 2 + 0j, 3]),
            (slice(0, 3), slice(0, 2)),
            id="zero-imaginary-part",
        ),
        pytest.param(
            np.array([0, 0, np.complex64(2), 3], dtype=object),
            (slice(0, 3), slice(0, 2)),
            id="object-zero-imaginary-part",
        ),
        pytest.param(
            (2, 1, np.inf, 3), (slice(1, 3), slice(2, 6)), id="positive-infinity"
        ),
        pytest.param(
            (-np.inf, 1, 4, 3), (slice(1, 3), slice(0, 4)), id="negative-infinity"
        ),
        pytest.param(
            np.array([1, -np.inf, 4, np.inf], dtype=np.longdouble),
            (slice(0, 4), slice(1, 4)),
            id="longdouble-infinity",
        ),
        pytest.param(
            (np.inf, 1, -np.inf, 3),
            (slice(1, 3), slice(6, 0)),
            id="inverted-infinite-bounds",
        ),
        pytest.param(
            np.array(
                [np.finfo(np.longdouble).min, 1, np.finfo(np.longdouble).max, 3],
                dtype=np.longdouble,
            ),
            (slice(1, 3), slice(0, 6)),
            id="finite-wide-bounds",
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
                reason="np.longdouble has the float64 range on this platform",
            ),
        ),
        pytest.param((7, 1, 9, 3), (slice(1, 3), slice(6, 6)), id="outside-empty"),
    ],
)
@pytest.mark.parametrize(
    ("make_image", "crop"),
    [
        pytest.param(np.asarray, crop_image, id="numpy"),
        pytest.param(Image.fromarray, crop_image, id="public-pillow"),
        pytest.param(Image.fromarray, unwrap(crop_image), id="direct-pillow"),
    ],
)
def test_crop_image_clips_coordinates(
    xyxy: npt.NDArray[np.number] | tuple[int | float, ...],
    expected_yx: tuple[slice, slice],
    make_image: Callable[[npt.NDArray[np.uint8]], Image.Image | npt.NDArray[np.uint8]],
    crop: Callable[..., Image.Image | npt.NDArray[np.uint8]],
) -> None:
    """Clip finite and infinite bounds to the same pixels and shape as a slice."""
    # given
    image_np = np.arange(24, dtype=np.uint8).reshape(4, 6)
    image = make_image(image_np)
    box = np.array(xyxy, subok=True)
    expected = image_np[expected_yx]

    # when
    cropped = crop(image, box)

    # then
    actual = np.asarray(cropped)
    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


class _ArrayBox(list[int]):
    """Provide coordinates only through a NumPy array protocol."""

    __iter__ = None  # type: ignore[assignment]


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param(UnreadableClassArray, id="unreadable-class"),
        pytest.param(UnreadableDtypeArray, id="unreadable-dtype"),
    ],
)
def test_crop_image_accepts_unmasked_array_subclass_box(
    kind: type[np.ndarray],
) -> None:
    """Crop with a box whose class or dtype cannot be read."""
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    box = np.array([1, 1, 3, 2]).view(kind)

    cropped = crop_image(image, box)

    np.testing.assert_array_equal(cropped, image[1:2, 1:3])


@pytest.mark.parametrize(
    "protocol", ["__array__", "__array_interface__", "__array_struct__"]
)
def test_crop_image_accepts_non_iterable_array_box(protocol: str) -> None:
    """Crop with coordinates read through the array protocol alone."""
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    coordinates = np.array([1, 1, 3, 2])
    box = _ArrayBox()
    setattr(box, protocol, getattr(coordinates, protocol))

    cropped = crop_image(image, box)

    np.testing.assert_array_equal(cropped, image[1:2, 1:3])


@pytest.mark.parametrize(
    "coordinates",
    [
        pytest.param([1, 1, 3, 2], id="list"),
        pytest.param((1, 1, 3, 2), id="tuple"),
        pytest.param(np.array([1, 1, 3, 2]), id="array"),
    ],
)
def test_crop_image_accepts_class_proxy_box(coordinates: Any) -> None:
    """Crop with a proxy that reports the class of the wrapped coordinates."""
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)
    box: Any = ClassProxy(coordinates)

    cropped = crop_image(image, box)

    np.testing.assert_array_equal(cropped, image[1:2, 1:3])


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
def test_crop_image_accepts_zero_imaginary_part_among_text() -> None:
    """Text in a coordinate list does not hide a real-valued complex coordinate."""
    image = np.arange(24, dtype=np.uint8).reshape(4, 6)

    xyxy: list[Any] = [0, 0, np.complex64(2), "3"]

    cropped = crop_image(image, xyxy)

    np.testing.assert_array_equal(cropped, image[0:3, 0:2])


class TestCropImageEmptyResult:
    @pytest.mark.parametrize("mode", ["RGB", "RGBA", "P", "L"])
    @pytest.mark.parametrize(
        ("xyxy", "expected_size"),
        [
            pytest.param((10, 10, 30, 10), (10, 0), id="zero-height"),
            pytest.param((10, 10, 10, 30), (0, 5), id="zero-width"),
        ],
    )
    def test_empty_pillow_crop_can_be_cropped_again(
        self, mode: str, xyxy: tuple[int, int, int, int], expected_size: tuple[int, int]
    ) -> None:
        """An empty Pillow crop remains valid input to another crop."""
        image = Image.new(mode, (60, 40))
        empty = crop_image(image=image, xyxy=xyxy)

        cropped = crop_image(image=empty, xyxy=(0, 0, 10, 5))

        assert isinstance(cropped, Image.Image)
        assert cropped.size == expected_size

    @pytest.mark.parametrize("mode", ["RGB", "RGBA", "P", "L"])
    @pytest.mark.parametrize(
        ("xyxy", "expected_size"),
        [
            pytest.param((-30, -30, -5, -5), (0, 0), id="outside-top-left"),
            pytest.param((70, 50, 90, 60), (0, 0), id="outside-bottom-right"),
            pytest.param((5, 5, 5, 5), (0, 0), id="zero-area"),
            pytest.param((10, 10, 30, 10), (20, 0), id="zero-height"),
        ],
    )
    def test_pillow_image_without_pixels_in_box_is_returned_empty(
        self, mode: str, xyxy: tuple[int, int, int, int], expected_size: tuple[int, int]
    ) -> None:
        """A Pillow crop with no pixels is empty, like the NumPy crop, not an error."""
        image = Image.new(mode, (60, 40))

        cropped = crop_image(image=image, xyxy=xyxy)

        assert isinstance(cropped, Image.Image)
        assert cropped.size == expected_size

    def test_numpy_image_without_pixels_in_box_is_returned_empty(self) -> None:
        """The NumPy crop keeps returning an empty array for the same boxes."""
        image = np.zeros((40, 60, 3), dtype=np.uint8)

        cropped = crop_image(image=image, xyxy=(-30, -30, -5, -5))

        assert cropped.shape == (0, 0, 3)

    @pytest.mark.parametrize("as_pillow", [False, True])
    def test_reversed_box_returns_zero_width(self, as_pillow: bool) -> None:
        """A reversed horizontal interval returns a zero-width crop."""
        # given
        image_np = np.arange(24, dtype=np.uint8).reshape(4, 6)
        xyxy = (5, 1, 2, 3)

        # when
        cropped = crop_image(Image.fromarray(image_np) if as_pillow else image_np, xyxy)

        # then
        assert np.asarray(cropped).shape == (2, 0)

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param((5, 1, 2, 3), id="reversed-x"),
            pytest.param((2, 3, 5, 1), id="reversed-y"),
            pytest.param((5, 3, 2, 1), id="reversed-both"),
        ],
    )
    def test_undecorated_pillow_crop_matches_numpy_for_reversed_box(
        self, xyxy: tuple[int, int, int, int]
    ) -> None:
        """A reversed Pillow crop preserves the NumPy slice dimensions."""
        crop = crop_image.__wrapped__  # type: ignore[attr-defined]
        pixels = np.arange(24, dtype=np.uint8).reshape(4, 6)
        image = Image.fromarray(pixels)
        left, top, right, bottom = xyxy
        expected_size = pixels[top:bottom, left:right].shape[::-1]

        cropped = crop(image, xyxy)

        assert isinstance(cropped, Image.Image)
        assert cropped.size == expected_size


@pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize("as_pillow", [False, True])
@pytest.mark.parametrize(
    "xyxy",
    [
        pytest.param((-(2**31) - 1, 0, 2**31 + 1, 3), id="past-int32"),
        pytest.param((-(2**32), 0, 2**32, 3), id="int32-wraparound"),
        pytest.param((-1e100, 0, 1e100, 3), id="large-float"),
        pytest.param(
            (Decimal("-1e400"), 0, Decimal("1e400"), 3), id="finite-decimal-overflow"
        ),
    ],
)
def test_clips_before_converting_to_integer(
    as_pillow: bool, xyxy: tuple[int | float | Decimal, ...]
) -> None:
    """Finite crop bounds outside int32 retain the image pixels without warnings."""
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    box = np.array(xyxy)

    if as_pillow:
        cropped = np.asarray(crop_image(image=Image.fromarray(pixels), xyxy=box))
    else:
        cropped = crop_image(image=pixels, xyxy=box)

    np.testing.assert_array_equal(cropped, pixels)


def _wrapped_crop_box(value: np.ndarray) -> np.ndarray:
    """Keep an array inside a scalar object wrapper at the right crop edge."""
    wrapper = np.empty((), dtype=object)
    wrapper[()] = value
    return np.array([0, 0, wrapper, 3], dtype=object)


@pytest.mark.parametrize(
    ("xyxy", "match"),
    [
        pytest.param([0, 0, 10], "exactly four values", id="three-coords"),
        pytest.param(
            BrokenIterationList([1, 2, 5, 6]), "exactly four", id="broken-iterator"
        ),
        pytest.param(SelfNestingSequence(), "exactly four", id="self-nesting"),
        pytest.param(
            object_box_with_cell(BrokenIterationList([1])),
            "finite numeric values",
            id="broken-list-cell",
        ),
        pytest.param(
            object_box_with_cell(EndlessSequence()),
            "finite numeric values",
            id="endless-sequence-cell",
        ),
        pytest.param(
            np.broadcast_to(np.uint8(0), (2**60,)).view(np.ma.MaskedArray),
            "exactly four values",
            id="broadcast-unmasked",
        ),
        pytest.param([0, 0, 10, 10, 20], "exactly four values", id="five-coords"),
        pytest.param([[0, 0], [10]], "exactly four", id="ragged-sequence"),
        pytest.param(
            np.ma.array([1, 2, 5, 6], mask=[True, False, False, False]),
            "masked",
            id="masked-box",
        ),
        pytest.param(
            [np.ma.masked, 2, 5, 6],
            "masked",
            id="masked-constant",
        ),
        pytest.param(
            _wrapped_crop_box(np.ma.array(np.array(7, dtype=object), mask=True)),
            "masked",
            id="wrapped-masked-object-coordinate",
        ),
        pytest.param(deque([np.ma.masked, 2, 5, 6]), "NaN", id="masked-deque"),
        pytest.param(
            [[[[np.ma.array([1, 2, 5, 6], mask=[True, False, False, False])]]]],
            "masked",
            id="deep-masked-box",
        ),
        pytest.param(
            UserList([np.ma.array(1, mask=True), 2, 5, 6]),
            "masked",
            id="masked-user-list",
        ),
        pytest.param(
            np.ma.array(np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=False),
            "exactly four values",
            id="structured-box",
        ),
        pytest.param(
            [np.ma.array(1, mask=True), 2, 5, 6], "masked", id="masked-scalar"
        ),
        pytest.param(
            np.array([np.ma.array(1, mask=True), 2, 5, 6], dtype=object),
            "masked",
            id="object-masked-scalar",
        ),
        pytest.param(
            [0, 0, 10 + 2j, 10], "finite real numeric values", id="complex-array"
        ),
        pytest.param(
            np.array([0, 0, 10 + 1j, 10], dtype=object),
            "finite real numeric values",
            id="object-array-complex-scalar",
        ),
        pytest.param(
            np.array([0, 0, np.complex64(10 + 1j), 10], dtype=object),
            "finite real numeric values",
            id="object-array-numpy-complex-scalar",
        ),
        pytest.param(
            np.array([0, 0, np.array(2 + 3j), 3], dtype=object),
            "finite real numeric values",
            id="object-array-complex-coordinate",
        ),
        pytest.param(
            _wrapped_crop_box(np.array(2 + 3j)),
            "finite real numeric values",
            id="nested-complex-coordinate",
        ),
        pytest.param(
            _wrapped_crop_box(np.array("NaT", dtype="timedelta64[s]")),
            "NaT",
            id="nested-timedelta-nat",
        ),
        pytest.param(
            np.array(["NaT", 0, 2, 3], dtype="timedelta64[s]"),
            "NaT",
            id="timedelta-nat",
        ),
        pytest.param(
            np.array([np.datetime64("NaT"), 0, 2, 3], dtype=object),
            "NaT",
            id="object-array-datetime-nat",
        ),
        pytest.param([0, 0, "bad", 10], "exactly four finite", id="non-numeric"),
        pytest.param([0, 0, 10**400, 10], "exactly four finite", id="float64-overflow"),
        pytest.param([np.nan, 0, 10, 10], "NaN", id="nan-coord"),
        pytest.param([np.nan, 0, np.inf, 10], "NaN", id="nan-with-infinity"),
    ],
)
def test_crop_image_rejects_invalid_xyxy(
    xyxy: Any,
    match: str,
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Reject malformed, masked, non-real, NaN and NaT bounds before slicing."""
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match=match):
        crop_image(image=image, xyxy=xyxy)

    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]
    mask_warnings = [
        w for w in recwarn if "converting a masked element" in str(w.message)
    ]
    assert match != "masked" or not mask_warnings


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        pytest.param(np.zeros((4, 6, 3), dtype=np.uint8), (6, 4), id="rgb"),
        pytest.param(np.zeros((10, 20), dtype=np.uint8), (20, 10), id="grayscale"),
    ],
)
def test_get_image_resolution_wh_for_array(
    image: npt.NDArray[np.uint8], expected: tuple[int, int]
) -> None:
    """Resolution of a NumPy image is reported as ``(width, height)``."""
    resolution = get_image_resolution_wh(image)
    assert resolution == expected


@pytest.mark.parametrize(
    ("image", "expected"),
    [
        pytest.param(Image.new("RGB", (6, 4), color=0), (6, 4), id="rgb"),
        pytest.param(Image.new("L", (20, 10), color=0), (20, 10), id="grayscale"),
    ],
)
def test_get_image_resolution_wh_for_pillow_image(
    image: Image.Image, expected: tuple[int, int]
) -> None:
    """Resolution of a Pillow image is reported as ``(width, height)``."""
    resolution = get_image_resolution_wh(image)
    assert resolution == expected


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [
        pytest.param(scale_image, {"scale_factor": 1.0}, id="scale_image"),
        pytest.param(resize_image, {"resolution_wh": (10, 10)}, id="resize_image"),
        pytest.param(
            letterbox_image, {"resolution_wh": (10, 10)}, id="letterbox_image"
        ),
        pytest.param(tint_image, {}, id="tint_image"),
    ],
)
def test_image_utils_wrong_type_raises(
    func: Callable[..., Any], kwargs: dict[str, Any]
) -> None:
    """Wrong image type raises TypeError via decorator."""
    with pytest.raises(TypeError, match="Unsupported image type"):
        func(image="not_an_image", **kwargs)


class TestSingleChannelArrays:
    @pytest.mark.parametrize(
        "transform",
        [
            pytest.param(
                lambda image: resize_image(image, resolution_wh=(5, 3)), id="resize"
            ),
            pytest.param(
                lambda image: resize_image(
                    image, resolution_wh=(9, 9), keep_aspect_ratio=True
                ),
                id="resize-keep-aspect-ratio",
            ),
            pytest.param(
                lambda image: scale_image(image, scale_factor=0.5), id="scale"
            ),
            pytest.param(
                lambda image: letterbox_image(
                    image, resolution_wh=(10, 10), color=(255, 255, 255)
                ),
                id="letterbox",
            ),
        ],
    )
    def test_geometry_keeps_channel_axis(
        self, transform: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """Return ``(H, W, 1)`` for ``(H, W, 1)`` input on every backend."""
        # given
        image = np.arange(48, dtype=np.uint8).reshape(6, 8) * 5

        # when
        result = transform(image[..., np.newaxis])

        # then
        np.testing.assert_array_equal(result, transform(image)[..., np.newaxis])

    @pytest.mark.parametrize(
        "transform",
        [
            pytest.param(
                lambda image: tint_image(image, color=Color.WHITE, opacity=0.5),
                id="tint",
            ),
            pytest.param(grayscale_image, id="grayscale"),
        ],
    )
    def test_color_output_matches_two_dimensional_gray(
        self, transform: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """Convert ``(H, W, 1)`` input like ``(H, W)`` input instead of raising."""
        # given
        image = np.arange(12, dtype=np.uint8).reshape(3, 4) * 20

        # when
        result = transform(image[..., np.newaxis])

        # then
        np.testing.assert_array_equal(result, transform(image))


# ---------------------------------------------------------------------------
# grayscale_image
# ---------------------------------------------------------------------------


def test_grayscale_image_preserves_shape() -> None:
    """grayscale_image returns a 3-channel image with the same HxW."""
    image = np.random.default_rng(0).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    result = grayscale_image(image=image)
    assert result.shape == (60, 80, 3)
    assert result.dtype == np.uint8


def test_grayscale_image_channels_are_equal() -> None:
    """All three output channels contain identical luminance values."""
    image = np.random.default_rng(1).integers(0, 256, (40, 40, 3), dtype=np.uint8)
    result = grayscale_image(image=image)
    np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
    np.testing.assert_array_equal(result[:, :, 0], result[:, :, 2])


def test_grayscale_image_uniform_color_stays_gray() -> None:
    """A uniform-colour input maps to a single uniform gray value."""
    image = np.full((20, 20, 3), fill_value=[100, 150, 200], dtype=np.uint8)
    result = grayscale_image(image=image)
    assert result[:, :, 0].min() == result[:, :, 0].max()


@pytest.mark.parametrize(
    ("canvas_shape", "expected"),
    [
        pytest.param((4, 4), (10,), id="grayscale-2d"),
        pytest.param((4, 4, 1), (10,), id="grayscale-3d"),
        pytest.param((4, 4, 3), (10, 20, 30), id="bgr"),
        pytest.param((4, 4, 4), (10, 20, 30, 255), id="bgra"),
    ],
)
def test_color_for_canvas_matches_canvas_channels(
    canvas_shape: tuple[int, ...], expected: tuple[int, ...]
) -> None:
    """The pixel value has one entry per canvas channel; BGRA gets opaque alpha."""
    canvas = np.zeros(canvas_shape, dtype=np.uint8)

    result = _color_for_canvas((10, 20, 30), canvas)

    assert result == expected


class TestCompositeBandsOverBgra:
    """Verify compositing masked pixels over a BGRA scene band by band."""

    @pytest.mark.parametrize("height", [0, 1, 32, 33, 70])
    @pytest.mark.parametrize(
        "share",
        [
            pytest.param(0.0, id="nothing"),
            pytest.param(0.05, id="sparse"),
            pytest.param(0.6, id="dense"),
            pytest.param(1.0, id="everything"),
        ],
    )
    @pytest.mark.parametrize("opacity", [0.0, 0.2, 1.0])
    def test_matches_compositing_the_whole_scene(
        self, height: int, share: float, opacity: float
    ) -> None:
        """Masked pixels get the whole-scene composite and others keep their values."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (height, 50, 4), dtype=np.uint8)
        scene[:, ::3, 3] = 0
        overlay = rng.integers(0, 256, (height, 50, 3), dtype=np.uint8)
        mask = rng.random((height, 50)) < share
        alpha = _opacity_alpha((1, 1), opacity)
        expected = np.where(
            mask[..., None], _composite_over_bgra(scene, overlay, alpha), scene
        )

        _composite_bands_over_bgra(scene, overlay, mask, alpha)

        np.testing.assert_array_equal(scene, expected)

    @pytest.mark.parametrize(
        "make_scene",
        [
            pytest.param(lambda pixels: pixels[:, :0], id="zero-width"),
            pytest.param(lambda pixels: pixels.view(np.ma.MaskedArray), id="masked"),
            pytest.param(lambda pixels: pixels[::-1, ::2], id="strided"),
        ],
    )
    def test_other_scenes_match_compositing_the_whole_scene(
        self, make_scene: Callable[[npt.NDArray[np.uint8]], npt.NDArray[np.uint8]]
    ) -> None:
        """Empty, masked and strided scenes get the whole-scene composite."""
        rng = np.random.default_rng(0)
        scene = make_scene(rng.integers(0, 256, (70, 100, 4), dtype=np.uint8))
        overlay = rng.integers(0, 256, (*scene.shape[:2], 3), dtype=np.uint8)
        mask = rng.random(scene.shape[:2]) < 0.3
        alpha = _opacity_alpha((1, 1), 0.5)
        expected = np.where(
            mask[..., None], _composite_over_bgra(scene, overlay, alpha), scene
        )

        _composite_bands_over_bgra(scene, overlay, mask, alpha)

        np.testing.assert_array_equal(np.asarray(scene), expected)

    def test_hidden_pixels_of_a_masked_scene_are_kept(self) -> None:
        """A masked scene ends with the data and mask of the whole-scene composite."""
        rng = np.random.default_rng(0)
        pixels = rng.integers(0, 256, (70, 100, 4), dtype=np.uint8)
        hidden = rng.random(pixels.shape) < 0.2
        scene = np.ma.MaskedArray(pixels.copy(), mask=hidden.copy())
        expected = np.ma.MaskedArray(pixels.copy(), mask=hidden.copy())
        overlay = rng.integers(0, 256, (70, 100, 3), dtype=np.uint8)
        mask = rng.random((70, 100)) < 0.3
        alpha = _opacity_alpha((1, 1), 0.5)
        expected[mask] = _composite_over_bgra(expected, overlay, alpha)[mask]

        _composite_bands_over_bgra(scene, overlay, mask, alpha)

        np.testing.assert_array_equal(scene.data, expected.data)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(scene), np.ma.getmaskarray(expected)
        )

    @pytest.mark.parametrize(
        ("step", "expected"),
        [
            pytest.param(1, [(32, 10, 4), (8, 10, 4)], id="dense"),
            pytest.param(3, [(44, 1, 4), (12, 1, 4)], id="sparse"),
        ],
    )
    def test_only_masked_parts_are_composited(
        self, step: int, expected: list[tuple[int, ...]]
    ) -> None:
        """Only the rows and columns, or pixels, that are masked are composited."""
        scene = np.full((100, 60, 4), 200, dtype=np.uint8)
        overlay = np.zeros((100, 60, 3), dtype=np.uint8)
        mask = np.zeros((100, 60), dtype=bool)
        mask[40:80:step, 20:30:step] = True
        shapes = []

        def record(scene: Any, overlay: Any, alpha: Any) -> Any:
            shapes.append(scene.shape)
            return _composite_over_bgra(scene, overlay, alpha)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("supervision.image.ops._composite_over_bgra", record)
            _composite_bands_over_bgra(
                scene, overlay, mask, _opacity_alpha((1, 1), 0.5)
            )

        assert shapes == expected
        assert (scene[mask] != 200).any(axis=1).all()
        assert (scene[~mask] == 200).all()

    @pytest.mark.parametrize("share", [0.05, 1.0])
    def test_pixels_sharing_memory_are_read_before_any_is_written(
        self, share: float
    ) -> None:
        """A view whose rows overlap gets the result of one whole-scene composite."""
        memory = np.random.default_rng(0).integers(0, 256, (120, 4), dtype=np.uint8)
        expected_memory = memory.copy()
        scene, expected = (
            np.lib.stride_tricks.as_strided(pixels, (65, 41, 4), (4, 4, 1))
            for pixels in (memory, expected_memory)
        )
        overlay = np.full((65, 41, 3), 30, dtype=np.uint8)
        mask = np.random.default_rng(1).random((65, 41)) < share
        alpha = _opacity_alpha((1, 1), 0.5)
        expected[mask] = _composite_over_bgra(expected, overlay, alpha)[mask]

        _composite_bands_over_bgra(scene, overlay, mask, alpha)

        np.testing.assert_array_equal(memory, expected_memory)

    def test_dense_single_pass_does_not_index_every_pixel(self) -> None:
        """A fully covered float64 composite allocates no coordinate arrays."""
        scene = np.full((300, 400, 4), 200, dtype=np.uint8)
        overlay = np.zeros((300, 400, 3), dtype=np.uint8)
        mask = np.ones((300, 400), dtype=bool)
        alpha = np.full((1, 1, 1), 0.5, dtype=np.float64)

        def composite_once() -> None:
            pixels, colors = scene[mask][:, None], overlay[mask][:, None]
            scene[mask] = _composite_over_bgra(pixels, colors, alpha)[:, 0]

        peaks = []
        for composite in (
            composite_once,
            partial(_composite_bands_over_bgra, scene, overlay, mask, alpha),
        ):
            composite()
            peaks.append(peak_traced_bytes(composite)[1])

        # Coordinates would take 16 bytes per pixel.
        assert peaks[1] < peaks[0] + 8 * mask.size

    @pytest.mark.parametrize("coverage", [0.002, 0.6])
    def test_float64_alpha_composites_all_pixels_as_one_image(
        self, coverage: float
    ) -> None:
        """At float64 every masked pixel is composited in one array.

        Develop composites sparse masks the same way, and OpenCV on x86-64 rounds
        float64 ties differently in arrays of other sizes.
        """
        rng = np.random.default_rng(0)
        scene = np.full((70, 20, 4), (30, 40, 1, 6), dtype=np.uint8)
        overlay = rng.integers(0, 256, (70, 20, 3), dtype=np.uint8)
        mask = rng.random((70, 20)) < coverage
        mask[[2, 60], [3, 15]] = True
        alpha = np.full((1, 1, 1), 0.5, dtype=np.float64)
        rows, cols = np.nonzero(mask)
        expected = scene.copy()
        expected[rows, cols] = _composite_over_bgra(
            scene[rows, cols][:, None], overlay[rows, cols][:, None], alpha
        )[:, 0]
        shapes = []

        def record(
            scene: npt.NDArray[np.uint8],
            overlay: npt.NDArray[np.uint8],
            alpha: npt.NDArray[np.floating[Any]],
        ) -> npt.NDArray[np.uint8]:
            shapes.append(scene.shape)
            return _composite_over_bgra(scene, overlay, alpha)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("supervision.image.ops._composite_over_bgra", record)
            _composite_bands_over_bgra(scene, overlay, mask, alpha)

        assert shapes == [(rows.size, 1, 4)]
        np.testing.assert_array_equal(scene, expected)


class TestOverlayImageOpaque:
    """Verify pasting overlays whose alpha is 255 everywhere onto BGRA scenes."""

    @pytest.mark.parametrize(
        "anchor",
        [pytest.param((3, 2), id="inside"), pytest.param((-2, 7), id="clipped")],
    )
    def test_matches_blending(self, anchor: tuple[int, int]) -> None:
        """An opaque overlay gives the pixels that blending it gives."""
        rng = np.random.default_rng(0)
        scene = rng.integers(0, 256, (12, 14, 4), dtype=np.uint8)
        overlay = rng.integers(0, 256, (8, 9, 4), dtype=np.uint8)
        overlay[..., 3] = 255
        blended = scene.copy()
        # One translucent pixel, clipped or not, sends the overlay through blending.
        translucent = overlay.copy()
        translucent[0, 8, 3] = 254
        _overlay_image(blended, translucent, anchor)
        y, x = anchor[1], anchor[0] + 8
        blended[y, x] = overlay[0, 8]

        result = _overlay_image(scene, overlay, anchor)

        assert result is scene
        np.testing.assert_array_equal(result, blended)

    def test_masked_alpha_is_not_copied(self) -> None:
        """A masked overlay is blended, as its hidden alpha may not be opaque."""
        scene = np.full((2, 2, 4), 200, dtype=np.uint8)
        overlay = np.ma.masked_array(np.full((2, 2, 4), 255, dtype=np.uint8))
        overlay.data[0, 0, 3] = 100
        overlay[0, 0, 3] = np.ma.masked

        with patch(
            "supervision.image.ops._composite_over_bgra", return_value=scene.copy()
        ) as composite:
            _overlay_image(scene, overlay, (0, 0))

        composite.assert_called_once()

    def test_float_overlay_is_rounded(self) -> None:
        """A float overlay is rounded by the blend, not truncated by a plain copy."""
        scene = np.zeros((2, 2, 4), dtype=np.uint8)
        overlay = np.full((2, 2, 4), 10.7, dtype=np.float32)
        overlay[..., 3] = 255

        result = _overlay_image(scene, cast(Any, overlay), (0, 0))

        np.testing.assert_array_equal(result[..., :3], 11)
        np.testing.assert_array_equal(result[..., 3], 255)

    def test_is_not_blended(self) -> None:
        """An opaque overlay is copied without the cost of compositing it."""
        scene = np.zeros((4, 4, 4), dtype=np.uint8)
        overlay = np.full((2, 2, 4), 255, dtype=np.uint8)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("supervision.image.ops._composite_over_bgra", None)
            _overlay_image(scene, overlay, (1, 1))

        assert (scene[1:3, 1:3] == 255).all()
        assert np.count_nonzero(scene) == 16

    @pytest.mark.parametrize(
        "scene",
        [
            pytest.param(np.full((2, 2, 4), -1, dtype=np.int8), id="int8"),
            pytest.param(np.full((2, 2, 4), np.nan, dtype=np.float32), id="nan"),
            pytest.param(np.ma.zeros((2, 2, 4), dtype=np.uint8), id="subclass"),
            pytest.param(
                np.lib.stride_tricks.as_strided(
                    np.zeros(16, dtype=np.uint8), (2, 2, 4), (2, 4, 1)
                ),
                id="shared-memory",
            ),
        ],
    )
    def test_other_scenes_are_still_blended(self, scene: Any) -> None:
        """Scenes a plain copy could change differently keep the composite."""
        overlay = np.full((2, 2, 4), 255, dtype=np.uint8)
        calls = []

        def record(scene: Any, overlay: Any, alpha: Any) -> Any:
            calls.append(scene.shape)
            return np.zeros(scene.shape, dtype=np.uint8)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("supervision.image.ops._composite_over_bgra", record)
            _overlay_image(scene, overlay, (0, 0))

        assert calls == [(2, 2, 4)]
