"""Tests for private transform and filter fallbacks."""

from __future__ import annotations

import importlib
import math
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from supervision._cv2 import _transform
from supervision._cv2._transform import (
    _blur,
    _get_perspective_transform,
    _perspective_transform,
)
from supervision._cv2.constants import _BORDER_CONSTANT

cv2: Any
try:
    cv2 = importlib.import_module("cv2")
except (ImportError, OSError):
    cv2 = None

# Only the tests that compare against OpenCV need it; the rest hold hardcoded
# expectations and must also run in the jobs without OpenCV.
_requires_opencv = pytest.mark.skipif(
    cv2 is None, reason="OpenCV is required as the reference implementation"
)

SPEED_SOURCE = np.array(
    [[1252, 787], [2298, 803], [5039, 2159], [-550, 2159]], dtype=np.float32
)
SPEED_TARGET = np.array([[0, 0], [24, 0], [24, 249], [0, 249]], dtype=np.float32)
UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
DOUBLE = UNIT * 2
IDENTICAL = np.ones((4, 2), dtype=np.float32)
NAN_CORNER = np.array([[np.nan, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
INF_CORNER = np.array([[np.inf, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
# Exactly singular systems: LU hits a zero pivot on these integer-valued quads.
THREE_COLLINEAR = np.array([[0, 0], [1, 0], [2, 0], [0, 1]], dtype=np.float32)
COLLINEAR = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float32)
COINCIDENT = np.array([[0, 0], [0, 0], [1, 1], [0, 1]], dtype=np.float32)
ZEROS = np.zeros((4, 2), dtype=np.float32)
# Nearly collinear source points: ill-conditioned but not exactly singular.
NEAR_COLLINEAR = np.array([[0, 0], [1, 0], [2, 1e-3], [3, 1e-9]], dtype=np.float32)
# Thin but non-degenerate quads with ill-conditioned perspective systems.
THIN_8 = np.array([[0, 0], [1, 0], [1, 1e-8], [0, 1e-8]], dtype=np.float32)
THIN_6 = np.array([[0, 0], [1, 0], [1, 1e-6], [0, 1e-6]], dtype=np.float32)
THIN_JITTERED = np.array(
    [[0, 0], [1, 0], [1.0000001, 1.1e-8], [0.05, 0.9e-8]], dtype=np.float32
)
THIN_OFFSET = np.array(
    [
        [44247.203125, 10406.745],
        [44890.848, 10406.714],
        [44821.34, 10407.404],
        [44244.52, 10407.388],
    ],
    dtype=np.float32,
)
POINTS = np.zeros((4, 1, 2), dtype=np.float32)
# Unit-square corners jittered by at most 0.2 stay strictly convex at any scale.
_RNG = np.random.default_rng(20261001)
RANDOM_QUADS = (
    (UNIT + _RNG.uniform(-0.2, 0.2, (3, 2, 4, 2)))
    * _RNG.uniform(10, 2000, (3, 2, 1, 1))
    + _RNG.uniform(-500, 500, (3, 2, 1, 2))
).astype(np.float32)
SPEED = pytest.param(SPEED_SOURCE, SPEED_TARGET, id="speed-example")
SCALE = pytest.param(UNIT, DOUBLE, id="uniform-scale")
RANDOM = [pytest.param(*pair, id=f"random-{i}") for i, pair in enumerate(RANDOM_QUADS)]


def _project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map (4, 2) points through a 3x3 matrix by plain float64 homogeneous division."""
    homogeneous = points.astype(np.float64) @ matrix[:, :2].T + matrix[:, 2]
    projected: np.ndarray = homogeneous[:, :2] / homogeneous[:, 2:]
    return projected


def test_fallback_blur_preserves_shape_and_dtype() -> None:
    """Preserve source shape and dtype during blurring."""
    source = np.arange(25, dtype=np.uint8).reshape(5, 5)
    blurred = _blur(source, (3, 3))

    assert blurred.shape == source.shape
    assert blurred.dtype == source.dtype


class TestFallbackBlurConstantBorder:
    """Zero-padded blur supports only float32 images."""

    def test_includes_padding_in_window_mean(self) -> None:
        """Average underlying pixel values with zeros beyond the image edge."""
        source = np.ma.array([[2, 6]], mask=[[False, True]], dtype=np.float32)

        blurred = _blur(source, (2, 1), borderType=_BORDER_CONSTANT)

        assert blurred.dtype == np.float32
        np.testing.assert_array_equal(blurred, [[1, 4]])

    def test_rejects_integer_input(self) -> None:
        """Reject constant borders before the integer reflect-only path runs."""
        source = np.ones((2, 2), dtype=np.uint8)

        with pytest.raises(ValueError, match="Unsupported blur border"):
            _blur(source, (3, 3), borderType=_BORDER_CONSTANT)


class TestFallbackBlurUint8:
    """8-bit box blur with OpenCV's integer window sums and rounding."""

    @pytest.mark.parametrize(
        ("shape", "value", "ksize"),
        [
            # Maximum-valued pixels must survive a saturating fixed-point product.
            pytest.param((40, 40, 3), 255, (2, 1), id="white-horizontal"),
            pytest.param((40, 40, 3), 255, (1, 2), id="white-vertical"),
            # BlurAnnotator can blur a small crop with a huge kernel.
            pytest.param((100, 100, 3), 77, (2001, 2001), id="kernel-exceeds-image"),
        ],
    )
    def test_constant_image_stays_constant(
        self, shape: tuple[int, ...], value: int, ksize: tuple[int, int]
    ) -> None:
        """Blurring a constant image returns it unchanged, no OpenCV needed."""
        source = np.full(shape, value, dtype=np.uint8)

        blurred = _blur(source, ksize)

        np.testing.assert_array_equal(blurred, source)

    def test_rounds_with_fixed_point_reciprocal(self) -> None:
        """Divide window sums like OpenCV's 23-bit reciprocal, no OpenCV needed."""
        source = np.array([[0, 0, 255, 255, 1, 2]], dtype=np.uint8)

        blurred = _blur(source, (3, 1))

        # Reflect-101 borders: the windows sum to 0, 255, 510, 511, 258 and 4.
        np.testing.assert_array_equal(
            blurred, np.array([[0, 85, 170, 170, 86, 1]], dtype=np.uint8)
        )

    @_requires_opencv
    @pytest.mark.parametrize(
        "ksize",
        [
            pytest.param((1, 1), id="identity"),
            pytest.param((3, 3), id="odd-square"),
            pytest.param((4, 2), id="even-anchor"),
            pytest.param((15, 15), id="annotator-default"),
            pytest.param((16, 16), id="largest-fixed-point-area"),
            pytest.param((31, 3), id="wider-than-image"),
        ],
    )
    @pytest.mark.parametrize("channels", [None, 1, 3, 4])
    def test_matches_opencv(self, ksize: tuple[int, int], channels: int | None) -> None:
        """Match OpenCV exactly for kernels of at most 256 pixels."""
        rng = np.random.default_rng(7)
        shape = (17, 23) if channels is None else (17, 23, channels)
        source = rng.integers(0, 256, size=shape).astype(np.uint8)

        blurred = _blur(source, ksize)
        expected = cv2.blur(source, ksize).reshape(shape)

        np.testing.assert_array_equal(blurred, expected)

    @_requires_opencv
    def test_random_images_match_opencv(self) -> None:
        """Match OpenCV on random images and kernels of at most 256 pixels."""
        rng = np.random.default_rng(2026)

        for _ in range(200):
            height, width = (int(value) for value in rng.integers(1, 40, size=2))
            kernel_width = int(rng.integers(1, 17))
            kernel_height = int(rng.integers(1, 256 // kernel_width + 1))
            source = rng.integers(0, 256, size=(height, width, 3)).astype(np.uint8)

            blurred = _blur(source, (kernel_width, kernel_height))
            expected = cv2.blur(source, (kernel_width, kernel_height))

            np.testing.assert_array_equal(blurred, expected)

    @_requires_opencv
    def test_large_kernel_stays_within_one_level_of_opencv(self) -> None:
        """Keep kernels over 256 pixels within one gray level of OpenCV."""
        rng = np.random.default_rng(11)
        source = rng.integers(0, 256, size=(60, 70, 3)).astype(np.uint8)

        blurred = _blur(source, (40, 40)).astype(np.int16)
        expected = cv2.blur(source, (40, 40)).astype(np.int16)

        assert np.abs(blurred - expected).max() <= 1

    @pytest.mark.parametrize(
        ("shape", "ksize"),
        [
            pytest.param((260, 40, 3), (5, 5), id="bgr-odd-multi-strip"),
            pytest.param((260, 40), (4, 6), id="gray-even-multi-strip"),
            pytest.param((130, 32, 3), (25, 25), id="bgr-large-kernel-multi-strip"),
        ],
    )
    def test_strip_blur_matches_unstripped_reference(
        self,
        shape: tuple[int, ...],
        ksize: tuple[int, int],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Multiple blur strips match a single full-frame pass bit-for-bit."""
        rng = np.random.default_rng(20261120)
        source = rng.integers(0, 256, size=shape, dtype=np.uint8)
        original_window_sums = _transform._window_sums
        axes: list[int] = []

        def record_window_sums(
            values: npt.NDArray[np.integer[Any]], size: int, axis: int
        ) -> npt.NDArray[np.integer[Any]]:
            """Record each blur pass axis while preserving its result."""
            axes.append(axis)
            return original_window_sums(values, size, axis=axis)

        monkeypatch.setattr(_transform, "_window_sums", record_window_sums)

        striped = _blur(source, ksize)
        strip_passes = axes.count(1)
        axes.clear()
        monkeypatch.setattr(_transform, "_BLUR_STRIP_ROWS", shape[0] + 1)
        unstriped = _blur(source, ksize)

        assert strip_passes == math.ceil(shape[0] / 128)
        assert axes.count(1) == 1
        np.testing.assert_array_equal(striped, unstriped)


class TestFallbackBlur16Bit:
    """16-bit box blur with OpenCV's exact window sums and float32 scaling."""

    @pytest.mark.parametrize("dtype", [np.uint16, np.int16])
    def test_rounds_exact_half_ties_to_even(self, dtype: type[np.integer]) -> None:
        """Round a window mean of exactly 2.5 down to 2, no OpenCV needed."""
        source = np.array([[4, 4, 0, 3, 0], [3, 1, 4, 1, 5]], dtype=dtype)

        blurred = _blur(source, (2, 3))

        # Reflect-101 rows 1, 0, 1 and columns 3, 4 sum to 15 over 6 pixels.
        assert blurred.dtype == dtype
        assert blurred[0, 4] == 2

    @pytest.mark.parametrize(
        ("dtype", "size", "extra"),
        [
            pytest.param(np.uint16, 200, 20_001, id="uint16-area-40000"),
            pytest.param(np.int16, 300, 45_001, id="int16-area-90000"),
        ],
    )
    def test_scales_large_kernels_in_float64(
        self, dtype: type[np.integer], size: int, extra: int
    ) -> None:
        """Round like OpenCV's float64 path once the kernel area passes its limit."""
        source = np.full((size, size), 20_000, dtype=dtype)
        source.flat[:extra] += 1

        blurred = _blur(source, (size, size))

        # The centre window covers the whole image: (20000 * area + extra) / area is
        # just above 20000.5, which float32 scaling rounds down to 20000.
        assert blurred[size // 2, size // 2] == 20_001

    @_requires_opencv
    @pytest.mark.parametrize(
        ("dtype", "ksize"),
        [
            pytest.param(np.uint16, (128, 256), id="uint16-float32-limit"),
            pytest.param(np.uint16, (181, 182), id="uint16-float64"),
            pytest.param(np.int16, (256, 256), id="int16-float32-limit"),
            pytest.param(np.int16, (257, 256), id="int16-float64"),
        ],
    )
    def test_matches_opencv_on_large_kernels(
        self, dtype: type[np.integer], ksize: tuple[int, int]
    ) -> None:
        """Match OpenCV on both sides of its float32 scaling limit."""
        info = np.iinfo(dtype)
        rng = np.random.default_rng(3)
        source = rng.integers(info.min, int(info.max) + 1, size=(270, 48)).astype(dtype)

        blurred = _blur(source, ksize)
        expected = cv2.blur(source, ksize)

        np.testing.assert_array_equal(blurred, expected)

    @_requires_opencv
    @pytest.mark.parametrize("dtype", [np.uint16, np.int16])
    @pytest.mark.parametrize("channels", [None, 3])
    @pytest.mark.parametrize(
        "ksize",
        [
            pytest.param((2, 3), id="even-width"),
            pytest.param((4, 2), id="even-anchor"),
            pytest.param((3, 3), id="odd-square"),
        ],
    )
    def test_matches_opencv(
        self,
        dtype: type[np.integer],
        channels: int | None,
        ksize: tuple[int, int],
    ) -> None:
        """Match OpenCV on images whose width fills whole vector registers."""
        info = np.iinfo(dtype)
        rng = np.random.default_rng(29)
        # Rows of 16 or 48 values: OpenCV's float64 tail is empty for 8- and 16-wide
        # vectors, so every column takes the float32 path.
        shape = (17, 16) if channels is None else (17, 16, channels)
        source = rng.integers(info.min, int(info.max) + 1, size=shape).astype(dtype)

        blurred = _blur(source, ksize)
        expected = cv2.blur(source, ksize).reshape(source.shape)

        np.testing.assert_array_equal(blurred, expected)


class TestGetPerspectiveTransform:
    @pytest.mark.parametrize(("source", "target"), [*RANDOM, SPEED, SCALE])
    def test_maps_source_corners_onto_target(
        self, source: np.ndarray, target: np.ndarray
    ) -> None:
        """Return a float64 (3, 3) matrix with m[2, 2] == 1 that maps src onto dst."""
        actual = _get_perspective_transform(source, target)

        assert actual.shape == (3, 3)
        assert actual.dtype == np.float64
        assert actual[2, 2] == 1.0
        # The float64 solve lands corners within ~1e-14 of the largest target
        # coordinate (measured over 50k random quads); 1e-12 leaves wide margin.
        np.testing.assert_allclose(
            _project(actual, source), target, rtol=0, atol=1e-12 * np.abs(target).max()
        )

    @_requires_opencv
    @pytest.mark.parametrize(("source", "target"), [*RANDOM, SPEED, SCALE])
    def test_matches_opencv_within_float32_rounding(
        self, source: np.ndarray, target: np.ndarray
    ) -> None:
        """Project the source corners where OpenCV does, up to its float32 rounding.

        OpenCV forms the product terms of its system from float32 products, so the
        matrices differ elementwise by more than any fixed rtol on unseen quads; the
        corners they map are the contract, and OpenCV's own corner error bounds the gap.
        """
        expected = cv2.getPerspectiveTransform(source, target)

        actual = _get_perspective_transform(source, target)

        # OpenCV's corner error reaches ~18 float32 ulps of the largest target
        # coordinate (measured over 50k random quads); 32 ulps leaves ~1.8x margin.
        tolerance = 32 * np.finfo(np.float32).eps * np.abs(target).max()
        np.testing.assert_allclose(
            _project(actual, source),
            _project(expected, source),
            rtol=0,
            atol=tolerance,
        )

    @pytest.mark.parametrize(
        ("source_shape", "target_shape"),
        [
            pytest.param((4, 1, 2), (4, 1, 2), id="column-vectors"),
            pytest.param((1, 4, 2), (1, 4, 2), id="row-vectors"),
            pytest.param((4, 2), (4, 1, 2), id="plain-source-column-target"),
        ],
    )
    def test_accepts_opencv_point_vector_layouts(
        self, source_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> None:
        """Accept the point vector layouts OpenCV accepts, mixed or matching."""
        expected = _get_perspective_transform(UNIT, DOUBLE)

        actual = _get_perspective_transform(
            UNIT.reshape(source_shape), DOUBLE.reshape(target_shape)
        )

        np.testing.assert_array_equal(actual, expected)

    @_requires_opencv
    @pytest.mark.parametrize(
        ("source", "target", "atol"),
        [
            pytest.param(THIN_8, THIN_8, 1e-9, id="1x1e-8-identity"),
            pytest.param(THIN_6, UNIT, 1e-7, id="1x1e-6-to-unit"),
            pytest.param(THIN_8, UNIT, 1e-9, id="1x1e-8-to-unit"),
            pytest.param(THIN_OFFSET, THIN_OFFSET, 1e-6, id="offset-thin-identity"),
        ],
    )
    def test_projects_thin_quads_like_opencv(
        self, source: np.ndarray, target: np.ndarray, atol: float
    ) -> None:
        """Land thin-quad corners where OpenCV's LU solution does, within a tight atol.

        The atol is per case, about a tenth of the quad's thickness, so a regression
        that collapses the thin direction fails instead of hiding in a tolerance sized
        by the largest coordinate. Measured gaps are at most 5.5e-12.
        """
        reference = cv2.getPerspectiveTransform(source, target)

        actual = _get_perspective_transform(source, target)

        # OpenCV swaps in an SVD null-space solution (m[2, 2] != 1) on some thin
        # quads; those are no parity reference, so the LU path is asserted here.
        assert reference[2, 2] == 1.0
        assert actual[2, 2] == 1.0
        np.testing.assert_allclose(
            _project(actual, source), _project(reference, source), rtol=0, atol=atol
        )

    @pytest.mark.parametrize(
        "quad",
        [
            pytest.param(THIN_8, id="1x1e-8"),
            pytest.param(THIN_6, id="1x1e-6"),
            pytest.param(THIN_JITTERED, id="jittered"),
            pytest.param(THIN_OFFSET, id="offset"),
        ],
    )
    def test_thin_identity_quad_maps_its_centroid_onto_itself(
        self, quad: np.ndarray
    ) -> None:
        """Keep the centroid fixed when a thin quad maps onto itself.

        The true transform is the identity, so this needs no reference backend. It also
        holds for the jittered quad, where OpenCV's SVD path (m[2, 2] != 1) moves the
        centroid from x=0.51 to x=0.27, which is why that quad is not an OpenCV parity
        case.
        """
        centroid = quad.astype(np.float64).mean(axis=0, keepdims=True)

        actual = _get_perspective_transform(quad, quad)

        np.testing.assert_allclose(
            _project(actual, centroid), centroid, rtol=1e-9, atol=0
        )

    def test_returns_finite_matrix_for_near_collinear_source(self) -> None:
        """Solve a near-collinear quad instead of rejecting it.

        Documents the missing conditioning check: only an exactly singular system
        raises, so this ill-conditioned system (condition number about 5e10) returns a
        finite matrix, where OpenCV switches to an SVD null-space solution.
        """
        actual = _get_perspective_transform(NEAR_COLLINEAR, UNIT)

        assert np.all(np.isfinite(actual))

    @pytest.mark.parametrize(
        ("source", "target", "error", "match"),
        [
            pytest.param(
                UNIT.astype(float),
                DOUBLE,
                TypeError,
                "src must be a float32",
                id="float64",
            ),
            pytest.param(
                UNIT.tolist(), DOUBLE, TypeError, "src must be a float32", id="list"
            ),
            pytest.param(
                UNIT[:3],
                DOUBLE[:3],
                ValueError,
                "src must have shape",
                id="three-points",
            ),
            pytest.param(
                UNIT.T.copy(),
                DOUBLE.T.copy(),
                ValueError,
                "src must have shape",
                id="2x4",
            ),
            pytest.param(
                NAN_CORNER,
                DOUBLE,
                ValueError,
                "src points must be finite",
                id="non-finite",
            ),
            pytest.param(
                UNIT,
                DOUBLE.astype(float),
                TypeError,
                "dst must be a float32",
                id="float64-dst",
            ),
            pytest.param(
                UNIT, DOUBLE.tolist(), TypeError, "dst must be a float32", id="list-dst"
            ),
            pytest.param(
                UNIT,
                DOUBLE[:3],
                ValueError,
                "dst must have shape",
                id="three-points-dst",
            ),
            pytest.param(
                UNIT, NAN_CORNER, ValueError, "dst points must be finite", id="nan-dst"
            ),
            pytest.param(
                UNIT, INF_CORNER, ValueError, "dst points must be finite", id="inf-dst"
            ),
            pytest.param(
                IDENTICAL, DOUBLE, ValueError, "singular", id="identical-src-points"
            ),
            pytest.param(
                THREE_COLLINEAR, UNIT, ValueError, "singular", id="three-collinear-src"
            ),
            pytest.param(COLLINEAR, UNIT, ValueError, "singular", id="collinear-src"),
            pytest.param(
                COINCIDENT, UNIT, ValueError, "singular", id="two-coincident-src"
            ),
            pytest.param(ZEROS, UNIT, ValueError, "singular", id="all-zero-src"),
            pytest.param(UNIT, IDENTICAL, ValueError, "singular", id="identical-dst"),
            pytest.param(UNIT, COLLINEAR, ValueError, "singular", id="collinear-dst"),
        ],
    )
    def test_raises_for_invalid_quads(
        self, source: Any, target: Any, error: type[Exception], match: str
    ) -> None:
        """Raise for unsupported inputs and for an exactly singular perspective system.

        Each case puts the defect in one argument, so a validator that skips either
        ``src`` or ``dst`` fails, and the message must name the offending argument.
        """
        with pytest.raises(error, match=match):
            _get_perspective_transform(source, target)


class TestPerspectiveTransform:
    @_requires_opencv
    @pytest.mark.parametrize(("source", "target"), [SPEED, SCALE, RANDOM[0]])
    @pytest.mark.parametrize("shape", [(16, 1, 2), (1, 16, 2)])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_matches_opencv(
        self,
        source: np.ndarray,
        target: np.ndarray,
        shape: tuple[int, ...],
        dtype: type[np.floating[Any]],
    ) -> None:
        """Project points like OpenCV, preserving point layout and dtype."""
        matrix = cv2.getPerspectiveTransform(source, target)
        # Convex combinations of the corners stay inside the source quad, away from
        # the horizon line where w -> 0 would amplify rounding without bound.
        weights = np.random.default_rng(7).dirichlet(np.ones(4), size=16)
        points = (weights @ source.astype(np.float64)).astype(dtype).reshape(shape)
        expected = cv2.perspectiveTransform(points, matrix)

        actual = _perspective_transform(points, matrix)

        assert actual is not None
        assert actual.shape == shape
        assert actual.dtype == dtype
        # Both compute in float64, but OpenCV's build may fuse its sums into FMAs;
        # rtol=1e-9 absorbs that platform-dependent rounding with wide margin.
        tolerance = 4 * np.finfo(np.float32).eps if dtype == np.float32 else 1e-9
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_zeroes_points_whose_w_is_within_float32_epsilon(
        self, dtype: type[np.floating[Any]]
    ) -> None:
        """Map points with |w| <= FLT_EPSILON to the origin like OpenCV."""
        eps = np.finfo(np.float32).eps
        above = np.nextafter(eps, np.float32(np.inf))
        # The matrix sets w = x, so each point (x, x) maps to (1, 1) unless its x
        # falls within OpenCV's |w| threshold.
        matrix = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0]], dtype=np.float64)
        x = np.array([0, eps, -eps, eps / 2, above, -above, 2], dtype=dtype)
        points = np.column_stack((x, x))[:, None, :]
        expected = np.array(
            [[[0, 0]], [[0, 0]], [[0, 0]], [[0, 0]], [[1, 1]], [[1, 1]], [[1, 1]]],
            dtype=dtype,
        )

        actual = _perspective_transform(points, matrix)

        assert actual is not None
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        ("matrix_rows", "point_rows", "expected_rows"),
        [
            # NaN and infinite points map to the origin under the affine identity.
            pytest.param(
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                [[[np.nan, 1]], [[np.inf, 1]]],
                [[[0, 0]], [[0, 0]]],
                id="affine-identity",
            ),
            # With w = x + 1, (nan, 1) and (1, inf) give NaN w, while (inf, 1) gives
            # infinite w, so inf * (1 / inf) evaluates to NaN.
            pytest.param(
                [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
                [[[np.nan, 1]], [[1, np.inf]], [[np.inf, 1]]],
                [[[0, 0]], [[0, 0]], [[np.nan, np.nan]]],
                id="projective-infinite-w",
            ),
        ],
    )
    def test_non_finite_points_follow_opencv_w_handling(
        self,
        matrix_rows: list[list[int]],
        point_rows: list[list[list[float]]],
        expected_rows: list[list[list[float]]],
        dtype: type[np.floating[Any]],
    ) -> None:
        """Zero points with NaN w but keep IEEE NaN for infinite w, like OpenCV."""
        matrix = np.array(matrix_rows, dtype=np.float64)
        points = np.array(point_rows, dtype=dtype)
        expected = np.array(expected_rows, dtype=dtype)

        projected = _perspective_transform(points, matrix)

        np.testing.assert_array_equal(projected, expected)

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize(
        ("points", "matrix"),
        [
            pytest.param(
                np.array([[[1e308, 1.0]]], dtype=np.float64),
                np.diag([10.0, 1.0, 1.0]),
                id="float64-sum-overflow",
            ),
            pytest.param(
                np.array([[[2e38, 1.0]]], dtype=np.float32),
                np.diag([10.0, 1.0, 1.0]),
                id="float32-cast-overflow",
            ),
        ],
    )
    def test_overflow_gives_infinity_without_raising_or_warning(
        self, points: np.ndarray, matrix: np.ndarray
    ) -> None:
        """Return IEEE infinity for overflowing coordinates, silently like OpenCV.

        A caller running under ``np.seterr(over="raise")`` or ``-W error`` must not
        see the fallback fail where OpenCV returns infinity: the sums can overflow in
        float64, and the float64 result can overflow again when cast to float32.
        """
        expected = np.array([[[np.inf, 1.0]]], dtype=points.dtype)

        with np.errstate(over="raise", invalid="raise"):
            projected = _perspective_transform(points, matrix)

        np.testing.assert_array_equal(projected, expected)

    @pytest.mark.parametrize("matrix_dtype", [np.float32, np.int32])
    def test_accepts_non_float64_matrices(self, matrix_dtype: type[Any]) -> None:
        """Accept float32 and int32 matrices; the identity maps points to themselves."""
        points = np.array([[[1.5, -2.0]], [[300.25, 40.0]]], dtype=np.float32)

        projected = _perspective_transform(points, np.eye(3, dtype=matrix_dtype))

        np.testing.assert_array_equal(projected, points)

    @pytest.mark.parametrize("shape", [(0, 1, 2), (1, 0, 2)])
    def test_returns_none_for_empty_points(self, shape: tuple[int, ...]) -> None:
        """Return None for an empty point vector, as OpenCV's bindings do."""
        points = np.empty(shape, dtype=np.float32)

        projected = _perspective_transform(points, np.eye(3))

        assert projected is None

    @pytest.mark.parametrize(
        ("points", "matrix", "error", "match"),
        [
            pytest.param(
                POINTS[:, 0], np.eye(3), ValueError, "src must have shape", id="n-by-2"
            ),
            pytest.param(
                POINTS.astype(np.int32),
                np.eye(3),
                TypeError,
                "src must be a float32 or float64",
                id="int32",
            ),
            pytest.param(
                POINTS.tolist(),
                np.eye(3),
                TypeError,
                "src must be a float32 or float64",
                id="list-points",
            ),
            # OpenCV reads a (2, 3) matrix as an affine transform; the fallback only
            # implements the (3, 3) perspective case, so rejecting it is intentional.
            pytest.param(
                POINTS,
                np.eye(3)[:2],
                ValueError,
                "m must have shape",
                id="2-by-3-matrix",
            ),
            pytest.param(
                POINTS,
                np.eye(3)[:, :, None],
                ValueError,
                "m must have shape",
                id="3-by-3-by-1-matrix",
            ),
            pytest.param(
                POINTS,
                np.eye(3).tolist(),
                TypeError,
                "m must be a real-valued",
                id="list-matrix",
            ),
            pytest.param(
                POINTS,
                np.eye(3, dtype=complex),
                TypeError,
                "m must be a real-valued",
                id="complex-matrix",
            ),
            pytest.param(
                POINTS,
                np.eye(3, dtype=object),
                TypeError,
                "m must be a real-valued",
                id="object-matrix",
            ),
            # OpenCV accepts a bool matrix; the fallback only takes integer or
            # floating dtypes, so this is a known divergence, not parity.
            pytest.param(
                POINTS,
                np.eye(3, dtype=bool),
                TypeError,
                "m must be a real-valued",
                id="bool-matrix",
            ),
        ],
    )
    def test_raises_for_unsupported_inputs(
        self, points: Any, matrix: Any, error: type[Exception], match: str
    ) -> None:
        """Reject point layouts, dtypes and matrices outside the 2-D contract.

        Each case names the branch it must reach through ``match``, so a validator
        raising the right type from the wrong branch no longer passes.
        """
        with pytest.raises(error, match=match):
            _perspective_transform(points, matrix)
