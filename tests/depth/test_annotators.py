from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pytest
from PIL import Image

import supervision as sv
from supervision.depth import annotators as depth_annotators
from supervision.depth.annotators import _CLIP_SAMPLE_ARRAYS, _percentile_range
from supervision.depth.core import _Conversion, _resolve_conversion

#: Entries of matplotlib's Turbo table in RGB, written out as literals so that colour
#: assertions do not depend on how the library builds its own table. Entries 0 and 255
#: are the ends; the middle ones are those the tests below paint.
TURBO = {
    0: [48, 18, 59],
    85: [26, 228, 182],
    127: [161, 253, 61],
    128: [164, 252, 60],
    255: [122, 4, 3],
}

#: First (far) and last (near) entry of each colormap in RGB, as published by
#: matplotlib (grayscale is the plain 0 to 255 ramp).
COLORMAP_ENDS = {
    "turbo": ([48, 18, 59], [122, 4, 3]),
    "viridis": ([68, 1, 84], [253, 231, 37]),
    "cividis": ([0, 34, 78], [254, 232, 56]),
    "inferno": ([0, 0, 4], [252, 255, 164]),
    "magma": ([0, 0, 4], [252, 253, 191]),
    "grayscale": ([0, 0, 0], [255, 255, 255]),
}


#: A stereo rig whose `fx_px * baseline_m` is 100, so 100 px of disparity is 1 m.
CAMERA = sv.DepthCamera(fx_px=1000.0, baseline_m=0.1)

#: Percentile pairs outside `0 <= low < high <= 100`, shared by every test that
#: checks how percentiles are rejected.
INVALID_PERCENTILE_PAIRS = [
    pytest.param(98, 2, id="swapped"),
    pytest.param(2, 2, id="equal"),
    pytest.param(-1, 50, id="below-zero"),
    pytest.param(0, 101, id="above-hundred"),
    pytest.param(float("nan"), 50, id="nan-low"),
    pytest.param(2, float("nan"), id="nan-high"),
    pytest.param(2, float("inf"), id="infinite-high"),
]


class _SinglePassFrames:
    """A clip of depth maps that can be iterated once, counting its iterations."""

    def __init__(self, frames: list[sv.DepthMap]) -> None:
        """Hold the frames to hand out and start counting from zero."""
        self.frames = frames
        self.iterations = 0

    def __iter__(self) -> Iterator[sv.DepthMap]:
        """Hand out the frames, failing if the clip is iterated a second time."""
        self.iterations += 1
        if self.iterations > 1:
            raise RuntimeError("The clip was iterated more than once.")
        return iter(self.frames)


def _spread_frames(count: int, side: int = 400) -> list[sv.DepthMap]:
    """Build `count` square `depth_m` maps whose values spread evenly over 1 to 100.

    Each frame holds more valid values than a frame may add to a clip estimate, so it is
    thinned. The values come from a golden-ratio sequence, which fills 1 to 100 evenly
    with no random generator and a different order in every frame.
    """
    golden = 0.6180339887498949
    steps = np.arange(side * side, dtype=np.float64)
    return [
        sv.DepthMap(
            (1 + 99 * ((steps + 1000 * index) * golden % 1)).reshape(side, side),
            kind="depth_m",
        )
        for index in range(count)
    ]


def _rgb(image: np.ndarray) -> list[list[list[int]]]:
    """Return a BGR scene's pixels as RGB lists for readable comparisons."""
    rgb: list[list[list[int]]] = image[..., ::-1].tolist()
    return rgb


class TestDepthAnnotatorColors:
    @pytest.mark.parametrize(
        ("values", "kind", "annotator_arguments", "scene_bgr", "expected_rgb"),
        [
            # Largest disparity takes Turbo's warm end; holes keep the scene.
            pytest.param(
                [[0.0, 10.0, 20.0]],
                "disparity_px",
                {"display_range": (10.0, 20.0)},
                [[[7, 7, 7]] * 3],
                [[[7, 7, 7], TURBO[0], TURBO[255]]],
                id="near-is-warm-and-hole-unpainted",
            ),
            # Colouring metres flips the ramp so the nearest pixel is still warm.
            pytest.param(
                [[1.0, 5.0]],
                "depth_m",
                {"scale": "metric", "display_range": (1.0, 5.0)},
                [[[0, 0, 0]] * 2],
                [[TURBO[255], TURBO[0]]],
                id="metric-scale-keeps-near-warm",
            ),
            # A metric map is coloured as inverse depth, 1 / Z.
            pytest.param(
                [[0.5, 1.0, 2.0]],
                "depth_m",
                {"display_range": (0.5, 2.0)},
                [[[0, 0, 0]] * 3],
                [[TURBO[255], TURBO[85], TURBO[0]]],
                id="metric-map-coloured-as-inverse-depth",
            ),
            # Over 1 to 4 m, 2 m sits at Turbo's entry 85 of 255, not at 170. Inverse
            # depth runs from 1 (near) to 0.25 (far); 2 m is 0.5, a third of the way up
            # from the far end. Reversing a range read linearly in metres would put it
            # two thirds of the way up instead.
            pytest.param(
                [[1.0, 2.0, 4.0]],
                "depth_m",
                {"display_range": (1.0, 4.0)},
                [[[0, 0, 0]] * 3],
                [[TURBO[255], TURBO[85], TURBO[0]]],
                id="metric-range-is-not-own-reciprocal",
            ),
            # Values beyond the range take the end colours.
            pytest.param(
                [[1.0, 100.0]],
                "disparity_px",
                {"display_range": (10.0, 20.0)},
                [[[0, 0, 0]] * 2],
                [[TURBO[0], TURBO[255]]],
                id="values-outside-range-clamp",
            ),
            # Half opacity averages the colour with the scene; a hole keeps the scene.
            # Turbo's near end is (122, 4, 3) in RGB; the scene pixel, in RGB, is
            # (100, 100, 101).
            pytest.param(
                [[np.nan, 2.0]],
                "disparity_px",
                {"display_range": (1.0, 2.0), "opacity": 0.5},
                [[[9, 9, 9], [101, 100, 100]]],
                [[[9, 9, 9], [111, 52, 52]]],
                id="half-opacity-blends-with-scene",
            ),
            # A map with depth at every pixel blends all of them, not only some.
            # Grayscale paints 0 and 255 at the ends of (1, 2); a quarter of each over a
            # scene of 100 is 0.25 * 0 + 0.75 * 100 = 75 and
            # 0.25 * 255 + 75 = 138.75 -> 139.
            pytest.param(
                [[1.0, 2.0]],
                "disparity_px",
                {"colormap": "grayscale", "display_range": (1.0, 2.0), "opacity": 0.25},
                [[[100, 100, 100]] * 2],
                [[[75, 75, 75], [139, 139, 139]]],
                id="partial-opacity-blends-map-without-holes",
            ),
        ],
    )
    def test_paints_pixels_by_range_scale_and_opacity(
        self,
        values: list[list[float]],
        kind: str,
        annotator_arguments: dict[str, Any],
        scene_bgr: list[list[list[int]]],
        expected_rgb: list[list[list[int]]],
    ) -> None:
        """Range, scale and opacity decide the colour painted over each scene pixel."""
        depth_map = sv.DepthMap(np.array(values, np.float32), kind=kind)
        scene = np.array(scene_bgr, dtype=np.uint8)

        sv.DepthAnnotator(**annotator_arguments).annotate(scene, depth_map)

        assert _rgb(scene) == expected_rgb

    def test_metric_range_is_read_in_metres(self) -> None:
        """A metric range in metres spreads 1 to 10 m over the table, near end warm."""
        depth_map = sv.DepthMap(
            np.array([[1.0, 2.0, 5.0, 10.0]], np.float32), kind="depth_m"
        )
        scene = np.zeros((1, 4, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range=(1.0, 10.0)).annotate(scene, depth_map)

        assert _rgb(scene)[0][0] == TURBO[255]
        assert _rgb(scene)[0][3] == TURBO[0]
        assert len(np.unique(scene.reshape(-1, 3), axis=0)) == 4

    @pytest.mark.parametrize("colormap", sv.DepthColormap.list())
    def test_ends_of_range_take_ends_of_colormap(self, colormap: str) -> None:
        """Far takes the colormap's first entry and near its last, as published."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0]], np.float32), kind="disparity_px")
        scene = np.zeros((1, 2, 3), dtype=np.uint8)
        far, near = COLORMAP_ENDS[colormap]

        sv.DepthAnnotator(colormap=colormap, display_range=(1.0, 2.0)).annotate(
            scene, depth_map
        )

        assert _rgb(scene) == [[far, near]]

    def test_value_between_table_entries_takes_their_blend(self) -> None:
        """Halfway along the range the colour is the mean of the two middle entries.

        Over (1, 3), 2 sits at 127.5 of 255, between Turbo's entries 127 and 128; the
        colour is within one level of their average.
        """
        depth_map = sv.DepthMap(np.array([[2.0]], np.float32), kind="disparity_px")
        scene = np.zeros((1, 1, 3), dtype=np.uint8)
        average = (np.array(TURBO[127]) + np.array(TURBO[128])) / 2

        sv.DepthAnnotator(display_range=(1.0, 3.0)).annotate(scene, depth_map)

        np.testing.assert_allclose(_rgb(scene)[0][0], average, atol=1)

    @pytest.mark.parametrize(
        ("opacity", "expected"),
        [
            pytest.param(0.0, [100, 100, 100], id="zero-draws-nothing"),
            pytest.param(1.0, TURBO[255], id="one-replaces-scene"),
            pytest.param(-0.5, [100, 100, 100], id="below-zero-draws-nothing"),
            pytest.param(2.0, TURBO[255], id="above-one-replaces-scene"),
        ],
    )
    def test_opacity_extremes(self, opacity: float, expected: list[int]) -> None:
        """Opacity 0 leaves the scene as it was and 1 replaces it with the colour."""
        depth_map = sv.DepthMap(np.array([[2.0]], np.float32), kind="disparity_px")
        scene = np.full((1, 1, 3), 100, dtype=np.uint8)

        sv.DepthAnnotator(display_range=(1.0, 2.0), opacity=opacity).annotate(
            scene, depth_map
        )

        assert _rgb(scene) == [[expected]]


class TestDepthAnnotatorRange:
    @staticmethod
    def _ramp(kind: str) -> sv.DepthMap:
        """A 2x100 ramp from 1 to 100 in the unit of `kind`."""
        values = np.tile(np.arange(1, 101, dtype=np.float32), (2, 1))
        return sv.DepthMap(values, kind=kind)

    @pytest.mark.parametrize("kind", ["disparity_px", "depth_m", "relative_inverse"])
    def test_auto_uses_2nd_to_98th_percentile(self, kind: str) -> None:
        """Auto colours the map over its own 2nd to 98th percentile, any kind.

        On the values 1 to 100 the nearest-rank 2nd and 98th percentiles are 3 and 98,
        so auto must render like the explicit range (3, 98) in the map's unit.
        """
        annotator = sv.DepthAnnotator(display_range="auto")
        depth_map = self._ramp(kind)
        explicit = sv.DepthAnnotator(display_range=(3.0, 98.0))
        expected = explicit.annotate(np.zeros((2, 100, 3), np.uint8), depth_map)

        annotated = annotator.annotate(np.zeros((2, 100, 3), np.uint8), depth_map)

        np.testing.assert_array_equal(annotated, expected)

    @pytest.mark.parametrize("kind", ["disparity_px", "depth_m", "relative_inverse"])
    def test_clip_range_renders_like_same_tuple(self, kind: str) -> None:
        """A clip range colours a map like the same `(low, high)` tuple, any kind."""
        annotator = sv.DepthAnnotator(
            display_range=sv.DepthClipRange(display_range=(5.0, 60.0))
        )
        depth_map = self._ramp(kind)
        explicit = sv.DepthAnnotator(display_range=(5.0, 60.0))
        expected = explicit.annotate(np.zeros((2, 100, 3), np.uint8), depth_map)

        annotated = annotator.annotate(np.zeros((2, 100, 3), np.uint8), depth_map)

        np.testing.assert_array_equal(annotated, expected)

    @pytest.mark.parametrize(
        ("values", "kind", "clip_ends", "expected_rgb"),
        [
            # A metric clip range becomes an inverse-depth range for a metric map.
            pytest.param(
                [[1.0, 5.0]],
                "depth_m",
                (1.0, 5.0),
                [[TURBO[255], TURBO[0]]],
                id="metric-map-converts-range",
            ),
            # A clip range with equal ends takes the far-end colour, as auto does.
            pytest.param(
                [[1.0, 2.0]],
                "disparity_px",
                (2.0, 2.0),
                [[TURBO[0], TURBO[0]]],
                id="flat-range-disparity",
            ),
            pytest.param(
                [[1.0, 2.0]],
                "depth_m",
                (2.0, 2.0),
                [[TURBO[0], TURBO[0]]],
                id="flat-range-metric",
            ),
            pytest.param(
                [[1.0, 2.0]],
                "relative_inverse",
                (2.0, 2.0),
                [[TURBO[0], TURBO[0]]],
                id="flat-range-relative",
            ),
            # 1.7 m and the next float32 up have the same float32 inverse depth, so the
            # range spans nothing once converted; it colours like a flat range, as
            # "auto" does on such a map, rather than failing.
            pytest.param(
                [[1.0, 1.7, 3.0]],
                "depth_m",
                (
                    float(np.float32(1.7)),
                    float(np.nextafter(np.float32(1.7), np.float32(2.0))),
                ),
                [[TURBO[0], TURBO[0], TURBO[0]]],
                id="metric-range-flat-in-inverse-depth",
            ),
        ],
    )
    def test_clip_range_paints_converted_colours(
        self,
        values: list[list[float]],
        kind: str,
        clip_ends: tuple[float, float],
        expected_rgb: list[list[list[int]]],
    ) -> None:
        """A clip range is converted to the map's colouring scale, even when flat."""
        depth_map = sv.DepthMap(np.array(values, np.float32), kind=kind)
        clip_range = sv.DepthClipRange(display_range=clip_ends)
        scene = np.zeros((*depth_map.values.shape, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range=clip_range).annotate(scene, depth_map)

        assert _rgb(scene) == expected_rgb

    @pytest.mark.parametrize(
        "display_range",
        [
            # A clip range is checked against the map's kind like a tuple, flat or not.
            pytest.param(sv.DepthClipRange((0.0, 5.0)), id="clip-range-zero-low"),
            pytest.param(sv.DepthClipRange((0.0, 0.0)), id="clip-range-flat-zero"),
            pytest.param(
                sv.DepthClipRange((-5.0, -5.0)), id="clip-range-flat-negative"
            ),
            # A range valid in metres can still overflow float32 once inverted:
            # 1e-45 m and 3e-45 m differ in float32, but their inverses, 1e45 and
            # 3.3e44, do not fit in it, so the colours would have no range.
            pytest.param((1e-45, 3e-45), id="inverse-without-span"),
            # A metric range must start above 0 m.
            pytest.param((0.0, 5.0), id="zero-metres"),
            pytest.param((-1.0, 5.0), id="negative-metres"),
        ],
    )
    def test_rejects_unusable_metric_range_at_annotate(
        self, display_range: tuple[float, float] | sv.DepthClipRange
    ) -> None:
        """A range unusable for metres fails once the map's kind is known."""
        depth_map = sv.DepthMap(np.ones((1, 1), np.float32), kind="depth_m")
        annotator = sv.DepthAnnotator(display_range=display_range)

        with pytest.raises(ValueError, match="display_range"):
            annotator.annotate(np.zeros((1, 1, 3), np.uint8), depth_map)

    def test_sparse_map_spans_its_few_values(self) -> None:
        """With two valid pixels, auto spans the values that exist."""
        values = np.zeros((40, 40), np.float32)
        values[0, 0], values[0, 2] = 4.0, 8.0
        depth_map = sv.DepthMap(values, kind="disparity_px")
        scene = np.zeros((40, 40, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range="auto").annotate(scene, depth_map)

        assert _rgb(scene)[0][:3] == [TURBO[0], [0, 0, 0], TURBO[255]]

    def test_auto_uses_real_range_of_depth_on_odd_pixels(self) -> None:
        """Depth only on odd rows and columns spans the 1 to 16 that is there.

        Holes between the pixels must not stretch the range towards 0 or beyond 16.
        """
        values = np.zeros((8, 8), np.float32)
        values[1::2, 1::2] = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
        depth_map = sv.DepthMap(values, kind="disparity_px")
        expected = np.zeros((8, 8, 3), dtype=np.uint8)
        sv.DepthAnnotator(display_range=(1.0, 16.0)).annotate(expected, depth_map)
        scene = np.zeros((8, 8, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range="auto").annotate(scene, depth_map)

        np.testing.assert_array_equal(scene, expected)

    @pytest.mark.parametrize("kind", ["disparity_px", "depth_m", "relative_inverse"])
    @pytest.mark.parametrize(
        ("values", "painted"),
        [
            pytest.param(
                [[2.0, 2.0], [2.0, 2.0]], [[True, True], [True, True]], id="flat-map"
            ),
            pytest.param(
                [[2.0, np.nan], [np.nan, np.nan]],
                [[True, False], [False, False]],
                id="single-valid-pixel",
            ),
        ],
    )
    def test_flat_range_paints_far_end_for_every_kind(
        self, kind: str, values: list[list[float]], painted: list[list[bool]]
    ) -> None:
        """A map with one distinct valid value takes the far-end colour, any kind."""
        depth_map = sv.DepthMap(np.array(values, np.float32), kind=kind)
        scene = np.full((2, 2, 3), 7, dtype=np.uint8)
        expected = np.where(np.array(painted)[..., np.newaxis], TURBO[0], 7)

        sv.DepthAnnotator(display_range="auto").annotate(scene, depth_map)

        assert _rgb(scene) == expected.tolist()

    @pytest.mark.parametrize(
        ("display_range", "match"),
        [
            pytest.param("percentile", "'auto'", id="unknown-mode"),
            pytest.param((5.0, 5.0), "low < high", id="empty-range"),
            pytest.param((1.0, 2.0, 3.0), "'auto'", id="wrong-length"),
            pytest.param((0.0, np.inf), "low < high", id="inf-bound"),
            pytest.param((5.0, 1.0), "low < high", id="low-above-high"),
            pytest.param((-3e38, 3e38), "low < high", id="span-overflow"),
            pytest.param(5, "'auto'", id="number"),
            pytest.param(None, "'auto'", id="none"),
            pytest.param("12", "'auto'", id="digit-string"),
            pytest.param(("near", "far"), "'auto'", id="non-numeric-bounds"),
        ],
    )
    def test_rejects_invalid_display_range(
        self, display_range: Any, match: str
    ) -> None:
        """Unknown modes, wrong shapes and unusable spans fail at construction.

        A value that is not an option at all lists the accepted ones, starting with
        'auto', and a pair without a usable span states what the pair needs.
        """
        with pytest.raises(ValueError, match=match):
            sv.DepthAnnotator(display_range=display_range)

    @pytest.mark.parametrize(
        "display_range",
        [
            pytest.param([1, 3], id="list"),
            pytest.param((1, 3), id="int-tuple"),
            pytest.param(np.array([1.0, 3.0]), id="array"),
        ],
    )
    def test_accepts_any_pair_of_numbers(self, display_range: Any) -> None:
        """A list, integers or an array are normalised to a tuple of floats."""
        annotator = sv.DepthAnnotator(display_range=display_range)

        assert annotator.display_range == (1.0, 3.0)
        assert all(isinstance(bound, float) for bound in annotator.display_range)

    def test_accepts_auto_in_any_case(self) -> None:
        """'AUTO' reads as 'auto', as colormap and kind names ignore case."""
        annotator = sv.DepthAnnotator(display_range="AUTO")

        assert annotator.display_range == "auto"

    @pytest.mark.parametrize(
        ("kind", "camera"),
        [
            pytest.param("depth_m", None, id="metric"),
            pytest.param("disparity_px", CAMERA, id="disparity-with-camera"),
        ],
    )
    def test_metric_scale_reads_display_range_in_maps_unit(
        self, kind: str, camera: sv.DepthCamera | None
    ) -> None:
        """Coloured as metres, auto still renders like (3, 98) in the map's unit."""
        values = np.tile(np.arange(1, 101, dtype=np.float32), (2, 1))
        depth_map = sv.DepthMap(values, kind=kind, camera=camera)
        explicit = sv.DepthAnnotator(scale="metric", display_range=(3.0, 98.0))
        expected = explicit.annotate(np.zeros((2, 100, 3), np.uint8), depth_map)

        annotated = sv.DepthAnnotator(scale="metric").annotate(
            np.zeros((2, 100, 3), np.uint8), depth_map
        )

        np.testing.assert_array_equal(annotated, expected)

    @pytest.mark.parametrize(
        "display_range",
        [
            pytest.param((10.0, 100.0), id="tuple"),
            pytest.param(sv.DepthClipRange((10.0, 100.0)), id="clip-range"),
        ],
    )
    def test_metric_scale_converts_disparity_range_through_camera(
        self, display_range: tuple[float, float] | sv.DepthClipRange
    ) -> None:
        """A (10, 100) px range spans 1 to 10 m, so 10 px is far and 100 px near."""
        depth_map = sv.DepthMap(
            np.array([[10.0, 100.0]], np.float32), kind="disparity_px", camera=CAMERA
        )
        scene = np.zeros((1, 2, 3), dtype=np.uint8)

        sv.DepthAnnotator(scale="metric", display_range=display_range).annotate(
            scene, depth_map
        )

        assert _rgb(scene) == [[TURBO[0], TURBO[255]]]

    @pytest.mark.parametrize(
        ("values", "kind", "camera", "scene_fill", "expected_rgb"),
        [
            # With doffs_px = -5, 2 px has no distance: unpainted and out of the range.
            pytest.param(
                [[2.0, 10.0, 105.0]],
                "disparity_px",
                sv.DepthCamera(fx_px=1000.0, baseline_m=0.1, doffs_px=-5.0),
                7,
                [[[7, 7, 7], TURBO[0], TURBO[255]]],
                id="disparity-without-distance",
            ),
            # `to_depth` drops a distance that converts to infinity, so colouring metres
            # from the converted frame must drop it too, not only
            # `disparity + doffs_px <= 0`.
            pytest.param(
                [[1e-44, 10.0, 100.0]],
                "disparity_px",
                CAMERA,
                7,
                [[[7, 7, 7], TURBO[0], TURBO[255]]],
                id="disparity-with-overflowing-distance",
            ),
            # Flipping the ramp for metres does not move a flat map to the near end.
            pytest.param(
                [[2.0, 2.0], [2.0, 2.0]],
                "depth_m",
                None,
                0,
                [[TURBO[0], TURBO[0]], [TURBO[0], TURBO[0]]],
                id="flat-map-takes-far-end",
            ),
        ],
    )
    def test_metric_scale_paints_by_usable_distance(
        self,
        values: list[list[float]],
        kind: str,
        camera: sv.DepthCamera | None,
        scene_fill: int,
        expected_rgb: list[list[list[int]]],
    ) -> None:
        """Pixels without a usable distance stay unpainted; flat maps stay far."""
        depth_map = sv.DepthMap(np.array(values, np.float32), kind=kind, camera=camera)
        scene = np.full((*depth_map.values.shape, 3), scene_fill, dtype=np.uint8)

        sv.DepthAnnotator(scale="metric").annotate(scene, depth_map)

        assert _rgb(scene) == expected_rgb

    @pytest.mark.parametrize(
        "display_range",
        [
            pytest.param((0.0, 10.0), id="tuple"),
            pytest.param(sv.DepthClipRange((0.0, 10.0)), id="clip-range"),
            pytest.param(sv.DepthClipRange((0.0, 0.0)), id="flat-clip-range"),
        ],
    )
    def test_rejects_disparity_range_reaches_infinite_depth(
        self, display_range: tuple[float, float] | sv.DepthClipRange
    ) -> None:
        """Coloured as metres, a disparity range must start above -doffs_px."""
        depth_map = sv.DepthMap(
            np.ones((1, 1), np.float32), kind="disparity_px", camera=CAMERA
        )
        annotator = sv.DepthAnnotator(scale="metric", display_range=display_range)

        with pytest.raises(ValueError, match="display_range"):
            annotator.annotate(np.zeros((1, 1, 3), np.uint8), depth_map)


class TestDepthAnnotatorKinds:
    @pytest.mark.parametrize(
        ("kind", "first_index", "last_index"),
        [
            pytest.param("disparity_px", 0, 255, id="disparity-large-is-near"),
            pytest.param("relative_inverse", 0, 255, id="relative-large-is-near"),
            pytest.param("depth_m", 255, 0, id="metric-small-is-near"),
        ],
    )
    def test_auto_range_paints_nearest_pixel_warm(
        self, kind: str, first_index: int, last_index: int
    ) -> None:
        """Under auto the nearest pixel takes Turbo's warm end, whatever the kind.

        The first five pixels hold 2 and the last five 50, so both 2nd and 98th
        percentiles land on a plateau and the range is exactly (2, 50).
        """
        values = np.concatenate(
            [np.full(5, 2.0), np.linspace(3.0, 49.0, 90), np.full(5, 50.0)]
        )
        depth_map = sv.DepthMap(values.reshape(10, 10).astype(np.float32), kind=kind)
        scene = np.zeros((10, 10, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range="auto").annotate(scene, depth_map)

        assert _rgb(scene)[0][0] == TURBO[first_index]
        assert _rgb(scene)[9][9] == TURBO[last_index]

    @pytest.mark.parametrize(
        "display_range",
        [
            pytest.param((0.0, 1.0), id="explicit-range"),
            pytest.param("auto", id="auto-range"),
        ],
    )
    def test_relative_zero_is_painted_farthest_and_negative_is_unpainted(
        self, display_range: str | tuple[float, float]
    ) -> None:
        """A relative map's exact 0 is its farthest real pixel; negatives have no
        depth."""
        depth_map = sv.DepthMap(
            np.array([[-1.0, 0.0, 1.0]], np.float32), kind="relative_inverse"
        )
        scene = np.full((1, 3, 3), 7, dtype=np.uint8)

        sv.DepthAnnotator(display_range=display_range).annotate(scene, depth_map)

        assert _rgb(scene) == [[[7, 7, 7], TURBO[0], TURBO[255]]]


class TestPercentileRange:
    @pytest.mark.parametrize(("low", "high"), INVALID_PERCENTILE_PAIRS)
    def test_rejects_invalid_percentiles(self, low: float, high: float) -> None:
        """Percentiles must satisfy 0 <= low < high <= 100."""
        values = np.ones(4, np.float32)

        with pytest.raises(ValueError, match="percentiles"):
            _percentile_range(values, _Conversion(), low, high)

    def test_converts_to_depth_with_swapped_ends(self) -> None:
        """A depth range comes from the disparity ranks through the camera."""
        disparity = np.arange(10, 110, 10, dtype=np.float32)
        conversion = _resolve_conversion(
            sv.DepthKind.DISPARITY_PX, CAMERA, sv.DepthScale.METRIC
        )

        value_range = _percentile_range(disparity, conversion, 0, 100)

        assert value_range == pytest.approx((1.0, 10.0))


@pytest.mark.parametrize("doffs_px", [-5.0, 0.0, 5.0])
def test_inverse_of_depth_is_disparity_it_came_from(doffs_px: float) -> None:
    """Colouring metres on the inverse scale gives disparity, `doffs_px` included.

    Disparity is fx * B / Z - doffs_px, the inverse of what `to_depth` applies, so
    a map converted to metres and back keeps its disparities.
    """
    camera = sv.DepthCamera(fx_px=1000.0, baseline_m=0.1, doffs_px=doffs_px)
    disparity = np.array([[20.0, 50.0, 100.0]], np.float32)
    depth_map = sv.DepthMap(disparity, kind="disparity_px", camera=camera).to_depth()
    conversion = _resolve_conversion(
        sv.DepthKind.DEPTH_M, camera, sv.DepthScale.INVERSE
    )

    converted = conversion.apply(depth_map.values)

    np.testing.assert_allclose(converted, disparity, rtol=1e-5)


class TestDepthClipRange:
    @pytest.mark.parametrize(
        ("count", "percentiles", "expected"),
        [
            pytest.param(100, {}, (3.0, 98.0), id="default-2-98"),
            pytest.param(
                100,
                {"low_percentile": 10, "high_percentile": 90},
                (11.0, 90.0),
                id="custom-10-90",
            ),
            pytest.param(
                100,
                {"low_percentile": 25, "high_percentile": 75},
                (26.0, 75.0),
                id="custom-25-75",
            ),
            pytest.param(
                100,
                {"low_percentile": 0, "high_percentile": 100},
                (1.0, 100.0),
                id="extremes",
            ),
            pytest.param(
                10,
                {"low_percentile": 50, "high_percentile": 100},
                (6.0, 10.0),
                id="half-rank-rounds-up",
            ),
        ],
    )
    def test_below_sample_cap_takes_nearest_rank_values(
        self,
        count: int,
        percentiles: dict[str, float],
        expected: tuple[float, float],
    ) -> None:
        """Without thinning the range is the nearest-rank values of all the maps.

        Over the values 1 to `count` the value at rank `floor(p / 100 * (count - 1) +
        0.5)` (0-based, halves rounding up) is worked out by hand: 2 and 98 give 3
        and 98 of 1..100, and the 50th of 1..10 is rank 4.5 -> 5, the value 6. The
        values are split over three maps in descending order to show that maps merge.
        """
        values = np.arange(count, 0, -1, dtype=np.float32)
        frames = [
            sv.DepthMap(part.reshape(1, -1), kind="depth_m")
            for part in np.array_split(values, 3)
        ]

        clip_range = sv.DepthClipRange.from_depth_maps(frames, **percentiles)

        assert clip_range.display_range == expected

    @pytest.mark.parametrize(
        "percentiles",
        [
            pytest.param({}, id="default-2-98"),
            pytest.param(
                {"low_percentile": 10, "high_percentile": 90}, id="custom-10-90"
            ),
        ],
    )
    def test_thinned_clip_approximates_percentiles_of_all_values(
        self, percentiles: dict[str, float]
    ) -> None:
        """Past the per-map sample cap the range estimates the clip's percentiles.

        Three maps of 160,000 evenly spread values are each thinned to about 65,536; the
        estimate must land within a quarter unit of NumPy's percentiles of every value.
        """
        frames = _spread_frames(3)
        every_value = np.concatenate([frame.values.ravel() for frame in frames])
        low = percentiles.get("low_percentile", 2)
        high = percentiles.get("high_percentile", 98)

        clip_range = sv.DepthClipRange.from_depth_maps(frames, **percentiles)

        assert clip_range.display_range == pytest.approx(
            tuple(np.percentile(every_value, [low, high])), abs=0.25
        )

    def test_thinned_clip_gives_same_range_on_every_call(self) -> None:
        """The thinning is seeded, so one clip always yields one range."""
        frames = _spread_frames(3)
        first = sv.DepthClipRange.from_depth_maps(frames)

        second = sv.DepthClipRange.from_depth_maps(frames)

        assert second == first

    def test_generator_gives_same_range_as_list(self) -> None:
        """A clip read from a generator is estimated like the same clip as a list."""
        frames = _spread_frames(3)
        from_list = sv.DepthClipRange.from_depth_maps(frames)

        from_generator = sv.DepthClipRange.from_depth_maps(frame for frame in frames)

        assert from_generator == from_list

    def test_reads_clip_in_one_pass(self) -> None:
        """The clip is iterated exactly once, so a one-shot source is not lost."""
        frames = _SinglePassFrames(_spread_frames(2))

        sv.DepthClipRange.from_depth_maps(frames)

        assert frames.iterations == 1

    def test_reads_generator(self) -> None:
        """Maps are read once from an iterator."""
        frames = (
            sv.DepthMap(np.full((2, 2), depth, np.float32), kind="depth_m")
            for depth in (1.0, 3.0)
        )

        clip_range = sv.DepthClipRange.from_depth_maps(
            frames, low_percentile=0, high_percentile=100
        )

        assert clip_range == sv.DepthClipRange(display_range=(1.0, 3.0))

    @pytest.mark.parametrize(("low", "high"), INVALID_PERCENTILE_PAIRS)
    def test_rejects_invalid_percentiles_before_reading_clip(
        self, low: float, high: float
    ) -> None:
        """Percentiles outside 0 <= low < high <= 100 fail before any map is read.

        A generator is meant to be read once, so rejecting bad percentiles only after
        consuming it would lose the clip.
        """
        frames = _SinglePassFrames(
            [sv.DepthMap(np.ones((2, 2), np.float32), kind="depth_m")]
        )

        with pytest.raises(ValueError, match="percentiles"):
            sv.DepthClipRange.from_depth_maps(
                frames, low_percentile=low, high_percentile=high
            )

        assert frames.iterations == 0

    @pytest.mark.parametrize(
        ("frames", "percentiles", "expected_ends"),
        [
            # Depth only on odd pixels still yields a range.
            pytest.param(
                [
                    sv.DepthMap(
                        np.array(
                            [[0, 0, 0, 0], [0, 5, 0, 0], [0, 0, 0, 0], [0, 0, 0, 7]],
                            np.float32,
                        ),
                        kind="depth_m",
                    )
                ],
                {"low_percentile": 0, "high_percentile": 100},
                (5.0, 7.0),
                id="depth-on-odd-pixels-only",
            ),
            # Past both sample caps, a clip of one structured frame keeps its range.
            pytest.param(
                [
                    sv.DepthMap(
                        np.tile(
                            np.array([1.0, 1.0, 100.0, 100.0], np.float32), (512, 256)
                        ),
                        kind="depth_m",
                    )
                ]
                * 70,
                {},
                (1.0, 100.0),
                id="long-clip-of-repeated-frame",
            ),
            # A clip of one value yields a flat range rather than failing.
            pytest.param(
                [sv.DepthMap(np.full((2, 2), 4.0, np.float32), kind="depth_m")],
                {},
                (4.0, 4.0),
                id="flat-clip",
            ),
            # A map without depth adds nothing, so the range comes from the other maps.
            pytest.param(
                [
                    sv.DepthMap(np.full((2, 2), np.nan, np.float32), kind="depth_m"),
                    sv.DepthMap(np.array([[2.0, 8.0]], np.float32), kind="depth_m"),
                ],
                {"low_percentile": 0, "high_percentile": 100},
                (2.0, 8.0),
                id="map-without-depth-first",
            ),
            pytest.param(
                [
                    sv.DepthMap(np.array([[2.0, 8.0]], np.float32), kind="depth_m"),
                    sv.DepthMap(np.full((2, 2), np.nan, np.float32), kind="depth_m"),
                ],
                {"low_percentile": 0, "high_percentile": 100},
                (2.0, 8.0),
                id="map-without-depth-last",
            ),
            # Ranks round(0.1 * 10) = 1 and round(0.9 * 10) = 9 of the sorted values
            # 1 to 11 are interior, so neither end is a minimum or maximum.
            pytest.param(
                [
                    sv.DepthMap(
                        np.array([[11, 9, 7, 5, 3, 1]], np.float32), kind="depth_m"
                    ),
                    sv.DepthMap(
                        np.array([[2, 4, 6, 8, 10]], np.float32), kind="depth_m"
                    ),
                ],
                {"low_percentile": 10, "high_percentile": 90},
                (2.0, 10.0),
                id="interior-percentile-ranks",
            ),
        ],
    )
    def test_range_matches_clip_percentiles(
        self,
        frames: list[sv.DepthMap],
        percentiles: dict[str, float],
        expected_ends: tuple[float, float],
    ) -> None:
        """The clip range matches the selected percentiles of valid depths."""
        clip_range = sv.DepthClipRange.from_depth_maps(frames, **percentiles)

        assert clip_range == sv.DepthClipRange(display_range=expected_ends)

    def test_many_one_pixel_frames_keep_every_value(self) -> None:
        """Merging the per-frame samples of a long, sparse clip loses no value.

        One pixel per frame never reaches a sample cap, so every value is kept; past the
        limit on held sample arrays they are merged, and the clip's minimum and maximum
        must survive that.
        """
        count = _CLIP_SAMPLE_ARRAYS + 1
        frames = (
            sv.DepthMap(np.full((1, 1), value, np.float32), kind="disparity_px")
            for value in range(1, count + 1)
        )

        clip_range = sv.DepthClipRange.from_depth_maps(
            frames, low_percentile=0, high_percentile=100
        )

        assert clip_range.display_range == (1.0, float(count))

    def test_halving_keeps_early_and_late_frames_alike_on_drifting_clip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Thinning repeatedly does not favour the clip's late frames over early ones.

        Sixty-four maps of 10,000 values each drift upward, map `t` spreading evenly
        over `t + 1` to `t + 2`. With the sample budget cut to 40,000 the clip's samples
        are halved seven times, so later maps must be kept at the halved rate, or they
        would be over-represented against the early maps. The range must still match
        NumPy's percentiles of the full clip.
        """
        monkeypatch.setattr(depth_annotators, "_CLIP_SAMPLE_BUDGET", 40_000)
        spread = np.arange(10_000, dtype=np.float64) / 10_000
        frames = [
            sv.DepthMap((index + 1 + spread).reshape(100, 100), kind="depth_m")
            for index in range(64)
        ]
        every_value = np.concatenate([frame.values.ravel() for frame in frames])

        clip_range = sv.DepthClipRange.from_depth_maps(frames)

        assert clip_range.display_range == pytest.approx(
            tuple(np.percentile(every_value, [2, 98])), abs=1.0
        )

    @pytest.mark.parametrize(
        ("frames", "match"),
        [
            pytest.param([], "no depth", id="empty-clip"),
            pytest.param(
                [sv.DepthMap(np.zeros((2, 2), np.float32), kind="depth_m")],
                "no depth",
                id="no-depth",
            ),
            pytest.param(
                [sv.DepthMap(np.full((2, 2), np.nan, np.float32), kind="depth_m")],
                "no depth",
                id="all-nan",
            ),
            pytest.param(
                [sv.DepthMap(np.full((2, 2), -np.inf, np.float32), kind="depth_m")],
                "no depth",
                id="all-negative-infinity",
            ),
            pytest.param(
                [
                    sv.DepthMap(np.ones((2, 2), np.float32), kind="depth_m"),
                    sv.DepthMap(np.ones((2, 2), np.float32), kind="disparity_px"),
                ],
                "one kind",
                id="mixed-kinds",
            ),
            pytest.param(
                [
                    sv.DepthMap(np.zeros((2, 2), np.float32), kind="depth_m"),
                    sv.DepthMap(np.ones((2, 2), np.float32), kind="disparity_px"),
                ],
                "one kind",
                id="mixed-kinds-after-map-without-depth",
            ),
        ],
    )
    def test_rejects_clips_without_one_kind_of_depth(
        self, frames: list[sv.DepthMap], match: str
    ) -> None:
        """A clip needs depth, all of one kind; a map without depth still has a kind."""
        with pytest.raises(ValueError, match=match):
            sv.DepthClipRange.from_depth_maps(frames)

    @pytest.mark.parametrize(
        ("display_range", "match"),
        [
            pytest.param((2.0, 1.0), "two finite numbers", id="low-above-high"),
            pytest.param((0.0, np.inf), "two finite numbers", id="inf-bound"),
            pytest.param((-np.inf, 1.0), "two finite numbers", id="negative-inf-bound"),
            pytest.param((np.nan, 1.0), "two finite numbers", id="nan-low"),
            pytest.param((0.0, np.nan), "two finite numbers", id="nan-high"),
            pytest.param((-3e38, 3e38), "two finite numbers", id="span-overflow"),
            pytest.param(
                ("near", "far"),
                r"\(low, high\) pair of numbers",
                id="non-numeric-bounds",
            ),
            pytest.param(
                (1.0, 2.0, 3.0), r"\(low, high\) pair of numbers", id="wrong-length"
            ),
        ],
    )
    def test_rejects_unusable_range(self, display_range: Any, match: str) -> None:
        """The range must be two finite numbers, low to high, that fit in float32."""
        with pytest.raises(ValueError, match=match):
            sv.DepthClipRange(display_range=display_range)

    @pytest.mark.parametrize(
        "display_range",
        [
            pytest.param([1, 3], id="list"),
            pytest.param((1, 3), id="int-tuple"),
            pytest.param(np.array([1.0, 3.0]), id="array"),
        ],
    )
    def test_accepts_any_pair_of_numbers(self, display_range: Any) -> None:
        """A list, integers or an array are normalised to a tuple of floats."""
        clip_range = sv.DepthClipRange(display_range=display_range)

        assert clip_range.display_range == (1.0, 3.0)
        assert all(isinstance(bound, float) for bound in clip_range.display_range)


class TestDepthAnnotatorScene:
    def test_stretches_smaller_map_over_scene(self) -> None:
        """Each scene pixel shows the map pixel under its centre."""
        depth_map = sv.DepthMap(np.array([[1.0, 2.0]], np.float32), kind="disparity_px")
        scene = np.zeros((2, 4, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range=(1.0, 2.0)).annotate(scene, depth_map)

        far, near = TURBO[0], TURBO[255]
        assert _rgb(scene) == [[far, far, near, near], [far, far, near, near]]

    def test_leaves_map_values_untouched(self) -> None:
        """Annotating never writes to the map's values, which alias a float32 input."""
        values = np.array([[np.nan, 1.0, 2.0]], np.float32)
        depth_map = sv.DepthMap(values, kind="disparity_px")
        scene = np.zeros((1, 3, 3), dtype=np.uint8)

        sv.DepthAnnotator(display_range=(1.0, 2.0)).annotate(scene, depth_map)

        np.testing.assert_array_equal(values, [[np.nan, 1.0, 2.0]])

    @pytest.mark.parametrize("mode", ["RGB", "RGBA"])
    def test_annotates_pillow_images(self, mode: str) -> None:
        """A Pillow scene is annotated and returned as a Pillow image in RGB order."""
        depth_map = sv.DepthMap(np.array([[2.0]], np.float32), kind="disparity_px")
        scene = Image.new(mode, (1, 1))

        result = sv.DepthAnnotator(display_range=(1.0, 2.0)).annotate(scene, depth_map)

        assert isinstance(result, Image.Image)
        pixel = result.getpixel((0, 0))
        assert isinstance(pixel, tuple)
        assert list(pixel)[:3] == TURBO[255]

    def test_returns_scene_it_drew_on(self) -> None:
        """A NumPy scene is drawn on in place and returned as the same object."""
        depth_map = sv.DepthMap(np.array([[2.0]], np.float32), kind="disparity_px")
        scene = np.zeros((1, 1, 3), dtype=np.uint8)

        result = sv.DepthAnnotator(display_range=(1.0, 2.0)).annotate(scene, depth_map)

        assert result is scene

    @pytest.mark.parametrize(
        "scene",
        [
            pytest.param(np.zeros((2, 2), np.uint8), id="two-dimensional"),
            pytest.param(np.zeros((2, 2, 1), np.uint8), id="single-channel"),
            pytest.param(np.zeros((2, 2, 4), np.uint8), id="four-channel"),
            pytest.param(Image.new("L", (2, 2)), id="pillow-grayscale"),
        ],
    )
    def test_rejects_numpy_scene_without_three_channels_or_grayscale_pillow(
        self, scene: Any
    ) -> None:
        """Reject NumPy scenes without 3 channels and grayscale Pillow images."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind="disparity_px")

        with pytest.raises(ValueError, match="3-channel"):
            sv.DepthAnnotator().annotate(scene, depth_map)

    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param(np.float32, id="float32"),
            pytest.param(np.uint16, id="uint16"),
            pytest.param(np.int32, id="int32"),
        ],
    )
    def test_rejects_scene_is_not_uint8(self, dtype: Any) -> None:
        """Only 8-bit scenes can be drawn on, so both backends see the same input."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind="disparity_px")
        scene = np.zeros((2, 2, 3), dtype=dtype)

        with pytest.raises(ValueError, match="uint8"):
            sv.DepthAnnotator().annotate(scene, depth_map)

    def test_stretches_holes_of_smaller_map_with_its_colours(self) -> None:
        """The valid-depth mask is resampled with the colours, so holes stay holes.

        The left map pixel has no depth and the right one is the near end; stretched
        over four columns, the left two keep the scene and the right two are painted.
        """
        depth_map = sv.DepthMap(
            np.array([[np.nan, 2.0]], np.float32), kind="disparity_px"
        )
        scene = np.full((2, 4, 3), 7, dtype=np.uint8)
        annotator = sv.DepthAnnotator(colormap="grayscale", display_range=(1.0, 2.0))

        annotator.annotate(scene, depth_map)

        kept, painted = [7, 7, 7], [255, 255, 255]
        assert _rgb(scene) == [[kept, kept, painted, painted]] * 2

    @pytest.mark.parametrize("kind", ["disparity_px", "depth_m", "relative_inverse"])
    def test_leaves_scene_unchanged_when_map_has_no_depth(self, kind: str) -> None:
        """A map without a single valid pixel paints nothing, whatever its kind."""
        values = np.array([[np.nan, -1.0], [-np.inf, np.inf]], np.float32)
        depth_map = sv.DepthMap(values, kind=kind)
        scene = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

        sv.DepthAnnotator(display_range="auto").annotate(scene, depth_map)

        np.testing.assert_array_equal(scene, np.arange(12).reshape(2, 2, 3))

    @pytest.mark.parametrize(
        ("map_shape", "scene_shape", "rows", "columns"),
        [
            pytest.param((3, 3), (2, 2), [0, 2], [0, 2], id="downscale"),
            pytest.param(
                (3, 5),
                (5, 7),
                [0, 0, 1, 2, 2],
                [0, 1, 1, 2, 3, 3, 4],
                id="non-integer-upscale",
            ),
            pytest.param((3, 3), (1, 1), [1], [1], id="one-pixel-scene"),
            pytest.param((1, 4), (2, 4), [0, 0], [0, 1, 2, 3], id="single-row-map"),
        ],
    )
    def test_each_scene_pixel_shows_map_pixel_under_its_centre(
        self,
        map_shape: tuple[int, int],
        scene_shape: tuple[int, int],
        rows: list[int],
        columns: list[int],
    ) -> None:
        """A map of another size is stretched so each scene pixel samples its centre.

        Grayscale over (1, 16) paints map value v as gray 17 * (v - 1), so the scene
        shows which map pixel each of its pixels sampled. `rows` and `columns` are the
        map indices under the scene pixel centres, `floor((i + 0.5) * map / scene)`,
        worked out by hand for ratios that never put a centre on a pixel edge.
        """
        values = np.arange(1, np.prod(map_shape) + 1, dtype=np.float32)
        values = values.reshape(map_shape)
        depth_map = sv.DepthMap(values, kind="disparity_px")
        scene = np.zeros((*scene_shape, 3), dtype=np.uint8)
        annotator = sv.DepthAnnotator(colormap="grayscale", display_range=(1.0, 16.0))
        expected_gray = 17 * (values[np.ix_(rows, columns)] - 1)

        annotator.annotate(scene, depth_map)

        np.testing.assert_array_equal(
            scene, np.repeat(expected_gray[..., np.newaxis], 3, axis=2)
        )

    def test_rejects_unsupported_scene_type(self) -> None:
        """A scene that is neither a NumPy array nor a Pillow image raises TypeError."""
        depth_map = sv.DepthMap(np.ones((1, 1), np.float32), kind="disparity_px")
        annotator = sv.DepthAnnotator()

        with pytest.raises(TypeError, match="Unsupported image type"):
            annotator.annotate(cast(Any, "not_an_image"), depth_map)

    def test_rejects_unknown_scale(self) -> None:
        """The scale must be inverse or metric."""
        with pytest.raises(ValueError, match="Invalid depth scale"):
            sv.DepthAnnotator(scale="metres")

    def test_raises_for_depth_on_relative_map(self) -> None:
        """Relative inverse depth has no metres to colour."""
        depth_map = sv.DepthMap(np.ones((2, 2), np.float32), kind="relative_inverse")

        with pytest.raises(ValueError, match="no metric scale"):
            sv.DepthAnnotator(scale="metric").annotate(
                np.zeros((2, 2, 3), np.uint8), depth_map
            )
