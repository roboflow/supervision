"""Tests for supervision.metrics.utils.object_size — mask pixel-count path."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from supervision.config import AREA_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.metrics.core import MetricTarget
from supervision.metrics.utils.object_size import (
    SIZE_THRESHOLDS,
    ObjectSizeCategory,
    get_bbox_size_category,
    get_detection_areas,
    get_detection_size_category,
    get_mask_size_category,
    get_obb_size_category,
)


def _reference_mask_size_category(mask: np.ndarray) -> np.ndarray:
    """Reference categorization using a plain ``np.sum`` area."""
    areas = np.sum(mask, axis=(1, 2))
    result = np.full(areas.shape, ObjectSizeCategory.ANY.value)
    sm, lg = SIZE_THRESHOLDS
    result[areas < sm] = ObjectSizeCategory.SMALL.value
    result[(areas >= sm) & (areas < lg)] = ObjectSizeCategory.MEDIUM.value
    result[areas >= lg] = ObjectSizeCategory.LARGE.value
    return result


class TestGetMaskSizeCategory:
    """Verify the count_nonzero-based mask area categorization."""

    @pytest.mark.parametrize(
        ("n", "h", "w", "seed"),
        [
            pytest.param(0, 8, 8, 1, id="empty"),
            pytest.param(1, 40, 40, 2, id="single"),
            pytest.param(6, 64, 64, 3, id="batch"),
            pytest.param(4, 200, 200, 4, id="across-thresholds"),
        ],
    )
    def test_matches_sum_based_reference(
        self, n: int, h: int, w: int, seed: int
    ) -> None:
        """Categories match a plain ``np.sum(axis=(1, 2))`` reference."""
        rng = np.random.default_rng(seed)
        mask = rng.random((n, h, w)) < rng.random()
        np.testing.assert_array_equal(
            get_mask_size_category(mask), _reference_mask_size_category(mask)
        )

    def test_threshold_boundaries(self) -> None:
        """Pixel counts on each SMALL/MEDIUM/LARGE boundary land in the right bin."""
        sm, lg = SIZE_THRESHOLDS
        mask = np.zeros((3, 100, 100), dtype=bool)
        mask[0].flat[: sm - 1] = True  # below SMALL threshold -> SMALL
        mask[1].flat[:sm] = True  # exactly SMALL threshold -> MEDIUM
        mask[2].flat[:lg] = True  # exactly LARGE threshold -> LARGE
        np.testing.assert_array_equal(
            get_mask_size_category(mask),
            [
                ObjectSizeCategory.SMALL.value,
                ObjectSizeCategory.MEDIUM.value,
                ObjectSizeCategory.LARGE.value,
            ],
        )


@pytest.mark.parametrize(
    ("fn_size_category", "coordinates"),
    [
        pytest.param(
            get_bbox_size_category,
            np.array([[0, 0, 65536, 65536]], dtype=np.int32),
            id="bounding-box-product-overflow",
        ),
        pytest.param(
            get_bbox_size_category,
            np.array([[2**60, 2**60, 2**60 + 100, 2**60 + 100]], dtype=np.int64),
            id="bounding-box-offset-precision",
        ),
        pytest.param(
            get_obb_size_category,
            np.array(
                [[[0, 0], [65536, 0], [65536, 65536], [0, 65536]]],
                dtype=np.int32,
            ),
            id="oriented-bounding-box-product-overflow",
        ),
        pytest.param(
            get_obb_size_category,
            np.array(
                [
                    [
                        [2**60, 2**60],
                        [2**60 + 100, 2**60],
                        [2**60 + 100, 2**60 + 100],
                        [2**60, 2**60 + 100],
                    ]
                ],
                dtype=np.int64,
            ),
            id="oriented-bounding-box-offset-precision",
        ),
        # A skinny int64 polygon keeps its exact area category after cancellation.
        pytest.param(
            get_obb_size_category,
            np.array(
                [[[0, 0], [2**60, 2**60], [2**60 - 1, 2**60 + 1], [-1, 1]]],
                dtype=np.int64,
            ),
            id="oriented-bounding-box-skinny-int64",
        ),
        # Float16 coordinates are promoted before shoelace products overflow.
        pytest.param(
            get_obb_size_category,
            np.array(
                [[[100, 100], [200, 100], [200, 200], [100, 200]]], dtype=np.float16
            ),
            id="oriented-bounding-box-float16-products",
        ),
    ],
)
def test_size_category_avoids_overflow_and_precision_loss(
    fn_size_category: Callable[[np.ndarray], np.ndarray], coordinates: np.ndarray
) -> None:
    """Integer and float16 coordinates avoid overflow and precision loss."""
    np.testing.assert_array_equal(
        fn_size_category(coordinates), [ObjectSizeCategory.LARGE.value]
    )


class TestFloatingBoxSizeCategory:
    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
        reason="longdouble has no additional precision",
    )
    def test_wide_float_preserves_box_extent(self) -> None:
        """Classify a small extent at a large offset using its original precision."""
        origin = np.longdouble(2**53)
        xyxy = np.array([[origin, 0, origin + 1, 1024]], dtype=np.longdouble)

        result = get_bbox_size_category(xyxy)

        np.testing.assert_array_equal(result, [ObjectSizeCategory.MEDIUM.value])

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
        reason="longdouble has no additional precision",
    )
    def test_masked_area_uses_wide_box_extent(self) -> None:
        """Subtract wide box corners before rounding their area to float64."""
        origin = np.longdouble(2**53)
        detections = Detections(
            xyxy=np.array([[origin, 0, origin + 1, 1024]], dtype=np.longdouble),
            data={AREA_DATA_FIELD: np.ma.array([0.0], mask=[True])},
        )

        result = get_detection_areas(detections)

        np.testing.assert_array_equal(result, [1024.0])

    @pytest.mark.parametrize(
        ("xyxy", "expected"),
        [
            pytest.param(
                np.array([[0, 0, 32.03125, 31.96875]], dtype=np.float16),
                ObjectSizeCategory.SMALL,
                id="float16-just-below-medium",
            ),
            pytest.param(
                np.array([[0, 0, 96.0625, 95.9375]], dtype=np.float16),
                ObjectSizeCategory.MEDIUM,
                id="float16-just-below-large",
            ),
            pytest.param(
                np.array([[0, 0, 32.00390625, 31.99609375]], dtype=np.float32),
                ObjectSizeCategory.SMALL,
                id="float32-just-below-medium",
            ),
            # area 90000 exceeds the float16 maximum of 65504
            pytest.param(
                np.array([[0, 0, 300, 300]], dtype=np.float16),
                ObjectSizeCategory.LARGE,
                id="float16-area-past-dtype-maximum",
            ),
        ],
    )
    def test_box_is_sized_from_exact_area(
        self, xyxy: np.ndarray, expected: ObjectSizeCategory
    ) -> None:
        """Dtype rounding or overflow of the area must not change the category."""
        with np.errstate(over="raise"):
            result = get_bbox_size_category(xyxy)

        np.testing.assert_array_equal(result, [expected.value])

    def test_detection_just_below_medium_is_sized_as_small(self) -> None:
        """A float16 detection whose box area is just below 32 * 32 is small."""
        detections = Detections(
            xyxy=np.array([[0, 0, 32.03125, 31.96875]], dtype=np.float16)
        )

        result = get_detection_size_category(detections, MetricTarget.BOXES)

        np.testing.assert_array_equal(result, [ObjectSizeCategory.SMALL.value])


@pytest.mark.parametrize(
    ("detections", "metric_target", "expected_category"),
    [
        # OBB fallback keeps integer coordinates exact at large offsets.
        pytest.param(
            Detections(
                xyxy=np.array([[0, 0, 100, 100]], dtype=np.float32),
                data={
                    ORIENTED_BOX_COORDINATES: np.array(
                        [[[0, 0], [100, 0], [100, 100], [0, 100]]], dtype=np.int64
                    )
                    + 2**60
                },
            ),
            MetricTarget.ORIENTED_BOUNDING_BOXES,
            ObjectSizeCategory.LARGE,
            id="oriented-box-int64-offset",
        ),
        pytest.param(
            Detections(
                xyxy=np.array([[0, 0, 2**60, 2**60]], dtype=np.int64),
                data={
                    ORIENTED_BOX_COORDINATES: np.array(
                        [[[0, 0], [2**60, 2**60], [2**60 - 1, 2**60 + 1], [-1, 1]]],
                        dtype=np.int64,
                    )
                },
            ),
            MetricTarget.ORIENTED_BOUNDING_BOXES,
            ObjectSizeCategory.LARGE,
            id="oriented-box-skinny-int64",
        ),
        # Float16 polygon area is calculated without overflow.
        pytest.param(
            Detections(
                xyxy=np.array([[100, 100, 200, 200]], dtype=np.float32),
                data={
                    ORIENTED_BOX_COORDINATES: np.array(
                        [[[100, 100], [200, 100], [200, 200], [100, 200]]],
                        dtype=np.float16,
                    )
                },
            ),
            MetricTarget.ORIENTED_BOUNDING_BOXES,
            ObjectSizeCategory.LARGE,
            id="oriented-box-float16-products",
        ),
        # Explicit area metadata overrides geometry.
        pytest.param(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                data={AREA_DATA_FIELD: np.array([2500.0], dtype=np.float32)},
            ),
            MetricTarget.BOXES,
            ObjectSizeCategory.MEDIUM,
            id="explicit-area-metadata",
        ),
        # Geometry remains the fallback when explicit area metadata is absent.
        pytest.param(
            Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32)),
            MetricTarget.BOXES,
            ObjectSizeCategory.SMALL,
            id="geometry-without-area-metadata",
        ),
        # A masked area counts as absent.
        pytest.param(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                data={AREA_DATA_FIELD: np.ma.array([1e12], mask=[True])},
            ),
            MetricTarget.BOXES,
            ObjectSizeCategory.SMALL,
            id="geometry-with-masked-area-metadata",
        ),
    ],
)
def test_detection_size_category_follows_area_source(
    detections: Detections,
    metric_target: MetricTarget,
    expected_category: ObjectSizeCategory,
) -> None:
    """Detection categories come from exact geometry unless area metadata exists."""
    result = get_detection_size_category(detections, metric_target)

    np.testing.assert_array_equal(result, [expected_category.value])


@pytest.mark.parametrize("hidden_area", [50.0, 1e12, np.nan])
@pytest.mark.parametrize(
    ("metric_target", "geometry_area"),
    [
        pytest.param(MetricTarget.BOXES, 100.0, id="boxes"),
        pytest.param(MetricTarget.MASKS, 6.0, id="masks"),
        pytest.param(MetricTarget.ORIENTED_BOUNDING_BOXES, 40.0, id="oriented-boxes"),
    ],
)
def test_masked_area_is_taken_from_metric_target(
    metric_target: MetricTarget, geometry_area: float, hidden_area: float
) -> None:
    """Only a masked area is measured, whatever value it hides."""
    mask = np.zeros((3, 20, 20), dtype=bool)
    mask[0, :4, :4] = True
    mask[1, :2, :3] = True
    mask[2, :6, :5] = True
    detections = Detections(
        xyxy=np.array([[0, 0, 8, 8], [0, 0, 10, 10], [0, 0, 12, 12]]),
        mask=mask,
        data={
            AREA_DATA_FIELD: np.ma.array(
                [2500.0, hidden_area, np.nan], mask=[False, True, False]
            ),
            ORIENTED_BOX_COORDINATES: np.array(
                [
                    [[0, 0], [8, 0], [8, 3], [0, 3]],
                    [[0, 0], [10, 0], [10, 4], [0, 4]],
                    [[0, 0], [12, 0], [12, 5], [0, 5]],
                ]
            ),
        },
    )

    areas = get_detection_areas(detections, metric_target)

    np.testing.assert_array_equal(areas, [2500.0, geometry_area, np.nan])


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        pytest.param(get_detection_areas, [2500.0, 100.0], id="area"),
        pytest.param(
            get_detection_size_category,
            [ObjectSizeCategory.MEDIUM.value, ObjectSizeCategory.SMALL.value],
            id="category",
        ),
    ],
)
def test_only_masked_areas_are_measured(
    measure: Callable[[Detections], np.ndarray], expected: list[float]
) -> None:
    """A box whose own area is given is not measured, so it cannot overflow."""
    detections = Detections(
        xyxy=np.array([[0, 0, 1e200, 1e200], [0, 0, 10, 10]]),
        data={AREA_DATA_FIELD: np.ma.array([2500.0, 1.0], mask=[False, True])},
    )

    with np.errstate(over="raise"):
        result = measure(detections)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        pytest.param(get_detection_areas, [100.0, 4.0], id="area"),
        pytest.param(
            get_detection_size_category,
            [ObjectSizeCategory.SMALL.value] * 2,
            id="category",
        ),
    ],
)
def test_masked_area_measures_mask_without_validating_unrelated_box(
    measure: Callable[[Detections, MetricTarget], np.ndarray], expected: list[float]
) -> None:
    """A valid mask supplies the area even if its unrelated box is masked."""
    boxes = np.ma.array([[0, 0, 2, 2], [0, 0, 2, 2]], mask=[[False] * 4, [True] * 4])
    detections = Detections(
        xyxy=boxes,
        mask=np.ones((2, 2, 2), dtype=bool),
        data={AREA_DATA_FIELD: np.ma.array([100.0, 1.0], mask=[False, True])},
    )

    result = measure(detections, MetricTarget.MASKS)

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("origin", "width", "height", "expected_category"),
    [
        pytest.param(
            (10**10, 10**10),
            50.0,
            50.0,
            ObjectSizeCategory.MEDIUM.value,
            id="medium-large-origin",
        ),
        pytest.param(
            (500000, 9000000),
            31.99999,
            32.0,
            ObjectSizeCategory.SMALL.value,
            id="utm-origin-below-boundary",
        ),
    ],
)
def test_preserves_rectangle_area_and_category(
    origin: tuple[int, int],
    width: float,
    height: float,
    expected_category: int,
) -> None:
    """Local side lengths determine area without absolute-coordinate products."""
    corners = (
        np.array([[[0, 0], [width, 0], [width, height], [0, height]]], dtype=np.float64)
        + origin
    )
    detections = Detections(
        xyxy=np.array([[0, 0, width, height]], dtype=np.float64),
        data={ORIENTED_BOX_COORDINATES: corners},
    )
    expected_area = (corners[0, 1, 0] - corners[0, 0, 0]) * (
        corners[0, 3, 1] - corners[0, 0, 1]
    )

    areas = get_detection_areas(detections, MetricTarget.ORIENTED_BOUNDING_BOXES)
    categories = get_obb_size_category(corners)

    np.testing.assert_array_equal(areas, [expected_area])
    np.testing.assert_array_equal(categories, [expected_category])


@pytest.mark.parametrize(
    ("dtype", "offset"),
    [
        pytest.param(np.int64, 2**54, id="large-integer-offset"),
        pytest.param(np.float32, 0, id="floating-corners"),
    ],
)
@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        pytest.param(get_detection_areas, [882.0, 6498.0], id="area"),
        pytest.param(
            get_detection_size_category,
            [ObjectSizeCategory.SMALL.value, ObjectSizeCategory.MEDIUM.value],
            id="size-category",
        ),
    ],
)
def test_flat_oriented_corners_use_polygon_geometry(
    dtype: type,
    offset: int,
    measure: Callable[[Detections, MetricTarget], np.ndarray],
    expected: list[float] | list[str],
) -> None:
    """Rotated flat corners determine area and category independently of envelopes."""
    corners: np.ndarray = (
        np.array(
            [[0, 21, 21, 0, 42, 21, 21, 42], [0, 57, 57, 0, 114, 57, 57, 114]],
            dtype=dtype,
        )
        + offset
    )
    detections = Detections(
        xyxy=np.array([[0, 0, 42, 42], [0, 0, 114, 114]], dtype=dtype) + offset,
        data={ORIENTED_BOX_COORDINATES: corners},
    )

    result = measure(detections, MetricTarget.ORIENTED_BOUNDING_BOXES)

    np.testing.assert_array_equal(result, expected)


def _box_detection_areas(xyxy: np.ndarray) -> np.ndarray:
    """Return the areas of detections built from the boxes `xyxy`."""
    return get_detection_areas(Detections(xyxy=xyxy), MetricTarget.BOXES)


def _oriented_box_detection_areas(corners: np.ndarray) -> np.ndarray:
    """Return the areas of detections built from the oriented box `corners`."""
    detections = Detections(
        xyxy=np.zeros((len(corners), 4)), data={ORIENTED_BOX_COORDINATES: corners}
    )
    return get_detection_areas(detections, MetricTarget.ORIENTED_BOUNDING_BOXES)


@pytest.mark.parametrize(
    ("fn_size", "coordinates"),
    [
        pytest.param(
            get_bbox_size_category,
            np.array([[0, 0, 10 + 1000j, 10 + 1000j]]),
            id="bounding-box-category",
        ),
        pytest.param(
            get_obb_size_category,
            np.array([[[0, 0], [10 + 500j, 0], [10, 10], [0, 10]]]),
            id="oriented-bounding-box-category",
        ),
        pytest.param(
            _box_detection_areas,
            np.array([[0, 0, 10 + 1000j, 10 + 1000j]], dtype=np.complex64),
            id="bounding-box-detection-areas",
        ),
        pytest.param(
            _oriented_box_detection_areas,
            np.array([[[0, 0], [10 + 500j, 0], [10, 10], [0, 10]]]),
            id="oriented-bounding-box-detection-areas",
        ),
    ],
)
def test_size_rejects_complex_coordinates(
    fn_size: Callable[[np.ndarray], np.ndarray], coordinates: np.ndarray
) -> None:
    """Complex coordinates raise instead of losing their imaginary part."""
    with pytest.raises(TypeError, match="real-valued"):
        fn_size(coordinates)


@pytest.mark.parametrize(
    "area_data",
    [
        pytest.param(np.array([[2500.0]], dtype=np.float32), id="two-dimensional"),
    ],
)
def test_detection_size_category_rejects_invalid_area_metadata(
    area_data: np.ndarray,
) -> None:
    """Invalid area metadata is rejected instead of misaligning detections."""
    detections = Detections(
        xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        data={AREA_DATA_FIELD: area_data},
    )

    with pytest.raises(ValueError, match="area metadata"):
        get_detection_size_category(detections, MetricTarget.BOXES)
