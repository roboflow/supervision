import warnings
from typing import NoReturn

import numpy as np
import pytest

from supervision.geometry.core import Point
from supervision.geometry.utils import get_polygon_center


def generate_test_polygon(n: int) -> np.ndarray:
    """Generate a semicircle with a given number of points.

     Parameters:
         n (int): amount of points in polygon

     Returns:
         Polygon: test polygon in the form of a semicircle.

    Examples:
         ```python
         from supervision.geometry.utils import get_polygon_center
         import numpy as np

         test_polygon = generate_test_data(1000)

         get_polygon_center(test_polygon)
         Point(x=500, y=1212)
         ```
    """
    r: int = n // 2
    x_axis = np.linspace(0, 2 * r, n)
    y_axis = (r**2 - (x_axis - r) ** 2) ** 0.5 + 2 * r
    polygon: np.ndarray = np.array([x_axis, y_axis]).T

    return polygon


@pytest.mark.parametrize(
    ("polygon", "expected_result"),
    [
        (generate_test_polygon(10), Point(x=5.0, y=12.0)),
        (generate_test_polygon(50), Point(x=25.0, y=61.0)),
        (generate_test_polygon(100), Point(x=50.0, y=121.0)),
        (generate_test_polygon(1000), Point(x=500.0, y=1212.0)),
        (generate_test_polygon(3000), Point(x=1500.0, y=3637.0)),
        (generate_test_polygon(10000), Point(x=5000.0, y=12122.0)),
        (generate_test_polygon(20000), Point(x=10000.0, y=24244.0)),
        (generate_test_polygon(50000), Point(x=25000.0, y=60610.0)),
    ],
)
def test_get_polygon_center(polygon: np.ndarray, expected_result: Point) -> None:
    """Verify that get_polygon_center correctly calculates the centroid of a polygon.

    Scenario: Calculating the center point (centroid) of various polygons.
    Expected: The returned `Point` correctly represents the average position of all
    polygon vertices, which is used for placing labels or markers at the center
    of detected objects.
    """
    result = get_polygon_center(polygon)
    assert result == expected_result


@pytest.mark.parametrize(
    ("polygon", "expected_result"),
    [
        pytest.param(
            np.array(
                [
                    [1_000_000, 1_000_000],
                    [1_050_000, 1_000_000],
                    [1_050_000, 1_050_000],
                    [1_000_000, 1_050_000],
                ],
                dtype=np.int32,
            ),
            Point(x=1_025_000, y=1_025_000),
            id="int32-overflow",
        ),
        pytest.param(
            np.array(
                [
                    [1_000_000_000_000, 1_000_000_000_000],
                    [1_000_000_050_000, 1_000_000_000_000],
                    [1_000_000_050_000, 1_000_000_050_000],
                    [1_000_000_000_000, 1_000_000_050_000],
                ],
                dtype=np.int64,
            ),
            Point(x=1_000_000_025_000, y=1_000_000_025_000),
            id="large-offset-cancellation",
        ),
        pytest.param(
            np.array(
                [
                    [1_000_000_000_000, 1_000_000_000_000],
                    [1_000_000_000_003, 1_000_000_000_005],
                    [1_000_000_000_012, 1_000_000_000_020],
                ],
                dtype=np.int64,
            ),
            Point(x=1_000_000_000_005, y=1_000_000_000_008),
            id="int64-collinear-zero-area",
        ),
        pytest.param(
            np.array(
                [
                    [0.0, 0.0],
                    [1e200, 0.0],
                    [1e200, 1e200],
                    [0.0, 1e200],
                ],
                dtype=np.float64,
            ),
            Point(x=5e199, y=5e199),
            id="float64-shoelace-overflow",
        ),
        pytest.param(
            np.array(
                [
                    [-1e308, 0.0],
                    [1e308, 0.0],
                    [1e308, 1e308],
                    [-1e308, 1e308],
                ],
                dtype=np.float64,
            ),
            Point(x=0.0, y=5e307),
            id="float64-shift-overflow",
        ),
        pytest.param(
            np.array(
                [
                    [-1e308, 1.4e16],
                    [1e308, 1.4e16],
                    [1e308, 1.4e16 + 2],
                    [-1e308, 1.4e16 + 4],
                ]
            ),
            Point(x=-1e308 / 9, y=1.4e16 + 2),
            id="shift-overflow-translated-trapezoid",
        ),
        pytest.param(
            np.array([[7, 4], [3, 9], [2, 7], [8, 6]]) * [2.0**365, 1.0],
            Point(x=5 * 2.0**365, y=6.0),
            id="zero-area-extreme-span",
        ),
        pytest.param(
            np.array([[-1e308, 0.0], [1e308, 0.0], [1e308, 5e-324], [-1e308, 1.5]]),
            Point(x=-1e308 / 3, y=1.0),
            id="shift-overflow-subnormal-height",
        ),
        pytest.param(
            np.array([[-1e308, 0.0], [1e308, 0.0], [-1e308, 1.5]]),
            Point(x=-1e308 / 3, y=0.0),
            id="exact-half-rounds-to-even",
        ),
        *(
            pytest.param(
                np.array([[-7.0, -1.0], [7.0, -1.0], [7.0, 1.0], [-7.0, 1.0]])
                * [2.0**exponent, 1.0],
                Point(x=0.0, y=0.0),
                id=f"finite-weighted-sum-cancellation-{exponent}",
            )
            for exponent in (50, 350)
        ),
        # The crossing edges give a signed centroid at (3 * width, 5 / 8).
        pytest.param(
            np.array([[0, 0], [1e308, 1], [1e308, 0], [0, 0.875]]),
            Point(x=np.inf, y=1.0),
            id="positive-centroid-overflow",
        ),
        pytest.param(
            np.array([[0, 0], [-1e308, 1], [-1e308, 0], [0, 0.875]]),
            Point(x=-np.inf, y=1.0),
            id="negative-centroid-overflow",
        ),
        pytest.param(
            np.array(
                [
                    [0.0, 0.0],
                    [1e-200, 0.0],
                    [1e-200, 1e-200],
                    [0.0, 1e-200],
                ],
                dtype=np.float64,
            ),
            Point(x=0.0, y=0.0),
            id="float64-shoelace-underflow",
        ),
        pytest.param(
            np.array(
                [
                    [0.0, 0.0],
                    [5e-324, 0.0],
                    [5e-324, 5e-324],
                    [0.0, 5e-324],
                ],
                dtype=np.float64,
            ),
            Point(x=0.0, y=0.0),
            id="float64-subnormal-coordinates",
        ),
    ],
)
def test_get_polygon_center_with_large_coordinates(
    polygon: np.ndarray, expected_result: Point
) -> None:
    """Check rounded centers across _float_polygon_center and _exact_polygon_center."""
    with np.errstate(over="raise", under="raise"):
        result = get_polygon_center(polygon)

    assert result == expected_result


@pytest.mark.parametrize(
    ("polygon", "expected_x", "expected_y"),
    [
        pytest.param(
            np.array(
                [
                    [0.0, 0.0],
                    [1e200, 0.0],
                    [1e200, 1e-200],
                    [0.0, 2e-200],
                ],
                dtype=np.float64,
            ),
            4e200 / 9,
            0.0,
            id="float64-unequal-axis-spans",
        ),
        pytest.param(
            np.array(
                [
                    [-1e308, 0.0],
                    [1e308, 0.0],
                    [1e308, 1e-200],
                    [-1e308, 2e-200],
                ],
                dtype=np.float64,
            ),
            -1e308 / 9,
            0.0,
            id="float64-shift-overflow-unequal-axis-spans",
        ),
        pytest.param(
            np.array(
                [
                    [0.0, 0.0],
                    [1e200, 0.0],
                    [1e200, 1e-200],
                    [1e-200, 1e-200],
                    [1e-200, 1e200],
                    [0.0, 1e200],
                ]
            ),
            2.5e199,
            2.5e199,
            id="thin-l-shaped-polygon",
        ),
        pytest.param(
            np.array(
                [
                    [0.0, 5.0],
                    [1e200, 5.0],
                ],
                dtype=np.float64,
            ),
            5e199,
            5.0,
            id="float64-constant-y-axis",
        ),
    ],
)
def test_get_polygon_center_preserves_unequal_axis_spans(
    polygon: np.ndarray, expected_x: float, expected_y: float
) -> None:
    """Preserve unequal and constant axes at extreme coordinates."""
    result = get_polygon_center(polygon)

    assert result.x == pytest.approx(expected_x, rel=1e-12)
    assert result.y == pytest.approx(expected_y, rel=1e-12, abs=0.0)


def test_get_polygon_center_shift_overflow_with_subnormal_axis() -> None:
    """Handle subnormal coordinates when coordinate shifting overflows."""
    polygon = np.array([[-1e308, 0.0], [1e308, 0.0], [1e308, 5e-324], [-1e308, 5e-324]])

    with np.errstate(under="raise"):
        result = get_polygon_center(polygon)

    assert result == Point(x=0.0, y=0.0)


def test_get_polygon_center_no_deprecation_warning() -> None:
    """Regression for #2384: get_polygon_center must not fire DeprecationWarning."""
    polygon = np.array([[0, 0], [0, 2], [2, 2], [2, 0]], dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        get_polygon_center(polygon=polygon)


def test_get_polygon_center_does_not_call_np_cross(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against reintroducing np.cross, deprecated for 2-D input in NumPy 2.0."""

    def _raise(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("np.cross must not be called on 2-D vectors")

    monkeypatch.setattr(np, "cross", _raise)

    result = get_polygon_center(generate_test_polygon(100))

    assert result == Point(x=50.0, y=121.0)
