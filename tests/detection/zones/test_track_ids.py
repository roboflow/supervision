"""Verify first-copy tracker row selection and negative-ID masks."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from supervision.detection.zones._track_ids import _first_confirmed_rows, _integral_keys

_REQUIRES_WIDE_LONGDOUBLE = pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="longdouble needs more precision than float64",
)


class TestFirstConfirmedRows:
    """Check selection in frame order across numeric tracker ID arrays."""

    @pytest.mark.parametrize(
        ("tracker_id", "expected_rows", "expected_unconfirmed"),
        [
            pytest.param(
                np.array([8, 0, 5]), [0, 1, 2], [False, False, False], id="all-unique"
            ),
            pytest.param(
                np.array([8, 3, 8, 3]),
                [0, 1],
                [False, False, False, False],
                id="repeated-confirmed",
            ),
            pytest.param(
                np.array([-1, 8, 8, -2, 0]),
                [1, 4],
                [True, False, False, True, False],
                id="repeated-with-unconfirmed",
            ),
            pytest.param(
                np.array([-1, -2, -1]), [], [True, True, True], id="no-confirmed"
            ),
            pytest.param(np.array([], dtype=int), [], [], id="empty"),
            pytest.param(
                np.array([3.0, -1.0, 3.0]),
                [0],
                [False, True, False],
                id="integral-float-repeat",
            ),
            pytest.param(
                np.array([255, 0, 255], dtype=np.uint8),
                [0, 1],
                [False, False, False],
                id="uint8-repeat",
            ),
            pytest.param(
                np.array([3.7, 3.2, 3.7]),
                [0, 1],
                [False, False, False],
                id="distinct-fractions-with-repeat",
            ),
        ],
    )
    def test_selects_first_rows_in_frame_order(
        self,
        tracker_id: npt.NDArray[np.number[Any]],
        expected_rows: list[int],
        expected_unconfirmed: list[bool],
    ) -> None:
        """Select first raw IDs in frame order and flag every negative ID."""
        row_indices = np.array(expected_rows, dtype=np.intp)
        unconfirmed_mask = np.array(expected_unconfirmed, dtype=bool)

        rows, unconfirmed = _first_confirmed_rows(tracker_id)

        np.testing.assert_array_equal(rows, row_indices)
        np.testing.assert_array_equal(unconfirmed, unconfirmed_mask)
        assert rows.dtype == row_indices.dtype
        assert unconfirmed.dtype == unconfirmed_mask.dtype

    @pytest.mark.parametrize(
        "tracker_id",
        [pytest.param(np.array([1.0, np.nan, -1.0]), id="nan-excluded")],
    )
    def test_nan_is_excluded_from_validated_rows(
        self, tracker_id: npt.NDArray[np.float64]
    ) -> None:
        """Validated row selection excludes both NaN and negative tracker IDs."""
        row_indices = np.array([0], dtype=np.intp)
        unconfirmed_mask = np.array([False, True, True])
        keys, usable = _integral_keys(tracker_id, len(tracker_id), allow_negative=False)

        rows, unconfirmed = _first_confirmed_rows(keys, unconfirmed=~usable)

        np.testing.assert_array_equal(rows, row_indices)
        np.testing.assert_array_equal(unconfirmed, unconfirmed_mask)


class TestIntegralKeys:
    """Tests for converting tracker IDs into integer state keys."""

    @pytest.mark.parametrize(
        ("tracker_id", "expected_keys", "expected_usable"),
        [
            pytest.param(
                np.ma.array([7, 7], mask=[True, False]),
                [0, 7],
                [False, True],
                id="masked-integer-row",
            ),
            pytest.param(
                np.array([1.0, 2.0], dtype=np.float16),
                [1, 2],
                [True, True],
                id="float16-ids",
            ),
            pytest.param(
                np.array([-(2.0**63), 2.0**63]),
                [-(2**63), 0],
                [True, False],
                id="int64-float-bounds",
            ),
            pytest.param(
                np.array([3.2, np.inf, 4.0]),
                [0, 0, 4],
                [False, False, True],
                id="fractional-and-infinite",
            ),
            pytest.param(
                np.longdouble(2**53) + np.array([0, 1], dtype=np.longdouble),
                [2**53, 2**53 + 1],
                [True, True],
                marks=_REQUIRES_WIDE_LONGDOUBLE,
                id="adjacent-longdouble-integers-above-float64-precision",
            ),
            pytest.param(
                np.array([np.nextafter(np.longdouble(1), np.longdouble(2))]),
                [0],
                [False],
                marks=_REQUIRES_WIDE_LONGDOUBLE,
                id="longdouble-fraction-rounding-to-integer-in-float64",
            ),
        ],
    )
    def test_marks_unusable_rows(
        self,
        tracker_id: npt.NDArray[np.generic],
        expected_keys: list[int],
        expected_usable: list[bool],
    ) -> None:
        """Convert usable IDs to keys and flag the rest without raising."""
        with np.errstate(all="raise"):
            keys, usable = _integral_keys(
                tracker_id, len(tracker_id), allow_negative=True
            )

        np.testing.assert_array_equal(keys, expected_keys)
        np.testing.assert_array_equal(usable, expected_usable)

    def test_signaling_nan_is_unusable_under_raising_error_state(self) -> None:
        """A signaling NaN payload is skipped even when invalid operations raise."""
        tracker_id = np.array([0x7FF0000000000001], dtype=np.uint64).view(np.float64)

        with np.errstate(all="raise"):
            _, usable = _integral_keys(tracker_id, 1, allow_negative=False)

        np.testing.assert_array_equal(usable, [False])
