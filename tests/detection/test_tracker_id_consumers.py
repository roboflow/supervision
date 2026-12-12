"""Characterize how zones and smoothing consume tracker IDs within a frame."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pytest

from supervision.detection.core import Detections
from supervision.detection.smoother import DetectionsSmoother
from supervision.detection.zones.line_zone import LineZone
from supervision.detection.zones.polygon_zone import PolygonZone
from supervision.geometry.core import Point
from supervision.utils.internal import SupervisionWarnings


def _frame(
    tracker_ids: npt.NDArray[np.number[Any]] | None,
    *,
    above_line: tuple[int, ...] = (),
) -> Detections:
    """Build distinct boxes below y=30 unless their row is marked above it."""
    count = len(tracker_ids) if tracker_ids is not None else 2
    x = 10 * np.arange(1, count + 1)
    y = np.full(count, 35)
    y[list(above_line)] = 15
    return Detections(
        xyxy=np.column_stack((x, y, x + 5, y + 5)),
        # The runtime validator checks shape and permits the float IDs under test.
        tracker_id=cast("npt.NDArray[np.integer[Any]] | None", tracker_ids),
    )


def _float16_ids_with_signaling_nan() -> npt.NDArray[np.float16]:
    """Pair track 1 with a signaling NaN without quieting its payload."""
    return np.array([0x3C00, 0x7D00], dtype=np.uint16).view(np.float16)


def _polygon_zone() -> PolygonZone:
    """Place the polygon below y=30 with two observations needed to cross."""
    return PolygonZone(
        polygon=np.array([[0, 30], [100, 30], [100, 60], [0, 60]], dtype=np.int64),
        minimum_crossing_threshold=2,
    )


class TestLineZoneTrackerIds:
    """Pin the tracker histories used for line crossing counts."""

    @pytest.mark.parametrize(
        ("tracker_ids", "above_line", "expected_history"),
        [
            pytest.param(np.array([8, 3]), (), {8: [False], 3: [False]}, id="unique"),
            pytest.param(
                np.array([3, 3]), (1,), {3: [False]}, id="repeated-keeps-first-side"
            ),
            pytest.param(
                np.array([-1, 8, 8, -1, 3]),
                (2,),
                {8: [False], 3: [False]},
                id="repeated-with-unconfirmed",
            ),
            pytest.param(np.array([-1, -1]), (), {}, id="only-unconfirmed"),
            pytest.param(np.array([-2, 4]), (), {4: [False]}, id="negative-two"),
            pytest.param(np.array([], dtype=int), (), {}, id="empty-frame"),
            pytest.param(
                np.array([3.0, 3.0]), (1,), {3: [False]}, id="repeated-integral-float"
            ),
            pytest.param(
                np.array([3, 3], dtype=np.uint8),
                (1,),
                {3: [False]},
                id="repeated-uint8",
            ),
        ],
    )
    def test_histories_record_one_observation_per_confirmed_id(
        self,
        tracker_ids: npt.NDArray[np.number[Any]],
        above_line: tuple[int, ...],
        expected_history: dict[int, list[bool]],
    ) -> None:
        """A first frame records the first confirmed side and counts no crossings."""
        zone = LineZone(start=Point(0, 30), end=Point(100, 30))
        detections = _frame(tracker_ids, above_line=above_line)
        no_crossings = np.zeros(len(detections), dtype=bool)

        crossed_in, crossed_out = zone.trigger(detections)

        assert {
            key: list(history) for key, history in zone.crossing_state_history.items()
        } == expected_history
        assert (zone.in_count, zone.out_count) == (0, 0)
        np.testing.assert_array_equal(crossed_in, no_crossings)
        np.testing.assert_array_equal(crossed_out, no_crossings)

    def test_missing_ids_warn_and_leave_no_crossing_state(self) -> None:
        """A nonempty frame without tracker IDs emits a warning and counts nothing."""
        zone = LineZone(start=Point(0, 30), end=Point(100, 30))
        detections = _frame(None)

        with pytest.warns(SupervisionWarnings, match="LineZone requires tracker_id"):
            crossed_in, crossed_out = zone.trigger(detections)

        assert zone.crossing_state_history == {}
        assert (zone.in_count, zone.out_count) == (0, 0)
        np.testing.assert_array_equal(crossed_in, [False, False])
        np.testing.assert_array_equal(crossed_out, [False, False])

    @pytest.mark.parametrize(
        "tracker_ids",
        [pytest.param(np.array([3.2, 3.7]), id="fractions-no-state")],
    )
    def test_fractional_ids_leave_no_crossing_state(
        self, tracker_ids: npt.NDArray[np.float64]
    ) -> None:
        """Fractional IDs on opposite sides leave no crossing history or counts."""
        zone = LineZone(start=Point(0, 30), end=Point(100, 30))
        detections = _frame(tracker_ids, above_line=(1,))

        crossed_in, crossed_out = zone.trigger(detections)

        assert zone.crossing_state_history == {}
        assert (zone.in_count, zone.out_count) == (0, 0)
        np.testing.assert_array_equal(crossed_in, [False, False])
        np.testing.assert_array_equal(crossed_out, [False, False])

    @pytest.mark.parametrize(
        "tracker_ids",
        [
            pytest.param(np.array([1.0, np.nan]), id="nan-keeps-valid-history"),
            pytest.param(_float16_ids_with_signaling_nan(), id="float16-signaling-nan"),
        ],
    )
    def test_nan_leaves_only_valid_track_history(
        self, tracker_ids: npt.NDArray[np.floating[Any]]
    ) -> None:
        """A NaN ID is skipped while the valid ID records its first side."""
        zone = LineZone(start=Point(0, 30), end=Point(100, 30))
        detections = _frame(tracker_ids)

        with np.errstate(invalid="raise"):
            crossed_in, crossed_out = zone.trigger(detections)

        assert {
            key: list(history) for key, history in zone.crossing_state_history.items()
        } == {1: [False]}
        assert (zone.in_count, zone.out_count) == (0, 0)
        np.testing.assert_array_equal(crossed_in, [False, False])
        np.testing.assert_array_equal(crossed_out, [False, False])


class TestSmootherTrackerIds:
    """Pin which rows populate smoothing history and appear in the output."""

    @pytest.mark.parametrize(
        ("tracker_ids", "expected_observations", "expected_rows"),
        [
            pytest.param(np.array([8, 3]), {8: 1, 3: 1}, [0, 1], id="unique"),
            pytest.param(np.array([3, 3]), {3: 1}, [0], id="repeated-confirmed"),
            pytest.param(
                np.array([-1, 8, 8, -1, 3]),
                {8: 1, 3: 1},
                [1, 4, 0, 3],
                id="repeated-with-unconfirmed",
            ),
            pytest.param(np.array([-1, -1]), {}, [0, 1], id="only-unconfirmed"),
            pytest.param(np.array([-2, 4]), {4: 1}, [1, 0], id="negative-two"),
            pytest.param(np.array([], dtype=int), {}, [], id="empty-frame"),
            pytest.param(
                np.array([3.0, 3.0]), {3: 1}, [0], id="repeated-integral-float"
            ),
            pytest.param(
                np.array([3, 3], dtype=np.uint8), {3: 1}, [0], id="repeated-uint8"
            ),
        ],
    )
    def test_output_places_first_confirmed_copies_before_unconfirmed_rows(
        self,
        tracker_ids: npt.NDArray[np.number[Any]],
        expected_observations: dict[int, int],
        expected_rows: list[int],
    ) -> None:
        """Confirmed first copies precede all unconfirmed rows in the result."""
        smoother = DetectionsSmoother()
        detections = _frame(tracker_ids)

        result = smoother.update_with_detections(detections)

        assert {
            key: len(history) for key, history in smoother.tracks.items()
        } == expected_observations
        np.testing.assert_array_equal(result.xyxy, detections.xyxy[expected_rows])
        np.testing.assert_array_equal(result.tracker_id, tracker_ids[expected_rows])

    def test_missing_ids_warn_and_return_original_frame(self) -> None:
        """A nonempty frame without tracker IDs is returned without caching rows."""
        smoother = DetectionsSmoother()
        detections = _frame(None)

        with pytest.warns(
            SupervisionWarnings, match="DetectionsSmoother requires tracker_id"
        ):
            result = smoother.update_with_detections(detections)

        assert smoother.tracks == {}
        assert result is detections

    @pytest.mark.parametrize(
        "tracker_ids",
        [pytest.param(np.array([3.2, 3.7]), id="contract-pending-fractions-first-row")],
    )
    def test_fractional_ids_share_one_history_and_keep_first_row(
        self, tracker_ids: npt.NDArray[np.float64]
    ) -> None:
        """Pin the current first-row result for fractions with one integer key."""
        smoother = DetectionsSmoother()
        detections = _frame(tracker_ids)

        result = smoother.update_with_detections(detections)

        assert {key: len(history) for key, history in smoother.tracks.items()} == {3: 1}
        np.testing.assert_array_equal(result.xyxy, detections.xyxy[:1])
        np.testing.assert_array_equal(result.tracker_id, [3.2])

    @pytest.mark.parametrize(
        "tracker_ids",
        [
            pytest.param(
                np.array([1.0, np.nan]),
                id="contract-pending-nan-raises-after-first-row",
            )
        ],
    )
    def test_nan_raises_after_caching_first_row(
        self, tracker_ids: npt.NDArray[np.float64]
    ) -> None:
        """Pin the current NaN error and the earlier row that remains cached."""
        smoother = DetectionsSmoother()
        detections = _frame(tracker_ids)
        first_row = detections[[0]]

        with pytest.raises(ValueError, match=r"^cannot convert float NaN to integer$"):
            smoother.update_with_detections(detections)

        assert {key: len(history) for key, history in smoother.tracks.items()} == {1: 1}
        assert smoother.tracks[1][0] == first_row


class TestPolygonZoneTrackerIds:
    """Pin per-row occupancy and track observations at the polygon boundary."""

    @pytest.mark.parametrize(
        ("tracker_ids", "expected_keys", "expected_mask"),
        [
            pytest.param(np.array([8, 3]), {8, 3}, [True, True], id="unique"),
            pytest.param(np.array([3, 3]), {3}, [True, True], id="repeated-confirmed"),
            pytest.param(
                np.array([-1, 8, 8, -1, 3]),
                {8, 3},
                [True, True, True, True, True],
                id="repeated-with-unconfirmed",
            ),
            pytest.param(
                np.array([-1, -1]), set(), [True, True], id="only-unconfirmed"
            ),
            pytest.param(np.array([-2, 4]), {4}, [True, True], id="negative-two"),
            pytest.param(np.array([], dtype=int), set(), [], id="empty-frame"),
            pytest.param(None, set(), [True, True], id="missing-tracker-ids"),
            pytest.param(
                np.array([3.0, 3.0]), {3}, [True, True], id="repeated-integral-float"
            ),
            pytest.param(
                np.array([3, 3], dtype=np.uint8), {3}, [True, True], id="repeated-uint8"
            ),
        ],
    )
    def test_occupancy_includes_every_inside_row_and_state_uses_confirmed_keys(
        self,
        tracker_ids: npt.NDArray[np.number[Any]] | None,
        expected_keys: set[int],
        expected_mask: list[bool],
    ) -> None:
        """Geometric occupancy includes rows even when they share or lack a key."""
        zone = _polygon_zone()
        detections = _frame(tracker_ids)

        inside = zone.trigger(detections)

        np.testing.assert_array_equal(inside, expected_mask)
        assert zone.current_count == sum(expected_mask)
        assert zone._confirmed_inside == dict.fromkeys(expected_keys, True)
        assert zone._entered_at == dict.fromkeys(expected_keys, 0.0)
        assert zone._observations_away == {}
        assert (zone.in_count, zone.out_count) == (0, 0)

    @pytest.mark.parametrize(
        ("tracker_ids", "expected_keys"),
        [
            pytest.param(
                np.array([3.2, 3.7]), set(), id="contract-pending-fractions-no-state"
            ),
            pytest.param(
                np.array([1.0, np.nan]), {1}, id="contract-pending-nan-keeps-track-1"
            ),
            pytest.param(
                _float16_ids_with_signaling_nan(), {1}, id="float16-signaling-nan"
            ),
        ],
    )
    def test_unusable_numeric_ids_only_contribute_to_occupancy(
        self,
        tracker_ids: npt.NDArray[np.floating[Any]],
        expected_keys: set[int],
    ) -> None:
        """Pin current occupancy for fractional or NaN IDs without tracker state."""
        zone = _polygon_zone()
        detections = _frame(tracker_ids)

        with np.errstate(invalid="raise"):
            inside = zone.trigger(detections)

        np.testing.assert_array_equal(inside, [True, True])
        assert zone.current_count == 2
        assert zone._confirmed_inside == dict.fromkeys(expected_keys, True)
        assert zone._entered_at == dict.fromkeys(expected_keys, 0.0)
        assert zone._observations_away == {}
        assert (zone.in_count, zone.out_count) == (0, 0)

    @pytest.mark.parametrize(
        ("tracker_ids", "above_line", "expected_mask", "expected_observations"),
        [
            pytest.param(
                np.array([3, 3]), (), [True, True], {3: 1}, id="agreeing-copies"
            ),
            pytest.param(
                np.array([3.0, 3.0]), (), [True, True], {3: 1}, id="agreeing-floats"
            ),
            pytest.param(
                np.array([3, 3], dtype=np.uint8),
                (),
                [True, True],
                {3: 1},
                id="agreeing-uint8-copies",
            ),
            pytest.param(
                np.array([3, 3]), (1,), [True, False], {}, id="disagreeing-copies"
            ),
        ],
    )
    def test_duplicate_rows_advance_crossing_state_only_if_their_sides_agree(
        self,
        tracker_ids: npt.NDArray[np.number[Any]],
        above_line: tuple[int, ...],
        expected_mask: list[bool],
        expected_observations: dict[int, int],
    ) -> None:
        """Copies advance a known track by at most one observation in a frame."""
        zone = _polygon_zone()
        zone.trigger(_frame(np.array([3]), above_line=(0,)))
        detections = _frame(tracker_ids, above_line=above_line)

        inside = zone.trigger(detections)

        np.testing.assert_array_equal(inside, expected_mask)
        assert zone.current_count == sum(expected_mask)
        assert zone._confirmed_inside == {3: False}
        assert zone._observations_away == expected_observations
        assert (zone.in_count, zone.out_count) == (0, 0)
