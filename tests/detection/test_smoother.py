"""Tests for DetectionsSmoother bounding-box and confidence smoothing."""

import re
import sys
import warnings
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_equal

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.smoother import DetectionsSmoother
from supervision.utils.internal import SupervisionWarnings


class _CountsComparisons:
    """Metadata value that records how often it was compared."""

    def __init__(self) -> None:
        """Start without any recorded comparison."""
        self.comparisons = 0

    def __eq__(self, other: object) -> bool:
        """Record the comparison and report equal values."""
        self.comparisons += 1
        return isinstance(other, _CountsComparisons)

    __hash__ = None  # type: ignore[assignment]


class _IdentityValue:
    """Carry metadata that uses identity equality."""

    def __init__(self, value: str) -> None:
        """Store a payload that the test can recognize after copying."""
        self.value = value


class _ImageWithCopyCount(np.ndarray):
    """Count deep copies of an image supplied as frame metadata."""

    copies: int

    def __deepcopy__(self, memo: dict[int, object] | None, /) -> "_ImageWithCopyCount":
        """Count a copy and return independent pixels."""
        self.copies += 1
        return cast("_ImageWithCopyCount", super().__deepcopy__(memo))


class _IntegerWithDifferentConversion(int):
    """Represent an integer whose int conversion differs from its index value."""

    def __int__(self) -> int:
        """Return a value different from the integer's underlying index."""
        return 0


def _track(x: float, confidence: float, tracker_id: int = 7) -> Detections:
    """Build one 10x10 tracked box whose left edge sits at `x`."""
    return Detections(
        xyxy=np.array([[x, 0, x + 10, 10]], dtype=np.float32),
        confidence=np.array([confidence]),
        tracker_id=np.array([tracker_id]),
    )


def _both_tracks() -> Detections:
    """Build one frame holding tracks 1 and 2, without confidence scores."""
    return Detections(
        xyxy=np.array([[0, 0, 10, 10], [50, 0, 60, 10]], dtype=np.float32),
        tracker_id=np.array([1, 2]),
    )


def _untracked_empty() -> Detections:
    """Build the frame `Detections.empty()` returns: no boxes, no tracker IDs."""
    return Detections.empty()


def _untracked_nonempty() -> Detections:
    """Build a frame with one box but no tracker IDs."""
    return Detections(xyxy=np.array([[200, 0, 210, 10]], dtype=float))


def _tracked_empty() -> Detections:
    """Build a frame with no boxes and an empty tracker-ID array."""
    return Detections(
        xyxy=np.empty((0, 4), dtype=np.float32), tracker_id=np.array([], dtype=int)
    )


def _feed(
    smoother: DetectionsSmoother, fn_frame_factories: list[Callable[[], Detections]]
) -> None:
    """Send one frame per factory to `smoother`, discarding the results."""
    for fn_make_frame in fn_frame_factories:
        smoother.update_with_detections(fn_make_frame())


# Frames without tracker IDs warn on every call; the tests below check their effect on
# history, so the warning itself is asserted only where it is the behavior under test.
@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
class TestDetectionsSmoother:
    @pytest.mark.parametrize(
        "fn_make_missing_frame",
        [
            pytest.param(_untracked_empty, id="untracked-empty"),
            pytest.param(_untracked_nonempty, id="untracked-nonempty"),
            pytest.param(_tracked_empty, id="tracked-empty"),
        ],
    )
    @pytest.mark.parametrize(
        ("gap_frames", "expected_xyxy", "expected_confidence"),
        [
            pytest.param(0, [[50, 0, 60, 10]], [0.7], id="no-gap"),
            pytest.param(1, [[50, 0, 60, 10]], [0.7], id="gap-inside-window"),
            pytest.param(2, [[100, 0, 110, 10]], [0.9], id="gap-evicts-first-frame"),
            pytest.param(3, [[100, 0, 110, 10]], [0.9], id="gap-fills-window"),
        ],
    )
    def test_returning_track_averages_only_frames_inside_window(
        self,
        fn_make_missing_frame: Callable[[], Detections],
        gap_frames: int,
        expected_xyxy: list[list[int]],
        expected_confidence: list[float],
    ) -> None:
        """Frames missing tracker IDs or boxes age history like any other frame."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        _feed(smoother, [fn_make_missing_frame] * gap_frames)

        result = smoother.update_with_detections(_track(100, 0.9))

        assert_allclose(result.xyxy, expected_xyxy)
        assert result.confidence is not None
        assert_allclose(result.confidence, expected_confidence)

    @pytest.mark.parametrize(
        ("smoother_kwargs", "gap_frames", "track_survives"),
        [
            pytest.param({"length": 1}, 1, False, id="length-1-expires-after-1"),
            pytest.param({"length": 2}, 1, True, id="length-2-survives-1"),
            pytest.param({"length": 2}, 2, False, id="length-2-expires-after-2"),
            pytest.param({"length": 3}, 2, True, id="length-3-survives-2"),
            pytest.param({"length": 3}, 3, False, id="length-3-expires-after-3"),
            pytest.param({}, 4, True, id="default-length-survives-4"),
            pytest.param({}, 5, False, id="default-length-expires-after-5"),
        ],
    )
    def test_track_expires_once_untracked_frames_fill_window(
        self, smoother_kwargs: dict[str, int], gap_frames: int, track_survives: bool
    ) -> None:
        """A track survives fewer untracked frames than the window length."""
        smoother = DetectionsSmoother(**smoother_kwargs)
        smoother.update_with_detections(_track(0, 0.5))

        _feed(smoother, [_untracked_empty] * gap_frames)

        assert (smoother.get_track(7) is not None) == track_survives

    def test_alternating_untracked_and_tracked_empty_frames_age_history(self) -> None:
        """Both kinds of missing-ID frame count toward the same window."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))

        _feed(smoother, [_untracked_empty, _tracked_empty, _untracked_nonempty])

        assert smoother.get_track(7) is None

    def test_untracked_frame_returns_input_unchanged_with_cached_history(self) -> None:
        """A frame without tracker IDs is passed through even when tracks are cached."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        untracked = _untracked_nonempty()

        with pytest.warns(SupervisionWarnings, match="requires tracker_id"):
            result = smoother.update_with_detections(untracked)

        assert result is untracked

    def test_untracked_frames_expire_every_cached_track_together(self) -> None:
        """Two tracks seen on the same frame both expire when the window fills."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(_both_tracks())

        _feed(smoother, [_untracked_empty] * 2)

        assert smoother.get_track(1) is None
        assert smoother.get_track(2) is None

    def test_untracked_frame_expires_older_track_first(self) -> None:
        """Tracks first seen on different frames age out on different frames."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(_track(0, 0.5, tracker_id=1))
        smoother.update_with_detections(_track(50, 0.5, tracker_id=2))

        _feed(smoother, [_untracked_empty])

        assert smoother.get_track(1) is None
        assert smoother.get_track(2) is not None

    def test_returning_track_does_not_revive_absent_track(self) -> None:
        """Only the returning track is emitted; the absent one keeps aging silently."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_both_tracks())
        _feed(smoother, [_untracked_empty])

        result = smoother.update_with_detections(_track(100, 0.9, tracker_id=1))

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1]
        assert_allclose(result.xyxy, [[50, 0, 60, 10]])
        assert smoother.get_track(2) is not None

    def test_returning_oriented_track_ignores_expired_corners(self) -> None:
        """Oriented corners age out together with the axis-aligned box."""
        smoother = DetectionsSmoother(length=2)
        corners = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=float)
        first = _track(0, 0.5)
        first.data[ORIENTED_BOX_COORDINATES] = corners
        returned = _track(100, 0.9)
        returned.data[ORIENTED_BOX_COORDINATES] = corners + np.array([100, 0])
        smoother.update_with_detections(first)
        _feed(smoother, [_untracked_empty] * 2)

        result = smoother.update_with_detections(returned)

        assert_allclose(
            np.asarray(result.data[ORIENTED_BOX_COORDINATES]),
            corners + np.array([100, 0]),
        )

    def test_partially_aged_track_returns_its_remaining_box(self) -> None:
        """A window holding one sample and two empty slots still yields that sample."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        _feed(smoother, [_untracked_empty] * 2)

        track = smoother.get_track(7)

        assert track is not None
        assert_allclose(track.xyxy, [[0, 0, 10, 10]])
        assert track.confidence is not None
        assert_allclose(track.confidence, [0.5])

    def test_get_smoothed_detections_includes_aged_tracks(self) -> None:
        """Without `track_ids`, a track with empty slots in its window is emitted."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        _feed(smoother, [_untracked_empty])

        result = smoother.get_smoothed_detections()

        assert len(result) == 1
        assert_allclose(result.xyxy, [[0, 0, 10, 10]])

    @pytest.mark.parametrize(
        "metadata",
        [
            pytest.param({"camera": {"K": np.eye(3)}}, id="nested-array"),
            pytest.param({"camera": [np.eye(3)]}, id="list-of-arrays"),
            pytest.param({"camera": (np.eye(3),)}, id="tuple-of-arrays"),
            pytest.param({"camera": float("nan")}, id="nan"),
        ],
    )
    @pytest.mark.parametrize(
        "ids",
        [
            pytest.param([1, 2], id="confirmed"),
            pytest.param([1, -1], id="mixed"),
            pytest.param([-1, -1], id="unconfirmed"),
        ],
    )
    def test_tracks_keep_their_frames_metadata(
        self, ids: list[int], metadata: dict[str, object]
    ) -> None:
        """A single frame cannot contain conflicting camera metadata."""
        frame = _both_tracks()
        frame.tracker_id = np.array(ids)
        frame.metadata = metadata

        result = DetectionsSmoother().update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == ids
        assert_equal(result.metadata, metadata)
        # `assert_equal` treats a list and a tuple with the same items as equal.
        assert type(result.metadata["camera"]) is type(metadata["camera"])

    @pytest.mark.parametrize(
        "ids",
        [pytest.param([1, 2], id="confirmed"), pytest.param([1, -1], id="mixed")],
    )
    def test_metadata_without_value_equality_does_not_conflict(
        self, ids: list[int]
    ) -> None:
        """A shared object that never equals its own copy is still kept."""
        frame = _both_tracks()
        frame.tracker_id = np.array(ids)
        frame.metadata = {"camera": _IdentityValue("camera-1")}

        result = DetectionsSmoother().update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == ids
        camera = result.metadata["camera"]
        assert isinstance(camera, _IdentityValue)
        assert camera.value == "camera-1"

    @pytest.mark.parametrize(
        "read",
        [
            pytest.param(lambda smoother, result: result, id="update"),
            pytest.param(
                lambda smoother, result: smoother.get_smoothed_detections(),
                id="cached-tracks",
            ),
            pytest.param(
                lambda smoother, result: smoother.get_track(1), id="single-track"
            ),
        ],
    )
    @pytest.mark.parametrize(
        "ids",
        [
            pytest.param([1], id="single"),
            pytest.param([1, 2], id="confirmed"),
            pytest.param([1, -1], id="mixed"),
        ],
    )
    def test_editing_result_leaves_frame_and_history_unchanged(
        self,
        ids: list[int],
        read: Callable[[DetectionsSmoother, Detections], Detections],
    ) -> None:
        """Editing a returned calibration leaves the input and cached tracks intact."""
        smoother = DetectionsSmoother()
        frame = _both_tracks().select(slice(len(ids)))
        frame.tracker_id = np.array(ids)
        frame.metadata = {"camera": {"K": np.eye(3)}}
        returned = read(smoother, smoother.update_with_detections(frame))

        returned.metadata["camera"]["K"][0, 0] = 42

        cached = smoother.get_smoothed_detections()
        assert frame.metadata["camera"]["K"][0, 0] == 1
        assert cached.metadata["camera"]["K"][0, 0] == 1

    def test_tracks_keep_arrays_in_object_metadata(self) -> None:
        """Tracks from one frame retain an object array of calibration matrices."""
        frame = _both_tracks()
        matrices = np.empty(2, dtype=object)
        matrices[0] = np.eye(3)
        matrices[1] = np.eye(2)
        frame.metadata = {"matrices": matrices}

        result = DetectionsSmoother().update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, 2]
        actual = result.metadata["matrices"]
        assert actual.dtype == object
        assert_allclose(actual[0], np.eye(3))
        assert_allclose(actual[1], np.eye(2))
        assert not np.shares_memory(actual[0], matrices[0])

    def test_cached_tracks_keep_calibration_reused_across_frames(self) -> None:
        """Tracks last seen in different frames can share one camera calibration."""
        smoother = DetectionsSmoother()
        camera = {"K": np.eye(3)}
        first = _track(0, 0.5, tracker_id=1)
        second = _track(10, 0.5, tracker_id=2)
        first.metadata = {"camera": camera}
        second.metadata = {"camera": camera}
        smoother.update_with_detections(first)
        smoother.update_with_detections(second)

        result = smoother.get_smoothed_detections()

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, 2]
        assert_allclose(result.metadata["camera"]["K"], np.eye(3))
        assert not np.shares_memory(result.metadata["camera"]["K"], camera["K"])

    @pytest.mark.parametrize(
        ("first_metadata", "second_metadata"),
        [
            pytest.param({}, {"camera": 1}, id="only-second"),
            pytest.param({"camera": 1}, {}, id="only-first"),
        ],
    )
    def test_get_smoothed_detections_raises_on_different_metadata_keys(
        self, first_metadata: dict[str, object], second_metadata: dict[str, object]
    ) -> None:
        """Metadata that only one cached track carries is never dropped silently."""
        smoother = DetectionsSmoother()
        first = _track(0, 0.5, tracker_id=1)
        second = _track(10, 0.5, tracker_id=2)
        first.metadata = first_metadata
        second.metadata = second_metadata
        smoother.update_with_detections(first)
        smoother.update_with_detections(second)

        with pytest.raises(ValueError, match=r"must have the same keys to merge\.$"):
            smoother.get_smoothed_detections()

    def test_comparing_cached_metadata_leaves_inputs_unchanged(self) -> None:
        """A metadata comparison with side effects cannot modify the caller's value."""
        smoother = DetectionsSmoother()
        values = [_CountsComparisons(), _CountsComparisons()]
        for index, value in enumerate(values):
            frame = _track(10 * index, 0.5, tracker_id=index + 1)
            frame.metadata = {"camera": value}
            smoother.update_with_detections(frame)

        result = smoother.get_smoothed_detections()

        assert len(result) == 2
        assert [value.comparisons for value in values] == [0, 0]

    def test_tracks_return_one_independent_source_image(self) -> None:
        """Two confirmed tracks return one private copy of the frame."""
        frame = _both_tracks()
        image = (
            np.arange(480 * 640 * 3, dtype=np.uint8)
            .reshape(480, 640, 3)
            .view(_ImageWithCopyCount)
        )
        image.copies = 0
        frame.metadata = {"source_image": image}
        smoother = DetectionsSmoother()

        result = smoother.update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, 2]
        np.testing.assert_array_equal(result.metadata["source_image"], image)
        assert not np.shares_memory(result.metadata["source_image"], image)
        assert image.copies == 1

    def test_cached_tracks_keep_their_last_shared_calibration(self) -> None:
        """A missed frame leaves the previous frame's shared calibration intact."""
        smoother = DetectionsSmoother()
        frame = _both_tracks()
        frame.metadata = {"camera": {"K": np.eye(3)}}
        smoother.update_with_detections(frame)
        smoother.update_with_detections(_tracked_empty())

        cached = smoother.get_smoothed_detections()

        assert cached.tracker_id is not None
        assert cached.tracker_id.tolist() == [1, 2]
        assert_allclose(cached.metadata["camera"]["K"], np.eye(3))

    @pytest.mark.parametrize(
        ("first_value", "second_value", "message"),
        [
            pytest.param(0, 1, "Conflicting metadata for key: 'camera'.", id="scalar"),
            pytest.param(
                np.eye(3),
                2 * np.eye(3),
                "Conflicting metadata for key: 'camera': "
                "<class 'numpy.ndarray'>, <class 'numpy.ndarray'>.",
                id="different-arrays",
            ),
            pytest.param(
                {"K": np.eye(3)},
                {"K": 2 * np.eye(3)},
                "Conflicting metadata for key: 'camera'.",
                id="different-calibrations",
            ),
            pytest.param(
                {"K": np.eye(3)},
                {"K": np.eye(3)},
                "Conflicting metadata for key: 'camera'.",
                id="separate-calibrations",
            ),
        ],
    )
    def test_get_smoothed_detections_raises_on_conflicting_metadata(
        self, first_value: object, second_value: object, message: str
    ) -> None:
        """Metadata from different frames still follows the usual merge rules."""
        smoother = DetectionsSmoother(length=3)
        first = _track(0, 0.5, tracker_id=1)
        second = _track(10, 0.5, tracker_id=2)
        first.metadata = {"camera": first_value}
        second.metadata = {"camera": second_value}
        smoother.update_with_detections(first)
        smoother.update_with_detections(second)

        with pytest.raises(ValueError, match=rf"^{re.escape(message)}$"):
            smoother.get_smoothed_detections()

    @pytest.mark.parametrize("both_have_masks", [False, True])
    def test_get_smoothed_detections_combines_cached_tracks_with_optional_masks(
        self, both_have_masks: bool
    ) -> None:
        """Keep both cached tracks and return masks only if both tracks have them."""
        smoother = DetectionsSmoother(length=3)
        first = _track(0, 0.5, tracker_id=1)
        second = _track(10, 0.5, tracker_id=2)
        first_mask = np.zeros((1, 20, 20), dtype=bool)
        first_mask[:, :10, :10] = True
        second_mask = np.zeros_like(first_mask)
        second_mask[:, :10, 10:] = True
        first.mask = first_mask
        second.mask = second_mask if both_have_masks else None
        smoother.update_with_detections(first)
        smoother.update_with_detections(second)

        result = smoother.get_smoothed_detections()

        assert result.tracker_id is not None
        order = np.argsort(result.tracker_id)
        np.testing.assert_array_equal(result.tracker_id[order], [1, 2])
        assert_allclose(result.xyxy[order], [[0, 0, 10, 10], [10, 0, 20, 10]])
        if both_have_masks:
            assert isinstance(result.mask, np.ndarray)
            np.testing.assert_array_equal(
                result.mask[order], np.concatenate((first_mask, second_mask))
            )
        else:
            assert result.mask is None

    def test_get_smoothed_detections_keeps_latest_mask_outside_averaged_box(
        self,
    ) -> None:
        """Keep the moved track's full mask when another track has a compact mask."""
        smoother = DetectionsSmoother(length=3)
        initial_mask = np.zeros((1, 64, 64), dtype=bool)
        initial_mask[0, :10, :10] = True
        latest_mask = np.zeros_like(initial_mask)
        latest_mask[0, 50:60, 50:60] = True
        compact_dense = np.zeros_like(initial_mask)
        compact_dense[0, 10:20, 10:20] = True
        compact_box = np.array([[10, 10, 19, 19]], dtype=np.float32)
        moving_track_id = np.array([1])
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 9, 9]], dtype=np.float32),
                mask=initial_mask,
                tracker_id=moving_track_id,
            )
        )
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[50, 50, 59, 59]], dtype=np.float32),
                mask=latest_mask,
                tracker_id=moving_track_id,
            )
        )
        smoother.update_with_detections(
            Detections(
                xyxy=compact_box,
                mask=CompactMask.from_dense(compact_dense, compact_box, (64, 64)),
                tracker_id=np.array([2]),
            )
        )

        result = smoother.get_smoothed_detections()

        assert result.tracker_id is not None
        np.testing.assert_array_equal(np.sort(result.tracker_id), [1, 2])
        moving = result.tracker_id == 1
        assert_allclose(result.xyxy[moving], [[25, 25, 34, 34]])
        assert isinstance(result.mask, CompactMask)
        track_mask = result.mask[moving].to_dense()
        np.testing.assert_array_equal(track_mask, latest_mask)
        assert np.count_nonzero(track_mask) == 100

    def test_untracked_frame_after_reset_leaves_no_tracks(self) -> None:
        """An untracked frame after `reset` does not resurrect any cached track."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        smoother.reset()

        _feed(smoother, [_untracked_empty])

        assert len(smoother.get_smoothed_detections()) == 0

    def test_returning_frame_without_confidence_averages_present_frames(self) -> None:
        """Confidence is averaged over the frames that carry it, skipping the gap."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5))
        _feed(smoother, [_untracked_empty])
        returned = Detections(
            xyxy=np.array([[100, 0, 110, 10]], dtype=np.float32),
            tracker_id=np.array([7]),
        )

        result = smoother.update_with_detections(returned)

        assert result.confidence is not None
        assert_allclose(result.confidence, [0.5])

    def test_tracks_disagreeing_on_confidence_drop_it_for_all(self) -> None:
        """One track without confidence in its window removes confidence for all."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.5, tracker_id=1))
        _feed(smoother, [_untracked_empty])

        result = smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10], [50, 0, 60, 10]], dtype=np.float32),
                tracker_id=np.array([1, 2]),
            )
        )

        assert len(result) == 2
        assert result.confidence is None

    @pytest.mark.parametrize(
        ("conf1", "conf2", "expected_confidence"),
        [
            pytest.param(
                np.array([0.5]),
                np.array([0.7]),
                np.array([0.6]),
                id="with_confidence",
            ),
            pytest.param(
                None,
                None,
                None,
                id="no_confidence",
            ),
            pytest.param(
                np.array([0.5]),
                None,
                np.array([0.5]),
                id="mixed_window_averages_present",
            ),
        ],
    )
    def test_smoother_confidence_scenarios(
        self,
        conf1: np.ndarray | None,
        conf2: np.ndarray | None,
        expected_confidence: np.ndarray | None,
    ) -> None:
        """Boxes average over window; confidence averages present values or None."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=conf1,
                tracker_id=np.array([1]),
            )
        )
        smoothed = smoother.update_with_detections(
            Detections(
                xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                confidence=conf2,
                tracker_id=np.array([1]),
            )
        )

        assert_allclose(smoothed.xyxy, np.array([[1, 1, 11, 11]]), atol=1e-5)
        if expected_confidence is None:
            assert smoothed.confidence is None
        else:
            assert smoothed.confidence is not None
            assert_allclose(smoothed.confidence, expected_confidence, atol=1e-5)

    def test_smoother_reappearing_track_keeps_history(self) -> None:
        """Missing tracks stay silent but still contribute when they return."""
        smoother = DetectionsSmoother(length=3)
        first = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.5]),
            tracker_id=np.array([1]),
        )
        missing = Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            tracker_id=np.array([], dtype=int),
        )
        returned = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
            confidence=np.array([0.7]),
            tracker_id=np.array([1]),
        )

        smoother.update_with_detections(first)
        smoothed_missing = smoother.update_with_detections(missing)
        smoothed_returned = smoother.update_with_detections(returned)

        assert len(smoothed_missing) == 0
        assert len(smoothed_returned) == 1
        assert smoothed_returned.confidence is not None
        assert_allclose(smoothed_returned.xyxy, np.array([[1, 1, 11, 11]]), atol=1e-5)
        assert_allclose(smoothed_returned.confidence, np.array([0.6]), atol=1e-5)

    def test_smoother_tracker_id_none_warns_and_returns_unchanged(self) -> None:
        """update_with_detections warns and returns input when tracker_id is None."""
        smoother = DetectionsSmoother(length=3)
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            tracker_id=None,
        )

        with pytest.warns(SupervisionWarnings):
            result = smoother.update_with_detections(detections)

        assert result is detections

    def test_smoother_window_full_averages_all_frames(self) -> None:
        """Full window (length=3) averages all 3 frames, not just the last two."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([0.3]),
                tracker_id=np.array([1]),
            )
        )
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[3, 3, 13, 13]], dtype=np.float32),
                confidence=np.array([0.6]),
                tracker_id=np.array([1]),
            )
        )
        smoothed = smoother.update_with_detections(
            Detections(
                xyxy=np.array([[6, 6, 16, 16]], dtype=np.float32),
                confidence=np.array([0.9]),
                tracker_id=np.array([1]),
            )
        )

        assert_allclose(smoothed.xyxy, np.array([[3, 3, 13, 13]]), atol=1e-5)
        assert smoothed.confidence is not None
        assert_allclose(smoothed.confidence, np.array([0.6]), atol=1e-5)

    def test_smoother_does_not_emit_missing_tracks(self) -> None:
        """A missing track should keep history but stop emitting ghost boxes."""
        smoother = DetectionsSmoother(length=3)
        first = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            confidence=np.array([0.3]),
            tracker_id=np.array([1]),
        )
        missing = Detections(
            xyxy=np.empty((0, 4), dtype=np.float32),
            tracker_id=np.array([], dtype=int),
        )
        second = Detections(
            xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
            confidence=np.array([0.9]),
            tracker_id=np.array([1]),
        )

        smoother.update_with_detections(first)
        smoothed_missing = smoother.update_with_detections(missing)
        smoothed_returned = smoother.update_with_detections(second)

        assert len(smoothed_missing) == 0
        assert smoothed_returned.confidence is not None
        assert_allclose(smoothed_returned.xyxy, np.array([[1, 1, 11, 11]]), atol=1e-5)

    @pytest.mark.parametrize(
        ("tracker_ids", "expected_ids"),
        [
            pytest.param([2, 1], [2, 1], id="known-tracks-swapped"),
            pytest.param([3, 2, 1], [3, 2, 1], id="new-track-first"),
            pytest.param([2, -1, 1], [2, 1, -1], id="unconfirmed-row-moves-last"),
            pytest.param([2, 1, 2], [2, 1], id="repeated-id-keeps-first-row"),
        ],
    )
    def test_confirmed_rows_follow_input_order(
        self, tracker_ids: list[int], expected_ids: list[int]
    ) -> None:
        """Confirmed rows keep the frame's order, not the order tracks first appeared.

        Callers pair the result with per-row values, such as labels, that they built
        from the frame before smoothing.
        """
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_both_tracks())
        frame = Detections.merge(
            [_track(50 * (i - 1), 0.5, tracker_id=i) for i in tracker_ids]
        )

        result = smoother.update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == expected_ids
        assert result.xyxy[:, 0].tolist() == [50 * (i - 1) for i in expected_ids]

    @pytest.mark.parametrize(
        ("track_ids", "expected_ids"),
        [
            pytest.param(None, [1, 2], id="all-cached-tracks"),
            pytest.param({1, 2}, [1, 2], id="both-requested"),
            pytest.param({2}, [2], id="filter-excludes-a-track"),
        ],
    )
    def test_get_smoothed_detections_keeps_cached_track_order(
        self, track_ids: set[int] | None, expected_ids: list[int]
    ) -> None:
        """A cached query lists tracks in cache order, not the last frame's order."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_both_tracks())
        swapped = Detections.merge(
            [_track(50 * (i - 1), 0.5, tracker_id=i) for i in (2, 1)]
        )
        updated = smoother.update_with_detections(swapped)

        result = smoother.get_smoothed_detections(track_ids=track_ids)

        assert updated.tracker_id is not None
        assert updated.tracker_id.tolist() == [2, 1]
        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == expected_ids
        assert result.xyxy[:, 0].tolist() == [50 * (i - 1) for i in expected_ids]

    def test_smoother_keeps_current_frame_metadata_across_tracks(self) -> None:
        """Tracks first seen on different frames merge with this frame's metadata."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                tracker_id=np.array([1]),
                metadata={"frame_index": 0},
            )
        )

        smoothed = smoother.update_with_detections(
            Detections(
                xyxy=np.array([[2, 2, 12, 12], [30, 30, 40, 40]], dtype=np.float32),
                tracker_id=np.array([1, 2]),
                metadata={"frame_index": 1},
            )
        )

        assert smoothed.metadata == {"frame_index": 1}
        assert_allclose(
            smoothed.xyxy, np.array([[1, 1, 11, 11], [30, 30, 40, 40]]), atol=1e-5
        )

    def test_smoother_reports_current_frame_class(self) -> None:
        """A track that changes class reports its latest class, not the oldest."""
        smoother = DetectionsSmoother(length=3)
        for class_id, class_name in ((0, "car"), (1, "truck")):
            smoothed = smoother.update_with_detections(
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                    class_id=np.array([class_id]),
                    tracker_id=np.array([1]),
                    data={"class_name": np.array([class_name])},
                )
            )

        assert smoothed.class_id is not None
        assert smoothed.class_id.tolist() == [1]
        assert np.asarray(smoothed["class_name"]).tolist() == ["truck"]

    def test_reset_clears_track_history(self) -> None:
        """Reset() must drop cached frames so post-reset output ignores prior boxes."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                confidence=np.array([0.5]),
                tracker_id=np.array([1]),
            )
        )

        smoother.reset()
        smoothed = smoother.update_with_detections(
            Detections(
                xyxy=np.array([[2, 2, 12, 12]], dtype=np.float32),
                confidence=np.array([0.7]),
                tracker_id=np.array([1]),
            )
        )

        assert len(smoother.tracks) == 1
        assert_allclose(smoothed.xyxy, np.array([[2, 2, 12, 12]]), atol=1e-5)

    def test_reset_preserves_window_length(self) -> None:
        """Reset() must keep the configured window so maxlen still bounds new tracks."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                tracker_id=np.array([1]),
            )
        )

        smoother.reset()
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                tracker_id=np.array([9]),
            )
        )

        assert smoother.tracks[9].maxlen == 2

    def test_warning_raised_as_error_leaves_history_unchanged(self) -> None:
        """A raised warning aborts the update before history ages, keeping it atomic."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(_track(0, 0.5))
        with warnings.catch_warnings():
            warnings.simplefilter("error", SupervisionWarnings)
            with pytest.raises(SupervisionWarnings):
                smoother.update_with_detections(_untracked_nonempty())

        result = smoother.update_with_detections(_track(100, 0.9))

        assert_allclose(result.xyxy, [[50, 0, 60, 10]])

    @pytest.mark.parametrize(
        "invalid_length",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(sys.maxsize + 1, id="exceeds-deque-limit"),
            pytest.param(True, id="bool"),
            pytest.param(2.5, id="float"),
        ],
    )
    def test_invalid_length_raises_value_error(self, invalid_length: object) -> None:
        """Reject non-integer and out-of-range lengths at construction."""
        with pytest.raises(ValueError, match="length must be a positive integer"):
            DetectionsSmoother(length=invalid_length)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "length",
        [
            pytest.param(np.int64(2), id="numpy-integer"),
            pytest.param(_IntegerWithDifferentConversion(2), id="int-subclass"),
        ],
    )
    def test_integer_length_is_accepted(self, length: int) -> None:
        """A positive integer retains its index value as the history length."""
        smoother = DetectionsSmoother(length=length)

        result = smoother.update_with_detections(_track(0, 0.5))

        assert len(result) == 1
        assert smoother.tracks[7].maxlen == 2

    def test_get_smoothed_detections_drops_class_id_when_tracks_disagree(
        self,
    ) -> None:
        """Drop class_id when cached tracks disagree, keeping get_track intact."""
        smoother = DetectionsSmoother(length=3)
        classified = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            class_id=np.array([2]),
            tracker_id=np.array([1]),
        )
        unclassified = Detections(
            xyxy=np.array([[20, 0, 30, 10]], dtype=np.float32),
            tracker_id=np.array([2]),
        )
        smoother.update_with_detections(classified)
        smoother.update_with_detections(unclassified)

        result = smoother.get_smoothed_detections()

        assert result.tracker_id is not None
        assert np.sort(result.tracker_id).tolist() == [1, 2]
        assert result.class_id is None
        first_track = smoother.get_track(1)
        assert first_track is not None
        assert first_track.class_id is not None
        assert first_track.class_id.tolist() == [2]

    def test_get_smoothed_detections_keeps_only_shared_data_keys(self) -> None:
        """Drop unshared data keys on merge, keeping each track's copy intact."""
        smoother = DetectionsSmoother(length=3)
        first = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            tracker_id=np.array([1]),
            data={"shared": np.array([10]), "extra": np.array(["only-first"])},
        )
        second = Detections(
            xyxy=np.array([[20, 0, 30, 10]], dtype=np.float32),
            tracker_id=np.array([2]),
            data={"shared": np.array([20])},
        )
        smoother.update_with_detections(first)
        smoother.update_with_detections(second)

        result = smoother.get_smoothed_detections()

        assert result.tracker_id is not None
        order = np.argsort(result.tracker_id)
        assert result.tracker_id[order].tolist() == [1, 2]
        assert set(result.data) == {"shared"}
        assert result.data["shared"][order].tolist() == [10, 20]
        first_track = smoother.get_track(1)
        assert first_track is not None
        assert "extra" in first_track.data


class TestDetectionsSmootherOrientedBoxes:
    """Oriented corners must be smoothed alongside `xyxy` (issue #2318).

    Everything on the returned detection other than `xyxy` and `confidence` is copied
    from the oldest frame in the window, so the oriented corners used to describe a
    different position from the smoothed axis-aligned box beside them. The geometry
    helpers that read `xyxyxyxy` then disagree with `xyxy`.
    """

    @staticmethod
    def _obb(cx: float, cy: float, half: float = 10.0) -> Detections:
        """A square OBB centred at `(cx, cy)`, with a matching `xyxy`."""
        corners = np.array(
            [
                [
                    [cx - half, cy - half],
                    [cx + half, cy - half],
                    [cx + half, cy + half],
                    [cx - half, cy + half],
                ]
            ],
            dtype=np.float32,
        )
        return Detections(
            xyxy=np.array(
                [[cx - half, cy - half, cx + half, cy + half]], dtype=np.float32
            ),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([1]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

    @staticmethod
    def _rectangle(angle: float) -> Detections:
        """Create a rotated non-square OBB centered at the origin."""
        base = np.array(
            [[[-20.0, -5.0], [20.0, -5.0], [20.0, 5.0], [-20.0, 5.0]]],
            dtype=np.float32,
        )
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=np.float32,
        )
        corners = base @ rotation.T
        return Detections(
            xyxy=np.array(
                [
                    [
                        corners[..., 0].min(),
                        corners[..., 1].min(),
                        corners[..., 0].max(),
                        corners[..., 1].max(),
                    ]
                ],
                dtype=np.float32,
            ),
            confidence=np.array([0.9], dtype=np.float32),
            class_id=np.array([0]),
            tracker_id=np.array([1]),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

    def test_corners_are_smoothed_with_box(self) -> None:
        """Translation smoothing moves OBB corners with the axis-aligned box."""
        smoother = DetectionsSmoother(length=3)
        for cx in (0.0, 100.0, 200.0):
            result = smoother.update_with_detections(self._obb(cx, 0.0))

        # Mean of the three centres.
        assert_allclose(result.xyxy[0], np.array([90.0, -10.0, 110.0, 10.0]))
        assert_allclose(
            result.data[ORIENTED_BOX_COORDINATES][0],
            np.array([[90.0, -10.0], [110.0, -10.0], [110.0, 10.0], [90.0, 10.0]]),
        )

    def test_corners_agree_with_smoothed_box(self) -> None:
        """The invariant that matters: the two must describe the same position."""
        smoother = DetectionsSmoother(length=3)
        for cx in (0.0, 100.0, 200.0):
            result = smoother.update_with_detections(self._obb(cx, 0.0))

        box_centre_x = (result.xyxy[0][0] + result.xyxy[0][2]) / 2
        corner_centre_x = result.data[ORIENTED_BOX_COORDINATES][0][:, 0].mean()
        assert_allclose(corner_centre_x, box_centre_x)

    def test_corner_order_is_aligned_before_averaging(self) -> None:
        """Cyclically shifted equivalent corners preserve the square geometry."""
        smoother = DetectionsSmoother(length=2)

        upright = np.array(
            [[[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]]],
            dtype=np.float32,
        )
        shifted = np.roll(upright, -1, axis=1)

        for corners in (upright, shifted):
            detections = Detections(
                xyxy=np.array([[-10.0, -10.0, 10.0, 10.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([0]),
                tracker_id=np.array([1]),
                data={ORIENTED_BOX_COORDINATES: corners},
            )
            result = smoother.update_with_detections(detections)

        assert_allclose(np.asarray(result.data[ORIENTED_BOX_COORDINATES]), upright)
        assert_allclose(
            result.xyxy,
            np.array([[-10.0, -10.0, 10.0, 10.0]], dtype=np.float32),
        )

    def test_rotated_rectangle_keeps_xyxy_and_obb_envelopes_consistent(self) -> None:
        """Averaged rotated corners derive the matching axis-aligned envelope."""
        smoother = DetectionsSmoother(length=2)
        for angle in (np.pi / 4, -np.pi / 4):
            result = smoother.update_with_detections(self._rectangle(angle))

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert_allclose(
            result.xyxy,
            np.array(
                [
                    [
                        corners[..., 0].min(),
                        corners[..., 1].min(),
                        corners[..., 0].max(),
                        corners[..., 1].max(),
                    ]
                ]
            ),
        )
        x = corners[0, :, 0]
        y = corners[0, :, 1]
        assert 0.0 < 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    @pytest.mark.parametrize("dtype", [np.float16, np.int16, np.float32, np.float64])
    @pytest.mark.parametrize("shift", [0, 1])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_image_sized_corners_preserve_rectangular_geometry(
        self, dtype: type[np.generic], shift: int, reverse: bool
    ) -> None:
        """Corner matching preserves a translated rectangle in narrow dtypes."""
        smoother = DetectionsSmoother(length=2)
        corners = np.array([[[0, 0], [400, 0], [400, 200], [0, 200]]], dtype=dtype)
        translated = corners + np.array([0, 160], dtype=dtype)
        if reverse:
            translated = translated[:, ::-1]
        translated = np.roll(translated, shift, axis=1)
        frames = [
            Detections(
                xyxy=np.concatenate((points.min(1), points.max(1)), axis=1),
                tracker_id=np.array([1]),
                data={ORIENTED_BOX_COORDINATES: points},
            )
            for points in (corners, translated)
        ]
        smoother.update_with_detections(frames[0])

        result = smoother.update_with_detections(frames[1])

        assert_allclose(
            np.asarray(result.data[ORIENTED_BOX_COORDINATES]),
            [[[0, 80], [400, 80], [400, 280], [0, 280]]],
        )
        assert_allclose(result.xyxy, [[0, 80, 400, 280]])

    def test_large_int16_translation_preserves_square_corner_order(self) -> None:
        """Corner matching distinguishes nearby distances at large coordinates."""
        smoother = DetectionsSmoother(length=2)
        corners = np.array([[[0, 0], [1, 0], [1, 1], [0, 1]]], dtype=np.int16)
        translated = np.roll(
            corners + np.array([4000, 4000], dtype=np.int16), 1, axis=1
        )

        for points in (corners, translated):
            bounds = np.concatenate((points.min(axis=1), points.max(axis=1)), axis=1)
            result = smoother.update_with_detections(
                Detections(
                    xyxy=bounds,
                    tracker_id=np.array([1]),
                    data={ORIENTED_BOX_COORDINATES: points},
                )
            )

        assert_allclose(
            np.asarray(result.data[ORIENTED_BOX_COORDINATES]),
            [[[2000, 2000], [2001, 2000], [2001, 2001], [2000, 2001]]],
        )
        assert_allclose(result.xyxy, [[2000, 2000, 2001, 2001]])

    def test_mixed_oriented_box_metadata_is_dropped(self) -> None:
        """Mixed OBB and axis-aligned history must not retain stale OBB data."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[-10.0, -10.0, 10.0, 10.0]], dtype=np.float32),
                tracker_id=np.array([1]),
            )
        )
        result = smoother.update_with_detections(self._obb(100.0, 0.0))

        assert ORIENTED_BOX_COORDINATES not in result.data
        assert_allclose(result.xyxy, np.array([[40.0, -10.0, 60.0, 10.0]]))

    def test_mixed_track_history_returns_all_boxes(self) -> None:
        """An axis-aligned track does not prevent an oriented track from merging."""
        smoother = DetectionsSmoother(length=2)
        previous_frame = self._obb(0.0, 0.0)
        del previous_frame.data[ORIENTED_BOX_COORDINATES]
        smoother.update_with_detections(previous_frame)
        existing_track = self._obb(100.0, 0.0)
        new_track = self._obb(300.0, 0.0)
        new_track.tracker_id = np.array([2])
        new_track.class_id = np.array([1])
        current_frame = Detections.merge([existing_track, new_track])
        current_frame.data["label"] = np.array(["existing", "new"])
        current_frame.metadata["source"] = "camera"

        result = smoother.update_with_detections(current_frame)

        assert_allclose(result.xyxy, [[40, -10, 60, 10], [290, -10, 310, 10]])
        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, 2]
        assert result.class_id is not None
        assert result.class_id.tolist() == [0, 1]
        assert list(result.data["label"]) == ["existing", "new"]
        assert result.metadata == {"source": "camera"}
        assert ORIENTED_BOX_COORDINATES not in result.data
        oriented_track = smoother.get_track(2)
        assert oriented_track is not None
        assert ORIENTED_BOX_COORDINATES in oriented_track.data

    def test_detections_without_oriented_boxes_are_unaffected(self) -> None:
        """The common axis-aligned case must not gain the key."""
        smoother = DetectionsSmoother(length=2)
        for x in (0.0, 100.0):
            detections = Detections(
                xyxy=np.array([[x, 0.0, x + 20.0, 20.0]], dtype=np.float32),
                confidence=np.array([0.9], dtype=np.float32),
                class_id=np.array([0]),
                tracker_id=np.array([1]),
            )
            result = smoother.update_with_detections(detections)

        assert ORIENTED_BOX_COORDINATES not in result.data
        assert_allclose(result.xyxy[0], np.array([50.0, 0.0, 70.0, 20.0]))


class TestDetectionsSmootherUnconfirmedTracks:
    """Detections with a negative `tracker_id` are left unsmoothed."""

    @staticmethod
    def _frame(x: float) -> Detections:
        """Build two unconfirmed boxes far apart beside confirmed track 7 at `x`."""
        return Detections(
            xyxy=np.array(
                [[0, 0, 10, 10], [100, 100, 110, 110], [x, 50, x + 10, 60]],
                dtype=np.float32,
            ),
            confidence=np.array([0.5, 0.6, 0.9]),
            tracker_id=np.array([-1, -1, 7]),
        )

    def test_unconfirmed_detections_are_returned_unchanged(self) -> None:
        """Distinct unconfirmed boxes are neither averaged nor merged into one row."""
        smoother = DetectionsSmoother(length=3)
        result = Detections.empty()

        for x in (0.0, 30.0):
            result = smoother.update_with_detections(self._frame(x))

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [7, -1, -1]
        assert_allclose(
            result.xyxy,
            [[15, 50, 25, 60], [0, 0, 10, 10], [100, 100, 110, 110]],
        )
        assert result.confidence is not None
        assert_allclose(result.confidence, [0.9, 0.5, 0.6])

    def test_unconfirmed_detections_leave_no_history(self) -> None:
        """A negative ID is not kept as a track between frames."""
        smoother = DetectionsSmoother(length=3)

        smoother.update_with_detections(self._frame(0.0))

        assert smoother.get_track(-1) is None
        assert list(smoother.tracks) == [7]

    def test_frame_of_only_unconfirmed_detections_is_returned_unchanged(self) -> None:
        """Without confirmed tracks the frame passes through as it came in."""
        smoother = DetectionsSmoother(length=3)
        frame = self._frame(0.0).select(slice(0, 2))

        result = smoother.update_with_detections(frame)

        assert result == frame

    def test_unconfirmed_oriented_boxes_keep_corners_with_mixed_history(self) -> None:
        """Unconfirmed corners survive when a confirmed track lacks smoothed corners."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[-10.0, -10.0, 10.0, 10.0]], dtype=np.float32),
                tracker_id=np.array([1]),
            )
        )
        oriented = TestDetectionsSmootherOrientedBoxes._obb(100.0, 0.0)
        unconfirmed = TestDetectionsSmootherOrientedBoxes._obb(300.0, 0.0)
        unconfirmed.tracker_id = np.array([-1])
        unconfirmed.data[ORIENTED_BOX_COORDINATES] = np.array(
            [[[300, -10], [310, 0], [300, 10], [290, 0]]], dtype=np.float32
        )

        result = smoother.update_with_detections(
            Detections.merge([oriented, unconfirmed])
        )

        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES][1],
            unconfirmed.data[ORIENTED_BOX_COORDINATES][0],
        )
        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES][0],
            [[40, -10], [60, -10], [60, 10], [40, 10]],
        )
        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, -1]
        assert_allclose(result.xyxy, [[40, -10, 60, 10], [290, -10, 310, 10]])

    def test_list_oriented_corners_merge_with_unconfirmed_rows(self) -> None:
        """List-valued corners merge when confirmed and unconfirmed IDs coexist."""
        oriented = TestDetectionsSmootherOrientedBoxes._obb(0.0, 0.0)
        unconfirmed = TestDetectionsSmootherOrientedBoxes._obb(100.0, 0.0)
        unconfirmed.tracker_id = np.array([-1])
        frame = Detections.merge([oriented, unconfirmed])
        frame.data[ORIENTED_BOX_COORDINATES] = np.asarray(
            frame.data[ORIENTED_BOX_COORDINATES]
        ).tolist()

        result = DetectionsSmoother(length=2).update_with_detections(frame)

        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES], frame.data[ORIENTED_BOX_COORDINATES]
        )

    def test_unconfirmed_detections_without_confidence_keep_all_rows(self) -> None:
        """A confidence-less unconfirmed row does not make the merge raise."""
        smoother = DetectionsSmoother(length=3)
        smoother.update_with_detections(_track(0, 0.9))
        frame = Detections(
            xyxy=np.array([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32),
            tracker_id=np.array([7, -1]),
        )

        result = smoother.update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [7, -1]
        assert result.confidence is None

    def test_smoother_releases_superseded_masks_while_keeping_latest_mask(
        self,
    ) -> None:
        """Superseded history drops masks while output preserves the latest mask."""
        smoother = DetectionsSmoother(length=4)
        expected_latest = np.zeros((1, 16, 16), dtype=bool)
        for frame_idx in range(4):
            mask = np.zeros((1, 16, 16), dtype=bool)
            mask[0, frame_idx : frame_idx + 4, frame_idx : frame_idx + 4] = True
            expected_latest = mask.copy()
            smoothed = smoother.update_with_detections(
                Detections(
                    xyxy=np.array(
                        [[frame_idx, frame_idx, frame_idx + 10, frame_idx + 10]],
                        dtype=np.float32,
                    ),
                    mask=mask,
                    tracker_id=np.array([1]),
                )
            )

        history = list(smoother.tracks[1])
        assert [entry is not None and entry.mask is None for entry in history[:-1]] == [
            True,
            True,
            True,
        ]
        latest_entry = history[-1]
        assert latest_entry is not None
        assert latest_entry.mask is not None
        assert isinstance(smoothed.mask, np.ndarray)
        np.testing.assert_array_equal(smoothed.mask, expected_latest)
        smoothed.mask[:] = False
        np.testing.assert_array_equal(latest_entry.mask, expected_latest)

    def test_smoother_deep_copies_object_dtype_data_arrays(self) -> None:
        """Mutating nested mutable elements in object-dtype data isolates history."""
        smoother = DetectionsSmoother(length=3)
        payload = np.empty(1, dtype=object)
        payload[0] = ["initial"]
        det = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            tracker_id=np.array([1]),
            data={"tags": payload},
        )

        smoothed = smoother.update_with_detections(det)
        smoothed_tags = smoothed.data["tags"]
        assert isinstance(smoothed_tags, np.ndarray)
        smoothed_tags[0].append("mutated")

        again = smoother.get_track(1)
        assert again is not None
        again_tags = again.data["tags"]
        assert isinstance(again_tags, np.ndarray)
        assert again_tags[0] == ["initial"]

    def test_structured_object_fields_do_not_share_track_history(self) -> None:
        """Both smoother result paths isolate mutable structured data fields."""
        smoother = DetectionsSmoother(length=3)
        payload = np.array([(["initial"],)], dtype=[("tags", object)])
        detection = Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
            tracker_id=np.array([1]),
            data={"payload": payload},
        )

        updated = smoother.update_with_detections(detection)
        updated_payload = updated.data["payload"]
        assert isinstance(updated_payload, np.ndarray)
        (updated_tags,) = updated_payload.item()
        updated_tags.append("from update")
        retrieved = smoother.get_track(1)
        assert retrieved is not None
        retrieved_payload = retrieved.data["payload"]
        assert isinstance(retrieved_payload, np.ndarray)
        (retrieved_tags,) = retrieved_payload.item()
        after_update = retrieved_tags.copy()
        retrieved_tags.append("from get_track")
        fresh = smoother.get_track(1)

        assert after_update == ["initial"]
        assert fresh is not None
        fresh_payload = fresh.data["payload"]
        assert isinstance(fresh_payload, np.ndarray)
        assert fresh_payload.item() == (["initial"],)

    def test_get_track_copies_compact_mask_independently(self) -> None:
        """Mutating a CompactMask returned by get_track leaves history intact."""
        smoother = DetectionsSmoother(length=3)
        dense = np.zeros((1, 16, 16), dtype=bool)
        dense[0, 2:6, 3:7] = True
        xyxy = np.array([[3, 2, 6, 5]], dtype=np.float32)
        compact = CompactMask.from_dense(dense, xyxy, (16, 16))
        smoother.update_with_detections(
            Detections(xyxy=xyxy, mask=compact, tracker_id=np.array([1]))
        )

        first = smoother.get_track(1)
        assert first is not None
        assert isinstance(first.mask, CompactMask)
        first.mask.offsets[:] = 99

        second = smoother.get_track(1)
        assert second is not None
        assert isinstance(second.mask, CompactMask)
        assert second.mask.offsets.tolist() == [[3, 2]]


class TestRepeatedTrackIds:
    def test_repeated_confirmed_id_contributes_only_first_detection_per_frame(
        self,
    ) -> None:
        """A duplicate does not evict the previous frame or change its weight."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(_track(0, 0.2))
        frame = Detections(
            xyxy=np.array([[10, 0, 20, 10], [100, 0, 110, 10]], dtype=float),
            confidence=np.array([0.8, 0.4]),
            tracker_id=np.array([7, 7]),
        )

        result = smoother.update_with_detections(frame)

        assert len(result) == 1
        assert_allclose(result.xyxy, [[5, 0, 15, 10]])
        assert result.confidence is not None
        assert_allclose(result.confidence, [0.5])

    def test_repeated_ids_do_not_affect_other_or_unconfirmed_tracks(self) -> None:
        """Distinct confirmed tracks and negative-ID detections remain independent."""
        smoother = DetectionsSmoother(length=2)
        frame = Detections(
            xyxy=np.array(
                [
                    [0, 0, 10, 10],
                    [20, 0, 30, 10],
                    [40, 0, 50, 10],
                    [60, 0, 70, 10],
                    [80, 0, 90, 10],
                ],
                dtype=float,
            ),
            tracker_id=np.array([1, 2, 1, -1, -1]),
        )

        result = smoother.update_with_detections(frame)

        assert result.tracker_id is not None
        assert result.tracker_id.tolist() == [1, 2, -1, -1]
        assert_allclose(result.xyxy, frame.xyxy[[0, 1, 3, 4]])


class TestOrientedCornerRepresentations:
    """Oriented corners arrive as `(N, 4, 2)` or flat `(N, 8)`; both must smooth."""

    @staticmethod
    def _flat_track(x: float, tracker_id: int = 7) -> Detections:
        """Build one 10x10 tracked box carrying flat `(1, 8)` oriented corners."""
        return Detections(
            xyxy=np.array([[x, 0, x + 10, 10]], dtype=np.float32),
            confidence=np.array([0.5]),
            tracker_id=np.array([tracker_id]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [[x, 0, x + 10, 0, x + 10, 10, x, 10]], dtype=np.float32
                )
            },
        )

    def test_flat_corners_are_smoothed_without_error(self) -> None:
        """Flat corners average like nested ones and stay flat in the output."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(self._flat_track(0))
        result = smoother.update_with_detections(self._flat_track(2))

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert corners.shape == (1, 8)
        assert_allclose(corners, [[1, 0, 11, 0, 11, 10, 1, 10]])
        assert_allclose(result.xyxy, [[1, 0, 11, 10]])

    def test_mixed_representations_are_smoothed(self) -> None:
        """A track switching between nested and flat corners keeps its geometry."""
        smoother = DetectionsSmoother(length=2)
        nested = self._flat_track(0)
        nested.data[ORIENTED_BOX_COORDINATES] = np.asarray(
            nested.data[ORIENTED_BOX_COORDINATES]
        ).reshape(1, 4, 2)
        smoother.update_with_detections(nested)
        result = smoother.update_with_detections(self._flat_track(2))

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert corners.shape == (1, 8)
        assert_allclose(corners, [[1, 0, 11, 0, 11, 10, 1, 10]])

    def test_unconfirmed_flat_corners_merge_without_shape_error(self) -> None:
        """Confirmed and unconfirmed rows agree on the flat layout when merged."""
        smoother = DetectionsSmoother(length=2)
        frame = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 0, 50, 10]], dtype=np.float32),
            confidence=np.array([0.5, 0.9]),
            tracker_id=np.array([7, -1]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [
                        [0, 0, 10, 0, 10, 10, 0, 10],
                        [40, 0, 50, 0, 50, 10, 40, 10],
                    ],
                    dtype=np.float32,
                )
            },
        )

        result = smoother.update_with_detections(frame)

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert corners.shape == (2, 8)
        assert_allclose(corners, np.asarray(frame.data[ORIENTED_BOX_COORDINATES]))

    def test_unconfirmed_fallback_envelope_matches_flat_representation(self) -> None:
        """Rows that lose their corners get the flat envelope the frame uses."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(_track(0, 0.5))
        frame = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 0, 50, 10]], dtype=np.float32),
            tracker_id=np.array([7, -1]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [
                        [0, 0, 10, 0, 10, 10, 0, 10],
                        [40, 0, 50, 0, 50, 10, 40, 10],
                    ],
                    dtype=np.float32,
                )
            },
        )

        result = smoother.update_with_detections(frame)

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert corners.shape == (2, 8)
        assert_allclose(corners[0], [0, 0, 10, 0, 10, 10, 0, 10])

    def test_tracks_last_seen_in_different_layouts_merge_without_error(self) -> None:
        """Cached tracks ending in different layouts merge into one layout."""
        smoother = DetectionsSmoother(length=2)
        smoother.update_with_detections(
            Detections(
                xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
                tracker_id=np.array([7]),
                data={
                    ORIENTED_BOX_COORDINATES: np.array(
                        [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=np.float32
                    )
                },
            )
        )
        smoother.update_with_detections(self._flat_track(40, tracker_id=8))

        result = smoother.get_smoothed_detections()

        corners = np.asarray(result.data[ORIENTED_BOX_COORDINATES])
        assert corners.shape == (2, 4, 2)
        assert_allclose(
            corners.reshape(2, 8),
            [[0, 0, 10, 0, 10, 10, 0, 10], [40, 0, 50, 0, 50, 10, 40, 10]],
        )
