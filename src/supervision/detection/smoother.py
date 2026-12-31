import sys
import warnings
from collections import defaultdict, deque
from copy import deepcopy
from operator import index
from typing import Any

import numpy as np
import numpy.typing as npt

from supervision.config import ORIENTED_BOX_COORDINATES
from supervision.detection.core import Detections
from supervision.detection.shapes.boxes import xyxyxyxy_to_xyxy
from supervision.utils.internal import SupervisionWarnings


def _align_oriented_corners(corners: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Align OBB corner starts and winding with a reference representation."""
    variants = [corners, corners[:, ::-1]]
    candidates = np.stack(
        [
            np.roll(candidate, shift, axis=1)
            for candidate in variants
            for shift in range(4)
        ]
    )
    comparison_dtype = np.result_type(candidates.dtype, reference.dtype, np.float64)
    deltas = candidates.astype(comparison_dtype, copy=False) - reference[None, ...]
    distances = np.sum(deltas**2, axis=(-2, -1))
    best = np.argmin(distances, axis=0)
    return np.asarray(candidates[best, np.arange(corners.shape[0])])


class DetectionsSmoother:
    """A utility class for smoothing detections over multiple frames in video tracking.
    It maintains a history of detections for each track and provides smoothed
    predictions based on these histories.

    <video controls>
        <source
            src="https://media.roboflow.com/supervision-detection-smoothing.mp4"
            type="video/mp4">
    </video>

    !!! warning

        - :class:`~supervision.detection.smoother.DetectionsSmoother`
          requires the `tracker_id` for each detection. Refer to
          [Roboflow Trackers](https://trackers.roboflow.com/latest/) for
          information on integrating tracking into your inference pipeline.
        - Only box geometry and `confidence` are smoothed. Each track uses only
            its latest detection's mask, if present, which may not align with the
            smoothed box. When any returned track lacks a mask, the combined
            result has no masks.
        - When detections in a frame disagree on confidence presence — some tracks
          carry confidence scores and others do not — `confidence` is set to `None`
          for all smoothed detections in that frame.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> smoother = sv.DetectionsSmoother(length=3)
        >>> detections_1 = sv.Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]]),
        ...     confidence=np.array([0.5]),
        ...     tracker_id=np.array([1])
        ... )
        >>> detections_2 = sv.Detections(
        ...     xyxy=np.array([[2, 2, 12, 12]]),
        ...     confidence=np.array([0.7]),
        ...     tracker_id=np.array([1])
        ... )
        >>> smoothed = smoother.update_with_detections(detections_1)
        >>> smoothed.xyxy
        array([[ 0.,  0., 10., 10.]])
        >>> smoothed = smoother.update_with_detections(detections_2)
        >>> smoothed.xyxy
        array([[ 1.,  1., 11., 11.]])
        >>> smoothed.confidence
        array([0.6])

        ```


        ```python
        import supervision as sv

        from rfdetr import RFDETRMedium
        from trackers import ByteTrackTracker

        video_info = sv.VideoInfo.from_video_path(video_path="<SOURCE_FILE_PATH>")
        frame_generator = sv.get_video_frames_generator(
            source_path="<SOURCE_FILE_PATH>")

        model = RFDETRMedium()
        tracker = ByteTrackTracker(
            frame_rate=video_info.fps,
            track_activation_threshold=0.25,
            minimum_consecutive_frames=1,
        )
        smoother = sv.DetectionsSmoother()

        box_annotator = sv.BoxAnnotator()

        with sv.VideoSink("<TARGET_FILE_PATH>", video_info=video_info) as sink:
            for frame in frame_generator:
                detections = model.predict(frame[:, :, ::-1])
                detections = tracker.update(detections)
                detections = detections[detections.tracker_id != -1]
                detections = smoother.update_with_detections(detections)

                annotated_frame = box_annotator.annotate(frame.copy(), detections)
                sink.write_frame(annotated_frame)
        ```
    """

    def __init__(self, length: int = 5) -> None:
        """Set the number of frames kept in each track's history.

        Args:
            length: The maximum number of frames to consider for smoothing
                detections. Each update counts as one frame, including frames
                without tracker IDs. Defaults to 5.

        Raises:
            ValueError: If `length` is not an integer between 1 and
                `sys.maxsize`, inclusive.
        """
        if isinstance(length, bool) or not isinstance(length, (int, np.integer)):
            raise ValueError(
                f"length must be a positive integer at least 1, got {length!r}."
            )
        window_length = index(length)
        if window_length < 1:
            raise ValueError(
                f"length must be a positive integer at least 1, got {length!r}."
            )
        if window_length > sys.maxsize:
            raise ValueError(
                f"length must be a positive integer at most {sys.maxsize}."
            )
        self.tracks: defaultdict[int, deque[Detections | None]] = defaultdict(
            lambda: deque(maxlen=window_length)
        )

    def reset(self) -> None:
        """Clears the per-track detection history so the smoother can be reused across
        independent streams without carrying over frames from a previous stream. The
        configured window `length` is preserved.

        Examples:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> smoother = sv.DetectionsSmoother()
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10]]),
            ...     confidence=np.array([0.5]),
            ...     tracker_id=np.array([1])
            ... )
            >>> _ = smoother.update_with_detections(detections)
            >>> len(smoother.tracks)
            1
            >>> smoother.reset()
            >>> len(smoother.tracks)
            0

            ```
        """
        self.tracks.clear()

    def update_with_detections(self, detections: Detections) -> Detections:
        """Updates the smoother with a new set of detections from a frame.

        Every call counts as one frame toward the window `length`. Frames without
        tracker IDs, including empty ones, still age the cached history, but their
        detections are returned unchanged and each such frame emits a warning. The
        warning is raised before the history changes, so a warning turned into an
        error leaves the cached history intact.

        Detections with a negative `tracker_id` belong to tracks the tracker has not
        confirmed yet and may share one ID, so they are not smoothed and have no
        history. They are returned unchanged, after the smoothed tracks.
        If a confirmed tracker ID appears more than once in a frame, only its
        first detection contributes to the history and output.
        When the current frame has oriented corners but confirmed tracks cannot
        retain smoothed corners, all confirmed tracks use corners of their
        axis-aligned smoothed bounds so unconfirmed detections retain their original
        oriented geometry.

        Args:
            detections: The detections to add to the smoother.

        Returns:
            Smoothed detections for the tracks present in this frame, in the order
            of their rows in `detections`, followed by the detections with a
            negative `tracker_id`. When `detections` has no `tracker_id`, the input
            object itself is returned.
        """
        tracker_ids = detections.tracker_id
        if tracker_ids is None:
            warnings.warn(
                "Smoothing skipped. DetectionsSmoother requires tracker_id. Refer to "
                "https://trackers.roboflow.com/latest/ for more "
                "information.",
                category=SupervisionWarnings,
            )
            self._age_tracks(active_ids=set())
            return detections

        # Unconfirmed tracks share a negative ID; pooling them would average unrelated
        # boxes, so they skip the history and are returned unchanged.
        unconfirmed = tracker_ids < 0
        # A dict keeps insertion order, so smoothed rows follow the input rows.
        active_ids: dict[int, None] = {}
        for detection_idx in np.flatnonzero(~unconfirmed):
            idx = int(detection_idx)
            tracker_id = int(tracker_ids[idx])
            if tracker_id in active_ids:
                continue
            active_ids[tracker_id] = None
            track = self.tracks[tracker_id]
            # Older history frames only contribute xyxy/confidence/OBB corners;
            # release stale masks on superseded entries so each track retains at
            # most one mask instead of `length` full-frame masks.
            for older in reversed(track):
                if older is not None:
                    older.mask = None
                    break
            track.append(detections.select(idx))

        self._age_tracks(active_ids=set(active_ids))
        smoothed = self._merge_smoothed_tracks(track_ids=list(active_ids))
        if not unconfirmed.any():
            return smoothed

        unsmoothed = detections.select(unconfirmed)
        if len(smoothed) > 0:
            # `Detections.merge` needs every row to agree on optional fields and
            # data keys, and smoothing can drop confidence or oriented corners.
            if unsmoothed.confidence is None:
                smoothed.confidence = None
            if ORIENTED_BOX_COORDINATES in unsmoothed.data:
                frame_corners = np.asarray(unsmoothed.data[ORIENTED_BOX_COORDINATES])
                # A merged data field needs one row per detection. If history cannot
                # supply oriented corners, use the smoothed axis-aligned envelope,
                # in the representation this frame uses.
                if ORIENTED_BOX_COORDINATES not in smoothed.data:
                    corners = smoothed.xyxy[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]
                    if frame_corners.ndim == 2:
                        corners = corners.reshape(-1, 8)
                    smoothed.data[ORIENTED_BOX_COORDINATES] = corners
                unsmoothed.data[ORIENTED_BOX_COORDINATES] = frame_corners
            # Both parts come from this frame, so their metadata cannot conflict.
            metadata = smoothed.metadata
            smoothed.metadata = {}
            unsmoothed.metadata = {}
            merged = Detections.merge([smoothed, unsmoothed])
            merged.metadata = metadata
            return merged
        return Detections.merge([smoothed, unsmoothed])

    def _age_tracks(self, active_ids: set[int]) -> None:
        """Advance every cached track by one frame and drop fully expired tracks.

        Args:
            active_ids: Track IDs that received a detection in the current frame.
        """
        # Tracks without a detection this frame get an empty sample, so the window
        # slides on every call and old samples fall out even while a track is absent.
        for track_id in self.tracks.keys():
            if track_id not in active_ids:
                self.tracks[track_id].append(None)

        for track_id in list(self.tracks.keys()):
            if all(d is None for d in self.tracks[track_id]):
                del self.tracks[track_id]

    def _build_smoothed_track(
        self, track_id: int, *, copy_buffers: bool
    ) -> Detections | None:
        """Build a single track, copying its mask and metadata for direct callers.

        When building temporary rows, defer both copies until the tracks merge.
        """
        track = self.tracks.get(track_id, None)
        if track is None:
            return None

        valid: list[Detections] = [d for d in track if d is not None]
        if len(valid) == 0:
            return None

        latest = valid[-1]
        xyxy: npt.NDArray[Any] = np.mean(
            np.stack([d.xyxy for d in valid], axis=0), axis=0
        )
        # Average confidence only over frames that carry it; frames with
        # confidence=None contribute nothing to the mean. Retain None when
        # no frame in the window carries confidence.
        confidences = [d.confidence for d in valid if d.confidence is not None]
        confidence = np.mean(np.array(confidences), axis=0) if confidences else None

        data = {
            key: (
                value.copy()
                if isinstance(value, np.ndarray) and not value.dtype.hasobject
                else deepcopy(value)
            )
            for key, value in latest.data.items()
        }
        corner_sets = [
            np.asarray(d.data[ORIENTED_BOX_COORDINATES])
            for d in valid
            if ORIENTED_BOX_COORDINATES in d.data
        ]
        if len(corner_sets) == len(valid):
            # The library accepts oriented corners as `(N, 4, 2)` or flat `(N, 8)`;
            # normalize to `(N, 4, 2)` for alignment and averaging, then emit the
            # representation the track's latest frame used.
            normalized = [corners.reshape(-1, 4, 2) for corners in corner_sets]
            reference = normalized[0]
            aligned = [
                _align_oriented_corners(corners, reference) for corners in normalized
            ]
            smoothed_corners = np.mean(np.stack(aligned, axis=0), axis=0)
            xyxy = xyxyxyxy_to_xyxy(smoothed_corners)
            if corner_sets[-1].ndim == 2:
                smoothed_corners = smoothed_corners.reshape(-1, 8)
            data[ORIENTED_BOX_COORDINATES] = smoothed_corners
        else:
            data.pop(ORIENTED_BOX_COORDINATES, None)

        mask = latest.mask
        if copy_buffers and mask is not None:
            mask = mask.copy() if isinstance(mask, np.ndarray) else deepcopy(mask)

        return Detections(
            xyxy=xyxy,
            mask=mask,
            confidence=confidence,
            class_id=latest.class_id.copy() if latest.class_id is not None else None,
            tracker_id=(
                latest.tracker_id.copy() if latest.tracker_id is not None else None
            ),
            data=data,
            metadata=deepcopy(latest.metadata) if copy_buffers else latest.metadata,
        )

    def get_track(self, track_id: int) -> Detections | None:
        """Return the smoothed :class:`~supervision.detection.core.Detections` for a
        single track.

        Averages `xyxy` over all valid (non-`None`) frames in the track window.
        `confidence` is averaged only over frames that carry it; frames with
        `confidence=None` are excluded. When every valid frame carries compatible
        oriented-box corners, those corners are aligned and averaged too, and
        `xyxy` is derived from their resulting envelope. Mixed `(N, 4, 2)` and
        `(N, 8)` representations are accepted; only genuinely incompatible or
        malformed oriented-box metadata is dropped to keep the returned geometry
        consistent.
        Every other field, such as `class_id`, `data` and `metadata`, is taken from
        the track's most recent frame.
        Returns `None` when the track is unknown or its entire window is empty.

        Args:
            track_id: The tracker ID whose smoothed detection to retrieve.

        Returns:
            Smoothed :class:`~supervision.detection.core.Detections` for the
            track, or `None` if the track is unknown or all frames in its window
            are empty.
        """
        return self._build_smoothed_track(track_id, copy_buffers=True)

    def get_smoothed_detections(self, track_ids: set[int] | None = None) -> Detections:
        """Return the smoothed detections for the requested cached tracks.

        Args:
            track_ids: Track IDs to include. If omitted, include all cached tracks,
                even those absent from the current frame.

        Returns:
            The merged smoothed detections. Optional `confidence`, `class_id`,
            `mask`, and per-detection `data` keys are included only when every
            returned track has the corresponding field or key.

        Raises:
            ValueError: If the most recent detections for the included tracks have
                different metadata keys or conflicting values for the same key.

        Example:
            ```pycon
            >>> import supervision as sv
            >>> smoother = sv.DetectionsSmoother(length=2)
            >>> len(smoother.get_smoothed_detections())
            0

            ```
        """
        cached_ids = [
            track_id
            for track_id in self.tracks
            if track_ids is None or track_id in track_ids
        ]
        return self._merge_smoothed_tracks(track_ids=cached_ids)

    def _merge_smoothed_tracks(self, track_ids: list[int]) -> Detections:
        """Merge the smoothed tracks into one detections object, in `track_ids` order.

        Args:
            track_ids: IDs of the cached tracks to include, in output order. IDs
                with no cached detections are skipped.

        Returns:
            A :class:`~supervision.detection.core.Detections` with one smoothed row
            per included track. Optional `confidence`, `class_id`, `mask`, and
            per-detection `data` keys are kept only when every included track
            has them.

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> smoother = sv.DetectionsSmoother(length=2)
            >>> detections = sv.Detections(
            ...     xyxy=np.array([[0, 0, 10, 10], [50, 0, 60, 10]], dtype=float),
            ...     tracker_id=np.array([1, 2]),
            ... )
            >>> _ = smoother.update_with_detections(detections)
            >>> smoother._merge_smoothed_tracks(track_ids=[2, 1]).tracker_id.tolist()
            [2, 1]
            >>> smoother.get_smoothed_detections().tracker_id.tolist()
            [1, 2]

            ```
        """
        tracked_detections = []
        for track_id in track_ids:
            # `Detections.merge` copies mask buffers into the merged array, so
            # avoid an extra per-track mask copy here.
            track = self._build_smoothed_track(track_id, copy_buffers=False)
            if track is not None:
                tracked_detections.append(track)

        # Detections.merge requires all-or-none for optional fields and shared data
        # keys. When tracks disagree on confidence, class_id, mask, or custom data
        # keys, drop the mismatched fields so merging cached tracks does not fail.
        if tracked_detections:
            if any(d.confidence is None for d in tracked_detections):
                for d in tracked_detections:
                    d.confidence = None

            if any(d.class_id is None for d in tracked_detections):
                for d in tracked_detections:
                    d.class_id = None

            if any(d.mask is None for d in tracked_detections):
                for d in tracked_detections:
                    d.mask = None

            common_data_keys = set.intersection(
                *(set(track.data) for track in tracked_detections)
            )
            for track in tracked_detections:
                for key in list(track.data):
                    if key not in common_data_keys:
                        del track.data[key]

            if ORIENTED_BOX_COORDINATES in common_data_keys:
                # Oriented corners arrive as `(N, 4, 2)` or flat `(N, 8)`, and
                # each cached track may end in a different representation.
                # `Detections.merge` vstacks data rows, which fails on mixed
                # ranks, so normalize all rows to the first track's layout.
                layouts = {
                    np.asarray(track.data[ORIENTED_BOX_COORDINATES]).ndim
                    for track in tracked_detections
                }
                if len(layouts) > 1:
                    target_ndim = np.asarray(
                        tracked_detections[0].data[ORIENTED_BOX_COORDINATES]
                    ).ndim
                    for track in tracked_detections:
                        corners = np.asarray(track.data[ORIENTED_BOX_COORDINATES])
                        track.data[ORIENTED_BOX_COORDINATES] = (
                            corners.reshape(-1, 4, 2)
                            if target_ndim == 3
                            else corners.reshape(-1, 8)
                        )

        metadata = tracked_detections[0].metadata if tracked_detections else {}
        # Whether all tracks hold the same objects, which need no comparison to merge.
        shared_metadata = all(
            # Missing or extra keys must still trigger the usual merge error.
            track.metadata.keys() == metadata.keys()
            # Only identical objects can bypass comparison across cached tracks.
            and all(track.metadata[key] is metadata[key] for key in metadata)
            for track in tracked_detections
        )
        for track in tracked_detections:
            # Compare private copies so custom equality cannot mutate history.
            track.metadata = {} if shared_metadata else deepcopy(track.metadata)

        detections = Detections.merge(tracked_detections)
        if shared_metadata and metadata:
            detections.metadata = deepcopy(metadata)
        if len(detections) == 0:
            detections.tracker_id = np.array([], dtype=int)

        return detections
