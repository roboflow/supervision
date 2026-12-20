---
comments: true
title: Count Objects Crossing a Line with LineZone
description: Principles for counting objects that cross a line in video with sv.LineZone, choosing its direction and anchors, filtering noise, reading counts from the trigger masks and drawing them with sv.LineZoneAnnotator.
date_modified: 2026-12-20
---

# Count Objects Crossing a Line with LineZone

## Why it matters

Many counting questions are about flow, not presence: how many vehicles passed a gate, how many people entered a shop and how many left. A count of objects inside a frame cannot answer that, because the same object is in many frames. What answers it is a line and a memory: which side each object was on before, and which side it is on now.

[sv.LineZone][supervision.detection.zones.line_zone.LineZone] is that memory. Call `trigger` once per frame with that frame's `Detections`. The zone remembers on which side of the line each tracker ID was last seen and counts a crossing when the same ID shows up on the other side, separately for each direction. To count objects that are inside a region instead, see [Count Objects in a Zone](count_in_zone.md).

## Core principles

**The tracker ID is the identity.** `LineZone` needs `detections.tracker_id`; without IDs it has nothing to match across frames, so the frame is skipped. In real use a tracker, such as the external [`trackers`](https://trackers.roboflow.com/latest/) package, assigns the IDs. A new ID starts a new history, so an object that the tracker re-labels while it crosses is not counted. IDs must be non-negative integers that fit in `int64`: integral floats such as `3.0` are accepted as `3`, while negative IDs (what trackers report for unconfirmed tracks), fractional, non-finite and boolean IDs, and unsigned IDs above the `int64` maximum such as `2**63`, are ignored, and when one ID appears twice in a frame only its first detection is considered.

**Direction follows the order of `start` and `end`.** For a horizontal line drawn from left to right, a confirmed upward crossing counts as "in". Swapping the endpoints swaps the directions. When no anchor lies exactly on the line, reversing the endpoints always swaps them. An anchor exactly on the line counts as being on one fixed side, so such a crossing can count in only one orientation.

**What `trigger` returns.** Two boolean arrays aligned with the detections: the first marks those that crossed from outside to inside on this frame, the second those that crossed from inside to outside. `in_count` and `out_count` hold the running totals, and when the detections carry `class_id`, `in_count_per_class` and `out_count_per_class` give dictionaries keyed by class ID. Detections without a `class_id` share the `None` key.

**An object has a side only when its anchors agree.** By default a box counts as being on a side using its four corners. A box that straddles the line has corners on both sides, so it has no side yet and nothing counts. `triggering_anchors` takes any iterable of [sv.Position][supervision.geometry.core.Position]; a single point such as `BOTTOM_CENTER` suits a person walking, because the feet decide where the person is.

**The line has limits.** A detection is checked only while it lies within the line's limits, the region perpendicular to the segment between its endpoints. Observations beside the segment are skipped, not compared. `LineZone` compares the side of each eligible observation with the last one it kept for that ID, not the whole trajectory, so an object that goes around an endpoint can still count when it re-enters the limits on the other side.

**Time is part of the contract.** `minimum_crossing_threshold` is the number of consecutive observations an object must be seen on the other side before the crossing counts. The default is 1; a higher value filters boxes that flicker across the line. `max_absent_frames` (30 by default, or more for a large threshold) is how long an ID may be missing before the zone forgets it. The history survives up to `max_absent_frames - 1` missing frames, so an object that reappears on the other side within that gap is still counted, and one that reappears after the full 30 frames is not. Set it to match your tracker's lost-track buffer.

| Situation                              | Setting                                                      |
| -------------------------------------- | ------------------------------------------------------------ |
| People walking past a camera           | `triggering_anchors=[sv.Position.BOTTOM_CENTER]`             |
| Large boxes that straddle the line     | A single anchor instead of the four corners                  |
| Boxes flicker across the line          | Raise `minimum_crossing_threshold`                           |
| Tracker loses objects behind obstacles | Raise `max_absent_frames` to match the tracker's lost buffer |
| Counts labeled the other way round     | Swap `start` and `end`, or set the annotator's custom texts  |

## Application

The examples run offline: boxes are written by hand with fixed tracker IDs, so there is no model and no tracker. Object 1 moves up across the line `y=100` and object 2 moves down across it.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

frames = [
    np.array([[20, 120, 40, 160], [120, 40, 140, 80]]),
    np.array([[20, 60, 40, 95], [120, 120, 140, 160]]),
]
line = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(200, 100))
for xyxy in frames:
    detections = sv.Detections(xyxy=xyxy, tracker_id=np.array([1, 2]))
    crossed_in, crossed_out = line.trigger(detections)
print(line.in_count, line.out_count, crossed_in, crossed_out)
# 1 1 [ True False] [False  True]
```

Object 1 moved up, which counts as "in", and object 2 moved down, which counts as "out". Index `detections.tracker_id` with the masks to see which objects counted on a frame.

A box that straddles the line tells the anchor choices apart. Its bottom edge is below the line in the first frame and above it in the second, while its top edge stays above the line:

<!--phmdoctest-share-names-->

```python
straddling = [np.array([[20, 80, 40, 120]]), np.array([[20, 60, 40, 95]])]
start, end = sv.Point(0, 100), sv.Point(200, 100)
corners = sv.LineZone(start=start, end=end)
bottom = sv.LineZone(start, end, triggering_anchors=[sv.Position.BOTTOM_CENTER])
for xyxy in straddling:
    straddler = sv.Detections(xyxy=xyxy, tracker_id=np.array([1]))
    corners.trigger(straddler)
    bottom.trigger(straddler)
print(corners.in_count, bottom.in_count)
# 0 1
```

With the default corners the box has corners on both sides in the first frame, so it has no side yet and nothing counts. The bottom-center anchor counts one crossing.

Noise needs a time filter rather than a geometric one. An object that steps over the line for one frame and steps back counts once in and once out with the default threshold, and counts as noise with `minimum_crossing_threshold=2`.

To draw, [sv.LineZoneAnnotator][supervision.detection.zones.line_zone.LineZoneAnnotator] takes the frame and the zone and returns the annotated frame. `display_in_count=False` and `display_out_count=False` hide a count, `custom_in_text` and `custom_out_text` rename them, `text_orient_to_line=True` rotates the text to follow the line, and `LineZoneAnnotatorMulticlass` draws a table of per-class counts. For a moving camera, pass a `coord_transform` to `trigger` and to the annotator on every frame; see the [LineZone reference](../detection/tools/line_zone.md).

In a real pipeline the detector, the tracker, `trigger` and the annotators all run inside the callback of [sv.process_video][supervision.video.process.process_video], as described in [Read and Write Video Frames](process_video.md). The zone is stateful, so create it once outside the callback.

## Case study: counting vehicles on a road

Suppose a team counts cars on a road with a camera mounted above it. The first run reports zero in both directions. The detector works and the line sits across the lanes, so the cause is upstream: the detections have no tracker IDs, and `LineZone` skips a frame without them. Adding a tracker to the callback fixes it, and counts appear.

The next surprise is direction. Traffic going away from the camera is labeled "in", the opposite of what the report needs. Swapping `start` and `end` swaps the directions, and the annotator's custom texts label the sides so the overlay matches the report.

The last problem is large vehicles that straddle the line for several frames. With the default four-corner rule a box that spans the line has no side, so the crossing is confirmed only once all four corners are beyond it. A single anchor at the bottom center decides the side as soon as the vehicle's lower edge passes. A different error comes from a tracker that loses cars briefly behind a bus: if `max_absent_frames` is shorter than the tracker keeps a lost track alive, the zone forgets the ID first and the crossing is lost, so the two settings should match. The [cookbook](../notebooks/count-objects-crossing-the-line.ipynb) runs this kind of count on a traffic video.

## Pitfalls

- No tracker IDs, or negative ones, means no counts.
- Re-labeled IDs split one object into two histories, so a crossing during the switch is lost.
- Straddling boxes count late with the default corner anchors.
- An anchor exactly on the line sits on one fixed side, so a crossing there can count in only one orientation.
- Objects beside the line segment, outside its perpendicular limits, are never compared.
- `max_absent_frames` shorter than the tracker's lost buffer drops histories the tracker still keeps.

## Related

- [Count objects crossing the line](../notebooks/count-objects-crossing-the-line.ipynb): cookbook with a traffic video.
- [LineZone API reference](../detection/tools/line_zone.md): `LineZone`, `LineZoneAnnotator` and `LineZoneAnnotatorMulticlass`.
- [Count Objects in a Zone](count_in_zone.md): count objects inside a polygon.
- [Read and Write Video Frames](process_video.md): run the zone over a video.
