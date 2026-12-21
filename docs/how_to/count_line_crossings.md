---
comments: true
title: Count Objects Crossing a Line with LineZone
description: Principles for counting objects that cross a line in video with sv.LineZone, choosing its direction and anchors, filtering noise, reading counts from the trigger masks and drawing them with sv.LineZoneAnnotator.
date_modified: 2026-12-21
---

# Count Objects Crossing a Line with LineZone

An analyst wants to know how many people walk up and how many walk down across a concourse. Counting people in a frame cannot answer it, because the same person is in hundreds of frames. A line and a memory can: which side was each person on before, and which side are they on now.

![An overhead concourse with tracked people, a white line across the frame and a counter reading up 7, down 6](../assets/learn/count_line_crossings-1.webp){ align=center width="640" }

*Frame 200 of the `people-walking` sample video (`sv.assets`), resized to 960 by 540. Person boxes come from a DETR ResNet-50 detector run through `transformers`, IDs from the external `trackers` package (`ByteTrackTracker`), and the line and counter from `LineZone` with a bottom-center anchor. The pink dots are the anchors. Scenario and framing are an illustration.*

## Zero everywhere: the zone needs identities

The first run reports nothing in either direction. The detector works and the line crosses the whole frame, so the cause is upstream.

[sv.LineZone][supervision.detection.zones.line_zone.LineZone] is the memory, and it remembers by ID. Call `trigger` once per frame with that frame's `Detections`. The zone keeps the side on which each tracker ID was last seen and counts a crossing when the same ID shows up on the other side, separately for each direction. To count objects that are inside a region instead, see [Count Objects in a Zone](count_in_zone.md).

### The ID is the identity

**The tracker ID is the identity.** `LineZone` needs `detections.tracker_id`; without IDs it has nothing to match across frames, so the frame is skipped. In real use a tracker, such as the external [`trackers`](https://trackers.roboflow.com/latest/) package, assigns the IDs; see [Track Objects on Video](track_objects.md). A new ID starts a new history, so an object that the tracker re-labels while it crosses is not counted.

IDs must be non-negative integers that fit in `int64`:

- Integral floats such as `3.0` are accepted as `3`.
- Negative IDs (what trackers report for unconfirmed tracks), fractional, non-finite and boolean IDs, and unsigned IDs above the `int64` maximum such as `2**63`, are ignored.
- When one ID appears twice in a frame only its first detection is considered.

The examples below run offline: boxes are written by hand with fixed tracker IDs, so there is no model and no tracker. Object 1 moves up across the line `y=100` and object 2 moves down across it.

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
```

It prints `1 1 [ True False] [False  True]`.

### Reading the result

**What `trigger` returns:** two boolean arrays aligned with the detections, the first marking those that crossed from outside to inside on this frame, the second those that crossed from inside to outside. Index `detections.tracker_id` with the masks to see who counted.

`in_count` and `out_count` hold the running totals, and when the detections carry `class_id`, `in_count_per_class` and `out_count_per_class` give dictionaries keyed by class ID. Detections without a `class_id` share the `None` key.

## Which way is up: direction follows the endpoints

The report wants "going up" to be the first number, and the first run says the opposite.

**Direction follows the order of `start` and `end`.** For a horizontal line drawn from left to right, a confirmed upward crossing counts as "in". Swapping the endpoints swaps the directions, and the annotator's `custom_in_text` and `custom_out_text` label the two sides so the overlay matches the report, as the "up" and "down" labels in the photo do.

!!! note "An anchor exactly on the line"

    When no anchor lies exactly on the line, reversing the endpoints always swaps the directions. An anchor exactly on the line counts as being on one fixed side, so such a crossing can count in only one orientation.

## The person who straddles the line

People are tall and the line is thin, so a box often sits across it for several frames.

![A person box moves across a line. The box straddles the line for a while, and the count changes only when the bottom-center anchor passes it](../assets/learn/count_line_crossings.svg){ align=center width="640" }

**An object has a side only when its anchors agree.** By default a box counts as being on a side using its four corners. A box that straddles the line has corners on both sides, so it has no side yet and nothing counts.

`triggering_anchors` takes any iterable of [sv.Position][supervision.geometry.core.Position]; a single point such as `BOTTOM_CENTER` suits a person walking, because the feet decide where the person is. This box straddles the line in the first frame and its bottom edge is above it in the second:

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
```

It prints `0 1`: with the default corners the box has corners on both sides in the first frame, so it has no side yet and nothing counts, while the bottom-center anchor counts one crossing.

The choice matters on real footage. On the 341 frames behind the photo, the same detections and tracks gave 7 up and 9 down with the default corners, and 11 up and 11 down with a bottom-center anchor. I did not count the walkers by hand, so these numbers show how a setting moves the count, not which one is right.

## The flicker and the lost track

Geometry cannot fix noise; time can. A box whose bottom edge hovers on the line moves a pixel or two between frames.

![Four crops of one person whose bottom edge sits at y=300, 299 and 301 around a line at y=300. The zone counts down, then up, then down again](../assets/learn/count_line_crossings-2.webp){ align=center width="640" }

*Person #22 from the same run, frames 201, 202, 204 and 206, magnified around the line at `y=300`. Bottom-edge values are rounded to whole pixels. The counted events are what `LineZone` reported with a bottom-center anchor and the default threshold.*

**Time is part of the contract.** `minimum_crossing_threshold` is the number of consecutive observations an object must be seen on the other side before the crossing counts. The default is 1, so #22 was counted down at frame 202, up at 204 and down again at 206.

With `minimum_crossing_threshold=3` the same track counted once, down at frame 208, and the totals fell from 11 and 11 to 9 and 9. The same effect on a synthetic object that steps over the line for one frame and steps back:

<!--phmdoctest-share-names-->

```python
anchors = [sv.Position.BOTTOM_CENTER]
for threshold in (1, 2):
    zone = sv.LineZone(
        start, end, triggering_anchors=anchors, minimum_crossing_threshold=threshold
    )
    for y in (90, 110, 90, 90):
        box = np.array([[20, y - 30, 40, y]])
        zone.trigger(sv.Detections(xyxy=box, tracker_id=np.array([1])))
    print(threshold, zone.in_count, zone.out_count)
```

It prints `1 1 1` and then `2 0 0`: the default counts one crossing each way, a threshold of 2 counts none.

### How long an ID is remembered

`max_absent_frames` (30 by default, or more for a large threshold) is how long an ID may be missing before the zone forgets it. The history survives up to `max_absent_frames - 1` missing frames, so an object that reappears on the other side within that gap is still counted, and one that reappears after the full 30 frames is not.

A tracker that loses people briefly behind a bus or a pillar keeps its lost track alive for its own buffer, so set the two to match.

### Two limits remain

- A detection is checked only while it lies within the line's limits, the region perpendicular to the segment between its endpoints; observations beside the segment are skipped, not compared.
- `LineZone` compares the side of each eligible observation with the last one it kept for that ID, not the whole trajectory, so an object that goes around an endpoint can still count when it re-enters the limits on the other side.

### Drawing the line and running it on video

To draw, [sv.LineZoneAnnotator][supervision.detection.zones.line_zone.LineZoneAnnotator] takes the frame and the zone and returns the annotated frame:

- `display_in_count=False` and `display_out_count=False` hide a count.
- `text_orient_to_line=True` rotates the text to follow the line.
- `LineZoneAnnotatorMulticlass` draws a table of per-class counts.

For a moving camera, pass a `coord_transform` to `trigger` and to the annotator on every frame; see the [LineZone reference](../detection/tools/line_zone.md).

In a real pipeline the detector, the tracker, `trigger` and the annotators all run inside the callback of [sv.process_video][supervision.video.process.process_video], as described in [Read and Write Video Frames](process_video.md). The zone is stateful, so create it once outside the callback.

## What to keep

Every limit below has a quick fix. The fixes were run against this version of `supervision`.

| Trap                                                                                               | Quick fix                                                                                                                                                                                                                            |
| -------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| No tracker IDs, or negative ones, means no counts                                                  | Run a tracker first, and drop unconfirmed tracks with `detections = detections[detections.tracker_id >= 0]`                                                                                                                          |
| Re-labeled IDs split one object into two histories, so a crossing is lost                          | No quick fix on the zone side: tune the tracker, for example its lost-track buffer                                                                                                                                                   |
| Straddling boxes count late with the default corner anchors                                        | `triggering_anchors=[sv.Position.BOTTOM_CENTER]`                                                                                                                                                                                     |
| An anchor exactly on the line counts in only one orientation                                       | Shift the line off the pixel grid, between the anchor's positions before and after the crossing: for an anchor stepping from `y=100` to `99`, a line at `y=99.5` counts it in both orientations, while `100.5` never sees a crossing |
| A box flickering across the line counts in and out                                                 | `minimum_crossing_threshold=3`                                                                                                                                                                                                       |
| Objects beside the line segment are never compared                                                 | Extend the endpoints past the frame, for example `sv.Point(-1000, 100)` to `sv.Point(1000, 100)`                                                                                                                                     |
| `max_absent_frames` shorter than the tracker's lost buffer drops histories the tracker still keeps | Pass `max_absent_frames=` the tracker's buffer or more                                                                                                                                                                               |
| Counts are labeled the other way round                                                             | Swap `start` and `end`, or set the annotator's custom texts                                                                                                                                                                          |

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- [Count objects crossing the line](../notebooks/count-objects-crossing-the-line.ipynb): cookbook with a traffic video.
- [LineZone API reference](../detection/tools/line_zone.md): `LineZone`, `LineZoneAnnotator` and `LineZoneAnnotatorMulticlass`.
- [Count Objects in a Zone](count_in_zone.md): count objects inside a polygon.
- [Track Objects on Video](track_objects.md): produce the tracker IDs the zone needs.
- [Read and Write Video Frames](process_video.md): run the zone over a video.
