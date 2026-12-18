---
comments: true
title: Count Objects Crossing a Line with LineZone
description: Count objects that cross a line in video with sv.LineZone, choose its direction and anchors, read in_count and out_count from the trigger masks, and draw the counts with sv.LineZoneAnnotator.
date_modified: 2026-12-18
---

# Count Objects Crossing a Line with LineZone

[sv.LineZone][supervision.detection.zones.line_zone.LineZone] counts how many tracked objects cross a line between two points, separately for each direction. Call `trigger` once per frame with that frame's `Detections`. The zone remembers on which side of the line each tracker ID was last seen, and counts a crossing when the same ID shows up on the other side.

To count objects that are inside a region instead, see [Count Objects in a Zone](count_in_zone.md).

## Load

`LineZone` needs `detections.tracker_id`. Without IDs it has nothing to match across frames, so the frame is skipped for counting. In real use a tracker, such as the external [`trackers`](https://trackers.roboflow.com/latest/) package, assigns the IDs. This guide writes them by hand so every example runs offline, with no model and no tracker.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

# Two objects over three frames, as (x1, y1, x2, y2) boxes. Object 1 moves up
# across the line y=100, object 2 moves down across it.
frames = [
    np.array([[20, 120, 40, 160], [120, 40, 140, 80]]),
    np.array([[20, 110, 40, 150], [120, 60, 140, 90]]),
    np.array([[20, 60, 40, 95], [120, 120, 140, 160]]),
]
tracker_ids = np.array([1, 2])
```

## Count

Create the line from two [sv.Point][supervision.geometry.core.Point] objects and call `trigger` on every frame. It returns two boolean arrays aligned with the detections: the first marks detections that crossed from outside to inside on this frame, the second those that crossed from inside to outside. `in_count` and `out_count` hold the running totals.

<!--phmdoctest-share-names-->

```python
line = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(200, 100))

for xyxy in frames:
    detections = sv.Detections(xyxy=xyxy, tracker_id=tracker_ids)
    crossed_in, crossed_out = line.trigger(detections)
    print(crossed_in, crossed_out, line.in_count, line.out_count)

print(detections.tracker_id[crossed_in], detections.tracker_id[crossed_out])
# [False False] [False False] 0 0
# [False False] [False False] 0 0
# [ True False] [False  True] 1 1
# [1] [2]
```

Both objects cross on the third frame. Object 1 moved up, which counts as "in" for this line, and object 2 moved down, which counts as "out". Index `detections.tracker_id` with the masks to see which objects counted on a frame.

### Direction

The direction follows the order of `start` and `end`. For a horizontal line drawn from left to right, a confirmed upward crossing counts as "in". Swapping the endpoints swaps the counts:

<!--phmdoctest-share-names-->

```python
reversed_line = sv.LineZone(start=sv.Point(200, 100), end=sv.Point(0, 100))

for xyxy in frames:
    detections = sv.Detections(xyxy=xyxy, tracker_id=tracker_ids)
    crossed_in, crossed_out = reversed_line.trigger(detections)

print(reversed_line.in_count, reversed_line.out_count)
print(detections.tracker_id[crossed_in], detections.tracker_id[crossed_out])
# 1 1
# [2] [1]
```

The totals look unchanged here because one object crossed each way, but now object 2 is the one counted "in" and object 1 is counted "out". When no anchor lies exactly on the line, reversing the endpoints always swaps the directions. An anchor exactly on the line counts as being on one fixed side, so such a crossing can count in only one orientation.

### Tracker IDs

An ID is what links two observations into a crossing. A new ID starts a new history, so an object that the tracker re-labels while it crosses is not counted. Detections with a negative ID, which trackers report for tracks they have not confirmed yet, are ignored:

<!--phmdoctest-share-names-->

```python
unconfirmed = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(200, 100))

for xyxy in frames:
    unconfirmed.trigger(sv.Detections(xyxy=xyxy, tracker_id=np.array([-1, -1])))

print(unconfirmed.in_count, unconfirmed.out_count)
# 0 0
```

Tracker IDs must be non-negative integers. Fractional, non-finite and boolean IDs are ignored the same way. If one ID appears twice in a frame, only its first detection is considered.

A tracker can lose an object for a few frames, for example behind an obstacle. `LineZone` forgets an ID once it has been missing for `max_absent_frames` consecutive frames (30 by default, or more for a large `minimum_crossing_threshold`). The history survives up to `max_absent_frames - 1` missing frames, so an object that reappears on the other side within that gap is still counted, and one that reappears after the full 30 frames is not. Set it to match your tracker's lost-track buffer.

### Anchors and noise

By default a box counts as being on a side of the line using its four corners. `triggering_anchors` takes any iterable of [sv.Position][supervision.geometry.core.Position]. To count when a single point passes the line, such as the bottom center of a person walking:

<!--phmdoctest-share-names-->

```python
bottom_center = sv.LineZone(
    start=sv.Point(0, 100),
    end=sv.Point(200, 100),
    triggering_anchors=[sv.Position.BOTTOM_CENTER],
)

for xyxy in frames:
    bottom_center.trigger(sv.Detections(xyxy=xyxy, tracker_id=tracker_ids))

print(bottom_center.in_count, bottom_center.out_count)
# 1 1
```

The three frames above give the same totals with either anchor choice. A box that straddles the line tells them apart: its bottom edge is below the line in the first frame and above it in the second, while its top edge stays above the line throughout.

<!--phmdoctest-share-names-->

```python
straddling = [
    np.array([[20, 80, 40, 120]]),
    np.array([[20, 60, 40, 95]]),
]

corner_zone = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(200, 100))
bottom_zone = sv.LineZone(
    start=sv.Point(0, 100),
    end=sv.Point(200, 100),
    triggering_anchors=[sv.Position.BOTTOM_CENTER],
)

for xyxy in straddling:
    straddler = sv.Detections(xyxy=xyxy, tracker_id=np.array([1]))
    corner_zone.trigger(straddler)
    bottom_zone.trigger(straddler)

print("corners", corner_zone.in_count, corner_zone.out_count)
print("bottom center", bottom_zone.in_count, bottom_zone.out_count)
# corners 0 0
# bottom center 1 0
```

With the default corners the box has corners on both sides of the line in the first frame, so it has no side yet and nothing counts. The bottom-center anchor counts one crossing.

`minimum_crossing_threshold` is the number of consecutive observations an object must be seen on the other side before the crossing counts. The default is 1. A higher value filters boxes that flicker across the line. Here an object steps over the line for one frame and steps back:

<!--phmdoctest-share-names-->

```python
flicker = [
    np.array([[20, 120, 40, 160]]),
    np.array([[20, 60, 40, 95]]),
    np.array([[20, 110, 40, 150]]),
]

for threshold in (1, 2):
    noisy = sv.LineZone(
        start=sv.Point(0, 100),
        end=sv.Point(200, 100),
        minimum_crossing_threshold=threshold,
    )
    for xyxy in flicker:
        noisy.trigger(sv.Detections(xyxy=xyxy, tracker_id=np.array([1])))
    print(threshold, noisy.in_count, noisy.out_count)
# 1 1 1
# 2 0 0
```

With the default threshold the flicker counts once in and once out. With a threshold of 2 it counts as noise.

### Per-class counts

When the detections carry `class_id`, `line.in_count_per_class` and `line.out_count_per_class` give a dictionary of counts keyed by class ID. Detections without a `class_id` share the `None` key:

<!--phmdoctest-share-names-->

```python
print(line.in_count_per_class, line.out_count_per_class)
# {None: 1} {None: 1}
```

## Visualize

[sv.LineZoneAnnotator][supervision.detection.zones.line_zone.LineZoneAnnotator] draws the line and both counts on a frame. Pass the frame and the zone. It returns the annotated frame:

<!--phmdoctest-share-names-->

```python
line_annotator = sv.LineZoneAnnotator(
    thickness=2,
    text_scale=0.6,
    custom_in_text="up",
    custom_out_text="down",
)
frame = np.zeros((200, 200, 3), dtype=np.uint8)
annotated_frame = line_annotator.annotate(frame.copy(), line_counter=line)

print(
    annotated_frame.shape, annotated_frame.dtype, bool((annotated_frame != frame).any())
)
# (200, 200, 3) uint8 True
```

`display_in_count=False` and `display_out_count=False` hide a count, `text_orient_to_line=True` rotates the text to follow the line, and `LineZoneAnnotatorMulticlass` draws a table of per-class counts.

## Run on a Video

In a real pipeline, run the detector and a tracker inside the callback of [sv.process_video][supervision.video.process.process_video], then trigger the zone and annotate. The `model` and `tracker` below are placeholders for your own, so the block is not run here:

<!--phmdoctest-skip-->

```python
import tempfile

line = sv.LineZone(start=sv.Point(0, 540), end=sv.Point(1920, 540))
line_annotator = sv.LineZoneAnnotator()
box_annotator = sv.BoxAnnotator()


def callback(frame: np.ndarray, frame_index: int) -> np.ndarray:
    detections = model.predict(frame[:, :, ::-1])
    detections = tracker.update(detections)  # fills detections.tracker_id
    line.trigger(detections)
    frame = box_annotator.annotate(frame.copy(), detections)
    return line_annotator.annotate(frame, line_counter=line)


with tempfile.TemporaryDirectory() as workdir:
    sv.process_video("input.mp4", f"{workdir}/output.mp4", callback)
```

See [Read and Write Video Frames](process_video.md) for the video helpers.

## Frequently Asked Questions

### Why is `in_count` zero?

Check that `detections.tracker_id` is set and non-negative, and that the same ID appears on both sides of the line across frames. With the default corner anchors, a box that straddles the line does not count yet.

### Which direction is "in"?

For a line drawn from left to right, moving up counts as in. Swap `start` and `end` to flip it, or pass `custom_in_text` and `custom_out_text` to the annotator to label the sides the way your scene reads.

### Does the line have to span the whole frame?

No. A detection is checked only while it lies within the line's limits, the region perpendicular to the segment between its endpoints. Observations beside the line segment are skipped, not compared. `LineZone` compares the side of each eligible observation with the last one it kept for that ID, not the whole trajectory, so an object that goes around an endpoint can still count when it re-enters the limits on the other side.

### Can I use a moving camera?

Yes. Pass a `coord_transform` to `trigger` and to the annotator on every frame; see the [LineZone reference](../detection/tools/line_zone.md).

## Related

- [Count objects crossing the line](../notebooks/count-objects-crossing-the-line.ipynb): cookbook with a traffic video.
- [LineZone API reference](../detection/tools/line_zone.md): `LineZone`, `LineZoneAnnotator` and `LineZoneAnnotatorMulticlass`.
- [Count Objects in a Zone](count_in_zone.md): count objects inside a polygon.
