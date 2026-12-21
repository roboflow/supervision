---
comments: true
description: Count objects inside a polygon zone in images and video using supervision's PolygonZone — measure occupancy and density in any region.
authors:
  - name: Piotr Skalski
    role: Computer Vision Engineer, Roboflow
    github: https://github.com/SkalskiP
date_modified: 2026-11-12
---

This guide counts objects inside each zone on every frame of a traffic video. The count includes all classes detected by the model. [View the notebook that accompanies this tutorial](https://github.com/roboflow/notebooks/blob/main/notebooks/how-to-use-polygonzone-annotate-and-supervision.ipynb).

To make it easier for you to follow our tutorial download the video we will use as an example. You can do this using the `supervision.assets` module:

<!--phmdoctest-skip-->

```python
from supervision.assets import download_assets, VideoAssets

download_assets(VideoAssets.VEHICLES_2)
```

## Initialize a Model and Load Video

First, we need to initialize a model. Let's use [RF-DETR](https://github.com/roboflow/rf-detr) with its default COCO checkpoint -- its `predict` method returns a `Detections` object directly, no conversion step needed. We also need to load a video on which to run inference.

Create an RF-DETR model instance and download the source video. The model will process each frame during inference. A shared color palette ensures consistent zone coloring throughout the output video.

<!--phmdoctest-skip-->

```python
import numpy as np
import supervision as sv

from rfdetr import RFDETRMedium
from supervision.assets import VideoAssets, download_assets

model = RFDETRMedium()

VIDEO = download_assets(VideoAssets.VEHICLES_2)
```

Pick the palette that colors each zone and its boxes:

<!--phmdoctest-share-names-->

```python
import supervision as sv

colors = sv.ColorPalette.DEFAULT
```

## Calculate Coordinates

To count objects in a zone, you need to know the coordinates where you want to draw the zone. You can calculate coordinates using the [PolygonZone web utility](https://roboflow.github.io/polygonzone/).

To use the PolygonZone website, you will need to upload an image or frame from a video. You can retrieve a frame using this code:

<!--phmdoctest-skip-->

```python
generator = sv.get_video_frames_generator(VIDEO)
iterator = iter(generator)

frame = next(iterator)

sv.cv2_to_pillow(frame).save("first_frame.png")
```

PolygonZone will give you NumPy arrays that you can use with supervision to count objects in zones.

<video width="100%" loop muted autoplay>
  <source src="https://media.roboflow.com/polygonzone.mp4" type="video/mp4">
</video>

Save the coordinates in an array:

<!--phmdoctest-share-names-->

```python
import numpy as np

polygons = [
    np.array([[718, 595], [927, 592], [851, 1062], [42, 1059]]),
    np.array([[987, 595], [1199, 595], [1893, 1056], [1015, 1062]]),
]
```

## Define Zones

With the coordinates of the zones to draw ready, we can set up our zones:

Instantiate a `PolygonZone` for each polygon array, pairing it with a `PolygonZoneAnnotator` for visual overlay and a `BoxAnnotator` for drawing detection boxes. Each zone will later trigger on incoming detections to determine which objects fall inside its boundaries, enabling per-zone counting in the inference callback.

```python
import supervision as sv

zones = [sv.PolygonZone(polygon=polygon) for polygon in polygons]
zone_annotators = [
    sv.PolygonZoneAnnotator(
        zone=zone,
        color=colors.by_idx(index),
        thickness=4,
        text_thickness=8,
        text_scale=4,
    )
    for index, zone in enumerate(zones)
]
box_annotators = [
    sv.BoxAnnotator(
        color=colors.by_idx(index),
        thickness=4,
    )
    for index in range(len(polygons))
]
```

## Run Inference

We can run inference on a video using the [sv.process_video](../utils/video.md#supervision.video.process.process_video) function. This function accepts a callback that runs inference on each frame and compiles the results into a video.

The callback passes all RF-DETR predictions to each zone. By default, a detection counts when the bottom center of its box is inside the zone. To count only cars, filter `detections` by the model's car class ID before the loop over zones.

<!--phmdoctest-skip-->

```python
def process_frame(frame: np.ndarray, i) -> np.ndarray:
    detections = model.predict(frame[:, :, ::-1])

    for zone, zone_annotator, box_annotator in zip(
        zones, zone_annotators, box_annotators
    ):
        mask = zone.trigger(detections=detections)
        detections_filtered = detections[mask]
        frame = box_annotator.annotate(scene=frame, detections=detections_filtered)
        frame = zone_annotator.annotate(scene=frame)

    return frame


sv.process_video(source_path=VIDEO, target_path="result.mp4", callback=process_frame)
```

Here is an example of inference run on the video:

<video width="100%" loop muted autoplay>
  <source src="https://blog.roboflow.com/content/media/2023/03/trim-counting.mp4" type="video/mp4">
</video>

## Follow a Moving Camera

`PolygonZone` and `LineZone` assume a static camera: a zone drawn on one frame slides off its target when the camera pans or tilts. Pass a per-frame `coord_transform` to `trigger` to test detections in the coordinates of the frame the zone was drawn on.

The transform can be any object with `abs_to_rel` and `rel_to_abs` (see [`sv.CoordinatesTransformation`](../utils/geometry.md#supervision.geometry.core.CoordinatesTransformation)), such as the transformations returned by the [`trackers`](https://trackers.roboflow.com/latest/) motion estimator, which are relative to the first frame it sees:

<!--phmdoctest-skip-->

```python
from trackers import MotionEstimator

motion_estimator = MotionEstimator()
zone = sv.PolygonZone(polygon=polygons[0])  # drawn on the first frame
zone_annotator = sv.PolygonZoneAnnotator(zone=zone)

for frame in sv.get_video_frames_generator(VIDEO):
    coord_transform = motion_estimator.update(frame)
    detections = model.predict(frame[:, :, ::-1])
    in_zone = zone.trigger(detections, coord_transform=coord_transform)
    frame = zone_annotator.annotate(frame, coord_transform=coord_transform)
```

- Pass the same transform to `PolygonZoneAnnotator.annotate` and `LineZoneAnnotator.annotate` to draw the zone, line and count labels where they appear in the current frame. `LineZoneAnnotatorMulticlass` draws a count table at a fixed frame corner, so it needs no transform.
- A zone or line with any point mapped to a non-finite coordinate, or beyond `2**20` pixels, is not drawn on that frame. A homography can map points behind the camera to finite but mirrored coordinates, so a zone that crosses the horizon may be drawn folded.
- Use one reference frame per zone and pass a transform on every call; `LineZone` keeps its crossing history in that frame.

## Frequently Asked Questions

### How do I count objects in a zone with supervision?

Create `sv.PolygonZone` with a polygon defining your region. Call `zone.trigger(detections)` on each frame — it returns a mask of detections inside the zone.

### Can I count objects crossing a line instead of objects inside a zone?

Yes. Use `sv.LineZone` — define a start and end point. `zone.trigger(detections)` returns a tuple of two boolean arrays, `(crossed_in, crossed_out)`, indicating which detections crossed the line in each direction. `LineZone` requires `detections.tracker_id`; run a tracker first so the same object can be matched across frames.

### Why do my line counts differ from the example video?

If the totals are swapped, check the order of the endpoints:

- For a horizontal line drawn from left to right, a confirmed upward crossing increments `in_count`.
- Reversing the endpoints swaps the directions when floating-point rounding leaves the side tests consistent.
- A frame with an anchor classified as on the line adds no count. An in-limit touch still clears pending endpoint observations.
- The [LineZone example](../detection/tools/line_zone.md#supervision.detection.zones.line_zone.LineZone) shows both orientations with the same detections.

If the total number of crossings differs, compare the tracker IDs on both sides of the line:

- A new ID starts a new history.
- With the default anchors, a box that straddles the line does not yet count as a crossing.
- To see which tracks counted on a frame, use the masks returned by `trigger` to index `detections.tracker_id`, for example `detections.tracker_id[crossed_in]`.

### Can I combine zone counting with tracking?

Yes. You can pass tracker IDs from `ByteTrackTracker` (external `trackers` package; `sv.ByteTrack` was removed as of `supervision-0.31.0`) alongside your detections, but `sv.PolygonZone` still evaluates the zone on each frame and reports which objects are currently inside it.

To count entries into the zone:

- Read `zone.in_count` (`supervision>=0.32.0`) after calling `zone.trigger(detections)` on every frame. `zone.out_count` counts exits.
- Both need `detections.tracker_id`, and an object first seen inside has not entered.

If you instead want every distinct object that was ever inside, including those first seen there, discard unconfirmed detections, which carry a negative ID such as `-1`, then collect the IDs in a set:

```python
import numpy as np
import supervision as sv

zone = sv.PolygonZone(polygon=np.array([[0, 0], [99, 0], [99, 99], [0, 99]]))
xyxy = np.array([[10, 10, 20, 20], [30, 30, 40, 40]])
detections = sv.Detections(xyxy=xyxy, tracker_id=np.array([7, -1]))
seen_ids = set()  # keep this across frames
detections = detections[detections.tracker_id >= 0]
mask = zone.trigger(detections)
seen_ids.update(detections.tracker_id[mask].tolist())
assert seen_ids == {7}
```

The filter assumes `tracker_id` is the plain integer array a tracker returns. An object array holding `None` or a masked array must have its missing IDs removed or replaced first.

## Related

- Guides: [Count Line Crossings](count_line_crossings.md), [Track Objects](track_objects.md)
- Cookbook: [Occupancy Analytics](../notebooks/occupancy_analytics.ipynb)
- API reference: [PolygonZone](../detection/tools/polygon_zone.md)

## Author

- [Piotr Skalski](https://github.com/SkalskiP) — Computer Vision Engineer, Roboflow
