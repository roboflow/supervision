---
comments: true
title: Use Oriented Bounding Boxes with Supervision
description: Principles for storing rotated boxes in sv.Detections, loading them from Roboflow Inference or Ultralytics, drawing them with sv.OrientedBoxAnnotator, and removing duplicates with with_nms, with_nmm and sv.oriented_box_iou_batch.
date_modified: 2026-12-20
---

# Use Oriented Bounding Boxes with Supervision

## Why it matters

An axis-aligned box around a tilted ship, plane or line of text mostly encloses background. Two such boxes for neighboring objects overlap even when the objects do not, so non-maximum suppression removes a real detection, and an area or an anchor taken from the box describes the empty corners and not the object. An oriented bounding box (OBB) is a rectangle that can rotate, so it hugs the object.

`supervision` keeps the four corners of each box in `detections.data["xyxyxyxy"]`, next to the usual axis-aligned `xyxy`. Everything that reads `xyxy` keeps working, and the parts that know about corners use them: [sv.OrientedBoxAnnotator][supervision.annotators.core.OrientedBoxAnnotator] draws the rotated outline, and NMS, merging, area and anchors measure the rotated body instead of its axis-aligned envelope.

## Core principles

**Storage.** The corners live in `detections.data` under the key `ORIENTED_BOX_COORDINATES` from `supervision.config`, whose value is `"xyxyxyxy"`. The array has shape `(N, 4, 2)`: for each of the `N` detections, four `(x, y)` corners in winding order. `xyxy` stays required and holds the axis-aligned bounds of those corners, because most of the library, from `BoxAnnotator` to tracking, reads it. [sv.xyxyxyxy_to_xyxy][supervision.detection.shapes.boxes.xyxyxyxy_to_xyxy] computes the bounds from the corners.

**Layouts.** A few functions also accept the flat `(N, 8)` layout that YOLO label files use, one row of `x1 y1 x2 y2 x3 y3 x4 y4` per box: [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch], `with_nms`, `with_nmm` and the array functions. `detections.area` and `sv.OrientedBoxAnnotator` need `(N, 4, 2)` and raise an error on the flat layout, so reshape first with `flat.reshape(-1, 4, 2)`.

**Corner order.** Corners are stored in winding order and the order is kept unchanged. Native Inference boxes keep their ordered corners, and for a class that has a front the first edge points toward it. `data["heading"]` is a boolean per box, not an angle: it says whether the box's class has a meaningful front. Boxes of two different rotations can both have `heading=True`, and a class with `heading=False` has no front, so read the direction from the ordered first edge, never from the flag. Boxes you build by hand can start at any corner.

**Overlap geometry is chosen for you.** `with_nms`, `with_nmm` and `with_soft_nms` use masks first when present, then oriented boxes, then axis-aligned boxes. Pass `overlap_on="box"` to measure the boxes even when masks are present; the masks are carried through. The overlap is computed on the rotated rectangles, so neighbors whose axis-aligned envelopes overlap but whose bodies do not are kept.

**Three ways to treat duplicates.**

| Method          | What it does                                                                                                                                                                                                                                                                                  |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `with_nms`      | Keeps the highest-confidence box of each overlapping group and drops the rest. Suppresses only when the overlap is strictly above `threshold`, so an overlap exactly at the default 0.5 is kept.                                                                                              |
| `with_nmm`      | Merges each group into one box when the overlap reaches `threshold` (at or above, so an exact tie merges): the tightest rectangle at the winner's rotation that encloses every corner of the group. A native Inference box (`data["native_obb"]`) is not merged, the winner is kept as it is. |
| `with_soft_nms` | Keeps every detection and lowers the confidence of overlapping ones; `score_threshold` then drops the weakest.                                                                                                                                                                                |

Both `with_nms` and `with_nmm` compare boxes within a class by default, so overlapping boxes of different classes are kept apart; pass `class_agnostic=True` to compare across classes. Overlap alone is not the whole rule: the class and the threshold comparison decide too.

**Area and anchors follow the rotation.** `detections.area` is the area of the rotated rectangle, not of its axis-aligned bounds, and `get_anchors_coordinates` places anchors on the rotated body when the corners are present. Both change when masks are also present: `area` then counts mask pixels, so an empty mask has area 0, and `Position.CENTER_OF_MASS` uses the mask rather than the corners, falling back to the center of `xyxy` for an empty mask.

**Selection and merging keep corners aligned.** Boolean masks, index lists and `sv.Detections.merge` carry the corners along. `merge` drops them when every input is empty, because it then returns a plain empty `Detections`, so check `len(merged)` before reading `data["xyxyxyxy"]`. `with_fusion` is the exception to the rule that `Detections` methods keep working: it raises `ValueError` for non-empty detections that carry both masks and oriented boxes (empty input is returned unchanged first).

## Application

A result reaches `Detections` through a connector or by hand.

=== "Inference"

    Roboflow Inference returns a rotated box as `[cx, cy, width, height, theta]` per prediction when the model's task type is `oriented-object-detection`. `sv.Detections.from_inference(result)` turns it into corners in `data["xyxyxyxy"]`, with `data["heading"]` and `data["detection_id"]` beside them. The response needs a `class_heading` entry; without it the result loads as ordinary axis-aligned detections and the connector warns.

=== "Ultralytics"

    An Ultralytics OBB model, such as `yolo11n-obb.pt`, fills `result.obb`. `sv.Detections.from_ultralytics(result)` reads class ids, confidences, tracker ids, the `xyxy` bounds and the `(N, 4, 2)` corners into `data["xyxyxyxy"]`, and puts the class names in `data["class_name"]`.

=== "By hand"

    Any model that returns four corner points per box can fill the key itself, as in the example below. `sv.Detections.from_easyocr` does the same for EasyOCR text boxes that come back as quadrilaterals, so call EasyOCR with `detail=1`.

The examples below build three diamonds by hand, two of them overlapping detections of one object, so they run with no model:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES

diamond = np.array([[30, 10], [50, 30], [30, 50], [10, 30]])
corners = np.array([diamond, diamond + [2, 0], diamond + [50, 60]])
detections = sv.Detections(
    xyxy=sv.xyxyxyxy_to_xyxy(corners),
    confidence=np.array([0.9, 0.8, 0.7]),
    class_id=np.array([0, 0, 1]),
    data={ORIENTED_BOX_COORDINATES: corners},
)
```

Duplicates are removed on the rotated rectangles. The first two boxes overlap with an IoU of 0.82 and the third overlaps nothing:

<!--phmdoctest-share-names-->

```python
print(sv.oriented_box_iou_batch(corners, corners).round(2).tolist())
print(detections.with_nms(threshold=0.5).confidence.tolist())
print(detections.with_nmm(threshold=0.5).confidence.round(2).tolist())
# [[1.0, 0.82, 0.0], [0.82, 1.0, 0.0], [0.0, 0.0, 1.0]]
# [0.9, 0.7]
# [0.85, 0.7]
```

Selection keeps the corners aligned, and area and anchors read the rotation:

<!--phmdoctest-share-names-->

```python
confident = detections[detections.confidence > 0.75]
print(confident.data[ORIENTED_BOX_COORDINATES].shape, detections.area.tolist())
print(detections.get_anchors_coordinates(sv.Position.TOP_CENTER)[0].tolist())
# (2, 4, 2) [800.0, 800.0, 800.0]
# [40.0, 20.0]
```

The area of 800 is the diamond itself, where its axis-aligned bounds `[10, 10, 50, 50]` would give 1600. The top-center anchor sits on the rotated first edge, at `(40, 20)`, and not at the top of the bounds, `(30, 10)`.

To draw, `sv.OrientedBoxAnnotator(thickness=2).annotate(scene=image.copy(), detections=detections)` outlines each box, colored by class by default. It truncates the corners to integers and returns the scene unchanged when `detections.data` has no `"xyxyxyxy"` key. On plain NumPy arrays, [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch] returns the `(N, M)` overlap between two sets of `(N, 4, 2)` boxes with `overlap_metric="iou"` or `"ios"`, and [sv.oriented_box_non_max_merge][supervision.detection.overlap.nms.oriented_box_non_max_merge] takes rows of `[x1, y1, x2, y2, score, class]` plus the corners and returns groups of row indices to merge.

!!! Warning

    `sv.oriented_box_non_max_suppression` and `sv.oriented_box_soft_non_max_suppression` are deprecated in `0.33.0` and will be removed in `0.36.0`. Call `with_nms` and `with_soft_nms` on a `Detections` that carries `data["xyxyxyxy"]` instead.

## Case study: ships in a harbor photo

Suppose aerial photos of a harbor show boats moored side by side at many angles. A detector that returns axis-aligned boxes gives each boat a wide box that also covers its neighbors. Run NMS on those and a boat that overlaps its neighbor's envelope disappears, so the count comes out low exactly where the harbor is busiest.

Switching to an OBB model changes three things at once. The boxes follow the hulls, the overlap between neighboring boats shrinks, and NMS now keeps both boats, since their overlap is below the threshold, while still collapsing the two predictions a model sometimes makes for one hull. The decision point is `with_nms` against `with_nmm`. Suppression keeps one box per hull and is the safe default. Merging fits a tighter rectangle around all predictions of one hull, which helps when the model splits a long ship into two overlapping pieces, but it replaces the model's own geometry, so it is a choice to make when you see split predictions, not by default.

The surprise is the heading, if you need it. For a boat the bow matters, and it is tempting to read a direction from `data["heading"]`. That field only says whether the class has a front. The direction is in the order of the corners, so the first edge is the one to read. The [cookbook](../notebooks/oriented-bounding-boxes.ipynb) works through densely packed objects with the same steps.

## Pitfalls

- Keep a loaded result under its own name rather than reusing the variable that holds your hand-built `detections` and `corners`. `oriented_box_non_max_merge` needs the rows and the corners to have equal lengths.
- A flat `(N, 8)` array works in the overlap functions, but `detections.area` and `sv.OrientedBoxAnnotator` need `(N, 4, 2)`.
- Without a `class_heading` entry in the Inference response, the result loads as axis-aligned detections and the connector warns.
- `data["heading"]` is a flag, not an angle.
- `with_fusion` raises `ValueError` when non-empty detections carry both masks and oriented boxes.
- `merge` of all-empty inputs drops the corners.

## Related

- Cookbook: [Oriented Bounding Boxes for Densely Packed Objects](../notebooks/oriented-bounding-boxes.ipynb)
- API reference: [Detections](../detection/core.md), [OrientedBoxAnnotator](../detection/annotators.md), [Boxes utilities](../detection/utils/boxes.md), [IoU and NMS utilities](../detection/utils/iou_and_nms.md)
