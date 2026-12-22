---
comments: true
title: Use Oriented Bounding Boxes with Supervision
description: When rotated boxes help, as for objects seen from above, and principles for storing them in sv.Detections, loading them from Roboflow Inference or Ultralytics, drawing them with sv.OrientedBoxAnnotator, and removing duplicates with with_nms, with_nmm and sv.oriented_box_iou_batch.
date_modified: 2026-12-22
---

# Use Oriented Bounding Boxes with Supervision

An analyst is surveying a beach from the air and wants to know how much room each boat, board and towel takes. Seen from above, nothing has an "up": a paddle board drifts at any angle. The first boxes are axis-aligned, and a slanted board gets a rectangle that is mostly water.

![An aerial view of sand with a red towel, a white boat hull and an inflatable toy, each with a pink rotated rectangle inside a white axis-aligned box](../assets/learn/oriented_boxes-1.webp){ align=center width="640" }

*Frame 148 of the `beach-1` sample video (`VideoAssets.BEACH`), crop `x=930..1410, y=1030..1350`, shown at twice the size. Not oriented-box model output: a SAM mask (`facebook/sam-vit-base` through `transformers`) was taken for a hand-placed box around each object, a rectangle was fitted to the mask (along its principal axis for the hull, with `cv2.minAreaRect` for the others) and drawn by `sv.OrientedBoxAnnotator`. White boxes are the axis-aligned bounds of the pink ones. The survey is an illustration.*

## When a box should turn

An oriented bounding box (OBB) is a rectangle that can rotate, so it hugs an object that points any way in the image: ships, planes, vehicles or containers seen from overhead, or a line of text on a tilted page. An axis-aligned box around such an object mostly encloses background, and its area and anchors describe the empty corners and not the object.

**Oriented boxes are for orientation that is free in the image plane.** A grounded camera is a different case. People, cars and anything else standing on the ground are held upright by gravity and rest on their bottom edge, so an ordinary axis-aligned box with a `sv.Position.BOTTOM_CENTER` anchor is the better choice there, as in [Count Objects Crossing a Line](count_line_crossings.md). Rotation adds cost and nothing else.

![A red and white paddle board and a small orange board on green water, each with a pink rotated rectangle that follows the board and a much larger white axis-aligned box. The two white boxes overlap a little more than the rotated ones](../assets/learn/oriented_boxes-2.webp){ align=center width="560" }

*Frame 445 of the same video, crop `x=170..450, y=1207..1387`, rectangles fitted the same way with `cv2.minAreaRect`. Measured on these boxes: the axis-aligned bounds cover 2.6 times the area of the rotated rectangle for the large board and 2.3 times for the small one. The two boards have an axis-aligned IoU of 0.035 and a rotated IoU of 0.005, both far below the default suppression threshold, so neither method would remove one here.*

`supervision` keeps the four corners of each box in `detections.data["xyxyxyxy"]`, next to the usual axis-aligned `xyxy`. Everything that reads `xyxy` keeps working, and the parts that know about corners use them: [sv.OrientedBoxAnnotator][supervision.annotators.core.OrientedBoxAnnotator] draws the rotated outline, and NMS, merging, area and anchors measure the rotated body instead of its axis-aligned envelope.

## Where the corners live

**Storage.** The corners live in `detections.data` under the key `ORIENTED_BOX_COORDINATES` from `supervision.config`, whose value is `"xyxyxyxy"`. The array has shape `(N, 4, 2)`: for each of the `N` detections, four `(x, y)` corners in winding order. `xyxy` stays required and holds the axis-aligned bounds of those corners, because most of the library, from `BoxAnnotator` to tracking, reads it. [sv.xyxyxyxy_to_xyxy][supervision.detection.shapes.boxes.xyxyxyxy_to_xyxy] computes the bounds from the corners.

### Flat layouts

**Layouts.** A few functions also accept the flat `(N, 8)` layout that YOLO label files use, one row of `x1 y1 x2 y2 x3 y3 x4 y4` per box: [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch], `with_nms`, `with_nmm` and the array functions. `detections.area` and `sv.OrientedBoxAnnotator` need `(N, 4, 2)` and raise an error on the flat layout, so reshape first with `flat.reshape(-1, 4, 2)`.

**Corner order.** Corners are stored in winding order and the order is kept unchanged. Boxes you build by hand can start at any corner.

- Native Inference boxes keep their ordered corners, and for a class that has a front the first edge points toward it.
- `data["heading"]` is a boolean per box, not an angle: it says whether the box's class has a meaningful front.
- Boxes of two different rotations can both have `heading=True`, and a class with `heading=False` has no front, so read the direction from the ordered first edge, never from the flag.

### Show orientation

Set `sv.OrientedBoxAnnotator(show_chevron=True)` to draw a small, filled triangle at the midpoint of the facing edge. The triangle matches the box color. For rectangles, the base spans 40% of the shorter side and the tip extends outward by 30% of that side. For skewed quadrilaterals, both fractions use the shorter of the selected axis and the facing edge.

With `heading=True`, the chevron points in the direction of the first edge, from corner 0 toward corner 1. If heading is false or missing, the chevron marks the long axis. It points up, or right for a horizontal axis. A square uses the first edge to break the tie. Use a model trained with heading if you need to distinguish the front from the back.

## Getting rotated boxes in

A result reaches `Detections` through a connector or by hand.

=== "Inference"

    Roboflow Inference returns a rotated box as `[cx, cy, width, height, theta]` per prediction when the model's task type is `oriented-object-detection`. `sv.Detections.from_inference(result)` turns it into corners in `data["xyxyxyxy"]`, with `data["heading"]` and `data["detection_id"]` beside them. Include `class_heading` in the response. Without it, the connector warns and uses the ordinary parser, which requires `x`, `y`, `width` and `height` for each box. An `obb` alone raises `KeyError` for `x`.

=== "Ultralytics"

    An Ultralytics OBB model, such as `yolo11n-obb.pt`, fills `result.obb`. `sv.Detections.from_ultralytics(result)` reads class ids, confidences, tracker ids, the `xyxy` bounds and the `(N, 4, 2)` corners into `data["xyxyxyxy"]`, and puts the class names in `data["class_name"]`.

=== "By hand"

    Any model that returns four corner points per box can fill the key itself, as in the example below. `sv.Detections.from_easyocr` does the same for EasyOCR text boxes that come back as quadrilaterals, so call EasyOCR with `detail=1`.

    EasyOCR supplies text and confidence but no `class_id`. Pass `class_agnostic=True` to `with_nms`, `with_nmm` or `with_soft_nms`, and `color_lookup=sv.ColorLookup.INDEX` to `sv.OrientedBoxAnnotator`.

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

## Duplicates: keep one, merge them or soften them

The detector sometimes predicts one object twice. Which copy survives is the decision.

![Two panels. In the first, NMS keeps the higher-confidence rotated box and drops the other. In the second, NMM replaces both boxes with one tight rotated box. A parallel neighbour stays in both](../assets/learn/oriented_boxes.svg){ align=center width="640" }

**Three ways to treat duplicates.**

| Method          | What it does                                                                                                                                                                                                                                                                                                                                         |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `with_nms`      | Keeps the highest-confidence box of each overlapping group and drops the rest. Suppresses only when the overlap is strictly above `threshold`, so an overlap exactly at the default 0.5 is kept.                                                                                                                                                     |
| `with_nmm`      | Merges each group into one box when the overlap reaches `threshold` (at or above, so an exact tie merges; disjoint boxes never merge, not even at `threshold=0`): the tightest rectangle at the winner's rotation that encloses every corner of the group. A native Inference box (`data["native_obb"]`) is not merged, the winner is kept as it is. |
| `with_soft_nms` | Keeps every detection and lowers the confidence of overlapping ones; `score_threshold` then drops the weakest.                                                                                                                                                                                                                                       |

Suppression is the safe default. Merging fits a tighter rectangle around all predictions of one object, which helps when the model splits a long ship into two overlapping pieces, but it replaces the model's own geometry, so choose it when you see split predictions, not by default.

Both `with_nms` and `with_nmm` compare boxes within a class by default, so overlapping boxes of different classes are kept apart; pass `class_agnostic=True` to compare across classes. Overlap alone is not the whole rule: the class and the threshold comparison decide too.

### Which geometry is compared

**Overlap geometry is chosen for you.** `with_nms`, `with_nmm` and `with_soft_nms` use masks first when present, then oriented boxes, then axis-aligned boxes. Pass `overlap_on="box"` to measure the boxes even when masks are present; the masks are carried through.

The overlap is computed on the rotated rectangles, so neighbors whose axis-aligned envelopes overlap but whose bodies do not are kept. The first two boxes below overlap with an IoU of 0.82 and the third overlaps nothing:

<!--phmdoctest-share-names-->

```python
print(sv.oriented_box_iou_batch(corners, corners).round(2).tolist())
print(detections.with_nms(threshold=0.5).confidence.tolist())
print(detections.with_nmm(threshold=0.5).confidence.round(2).tolist())
```

The three lines print `[[1.0, 0.82, 0.0], [0.82, 1.0, 0.0], [0.0, 0.0, 1.0]]`, then `[0.9, 0.7]` for suppression and `[0.85, 0.7]` for merging.

### Area and anchors

**Area and anchors follow the rotation.** `detections.area` is the area of the rotated rectangle, not of its axis-aligned bounds, and `get_anchors_coordinates` places anchors on the rotated body when the corners are present.

Both change when masks are also present:

- `area` then counts mask pixels, so an empty mask has area 0.
- `Position.CENTER_OF_MASS` uses the mask rather than the corners, falling back to the center of `xyxy` for an empty mask.

Selection keeps the corners aligned too:

<!--phmdoctest-share-names-->

```python
confident = detections[detections.confidence > 0.75]
print(confident.data[ORIENTED_BOX_COORDINATES].shape, detections.area.tolist())
print(detections.get_anchors_coordinates(sv.Position.TOP_CENTER)[0].tolist())
```

It prints `(2, 4, 2) [800.0, 800.0, 800.0]` and `[40.0, 20.0]`. The area of 800 is the diamond itself, where its axis-aligned bounds `[10, 10, 50, 50]` would give 1600. The top-center anchor sits on the rotated first edge, at `(40, 20)`, and not at the top of the bounds, `(30, 10)`.

### Carrying the corners along

Boolean masks, index lists and `sv.Detections.merge` carry the corners along. `merge` drops them when every input is empty, because it then returns a plain empty `Detections`, so check `len(merged)` before reading `data["xyxyxyxy"]`.

`with_fusion` is the exception to the rule that `Detections` methods keep working: it raises `ValueError` for non-empty detections that carry both masks and oriented boxes (empty input is returned unchanged first).

### Drawing and array functions

To draw, `sv.OrientedBoxAnnotator(thickness=2).annotate(scene=image.copy(), detections=detections)` outlines each box, colored by class by default. It truncates the corners to integers and returns the scene unchanged when `detections.data` has no `"xyxyxyxy"` key.

On plain NumPy arrays:

- [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch] returns the `(N, M)` overlap between two sets of `(N, 4, 2)` boxes with `overlap_metric="iou"` or `"ios"`.
- [sv.oriented_box_non_max_merge][supervision.detection.overlap.nms.oriented_box_non_max_merge] takes rows of `[x1, y1, x2, y2, score, class]` plus the corners and returns groups of row indices to merge.

!!! Warning

    `sv.oriented_box_non_max_suppression` and `sv.oriented_box_soft_non_max_suppression` are deprecated in `v0.33.0` and will be removed in `v0.36.0`. Call `with_nms` and `with_soft_nms` on a `Detections` that carries `data["xyxyxyxy"]` instead.

The same steps apply to boats moored side by side in a harbor or aircraft parked at angles. The [cookbook](../notebooks/oriented-bounding-boxes.ipynb) works through densely packed objects with them.

## What to keep

| Trap                                                                                                                                                             | Quick fix                                                                                                                                                                                                                                                                  |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rotated boxes on people or cars seen by a grounded camera add nothing                                                                                            | Use an axis-aligned box with the `sv.Position.BOTTOM_CENTER` anchor                                                                                                                                                                                                        |
| A flat `(N, 8)` array works in the overlap functions, but `area` and the annotator need `(N, 4, 2)`                                                              | `flat.reshape(-1, 4, 2)`                                                                                                                                                                                                                                                   |
| `data["heading"]` is a flag, not an angle                                                                                                                        | Read the direction from the first edge: `corners[:, 1] - corners[:, 0]`                                                                                                                                                                                                    |
| `with_fusion` raises `ValueError` when non-empty detections carry both masks and oriented boxes                                                                  | `dataclasses.replace(detections, mask=None).with_fusion()`, which drops the masks                                                                                                                                                                                          |
| `merge` of all-empty inputs returns plain empty detections without the corners                                                                                   | Merge only the non-empty parts: `sv.Detections.merge([d for d in parts if len(d)])`. When every part is empty, no corners survive: check `len(merged)` before reading them, or build the empty result yourself with `data={ORIENTED_BOX_COORDINATES: np.empty((0, 4, 2))}` |
| Inference warns about missing `class_heading` and may raise `KeyError` for `x`                                                                                   | Include `class_heading` for rotated boxes. The deprecated fallback needs ordinary box fields, loses the rotation and will raise `ValueError` from `0.36.0`.                                                                                                                |
| Reusing the variable that holds your hand-built `detections` and `corners` mixes inputs, and `oriented_box_non_max_merge` needs rows and corners of equal length | Keep a loaded result under its own name and build rows and corners from the same array                                                                                                                                                                                     |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- Validate the corner shape in `OrientedBoxAnnotator`
- `Detections.merge` keeps the fields when every input is empty and they agree
- A helper that returns the direction of an oriented box from its corners
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- Cookbook: [Oriented Bounding Boxes for Densely Packed Objects](../notebooks/oriented-bounding-boxes.ipynb)
- API reference: [Detections](../detection/core.md), [OrientedBoxAnnotator](../detection/annotators.md), [Boxes utilities](../detection/utils/boxes.md), [IoU and NMS utilities](../detection/utils/iou_and_nms.md)
- [Fuse Detections](fuse_detections.md): combine overlapping detections from several sources.
- [Convert Between Masks, Boxes and Polygons](convert_geometry.md): turn a mask into the outline that an oriented box fits.
