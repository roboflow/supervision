---
comments: true
title: Use Oriented Bounding Boxes with Supervision
description: Store rotated boxes in sv.Detections, load them from Ultralytics or Roboflow Inference, draw them with sv.OrientedBoxAnnotator, and remove duplicates with with_nms, with_nmm and sv.oriented_box_iou_batch.
date_modified: 2026-12-18
---

# Use Oriented Bounding Boxes with Supervision

An oriented bounding box (OBB) is a rectangle that can rotate, so it hugs boats, planes or text lines that do not line up with the image axes. `supervision` keeps the four corners of each box in `detections.data["xyxyxyxy"]`, next to the usual axis-aligned `xyxy`, so the `Detections` methods keep working and the ones that know about corners use them. The exception is `with_fusion`, which raises `ValueError` for detections that carry both masks and oriented boxes. [sv.OrientedBoxAnnotator][supervision.annotators.core.OrientedBoxAnnotator] draws the rotated outline, and NMS, merging, area and anchors measure the rotated body instead of its axis-aligned envelope.

## How Oriented Boxes Are Stored

The corners live in `detections.data` under the key `ORIENTED_BOX_COORDINATES` from `supervision.config`, whose value is `"xyxyxyxy"`. The array has shape `(N, 4, 2)`: for each of the `N` detections, four `(x, y)` corners in winding order. `xyxy` stays required and holds the axis-aligned bounds of those corners. [sv.xyxyxyxy_to_xyxy][supervision.detection.shapes.boxes.xyxyxyxy_to_xyxy] computes them.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv
from supervision.config import ORIENTED_BOX_COORDINATES


def rotated_box(cx, cy, width, height, degrees):
    """Return the four corners of a rectangle rotated clockwise on screen."""
    angle = np.deg2rad(degrees)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    corners = np.array(
        [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, height / 2],
            [-width / 2, height / 2],
        ]
    )
    return corners @ rotation.T + [cx, cy]


# Two overlapping detections of one object, and a second object.
corners = np.array(
    [
        rotated_box(60, 60, 80, 30, 30),
        rotated_box(64, 62, 80, 30, 30),
        rotated_box(150, 140, 60, 30, -20),
    ]
)

detections = sv.Detections(
    xyxy=sv.xyxyxyxy_to_xyxy(corners),
    confidence=np.array([0.9, 0.8, 0.7]),
    class_id=np.array([0, 0, 1]),
    data={ORIENTED_BOX_COORDINATES: corners},
)

print(ORIENTED_BOX_COORDINATES, detections.data[ORIENTED_BOX_COORDINATES].shape)
print(detections.xyxy.round(1).tolist())
```

```
xyxyxyxy (3, 4, 2)
[[17.9, 27.0, 102.1, 93.0], [21.9, 29.0, 106.1, 95.0], [116.7, 115.6, 183.3, 164.4]]
```

A few functions also accept the flat `(N, 8)` layout that YOLO label files use, one row of `x1 y1 x2 y2 x3 y3 x4 y4` per box: [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch], `with_nms`, `with_nmm` and the array functions below. `detections.area` and `sv.OrientedBoxAnnotator` need `(N, 4, 2)`, so call `.reshape(-1, 4, 2)` on a flat array before you store it.

## Load a Result

=== "Ultralytics"

    An Ultralytics OBB model (`yolo11n-obb.pt` for example) fills `result.obb`. `sv.Detections.from_ultralytics` reads class ids, confidences, tracker ids, the `xyxy` bounds and the `(N, 4, 2)` corners into `data["xyxyxyxy"]`, and puts the class names in `data["class_name"]`.

    <!--phmdoctest-skip-->

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo11n-obb.pt")
    result = model("<SOURCE_IMAGE_PATH>")[0]

    loaded = sv.Detections.from_ultralytics(result)
    ```

    Keep the loaded result under its own name, as `loaded` here. The later examples pair the synthetic `detections` with `corners`, and a result with a different box count would break `oriented_box_non_max_merge`, which needs equal lengths.

=== "Inference"

    Roboflow Inference returns a rotated box as `[cx, cy, width, height, theta]` per prediction when the model's task type is `oriented-object-detection`. `sv.Detections.from_inference` turns it into corners in `data["xyxyxyxy"]`, with `data["heading"]` and `data["detection_id"]` beside them. The response needs a `class_heading` entry; without it the result loads as ordinary axis-aligned detections and the connector warns.

    <!--phmdoctest-skip-->

    ```python
    from inference import get_model

    model = get_model(model_id="<OBB_MODEL_ID>")
    result = model.infer("<SOURCE_IMAGE_PATH>")[0]

    loaded = sv.Detections.from_inference(result)
    ```

    Keep the loaded result under its own name, as `loaded` here, so the later examples still pair `detections` with `corners`.

=== "By hand"

    Any model that returns four corner points per box can fill the key itself, as the example above does. `sv.Detections.from_easyocr` does the same for EasyOCR text boxes that come back as quadrilaterals, so call EasyOCR with `detail=1`.

## Draw Oriented Boxes

[sv.OrientedBoxAnnotator][supervision.annotators.core.OrientedBoxAnnotator] draws the outline of each box with `thickness` pixels, colored by class by default. It truncates the corners to integers and returns the scene unchanged when `detections.data` has no `"xyxyxyxy"` key.

```python
image = np.zeros((200, 220, 3), dtype=np.uint8)

annotated = sv.OrientedBoxAnnotator(thickness=2).annotate(
    scene=image.copy(), detections=detections
)

print(annotated.shape, bool(annotated.any()))
```

```
(200, 220, 3) True
```

## Remove Duplicates

The first two boxes above are two predictions for one object. `with_nms`, `with_nmm` and `with_soft_nms` pick the overlap geometry for you: masks first when present, then oriented boxes, then axis-aligned boxes. Pass `overlap_on="box"` to measure the boxes even when masks are present. The overlap is computed on the rotated rectangles, so neighbors whose axis-aligned envelopes overlap but whose bodies do not are kept.

```python
print(sv.oriented_box_iou_batch(corners, corners).round(2).tolist())

kept = detections.with_nms(threshold=0.5)
print(kept.confidence.tolist())
```

```
[[1.0, 0.88, 0.0], [0.88, 1.0, 0.0], [0.0, 0.0, 1.0]]
[0.9, 0.7]
```

`with_nmm` merges each group of overlapping boxes into one. The merged box is the tightest rectangle at the winner's rotation that encloses every corner in the group, and the winner is the highest-confidence member. A native Inference box (`data["native_obb"]`) is not merged: the highest-confidence member is kept as it is.

```python
merged = detections.with_nmm(threshold=0.5)
print(merged.confidence.round(2).tolist())
print(merged.data[ORIENTED_BOX_COORDINATES].shape)
print(merged.xyxy.round(1).tolist())
```

```
[0.85, 0.7]
(2, 4, 2)
[[17.9, 26.8, 106.1, 95.2], [116.7, 115.6, 183.3, 164.4]]
```

`with_soft_nms` keeps every detection and lowers the confidence of the overlapping ones instead; `score_threshold` then drops the weakest.

```python
decayed = detections.with_soft_nms(sigma=0.5, score_threshold=0.5)
print(decayed.confidence.round(2).tolist())
```

```
[0.9, 0.7]
```

The array functions work on NumPy arrays when you have no `Detections`. [sv.oriented_box_iou_batch][supervision.detection.overlap.iou.oriented_box_iou_batch] returns the `(N, M)` overlap between two sets of `(N, 4, 2)` boxes, with `overlap_metric="iou"` or `"ios"`. [sv.oriented_box_non_max_merge][supervision.detection.overlap.nms.oriented_box_non_max_merge] takes rows of `[x1, y1, x2, y2, score, class]` and the corners, and returns groups of row indices to merge.

```python
predictions = np.column_stack(
    [detections.xyxy, detections.confidence, detections.class_id]
)

print(sv.oriented_box_non_max_merge(predictions, corners, iou_threshold=0.5))
```

```
[[0, 1], [2]]
```

!!! Warning

    `sv.oriented_box_non_max_suppression` and `sv.oriented_box_soft_non_max_suppression` are deprecated in `0.33.0` and will be removed in `0.36.0`. Call `with_nms` and `with_soft_nms` on a `Detections` that carries `data["xyxyxyxy"]` instead.

## Use Oriented Boxes with Other Methods

Any method that selects rows keeps the corners aligned with `xyxy`, so boolean masks, index lists and `sv.Detections.merge` carry them along. `merge` drops the corners when every input is empty, because it then returns a plain empty `Detections`, so check `len(merged)` before reading `data["xyxyxyxy"]`.

```python
confident = detections[detections.confidence > 0.75]
print(confident.data[ORIENTED_BOX_COORDINATES].shape)

print(detections.area.round(1).tolist())
print(detections.get_anchors_coordinates(sv.Position.CENTER).round(1).tolist())
```

```
(2, 4, 2)
[2400.0, 2400.0, 1800.0]
[[60.0, 60.0], [64.0, 62.0], [150.0, 140.0]]
```

`detections.area` is the area of the rotated rectangle (`80 * 30 = 2400`), not of its axis-aligned bounds. `get_anchors_coordinates` places anchors on the rotated body when the corners are present, so a `TOP_CENTER` anchor sits on the box's top edge. Both change when masks are also present: `area` then counts mask pixels, so an empty mask has area 0, and `Position.CENTER_OF_MASS` uses the mask rather than the corners.

## Frequently Asked Questions

### Why does `xyxy` stay required?

Most of the library, from `BoxAnnotator` to tracking, reads `xyxy`. Keep it as the axis-aligned bounds of the corners so those parts keep working. [sv.xyxyxyxy_to_xyxy][supervision.detection.shapes.boxes.xyxyxyxy_to_xyxy] computes it from the corners.

### Which corner is the first one?

Corners are stored in winding order, and the order is kept unchanged. Native Inference boxes keep their ordered corners, and for a class that has a front the first edge points toward it. `data["heading"]` is a boolean per box, not an angle: it says whether the box's class has a meaningful front. Boxes of two different rotations can both have `heading=True`, and a class with `heading=False` has no front, so read the direction from the ordered first edge, never from the flag. Boxes you build by hand can start at any corner.

### How do I merge a flat `(N, 8)` array into `Detections`?

Reshape it first: `corners = flat.reshape(-1, 4, 2)`. `detections.area` and `sv.OrientedBoxAnnotator` raise an error on the flat layout.

### Can I use both masks and oriented boxes?

Yes. `with_nms`, `with_nmm` and `with_soft_nms` measure masks first. Pass `overlap_on="box"` to measure the oriented boxes instead, and the masks are carried through.

## Related

- Cookbook: [Oriented Bounding Boxes for Densely Packed Objects](../notebooks/oriented-bounding-boxes.ipynb)
- API reference: [Detections](../detection/core.md), [OrientedBoxAnnotator](../detection/annotators.md), [Boxes utilities](../detection/utils/boxes.md), [IoU and NMS utilities](../detection/utils/iou_and_nms.md)
