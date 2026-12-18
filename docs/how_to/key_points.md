---
comments: true
title: Draw Key Point Skeletons on Images
description: Load pose estimation results into sv.KeyPoints, filter skeletons and joints, convert them to boxes with as_detections, and draw them with sv.EdgeAnnotator, sv.VertexAnnotator and sv.VertexLabelAnnotator.
date_modified: 2026-12-18
---

# Draw Key Point Skeletons on Images

A pose estimation model finds the joints of every person in an image, such as shoulders, knees and ankles. [sv.KeyPoints][supervision.key_points.core.KeyPoints] holds those joints for all skeletons in one image, and the key point annotators draw them as dots, lines and labels.

This guide builds a `KeyPoints` by hand, shows what it stores and how to filter it, and then draws it. To measure the angle at a joint, see [Measure Joint Angles from Key Points](measure_joint_angles.md).

## Load Key Points

`KeyPoints` has one connector per framework. Each is a class method that takes the model's own result object:

| Framework                           | Connector                                                   |
| ----------------------------------- | ----------------------------------------------------------- |
| Ultralytics (YOLO pose)             | `sv.KeyPoints.from_ultralytics(result)`                     |
| Roboflow Inference                  | `sv.KeyPoints.from_inference(result)`                       |
| MediaPipe                           | `sv.KeyPoints.from_mediapipe(result, resolution_wh)`        |
| Hugging Face Transformers (ViTPose) | `sv.KeyPoints.from_transformers(result, num_keypoints=...)` |
| YOLO-NAS                            | `sv.KeyPoints.from_yolo_nas(result)`                        |
| Detectron2                          | `sv.KeyPoints.from_detectron2(result)`                      |
| `sv.Detections` carrying key points | `sv.KeyPoints.from_detections(detections)`                  |

[API reference][supervision.key_points.core.KeyPoints] has a runnable snippet for each model. RF-DETR keypoint models return `sv.KeyPoints` directly from `predict()`, so they need no connector.

The examples below run offline, so they write one model result by hand instead of calling a model. A model returns the same arrays. Here are two people in the 17-joint COCO order (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles). The second person is cut off at the image edge, so the model could not find their ankles and reports `[0, 0]` for them:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

person = np.array(
    [
        [100, 40], [105, 35], [95, 35], [110, 40], [90, 40],  # head
        [120, 70], [80, 70], [135, 100], [65, 100], [145, 130], [55, 130],  # arms
        [112, 130], [88, 130], [115, 175], [85, 175], [118, 220], [82, 220],  # legs
    ],
    dtype=np.float32,
)  # fmt: skip
xy = np.stack([person, person + [150, 10]])
xy[1, 15:] = 0  # the second person's ankles are missing

keypoint_confidence = np.full((2, 17), 0.9, dtype=np.float32)
keypoint_confidence[1, 15:] = 0.0

key_points = sv.KeyPoints(
    xy=xy,
    class_id=np.array([0, 0]),
    keypoint_confidence=keypoint_confidence,
    detection_confidence=np.array([0.95, 0.6], dtype=np.float32),
    data={"track": np.array(["a", "b"])},
)

assert len(key_points) == 2
assert key_points.xy.shape == (2, 17, 2)
```

## Read the Fields

`xy` is the only required field. Its shape is `(n, m, 2)`: `n` skeletons, `m` joints each, one `[x, y]` pair per joint in pixels. A joint keeps the same position along the second axis in every skeleton, so index `5` is the left shoulder of every person in the COCO layout. A third coordinate, such as depth, is allowed and ignored by the annotators and by `as_detections()`.

The other fields are optional:

| Field                  | Shape                  | Meaning                                                                 |
| ---------------------- | ---------------------- | ----------------------------------------------------------------------- |
| `class_id`             | `(n,)`                 | Class of each skeleton, for example one id per skeleton type            |
| `keypoint_confidence`  | `(n, m)`               | Score of every joint                                                    |
| `detection_confidence` | `(n,)`                 | Score of the whole skeleton                                             |
| `visible`              | `(n, m)`               | Boolean mask of the joints to use; `None` treats every joint as visible |
| `data`                 | one entry per skeleton | Extra values such as class names, as NumPy arrays or lists              |

The old `key_points.confidence` name was removed in `0.32.0`, and assigning it raises `AttributeError`. Use `keypoint_confidence` or `detection_confidence`.

Iterating over a `KeyPoints` yields one tuple per skeleton: `(xy, keypoint_confidence, class_id, data)`.

<!--phmdoctest-share-names-->

```python
for xy_i, keypoint_confidence_i, class_id_i, data_i in key_points:
    print(xy_i.shape, keypoint_confidence_i.shape, class_id_i, data_i)
# (17, 2) (17,) 0 {'track': np.str_('a')}
# (17, 2) (17,) 0 {'track': np.str_('b')}
```

## Filter Skeletons and Joints

Indexing with `[]` returns a new `KeyPoints`. A single index, a slice, a list or a boolean array of length `n` selects skeletons. A string selects a `data` field.

<!--phmdoctest-share-names-->

```python
confident = key_points[key_points.detection_confidence > 0.8]
assert len(confident) == 1

assert key_points["track"].tolist() == ["a", "b"]
```

A second index selects joints, the same ones in every skeleton. Here the five head joints of both people:

<!--phmdoctest-share-names-->

```python
head = key_points[:, :5]
assert head.xy.shape == (2, 5, 2)
```

A 2D boolean mask selects joints per skeleton, but each skeleton must keep the same number of joints. The second person has 15 confident joints and the first has 17, so this raises `ValueError`:

<!--phmdoctest-share-names-->

```python
mask = key_points.keypoint_confidence > 0.5

try:
    key_points[mask]
except ValueError as error:
    print(error)
# Cannot filter keypoints with a 2D boolean mask where rows have different
# numbers of True values. All objects must select the same number of keypoints.
# Got counts per object: [17, 15]
```

To drop unreliable joints and keep the shape, set `visible` instead of removing them. The annotators then skip those joints:

<!--phmdoctest-share-names-->

```python
key_points.visible = mask
assert key_points.visible.sum(axis=1).tolist() == [17, 15]
```

## Convert to Detections

[as_detections][supervision.key_points.core.KeyPoints.as_detections] turns every skeleton into a box that fits its joints, so box tools such as zones and trackers can run on poses. The confidence comes from `detection_confidence`, or from the mean joint confidence when that is absent.

Joints at `[0, 0]`, joints with a non-finite coordinate and joints marked hidden through `visible` stay out of the box, and a skeleton with no usable joint is dropped. Without that rule, the second person's missing ankles would stretch their box to the image corner:

<!--phmdoctest-share-names-->

```python
detections = key_points.as_detections()

assert detections.xyxy.tolist() == [[55, 35, 145, 220], [205, 45, 295, 185]]
assert np.allclose(detections.confidence, [0.95, 0.6])
```

Pass `selected_keypoint_indices` to fit the box to some joints only, here the shoulders and hips as a torso box:

<!--phmdoctest-share-names-->

```python
torso = key_points.as_detections(selected_keypoint_indices=[5, 6, 11, 12])

assert torso.xyxy.tolist() == [[80, 70, 120, 130], [230, 80, 270, 140]]
```

## Draw the Skeleton

The annotators take the image and the `KeyPoints`, draw on the NumPy image you pass in and return it, so the original changes too. Pass `image.copy()` to keep the original untouched, as the examples below do. They draw on a blank image here; with a real photo, pass the photo. Each annotator skips joints at `[0, 0]`, joints with non-finite coordinates and joints marked hidden through `visible`.

- [sv.EdgeAnnotator][supervision.key_points.annotators.EdgeAnnotator] draws the lines between joints.
- [sv.VertexAnnotator][supervision.key_points.annotators.VertexAnnotator] draws a dot on every joint.
- [sv.VertexLabelAnnotator][supervision.key_points.annotators.VertexLabelAnnotator] writes a label next to every joint.

<!--phmdoctest-share-names-->

```python
image = np.zeros((260, 320, 3), dtype=np.uint8)

edge_annotator = sv.EdgeAnnotator(color=sv.Color.GREEN, thickness=2)
vertex_annotator = sv.VertexAnnotator(color=sv.Color.RED, radius=4)
vertex_label_annotator = sv.VertexLabelAnnotator()

annotated_image = edge_annotator.annotate(image.copy(), key_points)
annotated_image = vertex_annotator.annotate(annotated_image, key_points)
annotated_image = vertex_label_annotator.annotate(annotated_image, key_points)

assert annotated_image.shape == image.shape
assert annotated_image.any()
```

![sv.EdgeAnnotator drawing a skeleton](https://media.roboflow.com/supervision-annotator-examples/edge-annotator-example.png){ align=center width="800" }

Without `labels`, `VertexLabelAnnotator` writes each joint's index. Pass a list of strings, one per joint, to name them, or a dictionary from `class_id` to such a list when skeletons of different classes have different joints.

`color` takes one `sv.Color` or a `sv.ColorPalette`. `color_lookup` chooses what picks the palette color: the skeleton (`sv.ColorLookup.INDEX`), its class (`sv.ColorLookup.CLASS`, the default) or the joint (`sv.ColorLookup.KEYPOINT`). `sv.ColorLookup.TRACK` raises `ValueError`, because `KeyPoints` has no `tracker_id`.

### Define a Skeleton

`EdgeAnnotator` needs to know which joints connect. With `edges=None` it looks up a built-in skeleton by the number of joints: 17 joints draw the COCO skeleton. A hand with 21 joints also resolves to a built-in skeleton. Layouts without a built-in skeleton need their own edges, given as pairs of **one-based** joint numbers. A zero or a number above the joint count raises `ValueError`.

Here is a three-joint arm, shoulder to elbow to wrist, drawn on the first person:

<!--phmdoctest-share-names-->

```python
arm = key_points[:1, [5, 7, 9]]
arm_edges = [(1, 2), (2, 3)]  # shoulder-elbow, elbow-wrist

arm_image = sv.EdgeAnnotator(edges=arm_edges).annotate(image.copy(), arm)

assert arm_image.any()
```

The built-in definitions live in `supervision.key_points.skeletons.Skeleton` (`COCO`, `HAND`, `GHUM`, `FACEMESH_TESSELATION` and `FACEMESH_TESSELATION_NO_IRIS`), whose values are tuples of the same one-based pairs. To mix skeleton types in one `KeyPoints`, pass `edges` as a dictionary from `class_id` to edges.

### Draw Uncertainty Ellipses

Some models predict how uncertain each joint is, as a 2 by 2 covariance matrix. Store it in `data["covariance"]` with shape `(n, m, 2, 2)` and draw it with one of three annotators:

- [sv.VertexEllipseAreaAnnotator][supervision.key_points.annotators.VertexEllipseAreaAnnotator] fills the ellipses with a transparent color (`sv.VertexEllipseAnnotator` is an alias of it).
- [sv.VertexEllipseOutlineAnnotator][supervision.key_points.annotators.VertexEllipseOutlineAnnotator] draws their outlines.
- [sv.VertexEllipseHaloAnnotator][supervision.key_points.annotators.VertexEllipseHaloAnnotator] draws a soft halo around each joint.

`sigma` sets how many standard deviations each ring covers and `color` gives one color per ring. For a non-empty `KeyPoints` without `data["covariance"]` the annotators raise `ValueError`; an empty `KeyPoints` is returned as is. The covariance below is a made-up circle of radius 5 pixels at every joint:

<!--phmdoctest-share-names-->

```python
covariance = np.tile(np.eye(2, dtype=np.float32) * 25, (len(key_points), 17, 1, 1))
uncertain = sv.KeyPoints(xy=key_points.xy, data={"covariance": covariance})

ellipse_image = sv.VertexEllipseOutlineAnnotator(sigma=1.0, color=sv.Color.GREEN)
ellipse_image = ellipse_image.annotate(image.copy(), uncertain)

assert ellipse_image.any()
```

## Frequently Asked Questions

### Why is a joint missing from the drawing?

The annotators skip a joint that sits at `[0, 0]`, has a non-finite coordinate or is marked hidden in `visible`. Models write `[0, 0]` for joints they could not place. An edge is skipped when either end is skipped.

### Why does the skeleton have the wrong lines?

With `edges=None` the skeleton comes from the number of joints, and a layout with no built-in match has no lines. Pass `edges` with one-based pairs, as in [Define a Skeleton](#define-a-skeleton).

### How do I hide low-confidence joints?

When the model gives per-joint scores (`key_points.keypoint_confidence` is not `None`), set `key_points.visible = key_points.keypoint_confidence > 0.3`. This keeps the array shapes, and `as_detections()` and the joint angle code use the same mask.

### How do I run a tracker on poses?

Convert with `key_points.as_detections()` and pass the detections to the tracker. The [tracking guide](track_objects.md) shows the call.

## Related

- Cookbook: [Keypoint Detection](../notebooks/keypoint-detection.ipynb), [Evaluate Pose Estimation](../notebooks/evaluate-pose-estimation.ipynb)
- API reference: [KeyPoints](../keypoint/core.md), [Key point annotators](../keypoint/annotators.md), [Joint angles](../keypoint/angles.md)
- Next guide: [Measure Joint Angles from Key Points](measure_joint_angles.md)
