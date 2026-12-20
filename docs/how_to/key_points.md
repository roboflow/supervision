---
comments: true
title: Draw Key Point Skeletons on Images
description: Understand how sv.KeyPoints stores pose estimation results, which rules decide a joint is usable, how to filter skeletons and joints, convert them to boxes with as_detections, and draw them with sv.EdgeAnnotator, sv.VertexAnnotator and sv.VertexLabelAnnotator.
date_modified: 2026-12-20
---

# Draw Key Point Skeletons on Images

## Why it matters

A pose estimation model finds the joints of every person in an image, such as shoulders, knees and ankles. The output is a set of coordinates, and every model packs it differently: its own result class, its own joint order, its own way to say that a joint was not found. Code written against one result class cannot read another.

[sv.KeyPoints][supervision.key_points.core.KeyPoints] is the common container. Each framework has a connector that converts its result into a `KeyPoints`, and everything after that step, whether filtering, box conversion, tracking or drawing, works on one type. This is the same role [sv.Detections][supervision.detection.core.Detections] plays for boxes and masks.

The page covers what `KeyPoints` stores, which rules decide whether a joint counts, and how skeletons connect to the rest of the library. To measure the angle at a joint, see [Measure Joint Angles from Key Points](measure_joint_angles.md).

## Core principles

### One array per skeleton set

`xy` is the only required field. Its shape is `(n, m, 2)`: `n` skeletons, `m` joints each, one `[x, y]` pair per joint in pixels. A joint keeps its position along the second axis in every skeleton, so index `5` is the left shoulder of every person in the 17-joint COCO layout. A third coordinate, such as depth, is allowed and ignored by the annotators and by `as_detections()`.

The other fields are optional and always aligned with `xy`:

| Field                  | Shape                  | Meaning                                                                 |
| ---------------------- | ---------------------- | ----------------------------------------------------------------------- |
| `class_id`             | `(n,)`                 | Class of each skeleton, for example one id per skeleton type            |
| `keypoint_confidence`  | `(n, m)`               | Score of every joint                                                    |
| `detection_confidence` | `(n,)`                 | Score of the whole skeleton                                             |
| `visible`              | `(n, m)`               | Boolean mask of the joints to use; `None` treats every joint as visible |
| `data`                 | one entry per skeleton | Extra values such as class names, as NumPy arrays or lists              |

The old `key_points.confidence` name was removed in `0.32.0`, and assigning it raises `AttributeError`. Use `keypoint_confidence` or `detection_confidence`. Iterating over a `KeyPoints` yields one tuple per skeleton: `(xy, keypoint_confidence, class_id, data)`.

### Connectors

Each connector is a class method that takes the model's own result object. RF-DETR keypoint models return `sv.KeyPoints` directly from `predict()`, so they need no connector.

| Framework                           | Connector                                                   |
| ----------------------------------- | ----------------------------------------------------------- |
| Roboflow Inference                  | `sv.KeyPoints.from_inference(result)`                       |
| Hugging Face Transformers (ViTPose) | `sv.KeyPoints.from_transformers(result, num_keypoints=...)` |
| MediaPipe                           | `sv.KeyPoints.from_mediapipe(result, resolution_wh)`        |
| Detectron2                          | `sv.KeyPoints.from_detectron2(result)`                      |
| YOLO-NAS                            | `sv.KeyPoints.from_yolo_nas(result)`                        |
| Ultralytics (YOLO pose)             | `sv.KeyPoints.from_ultralytics(result)`                     |
| `sv.Detections` carrying key points | `sv.KeyPoints.from_detections(detections)`                  |

The [API reference][supervision.key_points.core.KeyPoints] has a runnable snippet for each model.

### A joint that was not found is not a joint

Models report a position for every joint, so they need a way to say "not found". Most write `[0, 0]`. `supervision` treats three situations the same way across the library: a joint at `[0, 0]`, a joint with a non-finite coordinate, and a joint marked hidden through `visible`. The annotators skip such joints, an edge is skipped when either end is skipped, `as_detections()` leaves them out of the box, and the joint angle code returns `NaN` for them. The zero test is not identical everywhere: box conversion and angle measurement test for exactly zero, while the vertex, edge and ellipse annotators also skip points within floating-point tolerance of the origin, so a point at `[1e-9, 0]` can be measured but not drawn.

Confidence is not part of the rule. A joint the model is unsure about still counts unless you mark it hidden first. When the model gives per-joint scores (`key_points.keypoint_confidence` is not `None`; it is `None` for a `KeyPoints` built without it, and comparing it then raises `TypeError`), set `key_points.visible = key_points.keypoint_confidence > 0.3`. That keeps all array shapes, which indexing cannot do.

### Indexing follows two axes

Indexing with `[]` returns a new `KeyPoints`. A single index, a slice, a list or a boolean array of length `n` selects skeletons, and a string selects a `data` field. A second index selects joints, the same ones in every skeleton. A 2D boolean mask selects joints per skeleton, but every skeleton must keep the same number of joints, otherwise `ValueError` is raised, because the result must stay a rectangular array. When skeletons differ, set `visible` instead of removing joints.

### Skeletons are drawn from edge definitions

`EdgeAnnotator` needs to know which joints connect. With `edges=None` it looks up a built-in skeleton by the number of joints: 17 joints draw the COCO skeleton, and a hand with 21 joints also resolves to a built-in one. A layout without a built-in skeleton draws no lines until you pass `edges` as pairs of **one-based** joint numbers. A zero or a number above the joint count raises `ValueError`. Joint angles use zero-based positions, so the two conventions differ. The built-in definitions live in `supervision.key_points.skeletons.Skeleton` (`COCO`, `HAND`, `GHUM`, `FACEMESH_TESSELATION` and `FACEMESH_TESSELATION_NO_IRIS`). To mix skeleton types in one `KeyPoints`, pass `edges` as a dictionary from `class_id` to edges.

### Choosing an annotator

| Question                             | Annotator                                                                                                                                                                                                                                                                                         |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Which joints are connected?          | [sv.EdgeAnnotator][supervision.key_points.annotators.EdgeAnnotator]                                                                                                                                                                                                                               |
| Where exactly is each joint?         | [sv.VertexAnnotator][supervision.key_points.annotators.VertexAnnotator]                                                                                                                                                                                                                           |
| Which joint is which?                | [sv.VertexLabelAnnotator][supervision.key_points.annotators.VertexLabelAnnotator]                                                                                                                                                                                                                 |
| How sure is the model about a joint? | [sv.VertexEllipseAreaAnnotator][supervision.key_points.annotators.VertexEllipseAreaAnnotator], [sv.VertexEllipseOutlineAnnotator][supervision.key_points.annotators.VertexEllipseOutlineAnnotator], [sv.VertexEllipseHaloAnnotator][supervision.key_points.annotators.VertexEllipseHaloAnnotator] |
| How bent is a joint?                 | [sv.JointAngleAnnotator][supervision.key_points.annotators.JointAngleAnnotator], see [Measure Joint Angles from Key Points](measure_joint_angles.md)                                                                                                                                              |

The ellipse annotators read a 2 by 2 covariance matrix per joint from `data["covariance"]`, shape `(n, m, 2, 2)`. For a non-empty `KeyPoints` without it they raise `ValueError`; for an empty `KeyPoints` they return the scene unchanged. Unlike the other annotators they take per-ring colors: `sigma` is one value or a sequence, `color` is one `sv.Color` or a sequence, and the two must have the same length, so a single `color` with the default three-value `sigma` raises `ValueError`. They have no `color_lookup`. `sv.VertexEllipseAnnotator` is an alias of the area annotator.

## Application

Every annotator takes the image and the `KeyPoints`, draws on the NumPy image you pass in and returns it, so the original changes too. Pass `image.copy()` to keep it untouched. Skeleton layers stack, so the usual order is edges first, then vertices, then labels.

For the edge, vertex and label annotators, `color` takes one `sv.Color` or a `sv.ColorPalette`. `color_lookup` chooses what picks the palette color: the skeleton (`sv.ColorLookup.INDEX`), its class (`sv.ColorLookup.CLASS`, the default) or the joint (`sv.ColorLookup.KEYPOINT`, which needs `0.32.0` or newer). `sv.ColorLookup.TRACK` raises `ValueError`, because `KeyPoints` has no `tracker_id`. Without `labels`, `VertexLabelAnnotator` writes each joint's index; pass a list of strings, one per joint, or a dictionary from `class_id` to such a list.

Poses also feed box tools. [as_detections][supervision.key_points.core.KeyPoints.as_detections] turns every skeleton into the box that fits its usable joints, with the confidence from `detection_confidence` or the mean joint confidence when that is absent. A skeleton with no usable joint is dropped, so rows may not line up with the source. Because unusable joints stay out, a person cut off at the image edge gets a tight box instead of one stretched to the corner. `selected_keypoint_indices` fits the box to some joints only, such as the shoulders and hips for a torso box. The result is a normal `sv.Detections`, so zones, filters and trackers run on it, as in [the tracking guide](track_objects.md).

The example builds two skeletons of three joints by hand, so it runs without a model. The second person's last joint is missing:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

xy = np.array(
    [[[100, 40], [120, 70], [135, 100]], [[250, 50], [270, 80], [0, 0]]],
    dtype=np.float32,
)
key_points = sv.KeyPoints(xy=xy, detection_confidence=np.array([0.9, 0.6]))
```

Filtering by skeleton confidence and by joint keeps the container type, and the missing joint stays out of the box:

<!--phmdoctest-share-names-->

```python
confident = key_points[key_points.detection_confidence > 0.8]
first_two_joints = key_points[:, :2]
boxes = key_points.as_detections().xyxy

assert len(confident) == 1 and first_two_joints.xy.shape == (2, 2, 2)
assert boxes.tolist() == [[100, 40, 135, 100], [250, 50, 270, 80]]
```

## Case study: one photo, four models

The Keypoint Detection cookbook runs four pose models on one crowded photo of children on a tennis court: RF-DETR, ViTPose, ViTPose++ and YOLO26. The photo is hard on purpose, because the back row hides behind the front row. All four connectors return the same `KeyPoints`, so one `EdgeAnnotator` and one `VertexAnnotator` draw every result and a list comprehension builds the side-by-side view.

The comparison shows where a shared type pays off. The models agree on the front row and differ in the crowded middle, and they do not even find the same number of people: 11, 13, 13 and 12. The count comes from each pipeline, a one-stage model against a detector plus a pose model with its own threshold, not from the type. Comparing the models joint by joint needs the people matched first, since they come back in different orders.

Two surprises follow from the rules above. A model places every joint somewhere, however unsure it is, so a hidden child still gets a full skeleton. RF-DETR also returns a covariance per joint, and the ellipse annotators make the difference visible: the most certain person has small, tight ellipses and the least certain person, hidden behind others, has wide ones. The covariance tells a measured joint from a guessed one. Colouring by `sv.ColorLookup.KEYPOINT` helps in the same crowd, because a swapped left and right limb or a joint pulled onto the wrong body stands out at once.

## Pitfalls

- A joint at `[0, 0]` is skipped, not drawn at the corner. A real joint exactly at the origin is lost too.
- A layout without a built-in skeleton draws dots but no lines until you pass one-based `edges`.
- A 2D mask with different counts per skeleton raises `ValueError`. Set `visible` instead.
- Annotators draw on the array you pass. Copy it first if you need the original.
- `as_detections()` can return fewer rows than there are skeletons.
- The `[0, 0]`, non-finite and `visible` rules ignore confidence. Hide unsure joints yourself.

## Related

- Cookbook: [Keypoint Detection](../notebooks/keypoint-detection.ipynb), [Evaluate Pose Estimation](../notebooks/evaluate-pose-estimation.ipynb)
- API reference: [KeyPoints](../keypoint/core.md), [Key point annotators](../keypoint/annotators.md), [Joint angles](../keypoint/angles.md)
- Next guide: [Measure Joint Angles from Key Points](measure_joint_angles.md)
