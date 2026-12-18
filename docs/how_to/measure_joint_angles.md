---
comments: true
title: Measure Joint Angles from Key Points
description: Measure the angle at a joint such as a knee or elbow with JointAngle and sv.joint_angles, and draw the arcs and values on the image with sv.JointAngleAnnotator.
date_modified: 2026-12-18
---

# Measure Joint Angles from Key Points

A joint angle is the angle at one joint between the lines to the two joints beside it, such as the knee between the hip and the ankle. `sv.joint_angles` measures it for every skeleton in a [sv.KeyPoints][supervision.key_points.core.KeyPoints], and [sv.JointAngleAnnotator][supervision.key_points.annotators.JointAngleAnnotator] draws it on the image.

![A joint angle between the rays from the joint to start and to end](../assets/joint-angle.svg){ align=center width="380" }

This guide uses a `KeyPoints` that holds three joints per person. To load one from a model, see [Draw Key Point Skeletons on Images](key_points.md).

## Define a Joint

[JointAngle][supervision.key_points.angles.JointAngle] names three joints by their position along the second axis of `key_points.xy`. Positions start at zero, unlike the one-based numbers of the skeleton edges. `joint` is where the angle is measured, and `start` and `end` are the joints at the far ends of the two lines.

`JointAngle` is not exported as `sv.JointAngle`. Import it from `supervision.key_points.angles`.

In the COCO 17-joint layout, the left knee is hip (11), knee (13) and ankle (15):

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv
from supervision.key_points.angles import JointAngle

left_knee = JointAngle(name="left_knee", start=11, joint=13, end=15)
```

The angle does not change when `start` and `end` swap places. `JointAngle` raises `TypeError` for a position that is not an integer and `ValueError` for a negative position or one that repeats.

## Measure the Angles

[sv.joint_angles][supervision.key_points.angles.joint_angles] takes the `KeyPoints` and a list of `JointAngle` and returns an array of degrees. It has one row per skeleton and one column per joint, in the order of the list.

Three people with a knee made of three joints each: a right angle, a straight leg and a sharp bend.

<!--phmdoctest-share-names-->

```python
key_points = sv.KeyPoints(
    xy=np.array(
        [
            [[100, 50], [100, 100], [150, 100]],
            [[0, 100], [100, 100], [200, 100]],
            [[200, 100], [100, 100], [150, 50]],
        ],
        dtype=np.float32,
    )
)
knee = JointAngle(name="knee", start=0, joint=1, end=2)

angles = sv.joint_angles(key_points, [knee])

assert angles.shape == (3, 1)
print(angles)
# [[ 90.]
#  [180.]
#  [ 45.]]
assert angles.tolist() == [[90.0], [180.0], [45.0]]
```

The result is the interior angle, between 0 and 180 degrees. A joint that bends through straight reads the same on either side, so 45 degrees can be a knee bent forward or backward. Pass several `JointAngle` objects to get several columns at once, for example the two knees and two elbows.

A joint number that does not exist in the skeleton raises `ValueError`. An empty `KeyPoints` returns an array with no rows.

## Handle Missing Joints

An angle is `NaN` when it cannot be measured, so a missing joint never produces a made-up number. This happens when one of its three joints:

- is marked hidden in `key_points.visible`;
- has a coordinate that is `NaN` or infinite;
- sits at `[0, 0]`, which many models write for a joint they could not place;
- coincides with the middle joint when it is an end point, leaving no direction to measure.

The first three rules are the same ones `as_detections()` uses to ignore joints. The last one is specific to angles: `as_detections()` still keeps a joint that coincides with another, so the last skeleton below gets a box even though its angle is `NaN`.

<!--phmdoctest-share-names-->

```python
xy_with_gaps = np.array(
    [
        [[100, 50], [100, 100], [150, 100]],  # all joints usable
        [[0, 100], [100, 100], [150, 100]],  # one joint at [0, 0]
        [[100, 50], [100, 100], [np.nan, 100]],  # one non-finite coordinate
        [[100, 50], [100, 100], [150, 100]],  # one joint hidden
        [[100, 50], [100, 100], [100, 100]],  # an end point on the joint
    ],
    dtype=np.float32,
)
xy_with_gaps[1, 0] = 0
visible_with_gaps = np.ones((5, 3), dtype=bool)
visible_with_gaps[3, 0] = False

key_points_with_gaps = sv.KeyPoints(xy=xy_with_gaps, visible=visible_with_gaps)
angles_with_gaps = sv.joint_angles(key_points_with_gaps, [knee])

print(angles_with_gaps.ravel())
# [90. nan nan nan nan]
assert np.isnan(angles_with_gaps[1:]).all()
assert angles_with_gaps[0, 0] == 90.0
```

Check for `NaN` before you compare or average angles: `np.isnan(angles)` marks the unmeasurable ones, and `np.nanmean(angles, axis=0)` skips them. A comparison such as `angles < 90` is `False` for `NaN`, so it silently drops those rows.

Confidence is not a rule here. A joint the model is unsure about still gets an angle unless you hide it first:

```python
visible_trusted = np.ones((3, 3), dtype=bool)
visible_trusted[0, 0] = False  # for example, keypoint_confidence < 0.3
trusted = sv.KeyPoints(xy=key_points.xy, visible=visible_trusted)

assert np.isnan(sv.joint_angles(trusted, [knee])[0, 0])
```

## Mind the Third Dimension

The angles are measured in the image plane, from the `x` and `y` of each joint. A third coordinate in `xy`, such as depth, is accepted and ignored. They are not the angles of the body in 3D: a forearm that points at the camera looks short in the image, and the elbow angle measured from it can differ a lot from the real one. Compare angles only between people seen from a similar viewpoint, and be careful with a camera looking along a limb.

<!--phmdoctest-share-names-->

```python
with_depth = sv.KeyPoints(
    xy=np.array(
        [[[100, 50, 300], [100, 100, 0], [150, 100, 500]]],
        dtype=np.float32,
    )
)

assert sv.joint_angles(with_depth, [knee]).tolist() == [[90.0]]
```

## Draw the Angles

`sv.JointAngleAnnotator` draws an arc at every joint of every skeleton, with the value in whole degrees next to it. It takes the joints to draw and the same `scene` and `key_points` as the other key point annotators. A joint whose angle is `NaN` is skipped, and a joint narrower than one degree gets no arc, only its label.

<!--phmdoctest-share-names-->

```python
image = np.zeros((200, 200, 3), dtype=np.uint8)
one_person = key_points[:1]

annotator = sv.JointAngleAnnotator(
    angles=[knee],
    color=sv.Color.GREEN,
    text_color=sv.Color.BLACK,
)
annotated_image = annotator.annotate(image.copy(), one_person)

assert annotated_image.any()
```

Options:

- `show_value=False` draws the arc without the number.
- `color` and `text_color` take one `sv.Color` or a `sv.ColorPalette`. Defaults are `sv.Color.ROBOFLOW` and `sv.Color.WHITE`.
- `color_lookup` chooses what picks the palette color: the skeleton (`sv.ColorLookup.INDEX`), its class (`sv.ColorLookup.CLASS`, the default) or the joint (`sv.ColorLookup.KEYPOINT`, which uses the color of the `joint` point). `sv.ColorLookup.TRACK` raises `ValueError`.
- `radius` and `thickness` size the arc in pixels and must be positive; `text_scale`, `text_thickness` and `text_padding` size the label.

The annotator applies no confidence filter of its own. Hide unreliable joints through `visible` first, as in [Handle Missing Joints](#handle-missing-joints).

To draw the skeleton under the angles, annotate the image with the edge and vertex annotators first and pass the result to `JointAngleAnnotator`.

<!--phmdoctest-share-names-->

```python
palette = sv.ColorPalette.from_hex(["#E6194B", "#3CB44B", "#4363D8"])
per_person = sv.JointAngleAnnotator(
    angles=[knee],
    color=palette,
    color_lookup=sv.ColorLookup.INDEX,
    show_value=False,
)
all_people = per_person.annotate(np.zeros((200, 250, 3), dtype=np.uint8), key_points)

assert all_people.any()
```

## Frequently Asked Questions

### Why is the angle `NaN`?

One of the three joints is hidden, not finite, at `[0, 0]`, or an end point coincides with the middle joint. See [Handle Missing Joints](#handle-missing-joints).

### Which joint numbers does my model use?

The positions follow the model's own joint order, counted from zero. `JointAngle(name="left_knee", start=11, joint=13, end=15)` is for the COCO 17-joint order. Another layout, such as MediaPipe's, needs its own numbers.

### Does the order of `start` and `end` matter?

The angle is the same. Only the side of the arc drawn for a joint of exactly 180 degrees depends on the order.

### Can I get 3D joint angles?

No. The angles use `x` and `y` only; a third coordinate is ignored. See [Mind the Third Dimension](#mind-the-third-dimension).

### Why do the numbers show no degree sign?

With the OpenCV backend, the `°` sign needs OpenCV 5 or newer; below 5 the annotator draws the plain number. Without OpenCV installed, supervision's fallback backend draws the sign.

## Related

- Cookbook: [Keypoint Detection](../notebooks/keypoint-detection.ipynb), which includes a section on measuring joint angles
- API reference: [Joint angles](../keypoint/angles.md), [JointAngleAnnotator](../keypoint/annotators.md)
- Previous guide: [Draw Key Point Skeletons on Images](key_points.md)
