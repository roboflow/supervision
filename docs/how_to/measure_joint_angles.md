---
comments: true
title: Measure Joint Angles from Key Points
description: Understand how a joint angle is defined, when it is NaN, why it is a 2D image measurement, and how to measure it with JointAngle and sv.joint_angles and draw it with sv.JointAngleAnnotator.
date_modified: 2026-12-20
---

# Measure Joint Angles from Key Points

## Why it matters

A skeleton says where the joints are. Many questions are about how far a joint bends: how deep a squat goes, whether an arm is straight, whether a worker's back leans too far. Joint coordinates answer those only after some geometry, and the geometry has edge cases that are easy to get wrong: a missing joint, a limb that folds onto itself, an angle that reads the same from both sides.

A joint angle is the angle at one joint between the lines to the two joints beside it, such as the knee between the hip and the ankle. `sv.joint_angles` measures it for every skeleton in a [sv.KeyPoints][supervision.key_points.core.KeyPoints] in one vectorized call, and [sv.JointAngleAnnotator][supervision.key_points.annotators.JointAngleAnnotator] draws it on the image. Both need `supervision` `0.33.0` or newer.

![A joint angle between the rays from the joint to start and to end](../assets/joint-angle.svg){ align=center width="380" }

To load a `KeyPoints` from a model, see [Draw Key Point Skeletons on Images](key_points.md).

## Core principles

### A joint is three positions

[JointAngle][supervision.key_points.angles.JointAngle] names three joints by their position along the second axis of `key_points.xy`. `joint` is where the angle is measured, and `start` and `end` are the joints at the far ends of the two lines. Positions start at zero, unlike the one-based numbers of the skeleton edges. In the COCO 17-joint layout the left knee is hip (11), knee (13) and ankle (15). Another layout, such as MediaPipe's, needs its own numbers.

`JointAngle` is not exported as `sv.JointAngle`; import it from `supervision.key_points.angles`. It raises `TypeError` for a position that is not an integer and `ValueError` for a negative position or one that repeats. Swapping `start` and `end` does not change the measured angle. It only changes which side the arc is drawn on for a joint of exactly 180 degrees, where the two sides are equally short.

### The result is an array of degrees

[sv.joint_angles][supervision.key_points.angles.joint_angles] takes the `KeyPoints` and a list of `JointAngle` and returns degrees, one row per skeleton and one column per joint, in the order of the list. The value is the interior angle, between 0 and 180. A joint that bends through straight reads the same on either side, so 45 degrees can be a knee bent forward or backward. A joint number that does not exist in the skeleton raises `ValueError`, and an empty `KeyPoints` returns an array with no rows.

### Missing means NaN, never a guess

An angle is `NaN` when it cannot be measured. This happens when one of its three joints:

- is marked hidden in `key_points.visible`;
- has a coordinate that is `NaN` or infinite;
- sits at `[0, 0]`, which many models write for a joint they could not place;
- coincides with the middle joint when it is an end point, leaving no direction to measure.

The first three rules are the ones `as_detections()` uses to ignore joints. The last is specific to angles: `as_detections()` still keeps a joint that coincides with another. A comparison such as `angles < 90` is `False` for `NaN`, so it silently drops those rows. Check `np.isnan(angles)` first, and use `np.nanmean(angles, axis=0)` to average without them.

Confidence is not a rule. A joint the model is unsure about still gets an angle unless you hide it first through `visible`. A model places every joint somewhere, so an angle is a number even for a person whose leg is hidden behind another. Hide unsure joints before measuring, and the unreliable angles become `NaN`.

### The angle lives in the image plane

Angles use the `x` and `y` of each joint. A third coordinate in `xy`, such as depth, is accepted and ignored. The result is not the angle of the body in 3D: a forearm that points at the camera looks short in the image, and the elbow angle measured from it can differ a lot from the real one. Compare angles only between people seen from a similar viewpoint, and be careful with a camera looking along a limb.

## Application

A measuring pipeline has four steps: load a `KeyPoints`, hide the joints you do not trust, measure, and either draw or threshold the result. The first example measures three people whose knees are a right angle, a straight leg and a sharp bend:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv
from supervision.key_points.angles import JointAngle

xy = np.array(
    [
        [[100, 50], [100, 100], [150, 100]],
        [[0, 100], [100, 100], [200, 100]],
        [[200, 100], [100, 100], [150, 50]],
    ],
    dtype=np.float32,
)
key_points = sv.KeyPoints(xy=xy)
knee = JointAngle(name="knee", start=0, joint=1, end=2)

assert sv.joint_angles(key_points, [knee]).tolist() == [[90.0], [180.0], [45.0]]
```

Hiding a joint through `visible` turns its angle into `NaN`. A confidence rule goes here when the model gives per-joint scores, for example `key_points.keypoint_confidence > 0.3`; `keypoint_confidence` is `None` for a `KeyPoints` built without it, as in this example, and comparing it raises `TypeError`:

<!--phmdoctest-share-names-->

```python
visible = np.ones((3, 3), dtype=bool)
visible[0, 0] = False
trusted = sv.KeyPoints(xy=xy, visible=visible)

assert np.isnan(sv.joint_angles(trusted, [knee])[0, 0])
```

To draw, `sv.JointAngleAnnotator` takes the `JointAngle` list and the same `scene` and `key_points` as the other key point annotators. It draws an arc at every measurable joint with the value in whole degrees next to it. A joint whose angle is `NaN` is skipped, and a joint narrower than one degree gets no arc, only its label. The annotator applies no confidence filter of its own, so hide unreliable joints through `visible` first. To draw the skeleton under the angles, annotate with the edge and vertex annotators first and pass that image on.

Options: `show_value=False` draws the arc without the number; `radius` and `thickness` size the arc in pixels and must be positive; `text_scale`, `text_thickness` and `text_padding` size the label. `color` and `text_color` take one `sv.Color` or a `sv.ColorPalette`, with defaults `sv.Color.ROBOFLOW` and `sv.Color.WHITE`. `color_lookup` picks the palette color by skeleton (`sv.ColorLookup.INDEX`), class (`sv.ColorLookup.CLASS`, the default) or joint (`sv.ColorLookup.KEYPOINT`, which uses the `joint` point and needs `0.32.0` or newer). `sv.ColorLookup.TRACK` raises `ValueError`.

## Case study: judging a group photo

The Keypoint Detection cookbook measures angles on a photo of children on a tennis court, with YOLO26 pose and the four elbow and knee angles per person. The first result looks complete: every person has a number for every angle, even the children in the back row whose legs are hidden behind the front row. The numbers are not wrong in the code sense, since `joint_angles` reads positions and not confidence, but a position the model guessed gives an angle that means nothing.

The fix is the order of the steps. Marking joints with a confidence of 0.5 or lower as not visible turns 18 of the 48 angles into `NaN`. That is a missing value instead of a guess, and the remaining numbers can be trusted. The annotator then draws only the measurable joints. In the zoomed view, one boy bends his left elbow to 53 degrees and his right elbow to 126, while a girl has elbows at 158 and 178 degrees, almost straight.

The last lesson is about the camera. These are image-plane angles, so a limb pointing towards the camera can read as more bent or straighter than it is. The numbers describe how the pose looks in the photo. They are a good measure for people seen from the side, as in a squat filmed from the side, and a weak one for a camera looking along a limb.

## Pitfalls

- `NaN` rows vanish from comparisons. Check `np.isnan` before thresholding or averaging.
- Confidence is ignored. Hide unsure joints through `visible` before measuring or drawing.
- Joint positions are zero-based here and one-based in skeleton `edges`.
- The angle is 2D and unsigned: it cannot tell a forward bend from a backward one.
- A joint at `[0, 0]` is treated as missing, even if it is a real position.
- With the OpenCV backend the `°` sign in the label needs OpenCV 5 or newer; below 5 the annotator draws the plain number. Without OpenCV, the fallback backend draws the sign.

## Related

- Cookbook: [Keypoint Detection](../notebooks/keypoint-detection.ipynb), which includes a section on measuring joint angles
- API reference: [Joint angles](../keypoint/angles.md), [JointAngleAnnotator](../keypoint/annotators.md)
- Previous guide: [Draw Key Point Skeletons on Images](key_points.md)
