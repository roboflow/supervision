---
comments: true
title: Measure Joint Angles from Key Points
description: Understand how a joint angle is defined, when it is NaN, why it is a 2D image measurement, and how to measure it with JointAngle and sv.joint_angles and draw it with sv.JointAngleAnnotator.
date_modified: 2026-12-21
---

# Measure Joint Angles from Key Points

A movement coach reviews photos of her athletes in a side lunge. The question is simple: how deep is the front knee, and is the arm really straight? She has a skeleton for every photo, but a skeleton is only a set of points. Answering needs the angle at a joint, and her first numbers look fine until one photo gives nothing at all.

A joint angle is the angle at one joint between the lines to the two joints beside it, such as the knee between the hip and the ankle. `sv.joint_angles` measures it for every skeleton in a [sv.KeyPoints][supervision.key_points.core.KeyPoints] in one vectorized call, and [sv.JointAngleAnnotator][supervision.key_points.annotators.JointAngleAnnotator] draws it on the image. Both need `supervision` `v0.33.0` or newer. To load a `KeyPoints` from a model, see [Draw Key Point Skeletons on Images](key_points.md).

![An animated knee: a thigh and a shin, with an arc and a number showing the angle falling from 180 to 45 degrees and rising again](../assets/learn/measure_joint_angles.svg){ align=center width="640" }

_The angle at the joint, between the lines to the start and end joints, sweeping from straight (180) to sharply bent (45)._

## Three joints make an angle

The coach starts with a single leg. [JointAngle][supervision.key_points.angles.JointAngle] names three joints by their position along the second axis of `key_points.xy`:

- `joint` is where the angle is measured;
- `start` and `end` are the joints at the far ends of the two lines.

Positions start at zero, unlike the one-based numbers of the skeleton edges. In the COCO 17-joint layout the left knee is hip (11), knee (13) and ankle (15). Another layout, such as MediaPipe's, needs its own numbers.

![A joint angle between the rays from the joint to start and to end](../assets/joint-angle.svg){ align=center width="380" }

`JointAngle` is not exported as `sv.JointAngle`; import it from `supervision.key_points.angles`.

- A position that is not an integer raises `TypeError`.
- A negative position, or one that repeats, raises `ValueError`.
- Swapping `start` and `end` does not change the measured angle. It only changes which side the arc is drawn on for a joint of exactly 180 degrees, where the two sides are equally short.

**An angle is three positions: the joint, and one joint on each side of it.**

[sv.joint_angles][supervision.key_points.angles.joint_angles] takes the `KeyPoints` and a list of `JointAngle`. It returns degrees:

- one row per skeleton and one column per joint, in the order of the list;
- the interior angle, between 0 and 180, so a joint that bends through straight reads the same on either side: 45 degrees can be a knee bent forward or backward;
- an array with no rows for an empty `KeyPoints`.

It raises `ValueError` for a joint number that does not exist in the skeleton.

The first example measures three people whose knees are a right angle, a straight leg and a sharp bend:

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

## The photo that returned nothing

On her real photo the coach adds the two elbows and the two knees, draws the result and reads it: 134 degrees at the bent front knee, 176 at the straight back leg, and 155 and 172 at the elbows of the arms reaching up and down.

![A woman in a side lunge with arcs and numbers drawn at both elbows and both knees](../assets/learn/measure_joint_angles-1.webp){ align=center width="500" }

_`sv.JointAngleAnnotator` on the skeleton from the previous guide, with the two elbows and the two knees. Photo by Senior Airman Danielle McBride, public domain, via Wikimedia Commons._

Then she runs a photo of a group class. One person has a leg hidden behind another, and the result for that person is `NaN`. An angle is `NaN` when it cannot be measured, and that happens when one of its three joints:

- is marked hidden in `key_points.visible`;
- has a coordinate that is `NaN` or infinite;
- sits at `[0, 0]`, which many models write for a joint they could not place;
- coincides with the middle joint when it is an end point, leaving no direction to measure.

The first three rules are the ones `as_detections()` uses to ignore joints. The last is specific to angles: `as_detections()` still keeps a joint that coincides with another. **A missing joint gives `NaN`, never a guess.** A comparison such as `angles < 90` is `False` for `NaN`, so it silently drops those rows. Check `np.isnan(angles)` first, and use `np.nanmean(angles, axis=0)` to average without them.

Hiding a joint through `visible` turns its angle into `NaN`. A confidence rule goes there when the model gives per-joint scores, for example `key_points.keypoint_confidence > 0.5`, combined with `&` into any `visible` mask that already exists; `keypoint_confidence` is `None` for a `KeyPoints` built without it, as in the example above, and comparing it raises `TypeError`:

<!--phmdoctest-share-names-->

```python
visible = np.ones((3, 3), dtype=bool)
visible[0, 0] = False
trusted = sv.KeyPoints(xy=xy, visible=visible)

assert np.isnan(sv.joint_angles(trusted, [knee])[0, 0])
```

## Trust the number only as far as the joints

Confidence is not a rule. A joint the model is unsure about still gets an angle unless you hide it first. A model places every joint somewhere, so an angle is a number even for a person whose leg is hidden behind another.

The cookbook measures angles on a photo of children on a tennis court, with YOLO26 pose and four elbow and knee angles per person:

- The first result has a number for every angle, even for the children in the back row.
- Marking joints with a confidence of 0.5 or lower as not visible turns 18 of the 48 angles into `NaN`: a missing value instead of a guess, and the remaining numbers can be trusted.

The same step on the group-class photo changes the picture for the two people in front. With joints under 0.5 hidden, only 3 of the 8 requested angles survive for them (two elbows of one person at 170 and 153 degrees, one elbow of the other at 168), and the annotator draws only those.

![Two people in profile with elbow angles drawn only where the joints are visible](../assets/learn/measure_joint_angles-2.webp){ align=center width="300" }

_The two front people of a group class. The four knees and one elbow are `NaN` and skipped. Photo by Staff Sgt. Alex Montes, public domain, via Wikimedia Commons._

The annotator skips a joint whose angle is `NaN`, and a joint narrower than one degree gets no arc, only its label. It applies no confidence filter of its own. To draw the skeleton under the angles, annotate with the edge and vertex annotators first and pass that image on.

Options:

- `show_value=False` draws the arc without the number.
- `radius` and `thickness` size the arc in pixels and must be positive.
- `text_scale`, `text_thickness` and `text_padding` size the label.
- `color` and `text_color` take one `sv.Color` or a `sv.ColorPalette`, with defaults `sv.Color.ROBOFLOW` and `sv.Color.WHITE`.
- `color_lookup` picks the palette color by skeleton (`sv.ColorLookup.INDEX`), class (`sv.ColorLookup.CLASS`, the default) or joint (`sv.ColorLookup.KEYPOINT`, which uses the `joint` point and needs `v0.32.0` or newer). `sv.ColorLookup.TRACK` raises `ValueError`.

## What the camera hides

The last lesson is about the viewpoint. Angles use the `x` and `y` of each joint. A third coordinate in `xy`, such as depth, is accepted and ignored.

!!! warning

    The result is not the angle of the body in 3D. A forearm that points at the camera looks short in the image, and the elbow angle measured from it can differ a lot from the real one.

![Two drawings of one arm: seen square on the elbow reads 135 degrees, and after the camera swings around it reads 109 degrees](../assets/learn/measure_joint_angles-projection.svg){ align=center width="640" }

_An illustration, not a model result: one arm bent to 135 degrees, drawn square on and with the camera swung 70 degrees around a vertical axis, ignoring perspective._

In the tennis-court photo one boy bends his left elbow to 53 degrees and his right elbow to 126, while a girl has elbows at 158 and 178 degrees, almost straight. The numbers describe how the pose looks in the photo:

- They are a good measure for people seen from the side, as in a squat filmed from the side.
- They are a weak one for a camera looking along a limb.
- Compare angles only between people seen from a similar viewpoint.

## What to keep

| Trap                                                                                      | Quick fix                                                                                                                                                                                   |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `NaN` rows vanish from comparisons such as `angles < 90`.                                 | Test `np.isnan(angles)` first, and average with `np.nanmean(angles, axis=0)`.                                                                                                               |
| Confidence is ignored, so a guessed joint gives a plausible angle.                        | Hide unsure joints first, when scores exist: `key_points.visible = key_points.keypoint_confidence > 0.5`, combined with `&` into an existing `visible` (full form in the key points guide). |
| Joint positions are zero-based here and one-based in skeleton `edges`.                    | Add one to a `JointAngle` position to get its `edges` number.                                                                                                                               |
| The angle is 2D and unsigned: it cannot tell a forward bend from a backward one.          | No code fix. Film at right angles to the plane the limb moves in, so the direction is known from the view.                                                                                  |
| A joint at `[0, 0]` is treated as missing, even if it is a real position.                 | No switch exists. The origin is reserved for "not found".                                                                                                                                   |
| With the OpenCV backend the `°` sign needs OpenCV 5 or newer; below 5 the label is plain. | Nothing to fix: the number is the same. Without OpenCV the fallback backend draws the sign.                                                                                                 |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- A way to ignore low-confidence joints in angles, box conversion and annotators (also listed in `key_points.md`)
- An opt-in signed joint angle
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- Cookbook: [Keypoint Detection](../notebooks/keypoint-detection.ipynb), which includes a section on measuring joint angles
- API reference: [Joint angles](../keypoint/angles.md), [JointAngleAnnotator](../keypoint/annotators.md)
- Previous guide: [Draw Key Point Skeletons on Images](key_points.md)
- Other guides: [Count Line Crossings](count_line_crossings.md), [Choose Annotators](choose_annotators.md)
