---
comments: true
title: Choose the Right Annotator for Your Detections
description: Pick between sv.BoxAnnotator, sv.MaskAnnotator, sv.LabelAnnotator and the other annotators by what you want to show and what your sv.Detections holds, then compose them with sv.ColorLookup.
date_modified: 2026-12-18
---

# Choose the Right Annotator for Your Detections

## Why It Matters

A detector returns numbers. People and downstream systems need to see them: a box around a car, a mask over a defect, a path behind a tracked person, a blurred face. supervision splits that last step into small annotator classes that each draw one kind of mark from a [sv.Detections][supervision.detection.core.Detections] object onto an image.

The split is useful because the choice of annotator is really a choice about data. A box annotator needs only `xyxy`, a mask annotator needs `mask`, a trace needs `tracker_id` and a history of earlier frames. If you pick by what your `Detections` holds and what the viewer should learn, the rest of the pipeline stays the same when you swap the model.

## Core Principles

### Pick by Output and Input

Most annotators are classes with an `annotate(scene, detections)` method. Two differ: `sv.ComparisonAnnotator` takes two `Detections` objects, and `sv.LabelMapAnnotator` takes a class-id map instead of `Detections`. Rows list the options that change the look the most; each class has more, see the [annotators reference](../detection/annotators.md).

| To show                                   | Annotator                                                                               | Reads from `Detections`                                                                       | Key options                                     |
| ----------------------------------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Boxes                                     | [sv.BoxAnnotator][supervision.annotators.core.BoxAnnotator]                             | `xyxy`                                                                                        | `thickness`, `color`, `color_lookup`            |
| Rounded boxes                             | [sv.RoundBoxAnnotator][supervision.annotators.core.RoundBoxAnnotator]                   | `xyxy`                                                                                        | `roundness` (above 0, at most 1)                |
| Corner brackets                           | [sv.BoxCornerAnnotator][supervision.annotators.core.BoxCornerAnnotator]                 | `xyxy`                                                                                        | `corner_length`, `thickness`                    |
| Rotated boxes                             | [sv.OrientedBoxAnnotator][supervision.annotators.core.OrientedBoxAnnotator]             | the oriented-box corners stored under `supervision.config.ORIENTED_BOX_COORDINATES` in `data` | `thickness`, `color`                            |
| Ellipse arcs under objects                | [sv.EllipseAnnotator][supervision.annotators.core.EllipseAnnotator]                     | `xyxy`                                                                                        | `start_angle`, `end_angle`                      |
| Circles around objects                    | [sv.CircleAnnotator][supervision.annotators.core.CircleAnnotator]                       | `xyxy`                                                                                        | `thickness`                                     |
| Masks filled with a colour                | [sv.MaskAnnotator][supervision.annotators.core.MaskAnnotator]                           | `mask`                                                                                        | `opacity`                                       |
| Mask outlines                             | [sv.PolygonAnnotator][supervision.annotators.core.PolygonAnnotator]                     | `mask`                                                                                        | `thickness`                                     |
| Glow around masks                         | [sv.HaloAnnotator][supervision.annotators.core.HaloAnnotator]                           | `mask`                                                                                        | `opacity`, `kernel_size`                        |
| Filled boxes                              | [sv.ColorAnnotator][supervision.annotators.core.ColorAnnotator]                         | `xyxy`                                                                                        | `opacity`                                       |
| Blurred objects                           | [sv.BlurAnnotator][supervision.annotators.core.BlurAnnotator]                           | `xyxy`, or `mask` with `use_mask=True`                                                        | `kernel_size`, `use_mask`                       |
| Pixelated objects                         | [sv.PixelateAnnotator][supervision.annotators.core.PixelateAnnotator]                   | `xyxy`, or `mask` with `use_mask=True`                                                        | `pixel_size`, `use_mask`                        |
| Text labels                               | [sv.LabelAnnotator][supervision.annotators.core.LabelAnnotator]                         | `xyxy`; the label text comes from the `labels` argument                                       | `text_position`, `text_scale`, `smart_position` |
| Labels in any font or script              | [sv.RichLabelAnnotator][supervision.annotators.core.RichLabelAnnotator]                 | `xyxy`; the label text comes from the `labels` argument                                       | `font_path`, `font_size`                        |
| Icon images above objects                 | [sv.IconAnnotator][supervision.annotators.core.IconAnnotator]                           | `xyxy`; the image file comes from the `icon_path` argument                                    | `icon_resolution_wh`, `icon_position`           |
| Enlarged crops of objects                 | [sv.CropAnnotator][supervision.annotators.core.CropAnnotator]                           | `xyxy`, plus `class_id` for the default border colours                                        | `scale_factor`, `position`, `border_color`      |
| Confidence bars                           | [sv.PercentageBarAnnotator][supervision.annotators.core.PercentageBarAnnotator]         | `confidence`, or the `custom_values` argument                                                 | `width`, `height`, `position`                   |
| Dot markers                               | [sv.DotAnnotator][supervision.annotators.core.DotAnnotator]                             | `xyxy`                                                                                        | `radius`, `position`, `outline_thickness`       |
| Triangle markers                          | [sv.TriangleAnnotator][supervision.annotators.core.TriangleAnnotator]                   | `xyxy`                                                                                        | `base`, `height`, `position`                    |
| Paths over time                           | [sv.TraceAnnotator][supervision.annotators.core.TraceAnnotator]                         | confirmed `tracker_id` (not `-1`), one call per frame                                         | `trace_length`, `smooth`, `position`            |
| Heat map of positions                     | [sv.HeatMapAnnotator][supervision.annotators.core.HeatMapAnnotator]                     | `xyxy`, one call per frame                                                                    | `radius`, `opacity`                             |
| Dim or tint the background                | [sv.BackgroundOverlayAnnotator][supervision.annotators.core.BackgroundOverlayAnnotator] | `xyxy`, or `mask` when present                                                                | `color`, `opacity`, `force_box`                 |
| Two result sets compared in one overlay   | [sv.ComparisonAnnotator][supervision.annotators.core.ComparisonAnnotator]               | two `Detections`; oriented boxes first, then `mask`, then `xyxy`                              | `color_1`, `color_2`, `color_overlap`           |
| A class-id map from semantic segmentation | [sv.LabelMapAnnotator][supervision.annotators.label_map.LabelMapAnnotator]              | none: it takes an `(H, W)` class-id array, not `Detections`                                   | `opacity`, `background_id`                      |

### What Is Guaranteed

- **Annotators draw in place and return the same object.** `annotate` draws on the `scene` you pass and returns that same object, not a copy. Some annotators copy part of the image while they draw, and a `PIL.Image.Image` is converted and copied internally, but the object you get back is the one you passed in. A NumPy array in gives a NumPy array out, a `PIL.Image.Image` in gives a `PIL.Image.Image` out. Pass `scene.copy()` when you need the original.
- **Annotators that need `mask` fail silently.** With `Detections.mask` set to `None` they return the scene unchanged and raise nothing. Check that your model returns masks before you pick one. Most annotators also leave the image as it was for empty `Detections`, but not all: `sv.BackgroundOverlayAnnotator` still paints the whole background and `sv.HeatMapAnnotator` redraws the heat it has accumulated.
- **Order decides what you see.** Later annotators draw over earlier ones, so put fills and masks first, outlines next and labels last. Where two annotators touch the same pixels, swapping them can give a different image, for example a fill drawn before or after a box.
- **Some annotators carry state.** `sv.TraceAnnotator` keeps the recent positions of each `tracker_id` between calls, so use one instance for the whole video and call it once per frame. The first call has one point per track and draws nothing. Detections with a negative `tracker_id` (pending tracks) are left out of the history.

### Colours Come from `ColorLookup`

Most annotators with a `color` option take a `sv.ColorPalette`, and `color_lookup` decides which palette entry each detection gets. The exceptions are `sv.BackgroundOverlayAnnotator`, which takes one `sv.Color`, and `sv.LabelMapAnnotator`, which takes a palette and has no `color_lookup`. `sv.CropAnnotator` names the option `border_color_lookup`.

| Lookup                 | Palette entry comes from            | Choose it when                                                  |
| ---------------------- | ----------------------------------- | --------------------------------------------------------------- |
| `sv.ColorLookup.CLASS` | `class_id`, the default             | the colour should name the category                             |
| `sv.ColorLookup.TRACK` | `tracker_id`                        | an object must keep its colour across frames                    |
| `sv.ColorLookup.INDEX` | position in the `Detections` object | detections have no `class_id`, or you only need them told apart |

A pending track with `tracker_id` `-1` is drawn grey under `TRACK`, even when `color` is a single colour. A lookup whose field is missing raises a `ValueError` that names the field, so a default `CLASS` lookup on detections without `class_id` fails until you set `INDEX` or `TRACK`. For colour construction and palettes, see [Choose Colors and Palettes](colors_and_palettes.md).

## Application

A common pipeline stacks three annotators: a mask or a filled region first, a box next, a label last. The labels are text you build from other fields, for example the class name and confidence, and pass as the `labels` argument. The snippets below need no model or image file; they draw on a black image with two hand-made detections and print facts instead of showing pictures. Replace `scene` and `detections` with your own to try the same calls on real data.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

scene = np.zeros((120, 160, 3), dtype=np.uint8)
mask = np.zeros((2, 120, 160), dtype=bool)
mask[0, 10:60, 10:60] = True
mask[1, 40:100, 80:140] = True
detections = sv.Detections(
    xyxy=np.array([[10, 10, 60, 60], [80, 40, 140, 100]], dtype=float),
    mask=mask,
    class_id=np.array([0, 0]),
    tracker_id=np.array([4, 9]),
)
```

Compose by passing each annotator the image the previous one returned. Because every call draws in place, `result` is the very object you handed in:

<!--phmdoctest-share-names-->

```python
target = scene.copy()
result = sv.MaskAnnotator().annotate(target, detections)
result = sv.BoxAnnotator().annotate(result, detections)
before_labels = result.copy()
result = sv.LabelAnnotator().annotate(result, detections, labels=["car", "car"])
print(result is target, "LabelAnnotator", bool((result != before_labels).any()))
```

```
True LabelAnnotator True
```

The label step prints only whether it changed anything compared with a snapshot taken just before it, because the exact pixels of rendered text depend on the OpenCV build and on the pure NumPy fallback backend.

To follow objects over time, switch the colour source to the tracker id. Both detections below share `class_id` 0 but have `tracker_id` 4 and 9, so `CLASS` paints them alike and `TRACK` does not. The pixel values are BGR:

<!--phmdoctest-share-names-->

```python
for lookup in (sv.ColorLookup.CLASS, sv.ColorLookup.TRACK):
    box = sv.BoxAnnotator(thickness=1, color_lookup=lookup)
    out = box.annotate(scene.copy(), detections)
    print(lookup.name, out[10, 10].tolist(), out[40, 80].tolist())
```

```
CLASS [251, 81, 163] [251, 81, 163]
TRACK [51, 182, 255] [64, 150, 27]
```

The same pipeline can act on the background instead of the objects. [Detections.complement][supervision.detection.core.Detections.complement] returns one detection covering every pixel the others do not. Annotate it to blur, pixelate or tint the negative space; `sv.BlurAnnotator` and `sv.PixelateAnnotator` need `use_mask=True` for that, and with it an explicit `kernel_size` or `pixel_size`, otherwise they raise `ValueError`. The objects themselves stay untouched.

## Case Study: A Traffic Camera Review

Take a team that reviews footage from a roadside camera. The first pass uses `sv.BoxAnnotator` and `sv.LabelAnnotator`: they need only `xyxy` and, for per-class colours, `class_id`, so they work with any detector. Reviewers can read the labels but cannot tell two cars of the same class apart from one frame to the next, because the colour follows the class.

The fix is a tracker and one argument. Once `Detections` carries `tracker_id`, passing `color_lookup=sv.ColorLookup.TRACK` to the box annotator gives each confirmed vehicle a palette entry tied to its id for as long as it is tracked (ids beyond the palette size wrap, so two vehicles can share a colour), and a `sv.TraceAnnotator` instance, created once and called once per frame, draws where each vehicle has been. Vehicles whose track is still pending show up grey, which is a useful cue that the tracker has not committed yet.

Two traps are worth planning for. If a model returns no masks, a mask annotator quietly draws nothing, so check that `detections.mask` is not `None` before choosing one. If the footage must be shown publicly, annotate `detections.complement(...)` with a blur annotator in mask mode (with an explicit `kernel_size`) to hide the surroundings while keeping vehicles sharp.

## Pitfalls

- A mask annotator on detections without masks is a silent no-op, not an error. If an annotator leaves the image unchanged, check that `Detections` has the field it reads, and that the detections are not empty.
- A lookup with a missing field raises `ValueError` naming the field, for example that `Detections` do not have `tracker_id` and a tracker's `update(...)` must run before annotating. The default `CLASS` lookup fails on detections without `class_id`.
- Reusing the original array for a second annotation pass annotates the already annotated image. Copy it first.
- A new `sv.TraceAnnotator` per frame never builds a history and draws nothing.

## Related

- [Annotators reference](../detection/annotators.md)
- [Quickstart notebook](../notebooks/quickstart.ipynb)
- [Annotate video with detections notebook](../notebooks/annotate-video-with-detections.ipynb)
- [Cookbooks](../cookbooks.md)
- [Choose Colors and Palettes](colors_and_palettes.md)
- [sv.Detections][supervision.detection.core.Detections]
- [sv.ColorLookup][supervision.annotators.utils.ColorLookup]
