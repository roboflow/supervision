---
comments: true
title: Choose the Right Annotator for Your Detections
description: Pick between sv.BoxAnnotator, sv.MaskAnnotator, sv.LabelAnnotator and the other annotators by what you want to show and what your sv.Detections holds, then compose them with sv.ColorLookup.
date_modified: 2026-12-18
---

# Choose the Right Annotator for Your Detections

Every supervision annotator draws one kind of mark from a [sv.Detections][supervision.detection.core.Detections] object onto an image. Which one you can use depends on what your `Detections` holds: a box annotator needs only `xyxy`, a mask annotator needs `mask`, a trace needs `tracker_id`. This guide maps what you want to show to the annotator class, lists what it reads from `Detections` and its main constructor options, and shows how to stack several annotators on one image.

## Pick an Annotator

Most annotators are classes with an `annotate(scene, detections)` method. Two differ: `sv.ComparisonAnnotator` takes two `Detections` objects, and `sv.LabelMapAnnotator` takes a class-id map instead of `Detections`. Rows below list the options that change the look the most; each class has more, see the [annotators reference](../detection/annotators.md).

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

Two more notes on the table:

- Annotators that need `mask` return the scene unchanged, with no error, when `Detections.mask` is `None`. Check that your model returns masks before you pick one.
- Annotators that take `color_lookup` read `class_id` by default. Without it they raise a `ValueError` until you set `color_lookup` to `sv.ColorLookup.INDEX` or `sv.ColorLookup.TRACK`. `sv.CropAnnotator` names it `border_color_lookup`.

## Set Up a Test Scene

The examples below need no model or image file. They draw on a seeded random image with two hand-made detections and print the output shape and how many pixels changed instead of showing pictures. Replace `scene` with your image and `detections` with your model output to try the same calls on real data.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

rng = np.random.default_rng(0)
scene = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

mask = np.zeros((2, 120, 160), dtype=bool)
mask[0, 10:60, 10:60] = True
mask[1, 40:100, 80:140] = True

detections = sv.Detections(
    xyxy=np.array([[10, 10, 60, 60], [80, 40, 140, 100]], dtype=float),
    mask=mask,
    confidence=np.array([0.9, 0.5]),
    class_id=np.array([0, 0]),
    tracker_id=np.array([4, 9]),
)


def changed_pixels(before, after):
    """Count the pixels that differ between two images."""
    return int((before != after).any(axis=2).sum())


print(scene.shape, len(detections))
```

```
(120, 160, 3) 2
```

## Compose Several Annotators

Call the annotators one after another and pass each one the image the previous one returned. Later annotators draw over earlier ones, so put fills and masks first, outlines next and labels last.

<!--phmdoctest-share-names-->

```python
annotated = scene.copy()
for annotator in (sv.MaskAnnotator(), sv.BoxAnnotator()):
    annotated = annotator.annotate(annotated, detections)
    print(type(annotator).__name__, changed_pixels(scene, annotated))

before_labels = annotated.copy()
annotated = sv.LabelAnnotator().annotate(
    annotated, detections, labels=["car 0.90", "car 0.50"]
)
print("LabelAnnotator", changed_pixels(before_labels, annotated) > 0)
```

```
MaskAnnotator 6100
BoxAnnotator 6770
LabelAnnotator True
```

The changed-pixel count grows from the mask to the box, so each annotator drew on the image the previous one returned. The label step prints only whether it changed anything, because the exact pixels of rendered text depend on the OpenCV build and on the pure NumPy fallback backend. Order matters wherever two annotators touch the same pixels. A black `ColorAnnotator` fill drawn before a box and after it gives different images:

<!--phmdoctest-share-names-->

```python
fill = sv.ColorAnnotator(color=sv.Color.BLACK)
box = sv.BoxAnnotator()

fill_after_box = fill.annotate(box.annotate(scene.copy(), detections), detections)
box_after_fill = box.annotate(fill.annotate(scene.copy(), detections), detections)
print(np.array_equal(fill_after_box, box_after_fill))
```

```
False
```

## Choose Colors with `ColorLookup`

Most annotators with a `color` option take a `sv.ColorPalette`, and `color_lookup` decides which palette entry each detection gets. The exceptions are `sv.BackgroundOverlayAnnotator`, which takes one `sv.Color`, and `sv.LabelMapAnnotator`, which takes a palette and has no `color_lookup`:

- `sv.ColorLookup.INDEX`: the position of the detection in the `Detections` object.
- `sv.ColorLookup.CLASS`: its `class_id`. This is the default.
- `sv.ColorLookup.TRACK`: its `tracker_id`. Use it so an object keeps its colour across frames. A pending track with `tracker_id` `-1` is drawn grey, even when `color` is a single colour.

The two detections below share `class_id` 0 but have `tracker_id` 4 and 9. The code prints the colour of one pixel on each box outline, then the palette entries it should come from.

<!--phmdoctest-share-names-->

```python
for lookup in (sv.ColorLookup.INDEX, sv.ColorLookup.CLASS, sv.ColorLookup.TRACK):
    annotator = sv.BoxAnnotator(thickness=1, color_lookup=lookup)
    out = annotator.annotate(scene.copy(), detections)
    print(lookup.name, out[10, 10].tolist(), out[40, 80].tolist())

palette = sv.ColorPalette.DEFAULT
print([palette.by_idx(i).as_bgr() for i in (0, 1, 4, 9)])
```

```
INDEX [251, 81, 163] [64, 64, 255]
CLASS [251, 81, 163] [251, 81, 163]
TRACK [51, 182, 255] [64, 150, 27]
[(251, 81, 163), (64, 64, 255), (51, 182, 255), (64, 150, 27)]
```

`INDEX` gives palette entries 0 and 1, `CLASS` gives entry 0 to both boxes, and `TRACK` gives entries 4 and 9. Pixel values are in BGR order. A lookup whose field is missing raises an error that names the field:

<!--phmdoctest-share-names-->

```python
no_tracker = sv.Detections(xyxy=detections.xyxy)
try:
    sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK).annotate(
        scene.copy(), no_tracker
    )
except ValueError as error:
    print(error)
```

```
Could not resolve color by track because Detections do not have tracker_id. Did you run a tracker's update(...) method (e.g. ByteTrackTracker) before annotating?
```

## Annotators Draw in Place

An annotator draws on the `scene` you pass in and returns that same object. Some annotators copy part of the image while they draw, and a `PIL.Image.Image` is converted and copied internally, but the object you get back is the one you passed in. Pass `scene.copy()` when you need to keep the original:

<!--phmdoctest-share-names-->

```python
target = scene.copy()
result = sv.BoxAnnotator().annotate(target, detections)
print(result is target, changed_pixels(scene, target))

snapshot = scene.copy()
kept = sv.BoxAnnotator().annotate(scene.copy(), detections)
print(changed_pixels(snapshot, scene), changed_pixels(snapshot, kept) > 0)
```

```
True 1312
0 True
```

`annotate` returns the same type it receives: a NumPy array in, a NumPy array out, a `PIL.Image.Image` in, a `PIL.Image.Image` out.

## Mask-Based Annotators Need Masks

`sv.MaskAnnotator` on detections without masks changes nothing and raises nothing:

<!--phmdoctest-share-names-->

```python
boxes_only = sv.Detections(xyxy=detections.xyxy, class_id=detections.class_id)
out = sv.MaskAnnotator().annotate(scene.copy(), boxes_only)
print(changed_pixels(scene, out))
```

```
0
```

## Act on the Background

[Detections.complement][supervision.detection.core.Detections.complement] returns one detection that covers every pixel the others do not. Annotate it to blur, pixelate or tint the negative space (`sv.MaskAnnotator` tints it). `sv.BlurAnnotator` and `sv.PixelateAnnotator` need `use_mask=True` and an explicit size for that; the objects themselves stay untouched:

<!--phmdoctest-share-names-->

```python
outside = detections.complement(resolution_wh=(160, 120))
blur = sv.BlurAnnotator(kernel_size=9, use_mask=True)
blurred = blur.annotate(scene.copy(), outside)

inside = detections.mask.any(axis=0)
print(
    len(outside),
    changed_pixels(scene, blurred),
    bool((blurred[inside] == scene[inside]).all()),
)
```

```
1 13100 True
```

## Draw Tracks Over Frames

`sv.TraceAnnotator` keeps the recent positions of each `tracker_id` between calls, so use one instance for the whole video and call it once per frame. Detections with a negative `tracker_id` (pending tracks) are left out of the history. The first call has a single point per track and draws nothing:

<!--phmdoctest-share-names-->

```python
trace = sv.TraceAnnotator(trace_length=5, color_lookup=sv.ColorLookup.TRACK)

for step in range(4):
    moved = sv.Detections(
        xyxy=detections.xyxy + 3 * step, tracker_id=detections.tracker_id
    )
    frame = trace.annotate(scene.copy(), moved)
    print(step, changed_pixels(scene, frame))
```

```
0 0
1 44
2 74
3 104
```

## Frequently Asked Questions

### Which annotator should I use for a first look at model output?

Start with [sv.BoxAnnotator][supervision.annotators.core.BoxAnnotator] and [sv.LabelAnnotator][supervision.annotators.core.LabelAnnotator]. They need only `xyxy` and, for colours by class, `class_id`.

### Why does `annotate` leave my image unchanged?

Check that `Detections` has the field the annotator reads, mainly `mask` for `MaskAnnotator`, `PolygonAnnotator` and `HaloAnnotator`. Without it they return the scene as it was. Also check that the detections are not empty.

### Why did my original image change?

Annotators draw in place. Pass `scene.copy()` to keep the original.

### How do I give the same object the same colour in every frame?

Run a tracker so `Detections` has `tracker_id`, then pass `color_lookup=sv.ColorLookup.TRACK` to the annotators. Confirmed tracks keep their colour; a pending track (`tracker_id` `-1`) is drawn grey until the tracker confirms it.

## Related

- [Annotators reference](../detection/annotators.md)
- [Quickstart notebook](../notebooks/quickstart.ipynb)
- [Annotate video with detections notebook](../notebooks/annotate-video-with-detections.ipynb)
- [Cookbooks](../cookbooks.md)
- [sv.Detections][supervision.detection.core.Detections]
- [sv.ColorLookup][supervision.annotators.utils.ColorLookup]
