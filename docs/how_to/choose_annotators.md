---
comments: true
title: Choose the Right Annotator for Your Detections
description: Pick between sv.BoxAnnotator, sv.MaskAnnotator, sv.LabelAnnotator and the other annotators by what you want to show and what your sv.Detections holds, then compose them with sv.ColorLookup.
date_modified: 2026-12-21
---

# Choose the Right Annotator for Your Detections

## An analyst, a concourse camera and a screen full of numbers

Picture an analyst auditing footfall in a station concourse. The detector returns arrays, and nobody can read arrays, so the analyst needs marks on the picture: a box around each person, a label, maybe a path.

The first attempt looks fine on one frame and goes wrong on the next. Labels vanish, two people share a colour, one call draws nothing at all. This story walks through those surprises in turn. This is an illustration, not a measured result; the pictures are real output.

![Animated: a fill, a box and a label are drawn over one person in that order, and the later ones cover the earlier ones](../assets/learn/choose_annotators.svg){ align=center width="640" }

*Three annotators layered in the order that keeps the label readable.*

## First, choose by what the detections hold

The analyst's model returns boxes without masks. With only `xyxy`, use `sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)`. For paths, supply `tracker_id` and reuse `sv.TraceAnnotator(color_lookup=sv.ColorLookup.TRACK)` across frames.

**Check the colour lookup as well as the geometry.** Annotators that use the default `CLASS` lookup also need `class_id` to colour nonempty detections, even with a single colour.

### The annotator table

Most annotators are classes with an `annotate(scene, detections)` method. Two differ: `sv.ComparisonAnnotator` takes two `Detections` objects, and `sv.LabelMapAnnotator` takes a class-id map instead of `Detections`. Rows list the options that change the look the most; each class has more, see the [annotators reference](../detection/annotators.md).

| To show                                   | Annotator                                                                               | Reads from `Detections`                                                                       | Key options                                     |
| ----------------------------------------- | --------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| Boxes                                     | [sv.BoxAnnotator][supervision.annotators.core.BoxAnnotator]                             | `xyxy` and, by default, `class_id`                                                            | `thickness`, `color`, `color_lookup`            |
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
| Text labels                               | [sv.LabelAnnotator][supervision.annotators.core.LabelAnnotator]                         | `xyxy` for placement. Text uses `labels`, then `data["class_name"]`, `class_id` or row index  | `text_position`, `text_scale`, `smart_position` |
| Labels in any font or script              | [sv.RichLabelAnnotator][supervision.annotators.core.RichLabelAnnotator]                 | `xyxy` for placement. Text uses `labels`, then `data["class_name"]`, `class_id` or row index  | `font_path`, `font_size`                        |
| Icon images above objects                 | [sv.IconAnnotator][supervision.annotators.core.IconAnnotator]                           | `xyxy`; the image file comes from the `icon_path` argument                                    | `icon_resolution_wh`, `icon_position`           |
| Enlarged crops of objects                 | [sv.CropAnnotator][supervision.annotators.core.CropAnnotator]                           | `xyxy`, plus `class_id` for the default border colours                                        | `scale_factor`, `position`, `border_color`      |
| Confidence bars                           | [sv.PercentageBarAnnotator][supervision.annotators.core.PercentageBarAnnotator]         | `confidence`, or the `custom_values` argument                                                 | `width`, `height`, `position`                   |
| Dot markers                               | [sv.DotAnnotator][supervision.annotators.core.DotAnnotator]                             | `xyxy`                                                                                        | `radius`, `position`, `outline_thickness`       |
| Triangle markers                          | [sv.TriangleAnnotator][supervision.annotators.core.TriangleAnnotator]                   | `xyxy`                                                                                        | `base`, `height`, `position`                    |
| Paths over time                           | [sv.TraceAnnotator][supervision.annotators.core.TraceAnnotator]                         | `xyxy`, nonnegative `tracker_id` and, by default, `class_id`. Call once per frame             | `trace_length`, `smooth`, `position`            |
| Heat map of positions                     | [sv.HeatMapAnnotator][supervision.annotators.core.HeatMapAnnotator]                     | `xyxy`, one call per frame                                                                    | `radius`, `opacity`                             |
| Dim or tint the background                | [sv.BackgroundOverlayAnnotator][supervision.annotators.core.BackgroundOverlayAnnotator] | `xyxy`, or `mask` when present                                                                | `color`, `opacity`, `force_box`                 |
| Two result sets compared in one overlay   | [sv.ComparisonAnnotator][supervision.annotators.core.ComparisonAnnotator]               | two `Detections`; oriented boxes first, then `mask`, then `xyxy`                              | `color_1`, `color_2`, `color_overlap`           |
| A class-id map from semantic segmentation | [sv.LabelMapAnnotator][supervision.annotators.label_map.LabelMapAnnotator]              | none: it takes an `(H, W)` class-id array, not `Detections`                                   | `opacity`, `background_id`                      |

Every annotator in the table that takes a `color_lookup` option also reads `class_id` under its default `CLASS` lookup. Without `class_id`, pass `color_lookup=sv.ColorLookup.INDEX`.

## Then the labels vanished

The analyst stacks three annotators and the labels turn into smudges. A fill, a box and a label touch the same pixels around each person, and a later call paints over an earlier one. In the left panel the fill came last and dims the text; in the right panel it came first.

![Two crops of the same detections with a coloured fill, a box and a label, drawn in two orders: with the fill last the label text is dimmed, with the fill first it stays crisp](../assets/learn/choose_annotators-1.webp){ align=center width="900" }

*A real run: DETR ResNet-50 person detections (score above 0.5) on a crop of the `people-walking.jpg` sample asset, drawn with `sv.ColorAnnotator` (`opacity=0.8`), `sv.BoxAnnotator` and `sv.LabelAnnotator`.*

**Order decides what you see: later annotators draw over earlier ones, so put fills and masks first, outlines next and labels last.** Compose by passing each annotator the image the previous one returned.

Swapping two annotators that touch the same pixels can give a different image. The exact pixels of rendered label text depend on the OpenCV build and on the pure NumPy fallback backend, so compare shapes or booleans rather than pixel counts in tests.

## Then one call drew nothing

A second model returns no masks, and `sv.MaskAnnotator` returns the scene as it came, with no error. The same analyst then wonders why the first frame of the trace is empty. Three rules explain both:

- **Annotators draw in place and return the same object.** `annotate` draws on the `scene` you pass and returns that same object, not a copy, whatever the type: a NumPy array in gives a NumPy array out, a `PIL.Image.Image` in gives a `PIL.Image.Image` out. Pass `scene.copy()` when you need the original.
    - Some annotators copy part of the image while they draw, and a PIL image is converted and copied internally, but the object you get back is the one you passed in.
- **Check the mask and the anchor.** `sv.MaskAnnotator`, `sv.PolygonAnnotator` and `sv.HaloAnnotator` leave the scene unchanged when `Detections.mask` is `None`. A label positioned at `sv.Position.CENTER_OF_MASS` raises `ValueError` for nonempty detections without masks.
    - With empty detections, most annotators leave the image unchanged. `sv.BackgroundOverlayAnnotator` still paints the whole background and `sv.HeatMapAnnotator` redraws the heat it has accumulated.
- **Some annotators carry state.** `sv.TraceAnnotator` keeps the recent positions of each `tracker_id` between calls, so use one instance for the whole video and call it once per frame. The first call has one point per track and draws nothing. Detections with a negative `tracker_id` (pending tracks) are left out of the history.

## Then two people shared a colour

Boxes keyed by class paint every person the same, so the analyst cannot follow anyone from frame to frame. Most annotators with a `color` option take a `sv.ColorPalette`, and `color_lookup` decides which palette entry each detection gets. **The colour source is a separate decision from the annotator: switch it to the tracker id and each confirmed person keeps an entry.**

The exceptions are `sv.BackgroundOverlayAnnotator`, which takes one `sv.Color`, and `sv.LabelMapAnnotator`, which takes a palette and has no `color_lookup`. `sv.CropAnnotator` names the option `border_color_lookup`.

| Lookup                 | Palette entry comes from            | Choose it when                                                  |
| ---------------------- | ----------------------------------- | --------------------------------------------------------------- |
| `sv.ColorLookup.CLASS` | `class_id`, the default             | the colour should name the category                             |
| `sv.ColorLookup.TRACK` | `tracker_id`                        | an object must keep its colour across frames                    |
| `sv.ColorLookup.INDEX` | position in the `Detections` object | detections have no `class_id`, or you only need them told apart |

The snippet needs no model or image: two hand-made detections share `class_id` 0 but have `tracker_id` 4 and 9, so `CLASS` paints them alike and `TRACK` does not. Pixel values are BGR.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

scene = np.zeros((120, 160, 3), dtype=np.uint8)
xyxy = np.array([[10, 10, 60, 60], [80, 40, 140, 100]], dtype=float)
detections = sv.Detections(xyxy, class_id=np.array([0, 0]), tracker_id=np.array([4, 9]))
for lookup in (sv.ColorLookup.CLASS, sv.ColorLookup.TRACK):
    box = sv.BoxAnnotator(thickness=1, color_lookup=lookup)
    out = box.annotate(scene.copy(), detections)
    print(lookup.name, out[10, 10].tolist(), out[40, 80].tolist())
```

```
CLASS [251, 81, 163] [251, 81, 163]
TRACK [51, 182, 255] [64, 150, 27]
```

A box with `tracker_id` `-1` is drawn grey under `TRACK`, even when `color` is a single colour. Ids beyond the palette size wrap, so two people can share a colour. A lookup whose field is missing raises a `ValueError` that names the field, so a default `CLASS` lookup on detections without `class_id` fails until you set `INDEX` or `TRACK`. For colour construction and palettes, see [Choose Colors and Palettes](colors_and_palettes.md).

## Last, hide the surroundings instead

For a public report the analyst wants to blur the surroundings while keeping people sharp. [Detections.complement][supervision.detection.core.Detections.complement] returns a single mask covering the pixels outside the detections. With boxes alone, every pixel inside each rectangle stays sharp, including background details between a person's arms and body.

**Use accurate instance masks to follow silhouettes.** Apply `sv.BlurAnnotator` or `sv.PixelateAnnotator` to the complement with `use_mask=True` and an explicit `kernel_size` or `pixel_size`, respectively. Check the result for identifying details before publishing. Mask errors can leave sensitive areas exposed.

## What to keep

Each trap comes with the shortest fix that works today.

| Trap                                                                                   | Quick fix                                                                                                                             |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| A mask annotator on detections without masks is a silent no-op.                        | Test `detections.mask is None` first, and fall back to `sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)`, which needs only `xyxy`. |
| An annotator leaves the image unchanged.                                               | Check that `Detections` has the field it reads and is not empty.                                                                      |
| The default `CLASS` lookup raises `ValueError` on detections without `class_id`.       | Pass `color_lookup=sv.ColorLookup.INDEX`, or `TRACK` after a tracker ran.                                                             |
| Reusing the original array annotates the already annotated image.                      | Pass `scene.copy()`.                                                                                                                  |
| A new `sv.TraceAnnotator` per frame never builds a history and draws nothing.          | Create it once before the loop and call `annotate` once per frame.                                                                    |
| Under `TRACK`, boxes with ID `-1` are grey and other negative IDs get palette colours. | `sv.TraceAnnotator` skips all negative IDs. To match it, use `detections[detections.tracker_id >= 0]`.                                |
| `sv.BlurAnnotator(use_mask=True)` raises `ValueError` without a size.                  | Give one: `sv.BlurAnnotator(use_mask=True, kernel_size=25)`.                                                                          |
| Ids beyond the palette size repeat colours, so two people can share one.               | Use a longer palette, see [Choose Colors and Palettes](colors_and_palettes.md).                                                       |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- Warn when a mask annotator gets non-empty detections without `mask`
- Treat every negative `tracker_id` as a pending track when picking colours (also listed in `colors_and_palettes.md`)
- Let the default colour lookup fall back to `INDEX` when `class_id` is `None` (also listed in `vlm_output.md`)
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- [Annotators reference](../detection/annotators.md)
- [Quickstart notebook](../notebooks/quickstart.ipynb)
- [Annotate video with detections notebook](../notebooks/annotate-video-with-detections.ipynb)
- [Cookbooks](../cookbooks.md)
- [Choose Colors and Palettes](colors_and_palettes.md)
- [Draw Shapes and Resize Images](draw_and_image_utils.md)
- [Filter Detections](filter_detections.md)
- [sv.Detections][supervision.detection.core.Detections]
- [sv.ColorLookup][supervision.annotators.utils.ColorLookup]
