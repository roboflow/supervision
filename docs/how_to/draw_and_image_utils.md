---
comments: true
title: Draw Shapes and Resize Images with Supervision
description: Draw lines, rectangles, polygons, text and overlays on a frame with sv.draw_line, sv.draw_filled_rectangle and sv.draw_filled_polygon, then resize, letterbox, crop, tint and grayscale NumPy or PIL images with sv.resize_image, sv.letterbox_image and sv.crop_image.
date_modified: 2026-12-21
---

# Draw Shapes and Resize Images with Supervision

## A square model, a wide camera and boxes in the wrong place

Imagine an engineer who feeds a 1920 by 1080 camera frame to a model that wants 640 by 640. Stretching the frame distorts people, so the engineer pads it instead.

The detections come back, are drawn on the original frame, and sit well above and to the left of the people. The boxes are right, but they live in the padded image. This is an illustration, not a measured result; the numbers below come from a real run.

![Animated: a wide frame shrinks into a square model input with grey bars above and below, and the detected box is mapped back to the original frame](../assets/learn/draw_and_image_utils.svg){ align=center width="640" }

*A letterbox resizes to fit and pads the rest; the way back is the same arithmetic reversed.*

Annotators draw what a model found. Two other jobs sit next to them. Sometimes you need a mark no annotator draws: a region border, a legend box, a watermark. Sometimes the frame itself must change before a model sees it or before you save it. supervision covers both with drawing primitives and image helpers that work on plain images, with no [sv.Detections][supervision.detection.core.Detections] needed.

## Fit the frame to the model

The image helpers accept a NumPy BGR array or a `PIL.Image.Image` and **return the same type they receive**; convert explicitly with `sv.pillow_to_cv2` and `sv.cv2_to_pillow` when you need the other one. Sizes are `(width, height)`; a NumPy shape is `(height, width, channels)`. [sv.get_image_resolution_wh][supervision.image.ops.get_image_resolution_wh] returns `(width, height)` for both types, so you do not need to remember the order of `shape`.

| Helper                                                      | What it does                                                             | Choose it when                                        |
| ----------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| [sv.resize_image][supervision.image.ops.resize_image]       | Stretches to the target size; `keep_aspect_ratio=True` fits inside it    | the model accepts any size, or a smaller side is fine |
| [sv.scale_image][supervision.image.ops.scale_image]         | Multiplies both sides by a factor; zero or below raises `ValueError`     | you think in factors, not pixels                      |
| [sv.letterbox_image][supervision.image.ops.letterbox_image] | Resizes to fit and pads the rest, black by default (`color=` changes it) | a model needs a fixed, for example square, input      |
| [sv.crop_image][supervision.image.ops.crop_image]           | Cuts `(x_min, y_min, x_max, y_max)`, the same order as `Detections.xyxy` | you need a region, such as one detection              |
| [sv.grayscale_image][supervision.image.ops.grayscale_image] | Keeps three channels with equal values                                   | you want colour annotations on a neutral background   |
| [sv.tint_image][supervision.image.ops.tint_image]           | Blends a solid colour over the image at `opacity`; input stays unchanged | you want to dim or highlight a frame                  |

`sv.letterbox_image` keeps the aspect ratio and pads the rest, and `color=sv.Color.GREY` chooses a neutral grey if black confuses the model. A 1920 by 1080 frame letterboxed to 640 by 640 is scaled by 1/3 to 640 by 360 and gets 140 rows of padding above and 140 below.

If the model returns boxes in padded image coordinates, **subtract the left and top padding, then divide each axis by its actual scale**. Use the integer dimensions that `sv.resize_image(..., keep_aspect_ratio=True)` produces before padding. Any odd pixel of padding goes on the right or bottom.

For example, fitting a 320×240 frame into 160×80 gives 106×80 pixels with 27 pixels of padding on each side. The horizontal scale is `106 / 320`, the vertical scale is `80 / 240`. Using the vertical scale for both would restore a width of 318 pixels.

```pycon
>>> import numpy as np
>>> import supervision as sv
>>> frame = np.zeros((240, 320, 3), dtype=np.uint8)
>>> target = (160, 80)
>>> fitted = sv.resize_image(frame, target, keep_aspect_ratio=True)
>>> size = np.array(sv.get_image_resolution_wh(fitted))
>>> padding = (target - size) // 2
>>> sx, sy = size / sv.get_image_resolution_wh(frame)
>>> box = np.array([[27, 0, 133, 80]])  # full frame in padded coordinates
>>> restored = sv.move_boxes(box, -padding) / [sx, sy, sx, sy]
>>> restored.tolist()
[[0.0, 0.0, 320.0, 240.0]]

```

`sv.resize_image(..., keep_aspect_ratio=True)` and `sv.letterbox_image` raise `ValueError` (`Resize dimensions must be positive`) when the source image has zero width or height. Earlier releases raised `ZeroDivisionError` or `cv2.error`, so code that catches those exceptions around these calls must catch `ValueError`.

![Left: a grey-padded square model input with red person boxes. Right: the original wide frame with the same boxes mapped back onto the people](../assets/learn/draw_and_image_utils-1.webp){ align=center width="900" }

*A real run: DETR ResNet-50 person detections (score above 0.5) on the `people-walking.jpg` sample asset letterboxed to 640 by 640 with `color=sv.Color.GREY`, then mapped back using that frame's fitted dimensions and padding.*

## Draw the extras, on a copy

For a review video the same pipeline needs a watermark and a legend. Each drawing primitive takes the scene first, then the shape, then a [sv.Color][supervision.draw.color.Color]. Points and rectangles use [sv.Point][supervision.geometry.core.Point] and [sv.Rect][supervision.geometry.core.Rect], and polygons are an `(N, 2)` integer array.

**A primitive draws on the scene you pass in and returns that same array, not a copy**, so a surprise follows: the stored original frame changes. Call the primitive on `scene.copy()` to keep it.

- `draw_line`, `draw_rectangle` and `draw_polygon` draw outlines, so the inside stays untouched. `draw_filled_rectangle` and `draw_filled_polygon` fill the shape.
- `opacity` on the filled shapes blends with what is below. Blue at `0.5` over black gives `128`; over a gray scene of `100` it gives `(178, 50, 50)`. A half-opaque panel makes a legend that does not hide the scene.
- `draw_text(scene, text, text_anchor, ...)` writes text at a `sv.Point`; give it `background_color` to draw a box behind it. `draw_image(scene, image, opacity, rect)` pastes an array or an image file into a `sv.Rect` at the given opacity.
- `sv.calculate_optimal_text_scale(resolution_wh)` and `sv.calculate_optimal_line_thickness(resolution_wh)` return recommended sizes for a resolution, so the same code reads correctly at 320 by 240 and at 1920 by 1080.
    - Annotators do not apply them on their own, since `sv.LabelAnnotator` defaults to a text scale of `0.5` and `sv.BoxAnnotator` to a thickness of `2`, so pass them in explicitly.
    - For `(1920, 1080)` they are a text scale of `1.08` and thickness `4`, and for `(320, 240)`, `0.24` and `2`.

The scene is a BGR array, so a pixel prints as blue, green, red. This snippet draws a line, an outlined rectangle and a half-opaque filled rectangle on a black scene, then reads pixels to show where each landed:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

scene = np.zeros((100, 200, 3), dtype=np.uint8)
line = sv.draw_line(
    scene, sv.Point(0, 50), sv.Point(199, 50), sv.Color.RED, thickness=2
)
sv.draw_rectangle(scene, sv.Rect(x=20, y=20, width=60, height=40), sv.Color.GREEN)
blue = sv.Rect(x=100, y=20, width=60, height=40)
sv.draw_filled_rectangle(scene, blue, sv.Color.BLUE, opacity=0.5)
print(line is scene, scene[50, 180], scene[20, 50], scene[40, 50], scene[40, 130])
```

```
True [  0   0 255] [  0 255   0] [0 0 0] [128   0   0]
```

The primitive returned the same array, the outline is solid green while the inside stays black, and half-opaque blue over black reads `128`. [sv.load_image_from_url][supervision.image.url.load_image_from_url] downloads an HTTP or HTTPS image and returns a BGR `np.ndarray`. It needs network access and caches the downloaded bytes in the system temporary directory; pass `use_cache=False` to download every time.

## What to keep

Each trap comes with the shortest fix that works today.

| Trap                                                                                                     | Quick fix                                                                                   |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| Primitives draw in place, so the original frame changes.                                                 | Draw on `scene.copy()`.                                                                     |
| A PIL image comes back as PIL, not NumPy.                                                                | Convert at the edge: `sv.pillow_to_cv2(image)` and `sv.cv2_to_pillow(array)`.               |
| Reversing channels by hand gives wrong colours.                                                          | Pass a `sv.Color`; the function converts it to the scene's channel order.                   |
| Annotators ignore the `calculate_optimal_*` sizes.                                                       | Pass them: `sv.BoxAnnotator(thickness=sv.calculate_optimal_line_thickness(resolution_wh))`. |
| Zero-size input to `resize_image(..., keep_aspect_ratio=True)` or `letterbox_image` raises `ValueError`. | Skip empty frames, NumPy or Pillow: `if 0 in sv.get_image_resolution_wh(image): continue`.  |
| `keep_aspect_ratio=True` returns a smaller side than asked.                                              | Pad to the exact size with `sv.letterbox_image(resized, (width, height))`.                  |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- A helper that maps boxes back from a letterboxed image
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- API reference: [Draw utils](../utils/draw.md) for every primitive and [Image utils](../utils/image.md) for the image helpers.
- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
- Sibling guides: [Choose the Right Annotator](choose_annotators.md), [Choose Colors and Palettes](colors_and_palettes.md) and [Detect Small Objects](detect_small_objects.md)
