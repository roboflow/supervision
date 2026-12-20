---
comments: true
title: Draw Shapes and Resize Images with Supervision
description: Draw lines, rectangles, polygons, text and overlays on a frame with sv.draw_line, sv.draw_filled_rectangle and sv.draw_filled_polygon, then resize, letterbox, crop, tint and grayscale NumPy or PIL images with sv.resize_image, sv.letterbox_image and sv.crop_image.
date_modified: 2026-12-18
---

# Draw Shapes and Resize Images with Supervision

## Why It Matters

Annotators draw what a model found. Two other jobs sit next to them. Sometimes you need a mark no annotator draws: a region border, a legend box, a watermark. Sometimes the frame itself must change before a model sees it or before you save it: resized to a model input size, padded to a square, cropped to a region, tinted or reduced to grayscale. supervision covers both with drawing primitives and image helpers that work on plain images, with no [sv.Detections][supervision.detection.core.Detections] needed.

## Core Principles

### Primitives Draw in Place

Each drawing primitive takes the scene first, then the shape, then a [sv.Color][supervision.draw.color.Color]. Points and rectangles use [sv.Point][supervision.geometry.core.Point] and [sv.Rect][supervision.geometry.core.Rect], and polygons are an `(N, 2)` integer array. A primitive draws on the scene you pass in and returns that same array, not a copy, so call it on `scene.copy()` to keep the original.

- `draw_line`, `draw_rectangle` and `draw_polygon` draw outlines, so the inside stays untouched. `draw_filled_rectangle` and `draw_filled_polygon` fill the shape.
- `opacity` on the filled shapes blends with what is below. Blue at `0.5` over black gives `128`; over a gray scene of `100` it gives `(178, 50, 50)`.
- `draw_text(scene, text, text_anchor, ...)` writes text at a `sv.Point`; give it `background_color` to draw a box behind it. `draw_image(scene, image, opacity, rect)` pastes an array or an image file into a `sv.Rect` at the given opacity.
- `sv.calculate_optimal_text_scale(resolution_wh)` and `sv.calculate_optimal_line_thickness(resolution_wh)` return recommended sizes for a resolution. Annotators do not apply them on their own, since `sv.LabelAnnotator` defaults to a text scale of `0.5` and `sv.BoxAnnotator` to a thickness of `2`, so pass them in explicitly. For `(1920, 1080)` they are a text scale of `1.08` and thickness `4`, and for `(320, 240)`, `0.24` and `2`.

The scene is a BGR array, so a pixel prints as blue, green, red.

### Image Helpers Return the Type They Receive

The image helpers accept a NumPy BGR array or a `PIL.Image.Image` and return the same type. Convert explicitly with `sv.pillow_to_cv2` and `sv.cv2_to_pillow` when you need the other one. Sizes are `(width, height)`; a NumPy shape is `(height, width, channels)`. [sv.get_image_resolution_wh][supervision.image.ops.get_image_resolution_wh] returns `(width, height)` for both types, so you do not need to remember the order of `shape`.

| Helper                                                      | What it does                                                             | Choose it when                                        |
| ----------------------------------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------- |
| [sv.resize_image][supervision.image.ops.resize_image]       | Stretches to the target size; `keep_aspect_ratio=True` fits inside it    | the model accepts any size, or a smaller side is fine |
| [sv.scale_image][supervision.image.ops.scale_image]         | Multiplies both sides by a factor; zero or below raises `ValueError`     | you think in factors, not pixels                      |
| [sv.letterbox_image][supervision.image.ops.letterbox_image] | Resizes to fit and pads the rest, black by default (`color=` changes it) | a model needs a fixed, for example square, input      |
| [sv.crop_image][supervision.image.ops.crop_image]           | Cuts `(x_min, y_min, x_max, y_max)`, the same order as `Detections.xyxy` | you need a region, such as one detection              |
| [sv.grayscale_image][supervision.image.ops.grayscale_image] | Keeps three channels with equal values                                   | you want colour annotations on a neutral background   |
| [sv.tint_image][supervision.image.ops.tint_image]           | Blends a solid colour over the image at `opacity`; input stays unchanged | you want to dim or highlight a frame                  |

Two facts follow. With `keep_aspect_ratio=True` the result can be smaller than asked on one side: a `(320, 240)` image resized to `(160, 80)` gives `(106, 80)`. `sv.resize_image(..., keep_aspect_ratio=True)` and `sv.letterbox_image` raise `ValueError` (`Resize dimensions must be positive`) when the source image has zero width or height. Earlier releases raised `ZeroDivisionError` or `cv2.error`, so code that catches those exceptions around these calls must catch `ValueError`.

## Application

A typical pipeline resizes or letterboxes the frame for the model, maps detections back to the original frame, and draws extras on a copy. This snippet draws a line, an outlined rectangle, a half-opaque filled rectangle and a polygon on a black scene, then reads pixels to show where each landed:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

scene = np.zeros((100, 200, 3), dtype=np.uint8)
line = sv.draw_line(
    scene, sv.Point(0, 50), sv.Point(199, 50), sv.Color.RED, thickness=2
)
sv.draw_rectangle(scene, sv.Rect(x=20, y=20, width=60, height=40), sv.Color.GREEN)
sv.draw_filled_rectangle(
    scene, sv.Rect(x=100, y=20, width=60, height=40), sv.Color.BLUE, opacity=0.5
)
print(line is scene, scene[50, 180], scene[20, 50], scene[40, 50], scene[40, 130])
```

```
True [  0   0 255] [  0 255   0] [0 0 0] [128   0   0]
```

The result confirms three things: the primitive returned the same array, the outline is solid green while the inside stays black, and half-opaque blue over black reads `128`.

[sv.load_image_from_url][supervision.image.url.load_image_from_url] downloads an HTTP or HTTPS image and returns a BGR `np.ndarray`. It needs network access and caches the downloaded bytes in the system temporary directory; pass `use_cache=False` to download every time.

## Case Study: Preparing a Frame for a Square-Input Model

A model expects a 320 by 320 input, and the camera delivers 320 by 240. Stretching with `sv.resize_image` distorts objects and costs accuracy, while `sv.letterbox_image` keeps the aspect ratio and pads the rest. The padding defaults to black, and `color=sv.Color.GREY` chooses a neutral grey if black confuses the model. The padded frame is what the model sees, so any box it returns is in letterboxed coordinates and must be mapped back before it is drawn on the original.

For a review video the same pipeline may need a watermark and a legend. `draw_filled_rectangle` with a partial `opacity` makes a legend panel that does not hide the scene, and `draw_text` with `background_color` writes the caption on it. The sizes come from `sv.calculate_optimal_text_scale` and `sv.calculate_optimal_line_thickness` so the same code reads correctly at 320 by 240 and at 1920 by 1080. A likely surprise: the stored original frame changes, because the primitives draw in place; drawing on `scene.copy()` avoids it.

## Pitfalls

- Primitives draw in place and return the same array. Pass `scene.copy()` when you need the original.
- A PIL image comes back as PIL, not NumPy. Convert explicitly when the next step needs the other type.
- Pass a `sv.Color`; the function converts it to the scene's channel order. Do not reverse channels by hand.
- Recommended sizes from the `calculate_optimal_*` helpers are not applied by annotators; pass them in.
- Zero-size input to `resize_image(..., keep_aspect_ratio=True)` or `letterbox_image` raises `ValueError`.

## Related

- API reference: [Draw utils](../utils/draw.md) for every primitive and [Image utils](../utils/image.md) for the image helpers.
- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
- Sibling guide: [Choose the Right Annotator](choose_annotators.md)
