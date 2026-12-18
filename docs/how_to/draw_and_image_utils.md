---
comments: true
title: Draw Shapes and Resize Images with Supervision
description: Draw lines, rectangles, polygons, text and overlays on a frame with sv.draw_line, sv.draw_filled_rectangle and sv.draw_filled_polygon, then resize, letterbox, crop, tint and grayscale NumPy or PIL images with sv.resize_image, sv.letterbox_image and sv.crop_image.
date_modified: 2026-12-18
---

# Draw Shapes and Resize Images with Supervision

Annotators draw what a model found. When you need something an annotator does not draw, such as a region border, a legend box or a watermark, use the drawing primitives. When you need the frame itself changed before a model sees it, or before you save it, use the image helpers. Both work on plain images, with no `sv.Detections` needed.

## Draw Shapes

Each primitive takes the scene first, then the shape, then a [sv.Color][supervision.draw.color.Color]. Points and rectangles use [sv.Point][supervision.geometry.core.Point] and [sv.Rect][supervision.geometry.core.Rect], and polygons are an `(N, 2)` integer array. A primitive draws on the scene you pass in and returns that same array, so call it on `scene.copy()` to keep the original.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

scene = np.zeros((100, 200, 3), dtype=np.uint8)

line = sv.draw_line(
    scene, sv.Point(0, 50), sv.Point(199, 50), sv.Color.RED, thickness=2
)
print(line is scene)

sv.draw_rectangle(
    scene, sv.Rect(x=20, y=20, width=60, height=40), sv.Color.GREEN, thickness=2
)
sv.draw_filled_rectangle(
    scene, sv.Rect(x=100, y=20, width=60, height=40), sv.Color.BLUE, opacity=0.5
)

triangle = np.array([[20, 70], [60, 70], [40, 95]])
sv.draw_filled_polygon(scene, triangle, sv.Color.YELLOW)
sv.draw_polygon(scene, triangle, sv.Color.WHITE, thickness=1)
```

```
True
```

The scene is a BGR array, so a pixel prints as blue, green, red. These reads show where each shape landed:

```python
print("line", scene[50, 180])
print("rectangle border", scene[20, 50])
print("rectangle inside", scene[40, 50])
print("half-opaque blue", scene[40, 130])
print("polygon fill", scene[75, 40])
```

```
line [  0   0 255]
rectangle border [  0 255   0]
rectangle inside [0 0 0]
half-opaque blue [128   0   0]
polygon fill [  0 255 255]
```

- `draw_rectangle` and `draw_polygon` draw outlines, so the inside stays black. `draw_filled_rectangle` and `draw_filled_polygon` fill the shape.
- `opacity` on the filled shapes blends with what is below. Blue at `0.5` over black gives `128`; over a gray scene of `100` it gives `(178, 50, 50)`.
- `draw_text(scene, text, text_anchor, ...)` writes text at a `sv.Point`. Give it `background_color` to draw a box behind the text. `draw_image(scene, image, opacity, rect)` pastes an array or an image file into a `sv.Rect` at the given opacity.
- `sv.calculate_optimal_text_scale(resolution_wh)` and `sv.calculate_optimal_line_thickness(resolution_wh)` return sizes that match a resolution. They are recommended values: annotators do not apply them on their own, since `sv.LabelAnnotator` defaults to a text scale of `0.5` and `sv.BoxAnnotator` to a thickness of `2`, so pass them in explicitly. For `(1920, 1080)` they are a text scale of `1.08` and thickness `4`, and for `(320, 240)`, `0.24` and `2`.

```python
text_scale = sv.calculate_optimal_text_scale((200, 100))
sv.draw_text(
    scene,
    "legend",
    sv.Point(150, 80),
    text_color=sv.Color.WHITE,
    text_scale=text_scale,
    background_color=sv.Color.RED,
)
overlay = np.full((10, 10, 3), 255, dtype=np.uint8)
sv.draw_image(scene, overlay, 0.5, sv.Rect(x=0, y=0, width=20, height=20))
print(scene[5, 5])
```

```
[128 128 128]
```

## Resize, Pad and Crop Images

The image helpers accept a NumPy BGR array or a `PIL.Image.Image` and return the same type they received. Sizes are `(width, height)`; a NumPy shape is `(height, width, channels)`.

<!--phmdoctest-share-names-->

```python
from PIL import Image

array = np.zeros((240, 320, 3), dtype=np.uint8)
array[:, :, 2] = 200  # BGR: a red frame
pil = Image.fromarray(array[:, :, ::-1])  # PIL expects RGB

for name, helper in [
    ("resize", lambda image: sv.resize_image(image, (160, 80))),
    (
        "resize keep ratio",
        lambda image: sv.resize_image(image, (160, 80), keep_aspect_ratio=True),
    ),
    ("scale 0.5", lambda image: sv.scale_image(image, 0.5)),
    ("letterbox", lambda image: sv.letterbox_image(image, (320, 320))),
    ("crop", lambda image: sv.crop_image(image, (10, 20, 110, 80))),
]:
    from_array, from_pil = helper(array), helper(pil)
    print(
        name,
        type(from_array).__name__,
        from_array.shape,
        "|",
        type(from_pil).__name__,
        from_pil.size,
    )
```

```
resize ndarray (80, 160, 3) | Image (160, 80)
resize keep ratio ndarray (80, 106, 3) | Image (106, 80)
scale 0.5 ndarray (120, 160, 3) | Image (160, 120)
letterbox ndarray (320, 320, 3) | Image (320, 320)
crop ndarray (60, 100, 3) | Image (100, 60)
```

- [sv.resize_image][supervision.image.ops.resize_image] stretches to the target size. With `keep_aspect_ratio=True` it fits inside the target and keeps the ratio, so the result can be smaller than asked on one side: `(106, 80)` above, not `(160, 80)`.
- [sv.scale_image][supervision.image.ops.scale_image] multiplies both sides by a factor. A factor of `0.5` halves them. A factor of zero or below raises `ValueError`.
- [sv.letterbox_image][supervision.image.ops.letterbox_image] resizes to fit and pads the rest, which keeps the aspect ratio for models that need a square input. The padding defaults to black; pass `color=sv.Color.GREY` to change it.
- [sv.crop_image][supervision.image.ops.crop_image] cuts `(x_min, y_min, x_max, y_max)`, the same order as `Detections.xyxy`.

`sv.resize_image(..., keep_aspect_ratio=True)` and `sv.letterbox_image` raise `ValueError` when the source image has zero width or height. Before that change, a zero-size image raised `ZeroDivisionError` or `cv2.error`, so code that catches those exceptions around these calls must catch `ValueError`.

```python
try:
    sv.letterbox_image(np.zeros((0, 5, 3), dtype=np.uint8), (10, 10))
except ValueError as error:
    print(error)
```

```
Resize dimensions must be positive
```

## Change Color and Read the Size

```python
letterboxed = sv.letterbox_image(array, (320, 320), color=sv.Color.GREY)
print(letterboxed[0, 0], letterboxed[160, 160])

gray = sv.grayscale_image(array)
print(gray.shape, gray[0, 0])

tinted = sv.tint_image(array, sv.Color.BLUE, opacity=0.5)
print(array[0, 0], tinted[0, 0])

print(sv.get_image_resolution_wh(array), sv.get_image_resolution_wh(pil))
```

```
[128 128 128] [  0   0 200]
(240, 320, 3) [60 60 60]
[  0   0 200] [128   0 100]
(320, 240) (320, 240)
```

- [sv.grayscale_image][supervision.image.ops.grayscale_image] keeps three channels with equal values, so the result still draws with color annotators.
- [sv.tint_image][supervision.image.ops.tint_image] blends a solid color over the image at `opacity` and leaves the input unchanged, as the `array[0, 0]` read shows.
- [sv.get_image_resolution_wh][supervision.image.ops.get_image_resolution_wh] returns `(width, height)` for both types, so you do not need to remember the order of `shape`.

## Load an Image from a URL

[sv.load_image_from_url][supervision.image.url.load_image_from_url] downloads an HTTP or HTTPS image and returns a BGR `np.ndarray`. It needs network access, so this block is not run by the docs tests and was not run when this page was written. The function caches the downloaded bytes in the system temporary directory; pass `use_cache=False` to download every time.

<!--phmdoctest-skip-->

```python
import supervision as sv

image = sv.load_image_from_url("<IMAGE_URL>")
print(type(image).__name__, image.shape)
```

## Frequently Asked Questions

**Why did my original image change after `draw_line`?** The primitives draw in place and return the same array. Pass `scene.copy()` when you need the original.

**Why does a PIL image come back as PIL, not NumPy?** The helpers return the type they receive. Convert explicitly with `sv.pillow_to_cv2` and `sv.cv2_to_pillow` when you need the other one.

**Which color order do the drawing functions expect?** Pass a `sv.Color`; the function converts it to the scene's channel order.

## Related

- API reference: [Draw utils](../utils/draw.md) for every primitive and [Image utils](../utils/image.md) for the image helpers.
- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
