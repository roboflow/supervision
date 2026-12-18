---
comments: true
title: Choose Colors and Palettes for Annotations
description: Build colors with sv.Color, group them in sv.ColorPalette, convert hex strings with sv.hex_to_rgba, sv.rgba_to_hex and sv.is_valid_hex, and choose which color an annotator gives each detection with sv.ColorLookup.
date_modified: 2026-12-18
---

# Choose Colors and Palettes for Annotations

Every annotator paints with a color. [sv.Color][supervision.draw.color.Color] holds one color, [sv.ColorPalette][supervision.draw.color.ColorPalette] holds an ordered list of them, and [sv.ColorLookup][supervision.annotators.utils.ColorLookup] decides which color of the palette each detection gets. This guide builds colors, builds palettes, and prints the pixels an annotator draws so you can see the mapping.

## Build a Color

`sv.Color` stores red, green, blue and alpha as integers from 0 to 255. Alpha defaults to 255, fully opaque. A channel outside that range raises `ValueError`.

<!--phmdoctest-share-names-->

```python
import supervision as sv

orange = sv.Color(r=255, g=128, b=0)
print(orange)
print(sv.Color.from_hex("#ff8000"))
print(sv.Color.from_rgb_tuple((255, 128, 0)))
print(sv.Color.from_bgr_tuple((0, 128, 255)))
```

```
Color(r=255, g=128, b=0)
Color(r=255, g=128, b=0)
Color(r=255, g=128, b=0)
Color(r=255, g=128, b=0)
```

`from_hex` also takes 3-digit shorthand, which doubles each digit, so `#f80` is `#ff8800` and not `#ff8000`. A hex string with 4 or 8 digits carries alpha. `from_rgba_tuple` and `from_bgra_tuple` take four values.

OpenCV stores pixels as blue, green, red, while most color pickers and Pillow use red, green, blue. Convert at the edge with the matching method:

```python
orange = sv.Color.from_hex("#ff8000")

print(orange.as_rgb())
print(orange.as_bgr())
print(orange.as_hex())
```

```
(255, 128, 0)
(0, 128, 255)
#ff8000
```

`as_rgba`, `as_bgra` and `as_hex` keep the alpha channel: `as_hex` adds two digits only when alpha is not 255.

Eight named colors are class attributes: `sv.Color.WHITE`, `BLACK`, `GREY`, `RED`, `GREEN`, `BLUE`, `YELLOW` and `ROBOFLOW`. For example, `sv.Color.RED.as_bgr()` is `(0, 0, 255)` and `sv.Color.ROBOFLOW.as_hex()` is `#a351fb`.

## Convert Hex Strings

Three helpers work on plain strings and tuples, without creating a `sv.Color`:

```python
print(sv.hex_to_rgba("#FF8000"))
print(sv.rgba_to_hex((255, 128, 0, 255)))
print(sv.is_valid_hex("#ff8000"))
print(sv.is_valid_hex("not-a-color"))
```

```
(255, 128, 0, 255)
#FF8000FF
True
False
```

- [sv.hex_to_rgba][supervision.annotators.utils.hex_to_rgba] accepts 3, 4, 6 or 8 digits and always returns four values.
- [sv.rgba_to_hex][supervision.annotators.utils.rgba_to_hex] always writes eight digits in upper case.
- [sv.is_valid_hex][supervision.annotators.utils.is_valid_hex] accepts only 6 or 8 digits, so it returns `False` for the shorthand `#f80` that `sv.Color.from_hex` and `sv.hex_to_rgba` accept. Use it to check user input before you pass it on.

## Build a Palette

A palette is a list of colors that annotators cycle through. Three ship with the library: `sv.ColorPalette.DEFAULT` with 21 colors, `sv.ColorPalette.ROBOFLOW` and `sv.ColorPalette.LEGACY`. Build your own from hex strings:

<!--phmdoctest-share-names-->

```python
palette = sv.ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])

print(len(palette))
print(palette.by_idx(1))
print(palette.by_idx(4))
print(palette.by_idx(-1))
print(len(sv.ColorPalette.DEFAULT), sv.ColorPalette.DEFAULT.by_idx(0))
```

```
3
Color(r=0, g=255, b=0)
Color(r=0, g=255, b=0)
Color(r=0, g=0, b=255)
21 Color(r=163, g=81, b=251)
```

`by_idx` wraps around: index 4 in a palette of 3 is index 1, and -1 is the last color. A nonempty palette with fewer colors than objects therefore repeats colors; it does not fail. An empty palette raises `ValueError` on `by_idx`.

`sv.ColorPalette.from_matplotlib(name, color_count)` samples `color_count` evenly spaced colors from a Matplotlib colormap, which gives a smooth range:

```python
print(sv.ColorPalette.from_matplotlib("viridis", 3))
```

```
ColorPalette(colors=[Color(r=68, g=1, b=84), Color(r=33, g=145, b=140), Color(r=253, g=231, b=37)])
```

## Choose What Gets a Color

Most annotators accept a `sv.Color`, a `sv.ColorPalette` or a hex string as `color`; the exceptions are `sv.BackgroundOverlayAnnotator`, which accepts only a `sv.Color`, and `sv.LabelMapAnnotator`, which accepts only a `sv.ColorPalette`. A single color or a hex string paints everything the same. A palette is indexed per detection, and the annotator's `color_lookup` argument picks the index:

| `sv.ColorLookup` | Index used for the palette                     |
| ---------------- | ---------------------------------------------- |
| `INDEX`          | Position of the detection in `Detections`      |
| `CLASS`          | `class_id` of the detection                    |
| `TRACK`          | `tracker_id` of the detection                  |
| `KEYPOINT`       | Key point index; only for key point annotators |

`sv.BoxAnnotator` defaults to `CLASS`. The example below builds three detections on a black canvas and reads one pixel on each box edge. Classes are `0, 0, 1` and tracker ids are `5, 6, 7`. Pixel values are BGR, as OpenCV stores them:

<!--phmdoctest-share-names-->

```python
import numpy as np

detections = sv.Detections(
    xyxy=np.array([[10, 10, 40, 40], [60, 10, 90, 40], [10, 60, 40, 90]]),
    class_id=np.array([0, 0, 1]),
    tracker_id=np.array([5, 6, 7]),
)


def edge_colors(color, color_lookup):
    scene = np.zeros((100, 100, 3), dtype=np.uint8)
    annotator = sv.BoxAnnotator(color=color, color_lookup=color_lookup)
    annotated = annotator.annotate(scene, detections)
    return [
        tuple(int(v) for v in annotated[y, x])
        for x, y in [(10, 25), (60, 25), (10, 75)]
    ]


for lookup in [sv.ColorLookup.INDEX, sv.ColorLookup.CLASS, sv.ColorLookup.TRACK]:
    print(lookup.value, edge_colors(palette, lookup))
print("single color", edge_colors(sv.Color.from_hex("#ff8000"), sv.ColorLookup.CLASS))
```

```
index [(0, 0, 255), (0, 255, 0), (255, 0, 0)]
class [(0, 0, 255), (0, 0, 255), (0, 255, 0)]
track [(255, 0, 0), (0, 0, 255), (0, 255, 0)]
single color [(0, 128, 255), (0, 128, 255), (0, 128, 255)]
```

Read the rows against the palette `red, green, blue`, which is `(0, 0, 255), (0, 255, 0), (255, 0, 0)` in BGR:

- `index` gives the three boxes red, green and blue in order.
- `class` gives both class 0 boxes red and the class 1 box green.
- `track` uses ids 5, 6 and 7, which wrap to palette indexes 2, 0 and 1: blue, red, green. A confirmed tracked object keeps its color across frames (a pending track with id `-1` is drawn grey); with `index` the color follows the row order, which can change from frame to frame.
- A single color gives every box the same color, whatever the lookup picks, except that a pending track (`tracker_id` `-1`) under `TRACK` is drawn grey. `#ff8000` is `(0, 128, 255)` in BGR. The lookup is still resolved first, so detections without `class_id` raise `ValueError` under the default `CLASS` lookup: pass `color_lookup=sv.ColorLookup.INDEX` for them.

Use `CLASS` when the color should name the category, and `TRACK` when you need to follow individual objects in a video.

## Frequently Asked Questions

**Why does my annotator output look blue instead of orange?** The scene is a BGR array, but the color was written as RGB. `sv.Color` and the annotators handle the order for you: pass a `sv.Color` or a hex string and do not reverse the channels by hand. Reverse them only when you draw with OpenCV directly, using `Color.as_bgr()`.

**Does `from_hex` accept a leading `#`?** Yes, one `#` is optional. A second `#`, a non-hex character or a length other than 3, 4, 6 or 8 digits raises `ValueError`.

**Can I use a palette with fewer colors than classes?** Yes, as long as it holds at least one color. `by_idx` wraps around, so two classes can share a color. Add colors to the palette when classes must differ.

**What does `ColorLookup.KEYPOINT` do?** It colors by the joint index within each skeleton, and only the key point annotators accept it.

## Related

- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
- API reference: [Draw utils](../utils/draw.md) for `Color`, `ColorPalette` and the hex helpers, and [Detection annotators](../detection/annotators.md) for the `color_lookup` argument and `ColorLookup`.
