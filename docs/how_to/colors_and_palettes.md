---
comments: true
title: Choose Colors and Palettes for Annotations
description: Build colors with sv.Color, group them in sv.ColorPalette, convert hex strings with sv.hex_to_rgba, sv.rgba_to_hex and sv.is_valid_hex, and choose which color an annotator gives each detection with sv.ColorLookup.
date_modified: 2026-12-18
---

# Choose Colors and Palettes for Annotations

## Why It Matters

Colour is how an annotated image carries meaning. The same class should look the same in every frame, two different cars should look different, and a legend should match what the viewer sees. Getting that wrong is easy, because three separate decisions hide behind one `color` argument: how a single colour is written, which list of colours is available, and which detection gets which entry.

supervision keeps those decisions apart. [sv.Color][supervision.draw.color.Color] holds one colour, [sv.ColorPalette][supervision.draw.color.ColorPalette] holds an ordered list of them, and [sv.ColorLookup][supervision.annotators.utils.ColorLookup] decides which entry of the palette each detection gets. Learning them as three layers is more useful than memorising constructors.

## Core Principles

### A Colour Is Four Integers

`sv.Color` stores red, green, blue and alpha as integers from 0 to 255, with alpha defaulting to 255 (opaque). A channel outside that range raises `ValueError`. Build one from `sv.Color(r, g, b)`, from a hex string with `sv.Color.from_hex`, or from RGB, BGR, RGBA or BGRA tuples. Eight named colours are class attributes: `sv.Color.WHITE`, `BLACK`, `GREY`, `RED`, `GREEN`, `BLUE`, `YELLOW` and `ROBOFLOW`.

Channel order is the classic trap. OpenCV stores pixels as blue, green, red, while colour pickers and Pillow use red, green, blue. `sv.Color` and the annotators handle the order for you, so pass a `sv.Color` or a hex string and do not reverse channels by hand. Convert only at the edge, with `as_rgb`, `as_bgr` or `as_hex`; the RGBA and BGRA variants keep alpha, and `as_hex` adds two digits only when alpha is not 255.

For example, `sv.Color.from_hex("#ff8000")` prints as `Color(r=255, g=128, b=0)`, its `as_bgr()` is `(0, 128, 255)` and its `as_hex()` is `#ff8000`.

Hex parsing has two rules to remember. `from_hex` takes 3-digit shorthand, which doubles each digit, so `#f80` is `#ff8800` and not `#ff8000`. A hex string with 4 or 8 digits carries alpha. One leading `#` is optional; a second `#`, a non-hex character or a length other than 3, 4, 6 or 8 digits raises `ValueError`.

Three helpers work on plain strings and tuples, without creating a `sv.Color`. [sv.hex_to_rgba][supervision.annotators.utils.hex_to_rgba] accepts 3, 4, 6 or 8 digits and always returns four values. [sv.rgba_to_hex][supervision.annotators.utils.rgba_to_hex] always writes eight digits in upper case. [sv.is_valid_hex][supervision.annotators.utils.is_valid_hex] accepts only 6 or 8 digits, so it returns `False` for the shorthand `#f80` that `sv.Color.from_hex` and `sv.hex_to_rgba` accept. Use it to check user input before you pass it on.

### A Palette Is a Cycle

A palette is an ordered list of colours that annotators cycle through. Three ship with the library: `sv.ColorPalette.DEFAULT` with 21 colours, `sv.ColorPalette.ROBOFLOW` and `sv.ColorPalette.LEGACY`. Build your own with `sv.ColorPalette.from_hex([...])`, or sample a smooth range from a Matplotlib colormap with `sv.ColorPalette.from_matplotlib(name, color_count)`.

`by_idx` wraps around: index 4 in a palette of 3 is index 1, and -1 is the last colour. A non-empty palette with fewer colours than objects therefore repeats colours and does not fail, so two classes can share a colour. Add colours to the palette when classes must differ. An empty palette raises `ValueError` on `by_idx`.

### A Lookup Picks the Entry

Most annotators accept a `sv.Color`, a `sv.ColorPalette` or a hex string as `color`; the exceptions are `sv.BackgroundOverlayAnnotator`, which accepts only a `sv.Color`, and `sv.LabelMapAnnotator`, which accepts only a `sv.ColorPalette`. A single colour or a hex string paints everything the same. A palette is indexed per detection, and the annotator's `color_lookup` argument picks the index:

| `sv.ColorLookup` | Index used for the palette                     | Choose it when                                       |
| ---------------- | ---------------------------------------------- | ---------------------------------------------------- |
| `CLASS`          | `class_id` of the detection (the default)      | the colour should name the category                  |
| `TRACK`          | `tracker_id` of the detection                  | you must follow individual objects in a video        |
| `INDEX`          | Position of the detection in `Detections`      | detections have no `class_id`, or only order matters |
| `KEYPOINT`       | Key point index; only for key point annotators | colouring joints within each skeleton                |

Four consequences follow from how the lookup works:

- With `CLASS`, ids beyond the palette size wrap, so a 3-colour palette gives class 3 the colour of class 0.
- A confirmed tracked object keeps its colour across frames under `TRACK`; a pending track with id `-1` is drawn grey, even when `color` is a single colour.
- With `INDEX` the colour follows row order, which can change from frame to frame.
- A single colour gives every box the same colour whatever the lookup picks, but the lookup is still resolved first. Detections without `class_id` raise `ValueError` under the default `CLASS` lookup even then; pass `color_lookup=sv.ColorLookup.INDEX` for them.

## Application

The example below builds three detections on a black canvas and reads one pixel on each box edge. Classes are `0, 0, 1` and tracker ids are `5, 6, 7`. The palette is red, green, blue, which is `(0, 0, 255), (0, 255, 0), (255, 0, 0)` in BGR, the order OpenCV stores.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

palette = sv.ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
detections = sv.Detections(
    xyxy=np.array([[10, 10, 40, 40], [60, 10, 90, 40], [10, 60, 40, 90]]),
    class_id=np.array([0, 0, 1]),
    tracker_id=np.array([5, 6, 7]),
)
for lookup in [sv.ColorLookup.INDEX, sv.ColorLookup.CLASS, sv.ColorLookup.TRACK]:
    annotator = sv.BoxAnnotator(color=palette, color_lookup=lookup)
    out = annotator.annotate(np.zeros((100, 100, 3), dtype=np.uint8), detections)
    print(lookup.value, [out[y, x].tolist() for x, y in [(10, 25), (60, 25), (10, 75)]])
```

```
index [[0, 0, 255], [0, 255, 0], [255, 0, 0]]
class [[0, 0, 255], [0, 0, 255], [0, 255, 0]]
track [[255, 0, 0], [0, 0, 255], [0, 255, 0]]
```

Read the rows against the palette. `index` gives the three boxes red, green and blue in order. `class` gives both class 0 boxes red and the class 1 box green. `track` uses ids 5, 6 and 7, which wrap to palette indexes 2, 0 and 1: blue, red, green.

In a real pipeline, choose the palette once, near the top, and reuse it for every annotator so boxes, labels and traces agree. For a class legend, build the palette from the class list and keep the class order stable. For a tracked video, hand the same palette to each annotator with `color_lookup=sv.ColorLookup.TRACK`.

## Case Study: Matching a Legend to a Video

Consider a dashboard that shows four classes, with a legend rendered outside the library. If each annotator keeps its default palette, the legend drifts from the boxes as soon as a second annotator is added with its own palette. The fix is to build one `sv.ColorPalette.from_hex` from the hex codes the legend already uses, pass it to every annotator, and keep the default `CLASS` lookup, so the box colour for a class equals its legend swatch by construction.

Add tracking and reviewers will want to follow single vehicles. Switching every annotator to `TRACK` gives each vehicle its own entry but breaks the legend, because colour no longer names the class. A workable split keeps `CLASS` for boxes and uses `TRACK` only for the trace annotator, so the legend still reads correctly and the paths are told apart. One surprise remains: when a palette is shorter than the track ids in view, ids wrap around and two vehicles share a colour. Enlarge the palette where dense scenes need it.

## Pitfalls

- Reading the scene as RGB: the output looks blue instead of orange when someone reverses channels by hand. Pass a `sv.Color` or a hex string and let the annotator convert. Use `Color.as_bgr()` only when you draw with OpenCV directly.
- Treating `#f80` as `#ff8000`: shorthand doubles each digit, giving `#ff8800`, and `sv.is_valid_hex` rejects it.
- Expecting a short palette to fail: it wraps and repeats colours silently.
- Using `INDEX` for tracking: the colour follows row order, not the object.
- Assuming a single colour skips the lookup: it does not, as described above.

## Related

- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
- API reference: [Draw utils](../utils/draw.md) for `Color`, `ColorPalette` and the hex helpers, and [Detection annotators](../detection/annotators.md) for the `color_lookup` argument and `ColorLookup`.
- Sibling guide: [Choose the Right Annotator](choose_annotators.md)
