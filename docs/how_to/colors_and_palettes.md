---
comments: true
title: Choose Colors and Palettes for Annotations
description: Build colors with sv.Color, group them in sv.ColorPalette, convert hex strings with sv.hex_to_rgba, sv.rgba_to_hex and sv.is_valid_hex, and choose which color an annotator gives each detection with sv.ColorLookup.
date_modified: 2026-12-21
---

# Choose Colors and Palettes for Annotations

## A legend, a video and three colours that disagree

Imagine a dashboard builder who shows four vehicle classes next to a video, with a legend drawn outside the library. The first demo looks right. Then a second annotator joins with its own palette, a tracker arrives, and the legend stops matching the boxes.

The cause is that one `color` argument hides three separate decisions: how a single colour is written, which list of colours is available, and which detection gets which entry. This is an illustration, not a measured result; the picture below is a real run.

![Animated: a palette of five colours is read by tracker id, and ids 5 to 9 reuse colours 0 to 4 in the same order](../assets/learn/colors_and_palettes.svg){ align=center width="640" }

*A palette is a cycle: past its last entry the next id starts again at the first colour.*

supervision keeps the three decisions apart. [sv.Color][supervision.draw.color.Color] holds one colour, [sv.ColorPalette][supervision.draw.color.ColorPalette] holds an ordered list of them, and [sv.ColorLookup][supervision.annotators.utils.ColorLookup] decides which entry of the palette each detection gets. **Learn them as three layers, and each bug has one place to look.**

## A colour is four integers

The builder's first bug is orange boxes that come out blue. `sv.Color` stores red, green, blue and alpha as integers from 0 to 255, with alpha defaulting to 255 (opaque). A channel outside that range raises `ValueError`.

Build one from `sv.Color(r, g, b)`, from a hex string with `sv.Color.from_hex`, or from RGB, BGR, RGBA or BGRA tuples. Eight named colours are class attributes: `sv.Color.WHITE`, `BLACK`, `GREY`, `RED`, `GREEN`, `BLUE`, `YELLOW` and `ROBOFLOW`.

### Channel order and hex strings

OpenCV stores pixels as blue, green, red, while colour pickers and Pillow use red, green, blue. Pass a `sv.Color` to let the annotator handle the channel order. Detection annotators such as `sv.BoxAnnotator` also accept hex strings directly.

- The converters are `as_rgb`, `as_bgr` and `as_hex`.
- The RGBA and BGRA variants keep alpha.
- `as_hex` adds two digits only when alpha is not 255.

The legend's hex codes bring parsing rules:

- `from_hex` takes 3-digit shorthand, which doubles each digit, so `#f80` is `#ff8800` and not `#ff8000`.
- A hex string with 4 or 8 digits carries alpha.
- One leading `#` is optional; a second `#`, a non-hex character or a length other than 3, 4, 6 or 8 digits raises `ValueError`.

<!--phmdoctest-share-names-->

```python
import supervision as sv

orange = sv.Color.from_hex("#ff8000")
print(orange, orange.as_bgr(), orange.as_hex())
print(sv.Color.from_hex("#f80").as_hex(), sv.is_valid_hex("#f80"))
```

```
Color(r=255, g=128, b=0) (0, 128, 255) #ff8000
#ff8800 False
```

Three helpers work on plain strings and tuples, without creating a `sv.Color`.

| Helper                                                       | Digits and result                                          |
| ------------------------------------------------------------ | ---------------------------------------------------------- |
| [sv.hex_to_rgba][supervision.annotators.utils.hex_to_rgba]   | accepts 3, 4, 6 or 8 digits and always returns four values |
| [sv.rgba_to_hex][supervision.annotators.utils.rgba_to_hex]   | always writes eight digits in upper case                   |
| [sv.is_valid_hex][supervision.annotators.utils.is_valid_hex] | accepts only 6 or 8 digits                                 |

So `sv.is_valid_hex` returns `False` for the shorthand `#f80` that `sv.Color.from_hex` and `sv.hex_to_rgba` accept. All three ignore surrounding whitespace.

## A palette is a cycle

Next the builder groups the legend colours into a list. Three palettes ship with the library: `sv.ColorPalette.DEFAULT` with 21 colours, `sv.ColorPalette.ROBOFLOW` and `sv.ColorPalette.LEGACY`. Build your own with `sv.ColorPalette.from_hex([...])`, or sample a smooth range from a Matplotlib colormap with `sv.ColorPalette.from_matplotlib(name, color_count)`.

`by_idx` wraps around: index 4 in a palette of 3 is index 1, and -1 is the last colour. **A non-empty palette with fewer colours than objects repeats colours and does not fail, so two classes can share a colour.** An empty palette raises `ValueError` on `by_idx`.

## A lookup picks the entry

Most detection annotators accept a `sv.Color`, a `sv.ColorPalette` or a hex string as `color`. Use a `sv.Color` for `sv.BackgroundOverlayAnnotator` and a `sv.ColorPalette` for `sv.LabelMapAnnotator`.

For key points, `sv.VertexAnnotator` and `sv.EdgeAnnotator` take a `sv.Color` or `sv.ColorPalette`. Convert hex strings with `sv.Color.from_hex`.

- A single `sv.Color` bypasses colour lookup. Class-specific edge maps still need `class_id` to choose the edges.
- With a palette, choose `CLASS`, `INDEX` or `KEYPOINT`. Key points have no tracker IDs, so these annotators reject `TRACK`.

The annotator's `color_lookup` argument picks the palette index:

| `sv.ColorLookup` | Index used for the palette                | Choose it when                                       |
| ---------------- | ----------------------------------------- | ---------------------------------------------------- |
| `CLASS`          | `class_id` of the detection (the default) | the colour should name the category                  |
| `TRACK`          | `tracker_id` of the detection             | you must follow individual objects in a video        |
| `INDEX`          | Position of the detection in `Detections` | detections have no `class_id`, or only order matters |
| `KEYPOINT`       | Joint index (first endpoint for edges)    | colouring joints or edges within each skeleton       |

Read the three rows that matter for boxes against a palette of red, green and blue, which is `(0, 0, 255), (0, 255, 0), (255, 0, 0)` in BGR, the order OpenCV stores. Classes are `0, 0, 1` and tracker ids are `5, 6, 7`:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

palette = sv.ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])
xyxy = np.array([[10, 10, 40, 40], [60, 10, 90, 40], [10, 60, 40, 90]])
detections = sv.Detections(
    xyxy, class_id=np.array([0, 0, 1]), tracker_id=np.array([5, 6, 7])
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

`index` gives the three boxes red, green and blue in order. `class` gives both class 0 boxes red and the class 1 box green. `track` uses ids 5, 6 and 7, which wrap to palette indexes 2, 0 and 1: blue, red, green.

For boxes, the lookup has four consequences:

- With `CLASS`, ids beyond the palette size wrap, so a 3-colour palette gives class 3 the colour of class 0.
- A confirmed tracked object keeps its colour across frames under `TRACK`; a pending track with id `-1` is drawn grey, even when `color` is a single colour.
- With `INDEX` the colour follows row order, which can change from frame to frame.
- Even with a single colour, `sv.BoxAnnotator` resolves the lookup first. With the default `CLASS` lookup, nonempty detections without `class_id` raise `ValueError`.

## Fixing the legend, then following one car

The builder builds one `sv.ColorPalette.from_hex` from the hex codes the legend already uses, passes it to every annotator and keeps the default `CLASS` lookup, so the box colour for a class equals its legend swatch by construction. Choose the palette once, near the top, and reuse it so boxes, labels and traces agree; keep the class order stable.

### Following one person

Tracking brings the next demand: reviewers want to follow single people. Switching every annotator to `TRACK` gives each person an entry but breaks the legend, because colour no longer names the class.

**Let colour carry one meaning per view.** A workable split keeps `CLASS` for boxes and uses `TRACK` for paths. `sv.TraceAnnotator` skips every negative tracker ID, including `-1`, before recording positions or drawing paths.

The picture shows the cost when a palette is shorter than the ids in view: with five colours, ids 2, 7, 12, 17, 22 and 37 are all yellow.

![A busy walkway where each tracked person has a box and a numbered label; ids that differ by five share a colour](../assets/learn/colors_and_palettes-1.webp){ align=center width="900" }

*A real run: DETR ResNet-50 person detections tracked with `trackers.ByteTrackTracker` on a frame of the `people-walking.mp4` sample asset, boxes and labels coloured with `ColorLookup.TRACK` over a five-colour palette.*

## What to keep

Each trap comes with the shortest fix that works today.

| Trap                                                                                   | Quick fix                                                                                                                                                                                                                  |
| -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reversing channels by hand turns orange into blue.                                     | Pass a `sv.Color`. Use `Color.as_bgr()` only when you draw with OpenCV directly.                                                                                                                                           |
| `#f80` means `#ff8800`, and `sv.is_valid_hex` rejects it.                              | Normalise: `sv.Color.from_hex(text).as_hex()` (`#f80` gives `#ff8800`, which passes the check).                                                                                                                            |
| A short palette wraps and repeats colours silently.                                    | Colour is `id % length`, so ids that differ by a multiple of the length share one. Use a longer palette, for example `sv.ColorPalette.from_matplotlib("turbo", 40)` (needs Matplotlib); ids 1 and 41 still share a colour. |
| `INDEX` follows row order, not the object, so colours change between frames.           | Use `color_lookup=sv.ColorLookup.TRACK` once detections carry `tracker_id`.                                                                                                                                                |
| `sv.BoxAnnotator` still resolves the lookup for a single colour.                       | Without `class_id`, set `color_lookup=sv.ColorLookup.INDEX`.                                                                                                                                                               |
| Under `TRACK`, boxes with ID `-1` are grey and other negative IDs get palette colours. | Filter with `detections[detections.tracker_id >= 0]` to match the tracks that `sv.TraceAnnotator` keeps.                                                                                                                   |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- Skip the colour lookup when an annotator has a single `color`
- Treat every negative `tracker_id` as a pending track when picking colours (also listed in `choose_annotators.md`)
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- Cookbook: [Annotate videos with detections](../notebooks/annotate-video-with-detections.ipynb)
- API reference: [Draw utils](../utils/draw.md) for `Color`, `ColorPalette` and the hex helpers, and [Detection annotators](../detection/annotators.md) for the `color_lookup` argument and `ColorLookup`.
- Sibling guides: [Choose the Right Annotator](choose_annotators.md), [Draw Shapes and Resize Images](draw_and_image_utils.md) and [Track Objects](track_objects.md)
