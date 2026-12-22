---
comments: true
title: Parse Vision-Language Model Responses into Detections
description: Understand how sv.Detections.from_vlm turns the text or dict a vision-language model returns into sv.Detections, how resolution_wh and classes shape the result, and how sv.edit_distance and sv.fuzzy_match_index map model text to class names.
date_modified: 2026-12-21
---

# Parse Vision-Language Model Responses into Detections

A camp organizer photographs a group session on a parking lot and wants a quick inventory: how many people, how many water bottles, how many bags. She asks a vision-language model (VLM) to list what it sees with boxes, and it answers with a block of text. There is no `Detections` object in it, no pixel box, and the labels are whatever words the model felt like using.

[sv.Detections.from_vlm][supervision.detection.core.Detections.from_vlm] parses that text into [sv.Detections][supervision.detection.core.Detections], with boxes in pixel coordinates of your image and the label text in `detections.data`. After that step a VLM is one more detection source: the same annotators, zones, filters and trackers apply.

![An animated grid from 0 to 1000 on the left and a 640 by 480 photo on the right, with the same box drawn on both](../assets/learn/vlm_output.svg){ align=center width="640" }

_The model writes a box on a 0 to 1000 grid. `from_vlm` scales it to the size of your image._

`supervision` only parses the response. Your own code calls the model, with its own library, key or hardware. That keeps the parser testable offline: a response is a string or a dict, and the examples here use hand-written ones.

## Every model writes its own dialect

The first surprise is that "the model's answer" is not one format. A VLM returns a JSON list, a string of location tokens or a caption with grounded phrases, each with its own coordinate system (pixels, fractions, a 1000-step grid) and box order. A wrong axis order or scale produces boxes that look plausible but sit in the wrong place.

`vlm` takes a member of [sv.VLM][supervision.detection.inference.vlm.VLM] or its lowercase string value, so `sv.VLM.PALIGEMMA` and `"paligemma"` are the same. `sv.VLM.from_value` accepts either, and `sv.VLM.list()` returns every value. Each model has one response type and its own arguments. `from_vlm` raises `ValueError` for an unknown model, a response of the wrong type, a missing required argument or an argument the model does not take.

| Model                          | `sv.VLM` member                                               | Response                      | Required arguments          | Optional  |
| ------------------------------ | ------------------------------------------------------------- | ----------------------------- | --------------------------- | --------- |
| Google Gemini 2.0, 2.5 and 3.5 | `GOOGLE_GEMINI_2_0`, `GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5` | `str` with a JSON list        | `resolution_wh`             | `classes` |
| Google Gemini 3.6 and 3.7      | `GOOGLE_GEMINI_3_6`, `GOOGLE_GEMINI_3_7`                      | `str` with a JSON object      | `resolution_wh`             | `classes` |
| Qwen2.5-VL                     | `QWEN_2_5_VL`                                                 | `str` with a JSON list        | `resolution_wh`, `input_wh` | `classes` |
| Qwen3-VL                       | `QWEN_3_VL`                                                   | `str` with a JSON list        | `resolution_wh`             | `classes` |
| PaliGemma, PaliGemma 2         | `PALIGEMMA`                                                   | `str` of `<loc>` tokens       | `resolution_wh`             | `classes` |
| Florence-2                     | `FLORENCE_2`                                                  | `dict` keyed by the task      | `resolution_wh`             |           |
| DeepSeek-VL2                   | `DEEPSEEK_VL_2`                                               | `str` with `<\|det\|>` tokens | `resolution_wh`             | `classes` |
| Kosmos-2                       | `KOSMOS_2`                                                    | `(caption, entities)` `tuple` | `resolution_wh`             | `classes` |
| Moondream                      | `MOONDREAM`                                                   | `dict` with `objects`         | `resolution_wh`             |           |

Gemini 2.5 and the 3.x models can also return segmentation masks, which land in `detections.mask`. The API page of [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] lists the response format of every model and has an example for each model except Florence-2. Prompt hints exist for Qwen2.5-VL, Gemini 2.0 and 2.5, Moondream, DeepSeek-VL2 and Kosmos-2; PaliGemma, Qwen3-VL, Florence-2 and Gemini 3.6 and 3.7 have none, so use the format in the table above.

**One call, one model name, and the format is the parser's problem.** PaliGemma writes each box as four `<loc>` tokens on a 1024-step grid, ordered `y_min`, `x_min`, `y_max`, `x_max`, followed by the label, with boxes separated by `;`:

<!--phmdoctest-share-names-->

```python
import supervision as sv

response = (
    "<loc0256><loc0256><loc0768><loc0768> cat ; "
    "<loc0100><loc0600><loc0500><loc0900> dog ; "
    "<loc0000><loc0000><loc0100><loc0100> bird"
)
detections = sv.Detections.from_vlm(
    sv.VLM.PALIGEMMA, response, resolution_wh=(640, 480)
)
print(detections.xyxy[0], detections.data["class_name"], detections.class_id)
```

```text
[160. 120. 480. 360.] ['cat' 'dog' 'bird'] None
```

## Where the boxes land

The organizer's first run puts every box in the right place, because she passed the size of her original photo. `resolution_wh` is the `(width, height)` of the image you want boxes for. Most models report boxes on a fixed grid or as fractions of the image:

| Model               | Coordinates in the response |
| ------------------- | --------------------------- |
| PaliGemma           | 1024 steps                  |
| Gemini, Qwen3-VL    | 0 to 1000                   |
| Moondream, Kosmos-2 | 0 to 1                      |
| DeepSeek-VL2        | 0 to 999                    |

`from_vlm` rescales them to `resolution_wh`, so pass the size of the original image and the boxes line up with it.

Two models break the pattern. **Qwen2.5-VL** reports pixel coordinates of the resized image it saw, so pass that size as `input_wh` and the size of your image as `resolution_wh`. Here the model saw a 500 by 400 resize of a 1000 by 800 original:

<!--phmdoctest-share-names-->

```python
reply = '[{"bbox_2d": [100, 50, 300, 200], "label": "bag"}]'
boxes = sv.Detections.from_vlm(
    sv.VLM.QWEN_2_5_VL, reply, input_wh=(500, 400), resolution_wh=(1000, 800)
)
assert boxes.xyxy.tolist() == [[200, 100, 600, 400]]
```

**Florence-2** reports pixels of the image the model saw, and its box tasks return those boxes unchanged, so `resolution_wh` only matters for its segmentation and region tasks. If the model saw a resized image, multiply `detections.xyxy` by the width and height ratios yourself.

!!! warning

    **Boxes are scaled by the size you name, so name the original image, as `(width, height)`.** Passing `(height, width)` or the size the model saw is the usual cause of boxes in the wrong place. Florence-2 box tasks are the exception, as above.

For her photo she asks a Gemini 2.5 model for `box_2d` and `label` pairs, which come back on a 0 to 1000 grid in `y_min, x_min, y_max, x_max` order. The model often wraps the JSON in a Markdown code fence, and `from_vlm` accepts that.

![A parking lot with three seated people, a bag, a water bottle and a pair of flip-flops, each in a colored box labelled with illustrative Gemini-format wording such as Person and water bottles](../assets/learn/vlm_output-1.webp){ align=center width="600" }

_The response was written by hand in the Gemini 2.5 format, as a model might return it, and parsed by `from_vlm` with `resolution_wh=(960, 641)`. It is an illustration, not a model result. Photo by Staff Sgt. Alex Montes, public domain, via Wikimedia Commons._

## The labels do not match your classes

Then she asks for per-class counts and passes `classes=["person", "water bottle", "bag"]`. The run returns nothing: the model wrote `Person`, `water bottles` and `Bag`.

The label text is stored in `detections.data["class_name"]`, the key held in `CLASS_NAME_DATA_FIELD` of `supervision.config`, aligned with `xyxy`. A VLM answers in free text, so it may return labels you did not ask for. Passing `classes` does this:

- keeps only detections whose label equals a name in the list;
- sets `class_id` to that name's position;
- drops the others, since the match is exact and case-sensitive.

Florence-2 and Moondream take no `classes`, and `from_vlm` raises `ValueError` when you pass one. Moondream gives no label at all, so its detections carry no `data`.

Adding `classes` to the PaliGemma example above keeps the known labels and gives them ids:

<!--phmdoctest-share-names-->

```python
known = sv.Detections.from_vlm(
    sv.VLM.PALIGEMMA, response, resolution_wh=(640, 480), classes=["cat", "dog"]
)
assert known.data["class_name"].tolist() == ["cat", "dog"]
assert known.class_id.tolist() == [0, 1]
```

The `bird` box is dropped. Without `classes`, the models fall into two groups:

- **`class_id` numbered from the labels:** Gemini 2.5, 3.5, 3.6 and 3.7, DeepSeek-VL2 and Kosmos-2 number the distinct labels in sorted order, so `class_id` is set but depends on which labels appeared in this response. In the parking-lot response the sorted, case-sensitive order gave `Bag` 0, `Person` 1, `flip-flops` 2 and `water bottles` 3.
- **`class_id` left as `None`:** for a non-empty response, PaliGemma, Florence-2, Moondream, Qwen2.5-VL, Qwen3-VL and Gemini 2.0 do this (an empty PaliGemma response returns an empty integer array even without `classes`). `sv.BoxAnnotator` and `sv.LabelAnnotator` then raise `ValueError` with their default color lookup.

In both groups, pass `classes` when the ids must be stable across responses.

### Near misses need fuzzy matching

[sv.edit_distance][supervision.detection.inference.vlms.edit_distance] counts the single-character edits between two strings. [sv.fuzzy_match_index][supervision.detection.inference.vlms.fuzzy_match_index] returns the index of the first candidate, in list order, within a distance `threshold`, or `None`.

**The first match wins, not the closest.** Here index 1 matches exactly, yet index 0 is selected:

<!--phmdoctest-share-names-->

```python
index = sv.fuzzy_match_index(["cats", "cat"], "cat", threshold=1)
assert index == 0
```

Pick a small `threshold`, because a large one maps unrelated words to a class: every string of up to `threshold` characters matches a candidate of the same length.

The organizer parses without `classes`, maps each raw label with `case_sensitive=False` and a threshold of 1, keeps the rows that matched and sets `class_id` from the result. Here it runs on the PaliGemma response above, with the classes written as capitalised plurals so that every match is a near miss:

<!--phmdoctest-share-names-->

```python
import numpy as np

classes = ["Cats", "Dogs"]
names = detections.data["class_name"]
ids = [sv.fuzzy_match_index(classes, n, 1, case_sensitive=False) for n in names]
keep = np.array([i is not None for i in ids])
matched = detections[keep]
matched.class_id = np.array([i for i in ids if i is not None])
assert matched.class_id.tolist() == [0, 1] and len(matched) == 2
```

`bird` finds no match and its box is dropped, which is the right call here. The unmatched labels are worth printing before she trusts a count: a label that should have matched shows up as a missing box. On the parking-lot response, with `classes = ["person", "water bottle", "bag"]`, the same steps keep `Person`, `water bottles` and `Bag`, and drop `flip-flops`.

![The same photo with three person boxes, one water bottle box and one bag box, each labelled with its class name and id](../assets/learn/vlm_output-2.webp){ align=center width="600" }

_After the fuzzy mapping: 3 persons, 1 water bottle, 1 bag. The flip-flops box is gone. Same hand-written response as above._

## What to keep

| Trap                                                                                                       | Quick fix                                                                                                                                                                             |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Boxes in the wrong place: `resolution_wh` is the size the model saw, or `(height, width)` was passed.      | Pass `resolution_wh=(image.width, image.height)` of the original. For Qwen2.5-VL, add `input_wh` as the resized size.                                                                 |
| Missing detections: `classes` drops every label that is not in the list, and the match is exact.           | Parse once without `classes` and print `detections.data["class_name"]`, then map with `sv.fuzzy_match_index`.                                                                         |
| `class_id` is `None` for six models, so the default annotators raise `ValueError`.                         | Pass `color_lookup=sv.ColorLookup.INDEX`, or set `detections.class_id` yourself.                                                                                                      |
| `class_id` for the other six models depends on the labels in this response.                                | Pass `classes` when the ids must be stable. Florence-2 and Moondream reject `classes`, so set `detections.class_id` yourself.                                                         |
| `from_vlm` raises `ValueError` for an argument the model does not take, such as `classes` with Florence-2. | Drop the argument. For labelled results map the labels yourself, as above. Florence-2 region proposals and Moondream give no labels, so set `detections.class_id` from your own list. |
| `sv.fuzzy_match_index` returns the first match in list order, not the closest.                             | Order the candidates, or test `name in classes` before the fuzzy call.                                                                                                                |
| `supervision` does not call the model.                                                                     | Prompt the model for the format in the model table.                                                                                                                                   |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- Let the default colour lookup fall back to `INDEX` when `class_id` is `None` (also listed in `choose_annotators.md`)
- Opt-in case-insensitive and closest-match class matching
- Accept `classes` for Florence-2 tasks that return labels
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- API reference: [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] and [VLM Utils](../detection/utils/vlms.md)
- Sibling guides: [Filter Detections](filter_detections.md), [Draw Key Point Skeletons on Images](key_points.md), [Choose Annotators](choose_annotators.md)
