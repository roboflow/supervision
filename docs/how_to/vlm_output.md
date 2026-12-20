---
comments: true
title: Parse Vision-Language Model Responses into Detections
description: Understand how sv.Detections.from_vlm turns the text or dict a vision-language model returns into sv.Detections, how resolution_wh and classes shape the result, and how sv.edit_distance and sv.fuzzy_match_index map model text to class names.
date_modified: 2026-12-20
---

# Parse Vision-Language Model Responses into Detections

## Why it matters

A vision-language model (VLM) answers an image prompt with text: a JSON list, a string of location tokens or a caption with grounded phrases. Every model has its own format, its own coordinate system (pixels, fractions, a 1000-step grid) and its own box order. Parsing these by hand for each model is repetitive work, and a wrong axis order or scale produces boxes that look plausible but sit in the wrong place.

[sv.Detections.from_vlm][supervision.detection.core.Detections.from_vlm] parses the answer into [sv.Detections][supervision.detection.core.Detections], with boxes in pixel coordinates of your image and the label text in `detections.data`. The [sv.VLM][supervision.detection.inference.vlm.VLM] enum names the model whose format to read. After that step a VLM is one more detection source: the same annotators, zones, filters and trackers apply.

`supervision` only parses the response. Your own code calls the model, with its own library, key or hardware. That keeps the parser testable offline: a response is a string or a dict, and the examples here use hand-written ones.

## Core principles

### One entry point, one model name

`vlm` takes a member of `sv.VLM` or its lowercase string value, so `sv.VLM.PALIGEMMA` and `"paligemma"` are the same. `sv.VLM.from_value` accepts either, and `sv.VLM.list()` returns every value. Each model has one response type and its own arguments. `from_vlm` raises `ValueError` for an unknown model, a response of the wrong type, a missing required argument or an argument the model does not take.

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

### Coordinates: `resolution_wh` and `input_wh`

`resolution_wh` is the `(width, height)` of the image you want boxes for. Most models report boxes on a fixed grid or as fractions of the image: PaliGemma uses 1024 steps, Gemini and Qwen3-VL use 0 to 1000, Moondream and Kosmos-2 use 0 to 1, DeepSeek-VL2 uses 0 to 999. `from_vlm` rescales them to `resolution_wh`, so pass the size of the original image and the boxes line up with it. Passing `(height, width)` or the size the model saw is the usual cause of boxes in the wrong place.

Two models break the pattern. Qwen2.5-VL reports pixel coordinates of the resized image it saw, so pass that size as `input_wh` and the size of your image as `resolution_wh`. Florence-2 reports pixels of the image the model saw, so `resolution_wh` only matters for its segmentation and region tasks.

### Labels: free text in, class ids only on request

The label text is stored in `detections.data["class_name"]`, the key held in `CLASS_NAME_DATA_FIELD` of `supervision.config`, aligned with `xyxy`. A VLM answers in free text, so it may return labels you did not ask for. Pass `classes` to keep only detections whose label equals a name in the list and to set `class_id` to that name's position. The match is exact and case-sensitive, and the others are dropped. Florence-2 and Moondream take no `classes`, and `from_vlm` raises `ValueError` when you pass one. Moondream gives no label at all, so its detections carry no `data`.

Without `classes`, the models fall into two groups. Gemini 2.5, 3.5, 3.6 and 3.7, DeepSeek-VL2 and Kosmos-2 number the distinct labels in sorted order, so `class_id` is set but depends on which labels appeared in this response. PaliGemma, Florence-2, Moondream, Qwen2.5-VL, Qwen3-VL and Gemini 2.0 leave `class_id` as `None`, and `sv.BoxAnnotator` and `sv.LabelAnnotator` then raise `ValueError` with their default color lookup. Pass `color_lookup=sv.ColorLookup.INDEX` or set `class_id` yourself. In both groups, pass `classes` when the ids must be stable across responses.

### Near misses need fuzzy matching

`classes` needs the exact label, and a model may write `cats`, `Cat` or a typo. [sv.edit_distance][supervision.detection.inference.vlms.edit_distance] counts the single-character edits between two strings, and [sv.fuzzy_match_index][supervision.detection.inference.vlms.fuzzy_match_index] returns the index of the first candidate, in list order, within a distance `threshold`, or `None`. The result depends on the order: with candidates `["cats", "cat"]` and threshold 1, the query `"cat"` selects index 0 although index 1 matches exactly. Pick a small `threshold`, because a large one maps unrelated words to a class: every string of up to `threshold` characters matches a candidate of the same length.

## Application

In a pipeline the parse is one line between the model call and the annotators. The model returns text, `from_vlm` returns `Detections`, and from there nothing depends on which model produced them. PaliGemma writes each box as four `<loc>` tokens on a 1024-step grid, ordered `y_min`, `x_min`, `y_max`, `x_max`, followed by the label, with boxes separated by `;`:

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

Adding `classes` keeps the known labels and gives them ids:

<!--phmdoctest-share-names-->

```python
known = sv.Detections.from_vlm(
    sv.VLM.PALIGEMMA, response, resolution_wh=(640, 480), classes=["cat", "dog"]
)
print(known.data["class_name"], known.class_id)
```

```text
['cat' 'dog'] [0 1]
```

The `bird` box is dropped. For Qwen2.5-VL the scale step is explicit. A box `[100, 50, 300, 200]` in a 500 by 400 resized image becomes `[200, 100, 600, 400]` in a 1000 by 800 original when you pass `input_wh=(500, 400)` and `resolution_wh=(1000, 800)`.

Nothing in the result is VLM specific, so visualizing is the usual annotator call.

## Case study: retail shelf, free text to class ids

Consider a shelf-audit tool that asks a Gemini model for the products on a photographed shelf and needs per-class counts. The prompt asks for a JSON list of `box_2d` and `label` pairs, which Gemini 2.5 returns with boxes on a 0 to 1000 grid in `y_min, x_min, y_max, x_max` order. The model often wraps the JSON in a Markdown code fence, and `from_vlm` accepts that. `resolution_wh` is the size of the original photo, so the boxes line up with the shelf and not with the resized copy the model saw.

The first run with `classes=["cola", "juice"]` finds fewer products than a person counts. The cause is in the labels: the model wrote `Cola` and `juices`, and `classes` matches exactly, so those boxes were dropped. Parsing without `classes` shows the raw labels, and `sv.fuzzy_match_index` with `case_sensitive=False` and a threshold of 1 maps `Cola` and `juices` onto the two classes while a label such as `bird` still finds no match and is dropped. The parsed detections then go to a `sv.BoxAnnotator` and a `sv.LabelAnnotator`, and the class ids give the per-class counts.

The decisions along the way are the lesson: choose the model, scale to the original size, decide how strict the label match is, and check what the unmatched labels were before trusting a count. The mapping code is a short list comprehension; the matching logic is the part to design.

## Pitfalls

- Boxes in the wrong place: `resolution_wh` is the size the model saw, or `(height, width)` was passed. For Qwen2.5-VL, `input_wh` is the resized size and `resolution_wh` the original.
- Missing detections: `classes` drops every detection whose label is not in the list, and the match is exact. Compare with a parse that omits `classes`.
- Without `classes`, `class_id` is `None` for six models and response-dependent sorted ids for the other six; see Labels above. Where it is `None`, the default annotators raise `ValueError`.
- `from_vlm` raises `ValueError` for an argument a model does not take, such as `classes` with Florence-2.
- `sv.fuzzy_match_index` returns the first match in list order, not the closest one.
- `supervision` does not call the model. Prompt the model for the format in the table.

## Related

- API reference: [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] and [VLM Utils](../detection/utils/vlms.md)
- Sibling guide: [Filter Detections](filter_detections.md)
