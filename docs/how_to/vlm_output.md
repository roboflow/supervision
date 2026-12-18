---
comments: true
title: Parse Vision-Language Model Responses into Detections
description: Turn the text or dict a vision-language model returns into sv.Detections with sv.Detections.from_vlm and the sv.VLM enum, scale boxes with resolution_wh, keep known classes with classes, and match model text to class names with sv.edit_distance and sv.fuzzy_match_index.
date_modified: 2026-12-18
---

# Parse Vision-Language Model Responses into Detections

A vision-language model (VLM) answers an image prompt with text: a JSON list, a string of location tokens or a caption with grounded phrases. [sv.Detections.from_vlm][supervision.detection.core.Detections.from_vlm] parses that answer into [sv.Detections][supervision.detection.core.Detections] with boxes in pixel coordinates and the label text in `detections.data`. The [sv.VLM][supervision.detection.inference.vlm.VLM] enum names the model whose output format to read.

`supervision` only parses the response. Your own code calls the model, with its own library, key or hardware. Every example below uses a response written by hand in the format the model returns, so the code runs offline and needs no model library. Replace the string with the real response when you call a model.

## Parse a Response

Pass the model, the response and the size of the image the model looked at. PaliGemma writes each box as four `<loc>` tokens on a 1024-step grid, ordered `y_min`, `x_min`, `y_max`, `x_max`, followed by the label. Boxes are separated by `;`.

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

print(detections.xyxy)
print(detections.data["class_name"])
print(detections.class_id)
```

```text
[[160.    120.    480.    360.   ]
 [375.     46.875 562.5   234.375]
 [  0.      0.     62.5    46.875]]
['cat' 'dog' 'bird']
None
```

`xyxy` holds `[x_min, y_min, x_max, y_max]` per detection. The label text is in `detections.data["class_name"]`, the key stored in `CLASS_NAME_DATA_FIELD` of `supervision.config`. `class_id` is `None` here because no class list was given.

## Choose the Model

`vlm` takes a member of `sv.VLM` or its lowercase string value, so `sv.VLM.PALIGEMMA` and `"paligemma"` are the same. `sv.VLM.from_value` accepts either, and `sv.VLM.list()` returns every value.

<!--phmdoctest-share-names-->

```python
print(sv.VLM.list())
print(sv.VLM.from_value("Florence_2"))
```

```text
['paligemma', 'florence_2', 'qwen_2_5_vl', 'qwen_3_vl', 'deepseek_vl_2', 'gemini_2_0', 'gemini_2_5', 'gemini_3_5', 'gemini_3_6', 'gemini_3_7', 'moondream', 'kosmos_2']
VLM.FLORENCE_2
```

Each model has one response type and its own arguments. `from_vlm` raises `ValueError` for an unknown model, a response of the wrong type, a missing required argument or an argument the model does not take.

| Model                          | `sv.VLM` member                                               | Response                      | Required arguments          | Optional  |
| ------------------------------ | ------------------------------------------------------------- | ----------------------------- | --------------------------- | --------- |
| PaliGemma, PaliGemma 2         | `PALIGEMMA`                                                   | `str` of `<loc>` tokens       | `resolution_wh`             | `classes` |
| Florence-2                     | `FLORENCE_2`                                                  | `dict` keyed by the task      | `resolution_wh`             |           |
| Qwen2.5-VL                     | `QWEN_2_5_VL`                                                 | `str` with a JSON list        | `resolution_wh`, `input_wh` | `classes` |
| Qwen3-VL                       | `QWEN_3_VL`                                                   | `str` with a JSON list        | `resolution_wh`             | `classes` |
| Google Gemini 2.0, 2.5 and 3.5 | `GOOGLE_GEMINI_2_0`, `GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5` | `str` with a JSON list        | `resolution_wh`             | `classes` |
| Google Gemini 3.6 and 3.7      | `GOOGLE_GEMINI_3_6`, `GOOGLE_GEMINI_3_7`                      | `str` with a JSON object      | `resolution_wh`             | `classes` |
| DeepSeek-VL2                   | `DEEPSEEK_VL_2`                                               | `str` with `<\|det\|>` tokens | `resolution_wh`             | `classes` |
| Kosmos-2                       | `KOSMOS_2`                                                    | `(caption, entities)` `tuple` | `resolution_wh`             | `classes` |
| Moondream                      | `MOONDREAM`                                                   | `dict` with `objects`         | `resolution_wh`             |           |

Gemini 2.5 and the 3.x models can also return segmentation masks, which land in `detections.mask`. The API page of [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] lists the response format of the models, and the tabs below show a runnable example for each of Florence-2, Gemini, Kosmos-2 and Moondream.

## Scale Boxes with `resolution_wh`

`resolution_wh` is the `(width, height)` of the image you want boxes for. Most models report boxes on a fixed grid or as fractions of the image (PaliGemma uses 1024 steps, Gemini and Qwen3-VL use 0 to 1000, Moondream and Kosmos-2 use 0 to 1), and `from_vlm` rescales them to this size. Use the size of the original image, and your boxes line up with it.

Qwen2.5-VL is different. It reports pixel coordinates of the resized image it saw, so pass that size as `input_wh` and the size of your image as `resolution_wh`.

<!--phmdoctest-share-names-->

```python
qwen_response = """[
    {"bbox_2d": [100, 50, 300, 200], "label": "cat"},
    {"bbox_2d": [10, 20, 60, 90], "label": "kitten"}
]"""

detections = sv.Detections.from_vlm(
    sv.VLM.QWEN_2_5_VL,
    qwen_response,
    input_wh=(500, 400),
    resolution_wh=(1000, 800),
)

print(detections.xyxy)
```

```text
[[200. 100. 600. 400.]
 [ 20.  40. 120. 180.]]
```

## Keep Known Classes with `classes`

A VLM answers in free text, so it may return labels you did not ask for. Pass `classes` to keep only detections whose label equals a name in the list, and to set `class_id` to that name's position in the list. The match is exact and case-sensitive.

<!--phmdoctest-share-names-->

```python
detections = sv.Detections.from_vlm(
    sv.VLM.PALIGEMMA,
    response,
    resolution_wh=(640, 480),
    classes=["cat", "dog"],
)

print(detections.data["class_name"])
print(detections.class_id)
```

```text
['cat' 'dog']
[0 1]
```

The `bird` box is dropped. Florence-2 and Moondream take no `classes`, and `from_vlm` raises `ValueError` when you pass one.

Without `classes`, a model with no label in its response has no `class_id`. Some parsers number the distinct labels in sorted order, as Kosmos-2 does in the example below, so do not rely on `class_id` unless you pass `classes`.

## Other Models

Each tab shows a hand-written response in the model's format.

=== "Florence-2"

    The response is the `dict` the Florence-2 processor returns from `post_process_generation`, with one task as the key. Supported tasks include `<OD>`, `<CAPTION_TO_PHRASE_GROUNDING>`, `<OPEN_VOCABULARY_DETECTION>`, `<OCR_WITH_REGION>` and the two segmentation tasks. Boxes are already in pixels of the image the model saw, so `resolution_wh` only matters for segmentation and region tasks.

    ```python
    florence_response = {
        "<OD>": {
            "bboxes": [[34.2, 160.1, 597.4, 371.0], [371.5, 148.8, 405.2, 330.0]],
            "labels": ["car", "door"],
        }
    }

    detections = sv.Detections.from_vlm(
        sv.VLM.FLORENCE_2, florence_response, resolution_wh=(640, 480)
    )

    print(detections.xyxy.round(1))
    print(detections.data["class_name"])
    ```

    ```text
    [[ 34.2 160.1 597.4 371. ]
     [371.5 148.8 405.2 330. ]]
    ['car' 'door']
    ```

=== "Gemini"

    Gemini 2.0, 2.5 and 3.5 return a JSON list where `box_2d` is `[y_min, x_min, y_max, x_max]` on a 0 to 1000 grid. Gemini 3.6 and 3.7 return a JSON object with a `boxes` list in the same box format. Ask the model for exactly this format in your prompt. A Markdown code fence around the JSON, which models often add, is accepted.

    ```python
    gemini_response = """[
        {"box_2d": [200, 100, 800, 500], "label": "cat"},
        {"box_2d": [100, 600, 500, 950], "label": "dog"}
    ]"""

    detections = sv.Detections.from_vlm(
        sv.VLM.GOOGLE_GEMINI_2_5, gemini_response, resolution_wh=(640, 480)
    )

    print(detections.xyxy)
    print(detections.data["class_name"])
    ```

    ```text
    [[ 64.  96. 320. 384.]
     [384.  48. 608. 240.]]
    ['cat' 'dog']
    ```

=== "Kosmos-2"

    The response is the `(caption, entities)` pair that the processor's `post_process_generation` returns. Each entity is a phrase, its position in the caption and its boxes as fractions of the image. An entity with several boxes gives one detection per box.

    ```python
    kosmos_response = (
        "A cat and a dog.",
        [
            ("A cat", (0, 5), [(0.1, 0.2, 0.5, 0.9)]),
            ("a dog", (10, 15), [(0.5, 0.1, 0.9, 0.8)]),
        ],
    )

    detections = sv.Detections.from_vlm(
        sv.VLM.KOSMOS_2, kosmos_response, resolution_wh=(640, 480)
    )

    print(detections.xyxy)
    print(detections.data["class_name"])
    print(detections.class_id)
    ```

    ```text
    [[ 64.  96. 320. 432.]
     [320.  48. 576. 384.]]
    ['A cat' 'a dog']
    [0 1]
    ```

=== "Moondream"

    The response is a `dict` with an `objects` list. Boxes are fractions of the image. Moondream gives no label, so `class_name` stays empty and the detections carry no `data`.

    ```python
    moondream_response = {
        "objects": [{"x_min": 0.1, "y_min": 0.2, "x_max": 0.5, "y_max": 0.9}]
    }

    detections = sv.Detections.from_vlm(
        sv.VLM.MOONDREAM, moondream_response, resolution_wh=(640, 480)
    )

    print(detections.xyxy)
    print(detections.data)
    ```

    ```text
    [[ 64.  96. 320. 432.]]
    {}
    ```

Qwen3-VL takes the same JSON list as Qwen2.5-VL without `input_wh`. DeepSeek-VL2 returns `<|ref|>label<|/ref|><|det|>[[x1, y1, x2, y2]]<|/det|>` tokens on a 0 to 999 grid. The API page of [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] has a runnable example for each.

## Match Model Text to Class Names

`classes` needs the exact label. A model may write `cats`, `Cat` or a typo, and those detections are dropped. [sv.edit_distance][supervision.detection.inference.vlms.edit_distance] counts the single-character edits between two strings, and [sv.fuzzy_match_index][supervision.detection.inference.vlms.fuzzy_match_index] returns the index of the first candidate, in list order, within a distance `threshold`, or `None`. The result depends on the order: with candidates `["cats", "cat"]` and threshold 1, the query `"cat"` selects index 0 although index 1 matches exactly.

<!--phmdoctest-share-names-->

```python
print(sv.edit_distance("gramophon", "gramophone"))
print(sv.edit_distance("Cat", "cat"))
print(sv.edit_distance("Cat", "cat", case_sensitive=False))

classes = ["cat", "dog"]
print(sv.fuzzy_match_index(classes, "dogg", threshold=1))
print(sv.fuzzy_match_index(classes, "bird", threshold=1))
```

```text
1
1
0
1
None
```

Parse without `classes`, then map each label to the first class within `threshold` yourself and keep the detections that matched. A label with no match inside `threshold` is dropped, as `classes` does for an exact miss.

<!--phmdoctest-share-names-->

```python
import numpy as np

fuzzy_response = (
    "<loc0256><loc0256><loc0768><loc0768> Cat ; "
    "<loc0100><loc0600><loc0500><loc0900> dogg ; "
    "<loc0000><loc0000><loc0100><loc0100> bird"
)
detections = sv.Detections.from_vlm(
    sv.VLM.PALIGEMMA, fuzzy_response, resolution_wh=(640, 480)
)

matches = [
    sv.fuzzy_match_index(classes, str(name), threshold=1, case_sensitive=False)
    for name in detections.data["class_name"]
]
keep = np.array([match is not None for match in matches])

matched = detections[keep]
matched.class_id = np.array([match for match in matches if match is not None])

print(matched.class_id)
print([classes[class_id] for class_id in matched.class_id])
```

```text
[0 1]
['cat', 'dog']
```

Pick a small `threshold`. A large one maps unrelated words to a class, since every string of up to `threshold` characters matches a candidate of the same length.

## Visualize

Parsed detections go to any annotator. This example draws the label text on a blank image.

<!--phmdoctest-share-names-->

```python
import numpy as np

scene = np.zeros((480, 640, 3), dtype=np.uint8)

annotated = sv.BoxAnnotator().annotate(scene.copy(), matched)
annotated = sv.LabelAnnotator().annotate(
    annotated, matched, labels=[classes[class_id] for class_id in matched.class_id]
)

assert (annotated != scene).any()
print(annotated.shape)
```

```text
(480, 640, 3)
```

## Frequently Asked Questions

### Does supervision call the model?

No. `from_vlm` only parses a response you already have. Call the model with its own library and pass the result.

### Which response format does each model need?

The one in the [table above](#choose-the-model). Prompt the model to answer in that format: a JSON list for Qwen and Gemini 2.0, 2.5 and 3.5, a JSON object for Gemini 3.6 and 3.7, location tokens for PaliGemma, a grounding prompt for Kosmos-2. The prompt hints on the [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] API page show prompts that work.

### Why are my boxes in the wrong place?

`resolution_wh` is probably the size the model saw rather than the size of your image, or you passed `(height, width)`. For Qwen2.5-VL, `input_wh` is the resized image size and `resolution_wh` the original.

### Why are some detections missing?

`classes` drops every detection whose label is not in the list, and the match is exact. Compare with a parse that omits `classes`, and use `sv.fuzzy_match_index` to map near misses.

### Where is the class name stored?

In `detections.data["class_name"]`, an array aligned with `xyxy`. `sv.LabelAnnotator` uses it for labels when you pass no `labels`. Models that report no class ids, such as PaliGemma without `classes`, leave `class_id` as `None`, and `sv.BoxAnnotator` and `sv.LabelAnnotator` then raise `ValueError` with their default color lookup. Pass `color_lookup=sv.ColorLookup.INDEX` or set `class_id` first, as the examples above do.

## Related

- API reference: [Detections.from_vlm][supervision.detection.core.Detections.from_vlm] and [VLM Utils](../detection/utils/vlms.md)
