---
comments: true
description: Fuse the detections of several models or test-time augmentation passes into one result with Weighted Box Fusion in supervision — Detections.fuse, source weights and fusion groups.
authors:
  - name: Borda
    role: Open Source Engineer, Roboflow
    github: https://github.com/borda
date_modified: 2026-11-28
---

# Fuse Detections from Several Models

This guide shows how to combine the detections of several models, or of several test-time augmentation (TTA) passes of one model, into a single result with [Detections.fuse][supervision.detection.core.Detections.fuse]. Fusion uses Weighted Box Fusion (WBF): overlapping detections of the same object become one detection whose box is a weighted average, instead of being discarded or unioned.

## Choose NMS, NMM or Fusion

All three remove duplicate detections of one object. They differ in what happens to the duplicates.

| Method                 | The duplicates                  | The fused confidence                                              | Use it when                                               |
| ---------------------- | ------------------------------- | ----------------------------------------------------------------- | --------------------------------------------------------- |
| `with_nms`             | discarded, the best box is kept | the best box's confidence                                         | one model, plain duplicates                               |
| `with_nmm`             | boxes (and masks) united        | a combination of the group's confidences                          | pieces of one object, such as objects cut by tile borders |
| `with_fusion` / `fuse` | averaged into one box           | the cluster mean; with `fuse`, a model that missed counts as zero | several models or TTA passes                              |

For native oriented boxes parsed by `from_inference` from an `oriented-object-detection` response, `with_nmm` returns the highest-confidence observed detection unchanged. It keeps that detection's box and confidence, so the result excludes any area covered only by the other members.

Whether `with_fusion` behaves like `fuse` in the table depends on what you pass:

| `with_fusion` arguments     | A missed model                                                                                    |
| --------------------------- | ------------------------------------------------------------------------------------------------- |
| `sources` and `num_models`  | Penalized, as with `fuse`                                                                         |
| none (bare `with_fusion()`) | Not penalized; the members of each cluster are averaged                                           |
| `num_models`, no `sources`  | Counts detections, not models: two overlapping boxes from one model can stand in for a missed one |

Fusion is the right choice when every source sees the whole object and the sources disagree a little about where it is. Averaging their boxes usually localizes the object better than any single source, and with `fuse` a source that missed the object lowers the fused confidence.

## Fuse the Output of Several Models

Run each model on the same image and convert each result into its own `Detections`. Pass them to `fuse` as separate arguments. Every argument is one source. The example below uses hand-written detections so it runs without any model:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

model_a = sv.Detections(
    xyxy=np.array([[100, 100, 200, 200], [300, 300, 380, 380]], dtype=float),
    confidence=np.array([0.90, 0.60]),
    class_id=np.array([0, 0]),
)
model_b = sv.Detections(
    xyxy=np.array([[104, 98, 206, 204], [500, 100, 560, 160]], dtype=float),
    confidence=np.array([0.80, 0.70]),
    class_id=np.array([0, 0]),
)

fused = sv.Detections.fuse(model_a, model_b)

assert fused.xyxy.round(1).tolist() == [
    [101.9, 99.1, 202.8, 201.9],
    [500.0, 100.0, 560.0, 160.0],
    [300.0, 300.0, 380.0, 380.0],
]
assert fused.confidence.round(2).tolist() == [0.85, 0.35, 0.3]
```

Three things happen here:

- The two boxes around the first object overlap, so they become one box. Its coordinates lie between the two inputs, closer to the more confident one.
- The fused confidence is `(0.90 + 0.80) / 2 = 0.85`, the mean over both models.
- The other two boxes were seen by one model only, so their confidence is halved: `0.70 / 2 = 0.35` and `0.60 / 2 = 0.30`. A model that missed an object counts as a zero vote.

With a list of `Detections`, unpack it: `sv.Detections.fuse(*detections_list)`.

The fused confidence is a mean, not a maximum, so it does not exceed the highest score in the cluster and is often lower. A confidence threshold that you tuned for one model or for NMS usually needs to be lowered, or applied before fusion.

### Select by agreement

The fused confidence does not tell you how many models agreed, because the member scores enter the same number. A filter such as `fused[fused.confidence > 0.5]` can drop a box that both models found with low scores, and can keep a box that only one model found, since fusion accepts scores above `1`.

To select by agreement, count the members of each cluster with [fusion_groups][supervision.detection.core.Detections.fusion_groups]. With `sources`, a cluster holds at most one detection per model:

```python
merged = sv.Detections.merge([model_a, model_b])
sources = np.repeat([0, 1], [len(model_a), len(model_b)])

fused = merged.with_fusion(num_models=2, sources=sources)
groups = merged.fusion_groups(num_models=2, sources=sources)
found_by_both = fused[np.array([len(group) for group in groups]) == 2]

assert found_by_both.confidence.round(2).tolist() == [0.85]
```

## Fuse Test-Time Augmentation Passes

Test-time augmentation runs one model on several versions of an image (shifted, zoomed, flipped) and combines the results. Map every pass's boxes back to the coordinates of the original image first, then fuse them, one `Detections` per pass:

<!--phmdoctest-skip-->

```python
import supervision as sv

# `predict_view` stands for your own code: run the model on one view of the image
# and return its detections in the coordinates of the original image
passes = [predict_view(view) for view in views]
fused = sv.Detections.fuse(*passes)
```

A pass that found nothing still counts as a source. Pass its empty `Detections` as well, so the fused confidence drops for objects that pass missed. If you leave it out, the confidence of the remaining boxes is too high.

Boxes from one pass never fuse with each other. A low-confidence near-copy cannot add a second vote to a cluster that already contains a detection from that pass, but it can still fuse with detections from other passes into another cluster. With equal source weights, only a near-copy that remains a singleton has its confidence divided by the number of passes.

## Skip Clusters That Cannot Matter

At a low model threshold every pass returns hundreds of weak detections, and each of them can start a cluster you will throw away. Pass `can_seed`, one boolean per detection, to say which detections may start a cluster:

```python
import numpy as np
import supervision as sv

demo_passes = [model_a, model_b]  # the detections from the first example
# the 0.60 detection of `model_a` is below the threshold, so it cannot start a cluster
threshold = 0.65
# one score per detection, in argument order; the leading empty array covers
# the case where every pass is empty
confidence = np.concatenate(
    [np.empty(0)] + [item.confidence for item in demo_passes if len(item)]
)
demo_fused = sv.Detections.fuse(*demo_passes, can_seed=confidence > threshold)
# without `can_seed`, the 0.60 box would form a third cluster with confidence 0.30
assert demo_fused.confidence.round(2).tolist() == [0.85, 0.35]

if len(demo_fused):
    demo_fused = demo_fused[demo_fused.confidence > threshold]
```

The other detections still join a cluster when one qualifies, so they count in its box and confidence, and are otherwise left out of the result and of `fusion_groups`. The booleans follow the detections of all inputs in argument order.

Axis-aligned fusion can be faster when most late detections do not match an existing cluster. Masks and oriented boxes accept the argument too. With `can_seed`, a weak detection can join a different cluster because it cannot start its own. The choice of seeds can therefore change which detections survive filtering.

```python
import numpy as np
import supervision as sv

pass_a = sv.Detections(
    xyxy=np.array([[0, 0, 100, 100], [40, 0, 140, 100]], dtype=float),
    confidence=np.array([0.7, 0.5]),
    class_id=np.array([0, 0]),
)
pass_b = sv.Detections(
    xyxy=np.array([[25, 0, 125, 100]], dtype=float),
    confidence=np.array([0.5]),
    class_id=np.array([0]),
)

everything = sv.Detections.fuse(pass_a, pass_b)
assert everything[everything.confidence > 0.5].confidence.tolist() == []

seeded = sv.Detections.fuse(pass_a, pass_b, can_seed=np.array([True, False, False]))
assert seeded[seeded.confidence > 0.5].confidence.round(2).tolist() == [0.6]
```

## Tune the Fusion

Every option after the detections is a keyword argument:

```python
fused = sv.Detections.fuse(
    model_a,
    model_b,
    threshold=0.6,
    class_agnostic=False,
    box_weights="uniform",
    source_weights=[2.0, 1.0],
)
```

- `threshold`: the overlap a detection must strictly exceed to join a cluster. The calculation uses the cluster's current fused mask when detections carry masks and `overlap_on` is `None` (the default) or `"mask"`. Otherwise it uses the current fused box. Raise it to keep nearby objects apart, lower it to merge sloppier boxes. Defaults to `0.5`.
- `class_agnostic`: with `True`, detections of different classes can fuse and `class_id` is ignored. Defaults to `False`, so each class is fused on its own.
- `box_weights`: `"confidence"` (the default, as in the Weighted Box Fusion paper) averages the boxes by confidence. `"uniform"` gives every box of a cluster the same weight before `source_weights` apply: a plain mean when they are unset, a source-weighted mean when they are set. Test-time augmentation passes of one model are usually averaged with `"uniform"`.
- `source_weights`: one positive number per input, in the order of the arguments. A source with weight `2.0` counts twice as much as one with `1.0` in the box average and in the confidence. Use it to trust a stronger model more. The weights are relative, so `[2.0, 1.0]` and `[1.0, 0.5]` give the same result. The exception to the box average is a cluster whose confidences are all zero: its boxes are averaged equally, whatever the source weights and `box_weights`.
- `overlap_metric` and `overlap_on`: pick IoU or IoS, and whether overlap is measured on boxes or masks. See the [with_fusion][supervision.detection.core.Detections.with_fusion] reference.

## Fuse Concatenated Detections

If you already have the detections of all sources in one `Detections`, for example from `Detections.merge`, use `with_fusion` and tell it which source produced each row:

<!--phmdoctest-share-names-->

```python
import numpy as np

merged = sv.Detections.merge([model_a, model_b])
sources = np.array([0, 0, 1, 1])  # model_a produced rows 0 and 1, model_b rows 2 and 3

fused = merged.with_fusion(num_models=2, sources=sources)
assert fused.confidence.round(2).tolist() == [0.85, 0.35, 0.3]
```

`num_models` is the number of sources, including those that found nothing, and is required with `sources`. This is what `Detections.fuse` does for you. Without `sources`, a cluster may hold several boxes of one model, and `num_models` only rescales the confidence.

## Combine the Members Yourself

[fusion_groups][supervision.detection.core.Detections.fusion_groups] returns, for each fused detection, the indices of the input rows that were fused into it. It takes the same clustering arguments as `with_fusion` (excluding `return_groups`) and clusters the detections the same way. Use it to fuse something `supervision` does not fuse for you, such as masks at another resolution or extra fields:

```python
groups = merged.fusion_groups(num_models=2, sources=sources)
assert groups == [[0, 2], [3], [1]]
```

`groups[i]` belongs to row `i` of the fused result. The first index of every group is its most confident member, the one whose `class_id` and `data` the fused detection takes. With oriented boxes, `data["xyxyxyxy"]` is the exception. It holds the fused corners.

When you need both, pass `return_groups=True` to `with_fusion` or `fuse`. The detections are clustered once and you get the fused result together with its groups. With `fuse`, the indices number the detections of all inputs in argument order:

```python
fused, groups = sv.Detections.fuse(model_a, model_b, return_groups=True)
```

## Masks and Oriented Boxes

Fusion follows the geometry the detections carry:

- Detections with masks are fused by mask overlap. Each pixel of the fused mask is kept when the members that cover it carry at least half of the cluster's weight.
- Detections with oriented boxes (`data["xyxyxyxy"]`) are fused as rotated boxes.
- Pass `overlap_on="box"` to cluster by box overlap instead of mask overlap. Boxes remain rotated when oriented coordinates are present; otherwise `xyxy` is used. With masks, this option unions the members' masks instead of applying weighted pixel voting.

`with_fusion` raises `ValueError` if nonempty detections carry both masks and oriented boxes. `Detections.fuse` first keeps only fields present in every nonempty input, so it drops masks if any nonempty input lacks them. If both masks and oriented boxes survive this step, drop one of the two before fusing.

When every input is empty, the result keeps only what the inputs share:

- Fields and `data` keys present in all inputs.
- A `metadata` key only if it also has equal values across all inputs.

The retained fields take the first input's dtypes, mask type and shape, `data` containers and corner layout.

Each `data` and `metadata` value is deep-copied when possible. A shallow copy shares nested objects if deep copying fails. If neither copy works, the result shares the original value.

## Frequently Asked Questions

### What is the difference between `with_nms`, `with_nmm` and `with_fusion`?

`with_nms` keeps the best box of each group of overlapping boxes. `with_nmm` unions the group into one box, except for native oriented boxes, where it returns the highest-confidence observed detection with its own box and confidence. `with_fusion` averages the group into one box with the mean confidence of its members; given `sources`, a source that missed the object counts as zero.

### Should I use `with_fusion` on the output of one model?

Usually no. Duplicates from one model are better removed with `with_nms`. Fusion helps when several independent views of the same object disagree a little.

### Why is the fused confidence lower than my best detection?

With `fuse`, or `with_fusion` given `sources`, it is the mean over all sources, and a source that missed the object counts as zero. Lower the confidence threshold you apply after fusion, or filter by confidence before fusing.

### How do I fuse a list of `Detections`?

Unpack it: `sv.Detections.fuse(*detections_list)`. Passing the list itself raises a `TypeError`.

## Related

- Guides: [Use Oriented Bounding Boxes](oriented_boxes.md), [Filter Detections](filter_detections.md), [Detect Small Objects](detect_small_objects.md)
- API reference: [IoU and NMS](../detection/utils/iou_and_nms.md), [Detections](../detection/core.md)

## Author

- [Borda](https://github.com/borda) — Open Source Engineer, Roboflow
