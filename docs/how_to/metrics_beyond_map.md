---
comments: true
title: Compute Detection Metrics Beyond mAP
description: Score object detections with sv.metrics.Precision, Recall, F1Score and MeanAverageRecall, compare averaging methods, read the per-class result fields and count errors with sv.ConfusionMatrix.
date_modified: 2026-12-21
---

# Compute Detection Metrics Beyond mAP

An analyst ships a car and bike detector on a street camera. The benchmark mAP looks fine. A week later the operator writes back: the screen keeps flagging empty pavement, and she suspects bikes are slipping past. The analyst opens the benchmark report and finds nothing to answer either complaint, because one number cannot say which kind of mistake the model makes.

![Animation of a confidence threshold line rising across three predictions: at 0.5 the counts are 2 true positives, 1 false positive and 1 false negative, at 0.7 the false positive is gone and precision is 1.00, at 0.85 a true positive is dropped and recall falls to 0.33](../assets/learn/metrics_beyond_map.svg){ align=center width="720" }

*Illustration on the toy data used below: raising the threshold removes false alarms and then starts to cost real detections.*

## The report that hides the threshold

Mean average precision summarizes a whole precision-recall curve in one number, which is the right tool to rank models. A deployment does not run the whole curve. It runs at one confidence threshold, and its questions are narrower: how many alarms are false, and how many objects are missed?

Here is how the filter looks on a real frame. The detections come from DETR (`facebook/detr-resnet-50`) run through [sv.Detections.from_transformers][supervision.detection.core.Detections.from_transformers], person class only.

![Two copies of the same overhead photo of people crossing a plaza, boxes drawn at confidence above 0.3 (32 people) and above 0.9 (14 people)](../assets/learn/metrics_beyond_map-1.webp){ align=center width="560" }

*The same frame filtered at two thresholds, drawn with [sv.BoxAnnotator][supervision.annotators.core.BoxAnnotator]. The photo is the supervision sample asset `people-walking.jpg`. There is no ground truth here, so the image shows the filter, not a score.*

**Metrics at a threshold answer what mAP cannot.** Each asks its own question:

- [Precision][supervision.metrics.precision.Precision] asks how many drawn boxes were right.
- [Recall][supervision.metrics.recall.Recall] asks how many real objects were found.
- [F1Score][supervision.metrics.f1_score.F1Score] balances the two.
- [MeanAverageRecall][supervision.metrics.mean_average_recall.MeanAverageRecall] asks how many objects the model finds when you keep only its top few boxes.
- [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] counts instead of scoring, and shows which classes get mixed up.

[Benchmark a Model](benchmark_a_model.md) runs a model over a dataset, computes mAP and F1 and saves per-image grids; this page explains what the other metrics mean and when to trust each one.

**Use the same confidence threshold for scores and counts.** `Precision`, `Recall`, `F1Score` and `MeanAverageRecall` apply no confidence cutoff. The three `ConfusionMatrix` factory methods (`from_detections()`, `from_tensors()` and `benchmark()`) keep predictions with `confidence >= conf_threshold`. The default is `0.3`.

1. Pick the threshold you will deploy, for example `0.5`.
2. Before calling `update()`, filter each image's predictions with `detections[detections.confidence >= 0.5]`. The matrix reads confidence as at least `float32`, so for `float16` scores filter on `detections.confidence.astype(np.float32)`.
3. Pass `conf_threshold=0.5` to the matrix method so both keep predictions at exactly `0.5`.

## Counting before scoring

The analyst builds a small case by hand to see the arithmetic: one image with three targets (two cars and a bike). The model finds one car and the bike, misses the other car and adds a stray car box where there is no object.

**Matching for precision, recall and F1** follows three rules when there are no ignored or crowd targets.

- Each prediction paired with a same-class target at or above the IoU threshold is a true positive.
- Matching is one-to-one. Two predictions cannot both claim the same target.
- Each unmatched prediction is a false positive and each unmatched target is a false negative.

| Score     | Formula                  |
| --------- | ------------------------ |
| Precision | `TP / (TP + FP)`         |
| Recall    | `TP / (TP + FN)`         |
| F1        | Harmonic mean of the two |

The three metrics report the whole `0.50:0.95` IoU range in steps of `0.05`, so the IoU threshold is not a setting; `precision_at_50` and `precision_at_75` are shortcuts into that range.

For `Precision`, `Recall` and `F1Score`, confidence does not decide which prediction claims a target; `MeanAverageRecall` differs:

- `Precision`, `Recall` and `F1Score` pair targets and predictions of the same class by descending IoU, so a lower-confidence exact box can win over a higher-confidence partial overlap.
- Those three metrics match ignored and crowd targets last, in order of confidence. `ConfusionMatrix` also applies ignore matching after ordinary assignment, including cross-class matches.
- `MeanAverageRecall` matches in order of confidence, because the cap on boxes per image is the point of the metric.

At an IoU of 0.5 the toy case is 2 true positives, 1 false positive and 1 false negative. This is the setup:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

boxes = np.array([[10, 10, 50, 50], [60, 60, 100, 100], [120, 20, 160, 60]])
stray = np.array([[200, 200, 240, 240]])
targets = [sv.Detections(xyxy=boxes, class_id=np.array([0, 0, 1]))]
found = np.vstack([boxes[[0, 2]], stray])
predictions = [
    sv.Detections(
        xyxy=found, class_id=np.array([0, 1, 0]), confidence=np.array([0.9, 0.8, 0.6])
    )
]
```

Per-class precision comes next, together with the choice of one headline number.

## One number from many classes

Per-class rows are the useful part, yet a report wants a single headline. The choice of [AveragingMethod][supervision.metrics.core.AveragingMethod] changes what that number means.

| Method               | How it combines classes                                       | Choose it when                                         |
| -------------------- | ------------------------------------------------------------- | ------------------------------------------------------ |
| `MACRO`              | Mean of eligible class scores at each IoU threshold           | A rare class matters as much as a common one           |
| `MICRO`              | Pool the TP, FP and FN of all classes, then compute one score | Overall counts matter and frequent classes should lead |
| `WEIGHTED` (default) | Mean of the class scores, weighted by each class's targets    | You want a class-aware score that still tracks volume  |

For macro precision, recall and F1, a class counts at a threshold when it has a scored target or a non-ignored prediction. If no class qualifies, the macro score is zero.

On the toy case the three methods disagree, while the per-class precision shows which class is to blame:

<!--phmdoctest-share-names-->

```python
from supervision.metrics import AveragingMethod, F1Score, Precision

precision = Precision().update(predictions, targets).compute()
print(precision.precision_per_class[:, 0].tolist())
for method in AveragingMethod:
    f1 = F1Score(averaging_method=method).update(predictions, targets).compute()
    print(method.value, round(f1.f1_50, 3))
```

```
[0.5, 1.0]
macro 0.75
micro 0.667
weighted 0.667
```

In the first printed list, row 0 is `car` (`matched_classes` is `[0, 1]`) and row 1 is `bike`. Cars have a precision of 0.5 (of two car predictions, one matches) and a recall of 0.5; bikes score 1.0 on both. The analyst now knows where the problem sits: the rare class is clean, and the common class carries both the false alarm and the miss.

**The averaging method decides what the single number means.**

| Method     | Value on the toy case                                                        |
| ---------- | ---------------------------------------------------------------------------- |
| `MACRO`    | 0.75, the mean of 0.5 and 1.0                                                |
| `MICRO`    | `2 / 3`: 2 true positives pooled against 3 predictions and 3 targets         |
| `WEIGHTED` | `2 / 3` as well: the two car targets and the one bike target get their share |

`Recall` is built the same way. The `MACRO` value of 0.75 would have looked acceptable, and `MICRO` at 0.667 sobering, so a report should name the method. `result.averaging_method` records it, and a `WEIGHTED` score is not comparable to a `MACRO` one from another report.

## Counting instead of scoring

The analyst still has to tell the operator which mistake is which. A confusion matrix does that with counts. At `conf_threshold=0.5` the toy case gives a 3 by 3 matrix:

<!--phmdoctest-share-names-->

```python
cm = sv.ConfusionMatrix.from_detections(
    predictions, targets, classes=["car", "bike"], conf_threshold=0.5
)
print(cm.matrix.astype(int).tolist())
```

```
[[1, 0, 1], [0, 1, 0], [1, 0, 0]]
```

**The confusion matrix counts.** It has `len(classes) + 1` rows and columns. Rows are the true class and columns the predicted class, in the order of `classes`. On the toy case it reads:

| True class                  | car | bike | unmatched (false negatives) |
| --------------------------- | --- | ---- | --------------------------- |
| car                         | 1   | 0    | 1                           |
| bike                        | 0   | 1    | 0                           |
| no target (false positives) | 1   | 0    | 0                           |

The car row shows one car found and one car target unmatched, and the last row shows one prediction that matched nothing.

- `from_detections()` takes a `conf_threshold` and an `iou_threshold` (default `0.5`).
- A box can match an ordinary target when they overlap and their computed IoU is at least `iou_threshold`. The matrix converts box coordinates to `float32` for these matches, so boundary results can differ from `Precision`, `Recall` and `F1Score`.
- `plot(normalize=True)` draws a heatmap.
- The class lives in the legacy metrics module, so it does not share the interface of the metrics above and has no IoU-threshold sweep.
- See [Benchmark a Model](benchmark_a_model.md#visual-benchmarking) for `ConfusionMatrix.benchmark()`, which also saves per-image grids.

### What raising the threshold does

The animation at the top shows the trade-off in miniature:

| Threshold | What goes                     | Micro precision | Recall        |
| --------- | ----------------------------- | --------------- | ------------- |
| `0.5`     | nothing                       | 0.67            | 0.67          |
| `0.7`     | the stray box                 | 1.00            | stays at 0.67 |
| `0.85`    | the bike too (confidence 0.8) | stays at 1.00   | falls to 0.33 |

At `0.7` the false-positive count falls to zero, but the missed car stays missed, because it was never predicted at all.

Precision and recall tend to move in opposite directions, though not in lockstep (dropping a false positive raises precision and leaves recall unchanged). A stricter threshold removes false alarms and cannot recover misses. The fix for the misses lies in the model or the data; the threshold only moves the balance.

| Report           | When                                                                                    |
| ---------------- | --------------------------------------------------------------------------------------- |
| Precision        | False alarms cost more                                                                  |
| Recall           | Misses cost more                                                                        |
| F1               | One number must serve                                                                   |
| Confusion matrix | You need to know which classes get mixed up                                             |
| mAP              | You compare models over all thresholds, as in [Benchmark a Model](benchmark_a_model.md) |

## When the box budget is the question

Some detectors return a fixed number of boxes per image, and the analyst wonders what a lower cap would cost. **Mean average recall is a different question.** It is recall averaged over the IoU thresholds, with the cap `k` on boxes per class in each image set to 1, 10 and 100 (the COCO convention).

- It has no `averaging_method`; it averages over classes by itself.
- Its `matched_classes` lists only classes that have scored targets.
- Its `recall_per_class` has shape `(len(max_detections), num_classes, num_iou_thresholds)`.
- A score of `-1` means there were no targets to measure against.

`mAR_at_1` can be lower than `mAR_at_10` when an image holds several objects of one class, because one box per class can find only one of them; it is equal when the extra boxes would not have matched anything.

## Reading the result and choosing what to match

### What a result holds

Each result is a dataclass. For `Precision`, `Recall` and `F1Score`:

| Field                                              | Content                                             |
| -------------------------------------------------- | --------------------------------------------------- |
| `precision_scores`, `recall_scores`, `f1_scores`   | Averaged score at each IoU threshold, shape `(10,)` |
| `precision_per_class` and the like                 | Per-class scores, shape `(num_classes, 10)`         |
| `matched_classes`                                  | The class ids that make up the rows                 |
| `small_objects`, `medium_objects`, `large_objects` | The same result for one object size, or `None`      |

For those three metrics the size buckets split on object area:

| Size   | Area                         |
| ------ | ---------------------------- |
| small  | below `32²` pixels           |
| medium | from `32²` up to below `96²` |
| large  | `96²` or more                |

`MeanAverageRecall` has its own layout:

- Its `recall_scores` is indexed by the detection cap (`max_detections`), not by IoU threshold.
- Its size buckets are inclusive at both ends, so a target whose area is exactly `32²` or `96²` counts in both neighbouring buckets.

`metric_target` and, where it exists, `averaging_method` record the settings. A result prints a summary with `print(result)`, plots with `result.plot()` and converts to a one-row table with `result.to_pandas()`; only `to_pandas()` needs `pip install "supervision[metrics]"`.

### What to match

`metric_target` selects the geometry used for IoU, the same switch as in [Benchmark a Model](benchmark_a_model.md): `MetricTarget.BOXES` (default), `MetricTarget.MASKS` or `MetricTarget.ORIENTED_BOUNDING_BOXES`. Predictions and targets must both carry that geometry; this works for all four metrics and for `ConfusionMatrix.from_detections()`.

After ordinary matching, `Precision`, `Recall`, `F1Score`, `ConfusionMatrix.from_detections()` and `ConfusionMatrix.benchmark()` check leftover predictions against ignored targets of the same class. An absorbed prediction contributes neither a true nor a false positive. Ignored targets never count as misses.

- A non-crowd target marked `data["ignore"]` can absorb one prediction that meets the IoU threshold.
- A crowd region marked `data["iscrowd"]` can absorb any number of predictions. Compare **intersection area divided by prediction area** with the same threshold. A small box fully inside the region scores `1.0` on this measure even when its IoU is low.

`MeanAverageRecall` removes ignored and crowd targets before matching. `ConfusionMatrix.from_tensors()` has no ignore flags and counts every target.

The Intersection over Smaller option, `sv.OverlapMetric.IOS`, belongs to the overlap filters such as [sv.Detections.with_nms][supervision.detection.core.Detections.with_nms], not to evaluation.

### What the metrics need as input

For `Precision`, `Recall`, `F1Score` and `MeanAverageRecall`, call `update()` once per batch with a pair of `sv.Detections` objects per image, one for predictions and one for targets. Call `compute()` for the result and `reset()` to clear the stored batches.

- `Precision`, `Recall`, `F1Score` and `MeanAverageRecall` need `class_id` on non-empty targets.
- `Precision`, `Recall` and `F1Score` also need `class_id` and `confidence` on every non-empty prediction; a missing one raises `ValueError`.
- That includes a background image with no targets, where each prediction counts as a false positive.
- `MeanAverageRecall` needs the same two fields on non-empty predictions whenever the image has targets to score, and skips those checks on an image with no targets.
- An empty prediction can omit both, because it simply misses every target.

Each [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] factory method returns an object with the counts already in `.matrix`. `from_detections()` needs `class_id` on non-empty targets and both `class_id` and `confidence` on non-empty predictions.

## What to keep

Each trap below comes with the shortest fix that works today.

| Trap                                                                                                                                       | Quick fix                                                                                                                                                                                      |
| ------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The score and the matrix use different confidence cutoffs.                                                                                 | Filter predictions with `confidence >= t` (for `float16` scores, `confidence.astype(np.float32) >= t`) before `update()` and pass `conf_threshold=t` to the matrix method.                     |
| A `WEIGHTED` score is compared with a `MACRO` one from another report.                                                                     | Set `averaging_method=` explicitly and print `result.averaging_method` next to the number.                                                                                                     |
| For `Precision`, `Recall` and `F1Score`, an unmatched prediction can put a class in `matched_classes` even if all its targets are ignored. | To keep only classes with scored targets, exclude rows flagged by either `data["ignore"]` or `data["iscrowd"]` before collecting target class IDs. Keep result rows whose IDs are in that set. |
| A class with only ignored targets and absorbed predictions is missing.                                                                     | Only scored targets and predictions contribute class IDs to these three metrics.                                                                                                               |
| The confusion matrix has no IoU sweep and does not share the result interface of the other four metrics.                                   | Call `from_detections(..., iou_threshold=t)` once per threshold and compare the `.matrix` arrays.                                                                                              |
| `metric_target=MASKS` or `ORIENTED_BOUNDING_BOXES` is used with detections that do not carry that geometry.                                | No workaround: have the model produce that geometry, or score with the default `MetricTarget.BOXES`.                                                                                           |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- An optional confidence threshold on `Precision`, `Recall` and `F1Score`, default unchanged
- Macro recall skips classes that have no targets
- A `ConfusionMatrix` result object in line with the other metrics
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- [Benchmark a Model](benchmark_a_model.md): run a model over a dataset, compute mAP and F1 and save per-image grids.
- [Filter Detections](filter_detections.md): drop low-confidence boxes before scoring.
- [Process Datasets](process_datasets.md): load, split and convert the datasets you evaluate on.
- [Cookbooks](../cookbooks.md): notebook walk-throughs, including [evaluating pose estimation](../notebooks/evaluate-pose-estimation.ipynb).
- API reference: [Precision](../metrics/precision.md), [Recall](../metrics/recall.md), [F1 Score](../metrics/f1_score.md), [Mean Average Recall](../metrics/mean_average_recall.md), [Mean Average Precision](../metrics/mean_average_precision.md), [Common Values](../metrics/common_values.md) and [ConfusionMatrix](../detection/metrics.md).
