---
comments: true
title: Compute Detection Metrics Beyond mAP
description: Score object detections with sv.metrics.Precision, Recall, F1Score and MeanAverageRecall, compare averaging methods, read the per-class result fields and count errors with sv.ConfusionMatrix.
date_modified: 2026-12-18
---

# Compute Detection Metrics Beyond mAP

## Why It Matters

Mean average precision summarizes a whole precision-recall curve in one number. That is the right tool to rank models, but it hides the question a deployment asks: at the confidence threshold I ship, how many alarms are false and how many objects do I miss? A model with a good mAP can still flood an operator with stray boxes, or quietly skip a rare class.

Four metrics answer the narrower questions. [Precision][supervision.metrics.precision.Precision] asks how many of the drawn boxes were right. [Recall][supervision.metrics.recall.Recall] asks how many of the real objects were found. [F1Score][supervision.metrics.f1_score.F1Score] balances the two. [MeanAverageRecall][supervision.metrics.mean_average_recall.MeanAverageRecall] asks how many objects the model finds when you keep only its top few boxes. [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] counts instead of scoring, and shows which classes get mixed up.

[Benchmark a Model](benchmark_a_model.md) shows how to run a model over a dataset, compute mAP and F1 and save per-image grids. This page explains what the other metrics mean and when to trust each one.

## Core Principles

**Every score starts from matching.** A prediction is a true positive when it overlaps a target of the same class by at least the IoU threshold. Matching is one-to-one: each target is claimed by at most one prediction, so two predictions that overlap the same target above the threshold cannot both be true positives, and the extra one is a false positive. A prediction with no such target is a false positive; a target with no such prediction is a false negative. Precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, and F1 is their harmonic mean. The three metrics report the whole `0.50:0.95` IoU range in steps of `0.05`, so the IoU threshold is not a setting; `precision_at_50` and `precision_at_75` are shortcuts into that range.

**What the metrics need as input.** All of them take `sv.Detections`, one pair of predictions and targets per image, and call `update()` any number of times (for example once per batch) before `compute()`; `reset()` clears what was stored. `Precision`, `Recall`, `F1Score` and `MeanAverageRecall` need `class_id` on non-empty targets, and on the predictions when there are any (an image with no targets to score is not checked); non-empty predictions also need `confidence`, and a missing one raises `ValueError`. An empty prediction can omit both, because it simply misses every target. [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] is stricter: `from_detections()` needs `class_id` on predictions and targets and `confidence` on predictions, even when they are empty.

**Confidence is not a threshold.** None of the metrics applies a confidence threshold, so filter low-scoring predictions yourself, for example with `detections[detections.confidence > 0.5]`, before calling `update()`. `ConfusionMatrix.from_detections()` is the exception: it applies its `conf_threshold` (default `0.3`). Confidence also does not decide which prediction claims a target. `Precision`, `Recall` and `F1Score` pair targets and predictions of the same class by descending IoU, so a lower-confidence exact box can win over a higher-confidence partial overlap; only ignored and crowd targets are matched last, from the predictions left over, in order of confidence. `MeanAverageRecall` matches in order of confidence, because the cap on boxes per image is the point of the metric.

**Averaging decides what the single number means.** Per-class scores become one number through an [AveragingMethod][supervision.metrics.core.AveragingMethod] choice, and the table compares the three values.

| Method               | How it combines classes                                       | Choose it when                                         |
| -------------------- | ------------------------------------------------------------- | ------------------------------------------------------ |
| `MACRO`              | Plain mean of the class scores, every class counts equally    | A rare class matters as much as a common one           |
| `MICRO`              | Pool the TP, FP and FN of all classes, then compute one score | Overall counts matter and frequent classes should lead |
| `WEIGHTED` (default) | Mean of the class scores, weighted by each class's targets    | You want a class-aware score that still tracks volume  |

**What a result holds.** Each result is a dataclass. The averaged score at each IoU threshold has shape `(10,)` (`precision_scores`, `recall_scores`, `f1_scores`); the per-class scores have shape `(num_classes, 10)` (`precision_per_class` and the like), with `matched_classes` naming the class ids that make up the rows. `small_objects`, `medium_objects` and `large_objects` hold the same result for one object size, or `None`; the buckets split on object area, below `32²` pixels small, from `32²` up to below `96²` medium, `96²` or more large. `metric_target` and `averaging_method` record the settings. A result prints a summary with `print(result)`, plots with `result.plot()` and converts to a one-row table with `result.to_pandas()`; only `to_pandas()` needs `pip install "supervision[metrics]"`.

**What to match.** `metric_target` selects the geometry used for IoU, the same switch as in [Benchmark a Model](benchmark_a_model.md): `MetricTarget.BOXES` (default), `MetricTarget.MASKS` or `MetricTarget.ORIENTED_BOUNDING_BOXES`. Predictions and targets must both carry that geometry; this works for all four metrics and for `ConfusionMatrix.from_detections()`. Matching uses IoU, with one exception in `Precision`, `Recall` and `F1Score`: a crowd target divides the intersection by the prediction's own area, so a small prediction inside a large crowd region counts as matched however low its IoU. `MeanAverageRecall` removes crowd and ignored targets before matching, and `ConfusionMatrix` uses ordinary IoU. The Intersection over Smaller option, `sv.OverlapMetric.IOS`, belongs to the overlap filters such as [sv.Detections.with_nms][supervision.detection.core.Detections.with_nms], not to evaluation.

**Mean average recall is a different question.** It is recall averaged over the IoU thresholds, with the cap `k` on boxes per class in each image set to 1, 10 and 100 (the COCO convention). It has no `averaging_method`; it averages over classes by itself, and its `matched_classes` lists only classes that have targets. Its `recall_per_class` has shape `(len(max_detections), num_classes, num_iou_thresholds)`, and a score of `-1` means there were no targets to measure against. Use it when a detector returns a fixed number of boxes per image and you want to see how much a lower cap costs. `mAR_at_1` can be lower than `mAR_at_10` when an image holds several objects of one class, because one box per class can find only one of them; it is equal when the extra boxes would not have matched anything.

**The confusion matrix counts.** It has `len(classes) + 1` rows and columns. Rows are the true class and columns the predicted class, in the order of `classes`. The extra last column counts targets that no prediction matched (false negatives), and the extra last row counts predictions that matched no target (false positives). `from_detections()` takes a `conf_threshold` and an `iou_threshold` (default `0.5`), and `plot(normalize=True)` draws a heatmap. The class lives in the legacy metrics module, so it does not share the interface of the metrics above and has no IoU-threshold sweep; see [Benchmark a Model](benchmark_a_model.md#visual-benchmarking) for `ConfusionMatrix.benchmark()`, which also saves per-image grids.

## Application

A common order of work is: pick the confidence threshold you will deploy, filter the predictions with it, and then read the metrics at that operating point. Precision and recall tend to trade off as the threshold changes, though not always in lockstep (dropping a false positive raises precision and leaves recall unchanged), so report both, or F1 when one number must serve. Report precision when false alarms cost more, recall when misses cost more, and a confusion matrix when you need to know which classes get mixed up. Report mAP, as in [Benchmark a Model](benchmark_a_model.md), when you compare models over all thresholds.

The code below builds one image with three targets (two cars and a bike). The model finds one car and the bike, misses the other car and adds a stray car box where there is no object.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv
from supervision.metrics import F1Score, Precision, Recall

boxes = np.array([[10, 10, 50, 50], [60, 60, 100, 100], [120, 20, 160, 60]])
stray = np.array([[200, 200, 240, 240]])
targets = [sv.Detections(xyxy=boxes, class_id=np.array([0, 0, 1]))]
predictions = [
    sv.Detections(
        xyxy=np.vstack([boxes[[0, 2]], stray]),
        class_id=np.array([0, 1, 0]),
        confidence=np.array([0.9, 0.8, 0.6]),
    )
]
```

At an IoU of 0.5 that is 2 true positives, 1 false positive and 1 false negative. The per-class scores show where the problem sits:

<!--phmdoctest-share-names-->

```python
precision = Precision().update(predictions, targets).compute()
print(precision.matched_classes.tolist())
print(precision.precision_per_class[:, 0].tolist())
```

```
[0, 1]
[0.5, 1.0]
```

Row 0 is `car`, row 1 is `bike`. Cars have a precision of 0.5 (of two car predictions, one matches) and a recall of 0.5; bikes score 1.0 on both. The averaging method then decides the headline number:

<!--phmdoctest-share-names-->

```python
from supervision.metrics import AveragingMethod

for method in AveragingMethod:
    f1 = F1Score(averaging_method=method).update(predictions, targets).compute()
    print(method.value, round(f1.f1_50, 3))
```

```
macro 0.75
micro 0.667
weighted 0.667
```

Macro is the mean of 0.5 and 1.0. Micro pools 2 true positives against 3 predictions and 3 targets, so `2 / 3`. Weighted gives the two car targets and the one bike target their share, and lands on `2 / 3` as well. `Recall` is built the same way.

## Case Study: A Good mAP and an Annoyed Operator

A team ships a car and bike detector on a street camera. The benchmark mAP looks fine, yet the operator complains about alarms with nothing in them, and the team suspects bikes are missed. The mAP cannot say which, because it integrates over every confidence threshold while the deployment uses one.

The team fixes the deployed threshold, filters the predictions with it and computes `Precision` and `Recall` per class. In the toy data above, the per-class rows show the pattern: the rare class (bike) is clean, and the common class (car) carries both the false alarm and the miss. The `MACRO` average of 0.75 would have looked acceptable and `MICRO` of 0.667 sobering; the per-class rows are what point at cars.

A confusion matrix at `conf_threshold=0.5` confirms it with counts: the car row has one car found and one car target unmatched, and the last row has one prediction that matched nothing. Raising the threshold to `0.7` drops the stray box, so the false-positive count falls to zero, but the missed car stays missed, because it was never predicted at all. That is the trade-off in miniature: a stricter threshold removes false alarms and cannot recover misses. The fix for the misses lies in the model or the data, and the threshold only moves the balance.

<!--phmdoctest-share-names-->

```python
matrix = sv.ConfusionMatrix.from_detections(
    predictions=predictions,
    targets=targets,
    classes=["car", "bike"],
    conf_threshold=0.5,
)
print(matrix.matrix)
```

```
[[1 0 1]
 [0 1 0]
 [1 0 0]]
```

## Pitfalls

- Passing unfiltered predictions and expecting the metric to apply your deployment threshold. Only `ConfusionMatrix.from_detections()` does.
- Comparing a `WEIGHTED` score to a `MACRO` one from another report. The averaging method changes the number; `result.averaging_method` records it.
- Reading `matched_classes` as "classes with targets". For `Precision`, `Recall` and `F1Score` it holds the class ids that appear in either the predictions or the targets, so a class seen only in predictions has a score of `0.0`. A class that appears only in ignored entries, such as a crowd target and the prediction that matches it, is excluded from scoring and can be missing. `MeanAverageRecall` lists only classes that have targets.
- Expecting the confusion matrix to sweep IoU or to share the result interface of the other four metrics.
- Calling `ConfusionMatrix.from_detections()` with predictions that lack `class_id` or `confidence`; unlike the other metrics, it needs both even for empty predictions.
- Using `metric_target=MASKS` or `ORIENTED_BOUNDING_BOXES` with detections that do not carry that geometry.

## Related

- [Benchmark a Model](benchmark_a_model.md): run a model over a dataset, compute mAP and F1 and save per-image grids.
- API reference: [Precision](../metrics/precision.md), [Recall](../metrics/recall.md), [F1 Score](../metrics/f1_score.md), [Mean Average Recall](../metrics/mean_average_recall.md), [Mean Average Precision](../metrics/mean_average_precision.md), [Common Values](../metrics/common_values.md) and [ConfusionMatrix](../detection/metrics.md).
