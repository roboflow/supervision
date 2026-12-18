---
comments: true
title: Compute Detection Metrics Beyond mAP
description: Score object detections with sv.metrics.Precision, Recall, F1Score and MeanAverageRecall, compare averaging methods, read the per-class result fields and count errors with sv.ConfusionMatrix.
date_modified: 2026-12-18
---

# Compute Detection Metrics Beyond mAP

Mean average precision summarizes a whole precision-recall curve in one number. Sometimes you need a different question answered: of the boxes the model drew, how many were right ([Precision][supervision.metrics.precision.Precision]); of the objects in the image, how many did it find ([Recall][supervision.metrics.recall.Recall]); how the two balance ([F1Score][supervision.metrics.f1_score.F1Score]); and how many objects the model finds when you only keep its top few boxes ([MeanAverageRecall][supervision.metrics.mean_average_recall.MeanAverageRecall]). [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] then shows which classes get confused with which.

[Benchmark a Model](benchmark_a_model.md) shows how to run a model over a dataset, compute mAP and F1 and save per-image grids. This page uses small hand-made detections so every number can be checked by hand, and focuses on what each result contains.

Plotting works with the base install. Only pandas export needs the optional extra:

```bash
pip install "supervision[metrics]"
```

## Prepare Predictions and Targets

Every metric takes `sv.Detections` for predictions and targets, one pair per image. `Precision`, `Recall`, `F1Score` and `MeanAverageRecall` need `class_id` on the targets, and on the predictions when there are any; non-empty predictions also need `confidence`, and a missing one raises `ValueError`. An empty prediction can omit both, because it simply misses every target. [sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] is stricter: `from_detections()` needs `class_id` on predictions and targets and `confidence` on predictions, even when they are empty. `MeanAverageRecall` matches predictions to targets in order of confidence, while `Precision`, `Recall` and `F1Score` pair targets and predictions of the same class by descending IoU. In those three, ignored and crowd targets are matched last, from the predictions left over, in order of confidence. None of them applies a confidence threshold, so filter low-scoring predictions yourself if your deployment does.

The data below has two images and two classes (`0` for `car`, `1` for `bike`). It was built so that the answers are easy to follow:

- Image 1: three targets (two cars, one bike). The model finds both cars, but one box is slightly off, finds the bike, and adds a car box where there is no object.
- Image 2: two bike targets. The model finds one, misses the other, and adds a car box where there is no object.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

targets = [
    sv.Detections(
        xyxy=np.array([[10, 10, 50, 50], [60, 60, 100, 100], [120, 20, 160, 60]]),
        class_id=np.array([0, 0, 1]),
    ),
    sv.Detections(
        xyxy=np.array([[20, 20, 60, 60], [80, 10, 120, 50]]),
        class_id=np.array([1, 1]),
    ),
]
predictions = [
    sv.Detections(
        xyxy=np.array(
            [
                [10, 10, 50, 50],
                [62, 62, 100, 100],
                [200, 200, 240, 240],
                [120, 20, 160, 60],
            ]
        ),
        class_id=np.array([0, 0, 0, 1]),
        confidence=np.array([0.95, 0.80, 0.60, 0.90]),
    ),
    sv.Detections(
        xyxy=np.array([[22, 22, 62, 62], [200, 200, 240, 240]]),
        class_id=np.array([1, 0]),
        confidence=np.array([0.85, 0.70]),
    ),
]
```

Counted at an IoU threshold of 0.5, that is 4 true positives (2 cars, 2 bikes), 2 false positives (both stray car boxes) and 1 false negative (the missed bike).

## Precision, Recall and F1 Score

The three metrics share one interface. Create the metric, pass the lists with `update()`, and call `compute()`. `update()` can be called many times, for example once per batch, before `compute()`; `reset()` clears what was stored.

<!--phmdoctest-share-names-->

```python
from supervision.metrics import F1Score, Precision, Recall

precision = Precision().update(predictions, targets).compute()
recall = Recall().update(predictions, targets).compute()
f1 = F1Score().update(predictions, targets).compute()

print(round(precision.precision_at_50, 3))
print(round(recall.recall_at_50, 3))
print(round(f1.f1_50, 3))
```

```
0.8
0.8
0.747
```

The default averaging method is `WEIGHTED`, so these are class scores weighted by the number of targets per class (see [Choose an Averaging Method](#choose-an-averaging-method)). Each result is a dataclass. The score is computed at ten IoU thresholds, `0.50` to `0.95` in steps of `0.05`, and a result holds:

| Field                                                                  | Meaning                                                           |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `precision_scores`, `recall_scores`, `f1_scores`                       | The averaged score at each IoU threshold, shape `(10,)`           |
| `precision_per_class`, `recall_per_class`, `f1_per_class`              | The score per class and threshold, shape `(num_classes, 10)`      |
| `iou_thresholds`                                                       | The ten thresholds                                                |
| `matched_classes`                                                      | The class ids that make up the rows of the per-class array        |
| `precision_at_50`, `precision_at_75` (`recall_at_…`, `f1_50`, `f1_75`) | Shortcuts for the scores at IoU 0.5 and 0.75                      |
| `small_objects`, `medium_objects`, `large_objects`                     | The same result computed only for objects of that size, or `None` |
| `metric_target`, `averaging_method`                                    | The settings the result was computed with                         |

The size buckets split on object area: below `32²` pixels is small, from `32²` up to below `96²` is medium and `96²` or more is large.

<!--phmdoctest-share-names-->

```python
print(precision.matched_classes.tolist())
print([round(float(t), 2) for t in precision.iou_thresholds])
print(precision.precision_scores.round(3).tolist())
print(precision.precision_per_class.round(3).tolist())
```

```
[0, 1]
[0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
[0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.5, 0.5, 0.4]
[[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5]]
```

Row 0 is `car` and row 1 is `bike`. Cars have a precision of 0.5: of four car predictions (two real, two stray), two match. Bikes have a precision of 1.0 up to an IoU of 0.8, because both bike boxes overlap their targets well. The scores fall at 0.85 and above because one bike box overlaps its target with an IoU of about 0.82. Recall tells the opposite story for bikes, since one bike target was never found:

<!--phmdoctest-share-names-->

```python
print(recall.recall_per_class.round(3).tolist()[1])
```

```
[0.667, 0.667, 0.667, 0.667, 0.667, 0.667, 0.667, 0.333, 0.333, 0.333]
```

All three results print a readable summary with `print(result)`, plot as a bar chart with `result.plot()` and convert to a one-row table with `result.to_pandas()`. Only `to_pandas()` needs the `metrics` extra.

### Choose an Averaging Method

The averaging method decides how per-class scores become one number. Pass it to the metric with `averaging_method`; the values are [AveragingMethod][supervision.metrics.core.AveragingMethod].

- `MACRO`: the plain mean of the class scores, so every class counts equally, however rare.
- `MICRO`: pool the true positives, false positives and false negatives of all classes, then compute one score. Frequent classes dominate.
- `WEIGHTED`: the mean of the class scores, weighted by each class's number of targets. This is the default.

<!--phmdoctest-share-names-->

```python
from supervision.metrics import AveragingMethod

for method in AveragingMethod:
    p = Precision(averaging_method=method).update(predictions, targets).compute()
    r = Recall(averaging_method=method).update(predictions, targets).compute()
    f = F1Score(averaging_method=method).update(predictions, targets).compute()
    print(
        method.value,
        round(p.precision_at_50, 3),
        round(r.recall_at_50, 3),
        round(f.f1_50, 3),
    )
```

```
macro 0.75 0.833 0.733
micro 0.667 0.8 0.727
weighted 0.8 0.8 0.747
```

Precision differs the most here. Macro averages the car precision of 0.5 and the bike precision of 1.0. Micro counts 4 true positives of 6 predictions, `4 / 6`. Weighted gives the 3 bike targets more weight than the 2 car targets. Use `MACRO` when a rare class matters as much as a common one, and `MICRO` or `WEIGHTED` when overall counts matter more.

### Choose What to Match

`metric_target` selects the geometry used to compute IoU, the same switch as in [Benchmark a Model](benchmark_a_model.md): `MetricTarget.BOXES` (default), `MetricTarget.MASKS` or `MetricTarget.ORIENTED_BOUNDING_BOXES`. Both predictions and targets must carry that geometry. The IoU threshold is not a setting: the metrics always report the whole `0.50:0.95` range. Matching uses IoU, with one exception: a crowd target divides the intersection by the prediction's own area, so a small prediction inside a large crowd region counts as matched however low its IoU. The Intersection over Smaller option, `sv.OverlapMetric.IOS`, belongs to the overlap filters such as [sv.Detections.with_nms][supervision.detection.core.Detections.with_nms], not to evaluation.

## Mean Average Recall

[MeanAverageRecall][supervision.metrics.mean_average_recall.MeanAverageRecall] answers a different question than recall: how many objects does the model find if you keep only its `k` most confident boxes per class in each image? It is the recall averaged over the IoU thresholds, with `k` set to 1, 10 and 100 (the COCO convention). It has no `averaging_method`; it averages over classes by itself.

<!--phmdoctest-share-names-->

```python
from supervision.metrics import MeanAverageRecall

mar = MeanAverageRecall().update(predictions, targets).compute()

print(round(mar.mAR_at_1, 3), round(mar.mAR_at_10, 3), round(mar.mAR_at_100, 3))
print(mar.max_detections.tolist())
print(mar.matched_classes.tolist())
print(mar.recall_per_class.shape)
```

```
0.533 0.758 0.758
[1, 10, 100]
[0, 1]
(3, 2, 10)
```

`mAR_at_1` is lower than `mAR_at_10` because image 1 holds two car targets, and keeping one car box per image can find only one of them. `mAR_at_10` and `mAR_at_100` are equal here since no image has more than 10 boxes of one class. `recall_per_class` has shape `(len(max_detections), num_classes, num_iou_thresholds)`; `matched_classes` lists the class axis, and, unlike the three metrics above, includes only classes that have targets. A `-1` score means there were no targets to measure against. Use it when a detector returns a fixed number of boxes per image and you want to see how much a lower cap costs.

## Count Errors with the Confusion Matrix

[sv.ConfusionMatrix][supervision.metrics.detection.ConfusionMatrix] counts instead of scoring. `from_detections()` takes the same lists, the class names, a `conf_threshold` (predictions below it are dropped, default `0.3`) and an `iou_threshold` (default `0.5`).

<!--phmdoctest-share-names-->

```python
confusion_matrix = sv.ConfusionMatrix.from_detections(
    predictions=predictions,
    targets=targets,
    classes=["car", "bike"],
    conf_threshold=0.5,
    iou_threshold=0.5,
)
print(confusion_matrix.matrix)
```

```
[[2 0 0]
 [0 2 1]
 [2 0 0]]
```

The matrix has `len(classes) + 1` rows and columns. Rows are the true class and columns the predicted class, in the order of `classes`. The extra last column counts targets that no prediction matched (false negatives), and the extra last row counts predictions that matched no target (false positives). Here:

- `[0, 0] = 2`: both cars were found as cars.
- `[1, 1] = 2` and `[1, 2] = 1`: two bikes were found, and one bike was missed.
- `[2, 0] = 2`: two car boxes matched nothing.

Raising `conf_threshold` drops predictions before matching, which changes the counts. At `0.75` the two stray car boxes, with confidence `0.60` and `0.70`, are dropped, so no false positives remain:

<!--phmdoctest-share-names-->

```python
strict_matrix = sv.ConfusionMatrix.from_detections(
    predictions=predictions,
    targets=targets,
    classes=["car", "bike"],
    conf_threshold=0.75,
)
print(strict_matrix.matrix)
```

```
[[2 0 0]
 [0 2 1]
 [0 0 0]]
```

Use `confusion_matrix.plot(normalize=True)` to draw it as a heatmap, and see [Benchmark a Model](benchmark_a_model.md#visual-benchmarking) for `ConfusionMatrix.benchmark()`, which also saves per-image grids. The class lives in the legacy metrics module, so it does not share the interface of the metrics above and has no IoU-threshold sweep.

## Frequently Asked Questions

### Which metric should I report?

Report mAP when you compare models over all confidence thresholds, as in [Benchmark a Model](benchmark_a_model.md). Report precision, recall and F1 when you have chosen a confidence threshold and care about a specific trade-off: precision when false alarms cost more, recall when misses cost more. Report a confusion matrix when you need to know which classes get mixed up.

### Why does precision ignore my confidence threshold?

`Precision`, `Recall` and `F1Score` use every prediction you pass, and do not use `confidence` to decide which prediction claims a target: they pair targets and predictions of the same class by descending IoU, so a lower-confidence exact box can win over a higher-confidence partial overlap. Only ignored and crowd targets take the remaining predictions in confidence order. Filter the predictions yourself, for example with `detections[detections.confidence > 0.5]`, before calling `update()`. `ConfusionMatrix.from_detections()` is the exception: it applies its `conf_threshold`.

### Why is a class missing from `matched_classes`?

For `Precision`, `Recall` and `F1Score`, `matched_classes` holds the class ids that appear in either the predictions or the targets, so a class seen only in predictions has a score of `0.0`. A class that appears only in ignored entries, such as a crowd target and the prediction that matches it, is excluded from scoring and can be missing. `MeanAverageRecall` lists only classes that have targets.

### Do these metrics work for segmentation and oriented boxes?

Yes. Pass `metric_target=MetricTarget.MASKS` or `MetricTarget.ORIENTED_BOUNDING_BOXES` to `Precision`, `Recall`, `F1Score` and `MeanAverageRecall`, and to `ConfusionMatrix.from_detections()`.

## Related

- [Benchmark a Model](benchmark_a_model.md): run a model over a dataset, compute mAP and F1 and save per-image grids.
- API reference: [Precision](../metrics/precision.md), [Recall](../metrics/recall.md), [F1 Score](../metrics/f1_score.md), [Mean Average Recall](../metrics/mean_average_recall.md), [Mean Average Precision](../metrics/mean_average_precision.md), [Common Values](../metrics/common_values.md) and [ConfusionMatrix](../detection/metrics.md).
