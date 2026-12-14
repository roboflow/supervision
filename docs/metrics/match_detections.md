---
comments: true
---

# Match Detections

Match two `sv.Detections` objects into one-to-one pairs by greedy, highest-IoU-first assignment. The function returns index arrays, so the result composes with `sv.Detections` slicing.

```python
import numpy as np
import supervision as sv

detections_a = sv.Detections(
    xyxy=np.array([[10, 10, 50, 50], [60, 60, 90, 90]]),
    class_id=np.array([0, 0]),
)
detections_b = sv.Detections(
    xyxy=np.array([[12, 12, 52, 52]]),
    class_id=np.array([0]),
)
matched_pairs, unmatched_a, unmatched_b = sv.match_detections(
    detections_a,
    detections_b,
    iou_threshold=0.5,
    class_agnostic=False,
)
```

`matched_pairs` has shape `(M, 2)`: column 0 indexes `detections_a`, column 1 indexes `detections_b`. `unmatched_a` and `unmatched_b` hold the indices of the remaining detections on each side.

Matching is greedy, highest-IoU-first, and one-to-one; it is not a globally optimal assignment. With `class_agnostic=False` (the default), both inputs must provide `class_id`. Set `class_agnostic=True` to match on geometry only.

<a id="supervision.detection.utils.matching.match_detections"></a>

<div class="md-typeset">
    <h2><a href="#supervision.detection.overlap.matching.match_detections">match_detections</a></h2>
</div>

:::supervision.detection.overlap.matching.match_detections
