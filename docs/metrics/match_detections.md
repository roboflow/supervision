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

## Matching masks and oriented boxes

By default, matching uses axis-aligned boxes (`xyxy`). Two objects can have the same box even when their masks don't overlap. Set `use_shared_geometry=True` to compare masks when both inputs have them. Otherwise, matching uses oriented boxes if both inputs have them and falls back to `xyxy` if they don't.

These two diagonals share a bounding box. Reversing their order in the second input leaves the boxes unchanged, but the masks tell them apart.

```python
import numpy as np
import supervision as sv

diagonal = np.eye(4, dtype=bool)
masks = np.stack([diagonal, np.fliplr(diagonal)])
objects = sv.Detections(
    xyxy=sv.mask_to_xyxy(masks), mask=masks, class_id=np.array([0, 0])
)
pairs, _, _ = sv.match_detections(objects, objects[::-1], use_shared_geometry=True)
assert pairs.tolist() == [[0, 1], [1, 0]]
```

<a id="supervision.detection.utils.matching.match_detections"></a>

<div class="md-typeset">
    <h2><a href="#supervision.detection.overlap.matching.match_detections">match_detections</a></h2>
</div>

:::supervision.detection.overlap.matching.match_detections
