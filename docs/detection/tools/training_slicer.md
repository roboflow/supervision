---
comments: true
---

# TrainingSlicer

`TrainingSlicer` splits labeled training images and their `Detections` annotations into grid tiles that match `InferenceSlicer`. Axis-aligned boxes (`xyxy`) and masks (`numpy.ndarray` and `CompactMask`) are translated and clipped to each tile's `[0, tile_w] x [0, tile_h]` bounds, while oriented bounding boxes (`data["xyxyxyxy"]`, `(N, 4, 2)` or `(N, 8)`) are translated into tile coordinates without clamping corners so rotation geometry stays undistorted. Detections are filtered per object by `min_visibility` (`mask -> OBB -> box` priority).

```python
import numpy as np
import supervision as sv

image = np.zeros((640, 640, 3), dtype=np.uint8)
detections = sv.Detections(
    xyxy=np.array([[20, 20, 120, 120], [500, 500, 600, 600]], dtype=float),
    class_id=np.array([0, 1]),
)

slicer = sv.TrainingSlicer(
    slice_wh=(320, 320),
    overlap_wh=(64, 64),
    min_visibility=0.2,
    keep_empty_tiles=True,
)
tiles = slicer(image, detections)
```

<a id="supervision.detection.inference.training_slicer.TrainingSlicer"></a>

:::supervision.detection.inference.training_slicer.TrainingSlicer
