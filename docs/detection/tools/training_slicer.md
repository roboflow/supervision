---
comments: true
---

# TrainingSlicer

`TrainingSlicer` splits labeled training images and their `Detections` annotations into grid tiles that match `InferenceSlicer`. Boxes, oriented bounding boxes, and masks are translated into each tile's coordinate frame, clipped to the tile bounds, and filtered by `min_visibility`.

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
