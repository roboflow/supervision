---
comments: true
---

# CompactMask

`CompactMask` stands in for dense `(N, H, W)` instance masks in `sv.Detections`. It stores one run-length-encoded crop per object, usually its bounding box. `from_coco_rle` keeps the full canvas when you omit `xyxy`. With box-sized crops, the stored mask buffers are up to 63,000× smaller in the synthetic benchmark, and operations such as `.area`, filtering, `sv.mask_iou_batch`, NMS, merging and `with_offset` are typically 10× to over 1,000× faster on high-resolution scenes. Call `to_dense()` before using `np.ndarray` methods such as `.astype()`. Box-cropped construction drops foreground outside the box. See [Use Compact Masks](../how_to/use_compact_masks.md) for measured results, when to use it and how to adopt it.

<a id="supervision.detection.compact_mask.CompactMask"></a>

:::supervision.detection.shapes.compact_mask.CompactMask
