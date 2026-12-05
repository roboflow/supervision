---
comments: true
---

# CompactMask

`CompactMask` is a drop-in replacement for dense `(N, H, W)` instance masks in `sv.Detections`. It stores one run-length-encoded bounding-box crop per object, so mask memory is up to 63,000× smaller and operations such as `.area`, filtering, `sv.mask_iou_batch`, NMS, merging and `with_offset` are typically 10× to over 1,000× faster on high-resolution scenes. See [Use Compact Masks](../how_to/use_compact_masks.md) for measured results, when to use it and how to adopt it.

<a id="supervision.detection.compact_mask.CompactMask"></a>

:::supervision.detection.shapes.compact_mask.CompactMask
