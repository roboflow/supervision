---
comments: true
description: Cut instance-segmentation memory by up to 60,000x and speed up area, filtering, IoU, NMS, merging and parsing by 10x to over 1,000x with CompactMask, which takes the place of dense masks in supervision's sv.Detections. Measured results, when to use it and how to adopt it.
authors:
  - name: Borda
    role: Open Source Engineer, Roboflow
    github: https://github.com/borda
date_modified: 2026-12-21
---

# Use Compact Masks for Memory-Efficient Segmentation

[CompactMask][supervision.detection.shapes.compact_mask.CompactMask] stores each instance mask as a run-length encoding of a **crop**, usually the object's bounding box. It takes the place of the dense `(N, H, W)` array in `sv.Detections`. For small objects in large frames, working on crops can cut memory use and speed up mask operations. Code that calls NumPy array methods such as `detections.mask.astype(...)` raises `AttributeError` on a `CompactMask`. Pass `detections.mask.to_dense()` to that code.

## Why Use Compact Masks

Instance segmentation models return one boolean mask per object, and `sv.Detections` stores them as a stacked `(N, H, W)` array. That array scales with the **whole image** for every object, however small the object is. Many pipelines fail with `MemoryError` before the first frame is annotated. Aerial and satellite tiles, crowd scenes and sliced inference all hit this wall.

![Dense masks store one full frame per object, mostly empty. CompactMask stores a run-length encoded crop around each object plus the crop offset](../assets/learn/use_compact_masks.svg){ align=center width="640" }

_Dense storage grows with the frame. Compact storage follows the objects._

For this estimate, assume 80×80 pixel crops averaging 240 run lengths per mask. Each run length takes 4 bytes, and the crop shape and offset take another 16 bytes per mask. The figures exclude Python object overhead and optional cached crops.

| 4K frame, 1,000 detections | Dense masks                              | `CompactMask`                                    |
| -------------------------- | ---------------------------------------- | ------------------------------------------------ |
| Stores                     | `(N, H, W)` full frames                  | RLE counts + shape + offset                      |
| Memory                     | `1000 × 3840 × 2160` bytes, about 8.3 GB | `1000 × (240 × 4 + 16)` bytes, about **0.98 MB** |

The number of runs depends on the mask pattern. A fragmented mask can take more space to encode than the uncompressed crop.

Which box bounds the crop depends on how you create the compact mask:

- [Detections.to_compact_masks][supervision.detection.core.Detections.to_compact_masks] bounds each crop by the mask's foreground, so pixels outside `Detections.xyxy` are kept.
- [CompactMask.from_dense][supervision.detection.shapes.compact_mask.CompactMask.from_dense] crops to the boxes you pass, and drops pixels outside them.
- [CompactMask.from_coco_rle][supervision.detection.shapes.compact_mask.CompactMask.from_coco_rle] crops to `xyxy` when you pass it. By default it keeps the full canvas with zero offsets and preserves all foreground. Memory follows the runs of the whole frame, and work on a decoded crop covers the full image.
- [Detections.merge][supervision.detection.core.Detections.merge] of dense and compact masks bounds each dense mask crop by its foreground, keeping pixels outside its `xyxy` box.
- Parsers depend on the mask encoding; see [Parse Inference Results](#parse-inference-results).

For a walkthrough from index masks and dense stacks to compact masks, including the calls that silently decode back to dense arrays, read the blog post [Crops, Not Canvases: How CompactMask Stops Instance Segmentation From Running Out of Memory](https://medium.com/towards-artificial-intelligence/crops-not-canvases-how-compactmask-stops-instance-segmentation-from-running-out-of-memory-65f1e7333598).

### Headline results

<!-- keep in sync: examples/compact_mask/README.md, "Summary" table (FHD-200-50%-v600) and "Sample results (macOS, Apple M4 Max, REPS=4)" matrix (min/max ranges, 8192×8192 figures). When either changes, update the other. -->

Measured on an Apple M4 Max. Every executed benchmark check matched the dense path; mask IoU is checked on the first 10 masks of each scenario only, within `1e-4`.

The first table shows a hard case. Sparser scenes and larger images do better.

- 200 objects on a 1920×1080 frame, generated with a nominal 50% fill target for the whole scene.
- Each mask's box covers at most about 1.3% of the frame, and the outlines have 600 vertices.

| Operation                      | Dense     | Compact      | Gain       |
| ------------------------------ | --------- | ------------ | ---------- |
| Mask buffer size               | 414 MB    | **~1.1 MB**  | **~382×**  |
| `Detections.area`              | 10.77 ms  | **0.80 ms**  | **13×**    |
| Filter (`detections[...]`)     | 7.31 ms   | **0.70 ms**  | **10×**    |
| `MaskAnnotator.annotate`       | 58.94 ms  | **31.80 ms** | **1.9×**   |
| `sv.mask_iou_batch`            | 723.86 ms | **19.16 ms** | **38×**    |
| Mask NMS                       | 500.13 ms | **22.20 ms** | **23×**    |
| `Detections.merge`             | 10.57 ms  | **0.06 ms**  | **169×**   |
| `with_offset`                  | 31.67 ms  | **0.02 ms**  | **1,623×** |
| `sv.calculate_masks_centroids` | 335.90 ms | **33.39 ms** | **10×**    |

The IoU and NMS measurements predate the use of foreground boxes to compare dense boolean masks. The centroid measurements on this page predate the use of row and column sums for dense masks. The dense path now avoids frame-sized coordinate grids.

The wider synthetic matrix has 54 scenarios (100–400 objects, 1080p to 8192×8192, 5–50% fill, 8–600 vertex outlines):

- Stored mask buffers are **228× to 63,726× smaller** (theoretical buffer bytes).
- Every operation above was faster in every scenario where the dense baseline ran. Dense IoU and NMS were skipped above 1 GB.
- At 8192×8192 with 200 objects, dense masks need **13.4 GB** and compact masks **211 KB**, `.area` is up to 4,332× faster, filtering up to 13,137× and merging up to 112,345× faster.
- The smallest measured gain in the 54 scenarios was 8× for `.area`, 5× for filtering, 49× for merging and 15× for IoU and NMS.

### Real models, real frames

<!-- keep in sync: examples/compact_mask/README.md, "Sample results — inference API" table (frames, timings, peak memory, median) and "Sample results — YOLO loading" table (mask buffer, load time, peak RSS). When either changes, update the other. -->

Parsing a Roboflow Inference segmentation result (`rfdetr-seg-large`) with `from_inference(result, compact_masks=True)` instead of the default, on frames from the supervision video assets:

| Frame                  | Resolution | Objects | Dense parse | Compact parse | Speedup  | Peak memory (dense → compact) |
| ---------------------- | ---------- | ------- | ----------- | ------------- | -------- | ----------------------------- |
| `market-square` (4K)   | 2160×3840  | 96      | 674.62 ms   | **22.74 ms**  | **30×**  | 1,592.60 MB → **0.27 MB**     |
| `vehicles` (4K)        | 3840×2160  | 6       | 36.64 ms    | **1.85 ms**   | **20×**  | 99.54 MB → **0.06 MB**        |
| `beach-1` (4K)         | 3840×2160  | 32      | 195.42 ms   | **11.00 ms**  | **18×**  | 530.88 MB → **0.11 MB**       |
| `subway` (4K)          | 2160×3840  | 45      | 313.73 ms   | **27.12 ms**  | **12×**  | 746.54 MB → **0.73 MB**       |
| `people-walking` (FHD) | 1920×1080  | 54      | 73.22 ms    | **10.48 ms**  | **7.0×** | 224.00 MB → **0.14 MB**       |

Over all 12 real frames the parse is **1.45× to 30× faster (median 6.6×)** and peak memory drops from hundreds of megabytes, or over a gigabyte, to well under 1 MB.

The same holds for loading datasets. Loading 16 synthetic YOLO segmentation images with `DetectionDataset.from_yolo(..., compact_masks=True)`, with identical pixels, cut:

- the mask buffer from 131,072 KiB to about 54 KiB
- the load time by about 2.4×
- peak process memory from about 430 MiB to about 167 MiB

### When to use it

Use `CompactMask` when masks are **small relative to the image**:

- high-resolution frames (1080p and up) and tens to thousands of instances
- aerial, satellite and drone imagery, crowds and cells
- `InferenceSlicer` tiling and long-running tracking that keeps `Detections` in memory
- large segmentation datasets

Keep dense masks in these cases:

- **Very small images where masks fill most of the frame**, such as a few hundred pixels across. The allocation cost is negligible and the RLE arithmetic costs more than it saves. Heavily fragmented masks can use more memory than a dense array (a 64×64 image with four fully filled masks parses 0.34× as fast, for example).
- **Merging overlapping predictions on a small canvas**, where dense is also faster. See [Merge Overlapping Predictions](#merge-overlapping-predictions).

Every benchmark below, except the [comparison against `v0.32.0`](#parse-time-against-v0320), is reproducible from a repository checkout: see the [full benchmark write-up](https://github.com/roboflow/supervision/tree/develop/examples/compact_mask).

!!! Note

    `sv.mask_to_xyxy` keeps supervision's inclusive max-coordinate convention for compatibility with `CompactMask` and current box-based adapters. Use `sv.mask_to_roi` when you need exclusive slice bounds for NumPy indexing or crop extraction.

## Getting Started

You do not need a new API to start. Convert existing dense detections, or ask the parser for compact masks from the start:

<!--phmdoctest-skip-->

```python
import supervision as sv

detections = detections.to_compact_masks()  # from dense masks
detections = sv.Detections.from_inference(result, compact_masks=True)  # from a model
```

`Detections` then behaves as before: filtering, merging, `.area`, NMS and `MaskAnnotator` all work unchanged. Call `detections.mask.to_dense()` when code needs a NumPy array, for example before `.astype(...)`. This allocates the full `(N, H, W)` stack.

!!! Warning

    With `from_inference(result, compact_masks=True)`, an image-sized COCO RLE mask is cropped to the detector box. Foreground outside the box is dropped, which can change area, IoU and NMS. See [Parse Inference Results](#parse-inference-results).

This guide covers the main integration points:

1. [Ingesting COCO RLE payloads directly as CompactMask](#ingest-coco-rle-payloads)
2. [Parsing Roboflow Inference results without a dense stack](#parse-inference-results)
3. [Skipping mask materialisation for box/label annotators](#skip-unnecessary-materialisation)
4. [Merging mixed dense and compact detections](#merge-mixed-detections)
5. [Merging overlapping segmentation predictions](#merge-overlapping-predictions)
6. [Loading YOLO segmentation datasets as CompactMask](#load-yolo-datasets)

---

## Start with per-object masks

When a model already returns a boolean crop for each object, pass the crops and their top-left `(x, y)` coordinates to [CompactMask.from_crops][supervision.detection.shapes.compact_mask.CompactMask.from_crops]. This skips the full `(N, H, W)` input array. Keep overlapping instances separate so IoU and center-of-mass calculations see every pixel of each object.

```python
import numpy as np
import supervision as sv

crops = [np.ones((12, 8), dtype=bool), np.eye(10, dtype=bool)]
offsets = np.array([[100, 40], [102, 42]])
masks = sv.CompactMask.from_crops(crops, offsets, (1080, 1920), cache_crops=True)
crop_detections = sv.Detections(
    xyxy=masks.bbox_xyxy, mask=masks, class_id=np.array([0, 1])
)
```

By default only the run lengths and geometry are retained. For repeated crop reads in a frame, such as mask IoU followed by annotation, `cache_crops=True` also keeps a private copy of each input crop. Budget one extra byte per crop pixel. Each `crop(i)` result is independently writable. Slicing the collection drops the cache.

## Ingest COCO RLE Payloads

If your model or API returns masks in the COCO RLE format (`{"size": [H, W], "counts": "..."}`) you can convert them directly to `CompactMask` without allocating an `(N, H, W)` boolean array:

```python
import numpy as np
import supervision as sv
from supervision.detection.shapes.compact_mask import CompactMask

# Example: two COCO RLE masks for a 720×1280 frame.
# Replace the run lengths with actual compressed RLE strings from your
# model or API — e.g., from pycocotools mask.encode() or an Inference response.
rles = [
    {"size": [720, 1280], "counts": [72050, 250, 849300]},
    {"size": [720, 1280], "counts": [360200, 400, 561000]},
]
xyxy = np.array(
    [
        [100.0, 50.0, 400.0, 300.0],
        [500.0, 200.0, 900.0, 600.0],
    ]
)

compact = CompactMask.from_coco_rle(rles, xyxy, image_shape=(720, 1280))

detections = sv.Detections(
    xyxy=xyxy,
    mask=compact,
    class_id=np.array([0, 1]),
)
```

`from_coco_rle` crops to each bounding box by clipping foreground runs, without decoding a dense image. Uncompressed integer count lists are also accepted in place of compressed strings.

---

## Parse Inference Results

`Detections.from_inference` accepts a `compact_masks=True` flag, and the parse path depends on the mask's grid:

- **Image-sized RLE** uses `CompactMask.from_coco_rle` with the detector boxes.
- **RLE on a different grid** uses the same method with `resize=True` and no boxes, which resizes the runs directly without decoding a dense image.
- **Any side of the RLE grid or of the image above 32768 pixels**, whether or not the sizes match: the parser instead builds one image-sized dense mask, then compacts it full-frame. If the RLE grid is larger than the image and the mask is very fragmented (runs of 22 pixels or fewer on average), the full grid is decoded first and needs memory for it.

<!--phmdoctest-skip-->

```python
import supervision as sv

# result: a Roboflow Inference v2 response dict with instance masks.
detections = sv.Detections.from_inference(result, compact_masks=True)

assert isinstance(detections.mask, sv.CompactMask)
```

!!! Warning

    With `compact_masks=True`, the crop depends on how each prediction encodes its mask:

    - Native COCO-RLE masks whose `size` matches the image and whose sides are at most 32768 pixels are cropped to the detector bounding box (`xyxy`). Pixels outside the box are silently dropped. With a longer side, an image-sized dense mask is built, then compacted full-frame without a box crop.
    - Polygon masks (`points`) normally use the bounds of their rounded vertices, clipped to the image. If all coordinates fit in `float64` but a rounded coordinate falls outside the `int32` range, the parser rasterizes the polygon on a dense full-frame mask and crops it to the visible foreground.
    - COCO-RLE masks of another size are kept full-frame without a box crop. They are resized directly in RLE space when the RLE grid and image sides are at most 32768 pixels; otherwise an image-sized dense mask is built, then compacted. On that dense path, a very fragmented mask on a grid larger than the image also needs memory for the full grid.

    Only the first path drops pixels that the dense decode keeps. For RLE masks that extend beyond the reported bounding box, use the default `compact_masks=False` (dense decode) to keep the pixels outside the box. Size-mismatched RLE is resized with nearest-neighbor sampling on both paths, so downsampling can drop foreground pixels with either setting.

### Parse time against `v0.32.0`

`from_inference` on responses with 20 synthetic masks, release `v0.32.0` against `v0.33.0`. In `v0.32.0`, `compact_masks=True` decoded and resized a size-mismatched RLE as a dense image before compacting it; `v0.33.0` resizes the runs. Sizes are height×width. The dense column is the default `compact_masks=False` path, which these releases do not change.

| RLE grid → image       | Masks   | Compact, `v0.32.0` → `v0.33.0` | Speedup   | Compact peak memory, `v0.32.0` → `v0.33.0` | Dense peak memory, `v0.32.0` → `v0.33.0` |
| ---------------------- | ------- | ------------------------------ | --------- | ------------------------------------------ | ---------------------------------------- |
| 160×160 → 1080×1920    | solid   | 29.18 ms → **2.54 ms**         | **11.5×** | 8.4 MB → **0.2 MB**                        | 83.0 MB → 83.0 MB                        |
| 640×640 → 2160×3840    | solid   | 144.22 ms → **5.71 ms**        | **25.3×** | 33.4 MB → **0.4 MB**                       | 331.8 MB → 331.8 MB                      |
| 160×160 → 1080×1920    | speckle | 32.34 ms → **6.14 ms**         | **5.3×**  | 9.0 MB → **1.0 MB**                        | 83.0 MB → 83.0 MB                        |
| 640×640 → 2160×3840    | speckle | 196.01 ms → **63.88 ms**       | **3.1×**  | 39.2 MB → **8.1 MB**                       | 331.8 MB → 331.8 MB                      |
| 1080×1920, image-sized | solid   | 22.92 ms → 22.65 ms            | 1.0×      | 0.4 MB → 0.3 MB                            | 83.0 MB → 83.0 MB                        |
| 2160×3840, image-sized | solid   | 46.81 ms → 46.12 ms            | 1.0×      | 0.9 MB → 0.7 MB                            | 331.8 MB → 331.8 MB                      |
| 1080×1920, image-sized | speckle | 693.00 ms → 699.00 ms          | 1.0×      | 9.5 MB → 9.5 MB                            | 83.0 MB → 83.0 MB                        |
| 2160×3840, image-sized | speckle | 2,810.64 ms → 2,774.99 ms      | 1.0×      | 37.8 MB → 37.8 MB                          | 331.8 MB → 331.8 MB                      |

Image-sized RLE is cropped to the detector box in both releases, and its compact parse time is unchanged. On image-sized speckle masks, compact parsing is about 2.9× slower than dense parsing while using less memory. On size-mismatched speckle masks, `v0.33.0` compact parsing runs at about dense speed.

How these were measured:

- Apple M4 Max with Python `3.12`, NumPy `2.3.1` and OpenCV `5.0.0`. Each time is the median of three alternating runs.
- Solid masks are filled ellipses with semi-axes between a tenth and a fifth of the grid side. Speckle masks keep a random 30% of the pixels inside such ellipses.
- Detector boxes enclose each mask, and peak memory is traced with `tracemalloc`.
- Every case produced identical pixels in both releases, compact and dense.
- Full-frame fragmented masks, such as a checkerboard, were not measured and can use more memory compact than dense.
- These figures come from a one-off script that is not part of the benchmark suite.

### Resize and export RLE without dense masks

Pass `resize=True` to [CompactMask.from_coco_rle][supervision.detection.shapes.compact_mask.CompactMask.from_coco_rle] when the source mask describes the complete image on a different grid.

- The target shape is exact, and sampling matches the dense `INTER_NEAREST` resize pixel for pixel. As with the dense resize, downsampling can drop foreground pixels.
- Omit `xyxy` to keep the full canvas, so foreground outside detector boxes is not cut off. Boxes you do pass are in target coordinates and crop after the resize.
- Every source and target side must be at most 32768 pixels. A direct call raises `ValueError` above that and has no dense fallback.
- Crop-local masks must first be aligned to a complete source-image canvas.

```python
import supervision as sv

masks = sv.CompactMask.from_coco_rle(
    [{"size": [2, 2], "counts": [0, 4]}],
    image_shape=(4, 6),
    resize=True,
)
normalized_rles = masks.to_coco_rle()
assert normalized_rles[0]["size"] == [4, 6]
```

[CompactMask.to_coco_rle][supervision.detection.shapes.compact_mask.CompactMask.to_coco_rle] exports compressed COCO counts without dense decoding, restoring stored crop offsets as background runs. Pass `compressed=False` for integer count lists. Export preserves stored pixels; it cannot recover foreground discarded by an earlier box crop. Both APIs handle empty batches.

For parsed results:

- Call `detections.mask.to_coco_rle()` after checking that `detections.mask` is a `sv.CompactMask`.
- Consumers requiring NumPy masks can explicitly call `to_dense()`.
- Export and normalization work on runs and allocate no full-image pixel array, with or without `xyxy`.
- Latency still depends on run fragmentation and must be benchmarked for the workload.

To convert an existing dense-mask `Detections` to compact at any point:

<!--phmdoctest-skip-->

```python
detections_compact = detections.to_compact_masks()
```

---

## Skip Unnecessary Materialisation

**Check `requires_mask` and the configured anchor before skipping mask generation.**

- [MaskAnnotator][supervision.annotators.core.MaskAnnotator], [PolygonAnnotator][supervision.annotators.core.PolygonAnnotator] and [HaloAnnotator][supervision.annotators.core.HaloAnnotator] set `requires_mask = True`.
- `sv.LabelAnnotator(text_position=sv.Position.CENTER_OF_MASS)` reports `requires_mask = False`, but needs masks to locate the centroids. Nonempty detections without masks raise `ValueError`. Use `sv.Position.CENTER` for box centres when masks are unavailable.

Pass the original `Detections` with compact masks to each annotator. Rebuilding it from a few fields can lose `tracker_id` and `data` such as class names.

<!--phmdoctest-skip-->

```python
import supervision as sv

annotators = [sv.MaskAnnotator(), sv.BoxAnnotator(), sv.LabelAnnotator()]

detections = sv.Detections.from_inference(result, compact_masks=True)
for annotator in annotators:
    scene = annotator.annotate(scene, detections)
```

!!! Note

    `PolygonAnnotator` and `MaskAnnotator` both operate directly on `CompactMask` without materialising the full `(N, H, W)` frame — passing compact detections to them is already efficient.

---

## Merge Mixed Detections

When merging `Detections` objects that mix dense `ndarray` masks and `CompactMask` instances, `Detections.merge` converts dense inputs to `CompactMask` automatically. No full `(N, H, W)` stack is allocated:

```python
import numpy as np
import supervision as sv
from supervision.detection.shapes.compact_mask import CompactMask

H, W = 720, 1280

# Compact detections from an RLE-based source.
# Replace the run lengths with a real compressed RLE string from your model or API.
rles = [{"size": [H, W], "counts": [H * 100 + 50, 250, H * (W - 100) - 300]}]
xyxy_a = np.array([[100.0, 50.0, 400.0, 300.0]])
cm = CompactMask.from_coco_rle(rles, xyxy_a, image_shape=(H, W))
det_a = sv.Detections(xyxy=xyxy_a, mask=cm, class_id=np.array([0]))

# Dense detections from a different source.
masks_b = np.zeros((1, H, W), dtype=bool)
masks_b[0, 200:400, 500:800] = True
xyxy_b = np.array([[500.0, 200.0, 799.0, 399.0]])
det_b = sv.Detections(xyxy=xyxy_b, mask=masks_b, class_id=np.array([1]))

# Output is CompactMask regardless of input order.
merged = sv.Detections.merge([det_a, det_b])
assert isinstance(merged.mask, CompactMask)
assert len(merged) == 2
```

Merge rules:

| Inputs                                | Output mask type                |
| ------------------------------------- | ------------------------------- |
| All `CompactMask`                     | `CompactMask`                   |
| Mixed `CompactMask` + dense `ndarray` | `CompactMask`                   |
| All dense `ndarray`                   | `ndarray` (backward compatible) |

All `CompactMask` inputs must share the same `image_shape`; mismatches raise `ValueError`.

---

## Merge Overlapping Predictions

`mask_non_max_merge` and `Detections.with_nmm` keep compact masks compressed. During greedy mask matching, newly matched masks are unioned into the candidate, including for native Inference OBBs (`data["native_obb"]`). When `Detections.with_nmm` builds the final detection, it unions the group's masks for ordinary detections. For native Inference OBBs it keeps the highest-confidence detection and its original mask.

Inputs and outputs stay compact, and no full `(N, H, W)` mask stack is allocated. Memory use during matching:

- Matching decodes the crops it compares, even when the first crop exceeds 16 Mi pixels.
- It caches up to 16 Mi pixels of decoded crops between rounds.
- After a match, further comparisons use a dense union within the group's bounding box if it covers at most 16 Mi pixels, or an encoded union otherwise.
- A second temporary canvas of up to 16 Mi pixels may be allocated for the final union. For full-image crops these canvases are image-sized.

!!! Warning "Version requirement"

    This large-canvas example requires `supervision>=0.31.0`. Earlier versions materialize full-image dense union arrays while running CompactMask NMM, which can exhaust memory for a canvas this large.

```python
import numpy as np
import supervision as sv

# Encode model output in tile coordinates, then relocate it to a large image.
tile_masks = np.ones((2, 32, 32), dtype=bool)
tile_boxes = np.array([[0, 0, 31, 31], [0, 0, 31, 31]])
masks = sv.CompactMask.from_dense(tile_masks, tile_boxes, (32, 32))
masks = masks.with_offset(50000, 60000, new_image_shape=(100000, 100000))
detections = sv.Detections(
    xyxy=masks.bbox_xyxy.astype(float),
    mask=masks,
    confidence=np.array([0.9, 0.8]),
    class_id=np.array([0, 0]),
)
merged = detections.with_nmm(threshold=0.5)
assert len(merged) == 1
assert isinstance(merged.mask, sv.CompactMask)
assert merged.mask.area.tolist() == [1024]
```

The same path is used by `InferenceSlicer(compact_masks=True, overlap_filter=sv.OverlapFilter.NON_MAX_MERGE)`. The mask union preserves all stored foreground, including pixels outside the detection boxes. Matching thresholds, class grouping, confidence aggregation and winner metadata behave as with dense masks.

### Union cost and memory

Union cost depends on the number of foreground column intervals (`K`), not on the logical canvas area. `K` is determined by mask fragmentation and the columns foreground runs cross.

- Highly fragmented masks can take more time and temporary memory than a dense union, including with large crops.
- Holding the encoded crops fixed keeps this interval cost independent of canvas size.
- Before switching to an encoded union, matching can skip pairs whose crop boxes share too few pixels to reach the threshold.
- After the switch, matching decodes spatially overlapping crops before applying the threshold, so a large or loose crop can still be expensive.
- The 16 Mi-pixel cap covers the dimensions of the temporary bbox-local canvas only. Decoded input crops and encoding arrays are allocated in addition to it.

### Measure merging yourself

<!-- keep in sync: examples/compact_mask/README.md, section "Non-Maximum Merging Benchmark". When either changes, update the other. -->

A reproducible benchmark varying canvas size and mask fragmentation is included in the repository. From a checkout, run `uv run python examples/compact_mask/benchmark_nmm.py`; add `--dense` to run the same inputs as dense masks. It reports stored bytes, median wall time and maximum traced allocations during NMM, excluding input construction.

How dispatch picks the final union:

- It estimates interval work from RLE lengths and crop widths against the union bbox area.
- It uses a dense final union only when that estimate reaches the dense threshold (1/16 of the union bbox pixels) and the bbox fits a 16 Mi-pixel budget.
- Full-image crops can qualify. A few large solid ones stay on the interval path.

These results use Python 3.12.8 / NumPy 2.3.1 on an Apple M3 Max. On a 4096² canvas with twelve 64² masks:

| During NMM | Dense masks                     | Compact masks      |
| ---------- | ------------------------------- | ------------------ |
| Memory     | held 192 MiB, peaked at 260 MiB | stayed under 1 MiB |
| Time       | about 70 ms                     | about 1.2 ms       |

These historical measurements predate changes to how dense NMM compares and copies masks. Compact time and peak did not grow with the canvas. When masks filled a small canvas (512²–1024² full-image groups), dense masks were faster and smaller. See the [benchmark commands and measured results](https://github.com/roboflow/supervision/tree/develop/examples/compact_mask#dense-versus-compact).

---

## Load YOLO Datasets

`DetectionDataset.from_yolo` accepts `compact_masks=True` to keep each polygon mask as a `CompactMask` instead of a dense `(N, H, W)` array, so a loaded segmentation dataset does not retain a full-frame boolean array per image:

<!--phmdoctest-skip-->

```python
import supervision as sv

ds = sv.DetectionDataset.from_yolo(
    images_directory_path="train/images",
    annotations_directory_path="train/labels",
    data_yaml_path="data.yaml",
    compact_masks=True,
)
```

Compression depends on mask complexity: it usually reduces retained memory, but highly fragmented masks can use more memory than dense storage. See [Process Datasets](process_datasets.md) for the full loading options and caveats. A reproducible benchmark is available with `uv run --with-requirements examples/compact_mask/requirements.txt python examples/compact_mask/benchmark.py --section yolo` from a repository checkout on Linux or macOS.

---

## Performance Notes

These figures apply to the **mask handling stage**, not end-to-end pipeline FPS. Model inference typically dominates total runtime, so the biggest practical win is usually memory: scenes that ran out of RAM now fit, and `Detections` can be kept for many frames. The IoU, NMS and NMM figures below predate changes to dense mask comparisons and copying.

<!-- keep in sync: this table mirrors examples/compact_mask/README.md (inference API table, "Sample results (macOS, Apple M4 Max, REPS=4)" matrix, "Non-Maximum Merging Benchmark" section, YOLO loading table). When either changes, update the other. -->

| Operation                      | Measured gain (compact vs dense)                                               | Where it comes from                                                                                       |
| ------------------------------ | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- |
| Mask buffer size               | 228×–63,726× smaller (54 synthetic scenarios)                                  | One RLE crop per object instead of a full frame                                                           |
| `from_inference` parsing       | 1.45×–30× faster (median 6.6×), peak memory < 1 MB on the 12 real frames above | No `(N, H, W)` allocation; slower on tiny, fully filled masks                                             |
| `.area`                        | 8×–4,332× faster                                                               | Sums run lengths, no pixels read                                                                          |
| Filter / index                 | 5×–13,137× faster                                                              | Copies RLE buffers and offsets, not frames                                                                |
| `MaskAnnotator`                | 1.2×–21× faster                                                                | Paints stored crops only; full-frame crops still cost a full frame                                        |
| `sv.mask_iou_batch`            | 15×–697× faster                                                                | Bounding-box pre-filter, intersection-only comparison, crop caching. Overlapping crops are decoded whole. |
| Mask NMS                       | 15×–369× faster                                                                | Same as IoU; dense is skipped above 1 GB, compact still runs                                              |
| `Detections.merge`             | 49×–112,345× faster                                                            | Concatenates references, no new `(N, H, W)` array                                                         |
| `with_offset`                  | 165×–233,361× faster                                                           | Shifts crop origins, RLE data untouched (`InferenceSlicer` stitching)                                     |
| `sv.calculate_masks_centroids` | 5.8×–2,558× faster                                                             | Historical crop benchmark. Now uses run endpoints without decoding crops or building coordinate grids.    |
| `with_nmm` memory              | ~450 MiB → under 1 MiB (4096², twelve 64² masks)                               | Union computed in crop coordinates; flat as the canvas grows                                              |
| `from_yolo` dataset load       | ~2.4× faster, ~430 → ~167 MiB peak RSS                                         | One polygon encoded at a time                                                                             |

`MaskAnnotator` works on the stored crop bounds, not on the tight foreground. A loose or full-frame crop, such as a resized size-mismatched RLE, is decoded, indexed and blended over its whole area even when it holds a single foreground pixel.

Upper-end gains assume ≥1080p frames, tens to hundreds of instances, and masks covering less than ~20% of the image. The ranges come from the reproducible [benchmark suite](https://github.com/roboflow/supervision/tree/develop/examples/compact_mask), which records every scenario in `results_<timestamp>.csv`. It compares:

- annotation, offset and resize pixel for pixel
- area and merged areas numerically
- centroids within 1 pixel
- IoU on the first 10 masks within `1e-4`
- the NMS keep decisions, where the dense array is at most 1 GB

Filtering is timed without a comparison.

---

## API Reference

- [CompactMask][supervision.detection.shapes.compact_mask.CompactMask]
- [CompactMask.from_coco_rle][supervision.detection.shapes.compact_mask.CompactMask.from_coco_rle]
- [CompactMask.from_dense][supervision.detection.shapes.compact_mask.CompactMask.from_dense]
- [Detections.from_inference][supervision.detection.core.Detections.from_inference]
- [DetectionDataset.from_yolo][supervision.dataset.core.DetectionDataset.from_yolo]
- [Detections.to_compact_masks][supervision.detection.core.Detections.to_compact_masks]
- [Detections.merge][supervision.detection.core.Detections.merge]
- `BaseAnnotator.requires_mask`

## Related

- Guides: [Load Semantic Segmentation](semantic_segmentation.md), [Convert Between Masks, Boxes and Polygons](convert_geometry.md), [Detect Small Objects](detect_small_objects.md)
- Cookbook: [Compact Masks with SAM 3](../notebooks/compact-mask-sam3.ipynb)
- API reference: [CompactMask](../detection/compact_mask.md)
