# CompactMask — Memory-Efficient Mask Storage

This example benchmarks `CompactMask`, a new mask representation introduced in `supervision` that replaces dense `(N, H, W)` boolean arrays with a crop-scoped Run-Length Encoding (RLE). The benchmark demonstrates full API compatibility, massive memory savings, and order-of-magnitude annotation speedups — with no change to your existing `Detections` code.

______________________________________________________________________

## The Problem

Instance segmentation models return one boolean mask per detected object. `supervision` stores these as a stacked `(N, H, W)` numpy array.

For a 4K image with 1 000 detected objects:

```
1 000 x 3840 x 2160 x 1 byte = 8.3 GB
```

At this scale, typical pipelines crash with `MemoryError` before a single frame is annotated. Aerial imagery, satellite tiles, and high-density crowd scenes all hit this wall.

______________________________________________________________________

## The Solution — Crop-RLE Storage

`CompactMask` stores each mask as a run-length encoding of its **bounding-box crop** rather than the full image canvas.

```
dense (N,H,W) mask   →   N x (crop RLE + shape + offset)
```

The bounding boxes are already present in `Detections.xyxy`, so no extra metadata is required from the caller.

### Theoretical analysis (4K scene, 80x80 px objects, ~65% fill per bbox)

The storage estimates below assume the following scene.

| Parameter              | Value                    |
| ---------------------- | ------------------------ |
| Image size             | 4K — 3840x2160 = 8.29 MP |
| Avg bounding box       | 80x80 px = 6 400 px²     |
| Fill ratio within bbox | ~65%                     |
| Avg contour vertices   | ~400 pts                 |
| Avg RLE counts / mask  | ~240                     |

**Space comparison**

| Format              | Per object     | N=100       | N=1 000      | vs Dense    |
| ------------------- | -------------- | ----------- | ------------ | ----------- |
| **Dense** (current) | 8.29 MB        | 829 MB      | 8.3 GB       | 1x          |
| Local Crop + Offset | 6.4 KB         | 640 KB      | 6.4 MB       | 1 300x      |
| **Crop-RLE** ✓      | **976 bytes**  | **97.6 KB** | **0.976 MB** | **~8 500x** |
| Polygon ⚠ lossy     | ~3.2 KB        | 320 KB      | 3.2 MB       | 2 600x      |
| memmap              | 8.29 MB (disk) | 829 MB      | 8.3 GB       | 1x (disk)   |

Each mask uses 240 four-byte counts for alternating background and foreground runs, plus 16 bytes for the crop shape and offset. This estimate excludes Python object overhead and optional cached crops. Even at the same fill ratio, a fragmented mask can have enough short runs to exceed the uncompressed crop size.

**Encode time: dense array → format**

| Format              | Complexity                        | N=10        | N=100     | N=1 000    |
| ------------------- | --------------------------------- | ----------- | --------- | ---------- |
| Local Crop + Offset | O(A) — strided slice from xyxy    | **~0.1 ms** | **~1 ms** | **~10 ms** |
| **Crop RLE**        | O(A) — scan crop rows for runs    | ~0.2 ms     | ~2 ms     | ~20 ms     |
| Polygon             | O(P) — `cv2.findContours` on crop | ~2 ms       | ~20 ms    | ~200 ms    |
| memmap              | O(I) — write 8.29 MB to disk      | ~80 ms      | ~800 ms   | ~8 000 ms  |

**Decode time: format → full (H, W) mask**

`CompactMask.to_dense()`, `np.asarray(compact_mask)` and integer indexing such as `compact_mask[i]` decode full frames. At 4K, **allocating and zeroing an 8.29 MB array** dominates the cost per frame.

`mask_iou_batch` compares two `CompactMask` inputs using crops. With one compact input and one dense boolean array, it decodes one crop at a time and skips crops whose boxes miss every dense foreground box. For non-empty comparisons with a dense non-boolean array, it still expands the compact stack to preserve numeric weights. `MaskAnnotator` paints each mask's crop, and `Detections.merge` concatenates encoded masks when all inputs are compact.

| Format                | N=10      | N=100      | N=1 000     |
| --------------------- | --------- | ---------- | ----------- |
| Local Crop / Crop RLE | **~3 ms** | **~30 ms** | **~300 ms** |
| Polygon               | ~5 ms     | ~50 ms     | ~500 ms     |
| memmap                | ~80 ms    | ~800 ms    | ~8 000 ms   |

**Decode time: crop-only path (optimised)**

When callers need only the bounding-box region — `MaskAnnotator` crop-paint path, `.area`, `contains_holes`, `filter_segments_by_distance`:

| Format              | Complexity                       | N=10      | N=100     | N=1 000   |
| ------------------- | -------------------------------- | --------- | --------- | --------- |
| Local Crop + Offset | O(1) — already stored            | **~0 ms** | **~0 ms** | **~0 ms** |
| **Crop RLE** ✓      | O(A) — expand ~240 runs          | ~0.02 ms  | ~0.2 ms   | ~2 ms     |
| Polygon             | O(A) — `fillPoly` on crop canvas | ~2 ms     | ~20 ms    | ~200 ms   |
| memmap              | N/A — always full-size           | ~80 ms    | ~800 ms   | ~8 000 ms |

Crop RLE's `.crop()` method powers the `MaskAnnotator` optimisation — it never allocates the full image canvas, which is the entire source of the annotation speedup.

**IoU / NMS at 1 % bbox overlap rate (sparse aerial scene)**

| Format              | Strategy                              | N=1 000    |
| ------------------- | ------------------------------------- | ---------- |
| Dense (earlier)     | All pairs, full-resolution pixels     | ~10 000 ms |
| Local Crop + Offset | Bbox pre-filter → pixel IoU           | **~5 ms**  |
| Crop RLE            | Bbox pre-filter → expand intersection | ~15 ms     |

At N=1 000 with 1 % overlap, bbox pre-filter reduces 499 500 candidate pairs to ~5 000 overlapping pairs — a ~2 000x reduction in pixel-level work.

______________________________________________________________________

## Why Crop-RLE Was Chosen over Local Crop

Both formats compress extremely well; the deciding factors for Crop-RLE are:

1. **~3x smaller** for masks that are themselves sparse within their bounding box.
2. **COCO RLE interop path** — crop RLE uses column-major (F-order) pixel scan, matching `pycocotools`; to interoperate, you still need to construct a full-image COCO RLE from the crop-scoped encoding (for example by padding/merging runs onto the full-image canvas, or by materialising the crop in the full image and re-encoding).
3. `.area` computed directly from run lengths — no materialisation, no allocation.

The main trade-off: crop-only decode is O(A) rather than O(1). For the common solid-fill segmentation mask this is negligible (\<0.1 ms per mask).

______________________________________________________________________

## Operation-by-Operation Speedup Analysis

This section walks through every `Detections` operation that touches masks and shows exactly why `CompactMask` is faster. All code snippets are taken from the actual implementation. Numbers use the **FHD-200-50%-v600** scenario unless noted (1920 x 1080 image, 200 detections, 600-vertex polygons, generated with a nominal 50% fill target shared by the whole scene, so each mask's box covers at most about 1.3% of the frame).

The 50% setting gives the largest objects in the matrix (boxes up to about 162 px a side here), and the jagged outlines produce more RLE runs per mask.

______________________________________________________________________

### Memory

Dense stores one full-resolution bool array per mask:

```
N x H x W x 1 byte
200 x 1080 x 1920 x 1 = 414 MB
```

Compact stores three lightweight structures:

```python
self._rles: list[npt.NDArray[np.int32]]  # N Python references to small int32 arrays
self._crop_shapes: npt.NDArray[np.int32]  # (N, 2) — crop (h, w) per mask
self._offsets: npt.NDArray[np.int32]  # (N, 2) — (x1, y1) origin per mask
```

Per-mask RLE size at 50% fill with 600-vertex polygons: ~4.8 KB (958 KB / 200). Per-mask dense size: 1920 x 1080 x 1 = 2.1 MB. Per-mask ratio: 2.1 MB / 4.8 KB = **~433x**.

Scaled to N=200: 200 x 4.8 KB = ~958 KB of RLE data, plus `_crop_shapes` (1.6 KB) and `_offsets` (1.6 KB). Measured allocation (`tracemalloc`) is 1.08 MB, about 13% above the raw buffers, from Python list and array object overhead.

| Component       | Dense          | Compact     | Ratio     |
| --------------- | -------------- | ----------- | --------- |
| Mask data       | 414 MB         | **~958 KB** | ~433x     |
| Python overhead | **negligible** | ~127 KB     | --        |
| **Total**       | **414 MB**     | **~1.1 MB** | **~382x** |

At 5% fill with 8-vertex polygons, the ratio reaches 10 000x–20 000x because crops are tiny and RLEs are extremely short. The benchmark's 4K-200-5%-v8 scenario measures 22 095x (theory) / ~12 000x (malloc). The SAT-200-5%-v8 scenario reaches 63 726x theoretical.

______________________________________________________________________

### `.area`

Dense `Detections.area` reads every pixel of every mask:

```python
# detection/core.py — dense path
return np.array([np.sum(mask) for mask in self.mask])
# N masks x H x W boolean sums = 200 x 2.1 M = 420 million reads
```

Compact `CompactMask.area` sums only the odd-indexed run lengths (the True-pixel runs). It concatenates them in chunks of about 65,536 runs and reduces each chunk with one `np.add.reduceat` into `int64` totals.

```python
# detection/shapes/compact_mask.py — CompactMask.area (abridged)
foreground_runs = [rle[1::2] for rle in self._rles]
areas[start:stop][has_foreground] = np.add.reduceat(
    np.concatenate(foreground_runs[start:stop], dtype=np.int64),
    (np.cumsum(counts) - counts)[has_foreground],
)
```

At FHD-200-50%-v600, dense `.area` takes 10.77 ms; compact takes 0.80 ms — a **13x speedup**. At SAT-200-20%-v128 the measured speedup reaches **724x** because the dense array is 13.4 GB and each sum must scan the entire canvas.

| Factor                             | Reduction         |
| ---------------------------------- | ----------------- |
| RLE sums vs full-frame pixel reads | ~4 600x           |
| int32 arithmetic vs bool reduction | ~2x               |
| No (H, W) allocation per mask      | latency           |
| **Measured range**                 | **8.4x – 4 332x** |

______________________________________________________________________

### `filter` / `__getitem__` (boolean index)

Dense: `masks[bool_array]` triggers NumPy fancy indexing, which allocates a new `(K, H, W)` bool array and copies K full frames:

```python
# detection/core.py — Detections.__getitem__
mask = (self.mask[index] if self.mask is not None else None,)
# For dense ndarray, numpy allocates (K, 2160, 3840) and memcpy's K frames
```

Compact `CompactMask.__getitem__` converts the boolean index to integer positions and builds a new `CompactMask` from Python list indexing and NumPy fancy indexing on small `(N, 2)` arrays:

```python
# detection/shapes/compact_mask.py — CompactMask.__getitem__
if isinstance(index, np.ndarray) and index.dtype == bool:
    idx_arr = np.where(index)[0]
# ...
new_rles = [self._rles[int(i)].copy() for i in idx_arr]
new_crop_shapes: npt.NDArray[np.int32] = self._crop_shapes[idx_arr].copy()
new_offsets: npt.NDArray[np.int32] = self._offsets[idx_arr].copy()
return CompactMask(new_rles, new_crop_shapes, new_offsets, self._image_shape)
```

At FHD-200-50%-v600, dense `filter` takes 7.31 ms; compact takes 0.70 ms — a **10x speedup**. At SAT-200-20%-v128 the speedup reaches **1 259x**.

|             | Dense                   | Compact                            |
| ----------- | ----------------------- | ---------------------------------- |
| Data copied | K x H x W (full frames) | K RLE buffers + K x 16 bytes       |
| Allocation  | new `(K, H, W)` array   | new `CompactMask`, grows with runs |
| **Speedup** |                         | **5.2x – 13 137x measured**        |

______________________________________________________________________

### `annotate` (`MaskAnnotator`)

For each dense mask, `MaskAnnotator` scans the full `(H, W)` array for its tight foreground bounds, then paints only inside them.

```python
# annotators/core.py — dense path (abridged)
mask = np.asarray(masks[detection_idx], dtype=bool)
mx1, my1, mx2, my2 = _true_bounds(mask)
canvas[my1:my2, mx1:mx2][mask[my1:my2, mx1:mx2]] = pixel_value
```

Each dense mask is a full `(H, W)` view, and finding its bounds scans all of it.

Compact: the annotator detects `CompactMask` and paints only the crop region:

```python
# annotators/core.py — compact path
x1 = int(compact_mask.offsets[detection_idx, 0])
y1 = int(compact_mask.offsets[detection_idx, 1])
crop_m = compact_mask.crop(detection_idx)
crop_h, crop_w = crop_m.shape
colored_mask[y1 : y1 + crop_h, x1 : x1 + crop_w][crop_m] = color.as_bgr()
```

`compact_mask.crop()` decodes the RLE into a `(crop_h, crop_w)` array. At FHD-200-50%-v600, dense `annotate` takes 58.94 ms; compact takes 31.80 ms — a **1.9x speedup**. At SAT-200-20%-v128 the speedup reaches **6.8x**.

| Factor                                             | Reduction           |
| -------------------------------------------------- | ------------------- |
| Crop decode vs full-frame boolean index (per mask) | crop-size dependent |
| No full `(H, W)` allocation per integer index      | latency             |
| x N masks                                          | compounds           |
| **Measured range**                                 | **1.2x – 21x**      |

______________________________________________________________________

### IoU (`mask_iou_batch` / `compact_mask_iou_batch`)

For two batches of 200 FHD boolean masks, the float buffers fit the default `memory_limit` (5120 MiB). On NumPy 2.0 or newer, `mask_iou_batch` uses packed bits in the rows of intersecting foreground boxes unless it estimates that a float matrix product costs less. In that case, or on older NumPy versions, it uses the following float path.

```python
# detection/overlap/iou.py — _mask_iou_batch_split
true_flat = masks_true.reshape(masks_true.shape[0], pixels).astype(
    count_dtype, copy=False
)
detection_flat = masks_detection.reshape(masks_detection.shape[0], pixels).astype(
    count_dtype, copy=False
)
intersection_area = true_flat @ detection_flat.T  # one (N, M) float matrix product
```

On this path each flattened mask set has shape `(200, 2073600)` in `float32`. `memory_limit` applies to estimated working buffers. The output and a minimum one-row chunk may exceed it. When the float copies are estimated not to fit, boolean masks use bit-packed counting on NumPy 2.0 or newer, and other inputs process `masks_true` in chunks.

Compact `compact_mask_iou_batch` — three layered optimisations:

**1. Vectorised bbox pre-filter — O(N²) array ops, zero decoding**

```python
ix1: npt.NDArray[np.int32] = np.maximum(x1a[:, None], x1b[None, :])
iy1: npt.NDArray[np.int32] = np.maximum(y1a[:, None], y1b[None, :])
ix2: npt.NDArray[np.int32] = np.minimum(x2a[:, None], x2b[None, :])
iy2: npt.NDArray[np.int32] = np.minimum(y2a[:, None], y2b[None, :])
bbox_overlap: npt.NDArray[np.bool_] = (ix1 <= ix2) & (iy1 <= iy2)
```

At 5% fill, two random masks overlap with probability ~4%. ~96% of the N² pairs get IoU = 0 for free — no pixel work at all.

**2. Compare only the intersection region**

```python
ox_a, oy_a = int(x1a[i]), int(y1a[i])
sub_a = crops_a[i][ly1 - oy_a : ly2 - oy_a + 1, lx1 - ox_a : lx2 - ox_a + 1]

ox_b, oy_b = int(x1b[j]), int(y1b[j])
sub_b = crops_b[j][ly1 - oy_b : ly2 - oy_b + 1, lx1 - ox_b : lx2 - ox_b + 1]

inter = int(np.logical_and(sub_a, sub_b).sum())
```

The intersection sub-region of two overlapping crops is typically far smaller than the full frame.

**3. Crop caching — each mask decoded at most once**

```python
if i not in crops_a:
    crops_a[i] = masks_true.crop(i)
```

Area is obtained from `_rle_area` (sum odd-indexed runs), never touching the pixel grid:

```python
areas_a: npt.NDArray[np.int64] = masks_true.area
```

Before dense IoU used foreground boxes, FHD-200-50%-v600 took 723.86 ms with dense masks and 19.16 ms with compact masks — a **38x speedup**. At 5% fill / sparse scenarios the speedup was even larger because fewer bbox pairs overlap.

| Factor                               | Reduction      |
| ------------------------------------ | -------------- |
| Bbox pre-filter at sparse fill       | 25x            |
| Sub-crop vs full frame per pair      | ~200x          |
| Area from RLE, not `sum(axis=(1,2))` | ~10x           |
| No full-frame float copies of masks  | latency        |
| **Measured range**                   | **15x – 697x** |

At 20% fill the gaps close — more pairs overlap, larger crops — speedup drops toward the lower end of the range.

______________________________________________________________________

### NMS (`mask_non_max_suppression`)

Both dense and compact paths now call `mask_iou_batch(masks, masks)` directly, computing exact mask IoU on the original (unresized) masks. There is no intermediate resize step.

```python
# detection/overlap/nms.py — NMS (both paths)
ious = mask_iou_batch(masks, masks, overlap_metric)
```

`mask_iou_batch` dispatches internally: when passed a `CompactMask` it calls `compact_mask_iou_batch`, applying all three IoU optimisations (bbox pre-filter, sub-crop comparison, crop caching). For dense arrays, the choice of float matrix multiplication, packed counting or tight crops depends on the NumPy version, dtype, batch size, mask dimensions, foreground boxes and `memory_limit`.

All three IoU optimisations apply to the compact path:

| Factor                                  | Reduction          |
| --------------------------------------- | ------------------ |
| Bbox pre-filter eliminates most pairs   | 25x at sparse fill |
| Sub-crop comparison for remaining pairs | ~200x              |
| Area from RLE, not pixel sum            | ~10x               |
| **Measured range**                      | **15x – 369x**     |

Before the dense IoU change, NMS at FHD-200-50%-v600 took 500.13 ms with dense masks and 22.20 ms with compact masks — a **23x speedup**. Dense IoU/NMS is skipped for scenarios above 1 GB (4K-200 and SAT-200 tiers); compact NMS still runs on those.

______________________________________________________________________

### `merge` (`Detections.merge`)

Dense: `np.vstack` allocates a new `(N1+N2, H, W)` array and copies both halves:

```python
# detection/core.py — dense merge path
return np.vstack([np.asarray(m) for m in masks])
# Merging two 100-mask sets at FHD: 2 x 100 x 2.1 MB = 414 MB copied
```

Compact: `CompactMask.merge` extends a Python list and concatenates two small int32 arrays:

```python
# detection/shapes/compact_mask.py — CompactMask.merge
new_rles: list[npt.NDArray[np.int32]] = []
for m in masks_list:
    new_rles.extend(m._rles)

new_crop_shapes: npt.NDArray[np.int32] = np.concatenate(
    [m._crop_shapes for m in masks_list], axis=0
)
new_offsets: npt.NDArray[np.int32] = np.concatenate(
    [m._offsets for m in masks_list], axis=0
)
```

`list.extend` copies N reference pointers. `np.concatenate` on `(N, 2)` int32 arrays copies N x 8 bytes per array.

At FHD-200-50%-v600, dense merge takes 10.57 ms; compact takes 0.06 ms — a **169x speedup**. At SAT-200-20%-v128 the speedup reaches **87 569x**.

|             | Dense                   | Compact                    |
| ----------- | ----------------------- | -------------------------- |
| Data moved  | N x H x W (full frames) | N references + N x 8 bytes |
| Allocation  | new `(N, H, W)` array   | new `CompactMask` shell    |
| **Speedup** |                         | **effectively free**       |

**Note:** `Detections.merge` calls `is_empty()` on each input. Before the `len(xyxy) > 0` short-circuit was added, `is_empty()` invoked `__eq__` which called `np.array_equal(self.to_dense(), ...)` — materialising the entire `(N, H, W)` CompactMask to dense just to check emptiness. The fix:

```python
# detection/core.py — Detections.is_empty (fixed)
if len(self.xyxy) > 0:
    return False
```

This O(1) check avoids the O(N x H x W) dense materialisation that previously dominated compact merge time.

______________________________________________________________________

### `offset` / `with_offset` (`InferenceSlicer` tile stitching)

Dense `move_masks`: allocates a new `(N, new_H, new_W)` array and copies each mask with shifted slice coordinates — O(N x H x W):

```python
# detection/shapes/masks.py — move_masks
mask_array = np.full((masks.shape[0], resolution_wh[1], resolution_wh[0]), False)
# ... source/destination slicing logic ...
mask_array[:, dst_y1:dst_y2, dst_x1:dst_x2] = masks[:, src_y1:src_y2, src_x1:src_x2]
```

Compact `with_offset(dx, dy)`: vectorised bounds check first. All new bounding-box positions are computed in a single numpy op. When none overflow the new canvas — the common case in `InferenceSlicer` — the RLE data is not touched at all:

```python
# detection/shapes/compact_mask.py — CompactMask.with_offset (fast path)
new_offsets = self._offsets + np.array([dx, dy], dtype=np.int32)  # O(N) numpy
needs_clip = (x1s < 0) | (y1s < 0) | (x2s >= new_w) | (y2s >= new_h)
if not needs_clip.any():
    return CompactMask(
        list(self._rles), self._crop_shapes.copy(), new_offsets, new_image_shape
    )
```

When a crop does overflow (e.g. object at a tile edge), only that crop is decoded, sliced, and re-encoded. Masks fully outside bounds get a 1x1 all-False stub without any decoding.

At FHD-200-50%-v600, dense offset takes 31.67 ms; compact takes 0.02 ms — a **1 623x speedup**. At SAT-200-20%-v128 the speedup reaches **153 104x**.

|                   | Dense                                  | Compact (no-clip fast path)                     |
| ----------------- | -------------------------------------- | ----------------------------------------------- |
| Work per mask     | allocate `(new_H, new_W)` + copy H x W | add scalar to offset row — O(1)                 |
| N=200 at FHD      | 200 x 2.1 MB = **414 MB** alloc + copy | two numpy ops on `(N, 2)` int32                 |
| Output allocation | new `(N, new_H, new_W)`                | shared RLE list + new `(N, 2)` array            |
| **Speedup**       |                                        | **effectively free (165x – 233 361x measured)** |

In the `InferenceSlicer` pipeline the canvas is always expanded by the tile offset, so no crop ever overflows — the fast path is always taken. Clipping only activates for objects that genuinely straddle the image boundary.

______________________________________________________________________

### `centroids` (`calculate_masks_centroids`)

For large dense masks, the foreground bounds locate a crop. Column and row sums give the two moments in frame coordinates. Small masks use batched reductions across the entire frame.

```python
# x and y are the top-left corner of a nonempty boolean crop.
columns = crop.sum(axis=0)
rows = crop.sum(axis=1)
cx = (columns @ (np.arange(len(columns)) + (x + 0.5))) / columns.sum()
cy = (rows @ (np.arange(len(rows)) + (y + 0.5))) / rows.sum()
```

For a compact mask, a prefix of the column-major pixel stream contains `q` complete columns and `r` pixels in the next column. With crop height `h`, the sums of twice the pixel-center coordinates are

- `x = h * q² + r * (2 * q + 1)`
- `y = q * h² + r²`

Subtracting the prefix at the start of each foreground run from the prefix at its end gives that run’s contribution, even when it spans several columns. Divide the totals by twice the foreground area and add the crop origin. Empty masks keep the center `(0, 0)`.

The centroid timings below predate both the run-based compact implementation and the dense implementation that avoids frame-sized coordinate grids. Rerun the benchmark to compare the current paths.

______________________________________________________________________

### Summary

<!-- keep in sync: docs/how_to/use_compact_masks.md, "Headline results" table (FHD-200-50%-v600 values) and "Performance Notes" ranges. When this table or the matrix below changes, update both. -->

Measured speedups at the **FHD-200-50%-v600** operating point (dense fill, complex polygons — a realistic hard case). Dense baseline = 1x. The IoU and NMS results here and in the sample matrix predate foreground box comparisons for dense boolean masks.

| Operation        | Dense cost | Compact cost | Speedup |
| ---------------- | ---------- | ------------ | ------- |
| Mask buffer size | 414 MB     | **~1.1 MB**  | ~382x   |
| `.area`          | 10.77 ms   | **0.80 ms**  | 13x     |
| `filter`         | 7.31 ms    | **0.70 ms**  | 10x     |
| `annotate`       | 58.94 ms   | **31.80 ms** | 1.9x    |
| `mask_iou_batch` | 723.86 ms  | **19.16 ms** | 38x     |
| NMS              | 500.13 ms  | **22.20 ms** | 23x     |
| `merge`          | 10.57 ms   | **0.06 ms**  | 169x    |
| `with_offset`    | 31.67 ms   | **0.02 ms**  | 1 623x  |
| `centroids`      | 335.90 ms  | **33.39 ms** | 10x     |

All speedups are larger at sparser fill fractions and larger resolutions. At SAT-200-20%-v128, `.area` reaches 724x and `merge` reaches 87 569x. At the sparsest scenarios (5% fill, 8-vertex polygons), memory ratios exceed 60 000x.

______________________________________________________________________

## Drop-In Compatibility

`CompactMask` implements the same duck-typed interface as `np.ndarray`:

```python
import supervision as sv

# Convert dense (N, H, W) masks. Each crop follows the mask's own foreground,
# so pixels outside the detector box are kept.
detections = sv.Detections(xyxy=xyxy, mask=masks_dense, class_id=class_ids)
detections = detections.to_compact_masks()

# Filtering, merging, area — all work transparently:
filtered = detections[confidence > 0.5]
areas = detections.area  # RLE sum, no materialisation
merged = sv.Detections.merge([det_a, det_b])

# MaskAnnotator works without any change:
annotated = sv.MaskAnnotator().annotate(frame, detections)

# Materialise back to dense when you need raw numpy:
dense_again = detections.mask.to_dense()  # (N, H, W) bool
```

Supported indexing patterns:

| Expression         | Returns                      |
| ------------------ | ---------------------------- |
| `mask[i]` (int)    | Dense `(H, W)` bool array    |
| `mask[bool_array]` | New `CompactMask` (filtered) |
| `mask[slice]`      | New `CompactMask`            |
| `np.asarray(mask)` | Dense `(N, H, W)` bool array |

______________________________________________________________________

## Benchmark

The full matrix needs more than 27 GB of free memory. It runs without a GPU or a real model.

```bash
uv run --with-requirements examples/compact_mask/requirements.txt python examples/compact_mask/benchmark.py
```

`--section yolo` runs only the YOLO loading comparison on Linux or macOS with `vision-synth` installed. Use `uv run --with-requirements examples/compact_mask/requirements.txt python examples/compact_mask/benchmark.py --section yolo`. `--section matrix` runs only the synthetic matrix.

For a focused benchmark of the Roboflow inference-result parser API (no GPU needed, but it downloads supervision assets and runs a real model), use the command below. `bench_inference_api.py` needs `inference` in a separate environment, and `inference` currently pins `supervision<0.31`.

```bash
uv run python examples/compact_mask/bench_inference_api.py
```

This script downloads all supervision image assets plus the middle frame from every supervision video asset by default, runs one real segmentation inference per source image, requests native RLE masks from Inference, freezes that result, and then compares parser performance:

```python
sv.Detections.from_inference(result)
sv.Detections.from_inference(result, compact_masks=True)
```

Timing repetitions, warmups, confidence, IoU, response mask format, and the default model live as constants in `bench_inference_api.py`.

Inference runs and segmentation-derived box fields are outside the timed benchmark loop. By default the script uses `rfdetr-seg-large` with `response_mask_format="rle"`; set `BENCH_INFERENCE_MODEL_ID` to override the model. Set `ROBOFLOW_API_KEY` when your model requires authentication. Sources where the model returns no native RLE segmentation masks are skipped because there is no RLE parser work to benchmark. `rfdetr-large` is a valid local Inference model id, but it is object detection only; use an `rfdetr-seg-*` model for instance segmentation.

Run one specific supervision image or video asset with `--asset`:

```bash
uv run python examples/compact_mask/bench_inference_api.py --asset people-walking
uv run python examples/compact_mask/bench_inference_api.py --asset soccer
uv run python examples/compact_mask/bench_inference_api.py --asset vehicles
uv run python examples/compact_mask/bench_inference_api.py --asset people-walking-video
```

The output reports image size, segmented objects, median parser time, peak traced allocations, mask storage, and parser speedup (`dense parser time / compact parser time`).

**Speedup column:** The `speedup` value reflects allocation savings — how much time is saved by skipping the dense `(N, H, W)` bool-stack allocation — not a faster RLE decode. Compact RLE arithmetic is typically slower than the dense NumPy path. The net result:

- **Compact is faster** only when the dense `(N, H, W)` bool-stack allocation dominates — large images with many sparse masks where avoiding that allocation outweighs the RLE arithmetic cost.
- **Compact is slower** for small images or dense/overlapping masks, where building the compact encoding costs more than the dense allocation it avoids.
- **The primary guaranteed benefit is memory**: compact masks use roughly 99% less memory than dense stacks for typical segmentation output, regardless of which parse direction is faster.

The default run includes a `synthetic-dense-64` row (64×64 image, 4 fully-filled masks) to demonstrate the adversarial regime where compact is slower than dense. For each real source with segmentation masks, the script also writes a validation overlay to `examples/compact_mask/outputs/*_segmentations.jpg`.

### Sample results — inference API

<!-- keep in sync: docs/how_to/use_compact_masks.md, "Real models, real frames" table (frames, timings, peak memory) and "Performance Notes" table (`from_inference` row: speedup range and median). When this table changes, update both. -->

Measured on macOS Apple M4 Max, 50 reps after 3 warmups, using `rfdetr-seg-large` via Roboflow Inference.

| src                        | res       | seg | dense ms | CM ms     | speedup | peak MB (dense/compact) | mask MB (dense/compact) | ok  |
| -------------------------- | --------- | --- | -------- | --------- | ------- | ----------------------- | ----------------------- | --- |
| synthetic-dense-64         | 64×64     | 4   | **0.04** | 0.12      | 0.34×   | 0.04 / 0.05             | 0.02 / 0.00             | ✓   |
| people-walking.jpg         | 1920×1080 | 54  | 73.22    | **10.48** | 6.99×   | 224.00 / 0.14           | 111.97 / 0.02           | ✓   |
| soccer.jpg                 | 398×224   | 21  | 1.34     | **0.87**  | 1.54×   | 3.77 / 0.05             | 1.87 / 0.00             | ✓   |
| vehicles.mp4#269           | 3840×2160 | 6   | 36.64    | **1.85**  | 20×     | 99.54 / 0.06            | 49.77 / 0.00            | ✓   |
| milk-bottling-plant.mp4#94 | 1920×1080 | 10  | 17.22    | **11.85** | 1.45×   | 41.48 / 0.69            | 20.74 / 0.04            | ✓   |
| vehicles-2.mp4#637         | 1920×1080 | 50  | 68.13    | **11.71** | 5.82×   | 207.41 / 0.15           | 103.68 / 0.03           | ✓   |
| grocery-store.mp4#501      | 3840×2160 | 3   | 19.21    | **3.14**  | 6.11×   | 49.77 / 0.23            | 24.88 / 0.01            | ✓   |
| subway.mp4#649             | 2160×3840 | 45  | 313.73   | **27.12** | 12×     | 746.54 / 0.73           | 373.25 / 0.09           | ✓   |
| market-square.mp4#237      | 2160×3840 | 96  | 674.62   | **22.74** | 30×     | 1592.60 / 0.27          | 796.26 / 0.05           | ✓   |
| people-walking.mp4#170     | 1920×1080 | 59  | 79.05    | **10.53** | 7.51×   | 244.74 / 0.15           | 122.34 / 0.02           | ✓   |
| beach-1.mp4#223            | 3840×2160 | 32  | 195.42   | **11.00** | 18×     | 530.88 / 0.11           | 265.42 / 0.02           | ✓   |
| basketball-1.mp4#238       | 1920×1080 | 2   | 3.80     | **1.75**  | 2.17×   | 8.30 / 0.15             | 4.15 / 0.01             | ✓   |
| skiing.mp4#176             | 1920×1080 | 11  | 15.83    | **2.56**  | 6.18×   | 45.63 / 0.08            | 22.81 / 0.01            | ✓   |

- **seg** — number of instance segmentations returned by the model
- **dense ms / CM ms** — median parse time for `from_inference()` vs `from_inference(compact_masks=True)`
- **speedup** — dense / compact parse time; values below 1× (e.g., synthetic-dense-64) indicate the adversarial regime where compact encoding costs more than the allocation it saves
- **peak MB** — peak traced allocations during parsing (dense / compact)
- **mask MB** — mask storage only (dense / compact); compact is typically 100–5 000× smaller
- **ok** — `compact.to_dense()` pixel-exactly matches dense masks

Six image tiers x three fill fractions (5 / 20 / 50 %) x three vertex counts (8 / 128 / 600):

| Tier    | Resolution | Objects | Dense array | Notes                                |
| ------- | ---------- | ------- | ----------- | ------------------------------------ |
| FHD-100 | 1920x1080  | 100     | 0.21 GB     | Full operations including IoU+NMS    |
| FHD-200 | 1920x1080  | 200     | 0.41 GB     | Full operations including IoU+NMS    |
| FHD-400 | 1920x1080  | 400     | 0.83 GB     | Full operations including IoU+NMS    |
| 4K-100  | 3840x2160  | 100     | 0.83 GB     | Full operations including IoU+NMS    |
| 4K-200  | 3840x2160  | 200     | 1.66 GB     | Dense IoU+NMS skipped (array > 1 GB) |
| SAT-200 | 8192x8192  | 200     | 13.4 GB     | Dense IoU+NMS skipped (array > 1 GB) |

Dense IoU and NMS timing is skipped when the dense array exceeds 1 GB (`IOU_DENSE_SKIP_GB`). All dense ops are skipped above 16 GB (`DENSE_SKIP_GB`). No scenario in the current matrix reaches that threshold, so the SAT-200 tier still builds its 13.4 GB dense stack and the round-trip check materialises a second one, more than 26 GB before other buffers. `--section yolo` skips the matrix. Memory is always reported as theoretical `NxHxW` bytes.

### Sample results (macOS, Apple M4 Max, REPS=4)

<!-- keep in sync: docs/how_to/use_compact_masks.md, "Headline results" paragraph (54-scenario min/max ranges and the 8192×8192 figures) and "Performance Notes" ranges. When this table or `results_<timestamp>.csv` changes, update both. -->

| Scenario         | Dense mem | Compact theor. | Mem x   | Area x | Filter x | Annot x | IoU x | NMS x | Merge x  | Offset x | Centroids x | Resize x |
| ---------------- | --------- | -------------- | ------- | ------ | -------- | ------- | ----- | ----- | -------- | -------- | ----------- | -------- |
| FHD-100-5%-v8    | 207 MB    | 29 KB          | 7 281x  | 179x   | 57x      | 2.6x    | 220x  | 369x  | 201x     | 1 599x   | 51x         | 2.7x     |
| FHD-100-50%-v600 | 207 MB    | 910 KB         | 228x    | 28x    | 7.0x     | 1.2x    | 15x   | 15x   | 65x      | 345x     | 5.9x        | 1.9x     |
| FHD-200-50%-v600 | 415 MB    | 958 KB         | 433x    | 13x    | 10x      | 1.9x    | 38x   | 23x   | 169x     | 1 623x   | 10x         | 4.0x     |
| FHD-400-5%-v8    | 829 MB    | 60 KB          | 13 857x | 78x    | 263x     | 4.1x    | 257x  | 178x  | 608x     | 1 613x   | 166x        | 13x      |
| 4K-100-5%-v8     | 829 MB    | 55 KB          | 15 229x | 371x   | 472x     | 6.2x    | 84x   | 59x   | 634x     | 2 927x   | 331x        | 32x      |
| 4K-100-20%-v128  | 829 MB    | 538 KB         | 1 541x  | 50x    | 59x      | 2.7x    | 50x   | 44x   | 651x     | 2 359x   | 176x        | 17x      |
| 4K-200-5%-v8     | 1 659 MB  | 75 KB          | 22 095x | 946x   | 397x     | 7.7x    | †     | †     | 1 465x   | 14 210x  | 415x        | 41x      |
| SAT-200-5%-v8    | 13 422 MB | 211 KB         | 63 726x | 4 332x | 13 137x  | 21x     | †     | †     | 112 345x | 172 920x | 2 558x      | 1 949x   |
| SAT-200-20%-v128 | 13 422 MB | 2 532 KB       | 5 300x  | 724x   | 1 259x   | 6.8x    | †     | †     | 87 569x  | 153 104x | 938x        | 886x     |
| SAT-200-50%-v600 | 13 422 MB | 14 310 KB      | 938x    | 282x   | 382x     | 3.2x    | †     | †     | 72 512x  | 164 838x | 320x        | 440x     |

- **Compact theor.** — sum of internal numpy buffer `nbytes`
- **Mem x** — dense / compact theoretical ratio
- **Area x / Filter x / Annot x / IoU x / NMS x / Merge x / Offset x / Centroids x / Resize x** — compact speedup over dense for each operation
- **†** — dense IoU+NMS skipped (dense array > 1 GB); compact still runs and is timed

Ten representative scenarios out of the 54 in the matrix; the full per-scenario tables are printed by the benchmark script and saved to `results_<timestamp>.csv` / `.jsonl` next to it. Across all 54 scenarios, the checks that ran found pixel-perfect annotation, matching area (`np.allclose`), lossless `to_dense()` roundtrips, matching IoU (first 10 masks of each scenario only, absolute tolerance `1e-4`), matching merged areas (`np.allclose`), identical offset and resize pixels and centroids within 1 pixel. Filtering is timed without a comparison. Dense NMS does not run in the 18 † scenarios (4K-200 and SAT-200), so NMS outputs are compared only in the other 36.

### Sample results — YOLO loading

<!-- keep in sync: docs/how_to/use_compact_masks.md, "Real models, real frames" (YOLO loading figures) and "Performance Notes" (`from_yolo` row). When this table changes, update both. -->

Measurements on macOS Apple M4 Max used 16 generated images with 8 small polygons each and report the median of 3 fresh processes per mode. To reproduce the benchmark, run `uv run --with-requirements examples/compact_mask/requirements.txt python examples/compact_mask/benchmark.py --section yolo`.

| scenario   | mode    | mask buffer KiB | load s | peak RSS MiB | pixel equality |
| ---------- | ------- | --------------- | ------ | ------------ | -------------- |
| rectangles | dense   | 131,072.0       | 0.034  | 428.5        |                |
| rectangles | compact | **54.2**        | 0.014  | **166.5**    | ✓              |
| triangles  | dense   | 131,072.0       | 0.032  | 428.1        |                |
| triangles  | compact | **56.3**        | 0.013  | **166.7**    | ✓              |
| circles    | dense   | 131,072.0       | 0.034  | 434.4        |                |
| circles    | compact | **53.3**        | 0.014  | **166.8**    | ✓              |

Peak RSS includes interpreter, import and input-generation overhead; mask buffer bytes exclude Python objects and allocator overhead. Compression and timing differ for real datasets, especially fragmented masks.

______________________________________________________________________

## Use-Cases

- **Aerial / satellite imagery** — thousands of small objects on large tiles; dense masks exhaust RAM before inference completes.
- **High-density crowd / cell segmentation** — N > 500 on FHD already requires several GB of mask storage per batch.
- **Real-time annotation pipelines** — crop-paint cuts annotation from seconds to milliseconds at 4K resolution.
- **Long-running tracking** — accumulated `Detections` across many frames stay in kilobytes rather than gigabytes.
- **`InferenceSlicer`** — `with_offset()` adjusts crop origins directly when stitching tile results; no dense materialisation needed.

______________________________________________________________________

## Limitations

- `CompactMask` is **not** a full `np.ndarray`. Call `.to_dense()` before passing to code that requires arbitrary ndarray methods (`astype`, `reshape`, `ravel`, `any`, `all`, …).
- RLE format is **column-major (F-order), crop-scoped** — pixel-scan order matches COCO / pycocotools, but crop scope differs from full-image scope. Use `.to_dense()` to materialize a full-image dense mask, then encode that mask to COCO RLE before passing it to pycocotools.
- `from_dense()` requires the input `(N, H, W)` array to fit in memory. For truly OOM-scale data, build `CompactMask` per-detection directly from model output crops rather than from a pre-allocated dense stack.

______________________________________________________________________

## Non-Maximum Merging Benchmark

<!-- keep in sync: docs/how_to/use_compact_masks.md, NMM paragraph (dense-versus-compact figures and 16 Mi-pixel cap). When this section changes, update that paragraph. -->

`Detections.with_nmm` merges overlapping detections without stacking their masks into an `(N, H, W)` array. Each group's union is computed in crop coordinates, so the cost follows the encoded masks rather than the canvas. Everything is synthesized with NumPy, so no model, image download or GPU is needed:

```bash
uv run python examples/compact_mask/benchmark_nmm.py
```

### What is measured

The default sweep holds twelve 64×64 crops fixed (four disjoint groups of three duplicates) while the logical canvas grows through 512, 2048 and 4096. Solid, checkerboard and seeded random masks expose the effect of RLE fragmentation. `--crop-size`, `--duplicates`, `--full-frame` (one group covering the canvas), `--pattern mixed` (one checkerboard among solid masks) and `--repeats` select other scenarios, and `--dense` runs the same inputs as dense `(N, H, W)` boolean masks.

- **Stored**: logical per-mask storage before NMM runs. Dense is `N × H × W`. Compact counts every mask's RLE buffer plus crop shapes and offsets. The synthetic duplicates share one encoded buffer, so the compact total shows what the same number of distinct masks would hold.
- **Peak**: maximum Python and NumPy allocation traced by `tracemalloc` during NMM, not process RSS. Input construction is excluded.
- **Time**: median wall time of the same calls, without tracing.

### Dense versus compact

These historical NMM results predate changes to dense mask comparisons and copying. Measured on an Apple M3 Max, Python 3.12.8 and NumPy 2.3.1, with `--repeats 5`; times are the lower of two runs. Bold marks the better value in each pair. Masks are identical in both columns, and both produce the same merged areas.

| Scenario                              | Dense stored (MiB) | Dense peak (MiB) | Dense time (ms) | Compact stored (MiB) | Compact peak (MiB) | Compact time (ms) |
| ------------------------------------- | -----------------: | ---------------: | --------------: | -------------------: | -----------------: | ----------------: |
| **Large canvas, small masks**         |                    |                  |                 |                      |                    |                   |
| 4096², 64² crops, solid               |            192.000 |          260.007 |            70.7 |            **0.000** |          **0.044** |          **0.94** |
| 4096², 64² crops, checkerboard        |            192.000 |          260.007 |            70.1 |            **0.185** |          **0.380** |          **1.17** |
| 4096², 400² crops, solid              |            192.000 |          260.007 |            70.0 |            **0.000** |          **0.628** |          **1.67** |
| 4096², 400² crops, checkerboard       |            192.000 |          260.007 |            73.7 |            **7.306** |         **10.065** |          **16.1** |
| **Many small objects**                |                    |                  |                 |                      |                    |                   |
| 512², 32² crops, 200 objects, checker |             50.000 |           68.778 |            16.2 |            **0.761** |          **1.338** |          **6.92** |
| 512², 32² crops, 200 objects, solid   |             50.000 |           68.778 |            16.8 |            **0.005** |          **0.172** |          **5.90** |
| **Masks fill the canvas**             |                    |                  |                 |                      |                    |                   |
| 512², 200² crops, checkerboard        |              3.000 |            4.132 |        **1.43** |            **1.822** |          **2.523** |              4.17 |
| 512², full image, checkerboard        |          **0.750** |        **1.758** |        **0.33** |                2.994 |             10.491 |              7.94 |
| 1024², full image, mixed              |          **3.000** |        **7.008** |        **1.08** |                3.996 |             28.483 |              17.9 |
| 8×8192, full image, solid             |              0.188 |            0.445 |        **0.26** |            **0.000** |          **0.260** |              0.58 |

The stored column resolves the apparent paradox. Dense NMM was quicker on a small canvas, but it paid for every pixel of every mask up front: 192 MiB stored plus 260 MiB of NMM scratch at 4096², about 450 MiB in total, against well under 1 MiB for compact masks with 64² crops. Doubling the canvas side quadrupled the dense cost (about 7, 113 and 452 MiB in total at 512², 2048² and 4096² for the default sweep), while compact time and peak stayed flat.

Use compact masks when masks are small relative to the canvas, which is the case for aerial and satellite imagery, crowds and sliced inference. On the 200-object rows compact masks were 2.3–2.8× faster, and 68.8 MiB of scratch fell to 0.17–1.3 MiB. In the 512²–1024² rows under “Masks fill the canvas”, dense NMM was 3–24× faster. In the two full-image rows at those sizes, dense masks also took less storage and peak memory.

### How the union scales

These are the properties the benchmark exercises:

1. **Independent of canvas size.** With fixed encoded crops, time and peak stay flat as the canvas grows from 512² to 4096² and beyond. `--canvas 100000` runs without allocating a full-image union.
2. **Bounded by fragmentation.** The RLE union sorts `K` foreground column intervals, and `K` depends on mask fragmentation and the columns foreground runs cross, not on the canvas. An O(masks) check estimates this work from RLE lengths plus crop widths against the union bbox area, and a fragmented union switches to a bbox-local dense OR capped at 16 Mi pixels.
3. **Full-image, mixed and shallow-wide groups.** Groups whose crops cover the canvas, mix solid and fragmented masks or are wide and shallow take the same bounded dense path when both their estimated interval work and their exact interval count reach the dense threshold and the union fits the cap, instead of paying per-column interval expansion.
4. **No N-mask dense stack.** Matching decodes the crops it compares, even if the first crop exceeds 16 Mi pixels, and caches up to 16 Mi pixels of decoded crops between rounds. After a match, if the group's box exceeds 16 Mi pixels, further comparisons use an encoded union and borrow the matched RLE buffers. At that point the overlap threshold no longer rules out spatially overlapping crops before decoding.

### Limits

The dense OR canvas is capped at a 16 Mi-pixel union bbox so that a few small, widely separated fragmented crops cannot force a large canvas. Each decoded input crop is allocated in addition to it. A single fragmented crop above that size takes the interval path and pays the full `K log K` sort. A single-group 4096² checkerboard, which sits at the cap, takes 635 ms and peaks at 672 MiB; at 4100², just past it, the same case takes 1,911 ms and peaks at 2,501 MiB (`--repeats 1`). Matching also decodes the crops it compares and holds the union of each group, so none of this is a universal memory bound.

### Reproduce

```bash
uv run python examples/compact_mask/benchmark_nmm.py --canvas 4096 --crop-size 64 --pattern solid checkerboard --repeats 5
uv run python examples/compact_mask/benchmark_nmm.py --canvas 4096 --crop-size 400 --pattern solid checkerboard --repeats 5
uv run python examples/compact_mask/benchmark_nmm.py --canvas 512 --crop-size 32 --duplicates 50 --pattern checkerboard solid --repeats 5
uv run python examples/compact_mask/benchmark_nmm.py --canvas 512 --crop-size 200 --pattern checkerboard --repeats 5
uv run python examples/compact_mask/benchmark_nmm.py --canvas 512 --full-frame --pattern checkerboard --repeats 5
uv run python examples/compact_mask/benchmark_nmm.py --canvas 1024 --full-frame --pattern mixed --repeats 5
```

Add `--dense` to any command for the dense columns. To measure a shallow, wide full-image union, run this snippet from the repository root, after installing `examples/compact_mask/requirements.txt` (it lists `rich`, which `benchmark_nmm` imports at top level). Pipe it to `uv run python -` because the import needs the repository root on `sys.path`:

```python
import numpy as np
import supervision as sv
from examples.compact_mask.benchmark_nmm import measure, stored_mib

masks = np.ones((3, 8, 8192), dtype=bool)
boxes = sv.mask_to_xyxy(masks)
compact = sv.CompactMask.from_dense(masks, boxes, (8, 8192))
for mask in (compact, masks):
    detections = sv.Detections(
        xyxy=boxes.astype(float),
        confidence=np.array([0.9, 0.8, 0.7]),
        class_id=np.zeros(3, dtype=int),
        mask=mask,
    )
    result = measure(
        detections, repeats=5, expected_output_area=8 * 8192, expected_output_count=1
    )
    print(type(mask).__name__, f"{stored_mib(mask):.4f} MiB stored", result)
```

Exact-output tests cover grouping, geometry, pixels and metadata. Absolute measurements depend on the Python and NumPy environment.

______________________________________________________________________

## Files

| File                     | Description                                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| `benchmark.py`           | Full benchmark across FHD / 4K / satellite tiers; `--section yolo` adds YOLO loading time, mask buffer and peak RSS |
| `bench_inference_api.py` | Focused dense vs compact `from_inference` benchmark                                                                 |
| `benchmark_nmm.py`       | Compact vs dense NMM benchmark across canvas size and mask fragmentation                                            |
| `yolo_loading.ipynb`     | CPU demo of compact YOLO loading, run from a checkout                                                               |
| `README.md`              | This file                                                                                                           |
