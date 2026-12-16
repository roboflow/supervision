---
description: Unreleased changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-14
---

# Changelog

Unreleased changes are listed below. Released changes are grouped by topic, newest release first:

- [Detections, tracking and zones](changelog/detections.md) — `Detections`, model connectors, overlap and NMS, zones, tracking, slicing and VLM parsing.
- [Masks and key points](changelog/masks_key_points.md) — Masks, `CompactMask`, polygons, semantic segmentation and `KeyPoints`.
- [Annotators and drawing](changelog/annotators.md) — Annotators, colors, palettes, drawing helpers and depth rendering.
- [Video, images and utilities](changelog/video_io.md) — Video and image helpers, sinks, windows, the cv2-free fallback, packaging, docs and examples.
- [Datasets and metrics](changelog/datasets_metrics.md) — Dataset loaders and exporters (YOLO, COCO, Pascal VOC), splits, mAP, mAR and confusion matrices.

## Unreleased

<!-- Add one bullet per change, starting with a bold topic label: `**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**`, `**Datasets and metrics**`. The release owner moves each entry to its topic page. See AGENTS.md. -->

- **Datasets and metrics**: `sv.ConfusionMatrix.from_tensors` now compares scores with `conf_threshold` at float32 precision or higher. Previously, a threshold of `0.5001` rounded down to `0.5` in float16, incorrectly keeping a score of `0.5`. That score is now excluded at `0.5001` and still included at `0.5`. ([#3341](https://github.com/roboflow/supervision/pull/3341))

- **Detections**: `sv.InferenceSlicer` now passes NumPy tiles to callbacks for Pillow inputs, with color images in BGR order. If your callback uses Pillow methods such as `getpixel()`, convert the tile with `sv.cv2_to_pillow(tile)` first. The slicer raises a `ValueError` if only some non-empty tiles have confidence scores, even with `sv.OverlapFilter.KEEP_ALL`. Callbacks that omit scores for all non-empty tiles require `sv.OverlapFilter.KEEP_ALL`. The oriented-box warning about sequential inference now appears once per call, even with `thread_workers=1`. `sv.box_non_max_merge` skips unnecessary self-comparisons that could raise `FloatingPointError` by subtracting infinite areas for float16 or float32 boxes. `sv.Detections.with_nmm` groups every row even when the score array overrides `__len__`. ([#3341](https://github.com/roboflow/supervision/pull/3341))

- **Masks and key points**: `sv.calculate_masks_centroids` computes the centroid of a `sv.CompactMask` with exact integer arithmetic, so a centroid just below a whole pixel is no longer rounded up by one pixel. ([#3341](https://github.com/roboflow/supervision/pull/3341))

- **Datasets and metrics**: `sv.DetectionDataset.from_labelme` now loads rectangle annotations as boxes when the image dimensions are null and masks are not needed. ([#3331](https://github.com/roboflow/supervision/pull/3331))

- **Masks and key points**: `sv.Detections.from_key_points` names a present joint by its slot when its name is `""` or `b""`. `sv.KeyPoints.from_detections` treats either empty name as padding, even at nonzero coordinates, and raises `ValueError` for boolean joint IDs mixed with integers, including in padding. If a deep copy raises `RuntimeError`, both conversions shallow-copy the affected per-object list or array. Selecting from `sv.KeyPoints` with one `keypoint_visibility` value per object no longer raises `IndexError`. Combining a zero-dimensional boolean row selector with a scalar anchor now preserves the object and joint axes. For example, `key_points[np.array(False), 1]` selects zero objects and keeps one joint column. ([#3340](https://github.com/roboflow/supervision/pull/3340))

- **Detections**: `sv.Detections.complement` and `sv.DepthMap.measure_detections` accept oriented boxes stored as flat `(N, 8)` corners, the layout that `sv.Detections.with_nmm` and `sv.Detections.with_fusion` keep, as well as `(N, 4, 2)`. Chaining a fused result into either raised `ValueError` before. When every input is empty, `sv.Detections.fuse` now tries a shallow copy of each `data` or `metadata` value that cannot be deep-copied. Values that reject both copies remain shared with the input. ([#3339](https://github.com/roboflow/supervision/pull/3339))

- **Datasets and metrics**: For annotation-only or YAML-only exports that require remapping source class IDs, `sv.DetectionDataset.as_yolo` and `sv.KeyPointsDataset.as_yolo` recheck the `data.yaml` paths supplied to `from_yolo`. Retargeting a symlink to a different class mapping after loading now raises `ValueError`. The shared export guard checks for collisions after Unicode normalization and case folding. In `sv.ClassificationDataset.as_folder_structure`, equivalent image names collide only when they map to the same destination, so they remain valid in different class directories. ([#3338](https://github.com/roboflow/supervision/pull/3338))

- **Annotators**: When `use_mask=True` and detections carry segmentation masks, `sv.BlurAnnotator` and `sv.PixelateAnnotator` treat hidden mask entries as background and leave hidden scene channels unchanged. A very large `kernel_size` on a mask no longer allocates padded images in proportion to its area. When blending a partially masked label map, `sv.LabelMapAnnotator` leaves masked entries unpainted and preserves the scene's mask. Fully masked label maps remain unsupported. With NumPy `float64` opacity, `sv.MaskAnnotator` now rounds sparse masks on a BGRA scene the same way as compositing the same region in one pass. Painting a partial selection with `sv.LabelMapAnnotator`, `sv.DepthAnnotator`, `sv.NormalMapAnnotator` or `sv.GradientMapAnnotator` onto a scene whose pixels overlap in memory, or a masked scene whose mask shares that memory, now raises `ValueError`. ([#3343](https://github.com/roboflow/supervision/pull/3343))

- **Masks and key points**: `sv.mask_iou_batch`, and with it `sv.mask_non_max_merge` and mask non-maximum suppression, count the masked pixels of a NumPy masked array as background instead of reading their hidden values. ([#3343](https://github.com/roboflow/supervision/pull/3343))

- **Masks and key points**: `sv.polygon_to_mask` scans at most one frame height of offscreen rows, however far a vertex lies above the frame. The mask matches `cv2.fillPoly`. The fallback now clips edges like OpenCV, so some edge pixels can change. ([#3337](https://github.com/roboflow/supervision/pull/3337))

- **Annotators**: `sv.ColorAnnotator` blends boxes on eligible 8-bit BGRA scenes up to 32 rows at a time instead of the whole region around them. Output is identical; other scenes and opacities keep the previous blend. With 10 boxes spread over a 4K BGRA frame, a call takes about 35 ms instead of 165 ms and peak memory falls from about 373 MiB to 35 MiB. ([#3333](https://github.com/roboflow/supervision/pull/3333))

- **Annotators**: `sv.MaskAnnotator` paints masks on a three-channel layer for 8-bit BGRA scenes and blends eligible regions up to 32 rows at a time instead of the whole region. Output is identical; other regions and opacities keep the previous blend. With two large overlapping masks on a 4K BGRA frame, a call takes about 140 ms instead of 310 ms and peak memory falls from about 483 MiB to 38 MiB. ([#3334](https://github.com/roboflow/supervision/pull/3334))

- **Masks and key points**: On larger images with NumPy 2.0 or later, `sv.mask_iou_batch` can skip pairs of dense boolean masks whose boxes do not intersect. It can still use a full-frame matrix product when that is estimated to be cheaper. Skipping pairs can speed up `sv.Detections.with_nms` on masks. The overlaps are identical. ([#3332](https://github.com/roboflow/supervision/pull/3332))

- **Video and utilities**: without OpenCV, video reading decodes several frames at once, as OpenCV does. Frames of intact files are identical; reading uses more memory, and the first frame can arrive later. ([#3330](https://github.com/roboflow/supervision/pull/3330))

- **Masks and key points**: `sv.CompactMask.resize` now splits runs longer than 2,147,483,647 pixels, preserving pixel totals without raising `OverflowError`. `sv.rle_to_mask` raises `ValueError` when uncompressed counts are nested, scalar or outside the int32 range. Decoding wide runs can use memory close to the output mask size. Cropping full-image COCO counts uses working memory proportional to the number of input run boundaries plus the boundaries in the selected columns. ([#3342](https://github.com/roboflow/supervision/pull/3342))

- **Masks and key points**: `sv.mask_to_rle` and `sv.CompactMask.to_coco_rle` write compressed COCO RLE with array operations, and `sv.mask_to_rle` scans only the columns from the first to the last with foreground, which also speeds up saving COCO datasets. The encoding is unchanged for boolean masks stored as zeros and ones. In boolean views, `sv.mask_to_rle` now treats consecutive nonzero bytes as one foreground run even when their values differ. ([#3275](https://github.com/roboflow/supervision/pull/3275), [#3327](https://github.com/roboflow/supervision/pull/3327))

- **Masks and key points**: `sv.CompactMask.resize` can sample stored runs directly when the target crop is large relative to the number of runs. A small target crop can still require decoding the entire source crop. Resizing starts threads only when there are many pixels to resize. The resized masks are identical. ([#3329](https://github.com/roboflow/supervision/pull/3329))

- **Masks and key points**: On larger images with NumPy 2.0 or later, `sv.Detections.with_nmm` and `sv.mask_non_max_merge` can skip pairs of dense boolean masks whose boxes do not intersect and avoid copying masks per class. When merging by class, they still copy the mask of a class with just one detection. The merge groups are identical. ([#3328](https://github.com/roboflow/supervision/pull/3328))

- **Masks and key points**: `sv.KeyPoints.from_detections` now raises `ValueError` for a boolean `keypoints_class_id` array, including a boolean mixed with integers in an object array, instead of reading `False` and `True` as joint slots 0 and 1. A boolean array is a mask, not joint ids. ([#3326](https://github.com/roboflow/supervision/pull/3326))

- **Masks and key points**: `sv.rle_to_mask` and `sv.CompactMask.from_coco_rle` decode compressed COCO RLE with array operations. On larger images with few runs, `sv.rle_to_mask` expands only the region that holds foreground. This also speeds up `sv.Detections.from_inference`, `sv.Detections.from_sam` and COCO dataset loading. Decoded masks are identical. `sv.rle_to_mask` now returns a C-contiguous array, and compressed counts outside the int32 range are rejected on NumPy 1.x too. ([#3323](https://github.com/roboflow/supervision/pull/3323))

- **Datasets and metrics**: `sv.ConfusionMatrix` now preserves confidence scores wider than `float32`, such as `float64`, when filtering masks and preparing validation images. A score just below the threshold could previously round up and keep the prediction. ([#3320](https://github.com/roboflow/supervision/pull/3320))

- **Detections**: `sv.Detections.with_fusion` and `sv.Detections.fuse` no longer let the dtype of `class_id` set the dtype of the fused boxes and scores. Before, `float32` `xyxy` and `confidence` with integer `class_id` such as `int64` came back as `float64`, while `class_agnostic=True` or a narrower `class_id` such as `int16` kept `float32`. Now `xyxy` and `confidence` follow only their own dtypes, widened to at least `float32`: `float32` and `float16` input give `float32`, `float64` input stays `float64`, and integer boxes follow NumPy promotion with the scores, so `int32` and `int64` give `float64` as before. This applies to axis-aligned, mask and oriented-box fusion of inputs with rows; fused oriented corners remain `float64`, and this change does not touch empty inputs. Fused scores are cast before sorting, so rounding to `float32` can create ties that reorder groups. Rounding can also change which scores pass a strict confidence threshold. Pass `float64` boxes and scores to keep the previous precision. A fused oriented box whose envelope is finite but overflows `float32` when cast, as happens near `3e38`, now raises `ValueError` instead of returning `inf`; pass `float64` `xyxy` for such data. ([#3317](https://github.com/roboflow/supervision/pull/3317))

- **Detections**: `sv.Detections.fuse` keeps the fields that every input has when all inputs are empty. Before, fusing only empty inputs returned a result without `data`, `metadata`, `mask` and `tracker_id`, as `sv.Detections.empty()` does; now the empty result keeps them, with the first input's dtypes and mask shape. A plain `sv.Detections.empty()` among the inputs has none of these fields, so the result then has none either. Metadata values whose comparison raises `ValueError` or `TypeError`, such as object arrays holding arrays, now count as conflicting, for inputs with rows as well: `merge` reports a conflict and `fuse` drops that key, where both raised an ambiguous truth value error. Fusion is otherwise unchanged. ([#3316](https://github.com/roboflow/supervision/pull/3316))

- **Video and utilities**: Without OpenCV, video reading and writing no longer raise PyAV 19.1 deprecation warnings for stream width, height and pixel format. ([#3309](https://github.com/roboflow/supervision/pull/3309))

- **Annotators**: `sv.HeatMapAnnotator` on BGRA scenes composites up to 32 rows at a time, and only the heated pixels where they are sparse, instead of the whole region around all heat. Output is identical. Scenes whose pixels share memory and array subclasses are composited in one pass, and BGR scenes are unchanged. With 10 heated spots spread over a 4K BGRA frame, a call takes about 24 ms instead of 167 ms and peak memory falls from about 353 MiB to 103 MiB. ([#3308](https://github.com/roboflow/supervision/pull/3308))

- **Masks and key points**: Selecting a joint with a zero-dimensional NumPy integer array, as in `key_points[[1, 0], np.array(1)]`, now works like `key_points[[1, 0], 1]` instead of raising `ValueError`. ([#3321](https://github.com/roboflow/supervision/pull/3321))

- **Detections**: `sv.Detections.with_nmm` and `sv.mask_non_max_merge` can match compact masks against a decoded union of each group, reuse decoded crops between rounds and skip pairs whose crop boxes share too few pixels to reach the threshold. Merge groups are unchanged. ([#3300](https://github.com/roboflow/supervision/pull/3300))

- **Annotators**: `sv.CropAnnotator` copies only the crops instead of the whole scene when the boxes have a total area of less than half of it. On 8-bit BGRA scenes, crops and other overlays that are fully opaque, such as `sv.IconAnnotator` icons, can be pasted without blending when the scene has a compatible pixel layout; array subclasses such as masked arrays, non-uint8 overlays and scenes with incompatible strides are still blended. Output is identical. With 10 boxes of 160×320 pixels spread over an opaque 4K BGRA frame, a call takes about 2.5 ms instead of 43 ms and peak memory falls from about 43 MiB to 4 MiB; on BGR the time is similar and memory falls from about 25 MiB to 3 MiB. Crops that together cover half the scene or more still copy the whole scene. ([#3307](https://github.com/roboflow/supervision/pull/3307))

- **Annotators**: `sv.LabelAnnotator` on BGRA scenes composites each text line in a buffer of the text's size instead of the scene's. Output is identical; BGR and gray scenes, mirrored and non-ASCII text, and text with coordinates outside the 32-bit range are drawn as before. With 10 short labels on a 4K BGRA frame, a call takes about 0.5 ms instead of 2.9 ms and no longer allocates about 8 MiB. ([#3306](https://github.com/roboflow/supervision/pull/3306))

- **Detections**: `sv.Detections.with_nmm` can also select winning rows in one pass when detections carry boolean or compact masks, writing each group's mask union into its winning row. ([#3301](https://github.com/roboflow/supervision/pull/3301))

- **Masks and key points**: New `sv.Detections.from_key_points` and `sv.KeyPoints.from_detections` convert between the two containers, so boxes, masks and key points can travel in one `sv.Detections`. Key points are stored in `data` as `keypoints_xy`, `keypoints_confidence`, `keypoints_class_id` and `keypoints_class_name`, the layout Roboflow Workflows uses, plus `keypoints_visible` only when `visible` is supplied. `from_detections` pads shorter poses to 17 slots for COCO only if the batch has at least one present joint and every present joint has a matching COCO name and ID. `sv.Detections.merge` needs the same number of key points per object in every input. Key point selection on `sv.KeyPoints` now also indexes an `(n, m)` `data["keypoints_class_name"]` entry by joint. ([#3305](https://github.com/roboflow/supervision/pull/3305))

- **Datasets and metrics**: Merging YOLO detection or pose datasets with the same mapping from consecutive IDs to unique class names now preserves class assignments when exporting only labels or only `data.yaml`. If a merge reordered those IDs and an existing source YAML has a changed class mapping or cannot be read, partial export raises `ValueError`. Export labels and YAML together to normalize IDs. ([#3312](https://github.com/roboflow/supervision/pull/3312), [#3322](https://github.com/roboflow/supervision/pull/3322))

- **Annotators**: Without OpenCV, thick polyline outlines on contiguous uint8 BGR frames can use smaller per-segment masks when the edges cover a small part of their bounding box. ([#3289](https://github.com/roboflow/supervision/pull/3289))

- **Annotators**: `sv.DepthMap.measure_detections` now measures depth inside each oriented box when detections have corners but no masks. It raises `ValueError` if the corners have a shape other than `(N, 4, 2)` or a fully finite polygon has truncated pixel coordinates outside the `int32` range. A polygon with any non-finite corner yields `NaN`. Large finite depths no longer overflow when averaging the two middle pixels. Masks still take priority, and ordinary boxes keep their existing rounding and clipping. ([#3315](https://github.com/roboflow/supervision/pull/3315))

- **Annotators**: Without OpenCV, `sv.MaskAnnotator` can blend sparse masks within their individual crops on large uint8 BGR regions. ([#3288](https://github.com/roboflow/supervision/pull/3288))

- **Detections**: `sv.Detections.with_nms` can process large batches of axis-aligned boxes in blocks to reduce temporary memory during suppression. ([#3287](https://github.com/roboflow/supervision/pull/3287))

- **Masks and key points**: `sv.CompactMask.from_crops` builds masks from per-object boolean arrays and their positions. Pass `cache_crops=True` to reuse the pixels across repeated crop reads. ([#3284](https://github.com/roboflow/supervision/pull/3284))

- **Masks and key points**: `sv.CompactMask.repack()` can tighten crops with few runs directly from those runs, avoiding a decoded pixel buffer. It raises `OverflowError` if tightening moves a crop origin outside the int32 range. ([#3283](https://github.com/roboflow/supervision/pull/3283))

- **Video and utilities**: `sv.letterbox_image` and `sv.resize_image` can sample exact integer reductions of 8-bit images directly on the NumPy backend. Padding with identical byte values can use a scalar fill. ([#3281](https://github.com/roboflow/supervision/pull/3281))

- **Annotators**: `sv.LabelAnnotator` can reuse measurements and small monochrome masks for repeated labels within a frame on the Pillow fallback. ([#3280](https://github.com/roboflow/supervision/pull/3280))

- **Masks and key points**: On NumPy 2 and later, `sv.mask_iou_batch` can count packed bits for small batches of large boolean masks even when their float copies fit in memory. ([#3276](https://github.com/roboflow/supervision/pull/3276))

- **Detections**: `sv.Detections.with_nmm` can select winning rows in one pass for finite, axis-aligned float32 and float64 boxes without masks. ([#3279](https://github.com/roboflow/supervision/pull/3279))

- **Annotators**: `sv.MaskAnnotator` can paint larger BGR masks by channel. The NumPy backend can blend large byte images using integer averaging for equal half weights or a flat lookup table for other weights. ([#3278](https://github.com/roboflow/supervision/pull/3278))

- **Detections**: `sv.Detections.with_nmm` computes axis-aligned box overlaps in small batches to reduce the number of IoU calls while preserving greedy grouping. ([#3277](https://github.com/roboflow/supervision/pull/3277))

- **Masks and key points**: `sv.mask_iou_batch` can use tight crops for small batches of high-resolution boolean masks. The crop encoder treats consecutive nonzero bytes in boolean views as one foreground run. ([#3275](https://github.com/roboflow/supervision/pull/3275))

- **Masks and key points**: `sv.calculate_masks_centroids` now uses row and column sums for dense masks, avoiding full-frame coordinate grids. ([#3274](https://github.com/roboflow/supervision/pull/3274))

- **Detections**: New `Detections.complement(resolution_wh)` returns one detection whose mask is every pixel the others do not cover, so you can apply `sv.MaskAnnotator` to the background of a frame, for example to dim or tint everything outside your objects. ([#3257](https://github.com/roboflow/supervision/pull/3257))

- **Masks and key points**: `sv.mask_to_polygons` searches for contours only in a padded box around a large mask's pixels when that box covers at most half the frame, so `sv.PolygonAnnotator` no longer copies the whole frame per dense object mask and, with OpenCV, is up to about 4 times faster when objects cover a small part of the frame. Dataset exports also skip that copy but gain little speed. Masks of fewer than 65,536 pixels (256x256), masks touching every edge, masks that are not 2-D and array subclasses keep the whole-frame search; so do larger boxes, after one extra bounds pass. The polygons are unchanged. ([#3248](https://github.com/roboflow/supervision/pull/3248))

- **Annotators**: `sv.HeatMapAnnotator` is faster on scenes without an alpha channel, such as BGR and grayscale scenes and Pillow images converted to them: it gathers the heat pixels once instead of twice, so the saving grows with the heat area. Output and BGRA scenes are unchanged, and peak traced memory was unchanged in the measured cases. ([#3247](https://github.com/roboflow/supervision/pull/3247))

- **Annotators**: `sv.MaskAnnotator` on BGRA scenes now composites only the pixels its masks cover when they cover less than a quarter of the box around all masks, instead of the whole box. Output is identical; BGR, gray and Pillow scenes, masks covering more of the box, array subclasses, scenes whose pixels may share memory, and an opacity that is not a plain number in [0, 1] are composited as before. With 10 masks of 60×90 pixels spread over a 4K BGRA frame, a call takes about 28 ms instead of 190 ms and its tracemalloc peak is about 38 MiB instead of 410 MiB. ([#3232](https://github.com/roboflow/supervision/pull/3232))

- **Annotators**: `sv.HaloAnnotator` now blurs only the parts of the frame around the masks instead of the whole frame, with unchanged results for 8-bit images. With 10 separate masks of 60×90 pixels on a 1080p BGR frame, `annotate()` takes about 5–8 ms instead of 18–33 ms, and peak memory falls from about 16 MiB to 2 MiB. The whole frame is still blurred, as before, when there are more than 64 masks, when a mask has no pixels (for a compact mask, none in its stored crop, even if the crop extends past the frame), is outside the frame or does not match the frame size, when `kernel_size` is not a positive integer, when custom color classes or array subclasses for color lookup are used, or when the regions would cover half of the frame or more. ([#3231](https://github.com/roboflow/supervision/pull/3231))

- **Annotators**: `sv.BlurAnnotator` and `sv.PixelateAnnotator` take `use_mask=True` to filter the pixels inside `detections.mask` instead of the box, using only pixels inside the mask, so you can blur or pixelate the background by passing `detections.complement(resolution_wh)`. `kernel_size` or `pixel_size` is required with it. ([#3295](https://github.com/roboflow/supervision/pull/3295))

- **Annotators**: `sv.DepthAnnotator`, `sv.NormalMapAnnotator` and `sv.GradientMapAnnotator` now preserve the scene's mask when drawing on a NumPy masked array, even when every map pixel is valid. ([#3297](https://github.com/roboflow/supervision/pull/3297))

- **Video and utilities**: Without OpenCV, boolean images are now saved as 0 and 255 instead of 0 and 1, matching OpenCV 5.1. This affects boolean arrays written through `sv.ImageSink`, or in-memory images exported with `sv.ClassificationDataset.as_folder_structure`; pass `array.astype(np.uint8)` to keep 0 and 1. ([#3207](https://github.com/roboflow/supervision/pull/3207))

- **Video and utilities**: On macOS arm64 with OpenCV 5.1, bilinear `uint8` resize without OpenCV does not always match `cv2.resize`. Exact halving (`fx=fy=0.5`) of some images with an odd width or height can differ widely, by more than 100 levels on some noisy images; `sv.PixelateAnnotator(pixel_size=2)` reaches this case. Halving even-sized grayscale, BGR and BGRA images matches, and other resizes we measured differ by only a few levels. ([#3207](https://github.com/roboflow/supervision/pull/3207))

- **Datasets and metrics**: `sv.DetectionDataset.as_pascal_voc` and `sv.DetectionDataset.as_createml` now reject non-empty detections missing `class_id` before copying images or writing annotations. Pascal VOC checks the annotation path before creating the image directory, even for string subclasses. Image-only exports still work without class IDs. ([#3313](https://github.com/roboflow/supervision/pull/3313))

- **Datasets and metrics**: Type annotations in `supervision.metrics.detection` are wider, with no change in runtime behavior. `detections_to_tensor` is annotated to return `npt.NDArray[np.floating[Any]]` instead of `npt.NDArray[np.float32]`, and its docstring now says that `with_confidence=True` keeps a wider confidence dtype such as `float64`. `ConfusionMatrix.from_tensors` accepts any `Sequence` of floating-point arrays for `predictions` and `targets` instead of only a `list` of `float32` arrays, and `ConfusionMatrix.evaluate_detection_batch` accepts floating-point arrays of any precision. If your type-checked code assigns the result of `detections_to_tensor` to a `float32` annotation, widen that annotation or convert the result with `.astype(np.float32)`. ([#3204](https://github.com/roboflow/supervision/pull/3204))

- **Datasets and metrics**: `supervision.metrics.MeanAverageRecall` now preserves `float64` confidence differences when ranking predictions, so distinct scores no longer tie at the detection limit due to `float32` rounding. ([#3314](https://github.com/roboflow/supervision/pull/3314))

- **Detections**: Axis-aligned box NMS computes pairwise overlaps in blocks, reducing temporary memory from quadratic to linear in the number of detections while preserving suppression results. ([#3203](https://github.com/roboflow/supervision/pull/3203))

- **Masks and key points**: `calculate_masks_centroids` computes `CompactMask` centroids directly from foreground run endpoints, avoiding dense crops and per-column expansion of long runs. ([#3201](https://github.com/roboflow/supervision/pull/3201), [#3282](https://github.com/roboflow/supervision/pull/3282))

- **Detections**: `sv.polygon_to_mask`, `sv.Detections.from_inference` and `sv.Detections.from_sam3` now clip finite polygon coordinates to the signed 32-bit range. Previously a coordinate beyond it could give a wrong mask, or raise `OverflowError` in `from_sam3`. `from_inference` still drops all masks in the batch if an integer vertex coordinate exceeds the `float64` range. Non-finite vertices in `sv.polygon_to_mask` are deprecated in `0.34.0` and will raise `ValueError` in `0.37.0`. ([#3221](https://github.com/roboflow/supervision/pull/3221), [#3228](https://github.com/roboflow/supervision/pull/3228))

- **Detections**: Starting in `0.34.0`, `CompactMask` warns when a boolean row mask of the wrong length still selects rows, and will raise `IndexError` in `0.37.0`. Indexing `Detections` or `CompactMask` with a Python boolean, or `KeyPoints` rows with a boolean scalar or zero-dimensional boolean array, is deprecated in `0.34.0` and will raise `TypeError` in `0.37.0`. Use integer row indices or a one-dimensional mask with one boolean per row. ([#3221](https://github.com/roboflow/supervision/pull/3221))

- **Detections**: `sv.InferenceSlicer` raises `ValueError` when it is built with an `iou_threshold` outside the closed range from `0` to `1`, for every `overlap_filter`. Before, such a value raised only in the overlap filter after the callback had run on every slice, and was accepted silently with `keep_all` or when no slice had detections. ([#3311](https://github.com/roboflow/supervision/pull/3311))

- **Detections**: `sv.Detections.complement`, `sv.Detections.from_sam3` and the `sv.Detections.from_vlm` parsers that use the shared resolution check (all but Moondream and Florence-2 segmentation, including Qwen2.5-VL's `input_wh`) raise `ValueError` when a dimension is a `bool`, and accept NumPy integers other than `np.timedelta64`. `sv.InferenceSlicer` now also rejects `np.timedelta64` sizes. The validation remains compatible with the minimum supported NumPy version. Before, `True` passed as a 1 px dimension, so for example `complement(resolution_wh=(True, True))` returned a 1×1 mask, `(np.int64(640), np.int64(480))` was rejected as not integers, and `InferenceSlicer(slice_wh=np.timedelta64(640, "ns"))` was taken as 640 px. ([#3345](https://github.com/roboflow/supervision/pull/3345))

- **Detections**: `sv.InferenceSlicer` raises `ValueError` when `slice_wh` or `overlap_wh` holds a float or a `bool`, and accepts NumPy integers. Before, floats in tuples could give fractional slice origins: ordinary image crops rounded them and raster windows truncated them, while detection boxes were moved by the fractional offsets. Scalar floats were already rejected; `True` became a 1 px slice; and `np.int64(640)` was rejected. Pass whole-number sizes as `int`, for example `slice_wh=640` instead of `640.0`. ([#3336](https://github.com/roboflow/supervision/pull/3336))

## Releases

Each release links to its GitHub release page.

- <a id="0330-dec-5-2026"></a>[0.33.0](https://github.com/roboflow/supervision/releases/tag/0.33.0) · *Dec 5, 2026* · **Detection fusion and faster Inference parsing**
    - **Breaking changes, removals and deprecations**: Check native oriented-box payloads, overlap-filter values, removed arguments and deprecated APIs before upgrading.
    - <a id="0331-dec-9-2026"></a>[0.33.1](https://github.com/roboflow/supervision/releases/tag/0.33.1) · *Dec 9, 2026* · **Oriented boxes, La scenes and safer video writing**
    - <a id="0332-dec-10-2026"></a>[0.33.2](https://github.com/roboflow/supervision/releases/tag/0.33.2) · *Dec 10, 2026* · **Safer classification export, JSON-ready line counts and annotator fixes**
    - <a id="0333-dec-12-2026"></a>[0.33.3](https://github.com/roboflow/supervision/releases/tag/0.33.3) · *Dec 12, 2026* · **Labels that stay in frame, exact edge distances and safer JSON, YAML and dataset writing**
    - <a id="0334-dec-14-2026"></a>[0.33.4](https://github.com/roboflow/supervision/releases/tag/0.33.4) · *Dec 14, 2026* · **Safer dataset exports, Pascal VOC labels across filename case and exact depth lookups**
- <a id="0320-nov-18-2026"></a>[0.32.0](https://github.com/roboflow/supervision/releases/tag/0.32.0) · *Nov 18, 2026* · **Zone counting, dwell time and semantic segmentation**
    - **Removals and deprecations**: APIs deprecated in `0.29.0` are removed, and new deprecations are scheduled for removal in `0.35.0`.
    - <a id="0321-nov-24-2026"></a>[0.32.1](https://github.com/roboflow/supervision/releases/tag/0.32.1) · *Nov 24, 2026* · **BGRA scenes and metric fixes**
    - <a id="0322-nov-25-2026"></a>[0.32.2](https://github.com/roboflow/supervision/releases/tag/0.32.2) · *Nov 25, 2026* · **Correct YOLO classes, pose joints and VLM parsing**
    - <a id="0323-nov-26-2026"></a>[0.32.3](https://github.com/roboflow/supervision/releases/tag/0.32.3) · *Nov 26, 2026* · **Oriented soft-NMS, stable Pascal VOC ids and crowd-aware metrics**
- <a id="0310-oct-16-2026"></a>[0.31.0](https://github.com/roboflow/supervision/releases/tag/0.31.0) · *Oct 16, 2026* · **Depth, moving cameras and pose mAP**
    - <a id="0311-oct-20-2026"></a>[0.31.1](https://github.com/roboflow/supervision/releases/tag/0.31.1) · *Oct 20, 2026* · **Recall that matches COCO, boxes that don't overflow**
    - <a id="0312-oct-24-2026"></a>[0.31.2](https://github.com/roboflow/supervision/releases/tag/0.31.2) · *Oct 24, 2026* · **Pascal VOC boxes that match the devkit**
    - <a id="0313-oct-28-2026"></a>[0.31.3](https://github.com/roboflow/supervision/releases/tag/0.31.3) · *Oct 28, 2026* · **Grayscale annotators, OpenCV-exact fallbacks, and merged YOLO polygons**
    - <a id="0314-nov-3-2026"></a>[0.31.4](https://github.com/roboflow/supervision/releases/tag/0.31.4) · *Nov 3, 2026* · **Stricter dataset export, COCO-exact recall buckets, and a closer NumPy fallback**
    - <a id="0315-nov-5-2026"></a>[0.31.5](https://github.com/roboflow/supervision/releases/tag/0.31.5) · *Nov 5, 2026* · **Line counts through occlusion, the exact clipper for oriented boxes, and right-to-left labels**
    - <a id="0316-nov-10-2026"></a>[0.31.6](https://github.com/roboflow/supervision/releases/tag/0.31.6) · *Nov 10, 2026* · **Key points on empty frames, zero-shot Transformers results, and drawing on grayscale and palette scenes**
    - <a id="0317-nov-11-2026"></a>[0.31.7](https://github.com/roboflow/supervision/releases/tag/0.31.7) · *Nov 11, 2026* · **Pycocotools-matching mAP, stricter key point and CSV inputs, and edge-case fixes for zones and dataset exports**
- <a id="0300-aug-4-2026"></a>[0.30.0](https://github.com/roboflow/supervision/releases/tag/0.30.0) · *Aug 4, 2026* · **Run supervision without OpenCV**
    - <a id="0301-aug-24-2026"></a>[0.30.1](https://github.com/roboflow/supervision/releases/tag/0.30.1) · *Aug 24, 2026* · **Numeric-precision and stability fixes**
    - <a id="0302-sep-3-2026"></a>[0.30.2](https://github.com/roboflow/supervision/releases/tag/0.30.2) · *Sep 3, 2026* · **Detection numeric-correctness fixes**
    - <a id="0303-sep-14-2026"></a>[0.30.3](https://github.com/roboflow/supervision/releases/tag/0.30.3) · *Sep 14, 2026* · **Pose, VLM, and video/CSV crash and correctness fixes**
    - <a id="0304-sep-17-2026"></a>[0.30.4](https://github.com/roboflow/supervision/releases/tag/0.30.4) · *Sep 17, 2026* · **Dataset, connector, and key point correctness fixes**
    - <a id="0305-sep-22-2026"></a>[0.30.5](https://github.com/roboflow/supervision/releases/tag/0.30.5) · *Sep 22, 2026* · **Tracking, metrics, and image-drawing correctness fixes**
    - <a id="0306-sep-29-2026"></a>[0.30.6](https://github.com/roboflow/supervision/releases/tag/0.30.6) · *Sep 29, 2026* · **Pillow-conversion, dataset-export, and line-crossing correctness fixes**
    - <a id="0307-oct-4-2026"></a>[0.30.7](https://github.com/roboflow/supervision/releases/tag/0.30.7) · *Oct 4, 2026* · **Fewer hangs, truer mAP**
    - <a id="0308-oct-6-2026"></a>[0.30.8](https://github.com/roboflow/supervision/releases/tag/0.30.8) · *Oct 6, 2026* · **Sharper video, cleaner labels**
    - <a id="0309-oct-8-2026"></a>[0.30.9](https://github.com/roboflow/supervision/releases/tag/0.30.9) · *Oct 8, 2026* · **Closer to OpenCV without OpenCV**
- <a id="0290-jun-15-2026"></a>[0.29.0](https://github.com/roboflow/supervision/releases/tag/0.29.0) · *Jun 15, 2026*
    - <a id="0290post0-jun-17-2026"></a>[0.29.0.post0](https://github.com/roboflow/supervision/releases/tag/0.29.0.post0) · *Jun 17, 2026*
    - <a id="0291-jun-23-2026"></a>[0.29.1](https://github.com/roboflow/supervision/releases/tag/0.29.1) · *Jun 23, 2026*
- <a id="0280-apr-30-2026"></a>[0.28.0](https://github.com/roboflow/supervision/releases/tag/0.28.0) · *Apr 30, 2026*
- <a id="0270-nov-16-2025"></a>[0.27.0](https://github.com/roboflow/supervision/releases/tag/0.27.0) · *Nov 16, 2025*
    - [0.27.0.post2](https://github.com/roboflow/supervision/releases/tag/0.27.0.post2) · *Mar 14, 2026*
- <a id="0260-jul-16-2025"></a>[0.26.0](https://github.com/roboflow/supervision/releases/tag/0.26.0) · *Jul 16, 2025*
    - <a id="0261-jul-22-2025"></a>[0.26.1](https://github.com/roboflow/supervision/releases/tag/0.26.1) · *Jul 22, 2025*
- <a id="0250-nov-12-2024"></a>[0.25.0](https://github.com/roboflow/supervision/releases/tag/0.25.0) · *Nov 12, 2024*
- <a id="0240-oct-4-2024"></a>[0.24.0](https://github.com/roboflow/supervision/releases/tag/0.24.0) · *Oct 4, 2024*
- <a id="0230-aug-28-2024"></a>[0.23.0](https://github.com/roboflow/supervision/releases/tag/0.23.0) · *Aug 28, 2024*
- <a id="0220-jul-12-2024"></a>[0.22.0](https://github.com/roboflow/supervision/releases/tag/0.22.0) · *Jul 12, 2024*
- <a id="0210-jun-5-2024"></a>[0.21.0](https://github.com/roboflow/supervision/releases/tag/0.21.0) · *Jun 5, 2024*
- <a id="0200-april-24-2024"></a>[0.20.0](https://github.com/roboflow/supervision/releases/tag/0.20.0) · *April 24, 2024*
- <a id="0190-march-15-2024"></a>[0.19.0](https://github.com/roboflow/supervision/releases/tag/0.19.0) · *March 15, 2024*
- <a id="0180-january-25-2024"></a>[0.18.0](https://github.com/roboflow/supervision/releases/tag/0.18.0) · *January 25, 2024*
- <a id="0170-december-06-2023"></a>[0.17.0](https://github.com/roboflow/supervision/releases/tag/0.17.0) · *December 06, 2023*
    - [0.17.1](https://github.com/roboflow/supervision/releases/tag/0.17.1) · *Dec 8, 2023*
- <a id="0160-october-19-2023"></a>[0.16.0](https://github.com/roboflow/supervision/releases/tag/0.16.0) · *October 19, 2023*
- <a id="0150-october-5-2023"></a>[0.15.0](https://github.com/roboflow/supervision/releases/tag/0.15.0) · *October 5, 2023*
- <a id="0140-august-31-2023"></a>[0.14.0](https://github.com/roboflow/supervision/releases/tag/0.14.0) · *August 31, 2023*
- <a id="0130-august-8-2023"></a>[0.13.0](https://github.com/roboflow/supervision/releases/tag/0.13.0) · *August 8, 2023*
- <a id="0120-july-24-2023"></a>[0.12.0](https://github.com/roboflow/supervision/releases/tag/0.12.0) · *July 24, 2023*
- <a id="0110-june-28-2023"></a>[0.11.0](https://github.com/roboflow/supervision/releases/tag/0.11.0) · *June 28, 2023*
    - <a id="0111-june-29-2023"></a>[0.11.1](https://github.com/roboflow/supervision/releases/tag/0.11.1) · *June 29, 2023*
- <a id="0100-june-14-2023"></a>[0.10.0](https://github.com/roboflow/supervision/releases/tag/0.10.0) · *June 14, 2023*
- <a id="090-june-7-2023"></a>[0.9.0](https://github.com/roboflow/supervision/releases/tag/0.9.0) · *June 7, 2023*
- <a id="080-may-17-2023"></a>[0.8.0](https://github.com/roboflow/supervision/releases/tag/0.8.0) · *May 17, 2023*
- <a id="070-may-11-2023"></a>[0.7.0](https://github.com/roboflow/supervision/releases/tag/0.7.0) · *May 11, 2023*
- <a id="060-april-19-2023"></a>[0.6.0](https://github.com/roboflow/supervision/releases/tag/0.6.0) · *April 19, 2023*
- <a id="050-april-10-2023"></a>[0.5.0](https://github.com/roboflow/supervision/releases/tag/0.5.0) · *April 10, 2023*
    - <a id="051-april-12-2023"></a>[0.5.1](https://github.com/roboflow/supervision/releases/tag/0.5.1) · *April 12, 2023*
    - <a id="052-april-13-2023"></a>[0.5.2](https://github.com/roboflow/supervision/releases/tag/0.5.2) · *April 13, 2023*
- <a id="040-april-5-2023"></a>[0.4.0](https://github.com/roboflow/supervision/releases/tag/0.4.0) · *April 5, 2023*
- <a id="030-march-6-2023"></a>[0.3.0](https://github.com/roboflow/supervision/releases/tag/0.3.0) · *March 6, 2023*
    - <a id="031-march-6-2023"></a>[0.3.1](https://github.com/roboflow/supervision/releases/tag/0.3.1) · *March 6, 2023*
    - <a id="032-march-23-2023"></a>[0.3.2](https://github.com/roboflow/supervision/releases/tag/0.3.2) · *March 23, 2023*
- <a id="020-february-2-2023"></a>[0.2.0](https://github.com/roboflow/supervision/releases/tag/0.2.0) · *February 2, 2023*
- <a id="010-january-19-2023"></a>[0.1.0](https://github.com/roboflow/supervision/releases/tag/0.1.0) · *January 19, 2023*
    - Say hello to Supervision 👋
