---
description: Full version history of the supervision Python library — release notes, breaking changes, new features, and deprecations for every version.
date_modified: 2026-12-05
---

# Changelog

### 0.33.0 <small>Dec 5, 2026</small>

- `sv.scale_image` preserves exactly represented fractional dimensions just below an integer instead of rounding them up, and accepts fractional NumPy scalar factors with NumPy 1.x. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- `sv.PolygonZone.occupancy_ratio` preserves the pixel boundary of a transformed box even when its finite coordinates are too large for pixel-sized differences in `float64`. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- With the PyAV fallback, `sv.get_video_frames_generator` and `sv.process_video` now raise `RuntimeError` when the capture records a decoder error while seeking, reading, or skipping frames, with the original error in the exception cause chain. Decoder errors during a separate frame-count scan can still propagate directly. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- With the OpenCV 5.0 backend, a negative `text_scale` now raises `ValueError` in `sv.draw_text` and annotators that pass label text to OpenCV, preventing a possible Python process abort. The guard applies only to OpenCV 5.0. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- `sv.PolygonZone.occupancy_ratio` with a `coord_transform` no longer discards a sheared or perspective-mapped box solely because the difference between finite corner coordinates overflows `float64`. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- `sv.PolygonZone.occupancy_ratio` with a `coord_transform` accumulates row spans one transformed quadrilateral at a time, reducing temporary row-span storage for many sheared boxes. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- Without OpenCV, `sv.draw_image` and other unchanged-mode reads from file paths buffer the full file only after Pillow recognizes it as PNG, so Pillow can reject a non-image file without buffering it first. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- `supervision.detection.line_zone` again exposes `cross_product` during its deprecation window. ([#3160](https://github.com/roboflow/supervision/pull/3160))

- `sv.InferenceSlicer` drops tracker IDs before merging when only some non-empty tiles provide them and warns once per slicer instance. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.Detections.with_nms`, `sv.Detections.with_nmm` and `sv.Detections.with_soft_nms` no longer treat two integer `class_id` values above `2**53` as one class when comparing masks or oriented boxes. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.CompactMask.from_coco_rle(..., resize=True)` and the run-space resize in `sv.Detections.from_inference(..., compact_masks=True)` merge adjacent sampled runs before copying them into target columns and expand those columns in blocks to limit temporary memory for fragmented masks. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.mask_iou_batch` and mask NMS/NMM preserve exact union pixel counts in float32 through `2**24` pixels per mask, including cases above `2**23` where adding the input areas first could round the count. Larger masks use float64 counts. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.mask_iou_batch` with bit-packed boolean masks counts the column index of the detection masks toward `memory_limit` and no longer makes a third packed copy while reducing them. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- Union of `sv.CompactMask` groups checks the exact foreground interval count before taking the dense path, so sparse masks such as a single line in a loose crop can stay in run space. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.InferenceSlicer` on a windowed raster no longer returns a tile as `metadata["source_image"]`, and a callback that reuses its native oriented-box result and changes its `class_heading` map in place now raises the conflict error. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- Native `oriented-object-detection` responses whose `class_heading` has a non-string class name now raise `ValueError`. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- `sv.Detections.from_inference(..., compact_masks=True)` preserves masks from image-sized RLE on sides longer than 32768 pixels by decoding them densely and compacting the full-frame result. ([#3159](https://github.com/roboflow/supervision/pull/3159))

- The OpenCV development dependency groups are capped below 5.1. CI compares the `supervision._cv2` fallbacks against OpenCV 5.0, and parity with 5.1 is still pending. On macOS arm64, `uint8` bilinear resize and encoding of boolean images differ from OpenCV 5.1. ([#3158](https://github.com/roboflow/supervision/pull/3158))

- Added `return_groups` to `sv.Detections.with_fusion` and `sv.Detections.fuse`: with `True`, they return the fused detections together with the input rows behind each one, as `sv.Detections.fusion_groups` lists them, from one clustering run instead of two. It is `False` by default. ([#3157](https://github.com/roboflow/supervision/pull/3157))

- Weighted Box Fusion of axis-aligned boxes in `sv.Detections.with_fusion`, `sv.Detections.fusion_groups` and `sv.Detections.fuse` is faster, and returns the same results bit for bit. With `can_seed`, it also skips the work for a class in which no detection may seed, whose detections are all left out anyway; this applies to boxes, oriented boxes and masks. On 8-view test-time augmentation passes of RF-DETR Nano on 12 COCO images, `sv.Detections.fuse` took 0.8 ms instead of 2.2 ms per image with `can_seed` at score threshold 0.5, and 19 ms instead of 29 ms at 0.001, on one machine. ([#3155](https://github.com/roboflow/supervision/pull/3155))

- **Breaking** — `sv.mask_non_max_merge` raises `TypeError` for the `mask_dimension` keyword. Earlier versions documented the keyword as deprecated and silently ignored it. ([#3154](https://github.com/roboflow/supervision/pull/3154))

- **Scheduled removals** — `sv.mask_non_max_merge` no longer accepts positional `mask_dimension` or `overlap_metric`. `sv.DetectionDataset` raises `TypeError` for `images` supplied as a `Dict[str, np.ndarray]`. Save the images and pass a list of paths. `sv.ClassificationDataset` still accepts the dict form in `0.33.0`. See [deprecated](deprecated.md). ([#3154](https://github.com/roboflow/supervision/pull/3154))

- `sv.Detections.from_inference(..., compact_masks=True)` now resizes size-mismatched COCO RLE directly in run space, with the same pixels as the dense path, instead of decoding and re-encoding a full-image mask; grids with a side above 32768 pixels keep the dense resize. `sv.CompactMask.from_coco_rle()` now accepts an omitted `xyxy`, which keeps the whole canvas without a box crop, and `resize=True` for RLE grids that differ from `image_shape`. Added `sv.CompactMask.to_coco_rle()` for COCO export with crop offsets preserved and, on images below `2**31` pixels, the same counts `pycocotools` encodes. Nearest-neighbor downsampling can drop foreground pixels on both the compact and the dense path. The dense default and native image-sized compact crop policy are unchanged. These changes avoid dense pixel allocations. On synthetic 20-mask responses, size-mismatched compact parsing ran 3.1× to 25.3× faster than in `0.32.0`, and image-sized compact parsing took the same time. ([#2696](https://github.com/roboflow/supervision/pull/2696))

- Added `can_seed` to `sv.Detections.with_fusion`, `sv.Detections.fusion_groups` and `sv.Detections.fuse`: one boolean per detection of whether it may start a cluster. The other detections join a cluster that qualifies when they are visited, and are otherwise left out of the result. Axis-aligned fusion can be faster when most late detections do not match an existing cluster, such as in some low-threshold test-time augmentation workloads. It works with boxes, oriented boxes, masks, `sources` and `source_weights`; without it results are unchanged. ([#3149](https://github.com/roboflow/supervision/pull/3149), [#3153](https://github.com/roboflow/supervision/pull/3153))

- `sv.VertexEllipseAreaAnnotator`, `sv.VertexEllipseOutlineAnnotator` and `sv.JointAngleAnnotator` now draw the pixels of an opaque BGRA scene exactly as they draw a BGR scene, instead of differing by 2 to 3 levels at antialiased edges. `sv.VertexEllipseHaloAnnotator` composites over translucent pixels with straight alpha, so the color hidden under a transparent pixel no longer shows through the halo. ([#3147](https://github.com/roboflow/supervision/pull/3147))

- `sv.HaloAnnotator` on a grayscale scene now takes its coverage from the luminance of the BGR mask, as it does on a color scene, so a palette with several colors gives the same halo strength on both. The halo color stays the blue channel. ([#3147](https://github.com/roboflow/supervision/pull/3147))

- When OpenCV is not installed, `sv.draw_image` and `sv.IconAnnotator` now read non-interlaced 16-bit color PNG files at full precision, so they round to 8 bits exactly as they do with OpenCV instead of dropping the low byte first. `sv.load_image_from_url(..., cv_imread_flags=-1)` now returns such a file as `uint16` without OpenCV, matching the OpenCV path. The fallback still decodes at 8-bit precision if the PNG image data contains extra bytes after the compressed stream. ([#3147](https://github.com/roboflow/supervision/pull/3147))

- The detection modules moved into theme packages: `supervision.detection.shapes` (`boxes`, `converters`, `masks`, `polygons`, `compact_mask`), `supervision.detection.overlap` (`iou`, `nms`, `matching`), `supervision.detection.zones` (`line_zone`, `polygon_zone`), `supervision.detection.inference` (`vlm`, `vlms`, `inference_slicer`, `transformers`), `supervision.detection.smoother` and `supervision.io` (`csv_sink`, `json_sink`). The legacy modules re-export the same objects and warn when a name is read from them. The old paths are deprecated in `supervision-0.33.0` and removed in `supervision-0.36.0`. Names exported from the top-level `supervision` package are unchanged. Loggers moved with their modules: the CSV and JSON sinks now log under `supervision.io.csv_sink` and `supervision.io.json_sink` instead of `supervision.detection.tools.csv_sink` and `supervision.detection.tools.json_sink`, and the connector messages previously logged under `supervision.detection.utils.internal` now log under `supervision.detection.inference.adapters`. supervision now requires `pydeprecate>=0.14` (was `>=0.9`). See [deprecated](deprecated.md). ([#3128](https://github.com/roboflow/supervision/pull/3128))

- The image, file and display modules moved into theme packages: `supervision.image` (`types`, `conversion`, `ops`, `sink`, `url`, `window`, `notebook`), `supervision.video` (`info`, `sink`, `frames`, `process`, `fps`), `supervision.io` (`file`, next to the CSV and JSON sinks) and `supervision.draw` (`primitives`, next to `color`). `supervision.utils.image` split between `supervision.image.ops`, `supervision.image.sink` and `supervision.image.url`, and `supervision.draw.utils` is now `supervision.draw.primitives`. The legacy modules `supervision.draw.base`, `supervision.draw.utils`, `supervision.utils.conversion`, `supervision.utils.file`, `supervision.utils.image`, `supervision.utils.image_window`, `supervision.utils.notebook` and `supervision.utils.video` (now five modules of `supervision.video`) re-export the same objects and warn when a name is read from them. The old paths are deprecated in `supervision-0.33.0` and removed in `supervision-0.36.0`. Names exported from the top-level `supervision` package are unchanged. If you configure logging by name, replace `supervision.utils.video` with the relevant module loggers: `supervision.video.frames`, `supervision.video.info`, `supervision.video.process`, and `supervision.video.sink`. See [deprecated](deprecated.md). ([#3142](https://github.com/roboflow/supervision/pull/3142))

- `sv.BoxAnnotator`, `sv.DotAnnotator`, `sv.TriangleAnnotator` and `sv.LabelAnnotator` now copy only the regions their shapes touch when OpenCV can't draw into the scene directly, such as `frame[..., ::-1]`, instead of the whole frame: with 50 detections on a 4K view, `annotate()` took about 44 ms and now takes up to about 4.3 ms, with peak memory down from about 24 MiB to at most 1.7 MiB. The whole frame is still copied, as before, when the regions would cover half of the frame or more, when a box lies beyond OpenCV's coordinate range, for label text with a negative `text_scale` or non-ASCII characters, and for `LabelAnnotator` subclasses that override `draw_rounded_rectangle`. If drawing fails, the view is left unchanged, as before. Crowded frames that fall back to the whole-frame copy can take up to about 15% longer, and contiguous frames about 10–20% (about 1 µs per shape). ([#3131](https://github.com/roboflow/supervision/pull/3131))

- `sv.PolygonZone.occupancy_ratio` now accepts an optional `coord_transform` parameter matching the existing API on `trigger`. When provided, each detection's footprint is mapped into the zone's reference frame via `coord_transform.rel_to_abs` before the pixel intersection is computed, so occupancy can be measured correctly when the camera has moved between frames. Both box types are transformed corner by corner. A mapped bounding box uses the half-open fill rule, and a mapped oriented box is filled as a polygon with its edges included. Segmentation masks raise `NotImplementedError` when a transform is given. Drop the mask to fall back to oriented boxes when present and bounding boxes otherwise, or warp the mask into the zone's reference frame first and call without `coord_transform`. Perspective transforms must keep each footprint on one side of the horizon. A box that crosses it is filled between its four mapped corners and can report coverage it never reaches. ([#3120](https://github.com/roboflow/supervision/pull/3120))

- `sv.Detections.from_inference` parses native `oriented-object-detection` responses into ordered float corners, frozen class heading capabilities and stable detection IDs. Native NMS preserves selected rows; native NMM retains the highest-confidence contributor's exact shape and front instead of attaching its heading to a refitted rectangle. Payloads that carry `class_heading` undergo strict validation. The parser requires a class-name-to-boolean mapping, an `obb` of `[center_x, center_y, width, height, angle]` (angle in radians) on every prediction, a boolean `heading` equal to `class_heading[class]` for every prediction, and a non-empty string `detection_id` for every prediction. See the `from_inference` docstring for the complete validation rules. Payloads without `class_heading` still take the generic path with a deprecation warning in `supervision-0.33.0`. The fallback is scheduled for removal in `supervision-0.36.0`. A missing `predictions` field returns empty detections on that path. `sv.InferenceSlicer` updates supplied image-dimensions metadata to the full-image frame alongside the translated geometry and retains native metadata and typed arrays when every tile is empty. Image-dimensions metadata survives the merge only when every non-empty tile supplies it, or every tile in an all-empty native result. Native tiles, empty ones included, must report the same `class_heading` map; otherwise the slicer raises `ValueError`. ([#2835](https://github.com/roboflow/supervision/pull/2835), [#3156](https://github.com/roboflow/supervision/pull/3156))

- Compact-mask NMM uses a bounded dense union for fragmented, mixed-complexity and shallow wide masks, including full-image crops within the pixel budget. Candidate unions also avoid copying matched RLE buffers. This reduces temporary memory while preserving detection grouping, mask pixels and metadata. ([#3117](https://github.com/roboflow/supervision/pull/3117))

- `sv.draw_text` now copies only the region its text touches on non-BGRA views when OpenCV can't draw into the scene directly, such as `frame[..., ::-1]`, instead of the whole frame: 100 labels on a 4K view took about 4–7 s and now take about 10 ms. Mirrored and non-ASCII text, and labels whose calculated region lies entirely outside the scene, still copy the whole view; BGRA rendering is unchanged. ([#3119](https://github.com/roboflow/supervision/pull/3119))

- `sv.draw_line`, `sv.draw_rectangle`, `supervision.draw.primitives.draw_rounded_rectangle`, `sv.draw_polygon`, `sv.draw_filled_rectangle` and `sv.draw_filled_polygon` now copy only the region a shape touches when OpenCV can't draw into the scene directly, such as `frame[..., ::-1]`, and translucent fills on contiguous BGR, grayscale and opaque BGRA frames blend only that region unless it covers at least half of the frame. Crops OpenCV blends in place and partially transparent BGRA scenes keep their previous paths. 100 translucent boxes on a 4K frame now take about 1 ms instead of about 0.5 s, and 100 outlines on a 4K RGB view about 3 ms instead of about 5 s. This change was limited to the drawing helpers. [#3131](https://github.com/roboflow/supervision/pull/3131) later extended region copying to `sv.BoxAnnotator`, `sv.DotAnnotator`, `sv.TriangleAnnotator` and `sv.LabelAnnotator`. `sv.LineZoneAnnotator` still uses a whole-view copy for writable NumPy views that need a layout conversion for OpenCV. ([#3116](https://github.com/roboflow/supervision/pull/3116))

- Fixed clipping of mirrored (negative `text_scale`) `sv.draw_text` on BGRA scenes with OpenCV 5.1, caused by bounding it with negative-scale text metrics. ([#3115](https://github.com/roboflow/supervision/pull/3115))

- `sv.draw_text` on BGRA scenes no longer cuts off glyphs below the text box, such as descenders after a newline (`"A\ng"`). The BGRA path draws only inside a margin around the text, and that margin left out the baseline; on BGR scenes the same text was complete. Without OpenCV, a Pillow build that uses Raqm layout still raises `RuntimeError` for text with a newline, on BGR and BGRA scenes alike. ([#3113](https://github.com/roboflow/supervision/pull/3113))

- `sv.Color.from_hex` now rejects a hex string with more than one leading `#` instead of stripping all of them, so `sv.Color.from_hex("##ff00ff")` raises `ValueError` instead of returning magenta. `sv.hex_to_rgba`, `sv.is_valid_hex` and every annotator that takes a hex string already rejected the same input, and the `from_hex` docstring documents a single optional `#`. `sv.ColorPalette.from_hex` inherits the check. ([#3108](https://github.com/roboflow/supervision/pull/3108))

- `sv.JSONSink` no longer copies every buffered row when it writes the file, a memory regression from [#3028](https://github.com/roboflow/supervision/pull/3028); only rows with a non-finite value or key are copied, and the file content is unchanged. ([#3105](https://github.com/roboflow/supervision/pull/3105))

- `sv.BlurAnnotator`, `sv.PixelateAnnotator`, `sv.IconAnnotator`, `sv.MaskAnnotator`, `sv.ColorAnnotator` and `sv.BackgroundOverlayAnnotator` no longer make the decorator’s whole-frame copy when given a non-contiguous NumPy view, such as `frame[..., ::-1]`. They write into the scene through NumPy, which handles any view layout, so the copy and write-back added for OpenCV in [#3036](https://github.com/roboflow/supervision/pull/3036) only added memory and time. OpenCV may still copy the input for `BackgroundOverlayAnnotator`. Blurring two regions of a 4K RGB view took 43 ms and 24 MiB, and now takes 0.8 ms and 0.5 MiB. When OpenCV-backed drawing has to copy a view and write it back, it rejects writable layouts whose strides cannot prove that pixels do not overlap, avoiding lost writes on broadcast views. ([#3104](https://github.com/roboflow/supervision/pull/3104))

- The drawing helpers `sv.draw_line`, `sv.draw_rectangle`, `sv.draw_filled_rectangle`, `sv.draw_polygon`, `sv.draw_filled_polygon`, `sv.draw_text` and `supervision.draw.primitives.draw_rounded_rectangle`, both `sv.LineZoneAnnotator` variants, and `sv.PolygonZoneAnnotator` in outline mode (`opacity=0`) can now draw in place on writable, non-contiguous `numpy.ndarray` views such as flips, column steps and transposes with OpenCV installed. This support excludes array subclasses such as `numpy.memmap`. A view that needs a copy but whose strides cannot prove that its pixels are separate, such as a 3 × 3 `uint8` view with byte strides `(2, 3)`, raises `ValueError`. Filled polygon-zone annotation still returns a new image. Translucent fills that blend through OpenCV's `addWeighted` raise `ValueError` when the writable scene's rows may overlap in memory, for example an `as_strided` view whose row step is shorter than a row; BGRA scenes with transparent pixels and the NumPy backend blend such views. ([#3102](https://github.com/roboflow/supervision/pull/3102), [#3112](https://github.com/roboflow/supervision/pull/3112))

- `DetectionsSmoother.get_smoothed_detections()` now returns every requested track when only some cached tracks have masks. The combined result omits masks in that case, and individual track queries retain their masks. ([#3107](https://github.com/roboflow/supervision/pull/3107))

- `DetectionDataset.as_pascal_voc` now writes a mask made of disconnected parts as one object instead of one object per part. A person split in two by an occluder was written as two `person` objects, so `from_pascal_voc` reloaded two instances with half the mask each. The parts are now `<polygon>` children of one object whose box spans them, which `from_pascal_voc` already merges back into one mask, as `as_yolo` and `as_labelme` keep such a mask one instance. Masks with a single part export exactly as before. A part whose contour has fewer than three points, such as a single pixel or a straight one-pixel-wide line, is still left out when other parts yield polygons. ([#3096](https://github.com/roboflow/supervision/pull/3096))

- Fixed Gaussian Soft-NMS (`sv.Detections.with_soft_nms` and the deprecated `sv.*_soft_non_max_suppression` functions) to re-select the remaining detection with the highest current score at each iteration, matching Bodla et al. (ICCV 2017). The fix preserves the previous confidence dtype rules for score thresholding and keeps infinite scores from becoming NaN when the Gaussian multiplier underflows. ([#3098](https://github.com/roboflow/supervision/pull/3098))

- `sv.BoxCornerAnnotator` now stops corner line endpoints at the opposite edge of a box shorter than `corner_length`; the stroke can extend beyond the box edges. Each corner line ran `corner_length` pixels from its corner whatever the box size, so on an 8 × 6 px box the default 15 px lines crossed the opposite corners and the drawing spanned 27 × 29 px. A line now stops at the opposite corner, so a small box shows its full outline. Boxes at least `corner_length` long on both axes are drawn as before. ([#3095](https://github.com/roboflow/supervision/pull/3095))

- Sped up axis-aligned Weighted Box Fusion overlap calculations while preserving fusion results. ([#3100](https://github.com/roboflow/supervision/pull/3100))

- Added `sv.Detections.with_fusion`, Weighted Box Fusion (WBF) for detections: overlapping detections of a class (or of all classes with `class_agnostic=True`) become one detection whose box is the confidence-weighted average of the cluster and whose confidence is the cluster's mean. Each fused detection takes `class_id`, `tracker_id` and `data` from the cluster's highest-confidence member, and `num_models` rescales confidences as in the WBF paper. Without `sources` it counts individual detections, so to fuse the output of several models use `sv.Detections.fuse`, or pass `sources` with `num_models` after `sv.Detections.merge`. Oriented boxes and masks are fused as the two entries below describe; with masks, `overlap_on="box"` instead fuses the boxes and unites the masks of each cluster. Detections carrying both masks and oriented boxes raise `ValueError`. Fusion rejects negative or nonfinite scores, unordered or nonfinite box coordinates, and nonfinite class IDs in class-aware mode. Migrating from `sv.box_weighted_box_fusion`: pass the original `iou_threshold` as `threshold`, and the original `overlap_metric` and `num_models`, to `with_fusion`. If the detections carry masks, also pass `overlap_on="box"`: the default fuses by mask overlap, which can keep apart boxes that the old function merged. For five-column predictions, omit `class_id` and set `class_agnostic=True`. ([#3091](https://github.com/roboflow/supervision/pull/3091))

- Added oriented-box support to `sv.Detections.with_fusion`: detections that carry `data["xyxyxyxy"]` are fused as oriented boxes. Overlap is measured between the rotated boxes, and each cluster is fused in the frame of its highest-confidence member (its first edge is the x axis) as the confidence-weighted mean of the members' per-axis extremes, rotated back. The fused corners are written to `data["xyxyxyxy"]` in the input layout (`(N, 4, 2)` or `(N, 8)`) as float64, `xyxy` is their envelope, and a detection that joins no cluster keeps its corners and `xyxy` to the precision of their output dtypes. Large integer corners are translated before overlap is measured to preserve local geometry. Pairwise overlap rounds the corners to float32 in a shared local frame before clipping, which can change clustering for pairs at the threshold compared with axis-aligned fusion. Clipping and area calculations use float64. ([#3092](https://github.com/roboflow/supervision/pull/3092))

- Added mask support to `sv.Detections.with_fusion`: detections that carry masks are fused by mask overlap with `overlap_on=None` or `"mask"`. Each cluster keeps a running fused mask, and the fused mask is a confidence-weighted vote in which a pixel is kept when its votes reach half of the total weight (a tie keeps the pixel). Clusters whose members all have zero confidence vote equally, and the winner's mask is used if no pixel survives. The fused `xyxy` is the confidence-weighted mean of the members' boxes, and a detection that joins no cluster keeps its mask and box. Only merged clusters allocate vote buffers, which span their members' foreground bounds. Compact singleton masks stay encoded between overlap comparisons, and `sv.CompactMask` input gives `sv.CompactMask` output. `overlap_on="box"` fuses the boxes and unites the masks, and detections carrying both masks and oriented boxes raise `ValueError`. ([#3093](https://github.com/roboflow/supervision/pull/3093))

- Added `sources`, `box_weights` and `source_weights` to `sv.Detections.with_fusion`, and `sv.Detections.fusion_groups` and `sv.Detections.fuse`, to fuse the output of several models or test-time augmentation passes with one box per model, on axis-aligned boxes, oriented boxes and masks. `sources` gives the model or pass of each detection, and a cluster then holds at most one detection per source, so near-copies from one model no longer inflate it; `num_models` is required with it, and a model that found nothing counts as zero in the fused confidence. `box_weights` is `"confidence"` (default) or `"uniform"`, as a string or the new `sv.FusionBoxWeights` enum, and sets how the members are weighted in the fused box and the mask vote. When every member has zero confidence, the fused box and mask vote give each member equal weight, regardless of `source_weights`. `source_weights` gives each model a positive weight (the largest at most `2**100` times the smallest, equal weights are the same as none): a member counts in proportion to its weight, and the fused confidence is the weighted sum of the members' confidences over the sum of all weights. `fusion_groups` returns the input rows behind each fused detection, seed first, in the order of the fused rows. `fuse` takes one `sv.Detections` per model as positional arguments ([#3101](https://github.com/roboflow/supervision/pull/3101), [#3103](https://github.com/roboflow/supervision/pull/3103)), keeps only the fields that every nonempty input has, retains only common equal collection metadata, and counts an empty input as a model that found nothing. It aligns compatible list and array data and preserves mask pixels when mixing dense and compact inputs. Without the new arguments `with_fusion` is unchanged. ([#3094](https://github.com/roboflow/supervision/pull/3094))

- Deprecated `sv.box_non_max_suppression`, `sv.mask_non_max_suppression`, `sv.oriented_box_non_max_suppression`, `sv.box_soft_non_max_suppression`, `sv.mask_soft_non_max_suppression`, `sv.oriented_box_soft_non_max_suppression` and `sv.box_weighted_box_fusion` in `0.33.0`, to be removed in `0.36.0`. Use `sv.Detections.with_nms`, `with_soft_nms` or `with_fusion`. Pass the original `overlap_metric`, and use `overlap_on="box"` to retain oriented-box suppression when masks are also present. With `data["xyxyxyxy"]` present, `"box"` measures the rotated boxes; leave that field out of the input to keep the axis-aligned overlap of the `box_*` functions. To keep the surviving row indices, set `detections.data["index"] = np.arange(len(detections))` before `with_nms` and read `data["index"]` afterwards. The `*_non_max_merge` functions stay public. ([#3091](https://github.com/roboflow/supervision/pull/3091))

- Deprecated importing from `supervision.detection.utils.iou_and_nms`, in `supervision-0.33.0`, for removal in `supervision-0.36.0`. The module is split into `supervision.detection.overlap.iou` (IoU functions and overlap enums) and `supervision.detection.overlap.nms` (suppression, merge and fusion); the old path re-exports the public names and warns on import. ([#3091](https://github.com/roboflow/supervision/pull/3091), [#3128](https://github.com/roboflow/supervision/pull/3128))

- Changed `sv.OverlapFilter.NONE` to `sv.OverlapFilter.KEEP_ALL`, so the no-filter strategy no longer reads like `NON_MAX_SUPPRESSION` or `NON_MAX_MERGE` or like Python `None`. `OverlapFilter.NONE` and the string `"none"` stay accepted as aliases, without a warning. Its value and name changed: `OverlapFilter.NONE.value` is now `"keep_all"` instead of `"none"`, `.name` is `"KEEP_ALL"`, and `OverlapFilter.list()` returns `"keep_all"`, so code that compares or stores the value needs updating. 0.32.x releases reject `"keep_all"`, so a configuration saved with the new value does not load there. ([#3091](https://github.com/roboflow/supervision/pull/3091))

- `sv.scale_image` no longer drops a pixel when the scaled size is a whole number that float multiplication lands just below. A 720p frame scaled by `0.7` came out 503 pixels high instead of 504, because `720 * 0.7` is `503.99999999999994`. The correction applies when binary64 multiplication rounds the product to immediately below a whole pixel. An exact product such as `2 * 0.9999999999999999` still truncates. `sv.CropAnnotator` scales its crops through this function. ([#3089](https://github.com/roboflow/supervision/pull/3089))

- Added `overlap_on` to `sv.Detections.with_nms`, `with_soft_nms` and `with_nmm`, and `overlap_metric` to `with_soft_nms`. `overlap_on` takes `"box"`, `"mask"` or the new `sv.OverlapOn` enum and picks the geometry overlap is measured on: `"box"` uses the oriented box when `data["xyxyxyxy"]` is present and the axis-aligned box otherwise, and carries masks through (`with_nmm` still unions the masks of each merge group, except native Inference oriented-box groups, which return the highest-confidence row with its own mask); `"mask"` uses the masks and raises `ValueError` if a nonempty input has no masks. Empty inputs are returned unchanged after validating `overlap_on`. The default `None` keeps today's choice of mask, then oriented box, then box. `overlap_metric` on `with_soft_nms` selects IoU or IoS as in `with_nms`, and all three methods now accept it as a string such as `"ios"` on every geometry; the mask and oriented-box kernels used to reject a string. ([#3090](https://github.com/roboflow/supervision/pull/3090))

- `sv.LineZone.trigger` no longer raises `AssertionError` for detections that carry `data["class_name"]` but no `class_id`, as `sv.Detections.from_vlm` returns for Florence-2 phrase grounding and for Qwen-2.5-VL or PaliGemma without `classes`. `sv.LineZone` counts only tracked detections and `from_vlm` assigns no tracker IDs, so track these detections first; their crossings are then counted under the `None` class key, as for detections without class names. ([#3076](https://github.com/roboflow/supervision/pull/3076))

- Added `sv.LabelMapAnnotator`, which colours a dense `(H, W)` class-id map, such as a semantic segmentation model's output, over an image through one colour lookup table, so it uses a few temporary image-sized arrays and requires no mask per class. Class `i` takes palette colour `i`, as in `sv.MaskAnnotator`. Id `0` is left unpainted by default (`background_id=None` paints it), negative ids are ignore labels, and it raises `ValueError` for a map that is not a 2-D integer array of the scene's size. ([#3047](https://github.com/roboflow/supervision/pull/3047))

- Mask painting in `sv.MaskAnnotator` and `sv.HaloAnnotator` uses tight foreground regions for dense masks and scans the stored crop for `sv.CompactMask`, which can span the full frame. Halo blends non-empty row strips. `sv.ColorAnnotator` blends non-BGRA scenes within the rectangle bounds. `sv.HeatMapAnnotator` blends active pixels, using lookup tables on the NumPy fallback and full-frame HSV conversion on native OpenCV to preserve its color rounding. `sv.TraceAnnotator` skips unused mask copies and caches smoothed splines. `sv.DetectionsSmoother` releases superseded masks and keeps mutable fields in returned data isolated from track history. `sv.HeatMapAnnotator.heat_mask` is now updated in place on frames of the same resolution, so a reference kept from an earlier frame changes with it. Copy it to keep a snapshot. ([#3039](https://github.com/roboflow/supervision/pull/3039))

- The OpenCV-free fallback backend uses a cached lookup table for large `uint8` blends, bounds strip-based blur work for tall kernels, draws rectangles, ellipses and thick polylines in local windows, and traces cropped contours with compact labels. Text can use bundled DejaVu Sans without importing Matplotlib and respects configured font selection when Matplotlib is loaded before the first text draw; a face chosen earlier stays cached for the process. ([#3038](https://github.com/roboflow/supervision/pull/3038))

- `sv.Detections.to_compact_masks()` and `sv.InferenceSlicer(..., compact_masks=True)` now encode dense masks using their tight foreground bounding boxes instead of the full canvas, restoring bounding-box pruning for compact inputs to `sv.mask_iou_batch` and reducing compact-mask NMS time and memory on high-resolution scenes. Compact self-overlap also reuses a single crop cache for self-IoU, and `sv.Detections` boolean and integer indexing skips a redundant array copy. `sv.MaskAnnotator` also leaves the scene untouched, without blending, when the clipped bounds of non-empty compact masks lie wholly outside the scene. ([#3037](https://github.com/roboflow/supervision/pull/3037))

- `sv.metrics.MeanAverageRecall`, `sv.metrics.F1Score`, `sv.metrics.Precision`, and `sv.metrics.Recall` now compute IoU once per image when needed and reuse it across the `ANY`, `SMALL`, `MEDIUM`, and `LARGE` object-size buckets. `MeanAverageRecall` also matches predictions across `max_detections` cutoffs in a single per-class pass, and the metrics matcher reuses sorted candidate pairs across IoU thresholds. With `MetricTarget.ORIENTED_BOUNDING_BOXES`, `sv.metrics.MeanAverageRecall` counts targets that carry area metadata but no oriented corners as misses; two or more such targets in an image raised `ValueError` before, while a single one already scored zero. Mean average recall computes IoU once per image for all size buckets and retains each bucket's per-prediction match arrays until it computes the final result, so it uses more memory than the previous one-pass-per-bucket approach. ([#3040](https://github.com/roboflow/supervision/pull/3040))

- **Semantic segmentation**: a class made of several separate patches can load as one detection per patch.

    - `sv.Detections.from_semantic_segmentation` accepts `split_components=True` to return one detection per 8-connected patch of each class, instead of one detection over every pixel of the class. Each patch keeps its class name and has its own mask and tight box, so a `water` class in flood imagery gives one box and area per flooded area. When a confidence map is supplied, each patch gets the mean `confidence` over its mask pixels. Entries are ordered by class id, then by the top-left corner of each patch's box, top to bottom and then left to right. The default `False` keeps one detection per retained class. Class ID `0` is excluded by default. Set `background_id` to a different ID or `None` to retain it. ([#3032](https://github.com/roboflow/supervision/pull/3032))

- Added `sv.joint_angles` and `sv.JointAngleAnnotator` for measuring and drawing joint angles from `sv.KeyPoints`. A joint is a `JointAngle` from `supervision.key_points.angles`: a name and three zero-based key point positions, `start`, `joint` and `end`, for example hip, knee and ankle. `sv.joint_angles` returns the interior angle at `joint` in degrees, one row per skeleton and one column per joint. It returns `NaN` rather than a value when one of the three points is hidden by `visible`, non-finite or exactly `[0, 0]`, the points `KeyPoints.as_detections` also leaves out, or when `start` or `end` lies on `joint`. Angles are measured on x/y in the image plane, so a third coordinate is ignored and foreshortened limbs read differently from their 3D angle. `sv.JointAngleAnnotator` draws an arc inside each measurable joint of at least one degree, labels it with the angle in whole degrees, such as `90°`, unless `show_value=False`, and skips the joints `sv.joint_angles` returns as `NaN`. Like the other key point annotators, it takes a `sv.Color` or a `sv.ColorPalette` for `color` and `text_color`, with `color_lookup` set to `INDEX`, `CLASS` or `KEYPOINT` (the color of the `joint` point). On a BGRA scene, shaped `(H, W, 4)`, arcs and labels are composited according to their coverage and the rest of the scene keeps its alpha. ([#2899](https://github.com/roboflow/supervision/pull/2899), [#3085](https://github.com/roboflow/supervision/pull/3085))

- `sv.DetectionDataset.from_yolo` and `sv.KeyPointsDataset.from_yolo` now load images in sorted path order, as `from_pascal_voc` does. They grouped files by extension and kept the filesystem's listing order within each group, so `image_paths`, iteration and `split(random_state=...)` depended on the filesystem: the same files and seed gave different train/test splits on ext4, which lists by name hash, and on tmpfs, which lists by creation order. ([#3081](https://github.com/roboflow/supervision/pull/3081))

- supervision now requires Pillow 10.4 or newer. `pillow>=9.4` let Pillow 9.4 to 10.3 install, where Pillow-scene features fail: `sv.RichLabelAnnotator` raised `UnicodeEncodeError` on a non-Latin label such as Hebrew or Chinese without the `rtl` extra (before Pillow 10.1), annotators drew nothing on a 16-bit (`I;16`) Pillow scene (before 10.4), annotating a palette (`P`, `PA`) scene changed pixels outside the drawing (before 10.1), and `sv.IconAnnotator` rejected a 16-bit grayscale icon (before 10.3). ([#3045](https://github.com/roboflow/supervision/pull/3045))

- Added `sv.NormalMapAnnotator` for normalized xyz normal maps and `sv.GradientMapAnnotator` for scalar magnitudes or x/y derivative maps. Both colour maps over NumPy or Pillow scenes, leave invalid pixels unpainted, resize to the scene, and blend with configurable opacity. Gradient maps use the 2nd to 98th percentile by default, spanning the valid minimum to maximum when both coincide. A fixed display range can also be supplied. ([#2888](https://github.com/roboflow/supervision/pull/2888))

- The minimum `av` is now `15.1` (was `14.2`). A CI job on Ubuntu with Python 3.10 that installs the runtime dependencies of `[project].dependencies` at their declared minimums, and skips the metrics tests, showed that cropping to an empty region and drawing on 16-bit images fail with Pillow older than the new `10.4` minimum, and that measuring the frame rate of a video with variable frame timing reads `VideoFrame.duration`, which PyAV `14.2` and `15.0` do not provide. [#3068](https://github.com/roboflow/supervision/pull/3068)

- `sv.DepthMap.from_png16` raises `ValueError` for a truncated PNG with NumPy older than 1.25, as it does with newer NumPy. It raised `TypeError` there. [#3068](https://github.com/roboflow/supervision/pull/3068)

- Added `sv.DetectionDataset.empty` and `sv.DetectionDataset.add` to build a detection dataset image by image, for example from model predictions for semi-automatic annotation, before exporting it with `as_yolo`, `as_coco` or `as_pascal_voc`. These exports need `class_id` on every non-empty annotation: `add` accepts detections without it, but the export then raises `ValueError`, possibly after copying images. `add` stores the image path and a copy of the annotation, validates class ids like the constructor, and raises `ValueError` for duplicate image paths. ([#2868](https://github.com/roboflow/supervision/pull/2868))

- `sv.mask_non_max_merge` and `sv.Detections.with_nmm` now group dense boolean masks on bit-packed copies with NumPy >= 2.0, keeping the merged candidate packed between steps instead of casting it to float32 again at every step. Groups are identical, and the PR author measured 39-45x faster merging for 50-100 masks. `sv.mask_iou_batch`, `sv.mask_non_max_suppression`, `sv.mask_soft_non_max_suppression` and `sv.Detections.with_nms` count overlaps of boolean masks on bit-packed copies, with NumPy >= 2.0, only when the estimated working set of the float matrix product (flattened mask copies, `float32` up to `2**24` pixels per mask and `float64` above, plus the per-pair result matrices) would not fit `memory_limit`, which can shrink the overlap working set about 16–32x with identical results. Otherwise they keep the float matrix product, which can be faster than packed counting on a multithreaded BLAS with several hundred masks. With NumPy >= 2.0, boolean masks that exceed the float limit now raise the `memory_limit` warning only when the minimum estimated packed working set exceeds it, including the packed detection buffers and their column index, a dense copy if the detection batch’s spatial axes cannot be flattened as a view, and temporaries for one row of masks. Older NumPy and non-boolean masks keep the previous behaviour. ([#2886](https://github.com/roboflow/supervision/pull/2886))

- Asset MD5 verification now reads bounded chunks instead of loading the complete file into memory, reducing peak Python allocations when checking cached videos. Hash comparison and download behavior are unchanged. ([#3031](https://github.com/roboflow/supervision/pull/3031))

- The NumPy fallback for `cv2.mean` now scales the sum by `1 / count` as OpenCV does, instead of dividing by the count. Integer images now get OpenCV's exact value: a flat 7x7 block of 100 averages to `99.99999999999999`, not `100.0`, so `sv.PixelateAnnotator` fills a box smaller than `pixel_size` with the same color on both backends. ([#2955](https://github.com/roboflow/supervision/pull/2955))

### 0.32.3 <small>Nov 26, 2026</small>

- **Detection**: oriented soft-NMS decays boxes by their rotated bodies, NMM and NMS keep precision at large coordinates and for float64 unions, and Ultralytics masks, 0-d indices and class-agnostic Transformers results load correctly.
    - `sv.Detections.with_soft_nms` now decays oriented-box detections by their rotated bodies (`data["xyxyxyxy"]`) instead of their axis-aligned envelope when masks are absent, like `with_nms` and `with_nmm`. Mask overlap takes precedence when both masks and oriented boxes are present. The `data["xyxyxyxy"]` array must be shaped `(N, 4, 2)` or `(N, 8)`; other shapes raise `ValueError`, where the field used to be ignored. The new `sv.oriented_box_soft_non_max_suppression` does the same for raw arrays. ([#3023](https://github.com/roboflow/supervision/pull/3023))
    - `sv.Detections.with_nmm`, `sv.Detections.with_nms`, `sv.Detections.with_soft_nms` and `sv.box_iou_batch` now preserve coordinate differences for narrow `int64` and `uint64` boxes at large coordinate origins above `2**53` when both box arrays are integer. Overlap scores are returned as floating-point values. `sv.Detections.with_nmm` also preserves integer coordinate dtypes on merged axis-aligned unions. Previously, converting coordinates to `float64` before subtracting corners collapsed distinct endpoints into zero-area boxes and caused overlapping detections to miss merging or suppression, while axis-aligned unions cast integer boxes to `float32`. ([#3057](https://github.com/roboflow/supervision/pull/3057))
    - `sv.Detections.with_nmm` retains float64 and wider floating precision when merging axis-aligned boxes. Large-origin boxes no longer collapse when the union was narrowed to float32. Float16 still widens to float32. ([#3053](https://github.com/roboflow/supervision/pull/3053))
    - `sv.Detections.from_ultralytics` now resizes binary uint8 masks in floating point before applying the 0.5 threshold, avoiding extra foreground pixels along mask edges. ([#3041](https://github.com/roboflow/supervision/pull/3041))
    - `sv.Detections` and `CompactMask` now accept a 0-d integer NumPy array, such as `np.array(1)` or `np.asarray(detections.confidence.argmax())`, as a row index and select the same row as the equivalent `int`, as NumPy does. `sv.Detections` raised `ValueError: xyxy must be a 2D np.ndarray`, or `TypeError: iteration over a 0-d array` when `data` held lists, or `TypeError: 'numpy.int64' object is not iterable` (`numpy.float64` for float arrays) when it held numeric NumPy arrays; a string array such as `class_name` still gave the `ValueError`. `CompactMask` raised `TypeError: iteration over a 0-d array`. ([#3034](https://github.com/roboflow/supervision/pull/3034))
    - `sv.Detections.from_transformers` now loads class-agnostic Transformers results, which carry no class labels, with `class_id=None`. SAM 3 `post_process_object_detection` and `post_process_instance_segmentation` results, which have no `labels` key, raised `KeyError: 'labels'`, and OWL-ViT and OWLv2 `post_process_image_guided_detection` results, whose `labels` is `None`, raised `AttributeError: 'NoneType' object has no attribute 'detach'`. SAM 3 instance masks keep their `(N, H, W)` shape. ([#3061](https://github.com/roboflow/supervision/pull/3061))
- **Datasets and I/O**: Pascal VOC class ids follow sorted names, in-memory datasets compare image by image and `sv.JSONSink` writes valid JSON.
    - `sv.DetectionDataset.from_pascal_voc` now gives class ids in sorted class-name order. Previously, it processed images in sorted path order and appended newly encountered class names in sorted order within each file, so train and valid splits with the same classes could get different ids, and exporting both with `as_yolo` wrote one split's labels under the other split's class names. Datasets whose classes did not already appear in sorted order load with different `class_id` values. ([#3069](https://github.com/roboflow/supervision/pull/3069))
    - `sv.DetectionDataset` and `sv.ClassificationDataset` built from in-memory images now compare those images one by one. A dataset holding images of different sizes or channel counts was unequal even to itself, because the images could not be stacked into a single array. ([#3029](https://github.com/roboflow/supervision/pull/3029))
    - `sv.JSONSink` now writes `NaN` and infinite values as `null`. Previously it wrote them as `NaN`, `Infinity` or `-Infinity`, which are not valid JSON, so strict parsers such as `JSON.parse` in browsers raised `SyntaxError` on files with a missing value. Python's `json` module now reads these values as `None` instead of `nan`, `inf` or `-inf`. ([#3028](https://github.com/roboflow/supervision/pull/3028))
- **Key points**: `sv.KeyPoints.from_inference` keeps trailing key points with `num_keypoints`, `as_detections` keeps data fields on empty frames and the package imports with NumPy 1.21.
    - `sv.KeyPoints.from_inference` takes a `num_keypoints` argument, as `sv.KeyPoints.from_transformers` does, to keep trailing key points that every object in a result lost. Inference leaves out key points scored below `keypoint_confidence`, so the key point axis ended at the largest index any object kept: a frame whose people all lost their ankles loaded with 15 COCO key points instead of 17, `sv.EdgeAnnotator` found no skeleton and drew nothing, and `sv.KeyPoints.merge` refused to combine it with full frames. Pass the skeleton size, for example `num_keypoints=17`, to zero-fill the missing slots and retain the key point axis in empty frames. Without it the result is unchanged. ([#3064](https://github.com/roboflow/supervision/pull/3064))
    - `sv.KeyPoints.as_detections()` keeps `data` keys and the `class_id` dtype on frames without skeletons or key points, as it already did when every key point is invalid. It returned `sv.Detections.empty()` there, so an unguarded version of the recipe for attaching tracker IDs to key points raised `KeyError: 'row'` on a frame without people. Out-of-range `selected_keypoint_indices` now raise `IndexError` when there are no skeletons but the key point axis is nonempty, instead of only when skeletons are present. ([#3026](https://github.com/roboflow/supervision/pull/3026))
    - `import supervision` works again with NumPy 1.21, the oldest version supervision declares; a new CI job tests it with NumPy 1.21.6. It raised `TypeError: 'type' object is not subscriptable`, because a key point type alias subscripted `np.integer`, which NumPy supports only from 1.22. ([#3027](https://github.com/roboflow/supervision/pull/3027))
- **Annotators and images**: annotators draw visibly on BGRA scenes, OpenCV annotators draw on non-contiguous views, and `(H, W, 1)` grayscale images plot with the colormap.
    - Annotators now draw on writable non-contiguous NumPy views, such as a channel flip `frame[..., ::-1]`, a column step `frame[:, ::2]`, flips or a transpose, when OpenCV is installed. Before, OpenCV raised a layout error while the NumPy fallback drew the same pixels; both backends now annotate the view in place. `sv.LineZoneAnnotator`, `sv.LineZoneAnnotatorMulticlass` and `sv.PolygonZoneAnnotator` still raise on such views. ([#3036](https://github.com/roboflow/supervision/pull/3036))
    - Annotators that draw directly, such as `sv.BoxAnnotator`, `sv.LabelAnnotator`, the key point annotators and the line zone annotators, now draw visibly on BGRA scenes, such as a PNG read with `cv2.IMREAD_UNCHANGED`, with antialiased edges composited using their coverage. Before, these annotators padded the B, G and R color with alpha `0`, so they drew fully transparent pixels: invisible wherever alpha is honored, and holes in opaque scenes. The translucent fills of `sv.ColorAnnotator` and `sv.VertexEllipseAreaAnnotator` composite their coverage times `opacity` over the existing alpha and keep their own color instead of blending with the hidden color of transparent pixels. ([#3033](https://github.com/roboflow/supervision/pull/3033))
    - `sv.plot_image` and `sv.plot_images_grid` now draw grayscale images shaped `(H, W, 1)` with `cmap`, as they already did for `(H, W)` images. Without OpenCV they raised `ValueError`, and with OpenCV they ignored `cmap`. ([#3024](https://github.com/roboflow/supervision/pull/3024))
- **Tracking**: `sv.LineZone` and `sv.DetectionsSmoother` count a tracker ID repeated in one frame once.
    - `sv.LineZone` now treats a `tracker_id` repeated within one frame as one observation, keeping the first copy. Previously each copy counted separately, so a single frame could satisfy `minimum_crossing_threshold`, and copies on both sides of the line produced an in and an out from the same frame. ([#3015](https://github.com/roboflow/supervision/pull/3015))
    - `sv.DetectionsSmoother` now uses the first detection for each confirmed tracker ID per frame. Repeated IDs previously consumed multiple history slots and distorted the smoothed box and confidence. ([#3035](https://github.com/roboflow/supervision/pull/3035))
- **Metrics**: Precision, Recall and F1Score now honor COCO ignore regions.
    - `sv.metrics.Precision`, `sv.metrics.Recall` and `sv.metrics.F1Score` now recognize the COCO ignore flags that `sv.metrics.MeanAveragePrecision` and `sv.metrics.MeanAverageRecall` already honor: targets with `data["iscrowd"]` set, as `sv.DetectionDataset.from_coco` loads them, or with `data["ignore"]` set. They were scored as ordinary objects, so an undetected crowd region counted as a miss and a detection inside one that did not match it counted as a false positive: on 500 COCO val2017 images with YOLO11n, precision@50 was 0.733 instead of the 0.768 that pycocotools' matching gives, and 0.670 instead of 0.838 on the images with crowd regions. A crowd region now absorbs any number of predictions, each overlapping it by the share of its own area inside the region. ([#3071](https://github.com/roboflow/supervision/pull/3071))
- **Packaging**: `import supervision` no longer warns or fails with pyDeprecate 0.12 and newer.
    - `import supervision` no longer prints six `FutureWarning`s with pyDeprecate 0.12 or newer, and no longer fails when `FutureWarning` is an error (`python -W error::FutureWarning`, or `filterwarnings = ["error"]` in pytest). pyDeprecate 0.12 renamed the `template_mgs` argument of `deprecated` to `message_template`; supervision now passes its deprecation messages under whichever name the installed pyDeprecate reads. ([#3043](https://github.com/roboflow/supervision/pull/3043))

### 0.32.2 <small>Nov 25, 2026</small>

- **VLM parsing**: Qwen finds its detection array wherever it sits, Gemini keeps valid boxes and confidence, and DeepSeek-VL2 validates `resolution_wh`.
    - `sv.Detections.from_vlm` with `sv.VLM.QWEN_2_5_VL` or `sv.VLM.QWEN_3_VL` now finds the detection array wherever it sits in the reply. Previously bracketed text before it, such as `Boxes are in [x1, y1, x2, y2] format:`, or an earlier unrelated JSON array made the parser return no detections. The same holds when the array starts with `null` or `[]`, and brackets inside quoted strings no longer mislead the search in truncated or Python-literal replies. ([#3011](https://github.com/roboflow/supervision/pull/3011), [#3066](https://github.com/roboflow/supervision/pull/3066))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5`, `GOOGLE_GEMINI_3_6` or `GOOGLE_GEMINI_3_7` now skips an item whose `box_2d` cannot be converted to four finite coordinates or becomes non-finite when scaled, and keeps the valid detections from the same response. Float-convertible strings and booleans are accepted. ([#3005](https://github.com/roboflow/supervision/pull/3005))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5`, `GOOGLE_GEMINI_3_6` or `GOOGLE_GEMINI_3_7` and a `classes` filter now keeps confidence when every kept detection has a score, even if an item removed by that filter has no `confidence`. Previously that one item set `confidence` to `None` for every detection. ([#3009](https://github.com/roboflow/supervision/pull/3009))
    - `sv.Detections.from_vlm(sv.VLM.DEEPSEEK_VL_2, ...)` now raises `ValueError` for a non-positive `resolution_wh` instead of returning mirrored or all-zero boxes. ([#3003](https://github.com/roboflow/supervision/pull/3003))
- **Datasets**: YOLO class ids follow the names `data.yaml` declares, and low-bit grayscale PNG class ids load correctly.
    - `sv.DetectionDataset.from_yolo` and `sv.KeyPointsDataset.from_yolo` map each label's class id to the name `data.yaml` declares for it when `names` is a dict whose keys start above `0` or skip values, such as `{1: cat, 2: dog}`. Label ids were used as list indices, so labels loaded under the wrong class, or the load failed with an out-of-range `ValueError`. Loaded class ids index `classes`; annotation-only and YAML-only exports retain the source IDs, while exports writing both use normalized IDs. Undeclared label IDs, a class id repeated in `names` (including an exact repeat that PyYAML would collapse, or one inherited through a YAML merge key) and a `names` key declared twice raise `ValueError`. Exporting only annotations or only `data.yaml` from such a dataset raises `ValueError` when its classes changed after loading, when any source `data.yaml` of a merged dataset was edited since loading, or when merged datasets declare different mappings or two ids with one class name; export both to write normalized IDs. ([#2985](https://github.com/roboflow/supervision/pull/2985), [#3066](https://github.com/roboflow/supervision/pull/3066))
    - Fixed semantic segmentation imports from 2- and 4-bit grayscale PNGs. Class IDs now match the stored PNG samples instead of Pillow's 8-bit display intensities, so low-bit class IDs retain their names. ([#2999](https://github.com/roboflow/supervision/pull/2999))
- **Key points**: ViTPose joints keep their skeleton slots, covariance follows joint selection and `__setitem__` checks lengths.
    - Fixed `sv.KeyPoints.from_transformers` to retain ViTPose joint indices after confidence filtering. Poses with different retained joints now load into zero-filled skeleton slots instead of raising a stacking error or connecting the wrong joints. Pass `num_keypoints` to retain trailing slots when all poses omit the last joints. An empty first pose no longer hides later poses, and a pose with a negative or repeated joint label raises `ValueError` instead of overwriting another joint. ([#2978](https://github.com/roboflow/supervision/pull/2978))
    - `sv.KeyPoints.from_transformers` accepts a new keyword-only `num_keypoints` argument giving the full skeleton size, so trailing joints dropped by confidence filtering stay in the output as zero-filled slots. A value of 0 or less raises `ValueError`. ([#2978](https://github.com/roboflow/supervision/pull/2978))
    - Fixed `KeyPoints` selection to keep per-joint covariance matrices aligned when subsetting or reordering joints. `sv.VertexEllipseAnnotator`, `sv.VertexEllipseOutlineAnnotator` and `sv.VertexEllipseHaloAnnotator` no longer raise on a joint subset or draw ellipses on the wrong joints after reordering. Covariance stored under `data["covariance"]` (`supervision.config.KEYPOINT_COVARIANCE_DATA_FIELD`) with shape `(N, K, 2, 2)` is selected along the joint axis; per-object covariance of another shape is preserved. ([#2979](https://github.com/roboflow/supervision/pull/2979))
    - `sv.KeyPoints.__setitem__` now raises `ValueError` when the value's length does not match the number of objects, as `sv.Detections.__setitem__` already does. Previously a wrong-length list or array was stored silently and only failed later, in `as_detections()`, `merge`, or when selecting objects. ([#2974](https://github.com/roboflow/supervision/pull/2974))
- **Video**: browser-recorded WebM reports its real frame rate and `sv.process_video` keeps delayed audio.
    - `sv.VideoInfo.from_video_path` now reports the real frame rate of a browser-recorded WebM (`MediaRecorder`) instead of `1000.0`, and a frame count to match, so `sv.process_video` keeps the source's duration instead of writing a video that plays about 33x too fast. A rate above 240 fps is checked against the first frames; when it is more than twice their measured rate, the frame timestamps and count are measured across the file, or the count is scaled to the measured rate when that is not possible. Without OpenCV, the PyAV backend derives the rate from video packet timestamps, up to the end of the last frame, when the stream has no average rate, so both backends report the same rate. ([#3007](https://github.com/roboflow/supervision/pull/3007))
    - `sv.process_video(preserve_audio=True)` preserves audio delayed relative to the source video instead of moving it to the start of the output. Audio starting after a shortened output is omitted. ([#2988](https://github.com/roboflow/supervision/pull/2988))
- **Detections and metrics**: empty masks anchor at the box center, threshold 0 no longer merges or matches disjoint boxes, `from_ncnn` takes Python scalars, and metric plots and mask mAP behave.
    - `sv.Detections.get_anchors_coordinates` with `sv.Position.CENTER_OF_MASS` now anchors a detection whose mask has no pixels at the center of its bounding box, for dense masks and `sv.CompactMask` alike, instead of the frame's top-left corner `(0, 0)`. The mask centroid of an empty mask is undefined and `sv.calculate_masks_centroids` reports `(0, 0)`, so a stationary object whose mask came out empty in one frame made `sv.LineZone` count a phantom crossing, made `sv.PolygonZone` report it in the zone when the zone contained the corner, and was drawn at the corner by `sv.DotAnnotator`, `sv.LabelAnnotator` and `sv.TraceAnnotator`. A batch with an empty mask returns floating-point anchors to preserve fractional and large box centers. Centroids of non-empty masks are unchanged, and `sv.calculate_masks_centroids` itself still returns `(0, 0)` for an empty mask. ([#2976](https://github.com/roboflow/supervision/pull/2976))
    - `sv.Detections.with_nmm`, `sv.box_non_max_merge`, `sv.mask_non_max_merge` and `sv.oriented_box_non_max_merge` with `threshold=0` (`iou_threshold=0`) no longer add a detection to a merge candidate when their overlap is zero. An overlap of exactly 0 satisfied `IoU >= 0`, so every detection of a class entered one merge group. For example, `with_nmm` turned three disjoint boxes into a single `[0, 0, 210, 210]` union box, while `with_nms(threshold=0)` kept all of them. Merging now needs a positive overlap, matching non-max suppression; results for thresholds above 0 are unchanged. ([#2972](https://github.com/roboflow/supervision/pull/2972))
    - `sv.match_detections` with `iou_threshold=0` no longer matches detections that do not overlap. A pair with an IoU of exactly 0 satisfied `IoU >= 0`, so boxes far apart were reported as matched; a match now needs a positive overlap. Results for thresholds above 0 are unchanged. ([#2992](https://github.com/roboflow/supervision/pull/2992))
    - Fixed `Detections.from_ncnn` to accept Python integer and float rectangle coordinates alongside NumPy scalars without raising `AttributeError`. ([#2982](https://github.com/roboflow/supervision/pull/2982))
    - Mask mean average precision now evaluates compact masks by their crops instead of expanding them to full-image arrays, including when only predictions or only targets use compact masks. COCO matching and crowd handling are unchanged. ([#3000](https://github.com/roboflow/supervision/pull/3000))
    - The `plot` methods of `sv.metrics` results and `plot_aggregate_metric_results` now leave the user's Matplotlib font family unchanged. They drew in monospace by setting `plt.rcParams["font.family"]` globally and then set it to `"sans-serif"`, so a family the user had configured, such as `"serif"`, was replaced for every later figure. The monospace font is now applied only while the plot is drawn. ([#2991](https://github.com/roboflow/supervision/pull/2991))
- **Classification and images**: `get_top_k` orders ties and NaN predictably and `sv.crop_image` returns an empty Pillow image for an empty crop.
    - `sv.Classifications.get_top_k` now returns classes with equal confidence in their input order, so a tie for the best score goes to the first class, as `np.argmax` picks it. It reversed an ascending sort, which put the last tied class first, and with many classes, such as 1000 ImageNet scores in float16, returned tied classes in an arbitrary order. A NaN confidence now ranks last instead of first. `sv.ClassificationDataset.as_folder_structure` uses the top class to choose each image's folder, so it follows the same order. ([#2989](https://github.com/roboflow/supervision/pull/2989))
    - `sv.crop_image` returns an empty Pillow image, as it already returns an empty array for NumPy input, when the box has no pixels inside the image (outside it, or with no area). With the OpenCV backend, cropping an RGB, RGBA or palette Pillow image raised `cv2.error` from `cv2.cvtColor` in that case. ([#2970](https://github.com/roboflow/supervision/pull/2970))

### 0.32.1 <small>Nov 24, 2026</small>

- **BGRA scenes**: annotators, drawing helpers and image resizing handle `(H, W, 4)` arrays.
    - `sv.MaskAnnotator`, `sv.HaloAnnotator`, `sv.BackgroundOverlayAnnotator` and `sv.ComparisonAnnotator` now annotate BGRA scenes, shaped `(H, W, 4)`, instead of raising `ValueError: shape mismatch` or `could not broadcast input array`. They composite colors using the scene's alpha, and covered pixels become opaque in proportion to the annotator's opacity. Comparison labels retain their alpha, including text that extends past a very small legend. ([#2956](https://github.com/roboflow/supervision/pull/2956), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.HeatMapAnnotator`, `sv.CropAnnotator` and `sv.IconAnnotator` now annotate BGRA scenes, shaped `(H, W, 4)`, instead of raising a channel mismatch error. Overlays use straight-alpha compositing, and crop borders are opaque; colors on opaque scenes match their BGR counterparts within resize rounding. ([#2958](https://github.com/roboflow/supervision/pull/2958))
    - `sv.RichLabelAnnotator` now annotates BGRA arrays, shaped `(H, W, 4)`, instead of raising `ValueError: could not broadcast input array from shape (H,W,3) into shape (H,W,4)`. The label is drawn opaque with the colors it has on the BGR copy of the scene, and the rest of the scene keeps its alpha. ([#2960](https://github.com/roboflow/supervision/pull/2960))
    - `sv.tint_image` now tints uint8 BGRA arrays, shaped `(H, W, 4)`, instead of raising a broadcast error. It composites the tint with straight alpha: transparent pixels become visible in proportion to `opacity`, opaque pixels remain opaque and match the BGR result within rounding, and `Color.a` is ignored. ([#2961](https://github.com/roboflow/supervision/pull/2961))
    - `sv.draw_line`, `sv.draw_rectangle`, `sv.draw_filled_rectangle`, `supervision.draw.utils.draw_rounded_rectangle`, `sv.draw_polygon`, `sv.draw_filled_polygon` and `sv.draw_text` now draw visibly on a BGRA scene, shaped `(H, W, 4)`, while keeping an opaque scene opaque. They passed OpenCV a BGR color, and OpenCV fills the missing alpha with 0, so the drawn pixels of an opaque scene became fully transparent. On a scene that is not opaque, a translucent fill and antialiased text are composited over the scene's alpha, so they keep their own color and may remain translucent. For filled rectangles and filled polygons, a zero-size scene is returned unchanged. ([#2957](https://github.com/roboflow/supervision/pull/2957), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.scale_image`, `sv.resize_image` and `sv.letterbox_image` now interpolate uint8 BGRA images whose alpha varies with alpha-weighted colors, so `sv.CropAnnotator` and `sv.IconAnnotator` no longer draw colored fringes along alpha edges from the color hidden under fully transparent pixels. RGB values near varying alpha can change substantially, and alpha values can differ by one level due to rounding; images with uniform alpha are unchanged. ([#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.RichLabelAnnotator` now places each text line by its own measured bounds. With a tight `text_padding`, a low glyph such as a period no longer spills below the label background, which left translucent pixels on transparent BGRA scenes, and labels without capital-height glyphs, for example `car`, are centered in their background instead of sitting low. ([#3058](https://github.com/roboflow/supervision/pull/3058))
- **Metrics**: the normalized confusion matrix and empty-target mAR scores are corrected, and plots keep small shares and label undefined scores.
    - `sv.ConfusionMatrix.plot(normalize=True)` now divides each row by its sum, so each ground-truth row shows how that class's targets were predicted and the diagonal is per-class recall, as in `sklearn.metrics.confusion_matrix(normalize="true")`. It used to divide by column sums, which did not match the `True` / `Predicted` axis labels: with 10 cats all found and 5 of 10 dogs predicted as cat, the plot showed cat -> cat 0.67 and dog -> dog 1.00 instead of 1.00 and 0.50. Normalized plots now show different numbers. ([#2954](https://github.com/roboflow/supervision/pull/2954))
    - `sv.metrics.MeanAverageRecall` now returns `-1` scores when there are no targets to recall, for the whole run or for an empty small, medium or large size bucket, as `sv.metrics.MeanAveragePrecision` and `pycocotools` AR do. It returned `0.0`, so a size bucket without objects looked like a model that found none of them. Code that aggregates mAR scores across runs or size buckets should skip negative values, as with mAP. Recall and comparison plots label undefined values `N/A`. ([#2965](https://github.com/roboflow/supervision/pull/2965))
    - `sv.ConfusionMatrix.plot(normalize=True)` now colors every non-zero share in the heatmap. Shares below 0.005 were masked, so a row whose counts were spread over 200 or more cells, such as many single misclassifications, plotted as empty. Shares too small to print now stay colored without a text label. ([#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.metrics.MeanAveragePrecisionResult.plot`, `sv.metrics.KeyPointMeanAveragePrecisionResult.plot` and `sv.metrics.plot_aggregate_metric_results` now label an undefined `-1` mAP score `N/A` inside the plot, as mAR plots do, instead of a `-1.00` label drawn below the score axis. ([#3058](https://github.com/roboflow/supervision/pull/3058))
- **Datasets**: splits keep every train item and label files with a UTF-8 byte order mark load.
    - `sv.DetectionDataset.split`, `sv.ClassificationDataset.split` and `sv.KeyPointsDataset.split` now keep the training image that floating-point rounding dropped when `split_ratio` times the number of images is a whole number. For example, 90 images at `split_ratio=0.7` gave 62 train and 28 test images instead of 63 and 27. The split uses the larger of the previous floating-point result and the exact product of the evaluated ratio's decimal representation. A low-precision NumPy `split_ratio` such as `np.float16(0.5)` is multiplied as its decimal value, so it no longer overcounts, for example 2,048 training images for 4,095, or raises `OverflowError` for 70,000 images. ([#2969](https://github.com/roboflow/supervision/pull/2969), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.DetectionDataset.from_yolo`, `from_coco` and the other dataset loaders now read label and annotation files that start with a UTF-8 byte order mark, as written by some Windows editors. A YOLO label file with one failed with `Invalid YOLO annotation file`, and a JSON file failed with `Unexpected UTF-8 BOM`. `read_txt_file` and `save_text_file` now use UTF-8 on every platform, like the JSON and YAML readers. ([#2959](https://github.com/roboflow/supervision/pull/2959))
- **Boxes, images and paths**: integer sizes no longer overflow and Windows paths with non-ASCII characters work.
    - `sv.xyxy_to_xcycarh` now computes centers and dimensions of integer boxes without overflowing the input dtype, avoiding incorrect centers and aspect ratios for boxes spanning integer limits. ([#2966](https://github.com/roboflow/supervision/pull/2966))
    - `sv.resize_image` and `sv.letterbox_image` now handle NumPy integer target dimensions without overflowing aspect-ratio calculations or failing in the image backend. ([#2967](https://github.com/roboflow/supervision/pull/2967), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - On Windows, images whose path has characters outside ASCII, such as an accented, Cyrillic or CJK folder name, can now be read and written. OpenCV reads such a path in the ANSI code page, so `sv.DetectionDataset` raised `ValueError: Could not read image from path` when its images were loaded, and `as_yolo`, `as_coco`, `as_pascal_voc` and `sv.ImageSink` failed to save or wrote a file with a garbled name. When mapping succeeds, the file is mapped instead of loaded whole. If mapping fails, the fallback reads the whole file. ([#2963](https://github.com/roboflow/supervision/pull/2963), [#3058](https://github.com/roboflow/supervision/pull/3058))
- `sv.Detections.from_transformers` and `sv.KeyPoints.from_transformers` now accept `bfloat16` model outputs, as a model run in `bfloat16` returns them, instead of raising `TypeError: Got unsupported ScalarType BFloat16`. Both adapters detach gradient-tracked tensors before conversion. `Detections` returns `bfloat16` boxes and scores as `float32` and keeps other precisions unchanged; `KeyPoints` coordinates and confidences are `float32` for every input precision, as before. ([#2962](https://github.com/roboflow/supervision/pull/2962))

### 0.32.0 <small>Nov 18, 2026</small>

- **Zones**: `sv.PolygonZone` counts entries and exits per class and measures dwell time, and the zone annotators accept a `coord_transform`.

    - `sv.PolygonZone` now counts tracked objects entering and leaving the zone, per `tracker_id`, and reports the current count per class. `in_count`, `out_count`, `in_count_per_class` and `out_count_per_class` match `sv.LineZone`; `current_count_per_class` needs no tracker. An object first seen inside has not entered, and detections with an invalid `tracker_id` are never counted. The new `minimum_crossing_threshold` ignores anchors flickering across the boundary, `max_absent_frames` keeps a track through short occlusions, and `reset()` clears all state. `trigger` and `current_count` are unchanged. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.PolygonZone.time_in_zone(detections)` returns how long each tracked object has been inside the zone, and `NaN` for objects not confirmed inside. `trigger` gains an optional `timestamp`, such as `frame_index / fps` or `time.monotonic()`; without one, dwell is measured in frames. A stay starts at a confirmed entry, or when an object is first seen inside, and ends at a confirmed exit, so boundary flicker and short absences do not interrupt it. `trigger` raises `ValueError` for a timestamp that is non-finite or earlier than the previous frame's. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.PolygonZone.occupancy_ratio` returns the share of zone pixels, from `0.0` to `1.0`, covered by the union of the detections, so overlapping detections count once. Each footprint is the detection's mask (dense or `sv.CompactMask`), else its oriented box in `data["xyxyxyxy"]`, else its axis-aligned box. Detections must use the pixel coordinates of the frame the zone was drawn on. ([#1667](https://github.com/roboflow/supervision/pull/1667))
    - `sv.PolygonZoneAnnotator.annotate` and `sv.LineZoneAnnotator.annotate` accept the same optional `coord_transform` as `trigger`, so zones, lines and their counts are drawn where they appear while the camera moves. A zone or line with a point mapped to a non-finite coordinate or beyond `2**20` pixels is skipped for that frame. ([#2760](https://github.com/roboflow/supervision/pull/2760))
    - `sv.LineZoneAnnotator(text_orient_to_line=True, text_centered=False)` now places the count labels of a horizontal line drawn left to right near its end, as for every other line. Such lines drew centered labels, so a one-pixel tilt, for example from camera motion, moved the labels along most of the line. ([#3021](https://github.com/roboflow/supervision/pull/3021))
    - The `time_in_zone` examples now use `sv.PolygonZone.time_in_zone` instead of their own timers, so dwell restarts when an object leaves a zone and comes back. Labels read `#<id> t=<seconds>s`. The README installs supervision from the cloned repository, because the scripts need an API newer than the latest release. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - The `examples/time_in_zone` file example `ultralytics_file_example.py` accepts `--output_video_path` to save the annotated video with `sv.VideoSink`, trying the `H264` codec and then `XVID`. It raises an error when no codec opens or when the path is the source video. ([#1964](https://github.com/roboflow/supervision/pull/1964))

- **Semantic segmentation**: semantic maps load into `sv.Detections` from raw class maps, Roboflow Inference and Ultralytics.

    - Added `sv.Detections.from_semantic_segmentation`, which `from_inference` uses for semantic results. Call it directly for a class map alone (a base64 PNG or an integer array), to override `class_map` or `confidence_mask`, or to keep the background with `background_id=None`. ([#2898](https://github.com/roboflow/supervision/pull/2898), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.Detections.from_inference` now loads Roboflow Inference semantic segmentation results, such as RF-DETR semantic models, as one detection per class id, instead of failing with an opaque `TypeError`. The background id `0` is dropped, classes are named from `class_map`, and a `confidence_mask` gives each class's mean confidence. ([#2898](https://github.com/roboflow/supervision/pull/2898))
    - `sv.Detections.from_ultralytics` now loads Ultralytics semantic segmentation results (`task="semantic"`), which returned empty `Detections`. Each class in `Results.semantic_mask` becomes one detection with a mask of all its pixels and its class name, without confidence. A `semantic_mask` that is not a single-channel integer `(H, W)` map raises `ValueError`. ([#2915](https://github.com/roboflow/supervision/pull/2915), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.Detections.from_semantic_segmentation` now rejects non-PNG encoded maps, confidence values outside 0–255, and unsigned class IDs beyond the `int64` range instead of accepting invalid scores or failing with an indexing error. ([#2898](https://github.com/roboflow/supervision/pull/2898), [#3021](https://github.com/roboflow/supervision/pull/3021))

- **Key points**: `sv.KeyPointsDataset` reads and writes YOLO pose datasets, and key point annotators take color palettes.

    - Added `sv.KeyPointsDataset`, the keypoint counterpart of `sv.DetectionDataset`: lazy image loading, indexing, iteration, `split`, `merge`, `from_yolo` and `as_yolo` for the YOLO pose format. Each image is annotated with `sv.KeyPoints` carrying the object box under `data['xyxy']`. For a `kpt_shape` of `[K, 3]`, `KeyPoints.visible` marks occluded and visible keypoints alike, so `sv.metrics.KeyPointMeanAveragePrecision` scores them as COCO does, and the raw flags are kept under `data['keypoint_visibility']`. Coordinates load as `float64`, so `from_yolo` then `as_yolo` retains label coordinates. A missing images or labels directory raises `FileNotFoundError` instead of loading every image as a negative example, and `as_yolo` validates every annotation before writing any file. ([#2745](https://github.com/roboflow/supervision/pull/2745), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.VertexAnnotator`, `sv.EdgeAnnotator` and `sv.VertexLabelAnnotator` now accept a `sv.ColorPalette` and a `color_lookup` argument. `sv.ColorLookup.INDEX` and `sv.ColorLookup.CLASS` work as for detection annotators, and the new `sv.ColorLookup.KEYPOINT` colors each keypoint by its index within the skeleton. `sv.ColorLookup.TRACK` is not supported for keypoints and is rejected when the annotator is created. ([#2343](https://github.com/roboflow/supervision/pull/2343))

- **Datasets**: COCO polygons can be rasterized with `pycocotools`, YOLO segmentation loads as compact masks, and `sv.Detections.remap_classes` aligns predictions with a class list.

    - `sv.DetectionDataset.from_coco` accepts `mask_rasterizer="pycocotools"` to load COCO polygons with the COCO reference rasterization, which matches the masks COCO evaluation builds. Install `supervision[coco]` for this mode. Omitting `mask_rasterizer` keeps the current fill (`"supervision"`), but relying on that default for a file with polygon segmentation is deprecated in `0.32.0` and emits a `SupervisionWarnings` warning, because the default changes to `"pycocotools"` no earlier than `0.35.0`. ([#2714](https://github.com/roboflow/supervision/pull/2714), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.DetectionDataset.from_yolo(..., compact_masks=True)` now keeps segmentation masks as `sv.CompactMask`, encoding one polygon at a time instead of retaining full-frame dense mask stacks for every image. Rounded polygon bounds preserve the dense loader's pixels, including at image borders. The default remains dense, and `force_masks=True` can also produce compact box masks. ([#2834](https://github.com/roboflow/supervision/pull/2834))
    - Added `sv.Detections.remap_classes` to line model predictions up with a dataset's class list. It optionally renames classes with `class_name_mapping`, drops detections whose name is not in `classes`, and rewrites `class_id` to the index of each name in `classes`. Duplicate names in `classes` and mapping targets missing from `classes` raise an error instead of silently dropping or misassigning detections. ([#1846](https://github.com/roboflow/supervision/pull/1846))

- **Utilities and sinks**: `sv.box_weighted_box_fusion` fuses ensemble boxes, the box and image helpers no longer wrap or lose pixels, and `sv.JSONSink` rejects additional data that reuses a built-in field name.

    - `sv.box_weighted_box_fusion` — Weighted Box Fusion (WBF), a confidence-weighted alternative to `sv.box_non_max_suppression`. Instead of discarding overlapping boxes, it fuses each group of overlapping same-class boxes into one box whose coordinates are the confidence-weighted average of the group and whose score is the group's mean confidence. Invalid rows, such as non-finite coordinates or `x2 < x1`, raise `ValueError`. Based on Solovyev et al. (2019) ([#2455](https://github.com/roboflow/supervision/pull/2455), [#3021](https://github.com/roboflow/supervision/pull/3021)).
    - `sv.xyxy_to_xywh` now computes integer box widths and heights without wraparound. Integer inputs return `int64`, or `float64` when an output value exceeds the `int64` range, instead of negative extents caused by overflow. ([#2951](https://github.com/roboflow/supervision/pull/2951))
    - `sv.resize_image` with `keep_aspect_ratio=True` and `sv.letterbox_image` no longer lose 1 pixel on the fitted axis when its exact size is a whole number, for example a 640x427 image letterboxed to 640x640, which was resampled to 640x426 instead of only padded. The size is now calculated with integer arithmetic. ([#2952](https://github.com/roboflow/supervision/pull/2952))
    - `sv.JSONSink` now rejects additional data whose names collide with built-in detection fields, preventing custom metadata from silently overwriting coordinates, class IDs, confidence scores or tracker IDs. Rename such metadata fields, for example to `calibrated_confidence`. ([#2949](https://github.com/roboflow/supervision/pull/2949))

- **Performance**: compact-mask area, mAR target selection, class remapping and dataset merging do less work.

    - `sv.CompactMask.area` now sums the foreground runs of many masks per NumPy reduction instead of making a Python call per mask, about 3–9× faster for 100 to 500 typical masks and about 2× for heavily fragmented ones. It also accumulates in int64, avoiding overflow for areas above the int32 limit with NumPy 1.x on Windows. ([#2744](https://github.com/roboflow/supervision/pull/2744))
    - `sv.metrics.MeanAverageRecall` selects targets by size before copying their rows. The size filter no longer copies every target mask for each range or fails on unused image metadata that cannot be deep-copied. ([#2953](https://github.com/roboflow/supervision/pull/2953))
    - `sv.Detections.remap_classes` skips repeated full-list scans when the target class names are unique, preserving the existing duplicate-name error. ([#2986](https://github.com/roboflow/supervision/pull/2986))
    - Dataset merging builds a class-name lookup per dataset instead of rescanning the merged class list for every class. ([#3017](https://github.com/roboflow/supervision/pull/3017))

- **Removals and deprecations**: APIs deprecated in `0.29.0` are removed, and new deprecations are scheduled for removal in `0.35.0`.

    - Removed the APIs deprecated in `0.29.0`, as scheduled for `0.32.0`: the public `validate_*` helpers (in `supervision.validators`, `supervision.detection.vlm`, `supervision.detection.core`, `supervision.annotators.utils` and `supervision.metrics.detection`), `sv.PercentageBarAnnotator.validate_custom_values`, `merge_inner_detection_object_pair`, `merge_inner_detections_objects` and `merge_inner_detections_objects_without_iou` in `supervision.detection.core`, and the `confidence` argument and attribute of `sv.KeyPoints`. Use `sv.KeyPoints.keypoint_confidence` instead; assigning to `sv.KeyPoints.confidence` now raises an `AttributeError` that points to it. ([#3019](https://github.com/roboflow/supervision/pull/3019), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - Passing a `list[sv.Color]` as `color` or `text_color` to `sv.VertexLabelAnnotator` is deprecated in `0.32.0` and will be removed in `0.35.0`. Use a single `sv.Color`, or a `sv.ColorPalette` together with `color_lookup=sv.ColorLookup.KEYPOINT`. The palette alone colors by class, so every key point of an object gets the same color, while the old list gave each key point its own. ([#2343](https://github.com/roboflow/supervision/pull/2343))
    - `resolve_color`, `resolve_color_idx` and `get_color_by_index` in `supervision.annotators.utils` are deprecated in `0.32.0` and will be removed in `0.35.0`. Pass a `sv.ColorPalette` as `color` together with `color_lookup` to the annotators instead, or use `sv.ColorPalette.by_idx` in place of `get_color_by_index`. `resolve_color` stays importable from `supervision.annotators.core` until `0.35.0` and warns the same way. ([#2343](https://github.com/roboflow/supervision/pull/2343), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `load_coco_annotations` imported from `supervision.dataset.core` and `get_detection_size_category` imported from `supervision.metrics.mean_average_recall` are deprecated in `0.32.0` and will be removed in `0.35.0`. Both modules exposed these as a side effect of using them, so the names now warn when called; import them from `supervision.dataset.formats.coco` and `supervision.metrics.utils.object_size`. ([#3021](https://github.com/roboflow/supervision/pull/3021))

- The documentation site retries missing unversioned URLs under `/latest/` and preserves 404s for compact and dotted alpha and beta release tags. ([#3020](https://github.com/roboflow/supervision/pull/3020))

### 0.31.7 <small>Nov 11, 2026</small>

- **Metrics**: `sv.metrics.MeanAveragePrecision` agrees with `pycocotools` on size buckets and crowd targets.
    - `sv.metrics.MeanAveragePrecision` now puts objects in the small, medium and large buckets that `pycocotools` gives them. A prediction's `data["area"]` replaced its box or mask area, but `pycocotools` calculates the area of every result again. So a medium false positive with `area=300` was counted as small, and small mAP of a perfect small prediction dropped from 1.0 to 0.5. Target `data["area"]` was rounded to float32, so an area such as `9216.0004` became `9216.0` and the target was scored as both medium and large. ([#2939](https://github.com/roboflow/supervision/pull/2939))
    - `sv.metrics.MeanAveragePrecision` with `MetricTarget.ORIENTED_BOUNDING_BOXES` now uses the COCO crowd IoU for targets with `data["iscrowd"]` set: the intersection over the prediction area, as for boxes and masks. It used the standard IoU, so a prediction inside a crowd region was a false positive instead of being ignored. Positive detection areas are used without an added epsilon, preserving exact threshold matches and small boxes. In one axis-aligned scene, oriented-box mAP@50 now matches box mAP at 1.0; it was 0.333. ([#2941](https://github.com/roboflow/supervision/pull/2941))
- **Key points, zones and sinks**: integer limits, selection masks and extra fields are handled or rejected explicitly.
    - `sv.PolygonZone` now preserves mask dimensions when integer polygon coordinates reach their dtype limit, instead of overflowing and raising an error or silently creating a smaller zone. ([#2945](https://github.com/roboflow/supervision/pull/2945))
    - `sv.KeyPoints` now rejects nonempty one-dimensional boolean selection masks whose length does not match the number of skeletons or keypoints, instead of silently selecting a subset. Keypoint selection on `sv.KeyPoints.empty()` remains empty. ([#2943](https://github.com/roboflow/supervision/pull/2943))
    - `sv.KeyPoints` now accepts a zero-dimensional NumPy integer row index combined with a list or boolean mask of keypoints, preserving coordinates and aligned fields instead of raising `ValueError`. ([#2930](https://github.com/roboflow/supervision/pull/2930))
    - `sv.CSVSink` now raises `ValueError` when additional data uses a built-in column name such as `confidence` or `x_min`. Rename the extra field to prevent duplicate columns and preserve the original detection value. ([#2934](https://github.com/roboflow/supervision/pull/2934))
- **Annotators and the OpenCV-free fallbacks**: oversized labels stay in view and the NumPy fallbacks follow OpenCV.
    - `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `smart_position=True` now keep an oversized label at the frame's left and top edges instead of shifting it past those edges. Shaped right-to-left text in `RichLabelAnnotator` retains its leading characters at the visible right edge. ([#2940](https://github.com/roboflow/supervision/pull/2940))
    - The OpenCV-free `contourArea` fallback now returns exactly what `cv2.contourArea` returns: it adds the shoelace terms in OpenCV's order and reads integer points as float32, as OpenCV does. It previously differed in the last bits for many float32 contours, and by more for integer coordinates above 2\*\*24, which could flip `sv.filter_polygons_by_area` at a `min_area` or `max_area` boundary between backends. (#2936)
    - The OpenCV-free `convertScaleAbs` fallback now scales in float32, as OpenCV does for every source depth, so values that land on a `.5` tie in float64 but not in float32 (for example `95 * 1.3`) round to the same `uint8` as OpenCV instead of one higher. It also does the multiply-add with a single rounding, like OpenCV's fused SIMD path, so offsets such as `38 * 1.3 + 0.1` give `50` rather than `49`. (#2935)
- **Dataset exports**: empty-mask area handling and mask-hole seam recovery are improved.
    - `DetectionDataset.as_coco` uses bounding-box area for empty mask placeholders when no finite stored area is available and no segmentation is exported. ([#2942](https://github.com/roboflow/supervision/pull/2942))
    - `DetectionDataset.as_yolo` and `DetectionDataset.as_pascal_voc` now retry a failed mask-hole seam search with traced contours when simplification removes usable vertices. The affected component is written unsimplified if the retry succeeds; the export still raises if no seam is found. `as_coco` also tries this for `iscrowd=0` annotations, but COCO polygon rasterization can still alter mask pixels or fill parts of a hole; use RLE (`iscrowd=1`) for an exact mask. ([#2933](https://github.com/roboflow/supervision/pull/2933))

### 0.31.6 <small>Nov 10, 2026</small>

- **Annotators and colors**: drawing on more image types, falsy labels and exact colors.
    - `sv.RichLabelAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow grayscale image (`1`, `L`, `LA`, `I`, `F` or `I;16`), instead of raising `TypeError` or `ValueError`. ([#2916](https://github.com/roboflow/supervision/pull/2916))
    - Annotators now draw the requested colors on Pillow palette images (modes `P` and `PA`), instead of other colors or black. RGB palettes add drawn colors only in opaque slots unused by untouched pixels; RGBA palettes and colors without an available slot use the nearest opaque entry. Palette matching uses bounded batches and exact integer distances to reduce the cost of blurred or multicolor annotations. ([#2907](https://github.com/roboflow/supervision/pull/2907))
    - `sv.draw_image` now draws on grayscale scenes, shaped `(H, W)` or `(H, W, 1)`, and on BGRA scenes, like the other draw helpers, instead of raising a NumPy broadcast error. A grayscale scene receives the image's gray luminance, and on a BGRA scene the drawn pixels become opaque in proportion to the image's alpha and `opacity`. ([#2906](https://github.com/roboflow/supervision/pull/2906))
    - `sv.LabelAnnotator` and `sv.RichLabelAnnotator` now draw labels such as `0`, `np.int64(0)`, `0.0`, and `False` as text instead of empty background boxes. ([#2892](https://github.com/roboflow/supervision/pull/2892))
    - `sv.HeatMapAnnotator` now draws colors closer to OpenCV without OpenCV installed. The NumPy fallback of the HSV-to-BGR conversion computed in float64 and rounded, so many heat colors came out one level off. It now follows OpenCV's float32 arithmetic and the 32-pixel AVX2 block rounding used by x86-64 wheels. Linux wheels fuse a multiply-add, so a few colors can still differ by one level. Builds using other block sizes can also differ by one level near row ends. ([#2904](https://github.com/roboflow/supervision/pull/2904))
    - `sv.ColorPalette.from_matplotlib` now rounds palette colors to 8-bit values as Matplotlib's `to_hex` does, instead of truncating them. Channels stored as `n / 255` floats came out one level low, so the seventh `Accent` color was `#bf5b16` instead of `#bf5b17`; 8 of the 10 colors sampled by `from_matplotlib("viridis", 5)` and `from_matplotlib("plasma", 5)` were also one level off. ([#2903](https://github.com/roboflow/supervision/pull/2903))
- **Model connectors**: Transformers results load correctly.
    - `sv.Detections.from_transformers` now suggests the official [`rfdetr`](https://github.com/roboflow/rf-detr) package when a result has no recognized fields, and recommends it in the API documentation. Its `predict()` returns `sv.Detections` directly. ([#2921](https://github.com/roboflow/supervision/pull/2921))
    - `sv.Detections.from_transformers` now reads zero-shot detections from `post_process_grounded_object_detection`. Grounding DINO results raised `AttributeError: 'list' object has no attribute 'cpu'`; they now load with their matched phrases as class names and `class_id=None`. OWL-ViT, OWLv2 and OmDet-Turbo detections keep the text query index as `class_id` and now take their class names from `text_labels`, where `id2label=model.config.id2label` named them `LABEL_0`, `LABEL_1`. ([#2913](https://github.com/roboflow/supervision/pull/2913))
    - `sv.Detections.from_transformers` now reads RF-DETR instance segmentation results requested with `return_binary_maps=True`. Binary maps are now paired with `segments_info` by position; indexing them by segment id raised `IndexError` for RF-DETR, which numbers segments from 1. An empty `(0, H, W)` stack of binary maps now gives empty `(0, H, W)` masks instead of raising `ValueError`. ([#2912](https://github.com/roboflow/supervision/pull/2912))
    - `sv.Classifications.from_clip` and `sv.Classifications.from_timm` now accept bfloat16 model outputs, including mixed-precision inference, by returning their probabilities as float32. Other floating-point precisions stay unchanged for nonempty outputs; empty outputs use float32. ([#2894](https://github.com/roboflow/supervision/pull/2894))
- **Key points**: empty frames and pose connectors behave like detections.
    - `sv.KeyPoints.from_transformers` now gives every pose class ID `0` instead of numbering the poses of an image `0..N-1`. Class-aware code treated each person as its own class: keypoint mAP of four perfect ViTPose poses against person targets was 0.257 instead of 1.0, and `sv.EdgeAnnotator` with per-class `edges` defined only for class `0` raised `ValueError` on the second person. Code that used the old ID as a per-person index can use `np.arange(len(key_points))`. ([#2914](https://github.com/roboflow/supervision/pull/2914))
    - `sv.KeyPoints.empty()` now holds empty `class_id`, `keypoint_confidence` and `detection_confidence` arrays, as `sv.Detections.empty()` does, instead of `None`. Pose connectors such as `sv.KeyPoints.from_ultralytics` return it for a frame without poses, so the documented filters `key_points[key_points.detection_confidence > 0.5]` and `key_points.visible = key_points.keypoint_confidence > 0.3` raised `TypeError: '>' not supported between instances of 'NoneType' and 'float'` on every such frame of a video. ([#2911](https://github.com/roboflow/supervision/pull/2911))
    - Selecting key points from `sv.KeyPoints.empty()`, as in `key_points[:, [0, 1]]` on a frame without poses, now returns an empty result instead of raising `IndexError`. ([#2920](https://github.com/roboflow/supervision/pull/2920))
    - `sv.KeyPoints.from_yolo_nas` now keeps each pose's score as `detection_confidence`, as `sv.KeyPoints.from_ultralytics`, `from_inference` and `from_detectron2` do. It used to drop it, so `sv.KeyPoints.with_nms` raised `ValueError: KeyPoints detection_confidence must be given for NMS to be executed.` on YOLO-NAS poses, and `sv.KeyPoints.as_detections` reported the mean key point confidence instead of the model's score. ([#2909](https://github.com/roboflow/supervision/pull/2909))
- **Detections, tracking and zones**: smoothing, zone counting and box math in edge cases.
    - `sv.DetectionsSmoother` now returns detections with a negative `tracker_id` (tracks a tracker has not confirmed yet) unchanged instead of averaging them into one phantom box. Several unconfirmed detections in a frame shared one history, so they were averaged together and came back as a single row, e.g. two objects at `x=0` and `x=100` returned one box at `x=50`. For oriented boxes, unconfirmed corners remain intact; confirmed tracks without compatible corner history use their smoothed axis-aligned bounds. ([#2926](https://github.com/roboflow/supervision/pull/2926))
    - `sv.DetectionsSmoother` now returns all tracked boxes when only some smoothed tracks retain oriented corners. Such frames use the smoothed axis-aligned bounds for every track instead of raising a merge error. ([#2923](https://github.com/roboflow/supervision/pull/2923))
    - `sv.PolygonZone` now excludes negative subpixel anchors before rounding, so an anchor just outside the top or left edge cannot be counted as pixel zero. Direct and camera-mapped anchors use the same bounds check. ([#2924](https://github.com/roboflow/supervision/pull/2924))
    - `sv.xywh_to_xyxy` now promotes integer coordinates before adding widths and heights. A `uint8` box `[200, 20, 100, 40]` now becomes `[200, 20, 300, 60]`, preserving its 100-pixel crop instead of wrapping the right edge to 44. Integer inputs return `int64`, or `float64` when a corner exceeds its range; floating-point dtypes stay unchanged. ([#2922](https://github.com/roboflow/supervision/pull/2922))
    - `sv.move_masks` now computes slice bounds without integer overflow, so narrow integer offsets work with larger frames and shifts with no overlap return empty masks instead of raising errors. ([#2918](https://github.com/roboflow/supervision/pull/2918))
    - `sv.JSONSink` now preserves an exception raised inside a `with` block when writing or closing the JSON file also fails. The cleanup error is logged; it still propagates when the block succeeds. ([#2902](https://github.com/roboflow/supervision/pull/2902))
- **Images, files and the cv2-free fallback**: image shapes, writes and contours match OpenCV.
    - `sv.resize_image`, `sv.scale_image` and `sv.letterbox_image` now return `(H, W, 1)` for an `(H, W, 1)` grayscale image with OpenCV installed too, instead of `(H, W)`; the NumPy backend already kept the axis. `sv.tint_image` and `sv.grayscale_image` now accept `(H, W, 1)` images like `(H, W)` ones instead of raising. ([#2905](https://github.com/roboflow/supervision/pull/2905))
    - `sv.ImageSink.save_image`, dataset exports and other image writes now support more non-`uint8` images when OpenCV is not installed. 16-bit grayscale, BGR and BGRA PNGs keep 16 bits. JPEG, BMP and WebP files, and PNGs with unsupported sample types, get a saturated 8-bit copy. Multi-channel TIFFs with types other than `uint8` can still fail without OpenCV. Previously these writes raised `TypeError`, or returned `False` for grayscale images. ([#2901](https://github.com/roboflow/supervision/pull/2901))
    - `sv.mask_to_polygons` now lists polygons in the same order with and without OpenCV installed. The NumPy contour fallback returned them in raster order instead of OpenCV's `RETR_TREE` order, where each outline is followed by its holes and siblings come last-found first. One- and two-pixel contours from the fallback are now `int32`, as on OpenCV. Row scanning avoids repeatedly traversing wide contours. ([#2900](https://github.com/roboflow/supervision/pull/2900))
    - `create_batches` now yields each full batch before consuming the next item, so stopping early leaves the remaining source intact and a later source error does not discard a complete batch. ([#2893](https://github.com/roboflow/supervision/pull/2893))

### 0.31.5 <small>Nov 5, 2026</small>

- **Annotators**: annotating more image types and right-to-left labels.
    - `sv.RichLabelAnnotator` now draws Arabic and Hebrew labels correctly on RGB and RGBA images with the new `rtl` extra (`pip install "supervision[rtl]"`, which installs [khatt](https://github.com/DrEssam97/khatt)). Pillow joins Arabic letters and orders right-to-left text only when built with Raqm, which most Windows installs and many containers lack; there, `RichLabelAnnotator(font_path="NotoNaskhArabic-Regular.ttf")` drew `"سيارة 0.92"` as isolated letters in reverse order. Lines containing Arabic or Hebrew are now shaped in the label's font, with bundled Arabic and Hebrew fonts for glyphs it lacks, and right-aligned in the background box; other lines are drawn by Pillow as before. Other image modes fall back to Pillow, which requires Raqm for shaping and may not support every mode; a warning suggests converting to RGB or RGBA when Raqm is missing. Without the extra, a one-time warning names it when Raqm is missing. ([#2864](https://github.com/roboflow/supervision/pull/2864))
    - `sv.HeatMapAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The heat colors are blended as their gray luminance, as `sv.CropAnnotator` and `sv.IconAnnotator` overlays are, so a grayscale result matches the gray conversion of the same annotation on a BGR copy to within one gray level. ([#2872](https://github.com/roboflow/supervision/pull/2872))
    - `sv.VertexEllipseHaloAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The halo is blended with the first (blue) channel of its color, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2878](https://github.com/roboflow/supervision/pull/2878))
    - Annotators handed a `PIL.Image` now change only the pixels they draw. A transparent RGBA or LA background stays transparent, and a 16-bit (`I;16`) or 32-bit (`I`) image keeps its full depth, with drawn pixels scaled back to the 16-bit range. Previously the whole image went through an 8-bit round trip. ([#2883](https://github.com/roboflow/supervision/pull/2883))
- **Datasets and exports**: COCO and mask exports keep geometry intact.
    - COCO export now computes box widths, heights and areas using Python scalars. Without a mask or finite stored area, a `300×300` box stored in `float16` or `int16` now exports an area of `90000` instead of infinity or `24464`; large integer coordinate origins retain their precision. ([#2867](https://github.com/roboflow/supervision/pull/2867))
    - `sv.DetectionDataset.as_coco` and `detections_to_coco_annotations` now keep the holes of masks written as polygons with `iscrowd=0`, which `from_coco` sets on non-crowd annotations. Holes are joined to their outline along zero-width seams, as in the YOLO, Pascal VOC and LabelMe exports, instead of being written as extra polygon parts that readers fill in. A mask whose holes cannot be joined warns and keeps the old parts. ([#2879](https://github.com/roboflow/supervision/pull/2879))
    - Hole bridging in `as_yolo`, `as_pascal_voc` and `as_labelme` now retries top-down when the contour order fails, so those exports no longer raise `ValueError` on valid masks where an enclosed hole is listed before the hole around it. ([#2879](https://github.com/roboflow/supervision/pull/2879))
- **Detections, zones and metrics**: counting, overlap and sinks behave correctly in edge cases.
    - `sv.LineZone` now counts an object that is occluded while it crosses the line. By default, a tracker loses its stored side on the `max(30, minimum_crossing_threshold + 1)`th consecutive absent frame. To restore previous retention, pass `max_absent_frames=max(2, minimum_crossing_threshold + 1)`; this is 2 for the default crossing threshold. ([#2873](https://github.com/roboflow/supervision/pull/2873))
    - `sv.Detections.get_anchors_coordinates(sv.Position.CENTER_OF_MASS)` now returns an empty `(0, 2)` array for an empty batch without masks instead of raising `ValueError`, so annotators anchored at the center of mass no longer fail on a frame with no detections. A populated batch without masks still raises. ([#2877](https://github.com/roboflow/supervision/pull/2877))
    - `np.sum` now works on a `CompactMask`, with or without `axis`, and for valid arguments gives the same result as the dense mask, including `dtype`, `out`, `keepdims`, `initial`, `where` and NumPy integer axes such as `np.int64(1)`. It previously raised `TypeError`. `np.sum(mask, axis=(1, 2))` with no other argument still reads per-mask areas from RLE without decoding; invalid tuple axes are validated by NumPy. ([#2880](https://github.com/roboflow/supervision/pull/2880))
    - `sv.oriented_box_iou_batch` and OBB NMS and metrics now score rotated boxes with nearly collinear overlapping edges, and boxes with both sides far below one coordinate unit, correctly on OpenCV installs, where the IoU could be reported as 0 or 1. They now use the same exact clipper as the NumPy fallback, which is roughly 10x slower per candidate pair than the previous `cv2` call on OpenCV installs, so crowded scenes can take seconds. ([#2882](https://github.com/roboflow/supervision/pull/2882))
    - Oriented-box precision, recall, F1 and mean average recall now preserve corner precision before overlap matching and calculate floating-point areas in a local coordinate frame. Perfect predictions at large coordinate origins no longer become misses or enter incorrect object-size buckets. ([#2887](https://github.com/roboflow/supervision/pull/2887))
    - `sv.CSVSink` now preserves an exception raised inside a `with` block when cleanup raises an ordinary exception, such as a deferred-header write or file flush error. The cleanup exception is logged; when the block succeeds, cleanup exceptions still propagate. ([#2869](https://github.com/roboflow/supervision/pull/2869))
- `Skeleton.GHUM` now connects the left wrist to the left index finger. A 0-based MediaPipe edge had been left unshifted in the 1-based table, so by default `sv.EdgeAnnotator` drew a bone from the right elbow to the right pinky on 33-keypoint poses and none from the left wrist to the left index. ([#2876](https://github.com/roboflow/supervision/pull/2876))
- **Video and windows**: reading and showing frames.
    - `sv.get_video_frames_generator` stops reading and skipping when it reaches the requested end, avoiding errors from excluded frames. ([#2874](https://github.com/roboflow/supervision/pull/2874))
    - **Image window**: `sv.ImageWindow.show` now draws the frame on the call that opens a window, instead of leaving it blank until the next `show`. A new window opens at the frame's size, up to the screen size, and no longer grows on each redraw, which could stop `show` from returning for wide frames. ([#2881](https://github.com/roboflow/supervision/pull/2881))
    - `sv.ImageWindow` now fits frames when a window dimension is one pixel, preventing oversized single-row or single-column frames from being clipped. ([#2881](https://github.com/roboflow/supervision/pull/2881))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The OpenCV-free `cvtColor` fallback now accepts the same channel layouts as OpenCV for gray conversions: `COLOR_BGR2GRAY` takes a four-channel BGRA image (alpha ignored) and `COLOR_GRAY2BGR` takes an `(H, W, 1)` image. Both previously raised `ValueError`, so `sv.grayscale_image` failed on BGRA frames without OpenCV. (#2866)
    - The NumPy fallback for `cv2.blur` now blurs `uint16` and `int16` images with exact integer window sums and OpenCV's scaling precision (float32, or float64 for kernels larger than 32,768 `uint16` or 65,536 `int16` pixels), as it already did for `uint8`. It averaged in float64, which rounded exact `.5` means the other way, for example `3` returned instead of `2` for a window that sums to `15` over `6` pixels. (#2875)
    - The OpenCV-free `cvtColor` fallback now reads a float32 image for `COLOR_HSV2BGR` as OpenCV does: hue in degrees, saturation, value and the BGR result in `[0, 1]`. It previously applied the 8-bit scale to float32 input, and it now raises `ValueError` for the depths OpenCV rejects. (#2885)

### 0.31.4 <small>Nov 3, 2026</small>

- **Datasets**: merging and exporting handle class IDs correctly.
    - `sv.DetectionDataset.merge` now preserves annotations without class IDs while remapping labeled annotations, instead of raising `ValueError`. ([#2858](https://github.com/roboflow/supervision/pull/2858))
    - `detections_to_createml_annotations` and `detections_to_pascal_voc` now raise `ValueError` for a `class_id` outside `classes`, as `detections_to_labelme_shapes` does. A negative id was silently exported under the last class name, and an id past the end raised `IndexError`. (#2859)
- **Detections, boxes and slicing**: edge cases no longer raise or drop data.
    - `sv.Detections.from_ultralytics` now preserves at least one content pixel per axis when restoring masks from thin letterboxed images, instead of passing an empty crop to image resizing. ([#2857](https://github.com/roboflow/supervision/pull/2857))
    - `sv.scale_boxes` can now retain representable output corners when opposite-sign floating-point coordinates overflow the intermediate box width, including float16 boxes spanning `-40000` to `40000` scaled by `0.5`. ([#2853](https://github.com/roboflow/supervision/pull/2853))
    - `sv.InferenceSlicer(compact_masks=True)` now preserves the dense masks on callback-owned detections, including results retained in a batch list. Sequential callbacks can reset and reuse their output buffers across tiles and batches without raising `AttributeError` after the first compact conversion. The slicer's output remains compact and keeps the same mask pixels. ([#2847](https://github.com/roboflow/supervision/pull/2847))
- **VLM parsing**: valid detections survive malformed or empty responses.
    - PaliGemma detection parsing now preserves punctuation in class labels such as `person (left)` and `cat/dog`, so class filtering no longer discards these detections after truncating their names. ([#2852](https://github.com/roboflow/supervision/pull/2852))
    - Qwen VLM parsing now skips malformed or non-finite bounding boxes while retaining valid detections from the same response, instead of raising during array construction or returning invalid coordinates. ([#2851](https://github.com/roboflow/supervision/pull/2851))
    - `sv.Detections.from_vlm` now returns an integer `class_id` when a Gemini 2.5, 3.5, 3.6 or 3.7 `classes` filter removes every detection, and when a DeepSeek-VL2 response has no detections. It was a `float64` array, so `np.bincount(detections.class_id)` or indexing a class-name array with it raised on such frames. ([#2839](https://github.com/roboflow/supervision/pull/2839))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The image-reading fallback now honors `IMREAD_GRAYSCALE` (`0`) for file and byte decoding, including `sv.load_image_from_url(..., cv_imread_flags=0)`, returning a two-dimensional `uint8` image instead of silently returning BGR. 8-bit PNG colors use decoder-compatible luminance rounding and JPEG requests native grayscale decoding before applying EXIF orientation; other codecs and color modes can retain Pillow/OpenCV conversion differences. ([#2841](https://github.com/roboflow/supervision/pull/2841))
    - The OpenCV-free image reader now retains the high byte when converting 16-bit grayscale PNG and TIFF images to 8-bit color. It previously rounded the discarded low byte, making values such as `129` decode to `1` instead of `0`. File and in-memory reads now match OpenCV; unchanged reads retain their original pixel values and bit depth. ([#2840](https://github.com/roboflow/supervision/pull/2840))
    - The NumPy fallbacks for `blur`, `approxPolyDP` and `intersectConvexConvex` now take OpenCV's parameter names (`src`/`borderType`, `curve`, and `p1`/`p2`/`handleNested`), so keyword calls such as `cv2.approxPolyDP(curve=contour, epsilon=2.0, closed=True)` work without OpenCV instead of raising `TypeError`. For strictly nested polygons, `intersectConvexConvex(handleNested=False)` now returns no intersection, matching OpenCV. (#2856)
    - The NumPy fallback for drawing operations and `cv2.copyMakeBorder` now saturates color components and rounds floating-point inputs for integer images, matching OpenCV within the signed 32-bit rounding range. Outside that range or for non-finite values, OpenCV rounding is undefined and fallback results may differ. Previously, integer colors wrapped around modulo their depth bitwidth, and out-of-bounds border constants raised `OverflowError` under NumPy 2.x. ([#2854](https://github.com/roboflow/supervision/pull/2854))
    - The NumPy fallback for `cvtColor(..., COLOR_BGR2GRAY)` now converts `uint16` images with OpenCV's 15-bit fixed-point weights, as it already did for `uint8`. It used the float path, which rounded differently and returned a value one lower for many pixels, for example `57` expected but `56` returned for BGR `(0, 1, 187)`. (#2855)
- `sv.metrics.MeanAverageRecall` now counts an object whose area is exactly `32²` or `96²` in both neighbouring size buckets, using the inclusive COCO ranges that pycocotools and `sv.metrics.MeanAveragePrecision` use. It landed in only one bucket, so mAR and mAP disagreed on the small, medium and large results for such objects. (#2848)

### 0.31.3 <small>Oct 28, 2026</small>

- **Annotators**: grayscale scenes and short hex colors are accepted.
    - `sv.BackgroundOverlayAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The background is blended with the first (blue) channel of the overlay color, the value OpenCV draws on a single-channel image, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2832](https://github.com/roboflow/supervision/pull/2832))
    - Annotators and `sv.hex_to_rgba` now accept 3- and 4-digit short hex colors such as `"#f0f"` and `"#f0f8"`, matching `sv.Color.from_hex`. Previously `sv.BoxAnnotator(color="#f0f")` raised `ValueError`. ([#2801](https://github.com/roboflow/supervision/pull/2801))
    - `sv.ComparisonAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. Each region is blended with the first (blue) channel of its color, the value OpenCV draws on a single-channel image, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2803](https://github.com/roboflow/supervision/pull/2803))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy `cv2.mean` fallback now accumulates `float32` pixels in `float64`, preserving small values when large positive and negative pixels cancel. For example, `[1e8, 1, -1e8]` now averages to `1/3` instead of `0`. ([#2820](https://github.com/roboflow/supervision/pull/2820))
    - The NumPy fallback for `line`, `polylines` and `drawContours` at `thickness` 1, and for `circle` outlines of `thickness` 1 and filled circles, now matches OpenCV pixel for pixel. These paths still used Pillow: on 2,000 random shapes, 66% of thin lines, 80% of thin circles and 82% of filled circles differed from `cv2`, and a filled radius-10 circle painted 349 pixels instead of 317. Thin segments now follow OpenCV's `clipLine` and `LineIterator`, and circles port the midpoint stepping of OpenCV's `Circle`. A negative circle radius now raises `ValueError`, as in OpenCV. ([#2808](https://github.com/roboflow/supervision/pull/2808))
    - The NumPy fallback for `fillPoly` and filled `drawContours` now matches OpenCV for polygons whose edges leave the canvas, extending the in-bounds parity of [#2730](https://github.com/roboflow/supervision/pull/2730). OpenCV takes an off-canvas edge's slope from its integer-clipped endpoints; the fallback used the original vertices, so 61% of random polygons leaving the canvas differed by a few boundary pixels (up to 52). `polygon_to_mask`, `sv.draw_filled_polygon` and `PolygonZone` masks are affected without OpenCV. ([#2810](https://github.com/roboflow/supervision/pull/2810))
    - The NumPy fallback for `blur` now rounds 8-bit results like OpenCV. It averaged in float64 and rounded exact halves to even, while OpenCV divides exact window sums with a fixed-point reciprocal that rounds them up, so kernels with an even area, such as `(2, 1)` or `(4, 4)`, were one gray level off on many pixels. Kernels of up to 256 pixels use OpenCV's fixed-point rounding, with saturation for maximum-valued two-pixel windows; larger ones use OpenCV's float32 reciprocal. `BlurAnnotator`, `HaloAnnotator` and `HeatMapAnnotator` are affected without OpenCV. ([#2811](https://github.com/roboflow/supervision/pull/2811))
    - The NumPy fallback for `connectedComponents` and `connectedComponentsWithStats` now numbers 8-connected components like OpenCV, by their first 2x2 block in raster order instead of their first pixel. Labels, `stats` rows and `centroids` rows were permuted relative to OpenCV whenever a component started on the lower row of a block pair before another started further right on the upper row; 131 of 282 random 8-connected masks were affected. ([#2812](https://github.com/roboflow/supervision/pull/2812))
    - The NumPy fallback for `addWeighted` now rounds 8-bit, 16-bit and float32 blends like OpenCV. It blended in float64, while OpenCV casts the weights to float32 and adds with two fused multiply-adds, so sums that land on or next to a half rounded the other way: with `alpha=0.3` and `beta=0.7`, 820 of the 65,536 pairs of 8-bit values were one level off. Opacities such as 0.3, 0.7 or 0.9 in `sv.ColorAnnotator`, `sv.MaskAnnotator`, `sv.draw_filled_polygon` and the other blending annotators are affected without OpenCV. 32-bit integer and float64 inputs keep the float64 path. (#2836)
    - The NumPy fallback for `resize` with `INTER_LINEAR` now matches OpenCV pixel for pixel on `uint8` images. It went through Pillow (or float64 math for RGBA and `fx`/`fy` resizes), which rounded differently from OpenCV's 11-bit fixed-point weights: on 996 random grayscale, BGR and RGBA resizes every result differed from `cv2.resize` by one level somewhere. Exact halvings (`fx=fy=0.5`) follow OpenCV's fast area path, and an unchanged size returns a copy. The reference is OpenCV's generic kernel; arm64 builds hand some grayscale and RGBA resizes to the Carotene HAL, which can differ by up to two levels. `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image`, `sv.PixelateAnnotator` and `sv.draw_image` are affected without OpenCV. Other dtypes keep the float path. (#2833)
- **Input validation and I/O**: invalid input fails early and downloads verify.
    - `sv.get_video_frames_generator` now rejects `stride=0` and negative strides with `ValueError` on first iteration, before opening the video or starting a prefetch thread. Previously these values could yield frames past `end`. ([#2819](https://github.com/roboflow/supervision/pull/2819))
    - `sv.assets.download_assets(VideoAssets.GROCERY_STORE)` no longer fails with `Downloaded asset 'grocery-store.mp4' failed MD5 verification`: the catalog now holds the checksum of the hosted file. ([#2804](https://github.com/roboflow/supervision/pull/2804))
    - `sv.ImageSink(overwrite=False)` now raises `FileExistsError` instead of silently replacing an existing image with the same filename, including dangling symlink destinations. Paths containing embedded null characters raise `ValueError` before writing, preventing native path truncation from bypassing the overwrite guard. ([#2800](https://github.com/roboflow/supervision/pull/2800))
    - Depth input validation now rejects unwrapped integer arrays instead of treating them as valid depth values. ([#2795](https://github.com/roboflow/supervision/pull/2795))
- `sv.KeyPoints.as_detections` and `sv.KeyPoints.with_nms` now use x/y for missing-point and finiteness checks when building image-space boxes. An extra coordinate no longer changes the boxes or suppression result; original keypoint data is preserved. ([#2817](https://github.com/roboflow/supervision/pull/2817))
- Added the `examples/depth_showcase` example, which runs Depth Anything V2 Large, Apple Depth Pro and a YOLO depth model through `sv.DepthAnnotator` on video files, webcams and streams. It reads video files to EOF by default even when frame-count metadata is missing or inaccurate, validates frame limits, skips unusable depth maps during colour-range calibration, selects only devices supported by installed PyTorch, and keeps inference timing memory bounded. ([#2804](https://github.com/roboflow/supervision/pull/2804), [#2818](https://github.com/roboflow/supervision/pull/2818))
- **YOLO export**: crowd annotations are skipped and multi-part masks are merged.
    - Added `sv.merge_multi_segment`, which joins the disconnected polygon segments of one mask into a single polygon through zero-width seams at the nearest vertices. It preserves nearest-vertex ordering for large integer origins by translating before distance calculations, and raises `ValueError` when an adjacent integer segment pair spans more than `2**25` on either axis. Adjacent pairs mixing integer and floating segments reject integer coordinates outside `[-2**53, 2**53]` before lossy float64 conversion. ([#2786](https://github.com/roboflow/supervision/pull/2786))
    - `sv.DetectionDataset.as_yolo` now omits detections whose `iscrowd` flag is set and writes a mask with several disconnected parts as one merged polygon line instead of one line per part. Both are on by default; pass `ignore_crowd=False` and `merge_segments=False` to keep the previous output. The same parameters were added to `save_yolo_annotations` and `detections_to_yolo_annotations` in `supervision.dataset.formats.yolo`. ([#2786](https://github.com/roboflow/supervision/pull/2786))
- `sv.metrics.MeanAverageRecall.compute()` now preserves shared scalar metadata when filtering targets by object size, instead of raising `IndexError`. ([#2791](https://github.com/roboflow/supervision/pull/2791))

### 0.31.2 <small>Oct 24, 2026</small>

- `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps the masks of a response when an item's `box_2d` leaves the 0-1000 range. Any coordinate above 1000 or below 0, even `1001`, raised `ValueError: could not broadcast input array` and discarded every detection in the response, while the same box parsed without a `mask`, and with `sv.VLM.GOOGLE_GEMINI_3_6`. The mask is now cropped to the part of its box inside the image, a box wholly outside the image gets an all-false mask, and `xyxy` is returned unclipped as before. Boxes inside the image produce identical masks. ([#2793](https://github.com/roboflow/supervision/pull/2793))
- `sv.CropAnnotator` and `sv.IconAnnotator` now annotate grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `IndexError` or `ValueError`. Crops keep the scene's channel layout, and icons are drawn as their gray luminance, blended by their alpha channel. ([#2788](https://github.com/roboflow/supervision/pull/2788))
- **Overflow-safe boxes**: float16 and large integer coordinates no longer overflow.
    - `sv.scale_boxes` and `Detections.get_anchors_coordinates` now compute box centers without overflowing `float16` coordinates. A half-precision box from 40000 to 60000 previously scaled to `inf` and reported an `inf` center anchor; the midpoint now sums the corners before dividing and halves each corner only when that sum overflows. Centers whose corner sum fits the coordinate dtype are unchanged, including subnormal ones. ([#2787](https://github.com/roboflow/supervision/pull/2787))
    - `sv.DetectionsSmoother` preserves oriented-box corner alignment for float16 and large integer coordinates by comparing corner distances in float64 instead of the coordinate dtype, which overflowed or tied in float16 and narrow integer types. Integer coordinates beyond `2**53`, which float64 cannot represent exactly, can still tie during alignment and lose their low-order pixels in the float64 average. ([#2785](https://github.com/roboflow/supervision/pull/2785))
- **Breaking**: Pascal VOC export and import follow the VOC devkit box convention.
    - **Breaking**: `sv.DetectionDataset.as_pascal_voc` and `sv.DetectionDataset.from_pascal_voc` now follow the Pascal VOC devkit's 1-based, inclusive `<bndbox>` indices, offsetting only `xmin` and `ymin` by one. The box `[10, 20, 40, 60]` is written as `11 21 40 60` instead of `11 21 41 61`, the encoding Detectron2 and other devkit readers expect, and reads back unchanged. Exported corners are also rounded to the nearest pixel instead of truncated, so the YOLO box `[0, 0, 37, 29]`, which `from_yolo` loads with float noise, is written as `1 1 37 29` instead of `0 0 38 29`. Box-only VOC objects written by earlier versions of supervision now load one pixel larger on the right and bottom edges; objects exported from masks, which carry a `<polygon>`, already used the devkit maxima, so their files need no change and their masks load unchanged, while their boxes now end one pixel further right and down. ([#2748](https://github.com/roboflow/supervision/pull/2748))
    - Pascal VOC export and import now follow the VOC devkit convention for box extents: only `xmin` and `ymin` are shifted by 1 on export, and only they are shifted back on import. Boxes written by `sv.DetectionDataset.as_pascal_voc` no longer read one pixel wider and taller in devkit-based readers such as Detectron2, and devkit-encoded files no longer load one pixel smaller in `supervision`. Box-only annotations written by earlier `supervision` versions carry the old +1 in `xmax` and `ymax`, so those maximum corners now load one pixel larger than before. ([#2780](https://github.com/roboflow/supervision/pull/2780))
- **Sinks and I/O**: appended data, closed files and failed writes behave predictably.
    - Serialize NumPy boolean scalars as JSON booleans when saving JSON files. ([#2783](https://github.com/roboflow/supervision/pull/2783))
    - `sv.get_video_frames_generator` now releases its video capture when range validation or initial seeking fails, with or without prefetching. A secondary release error is logged without replacing the setup error. ([#2782](https://github.com/roboflow/supervision/pull/2782))
    - `sv.JSONSink.append` now snapshots appended data so reusing NumPy buffers or modifying nested metadata no longer changes previously appended rows before the JSON file is written. ([#2781](https://github.com/roboflow/supervision/pull/2781))
    - In-memory dataset image exports now raise `OSError` with the destination path when image writing fails, instead of returning normally with missing image files. This covers detection dataset exports and `sv.ClassificationDataset.as_folder_structure`. ([#2772](https://github.com/roboflow/supervision/pull/2772))
    - `sv.JSONSink.write_and_close()` now does nothing once the file is closed. Calling it inside a `with` block made the block's exit call it again and raise `ValueError: I/O operation on closed file.`; `sv.CSVSink.close()` already returned early in that case. (#2771)
- Detections.select() now preserves scalar NumPy values in the data field, so selecting rows with a shared scalar label no longer raises an indexing error. ([#2769](https://github.com/roboflow/supervision/pull/2769))
- `sv.mask_iou_batch` now keeps `CompactMask` inputs aligned with the dense-mask contract: mismatched image shapes raise `ValueError`, unsupported overlap metrics are rejected even when bounding-box pre-filtering finds no pair, and overlap arithmetic follows the dense implementation's precision so exact NMS thresholds make the same decision for compact and dense masks. ([#2767](https://github.com/roboflow/supervision/pull/2767))

### 0.31.1 <small>Oct 20, 2026</small>

- **`MeanAverageRecall` and COCO**: recall evaluation follows `pycocotools` more closely.
    - `sv.metrics.MeanAverageRecall` now leaves COCO ignore regions out of recall: targets with `data["iscrowd"]` set, as `sv.DetectionDataset.from_coco` loads them, or with `data["ignore"]` set, the same rule `MeanAveragePrecision` applies. They were counted as missed objects, so mAR on COCO data with crowd annotations was lower than `pycocotools` AR: one target, one crowd target and a perfect prediction scored `mAR_at_100` 0.5 instead of 1.0. A class whose only targets are crowd regions no longer counts as zero recall. ([#2750](https://github.com/roboflow/supervision/pull/2750))
    - `sv.metrics.MeanAverageRecall` now matches predictions in descending confidence order, as COCO does, instead of choosing globally highest-IoU pairs first. When a high-confidence prediction overlaps two targets and a lower-confidence prediction overlaps only the first, the lower-confidence prediction no longer takes that target first. ([#2750](https://github.com/roboflow/supervision/pull/2750))
    - `sv.metrics.MeanAverageRecall` now follows COCO's last-target tie rule when multiple eligible targets have the same IoU. This preserves confidence-ordered matching and the crowd/ignore handling added in #2750. ([#2758](https://github.com/roboflow/supervision/pull/2758))
    - `sv.metrics.MeanAverageRecall`, `Precision`, `Recall` and `F1Score` with `metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES` now count a prediction whose IoU is exactly 0.55, 0.6, 0.8 or 0.85 as a match at that threshold, as they do for boxes and masks. The oriented-box IoU was float64 while the thresholds are float32, which rounds those four values up. ([#2752](https://github.com/roboflow/supervision/pull/2752))
- **Overflow-safe boxes**: half-precision and narrow-integer coordinates no longer overflow.
    - `Detections.box_area` and box-based `Detections.area` now compute `float16` coordinates in `float32`. Ordinary 256×256 boxes no longer overflow to infinity, tiny boxes retain nonzero areas, and area filtering works for half-precision detections. Integer and wider floating-point results retain their existing dtypes. ([#2764](https://github.com/roboflow/supervision/pull/2764))
    - `sv.metrics.MeanAveragePrecision` now computes box extents and areas without overflowing `float16` or narrow integer coordinate dtypes. Perfect large boxes no longer score `-1` or enter the wrong size bucket, and unmatched predictions are included or ignored according to their actual area. ([#2743](https://github.com/roboflow/supervision/pull/2743))
    - `sv.Detections.with_nmm` now computes area-weighted confidence without overflowing integer, float16 or float32 box extents. ([#2753](https://github.com/roboflow/supervision/pull/2753))
- COCO loading now derives a segmented annotation's missing `area` from its decoded mask. Missing areas previously became `NaN`, causing `MeanAveragePrecision` to exclude those targets from every size bucket and return `-1` even for perfect predictions. Explicit areas and box-only annotations retain their existing behavior. ([#2763](https://github.com/roboflow/supervision/pull/2763))
- **Masks and polygons**: degenerate inputs no longer come back empty or raise.
    - `resize_masks` retains at least one pixel on each spatial axis when downscaling narrow masks, instead of returning an empty array. ([#2762](https://github.com/roboflow/supervision/pull/2762))
    - `sv.filter_polygons_by_area` and `sv.polygon_to_xyxy` now accept empty polygons instead of raising a `ValueError`. Empty polygons evaluate to zero area when filtering, and `polygon_to_xyxy` returns an all-zero bounding box while preserving the input NumPy array dtype. ([#2761](https://github.com/roboflow/supervision/pull/2761))
- **Annotators**: more scene and key point inputs are drawn instead of rejected.
    - `sv.MaskAnnotator` and `sv.HaloAnnotator` now annotate grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. Masks and halos take the first (blue) channel of their color, the gray value OpenCV writes for boxes and polygons on the same scene. ([#2755](https://github.com/roboflow/supervision/pull/2755))
    - Keypoint annotators use x/y when drawing accepted three-coordinate keypoints. Vertex and ellipse drawing no longer raises a tuple-unpacking error, and edge and label visibility checks ignore the extra coordinate. Rendering matches equivalent two-coordinate input, including missing-point and explicit-visibility handling. ([#2759](https://github.com/roboflow/supervision/pull/2759))
    - `sv.MaskAnnotator` no longer widens its blend region to the boxes of all-False masks, for dense masks and `CompactMask` alike, and skips blending when every `CompactMask` is all-False. Empty masks previously contributed their full bounding boxes, causing unnecessary image copies and blending outside the foreground region. `CompactMask` foreground counts are read from RLE without decoding; nonempty mask bounds and painted pixels are unchanged. ([#2741](https://github.com/roboflow/supervision/pull/2741))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy fallback for `ellipse` now matches OpenCV's `Ellipse2Poly` / `EllipseEx` rasterization for full ellipses, partial arcs, rotation, thick strokes, fills and geometry that leaves the canvas. A `(25, 15)` ellipse at `thickness=2` previously painted 308 pixels against OpenCV's 380, and filled arcs differed at their boundary. The fallback now ports OpenCV's sine table, fixed-point ellipse sampling, `ThickLine` and `FillEdgeCollection` paths. ([#2740](https://github.com/roboflow/supervision/pull/2740))
    - The NumPy fallback for `circle` now centres a thick outline on the radius, like OpenCV, instead of growing it inward from the bounding box. Every thick circle the fallback drew (`CircleAnnotator`, `DotAnnotator` outlines, key points) was shrunk by half its thickness: `thickness=5` at radius 10 covered radii 5–10 instead of about 7.5–12.5. Thick outlines now go through the fallback `ellipse`, which matches `cv2.circle` pixel for pixel. Filled circles and 1-pixel outlines are unchanged. (#2765)
    - Image writing without OpenCV now accepts explicit single-channel grayscale arrays and saves BGRA images as JPEG by discarding alpha. In-memory dataset exports no longer lose these JPEG images. ([#2754](https://github.com/roboflow/supervision/pull/2754))
    - Video reading without OpenCV now handles files with audio streams before the first video stream. Frame decoding, metadata, frame counting and seeking select the first video stream independently of its container index. ([#2746](https://github.com/roboflow/supervision/pull/2746))

### 0.31.0 <small>Oct 16, 2026</small>

- **Depth maps**: the new `sv.DepthMap` module loads, measures and draws depth.
    - Added `sv.DepthMap` and `sv.DepthAnnotator`, which colour a stereo disparity, metric depth or relative depth map over a NumPy or Pillow image: near objects warm, pixels without depth unpainted, in Turbo, Viridis, Cividis, Inferno, Magma or grayscale. It does not require OpenCV. ([#2691](https://github.com/roboflow/supervision/pull/2691))
    - Added `sv.DepthClipRange`, which keeps the colour scale of `sv.DepthAnnotator` fixed across a video. `DepthClipRange.from_depth_maps` computes one percentile range over a clip's maps, read once from a list or a generator, with bounded memory. ([#2692](https://github.com/roboflow/supervision/pull/2692))
    - `sv.DepthMap` now measures distance: `sv.DepthCamera` turns disparity into metres (`to_depth`), and `measure_detections` stores the median depth under each object in `detections.data["depth_m"]`, also from a map of another size than the image with `resolution_wh`. Also adds `resize`, `crop`, `value_at` and `sv.DepthAnnotator(scale="metric")`. ([#2693](https://github.com/roboflow/supervision/pull/2693))
    - Added `sv.DepthMap` loaders: `from_inference` (depth models served by Roboflow Inference, such as Depth Anything and YOLO26 depth), `from_ultralytics` (YOLO26 depth, in metres), `from_transformers`, and `from_png16` and `from_pfm` for dataset files such as KITTI and Middlebury. ([#2694](https://github.com/roboflow/supervision/pull/2694))
- `sv.PolygonZone.trigger` and `sv.LineZone.trigger` accept an optional per-frame `coord_transform`, which maps detection anchors into the frame the zone was drawn on before testing them, so counts stay attached to the scene while the camera moves. It is any object with `abs_to_rel` and `rel_to_abs`, typed by the new `sv.CoordinatesTransformation` protocol, such as the transformations returned by the `trackers` motion estimator. Only the in-zone and line-crossing checks change: drawing with `sv.PolygonZoneAnnotator` and `sv.LineZoneAnnotator` is unchanged, each zone expects transforms into one consistent reference frame, and `coord_transform=None`, the default, keeps current results. ([#2657](https://github.com/roboflow/supervision/pull/2657))
- Transformed `sv.PolygonZone` anchors just outside the mask remain outside even when rounding would move a fractional coordinate onto the edge pixel. ([#2657](https://github.com/roboflow/supervision/pull/2657))
- `sv.Detections.from_ultralytics` now removes letterbox padding using the rounded content dimensions. Fractional padding no longer shifts or truncates segmentation masks when restoring the original image resolution. ([#2739](https://github.com/roboflow/supervision/pull/2739))
- `sv.Detections` indexed with a Python list of booleans, such as `detections[[c == 0 for c in detections.class_id]]`, now selects list-valued `data` with the same mask as its arrays. The list was read as positions, so `True` and `False` became the indices `1` and `0`: an all-`True` mask returned the second item for every row (`["cat", "dog", "bird"]` became `["dog", "dog", "dog"]`), any other mask failed with `ValueError: Length of list for key ... must be ...`, and a list of `np.bool_` values raised `TypeError`. Integer lists, slices and NumPy index arrays are unchanged. ([#2737](https://github.com/roboflow/supervision/pull/2737)) Integer-list selection allocates only for requested rows, avoiding quadratic position-array allocation when the smoother selects rows repeatedly.
- `sv.move_boxes` and `InferenceSlicer` translations no longer wrap integer coordinates when an offset crosses the input dtype's bounds. A `uint8` box at `[250, 0, 255, 10]` shifted by `[10, 0]` previously became `[4, 0, 9, 10]`; translations now promote integer results to `int64`, or `float64` when the result exceeds the `int64` range, while floating-point behavior is unchanged. ([#2734](https://github.com/roboflow/supervision/pull/2734))
- Performance: `sv.metrics.MeanAveragePrecision` and `sv.metrics.KeyPointMeanAveragePrecision` now run COCO greedy matching with NumPy over all IoU thresholds and targets at once, instead of a Python loop over every threshold, prediction and target. Dense scenes evaluate much faster: one image with 1000 predictions and 1000 targets at `max_detection_thresholds=(1, 10, 1000)` drops from 35.9 s to 0.5 s. No output changes. ([#2733](https://github.com/roboflow/supervision/pull/2733))
- `sv.Detections.box_aspect_ratio` now subtracts integer corners without overflow or loss of narrow widths at large coordinate origins. Floating-coordinate arithmetic and zero-height NaN results are unchanged. ([#2729](https://github.com/roboflow/supervision/pull/2729))
- `BlurAnnotator` and `PixelateAnnotator` preserve an explicit grayscale channel axis. Images shaped `(H, W, 1)` no longer fail with a broadcasting error when OpenCV returns a two-dimensional filtered region. ([#2725](https://github.com/roboflow/supervision/pull/2725))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy `resize` fallback now samples the same source pixel as OpenCV for `INTER_NEAREST` when `dsize` is given. It used the exact integer ratio `x * src // dst`, while OpenCV steps through the source with the reciprocal of the size ratio. At some whole-number positions of `x * src / dst`, reciprocal multiplication rounds below the integer: a 6-pixel ramp resized to 34 wide picks pixel 2 at `x = 17`, not 3. These differences also made `sv.CompactMask.resize`, which derives its grid from this call, give different masks with and without OpenCV installed. ([#2722](https://github.com/roboflow/supervision/pull/2722))
    - The NumPy fallback `line`, `polylines` and `drawContours` outline now match OpenCV's `LINE_8` rasterization for `thickness` 2 or more, including segments that leave the canvas. The fallback used Pillow's square-ended wide lines, while OpenCV draws each segment as a fixed-point quadrilateral with round caps; on 2,000 random lines every one differed, by a median 24% of OpenCV's pixels. The fallback now ports OpenCV's `ThickLine`, `FillConvexPoly` and `Line2`. Consumers using `LINE_8`, such as `sv.draw_line` and `sv.draw_polygon`, receive the corrected pixels. Antialiased drawing (`LINE_AA`) remains unsupported by the fallback, including calls from `LineZoneAnnotator`. `thickness=1` lines are unchanged. (#2727)
    - The NumPy fallback for `cv2.fillPoly` now uses OpenCV-compatible line and scanline rasterization, so `polygon_to_mask`, polygon drawing, and `PolygonZone` paint the same boundary pixels with or without OpenCV installed for polygons within the image bounds. ([#2730](https://github.com/roboflow/supervision/pull/2730))
- `sv.process_video` now stops its reader when a callback or frame write fails, including callback interruption, instead of decoding the rest of the source before raising the error. Shutdown releases the source capture and waits for queued writes unless the writer itself fails; an active backend decode or write is allowed to finish. Decoding and callback errors retain their original exceptions when capture or output-writer release also fails; secondary cleanup failures are logged. ([#2720](https://github.com/roboflow/supervision/pull/2720))
- `sv.LabelAnnotator`, `sv.RichLabelAnnotator` and `sv.VertexLabelAnnotator` with `smart_position=True` now separate labels whose boxes share a center. `spread_out_boxes` pushes overlapping boxes away from each other's centers, and boxes with the same center got no direction, so they stayed exactly on top of each other and only the last label was visible: two detections with the same box and same-width labels, or two key points at the same position. Such boxes are now pushed apart vertically, the earlier one upward. ([#2718](https://github.com/roboflow/supervision/pull/2718))
- mypy now type checks the test helpers and the `assets`, `classification`, `cv2`, `depth`, `draw`, `geometry` and `validators` test packages under the project's strict settings, the first slice of removing the `tests.*` `ignore_errors` override. The 75 errors these packages had are fixed with annotations and narrowing only, no test behaviour changes. The remaining test packages stay exempt for now. (#2728)
- Oriented-box `MeanAveragePrecision` now preserves corner precision and computes polygon areas relative to a local origin. Boxes at large coordinates no longer collapse during matching or enter the wrong object-size bucket through cancellation in the area calculation. ([#2717](https://github.com/roboflow/supervision/pull/2717))
- Added keyword-only `max_detection_thresholds` to `MeanAveragePrecision` for dense-scene evaluation. The COCO default `(1, 10, 100)` is unchanged; custom limits are recorded in results, text summaries, plot titles and DataFrame attributes. ([#2716](https://github.com/roboflow/supervision/pull/2716))
- `sv.KeyPoints` now preserves all three coordinates when selecting a single keypoint with a NumPy integer or zero-dimensional array row index and an integer anchor index. The result keeps shape `(1, 1, 3)` instead of raising a reshape error. Two-coordinate points and the selected confidence, visibility, class IDs, and custom data are unchanged. ([#2715](https://github.com/roboflow/supervision/pull/2715))
- Integer-coordinate bounding boxes and oriented bounding boxes now keep their correct object-size category when area arithmetic would overflow the input dtype. Size-specific metrics no longer classify a large `int32` object as small because its area wrapped to zero. ([#2713](https://github.com/roboflow/supervision/pull/2713))
- **`CompactMask`**: compact masks build faster and resize like dense masks.
    - `sv.Detections.from_inference(result, compact_masks=True)` now crops each polygon mask to the polygon's own extent instead of the whole image. Every polygon was stored as a full-frame `CompactMask` crop, so building the detections run-length encoded the entire image once per prediction, and mask operations on the result decoded full frames. For 110 polygons on a 4096×3068 image, the PR author reports `from_inference` timings of 5.4 s before and 0.6 s after, and `with_nms(class_agnostic=True)` timings of 31 s and 0.01 s; these timings have not been independently reproduced in the same environment. Masks hold the same pixels, including for polygons that cross the image border. RLE predictions and `compact_masks=False` are unchanged. ([#2678](https://github.com/roboflow/supervision/pull/2678))
    - `sv.Detections.with_nmm` and `sv.mask_non_max_merge` now form `CompactMask` unions directly from run-length encoded foreground intervals, avoiding full-image mask allocations in both greedy candidate updates and final output merging, including under `InferenceSlicer(compact_masks=True)`. Stored foreground, exact overlap matching and detection metadata are preserved; overlap evaluation still decodes overlapping crops. Merging compact masks with different image shapes still raises `ValueError`, but the message now includes both shapes: `Cannot merge CompactMask objects with different image shapes: {a} vs {b}` (previously `Cannot merge CompactMask objects with different image shapes.`). Union cost depends on the foreground column interval count (fragmentation and crossed columns), not canvas area. Highly fragmented masks, flagged by a cheap O(masks) run-count check with no decode, now union via a bbox-local dense OR instead of sorting intervals, bounded to a 16 Mi-pixel bbox so no full-canvas allocation returns. For twelve 200×200 checkerboard masks on a 512×512 canvas (four groups of three duplicates), peak traced NMM allocation is 4.34 MiB (maximum of three repeats, input construction excluded), matching the pre-#2606 dense-union baseline instead of the 7.79 MiB (1.79×) of a pure interval union. A single mask larger than the 16 Mi-pixel cap still takes the interval path regardless of fragmentation and can cost more time and temporary memory than a dense union. ([#2606](https://github.com/roboflow/supervision/pull/2606), [#2616](https://github.com/roboflow/supervision/pull/2616))
    - `sv.CompactMask` now accepts NumPy's array-protocol `copy` keyword. Default `np.array` and explicit-copy conversions no longer emit a NumPy 2 deprecation warning. On NumPy 2, zero-copy requests raise `ValueError` before allocating a dense mask tensor; default `np.asarray` and dtype conversion remain unchanged. ([#2708](https://github.com/roboflow/supervision/pull/2708))
    - `sv.CompactMask.resize` now matches dense nearest-neighbor mask resizing pixel for pixel: each crop is decoded and indexed on the full image's sampling grid, replacing the sparse RLE path. Upscaling no longer shortens foreground regions, downscaling makes crops all-False when the destination grid does not sample them, and non-uniform scales and threaded batches use the same grid. ([#2697](https://github.com/roboflow/supervision/pull/2697), [#2705](https://github.com/roboflow/supervision/pull/2705))
- `DetectionDataset.as_yolo`, `as_pascal_voc` and `as_labelme` now export a mask with holes as one instance instead of one extra same-class instance per hole. Each hole contour was written as a separate polygon, so a 50×50 square with a 20×20 hole (2100 pixels) reloaded as two instances of 2500 and 480 pixels, and the outer polygon had lost the hole. Each hole is now joined to its outer contour, or to a hole already joined, by a zero-width straight seam that stays on foreground pixels, so the mask reloads as one instance of 2100 pixels. Disconnected components, including an island inside a hole, are still separate polygons, and masks without holes export exactly as before. `sv.mask_to_polygons` is unchanged, `approximate_mask_with_polygons` gains an opt-in `bridge_holes` parameter that defaults to `False`; if no foreground-contained seam can be found, it raises `ValueError` instead of changing mask pixels, and COCO export is unaffected. ([#2703](https://github.com/roboflow/supervision/pull/2703))
- `sv.metrics.MeanAverageRecall` now applies the `mAR @ K` detection limit to each class in each image instead of to each image as a whole, matching the `maxDets` limit of COCO evaluation (`pycocotools`), where `COCOeval.evaluateImg` keeps the top `maxDet` detections of one category in one image. With more than one class, the image-wide limit dropped detections that COCO keeps, so `mAR_at_1`, `mAR_at_10` and `mAR_at_100` came out lower than the COCO `AR@1`, `AR@10` and `AR@100`: one image with two classes and one perfect prediction each scored `mAR_at_1 = 0.5` against `1.0` in `pycocotools`. The fix ranks each prediction within its own class and image before applying the limit, and the same ranking feeds the small, medium and large object results and `recall_per_class`. Stable sorting can also change results for a single class when tied confidences cross a K cutoff. The detection-limit scope follows COCO's per-class `maxDets`, but the shared highest-IoU matcher can still produce different mAR values. ([#2701](https://github.com/roboflow/supervision/pull/2701))
- `sv.CSVSink` now writes NumPy arrays in `detections.data` and `custom_data` as JSON lists, as `sv.JSONSink` does, instead of through numpy's `str()`. A 1536-d float32 embedding was truncated to 6 of its values with `...`, any array of up to 1000 elements was written space-separated without commas so `json.loads` could not read it, and oriented-box `xyxyxyxy` corners were split across lines. Each cell now holds `json.dumps(array.tolist())`, so float32 data round-trips exactly (`NaN` and `Infinity` are written as Python's `json` does). Scalars, strings, 0-d arrays, lists, tuples and dicts are written as before, and arrays JSON cannot represent (such as complex or datetime arrays) keep their previous string form. ([#2707](https://github.com/roboflow/supervision/pull/2707))
- Added `sv.metrics.KeyPointMeanAveragePrecision`, the COCO keypoint mAP for pose estimation. It takes one `sv.KeyPoints` per image for predictions and targets, matches them by Object Keypoint Similarity at 10 thresholds from 0.50 to 0.95 with at most 20 predictions per image and class, and reuses the COCO matching and accumulation of `MeanAveragePrecision`, so scores agree with `pycocotools` `COCOeval(..., "keypoints")`. Target keypoints with `visible=False` are left out of the OKS. A target without visible keypoints becomes a COCO ignore region, scored against its expanded box, when its box is given in `targets.data["xyxy"]`; without a box it is skipped, so a prediction on it counts as a false positive. `targets.data["iscrowd"]` marks COCO crowd targets. Prediction boxes in `predictions.data["xyxy"]` set the object-size bucket, as the `bbox` of a COCO result entry does in `pycocotools`. Target areas are read from `targets.data["area"]`, falling back to the box spanning the visible keypoints. Predictions are ranked by `detection_confidence`. The COCO 17-point sigmas are the default only for 17-point skeletons; other skeletons must pass `sigmas`. ([#2687](https://github.com/roboflow/supervision/pull/2687))
- `sv.metrics.MeanAveragePrecision` now scores perfect predictions as exactly `1.0`. The precision `tp / (tp + fp)` was guarded against division by zero with the float32 epsilon (about `1.2e-7`) where `pycocotools` uses `np.spacing(1)` (about `2.2e-16`), so a precision of 1.0 came out as 0.99999988: one box predicted perfectly gave mAP@50:95 `0.9999998807907104` instead of `1.0`. The guard is now `np.spacing(1)` as in `pycocotools`. Other scores move up by less than `1.2e-7`. ([#2687](https://github.com/roboflow/supervision/pull/2687))
- `sv.ConfusionMatrix` now supports `MetricTarget.MASKS`, scoring instance segmentation on predicted shapes rather than bounding boxes. `from_detections` and `benchmark` accept `metric_target=MetricTarget.MASKS` and match predictions to targets by mask IoU, computed with `mask_iou_batch` on dense `(N, H, W)` arrays or `CompactMask`. It was the only metric that raised `MetricTarget.MASKS is not currently supported`. Two instances that share a box but not a shape are no longer matched, and the validation grids written by `benchmark(save_directory_path=...)` fill each mask to show the geometry the outcome was decided on. A non-empty `Detections` without `mask`, or predictions and targets with different mask resolutions, raise `ValueError`; `Detections.empty()` needs no masks. `from_tensors`, `evaluate_detection_batch` and `detections_to_tensor` keep rejecting masks, which have no tensor row layout, and now point at `from_detections`. `from_detections` also raises when `predictions` and `targets` differ in length instead of silently scoring the shorter list. ([#2612](https://github.com/roboflow/supervision/pull/2612))
- Removed, as scheduled for `supervision-0.31.0`: `sv.ByteTrack` (use `ByteTrackTracker` from the `trackers` package instead); the `supervision.keypoint` module (use `supervision.key_points`); `create_tiles` and `overlay_image` in `supervision.utils.image`; `ensure_cv2_image_for_annotation`, `ensure_pil_image_for_annotation`, and `ensure_cv2_image_for_processing` in `supervision.utils.conversion`; `validate_keypoint_confidence` and `validate_keypoints_fields` in `supervision.validators`; the `normalized_xyxy` argument of `sv.denormalize_boxes` (use `xyxy`); the `supervision.dataset.utils` import path for `sv.mask_to_rle`/`sv.rle_to_mask` (import from `supervision.detection.utils.converters` instead); `sv.LMM` and `Detections.from_lmm` (use `sv.VLM`/`Detections.from_vlm`); and the legacy `MeanAveragePrecision` in `supervision.metrics.detection` (use `supervision.metrics.mean_average_precision.MeanAveragePrecision`, exposed as `sv.metrics.MeanAveragePrecision`). See [Deprecated](deprecated.md) for the full list. [#2582](https://github.com/roboflow/supervision/pull/2582)
- **Google Gemini**: `sv.Detections.from_vlm` parses Gemini 3.6/3.7 and fixes Gemini 2.5/3.5 masks.
    - `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` — `sv.Detections.from_vlm` now parses the structured `{"boxes": [...]}` detection and segmentation format, including normalized polygon masks ([#2504](https://github.com/roboflow/supervision/pull/2504)).
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps the masks of the detections that pass the `classes` filter when an item removed by that filter has no mask. Previously a single maskless item anywhere in the response set `mask` to `None` for every detection. ([#2504](https://github.com/roboflow/supervision/pull/2504))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps a mask pixel only where Gemini's score exceeds `127` of `255`. Gemini returns masks as PNG probability maps (`0` to `255`) that Google's segmentation guide binarizes at `127`, but the parser kept every pixel above `0`. Any pixel with even a `1/255` chance joined the mask, as did every partly covered pixel blended by the bilinear resize to the box, growing each mask by half a mask pixel (scaled to the box) per side: a 4×4 mask with its middle 2×2 set, drawn into a 40×40 box, covered 900 pixels instead of 360. Masks that are only `0` and `255` at the size of their box load as before. (#2589)
- **Metric results**: a shared base class for metric results, with helpers to compare models.
    - Added `MetricResult` abstract base class as a common parent for all metric result dataclasses, with `to_pandas()`, `plot()`, and `_get_plot_details()` abstract methods ([#2498](https://github.com/roboflow/supervision/pull/2498)).
    - Added `aggregate_metric_results()` to combine multiple metric results into a single `pd.DataFrame` for model comparison ([#2498](https://github.com/roboflow/supervision/pull/2498)).
    - Added `plot_aggregate_metric_results()` to visualize multiple metric results on a single grouped bar chart ([#2498](https://github.com/roboflow/supervision/pull/2498)).
- `sv.match_detections` now exposes the metrics matcher as a public primitive: given two `sv.Detections`, it returns one-to-one greedy IoU-matched pairs (with optional per-class filtering) as index arrays, plus the unmatched indices of each side ([#2557](https://github.com/roboflow/supervision/pull/2557)).
- `sv.VLM.KOSMOS_2` — `sv.Detections.from_vlm` now parses Kosmos-2 grounding results, the `(caption, entities)` pair returned by the model's `AutoProcessor.post_process_generation`. A phrase that grounds to several regions yields one detection per region, and `classes` filters the result and assigns `class_id` by index into that list, matching the other VLM connectors ([#1903](https://github.com/roboflow/supervision/pull/1903)).
- `sv.Detections` now validates `xyxy` boxes for finite numeric coordinates (no NaN/inf), raising a clear `ValueError` for non-finite or unsupported-dtype values instead of failing silently downstream ([#2503](https://github.com/roboflow/supervision/pull/2503)).
- `sv.KeyPoints.from_mediapipe` now loads MediaPipe hand landmarks, from both the Tasks `HandLandmarker` result and the legacy `Hands` solution, using the new `Skeleton.HAND` topology in `supervision.key_points.skeletons`. `class_id` is `0` for a left hand and `1` for a right hand, and the handedness score is stored in `key_points.data["handedness_score"]`. ([#2283](https://github.com/roboflow/supervision/pull/2283))
- `sv.ComparisonAnnotator` now builds its mask union from `CompactMask` crops in place instead of allocating a full `(N, H, W)` mask stack, and reduces dense masks with a single `np.any`, lowering memory use on large images. ([#2495](https://github.com/roboflow/supervision/pull/2495))
- `sv.Detections.from_vlm` now keeps `class_id` integer-typed when a `classes` filter removes every detection. The empty index array defaulted to `float64` for `sv.VLM.PALIGEMMA`, `sv.VLM.DEEPSEEK_VL_2` and `sv.VLM.GOOGLE_GEMINI_2_0`; `sv.VLM.QWEN_2_5_VL` and `sv.VLM.QWEN_3_VL` already pinned the dtype, and the rest now match them. Results with at least one surviving detection are unchanged. ([#2556](https://github.com/roboflow/supervision/pull/2556))
- `sv.Detections.from_ultralytics`, `sv.KeyPoints.from_ultralytics`, and `sv.Classifications.from_ultralytics` now accept NumPy-backed results, including `Results.numpy()`. Detection, segmentation, oriented boxes, tracking IDs, pose visibility, and classification retain the same values as tensor-backed results. ([#2710](https://github.com/roboflow/supervision/pull/2710))

### 0.30.9 <small>Oct 8, 2026</small>

- `sv.Classifications.get_top_k` now raises `ValueError` for a negative `k`. It was passed to NumPy slicing, so `get_top_k(-1)` silently returned all but the lowest-confidence classification. `k=0` and `k` larger than the number of classifications are unchanged. ([#2695](https://github.com/roboflow/supervision/pull/2695))
- `sv.InferenceSlicer` now probes past leading empty batches before choosing threaded or sequential execution. Batched callbacks producing oriented boxes keep the sequential fallback and warning even when the first batch has no detections, as in the single-slice path. ([#2685](https://github.com/roboflow/supervision/pull/2685))
- `sv.DetectionsSmoother` now ages cached track history on frames without `tracker_id`, as it already does on tracked empty frames. Expired boxes and confidence scores no longer affect a returning track. Short gaps still preserve smoothing; untracked detections keep the existing warning and unchanged return value. ([#2676](https://github.com/roboflow/supervision/pull/2676))
- `sv.BoxAnnotator`, `sv.CropAnnotator`, `sv.PercentageBarAnnotator` and `sv.draw_rectangle` now draw a border of `thickness` 2 or more identically with and without `opencv-python`. The NumPy fallback drew the border entirely inside the rectangle, because Pillow's `ImageDraw.rectangle(outline=..., width=...)` only grows inward, while OpenCV centers each edge's band on the edge and rounds the four joints with a filled disc. A default `sv.BoxAnnotator()` box with `thickness=2` around (20, 20)–(80, 60) was 1 pixel smaller per side and painted 392 pixels instead of 596. The border now extends `(thickness + 1) // 2` pixels outside the rectangle. Filled rectangles and `thickness=1` borders are unchanged, except zero-height rectangles (a horizontal line or single point), which no longer draw 1 or 2 extra pixels. `thickness` must now be an integer of at most 32767, as in OpenCV, and a very large `thickness` no longer allocates memory proportional to its square. ([#2675](https://github.com/roboflow/supervision/pull/2675))
- The NumPy `cv2.resize` fallback now maps pixels with `fx`/`fy` when `dsize` is not given, as OpenCV does, not with the ratio of the rounded output size. `sv.PixelateAnnotator` (`fx=1 / pixel_size`) could sample the wrong source pixels without OpenCV; for a 13×10 region with `pixel_size=7`, every value differed from OpenCV's. ([#2690](https://github.com/roboflow/supervision/pull/2690))
- The NumPy `cv2.approxPolyDP` fallback (used by `sv.approximate_polygon` and YOLO/COCO polygon export) now measures distance to the finite segment, as OpenCV 4.13+ does (older OpenCV keeps the infinite-line behaviour, so results differ by backend). Vertices beyond a segment endpoint near the infinite line through it are no longer dropped when their true distance exceeds `epsilon`. It also compares in OpenCV's division-free scaled form, so exact ties and `epsilon` boundaries resolve as in OpenCV. An open contour whose last point repeats its first takes a single seed pass as in OpenCV, and a `NaN`, infinite, or `1e30`-and-larger `epsilon` raises `ValueError` instead of hanging or overflowing. (#2673)
- `sv.get_video_frames_generator` now reads until the stream ends when no `end` is given, instead of stopping at OpenCV's `CAP_PROP_FRAME_COUNT`. OpenCV estimates that count from container metadata: a WebM without a duration (as browsers record) reports a huge negative count, so no frames were yielded and `end` always raised `Requested frames are outbound`; a variable frame rate MKV or WebM can report fewer frames than it holds, cutting the video short. `sv.process_video` without `max_frames` had the same problem and now also reads to the stream end; with `max_frames`, a positive but too low frame count still caps the frames processed. A positive frame count still rejects an `end` past it. Videos read without OpenCV were not affected. ([#2672](https://github.com/roboflow/supervision/pull/2672))
- `sv.KeyPoints.from_transformers` now returns an empty `KeyPoints` instead of raising `IndexError` when pose post-processing returns no instances for an image, so callers can handle frames with no detected people without stopping the pose pipeline. ([#2671](https://github.com/roboflow/supervision/pull/2671))
- `sv.DetectionDataset.from_coco`, `from_pascal_voc` and `from_createml` no longer build a box with `x_min` past `x_max`, completing the fix [#2663](https://github.com/roboflow/supervision/pull/2663) started for `from_yolo`. `coco` and `createml` name an extent, so a negative width or height is now rejected; `pascal_voc` names two corners, so a reversed pair is now ordered, as the LabelMe loader does. The three exporters measured the extent from raw corner values, so a reversed `Detections` was written as a file the loader refuses; each now orders the corners first and the COCO exporter writes the ordered origin. The exported box is the same rectangle; normal boxes are unchanged. [#2683](https://github.com/roboflow/supervision/pull/2683)

### 0.30.8 <small>Oct 6, 2026</small>

- `sv.Detections.from_vlm` with `sv.VLM.QWEN_2_5_VL` or `sv.VLM.QWEN_3_VL` now recovers complete detections from a response cut off before its closing `]`, such as inside the last box's `bbox_2d` array or right after a complete object. The parser cut the text at its last `]`, which in a cut-off response can sit before the last complete object's closing `}`, so that object was dropped: two complete detections returned one. Recovery now reads the text before that cut, then the cut text if that fails. A `}` inside the cut-off object's label can still drop the detection before it. (#2666)
- `sv.DetectionDataset.from_yolo` now raises a `ValueError` naming the malformed annotation line. A line with fewer than five tokens gave a class id but no box and failed with `operands could not be broadcast together with shapes (0,) (4,)`, or, when the file also held valid rows, a `class_id` shape error blaming the wrong column. With `is_obb=True`, a line that was not nine tokens failed with an array shape or length error. A non-numeric token is reported with the token and file name. ([#2665](https://github.com/roboflow/supervision/pull/2665))
- `sv.DetectionDataset.from_yolo` now rejects a label with a negative width or height, which built a box with `x_min` past `x_max`: `box_iou_batch` scored two boxes covering the identical region at `0.0`, `with_nms` stopped suppressing, and `Detections.area` went negative when only one extent was negative. The error names the annotation file. `sv.DetectionDataset.as_yolo` now orders the corners of a reversed `Detections` box before measuring width and height, so it no longer exports a file the loader refuses; the box describes the same rectangle and normal boxes are unchanged. ([#2663](https://github.com/roboflow/supervision/pull/2663))
- `sv.VideoSink` and `sv.process_video` now write video at OpenCV's quality when OpenCV is not installed. The PyAV fallback left the bit rate unset, so `mp4v`, the default codec, and `MJPG` came out at well under half the bit rate `cv2.VideoWriter` uses, at visibly lower quality. The fallback now sets the bit rate, rate tolerance, minimum quantizer and keyframe interval of OpenCV's FFmpeg writer for every codec except H.264, which already used libx264's CRF 23 default in both backends. Files grow with the bit rate, and `vp09` may encode more slowly into larger files; `codec="avc1"` keeps files small where an H.264 encoder is available. A frame rate of zero or less now leaves the fallback writer closed, so `sv.VideoSink` raises `RuntimeError` as with OpenCV; it used to write at PyAV's default frame rate. [#2661](https://github.com/roboflow/supervision/pull/2661)
- `sv.Detections.get_anchors_coordinates` now computes axis-aligned midpoint anchors without integer overflow. Signed and unsigned boxes whose corner sums exceeded their dtype could place the anchor outside the box, affecting annotators and zone tools. Direct-corner, oriented-box and mask-centroid anchors are unchanged. ([#2660](https://github.com/roboflow/supervision/pull/2660))
- `sv.LineZoneAnnotator(text_orient_to_line=True)` no longer raises `TypeError: _flip() got an unexpected keyword argument 'flipCode'` without OpenCV for lines drawn right to left. The NumPy `cv2.flip` fallback now uses OpenCV's parameter names `src` and `flipCode`, and accepts any positive or negative flip code instead of raising `ValueError` for codes other than `0`, `1` and `-1`. Behavior with OpenCV is unchanged. ([#2659](https://github.com/roboflow/supervision/pull/2659))
- `sv.DetectionDataset.from_yolo` now reads the box of Ultralytics pose labels, a box followed by the keypoint values that `kpt_shape` in `data.yaml` declares, instead of parsing the row as a polygon, which gave wrong boxes and unrequested masks. Keypoints are skipped, as in Ultralytics. A polygon row with that same number of values, with or without a trailing confidence, is also read as a box. A `kpt_shape` other than `[K, 2]` or `[K, 3]` now raises `ValueError`. ([#2655](https://github.com/roboflow/supervision/pull/2655))
- The Ultralytics, Inference and YOLO-NAS speed estimation examples now measure elapsed time from source-frame indices, as the RF-DETR example does. They divided the distance by the number of stored positions over the frame rate, which assumes a detection in every frame and counts N positions as N frame intervals instead of N - 1: a vehicle missed in one frame of three was reported about 44% too fast, and one detected in every frame about 4% too slow at 25 fps. Each position is now stored with its frame index, and speed is shown once the positions span at least half a second of source frames. The RF-DETR example is unchanged. ([#2654](https://github.com/roboflow/supervision/pull/2654))
- `examples/speed_estimation/rfdetr_example.py` raised `AttributeError` when building its `ViewTransformer`, with or without OpenCV, because the private `supervision._cv2` layer lacked `getPerspectiveTransform` and `perspectiveTransform`. `supervision._cv2` now provides both: OpenCV's when installed, NumPy fallbacks otherwise. The fallback `getPerspectiveTransform` solves OpenCV's eight-equation system in float64, so it agrees with OpenCV to within OpenCV's float32 rounding of the system's product terms, not bit for bit. It raises `ValueError` for invalid points and an exactly singular system, but does not detect near-singular ones, where OpenCV switches to an SVD null-space solution. The fallbacks cover only OpenCV's default 2-D usage: `getPerspectiveTransform` takes no `solveMethod`, and `perspectiveTransform` rejects 3-D points, affine `(2, 3)` matrices and bool matrices. The public `sv` API is unchanged. ([#2652](https://github.com/roboflow/supervision/pull/2652))
- `sv.metrics.MeanAveragePrecision(class_agnostic=True)` now treats detections without class IDs as the same class as labeled detections. A perfect match scored zero mAP when only one side supplied class IDs, such as SAM proposals against labeled ground truth. Unsigned class ID arrays no longer raise `OverflowError` with `class_agnostic=True` on NumPy 2. Class-aware scoring and the input detections are unchanged. ([#2650](https://github.com/roboflow/supervision/pull/2650))
- `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` now returns one detection per instance for `<REFERRING_EXPRESSION_SEGMENTATION>` and `<REGION_TO_SEGMENTATION>`. Florence-2 returns each instance as a list of polygons, one per connected region, and every polygon became its own detection, so an object split in two came back as two. An instance's polygons are now merged into one mask with one box around all of them. Single-polygon instances load as before. Polygons with fewer than three vertices are ignored, and an instance without a usable polygon is skipped instead of yielding an empty-mask detection or raising. ([#2648](https://github.com/roboflow/supervision/pull/2648))
- `sv.xyxy_to_mask` now returns an empty mask for an inclusive box entirely left of or above the image when its maximum coordinate is a negative fraction; converting that coordinate to `int` rounded toward zero and filled pixels along the image edge. ([#2646](https://github.com/roboflow/supervision/pull/2646))
- `sv.Detections.from_inference` now rounds polygon vertices to the nearest pixel before rasterising masks. Roboflow returns sub-pixel float vertices, and casting to `int` truncated them, moving each mask up and left by up to one pixel: a square with corners at 2.6 and 7.6 now fills rows and columns 3-8 instead of 2-7, as `from_coco`, `from_yolo`, `from_labelme` and `from_pascal_voc` load the same polygon. A NaN or infinite vertex raises `ValueError`, as in `from_coco`. RLE masks and box-only predictions are unchanged. [#2649](https://github.com/roboflow/supervision/pull/2649)
- `sv.LineZone.trigger` now ages tracker crossing history on nonempty frames whose detections lack `tracker_id`, as it already does on empty frames. After enough untracked frames to expire a track, reusing its ID on the other side of the line no longer creates a false crossing; a shorter gap still preserves the track's crossing state. ([#2644](https://github.com/roboflow/supervision/pull/2644))

### 0.30.7 <small>Oct 4, 2026</small>

- `sv.crop_image` now clips finite crop coordinates outside the 32-bit integer range to the image bounds before converting them to integers. Previously, the premature `int32` conversion could wrap an out-of-bounds box and return an empty crop for both NumPy and Pillow images. ([#2642](https://github.com/roboflow/supervision/pull/2642))
- `sv.Detections.from_transformers` now accepts the semantic segmentation output returned by Transformers processors with `return_segmentation_scores=True`. These outputs carry a `segmentation` class map and per-pixel `segmentation_scores`, but no `segments_info`; the adapter previously treated every dictionary with `segmentation` as an instance or panoptic result and raised `KeyError: 'segments_info'`. The class map now follows the same path as a bare semantic tensor, while per-pixel scores remain excluded from per-detection `confidence`. ([#2643](https://github.com/roboflow/supervision/pull/2643))
- `sv.DetectionDataset.as_labelme`, `as_yolo`, and `as_pascal_voc` now export annotations for in-memory grayscale images shaped `(height, width)` without failing on a missing channel dimension. Image dimensions and annotation coordinates are preserved, Pascal VOC records depth `1`, and the source pixels are unchanged. [#2641](https://github.com/roboflow/supervision/pull/2641)
- `sv.KeyPoints.with_nms` now preserves skeletons with zero joints, including those produced by boolean keypoint filtering, instead of raising a zero-size reduction error. All aligned fields and NMS validation requirements are preserved. [#2639](https://github.com/roboflow/supervision/pull/2639)
- `sv.metrics.MeanAveragePrecision` now matches `pycocotools` when a class's recall lands exactly on one of the 101 recall thresholds, which happens whenever a class's ground-truth count shares a factor with 100 (10, 20, 50, 100, ...). The evaluator ports `COCOeval` but computed the recall thresholds and the recall `tp / n` in float32, where `pycocotools` uses float64. Float32 rounds some thresholds, such as 0.7, to the other side of the float64 recall, so precision was sampled one detection earlier than in `pycocotools` and mAP came out higher: 10 targets found as seven hits, ten false positives and an eighth hit scored mAP@50 0.7470 instead of 0.7415, and random classes of 100 targets differed in 29 of 30 trials, by up to 0.007 mAP@50. The IoU and recall thresholds, the IoUs and the recall are now float64, as in `pycocotools`; box and mask IoUs (the latter now divided from pixel counts in float64) moved with the thresholds so an IoU equal to a threshold still matches at it. Scores whose recall never lands on a threshold are unchanged. (#2638)
- `sv.process_video` now raises instead of hanging forever when a processed frame cannot be written. Once `VideoSink.write_frame` raised, the unguarded writer thread died while the main loop kept filling the bounded `writer_buffer` queue until it blocked the call with no timeout. Without OpenCV, the PyAV writer raises for every frame that is not a `uint8` array of the source video's shape, so a callback that resizes or crops frames hung the call after `writer_buffer` frames. Writer shutdown now waits for queued frames and any active write before releasing `VideoSink`, then raises the first write error as `RuntimeError("Writer thread raised: ...")` from the original exception, like reader errors; the shutdown marker is queued even when the bounded queue is full. A callback returning `None` (for example, one that forgets to `return` the annotated frame) was taken by the writer as its end-of-stream marker and hung the call the same way with either backend; it now raises `TypeError` naming the frame. Callbacks that return a frame the writer accepts are unaffected. (#2636)
- `sv.DetectionDataset.as_yolo`, `as_pascal_voc`, `as_coco`, `as_createml` and `as_labelme` can now export into the folder the dataset's images were loaded from. The image copy step called `shutil.copyfile` onto the file itself and failed with `shutil.SameFileError` before any annotation was written, so a dataset could not be re-saved in place, for example a COCO dataset whose images and `_annotations.coco.json` share one folder, as in the `from_coco` example. An image that is already at its destination is now left where it is and the annotations are written, as `sv.ClassificationDataset.as_folder_structure` already does. Exports into another folder, and images held in memory, are unchanged. (#2637)
- `sv.DetectionDataset.as_labelme` now gives disconnected components of one mask a shared group ID. `sv.DetectionDataset.from_labelme` combines shapes with the same label and non-null group ID, including `0`, into one detection with a union mask and enclosing box. Ungrouped shapes and distinct labels or groups remain separate, preserving instance membership through a LabelMe round trip. [#2640](https://github.com/roboflow/supervision/pull/2640)

### 0.30.6 <small>Sep 29, 2026</small>

- `sv.VertexEllipseHaloAnnotator` now draws the whole halo of a key point whose covariance ellipse is not horizontal. The fade box was sized from the ellipse's semi-axes as if the major axis always ran along the image x axis, so a vertical or diagonal ellipse was clipped to a thin band — a 20 x 1 px ellipse at 90° drew 6 px tall instead of 39 px. The box now covers the rotated ellipse, matching `sv.VertexEllipseOutlineAnnotator` and `sv.VertexEllipseAreaAnnotator`. Horizontal ellipses are unchanged. ([#2634](https://github.com/roboflow/supervision/pull/2634))
- `sv.KeyPoints.from_ultralytics`, `.from_inference` and `.from_detectron2` now keep each object's detection score as `detection_confidence` instead of dropping it. Without it, `sv.KeyPoints.with_nms` raised `ValueError: KeyPoints detection_confidence must be given for NMS to be executed.`, and `as_detections()` reported the mean key point confidence instead of the model's score, unlike `sv.Detections.from_ultralytics` / `from_inference` on the same result. For Inference, a batch with any missing or null prediction `confidence` still loads `detection_confidence=None` for every row, falling back to the keypoint-mean. ([#2633](https://github.com/roboflow/supervision/pull/2633))
- `sv.DetectionDataset.as_yolo` and `.as_pascal_voc` now write a detection whose mask is empty or has no valid contour as its bounding box instead of silently omitting it. `from_coco` gives an all-zero mask to any annotation missing `segmentation` when a sibling has one, and to all annotations when `force_masks=True`, so a mixed polygon/box COCO dataset lost its box-only objects on export and a box-only dataset loaded with `force_masks=True` wrote empty label files. `as_labelme` already fell back to the box. Masks with valid contours remain polygons unless `min_image_area_percentage`/`max_image_area_percentage` filters them out; area-filtered contours remain omitted. ([#2631](https://github.com/roboflow/supervision/pull/2631))
- `sv.DetectionsSmoother` no longer raises `ValueError: Conflicting metadata` when a track first appears on a different frame than an earlier one while detections carry per-frame `metadata` (e.g. the `source_image` attached by RF-DETR/`inference` connectors); the documented RF-DETR + tracker + smoother pipeline crashed as soon as a second object entered the video. Smoothed tracks are now built on their current-frame detection: `metadata` reflects the current frame, and `class_id`/`data` fields like `class_name` follow it instead of lagging up to `length - 1` frames behind a class change. `xyxy`, `confidence`, and oriented-box corners are still averaged as before. ([#2628](https://github.com/roboflow/supervision/pull/2628))
- The published-docs tracking backfill now adds `utm.js` before `</body>` on legacy pages that predate `segment.js`. Pages with `segment.js` keep the existing placement; pages lacking both anchors remain counted as skipped. ([#2627](https://github.com/roboflow/supervision/pull/2627))
- `sv.DetectionDataset.from_yolo` now loads segmentation labels saved by Ultralytics with a trailing confidence or tracker id, instead of raising `ValueError` when the extra value is reshaped as a polygon coordinate. The extra value is ignored, as for box labels; polygon geometry and masks are unchanged. Coordinate-count parity is the only signal separating a trailing value from a coordinate, so a malformed odd-length polygon row with no extra field now loses its last value instead of raising. ([#2626](https://github.com/roboflow/supervision/pull/2626))
- `sv.IconAnnotator` now draws a palette icon carrying its own alpha channel (Pillow's `PA` mode, storable in TIFF) instead of raising `ValueError: could not broadcast input array from shape (16,16,2) into shape (16,16,3)`. The OpenCV-free fallback mapped only `P` mode to color and left `PA` as Pillow's raw two-channel (index, alpha) array, which nothing downstream could use; `sv.draw_image` rejected it with `ValueError: Image must have 3 or 4 channels.`. This is the file-reading counterpart of the `PA` fix in `sv.pillow_to_cv2` ([#2614](https://github.com/roboflow/supervision/pull/2614)), which converts an in-memory Pillow image. A palette image with alpha now expands to color like `cv2.imread`. Palettes without alpha, and every read with OpenCV installed, are unchanged. ([#2624](https://github.com/roboflow/supervision/pull/2624))
- `sv.LabelAnnotator` now sizes the label background to fit a label containing a blank line (e.g. `"car\n\n0.95"`). The background measured a blank line as zero pixels tall while the text still drew it at full line height, so with the default `text_scale` and `text_padding=10`, the last line of that example ran 3 px past its background instead of sitting ~10 px inside it — each further blank line added another 14 px of drift. The background now reserves the same height for a blank line that the text uses. Labels without blank lines are unchanged. ([#2632](https://github.com/roboflow/supervision/pull/2632))
- `sv.LineZone.trigger` now ignores detections whose `tracker_id` is negative — the value trackers such as `ByteTrackTracker` from the `trackers` package report for an unconfirmed track. These are neither counted nor given crossing state; their `crossed_in`/`crossed_out` entries are always `False`. Previously every unconfirmed detection keyed under the same shared id, so distinct unconfirmed objects crossing on opposite sides read as one track oscillating, silently inflating `in_count`/`out_count` with crossings no confirmed track ever made. Confirmed tracks are counted exactly as before. ([#2623](https://github.com/roboflow/supervision/pull/2623))
- `sv.polygon_to_mask` now accepts a list/tuple/array-like of `[x, y]` vertices, not just a NumPy array, and returns an all-zero mask for a polygon with fewer than `MIN_POLYGON_POINT_COUNT` (3) vertices instead of crashing: a list raised `AttributeError` on `.astype`, an empty polygon failed inside OpenCV `fillPoly`, and a 1- or 2-vertex polygon silently drew a stray pixel or line. A malformed polygon (wrong shape, non-numeric dtype, ragged nesting) now raises `ValueError` naming the problem. `sv.Detections.from_sam3` draws its 2-vertex fragments directly rather than through this function, so its behavior (`#2625` below) is unaffected. ([#2622](https://github.com/roboflow/supervision/pull/2622))
- `sv.Detections.from_sam3` no longer drops SAM 3's PVS-format contour fragments with fewer than 3 vertices. Single points are now preserved directly and 2-point edges are rasterized as lines, so both contribute to the mask and bounding box. Polygons with 3+ vertices are unaffected. ([#2625](https://github.com/roboflow/supervision/pull/2625))
- `sv.DetectionDataset.from_yolo` now loads label rows carrying a trailing confidence or tracker id (e.g. `1 0.5 0.5 0.2 0.4 0.87`), instead of raising `ValueError: cannot reshape array of size 5 into shape (2)`. Ultralytics `save_txt` writes this sixth column with `save_conf=True` or tracking enabled. The extra token is ignored; box, segmentation, and OBB lines are otherwise unchanged. (#2619)
- `sv.pillow_to_cv2` — and with it every annotator plus `sv.crop_image`, `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image`, `sv.tint_image`, `sv.grayscale_image`, and `sv.plot_image` — now converts every Pillow mode to the 8-bit array `cv2.imread` would produce. It used to pass raw mode bytes through: 1-bit came back as `0`/`1` instead of `0`/`255`, `I;16`/`I` wrapped modulo 256 so a bright depth map drew as noise, `LA`/`PA` crashed in `cvtColor` on a 2-channel array, and CMYK drew its ink channels as RGB. Alpha is now dropped as `cv2.imread` drops it, 1-bit becomes `0`/`255`, 16-bit keeps its high byte, and CMYK/YCbCr/HSV/padded-RGB convert through Pillow. RGB, RGBA, grayscale, and palette images are unchanged. `sv.tint_image` and `sv.grayscale_image` also accept a single-channel `(H, W)` array or grayscale `Image`, as `sv.letterbox_image` already did. ([#2614](https://github.com/roboflow/supervision/pull/2614))
- `sv.DetectionDataset.split`, `sv.ClassificationDataset.split`, and the `train_test_split` helper now raise `ValueError` for a ratio outside `[0, 1]`, including `NaN`/`±inf`. The ratio was never validated, so a finite out-of-range value looked like a successful split: for 10 images, `split_ratio=-0.2` returned 8/2 via negative slicing, and `1.2` — or an accidental percentage like `80` — returned 10/0 with no held-out data and no error. The check now runs before any shuffling, so an invalid ratio is rejected on an empty dataset too. `0` and `1` keep their existing meanings. ([#2611](https://github.com/roboflow/supervision/pull/2611))
- `sv.CSVSink` now writes UTF-8 on every platform, preserving non-English detection labels and custom fields on Windows systems using a legacy default encoding. ([#2615](https://github.com/roboflow/supervision/pull/2615))

### 0.30.5 <small>Sep 22, 2026</small>

- `sv.InferenceSlicer` no longer raises when slices disagree on `metadata` (e.g. a `source_image` NumPy array attached per slice by RF-DETR/`inference`-package connectors), which previously crashed the merge. A mismatched key is now dropped from the merged result with a `SupervisionWarnings` warning naming it; `source_image` is the exception, reattached as the full input image rather than a single slice's tile. Also fixes two `Detections.__eq__` bugs: metadata holding `NaN` in a float array now compares equal to itself, and comparing a list-valued value against an ndarray-valued one returns `False` instead of raising `ValueError`. ([#2596](https://github.com/roboflow/supervision/pull/2596))
- `sv.VideoInfo.from_video_path`, `sv.get_video_frames_generator` and `sv.process_video` now turn a rotated video upright when OpenCV is not installed, as they already do with OpenCV. Phones store portrait clips as landscape frames with the turn recorded in the container's display matrix; the OpenCV-free fallback ignored it, so a portrait video loaded sideways with width and height swapped — models ran on sideways frames and `sv.VideoSink` saved the output sideways. (#2601)
- `sv.ImageSink` and the dataset exports that encode in-memory images now write JPEG and WebP at OpenCV's default quality (JPEG 95, lossless WebP) when OpenCV is not installed, instead of Pillow's defaults (JPEG 75, lossy WebP). A `.jpg` previously came out with visibly stronger compression artifacts (a third of the size for one test frame), and a `.webp` no longer held the frame's exact pixels; a fallback-written `.webp` is now larger, since lossless output is larger than the old lossy default. The fallback's in-memory encoder also now accepts `.jpe` (as a JPEG alias), `.tif`, `.jp2` and `.pgm`, all previously rejected with `False, None` even though file writes already accepted them. (#2592)
- `sv.IconAnnotator` and `sv.draw_image` now draw CMYK JPEG and TIFF images in their real colors when OpenCV is not installed. The fallback returned the four ink channels — cyan, magenta, yellow, black — as if they were blue/green/red/alpha, so an icon drew in the wrong colors, and a CMYK image with no black ink didn't draw at all. (#2602)
- `sv.draw_image` now scales a 16-bit PNG down to 8 bits on load instead of blending it straight into the 8-bit scene, which saturated every nonzero channel to `255`: a dark gray logo drew white, and a red of `200` drew as `255`. Eight-bit images, and images passed as arrays, are unaffected. (#2603)
- `sv.metrics.MeanAverageRecall` now scores mAR@K from each image's K most confident predictions alone, instead of matching every prediction first and only then keeping the top K — the matcher pairs by highest IoU, not confidence, so a prediction ranked below K could steal a target from one ranked within it. One target with a top prediction at IoU `0.71` scored mAR@1 `0.5` alone but `0.0` once a second, lower-ranked prediction at IoU `1.0` was added; mAR@1/mAR@10 now equal the recall of each image's own top-1/top-10 predictions, as documented. (#2604)
- `sv.KeyPoints.as_detections` now leaves key points marked not visible out of the box it derives for each skeleton, as `sv.KeyPoints.with_nms` already does — a pose whose low-confidence joints were predicted outside the person (e.g. legs below the bottom of the frame) previously got a box reaching out to them. A skeleton with no visible key point is now dropped, as one with only missing key points already was. (#2605)
- `sv.IconAnnotator` now draws grayscale PNG icons instead of failing with `IndexError: tuple index out of range` — a grayscale PNG without alpha reads as a 2-D array, which the overlay (BGR/BGRA only) can't handle; PNG optimizers like `optipng`/`oxipng` convert all-gray RGB icons to grayscale, so this hit real assets. A 16-bit icon is now scaled to 8 bits on load instead of wrapping modulo 256 (a value of `60000` previously drew as `96`, near black); an icon that's neither 8-bit nor 16-bit now raises `ValueError` naming the file. (#2591)
- `sv.IconAnnotator` and `sv.draw_image` now keep the transparency of grayscale PNGs with alpha, RGB PNGs with a transparent color, and 1-bit PNGs, when OpenCV is not installed. The fallback returned Pillow's pixel layout instead of OpenCV's for `IMREAD_UNCHANGED`, so a grayscale-with-alpha icon failed with `ValueError: could not broadcast input array from shape (16,16,2) into shape (16,16,3)`, `sv.draw_image` failed with `ValueError: Image must have 3 or 4 channels.`, and a transparent-color RGB icon pasted with its transparent pixels drawn black. (#2588)
- `sv.plot_images_grid` now plots a single image in a `grid_size=(1, 1)` grid instead of failing with `AttributeError: 'Axes' object has no attribute 'flat'` — `plt.subplots` returns a lone `Axes` rather than an array for a 1x1 grid, which hit any code sizing the grid from the image count (e.g. `grid_size=(1, len(images))`) whenever there was only one image. (#2590)
- `sv.LineZone.trigger` no longer counts a spurious crossing in the opposite direction when a tracker flickers to the far side of the line for fewer than `minimum_crossing_threshold` frames. With `minimum_crossing_threshold=2`, the side sequence `A,A,A,B,A,A,A` previously counted a crossing *into* `A` — the side the object never left — so three separated flickers gave `in_count=3` instead of `0`. Crossings are now measured against the last side a tracker was confirmed on rather than the oldest history entry; sustained crossings and `minimum_crossing_threshold=1` (the default) are unchanged. [#2600](https://github.com/roboflow/supervision/pull/2600)

### 0.30.4 <small>Sep 17, 2026</small>

- `sv.DetectionDataset.from_coco` now rounds polygon vertices to the nearest pixel before rasterising masks, instead of truncating them to `int32`, as `from_yolo`/`from_labelme`/`from_pascal_voc` already do. Truncation shifted every mask up and to the left by up to a pixel — a polygon with corners at `2.6`/`7.6` covered pixels 2 to 7 from COCO but 3 to 8 from LabelMe, an IoU of 0.53 between the two masks. A non-finite vertex now raises `ValueError` naming the annotation id; integer vertices and RLE masks load as before. (#2587)
- `sv.TraceAnnotator.annotate` no longer raises `ValueError: Length of color lookup 3 does not match length of detections 2` when a `custom_color_lookup` is passed alongside pending (`tracker_id == -1`) tracks — the annotator skips those detections but still resolved colors against the full-length lookup, although the other annotators accept the same detections and lookup. The lookup is now filtered alongside the detections, so each confirmed track keeps its own color; frames without pending tracks, and calls without `custom_color_lookup`, are unchanged. (#2586)
- `sv.DetectionDataset.from_coco`/`from_labelme`/`from_createml`/`from_yolo` now read JSON/YAML as UTF-8, and `as_pascal_voc` writes XML as UTF-8, instead of the platform default (cp1252 on Windows). A COCO category or YOLO `data.yaml` name outside ASCII broke on Windows: `café` loaded as `cafÃ©`, `고양이` failed with `UnicodeDecodeError`, and `as_pascal_voc` either failed with `UnicodeEncodeError` or wrote a file `from_pascal_voc` rejected with `ParseError: not well-formed (invalid token)` — Linux/macOS, already UTF-8 by default, are unaffected. (#2585)
- `sv.ClassificationDataset.as_folder_structure` now copies source image files unchanged instead of round-tripping them through `cv2.imread`/`cv2.imwrite`, which dropped alpha channels, downcast 16-bit PNGs to 8-bit, and recompressed JPEGs on every export — matching `sv.DetectionDataset`'s exports (`as_yolo`/`as_pascal_voc`/`as_coco`), which already copied — exporting into the folder the dataset was loaded from previously rewrote its own images the same lossy way. Images held in memory are still encoded with `cv2.imwrite`. (#2584)
- `sv.get_video_frames_generator` no longer reads `start` frames past `end` when `iterative_seek=True` — it counted `start` down to zero, then measured `end` from that zero instead of from `start` (`start=2, end=5` yielded frames 2 to 6 instead of 2 to 4; `start=4, end=6` yielded frames 4 to 9 instead of 4 to 6). A separate counter now keeps both seek modes aligned; `start=0` and non-iterative calls are unchanged. (#2583)
- `sv.DetectionDataset.from_labelme` now finds images for LabelMe files saved on Windows when loading on Linux or macOS. `imagePath` is written with `\`, but the loader took only `Path(...).name`, which doesn't split on `\` on POSIX — the whole value became the filename and reading failed with `ValueError: Could not read image from path`. The filename is now taken with either separator on every system, as LabelMe itself does when reading its own files; forward-slash paths, and every file on Windows, are unchanged. (#2581)
- `sv.DetectionDataset.from_yolo` now loads label files whose class ids are written as decimals (e.g. `1.0 0.5 0.5 0.2 0.4`), which previously aborted the whole load with `ValueError: invalid literal for int()` — `np.savetxt` writes floats by default and Ultralytics tolerates them. Whole numbers load in any notation now; fractional, non-finite, or non-numeric ids still raise, naming the offending id. (#2580)
- `sv.DetectionDataset.from_yolo`/`as_coco` now size EXIF-oriented images the way `cv2.imread` loads them (swapping width/height for orientations 5 to 8), instead of reading the un-rotated file-header size via Pillow — quarter-turned photos previously scaled boxes/polygons by the swapped dimensions and produced mismatched mask shapes. The OpenCV-free fallback backend's `imread`/`imdecode` now apply EXIF orientation too, matching OpenCV's behavior for every read except `IMREAD_UNCHANGED` — previously the same file loaded with a different shape depending on whether `opencv-python` was installed. (#2577)
- `sv.Detections.from_transformers` now loads Transformers v5 `return_binary_maps=True` instance results (a `(num_instances, H, W)` stack), which the v5 path previously compared against each segment's `id` as if it were an id-map, producing a 4-D array that `mask_to_xyxy` rejected with `ValueError: too many values to unpack (expected 3)`. Each segment now indexes the stack at its own `id`, keeping full masks for overlapping instances; segment-id-map results are unchanged. (#2576)
- `sv.KeyPoints.from_inference` now places each key point at the slot given by its `class_id` (skeleton index) instead of appending in received order. Inference drops key points below `keypoint_confidence` and multi-skeleton models report different counts per object, so stacking as received either raised `ValueError: ... inhomogeneous shape` or silently slid later key points into earlier slots, joining the wrong joints. Omitted slots stay `(0, 0)` at zero confidence, already skipped by the key point annotators and `as_detections`; a result with every key point omitted now loads with zero key points instead of failing validation. (#2575)
- `sv.DetectionDataset.from_pascal_voc` no longer fails on annotations with decimal coordinates (e.g. `<xmin>48.5</xmin>`), which aborted the whole load with `ValueError: invalid literal for int()` — Datumaro, which CVAT uses for its exports, writes VOC this way. Box coordinates are now read as floats and keep their precision; polygon vertices are rounded after the 1-index offset, as the YOLO and LabelMe loaders already do; non-finite values are still rejected. (#2568)
- `sv.Detections.from_transformers` no longer crashes on a Transformers v4 panoptic result with no segments — `post_process_panoptic`'s empty `segments_info` produced a `(0,)` mask array instead of `(0, H, W)`, and `mask_to_xyxy` raised `ValueError: not enough values to unpack (expected 3, got 1)`. The path now builds a `(0, H, W)` mask stack and an integer `class_id`, matching the v5 paths, and yields empty `Detections`. (#2571)
- `sv.KeyPoints.from_ultralytics` no longer crashes on pose models whose key points carry no visibility score (`kpt_shape=[K,2]`, where `Results.keypoints.conf` is `None`) — the connector called `.cpu()` on it unconditionally, raising `AttributeError: 'NoneType' object has no attribute 'cpu'` on every non-empty frame. Such results now load with `keypoint_confidence=None`; models that do report visibility are unaffected. (#2570)
- `sv.DetectionDataset.from_pascal_voc` no longer skips `.bmp`, `.tif`, `.tiff`, and `.webp` images without a warning — the loader only listed `.jpg`/`.jpeg`/`.png`, even though `from_yolo`/`from_folder_structure` load those formats and `as_pascal_voc` writes annotations for them, so a dataset exported to Pascal VOC and read back came back smaller than it went out. It now accepts the same extensions as `sv.ClassificationDataset.from_folder_structure`. (#2569)

### 0.30.3 <small>Sep 14, 2026</small>

- `sv.Detections.from_ultralytics` now assigns the placeholder class ID `0` to every mask in a masks-only result. Previously the placeholder IDs were sequential (`0`, `1`, `2`, ...) despite every mask belonging to the same image. Results that carry boxes keep their real class IDs and are unaffected ([#2566](https://github.com/roboflow/supervision/pull/2566)).
- `sv.pad_boxes` now computes integer-coordinate padding without overflow or unsigned casting errors. Integer inputs are promoted to `int64`, with a `float64` fallback only when padded coordinates exceed its range; floating-point inputs retain their dtype. Padding can extend boxes below zero or above the input dtype's maximum without wrapping their coordinates, while ordinary integer boxes remain compatible with annotation renderers ([#2565](https://github.com/roboflow/supervision/pull/2565)).
- `sv.scale_image` and `sv.resize_image(keep_aspect_ratio=True)` no longer derive a zero-sized target. Both truncate the computed output size with `int()`, so a small enough factor, or an aspect ratio too extreme for the target box, rounded an axis down to `0` and `cv2.resize` failed with `error: (-215:Assertion failed) inv_scale_x > 0`, an assertion that names nothing the caller passed. Each axis now keeps at least one pixel. This also fixes two callers: `sv.letterbox_image` could not fill the resolution it was asked for (a `1200 x 8` strip into `(100, 100)`), and `sv.CropAnnotator` with a `scale_factor` below `1` aborted the whole frame as soon as one detection box was a few pixels across. Sizes that did not round to zero are unchanged (#2564).
- `sv.KeyPoints.with_nms` no longer stops suppressing as soon as a key point is not finite. The box fed to NMS is derived from the key points a skeleton considers valid, but the validity test was `xy == 0` alone, and `NaN` is not `0`: an undetected joint, which pose estimators report as `NaN` rather than dropping, stayed in the box, `np.min`/`np.max` propagated it into all four corners, and every IoU against that all-`NaN` box was `False`. The duplicate skeleton survived and the caller got two poses drawn on top of each other, with no error to trace it to. Non-finite coordinates are now excluded, matching `sv.KeyPoints.as_detections` and the key point annotators. A skeleton the filter empties (every key point zero, non-finite, or marked invisible) now carries a zero-area box instead of the `±inf` fill sentinels, and still passes through untouched (#2563).
- `sv.tint_image` no longer tints the image it was given. It blended into its `image` argument via OpenCV's `dst`, so a NumPy input came back tinted for the caller too and `np.hstack([frame, sv.tint_image(frame, ...)])` produced two tinted halves. A Pillow input was already unaffected, because the ndarray conversion shielded it, so the same call had different aliasing depending on the input type. The blend now writes to its own buffer for both, matching `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image` and `sv.grayscale_image` (#2562).
- `sv.LineZone` no longer consumes the `triggering_anchors` iterable during validation. The parameter is typed `Iterable[Position]`, but the emptiness check ran `list()` over the caller's object and stored the original, so a generator or `map` (the natural way to build anchors from a config file) was left exhausted and the first `trigger()` call raised `ValueError: operands could not be broadcast together with shapes (0,) (2,)`. The anchors are now materialized once, matching `sv.PolygonZone`. `LineZone.triggering_anchors` is therefore always a fresh `list`, distinct from the caller's object: mutating the caller's list after construction no longer affects the zone, and the default's observable type is `list`, not `tuple` (#2561).
- The key point annotators — `sv.VertexAnnotator`, `sv.EdgeAnnotator`, `sv.VertexLabelAnnotator` and the `sv.VertexEllipse*Annotator` family — now skip key points whose coordinates are not finite instead of raising `ValueError: cannot convert float NaN to integer`. Pose estimators commonly report an undetected or occluded key point as `NaN` rather than dropping it, so one missing joint aborted the whole frame. This matches `sv.KeyPoints.as_detections`, which already treats non-finite coordinates as missing, and every other key point in the skeleton is still drawn. For 3-component key points (`xy` shape `(N, K, 3)`) the check covers the full row, so a key point with a finite, drawable `(x, y)` but a non-finite third component is skipped too, for parity with `as_detections` (#2560).
- `sv.ClassificationDataset.as_folder_structure` now rejects images that would overwrite the same class-relative filename before writing any files. Identical basenames in different class directories remain supported ([#2551](https://github.com/roboflow/supervision/pull/2551)).
- `sv.filter_polygons_by_area` and `sv.approximate_polygon` now preserve local geometry for large-origin integer and `float64` polygons instead of losing coordinate deltas during OpenCV conversion ([#2542](https://github.com/roboflow/supervision/pull/2542)).
- `sv.process_video` no longer hangs forever when `max_frames` is larger than the number of frames in the video. The reader thread used to fail on the out-of-range `end` before enqueuing its sentinel, leaving the main loop blocked on the read queue. `max_frames` is now capped at the video length so the whole video is processed, and any error raised inside the reader thread is surfaced as `RuntimeError("Reader thread raised: ...")` from the original exception instead of stalling the call ([#2545](https://github.com/roboflow/supervision/issues/2545)).
- `sv.PolygonZone` now rejects a polygon with fewer than three vertices, or one that is not of shape `(N, 2)`, instead of building a zone that can never trigger. One or two vertices enclose no area, so the zone mask came out as a single pixel or a bare line and every detection tested against it read as outside — indistinguishable from a correctly configured zone that simply saw nothing. Zero vertices raised `zero-size array to reduction operation maximum` from NumPy rather than naming the problem. The three-vertex minimum matches `MIN_POLYGON_POINT_COUNT`, which `sv.mask_to_polygons` already enforces when producing polygons ([#2554](https://github.com/roboflow/supervision/pull/2554)).
- `sv.Detections.from_vlm` now orders each parsed box's corners, so a model that emits a corner pair backwards no longer produces an `xyxy` row with `x_min > x_max`. Every VLM parser passed such a row straight through, and nothing downstream caught it: `sv.box_iou_batch` clamps intersection widths at zero, so the box scored an IoU of `0.0` against itself — surviving NMS as a duplicate and counting as a total miss in mAP — while `sv.Detections.box_area` reported a plausible positive value, because negating both sides leaves their product positive. Correctly ordered boxes, their dtypes included, are unchanged ([#2554](https://github.com/roboflow/supervision/pull/2554)).
- `sv.TraceAnnotator.annotate` no longer raises `ValueError: The `tracker_id` field is missing` for a frame with no detections. An empty `sv.Detections` carries no `tracker_id`, so the documented per-frame annotate loop crashed on the first empty frame for every tracker except `sv.ByteTrack`, which works around it by returning an empty `tracker_id` array. Such a frame now draws nothing and still advances `sv.Trace`'s frame counter, keeping `trace_length` a window over elapsed frames: pruning fires on the next frame that carries detections, and only once the frames stored in the trace outnumber `trace_length`, so a track that had filled the window before a long gap starts a fresh trail instead of being joined to its pre-gap one. Detections that contain boxes but no `tracker_id` still raise, as before ([#2539](https://github.com/roboflow/supervision/pull/2539)).
- `sv.CSVSink` no longer lets a batch with no detections fix the CSV header. Appending an empty `sv.Detections` — the normal result for a frame in which nothing was detected — wrote a header without the `data` and `custom_data` columns, and every later row was then silently truncated to that schema, dropping fields such as `class_name` for the whole file. Empty batches now write nothing and leave the header to the first batch that actually carries detections; a run in which every batch is empty still writes the header alone, and the spurious "Field names do not match the header" warning those batches logged is gone ([#2539](https://github.com/roboflow/supervision/pull/2539)).
- `sv.scale_boxes` now calculates box centers and scaled dimensions using overflow-safe arithmetic, preventing integer overflow and coordinate wrap-around for integer-coordinate bounding boxes (e.g. large `int32` or `uint16` coordinates) ([#2540](https://github.com/roboflow/supervision/issues/2540)).
- `sv.scale_boxes` now preserves exact integer intermediates until its final float64 conversion for 64-bit coordinates beyond `2**53`, preventing scaled-corner rounding errors while retaining a vectorized fast path for exactly representable integer coordinates ([#2541](https://github.com/roboflow/supervision/pull/2541)).

### 0.30.2 <small>Sep 3, 2026</small>

- `sv.xcycwh_to_xyxy` no longer truncates coordinates for integer input arrays. Half of an odd width or height is fractional, and the previous implementation wrote those values into a copy of the integer input, silently rounding them; the converted boxes keep half-pixel corners when the calculation is exact in `float64`. It can represent half-pixel coordinates below `2**52` in magnitude and whole-pixel coordinates up to `2**53`.
- `sv.denormalize_boxes` no longer truncates coordinates for integer input arrays. Scaling now multiplies by a floating-point factor so integer normalized coordinates (for example VLM boxes quantized to `0..1000`) map to exact absolute pixel values instead of being silently rounded down.
- `sv.Detections.box_area` (and therefore `sv.Detections.area` for axis-aligned boxes) now computes integer-coordinate box areas in `float64`, preventing integer overflow for large boxes (e.g. an `int32` `50000 x 50000` box previously wrapped to a negative area).
- `sv.InferenceSlicer` now merges slice results in source order when `thread_workers > 1`, restoring the ordering guarantee its docstring documents. Results were previously collected in thread-completion order, so the row order of the returned `Detections` — and, for tied confidences, which overlapping box survived `with_nms`/`with_nmm` — varied between runs on identical input. Both the per-slice and `batch_size > 1` paths are affected ([#2517](https://github.com/roboflow/supervision/pull/2517)).

### 0.30.1 <small>Aug 24, 2026</small>

- RF-DETR example scripts (`rfdetr_example.py`) added to the `count_people_in_zone`, `heatmap_and_track`, `speed_estimation`, `tracking`, and `traffic_analysis` bundled examples ([#2497](https://github.com/roboflow/supervision/pull/2497)).
- `sv.box_iou` now raises `TypeError` for complex-valued box coordinates instead of silently discarding the imaginary part ([#2485](https://github.com/roboflow/supervision/pull/2485)).
- Performance: `DetectionsSmoother.update_with_detections` now checks active tracker IDs via set membership instead of scanning per tracked object ([#2496](https://github.com/roboflow/supervision/pull/2496)). No output changes.
- RF-DETR speed estimation now measures elapsed source-frame intervals, including gaps when tracked detections are temporarily missed.
- `sv.get_polygon_center` now calculates polygon centroids in translated `float64` coordinates, preventing integer overflow and precision loss for realistic-magnitude large-coordinate polygons.
- `sv.Detections.area` and `sv.oriented_box_iou_batch` now translate oriented-box coordinates to local origins before floating-point area/intersection math, preserving differences representable by the input dtype and preventing self-IoU collapse for large-coordinate inputs (e.g. geospatial or stitched frames).
- `sv.Detections.with_nmm` now translates oriented-box corners to a local origin with exact integer arithmetic before merging, preventing unsigned-integer wrap-around (e.g. `uint16`/`uint64` coordinates) from corrupting both the merged extent and the winner's orientation angle.
- `DetectionsSmoother` now keeps oriented-box corners aligned with smoothed `xyxy` geometry, including rotated tracks and mixed metadata windows.
- `sv.box_iou` now calculates overlap in `float64`, preventing `int32` area overflow for large boxes. For realistic coordinate magnitudes (below 2^53), its scalar result now matches `sv.box_iou_batch`; `box_iou_batch` still casts to `float64` before subtracting, so the two can diverge above that threshold.
- `sv.list_files_with_extensions` no longer includes directories when listing all files without an extension filter.
- `sv.pillow_to_cv2` now accepts RGBA images when the cv2-free fallback backend is active, matching OpenCV by dropping alpha and returning BGR channels.
- `import supervision` no longer loads PyAV's native libraries when the OpenCV backend is selected. PyAV is now imported lazily on first use by the PyAV-backed video/audio fallback, preventing a duplicate `libavdevice` warning (and possible crash) on macOS when both `av` and `opencv-python` are installed.

### 0.30.0 <small>Aug 4, 2026</small>

!!! failure "Python 3.9 Support Terminated"

    With the upcoming `supervision-0.30.0` release, we are terminating official support for Python 3.9, which reached end-of-life in October 2025. The minimum supported Python version is now **3.10**.

    Users on Python 3.9 should upgrade their environment before updating supervision.

- `sv.load_image_from_url` — load an image from an HTTP(S) URL as an OpenCV image, with optional on-disk caching under the shared supervision cache directory (`{tmpdir}/supervision/image-url/` by default, configurable via `cache_dir`) ([#2372](https://github.com/roboflow/supervision/pull/2372))

- `sv.VLM.GOOGLE_GEMINI_3_5` — `sv.Detections.from_vlm` now parses Google Gemini 3.5 output (detection and segmentation), reusing the Gemini 2.5 JSON format (`box_2d` + `label`, optional `mask`/`confidence`).

- `sv.get_video_frames_generator` now accepts `prefetch: int = 0` ([#2273](https://github.com/roboflow/supervision/pull/2273)). When `> 0`, frames are decoded on a background daemon thread and buffered in a bounded queue, overlapping I/O with consumer processing. Default `0` preserves the existing synchronous behaviour.

- **cv2-free fallback** — a private `_cv2` backend (NumPy and Pillow, PyAV for video) reimplements the OpenCV operations supervision needs, so the library now runs on `opencv-python-headless` or without any OpenCV wheel installed. OpenCV remains the primary backend when available; see **Changed** below for the new `av>=14.2` dependency this introduces.

    - Backend facade and dispatch mechanism between OpenCV and the fallback ([#2430](https://github.com/roboflow/supervision/pull/2430))
    - Image fallback — borders, resize, BGR↔gray conversion, and distance transform match OpenCV's fixed-point and half-pixel bilinear arithmetic exactly ([#2431](https://github.com/roboflow/supervision/pull/2431))
    - Geometry fallback — `approxPolyDP` follows OpenCV's stack traversal and closed-contour anchor selection; connected-component statistics are vectorized ([#2432](https://github.com/roboflow/supervision/pull/2432))
    - Drawing fallback — `copyMakeBorder` fills only channel 0 for a scalar border value, matching `Scalar(v)` semantics; `addWeighted` raises `ValueError` for a non-default `dtype` ([#2433](https://github.com/roboflow/supervision/pull/2433))
    - Text fallback — Hershey stroke fonts ([#2435](https://github.com/roboflow/supervision/pull/2435)), later replaced by Pillow and the bundled DejaVu Sans face, dropping the 143 KB glyph table ([#2440](https://github.com/roboflow/supervision/pull/2440)); `getTextSize` height/baseline padding is derived from the same `stroke_width` `putText` renders with ([#2441](https://github.com/roboflow/supervision/pull/2441))
    - Video fallback — file capture, writing, frame seeking, metadata, and `process_video(preserve_audio=True)` audio remuxing via PyAV's stream-template API ([#2438](https://github.com/roboflow/supervision/pull/2438))
    - Final fallback integration; removed unused raw `distanceTransform`, `getRotationMatrix2D`, and `warpAffine` compatibility symbols now that their only consumers use the smaller domain operations above ([#2439](https://github.com/roboflow/supervision/pull/2439))

- Added: [`sv.ImageWindow`](utils/image_window.md/#supervision.image.window.ImageWindow) — tkinter + Pillow desktop window that replaces `cv2.imshow` / `cv2.waitKey`, usable regardless of which OpenCV wheel (or none) is installed. Key differences from cv2:

    - `wait_key()` returns a tkinter keysym `str` (e.g. `"q"`, `"Escape"`) or `None`, not an `int` — update `key == ord("q")` to `key == "q"`.
    - Mouse callback signature is `(x: int, y: int, event_type: str)` where `event_type` is `"down"`, `"up"`, or `"move"` — incompatible with cv2's `(event, x, y, flags, param)`.
    - Only left-button events are captured; scroll, right-button, and modifier flags have no equivalent.
    - Requires `python3-tk` (not pip-installable): `sudo apt-get install python3-tk` on Debian/Ubuntu, `brew install tcl-tk` on macOS with Homebrew/pyenv.

- `KeyPoints.merge` — combine a list of `KeyPoints` objects into one, mirroring `Detections.merge`. Empty inputs are ignored; all non-empty inputs must share the same number of keypoints per skeleton. Completes the merge-then-suppress workflow introduced by `KeyPoints.with_nms` ([#2412](https://github.com/roboflow/supervision/pull/2412))

- `BaseAnnotator.requires_mask` — class-level `bool` flag on all annotators; `True` for `MaskAnnotator`, `PolygonAnnotator`, and `HaloAnnotator`; `False` for all others. Integrations can inspect this before materializing expensive mask payloads ([#2370](https://github.com/roboflow/supervision/pull/2370))

- `CompactMask.from_coco_rle` — efficient COCO RLE ingestion into crop-scoped compact mask format without materializing dense `(N, H, W)` arrays ([#2367](https://github.com/roboflow/supervision/pull/2367))

- `Detections.from_inference(compact_masks=True)` — opt-in compact mask representation for Roboflow/Inference segmentation results; masks are cropped to detector bounding boxes ([#2367](https://github.com/roboflow/supervision/pull/2367))

- `CompactMask.image_shape` — new public property returning `(H, W)` of the full image the mask is scoped to ([#2383](https://github.com/roboflow/supervision/pull/2383))

- `sv.mask_to_roi` — explicit exclusive mask-bound helper for NumPy slicing and crop extraction. `sv.mask_to_xyxy` stays inclusive for compatibility with CompactMask and current box-based adapters, so the coordinate-convention migration path is now explicit instead of implicit ([#2416](https://github.com/roboflow/supervision/pull/2416)).

- `sv.HeatMapAnnotator` now exposes a `reset()` method to clear accumulated heat, so a single annotator instance can be reused across independent streams without carrying over heat from a previous stream. `sv.TraceAnnotator` and `sv.DetectionsSmoother` gain the same `reset()` method for interface consistency, clearing their accumulated per-track history ([#2418](https://github.com/roboflow/supervision/pull/2418)).

- **Soft-NMS**: `sv.box_soft_non_max_suppression`, `sv.mask_soft_non_max_suppression`, and `sv.Detections.with_soft_nms(sigma, class_agnostic, score_threshold)` decay the confidence of overlapping detections instead of discarding them outright ([#1624](https://github.com/roboflow/supervision/pull/1624)).

- `sv.PolygonZone(require_all_anchors: bool = True)` — toggle between requiring every configured anchor point inside the zone (previous, default behavior) and counting a detection as soon as any anchor point is inside ([#2272](https://github.com/roboflow/supervision/pull/2272)).

- `sv.InferenceSlicer(batch_size=...)` — batches multiple image slices into a single callback invocation instead of one call per slice; `batch_size=1` preserves the existing single-image callback contract ([#1239](https://github.com/roboflow/supervision/pull/1239)).

- `sv.ConfusionMatrix.benchmark(save_directory_path=...)` — optionally export an adaptive TP/FP/FN validation mosaic for each evaluated image ([#2271](https://github.com/roboflow/supervision/pull/2271)).

- `sv.WindowedRasterDataset` — public class backing `sv.InferenceSlicer`'s windowed rasterio reads for tiled GeoTIFF inference ([#2281](https://github.com/roboflow/supervision/pull/2281)).

- `AREA_DATA_FIELD` config constant (`"area"`) for storing per-detection area metadata in `detections.data` ([#2428](https://github.com/roboflow/supervision/pull/2428)).

- `sv.denormalize_boxes` and `sv.xyxyxyxy_to_xyxy` are now exported from the top-level `supervision` namespace (previously importable only from their submodules).

- Added [#2299](https://github.com/roboflow/supervision/pull/2299): [`DetectionDataset.from_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_labelme) and [`DetectionDataset.as_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_labelme) for loading and exporting [LabelMe](https://github.com/wkentaro/labelme) per-image JSON annotations, following the existing COCO/YOLO/VOC convention. `rectangle` shapes load as boxes and `polygon` shapes as masks; unsupported shape types are skipped with a warning. The mask round-trip is a polygon approximation, not bit-exact.

- Added [#2284](https://github.com/roboflow/supervision/pull/2284): [`DetectionDataset.from_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_createml) and [`DetectionDataset.as_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_createml) add load and export support for the CreateML object-detection JSON format, alongside the existing COCO, YOLO, and Pascal VOC formats.

- **Breaking**: `sv.JSONSink` now emits native JSON types for numeric and boolean data fields instead of stringified values. Fields previously serialized as `"True"`/`"False"`, `"1"`/`"0.85"`, or `"400.0"` are now `true`/`false`, `1`/`0.85`, `400.0`. Downstream consumers that compare field values as strings (e.g. `row["score"] == "1"`) or use strict string-typed schema validators must be updated. `sv.CSVSink` remains textual, but its custom-data slicing now matches `sv.JSONSink`: NumPy arrays, lists, and tuples are sliced per row only when their length matches the detection count; mismatched-length values are broadcast unchanged ([#2400](https://github.com/roboflow/supervision/pull/2400)).

- **Breaking**: `sv.mask_non_max_merge` now computes exact mask overlap at the original mask resolution and ignores the deprecated `mask_dimension` parameter. Code that relied on downscaled mask overlap should recalibrate thresholds. Passing `overlap_metric` or `mask_dimension` positionally is deprecated in `0.30.0` and removed in `0.33.0`: the values are still honored (a positional `overlap_metric` still takes effect) but a `DeprecationWarning` is now emitted — pass both by keyword to silence it. More than five positional arguments raises `TypeError` ([#2400](https://github.com/roboflow/supervision/pull/2400)).

- **Breaking**: Supervision no longer installs an OpenCV distribution or provides an OpenCV extra. The default install uses the included fallback media backend; an existing compatible `cv2` remains the preferred backend automatically. If your application needs OpenCV-specific behavior, install exactly one wheel family selected for that application (for example `opencv-python-headless` or `opencv-python`), then restart the process. See the [OpenCV migration guide](how_to/opencv_migration.md).

- **Breaking**: Performance [#2383](https://github.com/roboflow/supervision/pull/2383): `sv.Detections.merge()` on mixed dense `ndarray` + `CompactMask` inputs now returns a `CompactMask` instead of a dense `ndarray`. Previously (0.29.0/0.29.1) the mixed path fell back to `np.vstack`, allocating a full `(N, H, W)` array; the new path converts dense inputs to `CompactMask` without materialising the full stack (~2 500× less peak memory, ~13× faster on 1080p / 40 detections). Code that checks `isinstance(merged.mask, np.ndarray)` or calls bare ndarray methods (`.astype`, `.reshape`, `.ravel`) on a mixed-merge result will need to be updated. The all-dense path is unchanged and still returns `ndarray`. **This only affects code that explicitly merges a `CompactMask`-carrying `Detections` object with a dense-mask one via `sv.Detections.merge(...)` yourself** — `InferenceSlicer`, `DetectionsSmoother`, and `with_nms`/`with_nmm` always merge type-homogeneous lists internally and are unaffected.

- `DetectionDataset` and `ClassificationDataset` equality now compare the ordered `classes` lists directly instead of treating class labels as an unordered set. This keeps equality aligned with `class_id` indexing semantics, where class position is part of the dataset contract ([#2388](https://github.com/roboflow/supervision/pull/2388), [#2408](https://github.com/roboflow/supervision/pull/2408)).

- Performance: mask pixel counts now use `count_nonzero` ([#2361](https://github.com/roboflow/supervision/pull/2361)), `box_iou_batch_with_jaccard` is vectorized ([#2359](https://github.com/roboflow/supervision/pull/2359)), mask-annotation ROI blending is faster ([#2368](https://github.com/roboflow/supervision/pull/2368)), the polygon annotator's square label background skips unnecessary corner circles ([#2346](https://github.com/roboflow/supervision/pull/2346)), and compact-mask materialization is avoided inside the polygon annotator ([#2369](https://github.com/roboflow/supervision/pull/2369)). No output changes.

- Changed: delayed `sv.ByteTrack`, `supervision.keypoint`, `normalized_xyxy` for `sv.denormalize_boxes`, and `supervision.dataset.utils` RLE compatibility removals from `supervision-0.30.0` to `supervision-0.31.0` so the deprecated APIs keep a full transition window ([#2415](https://github.com/roboflow/supervision/pull/2415)).

- `supervision` now requires `av>=14.2` as a mandatory install-time dependency for the PyAV cv2-free video fallback introduced during the OpenCV-optional transition ([#2438](https://github.com/roboflow/supervision/pull/2438)). This doesn't change any public API — code that used supervision correctly before still behaves the same — but environments that pin exact dependency sets or vendor dependencies need to account for the new `av` requirement.

- Fixed [#2467](https://github.com/roboflow/supervision/issues/2467) via [#2468](https://github.com/roboflow/supervision/pull/2468): `sv.Recall` now tracks classes that appear only in predictions, matching `sv.Precision` and `sv.F1Score` after [#2331](https://github.com/roboflow/supervision/pull/2331) and matching sklearn, which infers labels from the union of `y_true` and `y_pred`. `matched_classes` and `recall_per_class` are now aligned across the three metrics, including for samples that have predictions but no targets (background images), so per-class results can be compared row for row. `matched_classes` and `recall_per_class` gain a row for each prediction-only class under every averaging method; only the scalar `MACRO` recall changes value, since such a class now contributes `0.0`, while the scalar `MICRO` and `WEIGHTED` aggregates are unaffected. Users relying on previous scores should re-evaluate after upgrading; no API change is required.

- `DetectionDataset.from_pascal_voc` no longer raises `ValueError` on background images. An annotation file with no `object` elements produced an empty `class_id` array of dtype `float64`, which failed `DetectionDataset` validation, so any Pascal VOC dataset containing an unannotated image could not be loaded ([#2463](https://github.com/roboflow/supervision/pull/2463)).

- `DetectionDataset.from_pascal_voc` with `force_masks=True` no longer raises `ValueError` on background images. An annotation file with no `object` elements produced an empty mask of shape `(0,)` instead of the required `(0, H, W)`, which failed `Detections` validation ([#2469](https://github.com/roboflow/supervision/pull/2469)).

- Reopening an existing `sv.CSVSink` or `sv.JSONSink` now starts a fresh output session: CSV files receive a new header and field schema, while JSON files no longer retain rows from the previous session ([#2459](https://github.com/roboflow/supervision/pull/2459)).

- Supervision now emits a `UserWarning` at import time when OpenCV is not installed and the cv2-free fallback backend is used, so users relying on OpenCV-specific behavior are alerted instead of silently falling back.

- Fixed [#2353](https://github.com/roboflow/supervision/pull/2353): `sv.Detections.from_inference` no longer raises `TypeError` when the Inference package returns a mixed batch where only some predictions carry a `tracker_id`. `detections.tracker_id` is `None` for the full result in that case; fully-tracked and fully-untracked batches are unchanged.

- `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `sv.VLM.GOOGLE_GEMINI_2_5`, and `sv.VLM.GOOGLE_GEMINI_3_5` now salvages the valid entries from a partially malformed JSON array (e.g. a single object with a syntax error) instead of discarding the whole response.

- Geometry-aware IoU dispatch now powers the deprecated `merge_inner_detections_objects`, so overlapping axis-aligned envelopes no longer merge oriented boxes whose true OBB IoU is below the threshold ([#2374](https://github.com/roboflow/supervision/pull/2374)).

- `save_coco_annotations` (and therefore `DetectionDataset.as_coco`) now reads image sizes from file headers via lazy PIL instead of cv2-decoding every image, so labels-only COCO exports no longer decode any pixel data ([#2442](https://github.com/roboflow/supervision/pull/2442)).

- Fixed [#2437](https://github.com/roboflow/supervision/pull/2437): `sv.F1Score` no longer emits a spurious `RuntimeWarning` when true positives, false positives, and false negatives are all zero (denominator 0); the score remains `0.0`.

- Fixed [#2427](https://github.com/roboflow/supervision/issues/2427) via [#2428](https://github.com/roboflow/supervision/pull/2428): size-bucketed `sv.Precision` and `sv.F1Score` no longer count out-of-bucket detections as false positives. `sv.Recall` now matches only targets in the requested bucket, and all three metrics prioritize in-bucket targets during matching, matching COCO evaluation and `sv.MeanAveragePrecision`. A pixel-perfect detector now scores 1.0 in every bucket.

- `sv.hex_to_rgba` now rejects multiple leading `#` characters instead of silently normalizing them, matching `sv.is_valid_hex` and the documented single optional prefix.

- `sv.box_iou_batch` now upcasts box corners to `float64` before computing areas and intersections, and returns `float32`. This fixes integer-dtype overflow (e.g. `int32` coordinates around `50_000` could wrap to a negative area and produce an incorrect `0.0` IoU) and gives full `float64` precision to callers passing `float64`/`int64` coordinates directly. It does not recover precision already lost when coordinates are stored as `float32` before the call (e.g. `Detections.xyxy`, which is `float32` throughout the library); such callers must upcast their own arrays to `float64`/`int64` first. Results for small-coordinate inputs are unchanged ([#2418](https://github.com/roboflow/supervision/pull/2418)).

- Legacy COCO prediction loading in `sv.EvaluationDataset.load_predictions` now raises `ValueError` for image ids absent from the ground-truth COCO set instead of relying on a bare `assert`, so the check is no longer silently skipped under `python -O`.

- Fixed [#2416](https://github.com/roboflow/supervision/pull/2416): `sv.process_video` no longer risks hanging during shutdown; the sentinel enqueue is best-effort and worker joins are bounded.

- Fixed [#2416](https://github.com/roboflow/supervision/pull/2416): COCO and CreateML dataset loaders now canonicalize resolved image paths and reject duplicate aliases for the same file.

- Fixed [#2416](https://github.com/roboflow/supervision/pull/2416): `DetectionDataset.as_pascal_voc()` now preflights image and annotation basename collisions before writing, so exports fail fast instead of producing partial output.

- `import supervision` no longer surfaces the deprecated `ByteTrack` warning; the top-level tracker alias now resolves lazily when accessed explicitly.

- Fixed dataset export edge cases: `DetectionDataset.split()` and `DetectionDataset.merge()` now preserve in-memory image payloads without re-emitting the deprecation warning, and COCO/CreateML exports now reject duplicate image basenames instead of silently collapsing distinct paths into the same output key.

- Fixed: `sv.Color(...)` now validates direct RGBA channel values and raises `ValueError` when any channel falls outside the 0-255 byte range.

- Fixed: `approximate_mask_with_polygons` now defaults to no polygon simplification, matching the public dataset export methods.

- Fixed: `ImageSink.save_image()` now raises `OSError` when `cv2.imwrite()` fails, and deprecation-warning control accepts the correct `SUPERVISION_DEPRECATION_WARNING` environment variable while still honoring the legacy misspelled alias.

- `sv.Classifications.from_timm` now softmaxes model logits before exposing confidence scores, matching `sv.Classifications.from_clip` and keeping timm confidences on a normalized probability scale. Thresholds calibrated against raw logits may need retuning.

- `sv.download_assets` now verifies MD5 hashes after fresh downloads and retries once when the downloaded payload is corrupted instead of accepting a bad file.

- Fixed metrics scoring edge cases: legacy `sv.MeanAveragePrecision` now uses COCO 101-point AP averaging, `sv.ConfusionMatrix` rejects invalid class ids instead of wrapping them through `int16`/negative indexing, `sv.MeanAveragePrecision` preserves user-provided target `ignore` flags, and `sv.MeanAverageRecallResult.recall_per_class` now exposes per-class recall for each max-detection cutoff ([#2411](https://github.com/roboflow/supervision/pull/2411)).

- Fixed [#2408](https://github.com/roboflow/supervision/pull/2408): `sv.Precision`, `sv.Recall`, `sv.F1Score`, and `sv.MeanAverageRecall` now score size buckets by filtering targets only while leaving predictions eligible to match bucket targets. This preserves bucket matches that would otherwise be stolen by out-of-bucket filtering and keeps mAR top-K ranking intact.

- `sv.ByteTrack` no longer mutates input `Detections` while assigning tracker IDs. It now keeps detections at the activation-threshold boundary eligible for matching, avoids impossible new-track thresholds above score `1.0`, ignores invalid zero-area/non-finite tensor boxes before Kalman updates, and does not emit unconfirmed `-1` IDs from first-frame tensor updates.

- Fixed [#2402](https://github.com/roboflow/supervision/pull/2402): `sv.KeyPoints.as_detections` now accepts NumPy arrays, tuples, and generators in `selected_keypoint_indices` without ambiguous truth-value errors; empty index iterables select all keypoints. Valid zero-area skeletons are preserved, while all-zero and non-finite-only skeletons are filtered out.

- Fixed [#2407](https://github.com/roboflow/supervision/pull/2407): `sv.ColorPalette.by_idx()` now raises a clear `ValueError` when called on an empty palette instead of leaking a `ZeroDivisionError`. Non-empty palettes keep the existing index-wrapping behavior.

- Fixed [#2393](https://github.com/roboflow/supervision/pull/2393): `sv.CropAnnotator.annotate` no longer raises `cv2.error` when detections extend outside the scene; out-of-bounds boxes are clipped to scene bounds and zero-area results are skipped silently.

- Fixed [#2393](https://github.com/roboflow/supervision/pull/2393): `sv.HeatMapAnnotator.annotate` no longer blanks the hottest region when the per-pixel hit count exceeds 255; the heat mask is now derived from the float32 accumulator directly, avoiding uint8 wrap-around.

- Fixed [#2393](https://github.com/roboflow/supervision/pull/2393): `sv.get_video_frames_generator` now releases the underlying `cv2.VideoCapture` via `try/finally`, so the decoder is freed when a consumer breaks out of iteration early rather than waiting for garbage collection.

- Fixed [#2382](https://github.com/roboflow/supervision/pull/2382): `sv.Detections.get_anchors_coordinates` now uses oriented bounding box corners (`data["xyxyxyxy"]`) when OBB data is present, instead of falling back to the axis-aligned envelope. Anchors on rotated detections now lie on the oriented body rather than drifting to the envelope. Non-OBB detections and `Position.CENTER_OF_MASS` (which requires a mask) are unaffected.

- Fixed [#2396](https://github.com/roboflow/supervision/pull/2396): `sv.BackgroundOverlayAnnotator.annotate` no longer leaves detection regions tinted when bounding boxes have negative coordinates (extend outside the left or top scene boundary); boxes are now clipped to scene bounds before the detection region is restored.

- Fixed: dataset IO/export edge cases now avoid mutating caller-owned `Detections` during `DetectionDataset` construction, reject non-integer and out-of-range class ids with a clear `ValueError`, load COCO annotations that omit optional `iscrowd`/`area` fields, expose `DetectionDataset.from_coco(use_iscrowd=...)` without changing the existing positional `show_progress` argument, export mask pixel area to COCO when no stored area is present, ignore folder-structure root clutter and non-image files inside class folders, and accept PIL-readable YOLO images such as RGBA or palette PNGs.

- `sv.Detections.from_tensorflow` now scales bounding boxes by the correct image axes ([#2360](https://github.com/roboflow/supervision/pull/2360)).

- `sv.Detections.from_inference` keeps mask arrays aligned with `xyxy` when only some predictions in a batch carry segmentation data ([#2362](https://github.com/roboflow/supervision/pull/2362)).

- Replaced a deprecated 2-D `np.cross` call with an explicit determinant computation internally; no behavior change for callers ([#2386](https://github.com/roboflow/supervision/pull/2386)).

- Removed unnecessary defensive `assert` statements from image annotators; invalid input now surfaces through normal validation instead of being silently skipped under `python -O` ([#2354](https://github.com/roboflow/supervision/pull/2354)).

- `sv.Precision`, `sv.Recall`, and `sv.F1Score` now count predictions as false positives on images with an empty ground-truth set, extending the background-image handling shipped in `0.29.1` ([#2397](https://github.com/roboflow/supervision/pull/2397)).

### 0.29.1 <small>Jun 23, 2026</small>

- Added [#2275](https://github.com/roboflow/supervision/pull/2275): `show_progress: bool = False` parameter to all `sv.DetectionDataset` load and save methods — `from_coco`, `from_yolo`, `from_pascal_voc`, `as_coco`, `as_yolo`, `as_pascal_voc`, and `save_dataset_images`. When `True`, a `tqdm.auto` progress bar is shown (works in terminal and Jupyter). Defaults to `False` for full backward compatibility; no new dependencies.
- Added [#2338](https://github.com/roboflow/supervision/pull/2338): [`sv.KeyPoints.with_nms`](https://supervision.roboflow.com/latest/keypoint/core/#supervision.key_points.core.KeyPoints.with_nms) — non-maximum suppression for keypoint detections. Derives axis-aligned bounding boxes from valid (non-zero and visible) keypoints and applies `box_non_max_suppression`. Requires `detection_confidence`; supports class-aware and class-agnostic modes via `threshold`, `class_agnostic`, and `overlap_metric`.
- Fixed [#2342](https://github.com/roboflow/supervision/pull/2342): `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `sv.VLM.GOOGLE_GEMINI_2_5`, and `sv.VLM.QWEN_2_5_VL` no longer raises when the model returns valid JSON of the wrong shape (non-list top-level or non-dict elements). A non-string or malformed `"mask"` value in Gemini 2.5 output no longer triggers `AttributeError`; a mask without the `data:image/png;base64,` prefix, with base64 that fails to decode or with bytes Pillow cannot decode as an image falls back to an empty mask, keeping `xyxy`, `confidence`, and `masks` arrays aligned.
- Fixed [#2341](https://github.com/roboflow/supervision/pull/2341): `sv.DetectionDataset.as_pascal_voc` no longer mutates the source `Detections.xyxy` by the 1-index offset on every call. Previously, repeated exports accumulated a `+1` shift in the caller's bounding boxes.
- Fixed [#2334](https://github.com/roboflow/supervision/pull/2334): `sv.JSONSink` now serializes NumPy scalars (e.g. `np.int64` frame indices) in `custom_data` as JSON numbers instead of raising `TypeError` at close time. File handle is now guaranteed to close even when serialization fails.
- Fixed [#2333](https://github.com/roboflow/supervision/pull/2333): [`sv.DetectionsSmoother`](https://supervision.roboflow.com/latest/detection/tools/smoother/#supervision.detection.smoother.DetectionsSmoother) no longer raises when smoothing detections without `confidence`. Confidence is now averaged over the frames that carry it; when tracks in the same frame disagree on confidence presence, `confidence` is set to `None` for all smoothed detections.
- Fixed [#2332](https://github.com/roboflow/supervision/pull/2332): `sv.approximate_polygon` now returns a polygon within the requested point-count budget (at most `floor(N * (1 - percentage))` points, minimum 3). The function now also validates that `epsilon_step > 0`.
- Fixed [#2331](https://github.com/roboflow/supervision/pull/2331): `sv.Precision` and `sv.F1Score` now count predictions on background images (empty target set) as false positives, and count predictions of classes absent from ground truth as false positives under `MICRO` and `MACRO` averaging. Previously both edge cases were silently ignored, inflating scores. `WEIGHTED` averaging is unchanged — absent classes retain weight 0, consistent with scikit-learn. Users relying on previous scores should re-evaluate after upgrading; no API change is required.
- Fixed [#2322](https://github.com/roboflow/supervision/pull/2322): COCO export now preserves all polygon parts for multi-component masks. Previously, only the first polygon was written when a non-crowd mask had disjoint segments; all parts are now included.
- Performance [#2339](https://github.com/roboflow/supervision/pull/2339): `sv.HaloAnnotator` now uses the same CompactMask painting path as `sv.MaskAnnotator` via a shared `_paint_masks_by_area` helper. On a 1080p frame with 30 CompactMask detections, `HaloAnnotator` runs approximately 4× faster; annotated output is unchanged.
- Performance [#2330](https://github.com/roboflow/supervision/pull/2330): `sv.mask_to_xyxy` and `sv.KeyPoints.as_detections` are now vectorized. `mask_to_xyxy` uses batched occupancy-profile reductions instead of per-mask pixel scans; `KeyPoints.as_detections` computes all bounding boxes in a single batch operation. Both produce bit-identical results.
- Performance [#2323](https://github.com/roboflow/supervision/pull/2323): Mask IoU computation now uses matrix multiplication on flattened masks instead of an explicit `(N, M, H, W)` intersection tensor, reducing peak memory for large mask sets. For masks larger than 4096×4096 pixels, computation automatically promotes to float64 to preserve exact pixel counts. Results are numerically identical.

### 0.29.0.post0 <small>Jun 17, 2026</small>

- Fixed [#2335](https://github.com/roboflow/supervision/pull/2335): `sv.KeyPoints(confidence=...)` now works again. The `0.29.0` refactor accidentally dropped the deprecated `confidence` constructor kwarg; it is now accepted and mapped to `keypoint_confidence` with a deprecation warning.

### 0.29.0 <small>Jun 15, 2026</small>

- Added [#2314](https://github.com/roboflow/supervision/pull/2314): new cookbook **Oriented Bounding Boxes** showing how an oriented box differs from an axis-aligned one on a marina of boats: DOTA-pretrained detection, the effect on [`with_nms`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nms) and [`Detections.area`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.area), and YOLO OBB dataset export.
- Fixed [#2306](https://github.com/roboflow/supervision/pull/2306): [`sv.Detections.area`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.area) now returns the rotated body's area for detections carrying `data["xyxyxyxy"]` (oriented box corners) instead of the area of the derived axis-aligned bounding box, which overestimates by up to ~2x at 45° rotation. Affects annotator z-ordering inside [`MaskAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.MaskAnnotator) and [`HaloAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.HaloAnnotator), and any user code that filters or sorts OBB detections by area. The mask path and the non-OBB AABB fallback are unchanged.
- Added [#2277](https://github.com/roboflow/supervision/pull/2277), [#2286](https://github.com/roboflow/supervision/pull/2286): [`sv.VertexEllipseAreaAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseAreaAnnotator), [`sv.VertexEllipseOutlineAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseOutlineAnnotator), and [`sv.VertexEllipseHaloAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseHaloAnnotator) for visualizing keypoint uncertainty as covariance ellipses. Requires models that output keypoint uncertainty (e.g. RF-DETR keypoint models).
- Added [#2303](https://github.com/roboflow/supervision/pull/2303): [`sv.oriented_box_non_max_suppression`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_non_max_suppression) and [`sv.oriented_box_non_max_merge`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_non_max_merge) for performing NMS and NMM directly on oriented bounding boxes using oriented-box IoU instead of axis-aligned IoU.
- Added [#2247](https://github.com/roboflow/supervision/pull/2247): [`sv.ConfusionMatrix`](https://supervision.roboflow.com/0.29.0/detection/metrics/#supervision.metrics.detection.ConfusionMatrix) now supports `MetricTarget.ORIENTED_BOUNDING_BOXES`, computing IoU via `oriented_box_iou_batch` on `xyxyxyxy` corners. Previously, OBB inputs silently fell back to axis-aligned bounding-box IoU, producing incorrect match scores for rotated detections.
- Added [#2252](https://github.com/roboflow/supervision/pull/2252): [`sv.process_video`](https://supervision.roboflow.com/0.29.0/utils/video/#supervision.utils.video.process_video) gains a `preserve_audio` parameter. When enabled, the audio stream from the source video is muxed into the output using ffmpeg.
- Added [#2302](https://github.com/roboflow/supervision/pull/2302), [#2289](https://github.com/roboflow/supervision/pull/2289): [`sv.DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_yolo) gains an `is_obb` parameter for exporting oriented bounding box annotations in the YOLO OBB format (9-token lines with 4 corner coordinates).
- Added [#2312](https://github.com/roboflow/supervision/pull/2312): [`sv.xyxyxyxy_to_xyxy`](https://supervision.roboflow.com/0.29.0/detection/utils/boxes/#supervision.detection.utils.boxes.xyxyxyxy_to_xyxy) — vectorised utility that converts oriented bounding box corners `(N, 4, 2)` to axis-aligned bounding boxes `(N, 4)`.
- Changed [#2286](https://github.com/roboflow/supervision/pull/2286): [`sv.KeyPoints`](https://supervision.roboflow.com/0.29.0/keypoint/core/#supervision.key_points.core.KeyPoints) now separates keypoint-level and detection-level confidence into distinct fields: `keypoint_confidence` (shape `(n, m)`) and `detection_confidence` (shape `(n,)`). A new `visible` mask (shape `(n, m)`) controls per-keypoint visibility. The legacy `KeyPoints.confidence` property still works but is deprecated.
- Changed [#2286](https://github.com/roboflow/supervision/pull/2286): [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.EdgeAnnotator) and [`sv.VertexAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexAnnotator) now respect the `visible` mask. Invisible keypoints and their edges are skipped during rendering.
- Changed [#2286](https://github.com/roboflow/supervision/pull/2286): [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.EdgeAnnotator) and [`sv.VertexLabelAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexLabelAnnotator) now support per-class skeleton definitions, enabling correct rendering when multiple skeleton topologies (e.g. person + animal) coexist in one frame.
- Changed [#2303](https://github.com/roboflow/supervision/pull/2303): [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nms) and [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nmm) now use oriented-box IoU when `data["xyxyxyxy"]` coordinates are present, instead of axis-aligned box IoU. Callers relying on the previous axis-aligned behaviour should remove `data["xyxyxyxy"]` before calling, or recalibrate any IoU thresholds.
- Changed [#2312](https://github.com/roboflow/supervision/pull/2312): [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nmm) now computes the merged oriented bounding box as the tightest rectangle at the winner's orientation enclosing all corners from every detection in a merge group.
- Changed [#2325](https://github.com/roboflow/supervision/pull/2325): [`sv.VertexEllipseAreaAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseAreaAnnotator), [`sv.VertexEllipseOutlineAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseOutlineAnnotator), and [`sv.VertexEllipseHaloAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseHaloAnnotator) now draw sigma levels level-by-level (outermost first) across all points, ensuring correct visual layering when ellipses overlap.
- Changed [#2256](https://github.com/roboflow/supervision/pull/2256): [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.29.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) now detects OBB outputs from callbacks and automatically falls back to sequential processing to avoid thread-safety issues when `thread_workers > 1`.
- Changed [#2324](https://github.com/roboflow/supervision/pull/2324): Project-wide deprecation policy unified to a minimum 3-minor-release window. All current deprecations (including `KeyPoints.confidence` and `validate_*` helpers) are scheduled for removal in `0.32.0`.
- Fixed [#2252](https://github.com/roboflow/supervision/pull/2252): [`sv.process_video`](https://supervision.roboflow.com/0.29.0/utils/video/#supervision.utils.video.process_video) audio muxing path now correctly creates temp files on the same filesystem, decodes ffmpeg errors, and avoids muxing incomplete output.
- Fixed [#2282](https://github.com/roboflow/supervision/pull/2282), [#2317](https://github.com/roboflow/supervision/pull/2317): [`sv.oriented_box_iou_batch`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_iou_batch) now computes exact IoU via convex polygon intersection (`cv2.intersectConvexConvex`) and uses an axis-aligned bounding box envelope gate to skip pairs that cannot overlap, improving both accuracy and performance. Previously, rasterization on a discrete grid was used, which assumed square dimensions and introduced quantisation noise.
- Fixed [#2239](https://github.com/roboflow/supervision/pull/2239): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.from_vlm) no longer returns `None` for `class_id` on empty VLM parses; now returns an empty int ndarray.
- Fixed [#2270](https://github.com/roboflow/supervision/pull/2270): [`sv.Detections.from_inference`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.from_inference) now preserves `class_name` as a string-dtype array when predictions are empty.
- Fixed [#2269](https://github.com/roboflow/supervision/pull/2269): [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.HeatMapAnnotator) no longer crashes with a divide-by-zero when called with empty detections.
- Fixed [#2276](https://github.com/roboflow/supervision/pull/2276): COCO export now emits 1-indexed `category_id` values as required by the COCO specification.
- Fixed [#2267](https://github.com/roboflow/supervision/pull/2267): COCO annotation and image IDs are now sequential across train/val/test splits via `starting_image_id` and `starting_annotation_id` parameters.
- Fixed [#2289](https://github.com/roboflow/supervision/pull/2289): [`sv.DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_yolo) no longer loses OBB rotation when exporting oriented bounding boxes.
- Fixed [#2296](https://github.com/roboflow/supervision/pull/2296): YOLO dataset loading now sorts class names by numeric keys when `data.yaml` uses integer class IDs.
- Fixed [#2297](https://github.com/roboflow/supervision/pull/2297): Letterbox utility now supports grayscale images.
- Fixed [#2298](https://github.com/roboflow/supervision/pull/2298): File extension filters now normalize casing (e.g. `.JPG` matches `.jpg`).
- Fixed [#2321](https://github.com/roboflow/supervision/pull/2321): [`sv.DetectionDataset.as_coco()`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) now round-trips polygon and RLE segmentation data. Segmentations loaded from COCO annotations are preserved in `detections.data["coco_raw_segmentation"]` and written back on export, preventing data loss in train/val/test split workflows.
- Deprecated: `KeyPoints.confidence` (use `KeyPoints.keypoint_confidence`), `merge_inner_detection_object_pair`, `merge_inner_detections_objects`, `merge_inner_detections_objects_without_iou`, `validate_detections_fields`, `validate_vlm_parameters`, `validate_fields_both_defined_or_none`, `validate_xyxy`, `validate_mask`, `validate_class_id`, `validate_confidence`, `validate_tracker_id`, `validate_data`, `validate_xy`, `validate_key_point_confidence`, `validate_key_points_fields`, `validate_resolution`, `validate_custom_values`, `validate_input_tensors`, and `validate_labels` are deprecated in `0.29.0` and will be removed in `0.32.0`.

### 0.28.0 <small>Apr 30, 2026</small>

- Added [#2159](https://github.com/roboflow/supervision/pull/2159): [`sv.CompactMask`](https://supervision.roboflow.com/latest/detection/compact_mask/#supervision.detection.shapes.compact_mask.CompactMask) for memory-efficient mask storage. Masks are stored as crop-region bounding boxes plus RLE-encoded data instead of full-resolution bitmaps, reducing memory by up to 240× for sparse masks. Integrates transparently with `sv.Detections.mask` — filtering, merging, and `area` all work without materialising the full array.
- Added [#2227](https://github.com/roboflow/supervision/pull/2227): [`sv.CompactMask.resize(new_image_shape)`](https://supervision.roboflow.com/latest/detection/compact_mask/#supervision.detection.shapes.compact_mask.CompactMask.resize) rescales all stored crops to match a new image resolution, enabling use across frames or after image resizing pipelines.
- Added [#2178](https://github.com/roboflow/supervision/pull/2178): [`sv.Detections.from_inference`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.from_inference) now supports compressed COCO RLE masks. Inference responses with `rle` or `rle_mask` fields containing a compressed counts string (as produced by `pycocotools`) are decoded directly into binary masks, avoiding a lossy polygon round-trip.
- Added [#2004](https://github.com/roboflow/supervision/pull/2004): [`sv.Color.from_hex`](https://supervision.roboflow.com/latest/utils/draw/#supervision.draw.color.Color.from_hex) now accepts 8-digit hexadecimal RGBA codes (e.g. `#ff00ff80`). [`Color.as_hex()`](https://supervision.roboflow.com/latest/utils/draw/#supervision.draw.color.Color.as_hex) serialises back, including alpha when not fully opaque. New utility functions `sv.hex_to_rgba`, `sv.rgba_to_hex`, and `sv.is_valid_hex` are exported at the top level.
- Added [#709](https://github.com/roboflow/supervision/pull/709): [`sv.BlurAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.BlurAnnotator) and [`sv.PixelateAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.PixelateAnnotator) now support dynamic sizing. When `kernel_size=None` or `pixel_size=None` (the new default), the size is computed per detection as a fraction of the shorter bounding-box dimension, producing consistent visual results across objects of different sizes.
- Added [#2186](https://github.com/roboflow/supervision/pull/2186): [`sv.InferenceSlicer`](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/#supervision.detection.inference.inference_slicer.InferenceSlicer) now emits a warning when detections returned by the callback fall outside the tile boundaries, helping catch coordinate-system bugs in custom callbacks.
- Added [#2103](https://github.com/roboflow/supervision/pull/2103), [#2152](https://github.com/roboflow/supervision/pull/2152): New [`sv.Detections.from_sam3()`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.from_sam3) classmethod parses SAM3 PCS (text-prompted) and PVS (visual-prompted video segmentation) response formats into a standard `sv.Detections`, both from the local `inference` package and from Roboflow-hosted server responses.
- Added [#2154](https://github.com/roboflow/supervision/pull/2154): The library now uses Python's `logging` module instead of `print` for diagnostic output. Messages are emitted under the `supervision` logger so applications can capture, filter, or silence them through standard `logging` configuration.
- Added [#932](https://github.com/roboflow/supervision/pull/932): [`sv.ImageAssets`](https://supervision.roboflow.com/latest/assets/) for downloading sample images alongside existing video assets, useful for examples and tutorials.
- Changed [#2169](https://github.com/roboflow/supervision/pull/2169): [`sv.MeanAveragePrecisionResult`](https://supervision.roboflow.com/latest/metrics/mean_average_precision/) and related metric arrays (`mAP_scores`, `ap_per_class`, `iou_thresholds`, precision/recall) are now `float32` instead of `float64`. Reduces memory and speeds up computation; numerical results may differ in the last few digits.
- Changed [#2178](https://github.com/roboflow/supervision/pull/2178): [`sv.rle_to_mask`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.rle_to_mask) and [`sv.mask_to_rle`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.mask_to_rle) moved to `supervision.detection.utils.converters`. The old import path `supervision.dataset.utils` continues to work but is deprecated.
- Fixed [#2178](https://github.com/roboflow/supervision/pull/2178): [`sv.rle_to_mask`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.rle_to_mask) now returns `NDArray[bool]` as declared in its signature. Previously the implementation returned `uint8` despite the `bool` annotation; code that relied on the undocumented `uint8` output (e.g. `mask * 255` producing `uint8`) should wrap the result with `.astype(np.uint8)`.
- Fixed [#2210](https://github.com/roboflow/supervision/pull/2210): [`sv.VideoInfo.fps`](https://supervision.roboflow.com/latest/utils/video/#supervision.video.info.VideoInfo) now returns a `float` instead of a truncated `int`. Previously, frame rates like 23.976, 29.97, and 59.94 were silently truncated, causing frame-timing drift that accumulates over long videos. The type of `VideoInfo.fps` has changed from `int` to `float`; callers that pass `fps` to APIs requiring an integer (such as `deque(maxlen=...)` or `TraceAnnotator(trace_length=...)`) should wrap the value with `int()`.
- Fixed [#2209](https://github.com/roboflow/supervision/pull/2209): [`sv.Detections.is_empty()`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.is_empty) now returns `True` for detections filtered down to zero rows, even when `tracker_id` is an empty array. Previously this case incorrectly returned `False`.
- Fixed [#2199](https://github.com/roboflow/supervision/pull/2199): [`sv.CSVSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.csv_sink.CSVSink) now correctly slices numpy array values in `custom_data` per row. Previously the full array was written for every detection.
- Fixed [#2216](https://github.com/roboflow/supervision/pull/2216): [`sv.CSVSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.csv_sink.CSVSink) and [`sv.JSONSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.json_sink.JSONSink) now slice plain Python `list` and `tuple` values in `custom_data` per detection row. Lists and tuples matching the detection count are indexed per row, consistent with `np.ndarray` behavior.
- Fixed [#2217](https://github.com/roboflow/supervision/pull/2217): [`sv.TraceAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.TraceAnnotator) no longer crashes in `smooth` mode when a tracker remains stationary. Duplicate consecutive points caused `splprep` to fail; the annotator now deduplicates anchor points and falls back to a raw polyline when fewer than 4 unique points are available.
- Fixed [#2218](https://github.com/roboflow/supervision/pull/2218): [`load_coco_annotations`](https://supervision.roboflow.com/latest/datasets/core/) now rejects COCO annotations whose `file_name` escapes the images directory via `../` traversal or absolute paths, preventing path-traversal attacks from malicious annotation files.
- Fixed [#2187](https://github.com/roboflow/supervision/pull/2187): Extreme memory usage when loading OBB (oriented bounding box) datasets, caused by allocating full-image masks for each rotated box, has been resolved.
- Fixed [#2188](https://github.com/roboflow/supervision/pull/2188): [`sv.KeyPoints`](https://supervision.roboflow.com/latest/keypoint/core/#supervision.key_points.core.KeyPoints) boolean mask indexing now works correctly when all instances have the same keypoint count (uniform-count selection).
- Fixed [#2185](https://github.com/roboflow/supervision/pull/2185): [`sv.DetectionDataset.as_coco()`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) now preserves `area` and `iscrowd` fields instead of silently dropping them in the round-trip.
- Fixed [#1746](https://github.com/roboflow/supervision/pull/1746): Precision loss when converting annotations with `force_mask=True` in dataset format converters.
- Fixed [#1991](https://github.com/roboflow/supervision/pull/1991): [`sv.PolygonZone`](https://supervision.roboflow.com/latest/detection/tools/polygon_zone/) no longer double-counts the same object when multiple zones overlap. Detection bounding boxes were incorrectly clipped to each zone's ROI before anchor computation, causing the same detection to appear at a different anchor point in each zone; anchor is now computed from the original bounding box so containment is independent per zone.
- Fixed [#1868](https://github.com/roboflow/supervision/pull/1868): [`sv.LineZone`](https://supervision.roboflow.com/latest/detection/tools/line_zone/) no longer mis-attributes crossings when a tracker reuses the same `tracker_id` across different classes. Class-aware bookkeeping prevents a new object from inheriting another class's prior crossing state.
- Fixed [#2022](https://github.com/roboflow/supervision/pull/2022): [`sv.process_video`](https://supervision.roboflow.com/latest/utils/video/#supervision.video.process.process_video) now raises immediately when the user callback throws, instead of silently swallowing the exception and hanging until the writer is flushed.
- Fixed [#2156](https://github.com/roboflow/supervision/pull/2156): [`sv.DetectionDataset`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset) now populates `data["class_name"]` on every loaded annotation, matching what model connectors produce. Downstream code can rely on `class_name` being present whether detections come from a dataset or a model.
- Fixed [#1364](https://github.com/roboflow/supervision/pull/1364): `sv.ByteTrack` now preserves externally assigned `tracker_id` values instead of overwriting them with internal ids on the first update.
- Fixed [#1853](https://github.com/roboflow/supervision/pull/1853): [`sv.ConfusionMatrix`](https://supervision.roboflow.com/latest/detection/metrics/#supervision.metrics.detection.ConfusionMatrix) `evaluate_detection_batch` now matches predictions to ground truth correctly when multiple detections fall on the same target. Previously, double-counting inflated false-positive and false-negative counts.
- Fixed [#2136](https://github.com/roboflow/supervision/pull/2136): [`sv.MeanAverageRecall`](https://supervision.roboflow.com/latest/metrics/mean_average_recall/) now computes mAR@K using the top-K detections per image, matching the COCO definition. Previous values were inflated relative to `pycocotools`.
- Fixed [#1086](https://github.com/roboflow/supervision/pull/1086), [#265](https://github.com/roboflow/supervision/pull/265): COCO export and `force_masks` behaviour are now consistent across dataset formats. Empty polygons no longer raise during `as_coco`, and `force_masks=True` produces masks regardless of source format.
- Deprecated [#2215](https://github.com/roboflow/supervision/pull/2215): `sv.ByteTrack` is deprecated in favour of `ByteTrackTracker` from the external [`trackers`](https://pypi.org/project/trackers/) package (`pip install trackers`). The update method is renamed from `update_with_detections()` to `update()`. Removal is now planned for `supervision-0.31.0`.
- Deprecated [#2214](https://github.com/roboflow/supervision/pull/2214): `supervision.keypoint` module is deprecated; use `supervision.key_points` instead. `create_tiles` in `supervision.utils.image`, `ensure_cv2_image_for_processing` in `supervision.utils.conversion`, and keypoint validation utilities in `supervision.validators` are deprecated. The `LMM` enum (use `VLM`) and `from_lmm` method (use `from_vlm`) were deprecated in 0.26.0; this release migrates their deprecation mechanism to `pydeprecate`.
- Deprecated: `normalized_xyxy` argument in [`sv.denormalize_boxes`](https://supervision.roboflow.com/latest/detection/utils/boxes/#supervision.detection.shapes.boxes.denormalize_boxes) renamed to `xyxy`. Passing `normalized_xyxy=` now emits a `FutureWarning`; support will be removed in `supervision-0.31.0`.

### 0.27.0 <small>Nov 16, 2025</small>

- Added [#2008](https://github.com/roboflow/supervision/pull/2008): [`sv.filter_segments_by_distance`](https://supervision.roboflow.com/0.27.0/detection/utils/masks/#supervision.detection.utils.masks.filter_segments_by_distance) to keep the largest connected component and nearby components within an absolute or relative distance threshold, for cleaning segmentation predictions from models such as SAM, SAM2, YOLO segmentation, and RF-DETR segmentation.
- Added [#2006](https://github.com/roboflow/supervision/pull/2006): [`sv.xyxy_to_mask`](https://supervision.roboflow.com/0.27.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_mask) to convert bounding boxes into 2D boolean masks, where each mask corresponds to a single box.
- Added [#1943](https://github.com/roboflow/supervision/pull/1943): [`sv.tint_image`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.tint_image) to apply a solid color overlay to an image at a given opacity. Works with both NumPy and PIL inputs.
- Added [#1943](https://github.com/roboflow/supervision/pull/1943): [`sv.grayscale_image`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.tint_image) to convert an image to 3 channel grayscale for compatibility with color based drawing utilities.
- Added [#2014](https://github.com/roboflow/supervision/pull/2014): [`sv.get_image_resolution_wh`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.get_image_resolution_wh) as a unified way to read image width and height from NumPy and PIL inputs.
- Added [#1912](https://github.com/roboflow/supervision/pull/1912): [`sv.edit_distance`](https://supervision.roboflow.com/0.27.0/detection/utils/vlms/#supervision.detection.utils.vlms.edit_distance) for Levenshtein distance between two strings. Supports insert, delete, and substitute operations.
- Added [#1912](https://github.com/roboflow/supervision/pull/1912): [`sv.fuzzy_match_index`](https://supervision.roboflow.com/0.27.0/detection/utils/vlms/#supervision.detection.utils.vlms.fuzzy_match_index) to find the first close match in a list using edit distance.
- Changed [#2015](https://github.com/roboflow/supervision/pull/2015): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) and legacy `from_lmm` now support Qwen3 VL via `vlm=sv.VLM.QWEN_3_VL`.
- Changed [#1884](https://github.com/roboflow/supervision/pull/1884): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) and legacy `from_lmm` now support DeepSeek VL 2 via `vlm=sv.VLM.DEEPSEEK_VL_2`.
- Changed [#2015](https://github.com/roboflow/supervision/pull/2015): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) now parses Qwen 2.5 VL outputs more robustly and handles incomplete or truncated JSON responses.
- Changed [#2014](https://github.com/roboflow/supervision/pull/2014): [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.27.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) now uses a new offset generation logic that removes redundant tiles and aligns borders cleanly, shortening inference time without hurting detection quality.
- Changed [#2016](https://github.com/roboflow/supervision/pull/2016): [`sv.Detections`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections) now includes a `box_aspect_ratio` property for vectorized aspect ratio computation, useful for filtering detections based on box shape.
- Changed [#2001](https://github.com/roboflow/supervision/pull/2001): Improved the performance of [`sv.box_iou_batch`](https://supervision.roboflow.com/0.27.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou_batch), approximately 2x to 5x faster on internal benchmarks.
- Changed [#1997](https://github.com/roboflow/supervision/pull/1997): [`sv.process_video`](https://supervision.roboflow.com/0.27.0/utils/video/#supervision.utils.video.process_video) now uses a threaded reader, processor, and writer pipeline, removing I/O stalls and improving throughput while keeping the callback single threaded and safe for stateful models.
- Changed: [`sv.denormalize_boxes`](https://supervision.roboflow.com/0.27.0/detection/utils/boxes/#supervision.detection.utils.boxes.denormalize_boxes) now accepts arrays of shape `(N, 4)` and returns a batch of absolute pixel coordinates.
- Changed [#1917](https://github.com/roboflow/supervision/pull/1917): [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.27.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) and [`sv.RichLabelAnnotator`](https://supervision.roboflow.com/0.27.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator) now accept `text_offset=(x, y)` to shift the label relative to `text_position`. Works with smart label position and line wrapping.

!!! failure "Removed"

    Removed the deprecated `overlap_ratio_wh` argument from `sv.InferenceSlicer`. Use the pixel based `overlap_wh` argument to control slice overlap.

!!! info "Tip"

    Convert your old ratio based overlap to pixel based overlap by multiplying each ratio by the slice dimensions.

    ```python
    # before

    slice_wh = (640, 640)
    overlap_ratio_wh = (0.25, 0.25)

    slicer = sv.InferenceSlicer(
        callback=callback,
        slice_wh=slice_wh,
        overlap_ratio_wh=overlap_ratio_wh,
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )

    # after

    overlap_wh = (
        int(overlap_ratio_wh[0] * slice_wh[0]),
        int(overlap_ratio_wh[1] * slice_wh[1]),
    )

    slicer = sv.InferenceSlicer(
        callback=callback,
        slice_wh=slice_wh,
        overlap_wh=overlap_wh,
        overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION,
    )
    ```

### 0.26.1 <small>Jul 22, 2025</small>

- Fixed [1894](https://github.com/roboflow/supervision/pull/1894): Error in [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) where the area used for size-specific evaluation (small / medium / large) was always zero unless explicitly provided in `sv.Detections.data`.
- Fixed [1895](https://github.com/roboflow/supervision/pull/1895): `ID=0` bug in [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) where objects were getting `0.0` mAP despite perfect IoU matches due to a bug in annotation ID assignment.
- Fixed [1898](https://github.com/roboflow/supervision/pull/1898): Issue where [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) could return negative values when certain object size categories have no data.
- Fixed [1901](https://github.com/roboflow/supervision/pull/1901): `match_metric` support for [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.26.1/detection/core/#supervision.detection.core.Detections.with_nms).
- Fixed [1906](https://github.com/roboflow/supervision/pull/1906): `border_thickness` parameter usage for [`sv.PercentageBarAnnotator`](https://supervision.roboflow.com/0.26.1/detection/annotators/#supervision.annotators.core.PercentageBarAnnotator).

### 0.26.0 <small>Jul 16, 2025</small>

!!! failure "Removed"

    `supervision-0.26.0` drops `python3.8` support and upgrade all codes to `python3.9` syntax style.

!!! info "Tip"

    Supervision’s documentation theme now has a fresh look that is consistent with the documentations of all Roboflow open-source projects. ([#1858](https://github.com/roboflow/supervision/pull/1858))

- Added [#1774](https://github.com/roboflow/supervision/pull/1774): Support for the IOS (Intersection over Smallest) overlap metric that measures how much of the smaller object is covered by the larger one in [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.with_nms), [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.with_nmm), [`sv.box_iou_batch`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou_batch), and [`sv.mask_iou_batch`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.mask_iou_batch).

    ```python
    import numpy as np
    import supervision as sv

    boxes_true = np.array([[100, 100, 200, 200], [300, 300, 400, 400]])
    boxes_detection = np.array([[150, 150, 250, 250], [320, 320, 420, 420]])

    sv.box_iou_batch(
        boxes_true=boxes_true,
        boxes_detection=boxes_detection,
        overlap_metric=sv.OverlapMetric.IOU,
    )

    # array([[0.14285714, 0.        ],
    #        [0.        , 0.47058824]])

    sv.box_iou_batch(
        boxes_true=boxes_true,
        boxes_detection=boxes_detection,
        overlap_metric=sv.OverlapMetric.IOS,
    )

    # array([[0.25, 0.  ],
    #        [0.  , 0.64]])
    ```

- Added [#1874](https://github.com/roboflow/supervision/pull/1874): [`sv.box_iou`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou) that efficiently computes the Intersection over Union (IoU) between two individual bounding boxes.

- Added [#1816](https://github.com/roboflow/supervision/pull/1816): Support for frame limitations and progress bar in [`sv.process_video`](https://supervision.roboflow.com/0.26.0/utils/video/#supervision.utils.video.process_video).

- Added [#1788](https://github.com/roboflow/supervision/pull/1788): Support for creating [`sv.KeyPoints`](https://supervision.roboflow.com/0.26.0/keypoint/core/#supervision.keypoint.core.KeyPoints) objects from [ViTPose](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vitpose) and [ViTPose++](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vitpose) inference results via [`sv.KeyPoints.from_transformers`](https://supervision.roboflow.com/0.26.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_transformers).

- Added [#1823](https://github.com/roboflow/supervision/pull/1823): [`sv.xyxy_to_xcycarh`](https://supervision.roboflow.com/0.26.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_xcycarh) function to convert bounding box coordinates from `(x_min, y_min, x_max, y_max)` into measurement space to format `(center x, center y, aspect ratio, height)`, where the aspect ratio is `width / height`.

- Added [#1788](https://github.com/roboflow/supervision/pull/1788): [`sv.xyxy_to_xywh`](https://supervision.roboflow.com/0.26.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_xywh) function to convert bounding box coordinates from `(x_min, y_min, x_max, y_max)` format to `(x, y, width, height)` format.

- Changed [#1820](https://github.com/roboflow/supervision/pull/1820): [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) now supports the `smart_position` parameter to automatically keep labels within frame boundaries, and the `max_line_length` parameter to control text wrapping for long or multi-line labels.

- Changed [#1825](https://github.com/roboflow/supervision/pull/1825): [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) now supports non-string labels.

- Changed [#1792](https://github.com/roboflow/supervision/pull/1792): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes and segmentation masks from responses generated by [Google Gemini models](https://ai.google.dev/gemini-api/docs/vision).

    ````python
    import supervision as sv

    gemini_response_text = (
        "```json\n"
        "    [\n"
        '        {"box_2d": [543, 40, 728, 200], "label": "cat", "id": 1},\n'
        '        {"box_2d": [653, 352, 820, 522], "label": "dog", "id": 2}\n'
        "    ]\n"
        "```"
    )

    detections = sv.Detections.from_vlm(
        sv.VLM.GOOGLE_GEMINI_2_5,
        gemini_response_text,
        resolution_wh=(1000, 1000),
        classes=["cat", "dog"],
    )

    detections.xyxy
    # array([[ 40., 543., 200., 728.], [352., 653., 522., 820.]])

    detections.data
    # {'class_name': array(['cat', 'dog'], dtype='<U3')}

    detections.class_id
    # array([0, 1])
    ````

- Changed [#1878](https://github.com/roboflow/supervision/pull/1878): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes from responses generated by [Moondream](https://github.com/vikhyat/moondream).

    ```python
    import supervision as sv

    moondream_result = {
        "objects": [
            {
                "x_min": 0.5704046934843063,
                "y_min": 0.20069346576929092,
                "x_max": 0.7049859315156937,
                "y_max": 0.3012596592307091,
            },
            {
                "x_min": 0.6210969910025597,
                "y_min": 0.3300672620534897,
                "x_max": 0.8417936339974403,
                "y_max": 0.4961046129465103,
            },
        ]
    }

    detections = sv.Detections.from_vlm(
        sv.VLM.MOONDREAM,
        moondream_result,
        resolution_wh=(1000, 1000),
    )

    detections.xyxy
    # array([[570.40, 200.69, 704.99, 301.26],
    #        [621.10, 330.07, 841.79, 496.10]])
    ```

- Changed [#1709](https://github.com/roboflow/supervision/pull/1709): [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes from responses generated by [Qwen-2.5 VL](https://github.com/QwenLM/Qwen2.5-VL).

    ````python
    import supervision as sv

    qwen_2_5_vl_result = (
        "```json\n"
        "[\n"
        '    {"bbox_2d": [139, 768, 315, 954], "label": "cat"},\n'
        '    {"bbox_2d": [366, 679, 536, 849], "label": "dog"}\n'
        "]\n"
        "```"
    )

    detections = sv.Detections.from_vlm(
        sv.VLM.QWEN_2_5_VL,
        qwen_2_5_vl_result,
        input_wh=(1000, 1000),
        resolution_wh=(1000, 1000),
        classes=["cat", "dog"],
    )

    detections.xyxy
    # array([[139., 768., 315., 954.], [366., 679., 536., 849.]])

    detections.class_id
    # array([0, 1])

    detections.data
    # {'class_name': array(['cat', 'dog'], dtype='<U3')}

    detections.class_id
    # array([0, 1])
    ````

- Changed [#1786](https://github.com/roboflow/supervision/pull/1786): Improved the speed of HSV color mapping in [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.HeatMapAnnotator), approximately 28x faster on 1920x1080 frames.

- Fixed [#1834](https://github.com/roboflow/supervision/pull/1834): Supervision’s [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.0/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) is now fully aligned with [pycocotools](https://github.com/ppwwyyxx/cocoapi), the official COCO evaluation tool. This update enabled us to launch a new version of the [Computer Vision Model Leaderboard](https://leaderboard.roboflow.com/).

    ```python
    import supervision as sv
    from supervision.metrics import MeanAveragePrecision

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    map_metric = MeanAveragePrecision()
    map_metric.update(predictions, targets).compute()

    # Average Precision (AP) @[ IoU=0.50:0.95 | area=   all | maxDets=100 ] = 0.464
    # Average Precision (AP) @[ IoU=0.50      | area=   all | maxDets=100 ] = 0.637
    # Average Precision (AP) @[ IoU=0.75      | area=   all | maxDets=100 ] = 0.203
    # Average Precision (AP) @[ IoU=0.50:0.95 | area= small | maxDets=100 ] = 0.284
    # Average Precision (AP) @[ IoU=0.50:0.95 | area=medium | maxDets=100 ] = 0.497
    # Average Precision (AP) @[ IoU=0.50:0.95 | area= large | maxDets=100 ] = 0.629
    ```

- Fixed [#1767](https://github.com/roboflow/supervision/pull/1767): Fixed losing `sv.Detections.data` when detections filtering.

### 0.25.0 <small>Nov 12, 2024</small>

- No removals or deprecations in this release!

- Added `minimum_crossing_threshold` to [`LineZone`](https://supervision.roboflow.com/0.25.0/detection/tools/line_zone/) to stop jittering detections from being counted twice or more at a crossing. Setting it to `2` or more requires extra confirmation frames, significantly improving accuracy. ([#1540](https://github.com/roboflow/supervision/pull/1540))

- Objects detected as [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) can now be tracked; see the step-by-step guide in the [Object Tracking Guide](https://supervision.roboflow.com/latest/how_to/track_objects/#keypoints). ([#1658](https://github.com/roboflow/supervision/pull/1658))

    ```python
    import numpy as np
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("yolov8m-pose.pt")
    tracker = sv.ByteTrack()
    trace_annotator = sv.TraceAnnotator()


    def callback(frame: np.ndarray, _: int) -> np.ndarray:
        results = model(frame)[0]
        key_points = sv.KeyPoints.from_ultralytics(results)

        detections = key_points.as_detections()
        detections = tracker.update_with_detections(detections)

        annotated_image = trace_annotator.annotate(frame.copy(), detections)
        return annotated_image


    sv.process_video(
        source_path="input_video.mp4", target_path="output_video.mp4", callback=callback
    )
    ```

- Added `is_empty` method to [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) to check if there are any keypoints in the object. ([#1658](https://github.com/roboflow/supervision/pull/1658))

- Added `as_detections` method to [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) that converts `KeyPoints` to `Detections`. ([#1658](https://github.com/roboflow/supervision/pull/1658))

- Added a new video to the `supervision.assets` download catalog. ([#1657](https://github.com/roboflow/supervision/pull/1657))

    ```python
    from supervision.assets import download_assets, VideoAssets

    path_to_video = download_assets(VideoAssets.SKIING)
    ```

- Supervision can now be used with [`Python 3.13`](https://docs.python.org/3/whatsnew/3.13.html), most notably its ability to run [without the Global Interpreter Lock (GIL)](https://docs.python.org/3/whatsnew/3.13.html#whatsnew313-free-threaded-cpython). Dependency support for this is expected to be inconsistent, but if you try it, let us know the results! ([#1595](https://github.com/roboflow/supervision/pull/1595))

- Added [`Mean Average Recall`](https://supervision.roboflow.com/latest/metrics/mean_average_recall/) mAR metric, which returns a recall score, averaged over IoU thresholds, detected object classes, and limits imposed on maximum considered detections. ([#1661](https://github.com/roboflow/supervision/pull/1661))

    ```python
    import supervision as sv
    from supervision.metrics import MeanAverageRecall

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    map_metric = MeanAverageRecall()
    map_result = map_metric.update(predictions, targets).compute()

    map_result.plot()
    ```

- Added [`Precision`](https://supervision.roboflow.com/latest/metrics/precision/) and [`Recall`](https://supervision.roboflow.com/latest/metrics/recall/) metrics, providing a baseline for comparing model outputs to ground truth or another model ([#1609](https://github.com/roboflow/supervision/pull/1609))

    ```python
    import supervision as sv
    from supervision.metrics import Recall

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    recall_metric = Recall()
    recall_result = recall_metric.update(predictions, targets).compute()

    recall_result.plot()
    ```

- All Metrics now support Oriented Bounding Boxes (OBB) ([#1593](https://github.com/roboflow/supervision/pull/1593))

    ```python
    import numpy as np
    import supervision as sv
    from supervision.config import ORIENTED_BOX_COORDINATES
    from supervision.metrics import MeanAverageRecall, MetricTarget

    boxes = np.array([[0, 0, 10, 10]])
    classes = np.array([0])
    corners = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]])
    data = {ORIENTED_BOX_COORDINATES: corners}
    predictions = sv.Detections(
        xyxy=boxes, confidence=np.array([0.9]), class_id=classes, data=data
    )
    targets = sv.Detections(xyxy=boxes, class_id=classes, data=data)

    recall_metric = MeanAverageRecall(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
    recall_result = recall_metric.update(predictions, targets).compute()
    ```

- Added Smart Labels: when `smart_position` is set for [`LabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.LabelAnnotator), [`RichLabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator) or [`VertexLabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator), labels move to avoid overlapping others. ([#1625](https://github.com/roboflow/supervision/pull/1625))

    ```python
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread("image.jpg")

    label_annotator = sv.LabelAnnotator(smart_position=True)

    model = YOLO("yolo11m.pt")
    results = model(image)[0]
    detections = sv.Detections.from_ultralytics(results)

    annotated_frame = label_annotator.annotate(first_frame.copy(), detections)
    sv.plot_image(annotated_frame)
    ```

- Added the `metadata` variable to [`Detections`](https://supervision.roboflow.com/0.25.0/detection/core/#supervision.detection.core.Detections), storing custom data per-image rather than per-detected-object as `data` does, for example the source video path, camera model, or camera parameters. ([#1589](https://github.com/roboflow/supervision/pull/1589))

    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("yolov8m")

    result = model("image.png")[0]
    detections = sv.Detections.from_ultralytics(result)

    # Items in `data` must match length of detections
    object_ids = [num for num in range(len(detections))]
    detections.data["object_number"] = object_ids

    # Items in `metadata` can be of any length.
    detections.metadata["camera_model"] = "Luxonis OAK-D"
    ```

- Added a `py.typed` type hints metafile, signaling to type annotators and IDEs that type support is available. ([#1586](https://github.com/roboflow/supervision/pull/1586))

- `ByteTrack` no longer requires `detections` to have a `class_id` ([#1637](https://github.com/roboflow/supervision/pull/1637))

- `draw_line`, `draw_rectangle`, `draw_filled_rectangle`, `draw_polygon`, `draw_filled_polygon` and `PolygonZoneAnnotator` now comes with a default color ([#1591](https://github.com/roboflow/supervision/pull/1591))

- Dataset classes are treated as case-sensitive when merging multiple datasets. ([#1643](https://github.com/roboflow/supervision/pull/1643))

- Expanded [metrics documentation](https://supervision.roboflow.com/0.25.0/metrics/f1_score/) with example plots and printed results ([#1660](https://github.com/roboflow/supervision/pull/1660))

- Added usage example for polygon zone ([#1608](https://github.com/roboflow/supervision/pull/1608))

- Small improvements to error handling in polygons: ([#1602](https://github.com/roboflow/supervision/pull/1602))

- Updated [`ByteTrack`](https://supervision.roboflow.com/0.25.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) to remove shared variables between instances, previously requiring liberal use of `tracker.reset()`. ([#1603](https://github.com/roboflow/supervision/pull/1603)), ([#1528](https://github.com/roboflow/supervision/pull/1528))

- Fixed a bug where `class_agnostic` setting in `MeanAveragePrecision` would not work. ([#1577](https://github.com/roboflow/supervision/pull/1577)) hacktoberfest

- Large refactor of `ByteTrack`: STrack moved to separate class, removed superfluous `BaseTrack` class, removed unused variables ([#1603](https://github.com/roboflow/supervision/pull/1603))

- Large refactor of `RichLabelAnnotator`, matching its contents with `LabelAnnotator`. ([#1625](https://github.com/roboflow/supervision/pull/1625))

### 0.24.0 <small>Oct 4, 2024</small>

- Added [F1 score](https://supervision.roboflow.com/0.24.0/metrics/f1_score/#supervision.metrics.f1_score.F1Score) as a new metric for detection and segmentation. [#1521](https://github.com/roboflow/supervision/pull/1521)

    ```python
    import supervision as sv
    from supervision.metrics import F1Score

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    f1_metric = F1Score()
    f1_result = f1_metric.update(predictions, targets).compute()

    print(f1_result)
    print(f1_result.f1_50)
    print(f1_result.small_objects.f1_50)
    ```

- Added new cookbook: [Small Object Detection with SAHI](https://supervision.roboflow.com/0.24.0/notebooks/small-object-detection-with-sahi/), a guide to using [`InferenceSlicer`](https://supervision.roboflow.com/0.24.0/detection/tools/inference_slicer/) for small object detection. [#1483](https://github.com/roboflow/supervision/pull/1483)

- Added an [Embedded Workflow](https://roboflow.com/workflows), which allows you to [preview annotators](https://supervision.roboflow.com/0.24.0/detection/annotators/). [#1533](https://github.com/roboflow/supervision/pull/1533)

- Enhanced [`LineZoneAnnotator`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZoneAnnotator): labels now align with the line even when it's not horizontal. You can also disable the text background and draw labels off-center to minimize overlap for multiple [`LineZone`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) labels. [#854](https://github.com/roboflow/supervision/pull/854)

    ```python
    import supervision as sv
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    line_zone = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(50, 200))
    line_zone_annotator = sv.LineZoneAnnotator(
        text_orient_to_line=True, display_text_box=False, text_centered=False
    )

    annotated_frame = line_zone_annotator.annotate(
        frame=image.copy(), line_counter=line_zone
    )

    sv.plot_image(annotated_frame)
    ```

- Added per-class counting to [`LineZone`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) and introduced [`LineZoneAnnotatorMulticlass`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZoneAnnotatorMulticlass) to visualize per-class counts — tracks individual classes crossing a line, useful for traffic monitoring or crowd analysis. [#1555](https://github.com/roboflow/supervision/pull/1555)

    ```python
    import supervision as sv
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    line_zone = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(50, 200))
    line_zone_annotator = sv.LineZoneAnnotatorMulticlass()

    frame = line_zone_annotator.annotate(frame=image.copy(), line_zones=[line_zone])

    sv.plot_image(frame)
    ```

- Added [`from_easyocr`](https://supervision.roboflow.com/0.24.0/detection/core/#supervision.detection.core.Detections.from_easyocr), integrating results from [EasyOCR](https://github.com/JaidedAI/EasyOCR), an open-source OCR library, into the supervision framework. [#1515](https://github.com/roboflow/supervision/pull/1515)

    ```python
    import supervision as sv
    import easyocr
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    reader = easyocr.Reader(["en"])
    result = reader.readtext("<SOURCE_IMAGE_PATH>", paragraph=True)
    detections = sv.Detections.from_easyocr(result)

    box_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
    label_annotator = sv.LabelAnnotator(color_lookup=sv.ColorLookup.INDEX)

    annotated_image = image.copy()
    annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)

    sv.plot_image(annotated_image)
    ```

- Added [`oriented_box_iou_batch`](https://supervision.roboflow.com/0.24.0/detection/utils/#supervision.detection.utils.oriented_box_iou_batch) to `detection.utils` — computes Intersection over Union (IoU) for oriented or rotated bounding boxes (OBB). [#1502](https://github.com/roboflow/supervision/pull/1502)

    ```python
    import numpy as np

    boxes_true = np.array([[[1, 0], [0, 1], [3, 4], [4, 3]]])
    boxes_detection = np.array([[[1, 1], [2, 0], [4, 2], [3, 3]]])
    ious = sv.oriented_box_iou_batch(boxes_true, boxes_detection)
    print("IoU between true and detected boxes:", ious)
    ```

- Extended [`PolygonZoneAnnotator`](https://supervision.roboflow.com/0.24.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZoneAnnotator) with an opacity option for zone fill (adjustable transparency). [#1527](https://github.com/roboflow/supervision/pull/1527)

    ```python
    import cv2
    from ncnn.model_zoo import get_model
    import supervision as sv

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = get_model(
        "yolov8s",
        target_size=640,
        prob_threshold=0.5,
        nms_threshold=0.45,
        num_threads=4,
        use_gpu=True,
    )
    result = model(image)
    detections = sv.Detections.from_ncnn(result)
    ```

!!! failure "Removed"

    The `frame_resolution_wh` parameter in [`PolygonZone`](https://supervision.roboflow.com/0.24.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) has been removed.

!!! failure "Removed"

    Supervision installation methods `"headless"` and `"desktop"` were removed, as they are no longer needed. `pip install supervision[headless]` will install the base library and harmlessly warn of non-existent extras.

- Supervision now depends on `opencv-python` rather than `opencv-python-headless`. [#1530](https://github.com/roboflow/supervision/pull/1530)
- Fixed the COCO 101-point Average Precision algorithm to correctly interpolate precision, avoiding averaged-out intermediate values. [#1500](https://github.com/roboflow/supervision/pull/1500)

### 0.23.0 <small>Aug 28, 2024</small>

- Added [#930](https://github.com/roboflow/supervision/pull/930): `IconAnnotator`, a [new annotator](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.IconAnnotator) that draws an icon on each detection — useful for per-class icons.

    ```python
    import supervision as sv
    from inference import get_model

    image = "<SOURCE_IMAGE_PATH>"
    icon_dog = "<DOG_PNG_PATH>"
    icon_cat = "<CAT_PNG_PATH>"

    model = get_model(model_id="yolov8n-640")
    results = model.infer(image)[0]
    detections = sv.Detections.from_inference(results)

    icon_paths = []
    for class_name in detections.data["class_name"]:
        if class_name == "dog":
            icon_paths.append(icon_dog)
        elif class_name == "cat":
            icon_paths.append(icon_cat)
        else:
            icon_paths.append("")

    icon_annotator = sv.IconAnnotator()
    annotated_frame = icon_annotator.annotate(
        scene=image.copy(), detections=detections, icon_path=icon_paths
    )
    ```

- Added [#1385](https://github.com/roboflow/supervision/pull/1385): [`BackgroundOverlayAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.BackgroundOverlayAnnotator), that draws an overlay on the background images of the detections.

    ```python
    import cv2
    import supervision as sv
    from inference import get_model

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    model = get_model(model_id="yolov8n-640")
    results = model.infer(image)[0]
    detections = sv.Detections.from_inference(results)

    background_overlay_annotator = sv.BackgroundOverlayAnnotator()
    annotated_frame = background_overlay_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```

- Added [#1386](https://github.com/roboflow/supervision/pull/1386): Support for Transformers v5 functions in [`sv.Detections.from_transformers`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_transformers). This includes the `DetrImageProcessor` methods `post_process_object_detection`, `post_process_panoptic_segmentation`, `post_process_semantic_segmentation`, and `post_process_instance_segmentation`.

    ```python
    import torch
    import supervision as sv
    from PIL import Image
    from transformers import DetrImageProcessor, DetrForObjectDetection

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    image = Image.open("<SOURCE_IMAGE_PATH>")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    width, height = image.size
    target_size = torch.tensor([[height, width]])
    results = processor.post_process_object_detection(
        outputs=outputs, target_sizes=target_size
    )[0]
    detections = sv.Detections.from_transformers(
        transformers_results=results, id2label=model.config.id2label
    )
    ```

- Added [#1354](https://github.com/roboflow/supervision/pull/1354): Ultralytics SAM (Segment Anything Model) support in [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_ultralytics). [SAM2](https://sam2.metademolab.com/) was released during this update, and is already supported via [`sv.Detections.from_sam`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_sam).

    ```python
    import supervision as sv
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

    sam_model_reg = sam_model_registry[MODEL_TYPE]
    sam = sam_model_reg(checkpoint=CHECKPOINT_PATH).to(device=DEVICE)
    mask_generator = SamAutomaticMaskGenerator(sam)
    sam_result = mask_generator.generate(IMAGE)
    detections = sv.Detections.from_sam(sam_result=sam_result)
    ```

- Added [#1458](https://github.com/roboflow/supervision/pull/1458): `outline_color` options for [`TriangleAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.TriangleAnnotator) and [`DotAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.DotAnnotator).

- Added [#1409](https://github.com/roboflow/supervision/pull/1409): `text_color` option for [`VertexLabelAnnotator`](https://supervision.roboflow.com/0.23.0/keypoint/annotators/#supervision.keypoint.annotators.VertexLabelAnnotator) keypoint annotator.

- Changed [#1434](https://github.com/roboflow/supervision/pull/1434): [`InferenceSlicer`](https://supervision.roboflow.com/0.23.0/detection/tools/inference_slicer/) now features an `overlap_wh` parameter, making it easier to compute slice sizes when handling overlapping slices.

- Fixed [#1448](https://github.com/roboflow/supervision/pull/1448): Various annotator type issues have been resolved, supporting expanded error handling.

- Fixed [#1348](https://github.com/roboflow/supervision/pull/1348): Added a new method for [seeking to a specific video frame](https://supervision.roboflow.com/0.23.0/utils/video/#supervision.utils.video.get_video_frames_generator), for cases where traditional seeking fails. Enable with `iterative_seek=True`.

    ```python
    import supervision as sv

    for frame in sv.get_video_frames_generator(
        source_path="<SOURCE_VIDEO_PATH>", start=60, iterative_seek=True
    ):
        # process frame
        pass
    ```

- Fixed [#1424](https://github.com/roboflow/supervision/pull/1424): `plot_image` function now clearly indicates that the size is in inches.

!!! failure "Removed"

    The `track_buffer`, `track_thresh`, and `match_thresh` parameters in `ByteTrack` are deprecated and were removed as of `supervision-0.23.0`. Use `lost_track_buffer,` `track_activation_threshold`, and `minimum_matching_threshold` instead.

!!! failure "Removed"

    The `triggering_position` parameter in [`sv.PolygonZone`](detection/tools/polygon_zone.md/#supervision.detection.zones.polygon_zone.PolygonZone) was removed as of `supervision-0.23.0`. Use `triggering_anchors` instead.

!!! failure "Deprecated"

    `overlap_filter_strategy` in `InferenceSlicer.__init__` is deprecated and will be removed in `supervision-0.27.0`. Use `overlap_strategy` instead.

!!! failure "Deprecated"

    `overlap_ratio_wh` in `InferenceSlicer.__init__` is deprecated and will be removed in `supervision-0.27.0`. Use `overlap_wh` instead.

### 0.22.0 <small>Jul 12, 2024</small>

- Added [#1326](https://github.com/roboflow/supervision/pull/1326): [`sv.DetectionsDataset`](https://supervision.roboflow.com/0.22.0/datasets/core/#supervision.dataset.core.DetectionDataset) and [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.22.0/datasets/core/#supervision.dataset.core.ClassificationDataset) allowing to load the images into memory only when necessary (lazy loading).

!!! failure "Deprecated"

    Constructing `DetectionDataset` with parameter `images` as `Dict[str, np.ndarray]` is deprecated and will be removed in `supervision-0.26.0`. Please pass a list of paths `List[str]` instead.

!!! failure "Deprecated"

    The `DetectionDataset.images` property is deprecated and will be removed in `supervision-0.26.0`. Please loop over images with `for path, image, annotation in dataset:`, as that does not require loading all images into memory.

    ```python
    import roboflow
    from roboflow import Roboflow
    import supervision as sv

    roboflow.login()
    rf = Roboflow()

    project = rf.workspace("<WORKSPACE_ID>").project("<PROJECT_ID>")
    dataset = project.version("<PROJECT_VERSION>").download("coco")

    ds_train = sv.DetectionDataset.from_coco(
        images_directory_path=f"{dataset.location}/train",
        annotations_path=f"{dataset.location}/train/_annotations.coco.json",
    )

    path, image, annotation = ds_train[0]
    # loads image on demand
    # iterate to inspect all entries

    for path, image, annotation in ds_train:
        # loads image on demand
        pass
    ```

- Added [#1296](https://github.com/roboflow/supervision/pull/1296): [`sv.Detections.from_lmm`](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_lmm) now supports parsing results from the [Florence 2](https://huggingface.co/microsoft/Florence-2-large) model, a Large Multimodal Model (LMM) — includes detailed object detection, OCR with region proposals, segmentation, and more. Find out more in our [Colab notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-florence-2-on-detection-dataset.ipynb).

- Added [#1232](https://github.com/roboflow/supervision/pull/1232): keypoint detection support with Mediapipe — both [legacy](https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb) and [modern](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) pipelines. See [`sv.KeyPoints.from_mediapipe`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_mediapipe) for more.

- Added [#1316](https://github.com/roboflow/supervision/pull/1316): [`sv.KeyPoints.from_mediapipe`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_mediapipe) extended to support FaceMesh — processes face landmarks from both `FaceLandmarker` and legacy `FaceMesh`.

- Added [#1310](https://github.com/roboflow/supervision/pull/1310): [`sv.KeyPoints.from_detectron2`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_detectron2), a new `KeyPoints` method for extracting keypoints from the popular [Detectron 2](https://github.com/facebookresearch/detectron2) platform.

- Added [#1300](https://github.com/roboflow/supervision/pull/1300): [`sv.Detections.from_detectron2`](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_detectron2) now supports Detectron2 segmentation models — resulting masks work with [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.MaskAnnotator).

    ```python
    import supervision as sv
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    )
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    predictor = DefaultPredictor(cfg)

    result = predictor(image)
    detections = sv.Detections.from_detectron2(result)

    mask_annotator = sv.MaskAnnotator()
    annotated_frame = mask_annotator.annotate(scene=image.copy(), detections=detections)
    ```

- Added [#1277](https://github.com/roboflow/supervision/pull/1277): if you provide a font that supports symbols of a language, [`sv.RichLabelAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.LabelAnnotator.annotate) will draw them on your images.

    - Various annotators revised for correct in-place behavior with `numpy` arrays; fixed a bug where `sv.ColorAnnotator` filled boxes with solid color when used in-place.

        ```python
        import cv2
        import supervision as sv
        from inference import get_model

        image = cv2.imread("<SOURCE_IMAGE_PATH>")

        model = get_model(model_id="yolov8n-640")
        results = model.infer(image)[0]
        detections = sv.Detections.from_inference(results)

        rich_label_annotator = sv.RichLabelAnnotator(font_path="<TTF_FONT_PATH>")
        annotated_image = rich_label_annotator.annotate(
            scene=image.copy(), detections=detections
        )
        ```

- Added [#1227](https://github.com/roboflow/supervision/pull/1227): support for loading Oriented Bounding Box datasets in YOLO format.

    ```python
    import supervision as sv

    train_ds = sv.DetectionDataset.from_yolo(
        images_directory_path="/content/dataset/train/images",
        annotations_directory_path="/content/dataset/train/labels",
        data_yaml_path="/content/dataset/data.yaml",
        is_obb=True,
    )

    _, image, detections = train_ds[0]

    obb_annotator = OrientedBoxAnnotator()
    annotated_image = obb_annotator.annotate(scene=image.copy(), detections=detections)
    ```

- Fixed [#1312](https://github.com/roboflow/supervision/pull/1312): [`CropAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.TraceAnnotator.annotate).

!!! failure "Removed"

    `BoxAnnotator` was removed, however `BoundingBoxAnnotator` has been renamed to `BoxAnnotator`. Use a combination of [`BoxAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.BoxAnnotator) and [`LabelAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) to simulate old `BoundingBox` behavior.

!!! failure "Deprecated"

    The name `BoundingBoxAnnotator` has been deprecated and will be removed in `supervision-0.26.0`. It has been renamed to [`BoxAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.BoxAnnotator).

- Added [#975](https://github.com/roboflow/supervision/pull/975) 📝 New Cookbooks: serialize detections into [json](https://github.com/roboflow/supervision/blob/de896189b83a1f9434c0a37dd9192ee00d2a1283/docs/notebooks/serialise-detections-to-json.ipynb) and [csv](https://github.com/roboflow/supervision/blob/de896189b83a1f9434c0a37dd9192ee00d2a1283/docs/notebooks/serialise-detections-to-csv.ipynb).
- Added [#1290](https://github.com/roboflow/supervision/pull/1290): internal change — file utility functions now support both `str` and `pathlib` paths.
- Added [#1340](https://github.com/roboflow/supervision/pull/1340): Two new methods for converting between bounding box formats - [`xywh_to_xyxy`](https://supervision.roboflow.com/0.22.0/detection/utils/#supervision.detection.utils.xywh_to_xyxy) and [`xcycwh_to_xyxy`](https://supervision.roboflow.com/0.22.0/detection/utils/#supervision.detection.utils.xcycwh_to_xyxy)

!!! failure "Removed"

    `from_roboflow` method has been removed due to deprecation. Use [from_inference](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_inference) instead.

!!! failure "Removed"

    `Color.white()` has been removed due to deprecation. Use `color.WHITE` instead.

!!! failure "Removed"

    `Color.black()` has been removed due to deprecation. Use `color.BLACK` instead.

!!! failure "Removed"

    `Color.red()` has been removed due to deprecation. Use `color.RED` instead.

!!! failure "Removed"

    `Color.green()` has been removed due to deprecation. Use `color.GREEN` instead.

!!! failure "Removed"

    `Color.blue()` has been removed due to deprecation. Use `color.BLUE` instead.

!!! failure "Removed"

    `ColorPalette.default()` has been removed due to deprecation. Use [ColorPalette.DEFAULT](https://supervision.roboflow.com/0.22.0/utils/draw/#supervision.draw.color.ColorPalette.DEFAULT) instead.

!!! failure "Removed"

    `FPSMonitor.__call__` has been removed due to deprecation. Use the attribute [FPSMonitor.fps](https://supervision.roboflow.com/0.22.0/utils/video/#supervision.utils.video.FPSMonitor.fps) instead.

### 0.21.0 <small>Jun 5, 2024</small>

- Added [#500](https://github.com/roboflow/supervision/pull/500): [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.21.0/detection/core/#supervision.detection.core.Detections.with_nmm) to perform non-maximum merging on the current set of object detections.

- Added [#1221](https://github.com/roboflow/supervision/pull/1221): [`sv.Detections.from_lmm`](https://supervision.roboflow.com/0.21.0/detection/core/#supervision.detection.core.Detections.from_lmm) to parse Large Multimodal Model (LMM) text results into [`sv.Detections`](https://supervision.roboflow.com/0.21.0/detection/core/). Currently supports only [PaliGemma](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-paligemma-on-detection-dataset.ipynb) result parsing.

    ```python
    import supervision as sv

    paligemma_result = "<loc0256><loc0256><loc0768><loc0768> cat"
    detections = sv.Detections.from_lmm(
        sv.LMM.PALIGEMMA,
        paligemma_result,
        resolution_wh=(1000, 1000),
        classes=["cat", "dog"],
    )
    detections.xyxy
    # array([[250., 250., 750., 750.]])

    detections.class_id
    # array([0])
    ```

- Added [#1236](https://github.com/roboflow/supervision/pull/1236): [`sv.VertexLabelAnnotator`](https://supervision.roboflow.com/0.21.0/keypoint/annotators/#supervision.keypoint.annotators.EdgeAnnotator.annotate) allowing to annotate every vertex of a keypoint skeleton with custom text and color.

    ```python
    import supervision as sv

    image = ...
    key_points = sv.KeyPoints(...)

    edge_annotator = sv.EdgeAnnotator(color=sv.Color.GREEN, thickness=5)
    annotated_frame = edge_annotator.annotate(scene=image.copy(), key_points=key_points)
    ```

- Added [#1147](https://github.com/roboflow/supervision/pull/1147): [`sv.KeyPoints.from_inference`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_inference) allowing to create [`sv.KeyPoints`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints) from [Inference](https://github.com/roboflow/inference) result.

- Added [#1138](https://github.com/roboflow/supervision/pull/1138): [`sv.KeyPoints.from_yolo_nas`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_yolo_nas) allowing to create [`sv.KeyPoints`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints) from [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md) result.

- Added [#1163](https://github.com/roboflow/supervision/pull/1163): [`sv.mask_to_rle`](https://supervision.roboflow.com/0.21.0/datasets/utils/#supervision.dataset.utils.rle_to_mask) and [`sv.rle_to_mask`](https://supervision.roboflow.com/0.21.0/datasets/utils/#supervision.dataset.utils.rle_to_mask) allowing for easy conversion between mask and rle formats.

- Changed [#1236](https://github.com/roboflow/supervision/pull/1236): [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.21.0/detection/tools/inference_slicer/) allowing to select overlap filtering strategy (`NONE`, `NON_MAX_SUPPRESSION` and `NON_MAX_MERGE`).

- Changed [#1178](https://github.com/roboflow/supervision/pull/1178): [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.21.0/detection/tools/inference_slicer/) adding instance segmentation model support.

    ```python
    import cv2
    import numpy as np
    import supervision as sv
    from inference import get_model

    model = get_model(model_id="yolov8x-seg-640")
    image = cv2.imread("<SOURCE_IMAGE_PATH>")


    def callback(image_slice: np.ndarray) -> sv.Detections:
        results = model.infer(image_slice)[0]
        return sv.Detections.from_inference(results)


    slicer = sv.InferenceSlicer(callback=callback)
    detections = slicer(image)

    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated_image = mask_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    ```

- Changed [#1228](https://github.com/roboflow/supervision/pull/1228): [`sv.LineZone`](https://supervision.roboflow.com/0.21.0/detection/tools/line_zone/) making it 10-20 times faster, depending on the use case.

- Changed [#1163](https://github.com/roboflow/supervision/pull/1163): [`sv.DetectionDataset.from_coco`](https://supervision.roboflow.com/0.21.0/datasets/core/#supervision.dataset.core.DetectionDataset.from_coco) and [`sv.DetectionDataset.as_coco`](https://supervision.roboflow.com/0.21.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) adding support for run-length encoding (RLE) mask format.

### 0.20.0 <small>April 24, 2024</small>

- Added [#1128](https://github.com/roboflow/supervision/pull/1128): [`sv.KeyPoints`](https://supervision.roboflow.com/0.20.0/keypoint/core/#supervision.keypoint.core.KeyPoints) to provide initial support for pose estimation and broader keypoint detection models.

- Added [#1128](https://github.com/roboflow/supervision/pull/1128): [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.20.0/keypoint/annotators/#supervision.keypoint.annotators.EdgeAnnotator) and [`sv.VertexAnnotator`](https://supervision.roboflow.com/0.20.0/keypoint/annotators/#supervision.keypoint.annotators.VertexAnnotator) to enable rendering of results from keypoint detection models.

    ```python
    import cv2
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = YOLO("yolov8l-pose")

    result = model(image, verbose=False)[0]
    keypoints = sv.KeyPoints.from_ultralytics(result)

    edge_annotators = sv.EdgeAnnotator(color=sv.Color.GREEN, thickness=5)
    annotated_image = edge_annotators.annotate(image.copy(), keypoints)
    ```

- Changed [#1037](https://github.com/roboflow/supervision/pull/1037): [`sv.LabelAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.LabelAnnotator) by adding a `corner_radius` argument to round the corners of the bounding box.

- Changed [#1109](https://github.com/roboflow/supervision/pull/1109): [`sv.PolygonZone`](https://supervision.roboflow.com/0.20.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) so the `frame_resolution_wh` argument is no longer required to initialize it.

!!! failure "Deprecated"

    The `frame_resolution_wh` parameter in `sv.PolygonZone` is deprecated and will be removed in `supervision-0.24.0`.

- Changed [#1084](https://github.com/roboflow/supervision/pull/1084): [`sv.get_polygon_center`](https://supervision.roboflow.com/0.20.0/utils/geometry/#supervision.geometry.utils.get_polygon_center) to calculate a more accurate polygon centroid.

- Changed [#1069](https://github.com/roboflow/supervision/pull/1069): [`sv.Detections.from_transformers`](https://supervision.roboflow.com/0.20.0/detection/core/#supervision.detection.core.Detections.from_transformers) by adding support for Transformers segmentation models and extract class names values.

    ```python
    import torch
    import supervision as sv
    from PIL import Image
    from transformers import DetrImageProcessor, DetrForSegmentation

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50-panoptic")
    model = DetrForSegmentation.from_pretrained("facebook/detr-resnet-50-panoptic")

    image = Image.open("<SOURCE_IMAGE_PATH>")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    width, height = image.size
    target_size = torch.tensor([[height, width]])
    results = processor.post_process_segmentation(
        outputs=outputs, target_sizes=target_size
    )[0]
    detections = sv.Detections.from_transformers(results, id2label=model.config.id2label)

    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)

    annotated_image = mask_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    ```

- Fixed [#787](https://github.com/roboflow/supervision/pull/787): [`sv.ByteTrack.update_with_detections`](https://supervision.roboflow.com/0.20.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack.update_with_detections) which removed segmentation masks while tracking; `ByteTrack` now works alongside segmentation models.

### 0.19.0 <small>March 15, 2024</small>

- Added [#818](https://github.com/roboflow/supervision/pull/818): [`sv.CSVSink`](https://supervision.roboflow.com/0.19.0/detection/tools/save_detections/#supervision.detection.tools.csv_sink.CSVSink) allowing for the straightforward saving of image, video, or stream inference results in a `.csv` file.

    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("<SOURCE_MODEL_PATH>")
    csv_sink = sv.CSVSink("<RESULT_CSV_FILE_PATH>")
    frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

    with csv_sink:
        for frame in frames_generator:
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            csv_sink.append(detections, custom_data={"<CUSTOM_LABEL>": "<CUSTOM_DATA>"})
    ```

- Added [#819](https://github.com/roboflow/supervision/pull/819): [`sv.JSONSink`](https://supervision.roboflow.com/0.19.0/detection/tools/save_detections/#supervision.detection.tools.json_sink.JSONSink) allowing for the straightforward saving of image, video, or stream inference results in a `.json` file.

    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("<SOURCE_MODEL_PATH>")
    json_sink = sv.JSONSink("<RESULT_JSON_FILE_PATH>")
    frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

    with json_sink:
        for frame in frames_generator:
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            json_sink.append(detections, custom_data={"<CUSTOM_LABEL>": "<CUSTOM_DATA>"})
    ```

- Added [#847](https://github.com/roboflow/supervision/pull/847): [`sv.mask_iou_batch`](https://supervision.roboflow.com/0.19.0/detection/utils/#supervision.detection.utils.mask_iou_batch) allowing to compute Intersection over Union (IoU) of two sets of masks.

- Added [#847](https://github.com/roboflow/supervision/pull/847): [`sv.mask_non_max_suppression`](https://supervision.roboflow.com/0.19.0/detection/utils/#supervision.detection.utils.mask_non_max_suppression) allowing to perform Non-Maximum Suppression (NMS) on segmentation predictions.

- Added [#888](https://github.com/roboflow/supervision/pull/888): [`sv.CropAnnotator`](https://supervision.roboflow.com/0.19.0/annotators/#supervision.annotators.core.CropAnnotator) allowing users to annotate the scene with scaled-up crops of detections.

    ```python
    import cv2
    import supervision as sv
    from inference import get_model

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = get_model(model_id="yolov8n-640")

    result = model.infer(image)[0]
    detections = sv.Detections.from_inference(result)

    crop_annotator = sv.CropAnnotator()
    annotated_frame = crop_annotator.annotate(scene=image.copy(), detections=detections)
    ```

- Changed [#827](https://github.com/roboflow/supervision/pull/827): [`sv.ByteTrack.reset`](https://supervision.roboflow.com/0.19.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack.reset) allowing users to clear trackers state, enabling the processing of multiple video files in sequence.

- Changed [#802](https://github.com/roboflow/supervision/pull/802): [`sv.LineZoneAnnotator`](https://supervision.roboflow.com/0.19.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) allowing to hide in/out count using `display_in_count` and `display_out_count` properties.

- Changed [#787](https://github.com/roboflow/supervision/pull/787): [`sv.ByteTrack`](https://supervision.roboflow.com/0.19.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) input arguments and docstrings updated to improve readability and ease of use.

!!! failure "Deprecated"

    The `track_buffer`, `track_thresh`, and `match_thresh` parameters in `sv.ByteTrack` are deprecated and will be removed in `supervision-0.23.0`. Use `lost_track_buffer,` `track_activation_threshold`, and `minimum_matching_threshold` instead.

- Changed [#910](https://github.com/roboflow/supervision/pull/910): [`sv.PolygonZone`](https://supervision.roboflow.com/0.19.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) to now accept a list of specific box anchors that must be in zone for a detection to be counted.

!!! failure "Deprecated"

    The `triggering_position ` parameter in `sv.PolygonZone` is deprecated and will be removed in `supervision-0.23.0`. Use `triggering_anchors` instead.

- Changed [#875](https://github.com/roboflow/supervision/pull/875): annotators adding support for Pillow images — all supervision Annotators now accept an image as either a numpy array or a Pillow Image, auto-detect its type, and return the output in the same format as the input.
- Fixed [#944](https://github.com/roboflow/supervision/pull/944): [`sv.DetectionsSmoother`](https://supervision.roboflow.com/0.19.0/detection/tools/smoother/#supervision.detection.tools.smoother.DetectionsSmoother) removing `tracking_id` from `sv.Detections`.

### 0.18.0 <small>January 25, 2024</small>

- Added [#720](https://github.com/roboflow/supervision/pull/720): [`sv.PercentageBarAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#percentagebarannotator) allowing to annotate images and videos with percentage values representing confidence or other custom property.

    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    percentage_bar_annotator = sv.PercentageBarAnnotator()
    annotated_frame = percentage_bar_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```

- Added [#702](https://github.com/roboflow/supervision/pull/702): [`sv.RoundBoxAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#roundboxannotator) allowing to annotate images and videos with rounded corners bounding boxes.

- Added [#770](https://github.com/roboflow/supervision/pull/770): [`sv.OrientedBoxAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#orientedboxannotator) allowing to annotate images and videos with OBB (Oriented Bounding Boxes).

    ```python
    import cv2
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = YOLO("yolov8n-obb.pt")

    result = model(image)[0]
    detections = sv.Detections.from_ultralytics(result)

    oriented_box_annotator = sv.OrientedBoxAnnotator()
    annotated_frame = oriented_box_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```

- Added [#696](https://github.com/roboflow/supervision/pull/696): [`sv.DetectionsSmoother`](https://supervision.roboflow.com/0.18.0/detection/tools/smoother/#detection-smoother) allowing for smoothing detections over multiple frames in video tracking.

- Added [#769](https://github.com/roboflow/supervision/pull/769): [`sv.ColorPalette.from_matplotlib`](https://supervision.roboflow.com/0.18.0/draw/color/#supervision.draw.color.ColorPalette.from_matplotlib) allowing users to create a `sv.ColorPalette` instance from a Matplotlib color palette.

    ```python
    import supervision as sv

    sv.ColorPalette.from_matplotlib("viridis", 5)
    # ColorPalette(colors=[Color(r=68, g=1, b=84), Color(r=59, g=82, b=139), ...])
    ```

- Changed [#770](https://github.com/roboflow/supervision/pull/770): [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.18.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) adding support for OBB (Oriented Bounding Boxes).

- Changed [#735](https://github.com/roboflow/supervision/pull/735): [`sv.LineZone`](https://supervision.roboflow.com/0.18.0/detection/tools/line_zone/#linezone) to now accept a list of specific box anchors that must cross the line for a detection to be counted — a single anchor such as `sv.Position.BOTTOM_CENTER`, or any combination defined as `List[sv.Position]`, instead of requiring all four box corners.

- Changed [#756](https://github.com/roboflow/supervision/pull/756): [`sv.Color`](https://supervision.roboflow.com/0.18.0/draw/color/#color)'s and [`sv.ColorPalette`](https://supervision.roboflow.com/0.18.0/draw/color/#colorpalette)'s method of accessing predefined colors, transitioning from a function-based approach (`sv.Color.red()`) to a property-based method (`sv.Color.RED`).

!!! failure "Deprecated"

    `sv.ColorPalette.default()` is deprecated and will be removed in `supervision-0.22.0`. Use `sv.ColorPalette.DEFAULT` instead.

- Changed [#769](https://github.com/roboflow/supervision/pull/769): [`sv.ColorPalette.DEFAULT`](https://supervision.roboflow.com/0.18.0/draw/color/#colorpalette) value, giving users a more extensive set of annotation colors.
- Changed [#677](https://github.com/roboflow/supervision/pull/677): `sv.Detections.from_roboflow` to [`sv.Detections.from_inference`](https://supervision.roboflow.com/0.18.0/detection/core/#supervision.detection.core.Detections.from_inference) streamlining its functionality to be compatible with both the both [inference](https://github.com/roboflow/inference) pip package and the Robloflow [hosted API](https://docs.roboflow.com/deploy/hosted-api).

!!! failure "Deprecated"

    `Detections.from_roboflow()` is deprecated and will be removed in `supervision-0.22.0`. Use `Detections.from_inference` instead.

- Fixed [#735](https://github.com/roboflow/supervision/pull/735): [`sv.LineZone`](https://supervision.roboflow.com/0.18.0/detection/tools/line_zone/#linezone) functionality to accurately update the counter when an object crosses a line from any direction, including from the side — enabling more precise tracking and analytics, such as calculating individual in/out counts for each lane on the road.

### 0.17.0 <small>December 06, 2023</small>

- Added [#633](https://github.com/roboflow/supervision/pull/633): [`sv.PixelateAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.PixelateAnnotator) allowing to pixelate objects on images and videos.

- Added [#652](https://github.com/roboflow/supervision/pull/652): [`sv.TriangleAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.TriangleAnnotator) allowing to annotate images and videos with triangle markers.

- Added [#602](https://github.com/roboflow/supervision/pull/602): [`sv.PolygonAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.PolygonAnnotator) allowing to annotate images and videos with segmentation mask outline.

    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    polygon_annotator = sv.PolygonAnnotator()
    annotated_frame = polygon_annotator.annotate(scene=image.copy(), detections=detections)
    ```

- Added [#476](https://github.com/roboflow/supervision/pull/476): [`sv.assets`](https://supervision.roboflow.com/0.18.0/assets/) allowing download of video files that you can use in your demos.

    ```python
    from supervision.assets import download_assets, VideoAssets

    download_assets(VideoAssets.VEHICLES)
    # "vehicles.mp4"
    ```

- Added [#605](https://github.com/roboflow/supervision/pull/605): [`Position.CENTER_OF_MASS`](https://supervision.roboflow.com/0.17.0/geometry/core/#position) allowing to place labels in center of mass of segmentation masks.

- Added [#651](https://github.com/roboflow/supervision/pull/651): [`sv.scale_boxes`](https://supervision.roboflow.com/0.17.0/detection/utils/#supervision.detection.utils.scale_boxes) allowing to scale [`sv.Detections.xyxy`](https://supervision.roboflow.com/0.17.0/detection/core/#supervision.detection.core.Detections) values.

- Added [#637](https://github.com/roboflow/supervision/pull/637): [`sv.calculate_dynamic_text_scale`](https://supervision.roboflow.com/0.17.0/draw/utils/#supervision.draw.utils.calculate_dynamic_text_scale) and [`sv.calculate_dynamic_line_thickness`](https://supervision.roboflow.com/0.17.0/draw/utils/#supervision.draw.utils.calculate_dynamic_line_thickness) allowing text scale and line thickness to match image resolution.

- Added [#620](https://github.com/roboflow/supervision/pull/620): [`sv.Color.as_hex`](https://supervision.roboflow.com/0.17.0/draw/color/#supervision.draw.color.Color.as_hex) allowing to extract color value in HEX format.

- Added [#572](https://github.com/roboflow/supervision/pull/572): [`sv.Classifications.from_timm`](https://supervision.roboflow.com/0.17.0/classification/core/#supervision.classification.core.Classifications.from_timm) allowing to load classification result from [timm](https://huggingface.co/docs/hub/timm) models.

- Added [#478](https://github.com/roboflow/supervision/pull/478): [`sv.Classifications.from_clip`](https://supervision.roboflow.com/0.17.0/classification/core/#supervision.classification.core.Classifications.from_clip) allowing to load classification result from [clip](https://github.com/openai/clip) model.

- Added [#571](https://github.com/roboflow/supervision/pull/571): [`sv.Detections.from_azure_analyze_image`](https://supervision.roboflow.com/0.17.0/detection/core/#supervision.detection.core.Detections.from_azure_analyze_image) allowing to load detection results from [Azure Image Analysis](https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/concept-object-detection-40).

- Changed [#646](https://github.com/roboflow/supervision/pull/646): `sv.BoxMaskAnnotator` renaming it to [`sv.ColorAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.ColorAnnotator).

- Changed [#606](https://github.com/roboflow/supervision/pull/606): [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.MaskAnnotator) to make it **5x faster**.

- Fixed [#584](https://github.com/roboflow/supervision/pull/584): [`sv.DetectionDataset.from_yolo`](https://supervision.roboflow.com/0.17.0/datasets/#supervision.dataset.core.DetectionDataset.from_yolo) to ignore empty lines in annotation files.

- Fixed [#555](https://github.com/roboflow/supervision/pull/555): [`sv.BlurAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.BlurAnnotator) to trim negative coordinates before bluring detections.

- Fixed [#511](https://github.com/roboflow/supervision/pull/511): [`sv.TraceAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.TraceAnnotator) to respect trace position.

### 0.16.0 <small>October 19, 2023</small>

- Added [#422](https://github.com/roboflow/supervision/pull/422): [`sv.BoxMaskAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.BoxMaskAnnotator) allowing to annotate images and videos with mox masks.

- Added [#433](https://github.com/roboflow/supervision/pull/433): [`sv.HaloAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.HaloAnnotator) allowing to annotate images and videos with halo effect.

    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    halo_annotator = sv.HaloAnnotator()
    annotated_frame = halo_annotator.annotate(scene=image.copy(), detections=detections)
    ```

- Added [#466](https://github.com/roboflow/supervision/pull/466): [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.HeatMapAnnotator) allowing to annotate videos with heat maps.

- Added [#492](https://github.com/roboflow/supervision/pull/492): [`sv.DotAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.DotAnnotator) allowing to annotate images and videos with dots.

- Added [#449](https://github.com/roboflow/supervision/pull/449): [`sv.draw_image`](https://supervision.roboflow.com/0.16.0/draw/utils/#supervision.draw.utils.draw_image) allowing to draw an image onto a given scene with specified opacity and dimensions.

- Added [#280](https://github.com/roboflow/supervision/pull/280): [`sv.FPSMonitor`](https://supervision.roboflow.com/0.16.0/utils/video/#supervision.utils.video.FPSMonitor) for monitoring frames per second (FPS) to benchmark latency.

- Added [#454](https://github.com/roboflow/supervision/pull/454): 🤗 Hugging Face Annotators space.

- Changed [#482](https://github.com/roboflow/supervision/pull/482): [`sv.LineZone.trigger`](https://supervision.roboflow.com/0.16.0/detection/tools/line_zone/#supervision.detection.line_counter.LineZone.trigger) now returns `Tuple[np.ndarray, np.ndarray]` — the first array indicates detections that crossed the line from outside to inside, the second from inside to outside.

- Changed [#465](https://github.com/roboflow/supervision/pull/465): Annotator argument name from `color_map: str` to `color_lookup: ColorLookup` enum to increase type safety.

- Changed [#426](https://github.com/roboflow/supervision/pull/426): [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.MaskAnnotator) allowing 2x faster annotation.

- Fixed [#477](https://github.com/roboflow/supervision/pull/477): Poetry env definition allowing proper local installation.

- Fixed [#430](https://github.com/roboflow/supervision/pull/430): [`sv.ByteTrack`](https://supervision.roboflow.com/0.16.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) to return `np.array([], dtype=int)` when `svDetections` is empty.

!!! failure "Deprecated"

    `sv.Detections.from_yolov8` and `sv.Classifications.from_yolov8` as those are now replaced by [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.16.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) and [`sv.Classifications.from_ultralytics`](https://supervision.roboflow.com/0.16.0/classification/core/#supervision.classification.core.Classifications.from_ultralytics).

### 0.15.0 <small>October 5, 2023</small>

- Added [#170](https://github.com/roboflow/supervision/pull/170): [`sv.BoundingBoxAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BoundingBoxAnnotator) allowing to annotate images and videos with bounding boxes.

- Added [#170](https://github.com/roboflow/supervision/pull/170): [`sv.BoxCornerAnnotator `](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BoxCornerAnnotator) allowing to annotate images and videos with just bounding box corners.

- Added [#170](https://github.com/roboflow/supervision/pull/170): [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.MaskAnnotator) allowing to annotate images and videos with segmentation masks.

- Added [#170](https://github.com/roboflow/supervision/pull/170): [`sv.EllipseAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.EllipseAnnotator) allowing to annotate images and videos with ellipses (sports game style).

- Added [#386](https://github.com/roboflow/supervision/pull/386): [`sv.CircleAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.CircleAnnotator) allowing to annotate images and videos with circles.

- Added [#354](https://github.com/roboflow/supervision/pull/354): [`sv.TraceAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.TraceAnnotator) allowing to draw path of moving objects on videos.

- Added [#405](https://github.com/roboflow/supervision/pull/405): [`sv.BlurAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BlurAnnotator) allowing to blur objects on images and videos.

    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    bounding_box_annotator = sv.BoundingBoxAnnotator()
    annotated_frame = bounding_box_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```

- Added [#354](https://github.com/roboflow/supervision/pull/354): Supervision usage [example](https://github.com/roboflow/supervision/tree/develop/examples/traffic_analysis). You can now learn how to perform traffic flow analysis with Supervision.

- Changed [#399](https://github.com/roboflow/supervision/pull/399): [`sv.Detections.from_roboflow`](https://supervision.roboflow.com/0.15.0/detection/core/#supervision.detection.core.Detections.from_roboflow) now does not require `class_list` to be specified. The `class_id` value can be extracted directly from the [inference](https://github.com/roboflow/inference) response.

- Changed [#381](https://github.com/roboflow/supervision/pull/381): [`sv.VideoSink`](https://supervision.roboflow.com/0.15.0/utils/video/#videosink) now allows to customize the output codec.

- Changed [#361](https://github.com/roboflow/supervision/pull/361): [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.15.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) can now operate in multithreading mode.

- Fixed [#348](https://github.com/roboflow/supervision/pull/348): [`sv.Detections.from_deepsparse`](https://supervision.roboflow.com/0.15.0/detection/core/#supervision.detection.core.Detections.from_deepsparse) to allow processing empty [deepsparse](https://github.com/neuralmagic/deepsparse) result object.

### 0.14.0 <small>August 31, 2023</small>

- Added [#282](https://github.com/roboflow/supervision/pull/282): support for SAHI inference technique with [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.14.0/detection/tools/inference_slicer).

    ```python
    import cv2
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread(SOURCE_IMAGE_PATH)
    model = YOLO(...)


    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = model(image_slice)[0]
        return sv.Detections.from_ultralytics(result)


    slicer = sv.InferenceSlicer(callback=callback)

    detections = slicer(image)
    ```

- Added [#297](https://github.com/roboflow/supervision/pull/297): [`Detections.from_deepsparse`](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_deepsparse) to enable seamless integration with [DeepSparse](https://github.com/neuralmagic/deepsparse) framework.

- Added [#281](https://github.com/roboflow/supervision/pull/281): [`sv.Classifications.from_ultralytics`](https://supervision.roboflow.com/0.14.0/classification/core/#supervision.classification.core.Classifications.from_ultralytics) to enable seamless integration with [Ultralytics](https://github.com/ultralytics/ultralytics) framework. This will enable you to use supervision with all [models](https://docs.ultralytics.com/models/) that Ultralytics supports.

!!! failure "Deprecated"

    [sv.Detections.from_yolov8](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_yolov8) and [sv.Classifications.from_yolov8](https://supervision.roboflow.com/0.14.0/classification/core/#supervision.classification.core.Classifications.from_yolov8) are now deprecated and will be removed with `supervision-0.16.0` release.

- Added [#341](https://github.com/roboflow/supervision/pull/341): First supervision usage example script showing how to detect and track objects on video using YOLOv8 + Supervision.
- Changed [#296](https://github.com/roboflow/supervision/pull/296): [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.14.0/dataset/core/#supervision.dataset.core.ClassificationDataset) and [`sv.DetectionDataset`](https://supervision.roboflow.com/0.14.0/dataset/core/#supervision.dataset.core.DetectionDataset) now use image path (not image name) as dataset keys.
- Fixed [#300](https://github.com/roboflow/supervision/pull/300): [`Detections.from_roboflow`](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_roboflow) to filter out polygons with less than 3 points.

### 0.13.0 <small>August 8, 2023</small>

- Added [#236](https://github.com/roboflow/supervision/pull/236): support for mean average precision (mAP) for object detection models with [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.13.0/metrics/detection/#meanaverageprecision).

    ```python
    import supervision as sv
    from ultralytics import YOLO

    dataset = sv.DetectionDataset.from_yolo(...)

    model = YOLO(...)


    def callback(image: np.ndarray) -> sv.Detections:
        result = model(image)[0]
        return sv.Detections.from_yolov8(result)


    mean_average_precision = sv.MeanAveragePrecision.benchmark(
        dataset=dataset, callback=callback
    )

    mean_average_precision.map50_95
    # 0.433
    ```

- Added [#256](https://github.com/roboflow/supervision/pull/256): support for ByteTrack for object tracking with [`sv.ByteTrack`](https://supervision.roboflow.com/0.13.0/tracker/core/#bytetrack).

- Added [#222](https://github.com/roboflow/supervision/pull/222): [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) to enable seamless integration with [Ultralytics](https://github.com/ultralytics/ultralytics) framework. This will enable you to use `supervision` with all [models](https://docs.ultralytics.com/models/) that Ultralytics supports.

!!! failure "Deprecated"

    [`sv.Detections.from_yolov8`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_yolov8) is now deprecated and will be removed with `supervision-0.15.0` release.

- Added [#191](https://github.com/roboflow/supervision/pull/191): [`sv.Detections.from_paddledet`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_paddledet) to enable seamless integration with [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) framework.
- Added [#245](https://github.com/roboflow/supervision/pull/245): support for loading PASCAL VOC segmentation datasets with [`sv.DetectionDataset.`](https://supervision.roboflow.com/0.13.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_pascal_voc).

### 0.12.0 <small>July 24, 2023</small>

!!! failure "Python 3.7. Support Terminated"

    With the `supervision-0.12.0` release, we are terminating official support for Python 3.7.

- Added [#177](https://github.com/roboflow/supervision/pull/177): initial support for object detection model benchmarking with [`sv.ConfusionMatrix`](https://supervision.roboflow.com/0.12.0/metrics/detection/#confusionmatrix).

    ```python
    import supervision as sv
    from ultralytics import YOLO

    dataset = sv.DetectionDataset.from_yolo(...)

    model = YOLO(...)


    def callback(image: np.ndarray) -> sv.Detections:
        result = model(image)[0]
        return sv.Detections.from_yolov8(result)


    confusion_matrix = sv.ConfusionMatrix.benchmark(dataset=dataset, callback=callback)

    confusion_matrix.matrix
    # array([
    #     [0., 0., 0., 0.],
    #     [0., 1., 0., 1.],
    #     [0., 1., 1., 0.],
    #     [1., 1., 0., 0.]
    # ])
    ```

- Added [#173](https://github.com/roboflow/supervision/pull/173): [`Detections.from_mmdetection`](https://supervision.roboflow.com/0.12.0/detection/core/#supervision.detection.core.Detections.from_mmdetection) to enable seamless integration with [MMDetection](https://github.com/open-mmlab/mmdetection) framework.

- Added [#130](https://github.com/roboflow/supervision/issues/130): ability to [install](https://supervision.roboflow.com/) package in `headless` or `desktop` mode.

- Changed [#180](https://github.com/roboflow/supervision/pull/180): packing method from `setup.py` to `pyproject.toml`.

- Fixed [#188](https://github.com/roboflow/supervision/issues/188): [`sv.DetectionDataset.from_cooc`](https://supervision.roboflow.com/0.12.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_coco) can't be loaded when there are images without annotations.

- Fixed [#226](https://github.com/roboflow/supervision/issues/226): [`sv.DetectionDataset.from_yolo`](https://supervision.roboflow.com/0.12.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_yolo) can't load background instances.

### 0.11.1 <small>June 29, 2023</small>

- Fixed [#165](https://github.com/roboflow/supervision/pull/165): [`as_folder_structure`](https://supervision.roboflow.com/0.11.1/dataset/core/#supervision.dataset.core.ClassificationDataset.as_folder_structure) fails to save [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.11.1/dataset/core/#classificationdataset) when it is result of inference.

### 0.11.0 <small>June 28, 2023</small>

- Added [#150](https://github.com/roboflow/supervision/pull/150): ability to load and save [`sv.DetectionDataset`](https://supervision.roboflow.com/0.11.0/dataset/core/#detectiondataset) in COCO format using [`as_coco`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.as_coco) and [`from_coco`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_coco) methods.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset.from_coco(images_directory_path="...", annotations_path="...")

    ds.as_coco(images_directory_path="...", annotations_path="...")
    ```

- Added [#158](https://github.com/roboflow/supervision/pull/158): ability to merge multiple [`sv.DetectionDataset`](https://supervision.roboflow.com/0.11.0/dataset/core/#detectiondataset) together using [`merge`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.merge) method.

    ```python
    import supervision as sv

    ds_1 = sv.DetectionDataset(...)
    len(ds_1)
    # 100
    ds_1.classes
    # ['dog', 'person']

    ds_2 = sv.DetectionDataset(...)
    len(ds_2)
    # 200
    ds_2.classes
    # ['cat']

    ds_merged = sv.DetectionDataset.merge([ds_1, ds_2])
    len(ds_merged)
    # 300
    ds_merged.classes
    # ['cat', 'dog', 'person']
    ```

- Added [#162](https://github.com/roboflow/supervision/pull/162): additional `start` and `end` arguments to [`sv.get_video_frames_generator`](https://supervision.roboflow.com/0.11.0/utils/video/#get_video_frames_generator) allowing to generate frames only for a selected part of the video.

- Fixed [#157](https://github.com/roboflow/supervision/pull/157): incorrect loading of YOLO dataset class names from `data.yaml`.

### 0.10.0 <small>June 14, 2023</small>

- Added [#125](https://github.com/roboflow/supervision/pull/125): ability to load and save [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.10.0/dataset/core/#classificationdataset) in a folder structure format.

    ```python
    import supervision as sv

    cs = sv.ClassificationDataset.from_folder_structure(root_directory_path="...")

    cs.as_folder_structure(root_directory_path="...")
    ```

- Added [#125](https://github.com/roboflow/supervision/pull/125): support for [`sv.ClassificationDataset.split`](https://supervision.roboflow.com/0.10.0/dataset/core/#supervision.dataset.core.ClassificationDataset.split), dividing `sv.ClassificationDataset` into two parts.

- Added [#110](https://github.com/roboflow/supervision/pull/110): ability to extract masks from Roboflow API results using [`sv.Detections.from_roboflow`](https://supervision.roboflow.com/0.10.0/detection/core/#supervision.detection.core.Detections.from_roboflow).

- Added [commit hash](https://github.com/roboflow/supervision/commit/d000292eb2f2342544e0947b65528082e60fb8d6): Supervision Quickstart [notebook](https://colab.research.google.com/github/roboflow/supervision/blob/main/demo.ipynb) covering Detection, Dataset and Video APIs.

- Changed [#135](https://github.com/roboflow/supervision/pull/135): `sv.get_video_frames_generator` documentation to better describe actual behavior.

### 0.9.0 <small>June 7, 2023</small>

- Added [#118](https://github.com/roboflow/supervision/pull/118): ability to select [`sv.Detections`](https://supervision.roboflow.com/0.9.0/detection/core/#supervision.detection.core.Detections.__getitem__) by index, list of indexes or slice.

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    len(detections[0])
    # 1
    len(detections[[0, 1]])
    # 2
    len(detections[0:2])
    # 2
    ```

- Added [#101](https://github.com/roboflow/supervision/pull/101): ability to extract masks from YOLOv8 result using [`sv.Detections.from_yolov8`](https://supervision.roboflow.com/0.8.0/detection/core/#supervision.detection.core.Detections.from_yolov8).

- Added [#122](https://github.com/roboflow/supervision/pull/122): ability to crop image using [`sv.crop`](https://supervision.roboflow.com/0.9.0/utils/image/#crop).

- Added [#120](https://github.com/roboflow/supervision/pull/120): ability to conveniently save multiple images into directory using [`sv.ImageSink`](https://supervision.roboflow.com/0.9.0/utils/image/#imagesink).

    ```python
    import supervision as sv

    with sv.ImageSink(target_dir_path="target/directory/path") as sink:
        for image in sv.get_video_frames_generator(
            source_path="source_video.mp4", stride=10
        ):
            sink.save_image(image=image)
    ```

- Fixed [#106](https://github.com/roboflow/supervision/issues/106): inconvenient handling of [`sv.PolygonZone`](https://supervision.roboflow.com/0.8.0/detection/tools/polygon_zone/#polygonzone) coordinates. Now `sv.PolygonZone` accepts coordinates in the form of `[[x1, y1], [x2, y2], ...]` that can be both integers and floats.

### 0.8.0 <small>May 17, 2023</small>

- Added [#100](https://github.com/roboflow/supervision/pull/100): support for dataset inheritance — `Dataset` renamed to `DetectionDataset`, now inheriting from [`BaseDataset`](https://supervision.roboflow.com/0.8.0/dataset/core/#detectiondataset), to keep future computer vision dataset APIs consistent.

- Added [#100](https://github.com/roboflow/supervision/pull/100): ability to save datasets in YOLO format using [`DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.8.0/dataset/core/#supervision.dataset.core.DetectionDataset.as_yolo).

    ```python
    import roboflow
    from roboflow import Roboflow
    import supervision as sv

    roboflow.login()

    rf = Roboflow()

    project = rf.workspace(WORKSPACE_ID).project(PROJECT_ID)
    dataset = project.version(PROJECT_VERSION).download("yolov5")

    ds = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{dataset.location}/train/images",
        annotations_directory_path=f"{dataset.location}/train/labels",
        data_yaml_path=f"{dataset.location}/data.yaml",
    )

    ds.classes
    # ['dog', 'person']
    ```

- Added [#103](https://github.com/roboflow/supervision/pull/103): support for [`DetectionDataset.split`](https://supervision.roboflow.com/0.8.0/dataset/core/#supervision.dataset.core.DetectionDataset.split), dividing `DetectionDataset` into two parts.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)
    train_ds, test_ds = ds.split(split_ratio=0.7, random_state=42, shuffle=True)

    len(train_ds), len(test_ds)
    # (700, 300)
    ```

- Changed [#100](https://github.com/roboflow/supervision/pull/100): default value of `approximation_percentage` parameter from `0.75` to `0.0` in `DetectionDataset.as_yolo` and `DetectionDataset.as_pascal_voc`.

### 0.7.0 <small>May 11, 2023</small>

- Added [#91](https://github.com/roboflow/supervision/pull/91): `Detections.from_yolo_nas` to enable seamless integration with [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md) model.
- Added [#86](https://github.com/roboflow/supervision/pull/86): ability to load datasets in YOLO format using `Dataset.from_yolo`.
- Added [#84](https://github.com/roboflow/supervision/pull/84): `Detections.merge` to merge multiple `Detections` objects together.
- Fixed [#81](https://github.com/roboflow/supervision/pull/81): `LineZoneAnnotator.annotate` does not return annotated frame.
- Changed [#44](https://github.com/roboflow/supervision/pull/44): `LineZoneAnnotator.annotate` to allow for custom text for the in and out tags.

### 0.6.0 <small>April 19, 2023</small>

- Added [#71](https://github.com/roboflow/supervision/pull/71): initial `Dataset` support and ability to save `Detections` in Pascal VOC XML format.
- Added [#71](https://github.com/roboflow/supervision/pull/71): new `mask_to_polygons`, `filter_polygons_by_area`, `polygon_to_xyxy` and `approximate_polygon` utilities.
- Added [#72](https://github.com/roboflow/supervision/pull/72): ability to load Pascal VOC XML **object detections** dataset as `Dataset`.
- Changed [#70](https://github.com/roboflow/supervision/pull/70): order of `Detections` attributes to make it consistent with order of objects in `__iter__` tuple.
- Changed [#71](https://github.com/roboflow/supervision/pull/71): `generate_2d_mask` to `polygon_to_mask`.

### 0.5.2 <small>April 13, 2023</small>

- Fixed [#63](https://github.com/roboflow/supervision/pull/63): `LineZone.trigger` function expects 4 values instead of 5.

### 0.5.1 <small>April 12, 2023</small>

- Fixed `Detections.__getitem__` method did not return mask for selected item.
- Fixed `Detections.area` crashed for mask detections.

### 0.5.0 <small>April 10, 2023</small>

- Added [#58](https://github.com/roboflow/supervision/pull/58): `Detections.mask` to enable segmentation support.
- Added [#58](https://github.com/roboflow/supervision/pull/58): `MaskAnnotator` to allow easy `Detections.mask` annotation.
- Added [#58](https://github.com/roboflow/supervision/pull/58): `Detections.from_sam` to enable native Segment Anything Model (SAM) support.
- Changed [#58](https://github.com/roboflow/supervision/pull/58): `Detections.area` behaviour to work not only with boxes but also with masks.

### 0.4.0 <small>April 5, 2023</small>

- Added [#46](https://github.com/roboflow/supervision/discussions/48): `Detections.empty` to allow easy creation of empty `Detections` objects.
- Added [#56](https://github.com/roboflow/supervision/pull/56): `Detections.from_roboflow` to allow easy creation of `Detections` objects from Roboflow API inference results.
- Added [#56](https://github.com/roboflow/supervision/pull/56): `plot_images_grid` to allow easy plotting of multiple images on single plot.
- Added [#56](https://github.com/roboflow/supervision/pull/56): initial support for Pascal VOC XML format with `detections_to_voc_xml` method.
- Changed [#56](https://github.com/roboflow/supervision/pull/56): `show_frame_in_notebook` refactored and renamed to `plot_image`.

### 0.3.2 <small>March 23, 2023</small>

- Changed [#50](https://github.com/roboflow/supervision/issues/50): Allow `Detections.class_id` to be `None`.

### 0.3.1 <small>March 6, 2023</small>

- Fixed [#41](https://github.com/roboflow/supervision/issues/41): `PolygonZone` throws an exception when the object touches the bottom edge of the image.
- Fixed [#42](https://github.com/roboflow/supervision/issues/42): `Detections.wth_nms` method throws an exception when `Detections` is empty.
- Changed [#36](https://github.com/roboflow/supervision/pull/36): `Detections.wth_nms` support class agnostic and non-class agnostic case.

### 0.3.0 <small>March 6, 2023</small>

- Changed: Allow `Detections.confidence` to be `None`.
- Added: `Detections.from_transformers` and `Detections.from_detectron2` to enable seamless integration with Transformers and Detectron2 models.
- Added: `Detections.area` to dynamically calculate bounding box area.
- Added: `Detections.wth_nms` to filter out double detections with NMS. Initial - only class agnostic - implementation.

### 0.2.0 <small>February 2, 2023</small>

- Added: Advanced `Detections` filtering with pandas-like API.
- Added: `Detections.from_yolov5` and `Detections.from_yolov8` to enable seamless integration with YOLOv5 and YOLOv8 models.

### 0.1.0 <small>January 19, 2023</small>

Say hello to Supervision 👋
