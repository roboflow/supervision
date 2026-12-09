---
description: Unreleased changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-06
---

# Changelog

Unreleased changes are listed below. Released changes are grouped by topic, newest release first:

- [Detections, tracking and zones](changelog/detections.md) — `Detections`, model connectors, overlap and NMS, zones, tracking, slicing and VLM parsing.
- [Masks and key points](changelog/masks_key_points.md) — Masks, `CompactMask`, polygons, semantic segmentation and `KeyPoints`.
- [Annotators and drawing](changelog/annotators.md) — Annotators, colors, palettes, drawing helpers and depth rendering.
- [Video, images and utilities](changelog/video_io.md) — Video and image helpers, sinks, windows, the cv2-free fallback, packaging, docs and examples.
- [Datasets and metrics](changelog/datasets_metrics.md) — Dataset loaders and exporters (YOLO, COCO, Pascal VOC), splits, mAP, mAR and confusion matrices.

## Unreleased

- **Masks and key points**: `resize_masks` computes downscaled dimensions with integer arithmetic, so an exactly whole-number size is no longer one pixel short and, when `max_dimension` is positive and the mask is larger than it, the longest axis reaches the limit. Each spatial axis retains at least one pixel. Masks smaller than or equal to the limit are returned unchanged. Masks with a zero-sized spatial axis now raise `ValueError`. ([#3167](https://github.com/roboflow/supervision/pull/3167))

<!-- Add one bullet per change, starting with a bold topic label: `**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**`, `**Datasets and metrics**`. The release owner moves each entry to its topic page. See AGENTS.md. -->

- **Annotators**: `sv.hex_to_rgba` and hex-string annotator colours now raise `ValueError` for signs, spaces inside the digits or non-ASCII digits like a fullwidth `１`: `"#-10000"` and `"# 1 1 1"` are rejected, as in `sv.Color.from_hex` and `sv.is_valid_hex`. Only ASCII hexadecimal digits are accepted; underscores remain invalid, and whitespace around the whole string is still ignored. Previously signs, internal spaces and non-ASCII digits could be parsed, and a minus sign could give a negative channel. Annotators already rejected a negative red, green or blue channel but ignored a negative alpha, so a colour such as `"#010203-1"` now raises there too. ([#3180](https://github.com/roboflow/supervision/pull/3180))

- **Annotators**: Missing from the `0.33.0` notes: since that release `sv.HeatMapAnnotator.annotate` returns a scene with zero height or width unchanged instead of raising `ValueError`. ([#3148](https://github.com/roboflow/supervision/pull/3148))

- **Annotators**: `sv.IconAnnotator` no longer draws black bars around icons without an alpha channel, such as JPEG or RGB PNG icons, whose aspect ratio differs from `icon_resolution_wh`. The padding added to keep the aspect ratio is now transparent, as it already was for icons with alpha. ([#3168](https://github.com/roboflow/supervision/pull/3168))

- **Masks and key points**: `sv.joint_angles` now measures key points whose `float64` coordinates are finite but so far apart that their difference overflows, instead of returning `NaN` with a `RuntimeWarning`. Coordinates beyond the `float64` range, possible with a wider `np.longdouble` array, are cast to `float64` first and are not covered by this fix. `sv.JointAngleAnnotator` skips a joint whose position is outside the 32-bit pixel range and still draws the others. ([#3181](https://github.com/roboflow/supervision/pull/3181))

- **Masks and key points**: `sv.JointAngleAnnotator` draws the plain number on OpenCV below 5, where the degree sign appeared as `??`. ([#3181](https://github.com/roboflow/supervision/pull/3181))

- **Video and utilities**: Without OpenCV, a long, thin, filtered, non-interlaced 16-bit RGB or RGBA PNG (one side under 256 pixels, width plus height above 16,385) read with `cv2.IMREAD_UNCHANGED` (`-1`) now decodes at 8 bits instead of 16, so it returns `uint8` rather than `uint16` and transparency keyed to a 16-bit RGB value can be lost; OpenCV keeps 16 bits for the same read. `sv.draw_image` and `sv.IconAnnotator` read image files this way, so their output pixels for such a PNG can differ too. Other non-interlaced 16-bit color PNGs that the built-in PNG reader accepts keep full precision with `cv2.IMREAD_UNCHANGED`. The default color flag returns 8 bits with either backend. Keeping 16 bits for such images could take seconds each. ([#3181](https://github.com/roboflow/supervision/pull/3181))

- **Video and utilities**: `sv.process_video` raises `ValueError` when the input and output paths refer to the same file, preserving the source video. ([#3165](https://github.com/roboflow/supervision/pull/3165))

- **Video and utilities**: `sv.JSONSink` keeps every item of `list` and `tuple` subclasses whose slicing differs from iteration when it replaces `NaN` or infinite values with `null`. Items before the first replaced value could be lost. ([#3182](https://github.com/roboflow/supervision/pull/3182), [#3205](https://github.com/roboflow/supervision/pull/3205))

- **Video and utilities**: Type checkers now see `sv.load_image_from_url` return `npt.NDArray[Any]` instead of `npt.NDArray[np.uint8]` when `cv_imread_flags` is passed, because a flag such as `cv2.IMREAD_UNCHANGED` can return `uint16`. Calls without the flag keep `npt.NDArray[np.uint8]`. Only the type annotations change here. ([#3185](https://github.com/roboflow/supervision/pull/3185), [#3205](https://github.com/roboflow/supervision/pull/3205))

- **Video and utilities**: `sv.VideoSink.write_frame` now raises `ValueError` when a frame's shape does not match the sink's `video_info`, and `sv.process_video` reports it as a `RuntimeError`. With OpenCV installed such frames were dropped with only an OpenCV log warning, so a callback that cropped or resized frames produced an empty, unreadable video. The PyAV fallback already raised the same error. ([#3161](https://github.com/roboflow/supervision/pull/3161))

- **Detections**: `sv.Detections.from_inference` deprecates values in native oriented-box responses that native validation rejects but `0.33.0` converted: numeric strings, booleans and non-NumPy numbers such as `decimal.Decimal` in `obb` or `confidence`, a nested `obb` such as `[[cx, cy, w, h, theta]]`, and fractional, integer-string, boolean or `decimal.Decimal` `tracker_id` values when every prediction has one. Such responses are still parsed natively, to the same values as in `0.33.0`, with fractional tracker IDs truncated, but now warn and will raise `ValueError` from `0.36.0`. Send plain numbers, a flat `obb` and integral IDs. ([#3178](https://github.com/roboflow/supervision/pull/3178))

- **Detections**: More `oriented-object-detection` responses that fail native validation in `sv.Detections.from_inference`, for example over an empty `detection_id`, load through the ordinary-parser fallback. Predictions without finite numbers in `x`, `y`, `width` and `height` take the bounds of their `obb`, and predictions load without masks when their mask data cannot be read or the response has no `image`, so mask data that raises on decoding does not stop these responses loading. A usable `rle` still gives a mask when `points` cannot be read, provided the other predictions give masks too. The fallback ignores NumPy error settings; native parsing still follows them, as in `0.33.0`. Previously such responses raised, for example `KeyError: 'x'` for a prediction without an ordinary box. ([#3205](https://github.com/roboflow/supervision/pull/3205), [#3208](https://github.com/roboflow/supervision/pull/3208))

- **Detections**: The ordinary Inference parser of `sv.Detections.from_inference` now reads `image` only to decode masks, so a response with predictions that carry no mask loads without `image` instead of raising `KeyError: 'image'`. Native oriented-box parsing still validates `image` when it is present, for `metadata["image_dimensions"]`, and falls back to ordinary parsing with a warning when it is invalid, such as a string `width`. ([#3205](https://github.com/roboflow/supervision/pull/3205))

- **Datasets and metrics**: `sv.metrics.Precision`, `sv.metrics.Recall` and `sv.metrics.F1Score` now size `float16` and `float32` boxes from an area computed in float64, as `sv.metrics.MeanAveragePrecision` and `sv.metrics.MeanAverageRecall` already do. `supervision.metrics.utils.object_size.get_bbox_size_category` multiplied the width and height of floating-point boxes in their own dtype, so an area just below 32² or 96² could round up onto the threshold and put the box in the larger size bucket, for example a `float16` box of 32.03125 × 31.96875 pixels, and sufficiently large `float16` areas could overflow to infinity. ([#3125](https://github.com/roboflow/supervision/pull/3125))

- **Datasets and metrics**: `sv.DetectionDataset.from_yolo` warns when images such as `frame.jpg` and `frame.png` both load annotations from the same nonempty `frame.txt`. The warning names both images and the shared label file. The labels are still loaded for both images. An empty shared label file does not warn, and neither does a label file whose status cannot be read or whose inode is reported as `0`. ([#3124](https://github.com/roboflow/supervision/pull/3124), [#3205](https://github.com/roboflow/supervision/pull/3205))

- **Detections**: Box, oriented-box and mask fusion with `sources`, as in `sv.Detections.fuse` or `sv.Detections.with_fusion`, build one source-membership table per class (one for all rows with `class_agnostic=True`); mask fusion with `threshold=1.0` builds none. A class in which every row has its own source no longer allocates it, a class with no row that can start a cluster allocates none, and otherwise it is sized as the class's rows that can start a cluster times its distinct sources, instead of all its rows times its distinct sources. For a class with repeated sources, the table-size saving is largest when few of its rows can seed a cluster (`can_seed`) and zero when all can, so a class with many sources and many seedable rows still needs a large table. The seeded-fusion shortcut now counts cached visits against its budget, so it falls back to row-by-row matching sooner, without changing results. ([#3179](https://github.com/roboflow/supervision/pull/3179))

- **Video and utilities**: Image helpers and grayscale Pillow annotators now accept mode `La` (grayscale with premultiplied alpha), including `RichLabelAnnotator`; matching-luminance annotations remain visible, composited at their opacity over the pixel's alpha, while untouched pixels retain their alpha. Custom annotators that draw directly can report their painted pixels with `sv.mark_annotation_coverage`, also on an `(H, W, 1)` view of the scene. ([#3122](https://github.com/roboflow/supervision/pull/3122), [#3205](https://github.com/roboflow/supervision/pull/3205))

- **Video and utilities**: Deprecation warnings for module paths moved in `0.33.0`, such as `supervision.utils.file` or `supervision.detection.vlm`, now name the module to import from. ([#3183](https://github.com/roboflow/supervision/pull/3183))

- **Datasets and metrics**: YOLO dataset exports now write NumPy class names as plain YAML strings that safe loaders can read. The YAML writer also converts supported NumPy scalars and arrays, including zero-dimensional ones, to plain YAML values. A finite `np.longdouble` too large for a `float`, or a nonzero one too small for it, keeps its Python-specific tag rather than being written as infinity or zero. ([#3121](https://github.com/roboflow/supervision/pull/3121), [#3205](https://github.com/roboflow/supervision/pull/3205))

- **Datasets and metrics**: `sv.DetectionDataset.from_coco` now loads a COCO file in which two categories have the same name, giving each category its own class as `sv.DetectionDataset.from_yolo` already does. Loading raised `ValueError: Detections class_id must be a subset of source_to_target_mapping keys` when an annotation used the one listed first, and `sv.get_coco_class_index_mapping` returned a mapping with a class index missing. ([#3123](https://github.com/roboflow/supervision/pull/3123))

## Releases

Each release links to its GitHub release page.

- <a id="0330-dec-5-2026"></a>[0.33.0](https://github.com/roboflow/supervision/releases/tag/0.33.0) · *Dec 5, 2026* · **Detection fusion and faster Inference parsing**
    - **Breaking changes, removals and deprecations**: Check native oriented-box payloads, overlap-filter values, removed arguments and deprecated APIs before upgrading.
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
