---
description: Pending changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-18
---

# Changelog

Pending changes are listed below. Released changes are grouped by topic, newest release first:

- [Detections, tracking and zones](changelog/detections.md) — `Detections`, model connectors, overlap and NMS, zones, tracking, slicing and VLM parsing.
- [Masks and key points](changelog/masks_key_points.md) — Masks, `CompactMask`, polygons, semantic segmentation and `KeyPoints`.
- [Annotators and drawing](changelog/annotators.md) — Annotators, colors, palettes, drawing helpers and depth rendering.
- [Video, images and utilities](changelog/video_io.md) — Video and image helpers, sinks, windows, the cv2-free fallback, packaging, docs and examples.
- [Datasets and metrics](changelog/datasets_metrics.md) — Dataset loaders and exporters (YOLO, COCO, Pascal VOC), splits, mAP, mAR and confusion matrices.

## Pending

<!-- Add one bullet per change, starting with a bold topic label: `**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**`, `**Datasets and metrics**`. The release owner moves each entry to its topic page. See AGENTS.md. -->

- **Datasets and metrics**: Use `sv.DetectionDataset.from_yolo(..., is_obb=True, obb_predictions=True)` for Ultralytics oriented boxes saved with confidence, track id or both. The loader keeps the class and four corners and discards the extra fields. Ordinary OBB labels still require exactly nine values. Sparse YOLO class maps preserve class positions when unused IDs exceed NumPy's native integer range. ([#3414](https://github.com/roboflow/supervision/pull/3414))

- **Video and utilities**: `sv.crop_image` now raises a descriptive `ValueError` for boxes with the wrong number of coordinates, complex bounds with a non-zero imaginary part, NaN or NaT bounds, and values that cannot be converted to real coordinates. Four-value arrays are still flattened, and floating-point bounds outside the image, including infinite ones, still clip to its edges. Passing infinite bounds, or complex bounds with a zero imaginary part, is deprecated and will raise `ValueError` from `0.37.0`. ([#3412](https://github.com/roboflow/supervision/pull/3412), [#3419](https://github.com/roboflow/supervision/pull/3419))

- **Datasets and metrics**: `labelme_shapes_to_detections` now rejects non-numeric, non-finite, NaT, complex points with a non-zero imaginary part, and `float32`-overflowing point coordinates with descriptive `ValueError`s. Boolean points, complex points with a zero imaginary part and date or time points (read as their stored count, whatever the unit) still convert as in `0.34.1`, and are deprecated and will raise `ValueError` from `0.37.0`. Masked points raise `ValueError` instead of using their hidden data. It also passes rounded float vertices to `polygon_to_mask` so large finite polygon coordinates clip cleanly without `RuntimeWarning` or `INT32_MIN` wraparound. ([#3418](https://github.com/roboflow/supervision/pull/3418))

- **Detections**: `sv.scale_boxes` no longer emits `RuntimeWarning` when promoted overflow corners are cast back to `float16` or `float32` as infinite values. A floating-point error policy set with `np.seterr` to raise or call keeps seeing that overflow. ([#3416](https://github.com/roboflow/supervision/pull/3416))

- **Video and utilities**: `sv.scale_image` now raises a descriptive `ValueError` for non-finite (`NaN`, `inf`, `-inf`), non-positive and non-numeric `scale_factor` values. This replaces the raw `OverflowError` and ratio-conversion errors, the `TypeError` that text, `None`, lists and other time units raised, and the `ComplexWarning` that dropped the imaginary part of a NumPy complex factor and scaled by its real part, which was a wrong result. `True` and a `numpy.timedelta64` whose stored count is an integer (such as nanoseconds, scaled by that count) still scale as in `0.34.1`, and are deprecated and will raise `ValueError` from `0.37.0`. A NumPy complex factor with a zero imaginary part scales like its real part and is deprecated the same way. Week-to-microsecond `numpy.timedelta64` factors raised `TypeError` in `0.34.1` and now raise `ValueError`. ([#3417](https://github.com/roboflow/supervision/pull/3417))

- **Datasets and metrics**: CreateML import raises a coordinate-specific `ValueError` for non-finite or unconvertible coordinates. Previously, non-finite coordinates reached generic detection validation, and Python float conversion could raise `OverflowError`. Boolean coordinates and NumPy complex coordinates with a zero imaginary part still convert to their real value, and are deprecated and will raise `ValueError` from `0.37.0`. Masked coordinates raise `ValueError` instead of using their hidden data. Boxes whose computed corners overflow `float32` now raise `ValueError` without a cast warning. An extent larger than the `float32` range still works when its computed corners fit, such as a width of `4e38` centered at zero. ([#3411](https://github.com/roboflow/supervision/pull/3411))

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.PALIGEMMA` and `supervision.detection.inference.vlm.from_paligemma` now skip boxes whose scaled coordinates overflow `float64`, suppressing NumPy scaling warnings and keeping valid siblings aligned with their labels. ([#3410](https://github.com/roboflow/supervision/pull/3410))

- **Detections**: Fixed incorrect `Detections.box_aspect_ratio` results for finite `float16` and `float32` boxes when a width, height or ratio overflowed. Only affected rows are recomputed in `float64`. ([#3394](https://github.com/roboflow/supervision/pull/3394))

- **Datasets and metrics**: Use `sv.DetectionDataset.from_yolo(..., pose_predictions=True)` for Ultralytics pose predictions with confidence or track IDs when `data.yaml` declares `kpt_shape`. Previously the extra fields turned boxes into polygons. The default still accepts mixed label formats. ([#3391](https://github.com/roboflow/supervision/pull/3391))

- **Detections**: `supervision.detection.inference.vlm.from_florence_2` now returns `(0, 4)` (and `(0, 4, 2)` for OCR quads) on empty payloads, skips malformed, non-finite, and overflowing boxes, OCR quads, and segmentation polygon parts, and those with a complex coordinate that has a non-zero imaginary part, without warnings (a NumPy complex coordinate with a zero imaginary part still reads as its real part, and is deprecated and will be skipped from `0.37.0`), and raises `ValueError` when required labels are null or box and label counts differ, or labels are a mapping or contain nested sequences (0.34.1 stored a mapping as one misaligned value and kept nested lists as class names). `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` inherits the malformed/overflow filtering, while `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` now degrade polygon masks that overflow during conversion or scaling to all-false masks without warnings when every item kept after `classes` filtering has a mask (otherwise the result carries no masks). ([#3389](https://github.com/roboflow/supervision/pull/3389))

- **Detections**: Fixed `float16` overflow in the norm of summed center differences when `spread_out_boxes` runs without frame bounds. `float16` input comes back as `float64` only when rounding would erase a box's width or height or overflow a corner. ([#3388](https://github.com/roboflow/supervision/pull/3388))

- **Detections**: Fixed false `sv.DetectionsSmoother` metadata conflicts when tracks have the same keys and share every value object, including values such as nested arrays and NaN. An update with confirmed tracks now copies a source image stored in frame metadata once for the result. ([#3387](https://github.com/roboflow/supervision/pull/3387))

- **Datasets and metrics**: `sv.DetectionDataset.as_yolo` now rejects non-empty detections missing `class_id` before saving images and labels, sharing the `Class ID is required for YOLO annotations.` error raised by the label writer — including for path-like `str` subclasses whose truth value changes when a directory is created. An export rejected for a missing `class_id` no longer leaves orphaned images and partial label files behind. Preflight uses the same per-row crowd flags as the label writer, so all-crowd sets still export without `class_id` while `ignore_crowd` is on. Image-only exports keep working without class IDs. ([#3396](https://github.com/roboflow/supervision/pull/3396))

- **Datasets and metrics**: In `sv.DetectionDataset.from_yolo`, warn for each image or annotation directory that is missing or is not a directory at the time of the check, including paths whose parent is a regular file. Individual missing label files still load as background without a warning. ([#3393](https://github.com/roboflow/supervision/pull/3393))

- **Video and utilities**: Fixed `Vector.magnitude` returning incorrect lengths or raising an overflow error for extreme distances and NumPy scalar coordinates. ([#3390](https://github.com/roboflow/supervision/pull/3390))

- **Detections**: Fixed `LineZone` missing crossings when unsigned coordinate arithmetic wrapped or rounded a nonzero determinant to zero. `cross_product` promotes narrow integer origins to `int64` in the regular integer path. For integer inputs with `uint32` or `uint64` anchors or endpoints, it computes exact determinants and returns `int64` or `uint64` when the entire result fits, falling back to `float64` otherwise; `uint64` results that `float64` already represented exactly stay `float64`. A value beyond the `float64` range comes back in an object array of exact integers. Mixed inputs with wide unsigned coordinates preserve extended floating precision when supplied. NumPy `float16` and `float32` endpoints are now evaluated in `float64`, so `float16`, `float32` or narrow integer anchors with them return `float64`. ([#3390](https://github.com/roboflow/supervision/pull/3390), [#3419](https://github.com/roboflow/supervision/pull/3419))

- **Video and utilities**: Fixed `sv.process_video(max_frames=...)` stopping early or raising "Requested frames are outbound" when a video holds more frames than OpenCV reports. ([#3409](https://github.com/roboflow/supervision/pull/3409))

- **Masks and key points**: Fixed `sv.polygon_to_mask()` painting the first column or row for a finite polygon lying wholly left of or above the image. Such a polygon now gives an empty mask, including numeric object coordinates that support conversion without ordering. ([#3409](https://github.com/roboflow/supervision/pull/3409))

- **Annotators**: Fixed `sv.TraceAnnotator` joining two boxes that share a `tracker_id` in one frame with a line. The rendered path uses the first anchor per tracker per frame, in that detection's color. ([#3409](https://github.com/roboflow/supervision/pull/3409))

- **Detections**: Fixed `sv.LineZone` counting objects that never crossed the line: an anchor on the line adds no count. A track with a reference side can adopt the opposite side without counting after detections wholly past the same endpoint on both sides, provided no in-limit detection intervened and no crossing was already under way. Endpoint checks use the same geometry as the segment limits, and large integer determinants preserve their sign when they would otherwise overflow. Very large finite diagonal coordinates no longer produce a false crossing when a determinant product overflows. The old counts were wrong, so they change without a deprecation period. ([#3406](https://github.com/roboflow/supervision/pull/3406))

- **Annotators**: Fixed `sv.Color.from_hex` rejecting surrounding whitespace that `sv.is_valid_hex` accepts. Parsing uses the supplied hex text even when a string subclass overrides `strip()`. ([#3405](https://github.com/roboflow/supervision/pull/3405))

- **Datasets and metrics**: `sv.ConfusionMatrix` now allows overlapping pairs whose computed IoU equals `iou_threshold` to match, and accepts empty detections without `class_id` or `confidence`. Previously an exact tie was counted as a miss, so this correction changes those counts without a deprecation period. ([#3404](https://github.com/roboflow/supervision/pull/3404))

- **Datasets and metrics**: Fixed `sv.ConfusionMatrix.from_detections()`, `benchmark()` and the validation panels counting crowd and ignored targets as misses. They are now skipped, along with the predictions they absorb after ordinary matching. The matrix retains its own ordinary box precision and cross-class assignment. The old counts were wrong, so they change without a deprecation period. ([#3408](https://github.com/roboflow/supervision/pull/3408))

- **Datasets and metrics**: `sv.metrics.Precision`, `Recall`, `F1Score` and `MeanAverageRecall` now accept `ignore` and `iscrowd` target flags shaped `(N, 1)`. Previously they raised a NumPy broadcasting `ValueError`. ([#3408](https://github.com/roboflow/supervision/pull/3408))

## Releases

Each release links to its GitHub release page.

- <a id="0340-dec-16-2026"></a>[0.34.0](https://github.com/roboflow/supervision/releases/tag/0.34.0) · *Dec 16, 2026* · **Key point conversion, background annotation and faster masks and annotators**
    - **Deprecations**: Pillow tiles and non-integer slice sizes in `sv.InferenceSlicer`, `bool` resolutions, boolean row indexing and non-finite polygon vertices now warn and change in `0.37.0`.
    - <a id="0341-dec-18-2026"></a>[0.34.1](https://github.com/roboflow/supervision/releases/tag/0.34.1) · *Dec 18, 2026* · **Slicer key points, pycocotools-exact IoU and input-ordered smoothing**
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
