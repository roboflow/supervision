---
description: Pending changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-26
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

- **Video and utilities**: `sv.Rect.from_xyxy` preserves exact extents and reconstructed far corners for integer coordinates, including mixed signed and unsigned 64-bit inputs. `np.int8` corners -100 and 100 give a width of 200 instead of -56. Extents that require widening use `int64` or a Python integer. ([#3559](https://github.com/roboflow/supervision/pull/3559))

- **Detections**: `sv.Detections.from_inference` validates RLE counts without allocating a dense mask when an ordinary detection needs dense resize to an image with a nonpositive dimension. A valid payload raises `ValueError` in that case. Malformed counts still produce a box-only detection, as does a rejected compact resize. ([#3559](https://github.com/roboflow/supervision/pull/3559))

- **Datasets and metrics**: A target whose `data["area"]` entry is masked is sized by its box, mask or oriented box, so the hidden value no longer changes size categories or `MeanAverageRecall`. ([#3559](https://github.com/roboflow/supervision/pull/3559))

- **Annotators**: `OrientedBoxAnnotator` again draws contours with a corner count other than four, corners with more rows than detections, and grids of corners such as `(N, 2, 2, 2)`. Passing any of these is deprecated in `0.34.4` and will raise `ValueError` in `0.37.0`. Use one row of four corners per detection. ([#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554), [#3559](https://github.com/roboflow/supervision/pull/3559))

- **Detections**: Qwen 2.5/3 parsing keeps complete detections before a truncated list item or scalar and accepts lone detection objects before a partial closing fence. Ragged list labels are skipped, preserving siblings whose labels share a shape. Class filters match only unambiguous single names. ([#3549](https://github.com/roboflow/supervision/pull/3549))

- **Detections**: Qwen 2.5/3 parsing shares cut-off list recovery work across lists left open at the same position, reducing repeated recovery scans on nested replies. ([#3559](https://github.com/roboflow/supervision/pull/3559))

- **Video and utilities**: `Rect.pad` and `Vector.center` honor the caller’s NumPy error settings for array operands. Scalar padding recovers representable results when doubling the padding would overflow. ([#3559](https://github.com/roboflow/supervision/pull/3559))

- **Detections**: A Gemini 2.0, 2.5 or 3.5 reply that is a single detection object is read only when its label is a string. A list label there raised `TypeError` or `ValueError`. When a Qwen 2.5/3 reply holds only list labels, detections whose label has the shape of the first one are kept, where labels of different lengths dropped them all. ([#3557](https://github.com/roboflow/supervision/pull/3557))

- **Masks and key points**: SAM 3 skips malformed array payloads in RLE predictions with a warning. Downsampling fragmented RLE grids uses less peak memory, and NumPy integer grid dimensions retain valid detections without overflow. ([#3549](https://github.com/roboflow/supervision/pull/3549))

- **Detections**: `LineZone` retries non-finite endpoint projections for every floating-point dtype, and oriented-box anchor selection preserves extended-precision corners for edge comparisons. ([#3549](https://github.com/roboflow/supervision/pull/3549))

- **Video and utilities**: `Rect.pad` restores NumPy promotion for padded fields when the values fit and widens results of scalar numbers that would wrap. Arrays and durations follow NumPy's own arithmetic, and `np.timedelta64` padding works again. The far corner is the exact sum of the stored integer fields even when their sum exceeds their dtype. ([#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554))

- **Video and utilities**: Timestamp-based video seeks retain the requested start frame when it is displayed almost simultaneously with its predecessor. In files that support this seek, a `start` equal to the frame count decodes only from an earlier keyframe, when one lies at least 18 frames before `start`. On macOS it still reads every frame. ([#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554))

- **Video and utilities**: `sv.scale_image` gives the `0.34.1` size again for an exact NumPy complex scalar or a plain zero-dimensional complex `ndarray` when the `scale_factor` has a zero imaginary part: a 100 px side times `np.complex128(0.58)` is 57 px, where `0.34.2` returned 58 px against its own release notes. A float `0.58` still gives 58 px. Other complex factors, including scalar and array subclasses, keep their `0.34.2` behavior. Passing a NumPy complex factor with a zero imaginary part stays deprecated. The `0.34.2` size was wrong against that promise, so it changed without a deprecation period. ([#3445](https://github.com/roboflow/supervision/pull/3445))

- **Detections**: `sv.Detections.from_transformers` now returns each fused segment of a Transformers v5 segment map once, and no instances without pixels. MaskFormer, Mask2Former, OneFormer, DETR and Conditional DETR list a fused segment (`label_ids_to_fuse`) once for every merged query, which gave as many copies of its mask; it now gives one detection with the highest score of those queries. An instance completely covered by a later one could give an empty mask with the box `[0, 0, 0, 0]`; it is now left out. The extra detections were wrong, so they go away without a deprecation period. Results of `return_binary_maps=True` are unchanged. ([#3490](https://github.com/roboflow/supervision/pull/3490))

- **Datasets and metrics**: Since `0.34.2`, `sv.metrics.Precision`, `Recall` and `F1Score` compare crowd box corners directly, so results near a threshold can differ from `0.34.1` in both directions. At the 0.5 threshold, a same-class prediction `[0.5, 0, 1.5, 1]` with no other match, exactly half inside the `float32` crowd box `[0.1, 0, 1, 1]`, is now ignored where it counted as a false positive, and a prediction that only touches a very large crowd box now counts as a false positive. When a class that has only crowd targets enters or leaves the result, the aggregate `Recall` changes only with macro averaging, while `matched_classes` and the per-class rows change with every averaging method. The old results came from coordinate rounding, so they changed without a deprecation period. ([#3408](https://github.com/roboflow/supervision/pull/3408), [#3445](https://github.com/roboflow/supervision/pull/3445))

- **Detections**: `Detections.from_mmdetection` now widens bfloat16 boxes and confidence scores to float32 and preserves floating-point dtypes that PyTorch can already convert to NumPy. ([#3469](https://github.com/roboflow/supervision/pull/3469))

- **Video and utilities**: Fixed `_video_timing` raising `TypeError` when a decoded frame omits `duration` or `time_base`. A missing final duration uses the frame interval. If a missing time base makes decoded timing unusable while correcting an implausible reported frame rate, `VideoInfo.from_video_path` uses the sampled rate and rescales a positive reported frame count. ([#3458](https://github.com/roboflow/supervision/pull/3458), [#3559](https://github.com/roboflow/supervision/pull/3559))

- **Annotators**: `sv.OrientedBoxAnnotator` and `sv.ComparisonAnnotator` now draw oriented boxes with either flat `(N, 8)` or nested `(N, 4, 2)` corner arrays. ([#3457](https://github.com/roboflow/supervision/pull/3457))

- **Video and utilities**: `CSVSink` keeps NumPy text for date arrays that NumPy can display in full and with their original values. It writes JSON lists when NumPy would truncate or misstate the data, including with a custom timestamp formatter. Scalar timestamps and zero-dimensional arrays keep their text format. `JSONSink` preserves the original integer count when scaling a timestamp would overflow and produce a different date. ([#3455](https://github.com/roboflow/supervision/pull/3455), [#3549](https://github.com/roboflow/supervision/pull/3549))

- **Detections**: `sv.Detections.from_vlm` now reads a Qwen 2.5/3 or Gemini 2.0/2.5/3.5 response that is only a detection object, bare or in a code fence, without a list around it. Qwen responses with several such objects in a row are read too, as Gemini ones already were. Previously, these responses could return no detections and raise no error. With other text around the object, Qwen responses, and Gemini responses with a single object in a code fence whose opening line is exactly ```` ```json ```` and that holds nothing else, still give no detections, because the object can be an example of the format. Several Gemini objects, or one in another code fence, can still be missed when a label holds an unpaired `{` or `}`. ([#3453](https://github.com/roboflow/supervision/pull/3453), [#3537](https://github.com/roboflow/supervision/pull/3537), [#3539](https://github.com/roboflow/supervision/pull/3539))

- **Detections**: `sv.Detections.from_vlm` no longer loses every detection of a truncated Qwen 2.5/3 list when the cut-off item holds nested data. Qwen responses that are too complex for Python's literal parser no longer raise `MemoryError`, and Gemini responses cut inside too deeply nested JSON no longer raise `RecursionError`. ([#3539](https://github.com/roboflow/supervision/pull/3539))

- **Annotators**: Ellipse, box corner, circle, round box, blur, pixelate, crop, triangle, label, rich label, percentage bar, background overlay, heat map, dot, icon and trace annotators now draw boxes with reversed corners, such as `[40, 40, 10, 10]`, the same as ordered ones. Before, they could crash, draw nothing or draw differently; the dot and trace annotators were affected only with a non-default position such as `BOTTOM_CENTER`. The input `Detections` is not changed. Corner ordering respects masked coordinates, preserves custom anchor methods and avoids invoking subclass copy hooks. ([#3451](https://github.com/roboflow/supervision/pull/3451))

- **Video and utilities**: `sv.crop_image` now raises `ValueError` for masked coordinates without a deprecation window because using the hidden value could crop the wrong pixels. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Datasets and metrics**: LabelMe parsing now raises `ValueError` for masked point coordinates without a deprecation window because using hidden values could produce incorrect boxes and masks. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Detections**: Florence-2 parsing in `sv.Detections.from_vlm` now skips boxes, OCR quadrilaterals and polygon parts with masked coordinates without a deprecation window because hidden values could place detections incorrectly. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Detections**: `sv.LineZone` now keeps `np.longdouble` line directions at their original precision when computing endpoint projections and retries non-finite extended-precision projections with exact arithmetic. When the side calculation returns NaN and all values in the exact fallback are finite, it computes the determinant sign from the original values. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Datasets and metrics**: Preserve narrow `float16` box and polygon coordinates when applying the 1-based Pascal VOC export offset. ([#3438](https://github.com/roboflow/supervision/pull/3438))

- **Datasets and metrics**: `sv.DetectionDataset.from_coco` treats empty polygon lists such as `[[]]` and RLE dictionaries missing `counts` as box-only annotations. It skips mask allocation when masks are optional and no annotation in the image requires decoding. When area metadata is enabled, missing areas for these annotations fall back to bounding-box area even if masks are decoded for the image. Box-only export writes empty segmentation for the skipped encodings and preserves finite stored areas. ([#3444](https://github.com/roboflow/supervision/pull/3444))

- **Datasets and metrics**: `MeanAverageRecall` now counts only targets with areas in the inclusive COCO range `[0, 1e5**2]` for overall (`ObjectSizeCategory.ANY`) recall. Targets with `NaN` area are excluded. ([#3443](https://github.com/roboflow/supervision/pull/3443))

- **Masks and key points**: `Detections.with_fusion` with mask overlap now treats masked pixels in `np.ma.MaskedArray` masks as background, matching `mask_iou_batch`, `with_nms`, `with_soft_nms`, and `with_nmm`. ([#3442](https://github.com/roboflow/supervision/pull/3442))

- **Datasets and metrics**: Treat hidden entries in NumPy `MaskedArray` masks as background during `MeanAveragePrecision` mask evaluation. ([#3439](https://github.com/roboflow/supervision/pull/3439))

- **Video and utilities**: `Vector.center` avoids intermediate wraparound and overflow of scalar numbers while restoring NumPy's midpoint result types. Arrays and durations follow NumPy's own arithmetic. It widens a result when the promoted type would overflow. Large Python integers also work with floating-point coordinates when representable. ([#3448](https://github.com/roboflow/supervision/pull/3448), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554))

- **Video and utilities**: `--target_video_path` is now optional in the `traffic_analysis` `inference` example too; omit it for live preview when Tkinter and a display are available, or supply an output path to save the annotated video in headless environments. ([#3435](https://github.com/roboflow/supervision/pull/3435))

- **Video and utilities**: Prevent unsigned NumPy scalar wraparound when padding `sv.Rect` near image borders. ([#3440](https://github.com/roboflow/supervision/pull/3440))

- **Datasets and metrics**: `MeanAveragePrecision.compute()` now raises `ValueError` for missing or repeated IDs in the used portion of explicit `image_indices`. Too few IDs caused an `IndexError`. Repeated IDs let predictions match targets in other images, so a warning alone would keep reporting incorrect scores. Distinct integer IDs retain their exact values during evaluation, including values outside the signed 64-bit range. Omit `image_indices` or supply a unique ID per image. ([#3462](https://github.com/roboflow/supervision/pull/3462))

- **Datasets and metrics**: Preserve exact IoU threshold matches for large dense and `CompactMask` masks in `Precision`, `Recall`, `F1Score`, and `MeanAverageRecall`. Matching uses the mask overlap precision and the public `iou_thresholds` grid remains `float32`. ([#3441](https://github.com/roboflow/supervision/pull/3441))

- **Video and utilities**: `sv.plot_image` and `sv.plot_images_grid` preserve transparency in indexed Pillow images, including PNGs with a transparent index or an alpha table, without changing the source palette. ([#3468](https://github.com/roboflow/supervision/pull/3468))

- **Video and utilities**: `sv.get_video_frames_generator` with OpenCV now begins at the requested `start` frame of local variable frame rate and MPEG-TS videos, unless damage makes the decoder drop earlier frames, and except for HEVC in MPEG-TS on OpenCV 4.6. Previously OpenCV's index seek could silently begin at another frame, so splitting a video into ranges repeated and lost frames; because those frames were wrong, the change has no deprecation period. Reaching a far `start` takes longer, because the timestamps up to `start`, and past it in formats such as MPEG-TS whose timestamps can restart, are read to confirm the position; when they cannot confirm it, all earlier frames are decoded. On macOS, local OpenCV seeks count earlier frames to avoid loading PyAV’s native libraries into the same process. The timestamp check also works with PyAV 19, which removed the `metadata_errors` option of `av.open`. ([#3461](https://github.com/roboflow/supervision/pull/3461), [#3536](https://github.com/roboflow/supervision/pull/3536))

- **Detections**: `Detections.get_anchors_coordinates` uses actual vertices and edge midpoints for perspective quadrilaterals such as EasyOCR boxes. Anchors are stable under cyclic shifts and winding reversal of consecutive convex quadrilateral corners. ([#3447](https://github.com/roboflow/supervision/pull/3447))

- **Detections**: Fixed `sv.Detections.from_sam3` silently dropping predictions sent with `format="rle"`. Their masks are now decoded like polygon predictions and resized when they differ from `resolution_wh`. RLE masks that cannot be decoded, including zero-sized grids, are skipped with a warning. Downsampling can remove all foreground pixels and skip a detection. ([#3465](https://github.com/roboflow/supervision/pull/3465))

- **Detections**: Pass `include_class_names=True` to `sv.Detections.from_azure_analyze_image` to store the selected tag name for each retained detection in `data["class_name"]` for default annotation labels. Empty results omit this field. ([#3466](https://github.com/roboflow/supervision/pull/3466))

## Releases

Each release links to its GitHub release page.

- <a id="0340-dec-16-2026"></a>[0.34.0](https://github.com/roboflow/supervision/releases/tag/0.34.0) · *Dec 16, 2026* · **Key point conversion, background annotation and faster masks and annotators**
    - **Deprecations**: Pillow tiles and non-integer slice sizes in `sv.InferenceSlicer`, `bool` resolutions, boolean row indexing and non-finite polygon vertices now warn and change in `0.37.0`.
    - <a id="0341-dec-18-2026"></a>[0.34.1](https://github.com/roboflow/supervision/releases/tag/0.34.1) · *Dec 18, 2026* · **Slicer key points, pycocotools-exact IoU and input-ordered smoothing**
    - <a id="0342-dec-22-2026"></a>[0.34.2](https://github.com/roboflow/supervision/releases/tag/0.34.2) · *Dec 22, 2026* · **Checked inputs, exact `LineZone` counts and YOLO prediction loading**
        - **Deprecations**: Boolean, complex and date or time values accepted by `sv.crop_image`, `sv.scale_image`, `labelme_shapes_to_detections`, CreateML import and `from_florence_2` now warn and raise `ValueError` from `0.37.0`.
    - <a id="0343-dec-26-2026"></a>[0.34.3](https://github.com/roboflow/supervision/releases/tag/0.34.3) · *Dec 26, 2026* · **Dates in JSON output, alpha-preserving plots and overflow-safe geometry**
        - **Deprecations**: Boolean, non-real and non-finite padding in `sv.pad_boxes` and boolean or NumPy complex `opacity` in `sv.tint_image` now warn and raise `ValueError` from `0.37.0`.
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
