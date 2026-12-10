---
description: Unreleased changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-09
---

# Changelog

Unreleased changes are listed below. Released changes are grouped by topic, newest release first:

- [Detections, tracking and zones](changelog/detections.md) — `Detections`, model connectors, overlap and NMS, zones, tracking, slicing and VLM parsing.
- [Masks and key points](changelog/masks_key_points.md) — Masks, `CompactMask`, polygons, semantic segmentation and `KeyPoints`.
- [Annotators and drawing](changelog/annotators.md) — Annotators, colors, palettes, drawing helpers and depth rendering.
- [Video, images and utilities](changelog/video_io.md) — Video and image helpers, sinks, windows, the cv2-free fallback, packaging, docs and examples.
- [Datasets and metrics](changelog/datasets_metrics.md) — Dataset loaders and exporters (YOLO, COCO, Pascal VOC), splits, mAP, mAR and confusion matrices.

## Unreleased

- **Masks and key points**: `sv.Detections.from_semantic_segmentation` now converts Pillow's `OSError` and `SyntaxError` during PNG pixel decoding to a descriptive `ValueError`. ([#3211](https://github.com/roboflow/supervision/pull/3211))

- **Datasets and metrics**: `ClassificationDataset.as_folder_structure` requires class labels to be single path components, rejecting nested labels even when they remain within the output directory. It also rejects destinations that resolve outside the output directory, including paths redirected by symlinks. ([#3202](https://github.com/roboflow/supervision/pull/3202))

<!-- Add one bullet per change, starting with a bold topic label: `**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**`, `**Datasets and metrics**`. The release owner moves each entry to its topic page. See AGENTS.md. -->

- **Masks and key points**: `sv.VertexLabelAnnotator` draws labels for explicitly visible, nonzero key points near `[0, 0]`; the exact origin remains a missing key point marker. ([#3198](https://github.com/roboflow/supervision/pull/3198))

- **Datasets and metrics**: `supervision.io.file.save_yaml_file` writes `tuple` values, including instances of `tuple` subclasses such as a `NamedTuple`, as plain YAML lists instead of `!!python/tuple` tags that `supervision.io.file.read_yaml_file` could not load. Shared references and cycles are preserved, while tuple mapping keys retain their Python-specific tags. ([#3199](https://github.com/roboflow/supervision/pull/3199))

- **Masks and key points**: `sv.VertexLabelAnnotator` no longer labels key points at `[0, 0]`, the missing key point marker, when `visible` is set, for example with `key_points.visible = key_points.keypoint_confidence > 0.3`. It drew their labels in the top-left corner of the image, while `sv.VertexAnnotator` and `sv.EdgeAnnotator` already skipped these points. ([#3196](https://github.com/roboflow/supervision/pull/3196))

- **Masks and key points**: `sv.EdgeAnnotator(edges=[])` now draws no edges. Only `edges=None` looks up a skeleton by vertex count, as documented, but an empty sequence was treated like `None`, so the annotator drew the full skeleton it found, for example the COCO skeleton for 17 key points. The dictionary form already drew nothing for a class mapped to an empty list. ([#3195](https://github.com/roboflow/supervision/pull/3195))

- **Detections**: `sv.oriented_box_iou_batch` and `sv.mask_iou_batch`, including with `sv.CompactMask` inputs, now accept `overlap_metric` as a case-insensitive name such as `"ios"`, as `sv.box_iou_batch` and `Detections.with_nms` already do. Before, every string, even `"IOS"`, raised `ValueError: overlap_metric IOS is not supported, only 'IOU' and 'IOS' are supported`. An unknown name now raises the same `ValueError` as in `sv.box_iou_batch`. ([#3192](https://github.com/roboflow/supervision/pull/3192))

- **Annotators**: `sv.HaloAnnotator` no longer changes pixels outside the halo on scenes that are not `uint8`. Before, nearby rows were rewritten as `uint8` values, so on a `uint16` frame a pixel 220 px from the halo went from 1000 to 255, and on a `float32` frame 10.7 became 10.0. The old path could also alter the alpha channel of a 4-channel frame; the new one keeps it. Halo pixels are now blended in the scene's own dtype, with colors as 0–255 values as before. `uint8` scenes are unchanged. ([#3233](https://github.com/roboflow/supervision/pull/3233))

- **Annotators**: `sv.RichLabelAnnotator` now draws the colors it was given on Pillow images in the `CMYK`, `YCbCr`, `LAB` and `HSV` modes, such as a CMYK JPEG opened with `Image.open`, as `sv.LabelAnnotator` already does. Before, Pillow read each RGB color as values of the scene's own color space, so on a CMYK image a red label with white text came out solid black, and on the other modes the labels took unrelated colors. ([#3215](https://github.com/roboflow/supervision/pull/3215))

- **Detections**: `sv.InferenceSlicer` now filters detections without `class_id`, such as `sv.Detections.from_easyocr` results, class-agnostically with `NON_MAX_SUPPRESSION` or `NON_MAX_MERGE`. For nonempty detections, both filters still require `confidence`, and nonempty slices must consistently provide or omit `class_id`. Detections with `class_id` are still filtered per class. ([#3191](https://github.com/roboflow/supervision/pull/3191))

- **Datasets and metrics**: `sv.DetectionDataset.as_labelme` and `sv.DetectionDataset.as_coco` now raise before writing any file, as `as_yolo` and `as_pascal_voc` already do. `as_labelme` copied every image before rejecting images that share a stem, such as `frame.jpg` and `frame.png`, which would write the same `.json` file, and `as_coco` copied every image before rejecting a `starting_image_id` or `starting_annotation_id` below 1, leaving a partial export behind. ([#3197](https://github.com/roboflow/supervision/pull/3197))

- **Datasets and metrics**: `DetectionDataset.as_createml` and `DetectionDataset.as_labelme` no longer raise `ValueError` for an image without objects whose annotation has no `class_id`, such as `sv.Detections(xyxy=np.empty((0, 4)))`. The image is exported with no annotations, as `as_yolo`, `as_coco` and `as_pascal_voc` already do. Non-empty detections without `class_id` still raise. ([#3193](https://github.com/roboflow/supervision/pull/3193))

- **Detections**: `sv.LineZone.in_count_per_class`, `sv.LineZone.out_count_per_class` and `sv.LineZone.class_id_to_name` now use plain `int` keys for class IDs, as documented and as `sv.PolygonZone` already does. The count dictionaries still use `None` for detections without a class ID. Previously, class ID keys were NumPy integers, so `json.dumps` of the counts raised `TypeError: keys must be str, int, float, bool or None, not int64`. ([#3194](https://github.com/roboflow/supervision/pull/3194))

- **Annotators**: `sv.IconAnnotator` and `sv.draw_image` now reduce a 16-bit image to 8 bits by dropping the low byte, as OpenCV does when it reads it at 8 bits. Previously, when the loader returned `uint16` samples, they rounded to the nearest value, so colour and alpha can now be one level lower, and alpha from `65280` to `65534` stays fully opaque. ([#3224](https://github.com/roboflow/supervision/pull/3224))

- **Annotators**: `sv.TraceAnnotator` now ignores every negative tracker ID, as `sv.LineZone` does. Previously only `-1` was ignored, so an ID such as `-2` was stored and traced. ([#3223](https://github.com/roboflow/supervision/pull/3223))

- **Masks and key points**: Selecting rows or key points from `sv.KeyPoints` now returns copies of its arrays. Slices previously returned views, so editing a slice could modify the original key points. ([#3222](https://github.com/roboflow/supervision/pull/3222))

- **Detections**: `sv.LineZone` now leaves out of its crossing counts and track history detections whose `tracker_id` is not a non-negative whole number that fits `int64`, as `sv.PolygonZone` does for its track state. Previously fractional IDs such as `3.2` and `3.7` shared one track and could count a false crossing, booleans were counted, and `NaN` raised `ValueError`. ([#3219](https://github.com/roboflow/supervision/pull/3219))

- **Detections**: Qwen2.5-VL and Qwen3-VL skip boxes that overflow during coordinate scaling and retain the other detections. ([#3218](https://github.com/roboflow/supervision/pull/3218))

- **Detections**: `sv.denormalize_boxes` now returns `float32` for `float16` input so large image dimensions can be scaled without overflowing `float16`. ([#3217](https://github.com/roboflow/supervision/pull/3217))

- **Detections**: `sv.oriented_box_iou_batch` now computes overlap for large `float16` boxes without overflowing during coordinate subtraction. ([#3216](https://github.com/roboflow/supervision/pull/3216))

- **Annotators**: When the effective color lookup is `sv.ColorLookup.TRACK`, a pending track (`tracker_id == -1`) now turns grey only in its main color. `sv.LabelAnnotator` and `sv.RichLabelAnnotator` draw its label text in `text_color`, and `sv.DotAnnotator` and `sv.TriangleAnnotator` draw its outline in `outline_color`; an empty secondary palette retains the grey fallback. Before, the text and outline turned grey too, so the label text vanished into its grey background and the outline into the grey shape. ([#3214](https://github.com/roboflow/supervision/pull/3214))

- **Detections**: `sv.DetectionsSmoother` now validates `length` at initialization (rejecting booleans, non-integers, and values below `1` with `ValueError`) instead of silently dropping detections when `length=0` or failing lazily on the first update. Integer subclasses use their index value for the history length. `DetectionsSmoother.get_smoothed_detections` now drops `class_id` when any returned track has `class_id=None` (retaining class IDs when all tracks supply them) and keeps only `data` keys shared by all returned tracks so merging cached tracks with mismatched optional fields no longer raises `ValueError`. ([#3210](https://github.com/roboflow/supervision/pull/3210))

- **Annotators**: `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `max_line_length` set now split a label into lines at the same line boundaries as `str.splitlines`, as they already did without it. A label ending in a newline no longer gets an extra blank line in its box, and a carriage return no longer stays inside a line as a raw character. ([#3200](https://github.com/roboflow/supervision/pull/3200))

- **Annotators**: `sv.ComparisonAnnotator` now draws the legend for its non-empty `label_1`, `label_2` and `label_overlap` when both detection sets are empty, as it already did when either set had a detection. Before, it returned the scene unchanged, so in a video the legend disappeared from frames where neither set had a detection. ([#3230](https://github.com/roboflow/supervision/pull/3230))

- **Annotators**: `sv.RichLabelAnnotator` now draws on Pillow palette images (modes `P` and `PA`): labels are drawn on a color copy of the scene, and painted pixels are written back as palette indices, including paint matching a transparent pixel’s color. RGB palettes add the drawn colors in undefined opaque slots unused by untouched pixels, so while slots remain the labels match those on an RGB image, antialiased text included; RGBA palettes and colors without a free slot use the nearest opaque entry. Before, drawing a label raised `TypeError: color must be int, or tuple of one or two elements` on a `PA` image and could raise `ValueError: cannot allocate more than 256 colors` on a `P` image with a full palette, such as a 256-color GIF, and Pillow drew the text without antialiasing on `P` images. With the `rtl` extra installed, Arabic and Hebrew lines on palette images are now shaped with `khatt`, as on RGB and RGBA images. ([#3229](https://github.com/roboflow/supervision/pull/3229))

- **Annotators**: `sv.draw_image` now resizes a uint8 BGRA image whose alpha varies with alpha-weighted colors, as `sv.scale_image`, `sv.resize_image` and `sv.letterbox_image` already do. Before, the color hidden under fully transparent pixels, often black in a logo saved with a transparent background, bled into the visible edge, so a white logo drawn smaller or larger than its own size on a white scene got a grey outline. Images with uniform alpha, and images drawn at their own size, are unchanged. ([#3226](https://github.com/roboflow/supervision/pull/3226))

- **Datasets and metrics**: `sv.metrics.Precision`, `sv.metrics.Recall`, `sv.metrics.F1Score` and `sv.metrics.MeanAverageRecall` now accept an empty prediction without `class_id`, such as `sv.Detections(xyxy=np.empty((0, 4)))` for an image in which the model found nothing, and count that image's nonignored targets as missed, as `sv.metrics.MeanAveragePrecision` already does. Before, when the image had nonignored targets, `compute()` raised a `ValueError` saying that the metric requires `class_id` on both predictions and targets. Nonempty predictions without `class_id` are handled as before. ([#3225](https://github.com/roboflow/supervision/pull/3225))

- **Annotators**: `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `smart_position=True` now spread labels within the frame. Before, the labels were spread apart without regard to the frame and then shifted back into it, so a label pushed past a frame edge could land on top of its neighbor again: for detections `[5, 10, 105, 200]` and `[30, 15, 130, 210]` near the top-left corner of a 640x480 frame, labelled `person 0.91` and `person 0.88`, the second label hid the end of the first. Now no push moves a label past a frame edge, so a label pushed against an edge stays there while the labels overlapping it move away. Labels that spreading never pushes past a frame edge are placed as before. `supervision.detection.shapes.boxes.spread_out_boxes` takes a new optional `resolution_wh` argument for this. ([#3237](https://github.com/roboflow/supervision/pull/3237))

## Releases

Each release links to its GitHub release page.

- <a id="0330-dec-5-2026"></a>[0.33.0](https://github.com/roboflow/supervision/releases/tag/0.33.0) · *Dec 5, 2026* · **Detection fusion and faster Inference parsing**
    - **Breaking changes, removals and deprecations**: Check native oriented-box payloads, overlap-filter values, removed arguments and deprecated APIs before upgrading.
    - <a id="0331-dec-9-2026"></a>[0.33.1](https://github.com/roboflow/supervision/releases/tag/0.33.1) · *Dec 9, 2026* · **Oriented boxes, La scenes and safer video writing**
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
