---
description: Unreleased changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-16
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

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.KOSMOS_2` and `supervision.detection.inference.vlm.from_kosmos_2` now skip malformed entity entries, non-finite boxes, and boxes that overflow scaling while keeping valid detections from the same response. Each box must convert to four finite `float64` coordinates and remain finite after scaling. ([#3376](https://github.com/roboflow/supervision/pull/3376))

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.DEEPSEEK_VL_2` and `supervision.detection.inference.vlm.from_deepseek_vl_2` now skip malformed boxes, non-finite coordinates, and boxes that overflow `float32` during scaling while keeping valid detections from the same response. Each box must provide four finite coordinates and stay finite after scaling. ([#3377](https://github.com/roboflow/supervision/pull/3377))

- **Video and utilities**: `sv.resize_image(..., keep_aspect_ratio=True)` and `sv.letterbox_image` now raise `ValueError` when the source image has zero width or height. When both dimensions were zero, these calls previously raised `ZeroDivisionError`. ([#3373](https://github.com/roboflow/supervision/pull/3373))

- **Detections**: `sv.oriented_box_iou_batch` now preserves integer offsets when signed coordinates would wrap around or when mixing signed and unsigned, or integer and `float32` or `float64`, coordinates above `2**53`. Previously, overlapping boxes could score zero or distinct boxes could score as identical. ([#3371](https://github.com/roboflow/supervision/pull/3371))

- **Detections**: `sv.InferenceSlicer` now translates flat `(N, 8)` oriented box coordinates from each tile into full-image coordinates without a broadcasting error. The coordinates stay flat during translation. ([#3369](https://github.com/roboflow/supervision/pull/3369))

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.MOONDREAM` and `supervision.detection.inference.vlm.from_moondream` now skip malformed boxes and keep valid boxes from the same response. Each box must be a dictionary with four scalar coordinates that convert to finite `float64` values and remain finite after scaling. ([#3367](https://github.com/roboflow/supervision/pull/3367))

- **Detections**: `sv.DetectionsSmoother.update_with_detections` returns the smoothed tracks in the order of the input rows; before, they came back in the order the tracks first appeared, so labels or other per-row values built before smoothing could end up on the wrong boxes. Detections with a negative `tracker_id` still come last. ([#3357](https://github.com/roboflow/supervision/pull/3357))

- **Datasets and metrics**: `sv.metrics.MeanAveragePrecision` now counts a box IoU that lands exactly on an IoU threshold as a match at it, as pycocotools does, also for normalized and other small boxes. `sv.box_iou_batch_with_jaccard` added `np.spacing(1)` to every union, so a prediction `[0, 0, 0.65, 0.1]` on a target `[0, 0, 1, 0.1]` got an IoU of 0.6499999999999986 instead of 0.65 and scored mAP@[.50:.95] 0.3 instead of 0.4. The IoU now uses pycocotools' arithmetic, areas from `w * h` and no epsilon, clipped to [0, 1]; as in pycocotools, a box compared with itself can score slightly below 1.0. A box whose far edge lies more than `2**26` sides from the origin still takes that side from `x + w - x`, as in `0.34.0`, to keep the area calculation consistent with the rounded edge. Boxes that do not overlap keep an IoU of 0, and NaN coordinates still give NaN. IoU values from `sv.box_iou_batch_with_jaccard` can differ from `0.34.0`, mostly in their last digits and by more for tiny unions, which the epsilon distorted, with no deprecation, because the old values made mAP wrong. ([#3356](https://github.com/roboflow/supervision/pull/3356))

- **Masks and key points**: `sv.InferenceSlicer` now translates packed `keypoints_xy` into full-image coordinates alongside boxes in single and batched callbacks. In `0.34.0`, converted pose detections kept tile-local key points after their boxes moved, producing incorrect joint positions. Real joints now receive the box offset, including invisible joints; padding receives no offset. Integer coordinates and offsets use `int64` when translated values fit, otherwise `float64`; other inputs follow NumPy addition. Floating-point conversion may round large integers, including padding values. A callback that returns no detections with an empty `keypoints_xy` list no longer raises a broadcasting error. ([#3351](https://github.com/roboflow/supervision/pull/3351))

- **Datasets and metrics**: LabelMe exports now write `imagePath` relative to the JSON directory, pointing to copied images or the original images for annotations-only exports. Previously, `0.34.0` wrote only the basename, so Labelme could not open exports with images in another directory, or could read an unrelated same-named image beside the JSON. The exporter uses an absolute path when a relative reference would not identify the intended image, such as across Windows drives or when resolving the annotation directory changes the directory used for relative lookup. ([#3350](https://github.com/roboflow/supervision/pull/3350))

- **Video and utilities**: Download notebook source from the repository linked in the docs. The documentation site now serves rendered notebooks and no longer hosts direct `.ipynb` downloads. Pages of older releases whose content matches another release share one page through a JavaScript loader, so those pages need JavaScript enabled. ([#3352](https://github.com/roboflow/supervision/pull/3352))

- **Video and utilities**: The documentation site has a new **Examples** tab with a card and a page for every runnable example in `examples/`, built from its `README.md` and linked to the source files on GitHub. ([#3363](https://github.com/roboflow/supervision/pull/3363))

## Releases

Each release links to its GitHub release page.

- <a id="0340-dec-16-2026"></a>[0.34.0](https://github.com/roboflow/supervision/releases/tag/0.34.0) · *Dec 16, 2026* · **Key point conversion, background annotation and faster masks and annotators**
    - **Deprecations**: Pillow tiles and non-integer slice sizes in `sv.InferenceSlicer`, `bool` resolutions, boolean row indexing and non-finite polygon vertices now warn and change in `0.37.0`.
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
