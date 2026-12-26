---
description: Pending changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-22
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

- **Video and utilities**: `sv.crop_image` now raises `ValueError` for masked coordinates without a deprecation window because using the hidden value could crop the wrong pixels. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Datasets and metrics**: LabelMe parsing now raises `ValueError` for masked point coordinates without a deprecation window because using hidden values could produce incorrect boxes and masks. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Detections**: Florence-2 parsing in `sv.Detections.from_vlm` now skips boxes, OCR quadrilaterals and polygon parts with masked coordinates without a deprecation window because hidden values could place detections incorrectly. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Detections**: `sv.LineZone` now keeps `np.longdouble` line directions at their original precision when computing endpoint projections and retries non-finite extended-precision projections with exact arithmetic. When the side calculation returns NaN and all values in the exact fallback are finite, it computes the determinant sign from the original values. ([#3446](https://github.com/roboflow/supervision/pull/3446))

- **Datasets and metrics**: Preserve narrow `float16` box and polygon coordinates when applying the 1-based Pascal VOC export offset. ([#3438](https://github.com/roboflow/supervision/pull/3438))

- **Video and utilities**: `sv.tint_image` raises a descriptive `ValueError` for invalid opacity values, including NumPy durations that previously failed during numeric operations and NumPy complex values whose nonzero imaginary component was previously discarded. Boolean and NumPy complex values with zero imaginary part are deprecated in `0.35.0` and will raise `ValueError` from `0.38.0`. The blend computes the BGR complement before converting weights to Python floats and casts BGRA coverage directly to float32. ([#3434](https://github.com/roboflow/supervision/pull/3434))

- **Detections**: `sv.pad_boxes` now raises an argument-specific `ValueError` when boolean, non-real, or non-finite padding cannot be used. Previously successful calls, including Boolean padding, integer-convertible strings or NumPy durations on integer boxes, and non-finite padding on floating boxes, keep their results and warn from `0.35.0`. These inputs will raise `ValueError` from `0.38.0`. Pass finite real padding values instead. ([#3433](https://github.com/roboflow/supervision/pull/3433))

- **Detections**: `sv.PolygonZone.occupancy_ratio` and detection footprint rasterization now accept oriented box coordinates in both `(N, 4, 2)` and flat `(N, 8)` layouts. ([#3430](https://github.com/roboflow/supervision/pull/3430))

- **Video and utilities**: The YOLO traffic analysis example now allows live preview without requiring `--target_video_path`. ([#3429](https://github.com/roboflow/supervision/pull/3429))

- **Video and utilities**: `plot_image` and `plot_images_grid` now preserve alpha when displaying BGRA NumPy arrays and Pillow images in `RGBA`, `RGBa`, `LA`, `La`, or `PA` mode. ([#3427](https://github.com/roboflow/supervision/pull/3427))

- **Video and utilities**: Fixed `Vector.cross_product` wrapping, flipping sign, or overflowing on NumPy integer and narrow floating-point scalar coordinates (`float16`, `float32`). Integer results widen as needed to preserve the value. Narrow floats widen to `float64` when the computed finite value exceeds the promoted type’s range or would round from nonzero to zero on conversion. Nonfinite mixed results again respect NumPy error settings and can raise `FloatingPointError`. ([#3424](https://github.com/roboflow/supervision/pull/3424), [#3475](https://github.com/roboflow/supervision/pull/3475))

- **Detections**: `Detections.merge` and `Detections.with_nmm` treat hidden pixels in dense `MaskedArray` masks as background when stacking or unioning masks. ([#3425](https://github.com/roboflow/supervision/pull/3425))

- **Video and utilities**: Fixed `sv.get_polygon_center` overflowing to `NaN` (with `RuntimeWarning`) or underflowing shoelace products for extreme finite `float64` coordinates. For finite coordinates with magnitude at least `2**52` or when intermediate arithmetic overflows or underflows, the centroid is calculated and rounded using exact fractions to avoid cancellation and double rounding. ([#3423](https://github.com/roboflow/supervision/pull/3423), [#3475](https://github.com/roboflow/supervision/pull/3475))

- **Datasets and metrics**: `parse_polygon_points` now raises a descriptive `ValueError` for Pascal VOC `<polygon>` elements with an odd number of coordinate values instead of `IndexError`, and returns an empty `(0, 2)` `float64` array instead of a 1D `(0,)` array for an empty `<polygon/>`. ([#3422](https://github.com/roboflow/supervision/pull/3422))

- **Video and utilities**: Fixed `sv.ImageSink` and other image writes losing the alpha channel of BGRA images saved as BMP when OpenCV is not installed. The file now declares its alpha channel, as OpenCV's does, instead of reading back as an opaque BGR image. ([#3420](https://github.com/roboflow/supervision/pull/3420))

- **Video and utilities**: `sv.JSONSink` now writes Python dates and times and NumPy timestamps with Python date or datetime equivalents as ISO 8601 strings, including inside arrays and as dictionary keys. Previously, these values raised `TypeError`; timestamps with integer equivalents, including nanosecond values and some out-of-range dates, retain their integer counts. `NaT` values remain `null` and keys remain `"null"`. The sink also rejects date keys that would duplicate another JSON name and writes NumPy scalars boxed in zero-dimensional object arrays. ([#3398](https://github.com/roboflow/supervision/pull/3398))

- **Annotators**: `sv.Color.from_hex` now raises a clearer `TypeError` for non-string inputs. The RGB, BGR, RGBA and BGRA tuple constructors report incomparable channel values with `ValueError` and reject NumPy durations at construction. Durations previously passed validation and could raise during conversion to hex. ([#3432](https://github.com/roboflow/supervision/pull/3432))

## Releases

Each release links to its GitHub release page.

- <a id="0340-dec-16-2026"></a>[0.34.0](https://github.com/roboflow/supervision/releases/tag/0.34.0) · *Dec 16, 2026* · **Key point conversion, background annotation and faster masks and annotators**
    - **Deprecations**: Pillow tiles and non-integer slice sizes in `sv.InferenceSlicer`, `bool` resolutions, boolean row indexing and non-finite polygon vertices now warn and change in `0.37.0`.
    - <a id="0341-dec-18-2026"></a>[0.34.1](https://github.com/roboflow/supervision/releases/tag/0.34.1) · *Dec 18, 2026* · **Slicer key points, pycocotools-exact IoU and input-ordered smoothing**
    - <a id="0342-dec-22-2026"></a>[0.34.2](https://github.com/roboflow/supervision/releases/tag/0.34.2) · *Dec 22, 2026* · **Checked inputs, exact `LineZone` counts and YOLO prediction loading**
        - **Deprecations**: Boolean, complex and date or time values accepted by `sv.crop_image`, `sv.scale_image`, `labelme_shapes_to_detections`, CreateML import and `from_florence_2` now warn and raise `ValueError` from `0.37.0`.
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
