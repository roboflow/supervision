---
description: Unreleased changes and the full release list of the supervision Python library, with links to every GitHub release and to the per-topic changelog pages.
date_modified: 2026-12-10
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

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` now rounds polygon mask vertices to the nearest pixel after scaling them from Gemini's 0-1000 range to `resolution_wh`, as it already does for `sv.VLM.FLORENCE_2` and as `sv.Detections.from_inference` does. The scaled vertices usually fall between whole pixels and were truncated instead, which moved every vertex that rounds up one pixel up or to the left, so the mask no longer lined up with the box from `box_2d`: on a 10x10 image, a square with corners at 260 and 760 has the box `[2.6, 2.6, 7.6, 7.6]`, and its mask now fills rows and columns 3-8 instead of 2-7. Boxes are unchanged. ([#3254](https://github.com/roboflow/supervision/pull/3254))

- **Video and utilities**: `sv.JSONSink` now writes dictionaries in `custom_data` or `detections.data` whose keys are NumPy integer, floating-point or boolean scalars, such as the `np.int64` class IDs in `dict(zip(*np.unique(detections.class_id, return_counts=True)))`, with the keys of their Python values, so `{np.int64(2): 5}` is written as `{"2": 5}`, as a plain `int` key is. Before, closing the sink raised `TypeError: keys must be str, int, float, bool or None, not int64` part-way through writing, which left a truncated, invalid JSON file and lost every row buffered during the run. Keys that JSON has no key type for, such as complex numbers, `np.longdouble` and `np.datetime64` values whose Python equivalents are dates or datetimes, still raise `TypeError`. Nanosecond `np.datetime64` keys other than `NaT` convert to integers; `NaT` becomes the key `"null"`. If normalization makes distinct keys equal, or a NumPy key has the same JSON name as a string key, closing the sink raises `ValueError` rather than silently dropping an entry. ([#3251](https://github.com/roboflow/supervision/pull/3251))

- **Masks and key points**: `sv.KeyPoints.from_mediapipe` now gives hand and face landmarks from the Tasks API `HandLandmarker` and `FaceLandmarker` confidence `1.0` on MediaPipe 0.10.26 and earlier, as it already did on later MediaPipe releases and for the legacy `Hands` and `FaceMesh` solutions. These hand and face models output no visibility score, and those MediaPipe releases report the unset `visibility` as `0.0` instead of `None`, so every landmark got confidence `0.0`: a filter such as `key_points.keypoint_confidence > 0.5` hid them all, and `as_detections()` gave every hand and face confidence `0.0`. Pose landmarks keep their visibility scores. ([#3250](https://github.com/roboflow/supervision/pull/3250))

- **Masks and key points**: `sv.filter_segments_by_distance` with `mode="edge"` now computes the Euclidean distance between the nearest pixels of two components in float64. It used OpenCV's 3x3 chamfer approximation of the distance transform, which counts a horizontal or vertical step as 0.955 px and a diagonal step as 1.369 px, so distances were off by up to 4.5% and the error depended on direction: with `absolute_distance=100` a segment 104 px to the right of the main component was kept, while one 98.4 px away along a 2:1 slope was removed, and a segment exactly 5 px away (3 px across, 4 px down) was removed at `absolute_distance=5`. The filter keeps segments whose computed distance is at most the threshold, in pixels. `mode="centroid"` is unchanged. ([#3244](https://github.com/roboflow/supervision/pull/3244))

- **Annotators**: `JointAngleAnnotator` skips a joint whose arc and label, including the stroke of thick label text, lie entirely outside the scene. A joint near the edge of the 32-bit pixel range no longer raises `cv2.error` while drawing its label or paints a stray full-width stripe across the frame; joints that paint any pixel of the scene draw exactly as before. `VertexEllipseAreaAnnotator` on Pillow `La` images now works only inside each ellipse's bounding box, clipped to the frame, instead of allocating full-frame temporary arrays for every ellipse (a peak of about 37 MB or more per ellipse at 1920x1080); the output is unchanged. The saving depends on how much smaller that box is than the frame: an ellipse whose box covers the frame still allocates frame-sized arrays. `sv.joint_angles` no longer raises `FloatingPointError` for tiny or subnormal coordinates when NumPy is set to raise on underflow (`np.seterr(under="raise")`). ([#3262](https://github.com/roboflow/supervision/pull/3262))

- **Annotators**: On a Pillow image in mode `La` (grayscale with premultiplied alpha), paint of a transparent pixel's own luminance now turns visible in two more cases, as it already did elsewhere. Text drawn by `sv.draw_text` without a background stayed transparent: default black text on a transparent black `La` image changed no pixel. And inside a custom annotator, drawing helpers, annotators and icon overlays called on an `(H, W, 1)` view of the scene, such as `scene[:, :, None]`, `scene.reshape(height, width, 1)` or `scene[:, ::2, None]`, recorded none of that paint: a black filled `sv.draw_rectangle` on `scene[:, :, None]` of a transparent black image left every pixel transparent, while the same call on `scene` made its pixels opaque. Both now record the paint, so its pixels turn opaque, or take a translucent paint's opacity, as on the 2-D scene; drawing that changes the luminance is unchanged. ([#3262](https://github.com/roboflow/supervision/pull/3262))

- **Datasets and metrics**: `sv.DetectionDataset.from_yolo` now loads an image as one without annotations when its label file is removed during the load, before the loader opens it, as it does for an image with no label file, instead of raising `FileNotFoundError`. An image whose label file is removed after the loader reads it still keeps its annotations. Its warning about a label file shared by several images now compares each later path with one that still names that file, so removing or retargeting one path during the load no longer hides the sharing between the paths that still name it: with `a.txt`, `b.txt` and `c.txt` linked to one file and `a.txt` retargeted after it is read, the loader warned about none of them and now warns that the file is shared by `b.jpg` and `c.jpg`. `sv.metrics.get_object_size_category` and `sv.metrics.get_detection_size_category` now raise `TypeError` when they size boxes or oriented boxes from an array with a complex dtype. `sv.metrics.get_detection_size_category` still uses `area` from `detections.data` when it is present, without checking the coordinates. Before, a box dropped the imaginary part with only a `ComplexWarning`, so `[[0, 0, 10 + 1000j, 10 + 1000j]]` was sized as the small box `[[0, 0, 10, 10]]`, and an oriented box was sized without a warning by the absolute value of a complex area, so the corners `[[0, 0], [10 + 500j, 0], [10, 10], [0, 10]]` measured about 2502 square pixels, a medium object. ([#3260](https://github.com/roboflow/supervision/pull/3260))

- **Video and utilities**: `sv.JSONSink` now iterates a `list` or `tuple` subclass once, even when the data holds it more than once, and writes each item as its iterator yields it. The file writer iterated the subclass again, so a subclass that iterates only once or shares one iterator was written empty or as malformed JSON such as `[{"v": ]}]`, one whose iterator reuses one buffer for every item could repeat one item for all of them or raise `ValueError` for a `NaN` item, and one whose `__len__` exceeds `sys.maxsize` raised `OverflowError`. A buffer that is itself a `list` or `tuple` subclass is iterated once too, so it is written with its first state for every item. `sv.JSONSink.append` copies such a value the same way, once even when it is broadcast to several detections. It does so inside a NumPy object array too, where a reused buffer repeated its first state. It broadcasts a list whose `__len__` exceeds `sys.maxsize` instead of raising `OverflowError`, as `sv.CSVSink.append` now does too. ([#3258](https://github.com/roboflow/supervision/pull/3258))

- **Datasets and metrics**: `supervision.io.file.save_yaml_file` writes a NumPy object array that the data reaches more than once in full the first time and as a YAML alias after that, as it does for tuples. Since `0.33.1` each visit wrote the whole array again, so object arrays that each hold the previous level twice grew the file exponentially: 16 such levels wrote about 2.7 MB, now under 1 KB. ([#3258](https://github.com/roboflow/supervision/pull/3258))

- **Datasets and metrics**: `supervision.io.file.save_yaml_file` keeps the Python-specific tag of a NumPy `NaN` mapping key, such as `np.float32("nan")`, as `0.33.0` did, so distinct `NaN` keys load back as distinct keys with `yaml.unsafe_load`. Since `0.33.1` such keys were written as plain `.nan`, which a YAML loader reads as one shared `nan`, so loading kept only the last of their values. A file with such a key now needs an unsafe loader; `supervision.io.file.read_yaml_file` rejects it. ([#3258](https://github.com/roboflow/supervision/pull/3258))

- **Datasets and metrics**: `sv.DetectionDataset.as_coco` now saves a mask that is a single horizontal or vertical run of pixels, such as a line one pixel thick or a single pixel, as RLE with `iscrowd=1` when `iscrowd` is not in `detections.data`, as it already does for masks with holes or several disconnected parts. Such a mask traces no polygon, so it was written as `"segmentation": []` with a `UserWarning`; `pycocotools` raised `IndexError` on that annotation, for example in `COCO.annToMask` and in `COCOeval` with `iouType="segm"`, and `sv.DetectionDataset.from_coco` did not restore its pixels. When `detections.data` holds `iscrowd=0`, such a mask is still written as `"segmentation": []`. ([#3240](https://github.com/roboflow/supervision/pull/3240))

- **Detections**: Assigning a list to `data` through `sv.Detections.__setitem__` or `sv.KeyPoints.__setitem__`, as in `detections["polygons"] = polygons`, now stores a list that NumPy cannot build one array from, such as polygons with different vertex counts, as given, as the `sv.Detections` and `sv.KeyPoints` constructors already do. Before, the assignment raised `ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape ...` with NumPy 1.24 or later, and stored an object array with older NumPy. Lists that NumPy can build one array from are still stored as arrays. Merging mixed list and array data for the same key preserves their rows in a list, and fusion accepts ragged data alongside arrays. ([#3239](https://github.com/roboflow/supervision/pull/3239))

- **Detections**: `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` now rounds polygon vertices to the nearest pixel for `<REFERRING_EXPRESSION_SEGMENTATION>` and `<REGION_TO_SEGMENTATION>`, as `sv.Detections.from_inference` already does. The post-processing of the `microsoft/Florence-2-*` checkpoints, loaded with `trust_remote_code=True`, returns polygon vertices as floats, usually between whole pixels, and casting them to `int` truncated them instead, which moved every vertex that rounds up one pixel up or to the left, in both the mask and the box: a square with corners at 2.6 and 7.6 now fills rows and columns 3-8 instead of 2-7, and its box is `[3, 3, 8, 8]` instead of `[2, 2, 7, 7]`. Integer vertices, such as those from the Florence-2 processor built into `transformers`, are unchanged. ([#3238](https://github.com/roboflow/supervision/pull/3238))

- **Annotators**: `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `smart_position=True` now spread labels within the frame. Before, the labels were spread apart without regard to the frame and then shifted back into it, so a label pushed past a frame edge could land on top of its neighbor again: for detections `[5, 10, 105, 200]` and `[30, 15, 130, 210]` near the top-left corner of a 640x480 frame, labelled `person 0.91` and `person 0.88`, the second label hid the end of the first. Now pushes are limited by the frame, although labels can remain overlapping when their calculated pushes are blocked by frame edges. Labels that spreading never pushes past a frame edge are placed as before. `supervision.detection.shapes.boxes.spread_out_boxes` takes a new optional `resolution_wh` argument for this and promotes low-precision floating coordinates during bounded spreading. ([#3237](https://github.com/roboflow/supervision/pull/3237))

- **Video and utilities**: `sv.VideoInfo.from_video_path` now reports the real frame count and rate of short Matroska and WebM files, such as browser recordings. These containers store no frame count, so for a short file FFmpeg guessed the rate and derived the count from it: a 4-frame recording reported 3 frames at 33 fps. For local Matroska and WebM files reporting up to 64 frames, the video packets are now counted without decoding, skipping VP8 frames marked as not shown, and when the count differs from the metadata both values come from the packet timestamps. Other files, longer ones, and short ones whose count matches keep their metadata values; a short recording with a much longer audio track still reports a count derived from its duration. ([#3235](https://github.com/roboflow/supervision/pull/3235))

- **Annotators**: `sv.draw_text` and `sv.VertexLabelAnnotator` now size the background box of text that contains `\n` to cover every line. Before, the box covered only the first line, so the other lines were drawn outside it. This applies with OpenCV 5.0 and with the built-in fallback when OpenCV is not installed. ([#3245](https://github.com/roboflow/supervision/pull/3245))

- **Annotators**: `sv.LineZoneAnnotator` keeps all lines of multiline count labels visible when orienting text to the line. ([#3236](https://github.com/roboflow/supervision/pull/3236))

- **Video and utilities**: Without OpenCV, `sv.draw_text`, `sv.VertexLabelAnnotator` and `sv.LineZoneAnnotator` now draw text that contains `\n` on several lines, as OpenCV 5.0 does, instead of raising `RuntimeError` on Pillow builds with raqm. Leading line breaks and one trailing `\n` add no line, and the other characters `str.splitlines` treats as line breaks are drawn as `?`. ([#3236](https://github.com/roboflow/supervision/pull/3236))

- **Annotators**: `sv.HaloAnnotator` uses vectorized exact arithmetic for large `int64` and `uint64` halo pixels when all weights in a blend batch are at most 1 and have at most `float64` precision. This avoids per-channel Python arithmetic while preserving exact movement toward the halo color. ([#3234](https://github.com/roboflow/supervision/pull/3234))

## Releases

Each release links to its GitHub release page.

- <a id="0330-dec-5-2026"></a>[0.33.0](https://github.com/roboflow/supervision/releases/tag/0.33.0) · *Dec 5, 2026* · **Detection fusion and faster Inference parsing**
    - **Breaking changes, removals and deprecations**: Check native oriented-box payloads, overlap-filter values, removed arguments and deprecated APIs before upgrading.
    - <a id="0331-dec-9-2026"></a>[0.33.1](https://github.com/roboflow/supervision/releases/tag/0.33.1) · *Dec 9, 2026* · **Oriented boxes, La scenes and safer video writing**
    - <a id="0332-dec-10-2026"></a>[0.33.2](https://github.com/roboflow/supervision/releases/tag/0.33.2) · *Dec 10, 2026* · **Safer classification export, JSON-ready line counts and annotator fixes**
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
