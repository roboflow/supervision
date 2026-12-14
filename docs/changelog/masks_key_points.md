---
description: Release notes for masks and key points in the supervision Python library, every version from 0.1.0 to the latest.
date_modified: 2026-12-12
---

# Changelog: Masks and key points

Masks, `CompactMask`, polygons, semantic segmentation and `KeyPoints`. Entries are grouped by release, newest first. For the release list and unreleased changes, see the [changelog](../changelog.md).

### 0.33.3

- **Fixed**: `sv.KeyPoints.from_mediapipe` now gives hand and face landmarks from the Tasks API `HandLandmarker` and `FaceLandmarker` confidence `1.0` on MediaPipe 0.10.26 and earlier, as it already did on later MediaPipe releases and for the legacy `Hands` and `FaceMesh` solutions. These hand and face models output no visibility score, and those MediaPipe releases report the unset `visibility` as `0.0` instead of `None`, so every landmark got confidence `0.0`: a filter such as `key_points.keypoint_confidence > 0.5` hid them all, and `as_detections()` gave every hand and face confidence `0.0`. Pose landmarks keep their visibility scores. ([#3250](https://github.com/roboflow/supervision/pull/3250))
- **Fixed**: `sv.filter_segments_by_distance` with `mode="edge"` now computes the Euclidean distance between the nearest pixels of two components in float64. It used OpenCV's 3x3 chamfer approximation of the distance transform, which counts a horizontal or vertical step as 0.955 px and a diagonal step as 1.369 px, so distances were off by up to 4.5% and the error depended on direction: with `absolute_distance=100` a segment 104 px to the right of the main component was kept, while one 98.4 px away along a 2:1 slope was removed, and a segment exactly 5 px away (3 px across, 4 px down) was removed at `absolute_distance=5`. The filter keeps segments whose computed distance is at most the threshold, in pixels. `mode="centroid"` is unchanged. ([#3244](https://github.com/roboflow/supervision/pull/3244))

### 0.33.2

- **Changed**: Selecting rows or key points from `sv.KeyPoints` now returns copies of its arrays. Slices previously returned views, so editing a slice could modify the original key points. Objects nested inside those arrays, or inside list-valued `data` fields, are still shared. ([#3222](https://github.com/roboflow/supervision/pull/3222))
- **Fixed**: `sv.EdgeAnnotator(edges=[])` now draws no edges. Only `edges=None` looks up a skeleton by vertex count, as documented, but an empty sequence was treated like `None`, so the annotator drew the full skeleton it found, for example the COCO skeleton for 17 key points. The dictionary form already drew nothing for a class mapped to an empty list. ([#3195](https://github.com/roboflow/supervision/pull/3195))
- **Fixed**: `sv.VertexLabelAnnotator` no longer labels key points at exactly `[0, 0]`, the missing key point marker, when `visible` is set, for example with `key_points.visible = key_points.keypoint_confidence > 0.3`. It drew their labels in the top-left corner of the image, while `sv.VertexAnnotator` and `sv.EdgeAnnotator` already skipped these points. Visible key points near but not at `[0, 0]` are still labelled. ([#3196](https://github.com/roboflow/supervision/pull/3196), [#3198](https://github.com/roboflow/supervision/pull/3198))
- **Fixed**: `sv.Detections.from_semantic_segmentation` now raises a descriptive `ValueError` for truncated or invalid PNG pixel data, including cases where Pillow raised `SyntaxError`. ([#3211](https://github.com/roboflow/supervision/pull/3211))

### 0.33.1

- **Fixed**: `resize_masks` computes downscaled dimensions with integer arithmetic, so an exactly whole-number size is no longer one pixel short and, when `max_dimension` is positive and the mask is larger than it, the longest axis reaches the limit. Each spatial axis retains at least one pixel. Masks smaller than or equal to the limit are returned unchanged. Masks with a zero-sized spatial axis now raise `ValueError`. ([#3167](https://github.com/roboflow/supervision/pull/3167))
- **Fixed**: `sv.joint_angles` now measures key points whose `float64` coordinates are finite but so far apart that their difference overflows, instead of returning `NaN` with a `RuntimeWarning`. Coordinates beyond the `float64` range, possible with a wider `np.longdouble` array, are cast to `float64` first and are not covered by this fix. `sv.JointAngleAnnotator` skips a joint whose position is outside the 32-bit pixel range and still draws the others. `sv.JointAngleAnnotator` draws the plain number on OpenCV below 5, where the degree sign appeared as `??`. ([#3181](https://github.com/roboflow/supervision/pull/3181))

### 0.33.0

- **Key points and joint angles**: Joint-angle utilities measure angles in the image plane and draw them on a scene.
    - `sv.joint_angles` measures interior angles in degrees from `sv.KeyPoints`, with one row per skeleton and column per joint. Define each `JointAngle` in `supervision.key_points.angles` with a name and zero-based `start`, `joint` and `end` positions. It returns `NaN` for points hidden by `visible`, non-finite points, `[0, 0]` points excluded by `KeyPoints.as_detections`, or endpoints coinciding with `joint`. It ignores a third coordinate, so foreshortening affects the result. `sv.JointAngleAnnotator` skips `NaN`, draws arcs for angles of at least one degree and labels them in whole degrees unless `show_value=False`. Use a `sv.Color` or `sv.ColorPalette` for `color` and `text_color` and `color_lookup` values `INDEX`, `CLASS` or `KEYPOINT` (the `joint` point). On BGRA scenes (`(H, W, 4)`), arcs and labels blend by coverage and preserve alpha elsewhere. ([#2899](https://github.com/roboflow/supervision/pull/2899), [#3085](https://github.com/roboflow/supervision/pull/3085))
    - `sv.VertexEllipseAreaAnnotator`, `sv.VertexEllipseOutlineAnnotator` and `sv.JointAngleAnnotator` match BGR on opaque BGRA scenes, eliminating 2–3 levels of difference at antialiased edges. `sv.VertexEllipseHaloAnnotator` uses straight alpha on translucent scenes so hidden colors do not show through. ([#3147](https://github.com/roboflow/supervision/pull/3147))
- **Semantic segmentation and map annotators**: Semantic results can split into connected components, and dense maps can be painted directly.
    - `sv.Detections.from_semantic_segmentation` with `split_components=True` returns one detection per 8-connected patch of each class, with its class name, mask, tight box and mean `confidence` over the patch when a confidence map is supplied. Results sort by class ID, then by box top and left. The default `False` returns one detection per retained class. Class ID `0` is excluded by default. Change `background_id` or set it to `None` to retain that class. ([#3032](https://github.com/roboflow/supervision/pull/3032))
    - `sv.LabelMapAnnotator` overlays an `(H, W)` class-ID map using the class ID as the palette index and avoids per-class masks. It skips negative IDs and by default skips ID `0`. Set `background_id=None` to paint ID `0`. Maps other than a 2-D integer array matching the scene size raise `ValueError`. ([#3047](https://github.com/roboflow/supervision/pull/3047))
    - `sv.NormalMapAnnotator` handles normalized xyz maps and `sv.GradientMapAnnotator` handles scalar magnitudes or x/y derivatives. Both resize maps to NumPy or Pillow scenes and blend with configurable opacity, leaving invalid pixels unpainted. Gradients default to the 2nd–98th percentiles, use the valid minimum and maximum if those coincide, and accept a fixed display range. ([#2888](https://github.com/roboflow/supervision/pull/2888))

### 0.32.3

- **Key points**: `sv.KeyPoints.from_inference` keeps trailing key points with `num_keypoints`, `as_detections` keeps data fields on empty frames and the package imports with NumPy 1.21.
    - `sv.KeyPoints.from_inference` takes a `num_keypoints` argument, as `sv.KeyPoints.from_transformers` does, to keep trailing key points that every object in a result lost. Inference leaves out key points scored below `keypoint_confidence`, so the key point axis ended at the largest index any object kept: a frame whose people all lost their ankles loaded with 15 COCO key points instead of 17, `sv.EdgeAnnotator` found no skeleton and drew nothing, and `sv.KeyPoints.merge` refused to combine it with full frames. Pass the skeleton size, for example `num_keypoints=17`, to zero-fill the missing slots and retain the key point axis in empty frames. Without it the result is unchanged. ([#3064](https://github.com/roboflow/supervision/pull/3064))
    - `sv.KeyPoints.as_detections()` keeps `data` keys and the `class_id` dtype on frames without skeletons or key points, as it already did when every key point is invalid. It returned `sv.Detections.empty()` there, so an unguarded version of the recipe for attaching tracker IDs to key points raised `KeyError: 'row'` on a frame without people. Out-of-range `selected_keypoint_indices` now raise `IndexError` when there are no skeletons but the key point axis is nonempty, instead of only when skeletons are present. ([#3026](https://github.com/roboflow/supervision/pull/3026))
    - `import supervision` works again with NumPy 1.21, the oldest version supervision declares; a new CI job tests it with NumPy 1.21.6. It raised `TypeError: 'type' object is not subscriptable`, because a key point type alias subscripted `np.integer`, which NumPy supports only from 1.22. ([#3027](https://github.com/roboflow/supervision/pull/3027))

### 0.32.2

- **Key points**: ViTPose joints keep their skeleton slots, covariance follows joint selection and `__setitem__` checks lengths.
    - Fixed `sv.KeyPoints.from_transformers` to retain ViTPose joint indices after confidence filtering. Poses with different retained joints now load into zero-filled skeleton slots instead of raising a stacking error or connecting the wrong joints. Pass `num_keypoints` to retain trailing slots when all poses omit the last joints. An empty first pose no longer hides later poses, and a pose with a negative or repeated joint label raises `ValueError` instead of overwriting another joint. ([#2978](https://github.com/roboflow/supervision/pull/2978))
    - `sv.KeyPoints.from_transformers` accepts a new keyword-only `num_keypoints` argument giving the full skeleton size, so trailing joints dropped by confidence filtering stay in the output as zero-filled slots. A value of 0 or less raises `ValueError`. ([#2978](https://github.com/roboflow/supervision/pull/2978))
    - Fixed `KeyPoints` selection to keep per-joint covariance matrices aligned when subsetting or reordering joints. `sv.VertexEllipseAnnotator`, `sv.VertexEllipseOutlineAnnotator` and `sv.VertexEllipseHaloAnnotator` no longer raise on a joint subset or draw ellipses on the wrong joints after reordering. Covariance stored under `data["covariance"]` (`supervision.config.KEYPOINT_COVARIANCE_DATA_FIELD`) with shape `(N, K, 2, 2)` is selected along the joint axis; per-object covariance of another shape is preserved. ([#2979](https://github.com/roboflow/supervision/pull/2979))
    - `sv.KeyPoints.__setitem__` now raises `ValueError` when the value's length does not match the number of objects, as `sv.Detections.__setitem__` already does. Previously a wrong-length list or array was stored silently and only failed later, in `as_detections()`, `merge`, or when selecting objects. ([#2974](https://github.com/roboflow/supervision/pull/2974))

### 0.32.1

- `sv.Detections.from_transformers` and `sv.KeyPoints.from_transformers` now accept `bfloat16` model outputs, as a model run in `bfloat16` returns them, instead of raising `TypeError: Got unsupported ScalarType BFloat16`. Both adapters detach gradient-tracked tensors before conversion. `Detections` returns `bfloat16` boxes and scores as `float32` and keeps other precisions unchanged; `KeyPoints` coordinates and confidences are `float32` for every input precision, as before. ([#2962](https://github.com/roboflow/supervision/pull/2962))

### 0.32.0

- **Semantic segmentation**: semantic maps load into `sv.Detections` from raw class maps, Roboflow Inference and Ultralytics.
    - Added `sv.Detections.from_semantic_segmentation`, which `from_inference` uses for semantic results. Call it directly for a class map alone (a base64 PNG or an integer array), to override `class_map` or `confidence_mask`, or to keep the background with `background_id=None`. ([#2898](https://github.com/roboflow/supervision/pull/2898), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.Detections.from_inference` now loads Roboflow Inference semantic segmentation results, such as RF-DETR semantic models, as one detection per class id, instead of failing with an opaque `TypeError`. The background id `0` is dropped, classes are named from `class_map`, and a `confidence_mask` gives each class's mean confidence. ([#2898](https://github.com/roboflow/supervision/pull/2898))
    - `sv.Detections.from_ultralytics` now loads Ultralytics semantic segmentation results (`task="semantic"`), which returned empty `Detections`. Each class in `Results.semantic_mask` becomes one detection with a mask of all its pixels and its class name, without confidence. A `semantic_mask` that is not a single-channel integer `(H, W)` map raises `ValueError`. ([#2915](https://github.com/roboflow/supervision/pull/2915), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.Detections.from_semantic_segmentation` now rejects non-PNG encoded maps, confidence values outside 0–255, and unsigned class IDs beyond the `int64` range instead of accepting invalid scores or failing with an indexing error. ([#2898](https://github.com/roboflow/supervision/pull/2898), [#3021](https://github.com/roboflow/supervision/pull/3021))
- **Key points**: `sv.KeyPointsDataset` reads and writes YOLO pose datasets, and key point annotators take color palettes.
    - Added `sv.KeyPointsDataset`, the keypoint counterpart of `sv.DetectionDataset`: lazy image loading, indexing, iteration, `split`, `merge`, `from_yolo` and `as_yolo` for the YOLO pose format. Each image is annotated with `sv.KeyPoints` carrying the object box under `data['xyxy']`. For a `kpt_shape` of `[K, 3]`, `KeyPoints.visible` marks occluded and visible keypoints alike, so `sv.metrics.KeyPointMeanAveragePrecision` scores them as COCO does, and the raw flags are kept under `data['keypoint_visibility']`. Coordinates load as `float64`, so `from_yolo` then `as_yolo` retains label coordinates. A missing images or labels directory raises `FileNotFoundError` instead of loading every image as a negative example, and `as_yolo` validates every annotation before writing any file. ([#2745](https://github.com/roboflow/supervision/pull/2745), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.VertexAnnotator`, `sv.EdgeAnnotator` and `sv.VertexLabelAnnotator` now accept a `sv.ColorPalette` and a `color_lookup` argument. `sv.ColorLookup.INDEX` and `sv.ColorLookup.CLASS` work as for detection annotators, and the new `sv.ColorLookup.KEYPOINT` colors each keypoint by its index within the skeleton. `sv.ColorLookup.TRACK` is not supported for keypoints and is rejected when the annotator is created. ([#2343](https://github.com/roboflow/supervision/pull/2343))
- Passing a `list[sv.Color]` as `color` or `text_color` to `sv.VertexLabelAnnotator` is deprecated in `0.32.0` and will be removed in `0.35.0`. Use a single `sv.Color`, or a `sv.ColorPalette` together with `color_lookup=sv.ColorLookup.KEYPOINT`. The palette alone colors by class, so every key point of an object gets the same color, while the old list gave each key point its own. ([#2343](https://github.com/roboflow/supervision/pull/2343))

### 0.31.7

- **Key points, zones and sinks**: integer limits, selection masks and extra fields are handled or rejected explicitly.
    - `sv.PolygonZone` now preserves mask dimensions when integer polygon coordinates reach their dtype limit, instead of overflowing and raising an error or silently creating a smaller zone. ([#2945](https://github.com/roboflow/supervision/pull/2945))
    - `sv.KeyPoints` now rejects nonempty one-dimensional boolean selection masks whose length does not match the number of skeletons or keypoints, instead of silently selecting a subset. Keypoint selection on `sv.KeyPoints.empty()` remains empty. ([#2943](https://github.com/roboflow/supervision/pull/2943))
    - `sv.KeyPoints` now accepts a zero-dimensional NumPy integer row index combined with a list or boolean mask of keypoints, preserving coordinates and aligned fields instead of raising `ValueError`. ([#2930](https://github.com/roboflow/supervision/pull/2930))
    - `sv.CSVSink` now raises `ValueError` when additional data uses a built-in column name such as `confidence` or `x_min`. Rename the extra field to prevent duplicate columns and preserve the original detection value. ([#2934](https://github.com/roboflow/supervision/pull/2934))

### 0.31.6

- **Key points**: empty frames and pose connectors behave like detections.
    - `sv.KeyPoints.from_transformers` now gives every pose class ID `0` instead of numbering the poses of an image `0..N-1`. Class-aware code treated each person as its own class: keypoint mAP of four perfect ViTPose poses against person targets was 0.257 instead of 1.0, and `sv.EdgeAnnotator` with per-class `edges` defined only for class `0` raised `ValueError` on the second person. Code that used the old ID as a per-person index can use `np.arange(len(key_points))`. ([#2914](https://github.com/roboflow/supervision/pull/2914))
    - `sv.KeyPoints.empty()` now holds empty `class_id`, `keypoint_confidence` and `detection_confidence` arrays, as `sv.Detections.empty()` does, instead of `None`. Pose connectors such as `sv.KeyPoints.from_ultralytics` return it for a frame without poses, so the documented filters `key_points[key_points.detection_confidence > 0.5]` and `key_points.visible = key_points.keypoint_confidence > 0.3` raised `TypeError: '>' not supported between instances of 'NoneType' and 'float'` on every such frame of a video. ([#2911](https://github.com/roboflow/supervision/pull/2911))
    - Selecting key points from `sv.KeyPoints.empty()`, as in `key_points[:, [0, 1]]` on a frame without poses, now returns an empty result instead of raising `IndexError`. ([#2920](https://github.com/roboflow/supervision/pull/2920))
    - `sv.KeyPoints.from_yolo_nas` now keeps each pose's score as `detection_confidence`, as `sv.KeyPoints.from_ultralytics`, `from_inference` and `from_detectron2` do. It used to drop it, so `sv.KeyPoints.with_nms` raised `ValueError: KeyPoints detection_confidence must be given for NMS to be executed.` on YOLO-NAS poses, and `sv.KeyPoints.as_detections` reported the mean key point confidence instead of the model's score. ([#2909](https://github.com/roboflow/supervision/pull/2909))

### 0.31.5

- `Skeleton.GHUM` now connects the left wrist to the left index finger. A 0-based MediaPipe edge had been left unshifted in the 1-based table, so by default `sv.EdgeAnnotator` drew a bone from the right elbow to the right pinky on 33-keypoint poses and none from the left wrist to the left index. ([#2876](https://github.com/roboflow/supervision/pull/2876))

### 0.31.3

- `sv.KeyPoints.as_detections` and `sv.KeyPoints.with_nms` now use x/y for missing-point and finiteness checks when building image-space boxes. An extra coordinate no longer changes the boxes or suppression result; original keypoint data is preserved. ([#2817](https://github.com/roboflow/supervision/pull/2817))
- **YOLO export**: crowd annotations are skipped and multi-part masks are merged.
    - Added `sv.merge_multi_segment`, which joins the disconnected polygon segments of one mask into a single polygon through zero-width seams at the nearest vertices. It preserves nearest-vertex ordering for large integer origins by translating before distance calculations, and raises `ValueError` when an adjacent integer segment pair spans more than `2**25` on either axis. Adjacent pairs mixing integer and floating segments reject integer coordinates outside `[-2**53, 2**53]` before lossy float64 conversion. ([#2786](https://github.com/roboflow/supervision/pull/2786))
    - `sv.DetectionDataset.as_yolo` now omits detections whose `iscrowd` flag is set and writes a mask with several disconnected parts as one merged polygon line instead of one line per part. Both are on by default; pass `ignore_crowd=False` and `merge_segments=False` to keep the previous output. The same parameters were added to `save_yolo_annotations` and `detections_to_yolo_annotations` in `supervision.dataset.formats.yolo`. ([#2786](https://github.com/roboflow/supervision/pull/2786))

### 0.31.2

- `sv.mask_iou_batch` now keeps `CompactMask` inputs aligned with the dense-mask contract: mismatched image shapes raise `ValueError`, unsupported overlap metrics are rejected even when bounding-box pre-filtering finds no pair, and overlap arithmetic follows the dense implementation's precision so exact NMS thresholds make the same decision for compact and dense masks. ([#2767](https://github.com/roboflow/supervision/pull/2767))

### 0.31.1

- **Masks and polygons**: degenerate inputs no longer come back empty or raise.
    - `resize_masks` retains at least one pixel on each spatial axis when downscaling narrow masks, instead of returning an empty array. ([#2762](https://github.com/roboflow/supervision/pull/2762))
    - `sv.filter_polygons_by_area` and `sv.polygon_to_xyxy` now accept empty polygons instead of raising a `ValueError`. Empty polygons evaluate to zero area when filtering, and `polygon_to_xyxy` returns an all-zero bounding box while preserving the input NumPy array dtype. ([#2761](https://github.com/roboflow/supervision/pull/2761))

### 0.31.0

- `sv.LabelAnnotator`, `sv.RichLabelAnnotator` and `sv.VertexLabelAnnotator` with `smart_position=True` now separate labels whose boxes share a center. `spread_out_boxes` pushes overlapping boxes away from each other's centers, and boxes with the same center got no direction, so they stayed exactly on top of each other and only the last label was visible: two detections with the same box and same-width labels, or two key points at the same position. Such boxes are now pushed apart vertically, the earlier one upward. ([#2718](https://github.com/roboflow/supervision/pull/2718))
- `sv.KeyPoints` now preserves all three coordinates when selecting a single keypoint with a NumPy integer or zero-dimensional array row index and an integer anchor index. The result keeps shape `(1, 1, 3)` instead of raising a reshape error. Two-coordinate points and the selected confidence, visibility, class IDs, and custom data are unchanged. ([#2715](https://github.com/roboflow/supervision/pull/2715))
- **`CompactMask`**: compact masks build faster and resize like dense masks.
    - `sv.Detections.from_inference(result, compact_masks=True)` now crops each polygon mask to the polygon's own extent instead of the whole image. Every polygon was stored as a full-frame `CompactMask` crop, so building the detections run-length encoded the entire image once per prediction, and mask operations on the result decoded full frames. For 110 polygons on a 4096×3068 image, the PR author reports `from_inference` timings of 5.4 s before and 0.6 s after, and `with_nms(class_agnostic=True)` timings of 31 s and 0.01 s; these timings have not been independently reproduced in the same environment. Masks hold the same pixels, including for polygons that cross the image border. RLE predictions and `compact_masks=False` are unchanged. ([#2678](https://github.com/roboflow/supervision/pull/2678))
    - `sv.Detections.with_nmm` and `sv.mask_non_max_merge` now form `CompactMask` unions directly from run-length encoded foreground intervals, avoiding full-image mask allocations in both greedy candidate updates and final output merging, including under `InferenceSlicer(compact_masks=True)`. Stored foreground, exact overlap matching and detection metadata are preserved; overlap evaluation still decodes overlapping crops. Merging compact masks with different image shapes still raises `ValueError`, but the message now includes both shapes: `Cannot merge CompactMask objects with different image shapes: {a} vs {b}` (previously `Cannot merge CompactMask objects with different image shapes.`). Union cost depends on the foreground column interval count (fragmentation and crossed columns), not canvas area. Highly fragmented masks, flagged by a cheap O(masks) run-count check with no decode, now union via a bbox-local dense OR instead of sorting intervals, bounded to a 16 Mi-pixel bbox so no full-canvas allocation returns. For twelve 200×200 checkerboard masks on a 512×512 canvas (four groups of three duplicates), peak traced NMM allocation is 4.34 MiB (maximum of three repeats, input construction excluded), matching the pre-#2606 dense-union baseline instead of the 7.79 MiB (1.79×) of a pure interval union. A single mask larger than the 16 Mi-pixel cap still takes the interval path regardless of fragmentation and can cost more time and temporary memory than a dense union. ([#2606](https://github.com/roboflow/supervision/pull/2606), [#2616](https://github.com/roboflow/supervision/pull/2616))
    - `sv.CompactMask` now accepts NumPy's array-protocol `copy` keyword. Default `np.array` and explicit-copy conversions no longer emit a NumPy 2 deprecation warning. On NumPy 2, zero-copy requests raise `ValueError` before allocating a dense mask tensor; default `np.asarray` and dtype conversion remain unchanged. ([#2708](https://github.com/roboflow/supervision/pull/2708))
    - `sv.CompactMask.resize` now matches dense nearest-neighbor mask resizing pixel for pixel: each crop is decoded and indexed on the full image's sampling grid, replacing the sparse RLE path. Upscaling no longer shortens foreground regions, downscaling makes crops all-False when the destination grid does not sample them, and non-uniform scales and threaded batches use the same grid. ([#2697](https://github.com/roboflow/supervision/pull/2697), [#2705](https://github.com/roboflow/supervision/pull/2705))
- **Added**: `sv.metrics.KeyPointMeanAveragePrecision`, the COCO keypoint mAP for pose estimation. It takes one `sv.KeyPoints` per image for predictions and targets, matches them by Object Keypoint Similarity at 10 thresholds from 0.50 to 0.95 with at most 20 predictions per image and class, and reuses the COCO matching and accumulation of `MeanAveragePrecision`, so scores agree with `pycocotools` `COCOeval(..., "keypoints")`. Target keypoints with `visible=False` are left out of the OKS. A target without visible keypoints becomes a COCO ignore region, scored against its expanded box, when its box is given in `targets.data["xyxy"]`; without a box it is skipped, so a prediction on it counts as a false positive. `targets.data["iscrowd"]` marks COCO crowd targets. Prediction boxes in `predictions.data["xyxy"]` set the object-size bucket, as the `bbox` of a COCO result entry does in `pycocotools`. Target areas are read from `targets.data["area"]`, falling back to the box spanning the visible keypoints. Predictions are ranked by `detection_confidence`. The COCO 17-point sigmas are the default only for 17-point skeletons; other skeletons must pass `sigmas`. ([#2687](https://github.com/roboflow/supervision/pull/2687))
- `sv.KeyPoints.from_mediapipe` now loads MediaPipe hand landmarks, from both the Tasks `HandLandmarker` result and the legacy `Hands` solution, using the new `Skeleton.HAND` topology in `supervision.key_points.skeletons`. `class_id` is `0` for a left hand and `1` for a right hand, and the handedness score is stored in `key_points.data["handedness_score"]`. ([#2283](https://github.com/roboflow/supervision/pull/2283))
- `sv.Detections.from_ultralytics`, `sv.KeyPoints.from_ultralytics`, and `sv.Classifications.from_ultralytics` now accept NumPy-backed results, including `Results.numpy()`. Detection, segmentation, oriented boxes, tracking IDs, pose visibility, and classification retain the same values as tensor-backed results. ([#2710](https://github.com/roboflow/supervision/pull/2710))

### 0.30.9

- `sv.KeyPoints.from_transformers` now returns an empty `KeyPoints` instead of raising `IndexError` when pose post-processing returns no instances for an image, so callers can handle frames with no detected people without stopping the pose pipeline. ([#2671](https://github.com/roboflow/supervision/pull/2671))

### 0.30.8

- `sv.DetectionDataset.from_yolo` now reads the box of Ultralytics pose labels, a box followed by the keypoint values that `kpt_shape` in `data.yaml` declares, instead of parsing the row as a polygon, which gave wrong boxes and unrequested masks. Keypoints are skipped, as in Ultralytics. A polygon row with that same number of values, with or without a trailing confidence, is also read as a box. A `kpt_shape` other than `[K, 2]` or `[K, 3]` now raises `ValueError`. ([#2655](https://github.com/roboflow/supervision/pull/2655))
- `sv.xyxy_to_mask` now returns an empty mask for an inclusive box entirely left of or above the image when its maximum coordinate is a negative fraction; converting that coordinate to `int` rounded toward zero and filled pixels along the image edge. ([#2646](https://github.com/roboflow/supervision/pull/2646))

### 0.30.7

- `sv.KeyPoints.with_nms` now preserves skeletons with zero joints, including those produced by boolean keypoint filtering, instead of raising a zero-size reduction error. All aligned fields and NMS validation requirements are preserved. ([#2639](https://github.com/roboflow/supervision/pull/2639))

### 0.30.6

- `sv.VertexEllipseHaloAnnotator` now draws the whole halo of a key point whose covariance ellipse is not horizontal. The fade box was sized from the ellipse's semi-axes as if the major axis always ran along the image x axis, so a vertical or diagonal ellipse was clipped to a thin band — a 20 x 1 px ellipse at 90° drew 6 px tall instead of 39 px. The box now covers the rotated ellipse, matching `sv.VertexEllipseOutlineAnnotator` and `sv.VertexEllipseAreaAnnotator`. Horizontal ellipses are unchanged. ([#2634](https://github.com/roboflow/supervision/pull/2634))
- `sv.KeyPoints.from_ultralytics`, `.from_inference` and `.from_detectron2` now keep each object's detection score as `detection_confidence` instead of dropping it. Without it, `sv.KeyPoints.with_nms` raised `ValueError: KeyPoints detection_confidence must be given for NMS to be executed.`, and `as_detections()` reported the mean key point confidence instead of the model's score, unlike `sv.Detections.from_ultralytics` / `from_inference` on the same result. For Inference, a batch with any missing or null prediction `confidence` still loads `detection_confidence=None` for every row, falling back to the keypoint-mean. ([#2633](https://github.com/roboflow/supervision/pull/2633))
- `sv.polygon_to_mask` now accepts a list/tuple/array-like of `[x, y]` vertices, not just a NumPy array, and returns an all-zero mask for a polygon with fewer than `MIN_POLYGON_POINT_COUNT` (3) vertices instead of crashing: a list raised `AttributeError` on `.astype`, an empty polygon failed inside OpenCV `fillPoly`, and a 1- or 2-vertex polygon silently drew a stray pixel or line. A malformed polygon (wrong shape, non-numeric dtype, ragged nesting) now raises `ValueError` naming the problem. `sv.Detections.from_sam3` draws its 2-vertex fragments directly rather than through this function, so its behavior (`#2625` below) is unaffected. ([#2622](https://github.com/roboflow/supervision/pull/2622))

### 0.30.5

- `sv.KeyPoints.as_detections` now leaves key points marked not visible out of the box it derives for each skeleton, as `sv.KeyPoints.with_nms` already does — a pose whose low-confidence joints were predicted outside the person (e.g. legs below the bottom of the frame) previously got a box reaching out to them. A skeleton with no visible key point is now dropped, as one with only missing key points already was. (#2605)

### 0.30.4

- `sv.KeyPoints.from_inference` now places each key point at the slot given by its `class_id` (skeleton index) instead of appending in received order. Inference drops key points below `keypoint_confidence` and multi-skeleton models report different counts per object, so stacking as received either raised `ValueError: ... inhomogeneous shape` or silently slid later key points into earlier slots, joining the wrong joints. Omitted slots stay `(0, 0)` at zero confidence, already skipped by the key point annotators and `as_detections`; a result with every key point omitted now loads with zero key points instead of failing validation. (#2575)
- `sv.KeyPoints.from_ultralytics` no longer crashes on pose models whose key points carry no visibility score (`kpt_shape=[K,2]`, where `Results.keypoints.conf` is `None`) — the connector called `.cpu()` on it unconditionally, raising `AttributeError: 'NoneType' object has no attribute 'cpu'` on every non-empty frame. Such results now load with `keypoint_confidence=None`; models that do report visibility are unaffected. (#2570)

### 0.30.3

- `sv.KeyPoints.with_nms` no longer stops suppressing as soon as a key point is not finite. The box fed to NMS is derived from the key points a skeleton considers valid, but the validity test was `xy == 0` alone, and `NaN` is not `0`: an undetected joint, which pose estimators report as `NaN` rather than dropping, stayed in the box, `np.min`/`np.max` propagated it into all four corners, and every IoU against that all-`NaN` box was `False`. The duplicate skeleton survived and the caller got two poses drawn on top of each other, with no error to trace it to. Non-finite coordinates are now excluded, matching `sv.KeyPoints.as_detections` and the key point annotators. A skeleton the filter empties (every key point zero, non-finite, or marked invisible) now carries a zero-area box instead of the `±inf` fill sentinels, and still passes through untouched (#2563).
- The key point annotators — `sv.VertexAnnotator`, `sv.EdgeAnnotator`, `sv.VertexLabelAnnotator` and the `sv.VertexEllipse*Annotator` family — now skip key points whose coordinates are not finite instead of raising `ValueError: cannot convert float NaN to integer`. Pose estimators commonly report an undetected or occluded key point as `NaN` rather than dropping it, so one missing joint aborted the whole frame. This matches `sv.KeyPoints.as_detections`, which already treats non-finite coordinates as missing, and every other key point in the skeleton is still drawn. For 3-component key points (`xy` shape `(N, K, 3)`) the check covers the full row, so a key point with a finite, drawable `(x, y)` but a non-finite third component is skipped too, for parity with `as_detections` (#2560).
- `sv.filter_polygons_by_area` and `sv.approximate_polygon` now preserve local geometry for large-origin integer and `float64` polygons instead of losing coordinate deltas during OpenCV conversion ([#2542](https://github.com/roboflow/supervision/pull/2542)).

### 0.30.1

- `sv.get_polygon_center` now calculates polygon centroids in translated `float64` coordinates, preventing integer overflow and precision loss for realistic-magnitude large-coordinate polygons.

### 0.30.0

- `KeyPoints.merge` — combine a list of `KeyPoints` objects into one, mirroring `Detections.merge`. Empty inputs are ignored; all non-empty inputs must share the same number of keypoints per skeleton. Completes the merge-then-suppress workflow introduced by `KeyPoints.with_nms` ([#2412](https://github.com/roboflow/supervision/pull/2412))
- `CompactMask.image_shape` — new public property returning `(H, W)` of the full image the mask is scoped to ([#2383](https://github.com/roboflow/supervision/pull/2383))
- `sv.mask_to_roi` — explicit exclusive mask-bound helper for NumPy slicing and crop extraction. `sv.mask_to_xyxy` stays inclusive for compatibility with CompactMask and current box-based adapters, so the coordinate-convention migration path is now explicit instead of implicit ([#2416](https://github.com/roboflow/supervision/pull/2416)).
- Performance: mask pixel counts now use `count_nonzero` ([#2361](https://github.com/roboflow/supervision/pull/2361)), `box_iou_batch_with_jaccard` is vectorized ([#2359](https://github.com/roboflow/supervision/pull/2359)), mask-annotation ROI blending is faster ([#2368](https://github.com/roboflow/supervision/pull/2368)), the polygon annotator's square label background skips unnecessary corner circles ([#2346](https://github.com/roboflow/supervision/pull/2346)), and compact-mask materialization is avoided inside the polygon annotator ([#2369](https://github.com/roboflow/supervision/pull/2369)). No output changes.
- **Fixed**: `approximate_mask_with_polygons` now defaults to no polygon simplification, matching the public dataset export methods.
- **Fixed**: `sv.KeyPoints.as_detections` now accepts NumPy arrays, tuples, and generators in `selected_keypoint_indices` without ambiguous truth-value errors; empty index iterables select all keypoints. Valid zero-area skeletons are preserved, while all-zero and non-finite-only skeletons are filtered out. ([#2402](https://github.com/roboflow/supervision/pull/2402))

### 0.29.1

- **Added**: [`sv.KeyPoints.with_nms`](https://supervision.roboflow.com/latest/keypoint/core/#supervision.key_points.core.KeyPoints.with_nms) — non-maximum suppression for keypoint detections. Derives axis-aligned bounding boxes from valid (non-zero and visible) keypoints and applies `box_non_max_suppression`. Requires `detection_confidence`; supports class-aware and class-agnostic modes via `threshold`, `class_agnostic`, and `overlap_metric`. ([#2338](https://github.com/roboflow/supervision/pull/2338))
- **Fixed**: `sv.approximate_polygon` now returns a polygon within the requested point-count budget (at most `floor(N * (1 - percentage))` points, minimum 3). The function now also validates that `epsilon_step > 0`. ([#2332](https://github.com/roboflow/supervision/pull/2332))
- Performance [#2330](https://github.com/roboflow/supervision/pull/2330): `sv.mask_to_xyxy` and `sv.KeyPoints.as_detections` are now vectorized. `mask_to_xyxy` uses batched occupancy-profile reductions instead of per-mask pixel scans; `KeyPoints.as_detections` computes all bounding boxes in a single batch operation. Both produce bit-identical results.
- Performance [#2323](https://github.com/roboflow/supervision/pull/2323): Mask IoU computation now uses matrix multiplication on flattened masks instead of an explicit `(N, M, H, W)` intersection tensor, reducing peak memory for large mask sets. For masks larger than 4096×4096 pixels, computation automatically promotes to float64 to preserve exact pixel counts. Results are numerically identical.

### 0.29.0.post0

- **Fixed**: `sv.KeyPoints(confidence=...)` now works again. The `0.29.0` refactor accidentally dropped the deprecated `confidence` constructor kwarg; it is now accepted and mapped to `keypoint_confidence` with a deprecation warning. ([#2335](https://github.com/roboflow/supervision/pull/2335))

### 0.29.0

- **Added**: [`sv.VertexEllipseAreaAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseAreaAnnotator), [`sv.VertexEllipseOutlineAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseOutlineAnnotator), and [`sv.VertexEllipseHaloAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseHaloAnnotator) for visualizing keypoint uncertainty as covariance ellipses. Requires models that output keypoint uncertainty (e.g. RF-DETR keypoint models). ([#2277](https://github.com/roboflow/supervision/pull/2277), [#2286](https://github.com/roboflow/supervision/pull/2286))
- **Changed**: [`sv.KeyPoints`](https://supervision.roboflow.com/0.29.0/keypoint/core/#supervision.key_points.core.KeyPoints) now separates keypoint-level and detection-level confidence into distinct fields: `keypoint_confidence` (shape `(n, m)`) and `detection_confidence` (shape `(n,)`). A new `visible` mask (shape `(n, m)`) controls per-keypoint visibility. The legacy `KeyPoints.confidence` property still works but is deprecated. ([#2286](https://github.com/roboflow/supervision/pull/2286))
- **Changed**: [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.EdgeAnnotator) and [`sv.VertexAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexAnnotator) now respect the `visible` mask. Invisible keypoints and their edges are skipped during rendering. ([#2286](https://github.com/roboflow/supervision/pull/2286))
- **Changed**: [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.EdgeAnnotator) and [`sv.VertexLabelAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexLabelAnnotator) now support per-class skeleton definitions, enabling correct rendering when multiple skeleton topologies (e.g. person + animal) coexist in one frame. ([#2286](https://github.com/roboflow/supervision/pull/2286))
- **Changed**: [`sv.VertexEllipseAreaAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseAreaAnnotator), [`sv.VertexEllipseOutlineAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseOutlineAnnotator), and [`sv.VertexEllipseHaloAnnotator`](https://supervision.roboflow.com/0.29.0/keypoint/annotators/#supervision.key_points.annotators.VertexEllipseHaloAnnotator) now draw sigma levels level-by-level (outermost first) across all points, ensuring correct visual layering when ellipses overlap. ([#2325](https://github.com/roboflow/supervision/pull/2325))
- **Changed**: Project-wide deprecation policy unified to a minimum 3-minor-release window. All current deprecations (including `KeyPoints.confidence` and `validate_*` helpers) are scheduled for removal in `0.32.0`. ([#2324](https://github.com/roboflow/supervision/pull/2324))
- **Deprecated**: `KeyPoints.confidence` (use `KeyPoints.keypoint_confidence`), `merge_inner_detection_object_pair`, `merge_inner_detections_objects`, `merge_inner_detections_objects_without_iou`, `validate_detections_fields`, `validate_vlm_parameters`, `validate_fields_both_defined_or_none`, `validate_xyxy`, `validate_mask`, `validate_class_id`, `validate_confidence`, `validate_tracker_id`, `validate_data`, `validate_xy`, `validate_key_point_confidence`, `validate_key_points_fields`, `validate_resolution`, `validate_custom_values`, `validate_input_tensors`, and `validate_labels` are deprecated in `0.29.0` and will be removed in `0.32.0`.

### 0.28.0

- **Added**: [`sv.CompactMask`](https://supervision.roboflow.com/latest/detection/compact_mask/#supervision.detection.shapes.compact_mask.CompactMask) for memory-efficient mask storage. Masks are stored as crop-region bounding boxes plus RLE-encoded data instead of full-resolution bitmaps, reducing memory by up to 240× for sparse masks. Integrates transparently with `sv.Detections.mask` — filtering, merging, and `area` all work without materialising the full array. ([#2159](https://github.com/roboflow/supervision/pull/2159))
- **Added**: [`sv.CompactMask.resize(new_image_shape)`](https://supervision.roboflow.com/latest/detection/compact_mask/#supervision.detection.shapes.compact_mask.CompactMask.resize) rescales all stored crops to match a new image resolution, enabling use across frames or after image resizing pipelines. ([#2227](https://github.com/roboflow/supervision/pull/2227))
- **Changed**: [`sv.rle_to_mask`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.rle_to_mask) and [`sv.mask_to_rle`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.mask_to_rle) moved to `supervision.detection.utils.converters`. The old import path `supervision.dataset.utils` continues to work but is deprecated. ([#2178](https://github.com/roboflow/supervision/pull/2178))
- **Fixed**: [`sv.rle_to_mask`](https://supervision.roboflow.com/latest/detection/utils/converters/#supervision.detection.shapes.converters.rle_to_mask) now returns `NDArray[bool]` as declared in its signature. Previously the implementation returned `uint8` despite the `bool` annotation; code that relied on the undocumented `uint8` output (e.g. `mask * 255` producing `uint8`) should wrap the result with `.astype(np.uint8)`. ([#2178](https://github.com/roboflow/supervision/pull/2178))
- **Fixed**: [`sv.KeyPoints`](https://supervision.roboflow.com/latest/keypoint/core/#supervision.key_points.core.KeyPoints) boolean mask indexing now works correctly when all instances have the same keypoint count (uniform-count selection). ([#2188](https://github.com/roboflow/supervision/pull/2188))
- **Deprecated**: `supervision.keypoint` module is deprecated; use `supervision.key_points` instead. `create_tiles` in `supervision.utils.image`, `ensure_cv2_image_for_processing` in `supervision.utils.conversion`, and keypoint validation utilities in `supervision.validators` are deprecated. The `LMM` enum (use `VLM`) and `from_lmm` method (use `from_vlm`) were deprecated in 0.26.0; this release migrates their deprecation mechanism to `pydeprecate`. ([#2214](https://github.com/roboflow/supervision/pull/2214))

### 0.27.0

- **Added**: [`sv.filter_segments_by_distance`](https://supervision.roboflow.com/0.27.0/detection/utils/masks/#supervision.detection.utils.masks.filter_segments_by_distance) to keep the largest connected component and nearby components within an absolute or relative distance threshold, for cleaning segmentation predictions from models such as SAM, SAM2, YOLO segmentation, and RF-DETR segmentation. ([#2008](https://github.com/roboflow/supervision/pull/2008))

### 0.26.0

- **Added**: Support for creating [`sv.KeyPoints`](https://supervision.roboflow.com/0.26.0/keypoint/core/#supervision.keypoint.core.KeyPoints) objects from [ViTPose](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vitpose) and [ViTPose++](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/vitpose) inference results via [`sv.KeyPoints.from_transformers`](https://supervision.roboflow.com/0.26.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_transformers). ([#1788](https://github.com/roboflow/supervision/pull/1788))

### 0.25.0

- Objects detected as [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) can now be tracked; see the step-by-step guide in the [Object Tracking Guide](https://supervision.roboflow.com/latest/how_to/track_objects/#keypoints). ([#1658](https://github.com/roboflow/supervision/pull/1658))
- **Added**: `is_empty` method to [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) to check if there are any keypoints in the object. ([#1658](https://github.com/roboflow/supervision/pull/1658))
- **Added**: `as_detections` method to [`KeyPoints`](https://supervision.roboflow.com/0.25.0/keypoint/core/#supervision.keypoint.core.KeyPoints) that converts `KeyPoints` to `Detections`. ([#1658](https://github.com/roboflow/supervision/pull/1658))
- Small improvements to error handling in polygons: ([#1602](https://github.com/roboflow/supervision/pull/1602))

### 0.23.0

- **Added**: `text_color` option for [`VertexLabelAnnotator`](https://supervision.roboflow.com/0.23.0/keypoint/annotators/#supervision.keypoint.annotators.VertexLabelAnnotator) keypoint annotator. ([#1409](https://github.com/roboflow/supervision/pull/1409))

### 0.22.0

- **Added**: keypoint detection support with Mediapipe — both [legacy](https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/pose_landmarker/python/%5BMediaPipe_Python_Tasks%5D_Pose_Landmarker.ipynb) and [modern](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) pipelines. See [`sv.KeyPoints.from_mediapipe`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_mediapipe) for more. ([#1232](https://github.com/roboflow/supervision/pull/1232))
- **Added**: [`sv.KeyPoints.from_mediapipe`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_mediapipe) extended to support FaceMesh — processes face landmarks from both `FaceLandmarker` and legacy `FaceMesh`. ([#1316](https://github.com/roboflow/supervision/pull/1316))
- **Added**: [`sv.KeyPoints.from_detectron2`](https://supervision.roboflow.com/0.22.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_detectron2), a new `KeyPoints` method for extracting keypoints from the popular [Detectron 2](https://github.com/facebookresearch/detectron2) platform. ([#1310](https://github.com/roboflow/supervision/pull/1310))

### 0.21.0

- **Added**: [`sv.VertexLabelAnnotator`](https://supervision.roboflow.com/0.21.0/keypoint/annotators/#supervision.keypoint.annotators.EdgeAnnotator.annotate) allowing to annotate every vertex of a keypoint skeleton with custom text and color. ([#1236](https://github.com/roboflow/supervision/pull/1236))
    ```python
    import supervision as sv

    image = ...
    key_points = sv.KeyPoints(...)

    edge_annotator = sv.EdgeAnnotator(color=sv.Color.GREEN, thickness=5)
    annotated_frame = edge_annotator.annotate(scene=image.copy(), key_points=key_points)
    ```
- **Added**: [`sv.KeyPoints.from_inference`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_inference) allowing to create [`sv.KeyPoints`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints) from [Inference](https://github.com/roboflow/inference) result. ([#1147](https://github.com/roboflow/supervision/pull/1147))
- **Added**: [`sv.KeyPoints.from_yolo_nas`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints.from_yolo_nas) allowing to create [`sv.KeyPoints`](https://supervision.roboflow.com/0.21.0/keypoint/core/#supervision.keypoint.core.KeyPoints) from [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md) result. ([#1138](https://github.com/roboflow/supervision/pull/1138))
- **Added**: [`sv.mask_to_rle`](https://supervision.roboflow.com/0.21.0/datasets/utils/#supervision.dataset.utils.rle_to_mask) and [`sv.rle_to_mask`](https://supervision.roboflow.com/0.21.0/datasets/utils/#supervision.dataset.utils.rle_to_mask) allowing for easy conversion between mask and rle formats. ([#1163](https://github.com/roboflow/supervision/pull/1163))

### 0.20.0

- **Added**: [`sv.KeyPoints`](https://supervision.roboflow.com/0.20.0/keypoint/core/#supervision.keypoint.core.KeyPoints) to provide initial support for pose estimation and broader keypoint detection models. ([#1128](https://github.com/roboflow/supervision/pull/1128))
- **Added**: [`sv.EdgeAnnotator`](https://supervision.roboflow.com/0.20.0/keypoint/annotators/#supervision.keypoint.annotators.EdgeAnnotator) and [`sv.VertexAnnotator`](https://supervision.roboflow.com/0.20.0/keypoint/annotators/#supervision.keypoint.annotators.VertexAnnotator) to enable rendering of results from keypoint detection models. ([#1128](https://github.com/roboflow/supervision/pull/1128))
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
- **Changed**: [`sv.get_polygon_center`](https://supervision.roboflow.com/0.20.0/utils/geometry/#supervision.geometry.utils.get_polygon_center) to calculate a more accurate polygon centroid. ([#1084](https://github.com/roboflow/supervision/pull/1084))

### 0.19.0

- **Added**: [`sv.mask_iou_batch`](https://supervision.roboflow.com/0.19.0/detection/utils/#supervision.detection.utils.mask_iou_batch) allowing to compute Intersection over Union (IoU) of two sets of masks. ([#847](https://github.com/roboflow/supervision/pull/847))

### 0.6.0

- **Added**: new `mask_to_polygons`, `filter_polygons_by_area`, `polygon_to_xyxy` and `approximate_polygon` utilities. ([#71](https://github.com/roboflow/supervision/pull/71))
- **Changed**: `generate_2d_mask` to `polygon_to_mask`. ([#71](https://github.com/roboflow/supervision/pull/71))

### 0.5.0

- **Added**: `Detections.mask` to enable segmentation support. ([#58](https://github.com/roboflow/supervision/pull/58))
