---
comments: true
status: deprecated
---

# Deprecated

These features are phased out due to better alternatives or potential issues in future versions. Deprecated functionalities are typically supported for multiple subsequent releases, providing time for users to transition to updated methods.

- Drawing oriented boxes with `sv.OrientedBoxAnnotator` from corners with a count other than four, from nested corners with more rows than detections, or from grids of corners such as `(N, 2, 2, 2)`, is deprecated in `0.34.4` and will raise `ValueError` in `0.37.0`. Flat arrays with another corner count or with more rows than detections already raise an error, except shapes `(N, 2)` and `(N, 0)`, which warn like nested ones; `(N, 0)` draws nothing. Pass one row of four corners per detection.
- Repeating an ID in the `image_indices` of `MeanAveragePrecision` among the images accumulated since the last reset is deprecated in `0.34.4` and will raise `ValueError` in `0.37.0`. Until then predictions can match targets of other images with the same ID, so the score can be wrong. Pass one unique ID per image, or omit `image_indices`.
- Without OpenCV, writing boolean images as 0 and 1 through `sv.ImageSink.save_image` or exporting them from memory through `sv.ClassificationDataset.as_folder_structure` is deprecated in `0.34.0`. From `0.37.0`, they will be written as 0 and 255. Pass `array.astype(np.uint8)` to keep 0 and 1 or `array.astype(np.uint8) * 255` to use 0 and 255 now.
- Receiving Pillow tiles in an `sv.InferenceSlicer` callback is deprecated in `0.34.0`. From `0.37.0`, single and batched callbacks will receive NumPy tiles for Pillow inputs, with BGR channels for color images. Pass `sv.pillow_to_cv2(image)` to the slicer to opt in now.
- Passing booleans or tuples containing floats or booleans as `slice_wh` or `overlap_wh` to `sv.InferenceSlicer` is deprecated in `0.34.0` and will raise `ValueError` in `0.37.0`. Until then, validation and tile positions use the original values. Choose integer pixel counts explicitly, as rounding can change the tile grid and box coordinates.
- Letting `class_id` affect the dtype of fused `xyxy` and `confidence` in `sv.Detections.with_fusion` and `sv.Detections.fuse` is deprecated in `0.34.0`. From `0.37.0`, only `xyxy` and `confidence` will determine the dtype, with a minimum of `float32`. Rounding close scores to `float32` can also change the order returned by `sv.Detections.fusion_groups`. To keep `float64`, pass both `xyxy` and `confidence` as `float64`. To get `float32` now with `float32` inputs, cast `class_id` to `int16` if all IDs fit.
- Passing an `iou_threshold` outside `[0, 1]` to `sv.InferenceSlicer` is deprecated in `0.34.0` and will raise `ValueError` at construction in `0.37.0`. Currently the error occurs only when filtering non-empty detections. Use a threshold between 0 and 1 inclusive.
- Passing a Python boolean as a dimension in `resolution_wh` or `input_wh` is deprecated in `0.34.0` and will raise `ValueError` in `0.37.0`. Use positive integers, replacing `True` with `1`. A dimension of `False` already fails the positive size check.
- Indexing `sv.CompactMask` with a nonempty boolean mask whose length differs from the row count is deprecated in `0.34.0` and will raise `IndexError` in `0.37.0`. An empty boolean mask selects no rows without warning. Indexing `sv.Detections` or `sv.CompactMask` with a Python boolean, or `sv.KeyPoints` rows with a boolean scalar or zero-dimensional boolean array, is deprecated in `0.34.0` and will raise `TypeError` in `0.37.0`. Use integer row indices or a one-dimensional mask with one boolean per row.
- Passing non-finite vertices to `sv.polygon_to_mask` is deprecated in `supervision-0.34.0` and will raise `ValueError` from `supervision-0.37.0`. Remove or replace NaN and infinite coordinates before calling it.
- `sv.box_non_max_suppression`, `sv.mask_non_max_suppression`, `sv.oriented_box_non_max_suppression`, `sv.box_soft_non_max_suppression`, `sv.mask_soft_non_max_suppression`, `sv.oriented_box_soft_non_max_suppression` and `sv.box_weighted_box_fusion` are deprecated in `supervision-0.33.0` and will be removed in `supervision-0.36.0`. Use `sv.Detections.with_nms`, `with_soft_nms` or `with_fusion`. For five-column predictions, omit `class_id` and pass `class_agnostic=True`. Pass the original `overlap_metric` explicitly. When replacing `sv.box_weighted_box_fusion`, also pass its `iou_threshold` as `threshold` and keep its `num_models`; if the detections carry masks, pass `overlap_on="box"` to keep matching by boxes. Use `overlap_on="mask"` for mask suppression or `overlap_on="box"` for box or oriented-box suppression. `overlap_on="box"` measures rotated boxes whenever `data["xyxyxyxy"]` is present; to keep the axis-aligned overlap of the `box_*` functions, run the method on a `sv.Detections` built without that field and select the surviving rows from the original by index. Fusion supports axis-aligned boxes, oriented boxes and masks. Use `overlap_on="mask"` (the default for detections with masks) to fuse by mask overlap, or `overlap_on="box"` to fuse axis-aligned detections by their boxes and unite their masks. Detections carrying both masks and oriented boxes are unsupported by fusion. To fuse the predictions of several models, use `sv.Detections.fuse(model_a, model_b)`, or pass `sources` and `num_models` to `with_fusion` so that each model contributes at most one detection to a cluster; `source_weights` weights the models. Pass `box_weights="uniform"` to average the members equally when no source weights are set. Changing weights can change which detections join a cluster. To retain the surviving row indices, set `detections.data["index"] = np.arange(len(detections))` before `with_nms` and read `data["index"]` afterwards. To retrieve all decayed Soft-NMS scores, pass `score_threshold=None` and read the returned `confidence`. `sv.box_non_max_merge`, `sv.mask_non_max_merge` and `sv.oriented_box_non_max_merge` stay: they are the public way to get merge groups.
- Parsing an `oriented-object-detection` response without `class_heading` in `sv.Detections.from_inference` is deprecated in `supervision-0.33.0` and will be removed in `supervision-0.36.0`. Such a response is parsed as ordinary detections, without ordered corners or headings. For native oriented boxes, provide a `class_heading` mapping from class names to booleans and include `class`, `class_id`, `confidence`, `obb`, a matching boolean `heading`, and a non-empty string `detection_id` in every prediction. Each `obb` contains `[center_x, center_y, width, height, angle]`, with angle in radians and positive width and height.
- Parsing an `oriented-object-detection` response carrying `class_heading` that fails native validation in `sv.Detections.from_inference` is deprecated in `supervision-0.33.0` and will raise `ValueError` from `supervision-0.36.0`. Unless `supervision-0.33.0` loaded it as native oriented boxes, as the next item describes, such a response is currently parsed as ordinary detections, without ordered corners or headings. A prediction without finite `x`, `y`, `width` and `height` takes the bounds of its `obb` when that `obb` is usable; otherwise the row is parsed as before and fails when the ordinary parser cannot read it, for example with `KeyError`. An `obb` is usable when it holds five finite numbers with positive width and height whose corners stay within the float range.
- Values in a native `oriented-object-detection` response that native validation rejects but `supervision-0.33.0` converted are deprecated in `supervision-0.33.1` in `sv.Detections.from_inference` and will raise `ValueError` from `supervision-0.36.0`. They include numeric strings, booleans and non-NumPy numbers such as `decimal.Decimal` in `obb` or `confidence`, a nested `obb` such as `[[cx, cy, w, h, theta]]`, and fractional, integer-string, boolean or `decimal.Decimal` `tracker_id` values when every prediction has one. Such a response is still parsed as native oriented boxes, with the values `supervision-0.33.0` gave and a warning. Send plain numbers, a flat `obb` of five numbers and integral IDs.
- Passing NaN confidence scores to `sv.Detections.with_nms`, `with_soft_nms`, `with_nmm`, or the corresponding NMS, Soft-NMS and NMM array functions in `supervision.detection.overlap.nms` is deprecated and emits a warning as of `supervision-0.33.0`. From `supervision-0.36.0`, these APIs will raise `ValueError` for NaN confidence scores. Remove or replace NaN scores before calling them.
- Importing from `supervision.detection.utils.iou_and_nms` is deprecated in `supervision-0.33.0` and will be removed in `supervision-0.36.0`. Import the IoU functions and overlap enums from `supervision.detection.overlap.iou`, and the suppression, merge and fusion functions from `supervision.detection.overlap.nms`. Names exported from the top-level `supervision` package are not affected.
- The detection modules moved into theme packages. Importing from the old paths is deprecated in `supervision-0.33.0` and will be removed in `supervision-0.36.0`; [Moved detection modules](#moved-detection-modules) shows where each one went. Legacy modules warn when a name is read from them and return the same objects as their new paths. Names exported from the top-level `supervision` package are not affected. The logger for CSV sink schema warnings and cleanup errors moved from `supervision.detection.tools.csv_sink` to `supervision.io.csv_sink`, including when the sink is imported through the legacy path. The JSON sink logger moved likewise, from `supervision.detection.tools.json_sink` to `supervision.io.json_sink`, and the connector messages of `supervision.detection.utils.internal` now log under `supervision.detection.inference.adapters`. Attach handlers to the new logger names.
- The `supervision.draw.base` and `supervision.draw.utils` modules and the image, video, file, conversion, notebook and window modules of `supervision.utils` moved into the `supervision.image`, `supervision.video`, `supervision.draw` and `supervision.io` packages. Importing from the old paths is deprecated in `supervision-0.33.0` and will be removed in `supervision-0.36.0`; [Moved image, video, drawing and io modules](#moved-image-video-drawing-and-io-modules) shows where each one went. Legacy modules warn when a name is read from them and return the same objects as their new paths. Names exported from the top-level `supervision` package are not affected.
- Passing a `list[sv.Color]` as `color` or `text_color` to `sv.VertexLabelAnnotator` is deprecated in `supervision-0.32.0` and will be removed in `supervision-0.35.0`. Pass a single `sv.Color`, or a `sv.ColorPalette` together with `color_lookup=sv.ColorLookup.KEYPOINT`.
- `resolve_color`, `resolve_color_idx`, and `get_color_by_index` in `supervision.annotators.utils` are deprecated in `supervision-0.32.0` and will be removed in `supervision-0.35.0`. `resolve_color` is also still importable from `supervision.annotators.core`; that copy is deprecated in `supervision-0.32.0` too and will be removed in `supervision-0.35.0`. Pass a `sv.ColorPalette` with `color_lookup` to the annotators instead.
- `load_coco_annotations` imported from `supervision.dataset.core` and `get_detection_size_category` imported from `supervision.metrics.mean_average_recall` are deprecated in `supervision-0.32.0` and will be removed in `supervision-0.35.0`. Import them from `supervision.dataset.formats.coco` and `supervision.metrics.utils.object_size`.
- Omitting `mask_rasterizer` in `sv.DetectionDataset.from_coco` for files with polygon segmentation is deprecated in `supervision-0.32.0`. The default changes from `"supervision"` to `"pycocotools"` no earlier than `supervision-0.35.0`. Pass `mask_rasterizer` explicitly.

### Moved detection modules

Deprecated in `supervision-0.33.0`, removed in `supervision-0.36.0`. Module paths are relative to `supervision`.

| Old module                         | New module                                                                                                                                                                     |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `detection.utils.boxes`            | `detection.shapes.boxes`                                                                                                                                                       |
| `detection.utils.converters`       | `detection.shapes.converters`                                                                                                                                                  |
| `detection.utils.masks`            | `detection.shapes.masks`                                                                                                                                                       |
| `detection.utils.polygons`         | `detection.shapes.polygons`                                                                                                                                                    |
| `detection.compact_mask`           | `detection.shapes.compact_mask`                                                                                                                                                |
| `detection.utils.iou`              | `detection.overlap.iou`                                                                                                                                                        |
| `detection.utils.nms`              | `detection.overlap.nms`                                                                                                                                                        |
| `detection.utils.matching`         | `detection.overlap.matching`                                                                                                                                                   |
| `detection.line_zone`              | `detection.zones.line_zone`                                                                                                                                                    |
| `detection.tools.polygon_zone`     | `detection.zones.polygon_zone`                                                                                                                                                 |
| `detection.vlm`                    | `detection.inference.vlm`                                                                                                                                                      |
| `detection.utils.vlms`             | `detection.inference.vlms`                                                                                                                                                     |
| `detection.tools.inference_slicer` | `detection.inference.inference_slicer`                                                                                                                                         |
| `detection.tools.transformers`     | `detection.inference.transformers`                                                                                                                                             |
| `detection.tools.smoother`         | `detection.smoother`                                                                                                                                                           |
| `detection.tools.csv_sink`         | `io.csv_sink`                                                                                                                                                                  |
| `detection.tools.json_sink`        | `io.json_sink`                                                                                                                                                                 |
| `detection.utils.internal`         | split: connector helpers in `detection.inference.adapters`, merge and data helpers are now internal with no public replacement, `cross_product` in `detection.zones.line_zone` |

The legacy module paths let 0.33.0 resolve moved objects such as `sv.VLM` when loading older pickles. Pickles that reference a new path such as `supervision.detection.inference.vlm` require 0.33.0 or later.

### Moved image, video, drawing and io modules

Deprecated in `supervision-0.33.0`, removed in `supervision-0.36.0`. Module paths are relative to `supervision`. `draw.color` stays where it is.

| Old module           | New module                                                                                                                                                                       |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `draw.base`          | `image.types`                                                                                                                                                                    |
| `draw.utils`         | `draw.primitives`                                                                                                                                                                |
| `utils.conversion`   | `image.conversion`                                                                                                                                                               |
| `utils.file`         | `io.file`                                                                                                                                                                        |
| `utils.image`        | split: pixel operations in `image.ops`, `ImageSink` in `image.sink`, `load_image_from_url` and `DEFAULT_IMAGE_URL_CACHE_DIR` in `image.url`                                      |
| `utils.image_window` | `image.window`                                                                                                                                                                   |
| `utils.notebook`     | `image.notebook`                                                                                                                                                                 |
| `utils.video`        | split: `VideoInfo` in `video.info`, `VideoSink` in `video.sink`, `get_video_frames_generator` in `video.frames`, `process_video` in `video.process`, `FPSMonitor` in `video.fps` |

The legacy module paths let 0.33.0 load `sv.VideoInfo` pickles written by older releases. Pickles written by 0.33.0 reference new paths such as `supervision.video.info` and `supervision.video.fps` and require 0.33.0 or later.

# Removed

### 0.33.0

- The `mask_dimension` argument of `sv.mask_non_max_merge` was removed as of `supervision-0.33.0`, and `overlap_metric` is now keyword-only. Pass `overlap_metric` by keyword and drop `mask_dimension`.
- Constructing `sv.DetectionDataset` with `images` as a `Dict[str, np.ndarray]` was removed as of `supervision-0.33.0` and raises `TypeError`. Pass a list of image paths `List[str]` instead.

### 0.32.0

- `KeyPoints.confidence` and the `confidence` argument of `KeyPoints()` were removed as of `supervision-0.32.0`. Use `KeyPoints.keypoint_confidence` instead.
- The public `validate_*` helper functions (in `supervision.validators`, `supervision.detection.vlm`, `supervision.detection.core`, `supervision.annotators.utils`, `supervision.metrics.detection`, and `PercentageBarAnnotator.validate_custom_values`) were removed as of `supervision-0.32.0`. Supervision internals use private `_validate_*` helpers.
- `merge_inner_detection_object_pair`, `merge_inner_detections_objects`, and `merge_inner_detections_objects_without_iou` in `supervision.detection.core` were removed as of `supervision-0.32.0`.

### 0.31.0

- `sv.ByteTrack` was removed as of `supervision-0.31.0`. Use `ByteTrackTracker` from the external [`trackers`](https://pypi.org/project/trackers/) package (`pip install trackers`) instead; its update method is `update()`, not `update_with_detections()`.
- The `supervision.keypoint` module was removed as of `supervision-0.31.0`. Import from `supervision.key_points` instead.
- `create_tiles` in `supervision.utils.image` was removed as of `supervision-0.31.0`.
- `overlay_image` in `supervision.utils.image` was removed as of `supervision-0.31.0`.
- `ensure_cv2_image_for_annotation`, `ensure_pil_image_for_annotation`, and `ensure_cv2_image_for_processing` in `supervision.utils.conversion` were removed as of `supervision-0.31.0`.
- The keypoint validation utilities `validate_keypoint_confidence` and `validate_keypoints_fields` in `supervision.validators` were removed as of `supervision-0.31.0`.
- The `normalized_xyxy` argument of [`sv.denormalize_boxes`](https://supervision.roboflow.com/latest/detection/utils/boxes/#supervision.detection.shapes.boxes.denormalize_boxes) was removed as of `supervision-0.31.0`. Use `xyxy` instead.
- The `supervision.dataset.utils` import path for `sv.rle_to_mask` and `sv.mask_to_rle` was removed as of `supervision-0.31.0`. Import the top-level `sv.rle_to_mask`/`sv.mask_to_rle` instead.
- `sv.LMM` was removed as of `supervision-0.31.0`. Use `sv.VLM` instead.
- [`sv.Detections.from_lmm`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.from_vlm) was removed as of `supervision-0.31.0`. Use `sv.Detections.from_vlm` instead.
- The legacy `MeanAveragePrecision` class in `supervision.metrics.detection` was removed as of `supervision-0.31.0`. Use `supervision.metrics.mean_average_precision.MeanAveragePrecision` (`sv.metrics.MeanAveragePrecision`) instead, which matches `pycocotools`.

### 0.27.0

- `overlap_ratio_wh` parameter in [`sv.InferenceSlicer`](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/) has been removed. Use the pixel-based `overlap_wh` parameter instead.
- `overlap_filter_strategy` parameter in [`sv.InferenceSlicer`](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/) has been removed. Use `overlap_filter` instead.

### 0.26.0

- The `sv.DetectionDataset.images` property has been removed in `supervision-0.26.0`. Please loop over images with `for path, image, annotation in dataset:`, as that does not require loading all images into memory.
- The name `sv.BoundingBoxAnnotator` is deprecated and has been removed in `supervision-0.26.0`. It has been renamed to [`sv.BoxAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.BoxAnnotator).

### 0.24.0

- The `frame_resolution_wh ` parameter in [`sv.PolygonZone`](detection/tools/polygon_zone.md/#supervision.detection.zones.polygon_zone.PolygonZone) has been removed.
- Supervision installation methods `"headless"` and `"desktop"` were removed, as they are no longer needed. `pip install supervision[headless]` will install the base library and harmlessly warn of non-existent extras.

### 0.23.0

- The `track_buffer`, `track_thresh`, and `match_thresh` parameters in `ByteTrack` are deprecated and were removed as of `supervision-0.23.0`. Use `lost_track_buffer,` `track_activation_threshold`, and `minimum_matching_threshold` instead.
- The `triggering_position ` parameter in [`sv.PolygonZone`](detection/tools/polygon_zone.md/#supervision.detection.zones.polygon_zone.PolygonZone) was removed as of `supervision-0.23.0`. Use `triggering_anchors` instead.

### 0.22.0

- `sv.Detections.from_roboflow` is removed as of `supervision-0.22.0`. Use [`Detections.from_inference`](detection/core.md/#supervision.detection.core.Detections.from_inference) instead.
- The method `sv.Color.white()` was removed as of `supervision-0.22.0`. Use the constant `sv.Color.WHITE` instead.
- The method `sv.Color.black()` was removed as of `supervision-0.22.0`. Use the constant `sv.Color.BLACK` instead.
- The method `sv.Color.red()` was removed as of `supervision-0.22.0`. Use the constant `sv.Color.RED` instead.
- The method `sv.Color.green()` was removed as of `supervision-0.22.0`. Use the constant `sv.Color.GREEN` instead.
- The method `sv.Color.blue()` was removed as of `supervision-0.22.0`. Use the constant `sv.Color.BLUE` instead.
- The method `sv.ColorPalette.default()` was removed as of `supervision-0.22.0`. Use the constant [`ColorPalette.DEFAULT`](utils/draw.md/#supervision.draw.color.ColorPalette.DEFAULT) instead.
- `sv.BoxAnnotator` was removed as of `supervision-0.22.0`, however `sv.BoundingBoxAnnotator` was immediately renamed to `sv.BoxAnnotator`. Use [`BoxAnnotator`](detection/annotators.md/#supervision.annotators.core.BoxAnnotator) and [`LabelAnnotator`](detection/annotators.md/#supervision.annotators.core.LabelAnnotator) instead of the old `sv.BoxAnnotator`.
- The method `sv.FPSMonitor.__call__` was removed as of `supervision-0.22.0`. Use the attribute [`sv.FPSMonitor.fps`](utils/video.md/#supervision.video.fps.FPSMonitor.fps) instead.
