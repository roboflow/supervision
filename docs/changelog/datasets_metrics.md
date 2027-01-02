---
description: Release notes for datasets and metrics in the supervision Python library, every version from 0.1.0 to the latest.
date_modified: 2026-12-30
---

# Changelog: Datasets and metrics

Dataset loaders and exporters (YOLO, COCO, Pascal VOC), splits, mAP, mAR and confusion matrices. Entries are grouped by release, newest first. For the release list and pending changes, see the [changelog](../changelog.md).

### 0.34.4

- **Changed**: Calling `supervision.dataset.formats.labelme.labelme_shapes_to_detections` directly now raises `ValueError` for masked point coordinates nested in lists or tuples or stored in object array cells, as it already did for a masked array passed directly. There is no deprecation window because using hidden values could produce incorrect boxes and masks. Nesting is covered up to NumPy's depth limit, including stored subclass items and namedtuple fields. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))
- **Deprecated**: Repeated IDs in the used portion of explicit `image_indices` of `MeanAveragePrecision` now give a warning in `compute()` and will raise `ValueError` in `0.37.0`. Until then `compute()` still returns a score, but predictions can match targets in other images with the same ID, so it can be wrong. Too few IDs now raise `ValueError` instead of `IndexError`. Distinct integer IDs retain their exact values during evaluation, including values outside the signed 64-bit range. Omit `image_indices` or supply a unique ID per image. ([#3462](https://github.com/roboflow/supervision/pull/3462))
- **Changed**: `sv.DetectionDataset.from_coco` treats empty polygon lists such as `[[]]` and RLE dictionaries missing `counts` as box-only annotations. It skips mask allocation when masks are optional and no annotation in the image requires decoding. When area metadata is enabled, missing areas for these annotations fall back to bounding-box area even if masks are decoded for the image. Box-only export writes empty segmentation for the skipped encodings and preserves finite stored areas. For an image with only such annotations `detections.mask` is now `None` rather than an all-`False` array, so check for `None` before reading it, and `detections.area` gives box areas rather than zeros. There is no deprecation window because these annotations hold no mask, and the array presented them as empty ones. ([#3444](https://github.com/roboflow/supervision/pull/3444))
- **Fixed**: `MeanAverageRecall` now counts only targets with areas in the inclusive COCO range `[0, 1e5**2]` for overall (`ObjectSizeCategory.ANY`) recall. Targets with `NaN` area are excluded. ([#3443](https://github.com/roboflow/supervision/pull/3443))
- **Fixed**: A detection whose entry in `data["area"]` is masked is now sized by its box, mask or oriented box, so the hidden value no longer changes its size category or the size results of `MeanAverageRecall`, `Precision`, `Recall` and `F1Score`. `MeanAveragePrecision` still reads the hidden value. ([#3559](https://github.com/roboflow/supervision/pull/3559))
- **Fixed**: Preserve exact IoU threshold matches for large dense and `CompactMask` masks in `Precision`, `Recall`, `F1Score`, and `MeanAverageRecall`. Matching uses the mask overlap precision and the public `iou_thresholds` grid remains `float32`. ([#3441](https://github.com/roboflow/supervision/pull/3441))
- **Fixed**: Treat hidden entries in NumPy `MaskedArray` masks as background during `MeanAveragePrecision` mask evaluation. ([#3439](https://github.com/roboflow/supervision/pull/3439))

### 0.34.3

- **Fixed**: `sv.DetectionDataset.as_pascal_voc` now adds the 1-based offset to `float16` and `float32` coordinates in double precision, so rounding no longer moves a box corner. ([#3438](https://github.com/roboflow/supervision/pull/3438))
- **Fixed**: `sv.DetectionDataset.from_pascal_voc` now raises a descriptive `ValueError` instead of `IndexError` for a `<polygon>` element with an odd number of coordinate values. ([#3422](https://github.com/roboflow/supervision/pull/3422))

### 0.34.2

- **Added**: Use `sv.DetectionDataset.from_yolo(..., is_obb=True, obb_predictions=True)` for Ultralytics oriented boxes saved with confidence, track id or both. The loader keeps the class and four corners and discards the extra fields. Ordinary OBB labels still require exactly nine values. Sparse YOLO class maps preserve class positions when unused IDs exceed NumPy's native integer range. ([#3414](https://github.com/roboflow/supervision/pull/3414))
- **Fixed**: `labelme_shapes_to_detections` now rejects non-numeric, non-finite, NaT, complex points with a non-zero imaginary part, and `float32`-overflowing point coordinates with descriptive `ValueError`s. Boolean points, complex points with a zero imaginary part and date or time points (read as their stored count, whatever the unit) still convert as in `0.34.1`, and are deprecated and will raise `ValueError` from `0.37.0`. Masked points raise `ValueError` instead of using their hidden data. It also passes rounded float vertices to `polygon_to_mask` so large finite polygon coordinates clip cleanly without `RuntimeWarning` or `INT32_MIN` wraparound. ([#3418](https://github.com/roboflow/supervision/pull/3418), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: CreateML import raises a coordinate-specific `ValueError` for non-finite or unconvertible coordinates. Previously, non-finite coordinates reached generic detection validation, and Python float conversion could raise `OverflowError`. Boolean coordinates and NumPy complex coordinates with a zero imaginary part still convert to their real value, and are deprecated and will raise `ValueError` from `0.37.0`. Masked coordinates raise `ValueError` instead of using their hidden data. Boxes whose computed corners overflow `float32` now raise `ValueError` without a cast warning. An extent larger than the `float32` range still works when its computed corners fit, such as a width of `4e38` centered at zero. ([#3411](https://github.com/roboflow/supervision/pull/3411), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Added**: Use `sv.DetectionDataset.from_yolo(..., pose_predictions=True)` for Ultralytics pose predictions with confidence or track IDs when `data.yaml` declares `kpt_shape`. Previously the extra fields turned boxes into polygons. The default still accepts mixed label formats. ([#3391](https://github.com/roboflow/supervision/pull/3391))
- **Fixed**: `sv.DetectionDataset.as_yolo` now rejects non-empty detections missing `class_id` before saving images and labels, sharing the `Class ID is required for YOLO annotations.` error raised by the label writer — including for path-like `str` subclasses whose truth value changes when a directory is created. An export rejected for a missing `class_id` no longer leaves orphaned images and partial label files behind. Preflight uses the same per-row crowd flags as the label writer, so all-crowd sets still export without `class_id` while `ignore_crowd` is on. Image-only exports keep working without class IDs. ([#3396](https://github.com/roboflow/supervision/pull/3396))
- **Changed**: In `sv.DetectionDataset.from_yolo`, warn for each image or annotation directory that is missing or is not a directory at the time of the check, including paths whose parent is a regular file. Individual missing label files still load as background without a warning. ([#3393](https://github.com/roboflow/supervision/pull/3393), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.ConfusionMatrix` now allows overlapping pairs whose computed IoU equals `iou_threshold` to match, and accepts empty detections without `class_id` or `confidence`. Previously an exact tie was counted as a miss, so this correction changes those counts without a deprecation period. ([#3404](https://github.com/roboflow/supervision/pull/3404))
- **Fixed**: `sv.ConfusionMatrix.from_detections()`, `benchmark()` and the validation panels no longer count crowd and ignored targets as misses. They are now skipped, along with the predictions they absorb after ordinary matching. The matrix retains its own ordinary box precision and cross-class assignment. The old counts were wrong, so they change without a deprecation period. ([#3408](https://github.com/roboflow/supervision/pull/3408))
- **Fixed**: `sv.metrics.Precision`, `Recall`, `F1Score` and `MeanAverageRecall` now accept `ignore` and `iscrowd` target flags shaped `(N, 1)`. Previously they raised a NumPy broadcasting `ValueError`. ([#3408](https://github.com/roboflow/supervision/pull/3408), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Changed**: `sv.metrics.Precision`, `Recall` and `F1Score` compare crowd box corners directly, so results near a threshold can differ from `0.34.1` in both directions. At the 0.5 threshold, a same-class prediction `[0.5, 0, 1.5, 1]` with no other match, exactly half inside the `float32` crowd box `[0.1, 0, 1, 1]`, is now ignored where it counted as a false positive, and a prediction that only touches a very large crowd box now counts as a false positive. When a class that has only crowd targets enters or leaves the result, the aggregate `Recall` changes only with macro averaging, while `matched_classes` and the per-class rows change with every averaging method. The old results came from coordinate rounding, so they changed without a deprecation period. ([#3408](https://github.com/roboflow/supervision/pull/3408), [#3445](https://github.com/roboflow/supervision/pull/3445))

### 0.34.1

- **Fixed**: `sv.metrics.MeanAveragePrecision` now counts a box IoU that lands exactly on an IoU threshold as a match at it, as pycocotools does, also for normalized and other small boxes. `sv.box_iou_batch_with_jaccard` added `np.spacing(1)` to every union, so a prediction `[0, 0, 0.65, 0.1]` on a target `[0, 0, 1, 0.1]` got an IoU of 0.6499999999999986 instead of 0.65 and scored mAP@[.50:.95] 0.3 instead of 0.4. The IoU now uses pycocotools' arithmetic, areas from `w * h` and no epsilon, clipped to [0, 1]; as in pycocotools, a box compared with itself can score slightly below 1.0. A box whose far edge lies more than `2**26` sides from the origin still takes that side from `x + w - x`, as in `0.34.0`, to keep the area calculation consistent with the rounded edge. Boxes that do not overlap keep an IoU of 0, and NaN coordinates still give NaN. IoU values from `sv.box_iou_batch_with_jaccard` can differ from `0.34.0`, mostly in their last digits and by more for tiny unions, which the epsilon distorted, with no deprecation, because the old values made mAP wrong. ([#3356](https://github.com/roboflow/supervision/pull/3356))
- **Fixed**: LabelMe exports now write `imagePath` relative to the JSON directory, pointing to copied images or the original images for annotations-only exports. Before, `0.34.0` wrote only the basename, so Labelme could not open exports with images in another directory, or could read an unrelated same-named image beside the JSON. The exporter uses an absolute path when a relative reference would not identify the intended image, such as across Windows drives or when resolving the annotation directory changes the directory used for relative lookup. Every export mode writes an absolute `imagePath` when the annotation directory path goes through a symlink, such as the default temporary directory on macOS; a same-folder export there now gets an absolute path where `0.34.0` wrote a basename. ([#3350](https://github.com/roboflow/supervision/pull/3350))

### 0.34.0

- **Changed**: Type annotations in `supervision.metrics.detection` are wider, with no change in runtime behavior. `detections_to_tensor` is annotated to return `npt.NDArray[np.floating[Any]]` instead of `npt.NDArray[np.float32]`, and its docstring now says that `with_confidence=True` keeps a wider confidence dtype such as `float64`. `ConfusionMatrix.from_tensors` accepts any `Sequence` of floating-point arrays for `predictions` and `targets` instead of only a `list` of `float32` arrays, and `ConfusionMatrix.evaluate_detection_batch` accepts floating-point arrays of any precision. If your type-checked code assigns the result of `detections_to_tensor` to a `float32` annotation, widen that annotation or convert the result with `.astype(np.float32)`. ([#3204](https://github.com/roboflow/supervision/pull/3204))
- **Fixed**: `sv.ConfusionMatrix` preserves confidence scores wider than `float32`, such as `float64`, when filtering masks and preparing validation images, and `from_tensors` compares scores with `conf_threshold` at `float32` precision or higher. Before, a score just below the threshold could round up and be kept: a `float16` score of `0.5` passed a threshold of `0.5001`. ([#3320](https://github.com/roboflow/supervision/pull/3320), [#3341](https://github.com/roboflow/supervision/pull/3341))
- **Fixed**: `supervision.metrics.MeanAverageRecall` preserves `float64` confidence differences when ranking predictions, so distinct scores no longer tie at the detection limit due to `float32` rounding. ([#3314](https://github.com/roboflow/supervision/pull/3314))
- **Fixed**: `sv.DetectionDataset.as_pascal_voc` and `sv.DetectionDataset.as_createml` reject non-empty detections missing `class_id` before copying images or writing annotations. Pascal VOC checks the annotation path before creating the image directory, even for string subclasses. Image-only exports still work without class IDs. ([#3313](https://github.com/roboflow/supervision/pull/3313))
- **Fixed**: Merging YOLO detection or pose datasets with the same mapping from consecutive IDs to unique class names preserves class assignments when exporting only labels or only `data.yaml`. If a merge reordered those IDs and an existing source YAML has a changed class mapping or cannot be read, partial export raises `ValueError`. Annotation-only and YAML-only `sv.DetectionDataset.as_yolo` and `sv.KeyPointsDataset.as_yolo` exports that remap source class IDs recheck the `data.yaml` paths supplied to `from_yolo`, so retargeting a symlink to a different class mapping after loading raises `ValueError`. Export labels and YAML together to normalize IDs. ([#3312](https://github.com/roboflow/supervision/pull/3312), [#3322](https://github.com/roboflow/supervision/pull/3322), [#3338](https://github.com/roboflow/supervision/pull/3338))
- **Fixed**: Dataset exports check for file name collisions after Unicode normalization and case folding. In `sv.ClassificationDataset.as_folder_structure`, equivalent image names collide only when they map to the same destination, so they remain valid in different class directories. ([#3338](https://github.com/roboflow/supervision/pull/3338))
- **Fixed**: `sv.DetectionDataset.from_labelme` loads rectangle annotations as boxes when the image dimensions are null and masks are not needed. ([#3331](https://github.com/roboflow/supervision/pull/3331))

### 0.33.4

- **Changed**: `sv.KeyPointsDataset.from_yolo` warns when different images load keypoints from the same nonempty label file if the loader can identify and confirm the shared file. A shared label may go unreported if the label file status is unavailable or the filesystem reports inode `0`. Both images and their keypoints are still loaded. ([#3213](https://github.com/roboflow/supervision/pull/3213))
- **Changed**: `sv.DetectionDataset.from_pascal_voc` raises `ValueError` if a matching `.xml` entry in a directory listing is not a regular file. It also rejects symlinks that give images with the same normalized stem a shared annotation file. Without inode IDs, it detects shared targets only when the symlinks resolve to the same path. ([#3298](https://github.com/roboflow/supervision/pull/3298))
- **Fixed**: Before copying, image exports from `sv.DetectionDataset` and `sv.KeyPointsDataset` reject links that would overwrite another source image or send two images to the same file. The check does not protect against concurrent destination changes. Use a fresh directory if a destination is a dangling link or its file identity cannot be verified. ([#3292](https://github.com/roboflow/supervision/pull/3292))
- **Fixed**: `sv.DetectionDataset.from_coco` rejects duplicate image or category IDs instead of assigning annotations to the wrong images or classes. `sv.get_coco_class_index_mapping` also rejects duplicate category IDs. Different IDs can still share a name. ([#3265](https://github.com/roboflow/supervision/pull/3265))
- **Fixed**: `sv.ClassificationDataset.as_folder_structure` raises `ValueError` before writing if a file-backed export would overwrite another source image or if an existing destination lacks an inode ID and resolves to a different path from its source. ([#3264](https://github.com/roboflow/supervision/pull/3264))
- **Fixed**: When the annotation directory can be listed, `sv.DetectionDataset.from_pascal_voc` matches a unique XML file across case and Unicode normalization differences. Without listing permission it only tries `<stem>.xml` directly. In either case, images with the same normalized stem stay unlabelled if no XML is found for the group. If a match exists but the group contains multiple images or XML files, each image needs a distinct exact `<stem>.xml` match or the loader raises `ValueError`. ([#3256](https://github.com/roboflow/supervision/pull/3256))
- **Fixed**: `sv.ClassificationDataset.as_folder_structure` raises `ValueError` before writing images if it detects colliding class directories. This prevents labels such as `A` and `a` from merging on case-insensitive filesystems, even when the image names differ. Exact duplicates in `classes`, such as `["cat", "cat"]`, now raise the same error on every filesystem instead of producing one folder. ([#3293](https://github.com/roboflow/supervision/pull/3293))
- **Fixed**: `sv.ClassificationDataset.as_folder_structure` rejects dangling links and duplicate resolved destinations for file-backed and in-memory images. With inode IDs, it also detects shared files through hard links. On filesystems without inode IDs, file-backed exports from `sv.ClassificationDataset`, `sv.DetectionDataset` and `sv.KeyPointsDataset` accept an existing destination only when it matches the resolved source path exactly, including case. In-memory exports cannot reuse two destinations on the same device without inode IDs. ([#3298](https://github.com/roboflow/supervision/pull/3298))

### 0.33.3

- **Changed**: `supervision.io.file.save_yaml_file` keeps the Python-specific tag of a NumPy `NaN` mapping key, such as `np.float32("nan")`, as `0.33.0` did, so distinct `NaN` keys load back as distinct keys with `yaml.unsafe_load`. Since `0.33.1` such keys were written as plain `.nan`, which a YAML loader reads as one shared `nan`, so loading kept only the last of their values. A file with such a key now needs an unsafe loader; `supervision.io.file.read_yaml_file` rejects it. ([#3258](https://github.com/roboflow/supervision/pull/3258))
- **Fixed**: `sv.DetectionDataset.from_yolo` now loads an image as one without annotations when its label file is removed during the load, before the loader opens it, as it does for an image with no label file, instead of raising `FileNotFoundError`. An image whose label file is removed after the loader reads it still keeps its annotations. Its warning about a label file shared by several images now compares each later path with one that still names that file, so removing or retargeting one path during the load no longer hides the sharing between the paths that still name it: with `a.txt`, `b.txt` and `c.txt` linked to one file and `a.txt` retargeted after it is read, the loader warned about none of them and now warns that the file is shared by `b.jpg` and `c.jpg`. `sv.metrics.get_object_size_category` and `sv.metrics.get_detection_size_category` now raise `TypeError` when they size boxes or oriented boxes from an array with a complex dtype. `sv.metrics.get_detection_size_category` still uses `area` from `detections.data` when it is present, without checking the coordinates. Before, a box dropped the imaginary part with only a `ComplexWarning`, so `[[0, 0, 10 + 1000j, 10 + 1000j]]` was sized as the small box `[[0, 0, 10, 10]]`, and an oriented box was sized without a warning by the absolute value of a complex area, so the corners `[[0, 0], [10 + 500j, 0], [10, 10], [0, 10]]` measured about 2502 square pixels, a medium object. ([#3260](https://github.com/roboflow/supervision/pull/3260))
- **Fixed**: `supervision.io.file.save_yaml_file` writes a NumPy object array that the data reaches more than once in full the first time and as a YAML alias after that, as it does for tuples. Since `0.33.1` each visit wrote the whole array again, so object arrays that each hold the previous level twice grew the file exponentially: 16 such levels wrote about 2.7 MB, now under 1 KB. ([#3258](https://github.com/roboflow/supervision/pull/3258))
- **Fixed**: When exporting annotations, `sv.DetectionDataset.as_labelme` and `sv.DetectionDataset.as_coco` now raise `ValueError` before writing any files if non-empty detections lack `class_id`. ([#3266](https://github.com/roboflow/supervision/pull/3266))
- **Fixed**: `sv.DetectionDataset.as_coco` now saves a mask that is a single horizontal or vertical run of pixels, such as a line one pixel thick or a single pixel, as RLE with `iscrowd=1` when `iscrowd` is not in `detections.data`, as it already does for masks with holes or several disconnected parts. Such a mask traces no polygon, so it was written as `"segmentation": []` with a `UserWarning`; `pycocotools` raised `IndexError` on that annotation, for example in `COCO.annToMask` and in `COCOeval` with `iouType="segm"`, and `sv.DetectionDataset.from_coco` did not restore its pixels. When `detections.data` holds `iscrowd=0`, such a mask is still written as `"segmentation": []`. Because the annotation is a crowd region, `sv.DetectionDataset.as_yolo` skips such a detection by default after a COCO round trip, and `sv.metrics.MeanAveragePrecision` ignores it as a ground-truth target. ([#3240](https://github.com/roboflow/supervision/pull/3240))
- **Fixed**: `sv.ConfusionMatrix.benchmark` with `save_directory_path` no longer lets an extensionless image such as `frame` overwrite the grid of a dataset image named `frame.jpg`. The extensionless image's grid is written as `frame.1.jpg`, or the next free number.

### 0.33.2

- **Changed**: `sv.ClassificationDataset.as_folder_structure` now raises `ValueError` for a class label that is not a single path component, such as `../escaped`, `animals/cat` or, on every platform, `a\b` or `C:cat`. It also rejects destinations that resolve outside the output directory, including paths redirected by symlinks. Previously a label such as `../escaped` wrote images outside the export directory, and a nested label created nested folders. ([#3202](https://github.com/roboflow/supervision/pull/3202))
- **Fixed**: `DetectionDataset.as_createml` and `DetectionDataset.as_labelme` no longer raise `ValueError` for an image without objects whose annotation has no `class_id`, such as `sv.Detections(xyxy=np.empty((0, 4)))`. The image is exported with no annotations, as `as_yolo`, `as_coco` and `as_pascal_voc` already do. Non-empty detections without `class_id` still raise. ([#3193](https://github.com/roboflow/supervision/pull/3193))
- **Fixed**: `sv.DetectionDataset.as_labelme` now rejects images that share a stem, such as `frame.jpg` and `frame.png`, which would write the same `.json` file, before copying any image, and `sv.DetectionDataset.as_coco` does the same for a `starting_image_id` or `starting_annotation_id` below 1. Previously both copied every image first, leaving a partial export behind. Other export errors, such as detections without `class_id`, can still be raised after images are copied. ([#3197](https://github.com/roboflow/supervision/pull/3197))
- **Fixed**: `supervision.io.file.save_yaml_file` writes `tuple` values, including instances of `tuple` subclasses such as a `NamedTuple`, as plain YAML lists instead of `!!python/tuple` tags that `supervision.io.file.read_yaml_file` could not load. Shared references and cycles are preserved, while tuple mapping keys retain their Python-specific tags. ([#3199](https://github.com/roboflow/supervision/pull/3199), [#3241](https://github.com/roboflow/supervision/pull/3241))
- **Fixed**: `sv.metrics.Precision`, `sv.metrics.Recall`, `sv.metrics.F1Score` and `sv.metrics.MeanAverageRecall` now accept an empty prediction without `class_id`, such as `sv.Detections(xyxy=np.empty((0, 4)))` for an image in which the model found nothing, and count that image's nonignored targets as missed, as `sv.metrics.MeanAveragePrecision` already does. Before, when the image had nonignored targets, `compute()` raised a `ValueError` saying that the metric requires `class_id` on both predictions and targets. Nonempty predictions without `class_id` are handled as before. ([#3225](https://github.com/roboflow/supervision/pull/3225))

### 0.33.1

- **Changed**: `sv.DetectionDataset.from_yolo` warns when images such as `frame.jpg` and `frame.png` both load annotations from the same nonempty `frame.txt`. The warning names both images and the shared label file. The labels are still loaded for both images. An empty shared label file does not warn, and neither does a label file whose status cannot be read or whose inode is reported as `0`. ([#3124](https://github.com/roboflow/supervision/pull/3124), [#3205](https://github.com/roboflow/supervision/pull/3205))
- **Fixed**: `sv.DetectionDataset.from_coco` now loads a COCO file in which two categories have the same name, giving each category its own class as `sv.DetectionDataset.from_yolo` already does. Loading raised `ValueError: Detections class_id must be a subset of source_to_target_mapping keys` when an annotation used the one listed first, and `sv.get_coco_class_index_mapping` returned a mapping with a class index missing. ([#3123](https://github.com/roboflow/supervision/pull/3123))
- **Fixed**: YOLO dataset exports now write NumPy class names as plain YAML strings that safe loaders can read. The YAML writer also converts supported NumPy scalars and arrays, including zero-dimensional ones, to plain YAML values. A finite `np.longdouble` too large for a `float`, or a nonzero one too small for it, keeps its Python-specific tag rather than being written as infinity or zero. ([#3121](https://github.com/roboflow/supervision/pull/3121), [#3205](https://github.com/roboflow/supervision/pull/3205))
- **Fixed**: `sv.metrics.Precision`, `sv.metrics.Recall` and `sv.metrics.F1Score` now size `float16` and `float32` boxes without `area` metadata from an area computed in float64, as `sv.metrics.MeanAveragePrecision` and `sv.metrics.MeanAverageRecall` already do. `supervision.metrics.utils.object_size.get_bbox_size_category` multiplied the width and height of floating-point boxes in their own dtype, so an area just below 32² or 96² could round up onto the threshold and put the box in the larger size bucket, for example a `float16` box of 32.03125 × 31.96875 pixels, and sufficiently large `float16` areas could overflow to infinity. ([#3125](https://github.com/roboflow/supervision/pull/3125))

### 0.33.0

- **Scheduled removals**: In `0.33.0`, `sv.DetectionDataset` raises `TypeError` for `images` supplied as a `Dict[str, np.ndarray]`. Save the images and pass a list of paths. `sv.ClassificationDataset` still accepts the dict form in `0.33.0`. ([#3154](https://github.com/roboflow/supervision/pull/3154))
- **Masks, overlap and NMS**: Compact COCO masks and memory-bounded overlap support large and fragmented masks.
    - `sv.CompactMask.from_coco_rle()` accepts omitted `xyxy` to keep the canvas and `resize=True` for grids that differ from `image_shape`. Both this resize and `sv.Detections.from_inference(..., compact_masks=True)` resize mismatched COCO RLE in run space with dense-path pixel parity and lower temporary memory for fragmented masks. In `from_inference`, sides above 32768 pixels use dense resizing or, for image-sized RLE, dense decoding before compacting the full frame. Nearest-neighbor downsampling can lose foreground on both paths. For synthetic 20-mask responses, mismatched compact parsing ran 3.1× to 25.3× faster than in `0.32.0`, and image-sized parsing took the same time. `sv.CompactMask.to_coco_rle()` exports crop offsets and matches `pycocotools` counts below `2**31` image pixels. ([#2696](https://github.com/roboflow/supervision/pull/2696), [#3159](https://github.com/roboflow/supervision/pull/3159))
    - `sv.Detections.to_compact_masks()` and `sv.InferenceSlicer(..., compact_masks=True)` encode dense masks within tight foreground bounds, restoring crop pruning in `sv.mask_iou_batch` and reducing compact NMS time and memory on high-resolution scenes. Compact self-IoU and `sv.Detections` boolean and integer indexing also use less temporary memory. ([#3037](https://github.com/roboflow/supervision/pull/3037))
    - Compact-mask NMM uses less temporary memory with a bounded dense union for fragmented, mixed-complexity and shallow wide masks, including full-image crops within budget. The exact foreground interval count lets sparse masks such as a single line in a loose crop stay in run space. ([#3117](https://github.com/roboflow/supervision/pull/3117), [#3159](https://github.com/roboflow/supervision/pull/3159))
    - With NumPy >= `2.0`, `sv.mask_non_max_merge` and `sv.Detections.with_nmm` group dense boolean masks in packed form. The PR author measured 39–45× faster merging for 50–100 masks with identical groups. `sv.mask_iou_batch`, `sv.mask_non_max_suppression`, `sv.mask_soft_non_max_suppression` and `sv.Detections.with_nms` pack boolean masks only when the float matrix product's flattened mask copies and per-pair matrices would exceed `memory_limit`, cutting working memory about 16–32× with identical results. Float products can be faster with multithreaded BLAS and several hundred masks. On NumPy >= `2.0`, boolean masks warn about `memory_limit` only when even the packed estimate exceeds it. ([#2886](https://github.com/roboflow/supervision/pull/2886), [#3159](https://github.com/roboflow/supervision/pull/3159))
    - `sv.mask_iou_batch` and mask NMS/NMM preserve exact union counts in `float32` through `2**24` pixels per mask, including cases above `2**23`, and use `float64` above that limit. ([#3159](https://github.com/roboflow/supervision/pull/3159))
    - `sv.Detections.with_nms`, `sv.Detections.with_soft_nms` and `sv.Detections.with_nmm` accept `overlap_on` as `"box"`, `"mask"` or `sv.OverlapOn`. The default `None` prefers masks, then oriented boxes, then axis-aligned boxes. `"box"` uses oriented boxes if `data["xyxyxyxy"]` is present and carries masks through, with `with_nmm` unioning group masks except for native Inference oriented boxes. `"mask"` raises `ValueError` for nonempty inputs without masks. Empty inputs pass through after validation. All three methods accept string `overlap_metric` values such as `"ios"` for any geometry, and `with_soft_nms` now supports IoU or IoS. Class-aware mask and oriented-box comparisons keep integer `class_id` values above `2**53` distinct. ([#3090](https://github.com/roboflow/supervision/pull/3090), [#3159](https://github.com/roboflow/supervision/pull/3159))
    - Gaussian Soft-NMS in `sv.Detections.with_soft_nms` and `sv.*_soft_non_max_suppression` selects the highest current score at every step, as in Bodla et al. (ICCV 2017). It retains the confidence dtype rules for thresholding and preserves infinite scores when the multiplier underflows. ([#3098](https://github.com/roboflow/supervision/pull/3098))
    - `sv.Detections.with_nmm` accepts flat oriented box corners and preserves their layout after merging. ([#3164](https://github.com/roboflow/supervision/pull/3164))
    - `sv.CompactMask` raises `IndexError` for row index arrays and nested lists with more than one dimension. ([#3164](https://github.com/roboflow/supervision/pull/3164))
    - `sv.CompactMask.from_coco_rle()` raises `ValueError` for fractional or non-finite uncompressed counts and accepts whole-number floats. ([#3164](https://github.com/roboflow/supervision/pull/3164))
- **Datasets**: Datasets support incremental construction, reproducible YOLO ordering and multipart Pascal VOC export.
    - Use `sv.DetectionDataset.empty` and `sv.DetectionDataset.add` to build a dataset image by image. `add` stores the path and an annotation copy, validates class IDs like the constructor and raises `ValueError` on duplicate paths. `as_yolo`, `as_coco` and `as_pascal_voc` require `class_id` on each nonempty annotation. `add` accepts its absence, but export raises `ValueError`, possibly after copying images. ([#2868](https://github.com/roboflow/supervision/pull/2868))
    - `sv.DetectionDataset.from_yolo` and `sv.KeyPointsDataset.from_yolo` sort image paths like `from_pascal_voc`, making `image_paths`, iteration and `split(random_state=...)` independent of filesystem listing order. ([#3081](https://github.com/roboflow/supervision/pull/3081))
    - `DetectionDataset.as_pascal_voc` exports disconnected mask parts as `<polygon>` children of one object with a box spanning the parts. `from_pascal_voc` loads them back as one mask, matching the single-instance behavior of `as_yolo` and `as_labelme`. Parts with fewer than three contour points are omitted when other parts yield polygons. ([#3096](https://github.com/roboflow/supervision/pull/3096))
- **Metrics**: `sv.metrics.MeanAverageRecall`, `sv.metrics.F1Score`, `sv.metrics.Precision` and `sv.metrics.Recall` compute IoU once per image when needed and reuse it across `ANY`, `SMALL`, `MEDIUM` and `LARGE`. Matching reuses sorted candidates across IoU thresholds, and mean average recall matches across `max_detections` cutoffs in one pass per class. Mean average recall uses more memory because it retains each bucket's per-prediction matches. With `MetricTarget.ORIENTED_BOUNDING_BOXES`, it counts targets with area metadata but no corners as misses, including images with multiple such targets. ([#3040](https://github.com/roboflow/supervision/pull/3040))

### 0.32.3

- **Metrics**: Precision, Recall and F1Score now honor COCO ignore regions.
    - `sv.metrics.Precision`, `sv.metrics.Recall` and `sv.metrics.F1Score` now recognize the COCO ignore flags that `sv.metrics.MeanAveragePrecision` and `sv.metrics.MeanAverageRecall` already honor: targets with `data["iscrowd"]` set, as `sv.DetectionDataset.from_coco` loads them, or with `data["ignore"]` set. They were scored as ordinary objects, so an undetected crowd region counted as a miss and a detection inside one that did not match it counted as a false positive: on 500 COCO val2017 images with YOLO11n, precision@50 was 0.733 instead of the 0.768 that pycocotools' matching gives, and 0.670 instead of 0.838 on the images with crowd regions. A crowd region now absorbs any number of predictions, each overlapping it by the share of its own area inside the region. ([#3071](https://github.com/roboflow/supervision/pull/3071))

### 0.32.2

- **Datasets**: YOLO class ids follow the names `data.yaml` declares, and low-bit grayscale PNG class ids load correctly.
    - `sv.DetectionDataset.from_yolo` and `sv.KeyPointsDataset.from_yolo` map each label's class id to the name `data.yaml` declares for it when `names` is a dict whose keys start above `0` or skip values, such as `{1: cat, 2: dog}`. Label ids were used as list indices, so labels loaded under the wrong class, or the load failed with an out-of-range `ValueError`. Loaded class ids index `classes`; annotation-only and YAML-only exports retain the source IDs, while exports writing both use normalized IDs. Undeclared label IDs, a class id repeated in `names` (including an exact repeat that PyYAML would collapse, or one inherited through a YAML merge key) and a `names` key declared twice raise `ValueError`. Exporting only annotations or only `data.yaml` from such a dataset raises `ValueError` when its classes changed after loading, when any source `data.yaml` of a merged dataset was edited since loading, or when merged datasets declare different mappings or two ids with one class name; export both to write normalized IDs. ([#2985](https://github.com/roboflow/supervision/pull/2985), [#3066](https://github.com/roboflow/supervision/pull/3066))
    - Fixed semantic segmentation imports from 2- and 4-bit grayscale PNGs. Class IDs now match the stored PNG samples instead of Pillow's 8-bit display intensities, so low-bit class IDs retain their names. ([#2999](https://github.com/roboflow/supervision/pull/2999))

### 0.32.1

- **Metrics**: the normalized confusion matrix and empty-target mAR scores are corrected, and plots keep small shares and label undefined scores.
    - `sv.ConfusionMatrix.plot(normalize=True)` now divides each row by its sum, so each ground-truth row shows how that class's targets were predicted and the diagonal is per-class recall, as in `sklearn.metrics.confusion_matrix(normalize="true")`. It used to divide by column sums, which did not match the `True` / `Predicted` axis labels: with 10 cats all found and 5 of 10 dogs predicted as cat, the plot showed cat -> cat 0.67 and dog -> dog 1.00 instead of 1.00 and 0.50. Normalized plots now show different numbers. ([#2954](https://github.com/roboflow/supervision/pull/2954))
    - `sv.metrics.MeanAverageRecall` now returns `-1` scores when there are no targets to recall, for the whole run or for an empty small, medium or large size bucket, as `sv.metrics.MeanAveragePrecision` and `pycocotools` AR do. It returned `0.0`, so a size bucket without objects looked like a model that found none of them. Code that aggregates mAR scores across runs or size buckets should skip negative values, as with mAP. Recall and comparison plots label undefined values `N/A`. ([#2965](https://github.com/roboflow/supervision/pull/2965))
    - `sv.ConfusionMatrix.plot(normalize=True)` now colors every non-zero share in the heatmap. Shares below 0.005 were masked, so a row whose counts were spread over 200 or more cells, such as many single misclassifications, plotted as empty. Shares too small to print now stay colored without a text label. ([#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.metrics.MeanAveragePrecisionResult.plot`, `sv.metrics.KeyPointMeanAveragePrecisionResult.plot` and `sv.metrics.plot_aggregate_metric_results` now label an undefined `-1` mAP score `N/A` inside the plot, as mAR plots do, instead of a `-1.00` label drawn below the score axis. ([#3058](https://github.com/roboflow/supervision/pull/3058))
- **Datasets**: splits keep every train item and label files with a UTF-8 byte order mark load.
    - `sv.DetectionDataset.split`, `sv.ClassificationDataset.split` and `sv.KeyPointsDataset.split` now keep the training image that floating-point rounding dropped when `split_ratio` times the number of images is a whole number. For example, 90 images at `split_ratio=0.7` gave 62 train and 28 test images instead of 63 and 27. The split uses the larger of the previous floating-point result and the exact product of the evaluated ratio's decimal representation. A low-precision NumPy `split_ratio` such as `np.float16(0.5)` is multiplied as its decimal value, so it no longer overcounts, for example 2,048 training images for 4,095, or raises `OverflowError` for 70,000 images. ([#2969](https://github.com/roboflow/supervision/pull/2969), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.DetectionDataset.from_yolo`, `from_coco` and the other dataset loaders now read label and annotation files that start with a UTF-8 byte order mark, as written by some Windows editors. A YOLO label file with one failed with `Invalid YOLO annotation file`, and a JSON file failed with `Unexpected UTF-8 BOM`. `read_txt_file` and `save_text_file` now use UTF-8 on every platform, like the JSON and YAML readers. ([#2959](https://github.com/roboflow/supervision/pull/2959))

### 0.32.0

- **Datasets**: COCO polygons can be rasterized with `pycocotools`, YOLO segmentation loads as compact masks, and `sv.Detections.remap_classes` aligns predictions with a class list.
    - `sv.DetectionDataset.from_coco` accepts `mask_rasterizer="pycocotools"` to load COCO polygons with the COCO reference rasterization, which matches the masks COCO evaluation builds. Install `supervision[coco]` for this mode. Omitting `mask_rasterizer` keeps the current fill (`"supervision"`), but relying on that default for a file with polygon segmentation is deprecated in `0.32.0` and emits a `SupervisionWarnings` warning, because the default changes to `"pycocotools"` no earlier than `0.35.0`. ([#2714](https://github.com/roboflow/supervision/pull/2714), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.DetectionDataset.from_yolo(..., compact_masks=True)` now keeps segmentation masks as `sv.CompactMask`, encoding one polygon at a time instead of retaining full-frame dense mask stacks for every image. Rounded polygon bounds preserve the dense loader's pixels, including at image borders. The default remains dense, and `force_masks=True` can also produce compact box masks. ([#2834](https://github.com/roboflow/supervision/pull/2834))
    - Added `sv.Detections.remap_classes` to line model predictions up with a dataset's class list. It optionally renames classes with `class_name_mapping`, drops detections whose name is not in `classes`, and rewrites `class_id` to the index of each name in `classes`. Duplicate names in `classes` and mapping targets missing from `classes` raise an error instead of silently dropping or misassigning detections. ([#1846](https://github.com/roboflow/supervision/pull/1846))
- `load_coco_annotations` imported from `supervision.dataset.core` and `get_detection_size_category` imported from `supervision.metrics.mean_average_recall` are deprecated in `0.32.0` and will be removed in `0.35.0`. Both modules exposed these as a side effect of using them, so the names now warn when called; import them from `supervision.dataset.formats.coco` and `supervision.metrics.utils.object_size`. ([#3021](https://github.com/roboflow/supervision/pull/3021))

### 0.31.7

- **Metrics**: `sv.metrics.MeanAveragePrecision` agrees with `pycocotools` on size buckets and crowd targets.
    - `sv.metrics.MeanAveragePrecision` now puts objects in the small, medium and large buckets that `pycocotools` gives them. A prediction's `data["area"]` replaced its box or mask area, but `pycocotools` calculates the area of every result again. So a medium false positive with `area=300` was counted as small, and small mAP of a perfect small prediction dropped from 1.0 to 0.5. Target `data["area"]` was rounded to float32, so an area such as `9216.0004` became `9216.0` and the target was scored as both medium and large. ([#2939](https://github.com/roboflow/supervision/pull/2939))
    - `sv.metrics.MeanAveragePrecision` with `MetricTarget.ORIENTED_BOUNDING_BOXES` now uses the COCO crowd IoU for targets with `data["iscrowd"]` set: the intersection over the prediction area, as for boxes and masks. It used the standard IoU, so a prediction inside a crowd region was a false positive instead of being ignored. Positive detection areas are used without an added epsilon, preserving exact threshold matches and small boxes. In one axis-aligned scene, oriented-box mAP@50 now matches box mAP at 1.0; it was 0.333. ([#2941](https://github.com/roboflow/supervision/pull/2941))
- **Dataset exports**: empty-mask area handling and mask-hole seam recovery are improved.
    - `DetectionDataset.as_coco` uses bounding-box area for empty mask placeholders when no finite stored area is available and no segmentation is exported. ([#2942](https://github.com/roboflow/supervision/pull/2942))
    - `DetectionDataset.as_yolo` and `DetectionDataset.as_pascal_voc` now retry a failed mask-hole seam search with traced contours when simplification removes usable vertices. The affected component is written unsimplified if the retry succeeds; the export still raises if no seam is found. `as_coco` also tries this for `iscrowd=0` annotations, but COCO polygon rasterization can still alter mask pixels or fill parts of a hole; use RLE (`iscrowd=1`) for an exact mask. ([#2933](https://github.com/roboflow/supervision/pull/2933))

### 0.31.5

- **Datasets and exports**: COCO and mask exports keep geometry intact.
    - COCO export now computes box widths, heights and areas using Python scalars. Without a mask or finite stored area, a `300×300` box stored in `float16` or `int16` now exports an area of `90000` instead of infinity or `24464`; large integer coordinate origins retain their precision. ([#2867](https://github.com/roboflow/supervision/pull/2867))
    - `sv.DetectionDataset.as_coco` and `detections_to_coco_annotations` now keep the holes of masks written as polygons with `iscrowd=0`, which `from_coco` sets on non-crowd annotations. Holes are joined to their outline along zero-width seams, as in the YOLO, Pascal VOC and LabelMe exports, instead of being written as extra polygon parts that readers fill in. A mask whose holes cannot be joined warns and keeps the old parts. ([#2879](https://github.com/roboflow/supervision/pull/2879))
    - Hole bridging in `as_yolo`, `as_pascal_voc` and `as_labelme` now retries top-down when the contour order fails, so those exports no longer raise `ValueError` on valid masks where an enclosed hole is listed before the hole around it. ([#2879](https://github.com/roboflow/supervision/pull/2879))

### 0.31.4

- **Datasets**: merging and exporting handle class IDs correctly.
    - `sv.DetectionDataset.merge` now preserves annotations without class IDs while remapping labeled annotations, instead of raising `ValueError`. ([#2858](https://github.com/roboflow/supervision/pull/2858))
    - `detections_to_createml_annotations` and `detections_to_pascal_voc` now raise `ValueError` for a `class_id` outside `classes`, as `detections_to_labelme_shapes` does. A negative id was silently exported under the last class name, and an id past the end raised `IndexError`. (#2859)
- `sv.metrics.MeanAverageRecall` now counts an object whose area is exactly `32²` or `96²` in both neighbouring size buckets, using the inclusive COCO ranges that pycocotools and `sv.metrics.MeanAveragePrecision` use. It landed in only one bucket, so mAR and mAP disagreed on the small, medium and large results for such objects. (#2848)

### 0.31.3

- `sv.metrics.MeanAverageRecall.compute()` now preserves shared scalar metadata when filtering targets by object size, instead of raising `IndexError`. ([#2791](https://github.com/roboflow/supervision/pull/2791))

### 0.31.2

- **Breaking**: Pascal VOC export and import follow the VOC devkit box convention.
    - **Breaking**: `sv.DetectionDataset.as_pascal_voc` and `sv.DetectionDataset.from_pascal_voc` now follow the Pascal VOC devkit's 1-based, inclusive `<bndbox>` indices, offsetting only `xmin` and `ymin` by one. The box `[10, 20, 40, 60]` is written as `11 21 40 60` instead of `11 21 41 61`, the encoding Detectron2 and other devkit readers expect, and reads back unchanged. Exported corners are also rounded to the nearest pixel instead of truncated, so the YOLO box `[0, 0, 37, 29]`, which `from_yolo` loads with float noise, is written as `1 1 37 29` instead of `0 0 38 29`. Box-only VOC objects written by earlier versions of supervision now load one pixel larger on the right and bottom edges; objects exported from masks, which carry a `<polygon>`, already used the devkit maxima, so their files need no change and their masks load unchanged, while their boxes now end one pixel further right and down. ([#2748](https://github.com/roboflow/supervision/pull/2748))
    - Pascal VOC export and import now follow the VOC devkit convention for box extents: only `xmin` and `ymin` are shifted by 1 on export, and only they are shifted back on import. Boxes written by `sv.DetectionDataset.as_pascal_voc` no longer read one pixel wider and taller in devkit-based readers such as Detectron2, and devkit-encoded files no longer load one pixel smaller in `supervision`. Box-only annotations written by earlier `supervision` versions carry the old +1 in `xmax` and `ymax`, so those maximum corners now load one pixel larger than before. ([#2780](https://github.com/roboflow/supervision/pull/2780))

### 0.31.1

- **`MeanAverageRecall` and COCO**: recall evaluation follows `pycocotools` more closely.
    - `sv.metrics.MeanAverageRecall` now leaves COCO ignore regions out of recall: targets with `data["iscrowd"]` set, as `sv.DetectionDataset.from_coco` loads them, or with `data["ignore"]` set, the same rule `MeanAveragePrecision` applies. They were counted as missed objects, so mAR on COCO data with crowd annotations was lower than `pycocotools` AR: one target, one crowd target and a perfect prediction scored `mAR_at_100` 0.5 instead of 1.0. A class whose only targets are crowd regions no longer counts as zero recall. ([#2750](https://github.com/roboflow/supervision/pull/2750))
    - `sv.metrics.MeanAverageRecall` now matches predictions in descending confidence order, as COCO does, instead of choosing globally highest-IoU pairs first. When a high-confidence prediction overlaps two targets and a lower-confidence prediction overlaps only the first, the lower-confidence prediction no longer takes that target first. ([#2750](https://github.com/roboflow/supervision/pull/2750))
    - `sv.metrics.MeanAverageRecall` now follows COCO's last-target tie rule when multiple eligible targets have the same IoU. This preserves confidence-ordered matching and the crowd/ignore handling added in #2750. ([#2758](https://github.com/roboflow/supervision/pull/2758))
    - `sv.metrics.MeanAverageRecall`, `Precision`, `Recall` and `F1Score` with `metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES` now count a prediction whose IoU is exactly 0.55, 0.6, 0.8 or 0.85 as a match at that threshold, as they do for boxes and masks. The oriented-box IoU was float64 while the thresholds are float32, which rounds those four values up. ([#2752](https://github.com/roboflow/supervision/pull/2752))
- COCO loading now derives a segmented annotation's missing `area` from its decoded mask. Missing areas previously became `NaN`, causing `MeanAveragePrecision` to exclude those targets from every size bucket and return `-1` even for perfect predictions. Explicit areas and box-only annotations retain their existing behavior. ([#2763](https://github.com/roboflow/supervision/pull/2763))

### 0.31.0

- Performance: `sv.metrics.MeanAveragePrecision` and `sv.metrics.KeyPointMeanAveragePrecision` now run COCO greedy matching with NumPy over all IoU thresholds and targets at once, instead of a Python loop over every threshold, prediction and target. Dense scenes evaluate much faster: one image with 1000 predictions and 1000 targets at `max_detection_thresholds=(1, 10, 1000)` drops from 35.9 s to 0.5 s. No output changes. ([#2733](https://github.com/roboflow/supervision/pull/2733))
- Oriented-box `MeanAveragePrecision` now preserves corner precision and computes polygon areas relative to a local origin. Boxes at large coordinates no longer collapse during matching or enter the wrong object-size bucket through cancellation in the area calculation. ([#2717](https://github.com/roboflow/supervision/pull/2717))
- **Added**: keyword-only `max_detection_thresholds` to `MeanAveragePrecision` for dense-scene evaluation. The COCO default `(1, 10, 100)` is unchanged; custom limits are recorded in results, text summaries, plot titles and DataFrame attributes. ([#2716](https://github.com/roboflow/supervision/pull/2716))
- `DetectionDataset.as_yolo`, `as_pascal_voc` and `as_labelme` now export a mask with holes as one instance instead of one extra same-class instance per hole. Each hole contour was written as a separate polygon, so a 50×50 square with a 20×20 hole (2100 pixels) reloaded as two instances of 2500 and 480 pixels, and the outer polygon had lost the hole. Each hole is now joined to its outer contour, or to a hole already joined, by a zero-width straight seam that stays on foreground pixels, so the mask reloads as one instance of 2100 pixels. Disconnected components, including an island inside a hole, are still separate polygons, and masks without holes export exactly as before. `sv.mask_to_polygons` is unchanged, `approximate_mask_with_polygons` gains an opt-in `bridge_holes` parameter that defaults to `False`; if no foreground-contained seam can be found, it raises `ValueError` instead of changing mask pixels, and COCO export is unaffected. ([#2703](https://github.com/roboflow/supervision/pull/2703))
- `sv.metrics.MeanAverageRecall` now applies the `mAR @ K` detection limit to each class in each image instead of to each image as a whole, matching the `maxDets` limit of COCO evaluation (`pycocotools`), where `COCOeval.evaluateImg` keeps the top `maxDet` detections of one category in one image. With more than one class, the image-wide limit dropped detections that COCO keeps, so `mAR_at_1`, `mAR_at_10` and `mAR_at_100` came out lower than the COCO `AR@1`, `AR@10` and `AR@100`: one image with two classes and one perfect prediction each scored `mAR_at_1 = 0.5` against `1.0` in `pycocotools`. The fix ranks each prediction within its own class and image before applying the limit, and the same ranking feeds the small, medium and large object results and `recall_per_class`. Stable sorting can also change results for a single class when tied confidences cross a K cutoff. The detection-limit scope follows COCO's per-class `maxDets`, but the shared highest-IoU matcher can still produce different mAR values. ([#2701](https://github.com/roboflow/supervision/pull/2701))
- `sv.metrics.MeanAveragePrecision` now scores perfect predictions as exactly `1.0`. The precision `tp / (tp + fp)` was guarded against division by zero with the float32 epsilon (about `1.2e-7`) where `pycocotools` uses `np.spacing(1)` (about `2.2e-16`), so a precision of 1.0 came out as 0.99999988: one box predicted perfectly gave mAP@50:95 `0.9999998807907104` instead of `1.0`. The guard is now `np.spacing(1)` as in `pycocotools`. Other scores move up by less than `1.2e-7`. ([#2687](https://github.com/roboflow/supervision/pull/2687))
- `sv.ConfusionMatrix` now supports `MetricTarget.MASKS`, scoring instance segmentation on predicted shapes rather than bounding boxes. `from_detections` and `benchmark` accept `metric_target=MetricTarget.MASKS` and match predictions to targets by mask IoU, computed with `mask_iou_batch` on dense `(N, H, W)` arrays or `CompactMask`. It was the only metric that raised `MetricTarget.MASKS is not currently supported`. Two instances that share a box but not a shape are no longer matched, and the validation grids written by `benchmark(save_directory_path=...)` fill each mask to show the geometry the outcome was decided on. A non-empty `Detections` without `mask`, or predictions and targets with different mask resolutions, raise `ValueError`; `Detections.empty()` needs no masks. `from_tensors`, `evaluate_detection_batch` and `detections_to_tensor` keep rejecting masks, which have no tensor row layout, and now point at `from_detections`. `from_detections` also raises when `predictions` and `targets` differ in length instead of silently scoring the shorter list. ([#2612](https://github.com/roboflow/supervision/pull/2612))
- **Metric results**: a shared base class for metric results, with helpers to compare models.
    - Added `MetricResult` abstract base class as a common parent for all metric result dataclasses, with `to_pandas()`, `plot()`, and `_get_plot_details()` abstract methods ([#2498](https://github.com/roboflow/supervision/pull/2498)).
    - Added `aggregate_metric_results()` to combine multiple metric results into a single `pd.DataFrame` for model comparison ([#2498](https://github.com/roboflow/supervision/pull/2498)).
    - Added `plot_aggregate_metric_results()` to visualize multiple metric results on a single grouped bar chart ([#2498](https://github.com/roboflow/supervision/pull/2498)).

### 0.30.9

- The NumPy `cv2.approxPolyDP` fallback (used by `sv.approximate_polygon` and YOLO/COCO polygon export) now measures distance to the finite segment, as OpenCV 4.13+ does (older OpenCV keeps the infinite-line behaviour, so results differ by backend). Vertices beyond a segment endpoint near the infinite line through it are no longer dropped when their true distance exceeds `epsilon`. It also compares in OpenCV's division-free scaled form, so exact ties and `epsilon` boundaries resolve as in OpenCV. An open contour whose last point repeats its first takes a single seed pass as in OpenCV, and a `NaN`, infinite, or `1e30`-and-larger `epsilon` raises `ValueError` instead of hanging or overflowing. (#2673)
- `sv.DetectionDataset.from_coco`, `from_pascal_voc` and `from_createml` no longer build a box with `x_min` past `x_max`, completing the fix [#2663](https://github.com/roboflow/supervision/pull/2663) started for `from_yolo`. `coco` and `createml` name an extent, so a negative width or height is now rejected; `pascal_voc` names two corners, so a reversed pair is now ordered, as the LabelMe loader does. The three exporters measured the extent from raw corner values, so a reversed `Detections` was written as a file the loader refuses; each now orders the corners first and the COCO exporter writes the ordered origin. The exported box is the same rectangle; normal boxes are unchanged. ([#2683](https://github.com/roboflow/supervision/pull/2683))

### 0.30.8

- `sv.DetectionDataset.from_yolo` now raises a `ValueError` naming the malformed annotation line. A line with fewer than five tokens gave a class id but no box and failed with `operands could not be broadcast together with shapes (0,) (4,)`, or, when the file also held valid rows, a `class_id` shape error blaming the wrong column. With `is_obb=True`, a line that was not nine tokens failed with an array shape or length error. A non-numeric token is reported with the token and file name. ([#2665](https://github.com/roboflow/supervision/pull/2665))
- `sv.DetectionDataset.from_yolo` now rejects a label with a negative width or height, which built a box with `x_min` past `x_max`: `box_iou_batch` scored two boxes covering the identical region at `0.0`, `with_nms` stopped suppressing, and `Detections.area` went negative when only one extent was negative. The error names the annotation file. `sv.DetectionDataset.as_yolo` now orders the corners of a reversed `Detections` box before measuring width and height, so it no longer exports a file the loader refuses; the box describes the same rectangle and normal boxes are unchanged. ([#2663](https://github.com/roboflow/supervision/pull/2663))
- `sv.metrics.MeanAveragePrecision(class_agnostic=True)` now treats detections without class IDs as the same class as labeled detections. A perfect match scored zero mAP when only one side supplied class IDs, such as SAM proposals against labeled ground truth. Unsigned class ID arrays no longer raise `OverflowError` with `class_agnostic=True` on NumPy 2. Class-aware scoring and the input detections are unchanged. ([#2650](https://github.com/roboflow/supervision/pull/2650))

### 0.30.7

- `sv.DetectionDataset.as_labelme`, `as_yolo`, and `as_pascal_voc` now export annotations for in-memory grayscale images shaped `(height, width)` without failing on a missing channel dimension. Image dimensions and annotation coordinates are preserved, Pascal VOC records depth `1`, and the source pixels are unchanged. ([#2641](https://github.com/roboflow/supervision/pull/2641))
- `sv.metrics.MeanAveragePrecision` now matches `pycocotools` when a class's recall lands exactly on one of the 101 recall thresholds, which happens whenever a class's ground-truth count shares a factor with 100 (10, 20, 50, 100, ...). The evaluator ports `COCOeval` but computed the recall thresholds and the recall `tp / n` in float32, where `pycocotools` uses float64. Float32 rounds some thresholds, such as 0.7, to the other side of the float64 recall, so precision was sampled one detection earlier than in `pycocotools` and mAP came out higher: 10 targets found as seven hits, ten false positives and an eighth hit scored mAP@50 0.7470 instead of 0.7415, and random classes of 100 targets differed in 29 of 30 trials, by up to 0.007 mAP@50. The IoU and recall thresholds, the IoUs and the recall are now float64, as in `pycocotools`; box and mask IoUs (the latter now divided from pixel counts in float64) moved with the thresholds so an IoU equal to a threshold still matches at it. Scores whose recall never lands on a threshold are unchanged. (#2638)
- `sv.DetectionDataset.as_yolo`, `as_pascal_voc`, `as_coco`, `as_createml` and `as_labelme` can now export into the folder the dataset's images were loaded from. The image copy step called `shutil.copyfile` onto the file itself and failed with `shutil.SameFileError` before any annotation was written, so a dataset could not be re-saved in place, for example a COCO dataset whose images and `_annotations.coco.json` share one folder, as in the `from_coco` example. An image that is already at its destination is now left where it is and the annotations are written, as `sv.ClassificationDataset.as_folder_structure` already does. Exports into another folder, and images held in memory, are unchanged. (#2637)
- `sv.DetectionDataset.as_labelme` now gives disconnected components of one mask a shared group ID. `sv.DetectionDataset.from_labelme` combines shapes with the same label and non-null group ID, including `0`, into one detection with a union mask and enclosing box. Ungrouped shapes and distinct labels or groups remain separate, preserving instance membership through a LabelMe round trip. ([#2640](https://github.com/roboflow/supervision/pull/2640))

### 0.30.6

- `sv.DetectionDataset.as_yolo` and `.as_pascal_voc` now write a detection whose mask is empty or has no valid contour as its bounding box instead of silently omitting it. `from_coco` gives an all-zero mask to any annotation missing `segmentation` when a sibling has one, and to all annotations when `force_masks=True`, so a mixed polygon/box COCO dataset lost its box-only objects on export and a box-only dataset loaded with `force_masks=True` wrote empty label files. `as_labelme` already fell back to the box. Masks with valid contours remain polygons unless `min_image_area_percentage`/`max_image_area_percentage` filters them out; area-filtered contours remain omitted. ([#2631](https://github.com/roboflow/supervision/pull/2631))
- `sv.DetectionDataset.from_yolo` now loads segmentation labels saved by Ultralytics with a trailing confidence or tracker id, instead of raising `ValueError` when the extra value is reshaped as a polygon coordinate. The extra value is ignored, as for box labels; polygon geometry and masks are unchanged. Coordinate-count parity is the only signal separating a trailing value from a coordinate, so a malformed odd-length polygon row with no extra field now loses its last value instead of raising. ([#2626](https://github.com/roboflow/supervision/pull/2626))
- `sv.DetectionDataset.from_yolo` now loads label rows carrying a trailing confidence or tracker id (e.g. `1 0.5 0.5 0.2 0.4 0.87`), instead of raising `ValueError: cannot reshape array of size 5 into shape (2)`. Ultralytics `save_txt` writes this sixth column with `save_conf=True` or tracking enabled. The extra token is ignored; box, segmentation, and OBB lines are otherwise unchanged. (#2619)
- `sv.DetectionDataset.split`, `sv.ClassificationDataset.split`, and the `train_test_split` helper now raise `ValueError` for a ratio outside `[0, 1]`, including `NaN`/`±inf`. The ratio was never validated, so a finite out-of-range value looked like a successful split: for 10 images, `split_ratio=-0.2` returned 8/2 via negative slicing, and `1.2` — or an accidental percentage like `80` — returned 10/0 with no held-out data and no error. The check now runs before any shuffling, so an invalid ratio is rejected on an empty dataset too. `0` and `1` keep their existing meanings. ([#2611](https://github.com/roboflow/supervision/pull/2611))

### 0.30.5

- `sv.metrics.MeanAverageRecall` now scores mAR@K from each image's K most confident predictions alone, instead of matching every prediction first and only then keeping the top K — the matcher pairs by highest IoU, not confidence, so a prediction ranked below K could steal a target from one ranked within it. One target with a top prediction at IoU `0.71` scored mAR@1 `0.5` alone but `0.0` once a second, lower-ranked prediction at IoU `1.0` was added; mAR@1/mAR@10 now equal the recall of each image's own top-1/top-10 predictions, as documented. (#2604)

### 0.30.4

- `sv.DetectionDataset.from_coco` now rounds polygon vertices to the nearest pixel before rasterising masks, instead of truncating them to `int32`, as `from_yolo`/`from_labelme`/`from_pascal_voc` already do. Truncation shifted every mask up and to the left by up to a pixel — a polygon with corners at `2.6`/`7.6` covered pixels 2 to 7 from COCO but 3 to 8 from LabelMe, an IoU of 0.53 between the two masks. A non-finite vertex now raises `ValueError` naming the annotation id; integer vertices and RLE masks load as before. (#2587)
- `sv.DetectionDataset.from_coco`/`from_labelme`/`from_createml`/`from_yolo` now read JSON/YAML as UTF-8, and `as_pascal_voc` writes XML as UTF-8, instead of the platform default (cp1252 on Windows). A COCO category or YOLO `data.yaml` name outside ASCII broke on Windows: `café` loaded as `cafÃ©`, `고양이` failed with `UnicodeDecodeError`, and `as_pascal_voc` either failed with `UnicodeEncodeError` or wrote a file `from_pascal_voc` rejected with `ParseError: not well-formed (invalid token)` — Linux/macOS, already UTF-8 by default, are unaffected. (#2585)
- `sv.ClassificationDataset.as_folder_structure` now copies source image files unchanged instead of round-tripping them through `cv2.imread`/`cv2.imwrite`, which dropped alpha channels, downcast 16-bit PNGs to 8-bit, and recompressed JPEGs on every export — matching `sv.DetectionDataset`'s exports (`as_yolo`/`as_pascal_voc`/`as_coco`), which already copied — exporting into the folder the dataset was loaded from previously rewrote its own images the same lossy way. Images held in memory are still encoded with `cv2.imwrite`. (#2584)
- `sv.DetectionDataset.from_labelme` now finds images for LabelMe files saved on Windows when loading on Linux or macOS. `imagePath` is written with `\`, but the loader took only `Path(...).name`, which doesn't split on `\` on POSIX — the whole value became the filename and reading failed with `ValueError: Could not read image from path`. The filename is now taken with either separator on every system, as LabelMe itself does when reading its own files; forward-slash paths, and every file on Windows, are unchanged. (#2581)
- `sv.DetectionDataset.from_yolo` now loads label files whose class ids are written as decimals (e.g. `1.0 0.5 0.5 0.2 0.4`), which previously aborted the whole load with `ValueError: invalid literal for int()` — `np.savetxt` writes floats by default and Ultralytics tolerates them. Whole numbers load in any notation now; fractional, non-finite, or non-numeric ids still raise, naming the offending id. (#2580)
- `sv.DetectionDataset.from_yolo`/`as_coco` now size EXIF-oriented images the way `cv2.imread` loads them (swapping width/height for orientations 5 to 8), instead of reading the un-rotated file-header size via Pillow — quarter-turned photos previously scaled boxes/polygons by the swapped dimensions and produced mismatched mask shapes. The OpenCV-free fallback backend's `imread`/`imdecode` now apply EXIF orientation too, matching OpenCV's behavior for every read except `IMREAD_UNCHANGED` — previously the same file loaded with a different shape depending on whether `opencv-python` was installed. (#2577)
- `sv.DetectionDataset.from_pascal_voc` no longer fails on annotations with decimal coordinates (e.g. `<xmin>48.5</xmin>`), which aborted the whole load with `ValueError: invalid literal for int()` — Datumaro, which CVAT uses for its exports, writes VOC this way. Box coordinates are now read as floats and keep their precision; polygon vertices are rounded after the 1-index offset, as the YOLO and LabelMe loaders already do; non-finite values are still rejected. (#2568)
- `sv.DetectionDataset.from_pascal_voc` no longer skips `.bmp`, `.tif`, `.tiff`, and `.webp` images without a warning — the loader only listed `.jpg`/`.jpeg`/`.png`, even though `from_yolo`/`from_folder_structure` load those formats and `as_pascal_voc` writes annotations for them, so a dataset exported to Pascal VOC and read back came back smaller than it went out. It now accepts the same extensions as `sv.ClassificationDataset.from_folder_structure`. (#2569)

### 0.30.3

- `sv.ClassificationDataset.as_folder_structure` now rejects images that would overwrite the same class-relative filename before writing any files. Identical basenames in different class directories remain supported ([#2551](https://github.com/roboflow/supervision/pull/2551)).

### 0.30.0

- `CompactMask.from_coco_rle` — efficient COCO RLE ingestion into crop-scoped compact mask format without materializing dense `(N, H, W)` arrays ([#2367](https://github.com/roboflow/supervision/pull/2367))
- `sv.ConfusionMatrix.benchmark(save_directory_path=...)` — optionally export an adaptive TP/FP/FN validation mosaic for each evaluated image ([#2271](https://github.com/roboflow/supervision/pull/2271)).
- **Added**: [`DetectionDataset.from_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_labelme) and [`DetectionDataset.as_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_labelme) for loading and exporting [LabelMe](https://github.com/wkentaro/labelme) per-image JSON annotations, following the existing COCO/YOLO/VOC convention. `rectangle` shapes load as boxes and `polygon` shapes as masks; unsupported shape types are skipped with a warning. The mask round-trip is a polygon approximation, not bit-exact. ([#2299](https://github.com/roboflow/supervision/pull/2299))
- **Added**: [`DetectionDataset.from_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_createml) and [`DetectionDataset.as_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_createml) add load and export support for the CreateML object-detection JSON format, alongside the existing COCO, YOLO, and Pascal VOC formats. ([#2284](https://github.com/roboflow/supervision/pull/2284))
- `DetectionDataset` and `ClassificationDataset` equality now compare the ordered `classes` lists directly instead of treating class labels as an unordered set. This keeps equality aligned with `class_id` indexing semantics, where class position is part of the dataset contract ([#2388](https://github.com/roboflow/supervision/pull/2388), [#2408](https://github.com/roboflow/supervision/pull/2408)).
- **Fixed**: `sv.Recall` now tracks classes that appear only in predictions, matching `sv.Precision` and `sv.F1Score` after [#2331](https://github.com/roboflow/supervision/pull/2331) and matching sklearn, which infers labels from the union of `y_true` and `y_pred`. `matched_classes` and `recall_per_class` are now aligned across the three metrics, including for samples that have predictions but no targets (background images), so per-class results can be compared row for row. `matched_classes` and `recall_per_class` gain a row for each prediction-only class under every averaging method; only the scalar `MACRO` recall changes value, since such a class now contributes `0.0`, while the scalar `MICRO` and `WEIGHTED` aggregates are unaffected. Users relying on previous scores should re-evaluate after upgrading; no API change is required. ([#2467](https://github.com/roboflow/supervision/issues/2467) via [#2468](https://github.com/roboflow/supervision/pull/2468))
- `DetectionDataset.from_pascal_voc` no longer raises `ValueError` on background images. An annotation file with no `object` elements produced an empty `class_id` array of dtype `float64`, which failed `DetectionDataset` validation, so any Pascal VOC dataset containing an unannotated image could not be loaded ([#2463](https://github.com/roboflow/supervision/pull/2463)).
- `DetectionDataset.from_pascal_voc` with `force_masks=True` no longer raises `ValueError` on background images. An annotation file with no `object` elements produced an empty mask of shape `(0,)` instead of the required `(0, H, W)`, which failed `Detections` validation ([#2469](https://github.com/roboflow/supervision/pull/2469)).
- `save_coco_annotations` (and therefore `DetectionDataset.as_coco`) now reads image sizes from file headers via lazy PIL instead of cv2-decoding every image, so labels-only COCO exports no longer decode any pixel data ([#2442](https://github.com/roboflow/supervision/pull/2442)).
- **Fixed**: `sv.F1Score` no longer emits a spurious `RuntimeWarning` when true positives, false positives, and false negatives are all zero (denominator 0); the score remains `0.0`. ([#2437](https://github.com/roboflow/supervision/pull/2437))
- **Fixed**: size-bucketed `sv.Precision` and `sv.F1Score` no longer count out-of-bucket detections as false positives. `sv.Recall` now matches only targets in the requested bucket, and all three metrics prioritize in-bucket targets during matching, matching COCO evaluation and `sv.MeanAveragePrecision`. A pixel-perfect detector now scores 1.0 in every bucket. ([#2427](https://github.com/roboflow/supervision/issues/2427) via [#2428](https://github.com/roboflow/supervision/pull/2428))
- Legacy COCO prediction loading in `sv.EvaluationDataset.load_predictions` now raises `ValueError` for image ids absent from the ground-truth COCO set instead of relying on a bare `assert`, so the check is no longer silently skipped under `python -O`.
- **Fixed**: COCO and CreateML dataset loaders now canonicalize resolved image paths and reject duplicate aliases for the same file. ([#2416](https://github.com/roboflow/supervision/pull/2416))
- **Fixed**: `DetectionDataset.as_pascal_voc()` now preflights image and annotation basename collisions before writing, so exports fail fast instead of producing partial output. ([#2416](https://github.com/roboflow/supervision/pull/2416))
- **Fixed**: dataset export edge cases: `DetectionDataset.split()` and `DetectionDataset.merge()` now preserve in-memory image payloads without re-emitting the deprecation warning, and COCO/CreateML exports now reject duplicate image basenames instead of silently collapsing distinct paths into the same output key.
- **Fixed**: metrics scoring edge cases: legacy `sv.MeanAveragePrecision` now uses COCO 101-point AP averaging, `sv.ConfusionMatrix` rejects invalid class ids instead of wrapping them through `int16`/negative indexing, `sv.MeanAveragePrecision` preserves user-provided target `ignore` flags, and `sv.MeanAverageRecallResult.recall_per_class` now exposes per-class recall for each max-detection cutoff ([#2411](https://github.com/roboflow/supervision/pull/2411)).
- **Fixed**: `sv.Precision`, `sv.Recall`, `sv.F1Score`, and `sv.MeanAverageRecall` now score size buckets by filtering targets only while leaving predictions eligible to match bucket targets. This preserves bucket matches that would otherwise be stolen by out-of-bucket filtering and keeps mAR top-K ranking intact. ([#2408](https://github.com/roboflow/supervision/pull/2408))
- **Fixed**: dataset IO/export edge cases now avoid mutating caller-owned `Detections` during `DetectionDataset` construction, reject non-integer and out-of-range class ids with a clear `ValueError`, load COCO annotations that omit optional `iscrowd`/`area` fields, expose `DetectionDataset.from_coco(use_iscrowd=...)` without changing the existing positional `show_progress` argument, export mask pixel area to COCO when no stored area is present, ignore folder-structure root clutter and non-image files inside class folders, and accept PIL-readable YOLO images such as RGBA or palette PNGs.
- `sv.Precision`, `sv.Recall`, and `sv.F1Score` now count predictions as false positives on images with an empty ground-truth set, extending the background-image handling shipped in `0.29.1` ([#2397](https://github.com/roboflow/supervision/pull/2397)).

### 0.29.1

- **Added**: `show_progress: bool = False` parameter to all `sv.DetectionDataset` load and save methods — `from_coco`, `from_yolo`, `from_pascal_voc`, `as_coco`, `as_yolo`, `as_pascal_voc`, and `save_dataset_images`. When `True`, a `tqdm.auto` progress bar is shown (works in terminal and Jupyter). Defaults to `False` for full backward compatibility; no new dependencies. ([#2275](https://github.com/roboflow/supervision/pull/2275))
- **Fixed**: `sv.DetectionDataset.as_pascal_voc` no longer mutates the source `Detections.xyxy` by the 1-index offset on every call. Previously, repeated exports accumulated a `+1` shift in the caller's bounding boxes. ([#2341](https://github.com/roboflow/supervision/pull/2341))
- **Fixed**: `sv.Precision` and `sv.F1Score` now count predictions on background images (empty target set) as false positives, and count predictions of classes absent from ground truth as false positives under `MICRO` and `MACRO` averaging. Previously both edge cases were silently ignored, inflating scores. `WEIGHTED` averaging is unchanged — absent classes retain weight 0, consistent with scikit-learn. Users relying on previous scores should re-evaluate after upgrading; no API change is required. ([#2331](https://github.com/roboflow/supervision/pull/2331))
- **Fixed**: COCO export now preserves all polygon parts for multi-component masks. Previously, only the first polygon was written when a non-crowd mask had disjoint segments; all parts are now included. ([#2322](https://github.com/roboflow/supervision/pull/2322))

### 0.29.0

- **Added**: [`sv.ConfusionMatrix`](https://supervision.roboflow.com/0.29.0/detection/metrics/#supervision.metrics.detection.ConfusionMatrix) now supports `MetricTarget.ORIENTED_BOUNDING_BOXES`, computing IoU via `oriented_box_iou_batch` on `xyxyxyxy` corners. Previously, OBB inputs silently fell back to axis-aligned bounding-box IoU, producing incorrect match scores for rotated detections. ([#2247](https://github.com/roboflow/supervision/pull/2247))
- **Added**: [`sv.DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_yolo) gains an `is_obb` parameter for exporting oriented bounding box annotations in the YOLO OBB format (9-token lines with 4 corner coordinates). ([#2302](https://github.com/roboflow/supervision/pull/2302), [#2289](https://github.com/roboflow/supervision/pull/2289))
- **Fixed**: COCO export now emits 1-indexed `category_id` values as required by the COCO specification. ([#2276](https://github.com/roboflow/supervision/pull/2276))
- **Fixed**: COCO annotation and image IDs are now sequential across train/val/test splits via `starting_image_id` and `starting_annotation_id` parameters. ([#2267](https://github.com/roboflow/supervision/pull/2267))
- **Fixed**: [`sv.DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_yolo) no longer loses OBB rotation when exporting oriented bounding boxes. ([#2289](https://github.com/roboflow/supervision/pull/2289))
- **Fixed**: YOLO dataset loading now sorts class names by numeric keys when `data.yaml` uses integer class IDs. ([#2296](https://github.com/roboflow/supervision/pull/2296))
- **Fixed**: [`sv.DetectionDataset.as_coco()`](https://supervision.roboflow.com/0.29.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) now round-trips polygon and RLE segmentation data. Segmentations loaded from COCO annotations are preserved in `detections.data["coco_raw_segmentation"]` and written back on export, preventing data loss in train/val/test split workflows. ([#2321](https://github.com/roboflow/supervision/pull/2321))

### 0.28.0

- **Changed**: [`sv.MeanAveragePrecisionResult`](https://supervision.roboflow.com/latest/metrics/mean_average_precision/) and related metric arrays (`mAP_scores`, `ap_per_class`, `iou_thresholds`, precision/recall) are now `float32` instead of `float64`. Reduces memory and speeds up computation; numerical results may differ in the last few digits. ([#2169](https://github.com/roboflow/supervision/pull/2169))
- **Fixed**: [`load_coco_annotations`](https://supervision.roboflow.com/latest/datasets/core/) now rejects COCO annotations whose `file_name` escapes the images directory via `../` traversal or absolute paths, preventing path-traversal attacks from malicious annotation files. ([#2218](https://github.com/roboflow/supervision/pull/2218))
- **Fixed**: [`sv.DetectionDataset.as_coco()`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) now preserves `area` and `iscrowd` fields instead of silently dropping them in the round-trip. ([#2185](https://github.com/roboflow/supervision/pull/2185))
- **Fixed**: Precision loss when converting annotations with `force_mask=True` in dataset format converters. ([#1746](https://github.com/roboflow/supervision/pull/1746))
- **Fixed**: [`sv.DetectionDataset`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset) now populates `data["class_name"]` on every loaded annotation, matching what model connectors produce. Downstream code can rely on `class_name` being present whether detections come from a dataset or a model. ([#2156](https://github.com/roboflow/supervision/pull/2156))
- **Fixed**: [`sv.ConfusionMatrix`](https://supervision.roboflow.com/latest/detection/metrics/#supervision.metrics.detection.ConfusionMatrix) `evaluate_detection_batch` now matches predictions to ground truth correctly when multiple detections fall on the same target. Previously, double-counting inflated false-positive and false-negative counts. ([#1853](https://github.com/roboflow/supervision/pull/1853))
- **Fixed**: [`sv.MeanAverageRecall`](https://supervision.roboflow.com/latest/metrics/mean_average_recall/) now computes mAR@K using the top-K detections per image, matching the COCO definition. Previous values were inflated relative to `pycocotools`. ([#2136](https://github.com/roboflow/supervision/pull/2136))
- **Fixed**: COCO export and `force_masks` behaviour are now consistent across dataset formats. Empty polygons no longer raise during `as_coco`, and `force_masks=True` produces masks regardless of source format. ([#1086](https://github.com/roboflow/supervision/pull/1086), [#265](https://github.com/roboflow/supervision/pull/265))

### 0.26.1

- **Fixed**: Error in [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) where the area used for size-specific evaluation (small / medium / large) was always zero unless explicitly provided in `sv.Detections.data`. ([#1894](https://github.com/roboflow/supervision/pull/1894))
- **Fixed**: `ID=0` bug in [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) where objects were getting `0.0` mAP despite perfect IoU matches due to a bug in annotation ID assignment. ([#1895](https://github.com/roboflow/supervision/pull/1895))
- **Fixed**: Issue where [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.1/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) could return negative values when certain object size categories have no data. ([#1898](https://github.com/roboflow/supervision/pull/1898))

### 0.26.0

- **Fixed**: Supervision’s [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.26.0/metrics/mean_average_precision/#supervision.metrics.mean_average_precision.MeanAveragePrecision) is now fully aligned with [pycocotools](https://github.com/ppwwyyxx/cocoapi), the official COCO evaluation tool. This update enabled us to launch a new version of the [Computer Vision Model Leaderboard](https://leaderboard.roboflow.com/). ([#1834](https://github.com/roboflow/supervision/pull/1834))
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

### 0.25.0

- **Added**: [`Mean Average Recall`](https://supervision.roboflow.com/latest/metrics/mean_average_recall/) mAR metric, which returns a recall score, averaged over IoU thresholds, detected object classes, and limits imposed on maximum considered detections. ([#1661](https://github.com/roboflow/supervision/pull/1661))
    ```python
    import supervision as sv
    from supervision.metrics import MeanAverageRecall

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    map_metric = MeanAverageRecall()
    map_result = map_metric.update(predictions, targets).compute()

    map_result.plot()
    ```
- **Added**: [`Precision`](https://supervision.roboflow.com/latest/metrics/precision/) and [`Recall`](https://supervision.roboflow.com/latest/metrics/recall/) metrics, providing a baseline for comparing model outputs to ground truth or another model ([#1609](https://github.com/roboflow/supervision/pull/1609))
    ```python
    import supervision as sv
    from supervision.metrics import Recall

    predictions = sv.Detections(...)
    targets = sv.Detections(...)

    recall_metric = Recall()
    recall_result = recall_metric.update(predictions, targets).compute()

    recall_result.plot()
    ```
- Dataset classes are treated as case-sensitive when merging multiple datasets. ([#1643](https://github.com/roboflow/supervision/pull/1643))
- Expanded [metrics documentation](https://supervision.roboflow.com/0.25.0/metrics/f1_score/) with example plots and printed results ([#1660](https://github.com/roboflow/supervision/pull/1660))
- **Fixed**: a bug where `class_agnostic` setting in `MeanAveragePrecision` would not work. ([#1577](https://github.com/roboflow/supervision/pull/1577)) hacktoberfest

### 0.24.0

- **Added**: [F1 score](https://supervision.roboflow.com/0.24.0/metrics/f1_score/#supervision.metrics.f1_score.F1Score) as a new metric for detection and segmentation. [#1521](https://github.com/roboflow/supervision/pull/1521)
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
- **Fixed**: the COCO 101-point Average Precision algorithm to correctly interpolate precision, avoiding averaged-out intermediate values. [#1500](https://github.com/roboflow/supervision/pull/1500)

### 0.22.0

- **Added**: [`sv.DetectionsDataset`](https://supervision.roboflow.com/0.22.0/datasets/core/#supervision.dataset.core.DetectionDataset) and [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.22.0/datasets/core/#supervision.dataset.core.ClassificationDataset) allowing to load the images into memory only when necessary (lazy loading). ([#1326](https://github.com/roboflow/supervision/pull/1326))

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

### 0.21.0

- **Changed**: [`sv.DetectionDataset.from_coco`](https://supervision.roboflow.com/0.21.0/datasets/core/#supervision.dataset.core.DetectionDataset.from_coco) and [`sv.DetectionDataset.as_coco`](https://supervision.roboflow.com/0.21.0/datasets/core/#supervision.dataset.core.DetectionDataset.as_coco) adding support for run-length encoding (RLE) mask format. ([#1163](https://github.com/roboflow/supervision/pull/1163))

### 0.17.0

- **Fixed**: [`sv.DetectionDataset.from_yolo`](https://supervision.roboflow.com/0.17.0/datasets/#supervision.dataset.core.DetectionDataset.from_yolo) to ignore empty lines in annotation files. ([#584](https://github.com/roboflow/supervision/pull/584))

### 0.14.0

- **Changed**: [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.14.0/dataset/core/#supervision.dataset.core.ClassificationDataset) and [`sv.DetectionDataset`](https://supervision.roboflow.com/0.14.0/dataset/core/#supervision.dataset.core.DetectionDataset) now use image path (not image name) as dataset keys. ([#296](https://github.com/roboflow/supervision/pull/296))

### 0.13.0

- **Added**: support for mean average precision (mAP) for object detection models with [`sv.MeanAveragePrecision`](https://supervision.roboflow.com/0.13.0/metrics/detection/#meanaverageprecision). ([#236](https://github.com/roboflow/supervision/pull/236))
- **Added**: support for loading PASCAL VOC segmentation datasets with [`sv.DetectionDataset.`](https://supervision.roboflow.com/0.13.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_pascal_voc). ([#245](https://github.com/roboflow/supervision/pull/245))

### 0.12.0

- **Added**: initial support for object detection model benchmarking with [`sv.ConfusionMatrix`](https://supervision.roboflow.com/0.12.0/metrics/detection/#confusionmatrix). ([#177](https://github.com/roboflow/supervision/pull/177))
- **Fixed**: [`sv.DetectionDataset.from_cooc`](https://supervision.roboflow.com/0.12.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_coco) can't be loaded when there are images without annotations. ([#188](https://github.com/roboflow/supervision/issues/188))
- **Fixed**: [`sv.DetectionDataset.from_yolo`](https://supervision.roboflow.com/0.12.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_yolo) can't load background instances. ([#226](https://github.com/roboflow/supervision/issues/226))

### 0.11.1

- **Fixed**: [`as_folder_structure`](https://supervision.roboflow.com/0.11.1/dataset/core/#supervision.dataset.core.ClassificationDataset.as_folder_structure) fails to save [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.11.1/dataset/core/#classificationdataset) when it is result of inference. ([#165](https://github.com/roboflow/supervision/pull/165))

### 0.11.0

- **Added**: ability to load and save [`sv.DetectionDataset`](https://supervision.roboflow.com/0.11.0/dataset/core/#detectiondataset) in COCO format using [`as_coco`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.as_coco) and [`from_coco`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.from_coco) methods. ([#150](https://github.com/roboflow/supervision/pull/150))
    ```python
    import supervision as sv

    ds = sv.DetectionDataset.from_coco(images_directory_path="...", annotations_path="...")

    ds.as_coco(images_directory_path="...", annotations_path="...")
    ```
- **Added**: ability to merge multiple [`sv.DetectionDataset`](https://supervision.roboflow.com/0.11.0/dataset/core/#detectiondataset) together using [`merge`](https://supervision.roboflow.com/0.11.0/dataset/core/#supervision.dataset.core.DetectionDataset.merge) method. ([#158](https://github.com/roboflow/supervision/pull/158))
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
- **Fixed**: incorrect loading of YOLO dataset class names from `data.yaml`. ([#157](https://github.com/roboflow/supervision/pull/157))

### 0.10.0

- **Added**: ability to load and save [`sv.ClassificationDataset`](https://supervision.roboflow.com/0.10.0/dataset/core/#classificationdataset) in a folder structure format. ([#125](https://github.com/roboflow/supervision/pull/125))
    ```python
    import supervision as sv

    cs = sv.ClassificationDataset.from_folder_structure(root_directory_path="...")

    cs.as_folder_structure(root_directory_path="...")
    ```
- **Added**: support for [`sv.ClassificationDataset.split`](https://supervision.roboflow.com/0.10.0/dataset/core/#supervision.dataset.core.ClassificationDataset.split), dividing `sv.ClassificationDataset` into two parts. ([#125](https://github.com/roboflow/supervision/pull/125))

### 0.8.0

- **Added**: support for dataset inheritance — `Dataset` renamed to `DetectionDataset`, now inheriting from [`BaseDataset`](https://supervision.roboflow.com/0.8.0/dataset/core/#detectiondataset), to keep future computer vision dataset APIs consistent. ([#100](https://github.com/roboflow/supervision/pull/100))
- **Added**: ability to save datasets in YOLO format using [`DetectionDataset.as_yolo`](https://supervision.roboflow.com/0.8.0/dataset/core/#supervision.dataset.core.DetectionDataset.as_yolo). ([#100](https://github.com/roboflow/supervision/pull/100))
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
- **Added**: support for [`DetectionDataset.split`](https://supervision.roboflow.com/0.8.0/dataset/core/#supervision.dataset.core.DetectionDataset.split), dividing `DetectionDataset` into two parts. ([#103](https://github.com/roboflow/supervision/pull/103))
    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)
    train_ds, test_ds = ds.split(split_ratio=0.7, random_state=42, shuffle=True)

    len(train_ds), len(test_ds)
    # (700, 300)
    ```
- **Changed**: default value of `approximation_percentage` parameter from `0.75` to `0.0` in `DetectionDataset.as_yolo` and `DetectionDataset.as_pascal_voc`. ([#100](https://github.com/roboflow/supervision/pull/100))

### 0.7.0

- **Added**: ability to load datasets in YOLO format using `Dataset.from_yolo`. ([#86](https://github.com/roboflow/supervision/pull/86))

### 0.6.0

- **Added**: initial `Dataset` support and ability to save `Detections` in Pascal VOC XML format. ([#71](https://github.com/roboflow/supervision/pull/71))
- **Added**: ability to load Pascal VOC XML **object detections** dataset as `Dataset`. ([#72](https://github.com/roboflow/supervision/pull/72))

### 0.4.0

- **Added**: initial support for Pascal VOC XML format with `detections_to_voc_xml` method. ([#56](https://github.com/roboflow/supervision/pull/56))
