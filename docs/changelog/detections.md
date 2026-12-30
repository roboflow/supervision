---
description: Release notes for detections, tracking and zones in the supervision Python library, every version from 0.1.0 to the latest.
date_modified: 2026-12-30
---

# Changelog: Detections, tracking and zones

`Detections`, model connectors, overlap and NMS, zones, tracking, slicing and VLM parsing. Entries are grouped by release, newest first. For the release list and pending changes, see the [changelog](../changelog.md).

### 0.34.4

- **Added**: Pass `include_class_names=True` to `sv.Detections.from_azure_analyze_image` to store the selected tag name for each retained detection in `data["class_name"]` for default annotation labels. Empty results omit this field. ([#3466](https://github.com/roboflow/supervision/pull/3466))
- **Changed**: Florence-2 parsing in `sv.Detections.from_vlm` now skips boxes, OCR quadrilaterals and polygon parts with masked coordinates without a deprecation window because hidden values could place detections incorrectly. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))
- **Fixed**: `Detections.from_mmdetection` now widens bfloat16 boxes and confidence scores to float32 and preserves floating-point dtypes that PyTorch can already convert to NumPy. ([#3469](https://github.com/roboflow/supervision/pull/3469))
- **Fixed**: `sv.Detections.from_vlm` now reads a Qwen 2.5/3 or Gemini 2.0/2.5/3.5 response that is only a JSON detection object, bare or in a code fence, without a list around it. Qwen responses with several such objects in a row are read too, as Gemini ones already were. Previously, these responses could return no detections and raise no error. With other text around the object, Qwen responses, and Gemini responses with a single object in a code fence whose opening line is exactly ```` ```json ```` and that holds nothing else, still give no detections, because the object can be an example of the format. Several Gemini objects, or one in another code fence, can still be missed when a label holds an unpaired `{` or `}`. A single Gemini object, bare or in a `json` code fence, is read only when its label is a string. In a JSON list or another code fence, a label that is a list can still raise `TypeError` or `ValueError`. For Gemini 2.5 and 3.5, a single object whose `confidence` cannot be converted to a number raises `ValueError` or `TypeError`, and `null` is read as `NaN`, as in a list. `0.34.3` returned no detections for such a single object. ([#3453](https://github.com/roboflow/supervision/pull/3453), [#3531](https://github.com/roboflow/supervision/pull/3531), [#3537](https://github.com/roboflow/supervision/pull/3537), [#3539](https://github.com/roboflow/supervision/pull/3539), [#3557](https://github.com/roboflow/supervision/pull/3557))
- **Fixed**: `sv.Detections.from_vlm` no longer loses every detection of a truncated Qwen 2.5/3 JSON list when the cut-off item holds nested data. It also reads a lone Qwen object whose closing code fence is cut off. Without a `classes` filter, an item whose label is a list is skipped next to plain labels instead of making the whole reply raise. If every label is a list, the items whose label has the shape of the first usable one are kept. Qwen responses that are too complex for Python's parsers no longer raise `MemoryError`, `RecursionError` or an integer digit-limit `ValueError`, and Gemini responses cut inside too deeply nested JSON no longer raise `RecursionError`. A Gemini response that holds a complete item nested that deeply still raises it. A Qwen response that repeats an unclosed list, such as `[1, [1, [1, `, is read faster. ([#3531](https://github.com/roboflow/supervision/pull/3531), [#3539](https://github.com/roboflow/supervision/pull/3539), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3557](https://github.com/roboflow/supervision/pull/3557), [#3559](https://github.com/roboflow/supervision/pull/3559))
- **Changed**: With a `classes` filter, `sv.Detections.from_vlm` treats a Qwen 2.5/3 label that is a list holding one name as that name, and skips an item whose list holds several names. Before, one-name lists gave nested names of shape `(N, 1)` in `data["class_name"]`, and a list label beside a plain one could raise `ValueError`. There is no deprecation period because `data["class_name"]` is meant to hold one name per box when `classes` is set. ([#3549](https://github.com/roboflow/supervision/pull/3549))
- **Fixed**: `sv.Detections.from_sam3` no longer silently drops predictions sent with `format="rle"`. Their masks are now decoded like polygon predictions and resized when they differ from `resolution_wh`. RLE masks that cannot be decoded, including zero-sized grids and payloads that are arrays, are skipped with a warning. Downsampling can remove all foreground pixels and skip a detection. ([#3465](https://github.com/roboflow/supervision/pull/3465), [#3534](https://github.com/roboflow/supervision/pull/3534), [#3549](https://github.com/roboflow/supervision/pull/3549))
- **Changed**: `sv.Detections.from_inference` decodes an RLE mask grid larger than the image directly at the image size, and the new RLE support in `sv.Detections.from_sam3` does the same. This uses far less memory for ordinary masks on a much larger grid. Very fragmented masks, with at most 22 grid pixels per run on average, are still decoded on the full grid first and can take hundreds of megabytes. ([#3534](https://github.com/roboflow/supervision/pull/3534), [#3549](https://github.com/roboflow/supervision/pull/3549))
- **Changed**: `sv.Detections.from_inference` now raises `ValueError` for a valid RLE mask when the image width or height is not positive, before it decodes the mask. `0.34.3` decoded the whole grid, which could take hundreds of megabytes, and then raised `cv2.error`; without OpenCV it returned the box without a mask. Malformed masks, and masks read with `compact_masks=True` when neither the grid nor the image has a side above 32768 pixels, give a box without a mask. There is no deprecation period because such an image has no pixels to hold a mask. ([#3559](https://github.com/roboflow/supervision/pull/3559))
- **Fixed**: `Detections.get_anchors_coordinates` uses actual vertices and edge midpoints for perspective quadrilaterals such as EasyOCR boxes. Anchors are stable under cyclic shifts and winding reversal of consecutive convex quadrilateral corners. `sv.PolygonZone.trigger` results can change for perspective quadrilaterals, for rotated boxes whose two sides are equally wide horizontally, such as squares rotated by exactly 45 degrees, and for rotated boxes with rounded corners. ([#3447](https://github.com/roboflow/supervision/pull/3447))
- **Fixed**: Anchors of quadrilaterals and oriented boxes no longer depend on corner order for very large or mutually cancelling coordinates, such as `int64` corners above `2**53`. `np.longdouble` corners keep their precision when the box edges are compared. ([#3532](https://github.com/roboflow/supervision/pull/3532), [#3549](https://github.com/roboflow/supervision/pull/3549))
- **Fixed**: `sv.LineZone` now keeps `np.longdouble` line directions at their original precision when computing endpoint projections and retries non-finite endpoint projections of every floating-point type with exact arithmetic. When the side calculation returns NaN and all values in the exact fallback are finite, it computes the determinant sign from the original values. ([#3446](https://github.com/roboflow/supervision/pull/3446), [#3549](https://github.com/roboflow/supervision/pull/3549))

### 0.34.3

- **Deprecated**: `sv.pad_boxes` calls that used to succeed with boolean, non-real or non-finite `px`/`py`, such as Boolean padding, integer-convertible strings or NumPy durations on integer boxes, and non-finite padding on floating boxes, keep their results and warn from `0.34.3`. This includes `Decimal` padding on integer boxes, zero-dimensional NumPy arrays such as `np.array(5)`, and one-element arrays on integer boxes. These inputs raise `ValueError` from `0.37.0`. Pass a finite `int` or `float` instead. ([#3433](https://github.com/roboflow/supervision/pull/3433))
- **Fixed**: `sv.pad_boxes` now raises a `ValueError` naming `px` or `py` when boolean, non-real or non-finite padding cannot be used. ([#3433](https://github.com/roboflow/supervision/pull/3433))
- **Fixed**: `sv.PolygonZone.occupancy_ratio` now accepts oriented box coordinates in the flat `(N, 8)` layout as well as `(N, 4, 2)`. ([#3430](https://github.com/roboflow/supervision/pull/3430))
- **Fixed**: `Detections.merge` and `Detections.with_nmm` now treat hidden pixels in dense `MaskedArray` masks as background when stacking or unioning masks. ([#3425](https://github.com/roboflow/supervision/pull/3425))

### 0.34.2

- **Fixed**: `sv.scale_boxes` no longer emits `RuntimeWarning` when promoted overflow corners are cast back to `float16` or `float32` as infinite values. A floating-point error policy set with `np.seterr` to raise or call keeps seeing that overflow. ([#3416](https://github.com/roboflow/supervision/pull/3416))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.PALIGEMMA` and `supervision.detection.inference.vlm.from_paligemma` now skip boxes whose scaled coordinates overflow `float64`, suppressing NumPy scaling warnings and keeping valid siblings aligned with their labels. ([#3410](https://github.com/roboflow/supervision/pull/3410))
- **Fixed**: `Detections.box_aspect_ratio` no longer returns incorrect results for finite `float16` and `float32` boxes when a width, height or ratio overflowed. Only affected rows are recomputed in `float64`. ([#3394](https://github.com/roboflow/supervision/pull/3394))
- **Fixed**: `supervision.detection.inference.vlm.from_florence_2` now returns `(0, 4)` (and `(0, 4, 2)` for OCR quads) on empty payloads, skips malformed, non-finite, and overflowing boxes, OCR quads, and segmentation polygon parts, and those with a complex coordinate that has a non-zero imaginary part, without warnings (a NumPy complex coordinate with a zero imaginary part still reads as its real part, and is deprecated and will be skipped from `0.37.0`), and raises `ValueError` when required labels are null or box and label counts differ, or labels are a mapping or contain nested sequences (0.34.1 stored a mapping as one misaligned value and kept nested lists as class names). `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` inherits the malformed/overflow filtering, while `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` now degrade polygon masks that overflow during conversion or scaling to all-false masks without warnings when every item kept after `classes` filtering has a mask (otherwise the result carries no masks). ([#3389](https://github.com/roboflow/supervision/pull/3389), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `spread_out_boxes` no longer overflows `float16` in the norm of summed center differences when it runs without frame bounds. `float16` input comes back as `float64` only when rounding would erase a box's width or height or overflow a corner. ([#3388](https://github.com/roboflow/supervision/pull/3388), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.DetectionsSmoother` no longer reports false metadata conflicts when tracks have the same keys and share every value object, including values such as nested arrays and NaN. An update with confirmed tracks now copies a source image stored in frame metadata once for the result. ([#3387](https://github.com/roboflow/supervision/pull/3387))
- **Fixed**: `LineZone` no longer misses crossings when unsigned coordinate arithmetic wrapped or rounded a nonzero determinant to zero. `cross_product` promotes narrow integer origins to `int64` in the regular integer path. For integer inputs with `uint32` or `uint64` anchors or endpoints, it computes exact determinants and returns `int64` or `uint64` when the entire result fits, falling back to `float64` otherwise; `uint64` results that `float64` already represented exactly stay `float64`. A value beyond the `float64` range comes back in an object array of exact integers. Mixed inputs with wide unsigned coordinates preserve extended floating precision when supplied. NumPy `float16` and `float32` endpoints are now evaluated in `float64`, so `float16`, `float32` or narrow integer anchors with them return `float64`. ([#3390](https://github.com/roboflow/supervision/pull/3390), [#3419](https://github.com/roboflow/supervision/pull/3419), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.LineZone` no longer counts objects that never crossed the line: an anchor on the line adds no count. A track with a reference side can adopt the opposite side without counting after detections wholly past the same endpoint on both sides, provided no in-limit detection intervened and no crossing was already under way. Endpoint checks use the same geometry as the segment limits, and large integer determinants preserve their sign when they would otherwise overflow. Very large finite diagonal coordinates no longer produce a false crossing when a determinant product overflows. The old counts were wrong, so they change without a deprecation period. ([#3406](https://github.com/roboflow/supervision/pull/3406), [#3428](https://github.com/roboflow/supervision/pull/3428))

### 0.34.1

- **Fixed**: `sv.oriented_box_iou_batch` now preserves integer offsets when signed coordinates would wrap around or when mixing signed and unsigned, or integer and `float32` or `float64`, coordinates above `2**53`. Before, overlapping boxes could score zero or distinct boxes could score as identical. ([#3371](https://github.com/roboflow/supervision/pull/3371), [#3375](https://github.com/roboflow/supervision/pull/3375))
- **Fixed**: `sv.InferenceSlicer` now translates flat `(N, 8)` oriented box coordinates from each tile into full-image coordinates without a broadcasting error. The coordinates stay flat during translation. ([#3369](https://github.com/roboflow/supervision/pull/3369))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.KOSMOS_2` and `supervision.detection.inference.vlm.from_kosmos_2` now skip malformed entity entries, non-finite boxes and boxes that overflow when scaled, and keep the valid boxes from the same response. Before, one bad entry or box raised an error and the whole response was lost. Each box must convert to four finite `float64` coordinates and stay finite after scaling. ([#3376](https://github.com/roboflow/supervision/pull/3376))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.DEEPSEEK_VL_2` and `supervision.detection.inference.vlm.from_deepseek_vl_2` now skip malformed boxes, non-finite coordinates and boxes that overflow `float32` during scaling, and keep the valid boxes from the same response. Before, one bad box raised `ValueError` and the whole response was lost. Each box must provide four finite coordinates and stay finite after scaling. ([#3377](https://github.com/roboflow/supervision/pull/3377))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.MOONDREAM` and `supervision.detection.inference.vlm.from_moondream` now skip malformed boxes and keep valid boxes from the same response. Each box must be a dictionary with four scalar coordinates that convert to finite `float64` values and remain finite after scaling. ([#3367](https://github.com/roboflow/supervision/pull/3367))
- **Fixed**: `sv.DetectionsSmoother.update_with_detections` returns the smoothed tracks in the order of the input rows; before, they came back in the order the tracks first appeared, so labels or other per-row values built before smoothing could end up on the wrong boxes. Detections with a negative `tracker_id` still come last. ([#3357](https://github.com/roboflow/supervision/pull/3357))

### 0.34.0

- **Added**: `sv.Detections.complement(resolution_wh)` returns one detection whose mask is every pixel the others do not cover, so you can apply `sv.MaskAnnotator` to the background of a frame, for example to dim or tint everything outside your objects. It accepts oriented boxes stored as `(N, 4, 2)` or flat `(N, 8)` corners. ([#3257](https://github.com/roboflow/supervision/pull/3257), [#3339](https://github.com/roboflow/supervision/pull/3339))
- **Deprecated**: A Pillow input to `sv.InferenceSlicer` still gives the callback Pillow tiles, and now warns. From `0.37.0` it will give NumPy tiles, with color images in BGR order. Pass `sv.pillow_to_cv2(image)` to the slicer to switch now. ([#3341](https://github.com/roboflow/supervision/pull/3341), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Changed**: `sv.InferenceSlicer` accepts NumPy integers for `slice_wh` and `overlap_wh`. ([#3336](https://github.com/roboflow/supervision/pull/3336))
- **Deprecated**: A `bool`, or a float inside a tuple, in `slice_wh` or `overlap_wh` warns and will raise `ValueError` in `0.37.0`; until then it is used as before. Pass whole-number sizes as `int`, for example `slice_wh=640` instead of `640.0`. ([#3336](https://github.com/roboflow/supervision/pull/3336), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Deprecated**: An `iou_threshold` outside `0` to `1` in `sv.InferenceSlicer` warns at construction and will raise `ValueError` there in `0.37.0`. Until then it raises only when detections are filtered. ([#3311](https://github.com/roboflow/supervision/pull/3311), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Changed**: `sv.InferenceSlicer` raises `ValueError` if only some non-empty tiles have confidence scores, even with `sv.OverlapFilter.KEEP_ALL`. Callbacks that omit scores for all non-empty tiles require `sv.OverlapFilter.KEEP_ALL`. The oriented-box warning about sequential inference appears once per call, even with `thread_workers=1`. ([#3341](https://github.com/roboflow/supervision/pull/3341))
- **Changed**: `sv.Detections.complement`, `sv.Detections.from_sam3` and the `sv.Detections.from_vlm` parsers that use the shared resolution check (all but Moondream and Florence-2 segmentation, including Qwen2.5-VL's `input_wh`) accept NumPy integers other than `np.timedelta64`; before, `(np.int64(640), np.int64(480))` was rejected as not integers. `sv.InferenceSlicer` rejects `np.timedelta64` sizes, which were read as pixel counts. ([#3345](https://github.com/roboflow/supervision/pull/3345))
- **Deprecated**: A `bool` dimension in those `resolution_wh` or `input_wh` arguments counts as 1 px, warns, and will raise `ValueError` in `0.37.0`. ([#3345](https://github.com/roboflow/supervision/pull/3345), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Deprecated**: In `sv.Detections.with_fusion` and `sv.Detections.fuse`, letting an integer `class_id` widen the dtype of the fused `xyxy` and `confidence`, for example `float32` input with `int64` IDs giving `float64`, warns. The result is unchanged until `0.37.0`; from then only `xyxy` and `confidence` set the dtype, widened to at least `float32`. Pass `float64` boxes and scores to keep `float64`, or cast `class_id` to `int16` to get `float32` now. ([#3317](https://github.com/roboflow/supervision/pull/3317), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Changed**: A fused oriented box whose envelope is finite but overflows a `float32` result, as happens near `3e38`, raises `ValueError` instead of returning `inf`; pass `float64` `xyxy` for such data. ([#3317](https://github.com/roboflow/supervision/pull/3317))
- **Fixed**: With a fractional `slice_wh`, `sv.InferenceSlicer` places masks at the same rounded origin as the image crop. A compact mask could land one pixel off. ([#3348](https://github.com/roboflow/supervision/pull/3348))
- **Changed**: `sv.Detections.with_nms` computes axis-aligned box overlaps in blocks, reducing temporary memory from quadratic to linear in the number of detections while preserving suppression results. With 20,000 boxes, a call takes about 523 ms instead of 4,178 ms and peak memory falls from about 21,746 MiB to 18 MiB. ([#3203](https://github.com/roboflow/supervision/pull/3203), [#3287](https://github.com/roboflow/supervision/pull/3287))
- **Changed**: `sv.Detections.with_nmm` and `sv.mask_non_max_merge` are faster and keep the same merge groups. Box overlaps are computed in small batches, and winning rows are selected in one pass for boxes and for boolean and compact masks. Compact masks are matched against a decoded union of each group, reuse decoded crops between rounds and skip pairs whose crop boxes share too few pixels to reach the threshold. On larger images with NumPy 2.0 or later, pairs of dense boolean masks whose boxes do not intersect can be skipped and masks are not copied per class, except the mask of a class with just one detection. With 2,000 boxes, a call takes about 16 ms instead of 71 ms. ([#3277](https://github.com/roboflow/supervision/pull/3277), [#3279](https://github.com/roboflow/supervision/pull/3279), [#3300](https://github.com/roboflow/supervision/pull/3300), [#3301](https://github.com/roboflow/supervision/pull/3301), [#3328](https://github.com/roboflow/supervision/pull/3328))
- **Deprecated**: Starting in `0.34.0`, `CompactMask` warns when a boolean row mask of the wrong length still selects rows, and will raise `IndexError` in `0.37.0`. Indexing `Detections` or `CompactMask` with a Python boolean, or `KeyPoints` rows with a boolean scalar or zero-dimensional boolean array, is deprecated in `0.34.0` and will raise `TypeError` in `0.37.0`. Use integer row indices or a one-dimensional mask with one boolean per row. ([#3221](https://github.com/roboflow/supervision/pull/3221))
- **Deprecated**: Non-finite vertices in `sv.polygon_to_mask` are deprecated in `0.34.0` and will raise `ValueError` in `0.37.0`. ([#3221](https://github.com/roboflow/supervision/pull/3221), [#3228](https://github.com/roboflow/supervision/pull/3228))
- **Fixed**: `sv.polygon_to_mask`, `sv.Detections.from_inference` and `sv.Detections.from_sam3` clip finite polygon coordinates to the signed 32-bit range. Before, a coordinate beyond it could give a wrong mask, or raise `OverflowError` in `from_sam3`. `from_inference` still drops all masks in the batch if an integer vertex coordinate exceeds the `float64` range. ([#3221](https://github.com/roboflow/supervision/pull/3221), [#3228](https://github.com/roboflow/supervision/pull/3228))
- **Fixed**: `sv.Detections.fuse` keeps the fields that every input has when all inputs are empty. Before, fusing only empty inputs returned a result without `data`, `metadata`, `mask` and `tracker_id`; now the empty result keeps them, with the first input's dtypes and mask shape. A plain `sv.Detections.empty()` among the inputs has none of these fields, so the result then has none either. A `data` or `metadata` value that cannot be deep-copied is shallow-copied, and one that rejects both copies stays shared with the input. Metadata values whose comparison raises `ValueError` or `TypeError` count as conflicting: `merge` reports a conflict and `fuse` drops that key. ([#3316](https://github.com/roboflow/supervision/pull/3316), [#3339](https://github.com/roboflow/supervision/pull/3339))
- **Fixed**: `sv.box_non_max_merge` skips unnecessary self-comparisons that could raise `FloatingPointError` by subtracting infinite areas for `float16` or `float32` boxes, and `sv.Detections.with_nmm` groups every row even when the score array overrides `__len__`. ([#3341](https://github.com/roboflow/supervision/pull/3341))

### 0.33.3

- **Changed**: `Detections.with_fusion(sources=...)` no longer builds a table of every cluster by every source when a source id repeats. Its memory now grows with the number of detections instead of its square: with 4000 non-overlapping detections and one repeated source id, the fusion peak drops from about 19.6 MB to 3.5 MB for boxes, and from about 18.6 MB to 2.5 MB for masks. Fused results are unchanged. ([#3259](https://github.com/roboflow/supervision/pull/3259))
- **Fixed**: `sv.Detections.from_vlm` and `sv.Detections.from_sam3` now raise `ValueError` when a `resolution_wh` dimension, or Qwen2.5-VL's `input_wh`, is too large to convert to a finite float, as the parsers that already validate the resolution do for other invalid values. The Moondream and Florence-2 paths that skip that validation are unchanged. ([#3267](https://github.com/roboflow/supervision/pull/3267))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` now rounds polygon mask vertices to the nearest pixel after scaling them from Gemini's 0-1000 range to `resolution_wh`, as it already does for `sv.VLM.FLORENCE_2` and as `sv.Detections.from_inference` does. The scaled vertices usually fall between whole pixels and were truncated instead, which moved every vertex that rounds up one pixel up or to the left, so the mask no longer lined up with the box from `box_2d`: on a 10x10 image, a square with corners at 260 and 760 has the box `[2.6, 2.6, 7.6, 7.6]`, and its mask now fills rows and columns 3-8 instead of 2-7. Boxes are unchanged. ([#3254](https://github.com/roboflow/supervision/pull/3254))
- **Fixed**: `sv.DetectionsSmoother` now rejects `length` above `sys.maxsize` with `ValueError` at construction, preventing an overflow on the first tracked frame. ([#3267](https://github.com/roboflow/supervision/pull/3267))
- **Fixed**: `sv.scale_boxes` no longer collapses a box to zero width when a factor below about `1e-16` shrinks a box whose float64 width overflows. `sv.scale_boxes(np.array([[-0.9e308, 0, 0.9e308, 1]]), 2**-60)` returned x corners `0.0` and `0.0`; it now returns about `-7.8e289` and `7.8e289`. Shrinking such a box by any factor between -1 and 1 now gives correctly rounded corners: `[-max, 0, max, 4]` at `0.5` returned corners one float step inside `±max/2`. A factor given as an `np.longdouble` too small for a `float` keeps its value instead of becoming zero. ([#3259](https://github.com/roboflow/supervision/pull/3259))
- **Fixed**: `sv.Detections.from_inference` reads unusual values in `oriented-object-detection` responses as `0.33.0` did. An `obb` given as a NumPy array subclass that refuses `len()` or iteration, and a `class_id` or `tracker_id` given as a `float` subclass that refuses NumPy ufuncs, parse as native oriented boxes without a warning, instead of raising `NotImplementedError`, `OverflowError`, `RuntimeError` or `TypeError`. Each prediction is read once. An `obb` whose corners exceed the float range no longer emits `RuntimeWarning: overflow encountered in add` unless NumPy error settings raise on overflow. A prediction that fails native validation with such an `obb` and without finite `x`, `y`, `width` and `height` fails with `KeyError: 'x'`, as in `0.33.0`, instead of `ValueError: xyxy must contain only finite numeric values`. A `tracker_id` on only some predictions is logged once instead of twice. When a response falls back to ordinary parsing, `decimal.Decimal` values in `x`, `y`, `width` and `height` give the box, as in `0.33.0`, instead of the `obb` bounds, and `points` that cannot be read, such as a multi-dimensional `memoryview`, are dropped instead of stopping the load. In every Inference response, a polygon vertex outside the `int32` range, including an integer too large for a float, or fractional `rle` counts of any numeric type, such as `float`, `decimal.Decimal` or `fractions.Fraction`, now give a box-only detection with a warning instead of a wrong mask, and, as for other masks that fail to decode, the masks of the other predictions in that response are dropped too. `sv.rle_to_mask` raises `ValueError` for such counts instead of truncating them into a different mask. A prediction given as a `collections.defaultdict` no longer gains a `tracker_id` it did not have. ([#3259](https://github.com/roboflow/supervision/pull/3259))
- **Fixed**: Assigning a list to `data` through `sv.Detections.__setitem__` or `sv.KeyPoints.__setitem__`, as in `detections["polygons"] = polygons`, now stores a list that NumPy cannot build one array from, such as polygons with different vertex counts, as given, as the `sv.Detections` and `sv.KeyPoints` constructors already do. Before, the assignment raised `ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape ...` with NumPy 1.24 or later, and stored an object array with older NumPy. Lists that NumPy can build one array from are still stored as arrays. Merging mixed list and array data for the same key preserves their rows in a list, and fusion accepts ragged data alongside arrays. `sv.Detections.select` copies array rows held in such lists, so editing a selected row no longer changes the original, and `sv.Detections` and `sv.KeyPoints` with ragged list data compare equal to themselves and to their copies. ([#3239](https://github.com/roboflow/supervision/pull/3239))
- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` now rounds polygon vertices to the nearest pixel for `<REFERRING_EXPRESSION_SEGMENTATION>` and `<REGION_TO_SEGMENTATION>`, as `sv.Detections.from_inference` already does. The post-processing of the `microsoft/Florence-2-*` checkpoints, loaded with `trust_remote_code=True`, returns polygon vertices as floats, usually between whole pixels, and casting them to `int` truncated them instead, which moved every vertex that rounds up one pixel up or to the left, in both the mask and the box: a square with corners at 2.6 and 7.6 now fills rows and columns 3-8 instead of 2-7, and its box is `[3, 3, 8, 8]` instead of `[2, 2, 7, 7]`. Integer vertices, such as those from the Florence-2 processor built into `transformers`, are unchanged. ([#3238](https://github.com/roboflow/supervision/pull/3238))
- **Fixed**: `sv.LineZone` and `sv.PolygonZone` now skip `float16` signaling NaNs when tracking IDs even under `np.errstate(invalid="raise")`. ([#3267](https://github.com/roboflow/supervision/pull/3267))

### 0.33.2

- **Changed**: `sv.DetectionsSmoother` now validates `length` at initialization (rejecting booleans, non-integers, and values below `1` with `ValueError`) instead of silently dropping detections when `length=0` or failing lazily on the first update. Integer subclasses use their index value for the history length. `DetectionsSmoother.get_smoothed_detections` now drops `class_id` when any returned track has `class_id=None` (retaining class IDs when all tracks supply them) and keeps only `data` keys shared by all returned tracks so merging cached tracks with mismatched optional fields no longer raises `ValueError`. ([#3210](https://github.com/roboflow/supervision/pull/3210))
- **Changed**: `sv.denormalize_boxes` now returns `float32` for `float16` input so large image dimensions can be scaled without overflowing `float16`. ([#3217](https://github.com/roboflow/supervision/pull/3217))
- **Fixed**: `sv.InferenceSlicer` now filters detections without `class_id`, such as `sv.Detections.from_easyocr` results, class-agnostically with `NON_MAX_SUPPRESSION` or `NON_MAX_MERGE`. For nonempty detections, both filters still require `confidence`, and nonempty slices must consistently provide or omit `class_id`. Detections with `class_id` are still filtered per class. ([#3191](https://github.com/roboflow/supervision/pull/3191))
- **Fixed**: `sv.oriented_box_iou_batch` and `sv.mask_iou_batch`, including with `sv.CompactMask` inputs, now accept `overlap_metric` as a case-insensitive name such as `"ios"`, as `sv.box_iou_batch` and `Detections.with_nms` already do. Before, every string, even `"IOS"`, raised `ValueError: overlap_metric IOS is not supported, only 'IOU' and 'IOS' are supported`. An unknown name now raises the same `ValueError` as in `sv.box_iou_batch`. ([#3192](https://github.com/roboflow/supervision/pull/3192))
- **Fixed**: `sv.LineZone.in_count_per_class`, `sv.LineZone.out_count_per_class` and `sv.LineZone.class_id_to_name` now use plain `int` keys for class IDs, as documented and as `sv.PolygonZone` already does. The count dictionaries still use `None` for detections without a class ID. Previously, class ID keys were NumPy integers, so `json.dumps` of the counts raised `TypeError: keys must be str, int, float, bool or None, not int64`. ([#3194](https://github.com/roboflow/supervision/pull/3194))
- **Fixed**: `sv.oriented_box_iou_batch` now computes overlap for large `float16` boxes without overflowing during coordinate subtraction. ([#3216](https://github.com/roboflow/supervision/pull/3216))
- **Fixed**: Qwen2.5-VL and Qwen3-VL skip boxes that overflow during coordinate scaling and retain the other detections. ([#3218](https://github.com/roboflow/supervision/pull/3218))
- **Fixed**: `sv.LineZone` now leaves out of its crossing counts and track history detections whose `tracker_id` is not a non-negative whole number that fits `int64`, as `sv.PolygonZone` does for its track state. Previously fractional IDs such as `3.2` and `3.7` shared one track and could count a false crossing, booleans were counted, and `NaN` raised `ValueError`. `sv.PolygonZone` now also ignores masked tracker IDs. ([#3219](https://github.com/roboflow/supervision/pull/3219), [#3241](https://github.com/roboflow/supervision/pull/3241))

### 0.33.1

- **Deprecated**: `sv.Detections.from_inference` deprecates values in native oriented-box responses that native validation rejects but `0.33.0` converted: numeric strings, booleans and non-NumPy numbers such as `decimal.Decimal` in `obb` or `confidence`, a nested `obb` such as `[[cx, cy, w, h, theta]]`, and fractional, integer-string, boolean or `decimal.Decimal` `tracker_id` values when every prediction has one. Such responses are still parsed natively, to the same values as in `0.33.0`, with fractional tracker IDs truncated, but now warn and will raise `ValueError` from `0.36.0`. Send plain numbers, a flat `obb` and integral IDs. ([#3178](https://github.com/roboflow/supervision/pull/3178))
- **Changed**: Box, oriented-box and mask fusion with `sources`, as in `sv.Detections.fuse` or `sv.Detections.with_fusion`, build one source-membership table per class (one for all rows with `class_agnostic=True`); mask fusion with `threshold=1.0` builds none. A class in which every row has its own source no longer allocates it, a class with no row that can start a cluster allocates none, and otherwise it is sized as the class's rows that can start a cluster times its distinct sources, instead of all its rows times its distinct sources. For a class with repeated sources, the table-size saving is largest when few of its rows can seed a cluster (`can_seed`) and zero when all can, so a class with many sources and many seedable rows still needs a large table. The seeded-fusion shortcut now counts cached visits against its budget, so it falls back to row-by-row matching sooner, without changing results. ([#3179](https://github.com/roboflow/supervision/pull/3179))
- **Fixed**: More `oriented-object-detection` responses that fail native validation in `sv.Detections.from_inference`, for example over an empty `detection_id`, load through the ordinary-parser fallback. Predictions without finite numbers in `x`, `y`, `width` and `height` take the bounds of their `obb` when it holds five finite numbers with positive width and height and its corners stay within the float range (otherwise they still fail as before, for example with `KeyError: 'x'`), and predictions load without masks when their mask data cannot be read or the response has no `image`, so mask data that raises on decoding does not stop these responses loading. A usable `rle` still gives a mask when `points` cannot be read, provided the other predictions give masks too. The fallback ignores NumPy error settings; native parsing still follows them, as in `0.33.0`. Previously such responses raised, for example `KeyError: 'x'` for a prediction without an ordinary box. ([#3205](https://github.com/roboflow/supervision/pull/3205), [#3208](https://github.com/roboflow/supervision/pull/3208))
- **Fixed**: The ordinary Inference parser of `sv.Detections.from_inference` now reads `image` only to decode masks, so a response with predictions that carry no mask loads without `image` instead of raising `KeyError: 'image'`. Native oriented-box parsing still validates `image` when it is present, for `metadata["image_dimensions"]`, and falls back to ordinary parsing with a warning when it is invalid, such as a string `width`. ([#3205](https://github.com/roboflow/supervision/pull/3205))

### 0.33.0

- **Deprecated**: In `0.33.0`, `sv.Detections.from_inference` warns and parses an `oriented-object-detection` response carrying `class_heading` as ordinary detections if it fails native validation. From `0.36.0`, it will raise `ValueError`. Supply a string-to-boolean `class_heading` map and, on every prediction, an `obb` of `[center_x, center_y, width, height, angle]` (angle in radians), a boolean `heading` equal to `class_heading[class]` and a non-empty string `detection_id`. For a valid native response, `xyxy` uses the axis-aligned bounds of `obb` instead of the response's `x`, `y`, `width` and `height`, and `data` gains `xyxyxyxy`, `heading`, `detection_id` and `native_obb`. ([#2835](https://github.com/roboflow/supervision/pull/2835), [#3156](https://github.com/roboflow/supervision/pull/3156), [#3159](https://github.com/roboflow/supervision/pull/3159))
- **Changed**: `sv.OverlapFilter.NONE` is now `sv.OverlapFilter.KEEP_ALL` to distinguish the no-filter strategy from `NON_MAX_SUPPRESSION`, `NON_MAX_MERGE` and Python `None`. `OverlapFilter.NONE.value` changed `"none"` → `"keep_all"`, `.name` is now `"KEEP_ALL"` and `OverlapFilter.list()` returns `"keep_all"`. Update code that compares or stores the value. `OverlapFilter.NONE` and `"none"` are warning-free aliases, and `0.32.x` releases reject `"keep_all"`. ([#3091](https://github.com/roboflow/supervision/pull/3091))
- **Scheduled removals**: In `0.33.0`, `sv.mask_non_max_merge` raises `TypeError` for the `mask_dimension` keyword and for positional `mask_dimension` and `overlap_metric`. Drop `mask_dimension` and pass `overlap_metric` by keyword. ([#3154](https://github.com/roboflow/supervision/pull/3154))
- **Deprecated**: `sv.box_non_max_suppression`, `sv.mask_non_max_suppression`, `sv.oriented_box_non_max_suppression`, `sv.box_soft_non_max_suppression`, `sv.mask_soft_non_max_suppression`, `sv.oriented_box_soft_non_max_suppression` and `sv.box_weighted_box_fusion` in `0.33.0` for removal in `0.36.0`. Use `sv.Detections.with_nms`, `with_soft_nms` or `with_fusion` and pass the original `overlap_metric`. For suppression, use `overlap_on="mask"` for masks or `overlap_on="box"` for boxes, including oriented boxes with masks present. Omit `data["xyxyxyxy"]` to keep the axis-aligned overlap of the `box_*` functions. To recover surviving indices, set `detections.data["index"] = np.arange(len(detections))` before `with_nms` and read `data["index"]` from its result. For fusion, map `iou_threshold` to `threshold`, keep `num_models` and set `overlap_on="box"` if masks are present so overlap uses boxes. For five-column predictions, omit `class_id` and set `class_agnostic=True`. The `*_non_max_merge` functions stay public. ([#3091](https://github.com/roboflow/supervision/pull/3091))
- NMS, Soft-NMS and NMM warn about NaN confidence in `sv.Detections` methods and array functions as of `0.33.0`. NMS and NMM return the same results as `0.32.3`. Soft-NMS results can differ only because of the fix that selects the highest current score at each Gaussian Soft-NMS step ([#3098](https://github.com/roboflow/supervision/pull/3098)). From `0.36.0`, they raise `ValueError`. Remove or replace NaN scores. ([#3164](https://github.com/roboflow/supervision/pull/3164))
- **Detection fusion**: Weighted Box Fusion supports axis-aligned boxes, oriented boxes, masks and ensembles.
    - `sv.Detections.with_fusion` fuses overlapping same-class detections, or all classes with `class_agnostic=True`. The output box is the confidence-weighted average, confidence is the mean rescaled with `num_models` per Weighted Box Fusion, and `class_id`, `tracker_id` and `data` come from the highest-confidence member. Without `sources`, it counts individual detections. For multiple models, use `sv.Detections.fuse` or pass `sources` with `num_models` after `sv.Detections.merge`. Fusion raises `ValueError` for detections carrying both masks and oriented boxes and rejects negative or nonfinite scores, unordered or nonfinite box coordinates and nonfinite class IDs in class-aware mode. ([#3091](https://github.com/roboflow/supervision/pull/3091))
    - With `data["xyxyxyxy"]`, fusion measures overlap between rotated boxes and averages their per-axis extremes by confidence in the highest-confidence member's frame, using its first edge as the x axis. It rotates the fused corners back, returning them as float64 in the input layout (`(N, 4, 2)` or `(N, 8)`) and their envelope in `xyxy`. Singletons keep their corners and `xyxy` to output precision. Corner rounding to float32 can change clustering for pairs at the threshold compared with axis-aligned fusion. ([#3092](https://github.com/roboflow/supervision/pull/3092))
    - For masks, `overlap_on=None` or `"mask"` matches against a running fused mask. Each pixel survives at half the total confidence weight or above, with equal votes for all-zero scores and the winner's mask as fallback if no pixel survives. The output `xyxy` is the weighted mean of the input boxes. Singletons keep their boxes and masks, and `sv.CompactMask` inputs return `sv.CompactMask`. `overlap_on="box"` fuses boxes and unions masks. ([#3093](https://github.com/roboflow/supervision/pull/3093))
    - `sv.Detections.with_fusion`, `sv.Detections.fusion_groups` and `sv.Detections.fuse` support `sources`, `box_weights` and `source_weights` for all three geometries. `sources` identifies each model or augmentation pass, requires `num_models` and limits clusters to one detection per source. Set `box_weights` to `"confidence"` (default) or `"uniform"` as a string or `sv.FusionBoxWeights` to weight boxes and mask votes. All-zero clusters weight members equally regardless of `source_weights`. Positive `source_weights` weight each model proportionally, with a largest-to-smallest ratio of at most `2**100` and equal weights equivalent to omitting them. Fused confidence is the weighted sum of scores divided by all model weights, counting missing contributions as zero. `fuse` takes one positional `sv.Detections` per model, counts empty inputs as models with no detections, keeps fields shared by all nonempty inputs and equal shared collection metadata, aligns compatible lists and arrays, and preserves mask pixels when mixing dense and compact inputs. ([#3094](https://github.com/roboflow/supervision/pull/3094), [#3101](https://github.com/roboflow/supervision/pull/3101), [#3103](https://github.com/roboflow/supervision/pull/3103))
    - `fusion_groups` returns input row indices, seed first within each group, in fused output order. Set `return_groups` to `True` (default `False`) in `sv.Detections.with_fusion` or `sv.Detections.fuse` to get those groups with the fused detections from one clustering run. ([#3094](https://github.com/roboflow/supervision/pull/3094), [#3157](https://github.com/roboflow/supervision/pull/3157))
    - `can_seed` in all three fusion methods marks which detections may start a cluster. Other detections join a qualifying cluster when visited or are dropped. It supports boxes, oriented boxes, masks, `sources` and `source_weights`, skips classes with no eligible seed and can speed up axis-aligned fusion with many late unmatched detections. Faster axis-aligned overlap calculations preserve bit-identical fusion results. On one machine, `sv.Detections.fuse` with `can_seed` on 8 RF-DETR Nano test-time augmentation views of 12 COCO images took 2.2 → 0.8 ms per image at score threshold 0.5 and 29 → 19 ms at 0.001. ([#3100](https://github.com/roboflow/supervision/pull/3100), [#3149](https://github.com/roboflow/supervision/pull/3149), [#3153](https://github.com/roboflow/supervision/pull/3153), [#3155](https://github.com/roboflow/supervision/pull/3155))
- **Native oriented boxes**: `sv.Detections.from_inference` loads ordered float corners, frozen class heading capabilities and stable detection IDs. Native NMS preserves selected rows, and native NMM returns the highest-confidence contributor's exact shape, front and own mask. Without `class_heading`, the generic fallback emits a deprecation warning in `0.33.0`, is scheduled for removal in `0.36.0` and returns empty detections if `predictions` is missing. ([#2835](https://github.com/roboflow/supervision/pull/2835), [#3156](https://github.com/roboflow/supervision/pull/3156))
    - `sv.Detections.from_inference` returns empty detections for a response without `predictions` instead of raising `KeyError`. ([#3156](https://github.com/roboflow/supervision/pull/3156))
- **Sliced inference**: Tile merges preserve native metadata and handle partial tracker IDs and windowed rasters.
    - `sv.InferenceSlicer` translates native geometry and supplied image dimensions to the full-image frame and keeps native metadata and typed arrays in all-empty results. Dimensions survive only when supplied by every nonempty tile, or every tile in an all-empty native result. All native tiles, including empty ones, must agree on `class_heading` or the slicer raises `ValueError`, even when a callback mutates the map in place on a reused result. ([#2835](https://github.com/roboflow/supervision/pull/2835), [#3156](https://github.com/roboflow/supervision/pull/3156), [#3159](https://github.com/roboflow/supervision/pull/3159))
    - When only some nonempty tiles supply tracker IDs, `sv.InferenceSlicer` drops them before merging and warns once per instance. ([#3159](https://github.com/roboflow/supervision/pull/3159))
    - With a windowed raster, `sv.InferenceSlicer` omits `metadata["source_image"]` instead of returning a tile. ([#3159](https://github.com/roboflow/supervision/pull/3159))
- **Zones and tracking**: Zone occupancy can follow camera motion, and tracking handles batches with mixed metadata.
    - `sv.PolygonZone.occupancy_ratio` accepts optional `coord_transform`, as on `trigger`. It maps each corner through `coord_transform.rel_to_abs` before measuring pixel intersection, using a half-open fill for bounding boxes and including edges for oriented boxes. Segmentation masks with a transform raise `NotImplementedError`. Drop the mask to use the oriented box or bounding box, or warp the mask to the zone frame and call without `coord_transform`. Keep footprints on one side of the perspective horizon to avoid spurious coverage between mapped corners. Transformed boxes preserve pixel boundaries even at coordinates too large for pixel-sized `float64` differences, and sheared or perspective-mapped boxes survive overflow of differences between finite corners. Many sheared boxes require less temporary row-span storage. ([#3120](https://github.com/roboflow/supervision/pull/3120), [#3160](https://github.com/roboflow/supervision/pull/3160))
    - `sv.LineZone.trigger` accepts `data["class_name"]` without `class_id`, as in `sv.Detections.from_vlm` for Florence-2 phrase grounding and Qwen-2.5-VL or PaliGemma without `classes`. `from_vlm` assigns no tracker IDs. Track the detections before passing them to `sv.LineZone` to count crossings under the `None` class key. ([#3076](https://github.com/roboflow/supervision/pull/3076))
    - `DetectionsSmoother.get_smoothed_detections()` returns every requested track when only some have masks, omitting masks in the combined result and retaining them in individual queries. `sv.DetectionsSmoother` releases superseded masks and isolates mutable output data from track history. ([#3039](https://github.com/roboflow/supervision/pull/3039), [#3107](https://github.com/roboflow/supervision/pull/3107))
    - In `0.32.3`, `sv.Detections.merge` documented and applied a crop of each dense mask to its `xyxy` box when merging dense and `sv.CompactMask` masks. The merge now keeps every dense-mask pixel, so `sv.DetectionsSmoother.get_smoothed_detections` no longer loses the mask of a track whose object moved outside its averaged box when another track carries a `CompactMask`. ([#3164](https://github.com/roboflow/supervision/pull/3164))

### 0.32.3

- **Detection**: oriented soft-NMS decays boxes by their rotated bodies, NMM and NMS keep precision at large coordinates and for float64 unions, and Ultralytics masks, 0-d indices and class-agnostic Transformers results load correctly.
    - `sv.Detections.with_soft_nms` now decays oriented-box detections by their rotated bodies (`data["xyxyxyxy"]`) instead of their axis-aligned envelope when masks are absent, like `with_nms` and `with_nmm`. Mask overlap takes precedence when both masks and oriented boxes are present. The `data["xyxyxyxy"]` array must be shaped `(N, 4, 2)` or `(N, 8)`; other shapes raise `ValueError`, where the field used to be ignored. The new `sv.oriented_box_soft_non_max_suppression` does the same for raw arrays. ([#3023](https://github.com/roboflow/supervision/pull/3023))
    - `sv.Detections.with_nmm`, `sv.Detections.with_nms`, `sv.Detections.with_soft_nms` and `sv.box_iou_batch` now preserve coordinate differences for narrow `int64` and `uint64` boxes at large coordinate origins above `2**53` when both box arrays are integer. Overlap scores are returned as floating-point values. `sv.Detections.with_nmm` also preserves integer coordinate dtypes on merged axis-aligned unions. Previously, converting coordinates to `float64` before subtracting corners collapsed distinct endpoints into zero-area boxes and caused overlapping detections to miss merging or suppression, while axis-aligned unions cast integer boxes to `float32`. ([#3057](https://github.com/roboflow/supervision/pull/3057))
    - `sv.Detections.with_nmm` retains float64 and wider floating precision when merging axis-aligned boxes. Large-origin boxes no longer collapse when the union was narrowed to float32. Float16 still widens to float32. ([#3053](https://github.com/roboflow/supervision/pull/3053))
    - `sv.Detections.from_ultralytics` now resizes binary uint8 masks in floating point before applying the 0.5 threshold, avoiding extra foreground pixels along mask edges. ([#3041](https://github.com/roboflow/supervision/pull/3041))
    - `sv.Detections` and `CompactMask` now accept a 0-d integer NumPy array, such as `np.array(1)` or `np.asarray(detections.confidence.argmax())`, as a row index and select the same row as the equivalent `int`, as NumPy does. `sv.Detections` raised `ValueError: xyxy must be a 2D np.ndarray`, or `TypeError: iteration over a 0-d array` when `data` held lists, or `TypeError: 'numpy.int64' object is not iterable` (`numpy.float64` for float arrays) when it held numeric NumPy arrays; a string array such as `class_name` still gave the `ValueError`. `CompactMask` raised `TypeError: iteration over a 0-d array`. ([#3034](https://github.com/roboflow/supervision/pull/3034))
    - `sv.Detections.from_transformers` now loads class-agnostic Transformers results, which carry no class labels, with `class_id=None`. SAM 3 `post_process_object_detection` and `post_process_instance_segmentation` results, which have no `labels` key, raised `KeyError: 'labels'`, and OWL-ViT and OWLv2 `post_process_image_guided_detection` results, whose `labels` is `None`, raised `AttributeError: 'NoneType' object has no attribute 'detach'`. SAM 3 instance masks keep their `(N, H, W)` shape. ([#3061](https://github.com/roboflow/supervision/pull/3061))
- **Tracking**: `sv.LineZone` and `sv.DetectionsSmoother` count a tracker ID repeated in one frame once.
    - `sv.LineZone` now treats a `tracker_id` repeated within one frame as one observation, keeping the first copy. Previously each copy counted separately, so a single frame could satisfy `minimum_crossing_threshold`, and copies on both sides of the line produced an in and an out from the same frame. ([#3015](https://github.com/roboflow/supervision/pull/3015))
    - `sv.DetectionsSmoother` now uses the first detection for each confirmed tracker ID per frame. Repeated IDs previously consumed multiple history slots and distorted the smoothed box and confidence. ([#3035](https://github.com/roboflow/supervision/pull/3035))

### 0.32.2

- **VLM parsing**: Qwen finds its detection array wherever it sits, Gemini keeps valid boxes and confidence, and DeepSeek-VL2 validates `resolution_wh`.
    - `sv.Detections.from_vlm` with `sv.VLM.QWEN_2_5_VL` or `sv.VLM.QWEN_3_VL` now finds the detection array wherever it sits in the reply. Previously bracketed text before it, such as `Boxes are in [x1, y1, x2, y2] format:`, or an earlier unrelated JSON array made the parser return no detections. The same holds when the array starts with `null` or `[]`, and brackets inside quoted strings no longer mislead the search in truncated or Python-literal replies. ([#3011](https://github.com/roboflow/supervision/pull/3011), [#3066](https://github.com/roboflow/supervision/pull/3066))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5`, `GOOGLE_GEMINI_3_6` or `GOOGLE_GEMINI_3_7` now skips an item whose `box_2d` cannot be converted to four finite coordinates or becomes non-finite when scaled, and keeps the valid detections from the same response. Float-convertible strings and booleans are accepted. ([#3005](https://github.com/roboflow/supervision/pull/3005))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5`, `GOOGLE_GEMINI_3_5`, `GOOGLE_GEMINI_3_6` or `GOOGLE_GEMINI_3_7` and a `classes` filter now keeps confidence when every kept detection has a score, even if an item removed by that filter has no `confidence`. Previously that one item set `confidence` to `None` for every detection. ([#3009](https://github.com/roboflow/supervision/pull/3009))
    - `sv.Detections.from_vlm(sv.VLM.DEEPSEEK_VL_2, ...)` now raises `ValueError` for a non-positive `resolution_wh` instead of returning mirrored or all-zero boxes. ([#3003](https://github.com/roboflow/supervision/pull/3003))
- **Detections and metrics**: empty masks anchor at the box center, threshold 0 no longer merges or matches disjoint boxes, `from_ncnn` takes Python scalars, and metric plots and mask mAP behave.
    - `sv.Detections.get_anchors_coordinates` with `sv.Position.CENTER_OF_MASS` now anchors a detection whose mask has no pixels at the center of its bounding box, for dense masks and `sv.CompactMask` alike, instead of the frame's top-left corner `(0, 0)`. The mask centroid of an empty mask is undefined and `sv.calculate_masks_centroids` reports `(0, 0)`, so a stationary object whose mask came out empty in one frame made `sv.LineZone` count a phantom crossing, made `sv.PolygonZone` report it in the zone when the zone contained the corner, and was drawn at the corner by `sv.DotAnnotator`, `sv.LabelAnnotator` and `sv.TraceAnnotator`. A batch with an empty mask returns floating-point anchors to preserve fractional and large box centers. Centroids of non-empty masks are unchanged, and `sv.calculate_masks_centroids` itself still returns `(0, 0)` for an empty mask. ([#2976](https://github.com/roboflow/supervision/pull/2976))
    - `sv.Detections.with_nmm`, `sv.box_non_max_merge`, `sv.mask_non_max_merge` and `sv.oriented_box_non_max_merge` with `threshold=0` (`iou_threshold=0`) no longer add a detection to a merge candidate when their overlap is zero. An overlap of exactly 0 satisfied `IoU >= 0`, so every detection of a class entered one merge group. For example, `with_nmm` turned three disjoint boxes into a single `[0, 0, 210, 210]` union box, while `with_nms(threshold=0)` kept all of them. Merging now needs a positive overlap, matching non-max suppression; results for thresholds above 0 are unchanged. ([#2972](https://github.com/roboflow/supervision/pull/2972))
    - `sv.match_detections` with `iou_threshold=0` no longer matches detections that do not overlap. A pair with an IoU of exactly 0 satisfied `IoU >= 0`, so boxes far apart were reported as matched; a match now needs a positive overlap. Results for thresholds above 0 are unchanged. ([#2992](https://github.com/roboflow/supervision/pull/2992))
    - Fixed `Detections.from_ncnn` to accept Python integer and float rectangle coordinates alongside NumPy scalars without raising `AttributeError`. ([#2982](https://github.com/roboflow/supervision/pull/2982))
    - Mask mean average precision now evaluates compact masks by their crops instead of expanding them to full-image arrays, including when only predictions or only targets use compact masks. COCO matching and crowd handling are unchanged. ([#3000](https://github.com/roboflow/supervision/pull/3000))
    - The `plot` methods of `sv.metrics` results and `plot_aggregate_metric_results` now leave the user's Matplotlib font family unchanged. They drew in monospace by setting `plt.rcParams["font.family"]` globally and then set it to `"sans-serif"`, so a family the user had configured, such as `"serif"`, was replaced for every later figure. The monospace font is now applied only while the plot is drawn. ([#2991](https://github.com/roboflow/supervision/pull/2991))

### 0.32.1

- **Boxes, images and paths**: integer sizes no longer overflow and Windows paths with non-ASCII characters work.
    - `sv.xyxy_to_xcycarh` now computes centers and dimensions of integer boxes without overflowing the input dtype, avoiding incorrect centers and aspect ratios for boxes spanning integer limits. ([#2966](https://github.com/roboflow/supervision/pull/2966))
    - `sv.resize_image` and `sv.letterbox_image` now handle NumPy integer target dimensions without overflowing aspect-ratio calculations or failing in the image backend. ([#2967](https://github.com/roboflow/supervision/pull/2967), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - On Windows, images whose path has characters outside ASCII, such as an accented, Cyrillic or CJK folder name, can now be read and written. OpenCV reads such a path in the ANSI code page, so `sv.DetectionDataset` raised `ValueError: Could not read image from path` when its images were loaded, and `as_yolo`, `as_coco`, `as_pascal_voc` and `sv.ImageSink` failed to save or wrote a file with a garbled name. When mapping succeeds, the file is mapped instead of loaded whole. If mapping fails, the fallback reads the whole file. ([#2963](https://github.com/roboflow/supervision/pull/2963), [#3058](https://github.com/roboflow/supervision/pull/3058))

### 0.32.0

- **Zones**: `sv.PolygonZone` counts entries and exits per class and measures dwell time, and the zone annotators accept a `coord_transform`.
    - `sv.PolygonZone` now counts tracked objects entering and leaving the zone, per `tracker_id`, and reports the current count per class. `in_count`, `out_count`, `in_count_per_class` and `out_count_per_class` match `sv.LineZone`; `current_count_per_class` needs no tracker. An object first seen inside has not entered, and detections with an invalid `tracker_id` are never counted. The new `minimum_crossing_threshold` ignores anchors flickering across the boundary, `max_absent_frames` keeps a track through short occlusions, and `reset()` clears all state. `trigger` and `current_count` are unchanged. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.PolygonZone.time_in_zone(detections)` returns how long each tracked object has been inside the zone, and `NaN` for objects not confirmed inside. `trigger` gains an optional `timestamp`, such as `frame_index / fps` or `time.monotonic()`; without one, dwell is measured in frames. A stay starts at a confirmed entry, or when an object is first seen inside, and ends at a confirmed exit, so boundary flicker and short absences do not interrupt it. `trigger` raises `ValueError` for a timestamp that is non-finite or earlier than the previous frame's. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - `sv.PolygonZone.occupancy_ratio` returns the share of zone pixels, from `0.0` to `1.0`, covered by the union of the detections, so overlapping detections count once. Each footprint is the detection's mask (dense or `sv.CompactMask`), else its oriented box in `data["xyxyxyxy"]`, else its axis-aligned box. Detections must use the pixel coordinates of the frame the zone was drawn on. ([#1667](https://github.com/roboflow/supervision/pull/1667))
    - `sv.PolygonZoneAnnotator.annotate` and `sv.LineZoneAnnotator.annotate` accept the same optional `coord_transform` as `trigger`, so zones, lines and their counts are drawn where they appear while the camera moves. A zone or line with a point mapped to a non-finite coordinate or beyond `2**20` pixels is skipped for that frame. ([#2760](https://github.com/roboflow/supervision/pull/2760))
    - `sv.LineZoneAnnotator(text_orient_to_line=True, text_centered=False)` now places the count labels of a horizontal line drawn left to right near its end, as for every other line. Such lines drew centered labels, so a one-pixel tilt, for example from camera motion, moved the labels along most of the line. ([#3021](https://github.com/roboflow/supervision/pull/3021))
    - The `time_in_zone` examples now use `sv.PolygonZone.time_in_zone` instead of their own timers, so dwell restarts when an object leaves a zone and comes back. Labels read `#<id> t=<seconds>s`. The README installs supervision from the cloned repository, because the scripts need an API newer than the latest release. ([#2770](https://github.com/roboflow/supervision/pull/2770), [#3021](https://github.com/roboflow/supervision/pull/3021))
    - The `examples/time_in_zone` file example `ultralytics_file_example.py` accepts `--output_video_path` to save the annotated video with `sv.VideoSink`, trying the `H264` codec and then `XVID`. It raises an error when no codec opens or when the path is the source video. ([#1964](https://github.com/roboflow/supervision/pull/1964))
- **Performance**: compact-mask area, mAR target selection, class remapping and dataset merging do less work.
    - `sv.CompactMask.area` now sums the foreground runs of many masks per NumPy reduction instead of making a Python call per mask, about 3–9× faster for 100 to 500 typical masks and about 2× for heavily fragmented ones. It also accumulates in int64, avoiding overflow for areas above the int32 limit with NumPy 1.x on Windows. ([#2744](https://github.com/roboflow/supervision/pull/2744))
    - `sv.metrics.MeanAverageRecall` selects targets by size before copying their rows. The size filter no longer copies every target mask for each range or fails on unused image metadata that cannot be deep-copied. ([#2953](https://github.com/roboflow/supervision/pull/2953))
    - `sv.Detections.remap_classes` skips repeated full-list scans when the target class names are unique, preserving the existing duplicate-name error. ([#2986](https://github.com/roboflow/supervision/pull/2986))
    - Dataset merging builds a class-name lookup per dataset instead of rescanning the merged class list for every class. ([#3017](https://github.com/roboflow/supervision/pull/3017))

### 0.31.6

- **Model connectors**: Transformers results load correctly.
    - `sv.Detections.from_transformers` now suggests the official [`rfdetr`](https://github.com/roboflow/rf-detr) package when a result has no recognized fields, and recommends it in the API documentation. Its `predict()` returns `sv.Detections` directly. ([#2921](https://github.com/roboflow/supervision/pull/2921))
    - `sv.Detections.from_transformers` now reads zero-shot detections from `post_process_grounded_object_detection`. Grounding DINO results raised `AttributeError: 'list' object has no attribute 'cpu'`; they now load with their matched phrases as class names and `class_id=None`. OWL-ViT, OWLv2 and OmDet-Turbo detections keep the text query index as `class_id` and now take their class names from `text_labels`, where `id2label=model.config.id2label` named them `LABEL_0`, `LABEL_1`. ([#2913](https://github.com/roboflow/supervision/pull/2913))
    - `sv.Detections.from_transformers` now reads RF-DETR instance segmentation results requested with `return_binary_maps=True`. Binary maps are now paired with `segments_info` by position; indexing them by segment id raised `IndexError` for RF-DETR, which numbers segments from 1. An empty `(0, H, W)` stack of binary maps now gives empty `(0, H, W)` masks instead of raising `ValueError`. ([#2912](https://github.com/roboflow/supervision/pull/2912))
    - `sv.Classifications.from_clip` and `sv.Classifications.from_timm` now accept bfloat16 model outputs, including mixed-precision inference, by returning their probabilities as float32. Other floating-point precisions stay unchanged for nonempty outputs; empty outputs use float32. ([#2894](https://github.com/roboflow/supervision/pull/2894))
- **Detections, tracking and zones**: smoothing, zone counting and box math in edge cases.
    - `sv.DetectionsSmoother` now returns detections with a negative `tracker_id` (tracks a tracker has not confirmed yet) unchanged instead of averaging them into one phantom box. Several unconfirmed detections in a frame shared one history, so they were averaged together and came back as a single row, e.g. two objects at `x=0` and `x=100` returned one box at `x=50`. For oriented boxes, unconfirmed corners remain intact; confirmed tracks without compatible corner history use their smoothed axis-aligned bounds. ([#2926](https://github.com/roboflow/supervision/pull/2926))
    - `sv.DetectionsSmoother` now returns all tracked boxes when only some smoothed tracks retain oriented corners. Such frames use the smoothed axis-aligned bounds for every track instead of raising a merge error. ([#2923](https://github.com/roboflow/supervision/pull/2923))
    - `sv.PolygonZone` now excludes negative subpixel anchors before rounding, so an anchor just outside the top or left edge cannot be counted as pixel zero. Direct and camera-mapped anchors use the same bounds check. ([#2924](https://github.com/roboflow/supervision/pull/2924))
    - `sv.xywh_to_xyxy` now promotes integer coordinates before adding widths and heights. A `uint8` box `[200, 20, 100, 40]` now becomes `[200, 20, 300, 60]`, preserving its 100-pixel crop instead of wrapping the right edge to 44. Integer inputs return `int64`, or `float64` when a corner exceeds its range; floating-point dtypes stay unchanged. ([#2922](https://github.com/roboflow/supervision/pull/2922))
    - `sv.move_masks` now computes slice bounds without integer overflow, so narrow integer offsets work with larger frames and shifts with no overlap return empty masks instead of raising errors. ([#2918](https://github.com/roboflow/supervision/pull/2918))
    - `sv.JSONSink` now preserves an exception raised inside a `with` block when writing or closing the JSON file also fails. The cleanup error is logged; it still propagates when the block succeeds. ([#2902](https://github.com/roboflow/supervision/pull/2902))

### 0.31.5

- **Detections, zones and metrics**: counting, overlap and sinks behave correctly in edge cases.
    - `sv.LineZone` now counts an object that is occluded while it crosses the line. By default, a tracker loses its stored side on the `max(30, minimum_crossing_threshold + 1)`th consecutive absent frame. To restore previous retention, pass `max_absent_frames=max(2, minimum_crossing_threshold + 1)`; this is 2 for the default crossing threshold. ([#2873](https://github.com/roboflow/supervision/pull/2873))
    - `sv.Detections.get_anchors_coordinates(sv.Position.CENTER_OF_MASS)` now returns an empty `(0, 2)` array for an empty batch without masks instead of raising `ValueError`, so annotators anchored at the center of mass no longer fail on a frame with no detections. A populated batch without masks still raises. ([#2877](https://github.com/roboflow/supervision/pull/2877))
    - `np.sum` now works on a `CompactMask`, with or without `axis`, and for valid arguments gives the same result as the dense mask, including `dtype`, `out`, `keepdims`, `initial`, `where` and NumPy integer axes such as `np.int64(1)`. It previously raised `TypeError`. `np.sum(mask, axis=(1, 2))` with no other argument still reads per-mask areas from RLE without decoding; invalid tuple axes are validated by NumPy. ([#2880](https://github.com/roboflow/supervision/pull/2880))
    - `sv.oriented_box_iou_batch` and OBB NMS and metrics now score rotated boxes with nearly collinear overlapping edges, and boxes with both sides far below one coordinate unit, correctly on OpenCV installs, where the IoU could be reported as 0 or 1. They now use the same exact clipper as the NumPy fallback, which is roughly 10x slower per candidate pair than the previous `cv2` call on OpenCV installs, so crowded scenes can take seconds. ([#2882](https://github.com/roboflow/supervision/pull/2882))
    - Oriented-box precision, recall, F1 and mean average recall now preserve corner precision before overlap matching and calculate floating-point areas in a local coordinate frame. Perfect predictions at large coordinate origins no longer become misses or enter incorrect object-size buckets. ([#2887](https://github.com/roboflow/supervision/pull/2887))
    - `sv.CSVSink` now preserves an exception raised inside a `with` block when cleanup raises an ordinary exception, such as a deferred-header write or file flush error. The cleanup exception is logged; when the block succeeds, cleanup exceptions still propagate. ([#2869](https://github.com/roboflow/supervision/pull/2869))

### 0.31.4

- **Detections, boxes and slicing**: edge cases no longer raise or drop data.
    - `sv.Detections.from_ultralytics` now preserves at least one content pixel per axis when restoring masks from thin letterboxed images, instead of passing an empty crop to image resizing. ([#2857](https://github.com/roboflow/supervision/pull/2857))
    - `sv.scale_boxes` can now retain representable output corners when opposite-sign floating-point coordinates overflow the intermediate box width, including float16 boxes spanning `-40000` to `40000` scaled by `0.5`. ([#2853](https://github.com/roboflow/supervision/pull/2853))
    - `sv.InferenceSlicer(compact_masks=True)` now preserves the dense masks on callback-owned detections, including results retained in a batch list. Sequential callbacks can reset and reuse their output buffers across tiles and batches without raising `AttributeError` after the first compact conversion. The slicer's output remains compact and keeps the same mask pixels. ([#2847](https://github.com/roboflow/supervision/pull/2847))
- **VLM parsing**: valid detections survive malformed or empty responses.
    - PaliGemma detection parsing now preserves punctuation in class labels such as `person (left)` and `cat/dog`, so class filtering no longer discards these detections after truncating their names. ([#2852](https://github.com/roboflow/supervision/pull/2852))
    - Qwen VLM parsing now skips malformed or non-finite bounding boxes while retaining valid detections from the same response, instead of raising during array construction or returning invalid coordinates. ([#2851](https://github.com/roboflow/supervision/pull/2851))
    - `sv.Detections.from_vlm` now returns an integer `class_id` when a Gemini 2.5, 3.5, 3.6 or 3.7 `classes` filter removes every detection, and when a DeepSeek-VL2 response has no detections. It was a `float64` array, so `np.bincount(detections.class_id)` or indexing a class-name array with it raised on such frames. ([#2839](https://github.com/roboflow/supervision/pull/2839))

### 0.31.2

- `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps the masks of a response when an item's `box_2d` leaves the 0-1000 range. Any coordinate above 1000 or below 0, even `1001`, raised `ValueError: could not broadcast input array` and discarded every detection in the response, while the same box parsed without a `mask`, and with `sv.VLM.GOOGLE_GEMINI_3_6`. The mask is now cropped to the part of its box inside the image, a box wholly outside the image gets an all-false mask, and `xyxy` is returned unclipped as before. Boxes inside the image produce identical masks. ([#2793](https://github.com/roboflow/supervision/pull/2793))
- **Overflow-safe boxes**: float16 and large integer coordinates no longer overflow.
    - `sv.scale_boxes` and `Detections.get_anchors_coordinates` now compute box centers without overflowing `float16` coordinates. A half-precision box from 40000 to 60000 previously scaled to `inf` and reported an `inf` center anchor; the midpoint now sums the corners before dividing and halves each corner only when that sum overflows. Centers whose corner sum fits the coordinate dtype are unchanged, including subnormal ones. ([#2787](https://github.com/roboflow/supervision/pull/2787))
    - `sv.DetectionsSmoother` preserves oriented-box corner alignment for float16 and large integer coordinates by comparing corner distances in float64 instead of the coordinate dtype, which overflowed or tied in float16 and narrow integer types. Integer coordinates beyond `2**53`, which float64 cannot represent exactly, can still tie during alignment and lose their low-order pixels in the float64 average. ([#2785](https://github.com/roboflow/supervision/pull/2785))
- Detections.select() now preserves scalar NumPy values in the data field, so selecting rows with a shared scalar label no longer raises an indexing error. ([#2769](https://github.com/roboflow/supervision/pull/2769))

### 0.31.1

- **Overflow-safe boxes**: half-precision and narrow-integer coordinates no longer overflow.
    - `Detections.box_area` and box-based `Detections.area` now compute `float16` coordinates in `float32`. Ordinary 256×256 boxes no longer overflow to infinity, tiny boxes retain nonzero areas, and area filtering works for half-precision detections. Integer and wider floating-point results retain their existing dtypes. ([#2764](https://github.com/roboflow/supervision/pull/2764))
    - `sv.metrics.MeanAveragePrecision` now computes box extents and areas without overflowing `float16` or narrow integer coordinate dtypes. Perfect large boxes no longer score `-1` or enter the wrong size bucket, and unmatched predictions are included or ignored according to their actual area. ([#2743](https://github.com/roboflow/supervision/pull/2743))
    - `sv.Detections.with_nmm` now computes area-weighted confidence without overflowing integer, float16 or float32 box extents. ([#2753](https://github.com/roboflow/supervision/pull/2753))

### 0.31.0

- `sv.PolygonZone.trigger` and `sv.LineZone.trigger` accept an optional per-frame `coord_transform`, which maps detection anchors into the frame the zone was drawn on before testing them, so counts stay attached to the scene while the camera moves. It is any object with `abs_to_rel` and `rel_to_abs`, typed by the new `sv.CoordinatesTransformation` protocol, such as the transformations returned by the `trackers` motion estimator. Only the in-zone and line-crossing checks change: drawing with `sv.PolygonZoneAnnotator` and `sv.LineZoneAnnotator` is unchanged, each zone expects transforms into one consistent reference frame, and `coord_transform=None`, the default, keeps current results. ([#2657](https://github.com/roboflow/supervision/pull/2657))
- Transformed `sv.PolygonZone` anchors just outside the mask remain outside even when rounding would move a fractional coordinate onto the edge pixel. ([#2657](https://github.com/roboflow/supervision/pull/2657))
- `sv.Detections.from_ultralytics` now removes letterbox padding using the rounded content dimensions. Fractional padding no longer shifts or truncates segmentation masks when restoring the original image resolution. ([#2739](https://github.com/roboflow/supervision/pull/2739))
- `sv.Detections` indexed with a Python list of booleans, such as `detections[[c == 0 for c in detections.class_id]]`, now selects list-valued `data` with the same mask as its arrays. The list was read as positions, so `True` and `False` became the indices `1` and `0`: an all-`True` mask returned the second item for every row (`["cat", "dog", "bird"]` became `["dog", "dog", "dog"]`), any other mask failed with `ValueError: Length of list for key ... must be ...`, and a list of `np.bool_` values raised `TypeError`. Integer lists, slices and NumPy index arrays are unchanged. ([#2737](https://github.com/roboflow/supervision/pull/2737)) Integer-list selection allocates only for requested rows, avoiding quadratic position-array allocation when the smoother selects rows repeatedly.
- `sv.move_boxes` and `InferenceSlicer` translations no longer wrap integer coordinates when an offset crosses the input dtype's bounds. A `uint8` box at `[250, 0, 255, 10]` shifted by `[10, 0]` previously became `[4, 0, 9, 10]`; translations now promote integer results to `int64`, or `float64` when the result exceeds the `int64` range, while floating-point behavior is unchanged. ([#2734](https://github.com/roboflow/supervision/pull/2734))
- `sv.Detections.box_aspect_ratio` now subtracts integer corners without overflow or loss of narrow widths at large coordinate origins. Floating-coordinate arithmetic and zero-height NaN results are unchanged. ([#2729](https://github.com/roboflow/supervision/pull/2729))
- Integer-coordinate bounding boxes and oriented bounding boxes now keep their correct object-size category when area arithmetic would overflow the input dtype. Size-specific metrics no longer classify a large `int32` object as small because its area wrapped to zero. ([#2713](https://github.com/roboflow/supervision/pull/2713))
- **Removed**: as scheduled for `supervision-0.31.0`: `sv.ByteTrack` (use `ByteTrackTracker` from the `trackers` package instead); the `supervision.keypoint` module (use `supervision.key_points`); `create_tiles` and `overlay_image` in `supervision.utils.image`; `ensure_cv2_image_for_annotation`, `ensure_pil_image_for_annotation`, and `ensure_cv2_image_for_processing` in `supervision.utils.conversion`; `validate_keypoint_confidence` and `validate_keypoints_fields` in `supervision.validators`; the `normalized_xyxy` argument of `sv.denormalize_boxes` (use `xyxy`); the `supervision.dataset.utils` import path for `sv.mask_to_rle`/`sv.rle_to_mask` (import from `supervision.detection.utils.converters` instead); `sv.LMM` and `Detections.from_lmm` (use `sv.VLM`/`Detections.from_vlm`); and the legacy `MeanAveragePrecision` in `supervision.metrics.detection` (use `supervision.metrics.mean_average_precision.MeanAveragePrecision`, exposed as `sv.metrics.MeanAveragePrecision`). See [Deprecated](../deprecated.md) for the full list. ([#2582](https://github.com/roboflow/supervision/pull/2582))
- **Google Gemini**: `sv.Detections.from_vlm` parses Gemini 3.6/3.7 and fixes Gemini 2.5/3.5 masks.
    - `sv.VLM.GOOGLE_GEMINI_3_6` and `sv.VLM.GOOGLE_GEMINI_3_7` — `sv.Detections.from_vlm` now parses the structured `{"boxes": [...]}` detection and segmentation format, including normalized polygon masks ([#2504](https://github.com/roboflow/supervision/pull/2504)).
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps the masks of the detections that pass the `classes` filter when an item removed by that filter has no mask. Previously a single maskless item anywhere in the response set `mask` to `None` for every detection. ([#2504](https://github.com/roboflow/supervision/pull/2504))
    - `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_5` or `sv.VLM.GOOGLE_GEMINI_3_5` now keeps a mask pixel only where Gemini's score exceeds `127` of `255`. Gemini returns masks as PNG probability maps (`0` to `255`) that Google's segmentation guide binarizes at `127`, but the parser kept every pixel above `0`. Any pixel with even a `1/255` chance joined the mask, as did every partly covered pixel blended by the bilinear resize to the box, growing each mask by half a mask pixel (scaled to the box) per side: a 4×4 mask with its middle 2×2 set, drawn into a 40×40 box, covered 900 pixels instead of 360. Masks that are only `0` and `255` at the size of their box load as before. (#2589)
- `sv.match_detections` now exposes the metrics matcher as a public primitive: given two `sv.Detections`, it returns one-to-one greedy IoU-matched pairs (with optional per-class filtering) as index arrays, plus the unmatched indices of each side ([#2557](https://github.com/roboflow/supervision/pull/2557)).
- `sv.VLM.KOSMOS_2` — `sv.Detections.from_vlm` now parses Kosmos-2 grounding results, the `(caption, entities)` pair returned by the model's `AutoProcessor.post_process_generation`. A phrase that grounds to several regions yields one detection per region, and `classes` filters the result and assigns `class_id` by index into that list, matching the other VLM connectors ([#1903](https://github.com/roboflow/supervision/pull/1903)).
- `sv.Detections` now validates `xyxy` boxes for finite numeric coordinates (no NaN/inf), raising a clear `ValueError` for non-finite or unsupported-dtype values instead of failing silently downstream ([#2503](https://github.com/roboflow/supervision/pull/2503)).
- `sv.Detections.from_vlm` now keeps `class_id` integer-typed when a `classes` filter removes every detection. The empty index array defaulted to `float64` for `sv.VLM.PALIGEMMA`, `sv.VLM.DEEPSEEK_VL_2` and `sv.VLM.GOOGLE_GEMINI_2_0`; `sv.VLM.QWEN_2_5_VL` and `sv.VLM.QWEN_3_VL` already pinned the dtype, and the rest now match them. Results with at least one surviving detection are unchanged. ([#2556](https://github.com/roboflow/supervision/pull/2556))

### 0.30.9

- `sv.Classifications.get_top_k` now raises `ValueError` for a negative `k`. It was passed to NumPy slicing, so `get_top_k(-1)` silently returned all but the lowest-confidence classification. `k=0` and `k` larger than the number of classifications are unchanged. ([#2695](https://github.com/roboflow/supervision/pull/2695))
- `sv.InferenceSlicer` now probes past leading empty batches before choosing threaded or sequential execution. Batched callbacks producing oriented boxes keep the sequential fallback and warning even when the first batch has no detections, as in the single-slice path. ([#2685](https://github.com/roboflow/supervision/pull/2685))
- `sv.DetectionsSmoother` now ages cached track history on frames without `tracker_id`, as it already does on tracked empty frames. Expired boxes and confidence scores no longer affect a returning track. Short gaps still preserve smoothing; untracked detections keep the existing warning and unchanged return value. ([#2676](https://github.com/roboflow/supervision/pull/2676))

### 0.30.8

- `sv.Detections.from_vlm` with `sv.VLM.QWEN_2_5_VL` or `sv.VLM.QWEN_3_VL` now recovers complete detections from a response cut off before its closing `]`, such as inside the last box's `bbox_2d` array or right after a complete object. The parser cut the text at its last `]`, which in a cut-off response can sit before the last complete object's closing `}`, so that object was dropped: two complete detections returned one. Recovery now reads the text before that cut, then the cut text if that fails. A `}` inside the cut-off object's label can still drop the detection before it. (#2666)
- `sv.Detections.get_anchors_coordinates` now computes axis-aligned midpoint anchors without integer overflow. Signed and unsigned boxes whose corner sums exceeded their dtype could place the anchor outside the box, affecting annotators and zone tools. Direct-corner, oriented-box and mask-centroid anchors are unchanged. ([#2660](https://github.com/roboflow/supervision/pull/2660))
- `sv.LineZoneAnnotator(text_orient_to_line=True)` no longer raises `TypeError: _flip() got an unexpected keyword argument 'flipCode'` without OpenCV for lines drawn right to left. The NumPy `cv2.flip` fallback now uses OpenCV's parameter names `src` and `flipCode`, and accepts any positive or negative flip code instead of raising `ValueError` for codes other than `0`, `1` and `-1`. Behavior with OpenCV is unchanged. ([#2659](https://github.com/roboflow/supervision/pull/2659))
- The Ultralytics, Inference and YOLO-NAS speed estimation examples now measure elapsed time from source-frame indices, as the RF-DETR example does. They divided the distance by the number of stored positions over the frame rate, which assumes a detection in every frame and counts N positions as N frame intervals instead of N - 1: a vehicle missed in one frame of three was reported about 44% too fast, and one detected in every frame about 4% too slow at 25 fps. Each position is now stored with its frame index, and speed is shown once the positions span at least half a second of source frames. The RF-DETR example is unchanged. ([#2654](https://github.com/roboflow/supervision/pull/2654))
- `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` now returns one detection per instance for `<REFERRING_EXPRESSION_SEGMENTATION>` and `<REGION_TO_SEGMENTATION>`. Florence-2 returns each instance as a list of polygons, one per connected region, and every polygon became its own detection, so an object split in two came back as two. An instance's polygons are now merged into one mask with one box around all of them. Single-polygon instances load as before. Polygons with fewer than three vertices are ignored, and an instance without a usable polygon is skipped instead of yielding an empty-mask detection or raising. ([#2648](https://github.com/roboflow/supervision/pull/2648))
- `sv.Detections.from_inference` now rounds polygon vertices to the nearest pixel before rasterising masks. Roboflow returns sub-pixel float vertices, and casting to `int` truncated them, moving each mask up and left by up to one pixel: a square with corners at 2.6 and 7.6 now fills rows and columns 3-8 instead of 2-7, as `from_coco`, `from_yolo`, `from_labelme` and `from_pascal_voc` load the same polygon. A NaN or infinite vertex raises `ValueError`, as in `from_coco`. RLE masks and box-only predictions are unchanged. ([#2649](https://github.com/roboflow/supervision/pull/2649))
- `sv.LineZone.trigger` now ages tracker crossing history on nonempty frames whose detections lack `tracker_id`, as it already does on empty frames. After enough untracked frames to expire a track, reusing its ID on the other side of the line no longer creates a false crossing; a shorter gap still preserves the track's crossing state. ([#2644](https://github.com/roboflow/supervision/pull/2644))

### 0.30.7

- `sv.Detections.from_transformers` now accepts the semantic segmentation output returned by Transformers processors with `return_segmentation_scores=True`. These outputs carry a `segmentation` class map and per-pixel `segmentation_scores`, but no `segments_info`; the adapter previously treated every dictionary with `segmentation` as an instance or panoptic result and raised `KeyError: 'segments_info'`. The class map now follows the same path as a bare semantic tensor, while per-pixel scores remain excluded from per-detection `confidence`. ([#2643](https://github.com/roboflow/supervision/pull/2643))

### 0.30.6

- `sv.DetectionsSmoother` no longer raises `ValueError: Conflicting metadata` when a track first appears on a different frame than an earlier one while detections carry per-frame `metadata` (e.g. the `source_image` attached by RF-DETR/`inference` connectors); the documented RF-DETR + tracker + smoother pipeline crashed as soon as a second object entered the video. Smoothed tracks are now built on their current-frame detection: `metadata` reflects the current frame, and `class_id`/`data` fields like `class_name` follow it instead of lagging up to `length - 1` frames behind a class change. `xyxy`, `confidence`, and oriented-box corners are still averaged as before. ([#2628](https://github.com/roboflow/supervision/pull/2628))
- `sv.LineZone.trigger` now ignores detections whose `tracker_id` is negative — the value trackers such as `ByteTrackTracker` from the `trackers` package report for an unconfirmed track. These are neither counted nor given crossing state; their `crossed_in`/`crossed_out` entries are always `False`. Previously every unconfirmed detection keyed under the same shared id, so distinct unconfirmed objects crossing on opposite sides read as one track oscillating, silently inflating `in_count`/`out_count` with crossings no confirmed track ever made. Confirmed tracks are counted exactly as before. ([#2623](https://github.com/roboflow/supervision/pull/2623))
- `sv.Detections.from_sam3` no longer drops SAM 3's PVS-format contour fragments with fewer than 3 vertices. Single points are now preserved directly and 2-point edges are rasterized as lines, so both contribute to the mask and bounding box. Polygons with 3+ vertices are unaffected. ([#2625](https://github.com/roboflow/supervision/pull/2625))

### 0.30.5

- `sv.InferenceSlicer` no longer raises when slices disagree on `metadata` (e.g. a `source_image` NumPy array attached per slice by RF-DETR/`inference`-package connectors), which previously crashed the merge. A mismatched key is now dropped from the merged result with a `SupervisionWarnings` warning naming it; `source_image` is the exception, reattached as the full input image rather than a single slice's tile. Also fixes two `Detections.__eq__` bugs: metadata holding `NaN` in a float array now compares equal to itself, and comparing a list-valued value against an ndarray-valued one returns `False` instead of raising `ValueError`. ([#2596](https://github.com/roboflow/supervision/pull/2596))
- `sv.LineZone.trigger` no longer counts a spurious crossing in the opposite direction when a tracker flickers to the far side of the line for fewer than `minimum_crossing_threshold` frames. With `minimum_crossing_threshold=2`, the side sequence `A,A,A,B,A,A,A` previously counted a crossing *into* `A` — the side the object never left — so three separated flickers gave `in_count=3` instead of `0`. Crossings are now measured against the last side a tracker was confirmed on rather than the oldest history entry; sustained crossings and `minimum_crossing_threshold=1` (the default) are unchanged. ([#2600](https://github.com/roboflow/supervision/pull/2600))

### 0.30.4

- `sv.Detections.from_transformers` now loads Transformers v5 `return_binary_maps=True` instance results (a `(num_instances, H, W)` stack), which the v5 path previously compared against each segment's `id` as if it were an id-map, producing a 4-D array that `mask_to_xyxy` rejected with `ValueError: too many values to unpack (expected 3)`. Each segment now indexes the stack at its own `id`, keeping full masks for overlapping instances; segment-id-map results are unchanged. (#2576)
- `sv.Detections.from_transformers` no longer crashes on a Transformers v4 panoptic result with no segments — `post_process_panoptic`'s empty `segments_info` produced a `(0,)` mask array instead of `(0, H, W)`, and `mask_to_xyxy` raised `ValueError: not enough values to unpack (expected 3, got 1)`. The path now builds a `(0, H, W)` mask stack and an integer `class_id`, matching the v5 paths, and yields empty `Detections`. (#2571)

### 0.30.3

- `sv.Detections.from_ultralytics` now assigns the placeholder class ID `0` to every mask in a masks-only result. Previously the placeholder IDs were sequential (`0`, `1`, `2`, ...) despite every mask belonging to the same image. Results that carry boxes keep their real class IDs and are unaffected ([#2566](https://github.com/roboflow/supervision/pull/2566)).
- `sv.pad_boxes` now computes integer-coordinate padding without overflow or unsigned casting errors. Integer inputs are promoted to `int64`, with a `float64` fallback only when padded coordinates exceed its range; floating-point inputs retain their dtype. Padding can extend boxes below zero or above the input dtype's maximum without wrapping their coordinates, while ordinary integer boxes remain compatible with annotation renderers ([#2565](https://github.com/roboflow/supervision/pull/2565)).
- `sv.LineZone` no longer consumes the `triggering_anchors` iterable during validation. The parameter is typed `Iterable[Position]`, but the emptiness check ran `list()` over the caller's object and stored the original, so a generator or `map` (the natural way to build anchors from a config file) was left exhausted and the first `trigger()` call raised `ValueError: operands could not be broadcast together with shapes (0,) (2,)`. The anchors are now materialized once, matching `sv.PolygonZone`. `LineZone.triggering_anchors` is therefore always a fresh `list`, distinct from the caller's object: mutating the caller's list after construction no longer affects the zone, and the default's observable type is `list`, not `tuple` (#2561).
- `sv.PolygonZone` now rejects a polygon with fewer than three vertices, or one that is not of shape `(N, 2)`, instead of building a zone that can never trigger. One or two vertices enclose no area, so the zone mask came out as a single pixel or a bare line and every detection tested against it read as outside — indistinguishable from a correctly configured zone that simply saw nothing. Zero vertices raised `zero-size array to reduction operation maximum` from NumPy rather than naming the problem. The three-vertex minimum matches `MIN_POLYGON_POINT_COUNT`, which `sv.mask_to_polygons` already enforces when producing polygons ([#2554](https://github.com/roboflow/supervision/pull/2554)).
- `sv.Detections.from_vlm` now orders each parsed box's corners, so a model that emits a corner pair backwards no longer produces an `xyxy` row with `x_min > x_max`. Every VLM parser passed such a row straight through, and nothing downstream caught it: `sv.box_iou_batch` clamps intersection widths at zero, so the box scored an IoU of `0.0` against itself — surviving NMS as a duplicate and counting as a total miss in mAP — while `sv.Detections.box_area` reported a plausible positive value, because negating both sides leaves their product positive. Correctly ordered boxes, their dtypes included, are unchanged ([#2554](https://github.com/roboflow/supervision/pull/2554)).
- `sv.TraceAnnotator.annotate` no longer raises `ValueError: The `tracker_id` field is missing` for a frame with no detections. An empty `sv.Detections` carries no `tracker_id`, so the documented per-frame annotate loop crashed on the first empty frame for every tracker except `sv.ByteTrack`, which works around it by returning an empty `tracker_id` array. Such a frame now draws nothing and still advances `sv.Trace`'s frame counter, keeping `trace_length` a window over elapsed frames: pruning fires on the next frame that carries detections, and only once the frames stored in the trace outnumber `trace_length`, so a track that had filled the window before a long gap starts a fresh trail instead of being joined to its pre-gap one. Detections that contain boxes but no `tracker_id` still raise, as before ([#2539](https://github.com/roboflow/supervision/pull/2539)).
- `sv.scale_boxes` now calculates box centers and scaled dimensions using overflow-safe arithmetic, preventing integer overflow and coordinate wrap-around for integer-coordinate bounding boxes (e.g. large `int32` or `uint16` coordinates) ([#2540](https://github.com/roboflow/supervision/issues/2540)).
- `sv.scale_boxes` now preserves exact integer intermediates until its final float64 conversion for 64-bit coordinates beyond `2**53`, preventing scaled-corner rounding errors while retaining a vectorized fast path for exactly representable integer coordinates ([#2541](https://github.com/roboflow/supervision/pull/2541)).

### 0.30.2

- `sv.xcycwh_to_xyxy` no longer truncates coordinates for integer input arrays. Half of an odd width or height is fractional, and the previous implementation wrote those values into a copy of the integer input, silently rounding them; the converted boxes keep half-pixel corners when the calculation is exact in `float64`. It can represent half-pixel coordinates below `2**52` in magnitude and whole-pixel coordinates up to `2**53`.
- `sv.denormalize_boxes` no longer truncates coordinates for integer input arrays. Scaling now multiplies by a floating-point factor so integer normalized coordinates (for example VLM boxes quantized to `0..1000`) map to exact absolute pixel values instead of being silently rounded down.
- `sv.Detections.box_area` (and therefore `sv.Detections.area` for axis-aligned boxes) now computes integer-coordinate box areas in `float64`, preventing integer overflow for large boxes (e.g. an `int32` `50000 x 50000` box previously wrapped to a negative area).
- `sv.InferenceSlicer` now merges slice results in source order when `thread_workers > 1`, restoring the ordering guarantee its docstring documents. Results were previously collected in thread-completion order, so the row order of the returned `Detections` — and, for tied confidences, which overlapping box survived `with_nms`/`with_nmm` — varied between runs on identical input. Both the per-slice and `batch_size > 1` paths are affected ([#2517](https://github.com/roboflow/supervision/pull/2517)).

### 0.30.1

- RF-DETR example scripts (`rfdetr_example.py`) added to the `count_people_in_zone`, `heatmap_and_track`, `speed_estimation`, `tracking`, and `traffic_analysis` bundled examples ([#2497](https://github.com/roboflow/supervision/pull/2497)).
- `sv.box_iou` now raises `TypeError` for complex-valued box coordinates instead of silently discarding the imaginary part ([#2485](https://github.com/roboflow/supervision/pull/2485)).
- Performance: `DetectionsSmoother.update_with_detections` now checks active tracker IDs via set membership instead of scanning per tracked object ([#2496](https://github.com/roboflow/supervision/pull/2496)). No output changes.
- RF-DETR speed estimation now measures elapsed source-frame intervals, including gaps when tracked detections are temporarily missed.
- `sv.Detections.area` and `sv.oriented_box_iou_batch` now translate oriented-box coordinates to local origins before floating-point area/intersection math, preserving differences representable by the input dtype and preventing self-IoU collapse for large-coordinate inputs (e.g. geospatial or stitched frames).
- `sv.Detections.with_nmm` now translates oriented-box corners to a local origin with exact integer arithmetic before merging, preventing unsigned-integer wrap-around (e.g. `uint16`/`uint64` coordinates) from corrupting both the merged extent and the winner's orientation angle.
- `DetectionsSmoother` now keeps oriented-box corners aligned with smoothed `xyxy` geometry, including rotated tracks and mixed metadata windows.
- `sv.box_iou` now calculates overlap in `float64`, preventing `int32` area overflow for large boxes. For realistic coordinate magnitudes (below 2^53), its scalar result now matches `sv.box_iou_batch`; `box_iou_batch` still casts to `float64` before subtracting, so the two can diverge above that threshold.
- `sv.list_files_with_extensions` no longer includes directories when listing all files without an extension filter.

### 0.30.0

- `sv.VLM.GOOGLE_GEMINI_3_5` — `sv.Detections.from_vlm` now parses Google Gemini 3.5 output (detection and segmentation), reusing the Gemini 2.5 JSON format (`box_2d` + `label`, optional `mask`/`confidence`).
- `Detections.from_inference(compact_masks=True)` — opt-in compact mask representation for Roboflow/Inference segmentation results; masks are cropped to detector bounding boxes ([#2367](https://github.com/roboflow/supervision/pull/2367))
- `sv.HeatMapAnnotator` now exposes a `reset()` method to clear accumulated heat, so a single annotator instance can be reused across independent streams without carrying over heat from a previous stream. `sv.TraceAnnotator` and `sv.DetectionsSmoother` gain the same `reset()` method for interface consistency, clearing their accumulated per-track history ([#2418](https://github.com/roboflow/supervision/pull/2418)).
- **Soft-NMS**: `sv.box_soft_non_max_suppression`, `sv.mask_soft_non_max_suppression`, and `sv.Detections.with_soft_nms(sigma, class_agnostic, score_threshold)` decay the confidence of overlapping detections instead of discarding them outright ([#1624](https://github.com/roboflow/supervision/pull/1624)).
- `sv.PolygonZone(require_all_anchors: bool = True)` — toggle between requiring every configured anchor point inside the zone (previous, default behavior) and counting a detection as soon as any anchor point is inside ([#2272](https://github.com/roboflow/supervision/pull/2272)).
- `sv.InferenceSlicer(batch_size=...)` — batches multiple image slices into a single callback invocation instead of one call per slice; `batch_size=1` preserves the existing single-image callback contract ([#1239](https://github.com/roboflow/supervision/pull/1239)).
- `sv.WindowedRasterDataset` — public class backing `sv.InferenceSlicer`'s windowed rasterio reads for tiled GeoTIFF inference ([#2281](https://github.com/roboflow/supervision/pull/2281)).
- `AREA_DATA_FIELD` config constant (`"area"`) for storing per-detection area metadata in `detections.data` ([#2428](https://github.com/roboflow/supervision/pull/2428)).
- `sv.denormalize_boxes` and `sv.xyxyxyxy_to_xyxy` are now exported from the top-level `supervision` namespace (previously importable only from their submodules).
- **Breaking**: `sv.mask_non_max_merge` now computes exact mask overlap at the original mask resolution and ignores the deprecated `mask_dimension` parameter. Code that relied on downscaled mask overlap should recalibrate thresholds. Passing `overlap_metric` or `mask_dimension` positionally is deprecated in `0.30.0` and removed in `0.33.0`: the values are still honored (a positional `overlap_metric` still takes effect) but a `DeprecationWarning` is now emitted — pass both by keyword to silence it. More than five positional arguments raises `TypeError` ([#2400](https://github.com/roboflow/supervision/pull/2400)).
- **Breaking**: Performance [#2383](https://github.com/roboflow/supervision/pull/2383): `sv.Detections.merge()` on mixed dense `ndarray` + `CompactMask` inputs now returns a `CompactMask` instead of a dense `ndarray`. Previously (0.29.0/0.29.1) the mixed path fell back to `np.vstack`, allocating a full `(N, H, W)` array; the new path converts dense inputs to `CompactMask` without materialising the full stack (~2 500× less peak memory, ~13× faster on 1080p / 40 detections). Code that checks `isinstance(merged.mask, np.ndarray)` or calls bare ndarray methods (`.astype`, `.reshape`, `.ravel`) on a mixed-merge result will need to be updated. The all-dense path is unchanged and still returns `ndarray`. **This only affects code that explicitly merges a `CompactMask`-carrying `Detections` object with a dense-mask one via `sv.Detections.merge(...)` yourself** — `InferenceSlicer`, `DetectionsSmoother`, and `with_nms`/`with_nmm` always merge type-homogeneous lists internally and are unaffected.
- **Changed**: delayed `sv.ByteTrack`, `supervision.keypoint`, `normalized_xyxy` for `sv.denormalize_boxes`, and `supervision.dataset.utils` RLE compatibility removals from `supervision-0.30.0` to `supervision-0.31.0` so the deprecated APIs keep a full transition window ([#2415](https://github.com/roboflow/supervision/pull/2415)).
- **Fixed**: `sv.Detections.from_inference` no longer raises `TypeError` when the Inference package returns a mixed batch where only some predictions carry a `tracker_id`. `detections.tracker_id` is `None` for the full result in that case; fully-tracked and fully-untracked batches are unchanged. ([#2353](https://github.com/roboflow/supervision/pull/2353))
- `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `sv.VLM.GOOGLE_GEMINI_2_5`, and `sv.VLM.GOOGLE_GEMINI_3_5` now salvages the valid entries from a partially malformed JSON array (e.g. a single object with a syntax error) instead of discarding the whole response.
- Geometry-aware IoU dispatch now powers the deprecated `merge_inner_detections_objects`, so overlapping axis-aligned envelopes no longer merge oriented boxes whose true OBB IoU is below the threshold ([#2374](https://github.com/roboflow/supervision/pull/2374)).
- `sv.box_iou_batch` now upcasts box corners to `float64` before computing areas and intersections, and returns `float32`. This fixes integer-dtype overflow (e.g. `int32` coordinates around `50_000` could wrap to a negative area and produce an incorrect `0.0` IoU) and gives full `float64` precision to callers passing `float64`/`int64` coordinates directly. It does not recover precision already lost when coordinates are stored as `float32` before the call (e.g. `Detections.xyxy`, which is `float32` throughout the library); such callers must upcast their own arrays to `float64`/`int64` first. Results for small-coordinate inputs are unchanged ([#2418](https://github.com/roboflow/supervision/pull/2418)).
- `import supervision` no longer surfaces the deprecated `ByteTrack` warning; the top-level tracker alias now resolves lazily when accessed explicitly.
- `sv.Classifications.from_timm` now softmaxes model logits before exposing confidence scores, matching `sv.Classifications.from_clip` and keeping timm confidences on a normalized probability scale. Thresholds calibrated against raw logits may need retuning.
- `sv.ByteTrack` no longer mutates input `Detections` while assigning tracker IDs. It now keeps detections at the activation-threshold boundary eligible for matching, avoids impossible new-track thresholds above score `1.0`, ignores invalid zero-area/non-finite tensor boxes before Kalman updates, and does not emit unconfirmed `-1` IDs from first-frame tensor updates.
- **Fixed**: `sv.Detections.get_anchors_coordinates` now uses oriented bounding box corners (`data["xyxyxyxy"]`) when OBB data is present, instead of falling back to the axis-aligned envelope. Anchors on rotated detections now lie on the oriented body rather than drifting to the envelope. Non-OBB detections and `Position.CENTER_OF_MASS` (which requires a mask) are unaffected. ([#2382](https://github.com/roboflow/supervision/pull/2382))
- `sv.Detections.from_tensorflow` now scales bounding boxes by the correct image axes ([#2360](https://github.com/roboflow/supervision/pull/2360)).
- `sv.Detections.from_inference` keeps mask arrays aligned with `xyxy` when only some predictions in a batch carry segmentation data ([#2362](https://github.com/roboflow/supervision/pull/2362)).
- **Replaced**: a deprecated 2-D `np.cross` call with an explicit determinant computation internally; no behavior change for callers ([#2386](https://github.com/roboflow/supervision/pull/2386)).

### 0.29.1

- **Fixed**: `sv.Detections.from_vlm` with `sv.VLM.GOOGLE_GEMINI_2_0`, `sv.VLM.GOOGLE_GEMINI_2_5`, and `sv.VLM.QWEN_2_5_VL` no longer raises when the model returns valid JSON of the wrong shape (non-list top-level or non-dict elements). A non-string or malformed `"mask"` value in Gemini 2.5 output no longer triggers `AttributeError`; a mask without the `data:image/png;base64,` prefix, with base64 that fails to decode or with bytes Pillow cannot decode as an image falls back to an empty mask, keeping `xyxy`, `confidence`, and `masks` arrays aligned. ([#2342](https://github.com/roboflow/supervision/pull/2342))
- **Fixed**: [`sv.DetectionsSmoother`](https://supervision.roboflow.com/latest/detection/tools/smoother/#supervision.detection.smoother.DetectionsSmoother) no longer raises when smoothing detections without `confidence`. Confidence is now averaged over the frames that carry it; when tracks in the same frame disagree on confidence presence, `confidence` is set to `None` for all smoothed detections. ([#2333](https://github.com/roboflow/supervision/pull/2333))

### 0.29.0

- **Added**: new cookbook **Oriented Bounding Boxes** showing how an oriented box differs from an axis-aligned one on a marina of boats: DOTA-pretrained detection, the effect on [`with_nms`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nms) and [`Detections.area`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.area), and YOLO OBB dataset export. ([#2314](https://github.com/roboflow/supervision/pull/2314))
- **Fixed**: [`sv.Detections.area`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.area) now returns the rotated body's area for detections carrying `data["xyxyxyxy"]` (oriented box corners) instead of the area of the derived axis-aligned bounding box, which overestimates by up to ~2x at 45° rotation. Affects annotator z-ordering inside [`MaskAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.MaskAnnotator) and [`HaloAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.HaloAnnotator), and any user code that filters or sorts OBB detections by area. The mask path and the non-OBB AABB fallback are unchanged. ([#2306](https://github.com/roboflow/supervision/pull/2306))
- **Added**: [`sv.oriented_box_non_max_suppression`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_non_max_suppression) and [`sv.oriented_box_non_max_merge`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_non_max_merge) for performing NMS and NMM directly on oriented bounding boxes using oriented-box IoU instead of axis-aligned IoU. ([#2303](https://github.com/roboflow/supervision/pull/2303))
- **Added**: [`sv.xyxyxyxy_to_xyxy`](https://supervision.roboflow.com/0.29.0/detection/utils/boxes/#supervision.detection.utils.boxes.xyxyxyxy_to_xyxy) — vectorised utility that converts oriented bounding box corners `(N, 4, 2)` to axis-aligned bounding boxes `(N, 4)`. ([#2312](https://github.com/roboflow/supervision/pull/2312))
- **Changed**: [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nms) and [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nmm) now use oriented-box IoU when `data["xyxyxyxy"]` coordinates are present, instead of axis-aligned box IoU. Callers relying on the previous axis-aligned behaviour should remove `data["xyxyxyxy"]` before calling, or recalibrate any IoU thresholds. ([#2303](https://github.com/roboflow/supervision/pull/2303))
- **Changed**: [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.with_nmm) now computes the merged oriented bounding box as the tightest rectangle at the winner's orientation enclosing all corners from every detection in a merge group. ([#2312](https://github.com/roboflow/supervision/pull/2312))
- **Changed**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.29.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) now detects OBB outputs from callbacks and automatically falls back to sequential processing to avoid thread-safety issues when `thread_workers > 1`. ([#2256](https://github.com/roboflow/supervision/pull/2256))
- **Fixed**: [`sv.oriented_box_iou_batch`](https://supervision.roboflow.com/0.29.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.oriented_box_iou_batch) now computes exact IoU via convex polygon intersection (`cv2.intersectConvexConvex`) and uses an axis-aligned bounding box envelope gate to skip pairs that cannot overlap, improving both accuracy and performance. Previously, rasterization on a discrete grid was used, which assumed square dimensions and introduced quantisation noise. ([#2282](https://github.com/roboflow/supervision/pull/2282), [#2317](https://github.com/roboflow/supervision/pull/2317))
- **Fixed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.from_vlm) no longer returns `None` for `class_id` on empty VLM parses; now returns an empty int ndarray. ([#2239](https://github.com/roboflow/supervision/pull/2239))
- **Fixed**: [`sv.Detections.from_inference`](https://supervision.roboflow.com/0.29.0/detection/core/#supervision.detection.core.Detections.from_inference) now preserves `class_name` as a string-dtype array when predictions are empty. ([#2270](https://github.com/roboflow/supervision/pull/2270))
- **Fixed**: File extension filters now normalize casing (e.g. `.JPG` matches `.jpg`). ([#2298](https://github.com/roboflow/supervision/pull/2298))

### 0.28.0

- **Added**: [`sv.Detections.from_inference`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.from_inference) now supports compressed COCO RLE masks. Inference responses with `rle` or `rle_mask` fields containing a compressed counts string (as produced by `pycocotools`) are decoded directly into binary masks, avoiding a lossy polygon round-trip. ([#2178](https://github.com/roboflow/supervision/pull/2178))
- **Added**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/#supervision.detection.inference.inference_slicer.InferenceSlicer) now emits a warning when detections returned by the callback fall outside the tile boundaries, helping catch coordinate-system bugs in custom callbacks. ([#2186](https://github.com/roboflow/supervision/pull/2186))
- **Added**: New [`sv.Detections.from_sam3()`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.from_sam3) classmethod parses SAM3 PCS (text-prompted) and PVS (visual-prompted video segmentation) response formats into a standard `sv.Detections`, both from the local `inference` package and from Roboflow-hosted server responses. ([#2103](https://github.com/roboflow/supervision/pull/2103), [#2152](https://github.com/roboflow/supervision/pull/2152))
- **Added**: The library now uses Python's `logging` module instead of `print` for diagnostic output. Messages are emitted under the `supervision` logger so applications can capture, filter, or silence them through standard `logging` configuration. ([#2154](https://github.com/roboflow/supervision/pull/2154))
- **Fixed**: [`sv.Detections.is_empty()`](https://supervision.roboflow.com/latest/detection/core/#supervision.detection.core.Detections.is_empty) now returns `True` for detections filtered down to zero rows, even when `tracker_id` is an empty array. Previously this case incorrectly returned `False`. ([#2209](https://github.com/roboflow/supervision/pull/2209))
- **Fixed**: Extreme memory usage when loading OBB (oriented bounding box) datasets, caused by allocating full-image masks for each rotated box, has been resolved. ([#2187](https://github.com/roboflow/supervision/pull/2187))
- **Fixed**: [`sv.PolygonZone`](https://supervision.roboflow.com/latest/detection/tools/polygon_zone/) no longer double-counts the same object when multiple zones overlap. Detection bounding boxes were incorrectly clipped to each zone's ROI before anchor computation, causing the same detection to appear at a different anchor point in each zone; anchor is now computed from the original bounding box so containment is independent per zone. ([#1991](https://github.com/roboflow/supervision/pull/1991))
- **Fixed**: [`sv.LineZone`](https://supervision.roboflow.com/latest/detection/tools/line_zone/) no longer mis-attributes crossings when a tracker reuses the same `tracker_id` across different classes. Class-aware bookkeeping prevents a new object from inheriting another class's prior crossing state. ([#1868](https://github.com/roboflow/supervision/pull/1868))
- **Fixed**: `sv.ByteTrack` now preserves externally assigned `tracker_id` values instead of overwriting them with internal ids on the first update. ([#1364](https://github.com/roboflow/supervision/pull/1364))
- **Deprecated**: `sv.ByteTrack` is deprecated in favour of `ByteTrackTracker` from the external [`trackers`](https://pypi.org/project/trackers/) package (`pip install trackers`). The update method is renamed from `update_with_detections()` to `update()`. Removal is now planned for `supervision-0.31.0`. ([#2215](https://github.com/roboflow/supervision/pull/2215))
- **Deprecated**: `normalized_xyxy` argument in [`sv.denormalize_boxes`](https://supervision.roboflow.com/latest/detection/utils/boxes/#supervision.detection.shapes.boxes.denormalize_boxes) renamed to `xyxy`. Passing `normalized_xyxy=` now emits a `FutureWarning`; support will be removed in `supervision-0.31.0`.

### 0.27.0

- **Added**: [`sv.xyxy_to_mask`](https://supervision.roboflow.com/0.27.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_mask) to convert bounding boxes into 2D boolean masks, where each mask corresponds to a single box. ([#2006](https://github.com/roboflow/supervision/pull/2006))
- **Added**: [`sv.edit_distance`](https://supervision.roboflow.com/0.27.0/detection/utils/vlms/#supervision.detection.utils.vlms.edit_distance) for Levenshtein distance between two strings. Supports insert, delete, and substitute operations. ([#1912](https://github.com/roboflow/supervision/pull/1912))
- **Added**: [`sv.fuzzy_match_index`](https://supervision.roboflow.com/0.27.0/detection/utils/vlms/#supervision.detection.utils.vlms.fuzzy_match_index) to find the first close match in a list using edit distance. ([#1912](https://github.com/roboflow/supervision/pull/1912))
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) and legacy `from_lmm` now support Qwen3 VL via `vlm=sv.VLM.QWEN_3_VL`. ([#2015](https://github.com/roboflow/supervision/pull/2015))
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) and legacy `from_lmm` now support DeepSeek VL 2 via `vlm=sv.VLM.DEEPSEEK_VL_2`. ([#1884](https://github.com/roboflow/supervision/pull/1884))
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections.from_vlm) now parses Qwen 2.5 VL outputs more robustly and handles incomplete or truncated JSON responses. ([#2015](https://github.com/roboflow/supervision/pull/2015))
- **Changed**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.27.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) now uses a new offset generation logic that removes redundant tiles and aligns borders cleanly, shortening inference time without hurting detection quality. ([#2014](https://github.com/roboflow/supervision/pull/2014))
- **Changed**: [`sv.Detections`](https://supervision.roboflow.com/0.27.0/detection/core/#supervision.detection.core.Detections) now includes a `box_aspect_ratio` property for vectorized aspect ratio computation, useful for filtering detections based on box shape. ([#2016](https://github.com/roboflow/supervision/pull/2016))
- **Changed**: Improved the performance of [`sv.box_iou_batch`](https://supervision.roboflow.com/0.27.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou_batch), approximately 2x to 5x faster on internal benchmarks. ([#2001](https://github.com/roboflow/supervision/pull/2001))
- **Changed**: [`sv.denormalize_boxes`](https://supervision.roboflow.com/0.27.0/detection/utils/boxes/#supervision.detection.utils.boxes.denormalize_boxes) now accepts arrays of shape `(N, 4)` and returns a batch of absolute pixel coordinates.

!!! failure "Removed"

    Removed the deprecated `overlap_ratio_wh` argument from `sv.InferenceSlicer`. Use the pixel based `overlap_wh` argument to control slice overlap.

!!! info "Tip"

    Convert your old ratio based overlap to pixel based overlap by multiplying each ratio by the slice dimensions.

### 0.26.1

- **Fixed**: `match_metric` support for [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.26.1/detection/core/#supervision.detection.core.Detections.with_nms). ([#1901](https://github.com/roboflow/supervision/pull/1901))

### 0.26.0

- **Added**: Support for the IOS (Intersection over Smallest) overlap metric that measures how much of the smaller object is covered by the larger one in [`sv.Detections.with_nms`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.with_nms), [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.with_nmm), [`sv.box_iou_batch`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou_batch), and [`sv.mask_iou_batch`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.mask_iou_batch). ([#1774](https://github.com/roboflow/supervision/pull/1774))
    ```python
    import numpy as np
    import supervision as sv

    boxes_true = np.array([[100, 100, 200, 200], [300, 300, 400, 400]])
    boxes_detection = np.array([[150, 150, 250, 250], [320, 320, 420, 420]])

    sv.box_iou_batch(
        boxes_true=boxes_true,
        boxes_detection=boxes_detection,
        overlap_metric=sv.OverlapMetric.IOU,
    )

    # array([[0.14285714, 0.        ],
    #        [0.        , 0.47058824]])

    sv.box_iou_batch(
        boxes_true=boxes_true,
        boxes_detection=boxes_detection,
        overlap_metric=sv.OverlapMetric.IOS,
    )

    # array([[0.25, 0.  ],
    #        [0.  , 0.64]])
    ```
- **Added**: [`sv.box_iou`](https://supervision.roboflow.com/0.26.0/detection/utils/iou_and_nms/#supervision.detection.utils.iou_and_nms.box_iou) that efficiently computes the Intersection over Union (IoU) between two individual bounding boxes. ([#1874](https://github.com/roboflow/supervision/pull/1874))
- **Added**: [`sv.xyxy_to_xcycarh`](https://supervision.roboflow.com/0.26.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_xcycarh) function to convert bounding box coordinates from `(x_min, y_min, x_max, y_max)` into measurement space to format `(center x, center y, aspect ratio, height)`, where the aspect ratio is `width / height`. ([#1823](https://github.com/roboflow/supervision/pull/1823))
- **Added**: [`sv.xyxy_to_xywh`](https://supervision.roboflow.com/0.26.0/detection/utils/converters/#supervision.detection.utils.converters.xyxy_to_xywh) function to convert bounding box coordinates from `(x_min, y_min, x_max, y_max)` format to `(x, y, width, height)` format. ([#1788](https://github.com/roboflow/supervision/pull/1788))
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes and segmentation masks from responses generated by [Google Gemini models](https://ai.google.dev/gemini-api/docs/vision). ([#1792](https://github.com/roboflow/supervision/pull/1792))
    ````python
    import supervision as sv

    gemini_response_text = (
        "```json\n"
        "    [\n"
        '        {"box_2d": [543, 40, 728, 200], "label": "cat", "id": 1},\n'
        '        {"box_2d": [653, 352, 820, 522], "label": "dog", "id": 2}\n'
        "    ]\n"
        "```"
    )

    detections = sv.Detections.from_vlm(
        sv.VLM.GOOGLE_GEMINI_2_5,
        gemini_response_text,
        resolution_wh=(1000, 1000),
        classes=["cat", "dog"],
    )

    detections.xyxy
    # array([[ 40., 543., 200., 728.], [352., 653., 522., 820.]])

    detections.data
    # {'class_name': array(['cat', 'dog'], dtype='<U3')}

    detections.class_id
    # array([0, 1])
    ````
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes from responses generated by [Moondream](https://github.com/vikhyat/moondream). ([#1878](https://github.com/roboflow/supervision/pull/1878))
    ```python
    import supervision as sv

    moondream_result = {
        "objects": [
            {
                "x_min": 0.5704046934843063,
                "y_min": 0.20069346576929092,
                "x_max": 0.7049859315156937,
                "y_max": 0.3012596592307091,
            },
            {
                "x_min": 0.6210969910025597,
                "y_min": 0.3300672620534897,
                "x_max": 0.8417936339974403,
                "y_max": 0.4961046129465103,
            },
        ]
    }

    detections = sv.Detections.from_vlm(
        sv.VLM.MOONDREAM,
        moondream_result,
        resolution_wh=(1000, 1000),
    )

    detections.xyxy
    # array([[570.40, 200.69, 704.99, 301.26],
    #        [621.10, 330.07, 841.79, 496.10]])
    ```
- **Changed**: [`sv.Detections.from_vlm`](https://supervision.roboflow.com/0.26.0/detection/core/#supervision.detection.core.Detections.from_vlm) now supports parsing bounding boxes from responses generated by [Qwen-2.5 VL](https://github.com/QwenLM/Qwen2.5-VL). ([#1709](https://github.com/roboflow/supervision/pull/1709))
    ````python
    import supervision as sv

    qwen_2_5_vl_result = (
        "```json\n"
        "[\n"
        '    {"bbox_2d": [139, 768, 315, 954], "label": "cat"},\n'
        '    {"bbox_2d": [366, 679, 536, 849], "label": "dog"}\n'
        "]\n"
        "```"
    )

    detections = sv.Detections.from_vlm(
        sv.VLM.QWEN_2_5_VL,
        qwen_2_5_vl_result,
        input_wh=(1000, 1000),
        resolution_wh=(1000, 1000),
        classes=["cat", "dog"],
    )

    detections.xyxy
    # array([[139., 768., 315., 954.], [366., 679., 536., 849.]])

    detections.class_id
    # array([0, 1])

    detections.data
    # {'class_name': array(['cat', 'dog'], dtype='<U3')}

    detections.class_id
    # array([0, 1])
    ````
- **Fixed**: Fixed losing `sv.Detections.data` when detections filtering. ([#1767](https://github.com/roboflow/supervision/pull/1767))

### 0.25.0

- **Added**: `minimum_crossing_threshold` to [`LineZone`](https://supervision.roboflow.com/0.25.0/detection/tools/line_zone/) to stop jittering detections from being counted twice or more at a crossing. Setting it to `2` or more requires extra confirmation frames, significantly improving accuracy. ([#1540](https://github.com/roboflow/supervision/pull/1540))
- All Metrics now support Oriented Bounding Boxes (OBB) ([#1593](https://github.com/roboflow/supervision/pull/1593))
    ```python
    import numpy as np
    import supervision as sv
    from supervision.config import ORIENTED_BOX_COORDINATES
    from supervision.metrics import MeanAverageRecall, MetricTarget

    boxes = np.array([[0, 0, 10, 10]])
    classes = np.array([0])
    corners = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]])
    data = {ORIENTED_BOX_COORDINATES: corners}
    predictions = sv.Detections(
        xyxy=boxes, confidence=np.array([0.9]), class_id=classes, data=data
    )
    targets = sv.Detections(xyxy=boxes, class_id=classes, data=data)

    recall_metric = MeanAverageRecall(metric_target=MetricTarget.ORIENTED_BOUNDING_BOXES)
    recall_result = recall_metric.update(predictions, targets).compute()
    ```
- **Added**: the `metadata` variable to [`Detections`](https://supervision.roboflow.com/0.25.0/detection/core/#supervision.detection.core.Detections), storing custom data per-image rather than per-detected-object as `data` does, for example the source video path, camera model, or camera parameters. ([#1589](https://github.com/roboflow/supervision/pull/1589))
    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("yolov8m")

    result = model("image.png")[0]
    detections = sv.Detections.from_ultralytics(result)

    # Items in `data` must match length of detections
    object_ids = [num for num in range(len(detections))]
    detections.data["object_number"] = object_ids

    # Items in `metadata` can be of any length.
    detections.metadata["camera_model"] = "Luxonis OAK-D"
    ```
- `ByteTrack` no longer requires `detections` to have a `class_id` ([#1637](https://github.com/roboflow/supervision/pull/1637))
- `draw_line`, `draw_rectangle`, `draw_filled_rectangle`, `draw_polygon`, `draw_filled_polygon` and `PolygonZoneAnnotator` now comes with a default color ([#1591](https://github.com/roboflow/supervision/pull/1591))
- **Added**: usage example for polygon zone ([#1608](https://github.com/roboflow/supervision/pull/1608))
- **Updated**: [`ByteTrack`](https://supervision.roboflow.com/0.25.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) to remove shared variables between instances, previously requiring liberal use of `tracker.reset()`. ([#1603](https://github.com/roboflow/supervision/pull/1603)), ([#1528](https://github.com/roboflow/supervision/pull/1528))
- Large refactor of `ByteTrack`: STrack moved to separate class, removed superfluous `BaseTrack` class, removed unused variables ([#1603](https://github.com/roboflow/supervision/pull/1603))

### 0.24.0

- **Added**: new cookbook: [Small Object Detection with SAHI](https://supervision.roboflow.com/0.24.0/notebooks/small-object-detection-with-sahi/), a guide to using [`InferenceSlicer`](https://supervision.roboflow.com/0.24.0/detection/tools/inference_slicer/) for small object detection. [#1483](https://github.com/roboflow/supervision/pull/1483)
- Enhanced [`LineZoneAnnotator`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZoneAnnotator): labels now align with the line even when it's not horizontal. You can also disable the text background and draw labels off-center to minimize overlap for multiple [`LineZone`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) labels. ([#854](https://github.com/roboflow/supervision/pull/854))
    ```python
    import supervision as sv
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    line_zone = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(50, 200))
    line_zone_annotator = sv.LineZoneAnnotator(
        text_orient_to_line=True, display_text_box=False, text_centered=False
    )

    annotated_frame = line_zone_annotator.annotate(
        frame=image.copy(), line_counter=line_zone
    )

    sv.plot_image(annotated_frame)
    ```
- **Added**: per-class counting to [`LineZone`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) and introduced [`LineZoneAnnotatorMulticlass`](https://supervision.roboflow.com/0.24.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZoneAnnotatorMulticlass) to visualize per-class counts — tracks individual classes crossing a line, useful for traffic monitoring or crowd analysis. [#1555](https://github.com/roboflow/supervision/pull/1555)
    ```python
    import supervision as sv
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    line_zone = sv.LineZone(start=sv.Point(0, 100), end=sv.Point(50, 200))
    line_zone_annotator = sv.LineZoneAnnotatorMulticlass()

    frame = line_zone_annotator.annotate(frame=image.copy(), line_zones=[line_zone])

    sv.plot_image(frame)
    ```
- **Added**: [`from_easyocr`](https://supervision.roboflow.com/0.24.0/detection/core/#supervision.detection.core.Detections.from_easyocr), integrating results from [EasyOCR](https://github.com/JaidedAI/EasyOCR), an open-source OCR library, into the supervision framework. [#1515](https://github.com/roboflow/supervision/pull/1515)
    ```python
    import supervision as sv
    import easyocr
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    reader = easyocr.Reader(["en"])
    result = reader.readtext("<SOURCE_IMAGE_PATH>", paragraph=True)
    detections = sv.Detections.from_easyocr(result)

    box_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.INDEX)
    label_annotator = sv.LabelAnnotator(color_lookup=sv.ColorLookup.INDEX)

    annotated_image = image.copy()
    annotated_image = box_annotator.annotate(scene=annotated_image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)

    sv.plot_image(annotated_image)
    ```
- **Added**: [`oriented_box_iou_batch`](https://supervision.roboflow.com/0.24.0/detection/utils/#supervision.detection.utils.oriented_box_iou_batch) to `detection.utils` — computes Intersection over Union (IoU) for oriented or rotated bounding boxes (OBB). [#1502](https://github.com/roboflow/supervision/pull/1502)
    ```python
    import numpy as np

    boxes_true = np.array([[[1, 0], [0, 1], [3, 4], [4, 3]]])
    boxes_detection = np.array([[[1, 1], [2, 0], [4, 2], [3, 3]]])
    ious = sv.oriented_box_iou_batch(boxes_true, boxes_detection)
    print("IoU between true and detected boxes:", ious)
    ```
- Extended [`PolygonZoneAnnotator`](https://supervision.roboflow.com/0.24.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZoneAnnotator) with an opacity option for zone fill (adjustable transparency). ([#1527](https://github.com/roboflow/supervision/pull/1527))
    ```python
    import cv2
    from ncnn.model_zoo import get_model
    import supervision as sv

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = get_model(
        "yolov8s",
        target_size=640,
        prob_threshold=0.5,
        nms_threshold=0.45,
        num_threads=4,
        use_gpu=True,
    )
    result = model(image)
    detections = sv.Detections.from_ncnn(result)
    ```

!!! failure "Removed"

    The `frame_resolution_wh` parameter in [`PolygonZone`](https://supervision.roboflow.com/0.24.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) has been removed.

### 0.23.0

- **Added**: Support for Transformers v5 functions in [`sv.Detections.from_transformers`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_transformers). This includes the `DetrImageProcessor` methods `post_process_object_detection`, `post_process_panoptic_segmentation`, `post_process_semantic_segmentation`, and `post_process_instance_segmentation`. ([#1386](https://github.com/roboflow/supervision/pull/1386))
    ```python
    import torch
    import supervision as sv
    from PIL import Image
    from transformers import DetrImageProcessor, DetrForObjectDetection

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
    model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

    image = Image.open("<SOURCE_IMAGE_PATH>")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    width, height = image.size
    target_size = torch.tensor([[height, width]])
    results = processor.post_process_object_detection(
        outputs=outputs, target_sizes=target_size
    )[0]
    detections = sv.Detections.from_transformers(
        transformers_results=results, id2label=model.config.id2label
    )
    ```
- **Added**: Ultralytics SAM (Segment Anything Model) support in [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_ultralytics). [SAM2](https://sam2.metademolab.com/) was released during this update, and is already supported via [`sv.Detections.from_sam`](https://supervision.roboflow.com/0.23.0/detection/core/#supervision.detection.core.Detections.from_sam). ([#1354](https://github.com/roboflow/supervision/pull/1354))
    ```python
    import supervision as sv
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

    sam_model_reg = sam_model_registry[MODEL_TYPE]
    sam = sam_model_reg(checkpoint=CHECKPOINT_PATH).to(device=DEVICE)
    mask_generator = SamAutomaticMaskGenerator(sam)
    sam_result = mask_generator.generate(IMAGE)
    detections = sv.Detections.from_sam(sam_result=sam_result)
    ```
- **Changed**: [`InferenceSlicer`](https://supervision.roboflow.com/0.23.0/detection/tools/inference_slicer/) now features an `overlap_wh` parameter, making it easier to compute slice sizes when handling overlapping slices. ([#1434](https://github.com/roboflow/supervision/pull/1434))

!!! failure "Removed"

    The `track_buffer`, `track_thresh`, and `match_thresh` parameters in `ByteTrack` are deprecated and were removed as of `supervision-0.23.0`. Use `lost_track_buffer,` `track_activation_threshold`, and `minimum_matching_threshold` instead.

!!! failure "Removed"

    The `triggering_position` parameter in [`sv.PolygonZone`](../detection/tools/polygon_zone.md/#supervision.detection.zones.polygon_zone.PolygonZone) was removed as of `supervision-0.23.0`. Use `triggering_anchors` instead.

!!! failure "Deprecated"

    `overlap_filter_strategy` in `InferenceSlicer.__init__` is deprecated and will be removed in `supervision-0.27.0`. Use `overlap_strategy` instead.

!!! failure "Deprecated"

    `overlap_ratio_wh` in `InferenceSlicer.__init__` is deprecated and will be removed in `supervision-0.27.0`. Use `overlap_wh` instead.

### 0.22.0

- **Added**: [`sv.Detections.from_lmm`](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_lmm) now supports parsing results from the [Florence 2](https://huggingface.co/microsoft/Florence-2-large) model, a Large Multimodal Model (LMM) — includes detailed object detection, OCR with region proposals, segmentation, and more. Find out more in our [Colab notebook](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-florence-2-on-detection-dataset.ipynb). ([#1296](https://github.com/roboflow/supervision/pull/1296))
- **Added**: [`sv.Detections.from_detectron2`](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_detectron2) now supports Detectron2 segmentation models — resulting masks work with [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.MaskAnnotator). ([#1300](https://github.com/roboflow/supervision/pull/1300))
    ```python
    import supervision as sv
    from detectron2 import model_zoo
    from detectron2.engine import DefaultPredictor
    from detectron2.config import get_cfg
    import cv2

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    cfg = get_cfg()
    cfg.merge_from_file(
        model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
    )
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
    )
    predictor = DefaultPredictor(cfg)

    result = predictor(image)
    detections = sv.Detections.from_detectron2(result)

    mask_annotator = sv.MaskAnnotator()
    annotated_frame = mask_annotator.annotate(scene=image.copy(), detections=detections)
    ```
- **Added**: support for loading Oriented Bounding Box datasets in YOLO format. ([#1227](https://github.com/roboflow/supervision/pull/1227))
    ```python
    import supervision as sv

    train_ds = sv.DetectionDataset.from_yolo(
        images_directory_path="/content/dataset/train/images",
        annotations_directory_path="/content/dataset/train/labels",
        data_yaml_path="/content/dataset/data.yaml",
        is_obb=True,
    )

    _, image, detections = train_ds[0]

    obb_annotator = OrientedBoxAnnotator()
    annotated_image = obb_annotator.annotate(scene=image.copy(), detections=detections)
    ```
- **Added**: Two new methods for converting between bounding box formats - [`xywh_to_xyxy`](https://supervision.roboflow.com/0.22.0/detection/utils/#supervision.detection.utils.xywh_to_xyxy) and [`xcycwh_to_xyxy`](https://supervision.roboflow.com/0.22.0/detection/utils/#supervision.detection.utils.xcycwh_to_xyxy). ([#1340](https://github.com/roboflow/supervision/pull/1340))

!!! failure "Removed"

    `from_roboflow` method has been removed due to deprecation. Use [from_inference](https://supervision.roboflow.com/0.22.0/detection/core/#supervision.detection.core.Detections.from_inference) instead.

### 0.21.0

- **Added**: [`sv.Detections.with_nmm`](https://supervision.roboflow.com/0.21.0/detection/core/#supervision.detection.core.Detections.with_nmm) to perform non-maximum merging on the current set of object detections. ([#500](https://github.com/roboflow/supervision/pull/500))
- **Added**: [`sv.Detections.from_lmm`](https://supervision.roboflow.com/0.21.0/detection/core/#supervision.detection.core.Detections.from_lmm) to parse Large Multimodal Model (LMM) text results into [`sv.Detections`](https://supervision.roboflow.com/0.21.0/detection/core/). Currently supports only [PaliGemma](https://colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/how-to-finetune-paligemma-on-detection-dataset.ipynb) result parsing. ([#1221](https://github.com/roboflow/supervision/pull/1221))
- **Changed**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.21.0/detection/tools/inference_slicer/) allowing to select overlap filtering strategy (`NONE`, `NON_MAX_SUPPRESSION` and `NON_MAX_MERGE`). ([#1236](https://github.com/roboflow/supervision/pull/1236))
- **Changed**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.21.0/detection/tools/inference_slicer/) adding instance segmentation model support. ([#1178](https://github.com/roboflow/supervision/pull/1178))
    ```python
    import cv2
    import numpy as np
    import supervision as sv
    from inference import get_model

    model = get_model(model_id="yolov8x-seg-640")
    image = cv2.imread("<SOURCE_IMAGE_PATH>")


    def callback(image_slice: np.ndarray) -> sv.Detections:
        results = model.infer(image_slice)[0]
        return sv.Detections.from_inference(results)


    slicer = sv.InferenceSlicer(callback=callback)
    detections = slicer(image)

    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated_image = mask_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    ```
- **Changed**: [`sv.LineZone`](https://supervision.roboflow.com/0.21.0/detection/tools/line_zone/) making it 10-20 times faster, depending on the use case. ([#1228](https://github.com/roboflow/supervision/pull/1228))

### 0.20.0

- **Changed**: [`sv.PolygonZone`](https://supervision.roboflow.com/0.20.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) so the `frame_resolution_wh` argument is no longer required to initialize it. ([#1109](https://github.com/roboflow/supervision/pull/1109))

!!! failure "Deprecated"

    The `frame_resolution_wh` parameter in `sv.PolygonZone` is deprecated and will be removed in `supervision-0.24.0`.

- **Changed**: [`sv.Detections.from_transformers`](https://supervision.roboflow.com/0.20.0/detection/core/#supervision.detection.core.Detections.from_transformers) by adding support for Transformers segmentation models and extract class names values. ([#1069](https://github.com/roboflow/supervision/pull/1069))
    ```python
    import torch
    import supervision as sv
    from PIL import Image
    from transformers import DetrImageProcessor, DetrForSegmentation

    processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50-panoptic")
    model = DetrForSegmentation.from_pretrained("facebook/detr-resnet-50-panoptic")

    image = Image.open("<SOURCE_IMAGE_PATH>")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    width, height = image.size
    target_size = torch.tensor([[height, width]])
    results = processor.post_process_segmentation(
        outputs=outputs, target_sizes=target_size
    )[0]
    detections = sv.Detections.from_transformers(results, id2label=model.config.id2label)

    mask_annotator = sv.MaskAnnotator()
    label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)

    annotated_image = mask_annotator.annotate(scene=image, detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    ```
- **Fixed**: [`sv.ByteTrack.update_with_detections`](https://supervision.roboflow.com/0.20.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack.update_with_detections) which removed segmentation masks while tracking; `ByteTrack` now works alongside segmentation models. ([#787](https://github.com/roboflow/supervision/pull/787))

### 0.19.0

- **Added**: [`sv.mask_non_max_suppression`](https://supervision.roboflow.com/0.19.0/detection/utils/#supervision.detection.utils.mask_non_max_suppression) allowing to perform Non-Maximum Suppression (NMS) on segmentation predictions. ([#847](https://github.com/roboflow/supervision/pull/847))
- **Changed**: [`sv.ByteTrack.reset`](https://supervision.roboflow.com/0.19.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack.reset) allowing users to clear trackers state, enabling the processing of multiple video files in sequence. ([#827](https://github.com/roboflow/supervision/pull/827))
- **Changed**: [`sv.LineZoneAnnotator`](https://supervision.roboflow.com/0.19.0/detection/tools/line_zone/#supervision.detection.line_zone.LineZone) allowing to hide in/out count using `display_in_count` and `display_out_count` properties. ([#802](https://github.com/roboflow/supervision/pull/802))
- **Changed**: [`sv.ByteTrack`](https://supervision.roboflow.com/0.19.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) input arguments and docstrings updated to improve readability and ease of use. ([#787](https://github.com/roboflow/supervision/pull/787))

!!! failure "Deprecated"

    The `track_buffer`, `track_thresh`, and `match_thresh` parameters in `sv.ByteTrack` are deprecated and will be removed in `supervision-0.23.0`. Use `lost_track_buffer,` `track_activation_threshold`, and `minimum_matching_threshold` instead.

- **Changed**: [`sv.PolygonZone`](https://supervision.roboflow.com/0.19.0/detection/tools/polygon_zone/#supervision.detection.tools.polygon_zone.PolygonZone) to now accept a list of specific box anchors that must be in zone for a detection to be counted. ([#910](https://github.com/roboflow/supervision/pull/910))

!!! failure "Deprecated"

    The `triggering_position ` parameter in `sv.PolygonZone` is deprecated and will be removed in `supervision-0.23.0`. Use `triggering_anchors` instead.

- **Fixed**: [`sv.DetectionsSmoother`](https://supervision.roboflow.com/0.19.0/detection/tools/smoother/#supervision.detection.tools.smoother.DetectionsSmoother) removing `tracking_id` from `sv.Detections`. ([#944](https://github.com/roboflow/supervision/pull/944))

### 0.18.0

- **Added**: [`sv.DetectionsSmoother`](https://supervision.roboflow.com/0.18.0/detection/tools/smoother/#detection-smoother) allowing for smoothing detections over multiple frames in video tracking. ([#696](https://github.com/roboflow/supervision/pull/696))
- **Changed**: [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.18.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) adding support for OBB (Oriented Bounding Boxes). ([#770](https://github.com/roboflow/supervision/pull/770))
- **Changed**: [`sv.LineZone`](https://supervision.roboflow.com/0.18.0/detection/tools/line_zone/#linezone) to now accept a list of specific box anchors that must cross the line for a detection to be counted — a single anchor such as `sv.Position.BOTTOM_CENTER`, or any combination defined as `List[sv.Position]`, instead of requiring all four box corners. ([#735](https://github.com/roboflow/supervision/pull/735))
- **Changed**: `sv.Detections.from_roboflow` to [`sv.Detections.from_inference`](https://supervision.roboflow.com/0.18.0/detection/core/#supervision.detection.core.Detections.from_inference) streamlining its functionality to be compatible with both the both [inference](https://github.com/roboflow/inference) pip package and the Robloflow [hosted API](https://docs.roboflow.com/deploy/hosted-api). ([#677](https://github.com/roboflow/supervision/pull/677))

!!! failure "Deprecated"

    `Detections.from_roboflow()` is deprecated and will be removed in `supervision-0.22.0`. Use `Detections.from_inference` instead.

- **Fixed**: [`sv.LineZone`](https://supervision.roboflow.com/0.18.0/detection/tools/line_zone/#linezone) functionality to accurately update the counter when an object crosses a line from any direction, including from the side — enabling more precise tracking and analytics, such as calculating individual in/out counts for each lane on the road. ([#735](https://github.com/roboflow/supervision/pull/735))

### 0.17.0

- **Added**: [`sv.scale_boxes`](https://supervision.roboflow.com/0.17.0/detection/utils/#supervision.detection.utils.scale_boxes) allowing to scale [`sv.Detections.xyxy`](https://supervision.roboflow.com/0.17.0/detection/core/#supervision.detection.core.Detections) values. ([#651](https://github.com/roboflow/supervision/pull/651))
- **Added**: [`sv.Classifications.from_timm`](https://supervision.roboflow.com/0.17.0/classification/core/#supervision.classification.core.Classifications.from_timm) allowing to load classification result from [timm](https://huggingface.co/docs/hub/timm) models. ([#572](https://github.com/roboflow/supervision/pull/572))
- **Added**: [`sv.Classifications.from_clip`](https://supervision.roboflow.com/0.17.0/classification/core/#supervision.classification.core.Classifications.from_clip) allowing to load classification result from [clip](https://github.com/openai/clip) model. ([#478](https://github.com/roboflow/supervision/pull/478))
- **Added**: [`sv.Detections.from_azure_analyze_image`](https://supervision.roboflow.com/0.17.0/detection/core/#supervision.detection.core.Detections.from_azure_analyze_image) allowing to load detection results from [Azure Image Analysis](https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/concept-object-detection-40). ([#571](https://github.com/roboflow/supervision/pull/571))

### 0.16.0

- **Changed**: [`sv.LineZone.trigger`](https://supervision.roboflow.com/0.16.0/detection/tools/line_zone/#supervision.detection.line_counter.LineZone.trigger) now returns `Tuple[np.ndarray, np.ndarray]` — the first array indicates detections that crossed the line from outside to inside, the second from inside to outside. ([#482](https://github.com/roboflow/supervision/pull/482))
- **Fixed**: [`sv.ByteTrack`](https://supervision.roboflow.com/0.16.0/trackers/#supervision.tracker.byte_tracker.core.ByteTrack) to return `np.array([], dtype=int)` when `svDetections` is empty. ([#430](https://github.com/roboflow/supervision/pull/430))

!!! failure "Deprecated"

    `sv.Detections.from_yolov8` and `sv.Classifications.from_yolov8` as those are now replaced by [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.16.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) and [`sv.Classifications.from_ultralytics`](https://supervision.roboflow.com/0.16.0/classification/core/#supervision.classification.core.Classifications.from_ultralytics).

### 0.15.0

- **Changed**: [`sv.Detections.from_roboflow`](https://supervision.roboflow.com/0.15.0/detection/core/#supervision.detection.core.Detections.from_roboflow) now does not require `class_list` to be specified. The `class_id` value can be extracted directly from the [inference](https://github.com/roboflow/inference) response. ([#399](https://github.com/roboflow/supervision/pull/399))
- **Changed**: [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.15.0/detection/tools/inference_slicer/#supervision.detection.tools.inference_slicer.InferenceSlicer) can now operate in multithreading mode. ([#361](https://github.com/roboflow/supervision/pull/361))
- **Fixed**: [`sv.Detections.from_deepsparse`](https://supervision.roboflow.com/0.15.0/detection/core/#supervision.detection.core.Detections.from_deepsparse) to allow processing empty [deepsparse](https://github.com/neuralmagic/deepsparse) result object. ([#348](https://github.com/roboflow/supervision/pull/348))

### 0.14.0

- **Added**: support for SAHI inference technique with [`sv.InferenceSlicer`](https://supervision.roboflow.com/0.14.0/detection/tools/inference_slicer). ([#282](https://github.com/roboflow/supervision/pull/282))
    ```python
    import cv2
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread(SOURCE_IMAGE_PATH)
    model = YOLO(...)


    def callback(image_slice: np.ndarray) -> sv.Detections:
        result = model(image_slice)[0]
        return sv.Detections.from_ultralytics(result)


    slicer = sv.InferenceSlicer(callback=callback)

    detections = slicer(image)
    ```
- **Added**: [`Detections.from_deepsparse`](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_deepsparse) to enable seamless integration with [DeepSparse](https://github.com/neuralmagic/deepsparse) framework. ([#297](https://github.com/roboflow/supervision/pull/297))
- **Added**: [`sv.Classifications.from_ultralytics`](https://supervision.roboflow.com/0.14.0/classification/core/#supervision.classification.core.Classifications.from_ultralytics) to enable seamless integration with [Ultralytics](https://github.com/ultralytics/ultralytics) framework. This will enable you to use supervision with all [models](https://docs.ultralytics.com/models/) that Ultralytics supports. ([#281](https://github.com/roboflow/supervision/pull/281))

!!! failure "Deprecated"

    [sv.Detections.from_yolov8](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_yolov8) and [sv.Classifications.from_yolov8](https://supervision.roboflow.com/0.14.0/classification/core/#supervision.classification.core.Classifications.from_yolov8) are now deprecated and will be removed with `supervision-0.16.0` release.

- **Added**: First supervision usage example script showing how to detect and track objects on video using YOLOv8 + Supervision. ([#341](https://github.com/roboflow/supervision/pull/341))
- **Fixed**: [`Detections.from_roboflow`](https://supervision.roboflow.com/0.14.0/detection/core/#supervision.detection.core.Detections.from_roboflow) to filter out polygons with less than 3 points. ([#300](https://github.com/roboflow/supervision/pull/300))

### 0.13.0

- **Added**: support for ByteTrack for object tracking with [`sv.ByteTrack`](https://supervision.roboflow.com/0.13.0/tracker/core/#bytetrack). ([#256](https://github.com/roboflow/supervision/pull/256))
- **Added**: [`sv.Detections.from_ultralytics`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_ultralytics) to enable seamless integration with [Ultralytics](https://github.com/ultralytics/ultralytics) framework. This will enable you to use `supervision` with all [models](https://docs.ultralytics.com/models/) that Ultralytics supports. ([#222](https://github.com/roboflow/supervision/pull/222))

!!! failure "Deprecated"

    [`sv.Detections.from_yolov8`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_yolov8) is now deprecated and will be removed with `supervision-0.15.0` release.

- **Added**: [`sv.Detections.from_paddledet`](https://supervision.roboflow.com/0.13.0/detection/core/#supervision.detection.core.Detections.from_paddledet) to enable seamless integration with [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection) framework. ([#191](https://github.com/roboflow/supervision/pull/191))

### 0.12.0

- **Added**: [`Detections.from_mmdetection`](https://supervision.roboflow.com/0.12.0/detection/core/#supervision.detection.core.Detections.from_mmdetection) to enable seamless integration with [MMDetection](https://github.com/open-mmlab/mmdetection) framework. ([#173](https://github.com/roboflow/supervision/pull/173))

### 0.10.0

- **Added**: ability to extract masks from Roboflow API results using [`sv.Detections.from_roboflow`](https://supervision.roboflow.com/0.10.0/detection/core/#supervision.detection.core.Detections.from_roboflow). ([#110](https://github.com/roboflow/supervision/pull/110))

### 0.9.0

- **Added**: ability to select [`sv.Detections`](https://supervision.roboflow.com/0.9.0/detection/core/#supervision.detection.core.Detections.__getitem__) by index, list of indexes or slice. ([#118](https://github.com/roboflow/supervision/pull/118))
    ```python
    import supervision as sv

    detections = sv.Detections(...)
    len(detections[0])
    # 1
    len(detections[[0, 1]])
    # 2
    len(detections[0:2])
    # 2
    ```
- **Added**: ability to extract masks from YOLOv8 result using [`sv.Detections.from_yolov8`](https://supervision.roboflow.com/0.8.0/detection/core/#supervision.detection.core.Detections.from_yolov8). ([#101](https://github.com/roboflow/supervision/pull/101))
- **Fixed**: inconvenient handling of [`sv.PolygonZone`](https://supervision.roboflow.com/0.8.0/detection/tools/polygon_zone/#polygonzone) coordinates. Now `sv.PolygonZone` accepts coordinates in the form of `[[x1, y1], [x2, y2], ...]` that can be both integers and floats. ([#106](https://github.com/roboflow/supervision/issues/106))

### 0.7.0

- **Added**: `Detections.from_yolo_nas` to enable seamless integration with [YOLO-NAS](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md) model. ([#91](https://github.com/roboflow/supervision/pull/91))
- **Added**: `Detections.merge` to merge multiple `Detections` objects together. ([#84](https://github.com/roboflow/supervision/pull/84))
- **Fixed**: `LineZoneAnnotator.annotate` does not return annotated frame. ([#81](https://github.com/roboflow/supervision/pull/81))
- **Changed**: `LineZoneAnnotator.annotate` to allow for custom text for the in and out tags. ([#44](https://github.com/roboflow/supervision/pull/44))

### 0.6.0

- **Changed**: order of `Detections` attributes to make it consistent with order of objects in `__iter__` tuple. ([#70](https://github.com/roboflow/supervision/pull/70))

### 0.5.2

- **Fixed**: `LineZone.trigger` function expects 4 values instead of 5. ([#63](https://github.com/roboflow/supervision/pull/63))

### 0.5.1

- **Fixed**: `Detections.__getitem__` method did not return mask for selected item.
- **Fixed**: `Detections.area` crashed for mask detections.

### 0.5.0

- **Added**: `Detections.from_sam` to enable native Segment Anything Model (SAM) support. ([#58](https://github.com/roboflow/supervision/pull/58))
- **Changed**: `Detections.area` behaviour to work not only with boxes but also with masks. ([#58](https://github.com/roboflow/supervision/pull/58))

### 0.4.0

- **Added**: `Detections.empty` to allow easy creation of empty `Detections` objects. ([#46](https://github.com/roboflow/supervision/discussions/48))
- **Added**: `Detections.from_roboflow` to allow easy creation of `Detections` objects from Roboflow API inference results. ([#56](https://github.com/roboflow/supervision/pull/56))

### 0.3.2

- **Changed**: Allow `Detections.class_id` to be `None`. ([#50](https://github.com/roboflow/supervision/issues/50))

### 0.3.1

- **Fixed**: `PolygonZone` throws an exception when the object touches the bottom edge of the image. ([#41](https://github.com/roboflow/supervision/issues/41))
- **Fixed**: `Detections.wth_nms` method throws an exception when `Detections` is empty. ([#42](https://github.com/roboflow/supervision/issues/42))
- **Changed**: `Detections.wth_nms` support class agnostic and non-class agnostic case. ([#36](https://github.com/roboflow/supervision/pull/36))

### 0.3.0

- **Changed**: Allow `Detections.confidence` to be `None`.
- **Added**: `Detections.from_transformers` and `Detections.from_detectron2` to enable seamless integration with Transformers and Detectron2 models.
- **Added**: `Detections.area` to dynamically calculate bounding box area.
- **Added**: `Detections.wth_nms` to filter out double detections with NMS. Initial - only class agnostic - implementation.

### 0.2.0

- **Added**: Advanced `Detections` filtering with pandas-like API.
- **Added**: `Detections.from_yolov5` and `Detections.from_yolov8` to enable seamless integration with YOLOv5 and YOLOv8 models.
