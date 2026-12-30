---
description: Release notes for video, images and utilities in the supervision Python library, every version from 0.1.0 to the latest.
date_modified: 2026-12-30
---

# Changelog: Video, images and utilities

Video and image helpers, sinks, windows, the cv2-free fallback, packaging, docs and examples. Entries are grouped by release, newest first. For the release list and pending changes, see the [changelog](../changelog.md).

### 0.34.4

- **Fixed**: `sv.scale_image` gives the `0.34.1` size again for an exact NumPy complex scalar or a plain zero-dimensional complex `ndarray` when the `scale_factor` has a zero imaginary part: a 100 px side times `np.complex128(0.58)` is 57 px, where `0.34.2` returned 58 px against its own release notes. A float `0.58` still gives 58 px. Other complex factors, including scalar and array subclasses, keep their `0.34.2` behavior. Passing a NumPy complex factor with a zero imaginary part stays deprecated. The `0.34.2` size was wrong against that promise, so it changed without a deprecation period. ([#3445](https://github.com/roboflow/supervision/pull/3445))
- **Changed**: `CSVSink` now writes a NumPy `datetime64` array that remains in a cell after per-detection slicing as a JSON list when NumPy would shorten its text with an ellipsis or misstate its values. The change has no deprecation period because the old text lost data. Arrays in nanosecond and finer units, and arrays without a value that NumPy prints as a date, such as only `NaT`, were already lists. A custom NumPy datetime formatter also gives a list. Other arrays that NumPy displays in full, scalar timestamps and zero-dimensional arrays keep their text format. `JSONSink` now preserves the original integer count when scaling a timestamp would overflow and produce a different date. ([#3455](https://github.com/roboflow/supervision/pull/3455), [#3549](https://github.com/roboflow/supervision/pull/3549))
- **Changed**: `sv.crop_image` now raises `ValueError` for masked coordinates without a deprecation window because using the hidden value could crop the wrong pixels. This covers NumPy masked arrays (including `np.ma.masked` and 0-D arrays) passed directly, nested in lists or tuples up to NumPy's depth limit, or stored in object array cells. Stored subclass items, including namedtuple fields, are covered. Other containers and custom iteration, indexing or array protocols are outside this guarantee. ([#3446](https://github.com/roboflow/supervision/pull/3446))
- **Changed**: `--target_video_path` is now optional in the `traffic_analysis` `inference` example too; omit it for live preview when Tkinter and a display are available, or supply an output path to save the annotated video in headless environments. The parameters of that example's `main()` after `target_video_path` are now keyword-only, so update positional calls. ([#3435](https://github.com/roboflow/supervision/pull/3435))
- **Fixed**: `sv.get_video_frames_generator` with OpenCV now begins at the requested `start` frame of local variable frame rate and MPEG-TS videos, unless damage makes the decoder drop earlier frames, and except for HEVC in MPEG-TS on OpenCV 4.6. Previously OpenCV's index seek could silently begin at another frame, so splitting a video into ranges repeated and lost frames; because those frames were wrong, the change has no deprecation period. In a damaged file, `start` can now give a later frame than in `0.34.3`, because lost frames are not counted. Reaching a far `start` takes longer, because the timestamps up to `start`, and past it in formats such as MPEG-TS whose timestamps can restart, are read to confirm the position; when they cannot confirm it, or the file reports no usable frame count, all earlier frames are decoded. A `start` equal to the frame count decodes only the first two frames and those from an earlier keyframe, when the file supports this and a keyframe lies at least 18 frames before `start`. On macOS, local OpenCV seeks count earlier frames to avoid loading PyAV’s native libraries into the same process. The timestamp check also works with PyAV 19, which removed the `metadata_errors` option of `av.open`. ([#3461](https://github.com/roboflow/supervision/pull/3461), [#3533](https://github.com/roboflow/supervision/pull/3533), [#3536](https://github.com/roboflow/supervision/pull/3536), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554))
- **Fixed**: With OpenCV, `sv.VideoInfo.from_video_path` no longer raises `TypeError` or `ZeroDivisionError`, or gives a `NaN` frame rate with PyAV 19.1, when it corrects an implausible reported frame rate, above 240 fps, and a decoded frame has no time base. The frame rate is then the one measured from the first frames, and a positive frame count is rescaled to it. ([#3458](https://github.com/roboflow/supervision/pull/3458), [#3559](https://github.com/roboflow/supervision/pull/3559))
- **Fixed**: `sv.plot_image` and `sv.plot_images_grid` preserve transparency in indexed Pillow images, including PNGs with a transparent index or an alpha table, without changing the source palette. ([#3468](https://github.com/roboflow/supervision/pull/3468))
- **Fixed**: `Vector.center` no longer wraps or overflows for NumPy scalar coordinates. For example, the midpoint of two `np.uint8(200)` values is 200, where `0.34.3` returned 72. Results keep NumPy's type and are widened only when that type cannot hold the midpoint. Arrays follow NumPy's own arithmetic. Large Python integers also work with floating-point coordinates when representable in the floating-point type. ([#3448](https://github.com/roboflow/supervision/pull/3448), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554))
- **Fixed**: `sv.Rect.pad` no longer wraps scalar fields, for unsigned NumPy fields near image borders as well as for narrow NumPy padding such as `np.uint8(200)`. Fields that already padded correctly keep their NumPy type; one that would wrap comes back as the exact integer in a type that holds it, usually `int64`, so the fields of one `Rect` can have different types. Array fields follow NumPy's own arithmetic. The far corner in `bottom_right` and `as_xyxy_int_tuple` no longer wraps either. A floating-point scalar size that fits its type is kept when only twice the padding overflows; it became infinite. ([#3440](https://github.com/roboflow/supervision/pull/3440), [#3534](https://github.com/roboflow/supervision/pull/3534), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554), [#3559](https://github.com/roboflow/supervision/pull/3559))
- **Fixed**: `sv.Rect.from_xyxy` no longer wraps the width or height of integer corners. `np.int8` corners -100 and 100 give a width of 200, where `0.34.3` gave -56. A size that the type of the corners cannot hold is an `int64`, or a Python integer beyond that range. Corners that mix `int64` and `uint64` keep their exact size too. ([#3559](https://github.com/roboflow/supervision/pull/3559))

### 0.34.3

- **Deprecated**: Boolean `opacity`, and NumPy complex `opacity` with a zero imaginary part, in `sv.tint_image` warn from `0.34.3` and raise `ValueError` from `0.37.0`. Pass a real number instead. ([#3434](https://github.com/roboflow/supervision/pull/3434))
- **Fixed**: `sv.tint_image` now raises a descriptive `ValueError` for invalid `opacity` values, including NumPy durations that previously failed during numeric operations and NumPy complex values whose nonzero imaginary component was previously discarded. With OpenCV installed, `Decimal`, `Fraction` and one-element array values now work on BGR images. Number-like objects that are not NumPy values, `numbers.Real` or `Decimal`, some of which worked on BGRA images, or on any image without OpenCV, now raise `ValueError`; pass `float(value)`. The blend computes the BGR complement before converting weights to Python floats and casts BGRA coverage directly to `float32`. ([#3434](https://github.com/roboflow/supervision/pull/3434))
- **Fixed**: `sv.plot_image` and `sv.plot_images_grid` now preserve alpha when displaying BGRA NumPy arrays and Pillow images in `RGBA`, `RGBa`, `LA`, `La`, or `PA` mode. Pillow `LA` and `La` images are therefore drawn as RGBA and `cmap` no longer applies to them; to keep the colormap, convert an `LA` image to `L` first, and a `La` image to `LA` and then `L`; both drop the alpha. Masked grayscale NumPy arrays stay hidden, as in 0.34.2. ([#3427](https://github.com/roboflow/supervision/pull/3427), [#3474](https://github.com/roboflow/supervision/pull/3474))
- **Fixed**: `Vector.cross_product` no longer wraps, flips sign or overflows on NumPy integer scalar coordinates; integer results widen as needed to preserve the value. For narrow floats (`float16`, `float32`), the final conversion widens to `float64` when the computed finite value exceeds the promoted type's range or would round from nonzero to zero, though earlier arithmetic can still lose precision. Nonfinite mixed results respect NumPy error settings and can raise `FloatingPointError`. ([#3424](https://github.com/roboflow/supervision/pull/3424), [#3475](https://github.com/roboflow/supervision/pull/3475))
- **Fixed**: `sv.get_polygon_center` no longer returns `NaN`, infinite or inaccurate values when shoelace products overflow or underflow for extreme finite `float64` coordinates. A self-crossing polygon whose centroid lies outside the `float64` range gives infinity. For finite coordinates with magnitude at least `2**52`, or when intermediate arithmetic overflows or underflows, the centroid is calculated and rounded using exact fractions to avoid cancellation and double rounding. ([#3423](https://github.com/roboflow/supervision/pull/3423), [#3475](https://github.com/roboflow/supervision/pull/3475))
- **Fixed**: `sv.ImageSink` and other image writes no longer lose the alpha channel of BGRA images saved as BMP when OpenCV is not installed. The file now declares its alpha channel, as OpenCV's does, instead of reading back as an opaque BGR image. ([#3420](https://github.com/roboflow/supervision/pull/3420))
- **Fixed**: `sv.JSONSink` now writes Python dates and times and NumPy timestamps with Python date or datetime equivalents as ISO 8601 strings, including inside arrays and as dictionary keys. Previously these values raised `TypeError`; timestamps with integer equivalents, including nanosecond values and some out-of-range dates, retain their integer counts. `NaT` values remain `null` and keys remain `"null"`. The sink also rejects date keys that would duplicate another JSON name and writes NumPy scalars boxed in zero-dimensional object arrays. ([#3398](https://github.com/roboflow/supervision/pull/3398))
- **Fixed**: The YOLO traffic analysis example now allows live preview without requiring `--target_video_path`. ([#3429](https://github.com/roboflow/supervision/pull/3429))

### 0.34.2

- **Deprecated**: `sv.crop_image` (infinite bounds, complex bounds with a zero imaginary part), `sv.scale_image` (`True`, NumPy complex factors with a zero imaginary part, integer-count `numpy.timedelta64`), `labelme_shapes_to_detections` and `sv.DetectionDataset.from_labelme` (Boolean points, complex points with a zero imaginary part, date or time points), `sv.DetectionDataset.from_createml` (Boolean coordinates, NumPy complex coordinates with a zero imaginary part) and `sv.Detections.from_vlm` with `sv.VLM.FLORENCE_2` (NumPy complex coordinates with a zero imaginary part) keep their `0.34.1` result and now warn. From `0.37.0` they raise `ValueError`, and Florence-2 skips the box. Pass real numbers instead. ([#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.crop_image` now raises a descriptive `ValueError` for boxes with the wrong number of coordinates, complex bounds with a non-zero imaginary part, NaN or NaT bounds, and values that cannot be converted to real coordinates. Four-value arrays are still flattened, and floating-point bounds outside the image, including infinite ones, still clip to its edges. Passing infinite bounds, or complex bounds with a zero imaginary part, is deprecated and will raise `ValueError` from `0.37.0`. ([#3412](https://github.com/roboflow/supervision/pull/3412), [#3419](https://github.com/roboflow/supervision/pull/3419), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.scale_image` now raises a descriptive `ValueError` for non-finite (`NaN`, `inf`, `-inf`), non-positive and non-numeric `scale_factor` values. This replaces the raw `OverflowError` and ratio-conversion errors, the `TypeError` that text, `None`, lists and other time units raised, and the `ComplexWarning` that dropped the imaginary part of a NumPy complex factor and scaled by its real part, which was a wrong result. `True` and a `numpy.timedelta64` whose stored count is an integer (such as nanoseconds, scaled by that count) still scale as in `0.34.1`, and are deprecated and will raise `ValueError` from `0.37.0`. A NumPy complex factor with a zero imaginary part scales like its real part and is deprecated the same way. Week-to-microsecond `numpy.timedelta64` factors raised `TypeError` in `0.34.1` and now raise `ValueError`. ([#3417](https://github.com/roboflow/supervision/pull/3417), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `Vector.magnitude` no longer returns incorrect lengths or raises an overflow error for extreme distances and NumPy scalar coordinates. ([#3390](https://github.com/roboflow/supervision/pull/3390))
- **Fixed**: `sv.process_video(max_frames=...)` no longer stops early or raises "Requested frames are outbound" when a video holds more frames than OpenCV reports. ([#3409](https://github.com/roboflow/supervision/pull/3409))

### 0.34.1

- **Fixed**: `sv.resize_image(..., keep_aspect_ratio=True)` and `sv.letterbox_image` now raise `ValueError` when the source image has zero width or height. Before, an image with both dimensions zero raised `ZeroDivisionError`, and with OpenCV an image with one zero dimension raised `cv2.error`; code that catches either exception here must now catch `ValueError`. ([#3373](https://github.com/roboflow/supervision/pull/3373))
- **Changed**: Download notebook source from the repository linked in the docs. The documentation site now serves rendered notebooks and no longer hosts direct `.ipynb` downloads. Pages of older releases whose content matches another release share one page through a JavaScript loader, so those pages need JavaScript enabled. ([#3352](https://github.com/roboflow/supervision/pull/3352), [#3375](https://github.com/roboflow/supervision/pull/3375))
- **Added**: The documentation site has a new **Examples** tab with a card and a page for every runnable example in `examples/`, built from its `README.md` and linked to the source files on GitHub. ([#3363](https://github.com/roboflow/supervision/pull/3363))

### 0.34.0

- **Changed**: Without OpenCV, video reading decodes several frames at once, as OpenCV does. Frames of intact files are identical; reading uses more memory, and the first frame can arrive later. ([#3330](https://github.com/roboflow/supervision/pull/3330))
- **Changed**: `sv.letterbox_image` and `sv.resize_image` can sample exact integer reductions of 8-bit images directly on the NumPy backend. Padding with identical byte values can use a scalar fill. ([#3281](https://github.com/roboflow/supervision/pull/3281))
- **Deprecated**: Without OpenCV, boolean images are still saved as 0 and 1 through `sv.ImageSink` or `sv.ClassificationDataset.as_folder_structure`, and now warn. From `0.37.0` they will be saved as 0 and 255, matching OpenCV 5.1. Pass `array.astype(np.uint8)` to keep 0 and 1. ([#3207](https://github.com/roboflow/supervision/pull/3207), [#3348](https://github.com/roboflow/supervision/pull/3348))
- **Changed**: On macOS arm64 with OpenCV 5.1, bilinear `uint8` resize without OpenCV does not always match `cv2.resize`. Exact halving (`fx=fy=0.5`) of some images with an odd width or height can differ widely, by more than 100 levels on some noisy images; `sv.PixelateAnnotator(pixel_size=2)` reaches this case. Halving even-sized grayscale, BGR and BGRA images matches, and other resizes we measured differ by only a few levels. ([#3207](https://github.com/roboflow/supervision/pull/3207))
- **Fixed**: Without OpenCV, video reading and writing no longer raise PyAV 19.1 deprecation warnings for stream width, height and pixel format. ([#3309](https://github.com/roboflow/supervision/pull/3309))

### 0.33.3

- **Fixed**: `sv.FPSMonitor` now times frames with `time.perf_counter` instead of `time.monotonic`. On Windows before Python 3.13, `time.monotonic` only advances every 15.6 ms, so some frames processed faster than that were timed as taking no time at all: a steady 500 FPS loop read `0.0` or `62.5` FPS with `sample_size=2`, and jumped between about 470 and 630 FPS with the default `sample_size=30`. It now reads close to 500 FPS. On other platforms, and on Windows with Python 3.13 or later, both clocks are equally fine-grained, so rates are unchanged. ([#3253](https://github.com/roboflow/supervision/pull/3253))
- **Fixed**: `sv.JSONSink` now writes dictionaries in `custom_data` or `detections.data` whose keys are NumPy integer, floating-point or boolean scalars, such as the `np.int64` class IDs in `dict(zip(*np.unique(detections.class_id, return_counts=True)))`, with the keys of their Python values, so `{np.int64(2): 5}` is written as `{"2": 5}`, as a plain `int` key is. Before, closing the sink raised `TypeError: keys must be str, int, float, bool or None, not int64` part-way through writing, which left a truncated, invalid JSON file and lost every row buffered during the run. Keys that JSON has no key type for, such as complex numbers, `np.longdouble` and `np.datetime64` values whose Python equivalents are dates or datetimes, still raise `TypeError`. Nanosecond `np.datetime64` keys other than `NaT` convert to integers; `NaT` becomes the key `"null"`. If normalization makes distinct keys equal, or a NumPy key has the same JSON name as a string key, closing the sink raises `ValueError` rather than silently dropping an entry. ([#3251](https://github.com/roboflow/supervision/pull/3251))
- **Fixed**: `sv.JSONSink` now iterates a `list` or `tuple` subclass once, even when the data holds it more than once, and writes each item as its iterator yields it. The file writer iterated the subclass again, so a subclass that iterates only once or shares one iterator was written empty or as malformed JSON such as `[{"v": ]}]`, one whose iterator reuses one buffer for every item could repeat one item for all of them or raise `ValueError` for a `NaN` item, and one whose `__len__` exceeds `sys.maxsize` raised `OverflowError`. A buffer that is itself a `list` or `tuple` subclass is iterated once too, so it is written with its first state for every item. `sv.JSONSink.append` copies such a value the same way, once even when it is broadcast to several detections. It does so inside a NumPy object array too, where a reused buffer repeated its first state. It broadcasts a list whose `__len__` exceeds `sys.maxsize` instead of raising `OverflowError`, as `sv.CSVSink.append` now does too. A structured NumPy array with object fields is copied the same way, and `sv.JSONSink.append` keeps a container shared by several rows once instead of copying it for each row. ([#3258](https://github.com/roboflow/supervision/pull/3258))
- **Fixed**: `supervision.io.file.save_yaml_file` now writes a tuple inside a zero-dimensional NumPy object array as a sequence, which `yaml.safe_load` reads as a list when the tuple holds only safe-loadable values. ([#3267](https://github.com/roboflow/supervision/pull/3267))
- **Fixed**: `sv.VideoInfo.from_video_path` now reports the real frame count and rate of short Matroska and WebM files, such as browser recordings. These containers store no frame count, so for a short file FFmpeg guessed the rate and derived the count from it: a 4-frame recording reported 3 frames at 33 fps. For local Matroska and WebM files reporting up to 64 frames, the video packets are now counted without decoding, skipping VP8 frames marked as not shown, and when the count differs from the metadata both values come from the packet timestamps. Other files, longer ones, short ones whose count matches, and files with a video packet that has no timestamp keep their metadata values; a short recording with a much longer audio track still reports a count derived from its duration. ([#3235](https://github.com/roboflow/supervision/pull/3235))
- **Fixed**: Without OpenCV, `sv.draw_text`, `sv.VertexLabelAnnotator` and `sv.LineZoneAnnotator` now draw text that contains `\n` on several lines, as OpenCV 5.0 does. Before, a Pillow build with Raqm raised `RuntimeError: raqm_layout() failed`, and other builds drew each line break as a `?` on one line. Leading line breaks and one trailing `\n` add no line, and the other characters `str.splitlines` treats as line breaks are drawn as `?`. ([#3236](https://github.com/roboflow/supervision/pull/3236))

### 0.33.1

- **Changed**: Without OpenCV, a long, thin, filtered, non-interlaced 16-bit RGB or RGBA PNG (one side under 256 pixels, width plus height above 16,385) read with `cv2.IMREAD_UNCHANGED` (`-1`) now decodes at 8 bits instead of 16, so it returns `uint8` rather than `uint16` and transparency keyed to a 16-bit RGB value can be lost; OpenCV keeps 16 bits for the same read. `sv.draw_image` and `sv.IconAnnotator` read image files this way, so their output pixels for such a PNG can differ too. Other non-interlaced 16-bit color PNGs that the built-in PNG reader accepts keep full precision with `cv2.IMREAD_UNCHANGED`. The default color flag returns 8 bits with either backend. Keeping 16 bits for such images could take seconds each. ([#3181](https://github.com/roboflow/supervision/pull/3181))
- **Changed**: Type checkers now see `sv.load_image_from_url` return `npt.NDArray[Any]` instead of `npt.NDArray[np.uint8]` when `cv_imread_flags` is passed, because a flag such as `cv2.IMREAD_UNCHANGED` can return `uint16`. Calls without the flag keep `npt.NDArray[np.uint8]`. Only the type annotations change here. ([#3185](https://github.com/roboflow/supervision/pull/3185), [#3205](https://github.com/roboflow/supervision/pull/3205))
- **Changed**: Deprecation warnings for module paths moved in `0.33.0`, such as `supervision.utils.file` or `supervision.detection.vlm`, now name the module to import from. ([#3183](https://github.com/roboflow/supervision/pull/3183))
- **Fixed**: Image helpers and grayscale Pillow annotators now accept mode `La` (grayscale with premultiplied alpha), including `RichLabelAnnotator`; matching-luminance annotations remain visible, composited at their opacity over the pixel's alpha, while untouched pixels retain their alpha. Custom annotators that draw directly can report their painted pixels with `sv.mark_annotation_coverage`, also on an `(H, W, 1)` view of the scene. ([#3122](https://github.com/roboflow/supervision/pull/3122), [#3205](https://github.com/roboflow/supervision/pull/3205))
- **Fixed**: `sv.VideoSink.write_frame` now raises `ValueError` when a frame's shape does not match the sink's `video_info`, and `sv.process_video` reports it as a `RuntimeError`. With OpenCV installed such frames were dropped with only an OpenCV log warning, so a callback that cropped or resized frames produced an empty, unreadable video. The PyAV fallback already raised the same error. ([#3161](https://github.com/roboflow/supervision/pull/3161))
- **Fixed**: `sv.process_video` raises `ValueError` when the input and output paths refer to the same file, preserving the source video. ([#3165](https://github.com/roboflow/supervision/pull/3165))
- **Fixed**: `sv.JSONSink` keeps every item of `list` and `tuple` subclasses whose slicing differs from iteration when it replaces `NaN` or infinite values with `null`. Items before the first replaced value could be lost. ([#3182](https://github.com/roboflow/supervision/pull/3182), [#3205](https://github.com/roboflow/supervision/pull/3205))

### 0.33.0

- **Theme packages**: Imports moved into dedicated packages, and logger configurations need the new names. Old paths re-export the same objects and warn on name access (`supervision.detection.utils.iou_and_nms` warns on import). They are deprecated in `0.33.0` and removed in `0.36.0`. Top-level `supervision` imports are unchanged. The legacy `supervision.detection.line_zone` path keeps `cross_product`, whose new home is `supervision.detection.zones.line_zone`.
    - `supervision.detection.shapes` contains `boxes`, `converters`, `masks`, `polygons` and `compact_mask`. `supervision.detection.overlap` contains `iou`, `nms` and `matching`. `supervision.detection.zones` contains `line_zone` and `polygon_zone`. `supervision.detection.inference` contains `vlm`, `vlms`, `inference_slicer` and `transformers`. Smoothing moved to `supervision.detection.smoother`, and `supervision.io` contains `csv_sink` and `json_sink`. `supervision.detection.utils.iou_and_nms` splits into `supervision.detection.overlap.iou` for IoU functions and overlap enums and `supervision.detection.overlap.nms` for suppression, merge and fusion. See the [detection tables](../deprecated.md#moved-detection-modules). ([#3091](https://github.com/roboflow/supervision/pull/3091), [#3128](https://github.com/roboflow/supervision/pull/3128), [#3160](https://github.com/roboflow/supervision/pull/3160))
    - `supervision.image` contains `types`, `conversion`, `ops`, `sink`, `url`, `window` and `notebook`. `supervision.video` contains `info`, `sink`, `frames`, `process` and `fps`. File helpers moved to `supervision.io.file` and drawing helpers from `supervision.draw.utils` to `supervision.draw.primitives`. `supervision.utils.image` splits into `supervision.image.ops`, `supervision.image.sink` and `supervision.image.url`. See the [image, video, drawing and io tables](../deprecated.md#moved-image-video-drawing-and-io-modules). ([#3142](https://github.com/roboflow/supervision/pull/3142))
    - CSV and JSON sinks now log under `supervision.io.csv_sink` and `supervision.io.json_sink`, formerly `supervision.detection.tools.csv_sink` and `supervision.detection.tools.json_sink`. Connector messages from `supervision.detection.utils.internal` now log under `supervision.detection.inference.adapters`. Replace the `supervision.utils.video` logger with `supervision.video.frames`, `supervision.video.info`, `supervision.video.process` or `supervision.video.sink` as appropriate. ([#3128](https://github.com/roboflow/supervision/pull/3128), [#3142](https://github.com/roboflow/supervision/pull/3142))
- **Video, backends and utilities**: Video decoding surfaces failures, image fallbacks align with OpenCV, and utilities copy less data.
    - With the PyAV fallback, `sv.get_video_frames_generator` and `sv.process_video` raise `RuntimeError` for decoder errors recorded while seeking, reading or skipping, preserving the original cause. Errors in a separate frame-count scan can propagate directly. ([#3160](https://github.com/roboflow/supervision/pull/3160))
    - Without OpenCV, `sv.draw_image` and `sv.IconAnnotator` read non-interlaced 16-bit color PNGs at full precision before rounding to 8 bits, matching OpenCV. `sv.load_image_from_url(..., cv_imread_flags=-1)` returns such PNGs as `uint16`. Extra image data after the compressed stream triggers 8-bit decoding. ([#3147](https://github.com/roboflow/supervision/pull/3147), [#3160](https://github.com/roboflow/supervision/pull/3160))
    - `sv.scale_image` and thus `sv.CropAnnotator` preserve whole-pixel sizes when multiplication rounds to the float64 value immediately below them (720p at `0.7` yields 503 → 504 pixels high). Exactly represented fractional products just below an integer still truncate. ([#3089](https://github.com/roboflow/supervision/pull/3089), [#3160](https://github.com/roboflow/supervision/pull/3160))
    - The OpenCV-free backend cuts work for large `uint8` blends, tall-kernel blurs, rectangles, ellipses, thick polylines and cropped contours. It can draw text in bundled DejaVu Sans without importing Matplotlib. Configured fonts apply if Matplotlib loads before the first draw, and the first selected face is cached for the process. ([#3038](https://github.com/roboflow/supervision/pull/3038))
    - The NumPy fallback for `cv2.mean` matches OpenCV for integer images by scaling by `1 / count`. For a flat 7 × 7 block of 100, the mean changed `100.0` → `99.99999999999999`, so `sv.PixelateAnnotator` matches OpenCV on boxes smaller than `pixel_size`. ([#2955](https://github.com/roboflow/supervision/pull/2955))
    - `sv.DepthMap.from_png16` raises `ValueError` for a truncated PNG on NumPy older than 1.25, matching newer NumPy. ([#3068](https://github.com/roboflow/supervision/pull/3068))
    - `sv.JSONSink` no longer copies every buffered row when writing the file; only rows with a non-finite value or key are copied. ([#3105](https://github.com/roboflow/supervision/pull/3105), [#3164](https://github.com/roboflow/supervision/pull/3164))
    - Asset MD5 verification reads bounded chunks, reducing peak Python allocations when checking cached videos. ([#3031](https://github.com/roboflow/supervision/pull/3031))
- **Dependencies**: Minimum versions rise for Pillow, PyAV and pydeprecate, and OpenCV development groups are capped.
    - Pillow minimum `9.4` → `10.4`. Older versions can fail on empty crops or 16-bit Pillow drawings (`I;16`). Before `10.1`, `sv.RichLabelAnnotator` can raise `UnicodeEncodeError` on non-Latin labels without the `rtl` extra, and drawing on palette scenes (`P`, `PA`) can alter pixels outside the drawing. Before `10.3`, `sv.IconAnnotator` rejects 16-bit grayscale icons. ([#3045](https://github.com/roboflow/supervision/pull/3045), [#3068](https://github.com/roboflow/supervision/pull/3068))
    - `av` minimum `14.2` → `15.1`. Measuring frame rate for variable-frame-timing videos needs `VideoFrame.duration`, which PyAV `14.2` and `15.0` lack. ([#3068](https://github.com/roboflow/supervision/pull/3068))
    - `pydeprecate` minimum `0.9` → `0.14`. ([#3128](https://github.com/roboflow/supervision/pull/3128))
    - OpenCV development groups require versions below `5.1`. On macOS arm64, `supervision._cv2` fallback `uint8` bilinear resize and boolean image encoding differ from OpenCV `5.1`. ([#3158](https://github.com/roboflow/supervision/pull/3158))

### 0.32.3

- **Datasets and I/O**: Pascal VOC class ids follow sorted names, in-memory datasets compare image by image and `sv.JSONSink` writes valid JSON.
    - `sv.DetectionDataset.from_pascal_voc` now gives class ids in sorted class-name order. Previously, it processed images in sorted path order and appended newly encountered class names in sorted order within each file, so train and valid splits with the same classes could get different ids, and exporting both with `as_yolo` wrote one split's labels under the other split's class names. Datasets whose classes did not already appear in sorted order load with different `class_id` values. ([#3069](https://github.com/roboflow/supervision/pull/3069))
    - `sv.DetectionDataset` and `sv.ClassificationDataset` built from in-memory images now compare those images one by one. A dataset holding images of different sizes or channel counts was unequal even to itself, because the images could not be stacked into a single array. ([#3029](https://github.com/roboflow/supervision/pull/3029))
    - `sv.JSONSink` now writes `NaN` and infinite values as `null`. Previously it wrote them as `NaN`, `Infinity` or `-Infinity`, which are not valid JSON, so strict parsers such as `JSON.parse` in browsers raised `SyntaxError` on files with a missing value. Python's `json` module now reads these values as `None` instead of `nan`, `inf` or `-inf`. ([#3028](https://github.com/roboflow/supervision/pull/3028))
- **Packaging**: `import supervision` no longer warns or fails with pyDeprecate 0.12 and newer.
    - `import supervision` no longer prints six `FutureWarning`s with pyDeprecate 0.12 or newer, and no longer fails when `FutureWarning` is an error (`python -W error::FutureWarning`, or `filterwarnings = ["error"]` in pytest). pyDeprecate 0.12 renamed the `template_mgs` argument of `deprecated` to `message_template`; supervision now passes its deprecation messages under whichever name the installed pyDeprecate reads. ([#3043](https://github.com/roboflow/supervision/pull/3043))

### 0.32.2

- **Video**: browser-recorded WebM reports its real frame rate and `sv.process_video` keeps delayed audio.
    - `sv.VideoInfo.from_video_path` now reports the real frame rate of a browser-recorded WebM (`MediaRecorder`) instead of `1000.0`, and a frame count to match, so `sv.process_video` keeps the source's duration instead of writing a video that plays about 33x too fast. A rate above 240 fps is checked against the first frames; when it is more than twice their measured rate, the frame timestamps and count are measured across the file, or the count is scaled to the measured rate when that is not possible. Without OpenCV, the PyAV backend derives the rate from video packet timestamps, up to the end of the last frame, when the stream has no average rate, so both backends report the same rate. ([#3007](https://github.com/roboflow/supervision/pull/3007))
    - `sv.process_video(preserve_audio=True)` preserves audio delayed relative to the source video instead of moving it to the start of the output. Audio starting after a shortened output is omitted. ([#2988](https://github.com/roboflow/supervision/pull/2988))
- **Classification and images**: `get_top_k` orders ties and NaN predictably and `sv.crop_image` returns an empty Pillow image for an empty crop.
    - `sv.Classifications.get_top_k` now returns classes with equal confidence in their input order, so a tie for the best score goes to the first class, as `np.argmax` picks it. It reversed an ascending sort, which put the last tied class first, and with many classes, such as 1000 ImageNet scores in float16, returned tied classes in an arbitrary order. A NaN confidence now ranks last instead of first. `sv.ClassificationDataset.as_folder_structure` uses the top class to choose each image's folder, so it follows the same order. ([#2989](https://github.com/roboflow/supervision/pull/2989))
    - `sv.crop_image` returns an empty Pillow image, as it already returns an empty array for NumPy input, when the box has no pixels inside the image (outside it, or with no area). With the OpenCV backend, cropping an RGB, RGBA or palette Pillow image raised `cv2.error` from `cv2.cvtColor` in that case. ([#2970](https://github.com/roboflow/supervision/pull/2970))

### 0.32.0

- **Utilities and sinks**: `sv.box_weighted_box_fusion` fuses ensemble boxes, the box and image helpers no longer wrap or lose pixels, and `sv.JSONSink` rejects additional data that reuses a built-in field name.
    - `sv.box_weighted_box_fusion` — Weighted Box Fusion (WBF), a confidence-weighted alternative to `sv.box_non_max_suppression`. Instead of discarding overlapping boxes, it fuses each group of overlapping same-class boxes into one box whose coordinates are the confidence-weighted average of the group and whose score is the group's mean confidence. Invalid rows, such as non-finite coordinates or `x2 < x1`, raise `ValueError`. Based on Solovyev et al. (2019) ([#2455](https://github.com/roboflow/supervision/pull/2455), [#3021](https://github.com/roboflow/supervision/pull/3021)).
    - `sv.xyxy_to_xywh` now computes integer box widths and heights without wraparound. Integer inputs return `int64`, or `float64` when an output value exceeds the `int64` range, instead of negative extents caused by overflow. ([#2951](https://github.com/roboflow/supervision/pull/2951))
    - `sv.resize_image` with `keep_aspect_ratio=True` and `sv.letterbox_image` no longer lose 1 pixel on the fitted axis when its exact size is a whole number, for example a 640x427 image letterboxed to 640x640, which was resampled to 640x426 instead of only padded. The size is now calculated with integer arithmetic. ([#2952](https://github.com/roboflow/supervision/pull/2952))
    - `sv.JSONSink` now rejects additional data whose names collide with built-in detection fields, preventing custom metadata from silently overwriting coordinates, class IDs, confidence scores or tracker IDs. Rename such metadata fields, for example to `calibrated_confidence`. ([#2949](https://github.com/roboflow/supervision/pull/2949))
- The documentation site retries missing unversioned URLs under `/latest/` and preserves 404s for compact and dotted alpha and beta release tags. ([#3020](https://github.com/roboflow/supervision/pull/3020))

### 0.31.6

- **Images, files and the cv2-free fallback**: image shapes, writes and contours match OpenCV.
    - `sv.resize_image`, `sv.scale_image` and `sv.letterbox_image` now return `(H, W, 1)` for an `(H, W, 1)` grayscale image with OpenCV installed too, instead of `(H, W)`; the NumPy backend already kept the axis. `sv.tint_image` and `sv.grayscale_image` now accept `(H, W, 1)` images like `(H, W)` ones instead of raising. ([#2905](https://github.com/roboflow/supervision/pull/2905))
    - `sv.ImageSink.save_image`, dataset exports and other image writes now support more non-`uint8` images when OpenCV is not installed. 16-bit grayscale, BGR and BGRA PNGs keep 16 bits. JPEG, BMP and WebP files, and PNGs with unsupported sample types, get a saturated 8-bit copy. Multi-channel TIFFs with types other than `uint8` can still fail without OpenCV. Previously these writes raised `TypeError`, or returned `False` for grayscale images. ([#2901](https://github.com/roboflow/supervision/pull/2901))
    - `sv.mask_to_polygons` now lists polygons in the same order with and without OpenCV installed. The NumPy contour fallback returned them in raster order instead of OpenCV's `RETR_TREE` order, where each outline is followed by its holes and siblings come last-found first. One- and two-pixel contours from the fallback are now `int32`, as on OpenCV. Row scanning avoids repeatedly traversing wide contours. ([#2900](https://github.com/roboflow/supervision/pull/2900))
    - `create_batches` now yields each full batch before consuming the next item, so stopping early leaves the remaining source intact and a later source error does not discard a complete batch. ([#2893](https://github.com/roboflow/supervision/pull/2893))

### 0.31.5

- **Video and windows**: reading and showing frames.
    - `sv.get_video_frames_generator` stops reading and skipping when it reaches the requested end, avoiding errors from excluded frames. ([#2874](https://github.com/roboflow/supervision/pull/2874))
    - **Image window**: `sv.ImageWindow.show` now draws the frame on the call that opens a window, instead of leaving it blank until the next `show`. A new window opens at the frame's size, up to the screen size, and no longer grows on each redraw, which could stop `show` from returning for wide frames. ([#2881](https://github.com/roboflow/supervision/pull/2881))
    - `sv.ImageWindow` now fits frames when a window dimension is one pixel, preventing oversized single-row or single-column frames from being clipped. ([#2881](https://github.com/roboflow/supervision/pull/2881))
- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The OpenCV-free `cvtColor` fallback now accepts the same channel layouts as OpenCV for gray conversions: `COLOR_BGR2GRAY` takes a four-channel BGRA image (alpha ignored) and `COLOR_GRAY2BGR` takes an `(H, W, 1)` image. Both previously raised `ValueError`, so `sv.grayscale_image` failed on BGRA frames without OpenCV. (#2866)
    - The NumPy fallback for `cv2.blur` now blurs `uint16` and `int16` images with exact integer window sums and OpenCV's scaling precision (float32, or float64 for kernels larger than 32,768 `uint16` or 65,536 `int16` pixels), as it already did for `uint8`. It averaged in float64, which rounded exact `.5` means the other way, for example `3` returned instead of `2` for a window that sums to `15` over `6` pixels. (#2875)
    - The OpenCV-free `cvtColor` fallback now reads a float32 image for `COLOR_HSV2BGR` as OpenCV does: hue in degrees, saturation, value and the BGR result in `[0, 1]`. It previously applied the 8-bit scale to float32 input, and it now raises `ValueError` for the depths OpenCV rejects. (#2885)

### 0.31.4

- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The image-reading fallback now honors `IMREAD_GRAYSCALE` (`0`) for file and byte decoding, including `sv.load_image_from_url(..., cv_imread_flags=0)`, returning a two-dimensional `uint8` image instead of silently returning BGR. 8-bit PNG colors use decoder-compatible luminance rounding and JPEG requests native grayscale decoding before applying EXIF orientation; other codecs and color modes can retain Pillow/OpenCV conversion differences. ([#2841](https://github.com/roboflow/supervision/pull/2841))
    - The OpenCV-free image reader now retains the high byte when converting 16-bit grayscale PNG and TIFF images to 8-bit color. It previously rounded the discarded low byte, making values such as `129` decode to `1` instead of `0`. File and in-memory reads now match OpenCV; unchanged reads retain their original pixel values and bit depth. ([#2840](https://github.com/roboflow/supervision/pull/2840))
    - The NumPy fallbacks for `blur`, `approxPolyDP` and `intersectConvexConvex` now take OpenCV's parameter names (`src`/`borderType`, `curve`, and `p1`/`p2`/`handleNested`), so keyword calls such as `cv2.approxPolyDP(curve=contour, epsilon=2.0, closed=True)` work without OpenCV instead of raising `TypeError`. For strictly nested polygons, `intersectConvexConvex(handleNested=False)` now returns no intersection, matching OpenCV. (#2856)
    - The NumPy fallback for drawing operations and `cv2.copyMakeBorder` now saturates color components and rounds floating-point inputs for integer images, matching OpenCV within the signed 32-bit rounding range. Outside that range or for non-finite values, OpenCV rounding is undefined and fallback results may differ. Previously, integer colors wrapped around modulo their depth bitwidth, and out-of-bounds border constants raised `OverflowError` under NumPy 2.x. ([#2854](https://github.com/roboflow/supervision/pull/2854))
    - The NumPy fallback for `cvtColor(..., COLOR_BGR2GRAY)` now converts `uint16` images with OpenCV's 15-bit fixed-point weights, as it already did for `uint8`. It used the float path, which rounded differently and returned a value one lower for many pixels, for example `57` expected but `56` returned for BGR `(0, 1, 187)`. (#2855)

### 0.31.3

- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy `cv2.mean` fallback now accumulates `float32` pixels in `float64`, preserving small values when large positive and negative pixels cancel. For example, `[1e8, 1, -1e8]` now averages to `1/3` instead of `0`. ([#2820](https://github.com/roboflow/supervision/pull/2820))
    - The NumPy fallback for `line`, `polylines` and `drawContours` at `thickness` 1, and for `circle` outlines of `thickness` 1 and filled circles, now matches OpenCV pixel for pixel. These paths still used Pillow: on 2,000 random shapes, 66% of thin lines, 80% of thin circles and 82% of filled circles differed from `cv2`, and a filled radius-10 circle painted 349 pixels instead of 317. Thin segments now follow OpenCV's `clipLine` and `LineIterator`, and circles port the midpoint stepping of OpenCV's `Circle`. A negative circle radius now raises `ValueError`, as in OpenCV. ([#2808](https://github.com/roboflow/supervision/pull/2808))
    - The NumPy fallback for `fillPoly` and filled `drawContours` now matches OpenCV for polygons whose edges leave the canvas, extending the in-bounds parity of [#2730](https://github.com/roboflow/supervision/pull/2730). OpenCV takes an off-canvas edge's slope from its integer-clipped endpoints; the fallback used the original vertices, so 61% of random polygons leaving the canvas differed by a few boundary pixels (up to 52). `polygon_to_mask`, `sv.draw_filled_polygon` and `PolygonZone` masks are affected without OpenCV. ([#2810](https://github.com/roboflow/supervision/pull/2810))
    - The NumPy fallback for `blur` now rounds 8-bit results like OpenCV. It averaged in float64 and rounded exact halves to even, while OpenCV divides exact window sums with a fixed-point reciprocal that rounds them up, so kernels with an even area, such as `(2, 1)` or `(4, 4)`, were one gray level off on many pixels. Kernels of up to 256 pixels use OpenCV's fixed-point rounding, with saturation for maximum-valued two-pixel windows; larger ones use OpenCV's float32 reciprocal. `BlurAnnotator`, `HaloAnnotator` and `HeatMapAnnotator` are affected without OpenCV. ([#2811](https://github.com/roboflow/supervision/pull/2811))
    - The NumPy fallback for `connectedComponents` and `connectedComponentsWithStats` now numbers 8-connected components like OpenCV, by their first 2x2 block in raster order instead of their first pixel. Labels, `stats` rows and `centroids` rows were permuted relative to OpenCV whenever a component started on the lower row of a block pair before another started further right on the upper row; 131 of 282 random 8-connected masks were affected. ([#2812](https://github.com/roboflow/supervision/pull/2812))
    - The NumPy fallback for `addWeighted` now rounds 8-bit, 16-bit and float32 blends like OpenCV. It blended in float64, while OpenCV casts the weights to float32 and adds with two fused multiply-adds, so sums that land on or next to a half rounded the other way: with `alpha=0.3` and `beta=0.7`, 820 of the 65,536 pairs of 8-bit values were one level off. Opacities such as 0.3, 0.7 or 0.9 in `sv.ColorAnnotator`, `sv.MaskAnnotator`, `sv.draw_filled_polygon` and the other blending annotators are affected without OpenCV. 32-bit integer and float64 inputs keep the float64 path. (#2836)
    - The NumPy fallback for `resize` with `INTER_LINEAR` now matches OpenCV pixel for pixel on `uint8` images. It went through Pillow (or float64 math for RGBA and `fx`/`fy` resizes), which rounded differently from OpenCV's 11-bit fixed-point weights: on 996 random grayscale, BGR and RGBA resizes every result differed from `cv2.resize` by one level somewhere. Exact halvings (`fx=fy=0.5`) follow OpenCV's fast area path, and an unchanged size returns a copy. The reference is OpenCV's generic kernel; arm64 builds hand some grayscale and RGBA resizes to the Carotene HAL, which can differ by up to two levels. `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image`, `sv.PixelateAnnotator` and `sv.draw_image` are affected without OpenCV. Other dtypes keep the float path. (#2833)
- **Input validation and I/O**: invalid input fails early and downloads verify.
    - `sv.get_video_frames_generator` now rejects `stride=0` and negative strides with `ValueError` on first iteration, before opening the video or starting a prefetch thread. Previously these values could yield frames past `end`. ([#2819](https://github.com/roboflow/supervision/pull/2819))
    - `sv.assets.download_assets(VideoAssets.GROCERY_STORE)` no longer fails with `Downloaded asset 'grocery-store.mp4' failed MD5 verification`: the catalog now holds the checksum of the hosted file. ([#2804](https://github.com/roboflow/supervision/pull/2804))
    - `sv.ImageSink(overwrite=False)` now raises `FileExistsError` instead of silently replacing an existing image with the same filename, including dangling symlink destinations. Paths containing embedded null characters raise `ValueError` before writing, preventing native path truncation from bypassing the overwrite guard. ([#2800](https://github.com/roboflow/supervision/pull/2800))
    - Depth input validation now rejects unwrapped integer arrays instead of treating them as valid depth values. ([#2795](https://github.com/roboflow/supervision/pull/2795))

### 0.31.2

- **Sinks and I/O**: appended data, closed files and failed writes behave predictably.
    - Serialize NumPy boolean scalars as JSON booleans when saving JSON files. ([#2783](https://github.com/roboflow/supervision/pull/2783))
    - `sv.get_video_frames_generator` now releases its video capture when range validation or initial seeking fails, with or without prefetching. A secondary release error is logged without replacing the setup error. ([#2782](https://github.com/roboflow/supervision/pull/2782))
    - `sv.JSONSink.append` now snapshots appended data so reusing NumPy buffers or modifying nested metadata no longer changes previously appended rows before the JSON file is written. ([#2781](https://github.com/roboflow/supervision/pull/2781))
    - In-memory dataset image exports now raise `OSError` with the destination path when image writing fails, instead of returning normally with missing image files. This covers detection dataset exports and `sv.ClassificationDataset.as_folder_structure`. ([#2772](https://github.com/roboflow/supervision/pull/2772))
    - `sv.JSONSink.write_and_close()` now does nothing once the file is closed. Calling it inside a `with` block made the block's exit call it again and raise `ValueError: I/O operation on closed file.`; `sv.CSVSink.close()` already returned early in that case. (#2771)

### 0.31.1

- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy fallback for `ellipse` now matches OpenCV's `Ellipse2Poly` / `EllipseEx` rasterization for full ellipses, partial arcs, rotation, thick strokes, fills and geometry that leaves the canvas. A `(25, 15)` ellipse at `thickness=2` previously painted 308 pixels against OpenCV's 380, and filled arcs differed at their boundary. The fallback now ports OpenCV's sine table, fixed-point ellipse sampling, `ThickLine` and `FillEdgeCollection` paths. ([#2740](https://github.com/roboflow/supervision/pull/2740))
    - The NumPy fallback for `circle` now centres a thick outline on the radius, like OpenCV, instead of growing it inward from the bounding box. Every thick circle the fallback drew (`CircleAnnotator`, `DotAnnotator` outlines, key points) was shrunk by half its thickness: `thickness=5` at radius 10 covered radii 5–10 instead of about 7.5–12.5. Thick outlines now go through the fallback `ellipse`, which matches `cv2.circle` pixel for pixel. Filled circles and 1-pixel outlines are unchanged. (#2765)
    - Image writing without OpenCV now accepts explicit single-channel grayscale arrays and saves BGRA images as JPEG by discarding alpha. In-memory dataset exports no longer lose these JPEG images. ([#2754](https://github.com/roboflow/supervision/pull/2754))
    - Video reading without OpenCV now handles files with audio streams before the first video stream. Frame decoding, metadata, frame counting and seeking select the first video stream independently of its container index. ([#2746](https://github.com/roboflow/supervision/pull/2746))

### 0.31.0

- **cv2-free fallback**: the NumPy fallback follows OpenCV more closely.
    - The NumPy `resize` fallback now samples the same source pixel as OpenCV for `INTER_NEAREST` when `dsize` is given. It used the exact integer ratio `x * src // dst`, while OpenCV steps through the source with the reciprocal of the size ratio. At some whole-number positions of `x * src / dst`, reciprocal multiplication rounds below the integer: a 6-pixel ramp resized to 34 wide picks pixel 2 at `x = 17`, not 3. These differences also made `sv.CompactMask.resize`, which derives its grid from this call, give different masks with and without OpenCV installed. ([#2722](https://github.com/roboflow/supervision/pull/2722))
    - The NumPy fallback `line`, `polylines` and `drawContours` outline now match OpenCV's `LINE_8` rasterization for `thickness` 2 or more, including segments that leave the canvas. The fallback used Pillow's square-ended wide lines, while OpenCV draws each segment as a fixed-point quadrilateral with round caps; on 2,000 random lines every one differed, by a median 24% of OpenCV's pixels. The fallback now ports OpenCV's `ThickLine`, `FillConvexPoly` and `Line2`. Consumers using `LINE_8`, such as `sv.draw_line` and `sv.draw_polygon`, receive the corrected pixels. Antialiased drawing (`LINE_AA`) remains unsupported by the fallback, including calls from `LineZoneAnnotator`. `thickness=1` lines are unchanged. (#2727)
    - The NumPy fallback for `cv2.fillPoly` now uses OpenCV-compatible line and scanline rasterization, so `polygon_to_mask`, polygon drawing, and `PolygonZone` paint the same boundary pixels with or without OpenCV installed for polygons within the image bounds. ([#2730](https://github.com/roboflow/supervision/pull/2730))
- `sv.process_video` now stops its reader when a callback or frame write fails, including callback interruption, instead of decoding the rest of the source before raising the error. Shutdown releases the source capture and waits for queued writes unless the writer itself fails; an active backend decode or write is allowed to finish. Decoding and callback errors retain their original exceptions when capture or output-writer release also fails; secondary cleanup failures are logged. ([#2720](https://github.com/roboflow/supervision/pull/2720))
- mypy now type checks the test helpers and the `assets`, `classification`, `cv2`, `depth`, `draw`, `geometry` and `validators` test packages under the project's strict settings, the first slice of removing the `tests.*` `ignore_errors` override. The 75 errors these packages had are fixed with annotations and narrowing only, no test behaviour changes. The remaining test packages stay exempt for now. (#2728)
- `sv.CSVSink` now writes NumPy arrays in `detections.data` and `custom_data` as JSON lists, as `sv.JSONSink` does, instead of through numpy's `str()`. A 1536-d float32 embedding was truncated to 6 of its values with `...`, any array of up to 1000 elements was written space-separated without commas so `json.loads` could not read it, and oriented-box `xyxyxyxy` corners were split across lines. Each cell now holds `json.dumps(array.tolist())`, so float32 data round-trips exactly (`NaN` and `Infinity` are written as Python's `json` does). Scalars, strings, 0-d arrays, lists, tuples and dicts are written as before, and arrays JSON cannot represent (such as complex or datetime arrays) keep their previous string form. ([#2707](https://github.com/roboflow/supervision/pull/2707))

### 0.30.9

- `sv.get_video_frames_generator` now reads until the stream ends when no `end` is given, instead of stopping at OpenCV's `CAP_PROP_FRAME_COUNT`. OpenCV estimates that count from container metadata: a WebM without a duration (as browsers record) reports a huge negative count, so no frames were yielded and `end` always raised `Requested frames are outbound`; a variable frame rate MKV or WebM can report fewer frames than it holds, cutting the video short. `sv.process_video` without `max_frames` had the same problem and now also reads to the stream end; with `max_frames`, a positive but too low frame count still caps the frames processed. A positive frame count still rejects an `end` past it. Videos read without OpenCV were not affected. ([#2672](https://github.com/roboflow/supervision/pull/2672))

### 0.30.8

- `sv.VideoSink` and `sv.process_video` now write video at OpenCV's quality when OpenCV is not installed. The PyAV fallback left the bit rate unset, so `mp4v`, the default codec, and `MJPG` came out at well under half the bit rate `cv2.VideoWriter` uses, at visibly lower quality. The fallback now sets the bit rate, rate tolerance, minimum quantizer and keyframe interval of OpenCV's FFmpeg writer for every codec except H.264, which already used libx264's CRF 23 default in both backends. Files grow with the bit rate, and `vp09` may encode more slowly into larger files; `codec="avc1"` keeps files small where an H.264 encoder is available. A frame rate of zero or less now leaves the fallback writer closed, so `sv.VideoSink` raises `RuntimeError` as with OpenCV; it used to write at PyAV's default frame rate. ([#2661](https://github.com/roboflow/supervision/pull/2661))
- `examples/speed_estimation/rfdetr_example.py` raised `AttributeError` when building its `ViewTransformer`, with or without OpenCV, because the private `supervision._cv2` layer lacked `getPerspectiveTransform` and `perspectiveTransform`. `supervision._cv2` now provides both: OpenCV's when installed, NumPy fallbacks otherwise. The fallback `getPerspectiveTransform` solves OpenCV's eight-equation system in float64, so it agrees with OpenCV to within OpenCV's float32 rounding of the system's product terms, not bit for bit. It raises `ValueError` for invalid points and an exactly singular system, but does not detect near-singular ones, where OpenCV switches to an SVD null-space solution. The fallbacks cover only OpenCV's default 2-D usage: `getPerspectiveTransform` takes no `solveMethod`, and `perspectiveTransform` rejects 3-D points, affine `(2, 3)` matrices and bool matrices. The public `sv` API is unchanged. ([#2652](https://github.com/roboflow/supervision/pull/2652))

### 0.30.7

- `sv.crop_image` now clips finite crop coordinates outside the 32-bit integer range to the image bounds before converting them to integers. Previously, the premature `int32` conversion could wrap an out-of-bounds box and return an empty crop for both NumPy and Pillow images. ([#2642](https://github.com/roboflow/supervision/pull/2642))
- `sv.process_video` now raises instead of hanging forever when a processed frame cannot be written. Once `VideoSink.write_frame` raised, the unguarded writer thread died while the main loop kept filling the bounded `writer_buffer` queue until it blocked the call with no timeout. Without OpenCV, the PyAV writer raises for every frame that is not a `uint8` array of the source video's shape, so a callback that resizes or crops frames hung the call after `writer_buffer` frames. Writer shutdown now waits for queued frames and any active write before releasing `VideoSink`, then raises the first write error as `RuntimeError("Writer thread raised: ...")` from the original exception, like reader errors; the shutdown marker is queued even when the bounded queue is full. A callback returning `None` (for example, one that forgets to `return` the annotated frame) was taken by the writer as its end-of-stream marker and hung the call the same way with either backend; it now raises `TypeError` naming the frame. Callbacks that return a frame the writer accepts are unaffected. (#2636)

### 0.30.6

- The published-docs tracking backfill now adds `utm.js` before `</body>` on legacy pages that predate `segment.js`. Pages with `segment.js` keep the existing placement; pages lacking both anchors remain counted as skipped. ([#2627](https://github.com/roboflow/supervision/pull/2627))
- `sv.pillow_to_cv2` — and with it every annotator plus `sv.crop_image`, `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image`, `sv.tint_image`, `sv.grayscale_image`, and `sv.plot_image` — now converts every Pillow mode to the 8-bit array `cv2.imread` would produce. It used to pass raw mode bytes through: 1-bit came back as `0`/`1` instead of `0`/`255`, `I;16`/`I` wrapped modulo 256 so a bright depth map drew as noise, `LA`/`PA` crashed in `cvtColor` on a 2-channel array, and CMYK drew its ink channels as RGB. Alpha is now dropped as `cv2.imread` drops it, 1-bit becomes `0`/`255`, 16-bit keeps its high byte, and CMYK/YCbCr/HSV/padded-RGB convert through Pillow. RGB, RGBA, grayscale, and palette images are unchanged. `sv.tint_image` and `sv.grayscale_image` also accept a single-channel `(H, W)` array or grayscale `Image`, as `sv.letterbox_image` already did. ([#2614](https://github.com/roboflow/supervision/pull/2614))
- `sv.CSVSink` now writes UTF-8 on every platform, preserving non-English detection labels and custom fields on Windows systems using a legacy default encoding. ([#2615](https://github.com/roboflow/supervision/pull/2615))

### 0.30.5

- `sv.VideoInfo.from_video_path`, `sv.get_video_frames_generator` and `sv.process_video` now turn a rotated video upright when OpenCV is not installed, as they already do with OpenCV. Phones store portrait clips as landscape frames with the turn recorded in the container's display matrix; the OpenCV-free fallback ignored it, so a portrait video loaded sideways with width and height swapped — models ran on sideways frames and `sv.VideoSink` saved the output sideways. (#2601)
- `sv.ImageSink` and the dataset exports that encode in-memory images now write JPEG and WebP at OpenCV's default quality (JPEG 95, lossless WebP) when OpenCV is not installed, instead of Pillow's defaults (JPEG 75, lossy WebP). A `.jpg` previously came out with visibly stronger compression artifacts (a third of the size for one test frame), and a `.webp` no longer held the frame's exact pixels; a fallback-written `.webp` is now larger, since lossless output is larger than the old lossy default. The fallback's in-memory encoder also now accepts `.jpe` (as a JPEG alias), `.tif`, `.jp2` and `.pgm`, all previously rejected with `False, None` even though file writes already accepted them. (#2592)
- `sv.IconAnnotator` and `sv.draw_image` now draw CMYK JPEG and TIFF images in their real colors when OpenCV is not installed. The fallback returned the four ink channels — cyan, magenta, yellow, black — as if they were blue/green/red/alpha, so an icon drew in the wrong colors, and a CMYK image with no black ink didn't draw at all. (#2602)
- `sv.draw_image` now scales a 16-bit PNG down to 8 bits on load instead of blending it straight into the 8-bit scene, which saturated every nonzero channel to `255`: a dark gray logo drew white, and a red of `200` drew as `255`. Eight-bit images, and images passed as arrays, are unaffected. (#2603)
- `sv.IconAnnotator` and `sv.draw_image` now keep the transparency of grayscale PNGs with alpha, RGB PNGs with a transparent color, and 1-bit PNGs, when OpenCV is not installed. The fallback returned Pillow's pixel layout instead of OpenCV's for `IMREAD_UNCHANGED`, so a grayscale-with-alpha icon failed with `ValueError: could not broadcast input array from shape (16,16,2) into shape (16,16,3)`, `sv.draw_image` failed with `ValueError: Image must have 3 or 4 channels.`, and a transparent-color RGB icon pasted with its transparent pixels drawn black. (#2588)
- `sv.plot_images_grid` now plots a single image in a `grid_size=(1, 1)` grid instead of failing with `AttributeError: 'Axes' object has no attribute 'flat'` — `plt.subplots` returns a lone `Axes` rather than an array for a 1x1 grid, which hit any code sizing the grid from the image count (e.g. `grid_size=(1, len(images))`) whenever there was only one image. (#2590)

### 0.30.4

- `sv.get_video_frames_generator` no longer reads `start` frames past `end` when `iterative_seek=True` — it counted `start` down to zero, then measured `end` from that zero instead of from `start` (`start=2, end=5` yielded frames 2 to 6 instead of 2 to 4; `start=4, end=6` yielded frames 4 to 9 instead of 4 to 6). A separate counter now keeps both seek modes aligned; `start=0` and non-iterative calls are unchanged. (#2583)

### 0.30.3

- `sv.scale_image` and `sv.resize_image(keep_aspect_ratio=True)` no longer derive a zero-sized target. Both truncate the computed output size with `int()`, so a small enough factor, or an aspect ratio too extreme for the target box, rounded an axis down to `0` and `cv2.resize` failed with `error: (-215:Assertion failed) inv_scale_x > 0`, an assertion that names nothing the caller passed. Each axis now keeps at least one pixel. This also fixes two callers: `sv.letterbox_image` could not fill the resolution it was asked for (a `1200 x 8` strip into `(100, 100)`), and `sv.CropAnnotator` with a `scale_factor` below `1` aborted the whole frame as soon as one detection box was a few pixels across. Sizes that did not round to zero are unchanged (#2564).
- `sv.tint_image` no longer tints the image it was given. It blended into its `image` argument via OpenCV's `dst`, so a NumPy input came back tinted for the caller too and `np.hstack([frame, sv.tint_image(frame, ...)])` produced two tinted halves. A Pillow input was already unaffected, because the ndarray conversion shielded it, so the same call had different aliasing depending on the input type. The blend now writes to its own buffer for both, matching `sv.resize_image`, `sv.letterbox_image`, `sv.scale_image` and `sv.grayscale_image` (#2562).
- `sv.process_video` no longer hangs forever when `max_frames` is larger than the number of frames in the video. The reader thread used to fail on the out-of-range `end` before enqueuing its sentinel, leaving the main loop blocked on the read queue. `max_frames` is now capped at the video length so the whole video is processed, and any error raised inside the reader thread is surfaced as `RuntimeError("Reader thread raised: ...")` from the original exception instead of stalling the call ([#2545](https://github.com/roboflow/supervision/issues/2545)).
- `sv.CSVSink` no longer lets a batch with no detections fix the CSV header. Appending an empty `sv.Detections` — the normal result for a frame in which nothing was detected — wrote a header without the `data` and `custom_data` columns, and every later row was then silently truncated to that schema, dropping fields such as `class_name` for the whole file. Empty batches now write nothing and leave the header to the first batch that actually carries detections; a run in which every batch is empty still writes the header alone, and the spurious "Field names do not match the header" warning those batches logged is gone ([#2539](https://github.com/roboflow/supervision/pull/2539)).

### 0.30.1

- `sv.pillow_to_cv2` now accepts RGBA images when the cv2-free fallback backend is active, matching OpenCV by dropping alpha and returning BGR channels.
- `import supervision` no longer loads PyAV's native libraries when the OpenCV backend is selected. PyAV is now imported lazily on first use by the PyAV-backed video/audio fallback, preventing a duplicate `libavdevice` warning (and possible crash) on macOS when both `av` and `opencv-python` are installed.

### 0.30.0

!!! failure "Python 3.9 Support Terminated"

    With the upcoming `supervision-0.30.0` release, we are terminating official support for Python 3.9, which reached end-of-life in October 2025. The minimum supported Python version is now **3.10**.

    Users on Python 3.9 should upgrade their environment before updating supervision.

- `sv.load_image_from_url` — load an image from an HTTP(S) URL as an OpenCV image, with optional on-disk caching under the shared supervision cache directory (`{tmpdir}/supervision/image-url/` by default, configurable via `cache_dir`) ([#2372](https://github.com/roboflow/supervision/pull/2372))
- `sv.get_video_frames_generator` now accepts `prefetch: int = 0` ([#2273](https://github.com/roboflow/supervision/pull/2273)). When `> 0`, frames are decoded on a background daemon thread and buffered in a bounded queue, overlapping I/O with consumer processing. Default `0` preserves the existing synchronous behaviour.
- **cv2-free fallback**: a private `_cv2` backend (NumPy and Pillow, PyAV for video) reimplements the OpenCV operations supervision needs, so the library now runs on `opencv-python-headless` or without any OpenCV wheel installed. OpenCV remains the primary backend when available; see **Changed** below for the new `av>=14.2` dependency this introduces.
    - Backend facade and dispatch mechanism between OpenCV and the fallback ([#2430](https://github.com/roboflow/supervision/pull/2430))
    - Image fallback — borders, resize, BGR↔gray conversion, and distance transform match OpenCV's fixed-point and half-pixel bilinear arithmetic exactly ([#2431](https://github.com/roboflow/supervision/pull/2431))
    - Geometry fallback — `approxPolyDP` follows OpenCV's stack traversal and closed-contour anchor selection; connected-component statistics are vectorized ([#2432](https://github.com/roboflow/supervision/pull/2432))
    - Drawing fallback — `copyMakeBorder` fills only channel 0 for a scalar border value, matching `Scalar(v)` semantics; `addWeighted` raises `ValueError` for a non-default `dtype` ([#2433](https://github.com/roboflow/supervision/pull/2433))
    - Text fallback — Hershey stroke fonts ([#2435](https://github.com/roboflow/supervision/pull/2435)), later replaced by Pillow and the bundled DejaVu Sans face, dropping the 143 KB glyph table ([#2440](https://github.com/roboflow/supervision/pull/2440)); `getTextSize` height/baseline padding is derived from the same `stroke_width` `putText` renders with ([#2441](https://github.com/roboflow/supervision/pull/2441))
    - Video fallback — file capture, writing, frame seeking, metadata, and `process_video(preserve_audio=True)` audio remuxing via PyAV's stream-template API ([#2438](https://github.com/roboflow/supervision/pull/2438))
    - Final fallback integration; removed unused raw `distanceTransform`, `getRotationMatrix2D`, and `warpAffine` compatibility symbols now that their only consumers use the smaller domain operations above ([#2439](https://github.com/roboflow/supervision/pull/2439))
- **Added**: [`sv.ImageWindow`](../utils/image_window.md/#supervision.image.window.ImageWindow) — tkinter + Pillow desktop window that replaces `cv2.imshow` / `cv2.waitKey`, usable regardless of which OpenCV wheel (or none) is installed. Key differences from cv2:
    - `wait_key()` returns a tkinter keysym `str` (e.g. `"q"`, `"Escape"`) or `None`, not an `int` — update `key == ord("q")` to `key == "q"`.
    - Mouse callback signature is `(x: int, y: int, event_type: str)` where `event_type` is `"down"`, `"up"`, or `"move"` — incompatible with cv2's `(event, x, y, flags, param)`.
    - Only left-button events are captured; scroll, right-button, and modifier flags have no equivalent.
    - Requires `python3-tk` (not pip-installable): `sudo apt-get install python3-tk` on Debian/Ubuntu, `brew install tcl-tk` on macOS with Homebrew/pyenv.
- **Breaking**: `sv.JSONSink` now emits native JSON types for numeric and boolean data fields instead of stringified values. Fields previously serialized as `"True"`/`"False"`, `"1"`/`"0.85"`, or `"400.0"` are now `true`/`false`, `1`/`0.85`, `400.0`. Downstream consumers that compare field values as strings (e.g. `row["score"] == "1"`) or use strict string-typed schema validators must be updated. `sv.CSVSink` remains textual, but its custom-data slicing now matches `sv.JSONSink`: NumPy arrays, lists, and tuples are sliced per row only when their length matches the detection count; mismatched-length values are broadcast unchanged ([#2400](https://github.com/roboflow/supervision/pull/2400)).
- **Breaking**: Supervision no longer installs an OpenCV distribution or provides an OpenCV extra. The default install uses the included fallback media backend; an existing compatible `cv2` remains the preferred backend automatically. If your application needs OpenCV-specific behavior, install exactly one wheel family selected for that application (for example `opencv-python-headless` or `opencv-python`), then restart the process. See the [OpenCV migration guide](../how_to/opencv_migration.md).
- `supervision` now requires `av>=14.2` as a mandatory install-time dependency for the PyAV cv2-free video fallback introduced during the OpenCV-optional transition ([#2438](https://github.com/roboflow/supervision/pull/2438)). This doesn't change any public API — code that used supervision correctly before still behaves the same — but environments that pin exact dependency sets or vendor dependencies need to account for the new `av` requirement.
- Reopening an existing `sv.CSVSink` or `sv.JSONSink` now starts a fresh output session: CSV files receive a new header and field schema, while JSON files no longer retain rows from the previous session ([#2459](https://github.com/roboflow/supervision/pull/2459)).
- Supervision now emits a `UserWarning` at import time when OpenCV is not installed and the cv2-free fallback backend is used, so users relying on OpenCV-specific behavior are alerted instead of silently falling back.
- **Fixed**: `sv.process_video` no longer risks hanging during shutdown; the sentinel enqueue is best-effort and worker joins are bounded. ([#2416](https://github.com/roboflow/supervision/pull/2416))
- **Fixed**: `ImageSink.save_image()` now raises `OSError` when `cv2.imwrite()` fails, and deprecation-warning control accepts the correct `SUPERVISION_DEPRECATION_WARNING` environment variable while still honoring the legacy misspelled alias.
- `sv.download_assets` now verifies MD5 hashes after fresh downloads and retries once when the downloaded payload is corrupted instead of accepting a bad file.
- **Fixed**: `sv.get_video_frames_generator` now releases the underlying `cv2.VideoCapture` via `try/finally`, so the decoder is freed when a consumer breaks out of iteration early rather than waiting for garbage collection. ([#2393](https://github.com/roboflow/supervision/pull/2393))

### 0.29.1

- **Fixed**: `sv.JSONSink` now serializes NumPy scalars (e.g. `np.int64` frame indices) in `custom_data` as JSON numbers instead of raising `TypeError` at close time. File handle is now guaranteed to close even when serialization fails. ([#2334](https://github.com/roboflow/supervision/pull/2334))

### 0.29.0

- **Added**: [`sv.process_video`](https://supervision.roboflow.com/0.29.0/utils/video/#supervision.utils.video.process_video) gains a `preserve_audio` parameter. When enabled, the audio stream from the source video is muxed into the output using ffmpeg. ([#2252](https://github.com/roboflow/supervision/pull/2252))
- **Fixed**: [`sv.process_video`](https://supervision.roboflow.com/0.29.0/utils/video/#supervision.utils.video.process_video) audio muxing path now correctly creates temp files on the same filesystem, decodes ffmpeg errors, and avoids muxing incomplete output. ([#2252](https://github.com/roboflow/supervision/pull/2252))
- **Fixed**: Letterbox utility now supports grayscale images. ([#2297](https://github.com/roboflow/supervision/pull/2297))

### 0.28.0

- **Added**: [`sv.ImageAssets`](https://supervision.roboflow.com/latest/assets/) for downloading sample images alongside existing video assets, useful for examples and tutorials. ([#932](https://github.com/roboflow/supervision/pull/932))
- **Fixed**: [`sv.VideoInfo.fps`](https://supervision.roboflow.com/latest/utils/video/#supervision.video.info.VideoInfo) now returns a `float` instead of a truncated `int`. Previously, frame rates like 23.976, 29.97, and 59.94 were silently truncated, causing frame-timing drift that accumulates over long videos. The type of `VideoInfo.fps` has changed from `int` to `float`; callers that pass `fps` to APIs requiring an integer (such as `deque(maxlen=...)` or `TraceAnnotator(trace_length=...)`) should wrap the value with `int()`. ([#2210](https://github.com/roboflow/supervision/pull/2210))
- **Fixed**: [`sv.CSVSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.csv_sink.CSVSink) now correctly slices numpy array values in `custom_data` per row. Previously the full array was written for every detection. ([#2199](https://github.com/roboflow/supervision/pull/2199))
- **Fixed**: [`sv.CSVSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.csv_sink.CSVSink) and [`sv.JSONSink`](https://supervision.roboflow.com/latest/detection/tools/save_detections/#supervision.io.json_sink.JSONSink) now slice plain Python `list` and `tuple` values in `custom_data` per detection row. Lists and tuples matching the detection count are indexed per row, consistent with `np.ndarray` behavior. ([#2216](https://github.com/roboflow/supervision/pull/2216))
- **Fixed**: [`sv.process_video`](https://supervision.roboflow.com/latest/utils/video/#supervision.video.process.process_video) now raises immediately when the user callback throws, instead of silently swallowing the exception and hanging until the writer is flushed. ([#2022](https://github.com/roboflow/supervision/pull/2022))

### 0.27.0

- **Added**: [`sv.tint_image`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.tint_image) to apply a solid color overlay to an image at a given opacity. Works with both NumPy and PIL inputs. ([#1943](https://github.com/roboflow/supervision/pull/1943))
- **Added**: [`sv.grayscale_image`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.tint_image) to convert an image to 3 channel grayscale for compatibility with color based drawing utilities. ([#1943](https://github.com/roboflow/supervision/pull/1943))
- **Added**: [`sv.get_image_resolution_wh`](https://supervision.roboflow.com/0.27.0/utils/image/#supervision.utils.image.get_image_resolution_wh) as a unified way to read image width and height from NumPy and PIL inputs. ([#2014](https://github.com/roboflow/supervision/pull/2014))
- **Changed**: [`sv.process_video`](https://supervision.roboflow.com/0.27.0/utils/video/#supervision.utils.video.process_video) now uses a threaded reader, processor, and writer pipeline, removing I/O stalls and improving throughput while keeping the callback single threaded and safe for stateful models. ([#1997](https://github.com/roboflow/supervision/pull/1997))

### 0.26.0

!!! failure "Removed"

    `supervision-0.26.0` drops `python3.8` support and upgrade all codes to `python3.9` syntax style.

!!! info "Tip"

    Supervision’s documentation theme now has a fresh look that is consistent with the documentations of all Roboflow open-source projects. ([#1858](https://github.com/roboflow/supervision/pull/1858))

- **Added**: Support for frame limitations and progress bar in [`sv.process_video`](https://supervision.roboflow.com/0.26.0/utils/video/#supervision.utils.video.process_video). ([#1816](https://github.com/roboflow/supervision/pull/1816))

### 0.25.0

- **Added**: a new video to the `supervision.assets` download catalog. ([#1657](https://github.com/roboflow/supervision/pull/1657))
    ```python
    from supervision.assets import download_assets, VideoAssets

    path_to_video = download_assets(VideoAssets.SKIING)
    ```
- Supervision can now be used with [`Python 3.13`](https://docs.python.org/3/whatsnew/3.13.html), most notably its ability to run [without the Global Interpreter Lock (GIL)](https://docs.python.org/3/whatsnew/3.13.html#whatsnew313-free-threaded-cpython). Dependency support for this is expected to be inconsistent, but if you try it, let us know the results! ([#1595](https://github.com/roboflow/supervision/pull/1595))

### 0.24.0

!!! failure "Removed"

    Supervision installation methods `"headless"` and `"desktop"` were removed, as they are no longer needed. `pip install supervision[headless]` will install the base library and harmlessly warn of non-existent extras.

- Supervision now depends on `opencv-python` rather than `opencv-python-headless`. ([#1530](https://github.com/roboflow/supervision/pull/1530))

### 0.23.0

- **Fixed**: Added a new method for [seeking to a specific video frame](https://supervision.roboflow.com/0.23.0/utils/video/#supervision.utils.video.get_video_frames_generator), for cases where traditional seeking fails. Enable with `iterative_seek=True`. ([#1348](https://github.com/roboflow/supervision/pull/1348))
    ```python
    import supervision as sv

    for frame in sv.get_video_frames_generator(
        source_path="<SOURCE_VIDEO_PATH>", start=60, iterative_seek=True
    ):
        # process frame
        pass
    ```
- **Fixed**: `plot_image` function now clearly indicates that the size is in inches. ([#1424](https://github.com/roboflow/supervision/pull/1424))

### 0.22.0

- **Added**: 📝 New Cookbooks: serialize detections into [json](https://github.com/roboflow/supervision/blob/de896189b83a1f9434c0a37dd9192ee00d2a1283/docs/notebooks/serialise-detections-to-json.ipynb) and [csv](https://github.com/roboflow/supervision/blob/de896189b83a1f9434c0a37dd9192ee00d2a1283/docs/notebooks/serialise-detections-to-csv.ipynb). ([#975](https://github.com/roboflow/supervision/pull/975))
- **Added**: internal change — file utility functions now support both `str` and `pathlib` paths. ([#1290](https://github.com/roboflow/supervision/pull/1290))

!!! failure "Removed"

    `FPSMonitor.__call__` has been removed due to deprecation. Use the attribute [FPSMonitor.fps](https://supervision.roboflow.com/0.22.0/utils/video/#supervision.utils.video.FPSMonitor.fps) instead.

### 0.19.0

- **Added**: [`sv.CSVSink`](https://supervision.roboflow.com/0.19.0/detection/tools/save_detections/#supervision.detection.tools.csv_sink.CSVSink) allowing for the straightforward saving of image, video, or stream inference results in a `.csv` file. ([#818](https://github.com/roboflow/supervision/pull/818))
    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("<SOURCE_MODEL_PATH>")
    csv_sink = sv.CSVSink("<RESULT_CSV_FILE_PATH>")
    frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

    with csv_sink:
        for frame in frames_generator:
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            csv_sink.append(detections, custom_data={"<CUSTOM_LABEL>": "<CUSTOM_DATA>"})
    ```
- **Added**: [`sv.JSONSink`](https://supervision.roboflow.com/0.19.0/detection/tools/save_detections/#supervision.detection.tools.json_sink.JSONSink) allowing for the straightforward saving of image, video, or stream inference results in a `.json` file. ([#819](https://github.com/roboflow/supervision/pull/819))
    ```python
    import supervision as sv
    from ultralytics import YOLO

    model = YOLO("<SOURCE_MODEL_PATH>")
    json_sink = sv.JSONSink("<RESULT_JSON_FILE_PATH>")
    frames_generator = sv.get_video_frames_generator("<SOURCE_VIDEO_PATH>")

    with json_sink:
        for frame in frames_generator:
            result = model(frame)[0]
            detections = sv.Detections.from_ultralytics(result)
            json_sink.append(detections, custom_data={"<CUSTOM_LABEL>": "<CUSTOM_DATA>"})
    ```

### 0.17.0

- **Added**: [`sv.assets`](https://supervision.roboflow.com/0.18.0/assets/) allowing download of video files that you can use in your demos. ([#476](https://github.com/roboflow/supervision/pull/476))
    ```python
    from supervision.assets import download_assets, VideoAssets

    download_assets(VideoAssets.VEHICLES)
    # "vehicles.mp4"
    ```

### 0.16.0

- **Added**: [`sv.draw_image`](https://supervision.roboflow.com/0.16.0/draw/utils/#supervision.draw.utils.draw_image) allowing to draw an image onto a given scene with specified opacity and dimensions. ([#449](https://github.com/roboflow/supervision/pull/449))
- **Added**: [`sv.FPSMonitor`](https://supervision.roboflow.com/0.16.0/utils/video/#supervision.utils.video.FPSMonitor) for monitoring frames per second (FPS) to benchmark latency. ([#280](https://github.com/roboflow/supervision/pull/280))
- **Fixed**: Poetry env definition allowing proper local installation. ([#477](https://github.com/roboflow/supervision/pull/477))

### 0.15.0

- **Added**: Supervision usage [example](https://github.com/roboflow/supervision/tree/develop/examples/traffic_analysis). You can now learn how to perform traffic flow analysis with Supervision. ([#354](https://github.com/roboflow/supervision/pull/354))
- **Changed**: [`sv.VideoSink`](https://supervision.roboflow.com/0.15.0/utils/video/#videosink) now allows to customize the output codec. ([#381](https://github.com/roboflow/supervision/pull/381))

### 0.12.0

!!! failure "Python 3.7. Support Terminated"

    With the `supervision-0.12.0` release, we are terminating official support for Python 3.7.

- **Added**: ability to [install](https://supervision.roboflow.com/) package in `headless` or `desktop` mode. ([#130](https://github.com/roboflow/supervision/issues/130))
- **Changed**: packing method from `setup.py` to `pyproject.toml`. ([#180](https://github.com/roboflow/supervision/pull/180))

### 0.11.0

- **Added**: additional `start` and `end` arguments to [`sv.get_video_frames_generator`](https://supervision.roboflow.com/0.11.0/utils/video/#get_video_frames_generator) allowing to generate frames only for a selected part of the video. ([#162](https://github.com/roboflow/supervision/pull/162))

### 0.10.0

- **Added**: [commit hash](https://github.com/roboflow/supervision/commit/d000292eb2f2342544e0947b65528082e60fb8d6): Supervision Quickstart [notebook](https://colab.research.google.com/github/roboflow/supervision/blob/main/demo.ipynb) covering Detection, Dataset and Video APIs.
- **Changed**: `sv.get_video_frames_generator` documentation to better describe actual behavior. ([#135](https://github.com/roboflow/supervision/pull/135))

### 0.9.0

- **Added**: ability to crop image using [`sv.crop`](https://supervision.roboflow.com/0.9.0/utils/image/#crop). ([#122](https://github.com/roboflow/supervision/pull/122))
- **Added**: ability to conveniently save multiple images into directory using [`sv.ImageSink`](https://supervision.roboflow.com/0.9.0/utils/image/#imagesink). ([#120](https://github.com/roboflow/supervision/pull/120))
    ```python
    import supervision as sv

    with sv.ImageSink(target_dir_path="target/directory/path") as sink:
        for image in sv.get_video_frames_generator(
            source_path="source_video.mp4", stride=10
        ):
            sink.save_image(image=image)
    ```

### 0.4.0

- **Added**: `plot_images_grid` to allow easy plotting of multiple images on single plot. ([#56](https://github.com/roboflow/supervision/pull/56))
- **Changed**: `show_frame_in_notebook` refactored and renamed to `plot_image`. ([#56](https://github.com/roboflow/supervision/pull/56))
