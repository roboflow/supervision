---
description: Release notes for annotators and drawing in the supervision Python library, every version from 0.1.0 to the latest.
date_modified: 2026-12-30
---

# Changelog: Annotators and drawing

Annotators, colors, palettes, drawing helpers and depth rendering. Entries are grouped by release, newest first. For the release list and pending changes, see the [changelog](../changelog.md).

### 0.34.4

- **Fixed**: `sv.OrientedBoxAnnotator` and `sv.ComparisonAnnotator` now draw oriented boxes with either flat `(N, 8)` or nested `(N, 4, 2)` corner arrays. ([#3457](https://github.com/roboflow/supervision/pull/3457), [#3532](https://github.com/roboflow/supervision/pull/3532), [#3549](https://github.com/roboflow/supervision/pull/3549))
- **Deprecated**: `sv.OrientedBoxAnnotator` still draws boxes whose corner count is not four, nested corners with more rows than detections, and grids of corners such as `(N, 2, 2, 2)`, which `0.34.3` drew only without OpenCV, but now warns. All of them raise `ValueError` from `0.37.0`. Of the flat arrays, only shapes `(N, 2)` and `(N, 0)` warn; others without eight values per row already raised an error. Pass one row of four corners per detection. ([#3457](https://github.com/roboflow/supervision/pull/3457), [#3549](https://github.com/roboflow/supervision/pull/3549), [#3554](https://github.com/roboflow/supervision/pull/3554), [#3559](https://github.com/roboflow/supervision/pull/3559))
- **Fixed**: Ellipse, box corner, circle, round box, blur, pixelate, crop, triangle, label, rich label, percentage bar, background overlay, heat map, dot, icon and trace annotators now draw boxes with reversed corners, such as `[40, 40, 10, 10]`, the same as ordered ones. Before, they could crash, draw nothing or draw differently; the dot and trace annotators were affected only with a non-default position such as `BOTTOM_CENTER`. The input `Detections` is not changed. Corner ordering respects masked coordinates, preserves custom anchor methods and avoids invoking subclass copy hooks. `sv.TraceAnnotator` still ignores a custom anchor method when a pending track (negative `tracker_id`) shares the frame. ([#3451](https://github.com/roboflow/supervision/pull/3451), [#3532](https://github.com/roboflow/supervision/pull/3532))

### 0.34.3

- **Fixed**: `sv.Color.from_hex` now raises a clearer `TypeError` for non-string inputs. The RGB, BGR, RGBA and BGRA tuple constructors report incomparable channel values with `ValueError` and reject NumPy durations at construction. Durations previously passed validation and could raise during conversion to hex. ([#3432](https://github.com/roboflow/supervision/pull/3432))

### 0.34.2

- **Fixed**: `sv.TraceAnnotator` no longer joins two boxes that share a `tracker_id` in one frame with a line. The rendered path uses the first anchor per tracker per frame, in that detection's color. ([#3409](https://github.com/roboflow/supervision/pull/3409), [#3428](https://github.com/roboflow/supervision/pull/3428))
- **Fixed**: `sv.Color.from_hex` no longer rejects surrounding whitespace that `sv.is_valid_hex` accepts. Parsing uses the supplied hex text even when a string subclass overrides `strip()`. ([#3405](https://github.com/roboflow/supervision/pull/3405))

### 0.34.0

- **Added**: `sv.BlurAnnotator` and `sv.PixelateAnnotator` take `use_mask=True` to filter the pixels inside `detections.mask` instead of the box, using only pixels inside the mask, so you can blur or pixelate the background by passing `detections.complement(resolution_wh)`. `kernel_size` or `pixel_size` is required with it. Hidden entries of a masked array mask count as background, hidden scene channels stay unchanged, and a very large `kernel_size` does not allocate padded images in proportion to its area. ([#3295](https://github.com/roboflow/supervision/pull/3295), [#3343](https://github.com/roboflow/supervision/pull/3343))
- **Changed**: `sv.MaskAnnotator` is faster with identical output. On BGRA scenes it paints only the pixels its masks cover when they are sparse, and blends large regions up to 32 rows at a time; it can paint larger BGR masks by channel, and without OpenCV it blends sparse masks within their individual crops. With 10 masks of 60×90 pixels spread over a 4K BGRA frame, a call takes about 9.6 ms instead of 70 ms and peak memory falls from about 210 MiB to 15 MiB. ([#3232](https://github.com/roboflow/supervision/pull/3232), [#3278](https://github.com/roboflow/supervision/pull/3278), [#3288](https://github.com/roboflow/supervision/pull/3288), [#3334](https://github.com/roboflow/supervision/pull/3334), [#3343](https://github.com/roboflow/supervision/pull/3343))
- **Changed**: `sv.ColorAnnotator` blends boxes on eligible 8-bit BGRA scenes up to 32 rows at a time instead of the whole region around them. Output is identical; other scenes and opacities keep the previous blend. With 10 boxes of 600×500 pixels on a 4K BGRA frame, a call takes about 86 ms instead of 103 ms and peak memory falls from about 352 MiB to 38 MiB. ([#3333](https://github.com/roboflow/supervision/pull/3333))
- **Changed**: `sv.HeatMapAnnotator` is faster with identical output. On scenes without an alpha channel it gathers the heat pixels once instead of twice. On BGRA scenes it composites up to 32 rows at a time, and only the heated pixels where they are sparse. With 10 heated spots spread over a 4K BGRA frame, a call takes about 20 ms instead of 90 ms and peak memory falls from about 259 MiB to 103 MiB. ([#3247](https://github.com/roboflow/supervision/pull/3247), [#3308](https://github.com/roboflow/supervision/pull/3308))
- **Changed**: `sv.LabelAnnotator` on BGRA scenes composites each text line in a buffer of the text's size instead of the scene's, and on the Pillow fallback reuses measurements and small monochrome masks for repeated labels within a frame. Output is identical; BGR and gray scenes, mirrored and non-ASCII text, and text with coordinates outside the 32-bit range are drawn as before. With 10 short labels on a 4K BGRA frame, a call takes about 0.43 ms instead of 2.7 ms and peak memory falls from about 8.0 MiB to 0.07 MiB. ([#3280](https://github.com/roboflow/supervision/pull/3280), [#3306](https://github.com/roboflow/supervision/pull/3306))
- **Changed**: `sv.HaloAnnotator` blurs only the parts of the frame around the masks instead of the whole frame, with unchanged results for 8-bit images. With 10 separate masks of 60×90 pixels on a 1080p BGR frame, a call takes about 5.2 ms instead of 14 ms and peak memory falls from about 16 MiB to 1.8 MiB. The whole frame is still blurred, as before, when there are more than 64 masks, when a mask has no pixels (for a compact mask, none in its stored crop, even if the crop extends past the frame), is outside the frame or does not match the frame size, when `kernel_size` is not a positive integer, when custom color classes or array subclasses for color lookup are used, or when the regions would cover half of the frame or more. ([#3231](https://github.com/roboflow/supervision/pull/3231))
- **Changed**: `sv.CropAnnotator` copies only the crops instead of the whole scene when the boxes have a total area of less than half of it. On 8-bit BGRA scenes, crops and other overlays that are fully opaque, such as `sv.IconAnnotator` icons, can be pasted without blending when the scene has a compatible pixel layout; array subclasses such as masked arrays, non-uint8 overlays and scenes with incompatible strides are still blended. Output is identical. With 10 boxes of 160×320 pixels spread over an opaque 4K BGRA frame, a call takes about 2.3 ms instead of 31 ms and peak memory falls from about 43 MiB to 3.5 MiB. ([#3307](https://github.com/roboflow/supervision/pull/3307))
- **Changed**: Without OpenCV, thick polyline outlines on contiguous uint8 BGR frames can use smaller per-segment masks when the edges cover a small part of their bounding box. ([#3289](https://github.com/roboflow/supervision/pull/3289))
- **Changed**: Painting a partial selection with `sv.LabelMapAnnotator`, `sv.DepthAnnotator`, `sv.NormalMapAnnotator` or `sv.GradientMapAnnotator` onto a scene whose pixels overlap in memory, or a masked scene whose mask shares that memory, raises `ValueError`. Pass `scene.copy()` for such a scene. ([#3343](https://github.com/roboflow/supervision/pull/3343))
- **Fixed**: `sv.DepthAnnotator`, `sv.NormalMapAnnotator` and `sv.GradientMapAnnotator` preserve the scene's mask when drawing on a NumPy masked array, even when every map pixel is valid. ([#3297](https://github.com/roboflow/supervision/pull/3297))
- **Fixed**: When blending a partially masked label map, `sv.LabelMapAnnotator` leaves masked entries unpainted and preserves the scene's mask. Fully masked label maps remain unsupported. ([#3343](https://github.com/roboflow/supervision/pull/3343))
- **Fixed**: `sv.DepthMap.measure_detections` measures depth inside each oriented box when detections have corners but no masks, given as `(N, 4, 2)` or as flat `(N, 8)`, the layout that `sv.Detections.with_nmm` and `sv.Detections.with_fusion` keep. It raises `ValueError` if the corners have another shape or a fully finite polygon has truncated pixel coordinates outside the `int32` range. A polygon with any non-finite corner yields `NaN`. Large finite depths no longer overflow when averaging the two middle pixels. Masks still take priority, and ordinary boxes keep their existing rounding and clipping. ([#3315](https://github.com/roboflow/supervision/pull/3315), [#3339](https://github.com/roboflow/supervision/pull/3339))

### 0.33.4

- **Fixed**: `sv.DepthMap.value_at` selects the correct pixel and applies the bounds check at scaled boundaries when `resolution_wh` is set. ([#3290](https://github.com/roboflow/supervision/pull/3290))

### 0.33.3

- **Changed**: `sv.HaloAnnotator` uses vectorized exact arithmetic for large `int64` and `uint64` halo pixels when all weights in a blend batch are at most 1 and have at most `float64` precision. This avoids per-channel Python arithmetic while preserving exact movement toward the halo color. ([#3234](https://github.com/roboflow/supervision/pull/3234))
- **Fixed**: `sv.HaloAnnotator` now produces the same result for very large opacity values under `np.errstate(all="raise")` as under NumPy's default settings, without raising `FloatingPointError`. ([#3268](https://github.com/roboflow/supervision/pull/3268))
- **Fixed**: `sv.VertexLabelAnnotator` with `smart_position=True` now limits label pushes to the frame when the label fits, as `sv.LabelAnnotator` and `sv.RichLabelAnnotator` already do. A label's padded box larger than the frame cannot fit and is aligned to the left or top edge during a push. Before, overlapping vertex labels were spread apart without regard to the frame, so a push could move a label off the image, where it is not drawn at all: for five key points at `y = 150`, `x = 250` to `258`, on a 300x300 frame, the label of the key point at `x = 256` was pushed to `x = 304` to `334` and disappeared. Labels whose boxes stay within the frame are placed as before; a label that already crosses a frame edge can be pulled back inside. A label entirely outside the frame stays where it is and takes no part in spreading. ([#3263](https://github.com/roboflow/supervision/pull/3263))
- **Fixed**: `JointAngleAnnotator` skips a joint whose arc and label, including the stroke of thick label text, lie entirely outside the scene. A joint near the edge of the 32-bit pixel range no longer raises `cv2.error` while drawing its label or paints a stray full-width stripe across the frame; joints that paint any pixel of the scene draw exactly as before. `VertexEllipseAreaAnnotator` on Pillow `La` images now works only inside each ellipse's bounding box, clipped to the frame, instead of allocating full-frame temporary arrays for every ellipse (a peak of about 37 MB or more per ellipse at 1920x1080); the output is unchanged. The saving depends on how much smaller that box is than the frame: an ellipse whose box covers the frame still allocates frame-sized arrays. `sv.joint_angles` no longer raises `FloatingPointError` for tiny or subnormal coordinates when NumPy is set to raise on underflow (`np.seterr(under="raise")`). ([#3262](https://github.com/roboflow/supervision/pull/3262))
- **Fixed**: On a Pillow image in mode `La` (grayscale with premultiplied alpha), paint of a transparent pixel's own luminance now turns visible in two more cases, as it already did elsewhere. Text drawn by `sv.draw_text` without a background stayed transparent: default black text on a transparent black `La` image changed no pixel. And inside a custom annotator, drawing helpers, annotators and icon overlays called on an `(H, W, 1)` view of the scene, such as `scene[:, :, None]`, `scene.reshape(height, width, 1)` or `scene[:, ::2, None]`, recorded none of that paint: a black filled `sv.draw_rectangle` on `scene[:, :, None]` of a transparent black image left every pixel transparent, while the same call on `scene` made its pixels opaque. Both now record the paint, so its pixels turn opaque, or take a translucent paint's opacity, as on the 2-D scene; drawing that changes the luminance is unchanged. ([#3262](https://github.com/roboflow/supervision/pull/3262))
- **Fixed**: `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `smart_position=True` now spread labels within the frame. Before, the labels were spread apart without regard to the frame and then shifted back into it, so a label pushed past a frame edge could land on top of its neighbor again: for detections `[5, 10, 105, 200]` and `[30, 15, 130, 210]` near the top-left corner of a 640x480 frame, labelled `person 0.91` and `person 0.88`, the second label hid the end of the first. Now pushes are limited by the frame, although labels can remain overlapping when their calculated pushes are blocked by frame edges. Labels that spreading never pushes past a frame edge are placed as before. `supervision.detection.shapes.boxes.spread_out_boxes` takes a new optional `resolution_wh` argument for this and promotes low-precision floating coordinates during bounded spreading. Boxes entirely outside the frame do not take part in spreading. ([#3237](https://github.com/roboflow/supervision/pull/3237))
- **Fixed**: `sv.draw_text` and `sv.VertexLabelAnnotator` now size the background box of text that contains `\n` to cover every line. Before, the box covered only the first line, so the other lines were drawn outside it. This applies with OpenCV 5.0 and with the built-in fallback when OpenCV is not installed. ([#3245](https://github.com/roboflow/supervision/pull/3245))
- **Fixed**: `sv.LineZoneAnnotator` keeps all lines of multiline count labels from running past the left or top edge of the frame when orienting text to the line, also when a coordinate transform is given. The right and bottom edges are not checked. ([#3236](https://github.com/roboflow/supervision/pull/3236))

### 0.33.2

- **Changed**: `sv.TraceAnnotator` now ignores every negative tracker ID, as `sv.LineZone` does. Previously only `-1` was ignored, so an ID such as `-2` was stored and traced. With `sv.ColorLookup.INDEX`, each confirmed track keeps the color of its input row when an unconfirmed track comes before it, and a `tracker_id` of `-inf` no longer raises `OverflowError`. ([#3223](https://github.com/roboflow/supervision/pull/3223))
- **Changed**: `sv.IconAnnotator` and `sv.draw_image` now reduce a 16-bit image to 8 bits by dropping the low byte, as OpenCV does when it reads it at 8 bits. Previously, when the loader returned `uint16` samples, they rounded to the nearest value, so colour and alpha can now be one level lower, and alpha from `65280` to `65534` stays fully opaque. ([#3224](https://github.com/roboflow/supervision/pull/3224))
- **Fixed**: `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `max_line_length` set now split a label into lines at the same line boundaries as `str.splitlines`, as they already did without it. A label ending in a newline no longer gets an extra blank line in its box, and a carriage return no longer stays inside a line as a raw character. ([#3200](https://github.com/roboflow/supervision/pull/3200))
- **Fixed**: When the effective color lookup is `sv.ColorLookup.TRACK`, a pending track (`tracker_id == -1`) now turns grey only in its main color. `sv.LabelAnnotator` and `sv.RichLabelAnnotator` draw its label text in `text_color`, and `sv.DotAnnotator` and `sv.TriangleAnnotator` draw its outline in `outline_color`; an empty secondary palette retains the grey fallback. Before, the text and outline turned grey too, so the label text vanished into its grey background and the outline into the grey shape. ([#3214](https://github.com/roboflow/supervision/pull/3214))
- **Fixed**: `sv.RichLabelAnnotator` now draws the colors it was given on Pillow images in the `CMYK`, `YCbCr`, `LAB` and `HSV` modes, such as a CMYK JPEG opened with `Image.open`, as `sv.LabelAnnotator` already does. Before, Pillow read each RGB color as values of the scene's own color space, so on a CMYK image a red label with white text came out solid black, and on the other modes the labels took unrelated colors. ([#3215](https://github.com/roboflow/supervision/pull/3215))
- **Fixed**: `sv.draw_image` now resizes a uint8 BGRA image whose alpha varies with alpha-weighted colors, as `sv.scale_image`, `sv.resize_image` and `sv.letterbox_image` already do. Before, the color hidden under fully transparent pixels, often black in a logo saved with a transparent background, bled into the visible edge, so a white logo drawn smaller or larger than its own size on a white scene got a grey outline. Images with uniform alpha, and images drawn at their own size, are unchanged. ([#3226](https://github.com/roboflow/supervision/pull/3226))
- **Fixed**: `sv.RichLabelAnnotator` now draws on Pillow palette images (modes `P` and `PA`): labels are drawn on a color copy of the scene, and painted pixels are written back as palette indices, including paint matching a transparent pixel’s color. RGB and RGBA palettes add the drawn colors as opaque entries in undefined slots, then reuse entries that no untouched pixel uses, never the background or transparency index. The most frequent drawn colors get the slots first, and colors left without one use the nearest opaque entry. Before, drawing a label raised `TypeError: color must be int, or tuple of one or two elements` on a `PA` image and could raise `ValueError: cannot allocate more than 256 colors` on a `P` image with a full palette, such as a 256-color GIF, and Pillow drew the text without antialiasing on `P` images. With the `rtl` extra installed, Arabic and Hebrew lines on palette images are now shaped with `khatt`, as on RGB and RGBA images. ([#3229](https://github.com/roboflow/supervision/pull/3229), [#3241](https://github.com/roboflow/supervision/pull/3241))
- **Fixed**: `sv.ComparisonAnnotator` now draws the legend for its non-empty `label_1`, `label_2` and `label_overlap` when both detection sets are empty, as it already did when either set had a detection. Before, it returned the scene unchanged, so in a video the legend disappeared from frames where neither set had a detection. Without OpenCV, text containing a line break now draws it as `?`, as OpenCV does, instead of raising `RuntimeError` on Pillow builds with Raqm. ([#3230](https://github.com/roboflow/supervision/pull/3230), [#3241](https://github.com/roboflow/supervision/pull/3241))
- **Fixed**: `sv.HaloAnnotator` no longer changes pixels outside the halo on scenes that are not `uint8`. Before, nearby rows were rewritten as `uint8` values, so on a `uint16` frame a pixel 220 px from the halo went from 1000 to 255, and on a `float32` frame 10.7 became 10.0. The old path could also alter the alpha channel of a 4-channel frame; the new one keeps it. Halo pixels are now blended in the scene's own dtype, with colors as 0–255 values as before. `uint8` scenes are unchanged. ([#3233](https://github.com/roboflow/supervision/pull/3233), [#3241](https://github.com/roboflow/supervision/pull/3241))

### 0.33.1

- **Fixed**: `sv.hex_to_rgba` and hex-string annotator colours now raise `ValueError` for signs, spaces inside the digits or non-ASCII digits like a fullwidth `１`: `"#-10000"` and `"# 1 1 1"` are rejected, as in `sv.Color.from_hex` and `sv.is_valid_hex`. Only ASCII hexadecimal digits are accepted; underscores remain invalid, and whitespace around the whole string is still ignored. Previously signs, internal spaces and non-ASCII digits could be parsed, and a minus sign could give a negative channel. Annotators already rejected a negative red, green or blue channel but ignored a negative alpha, so a colour such as `"#010203-1"` now raises there too. ([#3180](https://github.com/roboflow/supervision/pull/3180))
- **Fixed**: `sv.IconAnnotator` no longer draws black bars around icons without an alpha channel, such as JPEG or RGB PNG icons, whose aspect ratio differs from `icon_resolution_wh`. The padding added to keep the aspect ratio is now transparent, as it already was for icons with alpha. ([#3168](https://github.com/roboflow/supervision/pull/3168))

### 0.33.0

- **Drawing and annotators**: Drawing supports more NumPy views, copies smaller regions and handles BGRA edges and text more consistently.
    - With OpenCV, `sv.draw_line`, `sv.draw_rectangle`, `sv.draw_filled_rectangle`, `sv.draw_polygon`, `sv.draw_filled_polygon`, `sv.draw_text`, `supervision.draw.primitives.draw_rounded_rectangle`, both `sv.LineZoneAnnotator` variants and `sv.PolygonZoneAnnotator` with `opacity=0` draw in place on writable, non-contiguous `numpy.ndarray` views such as `frame[..., ::-1]`, column steps and transposes. Array subclasses such as `numpy.memmap` are excluded. Copy and write-back raise `ValueError` when strides cannot prove pixels are separate. Filled polygon-zone annotation returns a new image. Translucent fills using `addWeighted` raise `ValueError` for writable scenes with potentially overlapping rows, such as an `as_strided` view with row steps shorter than a row. Transparent BGRA and NumPy blending support those views. ([#3102](https://github.com/roboflow/supervision/pull/3102), [#3104](https://github.com/roboflow/supervision/pull/3104), [#3112](https://github.com/roboflow/supervision/pull/3112))
    - Shape helpers copy only their drawing region when OpenCV cannot draw directly. Translucent fills on contiguous BGR, grayscale and opaque BGRA blend locally below half-frame coverage. On 4K, 100 translucent boxes took about 0.5 s → 1 ms, and 100 outlines on an RGB view about 5 s → 3 ms. `sv.LineZoneAnnotator` copies the whole view when OpenCV requires layout conversion. ([#3116](https://github.com/roboflow/supervision/pull/3116))
    - `sv.BoxAnnotator`, `sv.DotAnnotator`, `sv.TriangleAnnotator` and `sv.LabelAnnotator` also copy only the regions they draw on views OpenCV cannot draw into directly. With 50 detections on a 4K view, `annotate()` took about 44 ms → up to about 4.3 ms and peak memory about 24 MiB → at most 1.7 MiB. Whole-frame copies apply at half-frame coverage or more, for boxes outside OpenCV's coordinate range, negative `text_scale` or non-ASCII labels, and `LabelAnnotator` subclasses overriding `draw_rounded_rectangle`. A failed draw leaves the view untouched, and empty scenes behave as before. Whole-copy crowded frames can take up to about 15% longer and contiguous frames about 10–20% longer (about 1 µs per shape). ([#3131](https://github.com/roboflow/supervision/pull/3131), [#3140](https://github.com/roboflow/supervision/pull/3140))
    - `sv.BlurAnnotator`, `sv.PixelateAnnotator`, `sv.IconAnnotator`, `sv.MaskAnnotator`, `sv.ColorAnnotator` and `sv.BackgroundOverlayAnnotator` skip the whole-view copy for non-contiguous scenes. OpenCV may copy the input for `BackgroundOverlayAnnotator`. Blurring two regions of a 4K RGB view took 43 → 0.8 ms and 24 → 0.5 MiB. ([#3104](https://github.com/roboflow/supervision/pull/3104))
    - `sv.draw_text` copies only the text region on non-BGRA views OpenCV cannot draw into directly. On a 4K view, 100 labels took about 4–7 s → 10 ms. Mirrored or non-ASCII text and regions entirely outside the scene require a whole-view copy. BGRA text keeps descenders, including after a newline, and mirrored BGRA text is no longer clipped with OpenCV `5.1`. With OpenCV `5.0` only, negative `text_scale` raises `ValueError` in `sv.draw_text` and OpenCV-backed label annotators to prevent a possible process abort. Without OpenCV, Pillow builds using Raqm raise `RuntimeError` for newlines in BGR and BGRA text. ([#3113](https://github.com/roboflow/supervision/pull/3113), [#3115](https://github.com/roboflow/supervision/pull/3115), [#3119](https://github.com/roboflow/supervision/pull/3119), [#3160](https://github.com/roboflow/supervision/pull/3160))
    - `sv.MaskAnnotator` and `sv.HaloAnnotator` paint tight foreground regions for dense masks and use the stored crop for `sv.CompactMask`, which may span the frame. `sv.MaskAnnotator` skips blending when nonempty compact masks lie wholly outside the scene. `sv.HaloAnnotator` uses BGR mask luminance as coverage so halo strength matches between grayscale and color scenes with a multicolor palette. The grayscale halo color uses the blue channel. ([#3037](https://github.com/roboflow/supervision/pull/3037), [#3039](https://github.com/roboflow/supervision/pull/3039), [#3147](https://github.com/roboflow/supervision/pull/3147))
    - `sv.ColorAnnotator` blends within rectangle bounds on non-BGRA scenes. `sv.HeatMapAnnotator` blends active pixels. `sv.HeatMapAnnotator.heat_mask` is updated in place at the same resolution. Copy it to keep a snapshot. `sv.TraceAnnotator` skips unused mask copies and caches smoothed splines. ([#3039](https://github.com/roboflow/supervision/pull/3039))
    - `sv.BoxCornerAnnotator` stops each corner line at the opposite edge when a box is shorter than `corner_length`. The stroke can extend beyond the box. ([#3095](https://github.com/roboflow/supervision/pull/3095))
    - `sv.Color.from_hex` and `sv.ColorPalette.from_hex` raise `ValueError` for multiple leading `#` characters, matching `sv.hex_to_rgba`, `sv.is_valid_hex` and hex-string annotators. A single leading `#` is optional. ([#3108](https://github.com/roboflow/supervision/pull/3108))
- **Fixed**: `sv.HeatMapAnnotator.annotate` returns a scene with zero height or width unchanged instead of raising `ValueError`. ([#3148](https://github.com/roboflow/supervision/pull/3148))

### 0.32.3

- **Annotators and images**: annotators draw visibly on BGRA scenes, OpenCV annotators draw on non-contiguous views, and `(H, W, 1)` grayscale images plot with the colormap.
    - Annotators now draw on writable non-contiguous NumPy views, such as a channel flip `frame[..., ::-1]`, a column step `frame[:, ::2]`, flips or a transpose, when OpenCV is installed. Before, OpenCV raised a layout error while the NumPy fallback drew the same pixels; both backends now annotate the view in place. `sv.LineZoneAnnotator`, `sv.LineZoneAnnotatorMulticlass` and `sv.PolygonZoneAnnotator` still raise on such views. ([#3036](https://github.com/roboflow/supervision/pull/3036))
    - Annotators that draw directly, such as `sv.BoxAnnotator`, `sv.LabelAnnotator`, the key point annotators and the line zone annotators, now draw visibly on BGRA scenes, such as a PNG read with `cv2.IMREAD_UNCHANGED`, with antialiased edges composited using their coverage. Before, these annotators padded the B, G and R color with alpha `0`, so they drew fully transparent pixels: invisible wherever alpha is honored, and holes in opaque scenes. The translucent fills of `sv.ColorAnnotator` and `sv.VertexEllipseAreaAnnotator` composite their coverage times `opacity` over the existing alpha and keep their own color instead of blending with the hidden color of transparent pixels. ([#3033](https://github.com/roboflow/supervision/pull/3033))
    - `sv.plot_image` and `sv.plot_images_grid` now draw grayscale images shaped `(H, W, 1)` with `cmap`, as they already did for `(H, W)` images. Without OpenCV they raised `ValueError`, and with OpenCV they ignored `cmap`. ([#3024](https://github.com/roboflow/supervision/pull/3024))

### 0.32.1

- **BGRA scenes**: annotators, drawing helpers and image resizing handle `(H, W, 4)` arrays.
    - `sv.MaskAnnotator`, `sv.HaloAnnotator`, `sv.BackgroundOverlayAnnotator` and `sv.ComparisonAnnotator` now annotate BGRA scenes, shaped `(H, W, 4)`, instead of raising `ValueError: shape mismatch` or `could not broadcast input array`. They composite colors using the scene's alpha, and covered pixels become opaque in proportion to the annotator's opacity. Comparison labels retain their alpha, including text that extends past a very small legend. ([#2956](https://github.com/roboflow/supervision/pull/2956), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.HeatMapAnnotator`, `sv.CropAnnotator` and `sv.IconAnnotator` now annotate BGRA scenes, shaped `(H, W, 4)`, instead of raising a channel mismatch error. Overlays use straight-alpha compositing, and crop borders are opaque; colors on opaque scenes match their BGR counterparts within resize rounding. ([#2958](https://github.com/roboflow/supervision/pull/2958))
    - `sv.RichLabelAnnotator` now annotates BGRA arrays, shaped `(H, W, 4)`, instead of raising `ValueError: could not broadcast input array from shape (H,W,3) into shape (H,W,4)`. The label is drawn opaque with the colors it has on the BGR copy of the scene, and the rest of the scene keeps its alpha. ([#2960](https://github.com/roboflow/supervision/pull/2960))
    - `sv.tint_image` now tints uint8 BGRA arrays, shaped `(H, W, 4)`, instead of raising a broadcast error. It composites the tint with straight alpha: transparent pixels become visible in proportion to `opacity`, opaque pixels remain opaque and match the BGR result within rounding, and `Color.a` is ignored. ([#2961](https://github.com/roboflow/supervision/pull/2961))
    - `sv.draw_line`, `sv.draw_rectangle`, `sv.draw_filled_rectangle`, `supervision.draw.utils.draw_rounded_rectangle`, `sv.draw_polygon`, `sv.draw_filled_polygon` and `sv.draw_text` now draw visibly on a BGRA scene, shaped `(H, W, 4)`, while keeping an opaque scene opaque. They passed OpenCV a BGR color, and OpenCV fills the missing alpha with 0, so the drawn pixels of an opaque scene became fully transparent. On a scene that is not opaque, a translucent fill and antialiased text are composited over the scene's alpha, so they keep their own color and may remain translucent. For filled rectangles and filled polygons, a zero-size scene is returned unchanged. ([#2957](https://github.com/roboflow/supervision/pull/2957), [#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.scale_image`, `sv.resize_image` and `sv.letterbox_image` now interpolate uint8 BGRA images whose alpha varies with alpha-weighted colors, so `sv.CropAnnotator` and `sv.IconAnnotator` no longer draw colored fringes along alpha edges from the color hidden under fully transparent pixels. RGB values near varying alpha can change substantially, and alpha values can differ by one level due to rounding; images with uniform alpha are unchanged. ([#3058](https://github.com/roboflow/supervision/pull/3058))
    - `sv.RichLabelAnnotator` now places each text line by its own measured bounds. With a tight `text_padding`, a low glyph such as a period no longer spills below the label background, which left translucent pixels on transparent BGRA scenes, and labels without capital-height glyphs, for example `car`, are centered in their background instead of sitting low. ([#3058](https://github.com/roboflow/supervision/pull/3058))

### 0.32.0

- **Removed**: the APIs deprecated in `0.29.0`, as scheduled for `0.32.0`: the public `validate_*` helpers (in `supervision.validators`, `supervision.detection.vlm`, `supervision.detection.core`, `supervision.annotators.utils` and `supervision.metrics.detection`), `sv.PercentageBarAnnotator.validate_custom_values`, `merge_inner_detection_object_pair`, `merge_inner_detections_objects` and `merge_inner_detections_objects_without_iou` in `supervision.detection.core`, and the `confidence` argument and attribute of `sv.KeyPoints`. Use `sv.KeyPoints.keypoint_confidence` instead; assigning to `sv.KeyPoints.confidence` now raises an `AttributeError` that points to it. ([#3019](https://github.com/roboflow/supervision/pull/3019), [#3021](https://github.com/roboflow/supervision/pull/3021))
- `resolve_color`, `resolve_color_idx` and `get_color_by_index` in `supervision.annotators.utils` are deprecated in `0.32.0` and will be removed in `0.35.0`. Pass a `sv.ColorPalette` as `color` together with `color_lookup` to the annotators instead, or use `sv.ColorPalette.by_idx` in place of `get_color_by_index`. `resolve_color` stays importable from `supervision.annotators.core` until `0.35.0` and warns the same way. ([#2343](https://github.com/roboflow/supervision/pull/2343), [#3021](https://github.com/roboflow/supervision/pull/3021))

### 0.31.7

- **Annotators and the OpenCV-free fallbacks**: oversized labels stay in view and the NumPy fallbacks follow OpenCV.
    - `sv.LabelAnnotator` and `sv.RichLabelAnnotator` with `smart_position=True` now keep an oversized label at the frame's left and top edges instead of shifting it past those edges. Shaped right-to-left text in `RichLabelAnnotator` retains its leading characters at the visible right edge. ([#2940](https://github.com/roboflow/supervision/pull/2940))
    - The OpenCV-free `contourArea` fallback now returns exactly what `cv2.contourArea` returns: it adds the shoelace terms in OpenCV's order and reads integer points as float32, as OpenCV does. It previously differed in the last bits for many float32 contours, and by more for integer coordinates above 2\*\*24, which could flip `sv.filter_polygons_by_area` at a `min_area` or `max_area` boundary between backends. (#2936)
    - The OpenCV-free `convertScaleAbs` fallback now scales in float32, as OpenCV does for every source depth, so values that land on a `.5` tie in float64 but not in float32 (for example `95 * 1.3`) round to the same `uint8` as OpenCV instead of one higher. It also does the multiply-add with a single rounding, like OpenCV's fused SIMD path, so offsets such as `38 * 1.3 + 0.1` give `50` rather than `49`. (#2935)

### 0.31.6

- **Annotators and colors**: drawing on more image types, falsy labels and exact colors.
    - `sv.RichLabelAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow grayscale image (`1`, `L`, `LA`, `I`, `F` or `I;16`), instead of raising `TypeError` or `ValueError`. ([#2916](https://github.com/roboflow/supervision/pull/2916))
    - Annotators now draw the requested colors on Pillow palette images (modes `P` and `PA`), instead of other colors or black. RGB palettes add drawn colors only in opaque slots unused by untouched pixels; RGBA palettes and colors without an available slot use the nearest opaque entry. Palette matching uses bounded batches and exact integer distances to reduce the cost of blurred or multicolor annotations. ([#2907](https://github.com/roboflow/supervision/pull/2907))
    - `sv.draw_image` now draws on grayscale scenes, shaped `(H, W)` or `(H, W, 1)`, and on BGRA scenes, like the other draw helpers, instead of raising a NumPy broadcast error. A grayscale scene receives the image's gray luminance, and on a BGRA scene the drawn pixels become opaque in proportion to the image's alpha and `opacity`. ([#2906](https://github.com/roboflow/supervision/pull/2906))
    - `sv.LabelAnnotator` and `sv.RichLabelAnnotator` now draw labels such as `0`, `np.int64(0)`, `0.0`, and `False` as text instead of empty background boxes. ([#2892](https://github.com/roboflow/supervision/pull/2892))
    - `sv.HeatMapAnnotator` now draws colors closer to OpenCV without OpenCV installed. The NumPy fallback of the HSV-to-BGR conversion computed in float64 and rounded, so many heat colors came out one level off. It now follows OpenCV's float32 arithmetic and the 32-pixel AVX2 block rounding used by x86-64 wheels. Linux wheels fuse a multiply-add, so a few colors can still differ by one level. Builds using other block sizes can also differ by one level near row ends. ([#2904](https://github.com/roboflow/supervision/pull/2904))
    - `sv.ColorPalette.from_matplotlib` now rounds palette colors to 8-bit values as Matplotlib's `to_hex` does, instead of truncating them. Channels stored as `n / 255` floats came out one level low, so the seventh `Accent` color was `#bf5b16` instead of `#bf5b17`; 8 of the 10 colors sampled by `from_matplotlib("viridis", 5)` and `from_matplotlib("plasma", 5)` were also one level off. ([#2903](https://github.com/roboflow/supervision/pull/2903))

### 0.31.5

- **Annotators**: annotating more image types and right-to-left labels.
    - `sv.RichLabelAnnotator` now draws Arabic and Hebrew labels correctly on RGB and RGBA images with the new `rtl` extra (`pip install "supervision[rtl]"`, which installs [khatt](https://github.com/DrEssam97/khatt)). Pillow joins Arabic letters and orders right-to-left text only when built with Raqm, which most Windows installs and many containers lack; there, `RichLabelAnnotator(font_path="NotoNaskhArabic-Regular.ttf")` drew `"سيارة 0.92"` as isolated letters in reverse order. Lines containing Arabic or Hebrew are now shaped in the label's font, with bundled Arabic and Hebrew fonts for glyphs it lacks, and right-aligned in the background box; other lines are drawn by Pillow as before. Other image modes fall back to Pillow, which requires Raqm for shaping and may not support every mode; a warning suggests converting to RGB or RGBA when Raqm is missing. Without the extra, a one-time warning names it when Raqm is missing. ([#2864](https://github.com/roboflow/supervision/pull/2864))
    - `sv.HeatMapAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The heat colors are blended as their gray luminance, as `sv.CropAnnotator` and `sv.IconAnnotator` overlays are, so a grayscale result matches the gray conversion of the same annotation on a BGR copy to within one gray level. ([#2872](https://github.com/roboflow/supervision/pull/2872))
    - `sv.VertexEllipseHaloAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The halo is blended with the first (blue) channel of its color, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2878](https://github.com/roboflow/supervision/pull/2878))
    - Annotators handed a `PIL.Image` now change only the pixels they draw. A transparent RGBA or LA background stays transparent, and a 16-bit (`I;16`) or 32-bit (`I`) image keeps its full depth, with drawn pixels scaled back to the 16-bit range. Previously the whole image went through an 8-bit round trip. ([#2883](https://github.com/roboflow/supervision/pull/2883))

### 0.31.3

- **Annotators**: grayscale scenes and short hex colors are accepted.
    - `sv.BackgroundOverlayAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. The background is blended with the first (blue) channel of the overlay color, the value OpenCV draws on a single-channel image, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2832](https://github.com/roboflow/supervision/pull/2832))
    - Annotators and `sv.hex_to_rgba` now accept 3- and 4-digit short hex colors such as `"#f0f"` and `"#f0f8"`, matching `sv.Color.from_hex`. Previously `sv.BoxAnnotator(color="#f0f")` raised `ValueError`. ([#2801](https://github.com/roboflow/supervision/pull/2801))
    - `sv.ComparisonAnnotator` now annotates grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. Each region is blended with the first (blue) channel of its color, the value OpenCV draws on a single-channel image, so a grayscale result equals the first channel of the same annotation on a BGR copy. ([#2803](https://github.com/roboflow/supervision/pull/2803))
- **Added**: the `examples/depth_showcase` example, which runs Depth Anything V2 Large, Apple Depth Pro and a YOLO depth model through `sv.DepthAnnotator` on video files, webcams and streams. It reads video files to EOF by default even when frame-count metadata is missing or inaccurate, validates frame limits, skips unusable depth maps during colour-range calibration, selects only devices supported by installed PyTorch, and keeps inference timing memory bounded. ([#2804](https://github.com/roboflow/supervision/pull/2804), [#2818](https://github.com/roboflow/supervision/pull/2818))

### 0.31.2

- `sv.CropAnnotator` and `sv.IconAnnotator` now annotate grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `IndexError` or `ValueError`. Crops keep the scene's channel layout, and icons are drawn as their gray luminance, blended by their alpha channel. ([#2788](https://github.com/roboflow/supervision/pull/2788))

### 0.31.1

- **Annotators**: more scene and key point inputs are drawn instead of rejected.
    - `sv.MaskAnnotator` and `sv.HaloAnnotator` now annotate grayscale scenes, shaped `(H, W)` or `(H, W, 1)` or given as a Pillow `"L"` image, instead of raising `ValueError`. Masks and halos take the first (blue) channel of their color, the gray value OpenCV writes for boxes and polygons on the same scene. ([#2755](https://github.com/roboflow/supervision/pull/2755))
    - Keypoint annotators use x/y when drawing accepted three-coordinate keypoints. Vertex and ellipse drawing no longer raises a tuple-unpacking error, and edge and label visibility checks ignore the extra coordinate. Rendering matches equivalent two-coordinate input, including missing-point and explicit-visibility handling. ([#2759](https://github.com/roboflow/supervision/pull/2759))
    - `sv.MaskAnnotator` no longer widens its blend region to the boxes of all-False masks, for dense masks and `CompactMask` alike, and skips blending when every `CompactMask` is all-False. Empty masks previously contributed their full bounding boxes, causing unnecessary image copies and blending outside the foreground region. `CompactMask` foreground counts are read from RLE without decoding; nonempty mask bounds and painted pixels are unchanged. ([#2741](https://github.com/roboflow/supervision/pull/2741))

### 0.31.0

- **Depth maps**: the new `sv.DepthMap` module loads, measures and draws depth.
    - Added `sv.DepthMap` and `sv.DepthAnnotator`, which colour a stereo disparity, metric depth or relative depth map over a NumPy or Pillow image: near objects warm, pixels without depth unpainted, in Turbo, Viridis, Cividis, Inferno, Magma or grayscale. It does not require OpenCV. ([#2691](https://github.com/roboflow/supervision/pull/2691))
    - Added `sv.DepthClipRange`, which keeps the colour scale of `sv.DepthAnnotator` fixed across a video. `DepthClipRange.from_depth_maps` computes one percentile range over a clip's maps, read once from a list or a generator, with bounded memory. ([#2692](https://github.com/roboflow/supervision/pull/2692))
    - `sv.DepthMap` now measures distance: `sv.DepthCamera` turns disparity into metres (`to_depth`), and `measure_detections` stores the median depth under each object in `detections.data["depth_m"]`, also from a map of another size than the image with `resolution_wh`. Also adds `resize`, `crop`, `value_at` and `sv.DepthAnnotator(scale="metric")`. ([#2693](https://github.com/roboflow/supervision/pull/2693))
    - Added `sv.DepthMap` loaders: `from_inference` (depth models served by Roboflow Inference, such as Depth Anything and YOLO26 depth), `from_ultralytics` (YOLO26 depth, in metres), `from_transformers`, and `from_png16` and `from_pfm` for dataset files such as KITTI and Middlebury. ([#2694](https://github.com/roboflow/supervision/pull/2694))
- `BlurAnnotator` and `PixelateAnnotator` preserve an explicit grayscale channel axis. Images shaped `(H, W, 1)` no longer fail with a broadcasting error when OpenCV returns a two-dimensional filtered region. ([#2725](https://github.com/roboflow/supervision/pull/2725))
- `sv.ComparisonAnnotator` now builds its mask union from `CompactMask` crops in place instead of allocating a full `(N, H, W)` mask stack, and reduces dense masks with a single `np.any`, lowering memory use on large images. ([#2495](https://github.com/roboflow/supervision/pull/2495))

### 0.30.9

- `sv.BoxAnnotator`, `sv.CropAnnotator`, `sv.PercentageBarAnnotator` and `sv.draw_rectangle` now draw a border of `thickness` 2 or more identically with and without `opencv-python`. The NumPy fallback drew the border entirely inside the rectangle, because Pillow's `ImageDraw.rectangle(outline=..., width=...)` only grows inward, while OpenCV centers each edge's band on the edge and rounds the four joints with a filled disc. A default `sv.BoxAnnotator()` box with `thickness=2` around (20, 20)–(80, 60) was 1 pixel smaller per side and painted 392 pixels instead of 596. The border now extends `(thickness + 1) // 2` pixels outside the rectangle. Filled rectangles and `thickness=1` borders are unchanged, except zero-height rectangles (a horizontal line or single point), which no longer draw 1 or 2 extra pixels. `thickness` must now be an integer of at most 32767, as in OpenCV, and a very large `thickness` no longer allocates memory proportional to its square. ([#2675](https://github.com/roboflow/supervision/pull/2675))
- The NumPy `cv2.resize` fallback now maps pixels with `fx`/`fy` when `dsize` is not given, as OpenCV does, not with the ratio of the rounded output size. `sv.PixelateAnnotator` (`fx=1 / pixel_size`) could sample the wrong source pixels without OpenCV; for a 13×10 region with `pixel_size=7`, every value differed from OpenCV's. ([#2690](https://github.com/roboflow/supervision/pull/2690))

### 0.30.6

- `sv.IconAnnotator` now draws a palette icon carrying its own alpha channel (Pillow's `PA` mode, storable in TIFF) instead of raising `ValueError: could not broadcast input array from shape (16,16,2) into shape (16,16,3)`. The OpenCV-free fallback mapped only `P` mode to color and left `PA` as Pillow's raw two-channel (index, alpha) array, which nothing downstream could use; `sv.draw_image` rejected it with `ValueError: Image must have 3 or 4 channels.`. This is the file-reading counterpart of the `PA` fix in `sv.pillow_to_cv2` ([#2614](https://github.com/roboflow/supervision/pull/2614)), which converts an in-memory Pillow image. A palette image with alpha now expands to color like `cv2.imread`. Palettes without alpha, and every read with OpenCV installed, are unchanged. ([#2624](https://github.com/roboflow/supervision/pull/2624))
- `sv.LabelAnnotator` now sizes the label background to fit a label containing a blank line (e.g. `"car\n\n0.95"`). The background measured a blank line as zero pixels tall while the text still drew it at full line height, so with the default `text_scale` and `text_padding=10`, the last line of that example ran 3 px past its background instead of sitting ~10 px inside it — each further blank line added another 14 px of drift. The background now reserves the same height for a blank line that the text uses. Labels without blank lines are unchanged. ([#2632](https://github.com/roboflow/supervision/pull/2632))

### 0.30.5

- `sv.IconAnnotator` now draws grayscale PNG icons instead of failing with `IndexError: tuple index out of range` — a grayscale PNG without alpha reads as a 2-D array, which the overlay (BGR/BGRA only) can't handle; PNG optimizers like `optipng`/`oxipng` convert all-gray RGB icons to grayscale, so this hit real assets. A 16-bit icon is now scaled to 8 bits on load instead of wrapping modulo 256 (a value of `60000` previously drew as `96`, near black); an icon that's neither 8-bit nor 16-bit now raises `ValueError` naming the file. (#2591)

### 0.30.4

- `sv.TraceAnnotator.annotate` no longer raises `ValueError: Length of color lookup 3 does not match length of detections 2` when a `custom_color_lookup` is passed alongside pending (`tracker_id == -1`) tracks — the annotator skips those detections but still resolved colors against the full-length lookup, although the other annotators accept the same detections and lookup. The lookup is now filtered alongside the detections, so each confirmed track keeps its own color; frames without pending tracks, and calls without `custom_color_lookup`, are unchanged. (#2586)

### 0.30.0

- `BaseAnnotator.requires_mask` — class-level `bool` flag on all annotators; `True` for `MaskAnnotator`, `PolygonAnnotator`, and `HaloAnnotator`; `False` for all others. Integrations can inspect this before materializing expensive mask payloads ([#2370](https://github.com/roboflow/supervision/pull/2370))
- `sv.hex_to_rgba` now rejects multiple leading `#` characters instead of silently normalizing them, matching `sv.is_valid_hex` and the documented single optional prefix.
- **Fixed**: `sv.Color(...)` now validates direct RGBA channel values and raises `ValueError` when any channel falls outside the 0-255 byte range.
- **Fixed**: `sv.ColorPalette.by_idx()` now raises a clear `ValueError` when called on an empty palette instead of leaking a `ZeroDivisionError`. Non-empty palettes keep the existing index-wrapping behavior. ([#2407](https://github.com/roboflow/supervision/pull/2407))
- **Fixed**: `sv.CropAnnotator.annotate` no longer raises `cv2.error` when detections extend outside the scene; out-of-bounds boxes are clipped to scene bounds and zero-area results are skipped silently. ([#2393](https://github.com/roboflow/supervision/pull/2393))
- **Fixed**: `sv.HeatMapAnnotator.annotate` no longer blanks the hottest region when the per-pixel hit count exceeds 255; the heat mask is now derived from the float32 accumulator directly, avoiding uint8 wrap-around. ([#2393](https://github.com/roboflow/supervision/pull/2393))
- **Fixed**: `sv.BackgroundOverlayAnnotator.annotate` no longer leaves detection regions tinted when bounding boxes have negative coordinates (extend outside the left or top scene boundary); boxes are now clipped to scene bounds before the detection region is restored. ([#2396](https://github.com/roboflow/supervision/pull/2396))
- **Removed**: unnecessary defensive `assert` statements from image annotators; invalid input now surfaces through normal validation instead of being silently skipped under `python -O` ([#2354](https://github.com/roboflow/supervision/pull/2354)).

### 0.29.1

- Performance [#2339](https://github.com/roboflow/supervision/pull/2339): `sv.HaloAnnotator` now uses the same CompactMask painting path as `sv.MaskAnnotator` via a shared `_paint_masks_by_area` helper. On a 1080p frame with 30 CompactMask detections, `HaloAnnotator` runs approximately 4× faster; annotated output is unchanged.

### 0.29.0

- **Fixed**: [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.29.0/detection/annotators/#supervision.annotators.core.HeatMapAnnotator) no longer crashes with a divide-by-zero when called with empty detections. ([#2269](https://github.com/roboflow/supervision/pull/2269))

### 0.28.0

- **Added**: [`sv.Color.from_hex`](https://supervision.roboflow.com/latest/utils/draw/#supervision.draw.color.Color.from_hex) now accepts 8-digit hexadecimal RGBA codes (e.g. `#ff00ff80`). [`Color.as_hex()`](https://supervision.roboflow.com/latest/utils/draw/#supervision.draw.color.Color.as_hex) serialises back, including alpha when not fully opaque. New utility functions `sv.hex_to_rgba`, `sv.rgba_to_hex`, and `sv.is_valid_hex` are exported at the top level. ([#2004](https://github.com/roboflow/supervision/pull/2004))
- **Added**: [`sv.BlurAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.BlurAnnotator) and [`sv.PixelateAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.PixelateAnnotator) now support dynamic sizing. When `kernel_size=None` or `pixel_size=None` (the new default), the size is computed per detection as a fraction of the shorter bounding-box dimension, producing consistent visual results across objects of different sizes. ([#709](https://github.com/roboflow/supervision/pull/709))
- **Fixed**: [`sv.TraceAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.TraceAnnotator) no longer crashes in `smooth` mode when a tracker remains stationary. Duplicate consecutive points caused `splprep` to fail; the annotator now deduplicates anchor points and falls back to a raw polyline when fewer than 4 unique points are available. ([#2217](https://github.com/roboflow/supervision/pull/2217))

### 0.27.0

- **Changed**: [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.27.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) and [`sv.RichLabelAnnotator`](https://supervision.roboflow.com/0.27.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator) now accept `text_offset=(x, y)` to shift the label relative to `text_position`. Works with smart label position and line wrapping. ([#1917](https://github.com/roboflow/supervision/pull/1917))

### 0.26.1

- **Fixed**: `border_thickness` parameter usage for [`sv.PercentageBarAnnotator`](https://supervision.roboflow.com/0.26.1/detection/annotators/#supervision.annotators.core.PercentageBarAnnotator). ([#1906](https://github.com/roboflow/supervision/pull/1906))

### 0.26.0

- **Changed**: [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) now supports the `smart_position` parameter to automatically keep labels within frame boundaries, and the `max_line_length` parameter to control text wrapping for long or multi-line labels. ([#1820](https://github.com/roboflow/supervision/pull/1820))
- **Changed**: [`sv.LabelAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) now supports non-string labels. ([#1825](https://github.com/roboflow/supervision/pull/1825))
- **Changed**: Improved the speed of HSV color mapping in [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.26.0/detection/annotators/#supervision.annotators.core.HeatMapAnnotator), approximately 28x faster on 1920x1080 frames. ([#1786](https://github.com/roboflow/supervision/pull/1786))

### 0.25.0

- **Added**: Smart Labels: when `smart_position` is set for [`LabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.LabelAnnotator), [`RichLabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator) or [`VertexLabelAnnotator`](https://supervision.roboflow.com/0.25.0/detection/annotators/#supervision.annotators.core.RichLabelAnnotator), labels move to avoid overlapping others. ([#1625](https://github.com/roboflow/supervision/pull/1625))
    ```python
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread("image.jpg")

    label_annotator = sv.LabelAnnotator(smart_position=True)

    model = YOLO("yolo11m.pt")
    results = model(image)[0]
    detections = sv.Detections.from_ultralytics(results)

    annotated_frame = label_annotator.annotate(first_frame.copy(), detections)
    sv.plot_image(annotated_frame)
    ```
- **Added**: a `py.typed` type hints metafile, signaling to type annotators and IDEs that type support is available. ([#1586](https://github.com/roboflow/supervision/pull/1586))
- Large refactor of `RichLabelAnnotator`, matching its contents with `LabelAnnotator`. ([#1625](https://github.com/roboflow/supervision/pull/1625))

### 0.24.0

- **Added**: an [Embedded Workflow](https://roboflow.com/workflows), which allows you to [preview annotators](https://supervision.roboflow.com/0.24.0/detection/annotators/). [#1533](https://github.com/roboflow/supervision/pull/1533)

### 0.23.0

- **Added**: `IconAnnotator`, a [new annotator](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.IconAnnotator) that draws an icon on each detection — useful for per-class icons. ([#930](https://github.com/roboflow/supervision/pull/930))
    ```python
    import supervision as sv
    from inference import get_model

    image = "<SOURCE_IMAGE_PATH>"
    icon_dog = "<DOG_PNG_PATH>"
    icon_cat = "<CAT_PNG_PATH>"

    model = get_model(model_id="yolov8n-640")
    results = model.infer(image)[0]
    detections = sv.Detections.from_inference(results)

    icon_paths = []
    for class_name in detections.data["class_name"]:
        if class_name == "dog":
            icon_paths.append(icon_dog)
        elif class_name == "cat":
            icon_paths.append(icon_cat)
        else:
            icon_paths.append("")

    icon_annotator = sv.IconAnnotator()
    annotated_frame = icon_annotator.annotate(
        scene=image.copy(), detections=detections, icon_path=icon_paths
    )
    ```
- **Added**: [`BackgroundOverlayAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.BackgroundOverlayAnnotator), that draws an overlay on the background images of the detections. ([#1385](https://github.com/roboflow/supervision/pull/1385))
    ```python
    import cv2
    import supervision as sv
    from inference import get_model

    image = cv2.imread("<SOURCE_IMAGE_PATH>")

    model = get_model(model_id="yolov8n-640")
    results = model.infer(image)[0]
    detections = sv.Detections.from_inference(results)

    background_overlay_annotator = sv.BackgroundOverlayAnnotator()
    annotated_frame = background_overlay_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```
- **Added**: `outline_color` options for [`TriangleAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.TriangleAnnotator) and [`DotAnnotator`](https://supervision.roboflow.com/0.23.0/detection/annotators/#supervision.annotators.core.DotAnnotator). ([#1458](https://github.com/roboflow/supervision/pull/1458))
- **Fixed**: Various annotator type issues have been resolved, supporting expanded error handling. ([#1448](https://github.com/roboflow/supervision/pull/1448))

### 0.22.0

- **Added**: if you provide a font that supports symbols of a language, [`sv.RichLabelAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.LabelAnnotator.annotate) will draw them on your images. ([#1277](https://github.com/roboflow/supervision/pull/1277))
    - Various annotators revised for correct in-place behavior with `numpy` arrays; fixed a bug where `sv.ColorAnnotator` filled boxes with solid color when used in-place.
        ```python
        import cv2
        import supervision as sv
        from inference import get_model

        image = cv2.imread("<SOURCE_IMAGE_PATH>")

        model = get_model(model_id="yolov8n-640")
        results = model.infer(image)[0]
        detections = sv.Detections.from_inference(results)

        rich_label_annotator = sv.RichLabelAnnotator(font_path="<TTF_FONT_PATH>")
        annotated_image = rich_label_annotator.annotate(
            scene=image.copy(), detections=detections
        )
        ```
- **Fixed**: [`CropAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.TraceAnnotator.annotate). ([#1312](https://github.com/roboflow/supervision/pull/1312))

!!! failure "Removed"

    `BoxAnnotator` was removed, however `BoundingBoxAnnotator` has been renamed to `BoxAnnotator`. Use a combination of [`BoxAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.BoxAnnotator) and [`LabelAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.LabelAnnotator) to simulate old `BoundingBox` behavior.

!!! failure "Deprecated"

    The name `BoundingBoxAnnotator` has been deprecated and will be removed in `supervision-0.26.0`. It has been renamed to [`BoxAnnotator`](https://supervision.roboflow.com/0.22.0/detection/annotators/#supervision.annotators.core.BoxAnnotator).

!!! failure "Removed"

    `Color.white()` has been removed due to deprecation. Use `color.WHITE` instead.

!!! failure "Removed"

    `Color.black()` has been removed due to deprecation. Use `color.BLACK` instead.

!!! failure "Removed"

    `Color.red()` has been removed due to deprecation. Use `color.RED` instead.

!!! failure "Removed"

    `Color.green()` has been removed due to deprecation. Use `color.GREEN` instead.

!!! failure "Removed"

    `Color.blue()` has been removed due to deprecation. Use `color.BLUE` instead.

!!! failure "Removed"

    `ColorPalette.default()` has been removed due to deprecation. Use [ColorPalette.DEFAULT](https://supervision.roboflow.com/0.22.0/utils/draw/#supervision.draw.color.ColorPalette.DEFAULT) instead.

### 0.20.0

- **Changed**: [`sv.LabelAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.LabelAnnotator) by adding a `corner_radius` argument to round the corners of the bounding box. ([#1037](https://github.com/roboflow/supervision/pull/1037))

### 0.19.0

- **Added**: [`sv.CropAnnotator`](https://supervision.roboflow.com/0.19.0/annotators/#supervision.annotators.core.CropAnnotator) allowing users to annotate the scene with scaled-up crops of detections. ([#888](https://github.com/roboflow/supervision/pull/888))
    ```python
    import cv2
    import supervision as sv
    from inference import get_model

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = get_model(model_id="yolov8n-640")

    result = model.infer(image)[0]
    detections = sv.Detections.from_inference(result)

    crop_annotator = sv.CropAnnotator()
    annotated_frame = crop_annotator.annotate(scene=image.copy(), detections=detections)
    ```
- **Changed**: annotators adding support for Pillow images — all supervision Annotators now accept an image as either a numpy array or a Pillow Image, auto-detect its type, and return the output in the same format as the input. ([#875](https://github.com/roboflow/supervision/pull/875))

### 0.18.0

- **Added**: [`sv.PercentageBarAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#percentagebarannotator) allowing to annotate images and videos with percentage values representing confidence or other custom property. ([#720](https://github.com/roboflow/supervision/pull/720))
    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    percentage_bar_annotator = sv.PercentageBarAnnotator()
    annotated_frame = percentage_bar_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```
- **Added**: [`sv.RoundBoxAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#roundboxannotator) allowing to annotate images and videos with rounded corners bounding boxes. ([#702](https://github.com/roboflow/supervision/pull/702))
- **Added**: [`sv.OrientedBoxAnnotator`](https://supervision.roboflow.com/0.18.0/annotators/#orientedboxannotator) allowing to annotate images and videos with OBB (Oriented Bounding Boxes). ([#770](https://github.com/roboflow/supervision/pull/770))
    ```python
    import cv2
    import supervision as sv
    from ultralytics import YOLO

    image = cv2.imread("<SOURCE_IMAGE_PATH>")
    model = YOLO("yolov8n-obb.pt")

    result = model(image)[0]
    detections = sv.Detections.from_ultralytics(result)

    oriented_box_annotator = sv.OrientedBoxAnnotator()
    annotated_frame = oriented_box_annotator.annotate(
        scene=image.copy(), detections=detections
    )
    ```
- **Added**: [`sv.ColorPalette.from_matplotlib`](https://supervision.roboflow.com/0.18.0/draw/color/#supervision.draw.color.ColorPalette.from_matplotlib) allowing users to create a `sv.ColorPalette` instance from a Matplotlib color palette. ([#769](https://github.com/roboflow/supervision/pull/769))
    ```python
    import supervision as sv

    sv.ColorPalette.from_matplotlib("viridis", 5)
    # ColorPalette(colors=[Color(r=68, g=1, b=84), Color(r=59, g=82, b=139), ...])
    ```
- **Changed**: [`sv.Color`](https://supervision.roboflow.com/0.18.0/draw/color/#color)'s and [`sv.ColorPalette`](https://supervision.roboflow.com/0.18.0/draw/color/#colorpalette)'s method of accessing predefined colors, transitioning from a function-based approach (`sv.Color.red()`) to a property-based method (`sv.Color.RED`). ([#756](https://github.com/roboflow/supervision/pull/756))

!!! failure "Deprecated"

    `sv.ColorPalette.default()` is deprecated and will be removed in `supervision-0.22.0`. Use `sv.ColorPalette.DEFAULT` instead.

- **Changed**: [`sv.ColorPalette.DEFAULT`](https://supervision.roboflow.com/0.18.0/draw/color/#colorpalette) value, giving users a more extensive set of annotation colors. ([#769](https://github.com/roboflow/supervision/pull/769))

### 0.17.0

- **Added**: [`sv.PixelateAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.PixelateAnnotator) allowing to pixelate objects on images and videos. ([#633](https://github.com/roboflow/supervision/pull/633))
- **Added**: [`sv.TriangleAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.TriangleAnnotator) allowing to annotate images and videos with triangle markers. ([#652](https://github.com/roboflow/supervision/pull/652))
- **Added**: [`sv.PolygonAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.PolygonAnnotator) allowing to annotate images and videos with segmentation mask outline. ([#602](https://github.com/roboflow/supervision/pull/602))
    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    polygon_annotator = sv.PolygonAnnotator()
    annotated_frame = polygon_annotator.annotate(scene=image.copy(), detections=detections)
    ```
- **Added**: [`Position.CENTER_OF_MASS`](https://supervision.roboflow.com/0.17.0/geometry/core/#position) allowing to place labels in center of mass of segmentation masks. ([#605](https://github.com/roboflow/supervision/pull/605))
- **Added**: [`sv.calculate_dynamic_text_scale`](https://supervision.roboflow.com/0.17.0/draw/utils/#supervision.draw.utils.calculate_dynamic_text_scale) and [`sv.calculate_dynamic_line_thickness`](https://supervision.roboflow.com/0.17.0/draw/utils/#supervision.draw.utils.calculate_dynamic_line_thickness) allowing text scale and line thickness to match image resolution. ([#637](https://github.com/roboflow/supervision/pull/637))
- **Added**: [`sv.Color.as_hex`](https://supervision.roboflow.com/0.17.0/draw/color/#supervision.draw.color.Color.as_hex) allowing to extract color value in HEX format. ([#620](https://github.com/roboflow/supervision/pull/620))
- **Changed**: `sv.BoxMaskAnnotator` renaming it to [`sv.ColorAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.ColorAnnotator). ([#646](https://github.com/roboflow/supervision/pull/646))
- **Changed**: [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.MaskAnnotator) to make it **5x faster**. ([#606](https://github.com/roboflow/supervision/pull/606))
- **Fixed**: [`sv.BlurAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.BlurAnnotator) to trim negative coordinates before bluring detections. ([#555](https://github.com/roboflow/supervision/pull/555))
- **Fixed**: [`sv.TraceAnnotator`](https://supervision.roboflow.com/0.17.0/annotators/#supervision.annotators.core.TraceAnnotator) to respect trace position. ([#511](https://github.com/roboflow/supervision/pull/511))

### 0.16.0

- **Added**: [`sv.BoxMaskAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.BoxMaskAnnotator) allowing to annotate images and videos with mox masks. ([#422](https://github.com/roboflow/supervision/pull/422))
- **Added**: [`sv.HaloAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.HaloAnnotator) allowing to annotate images and videos with halo effect. ([#433](https://github.com/roboflow/supervision/pull/433))
    ```python
    import supervision as sv

    image = ...
    detections = sv.Detections(...)

    halo_annotator = sv.HaloAnnotator()
    annotated_frame = halo_annotator.annotate(scene=image.copy(), detections=detections)
    ```
- **Added**: [`sv.HeatMapAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.HeatMapAnnotator) allowing to annotate videos with heat maps. ([#466](https://github.com/roboflow/supervision/pull/466))
- **Added**: [`sv.DotAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.DotAnnotator) allowing to annotate images and videos with dots. ([#492](https://github.com/roboflow/supervision/pull/492))
- **Added**: 🤗 Hugging Face Annotators space. ([#454](https://github.com/roboflow/supervision/pull/454))
- **Changed**: Annotator argument name from `color_map: str` to `color_lookup: ColorLookup` enum to increase type safety. ([#465](https://github.com/roboflow/supervision/pull/465))
- **Changed**: [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.16.0/annotators/#supervision.annotators.core.MaskAnnotator) allowing 2x faster annotation. ([#426](https://github.com/roboflow/supervision/pull/426))

### 0.15.0

- **Added**: [`sv.BoundingBoxAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BoundingBoxAnnotator) allowing to annotate images and videos with bounding boxes. ([#170](https://github.com/roboflow/supervision/pull/170))
- **Added**: [`sv.BoxCornerAnnotator `](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BoxCornerAnnotator) allowing to annotate images and videos with just bounding box corners. ([#170](https://github.com/roboflow/supervision/pull/170))
- **Added**: [`sv.MaskAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.MaskAnnotator) allowing to annotate images and videos with segmentation masks. ([#170](https://github.com/roboflow/supervision/pull/170))
- **Added**: [`sv.EllipseAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.EllipseAnnotator) allowing to annotate images and videos with ellipses (sports game style). ([#170](https://github.com/roboflow/supervision/pull/170))
- **Added**: [`sv.CircleAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.CircleAnnotator) allowing to annotate images and videos with circles. ([#386](https://github.com/roboflow/supervision/pull/386))
- **Added**: [`sv.TraceAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.TraceAnnotator) allowing to draw path of moving objects on videos. ([#354](https://github.com/roboflow/supervision/pull/354))
- **Added**: [`sv.BlurAnnotator`](https://supervision.roboflow.com/0.15.0/annotators/#supervision.annotators.core.BlurAnnotator) allowing to blur objects on images and videos. ([#405](https://github.com/roboflow/supervision/pull/405))

### 0.5.0

- **Added**: `MaskAnnotator` to allow easy `Detections.mask` annotation. ([#58](https://github.com/roboflow/supervision/pull/58))
