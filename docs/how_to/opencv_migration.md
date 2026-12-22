---
comments: true
description: 'Migrate Supervision installations after OpenCV becomes an ambient optional backend: use the included fallback by default or select one compatible OpenCV wheel for your application.'
date_modified: 2026-12-16
---

# Migrate to Supervision Without an OpenCV Dependency

Supervision no longer installs OpenCV or offers an OpenCV extra. A standard installation includes the NumPy, Pillow, SciPy, and PyAV fallback needed by Supervision's image, drawing, and file-video APIs. When a compatible `cv2` is already installed, Supervision selects it once when the process imports the package.

## Keep the default fallback

Install Supervision normally when your application does not otherwise require OpenCV:

```bash
pip install supervision
```

The fallback keeps Supervision's documented APIs operational, with these differences in drawing:

- Some text and anti-aliased drawing pixels can differ from OpenCV, so use the same backend while validating image-level baselines.
- Import Matplotlib before the first text draw if its font configuration must apply.
- Since `v0.33.3`, the fallback draws each line of `sv.draw_text` separately, including on Pillow builds with Raqm. Leading newlines and one trailing newline add no extra lines. Blank lines between lines of text preserve their spacing.

### Saved images and video

The two backends use the same default quality settings. Lossless encoding preserves the samples sent to the encoder, except the color under fully transparent pixels of a four-channel WebP image. Unsupported sample types can be converted to `uint8` first, losing precision. Encoded bytes can differ between backends.

| Format | Default encoding                                                    |
| ------ | ------------------------------------------------------------------- |
| JPEG   | Quality 95                                                          |
| WebP   | Lossless for `uint8`                                                |
| PNG    | Lossless for `uint8` and `uint16`                                   |
| TIFF   | Use `uint8` for lossless multi-channel images across both backends. |

Videos written with `sv.VideoSink` use OpenCV's encoder rate control in both backends:

- `mp4v` and `MJPG` videos come out at about the same bit rate and quality, though their bytes differ.
- That also means larger files than the fallback wrote before, and `vp09` encodes several times slower.
- Pass `codec="avc1"` to `sv.VideoSink` for smaller files.

### Reading 16-bit PNGs

Without OpenCV, non-interlaced 16-bit color PNGs that the built-in PNG reader accepts keep full precision when read with `cv2.IMREAD_UNCHANGED` (`-1`). The default color flag returns 8 bits with either backend.

!!! warning "One exception since `v0.33.1`"

    A long, thin, filtered 16-bit RGB or RGBA PNG (one side under 256 pixels and width plus height above 16,385) decodes at 8 bits, because keeping 16 bits could take seconds per image, and transparency keyed to a 16-bit RGB value can be lost. OpenCV keeps 16 bits for such images with `IMREAD_UNCHANGED`.

### Boolean images and arm64 resize

- The fallback still encodes boolean images as 0 and 1 and warns as of `v0.34.0`. From `v0.37.0`, it will use 0 and 255, matching OpenCV 5.1. To silence the warning, pass `array.astype(np.uint8)` to keep 0 and 1 or `array.astype(np.uint8) * 255` to use 0 and 255 now. Apply the cast before calling `sv.ImageSink.save_image` or exporting in-memory images with `sv.ClassificationDataset.as_folder_structure`.
- On macOS arm64, bilinear resizing with the fallback and OpenCV 5.1 can differ by over 100 intensity levels when halving a noisy `uint8` image with an odd width or height. This can affect `sv.PixelateAnnotator(pixel_size=2)` when the region being pixelated has an odd dimension.

## Prefer OpenCV behavior

Install exactly one OpenCV wheel family when your application relies on OpenCV outside Supervision or needs its native behavior:

```bash
# Servers and containers without OpenCV GUI modules
pip install opencv-python-headless supervision

# Desktop applications that need OpenCV GUI modules
pip install opencv-python supervision
```

Do not install both `opencv-python` and `opencv-python-headless`. If another dependency, such as a model runtime, already provides a compatible `cv2`, keep that installation instead of adding a second wheel family.

Supervision's CI tests the OpenCV backend with OpenCV 5.1. The commands above do not limit the version, and CI does not yet cover later OpenCV releases.

## Verify the selected backend

Backend selection happens at import time and lasts for the process lifetime. Run this command in a fresh Python process after changing dependencies:

```bash
python -c "from supervision import _cv2; print(_cv2.BACKEND_NAME)"
```

It prints `fallback` without OpenCV and the OpenCV backend name when `cv2` is available. `_cv2` is private; use this command only as an installation diagnostic, not as application API.

## Capture webcams yourself

Supervision's video helpers support file paths through either backend. Live camera capture remains application-owned, so install your chosen OpenCV wheel if you use `cv2.VideoCapture(0)`:

<!--phmdoctest-skip-->

```python
import cv2
import supervision as sv

capture = cv2.VideoCapture(0)
annotator = sv.BoxAnnotator()
```

## Roll back an upgrade

If a downstream image baseline requires the pre-migration package behavior, pin Supervision below the first release that removes the OpenCV dependency, then plan a backend-specific migration separately:

```bash
pip install "supervision<0.30.0"
```

## Related

- Guides: [Draw Shapes and Resize Images](draw_and_image_utils.md), [Read and Write Video Frames](process_video.md)
- API reference: [Image utils](../utils/image.md), [Video utils](../utils/video.md)
