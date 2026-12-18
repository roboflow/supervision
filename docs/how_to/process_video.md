---
comments: true
title: Read and Write Video Frames with Supervision
description: Read video metadata with sv.VideoInfo, iterate frames with sv.get_video_frames_generator, write them with sv.VideoSink, process a whole file with sv.process_video, measure speed with sv.FPSMonitor and dump frames with sv.ImageSink.
date_modified: 2026-12-18
---

# Read and Write Video Frames with Supervision

Supervision reads and writes video through a small set of helpers, so a detection pipeline does not need its own `cv2.VideoCapture` and `cv2.VideoWriter` code. [sv.VideoInfo][supervision.video.info.VideoInfo] describes a file, [sv.get_video_frames_generator][supervision.video.frames.get_video_frames_generator] yields its frames, [sv.VideoSink][supervision.video.sink.VideoSink] writes frames to a new file and [sv.process_video][supervision.video.process.process_video] wires reading, your callback and writing together.

Every example below runs offline. It first writes a tiny synthetic video into a temporary directory with `sv.VideoSink`, then reads that file back. To follow along with real footage, skip the creation block below and set `source_path` to your own video instead. Run that block only with a path that does not exist yet, because `VideoSink` overwrites the target file.

## Create a Test Video

A frame is a BGR `uint8` NumPy array shaped `(height, width, 3)`. [sv.VideoInfo][supervision.video.info.VideoInfo] holds the size and frame rate the writer needs. `VideoSink` is a context manager: it opens the file on entry, and each `write_frame` call appends one frame. A frame whose shape differs from `video_info` raises `ValueError`.

<!--phmdoctest-share-names-->

```python
import os
import tempfile

import numpy as np
import supervision as sv

workdir = tempfile.TemporaryDirectory()
source_path = os.path.join(workdir.name, "source.mp4")

video_info = sv.VideoInfo(width=64, height=48, fps=10.0, total_frames=20)
with sv.VideoSink(target_path=source_path, video_info=video_info) as sink:
    for index in range(20):
        frame = np.full((48, 64, 3), 10 * index, dtype=np.uint8)
        sink.write_frame(frame)
```

`VideoSink` writes the `mp4v` codec by default. Pass `codec="<FOURCC>"` to use another four-character code; the codecs that work depend on the OpenCV build or, when OpenCV is not installed, on PyAV.

## Read Video Metadata

[sv.VideoInfo.from_video_path][supervision.video.info.VideoInfo.from_video_path] opens the file and reads its width, height, frame rate and frame count:

<!--phmdoctest-share-names-->

```python
info = sv.VideoInfo.from_video_path(source_path)
print(info)
print(info.resolution_wh)
# VideoInfo(width=64, height=48, fps=10.0, total_frames=20)
# (64, 48)
```

`total_frames` is an estimate from the container metadata. When metadata lacks it, the PyAV backend decodes the file a second time to count frames, and `VideoInfo` can replace the metadata frame rate and count with measured timing when they look wrong. It can be zero, negative or lower than the number of frames the file holds, so treat it as a progress hint and not as an exact count.

## Iterate Over Frames

[sv.get_video_frames_generator][supervision.video.frames.get_video_frames_generator] returns a generator of BGR frames. `stride` keeps every n-th frame, and `start` and `end` select a half-open range of frame indices:

<!--phmdoctest-share-names-->

```python
all_frames = list(sv.get_video_frames_generator(source_path))
every_fifth = list(sv.get_video_frames_generator(source_path, stride=5))
slice_5_to_10 = list(sv.get_video_frames_generator(source_path, start=5, end=10))

print(len(all_frames), len(every_fifth), len(slice_5_to_10))
print(all_frames[0].shape, all_frames[0].dtype)
# 20 4 5
# (48, 64, 3) uint8
```

The generator releases the file when it is exhausted or closed. Raising `end` above a positive frame count that the container reports fails with an exception on the first iteration. `stride` below 1 raises `ValueError`. For live cameras, open `cv2.VideoCapture` with a device index yourself; the generator reads files only.

When inference is the bottleneck, `prefetch=8` decodes frames on a background thread and buffers up to that many frames, each held uncompressed in memory.

## Process a Whole Video

[sv.process_video][supervision.video.process.process_video] reads `source_path`, calls your function on every frame and writes the returned frames to `target_path`. The callback receives the frame and its zero-based index, and must return a frame of the same shape. Returning `None` raises `TypeError`. The target must be a different file from the source.

<!--phmdoctest-share-names-->

```python
target_path = os.path.join(workdir.name, "target.mp4")
seen_indices = []


def invert(frame: np.ndarray, frame_index: int) -> np.ndarray:
    """Invert the frame colors and record which frame was processed."""
    seen_indices.append(frame_index)
    return 255 - frame


sv.process_video(source_path=source_path, target_path=target_path, callback=invert)

print(len(seen_indices), seen_indices[:3])
print(sv.VideoInfo.from_video_path(target_path))
# 20 [0, 1, 2]
# VideoInfo(width=64, height=48, fps=10.0, total_frames=20)
```

In a detection pipeline the callback runs the model and an annotator, for example `return box_annotator.annotate(frame.copy(), detections)`. The callback runs on the main thread, so stateful objects such as a tracker or a `LineZone` need no locking.

Useful keyword arguments:

- `max_frames=5` stops after five frames, handy for a quick check.
- `show_progress=True` shows a `tqdm` progress bar.
- `preserve_audio=True` copies the source audio into the result with PyAV after the frames are written. If the copy fails, a warning is logged and the video is saved without audio.

## Read Frames Without Writing

Use `get_video_frames_generator` directly when the output is not a video, for example counting or saving detections. `sv.VideoSink` also works inside your own loop when you need to write a different number of frames than you read:

```python
with sv.VideoSink(target_path=target_path, video_info=info) as sink:
    for frame in sv.get_video_frames_generator(source_path, stride=2):
        sink.write_frame(frame)
```

Here the stride halves the frame count while `info.fps` stays the same, so the result plays twice as fast. Pass a copy of `info` with a lower `fps` to keep the original speed.

## Measure Throughput

[sv.FPSMonitor][supervision.video.fps.FPSMonitor] keeps a rolling window of timestamps. Call `tick()` once per frame and read `fps` for the average over the last 30 ticks by default. `fps` is `0.0` until two ticks exist.

```python
fps_monitor = sv.FPSMonitor()
for frame in sv.get_video_frames_generator(source_path):
    fps_monitor.tick()

print(fps_monitor.fps > 0)
# True
```

The value depends on your machine, so print it or draw it on the frame instead of asserting a number.

## Save Frames as Images

[sv.ImageSink][supervision.image.sink.ImageSink] writes numbered images to a directory, which suits dumping frames for labeling. It creates the directory on entry and names files `image_00000.png`, `image_00001.png` and so on. It raises `FileExistsError` if a file already exists, unless you pass `overwrite=True`. Be careful with `overwrite=True`: it deletes the whole existing target directory with everything in it, including files this sink did not write, so point it only at a directory used for nothing else.

```python
frames_dir = os.path.join(workdir.name, "frames")
with sv.ImageSink(target_dir_path=frames_dir) as image_sink:
    for frame in sv.get_video_frames_generator(source_path, stride=10):
        image_sink.save_image(frame)

print(sorted(os.listdir(frames_dir)))
# ['image_00000.png', 'image_00001.png']
```

Pass `image_name=...` to `save_image` to choose a file name, or `image_name_pattern="frame_{:04d}.jpg"` to the sink to change the pattern.

```python
workdir.cleanup()
```

## Frequently Asked Questions

### Why is the frame order BGR?

The frames are BGR arrays: OpenCV decodes them that way, and the PyAV backend converts its frames to BGR as well. Most models expect RGB, so convert with `frame[:, :, ::-1]` before inference, as the `process_video` docstring example does, and keep the returned frame in BGR.

### Why does `total_frames` differ from the number of frames I read?

It is read from container metadata, or measured from timing for some files. Variable frame rate files and some browser recordings report fewer frames, zero or a negative number. Iterate the generator to the end when you need an exact count.

### How do I process only part of a video?

Use `start` and `end` on `get_video_frames_generator`, or `max_frames` on `process_video` to stop early. `process_video` always starts at frame 0.

### Can I keep the audio?

Yes: `sv.process_video(..., preserve_audio=True)`. `VideoSink` writes frames only and never carries audio.

## Related

- [Annotate a video with detections](../notebooks/annotate-video-with-detections.ipynb): cookbook that runs a model over a video.
- [Video API reference](../utils/video.md): `VideoInfo`, `VideoSink`, `FPSMonitor`, `get_video_frames_generator` and `process_video`.
- [Image API reference](../utils/image.md): `ImageSink` and image helpers.
