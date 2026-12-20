---
comments: true
title: Read and Write Video Frames with Supervision
description: Principles for reading video metadata with sv.VideoInfo, iterating frames with sv.get_video_frames_generator, writing them with sv.VideoSink, processing a whole file with sv.process_video, measuring speed with sv.FPSMonitor and dumping frames with sv.ImageSink.
date_modified: 2026-12-20
---

# Read and Write Video Frames with Supervision

## Why it matters

A detection pipeline over video is a loop: read a frame, run a model, draw on it, write it out. The loop itself is plumbing, and writing it by hand with `cv2.VideoCapture` and `cv2.VideoWriter` repeats the same decisions in every project: frame order, color order, how to stop, when to release the file, how to keep the output size and frame rate consistent with the input.

Supervision puts those decisions in a few small helpers. [sv.VideoInfo][supervision.video.info.VideoInfo] describes a file, [sv.get_video_frames_generator][supervision.video.frames.get_video_frames_generator] yields its frames, [sv.VideoSink][supervision.video.sink.VideoSink] writes frames to a new file and [sv.process_video][supervision.video.process.process_video] wires reading, your callback and writing together. The rest of your code deals with one thing only: a function from a frame to a frame.

## Core principles

**A frame is a BGR `uint8` array shaped `(height, width, 3)`.** OpenCV decodes this way and the PyAV backend converts its frames to BGR as well. Most models expect RGB, so convert with `frame[:, :, ::-1]` before inference and keep the frame you return in BGR.

**Metadata describes the container, not the decoded stream.** `VideoInfo` holds width, height, frame rate and frame count, and `resolution_wh` is `(width, height)`. `total_frames` comes from container metadata, or from measured timing when the PyAV backend finds it missing or wrong. When the metadata has no frame count, the PyAV backend opens a second container and decodes the whole file once to count frames, so `VideoInfo.from_video_path` can cost a full decode on a long file. It can be zero, negative or lower than the number of frames the file really holds, as with variable frame rate files and some browser recordings. Treat it as a progress hint and iterate the generator to the end when you need an exact count.

**Reading is lazy and selective.** The generator yields one frame at a time and releases the file when it is exhausted or closed. `stride` keeps every n-th frame, and `start` and `end` select a half-open range of frame indices. `stride` below 1 raises `ValueError`, and an `end` above a positive frame count that the container reports fails on the first iteration. The generator reads files only; for a live camera open `cv2.VideoCapture` with a device index yourself. When inference is the bottleneck, `prefetch=8` decodes on a background thread and buffers up to that many uncompressed frames, which is a memory cost.

**Writing is strict about shape.** `VideoSink` is a context manager: it opens the file on entry and each `write_frame` appends one frame. A frame whose shape differs from the `video_info` you gave raises `ValueError`. It overwrites an existing target file, writes the `mp4v` codec unless you pass `codec="<FOURCC>"`, and never carries audio. Which codecs work depends on the OpenCV build or, without OpenCV, on PyAV.

**`process_video` is a frame-to-frame function.** The callback receives the frame and its zero-based index and must return a frame of the same shape. Returning `None` raises `TypeError`. The target must be a different file from the source: `process_video` compares the two paths and raises `ValueError` before it opens the writer, so the source is never touched. Processing always starts at frame 0. The callback runs on the main thread, so stateful objects such as a tracker or a `LineZone` need no locking.

| You want                                     | Use                                                          |
| -------------------------------------------- | ------------------------------------------------------------ |
| Annotate every frame and save a video        | `process_video`                                              |
| Count, log or save detections, no new video  | `get_video_frames_generator` in your own loop                |
| Write a different number of frames than read | `get_video_frames_generator` plus `VideoSink`                |
| Keep the source audio                        | `process_video(..., preserve_audio=True)`                    |
| Stop early for a quick check                 | `max_frames=5` on `process_video`, or `end` on the generator |
| Dump frames for labeling                     | `sv.ImageSink`                                               |

## Application

The examples below run offline. The first block is shared setup: imports, a temporary directory and the path `source_path`. The second block writes a tiny synthetic video to that path; with real footage, skip the second block and set `source_path` to your own file, and run the creation block only with a path that does not exist yet, because `VideoSink` overwrites its target. The later blocks need only `source_path` and `workdir`, so with real footage keep the setup block and point `source_path` at your video.

<!--phmdoctest-share-names-->

```python
import os
import tempfile

import numpy as np
import supervision as sv

workdir = tempfile.TemporaryDirectory()
source_path = os.path.join(workdir.name, "source.mp4")
```

<!--phmdoctest-share-names-->

```python
video_info = sv.VideoInfo(width=64, height=48, fps=10.0, total_frames=20)
with sv.VideoSink(target_path=source_path, video_info=video_info) as sink:
    for index in range(20):
        sink.write_frame(np.full((48, 64, 3), 10 * index, dtype=np.uint8))
```

Reading it back shows the metadata and the effect of `stride` and of a half-open range:

<!--phmdoctest-share-names-->

```python
info = sv.VideoInfo.from_video_path(source_path)
every_fifth = list(sv.get_video_frames_generator(source_path, stride=5))
middle = list(sv.get_video_frames_generator(source_path, start=5, end=10))

print(info.resolution_wh, info.total_frames)
print(len(every_fifth), every_fifth[0].shape, every_fifth[0].dtype, len(middle))
# (64, 48) 20
# 4 (48, 64, 3) uint8 5
```

In a detection pipeline the callback runs the model and an annotator, for example `return box_annotator.annotate(frame.copy(), detections)`. Annotators work on the scene they receive, so pass a copy when the original frame must stay unchanged. Here a trivial callback stands in for the model:

<!--phmdoctest-share-names-->

```python
target_path = os.path.join(workdir.name, "target.mp4")


def invert(frame: np.ndarray, frame_index: int) -> np.ndarray:
    """Invert the frame colors."""
    return 255 - frame


sv.process_video(source_path=source_path, target_path=target_path, callback=invert)
print(sv.VideoInfo.from_video_path(target_path))
# VideoInfo(width=64, height=48, fps=10.0, total_frames=20)
workdir.cleanup()
```

Two helpers sit beside these. [sv.FPSMonitor][supervision.video.fps.FPSMonitor] keeps a rolling window of timestamps: call `tick()` once per frame and read `fps`, the average over the last 30 ticks by default, which is `0.0` until two ticks exist. The value depends on your machine, so print it or draw it on the frame and never assert a number. [sv.ImageSink][supervision.image.sink.ImageSink] writes numbered images such as `image_00000.png` to a directory it creates on entry, which suits dumping frames for labeling. It raises `FileExistsError` when a file already exists. `overwrite=True` deletes the whole existing target directory with everything in it, including files the sink did not write, so point it only at a directory used for nothing else. Pass `image_name` to `save_image` or `image_name_pattern="frame_{:04d}.jpg"` to the sink to choose names.

## Case study: counting from a long traffic recording

Suppose a team has a long traffic recording and wants vehicle counts, not an annotated copy. The first version uses `process_video` because it is the shortest path, and it writes a full-size output file nobody opens. The decision point is the output: a count needs no video, so the pipeline moves to `get_video_frames_generator` in a plain loop and the writer disappears.

The second surprise is speed. The detector is slower than the video, and vehicles move little between adjacent frames, so `stride=3` cuts inference calls to about a third at the price of coarser tracking. Total runtime falls less than that, because skipped frames are still decoded and discarded (`grab()` decodes them under PyAV), so it depends on decoding cost. The same idea explains a trap in the other direction. Saving the strided frames with `VideoSink` and the original `info` gives a result that plays three times too fast, because the sink writes `info.fps`. The fix is a copy of `info` with the frame rate divided by the stride.

The last surprise is the progress bar. Sized from `total_frames`, it never advances for a file whose container reports zero. Treating the number as a hint and falling back to an unbounded bar fixes that. Counting itself is covered in [Count Objects Crossing a Line](count_line_crossings.md).

## Pitfalls

- `VideoSink` overwrites an existing target file, so never point it at your source video. `process_video` guards against that: a target that is the same file as the source raises `ValueError` before anything is written.
- Striding without lowering the output frame rate changes playback speed.
- Frames are BGR, so a model that expects RGB gets wrong colors unless you convert, and the frame you return must stay BGR.
- If the audio copy of `preserve_audio=True` fails, a warning is logged and the video is saved without audio. `VideoSink` alone never carries audio.
- `total_frames` is not an exact count, and computing it without metadata costs a second full decode on PyAV.
- `ImageSink(overwrite=True)` removes the whole directory, not only its own files.

## Related

- [Annotate a video with detections](../notebooks/annotate-video-with-detections.ipynb): cookbook that runs a model over a video.
- [Video API reference](../utils/video.md): `VideoInfo`, `VideoSink`, `FPSMonitor`, `get_video_frames_generator` and `process_video`.
- [Image API reference](../utils/image.md): `ImageSink` and image helpers.
- [Count Objects Crossing a Line](count_line_crossings.md): trigger a `LineZone` from a video callback.
