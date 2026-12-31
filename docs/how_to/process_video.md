---
comments: true
title: Read and Write Video Frames with Supervision
description: Principles for reading video metadata with sv.VideoInfo, iterating frames with sv.get_video_frames_generator, writing them with sv.VideoSink, processing a whole file with sv.process_video, measuring speed with sv.FPSMonitor and dumping frames with sv.ImageSink.
date_modified: 2026-12-21
---

# Read and Write Video Frames with Supervision

An analyst has a long recording of a station concourse and one question: when does it get crowded? The plan is simple. Read a frame, run a detector, draw the boxes, write the frame out. Within an hour the loop is full of decisions nobody meant to make: which color order, when to stop, who closes the file, why the output plays too fast.

![A concourse frame with a blue box around every detected person and the frame index in the corner](../assets/learn/process_video-1.webp){ align=center width="640" }

*Frame 30 of a 60-frame clip cut from the `people-walking` sample video (`sv.assets`), resized to 960 by 540. Boxes come from a DETR ResNet-50 detector run through `transformers`, and the frame was written by [sv.process_video][supervision.video.process.process_video]. The concourse scenario is an illustration.*

## The loop nobody wants to write

Writing the loop with `cv2.VideoCapture` and `cv2.VideoWriter` repeats the same choices in every project. Supervision settles them in four small helpers:

- [sv.VideoInfo][supervision.video.info.VideoInfo] describes a file.
- [sv.get_video_frames_generator][supervision.video.frames.get_video_frames_generator] yields its frames.
- [sv.VideoSink][supervision.video.sink.VideoSink] writes frames to a new file.
- [sv.process_video][supervision.video.process.process_video] wires reading, your callback and writing together.

Your code is left with one job: a function from a frame to a frame.

**A frame is a BGR `uint8` array shaped `(height, width, 3)`.** OpenCV decodes this way and the PyAV backend converts its frames to BGR as well. Most models expect RGB, so convert with `frame[:, :, ::-1]` before inference and keep the frame you return in BGR.

## Reading a file you cannot see

Before touching a frame, the analyst asks the file what it is. `VideoInfo` holds width, height, frame rate and frame count, and `resolution_wh` is `(width, height)`.

The examples below run offline:

1. The first block is shared setup: imports, a temporary directory and the path `source_path`.
2. The second writes a tiny synthetic video to that path.

With real footage, keep the setup block, skip the second one and set `source_path` to your own file. Choose sample ranges that fit your clip. `VideoSink` overwrites its target, so always use a fresh output path.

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

**Metadata describes the container, not the decoded stream.** `total_frames` comes from container metadata, or from measured timing when the PyAV backend finds it missing or wrong. When the metadata has no frame count, the PyAV backend opens a second container and decodes the whole file once to count frames, so `VideoInfo.from_video_path` can cost a full decode on a long file.

The value can be zero, negative or lower than the number of frames the file really holds, as with variable frame rate files and some browser recordings. Treat it as a progress hint.

### Frames arrive lazily

The generator yields one frame at a time and releases the file when exhausted or closed. `stride` keeps every n-th frame, and `start` and `end` select a half-open range of frame indices. The example collects small samples from the first 20 frames. For a whole recording, process each frame in a loop to keep memory use bounded.

<!--phmdoctest-share-names-->

```python
info = sv.VideoInfo.from_video_path(source_path)
every_fifth = list(sv.get_video_frames_generator(source_path, stride=5, end=20))
middle = list(sv.get_video_frames_generator(source_path, start=5, end=10))
print(info.resolution_wh, info.total_frames, len(every_fifth), len(middle))
print(every_fifth[0].shape, every_fifth[0].dtype)
```

That prints `(64, 48) 20 4 5` and then `(48, 64, 3) uint8`.

**Reading is selective, and strict about its arguments.** `stride` below 1 raises `ValueError`, and an `end` above a positive frame count that the container reports fails on the first iteration. The generator reads files only; for a live camera open `cv2.VideoCapture` with a device index yourself. When inference is the bottleneck, `prefetch=8` decodes on a background thread and buffers up to that many uncompressed frames, which is a memory cost.

## Skipping frames: faster model, not faster decoder

The detector is slower than the video, and people move little between neighboring frames. The analyst sets `stride=3`.

![Twelve frames in a row. A frame stride of three lights up frames 0, 3, 6 and 9, while a read head steps over every frame including the skipped ones](../assets/learn/process_video.svg){ align=center width="640" }

![Four kept frames from a stride of three, with a few people having moved a short way between them](../assets/learn/process_video-2.webp){ align=center width="560" }

*Frames 0, 3, 6 and 9 of the same clip, with detector boxes. Neighbors differ by a few pixels, which is why a stride of three loses little for counting.*

**Striding cuts inference calls, not decoding.** Inference runs about a third as often, at the price of coarser tracking. Total runtime falls less than that, because skipped frames are still decoded and discarded (`grab()` decodes them under PyAV), so the saving depends on decoding cost.

The same idea sets a trap on the way out. Save the strided frames with `VideoSink` and the original `info`, and the result plays three times too fast, because the sink writes `info.fps`. Give the sink a copy of the info with the frame rate divided by the stride: `dataclasses.replace(info, fps=info.fps / 3)`.

## Writing the result: sink and process_video

`VideoSink` is a context manager: it opens the file on entry and each `write_frame` appends one frame.

- A frame whose shape differs from the `video_info` you gave raises `ValueError`.
- It overwrites an existing target file.
- If writing fails, it leaves a partial video at the target. Pass `atomic=True` to replace the target only with a finished video.
- It writes the `mp4v` codec unless you pass `codec="<FOURCC>"`.
- It never carries audio.

Which codecs work depends on the OpenCV build or, without OpenCV, on PyAV.

When every frame goes through one function, `process_video` does the whole loop.

<!--phmdoctest-share-names-->

```python
target_path = os.path.join(workdir.name, "target.mp4")


def invert(frame: np.ndarray, frame_index: int) -> np.ndarray:
    """Invert the frame colors."""
    return 255 - frame


sv.process_video(source_path=source_path, target_path=target_path, callback=invert)
print(sv.VideoInfo.from_video_path(target_path))
workdir.cleanup()
```

The output is `VideoInfo(width=64, height=48, fps=10.0, total_frames=20)`. In the analyst's pipeline the callback runs the model and an annotator, for example `return box_annotator.annotate(frame.copy(), detections)`. Annotators work on the scene they receive, so pass a copy when the original frame must stay unchanged.

**`process_video` is a frame-to-frame function.** The callback runs on the main thread, so stateful objects such as a tracker or a `LineZone` need no locking.

- The callback receives the frame and its zero-based index and must return a frame of the same shape. Returning `None` raises `TypeError`.
- The target must be a different file from the source: `process_video` compares the two paths and raises `ValueError` before it opens the writer, so the source is never touched.
- Processing always starts at frame 0, and `max_frames=5` stops early for a quick check.
- To keep an earlier output until the new one is finished, audio included, pass `atomic=True`.
- To copy the source audio, pass `preserve_audio=True` to `sv.process_video`. Neither the frame generator nor `VideoSink` accepts this option.

### When there is no video to write

The analyst's second surprise: a count needs no video. The first version used `process_video` because it is the shortest path, and it wrote a full-size output file nobody opened.

Counting, logging or saving detections belongs in `get_video_frames_generator` inside your own loop, and the writer disappears. Writing a different number of frames than you read also needs the generator plus `VideoSink`. Counting itself is covered in [Count Objects Crossing a Line](count_line_crossings.md).

### Speed meter and frame dumps

[sv.FPSMonitor][supervision.video.fps.FPSMonitor] keeps a rolling window of timestamps: call `tick()` once per frame and read `fps`, the average over the last 30 ticks by default, which is `0.0` until two ticks exist. The value depends on your machine, so print it or draw it on the frame and never assert a number.

[sv.ImageSink][supervision.image.sink.ImageSink] writes numbered images such as `image_00000.png` to a directory it creates on entry, which suits dumping frames for labeling. It raises `FileExistsError` when a file already exists. Pass `image_name` to `save_image` or `image_name_pattern="frame_{:04d}.jpg"` to the sink to choose names.

## What to keep

Every limit below has a quick fix you can use today. The fixes were run against this version of `supervision`.

| Trap                                                                                                       | Quick fix                                                                                                                                                                             |
| ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `VideoSink` overwrites an existing target file                                                             | Write to a fresh path, such as a file inside `tempfile.TemporaryDirectory()`. `process_video` refuses a target that is the source                                                     |
| A failed run leaves a partial video where the old one was                                                  | Pass `atomic=True` to `VideoSink` or `process_video`. The target is replaced only by a finished video                                                                                 |
| Striding without lowering the output frame rate changes playback speed                                     | `dataclasses.replace(info, fps=info.fps / 3)` as the sink's `video_info`                                                                                                              |
| A model that expects RGB gets wrong colors, and the returned frame must stay BGR                           | Feed the model `np.ascontiguousarray(frame[:, :, ::-1])` and return the original BGR frame                                                                                            |
| `total_frames` is not an exact count, and PyAV may decode the file to guess it                             | `sum(1 for _ in sv.get_video_frames_generator(path))` counts the frames that decode successfully, at the cost of one full decode; OpenCV can end the stream early on a decode failure |
| `ImageSink(overwrite=True)` deletes the whole directory, not only its own files                            | Point it at a new, empty directory used for nothing else                                                                                                                              |
| If the audio copy of `preserve_audio=True` fails, a warning is logged and the video is saved without audio | No quick fix: the silent file is the result. `VideoSink` alone never carries audio                                                                                                    |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- A `stride` argument for `process_video` that also sets the output frame rate
- An opt-in strict audio mode that raises when the audio copy fails
- An opt-in do-not-overwrite flag on `VideoSink` and `ImageSink`
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

## Related

- [Annotate a video with detections](../notebooks/annotate-video-with-detections.ipynb): cookbook that runs a model over a video.
- [Video API reference](../utils/video.md): `VideoInfo`, `VideoSink`, `FPSMonitor`, `get_video_frames_generator` and `process_video`.
- [Image API reference](../utils/image.md): `ImageSink` and image helpers.
- [Count Objects Crossing a Line](count_line_crossings.md): trigger a `LineZone` from a video callback.
- [Track Objects on Video](track_objects.md): give detections the IDs a line counter needs.
