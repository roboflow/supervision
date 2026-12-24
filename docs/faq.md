---
comments: true
description: Frequently asked questions about installing Supervision, supported computer vision models, datasets, tracking, metrics, and licensing.
---

# Frequently Asked Questions

## What is Supervision?

Supervision is an open-source Python library by Roboflow for computer vision workflows. It provides a unified `Detections` class with converters for supported object detection, segmentation, and VLM outputs.

## How do I install Supervision?

Install the base package with:

```bash
pip install supervision
```

Install the `metrics` extra to export metric results to pandas with `to_pandas()`.

```bash
pip install "supervision[metrics]"
```

Sample asset utilities are part of the base package under `supervision.assets`.

Supervision does not install OpenCV. Its image, drawing, and file-video APIs use the included fallback when `cv2` is unavailable, and automatically use a compatible `cv2` already present in your environment. See the [OpenCV migration guide](how_to/opencv_migration.md) when upgrading an existing environment or choosing an OpenCV wheel yourself.

## Why does `supervision` have no attribute `Detections`?

If the import reports a partially initialized module or a missing `Detections` attribute, Python might be loading a local file or folder named `supervision` instead of the installed library.

From the same environment and working directory as your script, run:

```bash
python -c "import importlib.util; s = importlib.util.find_spec('supervision'); print(s.origin if s else 'not found')"
python -c "from importlib.metadata import version; print(version('supervision'))"
```

Also check for `supervision.py` or `supervision/` next to the script you run, since `python subdir/run.py` searches `subdir/` first while `python -c` searches the working directory first.

If you find a conflicting file or folder in either location, rename it and restart Python (or your notebook kernel). A path within an intentional editable installation is not a conflict.

If the second command reports `PackageNotFoundError`, install Supervision in that environment (for example, `python -m pip install supervision` when using pip). Verify the import:

```bash
python -c "import supervision as sv; print(sv.__file__); print(sv.Detections)"
```

If the problem persists, include your full traceback, Python version, package version, and module path when asking for help. Redact personal information from paths before sharing.

## Which object detection models work with Supervision?

Supervision is model agnostic. [RF-DETR](https://github.com/roboflow/rf-detr) works natively — its `predict` method returns an `sv.Detections` object directly, no conversion needed. `sv.Detections` also includes converters for Roboflow Inference, Hugging Face Transformers outputs, SAM, Detectron2, MMDetection, Ultralytics YOLO, YOLO-NAS, PaddleDet, NCNN, Azure AI Vision, and VLM parsers including Florence-2, PaliGemma, Qwen VL, Gemini (2.0 to 3.7), Kosmos-2, DeepSeek VL 2, and Moondream. Keypoint outputs have separate `sv.KeyPoints` converters, including MediaPipe pose, face, and hand landmarks.

## What can I do with Supervision?

You can annotate images and video, filter detections, track objects, count objects in zones or across lines, load and convert datasets, evaluate models with detection metrics, and export predictions for downstream analysis.

## How do I track objects across video frames?

Assign persistent tracker IDs before visualization. Use `ByteTrackTracker` from the external `trackers` package (`pip install trackers`), which accepts `Detections` through `update()`; the built-in `sv.ByteTrack` wrapper, which used `update_with_detections()`, was removed as of `supervision-0.31.0`. After tracking, combine the output with annotators such as `sv.TraceAnnotator`, `sv.BoxAnnotator`, and `sv.LabelAnnotator`.

## What dataset formats does Supervision support?

For detection datasets, Supervision supports YOLO, COCO JSON, Pascal VOC, CreateML, and LabelMe. Use `DetectionDataset.from_yolo()`, `DetectionDataset.from_coco()`, `DetectionDataset.from_pascal_voc()`, `DetectionDataset.from_createml()`, or `DetectionDataset.from_labelme()` to load datasets, and the matching `as_*` methods to export them.

## How do I count objects in a zone?

Use `sv.PolygonZone` for arbitrary polygon regions and `sv.LineZone` for line-crossing counts. Line crossing requires `detections.tracker_id`, so run a tracker before calling the line zone trigger.

## How do I benchmark a model?

The base package supports both mAP and confusion matrices.

- For mAP, call `update()` on a `supervision.metrics.MeanAveragePrecision` instance with each batch of predictions and ground truth, then call `compute()`.
- For class counts, pass the predictions, targets and class names to `sv.ConfusionMatrix.from_detections()`. Read the counts directly from the returned object's `.matrix` or call `.plot()`.

## Is Supervision free to use?

Yes. Supervision is free and open source under the MIT license.

## How do I process frames from a webcam with supervision?

Supervision does not support live camera capture. Manage the capture device yourself with `cv2.VideoCapture`, which works regardless of which OpenCV wheel (`opencv-python` or `opencv-python-headless`) is installed, and pass individual frames to supervision annotators:

<!--phmdoctest-skip-->

```python
import cv2  # requires: pip install opencv-python (or opencv-python-headless)
import supervision as sv

cap = cv2.VideoCapture(0)
annotator = sv.BoxAnnotator()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    # run your detector, then annotate:
    # annotated = annotator.annotate(frame, detections)

cap.release()
```

## Where is the source code?

The source code is available at [github.com/roboflow/supervision](https://github.com/roboflow/supervision).
