<div align="center">
  <p>
    <a align="center" href="https://supervision.roboflow.com" target="_blank">
      <img
        width="100%"
        src="https://media.roboflow.com/open-source/supervision/rf-supervision-banner.png?updatedAt=1678995927529"
      >
    </a>
  </p>

<br>

[notebooks](https://github.com/roboflow/notebooks) | [inference](https://github.com/roboflow/inference) | [autodistill](https://github.com/autodistill/autodistill) | [maestro](https://github.com/roboflow/maestro)

<br>

[![version](https://badge.fury.io/py/supervision.svg)](https://badge.fury.io/py/supervision) [![downloads](https://img.shields.io/pypi/dm/supervision)](https://pypistats.org/packages/supervision) [![license](https://img.shields.io/pypi/l/supervision)](LICENSE.md) [![python-version](https://img.shields.io/pypi/pyversions/supervision)](https://badge.fury.io/py/supervision) [![codecov](https://codecov.io/gh/roboflow/supervision/graph/badge.svg?token=HMNJ5FVZ36)](https://codecov.io/gh/roboflow/supervision)

[![Snyk Security](https://img.shields.io/badge/Snyk-Security-4C4A73?logo=snyk)](https://security.snyk.io/package/pip/supervision) [![API migration by pyDeprecate](https://img.shields.io/badge/API%20migration%20by-pyDeprecate-EAA238?labelColor=%232E6893)](https://github.com/Borda/pyDeprecate) [![colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/roboflow/supervision/blob/main/demo.ipynb) [![discord](https://img.shields.io/discord/1159501506232451173?logo=discord&label=discord&labelColor=fff&color=5865f2&link=https%3A%2F%2Fdiscord.gg%2FGbfgXGJ8Bk)](https://discord.gg/GbfgXGJ8Bk)

<div align="center">
    <a href="https://trendshift.io/repositories/124"  target="_blank"><img src="https://trendshift.io/api/badge/repositories/124" alt="roboflow%2Fsupervision | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
  </div>

</div>

## 👋 Hello

**Supervision is the open-source Python toolkit for building computer vision applications around your model.** Bring the predictions, and Supervision gives you the rest: one `sv.Detections` object for every supported framework, annotators for images and video, zone and line counting, small-object slicing, dataset conversion, and model evaluation. 🤝

https://user-images.githubusercontent.com/26109316/207858600-ee862b22-0353-440b-ad85-caa0c4777904.mp4

### Why Supervision?

- **Works with your model.** Keep the detector you already use: RF-DETR, Ultralytics, Transformers, SAM, Roboflow Inference, and more all convert into the same `sv.Detections`, so switching models does not mean rewriting your pipeline.
- **Small building blocks that compose.** Annotators, zones, filters, and dataset tools each do one thing and chain together, so a prototype grows into an application without a rewrite.
- **Light to install.** The core package needs no deep learning framework, only NumPy, SciPy, Pillow, Matplotlib, PyAV, and a few small utilities.
- **Fast and typed.** Operations are vectorized with NumPy, and the package ships type hints for your editor and type checker.
- **Open source.** MIT licensed and developed in the open with a large community of contributors.

Want to try it before installing? Open the [demo notebook in Colab](https://colab.research.google.com/github/roboflow/supervision/blob/main/demo.ipynb).

## 💻 Install

Pip install the supervision package in a [**Python>=3.10**](https://www.python.org/) environment.

```bash
pip install supervision
```

Exporting metric results to pandas needs the `metrics` extra: `pip install "supervision[metrics]"`. For conda, uv, and installing from source, see the [install guide](https://supervision.roboflow.com/latest/#install).

## 🔥 Quickstart

### Detect and annotate

[RF-DETR](https://github.com/roboflow/rf-detr) returns `sv.Detections` directly, with no conversion step. Install it with `pip install rfdetr`.

<!--phmdoctest-skip-->

```python
import supervision as sv
from PIL import Image
from rfdetr import RFDETRMedium

image = Image.open("path/to/image.jpg").convert("RGB")
model = RFDETRMedium()
detections = model.predict(image, threshold=0.5)

annotated_image = sv.BoxAnnotator().annotate(scene=image.copy(), detections=detections)
annotated_image = sv.LabelAnnotator().annotate(
    scene=annotated_image, detections=detections
)
```

<details>
<summary>👉 using another framework</summary>

Supervision is model agnostic. [Connectors](https://supervision.roboflow.com/latest/detection/core/) turn the output of Roboflow Inference, Ultralytics, Transformers, SAM, Detectron2, MMDetection, YOLO-NAS, PaddleDet, NCNN, Azure AI Vision, and VLMs into the same `sv.Detections` object. Key point, depth, and classification models fit alongside detection and segmentation, as `sv.KeyPoints`, `sv.DepthMap`, and `sv.Classifications`.

<!--phmdoctest-skip-->

```python
import supervision as sv
from PIL import Image
from ultralytics import YOLO

image = Image.open("path/to/image.jpg")
model = YOLO("yolov8n.pt")
detections = sv.Detections.from_ultralytics(model(image)[0])
```

Running with [Inference](https://github.com/roboflow/inference) requires a [Roboflow API KEY](https://docs.roboflow.com/api-reference/authentication#retrieve-an-api-key), read here from the `ROBOFLOW_API_KEY` environment variable.

<!--phmdoctest-skip-->

```python
import os

import supervision as sv
from PIL import Image
from inference import get_model

image = Image.open("path/to/image.jpg")
model = get_model(model_id="rfdetr-small", api_key=os.environ["ROBOFLOW_API_KEY"])
detections = sv.Detections.from_inference(model.infer(image)[0])
```

</details>

### Filter, count, and draw

Once predictions are `sv.Detections`, every tool works the same way. This example runs without any model.

```python
import numpy as np
import supervision as sv

image = np.zeros((240, 320, 3), dtype=np.uint8)
detections = sv.Detections(
    xyxy=np.array([[20, 30, 120, 200], [180, 40, 300, 210], [130, 10, 170, 60]]),
    confidence=np.array([0.92, 0.81, 0.35]),
    class_id=np.array([0, 0, 1]),
)

detections = detections[detections.confidence > 0.5]
zone = sv.PolygonZone(polygon=np.array([[0, 0], [160, 0], [160, 240], [0, 240]]))
in_zone = zone.trigger(detections)

annotated = sv.BoxAnnotator().annotate(scene=image.copy(), detections=detections)
annotated = sv.LabelAnnotator().annotate(scene=annotated, detections=detections)

assert in_zone.tolist() == [True, False]
assert zone.current_count == 1
```

Mix and match more than 20 [annotators](https://supervision.roboflow.com/latest/detection/annotators/) to build the visualization your use case needs.

https://github.com/roboflow/supervision/assets/26109316/691e219c-0565-4403-9218-ab5644f39bce

### Datasets

Load, split, merge, and convert datasets between YOLO, COCO, and Pascal VOC. Images generally load on demand. `DetectionDataset.from_pascal_voc` also reads each image with a matching XML file during import to determine its dimensions.

<!--phmdoctest-skip-->

```python
import tempfile

import supervision as sv

dataset = sv.DetectionDataset.from_yolo(
    images_directory_path="dataset/images",
    annotations_directory_path="dataset/labels",
    data_yaml_path="dataset/data.yaml",
)
train_dataset, valid_dataset = dataset.split(split_ratio=0.8)

for path, image, detections in train_dataset:
    ...

output_dir = tempfile.mkdtemp()
train_dataset.as_coco(
    images_directory_path=f"{output_dir}/train",
    annotations_path=f"{output_dir}/train/_annotations.coco.json",
)
```

## 🧰 What's inside

| Area                              | What you get                                                                                                                                                                | Start here                                                                                                                                                                                                                              |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Detections and connectors         | One `sv.Detections` object for boxes, masks, and oriented boxes, with connectors for popular frameworks and VLM outputs; filter, merge, NMS                                 | [Detect and annotate](https://supervision.roboflow.com/latest/how_to/detect_and_annotate/)                                                                                                                                              |
| Annotators                        | Boxes, masks, labels, traces, heat maps, blur, pixelate, and more, composable on images and video frames                                                                    | [Annotators](https://supervision.roboflow.com/latest/detection/annotators/)                                                                                                                                                             |
| Tracking and zones                | `LineZone` crossing counts, `PolygonZone` occupancy, dwell time, and detection smoothing; track IDs come from the [trackers](https://trackers.roboflow.com/latest/) package | [Track objects](https://supervision.roboflow.com/latest/how_to/track_objects/), [Count in zone](https://supervision.roboflow.com/latest/how_to/count_in_zone/)                                                                          |
| Small objects and large masks     | `InferenceSlicer` for high-resolution images, `CompactMask` for memory-efficient instance masks                                                                             | [Detect small objects](https://supervision.roboflow.com/latest/how_to/detect_small_objects/), [Compact masks](https://supervision.roboflow.com/latest/how_to/use_compact_masks/)                                                        |
| Key points, depth, classification | `KeyPoints` for pose, `DepthMap` for depth estimation, `Classifications` for image-level labels; key point and depth annotators included                                    | [Key points](https://supervision.roboflow.com/latest/keypoint/core/), [Depth maps](https://supervision.roboflow.com/latest/how_to/visualize_depth/), [Classify images](https://supervision.roboflow.com/latest/how_to/classify_images/) |
| Datasets                          | Load, split, merge, and convert YOLO, COCO, and Pascal VOC datasets                                                                                                         | [Process datasets](https://supervision.roboflow.com/latest/how_to/process_datasets/)                                                                                                                                                    |
| Metrics                           | mAP, mAR, precision, recall, F1, and confusion matrix                                                                                                                       | [Benchmark a model](https://supervision.roboflow.com/latest/how_to/benchmark_a_model/)                                                                                                                                                  |
| Video and utilities               | Frame generators, `process_video`, `VideoSink`, FPS monitoring, CSV and JSON sinks                                                                                          | [Video utils](https://supervision.roboflow.com/latest/utils/video/)                                                                                                                                                                     |

## 🎬 Learn

Explore the [documentation](https://supervision.roboflow.com/latest/), [how-to guides](https://supervision.roboflow.com/latest/how_to/detect_and_annotate/), [cookbooks](https://supervision.roboflow.com/latest/cookbooks/), and [cheatsheet](https://roboflow.github.io/cheatsheet-supervision/). For complete applications you can run, see the [end-to-end examples](./examples): [tracking](./examples/tracking), [count people in zone](./examples/count_people_in_zone), [traffic analysis](./examples/traffic_analysis), [speed estimation](./examples/speed_estimation), [time in zone](./examples/time_in_zone), [heatmap and track](./examples/heatmap_and_track), [depth showcase](./examples/depth_showcase), and [compact mask](./examples/compact_mask).

## 💜 Built with Supervision

Did you build something cool using supervision? [Let us know!](https://github.com/roboflow/supervision/discussions/categories/built-with-supervision)

https://github.com/roboflow/supervision/assets/26109316/c9436828-9fbf-4c25-ae8c-60e9c81b3900

https://github.com/roboflow/supervision/assets/26109316/3ac6982f-4943-4108-9b7f-51787ef1a69f

## 🏆 Contribution

We love your input! Please see our [contributing guide](.github/CONTRIBUTING.md) to get started. Thank you 🙏 to all our contributors!

<p align="center">
    <a href="https://github.com/roboflow/supervision/graphs/contributors">
      <img src="https://contrib.rocks/image?repo=roboflow/supervision" />
    </a>
</p>

<br>

<div align="center">
      <a href="https://youtube.com/roboflow">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/youtube.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634652"
            width="3%"
          />
      </a>
      &emsp;
      <a href="https://roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/roboflow-app.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949746649"
            width="3%"
          />
      </a>
      &emsp;
      <a href="https://www.linkedin.com/company/roboflow-ai/">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/linkedin.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633691"
            width="3%"
          />
      </a>
      &emsp;
      <a href="https://docs.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/knowledge.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949634511"
            width="3%"
          />
      </a>
      &emsp;
      <a href="https://discuss.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/forum.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633584"
            width="3%"
          />
      </a>
      &emsp;
      <a href="https://blog.roboflow.com">
          <img
            src="https://media.roboflow.com/notebooks/template/icons/purple/blog.png?ik-sdk-version=javascript-1.4.3&updatedAt=1672949633605"
            width="3%"
          />
      </a>
  </div>
