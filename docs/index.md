---
template: index.html
comments: true
hide:
  - toc
description: 'Open-source Python library for computer vision: annotate detections, key points, depth maps and masks, count in zones and lines, filter and merge results, and evaluate models on your datasets.'
---

<div class="md-typeset">
  <h1></h1>
</div>

<div align="center" id="logo" style="padding-top: 1rem;">
  <a align="center" href="" target="_blank">
      <img width="850"
          src="https://media.roboflow.com/open-source/supervision/rf-supervision-banner.png?updatedAt=1678995927529">
  </a>
</div>

<style>
    #hello {
        margin: 0;
    }
</style>

## What is Supervision?

Supervision is an open-source Python library by Roboflow for building computer vision applications. [RF-DETR](https://github.com/roboflow/rf-detr) is the recommended detection and segmentation model to pair it with — `model.predict()` returns a `Detections` object natively, with no conversion step. Supervision also provides a unified `Detections` object with converters for supported outputs from Roboflow Inference, Transformers, SAM, Detectron2, MMDetection, Ultralytics, YOLO-NAS, PaddleDet, NCNN, Azure AI Vision, and VLM parsers.

With Supervision you can:

- Load model output into `Detections`, `KeyPoints`, `DepthMap` or `Classifications`
- Annotate boxes, masks, oriented boxes, heat maps, skeletons, joint angles and depth maps
- Count and measure with polygon zones and line crossings, slice large images to find small objects, and pair detections with the external `trackers` package to follow objects across frames
- Filter and merge results with NMS, merge and fusion, and keep instance masks small with compact masks
- Save to CSV or JSON and read or write video
- Load datasets (YOLO, COCO, Pascal VOC, LabelMe, CreateML, key point and classification) and score models with mAP, mAR, precision, recall, F1 and confusion matrices

!!! example "Quick Example"

    This example also needs RF-DETR. Install it with `pip install rfdetr`.

    ```python
    from PIL import Image
    import supervision as sv
    from rfdetr import RFDETRMedium

    model = RFDETRMedium()
    image = Image.open("image.jpg").convert("RGB")
    detections = model.predict(image)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    annotated_image = box_annotator.annotate(scene=image.copy(), detections=detections)
    annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections)
    ```

Supervision is MIT licensed, has nearly 50,000 GitHub stars, and over 1 million [monthly PyPI downloads](https://pypistats.org/packages/supervision). It is developed in public on GitHub for production computer vision workflows.

## 👋 Hello

We write your reusable computer vision tools. Whether you need to load your dataset from your hard drive, draw detections on an image or video, or count how many detections are in a zone. You can count on us!

<video controls>
    <source
        src="https://media.roboflow.com/traffic_analysis_result.mp4"
        type="video/mp4"
    >
</video>

## 💻 Install

You can install `supervision` in a [**Python>=3.10**](https://www.python.org/) environment.

!!! example "Installation"

    === "pip (recommended)"

        [![version](https://badge.fury.io/py/supervision.svg)](https://badge.fury.io/py/supervision) [![downloads](https://img.shields.io/pypi/dm/supervision)](https://pypistats.org/packages/supervision) [![license](https://img.shields.io/pypi/l/supervision)](license.md) [![python-version](https://img.shields.io/pypi/pyversions/supervision)](https://badge.fury.io/py/supervision)

        ```bash
        pip install supervision
        ```

    === "poetry"

        [![version](https://badge.fury.io/py/supervision.svg)](https://badge.fury.io/py/supervision) [![downloads](https://img.shields.io/pypi/dm/supervision)](https://pypistats.org/packages/supervision) [![license](https://img.shields.io/pypi/l/supervision)](license.md) [![python-version](https://img.shields.io/pypi/pyversions/supervision)](https://badge.fury.io/py/supervision)

        ```bash
        poetry add supervision
        ```

    === "uv"

        [![version](https://badge.fury.io/py/supervision.svg)](https://badge.fury.io/py/supervision) [![downloads](https://img.shields.io/pypi/dm/supervision)](https://pypistats.org/packages/supervision) [![license](https://img.shields.io/pypi/l/supervision)](license.md) [![python-version](https://img.shields.io/pypi/pyversions/supervision)](https://badge.fury.io/py/supervision)

        ```bash
        uv pip install supervision
        ```

        For uv projects:

        ```bash
        uv add supervision
        ```

!!! example "conda/mamba install"

    === "conda"

        [![conda-recipe](https://img.shields.io/badge/recipe-supervision-green.svg)](https://anaconda.org/conda-forge/supervision) [![conda-downloads](https://img.shields.io/conda/dn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision) [![conda-version](https://img.shields.io/conda/vn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision) [![conda-platforms](https://img.shields.io/conda/pn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision)

        ```bash
        conda install -c conda-forge supervision
        ```

    === "mamba"

        [![mamba-recipe](https://img.shields.io/badge/recipe-supervision-green.svg)](https://anaconda.org/conda-forge/supervision) [![mamba-downloads](https://img.shields.io/conda/dn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision) [![mamba-version](https://img.shields.io/conda/vn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision) [![mamba-platforms](https://img.shields.io/conda/pn/conda-forge/supervision.svg)](https://anaconda.org/conda-forge/supervision)

        ```bash
        mamba install -c conda-forge supervision
        ```

!!! example "git clone (for development)"

    === "virtualenv"

        ```bash
        # clone repository and navigate to root directory
        git clone --depth 1 -b develop https://github.com/roboflow/supervision.git
        cd supervision

        # setup python environment and activate it
        python3 -m venv venv
        source venv/bin/activate
        pip install --upgrade pip

        # installation
        pip install -e "."
        ```

    === "uv"

        ```bash
        # clone repository and navigate to root directory
        git clone --depth 1 -b develop https://github.com/roboflow/supervision.git
        cd supervision

        # setup python environment and activate it
        uv venv
        source .venv/bin/activate

        # installation
        uv pip install -r pyproject.toml -e . --all-extras

        ```

## 🚀 Quickstart

<div class="grid cards" markdown>

- **Detect and Annotate**

    ---

    Turn predictions from a range of detection and segmentation models into annotated images

    [:octicons-arrow-right-24: Guide](how_to/detect_and_annotate.md)

- **Track Objects**

    ---

    Follow objects across video frames with the external `trackers` package and draw where they have been

    [:octicons-arrow-right-24: Guide](how_to/track_objects.md)

- **Detect Small Objects**

    ---

    Find small objects in large images by slicing them into tiles

    [:octicons-arrow-right-24: Guide](how_to/detect_small_objects.md)

- **Count Objects Crossing Line**

    ---

    Count and compare what crosses a line, and learn when the count can be trusted

    [:octicons-arrow-right-24: Guide](how_to/count_line_crossings.md)

- **Filter Objects in Zone**

    ---

    Keep only the objects inside an area and measure how busy it is

    [:octicons-arrow-right-24: Guide](how_to/count_in_zone.md)

- **Pose with Key Points**

    ---

    Draw skeletons and judge which joints are reliable

    [:octicons-arrow-right-24: Guide](how_to/key_points.md)

- **Visualize Depth Maps**

    ---

    Colour a scene by distance and label objects with how far they are

    [:octicons-arrow-right-24: Guide](how_to/visualize_depth.md)

- **Semantic Segmentation**

    ---

    Turn per-pixel class maps into detections you can annotate and count

    [:octicons-arrow-right-24: Guide](how_to/semantic_segmentation.md)

- **Process Datasets**

    ---

    Load, split and convert datasets between common formats

    [:octicons-arrow-right-24: Guide](how_to/process_datasets.md)

- **Benchmark a Model**

    ---

    Compare models with mAP and see where they fail

    [:octicons-arrow-right-24: Guide](how_to/benchmark_a_model.md)

- **All Guides**

    ---

    Browse every guide by area, from first detection to migration

    [:octicons-arrow-right-24: Learn](how_to/index.md)

- **Cheatsheet**

    ---

    Access a quick reference guide to the most common `supervision` functions

    [:octicons-arrow-right-24: Cheatsheet](https://roboflow.github.io/cheatsheet-supervision/)

</div>
