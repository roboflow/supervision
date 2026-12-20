---
comments: true
description: Load, split, merge, and convert computer vision datasets between YOLO, COCO, Pascal VOC, CreateML, and LabelMe formats using supervision's DetectionDataset.
authors:
  - name: Piotr Skalski
    role: Computer Vision Engineer, Roboflow
    github: https://github.com/SkalskiP
date_modified: 2026-06-25
---

With Supervision, you can load and manipulate classification, object detection, and segmentation datasets. This tutorial will walk you through how to load, split, merge, visualize, and augment datasets in Supervision.

## Download Dataset

In this tutorial, we will use a dataset from [Roboflow Universe](https://universe.roboflow.com/), a public repository of thousands of computer vision datasets. If you already have your dataset in [COCO](https://roboflow.com/formats/coco-json), [YOLO](https://roboflow.com/formats/yolov8-pytorch-txt), [Pascal VOC](https://roboflow.com/formats/pascal-voc-xml), [CreateML](https://roboflow.com/formats/createml-json), or [LabelMe](https://roboflow.com/formats/labelme-json) format, you can skip this section.

```bash
pip install roboflow
```

Next, log into your Roboflow account and download the dataset of your choice. The following snippets show common COCO, YOLO, Pascal VOC, and CreateML exports; LabelMe datasets can also be loaded directly from per-image JSON files in the next section. You can customize the code with your workspace ID, project ID, and version number.

=== "COCO"

    ```python
    import roboflow

    roboflow.login()

    rf = roboflow.Roboflow()
    project = rf.workspace("<WORKSPACE_ID>").project("<PROJECT_ID>")
    dataset = project.version("<PROJECT_VERSION>").download("coco")
    ```

=== "YOLO"

    ```python
    import roboflow

    roboflow.login()

    rf = roboflow.Roboflow()
    project = rf.workspace("<WORKSPACE_ID>").project("<PROJECT_ID>")
    dataset = project.version("<PROJECT_VERSION>").download("yolov8")
    ```

=== "Pascal VOC"

    ```python
    import roboflow

    roboflow.login()

    rf = roboflow.Roboflow()
    project = rf.workspace("<WORKSPACE_ID>").project("<PROJECT_ID>")
    dataset = project.version("<PROJECT_VERSION>").download("voc")
    ```

=== "CreateML"

    ```python
    import roboflow

    roboflow.login()

    rf = roboflow.Roboflow()
    project = rf.workspace("<WORKSPACE_ID>").project("<PROJECT_ID>")
    dataset = project.version("<PROJECT_VERSION>").download("createml")
    ```

## Load Dataset

The Supervision library provides convenient functions to load datasets in various formats. If your dataset is already split into train, test, and valid subsets, you can load each of those as separate [`sv.DetectionDataset`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset) instances.

=== "COCO"

    We can do so using the [`sv.DetectionDataset.from_coco`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_coco) to load annotations in [COCO](https://roboflow.com/formats/coco-json) format.

    ```python
    import supervision as sv

    ds_train = sv.DetectionDataset.from_coco(
        images_directory_path=f"{dataset.location}/train",
        annotations_path=f"{dataset.location}/train/_annotations.coco.json",
    )
    ds_valid = sv.DetectionDataset.from_coco(
        images_directory_path=f"{dataset.location}/valid",
        annotations_path=f"{dataset.location}/valid/_annotations.coco.json",
    )
    ds_test = sv.DetectionDataset.from_coco(
        images_directory_path=f"{dataset.location}/test",
        annotations_path=f"{dataset.location}/test/_annotations.coco.json",
    )

    ds_train.classes
    # ['person', 'bicycle', 'car', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100
    ```

=== "YOLO"

    We can do so using the [`sv.DetectionDataset.from_yolo`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_yolo) to load annotations in [YOLO](https://roboflow.com/formats/yolov8-pytorch-txt) format.

    ```python
    import supervision as sv

    ds_train = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{dataset.location}/train/images",
        annotations_directory_path=f"{dataset.location}/train/labels",
        data_yaml_path=f"{dataset.location}/data.yaml",
    )
    ds_valid = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{dataset.location}/valid/images",
        annotations_directory_path=f"{dataset.location}/valid/labels",
        data_yaml_path=f"{dataset.location}/data.yaml",
    )
    ds_test = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{dataset.location}/test/images",
        annotations_directory_path=f"{dataset.location}/test/labels",
        data_yaml_path=f"{dataset.location}/data.yaml",
    )

    ds_train.classes
    # ['person', 'bicycle', 'car', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100
    ```

    For segmentation datasets, pass `compact_masks=True` to keep masks as [`sv.CompactMask`](https://supervision.roboflow.com/latest/detection/compact_mask/#supervision.detection.shapes.compact_mask.CompactMask) instead of dense NumPy arrays:

    ```python
    ds_train = sv.DetectionDataset.from_yolo(
        images_directory_path=f"{dataset.location}/train/images",
        annotations_directory_path=f"{dataset.location}/train/labels",
        data_yaml_path=f"{dataset.location}/data.yaml",
        compact_masks=True,
    )
    ```

    Compact loading is lossless: the masks decode to exactly the pixels of the dense loader. Retained memory is roughly the size of each object's run-length encoding inside its rounded vertex bounds, rather than a full `(N, H, W)` array per image, so the saving depends on mask size and complexity. Each polygon is encoded before the next one is drawn, so the temporary memory used while loading stays bounded by a few frame-sized buffers, however many objects an image has. Images remain lazily loaded, as before. Use `detections.mask.to_dense()` only when a consumer requires a NumPy stack; that allocates full-size masks again.

    The option does not generate masks for box-only datasets unless `force_masks=True` is also set. Empty annotations still have `mask=None`, and OBB annotations never generate masks. The default `compact_masks=False` keeps the existing dense representation.

=== "Pascal VOC"

    We can do so using the [`sv.DetectionDataset.from_pascal_voc`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_pascal_voc) to load annotations in [Pascal VOC](https://roboflow.com/formats/pascal-voc-xml) format.

    ```python
    import supervision as sv

    ds_train = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f"{dataset.location}/train/images",
        annotations_directory_path=f"{dataset.location}/train/labels",
    )
    ds_valid = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f"{dataset.location}/valid/images",
        annotations_directory_path=f"{dataset.location}/valid/labels",
    )
    ds_test = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f"{dataset.location}/test/images",
        annotations_directory_path=f"{dataset.location}/test/labels",
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100
    ```

=== "CreateML"

    We can do so using the [`sv.DetectionDataset.from_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_createml) to load annotations in [CreateML](https://roboflow.com/formats/createml-json) format.

    ```python
    import supervision as sv

    ds_train = sv.DetectionDataset.from_createml(
        images_directory_path=f"{dataset.location}/train",
        annotations_path=f"{dataset.location}/train/_annotations.createml.json",
    )
    ds_valid = sv.DetectionDataset.from_createml(
        images_directory_path=f"{dataset.location}/valid",
        annotations_path=f"{dataset.location}/valid/_annotations.createml.json",
    )
    ds_test = sv.DetectionDataset.from_createml(
        images_directory_path=f"{dataset.location}/test",
        annotations_path=f"{dataset.location}/test/_annotations.createml.json",
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100
    ```

=== "LabelMe"

    We can do so using the [`sv.DetectionDataset.from_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.from_labelme) to load annotations in [LabelMe](https://roboflow.com/formats/labelme-json) format. LabelMe `rectangle` shapes are loaded as bounding boxes and `polygon` shapes are loaded as masks with bounding boxes.

    ```python
    import supervision as sv

    ds_train = sv.DetectionDataset.from_labelme(
        images_directory_path="<TRAIN_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<TRAIN_ANNOTATIONS_DIRECTORY_PATH>",
    )
    ds_valid = sv.DetectionDataset.from_labelme(
        images_directory_path="<VALID_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<VALID_ANNOTATIONS_DIRECTORY_PATH>",
    )
    ds_test = sv.DetectionDataset.from_labelme(
        images_directory_path="<TEST_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<TEST_ANNOTATIONS_DIRECTORY_PATH>",
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100
    ```

### COCO polygon masks

COCO polygon vertices are points on a continuous boundary. A square from `(1.65, 1.65)` to `(5.65, 5.65)` encloses a 4 × 4 area, so the COCO reference tools, which evaluation metrics are built on, produce a 16-pixel mask for it: a pixel is on when its centre lies inside the boundary. The default `mask_rasterizer="supervision"` rounds each vertex and fills inclusively, treating the rounded vertices as pixel indices, so the same polygon becomes 25 pixels: one extra row and one extra column. The same holds for integer vertices, where `(1, 1)` to `(5, 5)` gives 25 pixels instead of 16. On large objects the difference is small. On small objects it changes mask area and IoU noticeably.

![Animation of one square polygon: "supervision" rounds the vertices and fills 25 pixels, "pycocotools" keeps them continuous and fills the 16 pixels whose centres are inside the boundary, leaving 9 extra pixels and an IoU of 0.64](../assets/coco-polygon-rasterizer.svg){ align=center width="760" }

Pass `mask_rasterizer="pycocotools"` to load polygons the way COCO does. This mode needs the optional extra: `pip install "supervision[coco]"`.

<!--phmdoctest-skip-->

```python
import supervision as sv

ds_train = sv.DetectionDataset.from_coco(
    images_directory_path=f"{dataset.location}/train",
    annotations_path=f"{dataset.location}/train/_annotations.coco.json",
    mask_rasterizer="pycocotools",
)
```

!!! warning

    Omitting `mask_rasterizer` still gives the current `"supervision"` masks, but loading a file that contains polygon segmentation now emits a `SupervisionWarnings` warning. The default changes to `"pycocotools"` no earlier than `0.35.0`. Pass `mask_rasterizer="supervision"` to keep today's masks, or `"pycocotools"` to adopt the COCO ones now.

RLE masks decode identically in both modes. For instance segmentation datasets such as YOLO, use `ds.as_coco(annotations_path="instances.json", rle_masks=True)` to keep the exact mask pixels. This writes uncompressed RLE, keeps existing `iscrowd` flags and assumes an individual instance when the flag is absent. The default export can mark a mask with holes or disconnected parts as a crowd, which a later YOLO export skips by default. Check that your reader supports RLE with `iscrowd=0`, as pycocotools does.

## Split Dataset

If your dataset is not already split into train, test, and valid subsets, you can easily do so using the [`sv.DetectionDataset.split`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.split) method. We can split it as follows, ensuring a random shuffle of the data.

<!--phmdoctest-share-names-->

```python
from tempfile import TemporaryDirectory

import supervision as sv
from PIL import Image

image_directory = TemporaryDirectory()
image_paths = [f"{image_directory.name}/image_{i}.png" for i in range(1000)]
for image_path in image_paths:
    Image.new("RGB", (8, 8)).save(image_path)

annotations = {path: sv.Detections.empty() for path in image_paths}
ds = sv.DetectionDataset(
    classes=["person"], images=image_paths, annotations=annotations
)

assert len(ds) == 1000

ds_train, ds = ds.split(split_ratio=0.8, shuffle=True)
ds_valid, ds_test = ds.split(split_ratio=0.5, shuffle=True)

assert (len(ds_train), len(ds_valid), len(ds_test)) == (800, 100, 100)
```

## Merge Dataset

If you have multiple datasets that you would like to merge, you can do so using the [`sv.DetectionDataset.merge`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.merge) method.

Classes are merged by name: the merged dataset lists each distinct class name once, in sorted order, and remaps every `class_id` to that list. Classes that share a name become one class, whether they come from different datasets or from one dataset, such as a YOLO `data.yaml` with `names: [car, car, person]` or a COCO file with two categories named `car`. To keep such classes apart, give them distinct names before merging.

=== "COCO"

    ```{ .py hl_lines="22-28" }
    import supervision as sv

    ds_train = sv.DetectionDataset.from_coco(
        images_directory_path=f'{dataset.location}/train',
        annotations_path=f'{dataset.location}/train/_annotations.coco.json',
    )
    ds_valid = sv.DetectionDataset.from_coco(
        images_directory_path=f'{dataset.location}/valid',
        annotations_path=f'{dataset.location}/valid/_annotations.coco.json',
    )
    ds_test = sv.DetectionDataset.from_coco(
        images_directory_path=f'{dataset.location}/test',
        annotations_path=f'{dataset.location}/test/_annotations.coco.json',
    )

    ds_train.classes
    # ['person', 'bicycle', 'car', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100

    ds = sv.DetectionDataset.merge([ds_train, ds_valid, ds_test])

    ds.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds)
    # 1000
    ```

=== "YOLO"

    ```{ .py hl_lines="25-31" }
    import supervision as sv

    ds_train = sv.DetectionDataset.from_yolo(
        images_directory_path=f'{dataset.location}/train/images',
        annotations_directory_path=f'{dataset.location}/train/labels',
        data_yaml_path=f'{dataset.location}/data.yaml'
    )
    ds_valid = sv.DetectionDataset.from_yolo(
        images_directory_path=f'{dataset.location}/valid/images',
        annotations_directory_path=f'{dataset.location}/valid/labels',
        data_yaml_path=f'{dataset.location}/data.yaml'
    )
    ds_test = sv.DetectionDataset.from_yolo(
        images_directory_path=f'{dataset.location}/test/images',
        annotations_directory_path=f'{dataset.location}/test/labels',
        data_yaml_path=f'{dataset.location}/data.yaml'
    )

    ds_train.classes
    # ['person', 'bicycle', 'car', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100

    ds = sv.DetectionDataset.merge([ds_train, ds_valid, ds_test])

    ds.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds)
    # 1000
    ```

=== "Pascal VOC"

    ```{ .py hl_lines="22-28" }
    import supervision as sv

    ds_train = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f'{dataset.location}/train/images',
        annotations_directory_path=f'{dataset.location}/train/labels'
    )
    ds_valid = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f'{dataset.location}/valid/images',
        annotations_directory_path=f'{dataset.location}/valid/labels'
    )
    ds_test = sv.DetectionDataset.from_pascal_voc(
        images_directory_path=f'{dataset.location}/test/images',
        annotations_directory_path=f'{dataset.location}/test/labels'
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100

    ds = sv.DetectionDataset.merge([ds_train, ds_valid, ds_test])

    ds.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds)
    # 1000
    ```

=== "CreateML"

    ```{ .py hl_lines="22-28" }
    import supervision as sv

    ds_train = sv.DetectionDataset.from_createml(
        images_directory_path=f'{dataset.location}/train',
        annotations_path=f'{dataset.location}/train/_annotations.createml.json',
    )
    ds_valid = sv.DetectionDataset.from_createml(
        images_directory_path=f'{dataset.location}/valid',
        annotations_path=f'{dataset.location}/valid/_annotations.createml.json',
    )
    ds_test = sv.DetectionDataset.from_createml(
        images_directory_path=f'{dataset.location}/test',
        annotations_path=f'{dataset.location}/test/_annotations.createml.json',
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100

    ds = sv.DetectionDataset.merge([ds_train, ds_valid, ds_test])

    ds.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds)
    # 1000
    ```

=== "LabelMe"

    ```{ .py hl_lines="22-28" }
    import supervision as sv

    ds_train = sv.DetectionDataset.from_labelme(
        images_directory_path="<TRAIN_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<TRAIN_ANNOTATIONS_DIRECTORY_PATH>",
    )
    ds_valid = sv.DetectionDataset.from_labelme(
        images_directory_path="<VALID_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<VALID_ANNOTATIONS_DIRECTORY_PATH>",
    )
    ds_test = sv.DetectionDataset.from_labelme(
        images_directory_path="<TEST_IMAGES_DIRECTORY_PATH>",
        annotations_directory_path="<TEST_ANNOTATIONS_DIRECTORY_PATH>",
    )

    ds_train.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds_train), len(ds_valid), len(ds_test)
    # 800, 100, 100

    ds = sv.DetectionDataset.merge([ds_train, ds_valid, ds_test])

    ds.classes
    # class names in sorted order, such as ['bicycle', 'car', 'person', ...]

    len(ds)
    # 1000
    ```

## Iterate over Dataset

There are two ways to loop over a `sv.DetectionDataset`: using a direct [for loop](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.__iter__) called on the `sv.DetectionDataset` instance or loading `sv.DetectionDataset` entries [by index](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.__getitem__).

```python
import supervision as sv

# Option 1
for image_path, image, annotations in ds:
    ...  # Process each image and its annotations

# Option 2
for idx in range(len(ds)):
    image_path, image, annotations = ds[idx]
    ...  # Process the image and annotations at index `idx`
```

## Visualize Dataset

The Supervision library provides tools for easily visualizing your detection dataset. You can create a grid of annotated images to quickly inspect your data and labels. First, initialize the [`sv.BoxAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.BoxAnnotator) and [`sv.LabelAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.LabelAnnotator). Then, iterate through a subset of the dataset (e.g., the first 25 images), drawing bounding boxes and class labels on each image. Finally, combine the annotated images into a grid for display.

<!--phmdoctest-skip-->

```python
import supervision as sv

ds = sv.DetectionDataset(...)

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

annotated_images = []
for i in range(16):
    _, image, annotations = ds[i]

    labels = [ds.classes[class_id] for class_id in annotations.class_id]

    annotated_image = image.copy()
    annotated_image = box_annotator.annotate(annotated_image, annotations)
    annotated_image = label_annotator.annotate(annotated_image, annotations, labels)
    annotated_images.append(annotated_image)

sv.plot_images_grid(
    annotated_images,
    grid_size=(4, 4),
)
```

![visualize-dataset](https://media.roboflow.com/supervision-docs/visualize-dataset.png)

## Save Dataset

=== "COCO"

    We can do so using the [`sv.DetectionDataset.as_coco`](https://supervision.roboflow.com/datasets/#supervision.dataset.core.DetectionDataset.as_coco) method to save annotations in [COCO](https://roboflow.com/formats/coco-json) format.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)

    ds.as_coco(
        images_directory_path="<IMAGE_DIRECTORY_PATH>",
        annotations_path="<ANNOTATIONS_PATH>",
    )
    ```

=== "YOLO"

    We can do so using the [`sv.DetectionDataset.as_yolo`](https://supervision.roboflow.com/datasets/#supervision.dataset.core.DetectionDataset.as_yolo) method to save annotations in [YOLO](https://roboflow.com/formats/yolov8-pytorch-txt) format.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)

    ds.as_yolo(
        images_directory_path="<IMAGE_DIRECTORY_PATH>",
        annotations_directory_path="<ANNOTATIONS_DIRECTORY_PATH>",
        data_yaml_path="<DATA_YAML_PATH>",
    )
    ```

=== "Pascal VOC"

    We can do so using the [`sv.DetectionDataset.as_pascal_voc`](https://supervision.roboflow.com/datasets/#supervision.dataset.core.DetectionDataset.as_pascal_voc) method to save annotations in [Pascal VOC](https://roboflow.com/formats/pascal-voc-xml) format.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)

    ds.as_pascal_voc(
        images_directory_path="<IMAGE_DIRECTORY_PATH>",
        annotations_directory_path="<ANNOTATIONS_DIRECTORY_PATH>",
    )
    ```

=== "CreateML"

    We can do so using the [`sv.DetectionDataset.as_createml`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_createml) method to save annotations in [CreateML](https://roboflow.com/formats/createml-json) format.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)

    ds.as_createml(
        images_directory_path="<IMAGE_DIRECTORY_PATH>",
        annotations_path="<ANNOTATIONS_PATH>",
    )
    ```

=== "LabelMe"

    We can do so using the [`sv.DetectionDataset.as_labelme`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.as_labelme) method to save annotations in [LabelMe](https://roboflow.com/formats/labelme-json) format. Detections with masks are exported as `polygon` shapes; box-only detections are exported as `rectangle` shapes.

    ```python
    import supervision as sv

    ds = sv.DetectionDataset(...)

    ds.as_labelme(
        images_directory_path="<IMAGE_DIRECTORY_PATH>",
        annotations_directory_path="<ANNOTATIONS_DIRECTORY_PATH>",
    )
    ```

## Augment Dataset

In this section, we'll explore using Supervision in combination with Albumentations to augment our dataset. Data augmentation is a common technique in computer vision to increase the size and diversity of training datasets, leading to improved model performance and generalization.

```bash
pip install albumentations
```

Albumentations provides a flexible and powerful API for image augmentation. The core of the library is the [`Compose`](https://albumentations.ai/docs/api-reference/albumentations/core/composition/#Compose) class, which allows you to chain multiple image transformations together. Each transformation is defined using a dedicated class, such as [`HorizontalFlip`](https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/flip/#HorizontalFlip), [`RandomBrightnessContrast`](https://albumentations.ai/docs/api-reference/albumentations/augmentations/pixel/transforms/#RandomBrightnessContrast), or [`Perspective`](https://albumentations.ai/docs/api-reference/albumentations/augmentations/geometric/transforms/#Perspective).

<!--phmdoctest-skip-->

```python
import albumentations as A

augmentation = A.Compose(
    transforms=[
        A.Perspective(p=0.1),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
    ],
    bbox_params=A.BboxParams(
        format="pascal_voc",
        label_fields=["category"],
    ),
)
```

The key is to set `format='pascal_voc'`, which corresponds to the `[x_min, y_min, x_max, y_max]` bounding box format used in Supervision.

<!--phmdoctest-skip-->

```python
import numpy as np
import supervision as sv
from dataclasses import replace

ds = sv.DetectionDataset(...)

_, original_image, original_annotations = ds[0]

output = augmentation(
    image=original_image,
    bboxes=original_annotations.xyxy,
    category=original_annotations.class_id,
)

augmented_image = output["image"]
augmented_annotations = replace(
    original_annotations,
    xyxy=np.array(output["bboxes"]),
    class_id=np.array(output["category"]),
)
```

![augment-dataset](https://media.roboflow.com/supervision-docs/augment-dataset.png)

## Frequently Asked Questions

### What dataset formats does supervision support?

For detection datasets, supervision supports YOLO, COCO JSON, Pascal VOC, CreateML, and LabelMe. Use `DetectionDataset.from_yolo()`, `from_coco()`, `from_pascal_voc()`, `from_createml()`, or `from_labelme()` to load, and `as_yolo()`, `as_coco()`, `as_pascal_voc()`, `as_createml()`, or `as_labelme()` to save. Classification datasets use `ClassificationDataset.from_folder_structure()` and `as_folder_structure()`.

### Can I split a dataset into train/val/test sets?

`DetectionDataset.split(split_ratio=0.8)` returns exactly two datasets: train (80%) and test (20%). If you need a validation set, split one of those subsets in a separate step.

### Can I merge two datasets together?

Yes. `DetectionDataset.merge([dataset_a, dataset_b])` combines multiple datasets into one. Useful for combining datasets from different sources. Classes are merged by name, so classes that share a name, even within one dataset, become one class.

### What augmentations are available?

Common augmentations such as flip, rotate, translate, scale, crop, color jitter, and Gaussian blur can be applied using an external library like Albumentations, as shown in the augmentation example above. Supervision does not provide an `sv.Augmenter` pipeline.

## Author

- [Piotr Skalski](https://github.com/SkalskiP) — Computer Vision Engineer, Roboflow
