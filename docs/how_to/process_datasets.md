---
comments: true
description: Load, split, merge, and convert computer vision datasets between YOLO, COCO, Pascal VOC, CreateML, and LabelMe formats using supervision's DetectionDataset.
authors:
  - name: Piotr Skalski
    role: Computer Vision Engineer, Roboflow
    github: https://github.com/SkalskiP
date_modified: 2026-12-21
---

With Supervision, you can load and manipulate classification, object detection, segmentation, and key point datasets. This tutorial will walk you through how to load, split, merge, visualize, and augment datasets in Supervision, using detection datasets for most examples. [Other Dataset Types](#other-dataset-types) covers classification and key point datasets.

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

    Compact loading keeps the pixels and can save memory:

    - It is lossless: the masks decode to exactly the pixels of the dense loader.
    - Retained memory is roughly the size of each object's run-length encoding inside its rounded vertex bounds, rather than a full `(N, H, W)` array per image, so the saving depends on mask size and complexity.
    - Each polygon is encoded before the next one is drawn, so the temporary memory used while loading stays bounded by a few frame-sized buffers, however many objects an image has.
    - Images remain lazily loaded, as before.

    Use `detections.mask.to_dense()` only when a consumer requires a NumPy stack; that allocates full-size masks again.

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

COCO polygon vertices are points on a continuous boundary. The two rasterizers read them differently:

| Square from `(1.65, 1.65)` to `(5.65, 5.65)`, a 4 × 4 area  | How it fills                                                                             | Mask pixels |
| ----------------------------------------------------------- | ---------------------------------------------------------------------------------------- | ----------- |
| COCO reference tools, which evaluation metrics are built on | A pixel is on when its centre lies inside the boundary                                   | 16          |
| Default `mask_rasterizer="supervision"`                     | Rounds each vertex and fills inclusively, treating the rounded vertices as pixel indices | 25          |

The default adds one extra row and one extra column. The same holds for integer vertices, where `(1, 1)` to `(5, 5)` gives 25 pixels instead of 16. On large objects the difference is small. On small objects it changes mask area and IoU noticeably.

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

    Omitting `mask_rasterizer` still gives the current `"supervision"` masks, but loading a file that contains polygon segmentation now emits a `SupervisionWarnings` warning. The default changes to `"pycocotools"` no earlier than `v0.35.0`. Pass `mask_rasterizer="supervision"` to keep today's masks, or `"pycocotools"` to adopt the COCO ones now.

RLE masks decode identically in both modes, and `as_coco` export is unchanged. Use RLE when you need exact masks to survive a round trip through other COCO tools.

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

ds_train, remaining = ds.split(split_ratio=0.8, shuffle=True)
ds_valid, ds_test = remaining.split(split_ratio=0.5, shuffle=True)

assert (len(ds_train), len(ds_valid), len(ds_test)) == (800, 100, 100)
```

In this example, each source path belongs to one split. If you rerun the notebook, an image can move from training to validation. `split()` leaves earlier exports on disk, so use a fresh output directory for each run, as in the [YOLO example](#save-dataset).

## Merge Dataset

If you have multiple datasets that you would like to merge, you can do so using the [`sv.DetectionDataset.merge`](https://supervision.roboflow.com/latest/datasets/core/#supervision.dataset.core.DetectionDataset.merge) method.

Classes are merged by name:

- The merged dataset lists each distinct class name once, in sorted order, and remaps every `class_id` to that list.
- Classes that share a name become one class, whether they come from different datasets or from one dataset, such as a YOLO `data.yaml` with `names: [car, car, person]` or a COCO file with two categories named `car`.
- To keep such classes apart, give them distinct names before merging.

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

The Supervision library provides tools for easily visualizing your detection dataset. You can create a grid of annotated images to quickly inspect your data and labels:

1. Initialize the [`sv.BoxAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.BoxAnnotator) and [`sv.LabelAnnotator`](https://supervision.roboflow.com/latest/detection/annotators/#supervision.annotators.core.LabelAnnotator).
2. Iterate through a subset of the dataset (e.g., the first 25 images), drawing bounding boxes and class labels on each image.
3. Combine the annotated images into a grid for display.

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

![visualize-dataset](../assets/learn/examples/visualize-dataset.avif)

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

    `as_yolo()` does not remove old images or labels when you export a new split. Reusing the same directories can put an image in both training and validation. To keep the exports, choose a new root for each run or check that the destination is empty before writing.

    This example uses the [splits above](#split-dataset). Each filename uniquely identifies a source image here, so we can check the files on disk before the temporary directory is removed.

    ```python
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as root:
        for name, subset in [("train", ds_train), ("val", ds_valid), ("test", ds_test)]:
            directory = Path(root) / name
            images = directory / "images"
            subset.as_yolo(
                images_directory_path=str(images),
                annotations_directory_path=str(directory / "labels"),
                data_yaml_path=str(directory / "data.yaml"),
            )
            expected = {Path(path).name for path in subset.image_paths}
            assert {path.name for path in images.iterdir()} == expected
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

## Other Dataset Types

A team has labelled pedestrians in overhead frames of a plaza and written them out as a YOLO folder. Reading that folder back works, and the boxes land where they should.

Then the next project arrives: sort frames into classes, and track a skeleton for each person. The team's first worry is a familiar one. If each task needs its own loading and splitting code, they will rewrite the same steps (read lazily, split reproducibly, write back) three times.

![An overhead photo of people crossing a plaza with violet boxes labelled person, drawn on a dataset that was written with as_yolo and read back with from_yolo](../assets/learn/process_datasets-1.webp){ align=center width="560" }

*Boxes from DETR (`facebook/detr-resnet-50`, person class, confidence above 0.9) put into a `sv.DetectionDataset`, written with `as_yolo()` and read back with `from_yolo()`. The photo is the supervision sample asset `people-walking.jpg`. Coordinates came back within 0.012 pixels of the originals, the rounding of the five decimals the detection writer keeps.*

### One pattern, three tasks

They do not have to. [sv.ClassificationDataset][supervision.dataset.core.ClassificationDataset] and [sv.KeyPointsDataset][supervision.dataset.core.KeyPointsDataset] follow the same pattern as `sv.DetectionDataset`: they hold image paths and annotations, read each image from disk only when you ask for it, and offer `split()`. Both derive from the abstract `BaseDataset`, which only requires `__len__` and `split()`.

**Iteration and indexing return `(image_path, image, annotation)`**, where the annotation is a [sv.Classifications][supervision.classification.core.Classifications] or a [sv.KeyPoints][supervision.key_points.core.KeyPoints]. `split()` takes the same `split_ratio`, `random_state` and `shuffle` arguments as for detection datasets. What differs is the on-disk layout, and each class reads exactly one.

### Folders become classes

The classification project comes first. Its images already sit in one subfolder per class, and that is the layout `ClassificationDataset` reads:

- The folder names become `classes` in sorted order.
- Each image gets a `Classifications` with that class id and no confidence.
- Hidden entries, files in the root and files without an image extension are ignored.
- `as_folder_structure()` writes a dataset back.

The example builds two tiny classes in a temporary directory; the folder names `cat` and `dog` become the sorted `classes`, and iteration yields the loaded image with a one-element `class_id`.

<!--phmdoctest-share-names-->

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import supervision as sv
from PIL import Image

class_directory = TemporaryDirectory()
for name in ("cat", "dog"):
    Path(class_directory.name, "pets", name).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(f"{class_directory.name}/pets/{name}/{name}_0.png")
cds = sv.ClassificationDataset.from_folder_structure(f"{class_directory.name}/pets")
print(cds.classes, len(cds))
print([(Path(p).name, c.class_id.tolist()) for p, _, c in cds])
```

```
['cat', 'dog'] 2
[('cat_0.png', [0]), ('dog_0.png', [1])]
```

[Classify Images](classify_images.md) covers loading model results into `sv.Classifications` and sorting unlabeled images into class folders.

### A pose label fixes the shape of the data

The pose project is stricter. `KeyPointsDataset` reads and writes only the YOLO pose format, with `from_yolo()` and `as_yolo()`, and the format fixes the shape of everything.

| Where               | What it holds                                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| `kpt_shape: [K, D]` | Required in `data.yaml`: `K` key points per object, `D` of `2` (`x`, `y`) or `3` (`x`, `y`, visibility flag) |
| `flip_idx`          | Optional in `data.yaml`; the dataset exposes it as `flip_idx`                                                |
| `value_dim`         | Defaults to `3`                                                                                              |
| Each label line     | `class x y w h` followed by `K * D` values                                                                   |

In a label line, the box and the key point `x` and `y` values are normalized to the image size; the class id and the visibility flags are not. `from_yolo()` converts coordinates back to pixels with each image's own resolution.

The surprise comes with the flags. A labeller marks hidden joints with flag `1` (occluded) and expects `key_points.visible` to be false for them.

![Animation of a three-joint skeleton with a ring visiting each joint: flag 2 is visible, flag 1 is occluded but visible is still True, flag 0 gives visible False](../assets/learn/process_datasets.svg){ align=center width="720" }

*Illustration of how `key_points.visible` is derived from the raw flags.*

**Visibility is stored as read.** The loader accepts fractional values (for example a key point confidence of `0.83`) and keeps them as floats in `keypoint_visibility`.

| `D` | What you get                                                                                                                         |
| --- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `3` | `key_points.xy` of shape `(objects, K, 2)`, the box of each object in `data["xyxy"]`, the raw flags in `data["keypoint_visibility"]` |
| `2` | No flags, so `keypoint_visibility` is absent and `visible` is unset                                                                  |

`key_points.visible` is true for every key point with a positive raw value, so occluded key points (flag `1`) count as visible. When the team needs to tell occluded from clearly visible joints, it reads `data["keypoint_visibility"]`.

An image with no label file, or an empty one, is valid: it gets `sv.KeyPoints.empty()`, whose `xy` has shape `(0, 0, 2)` and which carries no `xyxy` or visibility data.

### Writing it back and merging two batches

The team labels the poses in two batches, each exported as its own YOLO pose folder with a single class named `person`:

1. Load both with `from_yolo()`.
2. Merge them with `KeyPointsDataset.merge()`.
3. Split the result into train and test with a fixed `random_state`, so the split can be repeated.

**`merge()` remaps ids**: it works as for detection datasets and remaps `class_id` values onto the merged class list, so the two batches share one class list.

Then comes the write-back. These are the flags `as_yolo()` writes when the labels carry visibility (`value_dim=3`):

| Key point                                                | Flag written                               |
| -------------------------------------------------------- | ------------------------------------------ |
| Read by `from_yolo()`                                    | Its stored flag, to six significant digits |
| On a dataset you built or edited, with `visible` cleared | `0`                                        |
| Newly marked visible, with no positive stored flag       | `2`                                        |

So the merged training set keeps every flag it had. See the [KeyPointsDataset reference][supervision.dataset.core.KeyPointsDataset] before you edit `xy` and write the dataset again.

The round trip is the part worth knowing: build the dataset, write it with `as_yolo()`, read it back with `from_yolo()`. Coordinates return in pixels because normalization uses each image's own size. The writer rounds normalized values to six significant digits, though, so a coordinate that does not divide evenly can come back slightly different.

<!--phmdoctest-share-names-->

```python
import numpy as np

path = f"{class_directory.name}/person.png"
Image.new("RGB", (20, 10)).save(path)
xy = np.array([[[2.0, 2.0], [8.0, 8.0], [12.0, 5.0]]])
points = sv.KeyPoints(xy=xy, class_id=np.array([0]))
kds = sv.KeyPointsDataset(
    classes=["person"], images=[path], annotations={path: points}, keypoint_count=3
)
out = f"{class_directory.name}/out"
kds.as_yolo(f"{out}/images", f"{out}/labels", f"{out}/data.yaml")
loaded = sv.KeyPointsDataset.from_yolo(
    f"{out}/images", f"{out}/labels", f"{out}/data.yaml"
)
print(loaded[0][2].xy[0].tolist(), sorted(loaded[0][2].data))
```

```
[[2.0, 2.0], [8.0, 8.0], [12.0, 5.0]] ['class_name', 'keypoint_visibility', 'xyxy']
```

### What to keep

Each trap below comes with the shortest fix that works today.

| Trap                                                                                | Quick fix                                                                                                                                                                                                                                                                                     |
| ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `KeyPointsDataset` reads YOLO pose only, not COCO or any other format.              | No built-in reader: convert the labels to YOLO pose first.                                                                                                                                                                                                                                    |
| `key_points.visible` means "flag above zero", so occluded joints count as visible.  | Read the raw flags, guarding for a missing key: `key_points.data.get("keypoint_visibility")` is `None` for empty annotations and two-coordinate labels, and `== 2` marks the clearly visible joints only for datasets that use the 0/1/2 flags.                                               |
| `kpt_shape` in `data.yaml` is required, and a `D` of `2` leaves no visibility data. | Declare `kpt_shape: [K, 3]` and label with flags. A `D` of `2` file has no flags to recover.                                                                                                                                                                                                  |
| Editing `xy` leaves the stored box stale.                                           | Update `data["xyxy"]` before `as_yolo()`, or remove it to derive the box from the labelled joints; a skeleton with no labelled joint gets a box around all its joints. Without visibility flags, `(0, 0)` counts as missing. If a joint really lies at the origin, update the box explicitly. |

<!-- Agents: keep the "We are on it" note below while this list has items. One pull request sees only its own change, so this list records what else is planned.
A pull request that ships an item deletes its line here and updates the table rows and text it changes. Delete the note and this comment together with the last item.

Planned for this page:

- Warn on export when labelled key points fall outside the stored box
- An opt-in selector for clearly visible joints only
-->

!!! note "We are on it"

    We know about these frictions and we will not leave them to gather dust. We plan to close the gaps in `supervision` in upcoming releases, while some behaviour is by design and will stay. Stay tuned and watch the [changelog](../changelog.md).

### Raster windows

`sv.WindowedRasterDataset` is not a dataset class and has no relation to the classes above. It is a structural type, a `Protocol`, for an object such as an open `rasterio` GeoTIFF reader that exposes:

- `width`
- `height`
- `crs`
- a `read(window)` method

[sv.InferenceSlicer][supervision.detection.tools.inference_slicer.InferenceSlicer] accepts such an object so it can read one tile at a time instead of loading the whole image. See the [InferenceSlicer reference](../detection/tools/inference_slicer.md) for the GeoTIFF example.

!!! warning

    A raster that satisfies the protocol must still have a projected coordinate reference system, or none: `sv.InferenceSlicer` raises `ValueError` for a geographic one, so reproject it first.

### Related

- [Classify Images](classify_images.md): load classification results and sort images into class folders.
- [Key Points](key_points.md): load, filter and draw pose estimates.
- [Benchmark a Model](benchmark_a_model.md) and [Compute Detection Metrics Beyond mAP](metrics_beyond_map.md): score a model on the datasets you build here.
- API reference: [datasets](../datasets/core.md).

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

![augment-dataset](../assets/learn/examples/augment-dataset.avif)

## Frequently Asked Questions

### What dataset formats does supervision support?

For detection datasets, supervision supports YOLO, COCO JSON, Pascal VOC, CreateML, and LabelMe. Use `DetectionDataset.from_yolo()`, `from_coco()`, `from_pascal_voc()`, `from_createml()`, or `from_labelme()` to load, and `as_yolo()`, `as_coco()`, `as_pascal_voc()`, `as_createml()`, or `as_labelme()` to save. Classification datasets use `ClassificationDataset.from_folder_structure()` and `as_folder_structure()`. Key point datasets use `KeyPointsDataset.from_yolo()` and `as_yolo()` with the YOLO pose format.

### Can I split a dataset into train/val/test sets?

`DetectionDataset.split(split_ratio=0.8)` returns exactly two datasets: train (80%) and test (20%). If you need a validation set, split one of those subsets in a separate step.

### Can I merge two datasets together?

Yes. `DetectionDataset.merge([dataset_a, dataset_b])` combines multiple datasets into one. Useful for combining datasets from different sources. Classes are merged by name, so classes that share a name, even within one dataset, become one class.

### What augmentations are available?

Common augmentations such as flip, rotate, translate, scale, crop, color jitter, and Gaussian blur can be applied using an external library like Albumentations, as shown in the augmentation example above. Supervision does not provide an `sv.Augmenter` pipeline.

## Author

- [Piotr Skalski](https://github.com/SkalskiP) — Computer Vision Engineer, Roboflow
