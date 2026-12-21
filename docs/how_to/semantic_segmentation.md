---
comments: true
title: Load Semantic Segmentation
description: Load semantic segmentation results from Roboflow Inference, Ultralytics, Hugging Face Transformers or a raw class map into sv.Detections, handle the background class, read per-class confidence, split a class into separate patches, annotate the masks and keep memory low with compact masks.
authors:
  - name: Borda
    role: Open Source Engineer, Roboflow
    github: https://github.com/borda
date_modified: 2026-11-26
---

# Load Semantic Segmentation Results

A semantic segmentation model labels every pixel with a class, such as *road*, *building* or *sky*, and does not separate two people standing side by side. Models return this as one dense map of shape `(H, W)` that holds a class id per pixel.

supervision turns that map into [sv.Detections][supervision.detection.core.Detections] with **one detection per retained class present in the image by default**. Some loaders leave out the background class; see [Choose What Counts as Background](#choose-what-counts-as-background). Each detection has:

- a mask over every pixel of its class,
- the tight box around that mask,
- the class name in `detections.data["class_name"]`.

For a side-by-side comparison of several models on one image, see the [semantic segmentation cookbook](../notebooks/semantic-segmentation.ipynb).

## Load a Result

Open the image, then load the model's result.

<!--phmdoctest-skip-->

```python
import supervision as sv
from PIL import Image

pil_image = Image.open("<SOURCE_IMAGE_PATH>").convert("RGB")
image = sv.pillow_to_cv2(pil_image)
```

=== "Inference"

    A semantic model served by Roboflow Inference, such as an RF-DETR semantic model, returns the class map as a base64-encoded PNG together with the class names and a per-pixel confidence map. [from_inference][supervision.detection.core.Detections.from_inference] recognises the result and reads all three, the same call as for detection and instance segmentation models.

    ```python
    from inference import get_model

    model = get_model(model_id="rfdetr-sem-nano")

    detections = sv.Detections.from_inference(model.infer(pil_image)[0])
    ```

=== "Ultralytics"

    YOLO26 semantic segmentation models return the class map in `Results.semantic_mask`. [from_ultralytics][supervision.detection.core.Detections.from_ultralytics] gives one detection per class present, without confidence.

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26m-sem-ade20k.pt")

    detections = sv.Detections.from_ultralytics(model(pil_image)[0])
    ```

=== "Transformers"

    Post-process the logits into a class map at the image size, then pass it with the model's `id2label`. [from_transformers][supervision.detection.core.Detections.from_transformers] keeps every class, including class `0`.

    ```python
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    name = "nvidia/segformer-b2-finetuned-ade-512-512"
    processor = AutoImageProcessor.from_pretrained(name)
    model = SegformerForSemanticSegmentation.from_pretrained(name)

    inputs = processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    class_map = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[pil_image.size[::-1]]
    )[0]

    detections = sv.Detections.from_transformers(class_map, id2label=model.config.id2label)
    ```

=== "Class map"

    A raw map loads directly with [from_semantic_segmentation][supervision.detection.core.Detections.from_semantic_segmentation]. It takes an `(H, W)` integer array or tensor, or a base64-encoded PNG string without a data-URI prefix. Name the classes with `class_map`, a dict from class id to name; a class missing from it is named by its id.

    ```python
    import numpy as np

    label_map = np.load("<LABEL_MAP_NPY_PATH>")  # (H, W) integer class ids
    names = {0: "background", 1: "road", 2: "sky"}

    detections = sv.Detections.from_semantic_segmentation(label_map, class_map=names)
    ```

## Split a Class into Separate Patches

By default every pixel of a retained class shares one detection, even when the class shows up in several places. Three lakes become one `water` detection whose box spans the land between them and whose `area` adds the lakes together, so `len(detections)` counts classes, not lakes.

![Animation of a class map with three separate water patches: by default supervision returns one detection of 52 pixels with a single box spanning all three patches, and with split_components=True it returns three detections of 26, 12 and 14 pixels, each with a tight box](../assets/semantic-split-components.svg){ align=center width="760" }

Call [from_semantic_segmentation][supervision.detection.core.Detections.from_semantic_segmentation] directly with `split_components=True` to get one detection per 8-connected patch. Each patch keeps its class name and gets its own mask, tight box, area and, when a confidence map is present, mean `confidence`. Pixels that touch only at a corner belong to the same patch.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

label_map = np.array([[1, 1, 0, 1]], dtype=np.uint8)
names = {1: "water"}

merged = sv.Detections.from_semantic_segmentation(label_map, class_map=names)
patches = sv.Detections.from_semantic_segmentation(
    label_map, class_map=names, split_components=True
)
assert merged.area.tolist() == [3]
assert patches.area.tolist() == [2, 1]
```

The boxes hold inclusive pixel bounds: `x_max` and `y_max` are the last column and row of the mask, so the one-pixel patch above has the box `[3, 0, 3, 0]`. [crop_image][supervision.image.ops.crop_image] treats them as exclusive endpoints, so add `1` to both before cropping:

```python
scene = np.zeros((*label_map.shape, 3), dtype=np.uint8)
box = patches.xyxy[1]

assert box.tolist() == [3, 0, 3, 0]
assert sv.crop_image(scene, box).size == 0
assert sv.crop_image(scene, box + np.array([0, 0, 1, 1])).shape == (1, 1, 3)
```

Keep the default when you want per-class coverage, such as the share of the image that is sky. Split when each patch is a thing to count or measure, such as flooded areas or fields.

Two limits follow from how semantic maps work. Objects of the same class that touch stay one patch, because the model never separated them. And there is no minimum patch size, so a stray pixel of noise becomes its own detection. Drop small patches by filtering on `area`:

<!--phmdoctest-skip-->

```python
patches = patches[patches.area >= 2]
```

Each patch of a dense result holds its own full-image boolean mask, allocated before filtering. The masks alone take about 21 GiB for a 1500×1500 map with 10,000 patches. For fragmented maps, pass `compact_masks=True` together with `split_components=True`. See [Keep Memory Low with Compact Masks](#keep-memory-low-with-compact-masks).

## Choose What Counts as Background

[from_semantic_segmentation][supervision.detection.core.Detections.from_semantic_segmentation] leaves out class id `0` by default, because models served by Roboflow Inference use it for background. [from_inference][supervision.detection.core.Detections.from_inference] uses the same default.

The following examples use `label_map` and `names` from the **Class map** tab above.

<!--phmdoctest-share-names-->

```python
# keep every class, for a model whose id 0 is a real class such as `wall`
detections = sv.Detections.from_semantic_segmentation(
    label_map, class_map=names, background_id=None
)

# leave out another id instead, such as an "unlabeled" class
detections = sv.Detections.from_semantic_segmentation(
    label_map, class_map=names, background_id=255
)
```

`from_transformers` keeps every class, including id `0`. For multiclass models, `from_ultralytics` keeps IDs listed in `Results.names` and skips unnamed IDs. For single-class models, it keeps only foreground map value `1`, drops background value `0`, and reports foreground as detection class id `0`. Check each model's class-name mapping before comparing results rather than assuming a fixed offset between class ids.

## Read the Confidence

When the result carries a per-pixel `confidence_mask`, as an Inference result does, each detection's `confidence` is the mean of that map over its mask pixels, divided by 255. This covers the whole class by default and one patch with `split_components=True`. Without a confidence map, `confidence` is `None`.

Pass a map of your own as `confidence_mask` to override the one in the result: an 8-bit array with the same shape as the class map, or that map as a raw base64-encoded PNG string without a data-URI prefix. A file path raises `ValueError`. This standalone example builds a small class map of its own, with the default background filtering, and leaves your `label_map`, `names` and `detections` unchanged.

```python
import numpy as np
import supervision as sv

demo_label_map = np.array([[0, 1, 1], [2, 2, 1]], dtype=np.uint8)
demo_names = {0: "background", 1: "road", 2: "sky"}
demo_confidence_mask = np.full(demo_label_map.shape, 204, dtype=np.uint8)

confident_detections = sv.Detections.from_semantic_segmentation(
    demo_label_map, class_map=demo_names, confidence_mask=demo_confidence_mask
)
assert np.allclose(confident_detections.confidence, 204 / 255)

if confident_detections.confidence is not None:
    for class_name, confidence in zip(
        confident_detections["class_name"], confident_detections.confidence
    ):
        print(f"{class_name}: {confidence:.2f}")
```

## Annotate the Result

Each detection is an ordinary row of `sv.Detections`, so the usual annotators apply. A class often wraps around other classes, so put its label at the centre of mass of its mask rather than at a corner of its box.

<!--phmdoctest-skip-->

```python
mask_annotator = sv.MaskAnnotator(opacity=0.6)
label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER_OF_MASS)

annotated_image = mask_annotator.annotate(image.copy(), detections)
annotated_image = label_annotator.annotate(annotated_image, detections)
```

Annotators pick a colour from the class id. Two models that number the same classes differently give different colours, so pass `custom_color_lookup` with ids that agree across models to compare them.

`detections.area` gives the pixel count of each mask. That count covers the whole class by default and one patch with `split_components=True`.

<!--phmdoctest-skip-->

```python
coverage = detections.area / (image.shape[0] * image.shape[1])
```

### Paint the Raw Class Map

When you only need the colours, skip `Detections` and paint the `(H, W)` class map directly with [LabelMapAnnotator][supervision.annotators.label_map.LabelMapAnnotator].

- It builds no mask per class and uses only a few temporary arrays the size of the image, however many classes there are.
- It colours class `i` with palette colour `i`, as `MaskAnnotator` does.
- Class id `0` stays unpainted by default, so the scene shows through the background.

This example uses `label_map` from the **Class map** tab above, which must have the scene's height and width.

<!--phmdoctest-skip-->

```python
label_map_annotator = sv.LabelMapAnnotator(opacity=0.6)
annotated_image = label_map_annotator.annotate(image.copy(), label_map)
```

Pass `background_id=None` to paint every class, or another id to leave that one unpainted. Negative ids are ignore labels and are never painted. Labels and per-class numbers still need `Detections`.

## Keep Memory Low with Compact Masks

A dense mask array holds one `(H, W)` boolean frame per detection. On a large image with many classes or patches, pass `compact_masks=True` to get a [CompactMask][supervision.detection.shapes.compact_mask.CompactMask] built one detection at a time. It decodes to the same pixels as the dense array; see [Use Compact Masks](use_compact_masks.md). This example also uses `label_map` and `names` from the **Class map** tab above.

```python
detections = sv.Detections.from_semantic_segmentation(
    label_map, class_map=names, background_id=None, compact_masks=True
)
```

## Workflows Output

A Roboflow Workflows semantic segmentation step does not return a raw result. At the time of writing, its output is already `sv.Detections` with `mask` set to `None` and each class's mask stored as COCO RLE in `detections.data["rle_mask"]`, so it does not go through `from_semantic_segmentation`. Calling the Inference HTTP API directly returns the raw result described above.

## Related

- Guides: [Use Compact Masks](use_compact_masks.md), [Convert Between Masks, Boxes and Polygons](convert_geometry.md)
- Cookbook: [Semantic Segmentation](../notebooks/semantic-segmentation.ipynb)
- API reference: [Detections](../detection/core.md)
