---
comments: true
description: Load depth maps from Roboflow Inference, Ultralytics, Hugging Face Transformers or stereo datasets, colour them over images and video with sv.DepthAnnotator, convert disparity to metres and label objects with their distance.
authors:
  - name: Caio Viotti
    role: Roboflow
    github: https://github.com/cfviotti
date_modified: 2026-11-05
---

# Visualize Depth Maps

A depth map holds a distance for every pixel of an image: stereo disparity in pixels, metric depth in metres, or a monocular model's relative depth, larger meaning nearer. [sv.DepthMap][supervision.depth.core.DepthMap] holds it with what it measures, and [sv.DepthAnnotator][supervision.depth.annotators.DepthAnnotator] colours it over the image, near objects warm, leaving pixels without depth unpainted.

![Stereo disparity coloured with sv.DepthAnnotator](https://media.roboflow.com/supervision-annotator-examples/depth-annotator-example.png){ align=center width="800" }

## Load a Depth Map

Prepare the image, then load its depth map from a model or a file.

<!--phmdoctest-share-names-->

```python
import supervision as sv
from PIL import Image

# To use a file instead, open it with Image.open(...).convert("RGB").
image = sv.pillow_to_cv2(Image.new("RGB", (320, 240)))
```

=== "Inference"

    Depth models served by Roboflow Inference (Depth Anything, YOLO26 depth) return a map normalised per image, 1 for the nearest pixel and 0 for the farthest. It loads as `relative_inverse`: good for pictures, not for distances.

    ```python
    from inference import get_model

    model = get_model(model_id="depth-anything-v3/small")

    depth_map = sv.DepthMap.from_inference(model.infer(image)[0])
    ```

=== "Ultralytics"

    YOLO26 depth models predict metric depth in metres.

    ```python
    from ultralytics import YOLO

    model = YOLO("yolo26n-depth.pt")

    depth_map = sv.DepthMap.from_ultralytics(model(image)[0])
    ```

=== "Transformers"

    The pipeline does not say what its model predicts, so name the kind.

    ```python
    from transformers import pipeline

    estimator = pipeline(
        "depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf"
    )
    result = estimator(sv.cv2_to_pillow(image))

    depth_map = sv.DepthMap.from_transformers(result, kind="relative_inverse")
    ```

=== "Stereo"

    A stereo matcher's disparity, or any other float array, loads with the kind of value it holds.

    ```python
    import numpy as np

    disparity = np.load("<DISPARITY_NPY_PATH>")  # float32 pixels, left view

    depth_map = sv.DepthMap(
        disparity,
        kind="disparity_px",
        camera=sv.DepthCamera(fx_px=1050.0, baseline_m=0.12),
    )
    ```

    The camera is optional: with the rig's focal length and baseline, a stereo matcher's disparity gives metric depth too.

    Dataset files load directly: `sv.DepthMap.from_png16(path, scale=256, kind="disparity_px")` for KITTI and `sv.DepthMap.from_pfm(path)` for Middlebury and SceneFlow.

`NaN`, infinities and values at or below 0 (below 0 for relative maps) are pixels without depth; `depth_map.valid_mask` marks the rest.

For `"relative_inverse"`, larger values are nearer and 0 is the farthest valid value, so set pixels without depth to `NaN`. Invert a relative map that grows with distance, such as raw Depth Anything V3 output, before wrapping it (`from_inference` maps need no inverting); negating it instead would leave every pixel negative, and so without depth:

<!--phmdoctest-share-names-->

```python
import numpy as np

# float32, grows with distance, e.g. loaded with np.load
relative_depth = np.array([[1, 2, 0], [2, 3, 4]], dtype=np.float32)
relative_depth[relative_depth <= 0] = np.nan  # pixels without depth
depth_map = sv.DepthMap(1 / relative_depth, kind="relative_inverse")
```

## Colour a Depth Map

<!--phmdoctest-share-names-->

```python
depth_annotator = sv.DepthAnnotator(opacity=0.65)
annotated_image = depth_annotator.annotate(image.copy(), depth_map)
```

- `colormap="turbo"` separates the most depth steps; `"viridis"` and `"cividis"` keep their order in grayscale and for colour-blind readers.
- `scale="inverse"` (default) colours a disparity or relative map as it is and a metric map as inverse depth, which gives near detail most of the colours; `scale="metric"` colours metres and needs a metric map or a stereo camera.
- `display_range="auto"` uses the map's 2nd to 98th percentile; a `(low, high)` tuple fixes the range in the map's own unit, whatever the scale, such as `(1.0, 10.0)` metres for a metric map (a disparity range is in pixels of that map, so it changes meaning if you `resize` the map), and `sv.DepthClipRange` holds one range across a video.

To show the depth alone, annotate a blank canvas instead of the image. To paint the pixels without depth in one colour:

```python
import numpy as np

height, width = annotated_image.shape[:2]
# resample the validity mask itself: resizing a disparity map also rescales its values
mask = np.where(depth_map.valid_mask, 1.0, np.nan).astype(np.float32)
holes = ~sv.DepthMap(mask, kind="relative_inverse").resize((width, height)).valid_mask
annotated_image[holes] = sv.Color.BLACK.as_bgr()
```

## Colour a Video with One Range

Colouring each frame with its own range makes a still wall change colour whenever something enters the frame. Compute one range for the whole clip in a first pass, then colour every frame with it:

<!--phmdoctest-skip-->

```python
import numpy as np
import supervision as sv


def estimate_depth(
    frame: np.ndarray,
) -> sv.DepthMap: ...  # return your depth model's map for this frame


source = "<SOURCE_VIDEO_PATH>"
clip_range = sv.DepthClipRange.from_depth_maps(
    estimate_depth(frame) for frame in sv.get_video_frames_generator(source)
)

depth_annotator = sv.DepthAnnotator(display_range=clip_range, opacity=0.65)

with sv.VideoSink("<TARGET_VIDEO_PATH>", sv.VideoInfo.from_video_path(source)) as sink:
    for frame in sv.get_video_frames_generator(source):
        depth_map = estimate_depth(frame)
        sink.write_frame(depth_annotator.annotate(frame, depth_map))
```

The first pass reads one map at a time, so memory stays bounded however long the clip is, at the cost of estimating depth twice per frame.

- For a short clip, keep the maps in a list, pass it to `DepthClipRange.from_depth_maps` and colour the frames from it to avoid the second inference pass.
- A locked range keeps the colour scale fixed: colours stay put only where the depth values are steady, as in ground truth or calibrated stereo, and a model's own frame-to-frame wobble becomes more visible.

## Label Objects with Their Distance

On a calibrated stereo map, [measure_detections][supervision.depth.core.DepthMap.measure_detections] stores the median depth inside each mask in `detections.data["depth_m"]`. Without masks it uses the oriented box when `data[ORIENTED_BOX_COORDINATES]` is present and the axis-aligned box otherwise. Oriented boxes can store four ordered coordinate pairs as `(N, 4, 2)` or flat `(N, 8)`. The method truncates the corner coordinates to integer pixels and samples the filled polygon, including its rasterized boundary.

This example uses the same stereo map to colour the image and measure the objects. For your own data, use the left camera image, its disparity map and detections from that image. Pass the image size as `resolution_wh` so measurements line up with the overlay even when the map has a different resolution.

```python
import numpy as np
import supervision as sv

stereo_image = np.zeros((240, 320, 3), dtype=np.uint8)
disparity = np.full((120, 160), 12, dtype=np.float32)
disparity[:, :80] = 24
stereo_map = sv.DepthMap(
    disparity,
    kind="disparity_px",
    camera=sv.DepthCamera(fx_px=1050.0, baseline_m=0.12),
)

detections = sv.Detections(
    xyxy=np.array([[20, 60, 120, 180], [180, 60, 280, 180]]),
    class_id=np.array([0, 0]),
    data={"class_name": np.array(["car", "car"])},
)
height, width = stereo_image.shape[:2]
detections = stereo_map.measure_detections(detections, resolution_wh=(width, height))

labels = [
    f"{name} {depth:.1f} m" if np.isfinite(depth) else f"{name} no depth"
    for name, depth in zip(detections.data["class_name"], detections.data["depth_m"])
]
depth_annotator = sv.DepthAnnotator(opacity=0.65)
annotated_image = depth_annotator.annotate(stereo_image.copy(), stereo_map)
annotated_image = sv.LabelAnnotator().annotate(annotated_image, detections, labels)
```

An object whose region holds no depth gets `NaN`, so the labels above check `np.isfinite` instead of printing `nan m`.

`measure_detections` names its column after what the map can give:

| Map                                   | Column in `detections.data`              |
| ------------------------------------- | ---------------------------------------- |
| `depth_m`, or disparity with a camera | `"depth_m"`                              |
| Disparity without a camera            | `"disparity_px"`, the map's own kind     |
| Relative, which has no metres         | `"relative_inverse"`, the map's own kind |

A relative column is useful to sort objects from near to far within one image, not to compare images. A column of the same name already in `detections.data` is replaced.

For one pixel, `depth_map.value_at(x, y)` returns the value in the map's own unit, not in metres unless the map is `depth_m`: pixels for a disparity map, so call `depth_map.to_depth().value_at(x, y)` for metres, and `None` where there is no depth.

## Visualize Normal and Gradient Maps

Normal maps hold an x, y and z component at every pixel. `sv.NormalMapAnnotator` normalizes each vector and maps its components to red, green and blue. Zero vectors and vectors with a nonfinite component are left unpainted:

```python
import numpy as np

# float32 array shaped (H, W, 3)
normal_map = np.array([[[0, 0, 1], [1, 0, 1]]], dtype=np.float32)
annotated_image = sv.NormalMapAnnotator(opacity=0.7).annotate(image.copy(), normal_map)
```

![Normals coloured with sv.NormalMapAnnotator](../assets/depth/normal-map-annotator-example.jpg){ align=center width="800" }

Gradient maps may hold a scalar magnitude shaped `(H, W)` or x and y derivative components shaped `(H, W, 2)`. Scalar magnitudes must be nonnegative: a finite negative value raises `ValueError`. The component form is visualized by its Euclidean magnitude. By default, the colormap spans the valid values' 2nd to 98th percentile; set a fixed range to compare frames on the same scale:

```python
import numpy as np

# magnitude or two components
gradient_map = np.array([[0, 5], [10, 25]], dtype=np.float32)
annotated_image = sv.GradientMapAnnotator(
    colormap="turbo", display_range=(0.0, 25.0), opacity=0.7
).annotate(image.copy(), gradient_map)
```

![Depth gradients coloured with sv.GradientMapAnnotator](../assets/depth/gradient-map-annotator-example.jpg){ align=center width="800" }

To derive normals and gradients from a depth map and try both annotators end to end, see the [depth maps cookbook](../notebooks/depth-maps.ipynb).

**Scenes both annotators handle:**

- 3-channel `uint8` NumPy BGR scenes and `RGB` or `RGBA` Pillow images.
- They draw in place, and stretch a map over the whole scene when their dimensions differ.
- A grayscale scene raises `ValueError`; convert a Pillow one with `.convert("RGB")` first.

`sv.DepthAnnotator` has the same scene requirement.

**Values that stay transparent**, even with a fixed range:

- Nonfinite values.
- A two-component pixel whose Euclidean magnitude overflows `float64` (above about `1.8e308`).

**How `sv.GradientMapAnnotator` treats its range:**

| Case                                                                                               | Result                                                |
| -------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| Values outside the range                                                                           | Clamped to the range's ends, except with equal bounds |
| A `(low, high)` tuple with `low == high`, or `"auto"` on a map whose valid values are all the same | Every valid pixel gets the colormap's low-end colour  |
| `"auto"`, 2nd and 98th percentiles coincide on a non-constant map (mostly flat with a few edges)   | Spans the valid minimum to maximum instead            |

## Related

- Guides: [Draw Key Point Skeletons](key_points.md), [Classify Images](classify_images.md)
- Cookbook: [Depth Maps](../notebooks/depth-maps.ipynb)
- API reference: [Depth core](../depth/core.md), [Depth annotators](../depth/annotators.md)

## Attribution

Image: frame 96 of sequence 0021 of the Spring dataset (Mehl et al., CVPR 2023, [doi:10.18419/darus-3376](https://doi.org/10.18419/darus-3376)) and the Spring open movie by Blender Foundation, both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); downscaled, with an OpenCV StereoSGBM disparity layer coloured by `sv.DepthAnnotator`.
