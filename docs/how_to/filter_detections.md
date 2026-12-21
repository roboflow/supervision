---
comments: true
description: Filter and query detection results by class, confidence, or spatial overlap using supervision's Detections API — clean predictions in one line.
authors:
  - name: Piotr Skalski
    role: Computer Vision Engineer, Roboflow
    github: https://github.com/SkalskiP
date_modified: 2026-12-21
---

# Filter Detections

The advanced filtering capabilities of the `Detections` class offer users a versatile and efficient way to narrow down and refine object detections. This section outlines these filtering methods, each with a concise code example:

- a specific class or a set of classes;
- confidence;
- object area, bounding box area and relative area;
- box dimensions;
- designated zones.

### by specific class

Allows you to select detections that belong only to one selected class.

=== "After"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.class_id == 0]
    ```

    <div class="result" markdown>

    ![by-specific-class](https://media.roboflow.com/open-source/supervision/supervision-detection-by-specific-class.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.class_id == 0]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by set of classes

Allows you to select detections that belong only to selected set of classes.

=== "After"

    ```python
    import numpy as np
    import supervision as sv

    selected_classes = [0, 2, 3]
    detections = sv.Detections(...)
    detections = detections[np.isin(detections.class_id, selected_classes)]
    ```

    <div class="result" markdown>

    ![by-set-of-classes](https://media.roboflow.com/open-source/supervision/supervision-detection-by-set-of-classes.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import numpy as np
    import supervision as sv

    class_id = [0, 2, 3]
    detections = sv.Detections(...)
    detections = detections[np.isin(detections.class_id, class_id)]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by confidence

Allows you to select detections with specific confidence value, for example higher than selected threshold.

=== "After"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.confidence > 0.5]
    ```

    <div class="result" markdown>

    ![by-set-of-classes](https://media.roboflow.com/open-source/supervision/supervision-detection-by-confidence.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.confidence > 0.5]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by area

Allows you to select detections based on their size. We define the area as the number of pixels occupied by the detection in the image. In the example below, we have sifted out the detections that are too small.

=== "After"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.area > 1000]
    ```

    <div class="result" markdown>

    ![by-area](https://media.roboflow.com/open-source/supervision/supervision-detection-by-area.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    detections = detections[detections.area > 1000]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by relative area

Allows you to select detections based on their size in relation to the size of whole image. Sometimes the concept of detection size changes depending on the image. A detection occupying 10000 square px can be large on a 1280x720 image but small on a 3840x2160 image.

In such cases, we can filter out detections based on the percentage of the image area occupied by them. In the example below, we remove too large detections.

=== "After"

    ```python
    import supervision as sv

    image = ...
    height, width, channels = image.shape
    image_area = height * width

    detections = sv.Detections(...)
    detections = detections[(detections.area / image_area) < 0.8]
    ```

    <div class="result" markdown>

    ![by-relative-area](https://media.roboflow.com/open-source/supervision/supervision-detection-by-relative-area.png?updatedAt=1683207183434){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    image = ...
    height, width, channels = image.shape
    image_area = height * width

    detections = sv.Detections(...)
    detections = detections[(detections.area / image_area) < 0.8]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by box dimensions

Allows you to select detections based on their dimensions. The size of the bounding box, as well as its coordinates, can be criteria for rejecting detection. Implementing such filtering requires a bit of custom code but is relatively simple and fast.

=== "After"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    w = detections.xyxy[:, 2] - detections.xyxy[:, 0]
    h = detections.xyxy[:, 3] - detections.xyxy[:, 1]
    detections = detections[(w > 200) & (h > 200)]
    ```

    <div class="result" markdown>

    ![by-box-dimensions](https://media.roboflow.com/open-source/supervision/supervision-detection-by-box-dimensions.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    detections = sv.Detections(...)
    w = detections.xyxy[:, 2] - detections.xyxy[:, 0]
    h = detections.xyxy[:, 3] - detections.xyxy[:, 1]
    detections = detections[(w > 200) & (h > 200)]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by `PolygonZone`

Allows you to use `Detections` in combination with `PolygonZone` to weed out bounding boxes that are in and out of the zone. In the example below you can see how to filter out all detections located in the lower part of the image.

=== "After"

    ```python
    import supervision as sv

    zone = sv.PolygonZone(...)
    detections = sv.Detections(...)
    mask = zone.trigger(detections=detections)
    detections = detections[mask]
    ```

    <div class="result" markdown>

    ![by-polygon-zone](https://media.roboflow.com/open-source/supervision/supervision-detection-by-polygon-zone.png?updatedAt=1683211380445){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    zone = sv.PolygonZone(...)
    detections = sv.Detections(...)
    mask = zone.trigger(detections=detections)
    detections = detections[mask]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

### by mixed conditions

`Detections`' greatest strength, however, is that you can build arbitrarily complex logical conditions by simply combining separate conditions using `&` or `|`.

=== "After"

    ```python
    import supervision as sv

    zone = sv.PolygonZone(...)
    detections = sv.Detections(...)
    mask = zone.trigger(detections=detections)
    detections = detections[(detections.confidence > 0.7) & mask]
    ```

    <div class="result" markdown>

    ![by-mixed-conditions](https://media.roboflow.com/open-source/supervision/supervision-detection-by-mixed-conditions.png){ align=center width="800" }

    </div>

=== "Before"

    ```python
    import supervision as sv

    zone = sv.PolygonZone(...)
    detections = sv.Detections(...)
    mask = zone.trigger(detections=detections)
    detections = detections[mask]
    ```

    <div class="result" markdown>

    ![original](https://media.roboflow.com/open-source/supervision/supervision-detection-original.png){ align=center width="800" }

    </div>

## Filter in Code

A reviewer opens the detections from a busy hall and finds 15 people in one crop, some of them half-cut at the edge or scored 0.4. The reviewer wants only the confident, fully visible ones. Each filter above is one case of the same operation, and the story below is about that operation rather than any single filter. The scenario is an illustration; the picture is a real run.

![Two crops of the same detections: all 15 people with confidence labels, and the 7 left after keeping confidence above 0.8 and box area above 6000](../assets/learn/filter_detections-1.webp){ align=center width="900" }

*A real run: DETR ResNet-50 person detections (score above 0.3) on a crop of the `people-walking.jpg` sample asset, filtered with `(detections.confidence > 0.8) & (detections.box_area > 6000)`.*

### One mask, every field

A comparison on a `Detections` property gives one `True` or `False` per detection. **Build a boolean array with one entry per detection, then index `Detections` with it.** Indexing keeps the `True` rows of every field at once, including `data` entries such as `class_name`, so fields never fall out of step. Every property a `Detections` object exposes (class, confidence, area, box width, a zone trigger) becomes a filter the same way.

### Two conditions at once

The reviewer wants high confidence and a large box. **Combine masks with `&`, `|` and `~`, and put each comparison in parentheses**, because `&` binds tighter than `>` and `==`.

Write `(x > 0) & (y > 0)`, never `x > 0 & y > 0`. The second form parses as a chained comparison: it raises `ValueError` on arrays of several detections and silently returns a wrong one-element result for a single detection.

!!! warning

    Optional fields can be `None`. `detections.class_id == 0` is then a single `False`, not an array, and indexing with it selects the first detection with a deprecation warning, so check `detections.class_id is not None` first.

The code runs on three hand-made detections, so every number can be checked without a model:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

xyxy = np.array([[10, 10, 60, 50], [70, 20, 90, 40], [100, 30, 220, 130]], dtype=float)
detections = sv.Detections(
    xyxy,
    confidence=np.array([0.9, 0.4, 0.8]),
    class_id=np.array([0, 2, 0]),
    data={"class_name": np.array(["car", "bus", "car"])},
)
sure = detections[(detections.class_id == 0) & (detections.confidence > 0.85)]
print(sure.confidence, sure["class_name"], detections[detections.area > 1000].area)
print(detections[detections.class_id == 9].is_empty())
```

```
[0.9] ['car'] [ 2000. 12000.]
True
```

### Box width and area

A filter on box width needs no helper: widen the coordinates and compare the difference. Narrow integer types such as `int8` would overflow in the subtraction without the widening. To filter by the share of the image a box covers, divide `detections.box_area` by the image area.

<!--phmdoctest-share-names-->

```python
xyxy = detections.xyxy.astype(float)
wide = detections[(xyxy[:, 2] - xyxy[:, 0]) > 30]
image_area = 240 * 320  # height * width of the frame
small = detections[detections.box_area / image_area < 0.1]
assert len(wide) == 2 and len(small) == 2
```

`detections.area` is not the box area when masks or oriented boxes are present. It uses the first of these that exists:

1. masks;
2. oriented boxes;
3. the axis-aligned box.

### Nothing matched

A threshold that is too strict leaves nothing, and the reviewer's loop must not crash. **Empty is a result, not an error**: a filter that matches nothing returns an empty `Detections`, and `is_empty()` tells you whether it holds any detection.

### Positions and keys

An integer, a slice or a list of integers returns a `Detections` object that keeps every field.

| Index                                              | Returns                                                                                                         |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| An integer                                         | A `Detections` with one detection, not a bare row; on an empty `Detections`, an empty object instead of raising |
| A slice or a list of integers                      | A `Detections` object that keeps every field                                                                    |
| `detections["class_name"]`, a key read from `data` | The stored value, usually an array, or `None` for a key that is not in `data`. It is a read, not a filter       |

A Python `True` or `False` scalar as a row index is deprecated; use an integer.

### Overlaps and zones are other tools

`detections.with_nms(threshold=0.5)` drops duplicate boxes and `detections.with_nmm(threshold=0.5)` merges them; to choose between NMS, NMM and fusing the outputs of several models, see [Fuse Detections from Several Models](fuse_detections.md). To keep detections inside a region, build a `sv.PolygonZone`, as in the sections above, and index with the array its `trigger` method returns; see [Count Objects in a Zone](count_in_zone.md).

### What to keep

Each trap comes with the shortest fix that works today.

| Trap                                                                                                                 | Quick fix                                                       |
| -------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `x > 0 & y > 0` is wrong, since `&` binds first: `ValueError` for several detections, a silent wrong answer for one. | Write `(x > 0) & (y > 0)`.                                      |
| A Python `True` or `False` as a row index is deprecated.                                                             | Use an integer, or a boolean array from a comparison.           |
| A missing `data` key returns `None`, not an error.                                                                   | Test first: `"class_name" in detections.data`.                  |
| `detections.area` is not the box area when masks are present.                                                        | Use `detections.box_area` for the box.                          |
| An optional field such as `class_id` can be `None`, so the comparison is a scalar.                                   | Check `detections.class_id is not None` before filtering on it. |
| A filter that matches nothing leaves an empty `Detections`.                                                          | Branch on `detections.is_empty()` before indexing a row.        |

### Related

- Sibling guides: [Choose the Right Annotator](choose_annotators.md), [Fuse Detections from Several Models](fuse_detections.md) and [Count Objects in a Zone](count_in_zone.md)
- API reference: [sv.Detections][supervision.detection.core.Detections]

## Frequently Asked Questions

### How do I filter detections by class in supervision?

Use NumPy-style boolean indexing: `detections[detections.class_id == 0]` for class 0. Combine with `&` or `|` for multiple conditions.

### How do I filter by confidence threshold?

`detections[detections.confidence > 0.5]` returns only detections above the threshold. Chain with class filters for precise results.

### How do I filter by bounding box area?

`detections[detections.area > 1000]` filters by pixel area. If masks are present, `detections.area` uses mask area; otherwise, if oriented-box coordinates are present, it uses oriented polygon area; all remaining detections use bounding box area from `xyxy`. Use `detections.box_area` when you specifically need axis-aligned bounding box area.

### Can I filter by box aspect ratio or dimensions?

Yes. Use `detections.box_aspect_ratio` for aspect ratio filtering. If you need explicit box dimensions, widen the coordinates first, so narrow integer types cannot overflow: `xyxy = detections.xyxy.astype(float)`, then `width = xyxy[:, 2] - xyxy[:, 0]` and `height = xyxy[:, 3] - xyxy[:, 1]`.

### How do I remove duplicate detections (NMS) from my results?

Use `detections.with_nms(threshold=0.5)`. It compares masks when the detections have them, otherwise oriented boxes, otherwise the `xyxy` boxes; pass `overlap_on="box"` to skip the masks. To combine the detections of several models instead of discarding duplicates, see [Fuse Detections from Several Models](fuse_detections.md).

## Author

- [Piotr Skalski](https://github.com/SkalskiP) — Computer Vision Engineer, Roboflow
