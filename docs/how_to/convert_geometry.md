---
comments: true
title: Convert Between Masks, Boxes and Polygons
description: Convert between boxes, polygons, masks and run-length encoding with sv.xyxy_to_polygons, sv.polygon_to_mask, sv.mask_to_polygons, sv.mask_to_rle and sv.rle_to_mask, then simplify and filter the polygons.
date_modified: 2026-12-18
---

# Convert Between Masks, Boxes and Polygons

An object can be described as a box, a polygon, a pixel mask or a run-length encoding, and each model, dataset format and annotator expects its own. `supervision` converts between them with plain NumPy functions, so you can move a result from one form to another without building a `Detections` first. Each function takes NumPy arrays or plain lists of them, and none of them needs a model or a network. Most return arrays, but `mask_to_polygons` returns a list of polygons and `mask_to_rle` returns a list of counts, or a string with `compressed=True`.

| From                | To                           | Function                                                                        |
| ------------------- | ---------------------------- | ------------------------------------------------------------------------------- |
| boxes `(N, 4)`      | polygons `(N, 4, 2)`         | [sv.xyxy_to_polygons][supervision.detection.shapes.converters.xyxy_to_polygons] |
| boxes `(N, 4)`      | masks `(N, H, W)`            | [sv.xyxy_to_mask][supervision.detection.shapes.converters.xyxy_to_mask]         |
| polygon `(M, 2)`    | box `(4,)`                   | [sv.polygon_to_xyxy][supervision.detection.shapes.converters.polygon_to_xyxy]   |
| polygon `(M, 2)`    | mask `(H, W)`                | [sv.polygon_to_mask][supervision.detection.shapes.converters.polygon_to_mask]   |
| mask `(H, W)`       | polygons, a list of `(M, 2)` | [sv.mask_to_polygons][supervision.detection.shapes.converters.mask_to_polygons] |
| mask `(H, W)`       | run-length encoding          | [sv.mask_to_rle][supervision.detection.shapes.converters.mask_to_rle]           |
| run-length encoding | mask `(H, W)`                | [sv.rle_to_mask][supervision.detection.shapes.converters.rle_to_mask]           |

A resolution is always `(width, height)`, while a mask has shape `(height, width)`. Coordinates are pixels, `x` to the right and `y` down.

## Go from a Box to a Polygon and a Mask

Start with one box, turn it into a polygon, rasterize the polygon, and read the outline back from the mask.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

boxes = np.array([[2, 3, 7, 6]])

polygon = sv.xyxy_to_polygons(boxes)[0]
print(polygon.tolist())
```

```
[[2, 3], [7, 3], [7, 6], [2, 6]]
```

`xyxy_to_polygons` returns the four corners of each box clockwise on screen, starting at the top left. `polygon_to_mask` fills a polygon into a `uint8` mask of the resolution you give, with `1` inside and `0` outside. Pixels on the boundary count as inside, so the box `(2, 3, 7, 6)` fills 6 columns and 4 rows.

<!--phmdoctest-share-names-->

```python
mask = sv.polygon_to_mask(polygon, resolution_wh=(10, 8))

print(mask.dtype, mask.shape, int(mask.sum()))
print(mask)
```

```
uint8 (8, 10) 24
[[0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0]
 [0 0 0 0 0 0 0 0 0 0]
 [0 0 1 1 1 1 1 1 0 0]
 [0 0 1 1 1 1 1 1 0 0]
 [0 0 1 1 1 1 1 1 0 0]
 [0 0 1 1 1 1 1 1 0 0]
 [0 0 0 0 0 0 0 0 0 0]]
```

`mask_to_polygons` expects a boolean mask and returns one `(M, 2)` `int32` array per outline. Convert with `.astype(bool)` first to match its type. Polygons that end up with fewer than three points are dropped.

```python
polygons = sv.mask_to_polygons(mask.astype(bool))

print(len(polygons), polygons[0].tolist())
print(sv.polygon_to_xyxy(polygons[0]).tolist())
```

```
1 [[2, 3], [2, 6], [7, 6], [7, 3]]
[2, 3, 7, 6]
```

The round trip returns the box you started with. The outline comes back counter-clockwise on screen, so do not rely on the corner order. To get a mask straight from boxes, call `sv.xyxy_to_mask(boxes, resolution_wh)`, which returns an `(N, H, W)` boolean array. It treats `x_max` and `y_max` as part of the box by default, as above. Pass `coordinate_convention="exclusive"` for half-open boxes whose integer, in-image pixel count matches the box area.

```python
inclusive = sv.xyxy_to_mask(boxes, resolution_wh=(10, 8))
exclusive = sv.xyxy_to_mask(boxes, (10, 8), coordinate_convention="exclusive")

print(inclusive.shape, int(inclusive.sum()), int(exclusive.sum()))
```

```
(1, 8, 10) 24 15
```

## Change the Box Format

Models write boxes in different layouts. `sv.xcycwh_to_xyxy` converts `(center_x, center_y, width, height)` to `(x_min, y_min, x_max, y_max)`, and `sv.xyxy_to_xcycarh` converts back to `(center_x, center_y, aspect_ratio, height)`, the layout trackers use, where the aspect ratio is `width / height`. `sv.denormalize_boxes` scales boxes with coordinates from 0 to 1 to pixels for a `(width, height)` resolution.

```python
print(sv.xcycwh_to_xyxy(np.array([[4.5, 4.5, 5, 3]])).tolist())
print(sv.xyxy_to_xcycarh(boxes).round(3).tolist())
print(sv.denormalize_boxes(np.array([[0.1, 0.25, 0.5, 0.75]]), (200, 100)).tolist())
```

```
[[2.0, 3.0, 7.0, 6.0]]
[[4.5, 4.5, 1.667, 3.0]]
[[20.0, 25.0, 100.0, 75.0]]
```

[sv.move_boxes][supervision.detection.shapes.boxes.move_boxes] shifts boxes by `[dx, dy]`, for example to put a box found in a crop back into the full image, and [sv.scale_boxes][supervision.detection.shapes.boxes.scale_boxes] grows or shrinks each box around its center by a factor.

```python
print(sv.move_boxes(boxes, np.array([10, 20])).tolist())
print(sv.scale_boxes(boxes, 2.0).tolist())
```

```
[[12, 23, 17, 26]]
[[-0.5, 1.5, 9.5, 7.5]]
```

## Simplify and Filter Polygons

A polygon traced from a mask has a point for every bend of the pixel edge. [sv.approximate_polygon][supervision.detection.shapes.polygons.approximate_polygon] removes about the share of points you ask for, with the Ramer-Douglas-Peucker algorithm. [sv.filter_polygons_by_area][supervision.detection.shapes.polygons.filter_polygons_by_area] drops polygons outside a minimum and maximum area.

```python
yy, xx = np.mgrid[:60, :60]
circle = (xx - 30) ** 2 + (yy - 30) ** 2 <= 20**2

outline = sv.mask_to_polygons(circle)[0]
simple = sv.approximate_polygon(outline, percentage=0.75)
print(len(outline), len(simple))

redrawn = sv.polygon_to_mask(simple, resolution_wh=(60, 60)).astype(bool)
print(int(circle.sum()), int(redrawn.sum()), int((circle & redrawn).sum()))
```

```
68 12
1257 1241 1233
```

The 12-point polygon redraws 1241 pixels, 1233 of which lie inside the circle's 1257 pixels, so it differs from the original by 24 pixels in one direction or the other. Use it to shrink a label file or a JSON payload when a small loss of detail is acceptable.

A mask can hold several separate regions. [sv.contains_multiple_segments][supervision.detection.shapes.masks.contains_multiple_segments] tells you whether it does, and `mask_to_polygons` then returns one polygon per outline. Separate regions usually give separate outlines, but not always: two squares that touch only at a corner are two segments with `connectivity=4` yet trace as one outline. [sv.merge_multi_segment][supervision.detection.shapes.polygons.merge_multi_segment] joins them into one polygon, which formats such as YOLO segmentation need, and `filter_polygons_by_area` removes specks.

<!--phmdoctest-share-names-->

```python
two_blobs = np.zeros((10, 12), dtype=bool)
two_blobs[1:4, 1:4] = True
two_blobs[6:9, 7:11] = True

print(sv.contains_multiple_segments(two_blobs))

segments = sv.mask_to_polygons(two_blobs)
print(len(segments), sv.merge_multi_segment(segments).shape)
print(len(sv.filter_polygons_by_area(segments, min_area=5)))
```

```
True
2 (10, 2)
1
```

`contains_multiple_segments` joins pixels that share an edge (`connectivity=4`); pass `connectivity=8` to join pixels that touch at a corner. The area is the polygon's own area, so the 3 by 3 block, whose outline spans 2 by 2 units, counts as 4 and the second block as 6. Only the second one passes `min_area=5`.

## Encode a Mask as Run-Length Encoding

COCO stores a mask as run-length encoding (RLE): the lengths of alternating runs of background and foreground pixels, counted down each column and left to right across columns. [sv.mask_to_rle][supervision.detection.shapes.converters.mask_to_rle] returns that list of counts, or the compressed text form with `compressed=True`. [sv.rle_to_mask][supervision.detection.shapes.converters.rle_to_mask] reads either form back and needs the resolution as `(width, height)`. [sv.is_compressed_rle][supervision.detection.shapes.converters.is_compressed_rle] tells the two forms apart.

```python
counts = sv.mask_to_rle(two_blobs)
compressed = sv.mask_to_rle(two_blobs, compressed=True)

print(counts, sv.is_compressed_rle(counts))
print(repr(compressed), sv.is_compressed_rle(compressed))

for rle in (counts, compressed):
    print(np.array_equal(sv.rle_to_mask(rle, resolution_wh=(12, 10)), two_blobs))
```

```
[11, 3, 7, 3, 7, 3, 42, 3, 7, 3, 7, 3, 7, 3, 11] False
';37000S10mN000004' True
True
True
```

The result is the `counts` value of a COCO RLE, not the whole object. A COCO annotation also carries `size` as `[height, width]`. For many large masks, [CompactMask](use_compact_masks.md) stores them in this encoded form and keeps them out of dense memory.

## Frequently Asked Questions

### Why convert a `uint8` mask to bool before `mask_to_polygons`?

`mask_to_polygons` is typed for boolean masks, while `polygon_to_mask` returns `uint8`. Call `mask.astype(bool)` between them so the input matches the documented type.

### Why do I get several polygons for one object?

The mask has separate regions, or a hole. `mask_to_polygons` returns an outline for each one, with a hole as its own polygon. The two causes need different checks: `sv.contains_multiple_segments` is true only for disconnected foreground regions and is false for a connected ring, while `sv.contains_holes` detects the hole. Join the regions with `sv.merge_multi_segment`, or drop the small ones with `sv.filter_polygons_by_area`.

### Why is the mask larger than the box area?

`polygon_to_mask` and `sv.xyxy_to_mask` include the pixels on the boundary, so the mask covers a row and a column more than the box area counts (24 against 15 pixels in the example above). Pass `coordinate_convention="exclusive"` to `xyxy_to_mask` for a mask whose pixel count equals the box area, for boxes with integer coordinates that lie inside the image. Fractional coordinates are truncated and boxes are clipped to the image, so their pixel count can differ from the continuous area.

### Which order does the run-length encoding use?

Column by column, as COCO does, not row by row as NumPy does by default. Decode counts written in a different order and you get a transposed or scrambled mask. Both functions follow the COCO order used by `pycocotools`.

## Related

- API reference: [Converters](../detection/utils/converters.md), [Masks](../detection/utils/masks.md), [Polygons](../detection/utils/polygons.md), [Boxes](../detection/utils/boxes.md)
