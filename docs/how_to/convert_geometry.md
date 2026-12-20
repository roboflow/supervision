---
comments: true
title: Convert Between Masks, Boxes and Polygons
description: Principles for converting between boxes, polygons, masks and run-length encoding with sv.xyxy_to_polygons, sv.polygon_to_mask, sv.mask_to_polygons, sv.mask_to_rle and sv.rle_to_mask, then simplifying and filtering the polygons.
date_modified: 2026-12-20
---

# Convert Between Masks, Boxes and Polygons

## Why it matters

An object can be described as a box, a polygon, a pixel mask or a run-length encoding, and each model, dataset format and annotator expects its own. A detector gives boxes, a segmentation model gives masks, a label file stores polygons, and COCO stores run-length encodings. Moving an object between these forms is routine, and each hop is a place where a coordinate convention, a dtype or a corner order can quietly change.

`supervision` converts with plain NumPy functions, so you can move a result from one form to another without building a `Detections` first. None of them needs a model or a network. The forms differ in what they keep: a box keeps four numbers and loses the shape, a polygon keeps the outline, a mask keeps every pixel including holes, and run-length encoding keeps the same pixels in compact form.

## Core principles

**Each function takes NumPy arrays or plain lists of them.** Most return arrays, but `mask_to_polygons` returns a list of polygons and `mask_to_rle` returns a list of counts, or a string with `compressed=True`.

| From                | To                           | Function                                                                        |
| ------------------- | ---------------------------- | ------------------------------------------------------------------------------- |
| boxes `(N, 4)`      | polygons `(N, 4, 2)`         | [sv.xyxy_to_polygons][supervision.detection.shapes.converters.xyxy_to_polygons] |
| boxes `(N, 4)`      | masks `(N, H, W)`            | [sv.xyxy_to_mask][supervision.detection.shapes.converters.xyxy_to_mask]         |
| polygon `(M, 2)`    | box `(4,)`                   | [sv.polygon_to_xyxy][supervision.detection.shapes.converters.polygon_to_xyxy]   |
| polygon `(M, 2)`    | mask `(H, W)`                | [sv.polygon_to_mask][supervision.detection.shapes.converters.polygon_to_mask]   |
| mask `(H, W)`       | polygons, a list of `(M, 2)` | [sv.mask_to_polygons][supervision.detection.shapes.converters.mask_to_polygons] |
| mask `(H, W)`       | run-length encoding          | [sv.mask_to_rle][supervision.detection.shapes.converters.mask_to_rle]           |
| run-length encoding | mask `(H, W)`                | [sv.rle_to_mask][supervision.detection.shapes.converters.rle_to_mask]           |

**Coordinates and shapes.** Coordinates are pixels, `x` to the right and `y` down. A resolution is always `(width, height)`, while a mask has shape `(height, width)`.

**Dtypes differ between the two ends of a round trip.** `polygon_to_mask` returns a `uint8` mask with `1` inside and `0` outside, `xyxy_to_mask` returns a boolean `(N, H, W)` array, and `mask_to_polygons` expects a boolean mask and returns one `(M, 2)` `int32` array per outline. Call `mask.astype(bool)` between `polygon_to_mask` and `mask_to_polygons`. Polygons that end up with fewer than three points are dropped.

**Boundary pixels count as inside.** `polygon_to_mask` and `xyxy_to_mask` include the pixels on the boundary, so a mask covers a row and a column more than the box area counts. The box `(2, 3, 7, 6)` fills 6 columns and 4 rows, 24 pixels, against an area of 15. Pass `coordinate_convention="exclusive"` to `xyxy_to_mask` for half-open boxes whose pixel count equals the box area. That holds for integer coordinates inside the image; fractional coordinates are truncated and boxes are clipped to the image, so their pixel count can differ from the continuous area.

**Corner order is not a contract.** `xyxy_to_polygons` returns the four corners clockwise on screen, starting at the top left. The outline that `mask_to_polygons` returns can come back counter-clockwise, so the round trip gives back the same box but never rely on the corner order.

**One object can give several polygons.** A mask with separate regions, or a hole, gives one outline per region, with a hole as its own polygon. The two causes need different checks: [sv.contains_multiple_segments][supervision.detection.shapes.masks.contains_multiple_segments] is true only for disconnected foreground regions, joining pixels that share an edge (`connectivity=4`, or `connectivity=8` to join corner touches), and is false for a connected ring, while `sv.contains_holes` detects the hole. Separate regions usually give separate outlines, but not always: two squares that touch only at a corner are two segments with `connectivity=4` yet trace as one outline. [sv.merge_multi_segment][supervision.detection.shapes.polygons.merge_multi_segment] joins several polygons into one, which formats such as YOLO segmentation need, and [sv.filter_polygons_by_area][supervision.detection.shapes.polygons.filter_polygons_by_area] removes specks. The area is the polygon's own area, so a 3 by 3 block, whose outline spans 2 by 2 units, counts as 4.

**Simplifying trades detail for size.** A polygon traced from a mask has a point for every bend of the pixel edge. [sv.approximate_polygon][supervision.detection.shapes.polygons.approximate_polygon] removes about the share of points you ask for, with the Ramer-Douglas-Peucker algorithm. Use it to shrink a label file or a JSON payload when a small loss of detail is acceptable.

**Run-length encoding is column-major, as in COCO.** [sv.mask_to_rle][supervision.detection.shapes.converters.mask_to_rle] counts alternating runs of background and foreground pixels down each column and left to right across columns, not row by row as NumPy does by default. Decode counts written in a different order and you get a transposed or scrambled mask. Both functions follow the COCO order used by `pycocotools`. The result is the `counts` value of a COCO RLE, not the whole object: a COCO annotation also carries `size` as `[height, width]`. [sv.rle_to_mask][supervision.detection.shapes.converters.rle_to_mask] reads either form and needs the resolution as `(width, height)`, and [sv.is_compressed_rle][supervision.detection.shapes.converters.is_compressed_rle] tells the two forms apart. For many large masks, [CompactMask](use_compact_masks.md) stores them in this encoded form and keeps them out of dense memory.

**Box layouts.** Models write boxes in different layouts. `sv.xcycwh_to_xyxy` converts `(center_x, center_y, width, height)` to `(x_min, y_min, x_max, y_max)`, and `sv.xyxy_to_xcycarh` converts back to `(center_x, center_y, aspect_ratio, height)`, the layout trackers use, where the aspect ratio is `width / height`, or `0` for a box of zero height. `sv.denormalize_boxes` scales boxes with coordinates from 0 to 1 to pixels for a `(width, height)` resolution. [sv.move_boxes][supervision.detection.shapes.boxes.move_boxes] shifts boxes by `[dx, dy]`, for example to put a box found in a crop back into the full image, and [sv.scale_boxes][supervision.detection.shapes.boxes.scale_boxes] grows or shrinks each box around its center by a factor.

## Application

Start with one box, turn it into a polygon, rasterize the polygon, read the outline back from the mask and compare the two box conventions:

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

boxes = np.array([[2, 3, 7, 6]])
polygon = sv.xyxy_to_polygons(boxes)[0]
mask = sv.polygon_to_mask(polygon, resolution_wh=(10, 8))
outline = sv.mask_to_polygons(mask.astype(bool))[0]
print(mask.dtype, mask.shape, int(mask.sum()), sv.polygon_to_xyxy(outline).tolist())
exclusive = sv.xyxy_to_mask(boxes, (10, 8), coordinate_convention="exclusive")
print(int(exclusive.sum()))
# uint8 (8, 10) 24 [2, 3, 7, 6]
# 15
```

Simplifying a traced outline shows the trade. A circle of radius 20 traces to 68 points, and 12 are enough to redraw it closely:

<!--phmdoctest-share-names-->

```python
yy, xx = np.mgrid[:60, :60]
circle = (xx - 30) ** 2 + (yy - 30) ** 2 <= 20**2
trace = sv.mask_to_polygons(circle)[0]
simple = sv.approximate_polygon(trace, percentage=0.75)
redrawn = sv.polygon_to_mask(simple, resolution_wh=(60, 60)).astype(bool)
print(len(trace), len(simple))
print(int(circle.sum()), int(redrawn.sum()), int((circle & redrawn).sum()))
# 68 12
# 1257 1241 1233
```

The 12-point polygon redraws 1241 pixels, 1233 of which lie inside the circle's 1257, so it differs from the original by 32 pixels in one direction or the other (24 pixels of the circle are lost and 8 are added).

Several regions and the encoded form come next. The mask holds two blobs, so it gives two outlines, which merge into one 10-point polygon, and `filter_polygons_by_area` with `min_area=5` keeps only the second blob, whose area is 6 against 4 for the first:

<!--phmdoctest-share-names-->

```python
two_blobs = np.zeros((10, 12), dtype=bool)
two_blobs[1:4, 1:4] = True
two_blobs[6:9, 7:11] = True
segments = sv.mask_to_polygons(two_blobs)
print(sv.contains_multiple_segments(two_blobs), len(segments))
print(
    sv.merge_multi_segment(segments).shape,
    len(sv.filter_polygons_by_area(segments, min_area=5)),
)
# True 2
# (10, 2) 1
```

Run-length encoding of the same mask, in both forms, decodes back to the original:

<!--phmdoctest-share-names-->

```python
counts = sv.mask_to_rle(two_blobs)
compressed = sv.mask_to_rle(two_blobs, compressed=True)
print(counts[:4], sv.is_compressed_rle(counts), sv.is_compressed_rle(compressed))
for rle in (counts, compressed):
    print(np.array_equal(sv.rle_to_mask(rle, resolution_wh=(12, 10)), two_blobs))
# [11, 3, 7, 3] False True
# True
# True
```

## Case study: from a segmentation model to a COCO file

Suppose a team has masks from a segmentation model and needs a COCO file. The first decision is the form. Masks are exact, so run-length encoding with `compressed=True` carries the payload, and polygons are kept only for the objects a reviewer will edit by hand.

Two surprises follow. The first is the order: the counts come out column by column, and a reader that decodes them row by row shows a transposed mask. `rle_to_mask` with the resolution as `(width, height)` avoids it, and the COCO annotation also needs `size` as `[height, width]`. The second is polygon count. One object can turn into several polygons because the mask has a hole and a speck. `contains_multiple_segments` is false for the ring, so check `sv.contains_holes` as well, drop the speck with `filter_polygons_by_area` and merge the rest with `merge_multi_segment` where the format needs a single polygon.

Boxes join the same file through the same functions. A box found in a crop goes back into the full image with `move_boxes`, and the mask for a box that has no segmentation comes from `xyxy_to_mask`, with the exclusive convention when the pixel count must match the box area.

## Pitfalls

- `mask_to_polygons` is typed for boolean masks, while `polygon_to_mask` returns `uint8`; convert with `astype(bool)`.
- The mask is larger than the box area under the default inclusive convention.
- A resolution is `(width, height)` and a mask is `(height, width)`.
- Run-length counts are column-major, and the COCO `size` is `[height, width]`.
- Corner order after a round trip can differ from the original.
- `contains_multiple_segments` is false for a ring; a hole needs `contains_holes`.
- Approximating a polygon changes the outline, so compare areas when the result matters.

## Related

- API reference: [Converters](../detection/utils/converters.md), [Masks](../detection/utils/masks.md), [Polygons](../detection/utils/polygons.md), [Boxes](../detection/utils/boxes.md)
- [Use Compact Masks](use_compact_masks.md): keep many large masks in encoded form.
