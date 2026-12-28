---
title: Learn
comments: true
description: 'Guides for every supervision capability: detection, segmentation, key points, depth, classification, video analytics, datasets and metrics.'
hide:
  - toc
---

# Learn

These guides explain the ideas behind each part of supervision, show where it fits in a real project and point out the mistakes that cost the most time. Cookbooks and the API reference sit beside them when you need a full notebook or an exact signature.

## I want to...

| I want to...                                                   | Read                                                 |
| -------------------------------------------------------------- | ---------------------------------------------------- |
| Turn model predictions into one object I can draw on and query | [Detect and Annotate](detect_and_annotate.md)        |
| Keep only the detections that matter                           | [Filter Detections](filter_detections.md)            |
| Pick the right annotator for what I want to show               | [Choose Annotators](choose_annotators.md)            |
| Find tiny objects in large images                              | [Detect Small Objects](detect_small_objects.md)      |
| Export predictions for analysis                                | [Save Detections](save_detections.md)                |
| Read, process and write video                                  | [Read and Write Frames](process_video.md)            |
| Follow objects across frames                                   | [Track Objects](track_objects.md)                    |
| Count what is inside an area                                   | [Count in Zone](count_in_zone.md)                    |
| Count what crosses a line                                      | [Count Line Crossings](count_line_crossings.md)      |
| Work with per-pixel class maps                                 | [Load Per-Pixel Classes](semantic_segmentation.md)   |
| Hold many masks without running out of memory                  | [Use Compact Masks](use_compact_masks.md)            |
| Handle rotated objects such as ships or text                   | [Use Oriented Boxes](oriented_boxes.md)              |
| Move between masks, boxes and polygons                         | [Convert Masks and Polygons](convert_geometry.md)    |
| Combine the answers of several models                          | [Fuse Detections](fuse_detections.md)                |
| Show people or animals as skeletons                            | [Draw Key Point Skeletons](key_points.md)            |
| Measure how far a joint is bent                                | [Measure Joint Angles](measure_joint_angles.md)      |
| Colour a scene by distance                                     | [Visualize Depth Maps](visualize_depth.md)           |
| Label whole images                                             | [Classify Images](classify_images.md)                |
| Turn a language model's answer into boxes                      | [Parse VLM Responses](vlm_output.md)                 |
| Load, split and convert datasets                               | [Process Datasets](process_datasets.md)              |
| Compare models with mAP                                        | [Benchmark a Model](benchmark_a_model.md)            |
| See precision, recall and the errors behind a score            | [Compute More Metrics](metrics_beyond_map.md)        |
| Choose colours that stay readable                              | [Choose Colors and Palettes](colors_and_palettes.md) |
| Draw shapes and resize images                                  | [Draw and Resize Images](draw_and_image_utils.md)    |
| Upgrade an install that relied on OpenCV                       | [OpenCV Migration](opencv_migration.md)              |

## By area

<div class="grid cards" markdown>

- :material-rocket-launch: **Get Started**

    ---

    Load predictions, draw them, filter them and save them.

    [:octicons-arrow-right-24: Detect and Annotate](detect_and_annotate.md) · [Filter](filter_detections.md) · [Annotators](choose_annotators.md) · [Small objects](detect_small_objects.md) · [Save](save_detections.md) · [Cookbook](../notebooks/quickstart.ipynb) · [API](../detection/core.md)

- :material-video: **Video and Analytics**

    ---

    Turn frames into counts, tracks and occupancy.

    [:octicons-arrow-right-24: Frames](process_video.md) · [Track](track_objects.md) · [Zone](count_in_zone.md) · [Line crossings](count_line_crossings.md) · [Cookbook](../notebooks/count-objects-crossing-the-line.ipynb) · [API](../detection/tools/line_zone.md)

- :material-shape-polygon: **Segmentation and Geometry**

    ---

    Work with masks, rotated boxes, polygons and merged results.

    [:octicons-arrow-right-24: Per-pixel classes](semantic_segmentation.md) · [Compact masks](use_compact_masks.md) · [Oriented boxes](oriented_boxes.md) · [Geometry](convert_geometry.md) · [Fuse](fuse_detections.md) · [Cookbook](../notebooks/oriented-bounding-boxes.ipynb) · [API](../detection/utils/masks.md)

- :material-human-handsup: **Other Model Outputs**

    ---

    Draw skeletons, measure joint angles, colour depth maps and label images.

    [:octicons-arrow-right-24: Key points](key_points.md) · [Joint angles](measure_joint_angles.md) · [Depth](visualize_depth.md) · [Classify](classify_images.md) · [VLMs](vlm_output.md) · [Cookbook](../notebooks/keypoint-detection.ipynb) · [API](../keypoint/core.md)

- :material-chart-box: **Data and Evaluation**

    ---

    Prepare datasets and find out how well a model really does.

    [:octicons-arrow-right-24: Datasets](process_datasets.md) · [Benchmark](benchmark_a_model.md) · [More metrics](metrics_beyond_map.md) · [Cookbook](../notebooks/evaluate-pose-estimation.ipynb) · [API](../datasets/core.md)

- :material-palette: **Customize and Migrate**

    ---

    Pick colours, draw shapes and move an existing install forward.

    [:octicons-arrow-right-24: Colors](colors_and_palettes.md) · [Draw and resize](draw_and_image_utils.md) · [OpenCV migration](opencv_migration.md) · [API](../utils/image.md)

</div>

## Not here?

- [API reference](../detection/core.md) for exact signatures
- [Cookbooks](../cookbooks.md) for full notebooks
- [Examples](../examples/index.md) for complete applications
