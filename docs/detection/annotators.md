---
comments: true
description: API reference for supervision's annotator classes — draw bounding boxes, masks, labels, tracks, and heatmaps on images with one method call.
---

# Annotators

Annotators accept detections and apply box or mask visualizations to the detections. Annotators have many available styles.

!!! note "Pillow scenes"

    Annotators also accept a `PIL.Image.Image` as `scene`. They update it in place and change only the pixels they draw, so transparency and 16-bit depth of untouched pixels stay intact. For annotators that draw through NumPy, palette images (modes `P` and `PA`) use opaque slots unused by untouched pixels to add drawn colors to RGB palettes; RGBA palettes and colors without a free slot use the nearest opaque entry. A palette that is full and has no opaque entry raises `ValueError` on this drawing path.

    `RichLabelAnnotator` draws on a color copy of a palette image and writes back only the painted pixels as palette indices. RGB and RGBA palettes can add opaque colors in undefined slots, then reuse entries that no untouched pixel uses. The background and transparency indices are reserved. The most frequent drawn colors get the available slots, and other colors use the nearest opaque entry.

=== "Outlines"

    === "Box"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        box_annotator = sv.BoxAnnotator()
        annotated_frame = box_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![bounding-box-annotator-example](https://media.roboflow.com/supervision-annotator-examples/bounding-box-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "RoundBox"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        round_box_annotator = sv.RoundBoxAnnotator()
        annotated_frame = round_box_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![round-box-annotator-example](https://media.roboflow.com/supervision-annotator-examples/round-box-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "BoxCorner"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        corner_annotator = sv.BoxCornerAnnotator()
        annotated_frame = corner_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![box-corner-annotator-example](https://media.roboflow.com/supervision-annotator-examples/box-corner-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Circle"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        circle_annotator = sv.CircleAnnotator()
        annotated_frame = circle_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![circle-annotator-example](https://media.roboflow.com/supervision-annotator-examples/circle-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Ellipse"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        ellipse_annotator = sv.EllipseAnnotator()
        annotated_frame = ellipse_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![ellipse-annotator-example](https://media.roboflow.com/supervision-annotator-examples/ellipse-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Polygon"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        polygon_annotator = sv.PolygonAnnotator()
        annotated_frame = polygon_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![polygon-annotator-example](https://media.roboflow.com/supervision-annotator-examples/polygon-annotator-example-purple.png){ align=center width="800" }

        </div>

=== "Shading"

    === "Color"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        color_annotator = sv.ColorAnnotator()
        annotated_frame = color_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![box-mask-annotator-example](https://media.roboflow.com/supervision-annotator-examples/box-mask-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Halo"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        halo_annotator = sv.HaloAnnotator()
        annotated_frame = halo_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![halo-annotator-example](https://media.roboflow.com/supervision-annotator-examples/halo-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Mask"

        ```python
        import supervision as sv
        from rfdetr.detr import RFDETRSegSmall

        image = ...
        model = RFDETRSegSmall()
        # RF-DETR segmentation models return masks in `detections.mask`.
        detections = model.predict(image[:, :, ::-1])

        mask_annotator = sv.MaskAnnotator()
        annotated_frame = mask_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        !!! note

            `MaskAnnotator` expects `detections.mask` to contain instance segmentation masks aligned to the image passed to `annotate`. For dense masks, provide a boolean array of shape `(N, H, W)` where `(H, W)` matches the image height and width (it also accepts `sv.CompactMask`). If your model returns framework-specific results, convert them to `sv.Detections` first. RF-DETR's `predict()` already returns `sv.Detections`; for other models use `sv.Detections.from_inference(...)` or `sv.Detections.from_ultralytics(...)`.

        <div class="result" markdown>

        ![mask-annotator-example](https://media.roboflow.com/supervision-annotator-examples/mask-annotator-example-purple.png){ align=center width="800" }

        </div>

=== "Markers"

    === "Dot"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        dot_annotator = sv.DotAnnotator()
        annotated_frame = dot_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![dot-annotator-example](https://media.roboflow.com/supervision-annotator-examples/dot-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Triangle"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        triangle_annotator = sv.TriangleAnnotator()
        annotated_frame = triangle_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![triangle-annotator-example](https://media.roboflow.com/supervision-annotator-examples/triangle-annotator-example.png){ align=center width="800" }

        </div>

=== "Labels"

    === "Label"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence in zip(
                detections["class_name"],
                detections.confidence,
            )
        ]

        label_annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)
        annotated_frame = label_annotator.annotate(
            scene=image.copy(), detections=detections, labels=labels
        )
        ```

        <div class="result" markdown>

        ![label-annotator-example](https://media.roboflow.com/supervision-annotator-examples/label-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "RichLabel"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence in zip(
                detections["class_name"],
                detections.confidence,
            )
        ]

        rich_label_annotator = sv.RichLabelAnnotator(
            font_path="TTF_FONT_PATH",
            text_position=sv.Position.CENTER,
        )
        annotated_frame = rich_label_annotator.annotate(
            scene=image.copy(),
            detections=detections,
            labels=labels,
        )
        ```

        <div class="result" markdown>

        ![label-annotator-example](https://media.roboflow.com/supervision-annotator-examples/label-annotator-example-purple.png){ align=center width="800" }

        </div>

=== "Transformative"

    === "Blur"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        blur_annotator = sv.BlurAnnotator()
        annotated_frame = blur_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![blur-annotator-example](https://media.roboflow.com/supervision-annotator-examples/blur-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Pixelate"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        pixelate_annotator = sv.PixelateAnnotator()
        annotated_frame = pixelate_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![pixelate-annotator-example](https://media.roboflow.com/supervision-annotator-examples/pixelate-annotator-example-10.png){ align=center width="800" }

        </div>

        <!-- === "Crop"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        crop_annotator = sv.CropAnnotator()
        annotated_frame = crop_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![crop-annotator-example](https://media.roboflow.com/supervision-annotator-examples/crop-annotator-example.png){ align=center width="800" }

        </div>

        -->

=== "Tracking & Aggregation"

    !!! warning "Removed tracker wrapper"

        `sv.ByteTrack` was removed as of `supervision-0.31.0`. Use `ByteTrackTracker` from the external `trackers` package (`pip install trackers`) instead — its update method is `update()`, not `update_with_detections()`.

    === "Trace"

        ```python
        import supervision as sv
        from rfdetr import RFDETRMedium
        from trackers import ByteTrackTracker

        model = RFDETRMedium()

        trace_annotator = sv.TraceAnnotator()

        video_info = sv.VideoInfo.from_video_path(video_path="...")
        frames_generator = sv.get_video_frames_generator(source_path="...")
        tracker = ByteTrackTracker(
            track_activation_threshold=0.25, minimum_consecutive_frames=1
        )

        with sv.VideoSink(target_path="...", video_info=video_info) as sink:
            for frame in frames_generator:
                detections = model.predict(frame[:, :, ::-1])
                detections = tracker.update(detections)
                detections = detections[detections.tracker_id != -1]
                annotated_frame = trace_annotator.annotate(
                    scene=frame.copy(),
                    detections=detections,
                )
                sink.write_frame(frame=annotated_frame)
        ```

        <div class="result" markdown>

        ![trace-annotator-example](https://media.roboflow.com/supervision-annotator-examples/trace-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "HeatMap"

        ```python
        import supervision as sv
        from rfdetr import RFDETRMedium

        model = RFDETRMedium()

        heat_map_annotator = sv.HeatMapAnnotator()

        video_info = sv.VideoInfo.from_video_path(video_path="...")
        frames_generator = sv.get_video_frames_generator(source_path="...")

        with sv.VideoSink(target_path="...", video_info=video_info) as sink:
            for frame in frames_generator:
                detections = model.predict(frame[:, :, ::-1])
                annotated_frame = heat_map_annotator.annotate(
                    scene=frame.copy(),
                    detections=detections,
                )
                sink.write_frame(frame=annotated_frame)
        ```

        <div class="result" markdown>

        ![heat-map-annotator-example](https://media.roboflow.com/supervision-annotator-examples/heat-map-annotator-example-purple.png){ align=center width="800" }

        </div>

=== "Others"

    === "PercentageBar"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        percentage_bar_annotator = sv.PercentageBarAnnotator()
        annotated_frame = percentage_bar_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![percentage-bar-annotator-example](https://media.roboflow.com/supervision-annotator-examples/percentage-bar-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Icon"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        icon_paths = ["<ICON_PATH>" for _ in detections]

        icon_annotator = sv.IconAnnotator()
        annotated_frame = icon_annotator.annotate(
            scene=image.copy(),
            detections=detections,
            icon_path=icon_paths,
        )
        ```

        <div class="result" markdown>

        ![icon-annotator-example](https://media.roboflow.com/supervision-annotator-examples/icon-annotator-example.png){ align=center width="800" }

        </div>

    === "Background Color"

        ```python
        import supervision as sv

        image = ...
        detections = sv.Detections(...)

        background_overlay_annotator = sv.BackgroundOverlayAnnotator()
        annotated_frame = background_overlay_annotator.annotate(
            scene=image.copy(),
            detections=detections,
        )
        ```

        <div class="result" markdown>

        ![background-overlay-annotator-example](https://media.roboflow.com/supervision-annotator-examples/background-color-annotator-example-purple.png){ align=center width="800" }

        </div>

    === "Comparison"

        ```python
        import supervision as sv

        image = ...
        detections_1 = sv.Detections(...)
        detections_2 = sv.Detections(...)

        comparison_annotator = sv.ComparisonAnnotator()
        annotated_frame = comparison_annotator.annotate(
            scene=image.copy(),
            detections_1=detections_1,
            detections_2=detections_2,
        )
        ```

        <div class="result" markdown>

        ![comparison-annotator-example](https://media.roboflow.com/supervision-annotator-examples/comparison-annotator-example.png){ align=center width="800" }

        </div>

## Annotating negative space

To act on everything *outside* your detections, annotate their complement. [`Detections.complement`](core.md#supervision.detection.core.Detections.complement) returns a single detection whose mask is every pixel the others do not cover, so you can pass it to [`MaskAnnotator`](#supervision.annotators.core.MaskAnnotator) like any other detection.

<!--phmdoctest-share-names-->

```python
import numpy as np
import supervision as sv

image = np.full((480, 640, 3), 128, dtype=np.uint8)
detections = sv.Detections(
    xyxy=np.array([[100, 100, 300, 300]]),
    class_id=np.array([0]),
)
height, width = image.shape[:2]
outside = detections.complement(resolution_wh=(width, height))
```

Dim the background:

```python
dimmed = sv.MaskAnnotator(color=sv.Color.BLACK, opacity=0.6).annotate(
    scene=image.copy(),
    detections=outside,
)
```

Tint the background red:

```python
tinted = sv.MaskAnnotator(color=sv.Color.RED, opacity=0.3).annotate(
    scene=image.copy(),
    detections=outside,
)
```

Dim the background and outline the objects. The complement goes to the mask annotator, and the original detections go to the box annotator:

```python
annotated = sv.MaskAnnotator(color=sv.Color.BLACK, opacity=0.6).annotate(
    scene=image.copy(),
    detections=outside,
)
annotated = sv.BoxAnnotator().annotate(scene=annotated, detections=detections)
```

Blur or pixelate the background. [`BlurAnnotator`](#supervision.annotators.core.BlurAnnotator) and [`PixelateAnnotator`](#supervision.annotators.core.PixelateAnnotator) work on boxes by default, so pass `use_mask=True` to make them follow the mask, and set the size, which cannot be derived from a mask. These calls use a striped image, because a flat one would not change:

```python
striped = image.copy()
striped[::2] = 255
blurred = sv.BlurAnnotator(kernel_size=31, use_mask=True).annotate(
    scene=striped.copy(),
    detections=outside,
)
pixelated = sv.PixelateAnnotator(pixel_size=24, use_mask=True).annotate(
    scene=striped.copy(),
    detections=outside,
)
```

On video, build the complement again for every frame:

<!--phmdoctest-skip-->

```python
import supervision as sv
from ultralytics import YOLO

model = YOLO("yolov8n-seg.pt")
video_info = sv.VideoInfo.from_video_path("video.mp4")
mask_annotator = sv.MaskAnnotator(color=sv.Color.BLACK, opacity=0.6)

with sv.VideoSink("output.mp4", video_info) as sink:
    for frame in sv.get_video_frames_generator("video.mp4"):
        detections = sv.Detections.from_ultralytics(model(frame)[0])
        outside = detections.complement(resolution_wh=video_info.resolution_wh)
        sink.write_frame(mask_annotator.annotate(frame.copy(), outside))
```

!!! note

    The complement is meant for annotators that fill a region. Give it a single `sv.Color`: it holds one detection, of class `0`. Box and label annotators would draw around the whole frame.

    [`BackgroundOverlayAnnotator`](#supervision.annotators.core.BackgroundOverlayAnnotator) dims or tints the background in one call. Use the complement when you want another mask-based annotator there.

!!! note

    With `use_mask=True`, every blurred or pixelated pixel is the mean of the masked pixels around it, so nothing from outside the mask leaks in and pixels outside the mask are not changed. It needs a mask: detections without one are still processed by box. Pass the size too, because the box-based default would smear a full-frame complement. It costs more than the box path, because it works in floating point: on a 1920x1080 frame with 20 masks it took about 25 ms against about 1 ms for the box path, and about 35-40 ms on the complement, on one machine.

!!! warning

    Do not rely on `use_mask=True` to anonymize faces or plates. A mask that misses a few pixels leaves them sharp, so blur or pixelate the bounding box instead.

<div class="md-typeset">
    <h2>Try Supervision Annotators on your own image</h2>
    Visualize annotators on images with COCO classes such as people, vehicles, animals, household items.
</div>

<div style="height: 400px; width: 100%; border-radius: 8px; overflow: hidden;"><iframe src="https://app.roboflow.com/workflows/embed/eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ3b3JrZmxvd0lkIjoiNDdtd2xuWW16S25VNWtOYUZjMG8iLCJ3b3Jrc3BhY2VJZCI6ImtyT1RBYm5jRmhvUU1DZExPbGU0IiwidXNlcklkIjoiRVJNUFBZY3FQMmZWWjB1NkRpNXZaYXJDdlZPMiIsImlhdCI6MTcyNjgzOTM2N30.gj2F6SnmmURAScJe4PTC1raUXsAK5mZyrUIGIJ44NhM?hideToolbar=true&hideHeader=true&defaultVisual=true" loading="lazy" title="Roboflow Workflow for Supervision Annotators" style="width: 100%; height: 100%; min-height: 400px; border: none;"></iframe></div>

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.BoxAnnotator">BoxAnnotator</a></h2>
</div>

:::supervision.annotators.core.BoxAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.RoundBoxAnnotator">RoundBoxAnnotator</a></h2>
</div>

:::supervision.annotators.core.RoundBoxAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.BoxCornerAnnotator">BoxCornerAnnotator</a></h2>
</div>

:::supervision.annotators.core.BoxCornerAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.OrientedBoxAnnotator">OrientedBoxAnnotator</a></h2>
</div>

:::supervision.annotators.core.OrientedBoxAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.ColorAnnotator">ColorAnnotator</a></h2>
</div>

:::supervision.annotators.core.ColorAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.CircleAnnotator">CircleAnnotator</a></h2>
</div>

:::supervision.annotators.core.CircleAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.DotAnnotator">DotAnnotator</a></h2>
</div>

:::supervision.annotators.core.DotAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.TriangleAnnotator">TriangleAnnotator</a></h2>
</div>

:::supervision.annotators.core.TriangleAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.EllipseAnnotator">EllipseAnnotator</a></h2>
</div>

:::supervision.annotators.core.EllipseAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.HaloAnnotator">HaloAnnotator</a></h2>
</div>

:::supervision.annotators.core.HaloAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.PercentageBarAnnotator">PercentageBarAnnotator</a></h2>
</div>

:::supervision.annotators.core.PercentageBarAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.HeatMapAnnotator">HeatMapAnnotator</a></h2>
</div>

:::supervision.annotators.core.HeatMapAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.MaskAnnotator">MaskAnnotator</a></h2>
</div>

:::supervision.annotators.core.MaskAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.label_map.LabelMapAnnotator">LabelMapAnnotator</a></h2>
</div>

:::supervision.annotators.label_map.LabelMapAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.PolygonAnnotator">PolygonAnnotator</a></h2>
</div>

:::supervision.annotators.core.PolygonAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.LabelAnnotator">LabelAnnotator</a></h2>
</div>

:::supervision.annotators.core.LabelAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.RichLabelAnnotator">RichLabelAnnotator</a></h2>
</div>

:::supervision.annotators.core.RichLabelAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.IconAnnotator">IconAnnotator</a></h2>
</div>

:::supervision.annotators.core.IconAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.BlurAnnotator">BlurAnnotator</a></h2>
</div>

:::supervision.annotators.core.BlurAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.PixelateAnnotator">PixelateAnnotator</a></h2>
</div>

:::supervision.annotators.core.PixelateAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.TraceAnnotator">TraceAnnotator</a></h2>
</div>

:::supervision.annotators.core.TraceAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.CropAnnotator">CropAnnotator</a></h2>
</div>

:::supervision.annotators.core.CropAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.BackgroundOverlayAnnotator">BackgroundOverlayAnnotator</a></h2>
</div>

:::supervision.annotators.core.BackgroundOverlayAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.core.ComparisonAnnotator">ComparisonAnnotator</a></h2>
</div>

:::supervision.annotators.core.ComparisonAnnotator

<div class="md-typeset">
    <h2><a href="#supervision.annotators.utils.ColorLookup">ColorLookup</a></h2>
</div>

:::supervision.annotators.utils.ColorLookup
