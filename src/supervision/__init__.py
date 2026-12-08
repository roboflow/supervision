import importlib.metadata as importlib_metadata

try:
    # This will read version from pyproject.toml
    __version__ = importlib_metadata.version(__package__ or __name__)
except importlib_metadata.PackageNotFoundError:
    __version__ = "development"

from supervision.annotators.core import (
    BackgroundOverlayAnnotator,
    BlurAnnotator,
    BoxAnnotator,
    BoxCornerAnnotator,
    CircleAnnotator,
    ColorAnnotator,
    ComparisonAnnotator,
    CropAnnotator,
    DotAnnotator,
    EllipseAnnotator,
    HaloAnnotator,
    HeatMapAnnotator,
    IconAnnotator,
    LabelAnnotator,
    MaskAnnotator,
    OrientedBoxAnnotator,
    PercentageBarAnnotator,
    PixelateAnnotator,
    PolygonAnnotator,
    RichLabelAnnotator,
    RoundBoxAnnotator,
    TraceAnnotator,
    TriangleAnnotator,
)
from supervision.annotators.label_map import LabelMapAnnotator
from supervision.annotators.utils import (
    ColorLookup,
    hex_to_rgba,
    is_valid_hex,
    rgba_to_hex,
)
from supervision.classification.core import Classifications
from supervision.dataset.core import (
    BaseDataset,
    ClassificationDataset,
    DetectionDataset,
    KeyPointsDataset,
)
from supervision.dataset.formats.coco import get_coco_class_index_mapping
from supervision.depth.annotators import (
    DepthAnnotator,
    DepthClipRange,
    GradientMapAnnotator,
    NormalMapAnnotator,
)
from supervision.depth.colormaps import DepthColormap
from supervision.depth.core import (
    DepthCamera,
    DepthKind,
    DepthMap,
    DepthResizeMethod,
    DepthScale,
)
from supervision.detection.core import Detections
from supervision.detection.inference.inference_slicer import (
    InferenceSlicer,
    WindowedRasterDataset,
)
from supervision.detection.inference.training_slicer import TrainingSlicer
from supervision.detection.inference.vlm import VLM
from supervision.detection.inference.vlms import edit_distance, fuzzy_match_index
from supervision.detection.overlap.iou import (
    OverlapFilter,
    OverlapMetric,
    OverlapOn,
    box_iou,
    box_iou_batch,
    box_iou_batch_with_jaccard,
    mask_iou_batch,
    oriented_box_iou_batch,
)
from supervision.detection.overlap.matching import match_detections
from supervision.detection.overlap.nms import (
    FusionBoxWeights,
    box_non_max_merge,
    box_non_max_suppression,
    box_soft_non_max_suppression,
    box_weighted_box_fusion,
    mask_non_max_merge,
    mask_non_max_suppression,
    mask_soft_non_max_suppression,
    oriented_box_non_max_merge,
    oriented_box_non_max_suppression,
    oriented_box_soft_non_max_suppression,
)
from supervision.detection.shapes.boxes import (
    clip_boxes,
    denormalize_boxes,
    move_boxes,
    pad_boxes,
    scale_boxes,
    xyxyxyxy_to_xyxy,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.converters import (
    is_compressed_rle,
    mask_to_polygons,
    mask_to_rle,
    mask_to_xyxy,
    polygon_to_mask,
    polygon_to_xyxy,
    rle_to_mask,
    xcycwh_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_mask,
    xyxy_to_polygons,
    xyxy_to_xcycarh,
    xyxy_to_xywh,
)
from supervision.detection.shapes.masks import (
    calculate_masks_centroids,
    contains_holes,
    contains_multiple_segments,
    filter_segments_by_distance,
    mask_to_roi,
    move_masks,
)
from supervision.detection.shapes.polygons import (
    approximate_polygon,
    filter_polygons_by_area,
    merge_multi_segment,
)
from supervision.detection.smoother import DetectionsSmoother
from supervision.detection.zones.line_zone import (
    LineZone,
    LineZoneAnnotator,
    LineZoneAnnotatorMulticlass,
)
from supervision.detection.zones.polygon_zone import PolygonZone, PolygonZoneAnnotator
from supervision.draw.color import Color, ColorPalette
from supervision.draw.primitives import (
    calculate_optimal_line_thickness,
    calculate_optimal_text_scale,
    draw_filled_polygon,
    draw_filled_rectangle,
    draw_image,
    draw_line,
    draw_polygon,
    draw_rectangle,
    draw_text,
)
from supervision.geometry.core import CoordinatesTransformation, Point, Position, Rect
from supervision.geometry.utils import get_polygon_center
from supervision.image.conversion import (
    cv2_to_pillow,
    mark_annotation_coverage,
    pillow_to_cv2,
)
from supervision.image.notebook import plot_image, plot_images_grid
from supervision.image.ops import (
    crop_image,
    get_image_resolution_wh,
    grayscale_image,
    letterbox_image,
    resize_image,
    scale_image,
    tint_image,
)
from supervision.image.sink import ImageSink
from supervision.image.url import load_image_from_url
from supervision.image.window import ImageWindow
from supervision.io.csv_sink import CSVSink
from supervision.io.file import list_files_with_extensions
from supervision.io.json_sink import JSONSink
from supervision.key_points.angles import joint_angles
from supervision.key_points.annotators import (
    EdgeAnnotator,
    JointAngleAnnotator,
    VertexAnnotator,
    VertexEllipseAnnotator,
    VertexEllipseAreaAnnotator,
    VertexEllipseHaloAnnotator,
    VertexEllipseOutlineAnnotator,
    VertexLabelAnnotator,
)
from supervision.key_points.core import KeyPoints
from supervision.metrics.detection import ConfusionMatrix
from supervision.video.fps import FPSMonitor
from supervision.video.frames import get_video_frames_generator
from supervision.video.info import VideoInfo
from supervision.video.process import process_video
from supervision.video.sink import VideoSink

__all__ = [
    "VLM",
    "BackgroundOverlayAnnotator",
    "BaseDataset",
    "BlurAnnotator",
    "BoxAnnotator",
    "BoxCornerAnnotator",
    "CSVSink",
    "CircleAnnotator",
    "ClassificationDataset",
    "Classifications",
    "Color",
    "ColorAnnotator",
    "ColorLookup",
    "ColorPalette",
    "CompactMask",
    "ComparisonAnnotator",
    "ConfusionMatrix",
    "CoordinatesTransformation",
    "CropAnnotator",
    "DepthAnnotator",
    "DepthCamera",
    "DepthClipRange",
    "DepthColormap",
    "DepthKind",
    "DepthMap",
    "DepthResizeMethod",
    "DepthScale",
    "DetectionDataset",
    "Detections",
    "DetectionsSmoother",
    "DotAnnotator",
    "EdgeAnnotator",
    "EllipseAnnotator",
    "FPSMonitor",
    "FusionBoxWeights",
    "GradientMapAnnotator",
    "HaloAnnotator",
    "HeatMapAnnotator",
    "IconAnnotator",
    "ImageSink",
    "ImageWindow",
    "InferenceSlicer",
    "JSONSink",
    "JointAngleAnnotator",
    "KeyPoints",
    "KeyPointsDataset",
    "LabelAnnotator",
    "LabelMapAnnotator",
    "LineZone",
    "LineZoneAnnotator",
    "LineZoneAnnotatorMulticlass",
    "MaskAnnotator",
    "NormalMapAnnotator",
    "OrientedBoxAnnotator",
    "OverlapFilter",
    "OverlapMetric",
    "OverlapOn",
    "PercentageBarAnnotator",
    "PixelateAnnotator",
    "Point",
    "PolygonAnnotator",
    "PolygonZone",
    "PolygonZoneAnnotator",
    "Position",
    "Rect",
    "RichLabelAnnotator",
    "RoundBoxAnnotator",
    "TraceAnnotator",
    "TrainingSlicer",
    "TriangleAnnotator",
    "VertexAnnotator",
    "VertexEllipseAnnotator",
    "VertexEllipseAreaAnnotator",
    "VertexEllipseHaloAnnotator",
    "VertexEllipseOutlineAnnotator",
    "VertexLabelAnnotator",
    "VideoInfo",
    "VideoSink",
    "WindowedRasterDataset",
    "approximate_polygon",
    "box_iou",
    "box_iou_batch",
    "box_iou_batch_with_jaccard",
    "box_non_max_merge",
    "box_non_max_suppression",
    "box_soft_non_max_suppression",
    "box_weighted_box_fusion",
    "calculate_masks_centroids",
    "calculate_optimal_line_thickness",
    "calculate_optimal_text_scale",
    "clip_boxes",
    "contains_holes",
    "contains_multiple_segments",
    "crop_image",
    "cv2_to_pillow",
    "denormalize_boxes",
    "draw_filled_polygon",
    "draw_filled_rectangle",
    "draw_image",
    "draw_line",
    "draw_polygon",
    "draw_rectangle",
    "draw_text",
    "edit_distance",
    "filter_polygons_by_area",
    "filter_segments_by_distance",
    "fuzzy_match_index",
    "get_coco_class_index_mapping",
    "get_image_resolution_wh",
    "get_polygon_center",
    "get_video_frames_generator",
    "grayscale_image",
    "hex_to_rgba",
    "is_compressed_rle",
    "is_valid_hex",
    "joint_angles",
    "letterbox_image",
    "list_files_with_extensions",
    "load_image_from_url",
    "mark_annotation_coverage",
    "mask_iou_batch",
    "mask_non_max_merge",
    "mask_non_max_suppression",
    "mask_soft_non_max_suppression",
    "mask_to_polygons",
    "mask_to_rle",
    "mask_to_roi",
    "mask_to_xyxy",
    "match_detections",
    "merge_multi_segment",
    "move_boxes",
    "move_masks",
    "oriented_box_iou_batch",
    "oriented_box_non_max_merge",
    "oriented_box_non_max_suppression",
    "oriented_box_soft_non_max_suppression",
    "pad_boxes",
    "pillow_to_cv2",
    "plot_image",
    "plot_images_grid",
    "polygon_to_mask",
    "polygon_to_xyxy",
    "process_video",
    "resize_image",
    "rgba_to_hex",
    "rle_to_mask",
    "scale_boxes",
    "scale_image",
    "tint_image",
    "xcycwh_to_xyxy",
    "xywh_to_xyxy",
    "xyxy_to_mask",
    "xyxy_to_polygons",
    "xyxy_to_xcycarh",
    "xyxy_to_xywh",
    "xyxyxyxy_to_xyxy",
]
