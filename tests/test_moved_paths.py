"""Verify that deprecated module paths guide users and preserve old imports."""

from __future__ import annotations

import importlib
import pickle
import re
import sys
from importlib.util import find_spec, module_from_spec
from typing import Any

import numpy as np
import pytest

from supervision.utils.internal import SupervisionWarnings

SHIMS: dict[str, tuple[str, ...]] = {
    "supervision.detection.compact_mask": (
        "supervision.detection.shapes.compact_mask",
    ),
    "supervision.detection.line_zone": ("supervision.detection.zones.line_zone",),
    "supervision.detection.vlm": ("supervision.detection.inference.vlm",),
    "supervision.detection.tools.csv_sink": ("supervision.io.csv_sink",),
    "supervision.detection.tools.inference_slicer": (
        "supervision.detection.inference.inference_slicer",
    ),
    "supervision.detection.tools.json_sink": ("supervision.io.json_sink",),
    "supervision.detection.tools.polygon_zone": (
        "supervision.detection.zones.polygon_zone",
    ),
    "supervision.detection.tools.smoother": ("supervision.detection.smoother",),
    "supervision.detection.tools.transformers": (
        "supervision.detection.inference.transformers",
    ),
    "supervision.detection.utils.boxes": ("supervision.detection.shapes.boxes",),
    "supervision.detection.utils.converters": (
        "supervision.detection.shapes.converters",
    ),
    "supervision.detection.utils.internal": (
        "supervision.detection.inference.adapters",
        "supervision.detection._data",
        "supervision.detection.zones.line_zone",
    ),
    "supervision.detection.utils.iou": ("supervision.detection.overlap.iou",),
    "supervision.detection.utils.masks": ("supervision.detection.shapes.masks",),
    "supervision.detection.utils.matching": ("supervision.detection.overlap.matching",),
    "supervision.detection.utils.nms": ("supervision.detection.overlap.nms",),
    "supervision.detection.utils.polygons": ("supervision.detection.shapes.polygons",),
    "supervision.detection.utils.vlms": ("supervision.detection.inference.vlms",),
    "supervision.draw.base": ("supervision.image.types",),
    "supervision.draw.utils": ("supervision.draw.primitives",),
    "supervision.utils.conversion": ("supervision.image.conversion",),
    "supervision.utils.file": ("supervision.io.file",),
    "supervision.utils.image": (
        "supervision.image.ops",
        "supervision.image.sink",
        "supervision.image.url",
    ),
    "supervision.utils.image_window": ("supervision.image.window",),
    "supervision.utils.notebook": ("supervision.image.notebook",),
    "supervision.utils.video": (
        "supervision.video.fps",
        "supervision.video.frames",
        "supervision.video.info",
        "supervision.video.process",
        "supervision.video.sink",
    ),
}


LEGACY_PUBLIC_NAMES: dict[str, frozenset[str]] = {
    "supervision.detection.compact_mask": frozenset({"CompactMask"}),
    "supervision.detection.line_zone": frozenset(
        {
            "TEXT_MARGIN",
            "LineZone",
            "LineZoneAnnotator",
            "LineZoneAnnotatorMulticlass",
            "cross_product",
        }
    ),
    "supervision.detection.vlm": frozenset(
        {
            "ALLOWED_ARGUMENTS",
            "REQUIRED_ARGUMENTS",
            "RESULT_TYPES",
            "SUPPORTED_TASKS_FLORENCE_2",
            "VLM",
            "from_deepseek_vl_2",
            "from_florence_2",
            "from_google_gemini_2_0",
            "from_google_gemini_2_5",
            "from_google_gemini_3_5",
            "from_google_gemini_3_6",
            "from_google_gemini_3_7",
            "from_kosmos_2",
            "from_moondream",
            "from_paligemma",
            "from_qwen_2_5_vl",
            "from_qwen_3_vl",
            "recover_truncated_qwen_2_5_vl_response",
        }
    ),
    "supervision.detection.tools.csv_sink": frozenset(
        {
            "BASE_HEADER",
            "CSVSink",
            "WriterProtocol",
        }
    ),
    "supervision.detection.tools.inference_slicer": frozenset(
        {
            "InferenceSlicer",
            "WindowedRasterDataset",
            "move_detections",
        }
    ),
    "supervision.detection.tools.json_sink": frozenset({"JSONSink"}),
    "supervision.detection.tools.polygon_zone": frozenset(
        {
            "PolygonZone",
            "PolygonZoneAnnotator",
        }
    ),
    "supervision.detection.tools.smoother": frozenset({"DetectionsSmoother"}),
    "supervision.detection.tools.transformers": frozenset(
        {
            "append_class_names_to_data",
            "png_string_to_segmentation_array",
            "process_transformers_detection_result",
            "process_transformers_v4_panoptic_segmentation_result",
            "process_transformers_v4_segmentation_result",
            "process_transformers_v5_panoptic_segmentation_result",
            "process_transformers_v5_segmentation_result",
            "process_transformers_v5_semantic_or_instance_segmentation_result",
        }
    ),
    "supervision.detection.utils.boxes": frozenset(
        {
            "clip_boxes",
            "denormalize_boxes",
            "move_boxes",
            "move_oriented_boxes",
            "obb_polygon_area",
            "pad_boxes",
            "scale_boxes",
            "spread_out_boxes",
            "xyxyxyxy_to_xyxy",
        }
    ),
    "supervision.detection.utils.converters": frozenset(
        {
            "MIN_POLYGON_POINT_COUNT",
            "CoordinateConvention",
            "is_compressed_rle",
            "mask_to_polygons",
            "mask_to_rle",
            "mask_to_xyxy",
            "polygon_to_mask",
            "polygon_to_xyxy",
            "rle_to_mask",
            "xcycwh_to_xyxy",
            "xywh_to_xyxy",
            "xyxy_to_mask",
            "xyxy_to_polygons",
            "xyxy_to_xcycarh",
            "xyxy_to_xywh",
        }
    ),
    "supervision.detection.utils.internal": frozenset(
        {
            "cross_product",
            "decode_semantic_label_map",
            "extract_ultralytics_masks",
            "extract_ultralytics_semantic_masks",
            "get_data_item",
            "is_data_equal",
            "is_metadata_equal",
            "merge_data",
            "merge_metadata",
            "merge_metadata_lenient",
            "metadata_values_equal",
            "process_roboflow_result",
            "process_semantic_segmentation",
            "read_semantic_result",
        }
    ),
    "supervision.detection.utils.iou": frozenset(
        {
            "OverlapFilter",
            "OverlapMetric",
            "OverlapOn",
            "box_iou",
            "box_iou_batch",
            "box_iou_batch_with_jaccard",
            "compact_mask_iou_batch",
            "mask_iou_batch",
            "oriented_box_iou_batch",
        }
    ),
    "supervision.detection.utils.masks": frozenset(
        {
            "calculate_masks_centroids",
            "contains_holes",
            "contains_multiple_segments",
            "count_mask_pixels",
            "filter_segments_by_distance",
            "mask_to_roi",
            "move_masks",
            "resize_masks",
        }
    ),
    "supervision.detection.utils.matching": frozenset({"match_detections"}),
    "supervision.detection.utils.nms": frozenset(
        {
            "FusionBoxWeights",
            "box_non_max_merge",
            "box_non_max_suppression",
            "box_soft_non_max_suppression",
            "box_weighted_box_fusion",
            "mask_non_max_merge",
            "mask_non_max_suppression",
            "mask_soft_non_max_suppression",
            "oriented_box_non_max_merge",
            "oriented_box_non_max_suppression",
            "oriented_box_soft_non_max_suppression",
        }
    ),
    "supervision.detection.utils.polygons": frozenset(
        {
            "approximate_polygon",
            "filter_polygons_by_area",
            "merge_multi_segment",
        }
    ),
    "supervision.detection.utils.vlms": frozenset(
        {
            "edit_distance",
            "fuzzy_match_index",
        }
    ),
    "supervision.draw.base": frozenset({"ImageType"}),
    "supervision.draw.utils": frozenset(
        {
            "calculate_optimal_line_thickness",
            "calculate_optimal_text_scale",
            "draw_filled_polygon",
            "draw_filled_rectangle",
            "draw_image",
            "draw_line",
            "draw_polygon",
            "draw_rectangle",
            "draw_rounded_rectangle",
            "draw_text",
        }
    ),
    "supervision.utils.conversion": frozenset(
        {
            "cv2_to_pillow",
            "ensure_cv2_image_for_class_method",
            "ensure_cv2_image_for_standalone_function",
            "ensure_pil_image_for_class_method",
            "images_to_cv2",
            "pillow_to_cv2",
        }
    ),
    "supervision.utils.file": frozenset(
        {
            "SUPERVISION_CACHE_DIR",
            "NumpyJsonEncoder",
            "list_files_with_extensions",
            "read_json_file",
            "read_txt_file",
            "read_yaml_file",
            "save_json_file",
            "save_text_file",
            "save_yaml_file",
        }
    ),
    "supervision.utils.image": frozenset(
        {
            "DEFAULT_IMAGE_URL_CACHE_DIR",
            "ImageSink",
            "crop_image",
            "get_image_resolution_wh",
            "grayscale_image",
            "letterbox_image",
            "load_image_from_url",
            "resize_image",
            "scale_image",
            "tint_image",
        }
    ),
    "supervision.utils.image_window": frozenset({"ImageWindow", "MouseCallback"}),
    "supervision.utils.notebook": frozenset({"plot_image", "plot_images_grid"}),
    "supervision.utils.video": frozenset(
        {
            "FPSMonitor",
            "VideoInfo",
            "VideoSink",
            "get_video_frames_generator",
            "process_video",
        }
    ),
}


def _new_object(new_modules: tuple[str, ...], name: str) -> Any:
    """Return `name` from the first new module that defines it."""
    for module_name in new_modules:
        module = importlib.import_module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    raise AssertionError(f"{name} is defined in none of {new_modules}")


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
@pytest.mark.parametrize(
    ("old_module", "new_module"),
    [pytest.param(old, new[0], id=old) for old, new in SHIMS.items() if len(new) == 1],
)
def test_shim_warning_names_replacement_module(
    old_module: str, new_module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Point users to the replacement path when they access a legacy export."""
    spec = find_spec(old_module)
    assert spec is not None
    assert spec.loader is not None
    # A fresh module gets its own warning budget. Reloading retains the old budget.
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, old_module, module)
    spec.loader.exec_module(module)

    with pytest.warns(SupervisionWarnings, match=re.escape(f"`{new_module}`")):
        getattr(module, module.__all__[0])


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
class TestOldPathsForward:
    """Every old import path still resolves each public name to its new object."""

    @pytest.mark.parametrize(
        ("old_module", "new_modules"),
        [pytest.param(old, new, id=old) for old, new in SHIMS.items()],
    )
    def test_public_names_forward(
        self, old_module: str, new_modules: tuple[str, ...]
    ) -> None:
        """Each name in the old module's `__all__` matches the new module's object."""
        module = importlib.import_module(old_module)

        mismatches = [
            name
            for name in module.__all__
            if getattr(module, name) is not _new_object(new_modules, name)
        ]
        assert not mismatches

    @pytest.mark.parametrize("old_module", list(SHIMS))
    def test_legacy_names_stay_exported(self, old_module: str) -> None:
        """Keep every legacy public name listed and accessible at its old path."""
        expected = LEGACY_PUBLIC_NAMES[old_module]
        missing = object()

        module = importlib.import_module(old_module)

        assert set(module.__all__) >= expected
        assert all(getattr(module, name, missing) is not missing for name in expected)

    def test_loads_csv_sink_pickled_before_move(self) -> None:
        """A saved sink resolves its legacy class name and restores its state."""
        from supervision.io.csv_sink import CSVSink

        # Produced by pickling CSVSink("legacy.csv") with protocol 4 at 201ebf586.
        payload = (
            b"\x80\x04\x95\xa2\x00\x00\x00\x00\x00\x00\x00"
            b"\x8c$supervision.detection.tools.csv_sink\x94\x8c\x07CSVSink\x94"
            b"\x93\x94)\x81\x94}\x94(\x8c\tfile_name\x94\x8c\nlegacy.csv\x94"
            b"\x8c\x04file\x94N\x8c\x06writer\x94N\x8c\x0eheader_written\x94\x89"
            b"\x8c\x0bfield_names\x94]\x94\x8c\x14deferred_field_names\x94]\x94ub."
        )

        sink = pickle.loads(payload)  # noqa: S301

        assert type(sink) is CSVSink
        assert sink.file_name == "legacy.csv"

    def test_function_call_forwards_arguments(self) -> None:
        """A function called through its old path gets the same arguments."""
        from supervision.detection.shapes.boxes import clip_boxes
        from supervision.detection.utils.boxes import clip_boxes as old_clip_boxes

        xyxy = np.array([[-5.0, -5.0, 50.0, 50.0]])

        result = old_clip_boxes(xyxy, (20, 10))

        np.testing.assert_array_equal(result, clip_boxes(xyxy, (20, 10)))

    def test_class_builds_new_class(self) -> None:
        """A class named through its old path builds an instance of the new class."""
        from supervision.detection.compact_mask import CompactMask as OldCompactMask
        from supervision.detection.shapes.compact_mask import CompactMask

        masks = np.zeros((1, 4, 4), dtype=bool)
        masks[0, 1:3, 1:3] = True

        compact = OldCompactMask.from_dense(masks, np.array([[1, 1, 2, 2]]), (4, 4))

        assert isinstance(compact, CompactMask)

    def test_enum_member_is_new_member(self) -> None:
        """An enum member read through the old path is the new enum's member."""
        from supervision.detection.overlap.iou import OverlapMetric
        from supervision.detection.utils.iou import OverlapMetric as OldOverlapMetric

        assert OldOverlapMetric.IOU is OverlapMetric.IOU

    def test_line_zone_path_keeps_cross_product(self) -> None:
        """`cross_product`, which the old `line_zone` module exposed, still resolves."""
        from supervision.detection.line_zone import cross_product as old_cross_product
        from supervision.detection.zones.line_zone import cross_product

        assert old_cross_product is cross_product

    def test_split_module_names_reach_their_new_homes(self) -> None:
        """The split `internal` module forwards each name to the module that now holds
        it."""
        from supervision.detection._data import merge_data
        from supervision.detection.utils.internal import merge_data as old_merge_data

        data: list[dict[str, np.ndarray | list[Any]]] = [
            {"a": np.array([1])},
            {"a": np.array([2])},
        ]

        assert np.array_equal(old_merge_data(data)["a"], merge_data(data)["a"])
