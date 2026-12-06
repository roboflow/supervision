from __future__ import annotations

import importlib
import pickle
from typing import Any

import numpy as np
import pytest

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


def _new_object(new_modules: tuple[str, ...], name: str) -> Any:
    """Return `name` from the first new module that defines it."""
    for module_name in new_modules:
        module = importlib.import_module(module_name)
        if hasattr(module, name):
            return getattr(module, name)
    raise AssertionError(f"{name} is defined in none of {new_modules}")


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
