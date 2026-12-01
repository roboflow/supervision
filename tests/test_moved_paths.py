from __future__ import annotations

import importlib
import inspect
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

        for name in module.__all__:
            forwarded = getattr(module, name)
            target = _new_object(new_modules, name)
            if inspect.isclass(target):
                assert forwarded.__name__ == target.__name__, name
            elif callable(target):
                assert inspect.signature(forwarded) == inspect.signature(target), name
            else:
                assert forwarded == target, name

    def test_function_call_forwards_arguments(self) -> None:
        """A function called through its old path gets the same arguments."""
        from supervision.detection.shapes.boxes import clip_boxes
        from supervision.detection.utils.boxes import clip_boxes as old_clip_boxes

        xyxy = np.array([[-5.0, -5.0, 50.0, 50.0]])

        result = old_clip_boxes(xyxy, (20, 10))

        np.testing.assert_array_equal(result, clip_boxes(xyxy, (20, 10)))

    def test_class_builds_the_new_class(self) -> None:
        """A class named through its old path builds an instance of the new class."""
        from supervision.detection.compact_mask import CompactMask as OldCompactMask
        from supervision.detection.shapes.compact_mask import CompactMask

        masks = np.zeros((1, 4, 4), dtype=bool)
        masks[0, 1:3, 1:3] = True

        compact = OldCompactMask.from_dense(masks, np.array([[1, 1, 2, 2]]), (4, 4))

        assert isinstance(compact, CompactMask)

    def test_enum_member_is_the_new_member(self) -> None:
        """An enum member read through the old path is the new enum's member."""
        from supervision.detection.overlap.iou import OverlapMetric
        from supervision.detection.utils.iou import OverlapMetric as OldOverlapMetric

        assert OldOverlapMetric.IOU is OverlapMetric.IOU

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
