"""Provide local map inputs and semantic model results for tutorial examples."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from tests.helpers import _FakeTensor

MAP_PATHS = {
    "<LABEL_MAP_NPY_PATH>": "labels.npy",
    "<DISPARITY_NPY_PATH>": "disparity.npy",
    "<RELATIVE_DEPTH_NPY_PATH>": "relative-depth.npy",
    "<NORMAL_MAP_NPY_PATH>": "normals.npy",
    "<GRADIENT_MAP_NPY_PATH>": "gradients.npy",
}


def semantic_labels(shape: tuple[int, int]) -> npt.NDArray[np.uint8]:
    """Make an integer class map with three adjacent regions."""
    columns = np.indices(shape)[1]
    return np.asarray(columns * 3 // shape[1], dtype=np.uint8)


def write_map_inputs(code: str, shape: tuple[int, int]) -> None:
    """Write maps only for the file placeholders used in a tutorial."""
    if not any(path in code for path in MAP_PATHS):
        return

    levels = np.linspace(0, 6, num=shape[0] * shape[1], dtype=np.float32).reshape(shape)
    normal = np.stack(
        (levels / 6, np.zeros_like(levels), np.ones_like(levels)), axis=-1
    )
    arrays: dict[str, np.ndarray] = {
        "<LABEL_MAP_NPY_PATH>": semantic_labels(shape),
        "<DISPARITY_NPY_PATH>": np.asarray(levels + 1),
        "<RELATIVE_DEPTH_NPY_PATH>": levels,
        "<NORMAL_MAP_NPY_PATH>": normal,
        "<GRADIENT_MAP_NPY_PATH>": levels,
    }
    for placeholder, filename in MAP_PATHS.items():
        if placeholder in code:
            np.save(Path(filename), arrays[placeholder])


def _encoded_png(values: npt.NDArray[np.uint8]) -> str:
    """Encode the grayscale map in Inference's transport format."""
    buffer = io.BytesIO()
    Image.fromarray(values).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def inference_semantic_result(shape: tuple[int, int]) -> dict[str, object]:
    """Return the encoded class and confidence maps parsed by the Inference adapter."""
    return {
        "predictions": {
            "segmentation_mask": _encoded_png(semantic_labels(shape)),
            "class_map": {1: "road", 2: "sky"},
            "confidence_mask": _encoded_png(np.full(shape, 224, dtype=np.uint8)),
        }
    }


class Tensor(_FakeTensor):
    """Provide the Tensor class name and detach call used by the adapter."""

    def detach(self) -> Tensor:
        """Return the map without gradient tracking."""
        return self
