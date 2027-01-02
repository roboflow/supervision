"""Optional Nytro-accelerated vision geometry helpers for Supervision.

Zero hard dependency: if ``nytro`` is not installed, all helpers report unavailable and
callers fall back transparently to NumPy.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

_nytro_box_iou_matrix_f32: Callable[..., Any] | None = None
_nytro_nms_xyxy_f32: Callable[..., Any] | None = None
HAS_NYTRO_VISION = False

try:
    _vision_mod = importlib.import_module("nytro.stdlib.vision")
    _nytro_box_iou_matrix_f32 = getattr(_vision_mod, "box_iou_matrix_f32", None)
    _nytro_nms_xyxy_f32 = getattr(_vision_mod, "nms_xyxy_f32", None)
    HAS_NYTRO_VISION = (
        _nytro_box_iou_matrix_f32 is not None and _nytro_nms_xyxy_f32 is not None
    )
except Exception:  # pragma: no cover - optional acceleration
    _nytro_box_iou_matrix_f32 = None
    _nytro_nms_xyxy_f32 = None
    HAS_NYTRO_VISION = False


def box_iou_f32(
    boxes_true: npt.NDArray[np.number],
    boxes_detection: npt.NDArray[np.number],
) -> npt.NDArray[np.float32] | None:
    """Compute pairwise xyxy IoU matrix ``(N, M)`` float32 using Nytro when eligible.

    Returns ``None`` if Nytro is unavailable, inputs are empty/non-finite, masked arrays
    are passed, or 64-bit integer coordinates exceed float32/64 exact precision, so
    callers fall back cleanly to NumPy.
    """
    if not HAS_NYTRO_VISION or _nytro_box_iou_matrix_f32 is None:
        return None
    if isinstance(boxes_true, np.ma.MaskedArray) or isinstance(
        boxes_detection, np.ma.MaskedArray
    ):
        return None
    if boxes_true.ndim != 2 or boxes_detection.ndim != 2:
        return None
    if boxes_true.shape[1] != 4 or boxes_detection.shape[1] != 4:
        return None
    if boxes_true.shape[0] == 0 or boxes_detection.shape[0] == 0:
        return None
    # Guard small batches where Python wrapper overhead exceeds NumPy
    if boxes_true.shape[0] * boxes_detection.shape[0] < 256:
        return None
    # Preserve exactness for integer arrays > 2^24 (float32 mantissa)
    if np.issubdtype(boxes_true.dtype, np.integer) or np.issubdtype(
        boxes_detection.dtype, np.integer
    ):
        return None
    if boxes_true.dtype.kind not in "f" or boxes_detection.dtype.kind not in "f":
        return None
    a = np.ascontiguousarray(boxes_true, dtype=np.float32)
    b = np.ascontiguousarray(boxes_detection, dtype=np.float32)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    return cast(npt.NDArray[np.float32], _nytro_box_iou_matrix_f32(a, b))


def nms_xyxy_keep(
    boxes: npt.NDArray[np.number],
    scores: npt.NDArray[np.number],
    iou_threshold: float,
) -> npt.NDArray[np.intp] | None:
    """Class-agnostic greedy NMS returning kept indices in descending score order."""
    if not HAS_NYTRO_VISION or _nytro_nms_xyxy_f32 is None:
        return None
    if isinstance(boxes, np.ma.MaskedArray) or isinstance(scores, np.ma.MaskedArray):
        return None
    if boxes.ndim != 2 or boxes.shape[1] != 4 or boxes.shape[0] < 64:
        return None
    if boxes.dtype.kind != "f" or scores.dtype.kind != "f":
        return None
    b = np.ascontiguousarray(boxes, dtype=np.float32)
    s = np.ascontiguousarray(scores, dtype=np.float32)
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(s))):
        return None
    return np.asarray(_nytro_nms_xyxy_f32(b, s, float(iou_threshold)), dtype=np.intp)
