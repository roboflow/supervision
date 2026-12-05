"""Share the native OpenCV fixture and deterministic parity images."""

from __future__ import annotations

import importlib
from types import ModuleType

import numpy as np
import numpy.typing as npt
import pytest

from tests.helpers import requires_opencv as requires_opencv

PARITY_DTYPES = (np.uint8, np.uint16, np.int16, np.float32)
_CHANNEL_AXES = {"gray-2d": (), "gray-3d": (1,), "bgr": (3,), "bgra": (4,)}
PARITY_LAYOUTS = tuple(_CHANNEL_AXES)
_IMAGE_SIZES = ((1, 1), (17, 33), (65, 129))  # Width, height.


@pytest.fixture(scope="session")
def reference_cv2() -> ModuleType:
    """Return the native OpenCV module when importable."""
    try:
        return importlib.import_module("cv2")
    except (ImportError, OSError):
        pytest.skip(
            "OpenCV is required as the reference implementation for this test module"
        )


def _parity_images() -> list[tuple[str, str, npt.NDArray[np.generic]]]:
    """Generate every dtype, layout and size combination plus one strided view."""
    rng = np.random.default_rng(20261203)
    images: list[tuple[str, str, npt.NDArray[np.generic]]] = []
    for dtype in PARITY_DTYPES:
        for layout, channel_axes in _CHANNEL_AXES.items():
            for width, height in _IMAGE_SIZES:
                shape = (height, width, *channel_axes)
                if dtype is np.float32:
                    image = rng.random(shape, dtype=np.float32) * np.float32(1000)
                else:
                    info = np.iinfo(np.dtype(dtype).name)
                    image = rng.integers(
                        info.min, info.max, shape, dtype=dtype, endpoint=True
                    )
                images.append(
                    (f"{dtype.__name__}-{layout}-{width}x{height}", layout, image)
                )

    # 129 rows cross both strip heights and 129x129x4 exceeds the blend LUT cutoff.
    wide = rng.integers(0, 256, (129, 258, 4), dtype=np.uint8)
    images.append(("uint8-bgra-129x129-strided", "bgra", wide[:, ::2]))
    return images


PARITY_IMAGES = _parity_images()
