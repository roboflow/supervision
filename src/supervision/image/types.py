from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
from PIL import Image


def _is_bgra(image: npt.NDArray[Any]) -> bool:
    """Identify a BGRA layout by shape alone.

    Args:
        image: Array to classify, of any dtype.

    Returns:
        True for arrays of shape `(H, W, 4)`.

    Example:
        ```pycon
        >>> _is_bgra(np.zeros((2, 3, 4), dtype=np.uint8))
        True
        >>> _is_bgra(np.zeros((2, 3, 1), dtype=np.uint8))
        False

        ```
    """
    return image.ndim == 3 and image.shape[2] == 4


ImageType = TypeVar("ImageType", npt.NDArray[np.uint8], Image.Image)
"""An image of type `np.ndarray` or `PIL.Image.Image`.

Unlike a `Union`, ensures the type remains consistent. If a function takes an
`ImageType` argument and returns an `ImageType`, when you pass an `np.ndarray`, you will
get an `np.ndarray` back.
"""
