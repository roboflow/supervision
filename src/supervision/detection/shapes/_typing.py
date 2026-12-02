from __future__ import annotations

from typing import Any, TypeAlias, TypeGuard

import numpy as np
import numpy.typing as npt

_DetectionDataValueType: TypeAlias = npt.NDArray[np.generic] | list[Any]
_DetectionDataType: TypeAlias = dict[str, _DetectionDataValueType]
_MetadataType: TypeAlias = dict[str, Any]


def _is_scalar_row_index(
    index: object,
) -> TypeGuard[int | np.integer[Any] | npt.NDArray[np.integer[Any]]]:
    """Recognize integer indices that select a single row.

    Args:
        index: Candidate selector.

    Returns:
        True for Python integers (including bool), NumPy integer scalars, and
        zero-dimensional integer arrays.

    Example:
        ```pycon
        >>> _is_scalar_row_index(np.array(1))
        True
        >>> _is_scalar_row_index(np.array([1]))
        False

        ```
    """
    return isinstance(index, (int, np.integer)) or (
        isinstance(index, np.ndarray)
        and index.ndim == 0
        and np.issubdtype(index.dtype, np.integer)
    )


def _is_bool_list(index: object) -> TypeGuard[list[bool | np.bool_]]:
    """Recognize lists that express a boolean mask.

    Args:
        index: Candidate selector.

    Returns:
        True for a non-empty list containing only Python or NumPy booleans.

    Example:
        ```pycon
        >>> _is_bool_list([True, np.bool_(False)])
        True
        >>> _is_bool_list([])
        False

        ```
    """
    return (
        isinstance(index, list)
        and bool(index)
        and all(isinstance(item, (bool, np.bool_)) for item in index)
    )
