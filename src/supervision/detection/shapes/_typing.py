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
    # Selects one row: an integer scalar (Python or NumPy), or a 0-d integer array.
    return isinstance(index, (int, np.integer)) or (
        # A 0-d array holds exactly one value; the type check comes first because
        # `.ndim` and `.dtype` exist only on arrays.
        isinstance(index, np.ndarray)
        and index.ndim == 0
        # Integer values only, so a 0-d boolean or float array is not a row index.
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
    # Expresses a boolean mask: a non-empty list whose items are all booleans.
    return (
        # Only a list; the checks below iterate it.
        isinstance(index, list)
        # Non-empty, because `all` is vacuously true for an empty list.
        and bool(index)
        # Every item is a Python or NumPy boolean, so integer lists stay row indices.
        and all(isinstance(item, (bool, np.bool_)) for item in index)
    )
