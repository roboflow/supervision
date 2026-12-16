from __future__ import annotations

from typing import Any, TypeGuard

import numpy as np

from supervision.detection.shapes.compact_mask import CompactMask
from supervision.utils.internal import warn_deprecated


def _validate_xyxy(xyxy: Any) -> None:
    """Validate the shape and finite numeric values of xyxy coordinates.

    Raises ``ValueError`` when ``xyxy`` is not a two-dimensional array shaped
    ``(N, 4)`` or contains a non-finite or unsupported coordinate value.

    ```pycon
    >>> _validate_xyxy(np.array([[0, 0, 1, 1], [1, 1, 2, 2]]))

    ```
    """
    expected_shape = "(_, 4)"
    actual_shape = str(getattr(xyxy, "shape", None))
    is_valid = isinstance(xyxy, np.ndarray) and xyxy.ndim == 2 and xyxy.shape[1] == 4
    if not is_valid:
        raise ValueError(
            f"xyxy must be a 2D np.ndarray with shape {expected_shape}, but got shape "
            f"{actual_shape}"
        )

    try:
        contains_only_finite_values = np.isfinite(xyxy).all()
    except TypeError as error:
        raise ValueError(
            "xyxy must contain only finite numeric values (no NaN or inf)."
        ) from error

    if not contains_only_finite_values:
        raise ValueError(
            "xyxy must contain only finite numeric values (no NaN or inf)."
        )


def _validate_mask(mask: Any, n: int) -> None:
    if mask is None:
        return

    # Fast path: CompactMask only needs a length check.

    if isinstance(mask, CompactMask):
        if len(mask) != n:
            raise ValueError(f"mask must contain {n} masks, but got {len(mask)}")
        return

    expected_shape = f"({n}, H, W)"
    actual_shape = str(getattr(mask, "shape", None))
    actual_dtype = getattr(mask, "dtype", None)

    is_valid_shape = (
        isinstance(mask, np.ndarray) and len(mask.shape) == 3 and mask.shape[0] == n
    )
    if not is_valid_shape:
        raise ValueError(
            "mask must be a 3D np.ndarray with shape "
            + f"{expected_shape}, but got shape {actual_shape}"
        )
    if not np.issubdtype(actual_dtype, bool):
        warn_deprecated(
            f"A `Detections` object was created with a mask of type {actual_dtype}."
            " Masks of type other than `bool` are deprecated and may produce unexpected"
            " behavior. Starting from `supervision-0.28.0`, passing a mask with"
            " `dtype` different from `bool` to `Detections` will raise a `ValueError`"
            " during validation instead of being accepted with a warning. To migrate,"
            " please ensure your masks are boolean, for example by using"
            " `mask = np.array(..., dtype=bool)` or by converting existing masks with"
            " `mask = mask.astype(bool)` before creating the `Detections` object. If"
            " you did not create the mask manually, please report the issue to the"
            " `supervision` team."
        )


def _validate_detection_vector(name: str, value: Any, n: int) -> None:
    """Validate an optional per-detection field: 1D array with shape ``(n,)``.

    Args:
        name: Field name used in the error message, such as ``"class_id"``.
        value: The field value; ``None`` means the field is omitted.
        n: Number of detections.

    Raises:
        ValueError: If ``value`` is not ``None`` and not a ``np.ndarray`` of
            shape ``(n,)``.

    Example:
        ```pycon
        >>> _validate_detection_vector("class_id", np.array([0, 1]), 2)
        >>> _validate_detection_vector("class_id", None, 2)
        >>> _validate_detection_vector("class_id", np.array([0]), 2)
        Traceback (most recent call last):
        ...
        ValueError: class_id must be a 1D np.ndarray with shape (2,), but got shape (1,)

        ```
    """
    # Optional; when given, a 1D array with one entry per detection.
    is_valid = (
        # Omitted, which is allowed.
        value is None
        # A real NumPy array, checked before its `.shape` is compared.
        or (isinstance(value, np.ndarray) and value.shape == (n,))
    )
    if not is_valid:
        actual_shape = str(getattr(value, "shape", None))
        raise ValueError(
            f"{name} must be a 1D np.ndarray with shape ({n},), but got "
            f"shape {actual_shape}"
        )


def _validate_class_id(class_id: Any, n: int) -> None:
    """Validate detection class ids: 1D ``np.ndarray`` with shape ``(n,)``."""
    _validate_detection_vector("class_id", class_id, n)


def _validate_confidence(confidence: Any, n: int) -> None:
    """Validate detection-level confidence: 1D ``np.ndarray`` with shape ``(n,)``."""
    _validate_detection_vector("confidence", confidence, n)


def _validate_keypoint_confidence(confidence: Any, n: int, m: int) -> None:
    """Validate per-keypoint confidence: 2D ``np.ndarray`` with shape ``(n, m)``."""
    actual_shape = str(getattr(confidence, "shape", None))

    if confidence is not None:
        if not isinstance(confidence, np.ndarray) or confidence.ndim != 2:
            raise ValueError(
                f"keypoint_confidence must be a 2D np.ndarray with shape (n, m), but "
                f"got shape {actual_shape}"
            )
        if confidence.shape[0] != n:
            raise ValueError(
                f"keypoint_confidence first dimension must be {n}, "
                f"but got shape {actual_shape}"
            )
        if n > 0 and confidence.shape[1] != m:
            raise ValueError(
                f"keypoint_confidence second dimension must be {m}, but "
                f"got shape {actual_shape}"
            )


def _validate_tracker_id(tracker_id: Any, n: int) -> None:
    """Validate detection tracker ids: 1D ``np.ndarray`` with shape ``(n,)``."""
    _validate_detection_vector("tracker_id", tracker_id, n)


def _validate_data(data: dict[str, Any], n: int) -> None:
    for key, value in data.items():
        if isinstance(value, list):
            if len(value) != n:
                raise ValueError(f"Length of list for key '{key}' must be {n}")
        elif isinstance(value, np.ndarray):
            if value.ndim == 1 and value.shape[0] != n:
                raise ValueError(f"Shape of np.ndarray for key '{key}' must be ({n},)")
            elif value.ndim > 1 and value.shape[0] != n:
                raise ValueError(
                    f"First dimension of np.ndarray for key '{key}' must have size {n}"
                )
        else:
            raise ValueError(f"Value for key '{key}' must be a list or np.ndarray")


def _validate_xy(xy: Any, n: int, m: int) -> None:
    expected_shape = f"({n}, {m}, 2) or ({n}, {m}, 3)"
    actual_shape = str(getattr(xy, "shape", None))

    if not isinstance(xy, np.ndarray) or xy.ndim != 3 or xy.shape[2] not in (2, 3):
        raise ValueError(
            f"xy must be a 3D np.ndarray with shape {expected_shape}, but got shape "
            f"{actual_shape}"
        )


def _validate_visible(visible: Any, n: int, m: int) -> None:
    """Validate per-keypoint visibility mask.

    Expects a 2D bool ``np.ndarray`` with shape ``(n, m)``.
    """
    if visible is None:
        return
    actual_shape = str(getattr(visible, "shape", None))
    if not isinstance(visible, np.ndarray) or visible.ndim != 2:
        raise ValueError(
            "visible must be a 2D np.ndarray with shape (n, m), but "
            f"got shape {actual_shape}"
        )
    if visible.shape[0] != n:
        raise ValueError(
            f"visible first dimension must be {n}, but got shape {actual_shape}"
        )
    if n > 0 and visible.shape[1] != m:
        raise ValueError(
            f"visible second dimension must be {m}, but got shape {actual_shape}"
        )


def _validate_detections_fields(
    xyxy: Any,
    mask: Any,
    class_id: Any,
    confidence: Any,
    tracker_id: Any,
    data: dict[str, Any],
) -> None:
    _validate_xyxy(xyxy)
    n = len(xyxy)
    _validate_mask(mask, n)
    _validate_class_id(class_id, n)
    _validate_confidence(confidence, n)
    _validate_tracker_id(tracker_id, n)
    _validate_data(data, n)


def _validate_keypoints_fields(
    xy: Any,
    class_id: Any,
    confidence: Any,
    detection_confidence: Any = None,
    visible: Any = None,
    data: dict[str, Any] | None = None,
) -> None:
    n = len(xy)
    m = len(xy[0]) if len(xy) > 0 else 0
    _validate_xy(xy, n, m)
    _validate_class_id(class_id, n)
    _validate_keypoint_confidence(confidence, n, m)
    if detection_confidence is not None:
        _validate_confidence(detection_confidence, n)
    _validate_visible(visible, n, m)
    if data is not None:
        _validate_data(data, n)


def _is_integer(value: object) -> TypeGuard[int | np.integer[Any]]:
    """Return whether ``value`` is a Python or NumPy integer, excluding ``bool``.

    ``bool`` is a subclass of ``int``, so ``True`` would otherwise pass as a size of 1.
    ``np.timedelta64`` is a subclass of ``np.integer``, but a duration is not a size.

    Example:
        ```pycon
        >>> _is_integer(640), _is_integer(np.int64(640))
        (True, True)
        >>> _is_integer(True), _is_integer(640.0), _is_integer(np.timedelta64(7, "ns"))
        (False, False, False)

        ```
    """
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.timedelta64)
    )


def _validate_resolution(
    resolution: Any, *, name: str = "resolution_wh"
) -> tuple[int, int]:
    """Require two positive integer dimensions usable in floating-point scaling.

    Args:
        resolution: A `(width, height)` tuple of positive Python or NumPy integers.
            Python booleans are deprecated in `0.34.0` and raise `ValueError` in
            `0.37.0`. Until then, `True` becomes 1 and `False` becomes 0.
        name: Parameter name used in the warning and finite-float error message.

    Returns:
        The validated `(width, height)` tuple, with NumPy integers and `True`
        converted to Python integers.

    Raises:
        ValueError: If `resolution` is not a tuple of two positive integers, or a
            dimension overflows when converted to a float. Durations
            (`np.timedelta64`) and zero dimensions (including `False`) are invalid.
    """
    if not (isinstance(resolution, tuple) and len(resolution) == 2):
        message = f"""
            resolution must be a tuple of two integers, got
            {type(resolution)} with value {resolution}
            """
        raise ValueError(message)
    width, height = resolution
    if isinstance(width, bool) or isinstance(height, bool):
        warn_deprecated(
            f"Passing boolean dimensions in `{name}` is deprecated in `0.34.0` "
            "and will raise `ValueError` in `0.37.0`. Use positive integers instead."
        )
        width = int(width) if isinstance(width, bool) else width
        height = int(height) if isinstance(height, bool) else height
    if not (_is_integer(width) and _is_integer(height)):
        message = f"""
            Both elements in resolution must be integers.
            Got types ({type(width)}, {type(height)})
            """
        raise ValueError(message)
    # NumPy integers become Python ints; `int` subclasses stay as they are, so the
    # overflow check below still bypasses their overrides.
    w = int(width) if isinstance(width, np.integer) else width
    h = int(height) if isinstance(height, np.integer) else height
    if w <= 0 or h <= 0:
        raise ValueError(
            f"Both dimensions in resolution must be positive. Got ({w}, {h})."
        )
    # Call the base `int` conversion: a subclass may override `__float__` or
    # comparisons, and only the built-in conversion decides what overflows.
    try:
        int.__float__(w)
        int.__float__(h)
    except OverflowError:
        raise ValueError(
            f"Both dimensions in {name} must fit in finite floats."
        ) from None
    return w, h
