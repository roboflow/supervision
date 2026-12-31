from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from supervision.config import AREA_DATA_FIELD, ORIENTED_BOX_COORDINATES
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.masks import count_mask_pixels
from supervision.metrics.core import MetricTarget

if TYPE_CHECKING:
    from supervision.detection.core import Detections

SIZE_THRESHOLDS = (32**2, 96**2)


class ObjectSizeCategory(Enum):
    """Enum for object size categories based on area in pixels.

    Small: area < 32^2
    Medium: 32^2 <= area < 96^2
    Large: area >= 96^2

    Example:
        ```pycon
        >>> from supervision.metrics.utils.object_size import ObjectSizeCategory
        >>> ObjectSizeCategory.SMALL.value
        1
        >>> ObjectSizeCategory.MEDIUM.value
        2
        >>> ObjectSizeCategory.LARGE.value
        3

        ```
    """

    ANY = -1
    SMALL = 1
    MEDIUM = 2
    LARGE = 3


def get_object_size_category(
    data: npt.NDArray[np.number] | npt.NDArray[np.bool_],
    metric_target: MetricTarget,
) -> npt.NDArray[np.int_]:
    """Get the size category of an object. Distinguish based on the metric target.

    Args:
        data: The object data, shaped (N, ...).
        metric_target: Determines whether boxes, masks or
            oriented bounding boxes are used.

    Returns:
        The size category of each object, matching
        the enum values of ObjectSizeCategory. Shaped (N,).

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.metrics.core import MetricTarget
        >>> from supervision.metrics.utils.object_size import get_object_size_category
        >>> xyxy = np.array([
        ...     [0, 0, 10, 10],    # 100 (Small)
        ...     [0, 0, 50, 50],    # 2500 (Medium)
        ...     [0, 0, 100, 100]   # 10000 (Large)
        ... ])
        >>> get_object_size_category(xyxy, MetricTarget.BOXES)
        array([1, 2, 3])

        ```
    """
    if metric_target == MetricTarget.BOXES:
        bbox_data = cast(npt.NDArray[np.number], data)
        return get_bbox_size_category(bbox_data)
    if metric_target == MetricTarget.MASKS:
        mask_data = cast(npt.NDArray[np.bool_], data)
        return get_mask_size_category(mask_data)
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        obb_data = cast(npt.NDArray[np.number], data)
        return get_obb_size_category(obb_data)
    raise ValueError("Invalid metric type")


def get_bbox_size_category(xyxy: npt.NDArray[np.number]) -> npt.NDArray[np.int_]:
    """Get the size category of a bounding boxes array.

    Args:
        xyxy: The bounding boxes array shaped (N, 4).

    Returns:
        The size category of each bounding box, matching
        the enum values of ObjectSizeCategory. Shaped (N,).

    Raises:
        TypeError: If `xyxy` holds complex numbers.
        ValueError: If `xyxy` is not shaped (N, 4).

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.metrics.utils.object_size import get_bbox_size_category
        >>> xyxy = np.array([
        ...     [0, 0, 31, 31],    # 961 (Small)
        ...     [0, 0, 32, 32],    # 1024 (Medium)
        ...     [0, 0, 95, 95],    # 9025 (Medium)
        ...     [0, 0, 96, 96]     # 9216 (Large)
        ... ])
        >>> get_bbox_size_category(xyxy)
        array([1, 2, 2, 3])

        ```
    """
    _check_real_coordinates(xyxy)
    if np.issubdtype(xyxy.dtype, np.floating) and xyxy.dtype.itemsize > 8:
        # Preserve extended precision before subtracting large coordinates.
        if len(xyxy.shape) != 2 or xyxy.shape[1] != 4:
            raise ValueError("Bounding boxes must be shaped (N, 4)")
        width = xyxy[:, 2] - xyxy[:, 0]
        height = xyxy[:, 3] - xyxy[:, 1]
        return get_area_size_category(width * height)

    # Promote narrow floats before subtracting and multiplying.
    return get_area_size_category(_bbox_areas(xyxy))


def get_area_size_category(
    areas: npt.NDArray[np.number],
) -> npt.NDArray[np.int_]:
    """Get object size categories from per-detection pixel areas.

    Args:
        areas: One-dimensional pixel areas shaped (N,).

    Returns:
        The size category of each area, matching the enum values of
        :class:`~supervision.metrics.utils.object_size.ObjectSizeCategory`. Shaped (N,).

    Raises:
        ValueError: If `areas` is not one-dimensional.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.metrics.utils.object_size import get_area_size_category
        >>> get_area_size_category(np.array([100, 2500, 10000]))
        array([1, 2, 3])

        ```
    """
    if len(areas.shape) != 1:
        raise ValueError("Areas must be shaped (N,)")

    result = np.full(areas.shape, ObjectSizeCategory.ANY.value)
    sm, lg = SIZE_THRESHOLDS
    result[areas < sm] = ObjectSizeCategory.SMALL.value
    result[(areas >= sm) & (areas < lg)] = ObjectSizeCategory.MEDIUM.value
    result[areas >= lg] = ObjectSizeCategory.LARGE.value
    return result


def get_mask_size_category(
    mask: npt.NDArray[np.bool_] | CompactMask,
) -> npt.NDArray[np.int_]:
    """Get the size category of detection masks.

    Args:
        mask: The mask array shaped (N, H, W), or a
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`.

    Returns:
        The size category of each mask, matching
        the enum values of ObjectSizeCategory. Shaped (N,).

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.metrics.utils.object_size import get_mask_size_category
        >>> mask = np.zeros((3, 100, 100), dtype=bool)
        >>> mask[0, 0:10, 0:10] = True   # 100 (Small)
        >>> mask[1, 0:50, 0:50] = True   # 2500 (Medium)
        >>> mask[2, 0:100, 0:100] = True # 10000 (Large)
        >>> get_mask_size_category(mask)
        array([1, 2, 3])

        ```
    """
    if isinstance(mask, CompactMask):
        areas = mask.area
    else:
        if len(mask.shape) != 3:
            raise ValueError("Masks must be shaped (N, H, W)")
        # count_mask_pixels uses np.count_nonzero (no axis), which dispatches
        # to SIMD popcount over the bool buffer and is ~6x faster than the
        # vectorized np.sum(mask, axis=(1, 2)). Do not "simplify" back to
        # np.sum(axis=(1,2)); benchmark before reverting. dtype=np.int64 keeps
        # areas consistent across platforms (Windows NumPy defaults to int32).
        areas = count_mask_pixels(mask)

    result = np.full(areas.shape, ObjectSizeCategory.ANY.value)
    SM, LG = SIZE_THRESHOLDS
    result[areas < SM] = ObjectSizeCategory.SMALL.value
    result[(areas >= SM) & (areas < LG)] = ObjectSizeCategory.MEDIUM.value
    result[areas >= LG] = ObjectSizeCategory.LARGE.value
    return result


def _normalize_obb_corners(xyxyxyxy: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Return oriented boxes shaped ``(N, 4, 2)``, accepting flat ``(N, 8)``.

    Args:
        xyxyxyxy: Oriented box corners shaped ``(N, 4, 2)`` or ``(N, 8)``.

    Returns:
        Array of shape ``(N, 4, 2)`` preserving the input dtype.

    Raises:
        ValueError: If ``xyxyxyxy`` is not shaped ``(N, 4, 2)`` or ``(N, 8)``.

    Example:
        ```pycon
        >>> import numpy as np
        >>> _normalize_obb_corners(np.zeros((1, 8))).shape
        (1, 4, 2)

        ```
    """
    if xyxyxyxy.ndim == 2 and xyxyxyxy.shape[1] == 8:
        return xyxyxyxy.reshape(-1, 4, 2)
    if xyxyxyxy.ndim == 3 and xyxyxyxy.shape[1:] == (4, 2):
        return xyxyxyxy
    raise ValueError("Oriented bounding boxes must be shaped (N, 4, 2) or (N, 8)")


def get_obb_size_category(xyxyxyxy: npt.NDArray[np.number]) -> npt.NDArray[np.int_]:
    """Get the size category of an oriented bounding boxes array.

    Args:
        xyxyxyxy: The bounding boxes array shaped ``(N, 4, 2)`` or flat ``(N, 8)``.

    Returns:
        The size category of each bounding box, matching
        the enum values of ObjectSizeCategory. Shaped (N,).

    Raises:
        TypeError: If `xyxyxyxy` has a complex dtype.
        ValueError: If `xyxyxyxy` is not shaped ``(N, 4, 2)`` or ``(N, 8)``.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.metrics.utils.object_size import get_obb_size_category
        >>> obb = np.array([
        ...     [[0, 0], [10, 0], [10, 10], [0, 10]],   # 100 (Small)
        ...     [[0, 0], [50, 0], [50, 50], [0, 50]],   # 2500 (Medium)
        ...     [[0, 0], [100, 0], [100, 100], [0, 100]] # 10000 (Large)
        ... ])
        >>> get_obb_size_category(obb)
        array([1, 2, 3])
        >>> get_obb_size_category(obb.reshape(-1, 8))
        array([1, 2, 3])

        ```
    """
    _check_real_coordinates(xyxyxyxy)
    xyxyxyxy = _normalize_obb_corners(xyxyxyxy)

    coordinates: npt.NDArray[np.number] | npt.NDArray[np.object_]
    if np.issubdtype(xyxyxyxy.dtype, np.integer):
        # Object arithmetic keeps both the translated coordinates and shoelace
        # products exact when large terms nearly cancel.
        exact_coordinates = xyxyxyxy.astype(object)
        coordinates = exact_coordinates - exact_coordinates[:, :1]
    else:
        calculation_dtype = np.result_type(xyxyxyxy.dtype, np.float64)
        coordinates = xyxyxyxy.astype(calculation_dtype, copy=False)
        coordinates = coordinates - coordinates[:, :1]
    x = coordinates[:, :, 0]
    y = coordinates[:, :, 1]
    x1, x2, x3, x4 = x.T
    y1, y2, y3, y4 = y.T
    twice_areas = np.abs(
        (x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1)
        - (x2 * y1 + x3 * y2 + x4 * y3 + x1 * y4)
    )

    result = np.full(twice_areas.shape, ObjectSizeCategory.ANY.value)
    SM, LG = SIZE_THRESHOLDS
    result[twice_areas < 2 * SM] = ObjectSizeCategory.SMALL.value
    result[(twice_areas >= 2 * SM) & (twice_areas < 2 * LG)] = (
        ObjectSizeCategory.MEDIUM.value
    )
    result[twice_areas >= 2 * LG] = ObjectSizeCategory.LARGE.value
    return result


def _check_real_coordinates(coordinates: npt.NDArray[np.number]) -> None:
    """Reject complex coordinates, whose imaginary part an area would drop or fold in.

    Casting to float discards the imaginary part with only a `ComplexWarning`, and the
    shoelace formula's absolute value takes the complex modulus, so either way a complex
    box would be sized silently by a value it does not hold.

    Args:
        coordinates: Box corners, such as ``xyxy`` shaped ``(N, 4)`` or oriented box
            corners shaped ``(N, 4, 2)``. Only the dtype is checked.

    Raises:
        TypeError: If `coordinates` has a complex dtype.

    Example:
        ```pycon
        >>> _check_real_coordinates(np.array([[0, 0, 10, 10]]))
        >>> _check_real_coordinates(np.array([[0, 0, 10 + 1000j, 10 + 1000j]]))
        Traceback (most recent call last):
        ...
        TypeError: Box coordinates must be real-valued, got dtype complex128

        ```
    """
    if np.iscomplexobj(coordinates):
        raise TypeError(
            f"Box coordinates must be real-valued, got dtype {coordinates.dtype}"
        )


def _bbox_areas(xyxy: npt.NDArray[np.number]) -> npt.NDArray[np.float64]:
    """Pixel areas of axis-aligned boxes shaped ``(N, 4)``."""
    _check_real_coordinates(xyxy)
    if len(xyxy.shape) != 2 or xyxy.shape[1] != 4:
        raise ValueError("Bounding boxes must be shaped (N, 4)")
    if np.issubdtype(xyxy.dtype, np.integer):
        dtype = np.int64 if xyxy.dtype.itemsize < 8 else object
        coordinates = xyxy.astype(dtype)
        width = np.asarray(coordinates[:, 2] - coordinates[:, 0], dtype=np.float64)
        height = np.asarray(coordinates[:, 3] - coordinates[:, 1], dtype=np.float64)
    else:
        # Float16 products can overflow and narrowing longdouble can erase small
        # extents at large offsets. Subtract and multiply in at least float64.
        float_dtype = np.dtype(np.float64)
        if xyxy.dtype.kind == "f":
            float_dtype = np.promote_types(xyxy.dtype, float_dtype)
        coordinates_float = np.asarray(xyxy, dtype=float_dtype)
        width = coordinates_float[:, 2] - coordinates_float[:, 0]
        height = coordinates_float[:, 3] - coordinates_float[:, 1]
    return np.asarray(width * height, dtype=np.float64)


def _mask_areas(mask: npt.NDArray[np.bool_] | CompactMask) -> npt.NDArray[np.float64]:
    """Pixel areas of detection masks."""
    if isinstance(mask, CompactMask):
        return np.asarray(mask.area, dtype=np.float64)
    if len(mask.shape) != 3:
        raise ValueError("Masks must be shaped (N, H, W)")
    return np.asarray(count_mask_pixels(mask), dtype=np.float64)


def _obb_areas(xyxyxyxy: npt.NDArray[np.number]) -> npt.NDArray[np.float64]:
    """Pixel areas of oriented boxes shaped ``(N, 4, 2)`` or ``(N, 8)``."""
    _check_real_coordinates(xyxyxyxy)
    xyxyxyxy = _normalize_obb_corners(xyxyxyxy)
    if np.issubdtype(xyxyxyxy.dtype, np.integer):
        exact_coordinates = xyxyxyxy.astype(object)
        coordinates = exact_coordinates - exact_coordinates[:, :1]
    else:
        calculation_dtype = np.result_type(xyxyxyxy.dtype, np.float64)
        coordinates = xyxyxyxy.astype(calculation_dtype, copy=False)
        coordinates = coordinates - coordinates[:, :1]
    x = coordinates[:, :, 0]
    y = coordinates[:, :, 1]
    x1, x2, x3, x4 = x.T
    y1, y2, y3, y4 = y.T
    twice_areas = np.abs(
        (x1 * y2 + x2 * y3 + x3 * y4 + x4 * y1)
        - (x2 * y1 + x3 * y2 + x4 * y3 + x1 * y4)
    )
    return np.asarray(twice_areas, dtype=np.float64) / 2.0


def _read_area_metadata(
    detections: Detections,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]] | None:
    """Read explicit areas and mark the masked ones, which count as missing.

    Args:
        detections: The detections object.

    Returns:
        Areas shaped ``(N,)``, zero where they are masked, and a boolean array that is
        true for the masked rows. ``None`` when there is no area metadata.

    Raises:
        TypeError: If an area value cannot be converted to a number.
        ValueError: If area metadata is not numeric, one-dimensional, or aligned.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.config import AREA_DATA_FIELD
        >>> from supervision.detection.core import Detections
        >>> areas = np.ma.array([100.0, 1e12], mask=[False, True])
        >>> xyxy = np.array([[0, 0, 10, 10], [0, 0, 20, 20]])
        >>> detections = Detections(xyxy=xyxy, data={AREA_DATA_FIELD: areas})
        >>> areas, is_missing = _read_area_metadata(detections)
        >>> areas.tolist(), is_missing.tolist()
        ([100.0, 0.0], [False, True])

        ```
    """
    area_data = detections.data.get(AREA_DATA_FIELD)
    if area_data is None:
        return None
    is_missing = np.zeros(len(detections), dtype=bool)
    if isinstance(area_data, np.ma.MaskedArray):
        is_missing = np.ma.getmaskarray(area_data)
        area_data = area_data.filled(0)
    areas = np.asarray(area_data, dtype=np.float64)
    if len(areas.shape) != 1 or len(areas) != len(detections):
        raise ValueError(
            "Detection area metadata must be shaped (N,) and aligned with detections"
        )
    return areas, is_missing


def _geometry_areas(
    detections: Detections,
    metric_target: MetricTarget,
    rows: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.float64]:
    """Measure selected rows of the geometry required by the metric target.

    Args:
        detections: Detections providing the geometry.
        metric_target: Choose boxes, masks or oriented boxes.
        rows: Select specific rows, or use all rows when omitted.

    Returns:
        The selected areas in pixels squared.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.core import Detections
        >>> from supervision.metrics.core import MetricTarget
        >>> boxes = Detections(xyxy=np.array([[0, 0, 10, 4]]))
        >>> _geometry_areas(boxes, MetricTarget.BOXES).tolist()
        [40.0]

        ```
    """
    if metric_target == MetricTarget.BOXES:
        boxes = detections.xyxy if rows is None else detections.xyxy[rows]
        return _bbox_areas(boxes)
    if metric_target == MetricTarget.MASKS:
        mask = detections.mask
        if mask is None:
            raise ValueError("Detections mask is not available")
        return _mask_areas(mask if rows is None else mask[rows])
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        oriented_box_coordinates = detections.data.get(ORIENTED_BOX_COORDINATES)
        if oriented_box_coordinates is None:
            raise ValueError("Detections oriented bounding boxes are not available")
        corners = cast(npt.NDArray[np.number], np.asarray(oriented_box_coordinates))
        return _obb_areas(corners if rows is None else corners[rows])
    raise ValueError("Invalid metric type")


def get_detection_areas(
    detections: Detections, metric_target: MetricTarget = MetricTarget.BOXES
) -> npt.NDArray[np.float64]:
    """Return the per-detection area used for COCO size bucketing.

    Explicit area metadata takes precedence for every metric target. Geometry,
    mask, or oriented-box content remains the fallback when area metadata is
    absent, and for each row whose area is masked. Areas are returned as float64.
    :func:`~supervision.metrics.utils.object_size.get_detection_size_category`
    can compare a wider box area to its thresholds before rounding.

    Args:
        detections: The detections object.
        metric_target: Determines whether boxes, masks or oriented bounding
            boxes are used.

    Returns:
        Per-detection pixel areas shaped ``(N,)``.

    Raises:
        TypeError: If the box or oriented box coordinates used have a complex dtype.
        ValueError: If area metadata is malformed.
        ValueError: If the content required by ``metric_target`` is missing.
    """
    stored = _read_area_metadata(detections)
    if stored is None:
        return _geometry_areas(detections, metric_target)
    areas, is_missing = stored
    if is_missing.any():
        # Slice the requested geometry without revalidating unrelated detection fields.
        areas[is_missing] = _geometry_areas(detections, metric_target, rows=is_missing)
    return areas


def _geometry_size_category(
    detections: Detections,
    metric_target: MetricTarget,
    rows: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray[np.int_]:
    """Categorize selected rows of the geometry required by the metric target.

    Args:
        detections: Detections providing the geometry.
        metric_target: Choose boxes, masks or oriented boxes.
        rows: Select specific rows, or use all rows when omitted.

    Returns:
        The selected object-size category values.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.core import Detections
        >>> from supervision.metrics.core import MetricTarget
        >>> boxes = Detections(xyxy=np.array([[0, 0, 32, 32]]))
        >>> _geometry_size_category(boxes, MetricTarget.BOXES).tolist()
        [2]

        ```
    """
    if metric_target == MetricTarget.BOXES:
        boxes = detections.xyxy if rows is None else detections.xyxy[rows]
        return get_bbox_size_category(boxes)
    if metric_target == MetricTarget.MASKS:
        mask = detections.mask
        if mask is None:
            raise ValueError("Detections mask is not available")
        return get_mask_size_category(mask if rows is None else mask[rows])
    if metric_target == MetricTarget.ORIENTED_BOUNDING_BOXES:
        oriented_box_coordinates = detections.data.get(ORIENTED_BOX_COORDINATES)
        if oriented_box_coordinates is None:
            raise ValueError("Detections oriented bounding boxes are not available")
        # Keep the stored dtype so integer coordinates take the exact path.
        corners = cast(npt.NDArray[np.number], np.asarray(oriented_box_coordinates))
        return get_obb_size_category(corners if rows is None else corners[rows])
    raise ValueError("Invalid metric type")


def get_detection_size_category(
    detections: Detections, metric_target: MetricTarget = MetricTarget.BOXES
) -> npt.NDArray[np.int_]:
    """Get the size category of each detection.

    Explicit area metadata takes precedence for every metric target, matching
    COCO-style evaluation. Geometry, mask, or oriented-box content remains the
    fallback when area metadata is absent, and for each row whose area is masked.

    Args:
        detections: The detections object.
        metric_target: Determines whether boxes, masks or
            oriented bounding boxes are used.

    Returns:
        The size category of each bounding box, matching
        the enum values of ObjectSizeCategory. Shaped (N,).

    Raises:
        TypeError: If the box or oriented box coordinates used have a complex dtype.
        ValueError: If area metadata is not one-dimensional.
        ValueError: If area metadata is not aligned with the detections.

    Example:
        ```pycon
        >>> import numpy as np
        >>> from supervision.config import AREA_DATA_FIELD
        >>> from supervision.detection.core import Detections
        >>> detections = Detections(
        ...     xyxy=np.array([[0, 0, 10, 10]], dtype=np.float32),
        ...     data={AREA_DATA_FIELD: np.array([2500.0])},
        ... )
        >>> get_detection_size_category(detections)
        array([2])

        ```
    """
    stored = _read_area_metadata(detections)
    if stored is None:
        return _geometry_size_category(detections, metric_target)
    areas, is_missing = stored
    categories = get_area_size_category(areas)
    if is_missing.any():
        categories[is_missing] = _geometry_size_category(
            detections, metric_target, rows=is_missing
        )
    return categories
