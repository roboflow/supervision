from __future__ import annotations

import base64
import binascii
import io
import logging
import operator
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, cast, overload

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision import _cv2 as cv2
from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.shapes._typing import _DetectionDataType
from supervision.detection.shapes.compact_mask import (
    _MAX_IMAGE_DIMENSION,
    CompactMask,
    _coco_rle_counts_to_array,
    _polygon_to_compact_mask,
    _rle_counts_int32,
)
from supervision.detection.shapes.converters import (
    _INT32_LIMITS,
    _mask_to_rle_counts,
    _rle_counts_to_image_mask,
    polygon_to_mask,
    rle_to_mask,
)
from supervision.utils.internal import _to_numpy

logger = logging.getLogger(__name__)

#: Grid pixels per run up to which decoding a whole RLE grid needs less memory than
#: sampling its runs. Decoding peaks near 2 bytes per pixel plus 9 per run, sampling
#: near 53 bytes per run.
_DENSE_DECODE_PIXELS_PER_RUN: int = 22


class _BoundedPrediction(dict):  # type: ignore[type-arg]
    """Prediction that carries exact `[x_min, y_min, x_max, y_max]` bounds.

    Only the library builds it, so no key of a caller's prediction can set a box.

    Example:
        ```pycon
        >>> row = _BoundedPrediction({"class": "a"}, [1.0, 2.0, 3.0, 4.0])
        >>> row["class"], row.bounds
        ('a', [1.0, 2.0, 3.0, 4.0])

        ```
    """

    def __init__(
        self, prediction: Mapping[str, Any], bounds: npt.NDArray[Any] | Sequence[float]
    ) -> None:
        """Copy `prediction` and remember its bounds."""
        super().__init__(prediction)
        self.bounds = bounds


def _full_image_xyxy(
    count: int,
    image_height: int,
    image_width: int,
    dtype: npt.DTypeLike = np.float64,
) -> npt.NDArray[Any]:
    """Return full-frame inclusive boxes for crop-free mask compaction."""
    return np.tile(
        np.array([[0, 0, image_width - 1, image_height - 1]], dtype=dtype),
        (count, 1),
    )


def _valid_rle_payload(prediction: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first valid RLE payload from ``rle`` then ``rle_mask``."""
    for key in ("rle", "rle_mask"):
        rle_data = prediction.get(key)
        if isinstance(rle_data, dict) and {"size", "counts"}.issubset(rle_data):
            return rle_data
    return None


def extract_ultralytics_masks(yolov8_results: Any) -> npt.NDArray[np.bool_] | None:
    """Extract boolean masks from Ultralytics results, cropping letterbox padding.

    Handles the case where the inference resolution differs from the original image
    shape by recovering the rounded letterbox content size, cropping its padding,
    and resizing each proto mask back to `orig_shape`. Thresholds at 0.5 to match
    Ultralytics' semantics and avoid dilating masks through float interpolation.

    Args:
        yolov8_results: Ultralytics results object with `.masks` and `.orig_shape`.

    Returns:
        Boolean array of shape `(N, H, W)` aligned with the detections, or `None`
        when no masks are present.
    """
    if not yolov8_results.masks:
        return None

    orig_shape = yolov8_results.orig_shape
    inference_shape = tuple(yolov8_results.masks.data.shape[1:])

    top, left = 0, 0
    bottom, right = inference_shape

    if inference_shape != orig_shape:
        gain = min(
            inference_shape[0] / orig_shape[0],
            inference_shape[1] / orig_shape[1],
        )
        # LetterBox rounds the resized content before splitting padding. An odd
        # padding pixel belongs to the bottom/right, not to the content crop.
        content_height = max(round(orig_shape[0] * gain), 1)
        content_width = max(round(orig_shape[1] * gain), 1)
        top = (inference_shape[0] - content_height) // 2
        left = (inference_shape[1] - content_width) // 2
        bottom = top + content_height
        right = left + content_width

    mask_maps = []
    masks = _to_numpy(yolov8_results.masks.data)
    for i in range(masks.shape[0]):
        mask = masks[i]
        mask = mask[top:bottom, left:right]

        if mask.shape != orig_shape:
            # Interpolate binary uint8 masks in float so resize cannot round
            # fractional pixels before the strict threshold.
            if mask.dtype == np.uint8:
                mask = mask.astype(np.float32)
            mask = cv2.resize(mask, (orig_shape[1], orig_shape[0])) > 0.5
        # At the original resolution, the existing binary mask needs no resize.

        mask_maps.append(mask)

    return cast(npt.NDArray[np.bool_], np.asarray(mask_maps, dtype=bool))


def extract_ultralytics_semantic_masks(
    ultralytics_results: Any,
) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.bool_]]:
    """Split an Ultralytics semantic class map into one mask per class present.

    `semantic_mask` holds one class ID per pixel at the original image size. Its
    labels are read as Ultralytics' `Results.summary` reads them: a single-class
    model writes `1` for its class over a `0` background, and IDs missing from
    `names`, such as the `255` that `classes` filtering writes, are ignored. On a
    model with 256 or more classes `255` is a real class ID, so pixels that
    `classes` filtering drops are read as that class, as in `Results.summary`.

    The class map is split here instead of through
    :meth:`~supervision.detection.core.Detections.from_semantic_segmentation`
    because that path copies the map to `int64`, collects one mask per class in a
    list before stacking them, and returns floating-point `xyxy`, which costs more
    time and memory on large maps and differs from the integer `xyxy` that
    :func:`~supervision.detection.shapes.converters.mask_to_xyxy` gives the other
    mask-only branch of
    :meth:`~supervision.detection.core.Detections.from_ultralytics`. It also keeps
    IDs missing from the class map under their number, where this helper skips
    them as `Results.summary` does.

    Args:
        ultralytics_results: Ultralytics results object with `.semantic_mask` and
            `.names`.

    Returns:
        Class IDs in ascending order and their boolean masks of shape `(N, H, W)`.

    Raises:
        ValueError: If `semantic_mask` is not a single-channel integer `(H, W)` map.
    """
    class_map = _require_integer_label_map(
        _to_numpy(ultralytics_results.semantic_mask.data), "semantic_mask"
    )
    names = ultralytics_results.names
    map_values = np.unique(class_map)
    if len(names) == 1:
        map_values = map_values[map_values == 1]
        class_ids = np.zeros(len(map_values), dtype=int)
    else:
        map_values = map_values[np.isin(map_values, list(names))]
        class_ids = map_values.astype(int)
    masks = class_map[np.newaxis] == map_values[:, np.newaxis, np.newaxis]
    return class_ids, masks


def _rle_run_lengths(
    counts: npt.NDArray[np.integer[Any]] | list[int] | str | bytes,
    mask_wh: tuple[int, int],
) -> npt.NDArray[np.int32]:
    """Read COCO RLE run lengths without decoding the mask they describe.

    Counts that do not encode the grid raise the errors of
    :func:`~supervision.detection.shapes.converters.rle_to_mask`.

    Example:
        ```pycon
        >>> _rle_run_lengths("52203", (4, 4)).tolist()
        [5, 2, 2, 2, 5]

        ```
    """
    try:
        if not isinstance(counts, (str, bytes)):
            # Read a mixed list as one array, the way the full decoder does.
            counts = np.asarray(counts)
        run_lengths = _coco_rle_counts_to_array(counts)
        covers_grid = int(np.sum(run_lengths, dtype=np.int64)) == (
            int(mask_wh[0]) * int(mask_wh[1])
        )
    except ValueError:
        covers_grid = False
    if covers_grid:
        return run_lengths
    # Counts that do not encode the grid raise the specific error of the full decoder.
    return _mask_to_rle_counts(rle_to_mask(counts, mask_wh))


def _nearest_sample_index(source_size: int, size: int) -> npt.NDArray[np.int64]:
    """Return the source index of each output index in an `INTER_NEAREST` resize.

    Applies the rule of ``cv2.resize`` to the output indices alone, where
    :func:`~supervision.detection.shapes.compact_mask._nearest_source_index` resizes
    an index ramp of the source length to read the same map.

    Example:
        ```pycon
        >>> _nearest_sample_index(7, 3).tolist()
        [0, 2, 4]

        ```
    """
    # OpenCV multiplies by the reciprocal of the size ratio. Its rounding differs
    # from `source_size / size`, which would pick another pixel for some sizes.
    step = 1 / (size / source_size)
    index: npt.NDArray[np.int64] = np.floor(np.arange(size) * step).astype(np.int64)
    np.minimum(index, source_size - 1, out=index)
    return index


def _sample_rle_mask(
    run_lengths: npt.NDArray[np.int32],
    mask_wh: tuple[int, int],
    image_wh: tuple[int, int],
) -> npt.NDArray[np.bool_]:
    """Decode RLE run lengths at the image size, reading only the sampled pixels.

    Equals decoding the whole grid and resizing it with ``cv2.INTER_NEAREST``.

    Args:
        run_lengths: Column-major run lengths covering the RLE grid.
        mask_wh: Width and height of the RLE grid in pixels.
        image_wh: Width and height of the output image in pixels.

    Returns:
        Boolean mask of shape ``(image_wh[1], image_wh[0])``.

    Example:
        ```pycon
        >>> runs = np.array([8, 8], dtype=np.int32)
        >>> _sample_rle_mask(runs, (4, 4), (2, 2)).tolist()
        [[False, True], [False, True]]

        ```
    """
    # Reject fractional sizes, as the full decoder does.
    mask_width, mask_height = map(operator.index, mask_wh)
    image_width, image_height = image_wh
    rows = _nearest_sample_index(mask_height, image_height)
    columns, repeats = np.unique(
        _nearest_sample_index(mask_width, image_width), return_counts=True
    )

    # Distinct sampled columns are visited in run order, so the end of each run
    # becomes the number of sampled pixels before it: every sampled column on its
    # left, plus the sampled rows above it when its own column is sampled.
    end_columns, end_rows = np.divmod(
        np.cumsum(run_lengths, dtype=np.int64), mask_height
    )
    columns_before = np.searchsorted(columns, end_columns, side="left")
    in_sampled_column = columns_before < np.searchsorted(
        columns, end_columns, side="right"
    )
    ends = columns_before * image_height + np.where(
        in_sampled_column, np.searchsorted(rows, end_rows, side="left"), 0
    )
    mask = _rle_counts_to_image_mask(
        _rle_counts_int32(np.diff(ends, prepend=0)), image_height, len(columns)
    )
    # A grid narrower than the image samples some columns more than once.
    return mask if len(columns) == image_width else np.repeat(mask, repeats, axis=1)


def _decode_rle_mask(
    counts: npt.NDArray[np.integer[Any]] | list[int] | str | bytes,
    mask_wh: tuple[int, int],
    image_wh: tuple[int, int],
) -> npt.NDArray[np.bool_]:
    """Decode COCO RLE counts into a dense mask, resized to the image if needed.

    A grid with more pixels than the image is decoded directly at the image size,
    unless its runs are so short that decoding the whole grid needs less memory. Besides
    the image, the memory used is therefore bounded by the number of runs, not by the
    grid size that a response states.

    Args:
        counts: Compressed or uncompressed COCO RLE counts.
        mask_wh: Width and height of the RLE grid in pixels.
        image_wh: Width and height of the output image in pixels, both positive.

    Returns:
        Boolean mask of shape ``(image_wh[1], image_wh[0])``.

    Raises:
        ValueError: If a dimension of the RLE grid is nonpositive or the counts
            do not encode that grid.

    Example:
        ```pycon
        >>> _decode_rle_mask([2, 2], (2, 2), (2, 2)).tolist()
        [[False, True], [False, True]]

        ```
    """
    # A zero-pixel RLE can pass the decoder's count check but cannot be resized.
    if min(mask_wh) <= 0:
        raise ValueError("COCO RLE mask dimensions must be positive.")
    # NumPy integer dimensions must not overflow the dense decoder's grid product.
    mask_wh = (operator.index(mask_wh[0]), operator.index(mask_wh[1]))
    grid_area = mask_wh[0] * mask_wh[1]
    image_area = int(image_wh[0]) * int(image_wh[1])
    if image_area < grid_area:
        run_lengths = _rle_run_lengths(counts, mask_wh)
        if grid_area > _DENSE_DECODE_PIXELS_PER_RUN * len(run_lengths):
            return _sample_rle_mask(run_lengths, mask_wh, image_wh)
        mask = _rle_counts_to_image_mask(run_lengths, mask_wh[1], mask_wh[0])
    else:
        mask = rle_to_mask(counts, mask_wh)
    if mask_wh != image_wh:
        # The decoder writes 0/1 bytes and nearest-neighbor sampling preserves them.
        mask = cv2.resize(
            src=mask.view(np.uint8),
            dsize=image_wh,
            interpolation=cv2.INTER_NEAREST,
        ).view(np.bool_)
    return mask


def _resolve_rle_mask(
    rle_data: dict[str, Any],
    image_height: int,
    image_width: int,
    compact_masks: bool,
) -> tuple[npt.NDArray[np.bool_] | CompactMask | None, dict[str, Any] | None]:
    """Resolve one RLE prediction into (mask, compact_pending).

    Args:
        rle_data: Validated COCO RLE dict with ``"size"`` and ``"counts"`` keys.
        image_height: Full-image height in pixels.
        image_width: Full-image width in pixels.
        compact_masks: Whether to return compact output: a deferred item for
            size-matched RLE, or a resized compact mask for other grids.

    Returns:
        ``(dense_mask, None)`` when compact output is disabled or any RLE or
        image side exceeds the run-space ceiling, for both size-matched and
        size-mismatched grids. For compact output within the ceiling, returns
        ``(compact_mask, None)`` after resizing or ``(None, rle_data)`` to defer
        a size-matched grid to the post-loop batch call. Returns
        ``(None, None)`` on decode failure, fractional counts included, so the
        caller can skip the mask.

    Raises:
        ValueError: If a valid dense RLE mask has to be resized to an image with
            a nonpositive dimension.
    """
    try:
        h, w = rle_data["size"]
        within_ceiling = max(h, w, image_height, image_width) <= _MAX_IMAGE_DIMENSION
        # Both compact decode paths enforce the ceiling. For larger grids, the
        # caller compacts the dense result full-frame.
        if compact_masks and within_ceiling:
            if (h, w) == (image_height, image_width):
                return None, rle_data
            compact = CompactMask.from_coco_rle(
                [rle_data], image_shape=(image_height, image_width), resize=True
            )
            return compact, None
        # An empty grid goes to the decoder as well, which rejects it before decoding.
        if min(image_height, image_width) > 0 or min(h, w) <= 0:
            mask = _decode_rle_mask(
                counts=rle_data["counts"],
                mask_wh=(w, h),
                image_wh=(image_width, image_height),
            )
            return mask, None
        # Malformed counts still produce box-only detections. Check the runs without
        # calling the dense decoder, because there is no valid output image to fill.
        encoded = rle_data["counts"]
        if not isinstance(encoded, (str, bytes)):
            # Infer mixed sequence dtypes before validating, just like dense decoding.
            encoded = np.asarray(encoded)
        counts = _coco_rle_counts_to_array(encoded)
        grid_area = operator.index(w) * operator.index(h)
        if int(np.sum(counts, dtype=np.int64)) != grid_area:
            raise ValueError("COCO RLE counts do not cover the expected grid.")
    except (ValueError, AssertionError, KeyError, TypeError, OverflowError) as exc:
        logger.warning(
            "Failed to decode RLE mask payload; falling back to box-only "
            "detection. Reason: %s",
            exc,
        )
        return None, None
    # Raised here because the handler above would turn it into a box-only detection.
    raise ValueError(
        "An RLE mask needs a positive image size, got width "
        f"{image_width} and height {image_height}."
    )


def _polygon_vertices(prediction: dict[str, Any]) -> npt.NDArray[np.float64] | None:
    """Read finite vertices, returning None when a value exceeds float64 range.

    Example:
        ```pycon
        >>> _polygon_vertices({"points": [{"x": 10**400, "y": 2}]}) is None
        True

        ```
    """
    coordinates = [[point["x"], point["y"]] for point in prediction["points"]]
    try:
        vertices = np.array(coordinates, dtype=np.float64)
    except OverflowError:
        # Oversized integers are finite but outside the pixel range. Still check
        # the remaining coordinates so an overflow cannot hide NaN or infinity.
        others = [v for pair in coordinates for v in pair if not isinstance(v, int)]
        if np.isfinite(np.asarray(others, dtype=np.float64)).all():
            return None
    else:
        if np.isfinite(vertices).all():
            return vertices
    raise ValueError(
        f"Polygon prediction of class {prediction['class']!r} has a "
        "vertex that is not a finite number."
    )


def _image_height_width(roboflow_result: dict[str, Any]) -> tuple[int, int]:
    """Return the response image `(height, width)`; only mask decoding needs it.

    Example:
        ```pycon
        >>> _image_height_width({"image": {"width": 640, "height": 480}})
        (480, 640)

        ```
    """
    image = roboflow_result["image"]
    return int(image["height"]), int(image["width"])


def _prediction_xyxy(prediction: Mapping[str, Any]) -> list[Any]:
    """Return the `[x_min, y_min, x_max, y_max]` box of one prediction.

    The box comes from the prediction's centre `x` and `y` and its `width` and
    `height`, unless the library attached exact bounds, which no centre box can
    always represent in floating point.

    Example:
        ```pycon
        >>> _prediction_xyxy({"x": 40, "y": 30, "width": 12, "height": 20})
        [34.0, 20.0, 46.0, 40.0]
        >>> _prediction_xyxy(_BoundedPrediction({}, [-1e308, 0.0, 1e308, 1.0]))
        [-1e+308, 0.0, 1e+308, 1.0]

        ```
    """
    if isinstance(prediction, _BoundedPrediction):
        return list(prediction.bounds)
    x = prediction["x"]
    y = prediction["y"]
    width = prediction["width"]
    height = prediction["height"]
    x_min = x - width / 2
    y_min = y - height / 2
    return [x_min, y_min, x_min + width, y_min + height]


def _log_partial_values(values: Sequence[Any], label: str) -> int:
    """Log when only some predictions carry `label`, and return how many lack it.

    Example:
        ```pycon
        >>> _log_partial_values([3, 4], "tracker_id"), _log_partial_values([], "mask")
        (0, 0)

        ```
    """
    # Identity check (`v is None`) is required when values may contain numpy arrays:
    # `None in values` triggers element-wise comparison and raises ValueError.
    missing = sum(v is None for v in values)
    if 0 < missing < len(values):
        logger.warning(
            "Partial %s in batch; dropping all to preserve alignment with xyxy.", label
        )
    return missing


def _all_present_or_none(
    values: list[Any],
    label: str,
    dtype: npt.DTypeLike,
) -> npt.NDArray[Any] | None:
    """Return `values` as one array, or `None` when any is missing, logging a partial
    batch.

    Example:
        ```pycon
        >>> _all_present_or_none([3, 4], "tracker_id", dtype=np.int64).tolist()
        [3, 4]
        >>> _all_present_or_none([], "tracker_id", dtype=np.int64) is None
        True

        ```
    """
    missing = _log_partial_values(values, label)
    if not values or missing > 0:
        return None
    return np.array(values, dtype=dtype)


def _decode_compact_masks(
    coco_rle_pending: list[tuple[int, Any, list[float]]],
    polygon_compact_map: dict[int, CompactMask],
    image_height: int,
    image_width: int,
    n_predictions: int,
) -> CompactMask | None:
    """Decode deferred COCO-RLE entries and merge with polygon compact masks.

    Attempts a single batched ``CompactMask.from_coco_rle`` call for all pending
    items to eliminate per-prediction call overhead on the happy path.  On any
    decode failure the call is retried per-prediction so that one malformed RLE
    payload does not abort the entire batch.

    Isolation note: this function isolates the *decode* step only.  If the
    per-prediction fallback still leaves some predictions without masks, the
    mixed-modality guard drops ALL masks to preserve alignment with ``xyxy``.

    Args:
        coco_rle_pending: Deferred COCO-RLE items collected during the prediction
            loop, each as ``(xyxy_idx, rle_dict, bbox)``.
        polygon_compact_map: Already-built compact masks keyed by ``xyxy_idx``:
            polygon masks and size-mismatched RLE resized to the image grid.
        image_height: Frame height in pixels.
        image_width: Frame width in pixels.
        n_predictions: Total number of accepted predictions; used by the
            mixed-modality alignment guard.

    Returns:
        A merged :class:`~supervision.detection.shapes.compact_mask.CompactMask` when
        all predictions that carry masks decoded successfully, or ``None``
        when no masks are present or the mixed-modality guard triggers.

    Examples:
        ```pycon
        >>> _decode_compact_masks([], {}, 1080, 1920, 5) is None
        True

        ```
    """
    coco_compact_map: dict[int, CompactMask] = {}
    if coco_rle_pending:
        pending_indices = [t[0] for t in coco_rle_pending]
        pending_rles = [t[1] for t in coco_rle_pending]
        pending_xyxy = np.array([t[2] for t in coco_rle_pending], dtype=np.float64)
        try:
            batch_cm = CompactMask.from_coco_rle(
                pending_rles, pending_xyxy, (image_height, image_width)
            )
            for local_idx, global_idx in enumerate(pending_indices):
                coco_compact_map[global_idx] = batch_cm[local_idx : local_idx + 1]
        except (ValueError, AssertionError, KeyError, TypeError, OverflowError) as exc:
            logger.warning(
                "Batch compact RLE decode failed (%s); retrying "
                "per-prediction for fault isolation.",
                exc,
            )
            for xyxy_idx, rle_dict, bbox in coco_rle_pending:
                try:
                    single_cm = CompactMask.from_coco_rle(
                        [rle_dict],
                        np.array([bbox], dtype=np.float64),
                        (image_height, image_width),
                    )
                    coco_compact_map[xyxy_idx] = single_cm[0:1]
                except (
                    ValueError,
                    AssertionError,
                    KeyError,
                    TypeError,
                    OverflowError,
                ) as per_exc:
                    logger.warning(
                        "Compact RLE decode failed for prediction at index %d; "
                        "falling back to box-only detection. Reason: %s",
                        xyxy_idx,
                        per_exc,
                    )
    all_compact = {**coco_compact_map, **polygon_compact_map}
    compact_parts: list[CompactMask] = [
        all_compact[i] for i in sorted(all_compact.keys())
    ]
    if 0 < len(compact_parts) < n_predictions:
        logger.warning(
            "Mixed-modality compact batch: %d of %d predictions carry masks; "
            "dropping all masks to preserve alignment with xyxy.",
            len(compact_parts),
            n_predictions,
        )
        compact_parts = []
    return CompactMask.merge(compact_parts) if compact_parts else None


@overload
def process_roboflow_result(
    roboflow_result: dict[str, Any],
    *,
    compact_masks: Literal[False] = False,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    npt.NDArray[np.bool_] | None,
    npt.NDArray[np.integer] | None,
    _DetectionDataType,
]: ...


@overload
def process_roboflow_result(
    roboflow_result: dict[str, Any],
    *,
    compact_masks: Literal[True],
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    CompactMask | None,
    npt.NDArray[np.integer] | None,
    _DetectionDataType,
]: ...


@overload
def process_roboflow_result(
    roboflow_result: dict[str, Any],
    *,
    compact_masks: bool,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    npt.NDArray[np.bool_] | CompactMask | None,
    npt.NDArray[np.integer] | None,
    _DetectionDataType,
]: ...


def process_roboflow_result(
    roboflow_result: dict[str, Any],
    *,
    compact_masks: bool = False,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating],
    npt.NDArray[np.integer],
    npt.NDArray[np.bool_] | CompactMask | None,
    npt.NDArray[np.integer] | None,
    _DetectionDataType,
]:
    """Parse a Roboflow API or Inference package result into detection arrays.

    The returned ``data`` dict always contains ``CLASS_NAME_DATA_FIELD`` as a
    string-dtype NumPy array. When ``predictions`` is empty, the array has
    shape ``(0,)`` with ``dtype=str``, preserving dtype contracts for callers
    that mix empty and non-empty results.

    Args:
        roboflow_result: Raw dict from the Roboflow REST API or the Inference
            package (after ``.dict()`` serialisation).
        compact_masks: When ``True``, return segmentation masks as
            :class:`~supervision.detection.shapes.compact_mask.CompactMask` instead of
            a dense boolean array when mask data is present.

    Returns:
        A 6-tuple of ``(xyxy, confidence, class_id, masks, tracker_ids, data)``
        where each array is aligned with the others. ``masks`` is ``None``
        when no predictions include mask data, or when only a subset do
        (mixed-modality batch) — in that case all masks are dropped to preserve
        alignment with ``xyxy``. Note: a single malformed polygon prediction
        (fewer than 3 points, or a vertex outside the ``float64`` range) in an
        otherwise fully-segmented batch causes all masks to be dropped from the
        result; the detection itself is kept as a box-only entry with a
        ``logger.warning``. When ``compact_masks=True``
        and masks are
        present, ``masks`` is a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask`; otherwise it
        is a dense boolean array. ``tracker_ids`` is ``None`` when no predictions
        carry a tracker ID, or when only a subset do (mixed batch) — in that case all
        tracker IDs are dropped to preserve alignment with ``xyxy``.

    Raises:
        ValueError: If a polygon prediction has a vertex that is not a finite
            number.
        ValueError: If an RLE mask has to be decoded into a dense mask of an image
            without pixels.

    Examples:
        ```pycon
        >>> from supervision.detection.inference.adapters import process_roboflow_result
        >>> result = {"predictions": [], "image": {"width": 100, "height": 100}}
        >>> _, _, _, _, _, data = process_roboflow_result(result)
        >>> data["class_name"].dtype.kind
        'U'

        ```
    """
    if not roboflow_result.get("predictions"):
        return (
            np.empty((0, 4), dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int64),
            None,
            None,
            {CLASS_NAME_DATA_FIELD: np.empty(0, dtype=str)},
        )

    xyxy: list[list[float]] = []
    confidence: list[float] = []
    class_id: list[int] = []
    class_name: list[str] = []
    masks: list[npt.NDArray[np.bool_] | None] = []
    # Deferred COCO-RLE processing: collect validated pairs here, then after the
    # loop attempt a single batched from_coco_rle call (happy path). If that batch
    # call fails, fall back to decoding each pending prediction individually for
    # fault isolation.
    _coco_rle_pending: list[tuple[int, Any, list[float]]] = []  # (xyxy_idx, rle, bbox)
    _polygon_compact_map: dict[int, CompactMask] = {}  # xyxy_idx → CompactMask
    tracker_ids: list[int | None] = []

    for prediction in roboflow_result["predictions"]:
        x_min, y_min, x_max, y_max = _prediction_xyxy(prediction)

        rle_data = _valid_rle_payload(prediction)
        mask: npt.NDArray[np.bool_] | None = None
        compact_mask: CompactMask | None = None
        if rle_data is not None:
            image_height, image_width = _image_height_width(roboflow_result)
            _resolved_mask, _pending = _resolve_rle_mask(
                rle_data, image_height, image_width, compact_masks
            )
            # A selected RLE takes precedence over points even if decoding fails.
            if isinstance(_resolved_mask, CompactMask):
                compact_mask = _resolved_mask
            elif _resolved_mask is not None:
                mask = _resolved_mask
                # Dense mask past the run-space ceiling; compact it full-frame.
                if compact_masks:
                    compact_mask = CompactMask.from_dense(
                        masks=mask[np.newaxis, ...],
                        xyxy=_full_image_xyxy(1, image_height, image_width),
                        image_shape=(image_height, image_width),
                    )
            xyxy_idx = len(xyxy)
            xyxy.append([x_min, y_min, x_max, y_max])
            class_id.append(prediction["class_id"])
            class_name.append(prediction["class"])
            confidence.append(prediction["confidence"])
            if compact_masks:
                if compact_mask is not None:
                    # The mask is already on the target image grid.
                    _polygon_compact_map[xyxy_idx] = compact_mask
                elif _pending is not None:
                    # Main COCO-RLE path: (h, w) == image size; defer to batch.
                    # Pass the detector bbox so each mask is cropped to it.
                    _coco_rle_pending.append(
                        (
                            xyxy_idx,
                            _pending,
                            [x_min, y_min, x_max, y_max],
                        )
                    )
            else:
                masks.append(mask)
            tracker_ids.append(prediction.get("tracker_id"))
        elif "points" not in prediction:
            xyxy.append([x_min, y_min, x_max, y_max])
            class_id.append(prediction["class_id"])
            class_name.append(prediction["class"])
            confidence.append(prediction["confidence"])
            masks.append(None)
            tracker_ids.append(prediction.get("tracker_id"))
        elif len(prediction["points"]) >= 3:
            image_height, image_width = _image_height_width(roboflow_result)
            vertices = _polygon_vertices(prediction)
            if vertices is None:
                # Both mask paths cast the rounded vertices to int32, which would
                # wrap or saturate this vertex and draw a different polygon.
                logger.warning(
                    "Invalid polygon prediction with a vertex outside the int32 "
                    "range; falling back to box-only detection."
                )
            else:
                # Round sub-pixel vertices before choosing the compact or clipped path.
                polygon = np.round(vertices)
                fits_int32 = np.all(
                    (polygon >= _INT32_LIMITS.min) & (polygon <= _INT32_LIMITS.max)
                )
            if vertices is not None and compact_masks and fits_int32:
                # Encodes the object's rounded vertex extent, not the frame. The
                # dense branch below crops to the rasterized pixels instead.
                compact_mask = _polygon_to_compact_mask(
                    vertices=vertices, resolution_wh=(image_width, image_height)
                )
            elif vertices is not None:
                mask = polygon_to_mask(
                    polygon, resolution_wh=(image_width, image_height)
                ).astype(bool)
                # Vertices beyond int32 skipped the compact path; compact the mask.
                if compact_masks:
                    # Derive the crop from the rasterized pixels.
                    compact_mask = CompactMask._from_dense_tight(
                        mask[np.newaxis, ...], image_shape=(image_height, image_width)
                    )
            xyxy_idx = len(xyxy)
            xyxy.append([x_min, y_min, x_max, y_max])
            class_id.append(prediction["class_id"])
            class_name.append(prediction["class"])
            confidence.append(prediction["confidence"])
            if compact_mask is not None:
                _polygon_compact_map[xyxy_idx] = compact_mask
            else:
                masks.append(mask)
            tracker_ids.append(prediction.get("tracker_id"))
        else:
            logger.warning(
                "Invalid polygon prediction with fewer than 3 points; falling back "
                "to box-only detection."
            )
            xyxy.append([x_min, y_min, x_max, y_max])
            class_id.append(prediction["class_id"])
            class_name.append(prediction["class"])
            confidence.append(prediction["confidence"])
            masks.append(None)
            tracker_ids.append(prediction.get("tracker_id"))

    xyxy_arr: npt.NDArray[np.floating] = (
        np.array(xyxy, dtype=np.float64) if len(xyxy) > 0 else np.empty((0, 4))
    )
    confidence_arr: npt.NDArray[np.floating] = (
        np.array(confidence, dtype=np.float64) if len(confidence) > 0 else np.empty(0)
    )
    class_id_arr: npt.NDArray[np.integer] = (
        np.array(class_id, dtype=np.int64)
        if len(class_id) > 0
        else np.empty(0, dtype=np.int64)
    )
    class_name_arr: npt.NDArray[np.str_] = (
        np.array(class_name) if len(class_name) > 0 else np.empty(0, dtype=str)
    )
    masks_arr: npt.NDArray[np.bool_] | CompactMask | None
    if not compact_masks:
        masks_arr = _all_present_or_none(masks, "mask", dtype=bool)
    elif _coco_rle_pending or _polygon_compact_map:
        masks_arr = _decode_compact_masks(
            _coco_rle_pending,
            _polygon_compact_map,
            *_image_height_width(roboflow_result),
            len(xyxy),
        )
    else:
        masks_arr = None
    tracker_id_arr: npt.NDArray[np.integer] | None = _all_present_or_none(
        tracker_ids, "tracker_id", dtype=np.int64
    )
    data: _DetectionDataType = {CLASS_NAME_DATA_FIELD: class_name_arr}

    return (
        xyxy_arr,
        confidence_arr,
        class_id_arr,
        masks_arr,
        tracker_id_arr,
        data,
    )


def _is_semantic_map_payload(value: Any) -> bool:
    """Tell a raw map (base64 string, array or tensor) from a result object."""
    return isinstance(value, (str, np.ndarray)) or hasattr(value, "cpu")


def _require_integer_label_map(
    array: npt.NDArray[Any], field: str
) -> npt.NDArray[np.integer]:
    """Return a class map unchanged, or raise unless it is an integer ``(H, W)`` map.

    A batched map would fail later while unpacking box coordinates, and a float map
    would silently lose fractional class IDs, so both are rejected up front.
    """
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(
            f"{field} must be a single-channel integer (H, W) array, got shape "
            f"{array.shape} and dtype {array.dtype}."
        )
    return cast(npt.NDArray[np.integer], array)


def _read_semantic_field(source: Any, field: str) -> Any:
    """Read a field from a dict or an attribute-style Inference response."""
    if isinstance(source, dict):
        return source.get(field)
    return getattr(source, field, None)


def read_semantic_result(
    segmentation_result: Any,
    class_map: dict[int, str] | dict[str, str] | None,
    confidence_mask: Any,
) -> tuple[Any, dict[int, str] | dict[str, str] | None, Any]:
    """Find the map, class names and confidence inside a semantic segmentation input.

    A raw map passes through. A Roboflow Inference result, or its ``predictions``,
    is read as a dict or as an object, because the HTTP client returns the former and
    ``model.infer`` the latter. Explicit arguments win over the result's own fields.

    Args:
        segmentation_result: A raw map, an Inference result or its ``predictions``.
        class_map: Explicit class names, or ``None`` to use the result's.
        confidence_mask: Explicit confidence map, or ``None`` to use the result's.

    Returns:
        ``(segmentation_mask, class_map, confidence_mask)``.

    Raises:
        ValueError: If the input is a list of results or holds no map.
    """
    if _is_semantic_map_payload(segmentation_result):
        return segmentation_result, class_map, confidence_mask
    if isinstance(segmentation_result, (list, tuple)):
        raise ValueError(
            "from_semantic_segmentation() operates on a single result at a time. You "
            "can retrieve it like so: result = model.infer(image)[0]"
        )
    predictions = _read_semantic_field(segmentation_result, "predictions")
    source = segmentation_result if predictions is None else predictions
    segmentation_mask = _read_semantic_field(source, "segmentation_mask")
    if segmentation_mask is None:
        raise ValueError(
            "Expected a semantic segmentation result holding 'segmentation_mask', a "
            "base64 PNG string, or an (H, W) integer array, got "
            f"{type(segmentation_result).__name__}."
        )
    if class_map is None:
        class_map = _read_semantic_field(source, "class_map")
    if confidence_mask is None:
        confidence_mask = _read_semantic_field(source, "confidence_mask")
    return segmentation_mask, class_map, confidence_mask


def decode_semantic_label_map(
    payload: Any, field: str, *, accept_one_bit: bool = True
) -> npt.NDArray[np.integer]:
    """Decode a semantic segmentation map into an ``(H, W)`` integer array.

    Args:
        payload: Base64 PNG string without a data-URI prefix, as Roboflow Inference
            returns it, or an ``(H, W)`` integer array or tensor.
        field: Name of the argument being decoded, used in error messages.
        accept_one_bit: Read 1-, 2-, and 4-bit grayscale PNGs as their stored
            sample values, so a one-bit PNG holds ``0`` and ``1``. Pass ``False``
            for maps on another scale, such as 8-bit confidence, where ``1`` would
            not mean the maximum.

    Returns:
        The map with its integer values unchanged, so class ids keep their meaning.

    Raises:
        ValueError: If the payload is not a string, array or tensor.
        ValueError: If a string payload is not valid base64.
        ValueError: If a decoded string payload is not a decodable PNG.
        ValueError: If the payload is not a single-channel integer ``(H, W)`` map.
    """
    if not _is_semantic_map_payload(payload):
        raise ValueError(
            f"{field} must be a base64 PNG string or an (H, W) integer array, got "
            f"{type(payload).__name__}."
        )
    if isinstance(payload, str):
        try:
            png_bytes = base64.b64decode(payload, validate=True)
        except binascii.Error as error:
            raise ValueError(
                f"{field} is not valid base64; pass the raw base64 PNG that Inference "
                "returns, without a data-URI prefix."
            ) from error
        try:
            with Image.open(io.BytesIO(png_bytes)) as image:
                if image.format != "PNG":
                    raise ValueError(f"{field} must be a PNG image.")
                image.load()
                array = np.asarray(image)
                if accept_one_bit:
                    # The PNG header (IHDR) stores bit depth and color type here.
                    # Pillow returns bool for 1-bit grayscale and expands 2- and
                    # 4-bit grayscale to 8-bit intensities. Recover the stored
                    # sample values, which are the class IDs; indexed-color PNGs
                    # already return their palette indices.
                    bit_depth, color_type = png_bytes[24:26]
                    # Grayscale only; indexed PNGs already return palette indices.
                    if color_type == 0:
                        # One-bit grayscale arrives as bool; keep the 0/1 values.
                        if bit_depth == 1:
                            array = array.astype(np.uint8)
                        # 2- and 4-bit grayscale arrives scaled to 8 bits; shift back.
                        elif bit_depth in (2, 4):
                            array = array >> (8 - bit_depth)
        except (OSError, SyntaxError) as error:
            raise ValueError(f"{field} is not a decodable PNG.") from error
    else:
        array = _to_numpy(payload)
    return _require_integer_label_map(array, field)


def _split_class_regions(
    class_mask: npt.NDArray[np.bool_], split_components: bool
) -> Iterator[tuple[list[int], npt.NDArray[np.bool_]]]:
    """Yield the ``(xyxy, crop_mask)`` regions one class contributes to a semantic map.

    Without ``split_components`` the whole class is one region. With it, each
    8-connected patch is its own region, ordered top to bottom and then left to
    right by the top-left corner of its box. Each region's mask covers only its
    inclusive box, so no full-size mask is allocated per region; the caller pastes
    or encodes the crop where its output needs it.

    Args:
        class_mask: Boolean ``(H, W)`` mask of every pixel of one class; not empty.
        split_components: Split the class into its connected patches.

    Yields:
        One ``(xyxy, crop_mask)`` pair per region: an integer pixel box and the
            region's mask inside that box, of shape ``(y2 - y1 + 1, x2 - x1 + 1)``.
            Without ``split_components`` the crop is a view of ``class_mask``.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.inference.adapters import _split_class_regions
        >>> mask = np.array([[True, False, True]])
        >>> [box for box, _ in _split_class_regions(mask, split_components=True)]
        [[0, 0, 0, 0], [2, 0, 2, 0]]

        ```
    """
    if not split_components:
        rows = np.flatnonzero(class_mask.any(axis=1))
        cols = np.flatnonzero(class_mask.any(axis=0))
        left, top = int(cols[0]), int(rows[0])
        right, bottom = int(cols[-1]), int(rows[-1])
        yield [left, top, right, bottom], class_mask[top : bottom + 1, left : right + 1]
        return

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        class_mask.astype(np.uint8), connectivity=8
    )
    # Label 0 is the background of the class mask; stats columns are
    # left, top, width, height, area. Comparing only the patch's box avoids
    # scanning the whole label image once per patch.
    for label in sorted(
        range(1, count), key=lambda each: (stats[each, 1], stats[each, 0])
    ):
        left, top, width, height = (int(value) for value in stats[label, :4])
        crop_mask = labels[top : top + height, left : left + width] == label
        yield [left, top, left + width - 1, top + height - 1], crop_mask


def _count_semantic_regions(
    label_map: npt.NDArray[np.integer],
    class_ids: npt.NDArray[np.integer],
    split_components: bool,
) -> int:
    """Count the regions each class contributes.

    This matches the output of
    :func:`~supervision.detection.inference.adapters._split_class_regions`.

    Knowing the count up front lets a dense output be allocated once, instead of
    stacking one full-size mask per region at the end. Patches are counted with the
    same 8-connectivity the split uses.

    Args:
        label_map: Per-pixel class ids, ``(H, W)``.
        class_ids: Class ids to count, each present in ``label_map``.
        split_components: Count every connected patch instead of one per class.

    Returns:
        The number of regions all ``class_ids`` produce together.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.inference.adapters import _count_semantic_regions
        >>> labels = np.array([[1, 0, 1]])
        >>> _count_semantic_regions(labels, np.array([1]), split_components=True)
        2

        ```
    """
    if not split_components:
        return len(class_ids)
    # Label 0 of each class mask is its background, not a patch.
    return sum(
        cv2.connectedComponents(
            (label_map == class_id).astype(np.uint8), connectivity=8
        )[0]
        - 1
        for class_id in class_ids
    )


def process_semantic_segmentation(
    segmentation_mask: Any,
    class_map: dict[int, str] | dict[str, str] | None,
    confidence_mask: Any,
    background_id: int | None,
    compact_masks: bool,
    split_components: bool = False,
) -> tuple[
    npt.NDArray[np.floating],
    npt.NDArray[np.floating] | None,
    npt.NDArray[np.integer],
    npt.NDArray[np.bool_] | CompactMask,
    _DetectionDataType,
]:
    """Split a semantic segmentation map into one mask per class id.

    The background id is dropped, class names come from ``class_map`` with the id
    as text when a class is not listed, and confidence is each entry's mean 8-bit
    ``confidence_mask`` over its mask pixels divided by 255. With ``split_components``
    each 8-connected patch of a class is its own entry, with the class's name and
    its own confidence, ordered by class id and then by the top-left corner of its
    box, top to bottom and then left to right.

    Args:
        segmentation_mask: Per-pixel class ids, see :func:`decode_semantic_label_map`.
        class_map: Maps a class id, as an integer or as text, to its name, or ``None``.
        confidence_mask: Per-pixel 8-bit confidence of the same shape, or ``None``.
        background_id: Class id to leave out, or ``None`` to keep every class.
        compact_masks: Return a
        :class:`~supervision.detection.shapes.compact_mask.CompactMask`
            built one detection at a time instead of a dense stack.
        split_components: Emit one entry per connected patch of each class instead of
            one per class.

    Returns:
        ``(xyxy, confidence, class_id, masks, data)`` aligned on the first axis;
            ``confidence`` is ``None`` without ``confidence_mask``. When no class
            remains every array is empty and ``masks`` keeps the requested kind.

    Raises:
        ValueError: If a map cannot be decoded.
        ValueError: If the two maps differ in shape.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> from supervision.detection.inference.adapters import (
        ...     process_semantic_segmentation,
        ... )
        >>> label_map = np.array([[0, 1, 1], [0, 2, 2]], dtype=np.uint8)
        >>> xyxy, _, class_id, masks, data = process_semantic_segmentation(
        ...     label_map, {"1": "road"}, None, 0, False
        ... )
        >>> class_id.tolist(), masks.shape, data["class_name"].tolist()
        ([1, 2], (2, 2, 3), ['road', '2'])

        ```
    """
    label_map = decode_semantic_label_map(segmentation_mask, "segmentation_mask")
    # Reject class IDs the int64 cast below would wrap into negative numbers.
    if (
        # Only unsigned maps can hold IDs above int64; signed ones always fit.
        np.issubdtype(label_map.dtype, np.unsignedinteger)
        # A full-map scan, so the dtype check above gates it.
        and np.any(label_map > np.iinfo(np.int64).max)
    ):
        raise ValueError("segmentation_mask class IDs must fit in int64.")
    # Normalize before comparing IDs: mixed uint64/int64 comparisons can lose precision.
    label_map = label_map.astype(np.int64, copy=False)
    confidence_map = None
    if confidence_mask is not None:
        confidence_map = decode_semantic_label_map(
            confidence_mask, "confidence_mask", accept_one_bit=False
        )
        if confidence_map.shape != label_map.shape:
            raise ValueError(
                "confidence_mask and segmentation_mask must have the same shape, got "
                f"{confidence_map.shape} and {label_map.shape}."
            )
        if np.any((confidence_map < 0) | (confidence_map > 255)):
            raise ValueError("confidence_mask values must be between 0 and 255.")
    # Inference keys class_map by text and Hugging Face id2label by integer.
    names_by_id = {str(key): name for key, name in (class_map or {}).items()}

    class_ids = np.unique(label_map)
    if background_id is not None:
        class_ids = class_ids[class_ids != background_id]
    data: _DetectionDataType = {CLASS_NAME_DATA_FIELD: np.array([], dtype=str)}
    if class_ids.size == 0:
        # Keep the requested output types so an empty frame needs no special case:
        # a zero-length mask of the requested kind, and confidence only with a map.
        empty_masks = np.zeros((0, *label_map.shape), dtype=bool)
        empty_result_masks: npt.NDArray[np.bool_] | CompactMask = empty_masks
        if compact_masks:
            empty_result_masks = CompactMask.from_dense(
                masks=empty_masks, xyxy=np.empty((0, 4)), image_shape=label_map.shape
            )
        empty_confidence = None
        if confidence_map is not None:
            empty_confidence = np.empty(0, dtype=np.float64)
        return np.empty((0, 4)), empty_confidence, class_ids, empty_result_masks, data

    boxes: list[list[int]] = []
    scores: list[float] = []
    entry_class_ids: list[int] = []
    # Dense output is allocated once at its final size and each region's crop is
    # pasted into it, so no per-region full-size mask is kept and then stacked.
    # Compact output encodes each crop as it is produced, like
    # CompactMask.from_dense would from a full-size mask.
    dense_masks: npt.NDArray[np.bool_] | None = None
    if not compact_masks:
        region_count = _count_semantic_regions(label_map, class_ids, split_components)
        dense_masks = np.zeros((region_count, *label_map.shape), dtype=bool)
    rles: list[npt.NDArray[np.int32]] = []
    crop_shapes: list[tuple[int, int]] = []
    offsets: list[tuple[int, int]] = []
    # The loop runs over class ids and their patches, never pixels.
    for class_id in class_ids:
        for box, crop_mask in _split_class_regions(
            label_map == class_id, split_components
        ):
            left, top, right, bottom = box
            crop = (slice(top, bottom + 1), slice(left, right + 1))
            if dense_masks is None:
                rles.append(_mask_to_rle_counts(crop_mask))
                crop_shapes.append((bottom - top + 1, right - left + 1))
                offsets.append((left, top))
            else:
                dense_masks[len(boxes)][crop] = crop_mask
            if confidence_map is not None:
                # Scoring inside the box keeps the cost at the box area per region,
                # not the whole map, and reads the same pixels in the same order.
                region_confidence = confidence_map[crop][crop_mask]
                scores.append(float(region_confidence.mean()) / 255.0)
            entry_class_ids.append(int(class_id))
            boxes.append(box)

    result_masks: npt.NDArray[np.bool_] | CompactMask
    if dense_masks is None:
        result_masks = CompactMask(
            rles,
            np.array(crop_shapes, dtype=np.int32),
            np.array(offsets, dtype=np.int32),
            label_map.shape,
        )
    else:
        result_masks = dense_masks
    confidence = np.array(scores, dtype=np.float64) if scores else None
    result_class_ids = np.array(entry_class_ids, dtype=class_ids.dtype)
    data[CLASS_NAME_DATA_FIELD] = np.array(
        [
            names_by_id.get(str(class_id), str(class_id))
            for class_id in result_class_ids
        ],
        dtype=str,
    )
    return (
        np.array(boxes, dtype=np.float64),
        confidence,
        result_class_ids,
        result_masks,
        data,
    )
