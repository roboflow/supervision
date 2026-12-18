from __future__ import annotations

import threading
import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from typing import TypeGuard

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision.config import (
    CLASS_HEADING_METADATA_FIELD,
    IMAGE_DIMENSIONS_METADATA_FIELD,
    KEYPOINTS_CLASS_NAME_DATA_FIELD,
    KEYPOINTS_XY_DATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    SOURCE_IMAGE_METADATA_FIELD,
)
from supervision.detection._data import (
    merge_metadata_lenient,
    metadata_values_equal,
)
from supervision.detection._keypoints import _named_joints
from supervision.detection.core import Detections
from supervision.detection.overlap.iou import (
    OverlapFilter,
    OverlapMetric,
    _validate_iou_threshold,
)
from supervision.detection.shapes.boxes import (
    _add_integer_offset,
    move_boxes,
    move_oriented_boxes,
)
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.detection.shapes.masks import move_masks
from supervision.image.ops import crop_image, get_image_resolution_wh
from supervision.image.types import ImageType
from supervision.utils.internal import SupervisionWarnings, warn_deprecated
from supervision.utils.iterables import create_batches
from supervision.validators import _is_integer


@runtime_checkable
class WindowedRasterDataset(Protocol):
    """Structural type for a rasterio-style dataset read window-by-window.

    Matched structurally by
    :func:`~supervision.detection.inference.inference_slicer._is_windowed_raster`
    rather than by import so `rasterio`
    stays an optional dependency — any object exposing these members works.
    `rasterio.io.DatasetReader` satisfies this protocol.
    """

    width: int
    height: int
    crs: object | None

    def read(self, window: Any) -> npt.NDArray[Any]: ...


def _is_windowed_raster(image: object) -> TypeGuard[WindowedRasterDataset]:
    """Duck-type check for a rasterio-style dataset that supports windowed reads.

    Avoids importing rasterio so it remains an optional dependency. numpy arrays and PIL
    images do not expose this combination of attributes.
    """
    # Windowed raster dataset; in-memory images take the whole-array crop path.
    return (
        # The windowed `read` that fetches one tile without loading the whole image.
        callable(getattr(image, "read", None))
        # CRS, width and height: a PIL image has no CRS, a NumPy array none of them.
        and hasattr(image, "crs")
        and hasattr(image, "width")
        and hasattr(image, "height")
    )


def _crop_slice(image: ImageType, offset: npt.NDArray[Any]) -> ImageType:
    """Crop a tile while preserving the input image type and channel order.

    Args:
        image: A NumPy array or Pillow image.
        offset: Tile bounds in `(x_min, y_min, x_max, y_max)` order.

    Returns:
        A NumPy array or Pillow image matching the input.

    Example:
        ```pycon
        >>> from PIL import Image
        >>> image = Image.new("RGB", (3, 2))
        >>> image.putpixel((1, 0), (10, 20, 30))
        >>> _crop_slice(image, np.array([1, 0, 3, 1])).getpixel((0, 0))
        (10, 20, 30)

        ```
    """
    tile: ImageType = crop_image(image=image, xyxy=offset)
    return tile


def _is_size_dimension(value: object) -> bool:
    """Check whether a value is supported in a size pair.

    Args:
        value: Candidate width or height.

    Returns:
        True for integer pixel counts, booleans and finite floats.

    Example:
        ```pycon
        >>> _is_size_dimension(float("inf"))
        False

        ```
    """
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return _is_integer(value) or isinstance(value, (bool, np.bool_))


def _normalize_size_pair(size: tuple[int, int], *, name: str) -> tuple[int, int]:
    """Normalize size pairs for stride arithmetic without rounding fractions.

    Args:
        size: Validated width and height.
        name: Parameter name for the deprecation warning.

    Returns:
        Python integers for integer pairs. Legacy pairs retain their values
        with NumPy booleans converted to Python booleans.

    Example:
        ```pycon
        >>> pair = _normalize_size_pair((np.int32(4), np.int64(2)), name="slice_wh")
        >>> pair, all(type(v) is int for v in pair)
        ((4, 2), True)

        ```
    """
    if _is_integer(size[0]) and _is_integer(size[1]):
        return int(size[0]), int(size[1])

    warn_deprecated(
        f"Passing booleans or tuple elements of type float for `{name}` is "
        "deprecated in `0.34.0` and will raise ValueError in `0.37.0`. "
        "Pass integer pixel counts instead."
    )
    # NumPy forbids subtracting two booleans when computing the stride.
    width, height = size
    return (
        bool(width) if isinstance(width, np.bool_) else width,
        bool(height) if isinstance(height, np.bool_) else height,
    )


def _differing_class_names(first: object, second: object) -> list[str]:
    """List classes whose frozen heading differs or appears in only one map."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return []
    # Keep each class named in either map unless both maps hold the same heading.
    return sorted(
        str(name)
        for name in first.keys() | second.keys()
        # The class appears in only one map: a heading added or removed.
        if name not in first
        or name not in second
        # Both maps name it, so indexing is safe; keep it when the headings differ.
        or not metadata_values_equal(first[name], second[name])
    )


def _validate_native_class_headings(detections_list: list[Detections]) -> None:
    """Reject native OBB slices whose frozen ``class_heading`` maps disagree.

    Every native slice is compared, empty ones included. Otherwise the lenient
    metadata merge would drop a conflicting map while keeping the native marker, or
    keep a non-empty slice's map and silently ignore an empty slice's contradiction.

    Args:
        detections_list: Per-slice detections in merge order.

    Raises:
        ValueError: If two native OBB slices carry different ``class_heading`` maps,
            including maps that differ only by a class present in one of them.
    """
    reference: tuple[int, object] | None = None
    for index, detections in enumerate(detections_list):
        if detections.metadata.get(NATIVE_OBB_DATA_FIELD) is not True:
            continue
        class_heading = detections.metadata.get(CLASS_HEADING_METADATA_FIELD)
        if reference is None:
            reference = (index, class_heading)
            continue
        reference_index, reference_heading = reference
        if metadata_values_equal(reference_heading, class_heading):
            continue
        # A missing or non-mapping policy has no per-class diff to name.
        differing = _differing_class_names(reference_heading, class_heading)
        differing_text = ", ".join(differing) or "entire map"
        message = (
            "InferenceSlicer cannot merge native OBB slices with conflicting "
            f"`class_heading` maps: slice {reference_index} has "
            f"{reference_heading!r}, slice {index} has {class_heading!r} "
            f"(differing classes: {differing_text}). Every slice must come from "
            "one model with the same frozen class capabilities."
        )
        raise ValueError(message)


def move_detections(
    detections: Detections,
    offset: npt.NDArray[Any],
    resolution_wh: tuple[int, int] | None = None,
    *,
    round_mask_offset: bool = False,
) -> Detections:
    """Translate detections by an offset, repositioning boxes, masks and key points.

    Packed ``keypoints_xy`` coordinates follow the box offset. Empty text or byte
    class names mark padding; without names, ``[0, 0]`` marks padding. Padding
    receives no offset, and invisible joints that are present still move.
    Integer coordinates and offsets produce ``int64`` when translated values
    fit, otherwise ``float64``; other inputs follow NumPy addition. Conversion
    to floating point can round large integers, including padding values. A
    payload without coordinates, such as ``[]``, is copied unchanged.

    Args:
        detections: Detections object to be moved. The input is left unchanged;
            a fresh copy is returned.
        offset: An array of shape `(2,)` containing offset values in the
            format `[dx, dy]`.
        resolution_wh: The width and height of the destination coordinate frame.
            Updates existing image-dimensions metadata and sets the desired mask
            resolution. Required for segmentation detections.
        round_mask_offset: Match rounded in-memory crops instead of truncating
            to raster window coordinates. Box offsets are unchanged.

    Returns:
        Repositioned Detections object.
    """
    if detections.mask is not None and resolution_wh is None:
        raise ValueError(
            "Resolution width and height are required for moving segmentation "
            "detections. This should be the same as (width, height) of image shape."
        )
    # Build a fresh Detections without first copying the dense mask stack, since
    # `move_masks` / `with_offset` immediately constructs a new relocated mask.
    moved_xyxy = move_boxes(xyxy=detections.xyxy.copy(), offset=offset)
    moved_data = {
        key: value.copy() if isinstance(value, np.ndarray) else list(value)
        for key, value in detections.data.items()
    }
    # Copy before updating so the caller's metadata dict is never mutated.
    moved_metadata = dict(detections.metadata)
    class_heading = moved_metadata.get(CLASS_HEADING_METADATA_FIELD)
    if isinstance(class_heading, dict):
        # Slices are compared on this map only after every callback has run, so
        # snapshot it before a callback reusing its result can change it in place.
        moved_metadata[CLASS_HEADING_METADATA_FIELD] = dict(class_heading)
    if resolution_wh is not None and IMAGE_DIMENSIONS_METADATA_FIELD in moved_metadata:
        moved_metadata[IMAGE_DIMENSIONS_METADATA_FIELD] = list(resolution_wh[::-1])
    if ORIENTED_BOX_COORDINATES in moved_data:
        moved_data[ORIENTED_BOX_COORDINATES] = move_oriented_boxes(
            xyxyxyxy=cast(npt.NDArray[np.number], moved_data[ORIENTED_BOX_COORDINATES]),
            offset=offset,
        )
    keypoints_xy = np.asarray(moved_data.get(KEYPOINTS_XY_DATA_FIELD, []))
    # No coordinates means nothing to move. A bare `[]` also lacks the xy axis the
    # offset broadcasts against, so the copied payload is kept as it is.
    if keypoints_xy.size > 0:
        present = ~(keypoints_xy == 0).all(axis=-1)
        keypoint_names = moved_data.get(KEYPOINTS_CLASS_NAME_DATA_FIELD)
        if keypoint_names is not None:
            present = _named_joints(np.asarray(keypoint_names, dtype=object))
        keypoint_offsets = np.where(present[..., None], offset, 0)
        moved_data[KEYPOINTS_XY_DATA_FIELD] = _add_integer_offset(
            keypoints_xy, keypoint_offsets
        )
    moved_mask: npt.NDArray[np.bool_] | CompactMask | None
    # Only masks follow the pixel grid. In-memory crops round, raster reads truncate.
    mask_offset = offset
    if detections.mask is not None and isinstance(offset[0], (float, np.floating)):
        if round_mask_offset:
            mask_offset = np.asarray(offset, dtype=np.float64).round()
        mask_offset = np.asarray(mask_offset, dtype=np.intp)
    if detections.mask is None:
        moved_mask = None
    elif isinstance(detections.mask, CompactMask):
        assert resolution_wh is not None
        # Snapshot callback-owned run arrays before the callback can reuse them.
        moved_mask = detections.mask[:].with_offset(
            dx=int(mask_offset[0]),
            dy=int(mask_offset[1]),
            new_image_shape=(resolution_wh[1], resolution_wh[0]),
        )
    else:
        assert resolution_wh is not None
        moved_mask = move_masks(
            masks=detections.mask, offset=mask_offset, resolution_wh=resolution_wh
        )
    return Detections(
        xyxy=moved_xyxy,
        mask=moved_mask,
        confidence=(
            detections.confidence.copy() if detections.confidence is not None else None
        ),
        class_id=(
            detections.class_id.copy() if detections.class_id is not None else None
        ),
        tracker_id=(
            detections.tracker_id.copy() if detections.tracker_id is not None else None
        ),
        data=moved_data,
        metadata=moved_metadata,
    )


class InferenceSlicer:
    """Perform tiled inference on large images by slicing them into overlapping patches.

    This class divides an input image into overlapping slices of configurable size
    and overlap, runs inference on each slice through a user-provided callback, and
    merges the resulting detections. The slicing process allows efficient processing
    of large images with limited resources while preserving detection accuracy via
    configurable overlap and post-processing of overlaps. Uses multi-threading for
    parallel slice inference.

    If only some non-empty slices provide ``tracker_id``, the slicer drops all
    tracker IDs before merging and emits a
    :class:`~supervision.utils.internal.SupervisionWarnings` warning once per
    instance. Empty slices are ignored when checking tracker ID consistency.

    Args:
        callback: Inference function called for each slice (or batch of slices).
            NumPy arrays and rasters yield NumPy tiles. Pillow images yield
            Pillow tiles. Receiving Pillow tiles is
            deprecated in ``0.34.0``. From ``0.37.0``, Pillow inputs will yield
            NumPy tiles (BGR for color images, two-dimensional for grayscale).
            To opt in now, pass the result of
            :func:`~supervision.image.conversion.pillow_to_cv2` to the slicer.

            When ``batch_size=1`` (default) the function receives a single
            tile and must return a single
            :class:`~supervision.detection.core.Detections`.

            When ``batch_size > 1`` the function receives a list of tiles and
            must return ``list[Detections]`` of the **same length** in the
            same order.
            A length mismatch or non-list return raises :exc:`ValueError`.

            The two signatures are **not interchangeable**: a callback written
            for ``batch_size=1`` will fail when ``batch_size > 1``, and vice
            versa.
        slice_wh: Positive slice size `(width, height)` in pixels. Pass a Python
            or NumPy integer to use the same size for both dimensions.
            For both ``slice_wh`` and ``overlap_wh``, scalar booleans and tuples
            containing booleans or finite floats are deprecated in ``0.34.0``
            and will raise :exc:`ValueError` in ``0.37.0``. Until then, validation
            and tile positions use the original values, including fractional
            offsets for boxes. Mask origins use integer pixel indices.
        overlap_wh: Non-negative overlap `(width, height)` in pixels, smaller
            than the slice in each dimension. A single Python or NumPy integer
            sets both dimensions.
        overlap_filter: Strategy to merge overlapping detections
            (`NON_MAX_SUPPRESSION`, `NON_MAX_MERGE`, or `KEEP_ALL`). Detections
            with `class_id` are filtered per class; detections without it are
            filtered class-agnostically. The default `NON_MAX_SUPPRESSION`
            and `NON_MAX_MERGE` require confidence scores. With `KEEP_ALL`,
            the callback may omit scores if it does so for every non-empty tile.
        iou_threshold: IoU threshold for overlap filtering, between 0 and 1
            inclusive. Values outside this range are deprecated in ``0.34.0``
            and will raise :exc:`ValueError` at construction in ``0.37.0``.
            Currently they raise only when filtering non-empty detections.
        overlap_metric: Metric to compute overlap (`IOU` or `IOS`).
        thread_workers: Number of threads for concurrent slice inference.
            Must be a positive integer. Supervision probes slices until it finds
            oriented bounding boxes (OBB) or a non-empty result. For OBB, it
            processes the remaining slices sequentially to avoid thread-safety
            issues in common OBB inference backends. For rasterio-style datasets,
            an internal lock serializes ``raster.read()`` calls even when
            model inference runs in parallel.
            Note: the first slice always runs synchronously
            regardless of this setting, so for grids with few slices
            (e.g. two-slice images) effective parallelism is reduced.
        compact_masks: If ``True``, dense ``(N, H, W)`` boolean mask
            arrays returned by the callback are immediately converted to a
            :class:`~supervision.detection.shapes.compact_mask.CompactMask`. This
            keeps masks in run-length-encoded form for the entire pipeline —
            merge, NMS, and annotation — avoiding the large ``(N, H, W)``
            allocations that cause OOM on high-resolution images with many
            objects. IoU and NMS are computed directly on the RLE crops
            without ever materialising a full ``(N, H, W)`` array.
            Defaults to ``False`` for backward compatibility.

            Dense masks are cropped to their foreground before relocation from tile
            coordinates to image coordinates. Masks returned in compact form keep
            their existing crops, clipped to the image as needed.
        batch_size: Number of slices passed to the callback per call.
            Defaults to ``1`` for a single tile. Set to ``> 1`` to pass a list
            of tiles instead.

            For GPU-backed models, prefer ``batch_size > 1`` with
            ``thread_workers=1``. A single batched forward pass is faster than
            concurrent single-image calls that compete for the same CUDA device,
            and avoids multiplying peak VRAM by ``thread_workers * batch_size``.
            Must be a positive integer.

    Raises:
        ValueError: If ``slice_wh`` or ``overlap_wh`` is a scalar float, contains
            non-finite or unsupported values, or has invalid dimensions.
        ValueError: If ``thread_workers`` is invalid.
        ValueError: If ``batch_size < 1``.
        ValueError: If the callback returns a non-list when ``batch_size > 1``.
        ValueError: If the callback returns a list whose length differs from the
            number of slices passed when ``batch_size > 1``.

    Example:
        ```python
        from supervision import _cv2 as cv2
        import supervision as sv
        from rfdetr import RFDETRMedium

        model = RFDETRMedium()

        def callback(tile):
            # Tiles are BGR slices of the image; RF-DETR expects RGB.
            return model.predict(tile[:, :, ::-1])

        slicer = sv.InferenceSlicer(callback, slice_wh=640, overlap_wh=100)

        image = cv2.imread("example.png")
        detections = slicer(image)
        ```

        ```python
        import supervision as sv
        from PIL import Image
        from ultralytics import YOLO

        model = YOLO("yolo11m.pt")

        def callback(tile):
            results = model(tile)[0]
            return sv.Detections.from_ultralytics(results)

        slicer = sv.InferenceSlicer(callback, slice_wh=640, overlap_wh=100)

        image = Image.open("example.png")
        detections = slicer(sv.pillow_to_cv2(image))
        ```

        ```python
        import rasterio
        import supervision as sv

        def callback(tile):  # tile is (H, W, C); select/convert bands as needed
            ...

        slicer = sv.InferenceSlicer(callback, slice_wh=640, overlap_wh=100)

        with rasterio.open("large_orthomosaic.tif") as dataset:
            detections = slicer(dataset)
        ```

        Passing an open rasterio dataset reads each tile lazily via a windowed
        read, so multi-GB GeoTIFFs never need to be loaded into memory at once.
        `rasterio` is an optional dependency installable via
        `pip install "supervision[geotiff]"`.

        Batch inference — pass multiple slices per callback call for GPU models
        that benefit from batched forward passes:

        ```pycon
        >>> import supervision as sv
        >>> # Batch callback: receives list[np.ndarray], returns list[Detections]
        >>> def batch_callback(tiles: list[np.ndarray]) -> list[sv.Detections]:
        ...     # Run your model on the batch; return one Detections per tile.
        ...     return [sv.Detections.empty() for _ in tiles]
        >>> slicer = sv.InferenceSlicer(
        ...     callback=batch_callback,
        ...     slice_wh=640,
        ...     overlap_wh=100,
        ...     batch_size=8,
        ...     thread_workers=1,  # recommended for GPU: batch not threads
        ... )
        >>> image = np.zeros((720, 1280, 3), dtype=np.uint8)
        >>> len(slicer(image))
        0

        ```
    """

    def __init__(
        self,
        callback: (
            Callable[[ImageType], Detections]
            | Callable[[list[npt.NDArray[Any]]], list[Detections]]
            | Callable[[list[Image.Image]], list[Detections]]
        ),
        slice_wh: int | tuple[int, int] = 640,
        overlap_wh: int | tuple[int, int] = 100,
        overlap_filter: OverlapFilter | str = OverlapFilter.NON_MAX_SUPPRESSION,
        iou_threshold: float = 0.5,
        overlap_metric: OverlapMetric | str = OverlapMetric.IOU,
        thread_workers: int = 1,
        compact_masks: bool = False,
        batch_size: int = 1,
    ):
        """Configure the callback, tile grid, concurrency and overlap filtering."""
        slice_wh_norm = self._normalize_slice_wh(slice_wh)
        overlap_wh_norm = self._normalize_overlap_wh(overlap_wh)

        self._validate_overlap(slice_wh=slice_wh_norm, overlap_wh=overlap_wh_norm)
        try:
            _validate_iou_threshold(iou_threshold)
        except ValueError:
            warn_deprecated(
                "Passing an `iou_threshold` outside [0, 1] to InferenceSlicer is "
                "deprecated in `0.34.0` and will raise ValueError at construction "
                "in `0.37.0`. Pass a threshold between 0 and 1 inclusive."
            )

        if thread_workers < 1:
            raise ValueError(
                "`thread_workers` must be a positive integer. "
                f"Received: {thread_workers}"
            )
        if batch_size < 1:
            raise ValueError(
                f"`batch_size` must be a positive integer. Received: {batch_size}"
            )

        self.slice_wh = slice_wh_norm
        self.overlap_wh = overlap_wh_norm
        self.iou_threshold = iou_threshold
        self.overlap_metric = OverlapMetric.from_value(overlap_metric)
        self.overlap_filter = OverlapFilter.from_value(overlap_filter)
        # The batch path narrows the callback separately in _run_callback_batch.
        self.callback = cast(
            Callable[[npt.NDArray[Any] | Image.Image], Detections], callback
        )
        self.thread_workers = thread_workers
        self.compact_masks = compact_masks
        self.batch_size = batch_size
        self._out_of_slice_bounds_warned: bool = False
        self._out_of_slice_bounds_lock = threading.Lock()
        self._dropped_metadata_warned: bool = False
        self._dropped_tracker_ids_warned: bool = False
        self._merge_warning_lock = threading.Lock()
        self._raster_read_lock = threading.Lock()

    def __call__(self, image: ImageType | WindowedRasterDataset) -> Detections:
        """Perform tiled inference on the full image and return merged detections.

        The first slice always runs synchronously so the output type can be
        inspected before committing to a threading strategy. Detections are
        merged in a deterministic order: the first slice is always at index 0,
        followed by any probe slices, then the remaining slices in source order.
        Empty slices or batches are probed synchronously until the output geometry
        is known. If oriented bounding boxes are detected, all remaining slices are
        processed sequentially and a
        :class:`~supervision.utils.internal.SupervisionWarnings` warning is emitted
        once per call, even with ``thread_workers=1``.

        A ``metadata`` key survives merging only when every non-empty slice
        carries it with an equal value. The first time a slicer instance drops
        keys because of missing or conflicting values, it emits a
        :class:`~supervision.utils.internal.SupervisionWarnings` warning naming
        those keys. Later merges can drop different keys without warning. The merged
        ``metadata`` dict returned is always freshly built, never the same
        dict object as any slice's own metadata.

        Existing ``image_dimensions`` metadata is updated to the full-image
        ``[height, width]`` when each slice's geometry is translated.
        If every slice is an empty native OBB result, its typed empty arrays and
        frozen ``class_heading`` map are retained in the merged result. Native OBB
        slices, empty ones included, must carry equal ``class_heading`` maps; a
        conflicting map, including one with a class the others lack, raises
        :exc:`ValueError` instead of being merged leniently.

        ``source_image`` is handled specially: it is
        removed from every slice before the lenient merge, then reattached
        afterward as a reference to ``image`` itself — not a copy, and not the
        per-slice tile — for in-memory input (array or PIL image); a windowed
        raster dataset has no full in-memory image to give back, so its result
        carries no ``source_image``. Because the stored value is a reference,
        mutating the returned ``metadata["source_image"]`` mutates the caller's
        own ``image``, and every
        :class:`~supervision.detection.core.Detections` derived from the result via
        :meth:`~supervision.detection.core.Detections.select`,
        :meth:`~supervision.detection.core.Detections.__getitem__`, or
        :meth:`~supervision.detection.core.Detections.with_nms` shares that same
        reference — a long-lived derived result (e.g. held across a video
        processing loop) keeps the full input frame alive.

        Callback results are left unchanged, including dense masks converted
        for ``compact_masks=True``, so sequential callbacks can reuse their output
        buffers.

        Args:
            image: The full image to run inference on. In addition to in-memory
                images (NumPy arrays or PIL images), this also accepts an open
                rasterio-style dataset. When a dataset is provided, each tile is
                read lazily via a windowed read instead of loading the whole image
                into memory, enabling tiled inference on multi-GB GeoTIFFs. Tiles
                read from a dataset preserve the source dtype (e.g. ``uint16`` for
                16-bit sensors) and keep every band; convert or select bands to
                the dtype/channels your model expects inside the callback.

        Returns:
            Merged detections across all slices.

        Raises:
            ValueError: If ``image`` is a rasterio-style dataset whose CRS is
                geographic (non-projected). Reproject to a projected CRS
                (e.g. with ``gdalwarp``) before calling.
            ValueError: If native OBB slices carry conflicting ``class_heading``
                maps.
            ValueError: If only some non-empty tiles have confidence scores,
                or if scores are missing when the overlap filter requires them.
            ValueError: If suppression or merging runs on non-empty detections
                with an ``iou_threshold`` outside ``[0, 1]``.
        """
        _, detections_list = self._run_slices(image)
        return self._merge_and_filter(detections_list, image)

    def predict_slices(
        self, image: ImageType | WindowedRasterDataset
    ) -> list[tuple[npt.NDArray[Any], Detections]]:
        """Run tiled inference and return per-slice detections before merging.

        Shares the same slicing, batching, threading, OBB fallback, compact mask,
        and windowed-raster handling as
        :meth:`~supervision.detection.inference.inference_slicer.InferenceSlicer.__call__`,
        without merging slices or applying overlap filtering. Returned pairs appear in
        deterministic source slice order regardless of thread completion order.

        Args:
            image: The full image or open ``rasterio``-style dataset to slice and
                run inference on.

        Returns:
            One ``(slice_xyxy, detections)`` pair per slice in source order,
            where ``slice_xyxy`` is a NumPy array of shape ``(4,)``
            ``[x_min, y_min, x_max, y_max]`` in full-image coordinates (integer
            when ``slice_wh`` and ``overlap_wh`` are integers, or floating-point
            for legacy float inputs) and ``detections`` holds that slice's
            :class:`~supervision.detection.core.Detections` translated into the
            full-image coordinate frame.

        Raises:
            ValueError: If ``image`` is a rasterio-style dataset whose CRS is
                geographic (non-projected).

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> def callback(tile: np.ndarray) -> sv.Detections:
            ...     return sv.Detections(xyxy=np.array([[2, 2, 10, 10]]))
            >>> slicer = sv.InferenceSlicer(
            ...     callback=callback, slice_wh=32, overlap_wh=0
            ... )
            >>> image = np.zeros((32, 64, 3), dtype=np.uint8)
            >>> slices = slicer.predict_slices(image)
            >>> [(box.tolist(), det.xyxy.tolist()) for box, det in slices]
            [([0, 0, 32, 32], [[2, 2, 10, 10]]), ([32, 0, 64, 32], [[34, 2, 42, 10]])]

            ```
        """
        offsets, detections_list = self._run_slices(image)
        return [
            (offset.copy(), det)
            for offset, det in zip(offsets, detections_list, strict=True)
        ]

    def _run_slices(
        self, image: ImageType | WindowedRasterDataset
    ) -> tuple[npt.NDArray[Any], list[Detections]]:
        """Execute callbacks across all slices and translate to full-image coords.

        Args:
            image: The full image or open ``rasterio``-style dataset to slice and
                run inference on.

        Returns:
            An ``(offsets, detections_list)`` tuple where ``offsets`` is a NumPy
            array of shape ``(N, 4)`` containing ``[x_min, y_min, x_max, y_max]``
            slice bounds in source order (integer or floating-point depending on
            ``slice_wh`` and ``overlap_wh``) and ``detections_list`` holds one
            :class:`~supervision.detection.core.Detections` per slice translated
            into full-image coordinates.

        Raises:
            ValueError: If ``image`` is a rasterio-style dataset whose CRS is
                geographic (non-projected).

        Example:
            ```pycon
            >>> import numpy as np
            >>> import supervision as sv
            >>> def callback(tile: np.ndarray) -> sv.Detections:
            ...     return sv.Detections(xyxy=np.array([[2, 2, 10, 10]]))
            >>> slicer = sv.InferenceSlicer(
            ...     callback=callback, slice_wh=32, overlap_wh=0
            ... )
            >>> image = np.zeros((32, 64, 3), dtype=np.uint8)
            >>> offsets, detections_list = slicer._run_slices(image)
            >>> offsets.tolist()
            [[0, 0, 32, 32], [32, 0, 64, 32]]
            >>> [det.xyxy.tolist() for det in detections_list]
            [[[2, 2, 10, 10]], [[34, 2, 42, 10]]]

            ```
        """
        if isinstance(image, Image.Image):
            warn_deprecated(
                "Receiving Pillow tiles in an InferenceSlicer callback is deprecated "
                "in `0.34.0`. From `0.37.0`, the callback will receive NumPy BGR "
                "tiles for color images. Pass `sv.pillow_to_cv2(image)` to the "
                "slicer to opt in now."
            )
        detections_list: list[Detections] = []
        resolution_wh = self._get_resolution_wh(image)

        offsets = self._generate_offset(
            resolution_wh=resolution_wh,
            slice_wh=self.slice_wh,
            overlap_wh=self.overlap_wh,
        )

        if self.batch_size > 1:
            remaining_batches = create_batches(offsets, self.batch_size)
            obb_detected = False
            # Empty batches cannot identify geometry, so keep probing as for slices.
            for offset_batch in remaining_batches:
                batch_results = self._run_callback_batch(image, offset_batch)
                detections_list.extend(batch_results)
                obb_detected = any(
                    ORIENTED_BOX_COORDINATES in det.data for det in batch_results
                )
                if obb_detected or any(len(det) > 0 for det in batch_results):
                    break
            if obb_detected:
                self._warn_obb_thread_workers("batches")
            if self.thread_workers == 1 or obb_detected:
                for offset_batch in remaining_batches:
                    detections_list.extend(
                        self._run_callback_batch(image, offset_batch)
                    )
            else:
                with ThreadPoolExecutor(max_workers=self.thread_workers) as executor:
                    # `Executor.map` yields in submission order, so batches stay in
                    # source order no matter which thread finishes first.
                    for batch_detections in executor.map(
                        partial(self._run_callback_batch, image), remaining_batches
                    ):
                        detections_list.extend(batch_detections)

            return offsets, detections_list

        first_offset = offsets[0]
        first_detections = self._run_callback(image, first_offset)
        detections_list.append(first_detections)

        remaining_offsets = offsets[1:]
        obb_detected = ORIENTED_BOX_COORDINATES in first_detections.data

        probe_index = 0
        if not obb_detected and len(first_detections) == 0:
            while probe_index < len(remaining_offsets):
                probe_offset = remaining_offsets[probe_index]
                probe_detections = self._run_callback(image, probe_offset)
                detections_list.append(probe_detections)
                probe_index += 1

                if ORIENTED_BOX_COORDINATES in probe_detections.data:
                    obb_detected = True
                    break

                if len(probe_detections) > 0:
                    break

        remaining_offsets = remaining_offsets[probe_index:]

        if obb_detected:
            self._warn_obb_thread_workers("slices")
        if self.thread_workers == 1 or obb_detected:
            for offset in remaining_offsets:
                detections_list.append(self._run_callback(image, offset))
        else:
            with ThreadPoolExecutor(max_workers=self.thread_workers) as executor:
                # `Executor.map` yields in submission order, so slices stay in
                # source order no matter which thread finishes first.
                detections_list.extend(
                    executor.map(partial(self._run_callback, image), remaining_offsets)
                )

        return offsets, detections_list

    def _merge_and_filter(
        self,
        detections_list: list[Detections],
        image: ImageType | WindowedRasterDataset,
    ) -> Detections:
        """Merge per-slice detections, apply the overlap filter, restore the source.

        The source image is attached only after filtering. Overlap filters propagate
        ``metadata`` forward untouched, so the output is identical either way — but
        ``NON_MAX_MERGE`` compares metadata values per merge group, and a whole
        ``(H, W, C)`` array compared once per group dominates the filter's runtime.

        Args:
            detections_list: Per-slice detections in full-image coordinates.
            image: The full image the slices were cut from.

        Returns:
            The merged, overlap-filtered detections.
        """
        merged, had_source_image = self._merge_slice_detections(detections_list, image)
        filtered = self._apply_overlap_filter(merged)
        if had_source_image:
            filtered.metadata[SOURCE_IMAGE_METADATA_FIELD] = image
        return filtered

    def _merge_slice_detections(
        self,
        detections_list: list[Detections],
        image: ImageType | WindowedRasterDataset,
    ) -> tuple[Detections, bool]:
        """Merge per-slice detections, reconciling their metadata leniently.

        Metadata keys that disagree across non-empty slices, or that only some
        non-empty slices carry, are dropped because slices can differ in per-tile
        metadata. The source image is the one such key worth recovering: when any
        slice carried it, the caller restores the full input image — array or PIL
        alike, but not a windowed raster, which has no full in-memory image to hand
        back. Each slicer instance warns only on the first merge that drops
        keys because of missing or conflicting values.

        Tracker IDs are dropped when their presence differs across non-empty slices.

        All-empty native OBB slices retain their metadata and one slice's typed
        empty schema so negative images keep their frozen ``class_heading`` map.
        Every native slice, empty or not, must carry an equal ``class_heading``
        map; a conflict raises :exc:`ValueError` rather than being merged leniently.

        Because the source image is restored wholesale, it is removed from every
        slice up front: leaving it in would make the lenient merge — and every
        downstream merge group of ``NON_MAX_MERGE`` — compare whole image arrays
        only to overwrite the result afterwards. Slices of a windowed raster drop
        the key too, and nothing restores it, so their result never exposes a tile
        as the full image.

        Args:
            detections_list: Per-slice detections in full-image coordinates.
            image: The full image the slices were cut from.

        Returns:
            The merged detections before overlap filtering, and whether any slice
            carried a source image that the caller should restore.

        Raises:
            ValueError: If native OBB slices carry conflicting ``class_heading``
                maps.
            ValueError: If non-empty slices disagree on score presence or lack
                scores required by the overlap filter.
        """
        # Check before the empty-slice filter below, which would hide an empty
        # native slice's contradicting class policy from the merge.
        _validate_native_class_headings(detections_list)
        metadata_slices = [d for d in detections_list if not d.is_empty()]
        confidence_presence = {d.confidence is not None for d in metadata_slices}
        requires_scores = self.overlap_filter != OverlapFilter.KEEP_ALL
        missing_required_scores = requires_scores and False in confidence_presence
        if len(confidence_presence) == 2 or missing_required_scores:
            raise ValueError(
                "The InferenceSlicer callback must provide confidence scores for "
                "every detection or omit them for all non-empty tiles. For detections "
                "without scores, set overlap_filter=sv.OverlapFilter.KEEP_ALL."
            )

        tracker_id_presence = {d.tracker_id is not None for d in metadata_slices}
        mixed_tracker_ids = len(tracker_id_presence) == 2
        if mixed_tracker_ids:
            # Merge requires uniform tracker ID presence. Both callback paths move
            # detections into fresh objects before passing them here.
            for d in detections_list:
                d.tracker_id = None

        # Empty native OBB slices become metadata slices; headings reach the merge.
        if (
            # Every slice is empty, and there is one, so `all` is not vacuously true.
            not metadata_slices
            and detections_list
            # Every slice is a native OBB negative; the merge still needs its metadata.
            and all(
                d.metadata.get(NATIVE_OBB_DATA_FIELD) is True for d in detections_list
            )
        ):
            metadata_slices = detections_list

        had_source_image = False
        for d in metadata_slices:
            if SOURCE_IMAGE_METADATA_FIELD in d.metadata:
                del d.metadata[SOURCE_IMAGE_METADATA_FIELD]
                had_source_image = True
        # A windowed raster has no full in-memory image to restore.
        had_source_image = had_source_image and not _is_windowed_raster(image)

        merged_metadata, dropped_keys = merge_metadata_lenient(
            [d.metadata for d in metadata_slices]
        )

        # `Detections.merge` would re-compare the same metadata and raise on the
        # conflicts just resolved, so hand it empty dicts and attach the result.
        for d in metadata_slices:
            d.metadata = {}
        merged = Detections.merge(detections_list=detections_list)
        if merged.is_empty() and metadata_slices:
            # Global merge discards empty schemas; native negatives still need theirs.
            merged = metadata_slices[0].select(slice(None))
        merged.metadata = merged_metadata

        self._warn_dropped_metadata(dropped_keys)
        if mixed_tracker_ids and not self._dropped_tracker_ids_warned:
            with self._merge_warning_lock:
                if not self._dropped_tracker_ids_warned:
                    self._dropped_tracker_ids_warned = True
                    warnings.warn(
                        "InferenceSlicer dropped tracker IDs because some non-empty "
                        "slices did not provide tracker_id.",
                        category=SupervisionWarnings,
                        stacklevel=2,
                    )

        return merged, had_source_image

    def _warn_dropped_metadata(self, dropped_keys: set[str]) -> None:
        """Warn once per slicer instance about metadata keys lost while merging."""
        if not dropped_keys or self._dropped_metadata_warned:
            return
        with self._merge_warning_lock:
            # Re-check under the lock so concurrent calls warn exactly once.
            if self._dropped_metadata_warned:
                return
            self._dropped_metadata_warned = True
            keys = ", ".join(sorted(dropped_keys))
            warnings.warn(
                "InferenceSlicer dropped metadata keys that were not identical "
                f"across the slices being merged: {keys}. "
                "If the value is genuinely per-detection, store it "
                "in `Detections.data` instead, which is merged per detection.",
                category=SupervisionWarnings,
                stacklevel=2,
            )

    def _get_resolution_wh(
        self, image: ImageType | WindowedRasterDataset
    ) -> tuple[int, int]:
        """Return ``(width, height)`` for the image, validating CRS for rasters."""
        if _is_windowed_raster(image):
            crs = image.crs
            if crs is not None and not getattr(crs, "is_projected", True):
                raise ValueError(
                    "InferenceSlicer requires a projected coordinate reference "
                    "system for pixel-space tiled inference on a raster dataset. "
                    f"The provided dataset uses a geographic CRS ({crs}). Reproject "
                    "it to a projected CRS (e.g. with `gdalwarp`) before slicing."
                )
            return (image.width, image.height)
        return get_image_resolution_wh(image)

    def _apply_overlap_filter(self, merged: Detections) -> Detections:
        """Apply the configured overlap filter strategy to merged detections.

        Detections without ``class_id``, such as OCR results, have no classes to keep
        apart, so the filter runs on them class-agnostically.
        """
        if self.overlap_filter == OverlapFilter.KEEP_ALL:
            return merged
        class_agnostic = merged.class_id is None
        if self.overlap_filter == OverlapFilter.NON_MAX_SUPPRESSION:
            return merged.with_nms(
                threshold=self.iou_threshold,
                class_agnostic=class_agnostic,
                overlap_metric=self.overlap_metric,
            )
        if self.overlap_filter == OverlapFilter.NON_MAX_MERGE:
            return merged.with_nmm(
                threshold=self.iou_threshold,
                class_agnostic=class_agnostic,
                overlap_metric=self.overlap_metric,
            )
        warnings.warn(
            f"Invalid overlap filter strategy: {self.overlap_filter}",
            category=SupervisionWarnings,
        )
        return merged

    @staticmethod
    def _warn_obb_thread_workers(unit: str) -> None:
        """Explain why oriented boxes require sequential inference."""
        warnings.warn(
            "InferenceSlicer detected oriented bounding boxes. "
            f"Remaining {unit} will be processed sequentially because many "
            "OBB inference backends are not thread-safe and can crash when "
            "shared across threads.",
            category=SupervisionWarnings,
            stacklevel=3,
        )

    def _warn_if_out_of_slice(
        self, detections: Detections, offset: npt.NDArray[Any]
    ) -> None:
        """Warn once per slicer when a callback returns boxes outside its slice.

        Callers skip this call when the warning was already emitted or the slice has
        no detections, so the lock is taken only while a warning is still possible.

        Args:
            detections: Callback output in slice coordinates.
            offset: Slice coordinates `(x_min, y_min, x_max, y_max)`.

        Example:
            ```pycon
            >>> slicer = InferenceSlicer(callback=lambda image: Detections.empty())
            >>> wide = Detections(xyxy=np.array([[0.0, 0.0, 900.0, 10.0]]))
            >>> with warnings.catch_warnings(record=True) as caught:
            ...     warnings.simplefilter("always")
            ...     slicer._warn_if_out_of_slice(wide, np.array([0, 0, 640, 640]))
            ...     slicer._warn_if_out_of_slice(wide, np.array([0, 0, 640, 640]))
            >>> len(caught)
            1

            ```
        """
        with self._out_of_slice_bounds_lock:
            # Re-check under the lock to ensure correctness with multiple threads.
            if self._out_of_slice_bounds_warned or len(detections) == 0:
                return
            slice_width = offset[2] - offset[0]
            slice_height = offset[3] - offset[1]
            x_exceeds = np.any(detections.xyxy[:, [0, 2]] > slice_width)
            y_exceeds = np.any(detections.xyxy[:, [1, 3]] > slice_height)
            x_negative = np.any(detections.xyxy[:, [0, 2]] < 0)
            y_negative = np.any(detections.xyxy[:, [1, 3]] < 0)
            # Out-of-slice coordinate: warn once; the callback may not use the slice.
            if x_exceeds or y_exceeds or x_negative or y_negative:
                self._out_of_slice_bounds_warned = True
                warnings.warn(
                    "Detections returned by the callback have coordinates outside "
                    "the slice bounds. This may be caused by the callback running "
                    "inference on the full image instead of the provided image "
                    "slice. Ensure your callback uses the input slice for "
                    "inference, not the original full-resolution image.",
                    category=SupervisionWarnings,
                    # Point at the caller of the callback runner, as before.
                    stacklevel=3,
                )

    def _run_callback(
        self, image: ImageType | WindowedRasterDataset, offset: npt.NDArray[Any]
    ) -> Detections:
        """Run detection callback on a sliced portion of the image and adjust
        coordinates.

        Args:
            image: The full image.
            offset: Coordinates `(x_min, y_min, x_max, y_max)` defining
                the slice region.

        Returns:
            Detections adjusted to the full image coordinate system.
        """
        if _is_windowed_raster(image):
            round_mask_offset = False
            x_min, y_min, x_max, y_max = (int(v) for v in offset)
            # rasterio tuple window: ((row_start, row_stop), (col_start, col_stop))
            window = ((y_min, y_max), (x_min, x_max))
            with self._raster_read_lock:
                bands = image.read(window=window)  # shape (channels, height, width)
            image_slice = np.ascontiguousarray(
                np.transpose(bands, (1, 2, 0))
            )  # -> (H, W, C)
            resolution_wh = (image.width, image.height)
        else:
            round_mask_offset = True
            image_slice = _crop_slice(image=image, offset=offset)
            resolution_wh = get_image_resolution_wh(image)

        detections = self.callback(image_slice)

        # Compact a dense mask the callback returned, when compact output is requested.
        if (
            # Compact output requested; otherwise masks pass through as returned.
            self.compact_masks
            # Only a dense NumPy mask; `CompactMask` is compact, `None` has nothing.
            and detections.mask is not None
            and isinstance(detections.mask, np.ndarray)
        ):
            slice_w, slice_h = get_image_resolution_wh(image_slice)
            compact_mask = CompactMask._from_dense_tight(
                detections.mask,
                image_shape=(slice_h, slice_w),
            )
            # A shallow copy preserves callback buffers without copying dense masks.
            detections = copy(detections)
            detections.mask = compact_mask

        # Fast-path: skip locking and bounds checking when the warning has already
        # been emitted or when there are no detections to inspect.
        needs_warning_check = (
            not self._out_of_slice_bounds_warned and len(detections) > 0
        )

        if needs_warning_check:
            self._warn_if_out_of_slice(detections, offset)
        detections = move_detections(
            detections=detections,
            offset=offset[:2],
            resolution_wh=resolution_wh,
            round_mask_offset=round_mask_offset,
        )
        return detections

    def _run_callback_batch(
        self,
        image: ImageType | WindowedRasterDataset,
        offsets: list[npt.NDArray[Any]],
    ) -> list[Detections]:
        """Run batch inference callback on multiple slices.

        Args:
            image: The full image or rasterio dataset.
            offsets: List of slice coordinates `(x_min, y_min, x_max, y_max)`.

        Returns:
            Detections adjusted to full-image coordinates, one per offset.
        """
        if _is_windowed_raster(image):
            round_mask_offset = False
            slices = []
            for offset in offsets:
                x_min, y_min, x_max, y_max = (int(v) for v in offset)
                window = ((y_min, y_max), (x_min, x_max))
                with self._raster_read_lock:
                    bands = image.read(window=window)
                slices.append(np.ascontiguousarray(np.transpose(bands, (1, 2, 0))))
            resolution_wh = (image.width, image.height)
        else:
            round_mask_offset = True
            slices = [_crop_slice(image=image, offset=offset) for offset in offsets]
            resolution_wh = get_image_resolution_wh(image)

        batch_callback = cast(
            Callable[[list[npt.NDArray[Any]] | list[Image.Image]], list[Detections]],
            self.callback,
        )
        detections_in_slices = batch_callback(slices)
        if not isinstance(detections_in_slices, list):
            raise ValueError(
                "Callback must return `list[Detections]` when `batch_size > 1`. "
                f"Got: {type(detections_in_slices)}"
            )
        if len(detections_in_slices) != len(offsets):
            raise ValueError(
                f"Callback returned {len(detections_in_slices)} Detections "
                f"for {len(offsets)} slices. Lengths must match."
            )

        if self.compact_masks:
            # A callback may retain both its result list and the detections in it.
            detections_in_slices = list(detections_in_slices)
            for index, (det, image_slice) in enumerate(
                zip(detections_in_slices, slices)
            ):
                if det.mask is not None and isinstance(det.mask, np.ndarray):
                    slice_w, slice_h = get_image_resolution_wh(image_slice)
                    compact_mask = CompactMask._from_dense_tight(
                        det.mask,
                        image_shape=(slice_h, slice_w),
                    )
                    det = copy(det)
                    det.mask = compact_mask
                    detections_in_slices[index] = det

        if not self._out_of_slice_bounds_warned:
            for det, offset in zip(detections_in_slices, offsets):
                if self._out_of_slice_bounds_warned or len(det) == 0:
                    continue
                self._warn_if_out_of_slice(det, offset)

        return [
            move_detections(
                detections=det,
                offset=offset[:2],
                resolution_wh=resolution_wh,
                round_mask_offset=round_mask_offset,
            )
            for det, offset in zip(detections_in_slices, offsets)
        ]

    @staticmethod
    def _normalize_slice_wh(
        slice_wh: int | tuple[int, int],
    ) -> tuple[int, int]:
        """Check positive slice dimensions before normalizing the pair."""
        if _is_integer(slice_wh) or isinstance(slice_wh, bool):
            if slice_wh <= 0:
                raise ValueError(
                    f"`slice_wh` must be a positive integer. Received: {slice_wh}"
                )
            return _normalize_size_pair((slice_wh, slice_wh), name="slice_wh")

        if isinstance(slice_wh, tuple) and len(slice_wh) == 2:
            width, height = slice_wh
            if _is_size_dimension(width) and _is_size_dimension(height):
                # Check raw values so a positive fraction remains valid.
                if width <= 0 or height <= 0:
                    raise ValueError(
                        f"`slice_wh` values must be positive. Received: {slice_wh}"
                    )
                return _normalize_size_pair(slice_wh, name="slice_wh")

        raise ValueError(
            "`slice_wh` must be an int or a tuple of two positive integers "
            "(slice_w, slice_h). "
            f"Received: {slice_wh}"
        )

    @staticmethod
    def _normalize_overlap_wh(
        overlap_wh: int | tuple[int, int],
    ) -> tuple[int, int]:
        """Check non-negative overlap dimensions before normalizing the pair."""
        if _is_integer(overlap_wh) or isinstance(overlap_wh, bool):
            if overlap_wh < 0:
                raise ValueError(
                    "`overlap_wh` must be a non negative integer. "
                    f"Received: {overlap_wh}"
                )
            return _normalize_size_pair((overlap_wh, overlap_wh), name="overlap_wh")

        if isinstance(overlap_wh, tuple) and len(overlap_wh) == 2:
            overlap_w, overlap_h = overlap_wh
            if _is_size_dimension(overlap_w) and _is_size_dimension(overlap_h):
                # A negative fraction must not become zero.
                if overlap_w < 0 or overlap_h < 0:
                    raise ValueError(
                        "`overlap_wh` values must be non negative. "
                        f"Received: {overlap_wh}"
                    )
                return _normalize_size_pair(overlap_wh, name="overlap_wh")

        raise ValueError(
            "`overlap_wh` must be an int or a tuple of two non negative integers "
            "(overlap_w, overlap_h). "
            f"Received: {overlap_wh}"
        )

    @staticmethod
    def _generate_offset(
        resolution_wh: tuple[int, int],
        slice_wh: tuple[int, int],
        overlap_wh: tuple[int, int],
    ) -> npt.NDArray[Any]:
        """Generate bounding boxes defining the coordinates of image slices with
        overlap.

        Args:
            resolution_wh: Image resolution `(width, height)`.
            slice_wh: Size of each slice `(width, height)`.
            overlap_wh: Overlap size between slices `(width, height)`.

        Returns:
            Array of shape `(num_slices, 4)` with each row as
                `(x_min, y_min, x_max, y_max)` coordinates for a slice.
        """
        slice_width, slice_height = slice_wh
        image_width, image_height = resolution_wh
        overlap_width, overlap_height = overlap_wh

        stride_x = slice_width - overlap_width
        stride_y = slice_height - overlap_height

        def _compute_axis_starts(
            image_size: int,
            slice_size: int,
            stride: int,
        ) -> list[int]:
            if image_size <= slice_size:
                return [0]

            if stride == slice_size:
                return list(np.arange(0, image_size, stride).tolist())

            last_start = image_size - slice_size
            starts: list[int] = list(np.arange(0, last_start, stride).tolist())
            if not starts or starts[-1] != last_start:
                starts.append(last_start)
            return starts

        x_starts = _compute_axis_starts(
            image_size=image_width,
            slice_size=slice_width,
            stride=stride_x,
        )
        y_starts = _compute_axis_starts(
            image_size=image_height,
            slice_size=slice_height,
            stride=stride_y,
        )

        x_min, y_min = np.meshgrid(x_starts, y_starts)
        x_max = np.clip(x_min + slice_width, 0, image_width)
        y_max = np.clip(y_min + slice_height, 0, image_height)

        offsets: npt.NDArray[Any] = np.stack(
            [x_min, y_min, x_max, y_max],
            axis=-1,
        ).reshape(-1, 4)

        return offsets

    @staticmethod
    def _validate_overlap(
        slice_wh: tuple[int, int],
        overlap_wh: tuple[int, int],
    ) -> None:
        overlap_w, overlap_h = overlap_wh
        slice_w, slice_h = slice_wh

        if overlap_w < 0 or overlap_h < 0:
            raise ValueError(
                "Overlap values must be greater than or equal to 0. "
                f"Received: {overlap_wh}"
            )

        if overlap_w >= slice_w or overlap_h >= slice_h:
            raise ValueError(
                "`overlap_wh` must be smaller than `slice_wh` in both dimensions "
                f"to keep a positive stride. Received overlap_wh={overlap_wh}, "
                f"slice_wh={slice_wh}."
            )
