"""Test tiled inference and translation of per-tile detections."""

import threading
import warnings
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from supervision.config import (
    KEYPOINTS_CLASS_NAME_DATA_FIELD,
    KEYPOINTS_VISIBLE_DATA_FIELD,
    KEYPOINTS_XY_DATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    SOURCE_IMAGE_METADATA_FIELD,
)
from supervision.detection.core import Detections
from supervision.detection.inference.inference_slicer import (
    InferenceSlicer,
    move_detections,
)
from supervision.detection.overlap.iou import OverlapFilter
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.image.types import ImageType
from supervision.key_points.core import KeyPoints
from supervision.utils.internal import SupervisionWarnings


@pytest.fixture(params=["axis-aligned", "native-obb"])
def tracker_tile(request: pytest.FixtureRequest) -> Detections:
    """Provide one detection in either geometry for the tracker ID test."""
    if request.param == "axis-aligned":
        return Detections(xyxy=np.array([[4, 5, 12, 11]]))
    return Detections.from_inference(
        {
            "task_type": "oriented-object-detection",
            "class_heading": {"plane": True},
            "image": {"width": 32, "height": 32},
            "predictions": [
                {
                    "obb": [8.0, 8.0, 8.0, 6.0, 0.0],
                    "class": "plane",
                    "class_id": 7,
                    "confidence": 0.8,
                    "heading": True,
                    "detection_id": "plane-0",
                }
            ],
        }
    )


@pytest.mark.parametrize(
    ("second_tracker_id", "expected_tracker_ids"),
    [
        pytest.param(None, None, id="mixed-ids"),
        pytest.param(22, [11, 22], id="uniform-presence-with-empty-tile"),
    ],
)
def test_inference_slicer_tracker_ids(
    tracker_tile: Detections,
    second_tracker_id: int | None,
    expected_tracker_ids: list[int] | None,
) -> None:
    """Mixed IDs warn once while uniform IDs survive an empty tile."""
    image = np.zeros((32, 96, 3), dtype=np.uint8)
    image[:, 32:64, 0] = 1
    image[:, 64:, 0] = 2
    first = tracker_tile
    second = first.select(slice(None))
    empty = first.select(slice(0))
    first.tracker_id = np.array([11])
    second.tracker_id = (
        None if second_tracker_id is None else np.array([second_tracker_id])
    )
    tiles = [first, second, empty]

    def callback(tile: np.ndarray) -> Detections:
        """Return the retained detections associated with this tile."""
        return tiles[int(tile[0, 0, 0])]

    slicer = InferenceSlicer(
        callback=callback,
        slice_wh=32,
        overlap_wh=0,
        overlap_filter=OverlapFilter.KEEP_ALL,
    )
    warning_message = (
        "InferenceSlicer dropped tracker IDs because some non-empty slices "
        "did not provide tracker_id."
    )
    expected_warnings = (
        [(SupervisionWarnings, warning_message)] if expected_tracker_ids is None else []
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", SupervisionWarnings)
        results = [slicer(image) for _ in range(2)]

    assert [len(result) for result in results] == [2, 2]
    assert [
        None if result.tracker_id is None else result.tracker_id.tolist()
        for result in results
    ] == [expected_tracker_ids] * 2
    assert [result.metadata.get(NATIVE_OBB_DATA_FIELD) for result in results] == [
        first.metadata.get(NATIVE_OBB_DATA_FIELD)
    ] * 2
    obb_warnings = [
        item for item in recorded if "oriented bounding boxes" in str(item.message)
    ]
    expected_obb_warnings = 2 if ORIENTED_BOX_COORDINATES in first.data else 0
    assert len(obb_warnings) == expected_obb_warnings
    observed_warnings = [
        (item.category, str(item.message))
        for item in recorded
        if item not in obb_warnings
    ]
    assert observed_warnings == expected_warnings
    np.testing.assert_array_equal(first.tracker_id, [11])


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
class TestInferenceSlicerIouThreshold:
    """Only filtering non-empty detections requires a valid IoU threshold."""

    @pytest.mark.parametrize(
        "overlap_filter",
        [OverlapFilter.NON_MAX_SUPPRESSION, OverlapFilter.NON_MAX_MERGE],
    )
    @pytest.mark.parametrize("iou_threshold", [-0.1, 1.5, float("nan")])
    def test_raises_when_filtering_detections(
        self, overlap_filter: OverlapFilter, iou_threshold: float
    ) -> None:
        """Invalid thresholds raise only when the filter processes detections."""
        slicer = InferenceSlicer(
            callback=lambda _: Detections(
                xyxy=np.array([[0, 0, 2, 2]]), confidence=np.array([0.9])
            ),
            overlap_filter=overlap_filter,
            iou_threshold=iou_threshold,
        )

        with pytest.raises(ValueError, match="iou_threshold"):
            slicer(np.zeros((2, 2, 3), dtype=np.uint8))

    @pytest.mark.parametrize("overlap_filter", list(OverlapFilter))
    def test_empty_results_skip_threshold_check(
        self, overlap_filter: OverlapFilter
    ) -> None:
        """An empty result passes through even with an invalid threshold."""
        slicer = InferenceSlicer(
            callback=lambda _: Detections.empty(),
            overlap_filter=overlap_filter,
            iou_threshold=-0.1,
        )

        result = slicer(np.zeros((2, 2, 3), dtype=np.uint8))

        assert len(result) == 0

    @pytest.mark.parametrize("iou_threshold", [-0.1, 1.5, float("nan")])
    def test_keep_all_ignores_threshold(self, iou_threshold: float) -> None:
        """KEEP_ALL returns detections without using the threshold."""
        boxes = np.array([[0, 0, 2, 2]])
        slicer = InferenceSlicer(
            callback=lambda _: Detections(xyxy=boxes),
            overlap_filter=OverlapFilter.KEEP_ALL,
            iou_threshold=iou_threshold,
        )

        result = slicer(np.zeros((2, 2, 3), dtype=np.uint8))

        np.testing.assert_array_equal(result.xyxy, boxes)

    @pytest.mark.parametrize("overlap_filter", list(OverlapFilter))
    @pytest.mark.parametrize("iou_threshold", [0.0, 1.0])
    def test_accepts_closed_range_bounds(
        self, overlap_filter: OverlapFilter, iou_threshold: float
    ) -> None:
        """Thresholds of exactly 0 and 1 are valid."""
        slicer = InferenceSlicer(
            callback=lambda _: Detections.empty(),
            overlap_filter=overlap_filter,
            iou_threshold=iou_threshold,
        )

        assert slicer.iou_threshold == iou_threshold


@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")
class TestInferenceSlicerSizes:
    """Validate the original dimensions and preserve legacy tile positions."""

    @pytest.mark.parametrize(
        ("size_kwargs", "message"),
        [
            pytest.param(
                {"slice_wh": 640.0}, "`slice_wh` must be an int", id="float-slice"
            ),
            pytest.param(
                {"slice_wh": (np.nan, 640)},
                "`slice_wh` must be an int",
                id="nan-slice-pair",
            ),
            pytest.param(
                {"slice_wh": False},
                "`slice_wh` must be a positive integer",
                id="false-slice",
            ),
            pytest.param(
                {"slice_wh": (0.0, 640)},
                "`slice_wh` values must be positive",
                id="zero-float-slice",
            ),
            pytest.param(
                {"overlap_wh": 50.0}, "`overlap_wh` must be an int", id="float-overlap"
            ),
            pytest.param(
                {"overlap_wh": (0, np.inf)},
                "`overlap_wh` must be an int",
                id="infinite-overlap-pair",
            ),
            pytest.param(
                {"overlap_wh": (0, -0.5)},
                "`overlap_wh` values must be non negative",
                id="negative-fractional-overlap",
            ),
            pytest.param(
                {"slice_wh": (64.5, 64), "overlap_wh": (64.5, 0)},
                "must be smaller than",
                id="overlap-equals-fractional-width",
            ),
            pytest.param(
                {"overlap_wh": (1.5, np.timedelta64(1, "ns"))},
                "`overlap_wh` must be an int",
                id="timedelta-overlap-pair",
            ),
            pytest.param(
                {"slice_wh": np.timedelta64(640, "ns"), "overlap_wh": 0},
                "`slice_wh` must be an int",
                id="timedelta-slice",
            ),
            pytest.param(
                {"slice_wh": 0},
                "`slice_wh` must be a positive integer",
                id="zero-slice",
            ),
            pytest.param(
                {"slice_wh": (640, -1)},
                "`slice_wh` values must be positive",
                id="negative-slice-pair",
            ),
            pytest.param(
                {"overlap_wh": -1},
                "`overlap_wh` must be a non negative integer",
                id="negative-overlap",
            ),
            pytest.param(
                {"overlap_wh": (0, -5)},
                "`overlap_wh` values must be non negative",
                id="negative-overlap-pair",
            ),
        ],
    )
    def test_raises_on_invalid_size(
        self, size_kwargs: dict[str, Any], message: str
    ) -> None:
        """Unsupported types and out-of-range pixel counts raise at construction."""
        with pytest.raises(ValueError, match=message):
            InferenceSlicer(callback=lambda _: Detections.empty(), **size_kwargs)

    @pytest.mark.parametrize(
        ("slice_wh", "overlap_wh", "expected_sizes"),
        [
            pytest.param(True, False, (True, True, False, False), id="scalar-bools"),
            pytest.param(
                (True, 640), (False, True), (True, 640, False, True), id="bool-pairs"
            ),
            pytest.param((0.9, 480), 0, (0.9, 480, 0, 0), id="subpixel-slice"),
            pytest.param(
                (640, np.float32(480.5)),
                (50.9, 480),
                (640, np.float32(480.5), 50.9, 480),
                id="positive-fractional-stride",
            ),
            pytest.param(
                np.int64(640), np.int64(100), (640, 640, 100, 100), id="numpy-scalars"
            ),
            pytest.param(
                (np.int32(640), np.uint16(480)),
                (np.int64(100), np.int8(0)),
                (640, 480, 100, 0),
                id="numpy-pairs",
            ),
        ],
    )
    def test_normalizes_pixel_counts(
        self, slice_wh: Any, overlap_wh: Any, expected_sizes: tuple[Any, ...]
    ) -> None:
        """Normalize integers while retaining fractional and boolean dimensions."""
        slicer = InferenceSlicer(
            callback=lambda _: Detections.empty(),
            slice_wh=slice_wh,
            overlap_wh=overlap_wh,
        )

        sizes = (*slicer.slice_wh, *slicer.overlap_wh)
        assert sizes == expected_sizes
        assert tuple(map(type, sizes)) == tuple(map(type, expected_sizes))

    @pytest.mark.parametrize(
        ("slice_wh", "overlap_wh", "expected"),
        [
            pytest.param((64.5, 64.5), 0, [1, 65.5, 130, 194.5], id="slice"),
            pytest.param(64, (10.5, 10.5), [1, 54.5, 108, 137], id="overlap"),
        ],
    )
    def test_fractional_offsets_move_boxes_and_corners(
        self, slice_wh: Any, overlap_wh: Any, expected: list[float]
    ) -> None:
        """Translate box bounds and oriented corners by the same fractional stride."""
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        boxes = np.array([[1, 1, 3, 3]])
        corners = np.array([[[1, 1], [3, 1], [3, 3], [1, 3]]])
        slicer = InferenceSlicer(
            callback=lambda _: Detections(
                xyxy=boxes, data={ORIENTED_BOX_COORDINATES: corners}
            ),
            slice_wh=slice_wh,
            overlap_wh=overlap_wh,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        result = slicer(image)

        np.testing.assert_array_equal(result.xyxy[:, 0], np.tile(expected, 4))
        np.testing.assert_array_equal(result.xyxy[:, 1], np.repeat(expected, 4))
        np.testing.assert_array_equal(
            np.asarray(result.data[ORIENTED_BOX_COORDINATES])[:, 0], result.xyxy[:, :2]
        )

    def test_numpy_boolean_pairs_produce_one_pixel_steps(self) -> None:
        """NumPy booleans in both pairs support stride subtraction."""
        sizes: dict[str, Any] = {
            "slice_wh": (np.bool_(True), 2),
            "overlap_wh": (np.bool_(False), 0),
        }
        slicer = InferenceSlicer(
            callback=lambda _: Detections(xyxy=np.array([[0, 0, 1, 1]])),
            overlap_filter=OverlapFilter.KEEP_ALL,
            **sizes,
        )

        result = slicer(np.zeros((2, 3, 3), dtype=np.uint8))

        assert slicer.slice_wh[0] is True
        assert slicer.overlap_wh[0] is False
        np.testing.assert_array_equal(result.xyxy[:, 0], [0, 1, 2])

    @pytest.mark.parametrize(
        ("width", "windowed", "origin"),
        [
            pytest.param(4.5, False, 4, id="tie-to-even"),
            pytest.param(4.6, False, 5, id="round-up"),
            pytest.param(4.6, True, 4, id="truncate-window"),
        ],
    )
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize(
        ("return_compact", "compact_masks"),
        [
            pytest.param(False, False, id="dense"),
            pytest.param(True, False, id="compact"),
            pytest.param(False, True, id="compact-on-return"),
        ],
    )
    def test_fractional_offsets_place_masks_on_pixels(
        self,
        width: Any,
        windowed: bool,
        origin: int,
        batch_size: int,
        return_compact: bool,
        compact_masks: bool,
    ) -> None:
        """Full-tile masks follow crop origins while box offsets stay fractional."""
        image = np.zeros((2, 9, 3), dtype=np.uint8)

        def read(window: tuple[tuple[int, int], tuple[int, int]]) -> np.ndarray:
            """Read the requested rows and columns in raster band order."""
            rows, cols = window
            bands: np.ndarray = image[slice(*rows), slice(*cols)].transpose(2, 0, 1)
            return bands

        raster = SimpleNamespace(width=9, height=2, crs=None, read=read)

        def callback(tile: np.ndarray) -> Detections:
            """Cover the entire crop with one mask."""
            dense = np.ones((1, *tile.shape[:2]), dtype=bool)
            boxes = np.array([[0, 0, tile.shape[1], tile.shape[0]]])
            if return_compact:
                mask = CompactMask.from_dense(dense, boxes, tile.shape[:2])
                return Detections(xyxy=boxes, mask=mask)
            return Detections(xyxy=boxes, mask=dense)

        def batch_callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Return one mask per crop in batch order."""
            return [callback(tile) for tile in tiles]

        slicer = InferenceSlicer(
            callback=callback if batch_size == 1 else batch_callback,
            batch_size=batch_size,
            slice_wh=(width, 2),
            overlap_wh=0,
            overlap_filter=OverlapFilter.KEEP_ALL,
            compact_masks=compact_masks,
        )
        expected = np.zeros((2, 2, 9), dtype=bool)
        expected[0, :, :origin] = True
        expected[1, :, origin:] = True

        result = slicer(raster if windowed else image)

        np.testing.assert_array_equal(result.xyxy[:, 0], [0, width])
        assert isinstance(result.mask, CompactMask) == (return_compact or compact_masks)
        np.testing.assert_array_equal(np.asarray(result.mask), expected)


@pytest.mark.parametrize(
    ("resolution_wh", "slice_wh", "overlap_wh", "expected_offsets"),
    [
        # Case 1: Square image, square slices, no overlap
        (
            (256, 256),
            (128, 128),
            (0, 0),
            np.array(
                [
                    [0, 0, 128, 128],
                    [128, 0, 256, 128],
                    [0, 128, 128, 256],
                    [128, 128, 256, 256],
                ]
            ),
        ),
        # Case 2: Square image, square slices, non-zero overlap
        (
            (256, 256),
            (128, 128),
            (64, 64),
            np.array(
                [
                    [0, 0, 128, 128],
                    [64, 0, 192, 128],
                    [128, 0, 256, 128],
                    [0, 64, 128, 192],
                    [64, 64, 192, 192],
                    [128, 64, 256, 192],
                    [0, 128, 128, 256],
                    [64, 128, 192, 256],
                    [128, 128, 256, 256],
                ]
            ),
        ),
        # Case 3: Rectangle image (horizontal), square slices, no overlap
        (
            (192, 128),
            (64, 64),
            (0, 0),
            np.array(
                [
                    [0, 0, 64, 64],
                    [64, 0, 128, 64],
                    [128, 0, 192, 64],
                    [0, 64, 64, 128],
                    [64, 64, 128, 128],
                    [128, 64, 192, 128],
                ]
            ),
        ),
        # Case 4: Rectangle image (horizontal), square slices, non-zero overlap
        (
            (192, 128),
            (64, 64),
            (32, 32),
            np.array(
                [
                    [0, 0, 64, 64],
                    [32, 0, 96, 64],
                    [64, 0, 128, 64],
                    [96, 0, 160, 64],
                    [128, 0, 192, 64],
                    [0, 32, 64, 96],
                    [32, 32, 96, 96],
                    [64, 32, 128, 96],
                    [96, 32, 160, 96],
                    [128, 32, 192, 96],
                    [0, 64, 64, 128],
                    [32, 64, 96, 128],
                    [64, 64, 128, 128],
                    [96, 64, 160, 128],
                    [128, 64, 192, 128],
                ]
            ),
        ),
        # Case 5: Rectangle image (vertical), square slices, no overlap
        (
            (128, 192),
            (64, 64),
            (0, 0),
            np.array(
                [
                    [0, 0, 64, 64],
                    [64, 0, 128, 64],
                    [0, 64, 64, 128],
                    [64, 64, 128, 128],
                    [0, 128, 64, 192],
                    [64, 128, 128, 192],
                ]
            ),
        ),
        # Case 6: Rectangle image (vertical), square slices, non-zero overlap
        (
            (128, 192),
            (64, 64),
            (32, 32),
            np.array(
                [
                    [0, 0, 64, 64],
                    [32, 0, 96, 64],
                    [64, 0, 128, 64],
                    [0, 32, 64, 96],
                    [32, 32, 96, 96],
                    [64, 32, 128, 96],
                    [0, 64, 64, 128],
                    [32, 64, 96, 128],
                    [64, 64, 128, 128],
                    [0, 96, 64, 160],
                    [32, 96, 96, 160],
                    [64, 96, 128, 160],
                    [0, 128, 64, 192],
                    [32, 128, 96, 192],
                    [64, 128, 128, 192],
                ]
            ),
        ),
        # Case 7: Square image, rectangular slices (horizontal), no overlap
        (
            (160, 160),
            (80, 40),
            (0, 0),
            np.array(
                [
                    [0, 0, 80, 40],
                    [80, 0, 160, 40],
                    [0, 40, 80, 80],
                    [80, 40, 160, 80],
                    [0, 80, 80, 120],
                    [80, 80, 160, 120],
                    [0, 120, 80, 160],
                    [80, 120, 160, 160],
                ]
            ),
        ),
        # Case 8: Square image, rectangular slices (vertical), non-zero overlap
        (
            (160, 160),
            (40, 80),
            (10, 20),
            np.array(
                [
                    [0, 0, 40, 80],
                    [30, 0, 70, 80],
                    [60, 0, 100, 80],
                    [90, 0, 130, 80],
                    [120, 0, 160, 80],
                    [0, 60, 40, 140],
                    [30, 60, 70, 140],
                    [60, 60, 100, 140],
                    [90, 60, 130, 140],
                    [120, 60, 160, 140],
                    [0, 80, 40, 160],
                    [30, 80, 70, 160],
                    [60, 80, 100, 160],
                    [90, 80, 130, 160],
                    [120, 80, 160, 160],
                ]
            ),
        ),
    ],
)
def test_generate_offset(
    resolution_wh: tuple[int, int],
    slice_wh: tuple[int, int],
    overlap_wh: tuple[int, int],
    expected_offsets: np.ndarray,
) -> None:
    offsets = InferenceSlicer._generate_offset(
        resolution_wh=resolution_wh,
        slice_wh=slice_wh,
        overlap_wh=overlap_wh,
    )

    assert np.array_equal(offsets, expected_offsets), (
        f"Expected {expected_offsets}, got {offsets}"
    )


def test_run_callback_warns_when_detections_outside_slice_bounds() -> None:
    """Test that a warning is emitted when callback returns detections with coordinates
    outside the slice bounds."""

    def out_of_bounds_callback(_: np.ndarray) -> Detections:
        # Return detections with coordinates exceeding the 64x64 slice size
        return Detections(
            xyxy=np.array([[0, 0, 128, 128]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    slicer = InferenceSlicer(callback=out_of_bounds_callback, slice_wh=64, overlap_wh=0)

    with pytest.warns(SupervisionWarnings, match="outside the slice bounds"):
        slicer(image)


@pytest.mark.parametrize(
    ("image_size", "box", "slicer_arguments", "expected_warning_count"),
    [
        # One warning even though every one of the multiple slices is out of bounds.
        pytest.param(256, [0, 0, 128, 128], {}, 1, id="out-of-bounds-warns-once"),
        pytest.param(128, [0, 0, 10, 10], {}, 0, id="inside-slice-bounds"),
        # x2=64, y2=64 on a 64x64 slice touches the edge without exceeding it
        # (boundary is exclusive: > not >=).
        pytest.param(128, [0, 0, 64, 64], {}, 0, id="exactly-at-slice-boundary"),
    ],
)
def test_run_callback_out_of_bounds_warning_count(
    image_size: int,
    box: list[int],
    slicer_arguments: dict[str, Any],
    expected_warning_count: int,
) -> None:
    """The out-of-bounds warning fires once per slicer, and only past slice bounds."""

    def callback(_: np.ndarray) -> Detections:
        """Return the same box for every 64x64 slice."""
        return Detections(
            xyxy=np.array([box], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )

    image = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    slicer = InferenceSlicer(
        callback=callback, slice_wh=64, overlap_wh=0, **slicer_arguments
    )

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        slicer(image)

    # Keep only Supervision's out-of-bounds warnings; `always` also records others.
    out_of_bounds_warnings = [
        w
        for w in recorded_warnings
        if issubclass(w.category, SupervisionWarnings)
        and "outside the slice bounds" in str(w.message)
    ]
    assert len(out_of_bounds_warnings) == expected_warning_count


class _WorkerBarrierLock:
    """Lock that holds worker threads until all of them are waiting to take it."""

    def __init__(self, workers: int) -> None:
        """Wrap one lock behind a barrier for `workers` threads."""
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(workers, timeout=10)

    def __enter__(self) -> "_WorkerBarrierLock":
        """Wait for every worker, then take the lock; the main thread never waits."""
        if threading.current_thread() is not threading.main_thread():
            self._barrier.wait()
        self._lock.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        """Release the lock."""
        self._lock.release()


def test_threaded_out_of_bounds_tiles_warn_once() -> None:
    """Worker tiles that pass the unlocked check together still warn once."""

    def callback(_: np.ndarray) -> Detections:
        """Keep the synchronous first tile in bounds and push worker tiles out."""
        on_main_thread = threading.current_thread() is threading.main_thread()
        box = [0, 0, 10, 10] if on_main_thread else [0, 0, 128, 128]
        return Detections(
            xyxy=np.array([box], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )

    slicer = InferenceSlicer(
        callback=callback, slice_wh=64, overlap_wh=0, thread_workers=4
    )
    # Every worker reaches the lock before any sets the flag, so only the check
    # repeated under the lock can keep the warning to one.
    slicer._out_of_slice_bounds_lock = _WorkerBarrierLock(workers=4)  # type: ignore[assignment]
    image = np.zeros((512, 512, 3), dtype=np.uint8)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        slicer(image)

    messages = [str(w.message) for w in recorded_warnings]
    assert sum("outside the slice bounds" in message for message in messages) == 1


def test_run_callback_warns_when_detections_have_negative_coordinates() -> None:
    """Test that a warning is emitted when callback returns detections with negative
    coordinates, indicating wrong reference frame."""

    def negative_coords_callback(_: np.ndarray) -> Detections:
        # Return detections with negative coordinates (e.g., returned in full-image
        # coordinates that are to the left/top of this slice's origin)
        return Detections(
            xyxy=np.array([[-10, -10, 10, 10]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    slicer = InferenceSlicer(
        callback=negative_coords_callback, slice_wh=64, overlap_wh=0
    )

    with pytest.warns(SupervisionWarnings, match="outside the slice bounds"):
        slicer(image)


def test_run_callback_does_not_rewarn_on_second_call() -> None:
    """Test that a second call to the same slicer instance does not re-emit the out-of-
    bounds warning even when detections are still out of bounds."""

    def out_of_bounds_callback(_: np.ndarray) -> Detections:
        return Detections(
            xyxy=np.array([[0, 0, 128, 128]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
        )

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    slicer = InferenceSlicer(callback=out_of_bounds_callback, slice_wh=64, overlap_wh=0)

    with warnings.catch_warnings(record=True) as recorded_warnings:
        warnings.simplefilter("always")
        slicer(image)  # first call — warning fires
        slicer(image)  # second call — must not re-warn

    # Keep only Supervision's out-of-bounds warnings; `always` also records others.
    out_of_bounds_warnings = [
        w
        for w in recorded_warnings
        if issubclass(w.category, SupervisionWarnings)
        and "outside the slice bounds" in str(w.message)
    ]
    assert len(out_of_bounds_warnings) == 1


def _slice_with_obb_warning(slicer: InferenceSlicer, image: np.ndarray) -> Detections:
    """Check that this invocation emits exactly one oriented-box warning."""
    with pytest.warns(SupervisionWarnings, match="oriented bounding boxes") as record:
        result = slicer(image)
    assert len(record) == 1
    return result


@pytest.mark.parametrize("thread_workers", [1, 4])
def test_obb_callbacks_run_sequentially_and_warn_per_call(thread_workers: int) -> None:
    """Oriented boxes serialize inference and warn once per image."""
    caller_thread = threading.get_ident()
    callback_threads: list[int] = []

    def obb_callback(_: np.ndarray) -> Detections:
        """Record the calling thread and return one oriented box."""
        callback_threads.append(threading.get_ident())
        return Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([0]),
            data={
                ORIENTED_BOX_COORDINATES: np.array(
                    [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=float
                )
            },
        )

    image = np.zeros((128, 128, 3), dtype=np.uint8)
    slicer = InferenceSlicer(
        callback=obb_callback,
        slice_wh=64,
        overlap_wh=0,
        thread_workers=thread_workers,
    )

    results = [_slice_with_obb_warning(slicer, image) for _ in range(2)]

    assert callback_threads == [caller_thread] * 8
    assert [len(result) for result in results] == [4, 4]


def _rotated_rect(
    cx: float, cy: float, w: float, h: float, angle_deg: float
) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    cos, sin = np.cos(angle), np.sin(angle)
    rot = np.array([[cos, -sin], [sin, cos]])
    corners = np.array(
        [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]]
    )
    rotated: np.ndarray = (corners @ rot.T + [cx, cy]).astype(np.float32)
    return rotated


@pytest.mark.parametrize(
    "overlap_filter",
    [OverlapFilter.NON_MAX_SUPPRESSION, OverlapFilter.NON_MAX_MERGE],
)
def test_inference_slicer_keeps_crossed_obb_detections(
    overlap_filter: OverlapFilter,
) -> None:
    """Regression for issue #1679: the SAHI workflow with OBB detections dropped valid
    detections at the merge step because `with_nms`/`with_nmm` historically used axis-
    aligned IoU. For crossed thin rectangles the AABBs are nearly identical (IoU ≈ 1.0)
    while the OBBs barely overlap (IoU ≈ 0.06) — so AABB-NMS suppressed one of them.

    Both crossed OBBs must survive end-to-end through `InferenceSlicer`.
    """
    quad_a = _rotated_rect(50, 50, 80, 8, +45)
    quad_b = _rotated_rect(50, 50, 80, 8, -45)
    aabb_a = [
        quad_a[:, 0].min(),
        quad_a[:, 1].min(),
        quad_a[:, 0].max(),
        quad_a[:, 1].max(),
    ]
    aabb_b = [
        quad_b[:, 0].min(),
        quad_b[:, 1].min(),
        quad_b[:, 0].max(),
        quad_b[:, 1].max(),
    ]

    def callback(_: np.ndarray) -> Detections:
        return Detections(
            xyxy=np.array([aabb_a, aabb_b], dtype=np.float32),
            confidence=np.array([0.9, 0.85], dtype=np.float32),
            class_id=np.array([0, 0], dtype=int),
            data={ORIENTED_BOX_COORDINATES: np.stack([quad_a, quad_b])},
        )

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    slicer = InferenceSlicer(
        callback=callback,
        slice_wh=100,
        overlap_wh=0,
        thread_workers=1,
        overlap_filter=overlap_filter,
        iou_threshold=0.5,
    )

    detections = slicer(image)

    assert len(detections) == 2


@pytest.mark.parametrize(
    "overlap_filter",
    [OverlapFilter.NON_MAX_SUPPRESSION, OverlapFilter.NON_MAX_MERGE],
)
def test_inference_slicer_filters_detections_without_class_id(
    overlap_filter: OverlapFilter,
) -> None:
    """An object seen by two tiles of a class-less model is reduced to one box."""
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[40:60, 90:110] = 255

    def callback(tile: np.ndarray) -> Detections:
        """Box the bright pixels of a tile without a class, as OCR models do."""
        ys, xs = np.nonzero(tile[:, :, 0])
        if len(xs) == 0:
            return Detections.empty()
        return Detections(
            xyxy=np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]]),
            confidence=np.array([0.9]),
        )

    slicer = InferenceSlicer(
        callback=callback,
        slice_wh=(120, 100),
        overlap_wh=(40, 0),
        overlap_filter=overlap_filter,
    )

    detections = slicer(image)

    assert detections.class_id is None
    assert np.array_equal(detections.xyxy, [[90, 40, 110, 60]])


class TestInferenceSlicerMissingConfidence:
    """Scoreless callbacks require an explicit choice to keep all detections."""

    @pytest.mark.parametrize(
        ("overlap_filter", "scores"),
        [
            pytest.param(
                OverlapFilter.NON_MAX_SUPPRESSION, (None, None), id="no-scores-nms"
            ),
            pytest.param(OverlapFilter.NON_MAX_MERGE, (None, None), id="no-scores-nmm"),
            pytest.param(
                OverlapFilter.NON_MAX_SUPPRESSION, (0.9, None), id="mixed-nms"
            ),
            pytest.param(OverlapFilter.NON_MAX_MERGE, (None, 0.9), id="mixed-nmm"),
            pytest.param(OverlapFilter.KEEP_ALL, (0.9, None), id="mixed-keep-all"),
        ],
    )
    def test_error_names_missing_scores_and_remedy(
        self,
        overlap_filter: OverlapFilter,
        scores: tuple[float | None, float | None],
    ) -> None:
        """Explain how to handle mixed or missing confidence scores across tiles."""
        tile_scores = iter(scores)

        def callback(_: np.ndarray) -> Detections:
            """Return one box with the next tile's optional score."""
            score = next(tile_scores)
            return Detections(
                xyxy=np.array([[0, 0, 10, 10]]),
                confidence=None if score is None else np.array([score]),
            )

        image = np.zeros((32, 64, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback, slice_wh=32, overlap_wh=0, overlap_filter=overlap_filter
        )

        message = (
            r"callback must provide confidence scores for every detection or omit "
            r"them for all non-empty tiles.*OverlapFilter\.KEEP_ALL"
        )
        with pytest.raises(ValueError, match=message):
            slicer(image)

    def test_keep_all_preserves_unscored_boxes(self) -> None:
        """An empty tile with a score array does not affect unscored boxes."""
        image = np.zeros((32, 96, 3), dtype=np.uint8)
        image[:, 32:64] = 1

        def callback(tile: np.ndarray) -> Detections:
            """Leave the middle tile empty and return unscored boxes elsewhere."""
            if tile[0, 0, 0] == 1:
                return Detections.empty()
            return Detections(xyxy=np.array([[0, 0, 10, 10]]))

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=32,
            overlap_wh=0,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        detections = slicer(image)

        assert detections.confidence is None
        np.testing.assert_array_equal(
            detections.xyxy, [[0, 0, 10, 10], [64, 0, 74, 10]]
        )


@pytest.fixture
def color_tiles() -> np.ndarray:
    """Provide four rectangular tiles with a distinct value at every channel."""
    return np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)


@pytest.fixture(params=["numpy", "pillow"])
def color_image(
    request: pytest.FixtureRequest, color_tiles: np.ndarray
) -> np.ndarray | Image.Image:
    """Arrange the expected tiles in row-major order as a NumPy or Pillow image."""
    top = np.hstack((color_tiles[0], color_tiles[1]))
    bottom = np.hstack((color_tiles[2], color_tiles[3]))
    pixels = np.vstack((top, bottom))
    if request.param == "pillow":
        return Image.fromarray(pixels)
    return pixels


class TestInferenceSlicerBatch:
    """Tests for InferenceSlicer batch_size > 1 path."""

    @pytest.mark.parametrize("empty_batches", [1, 2])
    @pytest.mark.parametrize("batch_size", [2, 3])
    def test_probes_empty_batches_before_serializing_obb(
        self, empty_batches: int, batch_size: int
    ) -> None:
        """OBB callbacks stay on the caller thread after leading empty batches."""
        tile_count = (empty_batches + 3) * batch_size - 1
        empty_tiles = empty_batches * batch_size
        image = np.repeat(np.arange(tile_count, dtype=np.uint8), 16)[None, :]
        image = np.repeat(image, 16, axis=0)
        caller_thread = threading.get_ident()
        callback_threads: list[int] = []

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Return empty results before oriented detections in source order."""
            callback_threads.append(threading.get_ident())
            results = []
            for tile in tiles:
                index = int(tile[0, 0])
                if index < empty_tiles:
                    results.append(Detections.empty())
                else:
                    results.append(
                        Detections(
                            xyxy=np.array([[0, 0, 10, 10]], dtype=float),
                            confidence=np.array([0.9]),
                            class_id=np.array([index]),
                            data={
                                ORIENTED_BOX_COORDINATES: np.array(
                                    [[[0, 0], [10, 0], [10, 10], [0, 10]]],
                                    dtype=float,
                                )
                            },
                        )
                    )
            return results

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=16,
            overlap_wh=0,
            batch_size=batch_size,
            thread_workers=4,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        with pytest.warns(SupervisionWarnings, match="oriented bounding boxes"):
            detections = slicer(image)

        assert callback_threads == [caller_thread] * (empty_batches + 3)
        np.testing.assert_array_equal(
            detections.class_id, np.arange(empty_tiles, tile_count)
        )

    @pytest.mark.parametrize(
        "batch_size",
        [
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
        ],
    )
    def test_raises_on_invalid_batch_size(self, batch_size: int) -> None:
        """ValueError raised for batch_size < 1."""
        with pytest.raises(ValueError, match="batch_size"):
            InferenceSlicer(
                callback=lambda x: Detections.empty(), batch_size=batch_size
            )

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_single_tiles_preserve_input_type_and_pixels(
        self, color_image: ImageType, color_tiles: np.ndarray
    ) -> None:
        """Single-image callbacks receive unchanged tiles in row-major order."""
        received: list[np.ndarray | Image.Image] = []

        def callback(tile: np.ndarray | Image.Image) -> Detections:
            """Record each tile before returning an empty result."""
            received.append(tile)
            return Detections.empty()

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(3, 2), overlap_wh=0, batch_size=1
        )

        slicer(color_image)

        assert len(received) == 4
        assert all(isinstance(tile, type(color_image)) for tile in received)
        np.testing.assert_array_equal(np.stack(received), color_tiles)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_batched_tiles_preserve_input_type_and_pixels(
        self, color_image: ImageType, color_tiles: np.ndarray
    ) -> None:
        """Batched callbacks receive unchanged tiles in row-major order."""
        received: list[list[ImageType]] = []

        def callback(tiles: list[ImageType]) -> list[Detections]:
            """Record each batch before returning empty results."""
            received.append(tiles)
            return [Detections.empty() for _ in tiles]

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(3, 2), overlap_wh=0, batch_size=2
        )

        slicer(color_image)

        assert [len(batch) for batch in received] == [2, 2]
        assert all(isinstance(batch, list) for batch in received)
        tiles = [tile for batch in received for tile in batch]
        assert all(isinstance(tile, type(color_image)) for tile in tiles)
        np.testing.assert_array_equal(np.stack(tiles), color_tiles)

    @pytest.mark.parametrize(
        ("image_wh", "batch_size", "expected_batch_sizes"),
        [
            pytest.param((320, 64), 3, [3, 2], id="5-slices-batch-3"),
            pytest.param((256, 64), 4, [4], id="4-slices-batch-4"),
            pytest.param((384, 64), 2, [2, 2, 2], id="6-slices-batch-2"),
        ],
    )
    def test_last_batch_shorter_when_not_divisible(
        self,
        image_wh: tuple[int, int],
        batch_size: int,
        expected_batch_sizes: list[int],
    ) -> None:
        """Last batch has remaining slices when total not divisible by batch_size."""
        received_batch_sizes: list[int] = []

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            received_batch_sizes.append(len(tiles))
            return [Detections.empty() for _ in tiles]

        image = np.zeros((image_wh[1], image_wh[0], 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=batch_size,
            thread_workers=1,
        )
        slicer(image)

        assert received_batch_sizes == expected_batch_sizes

    def test_batch_wrong_return_type_raises(self) -> None:
        """ValueError raised when batch callback returns Detections instead of list."""

        def callback(tiles: list[np.ndarray]) -> Detections:
            return Detections.empty()

        image = np.zeros((128, 128, 3), dtype=np.uint8)
        # The callback deliberately breaks the batch contract.
        slicer = InferenceSlicer(
            callback=callback,  # type: ignore[type-var, unused-ignore]
            slice_wh=64,
            overlap_wh=0,
            batch_size=2,
        )
        with pytest.raises(ValueError, match="list\\[Detections\\]"):
            slicer(image)

    def test_batch_length_mismatch_raises(self) -> None:
        """ValueError raised when batch callback returns list of wrong length."""

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            return [Detections.empty()]  # always 1, regardless of batch size

        # 128x128, batch_size=4 → one batch of 4 slices; callback returns 1
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback, slice_wh=64, overlap_wh=0, batch_size=4
        )
        with pytest.raises(ValueError, match="Lengths must match"):
            slicer(image)

    def test_batch_with_thread_workers_merges_correctly(self) -> None:
        """batch_size + thread_workers > 1 yields correct merged detection count."""
        call_count = 0

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            nonlocal call_count
            call_count += 1
            return [
                Detections(xyxy=np.array([[0, 0, 10, 10]], dtype=float)) for _ in tiles
            ]

        # 128x128, slice_wh=64, overlap=0 → 4 slices → 2 batches of 2
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=2,
            thread_workers=4,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )
        detections = slicer(image)

        assert call_count == 2
        assert len(detections) == 4

    @pytest.mark.parametrize("thread_workers", [1, 4])
    def test_batch_obb_forces_sequential_and_warns(self, thread_workers: int) -> None:
        """An oriented batch forces sequential execution and warns once per image."""
        caller_thread = threading.get_ident()
        callback_threads: list[int] = []

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Record the batch thread and return an oriented box per tile."""
            callback_threads.append(threading.get_ident())
            return [
                Detections(
                    xyxy=np.array([[0, 0, 10, 10]], dtype=float),
                    data={
                        ORIENTED_BOX_COORDINATES: np.array(
                            [[[0, 0], [10, 0], [10, 10], [0, 10]]], dtype=float
                        )
                    },
                )
                for _ in tiles
            ]

        # 192x192, batch_size=2 → 9 slices → 5 batches; first sync, 4 remaining
        image = np.zeros((192, 192, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=2,
            thread_workers=thread_workers,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        results = [_slice_with_obb_warning(slicer, image) for _ in range(2)]

        assert callback_threads == [caller_thread] * 10
        assert [len(result) for result in results] == [9, 9]

    def test_batch_warns_out_of_bounds_once(self) -> None:
        """Out-of-slice-bounds warning fires exactly once in batch path."""

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            return [
                Detections(xyxy=np.array([[0, 0, 512, 512]], dtype=float))
                for _ in tiles
            ]

        image = np.zeros((128, 128, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=2,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )
        with pytest.warns(SupervisionWarnings, match="outside the slice bounds"):
            slicer(image)

    def test_move_detections_returns_copy(self) -> None:
        """move_detections must not mutate the caller's Detections object."""
        detections = Detections(
            xyxy=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
            class_id=np.array([0]),
        )
        original_xyxy = detections.xyxy.copy()

        moved = move_detections(
            detections=detections,
            offset=np.array([10, 20]),
            resolution_wh=(100, 100),
        )

        np.testing.assert_array_equal(detections.xyxy, original_xyxy)
        np.testing.assert_array_equal(moved.xyxy, np.array([[11.0, 22.0, 13.0, 24.0]]))

    def test_move_detections_translates_flat_oriented_boxes(self) -> None:
        """Translating detections keeps oriented box corners flat."""
        corners = np.array([[1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 1.0, 4.0]], dtype=np.float32)
        detections = Detections(
            xyxy=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
            data={ORIENTED_BOX_COORDINATES: corners},
        )

        moved = move_detections(detections=detections, offset=np.array([10, 20]))

        np.testing.assert_array_equal(
            np.asarray(moved.data[ORIENTED_BOX_COORDINATES]),
            np.array([[11.0, 22.0, 13.0, 22.0, 13.0, 24.0, 11.0, 24.0]]),
        )

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_inference_slicer_translates_flat_oriented_boxes(self) -> None:
        """Each tile shifts flat oriented box corners to full-image coordinates."""
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        corners = np.array([[1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 1.0, 4.0]], dtype=np.float32)
        slicer = InferenceSlicer(
            callback=lambda _: Detections(
                xyxy=np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),
                data={ORIENTED_BOX_COORDINATES: corners},
            ),
            slice_wh=(10, 10),
            overlap_wh=0,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        result = slicer(image)

        np.testing.assert_array_equal(
            np.asarray(result.data[ORIENTED_BOX_COORDINATES]),
            np.array(
                [
                    [1, 2, 3, 2, 3, 4, 1, 4],
                    [11, 2, 13, 2, 13, 4, 11, 4],
                    [1, 12, 3, 12, 3, 14, 1, 14],
                    [11, 12, 13, 12, 13, 14, 11, 14],
                ]
            ),
        )


class TestMoveDetectionsKeypoints:
    """Packed pose coordinates follow detection offsets without moving padding."""

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            pytest.param(
                None,
                [[[0, 0], [11, 22], [13, 24]]],
                id="unnamed-zero-padding",
            ),
            pytest.param(
                [["origin", "joint", ""]],
                [[[10, 20], [11, 22], [3, 4]]],
                id="text-names-are-authoritative",
            ),
            pytest.param(
                [[b"origin", b"joint", b""]],
                [[[10, 20], [11, 22], [3, 4]]],
                id="byte-names-are-authoritative",
            ),
        ],
    )
    @pytest.mark.parametrize("as_list", [False, True])
    def test_translates_present_joints_and_preserves_source(
        self,
        names: list[list[str | bytes]] | None,
        expected: list[list[list[int]]],
        as_list: bool,
    ) -> None:
        """Names select real joints, including invisible joints at the origin."""
        points = np.array([[[0, 0], [1, 2], [3, 4]]], dtype=np.float32)
        visible = np.array([[False, False, True]])
        data: dict[str, Any] = {
            KEYPOINTS_XY_DATA_FIELD: points.tolist() if as_list else points,
            KEYPOINTS_VISIBLE_DATA_FIELD: visible,
            "label": np.array(["person"]),
        }
        if names is not None:
            data[KEYPOINTS_CLASS_NAME_DATA_FIELD] = np.array(names, dtype=object)
        detections = Detections(
            xyxy=np.array([[0, 0, 3, 4]], dtype=np.float32),
            data=data,
            metadata={"source": "tile"},
        )

        moved = move_detections(detections=detections, offset=np.array([10, 20]))

        np.testing.assert_array_equal(moved.data[KEYPOINTS_XY_DATA_FIELD], expected)
        np.testing.assert_array_equal(moved.xyxy, [[10, 20, 13, 24]])
        np.testing.assert_array_equal(
            detections.data[KEYPOINTS_XY_DATA_FIELD], [[[0, 0], [1, 2], [3, 4]]]
        )
        np.testing.assert_array_equal(
            moved.data[KEYPOINTS_VISIBLE_DATA_FIELD], [[False, False, True]]
        )
        np.testing.assert_array_equal(moved.data["label"], ["person"])
        assert moved.metadata == {"source": "tile"}
        assert detections.metadata == {"source": "tile"}
        if names is not None:
            np.testing.assert_array_equal(
                moved.data[KEYPOINTS_CLASS_NAME_DATA_FIELD], names
            )
        assert not np.shares_memory(moved.data[KEYPOINTS_XY_DATA_FIELD], points)

    @pytest.mark.parametrize(
        "offset",
        [
            pytest.param((0, 0), id="zero"),
            pytest.param((10, -10), id="signed-integer"),
        ],
    )
    @pytest.mark.parametrize("as_list", [False, True])
    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_preserves_large_integer_coordinates(
        self, offset: tuple[int, int], as_list: bool, dtype: Any
    ) -> None:
        """Integer offsets retain precision for large real joints and padding."""
        coordinate = 2**53 + 1
        points = np.array([[[coordinate, 2], [coordinate, 1]]], dtype=dtype)
        detections = Detections(
            xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
            data={
                KEYPOINTS_XY_DATA_FIELD: points.tolist() if as_list else points,
                KEYPOINTS_CLASS_NAME_DATA_FIELD: np.array([["joint", ""]]),
            },
        )

        moved = move_detections(detections=detections, offset=np.array(offset))

        moved_points = np.asarray(moved.data[KEYPOINTS_XY_DATA_FIELD])
        assert moved_points.tolist() == [
            [[coordinate + offset[0], 2 + offset[1]], [coordinate, 1]]
        ]
        assert moved_points.dtype == np.int64
        source_points = np.asarray(detections.data[KEYPOINTS_XY_DATA_FIELD])
        assert source_points.tolist() == [[[coordinate, 2], [coordinate, 1]]]

    def test_keeps_unsigned_padding_above_int64_range(self) -> None:
        """Unsigned padding determines the output dtype before any conversion."""
        coordinate = 2**63 + 1
        detections = Detections(
            xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
            data={
                KEYPOINTS_XY_DATA_FIELD: np.array(
                    [[[3, 2], [coordinate, 1]]], dtype=np.uint64
                ),
                KEYPOINTS_CLASS_NAME_DATA_FIELD: np.array([["joint", ""]]),
            },
        )

        moved = move_detections(detections=detections, offset=np.array([-2, 0]))

        moved_points = np.asarray(moved.data[KEYPOINTS_XY_DATA_FIELD])
        assert moved_points.tolist() == [[[1.0, 2.0], [float(coordinate), 1.0]]]
        assert moved_points.dtype == np.float64

    def test_avoids_integer_wraparound(self) -> None:
        """Key points beyond the int64 range use the box translation fallback."""
        coordinate = np.iinfo(np.int64).max
        detections = Detections(
            xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
            data={
                KEYPOINTS_XY_DATA_FIELD: np.array(
                    [[[coordinate, 2], [0, 0]]], dtype=np.int64
                )
            },
        )

        moved = move_detections(detections=detections, offset=np.array([1, 0]))

        moved_points = np.asarray(moved.data[KEYPOINTS_XY_DATA_FIELD])
        assert moved_points.tolist() == [[[float(2**63), 2.0], [0.0, 0.0]]]
        assert moved_points.dtype == np.float64

    @pytest.mark.parametrize(
        "dtype", [np.int32, np.float16, np.float32, np.float64, np.longdouble]
    )
    def test_applies_fractional_negative_offset(self, dtype: Any) -> None:
        """Fractional offsets translate real joints while zero padding stays zero."""
        detections = Detections(
            xyxy=np.array([[1, 2, 3, 4]], dtype=np.float32),
            data={KEYPOINTS_XY_DATA_FIELD: np.array([[[1, 2], [0, 0]]], dtype=dtype)},
        )

        moved = move_detections(detections=detections, offset=np.array([-1.5, 0.5]))

        np.testing.assert_array_equal(
            moved.data[KEYPOINTS_XY_DATA_FIELD], [[[-0.5, 2.5], [0, 0]]]
        )

    @pytest.mark.parametrize(
        ("count", "width"),
        [
            pytest.param(0, 0, id="empty"),
            pytest.param(0, 3, id="no-detections"),
            pytest.param(2, 0, id="no-joints"),
        ],
    )
    @pytest.mark.parametrize("as_list", [False, True])
    def test_preserves_empty_joint_axes(
        self, count: int, width: int, as_list: bool
    ) -> None:
        """Empty detection or joint axes keep their shapes as arrays or bare lists."""
        points = np.zeros((count, width, 2), dtype=np.float32)
        keypoints_xy = points.tolist() if as_list else points
        expected_shape = np.shape(keypoints_xy)
        detections = Detections(
            xyxy=np.zeros((count, 4), dtype=np.float32),
            data={KEYPOINTS_XY_DATA_FIELD: keypoints_xy},
        )

        moved = move_detections(detections=detections, offset=np.array([10, 20]))

        assert np.shape(moved.data[KEYPOINTS_XY_DATA_FIELD]) == expected_shape
        assert np.shape(detections.data[KEYPOINTS_XY_DATA_FIELD]) == expected_shape


@pytest.mark.parametrize(
    "empty_tiles",
    [
        pytest.param((), id="every-tile-has-pose"),
        pytest.param((0,), id="first-tile-empty-list"),
        pytest.param((1, 2, 3), id="later-tiles-empty-list"),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_inference_slicer_restores_keypoints(
    batch_size: int, empty_tiles: tuple[int, ...]
) -> None:
    """Tiles return poses aligned with full-image boxes; bare `[]` tiles drop out."""
    points = KeyPoints(
        xy=np.array([[[1, 2], [0, 0], [3, 4]]], dtype=np.float32),
        visible=np.array([[True, False, True]]),
    )
    tile_detections = Detections.from_key_points(points)
    empty_detections = Detections(
        xyxy=np.empty((0, 4), dtype=np.float32), data={KEYPOINTS_XY_DATA_FIELD: []}
    )
    # Each 10x10 tile holds its source index, so callbacks can tell tiles apart.
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:10, 10:], image[10:, :10], image[10:, 10:] = 1, 2, 3
    kept = [index for index in range(4) if index not in empty_tiles]

    def callback(tile: np.ndarray) -> Detections:
        """Reuse a callback-owned pose, or an empty list payload, for each tile."""
        return empty_detections if tile[0, 0, 0] in empty_tiles else tile_detections

    def batch_callback(tiles: list[np.ndarray]) -> list[Detections]:
        """Answer each tile of a callback batch as the single-tile callback does."""
        return [callback(tile) for tile in tiles]

    slicer = InferenceSlicer(
        callback=callback if batch_size == 1 else batch_callback,
        batch_size=batch_size,
        slice_wh=(10, 10),
        overlap_wh=0,
        overlap_filter=OverlapFilter.KEEP_ALL,
    )

    detections = slicer(image)

    restored = KeyPoints.from_detections(detections)
    np.testing.assert_array_equal(
        restored.xy,
        np.array(
            [
                [[1, 2], [0, 0], [3, 4]],
                [[11, 2], [0, 0], [13, 4]],
                [[1, 12], [0, 0], [3, 14]],
                [[11, 12], [0, 0], [13, 14]],
            ]
        )[kept],
    )
    np.testing.assert_array_equal(
        detections.xyxy,
        np.array([[1, 2, 3, 4], [11, 2, 13, 4], [1, 12, 3, 14], [11, 12, 13, 14]])[
            kept
        ],
    )
    np.testing.assert_array_equal(
        restored.visible, np.tile([[True, False, True]], (len(kept), 1))
    )
    np.testing.assert_array_equal(
        tile_detections.data[KEYPOINTS_XY_DATA_FIELD], [[[1, 2], [3, 4], [0, 0]]]
    )


class TestInferenceSlicerOrdering:
    """Merged detections must follow source slice order, not thread completion order."""

    GATE_TIMEOUT_SECONDS = 10.0

    @staticmethod
    def _striped_image(slice_count: int, slice_size: int = 64) -> np.ndarray:
        """Build a single row of tiles, each stamped with its own slice index."""
        image = np.zeros((slice_size, slice_size * slice_count, 3), dtype=np.uint8)
        for index in range(slice_count):
            image[:, index * slice_size : (index + 1) * slice_size, 0] = index
        return image

    @staticmethod
    def _detections_for(index: int) -> Detections:
        """Return one detection tagged with the index of the slice it came from."""
        return Detections(
            xyxy=np.array([[0, 0, 10, 10]], dtype=float),
            confidence=np.array([0.9]),
            class_id=np.array([index]),
        )

    @staticmethod
    def _install_reverse_completion_gate(
        monkeypatch: pytest.MonkeyPatch, submitted_source_indices: list[int]
    ) -> tuple[list[int], dict[int, threading.Event]]:
        """Gate callbacks so each source predecessor follows a completed Future."""
        completion_order: list[int] = []
        release_events = {
            source_index: threading.Event() for source_index in submitted_source_indices
        }
        predecessor_by_index = dict(
            zip(submitted_source_indices[1:], submitted_source_indices)
        )

        class CompletionAcknowledgingExecutor(ThreadPoolExecutor):
            """Release a preceding callback only after this Future is complete."""

            def submit(
                self,
                fn: Callable[..., Any],
                /,
                *args: Any,
                **kwargs: Any,
            ) -> Future[Any]:
                """Attach a post-completion release callback to each submitted task."""
                future = super().submit(fn, *args, **kwargs)
                offsets = np.asarray(args[-1])
                source_index = int(offsets.flat[0] // 64)

                def release_predecessor(_: Future[Any]) -> None:
                    """Release the preceding source task after this Future completes."""
                    predecessor = predecessor_by_index.get(source_index)
                    if predecessor is not None:
                        release_events[predecessor].set()

                future.add_done_callback(release_predecessor)
                return future

        monkeypatch.setattr(
            "supervision.detection.inference.inference_slicer.ThreadPoolExecutor",
            CompletionAcknowledgingExecutor,
        )
        return completion_order, release_events

    @pytest.mark.parametrize(
        ("slice_count", "thread_workers"),
        [
            pytest.param(3, 4, id="3-slices-4-workers"),
            pytest.param(5, 8, id="5-slices-8-workers"),
        ],
    )
    def test_threaded_slices_merge_in_source_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
        slice_count: int,
        thread_workers: int,
    ) -> None:
        """Slices completing out of order still merge in source order."""
        completion_order, release_events = self._install_reverse_completion_gate(
            monkeypatch=monkeypatch,
            submitted_source_indices=list(range(1, slice_count)),
        )

        def callback(image_slice: np.ndarray) -> Detections:
            """Wait until the succeeding slice Future has completed."""
            index = int(image_slice[0, 0, 0])
            if index == slice_count - 1:
                completion_order.append(index)
            elif index > 0:
                assert release_events[index].wait(timeout=self.GATE_TIMEOUT_SECONDS)
                completion_order.append(index)
            return self._detections_for(index)

        image = self._striped_image(slice_count)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            thread_workers=thread_workers,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        detections = slicer(image)

        assert completion_order == list(range(slice_count - 1, 0, -1))
        assert detections.class_id is not None
        assert detections.class_id.tolist() == list(range(slice_count))

    @pytest.mark.parametrize("empty_batches", [1, 2])
    @pytest.mark.parametrize("batch_size", [2, 3])
    def test_empty_batches_resume_threading_in_source_order(
        self, empty_batches: int, batch_size: int
    ) -> None:
        """Empty probes precede exactly-once worker callbacks and ordered output."""
        empty_tiles = empty_batches * batch_size
        first_worker_tile = empty_tiles + batch_size
        tile_count = first_worker_tile + 3 * batch_size - 1
        caller_thread = threading.get_ident()
        calls: list[tuple[tuple[int, ...], int]] = []
        completed: list[int] = []
        record_lock = threading.Lock()
        last_batch_started = threading.Event()

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Record real callback threads and force a later worker to finish first."""
            indexes = tuple(int(tile[0, 0, 0]) for tile in tiles)
            with record_lock:
                calls.append((indexes, threading.get_ident()))
            # With two workers, starting the third worker batch proves the second
            # batch's Future completed while the first was still blocked.
            if indexes[0] == first_worker_tile:
                assert last_batch_started.wait(timeout=self.GATE_TIMEOUT_SECONDS)
            elif indexes[0] == first_worker_tile + 2 * batch_size:
                last_batch_started.set()
            results = [
                Detections.empty()
                if index < empty_tiles
                else self._detections_for(index)
                for index in indexes
            ]
            with record_lock:
                completed.append(indexes[0])
            return results

        image = self._striped_image(tile_count)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=batch_size,
            thread_workers=2,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        detections = slicer(image)

        assert sorted(index for indexes, _ in calls for index in indexes) == list(
            range(tile_count)
        )
        assert sorted(len(indexes) for indexes, _ in calls) == [batch_size - 1] + [
            batch_size
        ] * (empty_batches + 3)
        assert all(
            (thread == caller_thread) == (indexes[0] < first_worker_tile)
            for indexes, thread in calls
        )
        assert completed.index(first_worker_tile + batch_size) < completed.index(
            first_worker_tile
        )
        np.testing.assert_array_equal(
            detections.class_id, np.arange(empty_tiles, tile_count)
        )

    def test_threaded_batches_merge_in_source_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Batches completing out of order still merge in source order."""
        slice_count, batch_size = 6, 2
        completion_order, release_events = self._install_reverse_completion_gate(
            monkeypatch=monkeypatch,
            submitted_source_indices=list(range(batch_size, slice_count, batch_size)),
        )

        def callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Wait until the succeeding batch Future has completed."""
            first_index = int(tiles[0][0, 0, 0])
            if first_index == slice_count - batch_size:
                completion_order.append(first_index)
            elif first_index >= batch_size:
                assert release_events[first_index].wait(
                    timeout=self.GATE_TIMEOUT_SECONDS
                )
                completion_order.append(first_index)
            return [self._detections_for(int(tile[0, 0, 0])) for tile in tiles]

        image = self._striped_image(slice_count)
        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=batch_size,
            thread_workers=4,
            overlap_filter=OverlapFilter.KEEP_ALL,
        )

        detections = slicer(image)

        assert completion_order == list(range(slice_count - batch_size, 0, -batch_size))
        assert detections.class_id is not None
        assert detections.class_id.tolist() == list(range(slice_count))


def test_inference_slicer_with_source_image_metadata() -> None:
    """Restore full-image metadata after merging per-slice source images."""
    image = np.random.default_rng(0).integers(
        0, 256, size=(1000, 1000, 3), dtype=np.uint8
    )

    def callback(image_slice: np.ndarray) -> Detections:
        """Return a detection carrying the current slice as metadata."""
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10]]),
            confidence=np.array([1.0]),
            class_id=np.array([0]),
        )
        detections.metadata = {"source_image": image_slice}
        return detections

    slicer = InferenceSlicer(
        callback=callback,
        slice_wh=(500, 500),
    )

    result = slicer(image)

    assert "source_image" in result.metadata
    assert np.array_equal(result.metadata["source_image"], image)


class TestInferenceSlicerMetadata:
    """Tests for lenient per-slice metadata merging and source-image restoration."""

    def test_conflicting_metadata_dropped_and_source_image_restored(self) -> None:
        """A key that conflicts across slices is dropped while shared keys survive."""
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)

        def callback(slice_img: np.ndarray) -> Detections:
            """Return a detection carrying a conflicting and a shared metadata key."""
            return Detections(
                xyxy=np.array([[10, 10, 50, 50]]),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                metadata={
                    "source_image": slice_img.copy(),
                    "slice_id": int(slice_img[0, 0, 0]),
                    "shared_key": "constant_value",
                },
            )

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(150, 150), overlap_wh=(20, 20)
        )
        detections = slicer(image)

        assert "shared_key" in detections.metadata
        assert detections.metadata["shared_key"] == "constant_value"
        assert "slice_id" not in detections.metadata
        assert "source_image" in detections.metadata
        assert np.array_equal(detections.metadata["source_image"], image)

    def test_restored_source_image_is_caller_array(self) -> None:
        """The restored source image is the caller's array itself, not a copy."""
        rng = np.random.default_rng(3)
        image = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)

        def callback(slice_img: np.ndarray) -> Detections:
            """Return one detection carrying its own tile as source image."""
            return Detections(
                xyxy=np.array([[10, 10, 50, 50]]),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                metadata={SOURCE_IMAGE_METADATA_FIELD: slice_img},
            )

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(150, 150), overlap_wh=(20, 20)
        )

        detections = slicer(image)

        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image

    def test_source_image_restored_for_pil_input(self) -> None:
        """A PIL input image is restored as source image, same as an ndarray input.

        PIL is a first-class `InferenceSlicer` input, so a `source_image` key dropped
        because slices disagree must be recovered for it too — the restore is only
        skipped for windowed rasters, where no full in-memory image exists.
        """
        rng = np.random.default_rng(4)
        array = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        image = Image.fromarray(array)

        def callback(slice_img: np.ndarray) -> Detections:
            """Return one detection carrying its own tile as source image."""
            return Detections(
                xyxy=np.array([[10, 10, 50, 50]]),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                metadata={SOURCE_IMAGE_METADATA_FIELD: slice_img.copy()},
            )

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(150, 150), overlap_wh=(20, 20)
        )

        detections = slicer(image)

        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image

    def test_metadata_keys_missing_across_slices_are_dropped(self) -> None:
        """A metadata key present in only some slices is dropped from the merge.

        Each slice is stamped with its own index so the callback keys its per-slice-only
        metadata off the physical slice content, matching the content-keyed pattern used
        by ``TestInferenceSlicerDroppedMetadataWarning`` — never off callback invocation
        order, which threaded execution does not guarantee.
        """
        slice_wh = (100, 100)
        overlap_wh = (20, 20)
        offsets = InferenceSlicer._generate_offset(
            resolution_wh=(200, 200), slice_wh=slice_wh, overlap_wh=overlap_wh
        )
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        for index, (x0, y0, _, _) in enumerate(offsets):
            image[y0, x0, 0] = index

        def callback(slice_img: np.ndarray) -> Detections:
            """Return metadata whose per-slice-only key depends on slice content."""
            index = int(slice_img[0, 0, 0])
            meta = {"shared": 123}
            if index == 0:
                meta["only_in_first"] = True
            elif index == len(offsets) - 1:
                meta["only_in_second"] = True

            return Detections(
                xyxy=np.array([[5, 5, 20, 20]]),
                class_id=np.array([0]),
                confidence=np.array([0.8]),
                metadata=meta,
            )

        slicer = InferenceSlicer(
            callback=callback, slice_wh=slice_wh, overlap_wh=overlap_wh
        )
        detections = slicer(image)

        assert detections.metadata.get("shared") == 123
        assert "only_in_first" not in detections.metadata
        assert "only_in_second" not in detections.metadata

    def test_batch_mode_handles_metadata_correctly(self) -> None:
        """Batch-mode callbacks merge metadata the same way as single-slice ones."""
        rng = np.random.default_rng(2)
        image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)

        def batch_callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Return one detection per tile, each carrying a per-tile-only key."""
            results = []
            for tile in tiles:
                results.append(
                    Detections(
                        xyxy=np.array([[10, 10, 30, 30]]),
                        confidence=np.array([0.9]),
                        class_id=np.array([0]),
                        metadata={
                            "source_image": tile.copy(),
                            "tile_val": int(tile[0, 0, 0]),
                        },
                    )
                )
            return results

        slicer = InferenceSlicer(
            callback=batch_callback,
            slice_wh=(100, 100),
            overlap_wh=(20, 20),
            batch_size=2,
        )
        detections = slicer(image)

        assert "tile_val" not in detections.metadata
        assert "source_image" in detections.metadata
        assert np.array_equal(detections.metadata["source_image"], image)

    def test_source_image_absent_while_overlap_filter_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`source_image` is attached after filtering, not before it."""
        rng = np.random.default_rng(5)
        image = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        seen_during_filter: list[bool] = []
        real_with_nmm = Detections.with_nmm

        def spying_with_nmm(self: Detections, *args: Any, **kwargs: Any) -> Detections:
            """Record whether the source image is present when NMM starts."""
            seen_during_filter.append(SOURCE_IMAGE_METADATA_FIELD in self.metadata)
            return real_with_nmm(self, *args, **kwargs)

        monkeypatch.setattr(Detections, "with_nmm", spying_with_nmm)

        def callback(slice_img: np.ndarray) -> Detections:
            """Return overlapping detections carrying their own tile."""
            return Detections(
                xyxy=np.array([[10, 10, 60, 60], [12, 12, 62, 62]]),
                class_id=np.array([0, 0]),
                confidence=np.array([0.9, 0.8]),
                metadata={SOURCE_IMAGE_METADATA_FIELD: slice_img},
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=(150, 150),
            overlap_wh=(20, 20),
            overlap_filter=OverlapFilter.NON_MAX_MERGE,
        )
        detections = slicer(image)

        assert seen_during_filter == [False]
        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image

    def test_non_max_merge_restores_source_and_warns_only_for_other_keys(self) -> None:
        """Under NMM the source image survives while other conflicts still warn."""
        rng = np.random.default_rng(6)
        image = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        counter = {"count": 0}

        def callback(slice_img: np.ndarray) -> Detections:
            """Return overlapping detections with a per-tile source and tile id."""
            counter["count"] += 1
            return Detections(
                xyxy=np.array([[10, 10, 60, 60], [12, 12, 62, 62]]),
                class_id=np.array([0, 0]),
                confidence=np.array([0.9, 0.8]),
                metadata={
                    SOURCE_IMAGE_METADATA_FIELD: slice_img,
                    "slice_id": counter["count"],
                },
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=(150, 150),
            overlap_wh=(20, 20),
            overlap_filter=OverlapFilter.NON_MAX_MERGE,
        )
        with pytest.warns(SupervisionWarnings) as records:
            detections = slicer(image)

        messages = " ".join(str(record.message) for record in records)
        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image
        assert "slice_id" in messages
        assert SOURCE_IMAGE_METADATA_FIELD not in messages

    def test_all_slices_empty_source_image_absent_without_crash(self) -> None:
        """All-empty per-slice results merge to an empty `Detections`, cleanly.

        Every slice's callback returns zero detections, so the `non_empty` filter in
        `_merge_slice_detections` collapses to an empty list before any `source_image`
        recovery or `merge_metadata_lenient` call runs. This must not crash, and
        `source_image` must be genuinely absent from the merged result rather than
        silently expected but missing.
        """
        rng = np.random.default_rng(9)
        image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)

        def empty_callback(slice_img: np.ndarray) -> Detections:
            """Return zero detections carrying a per-tile source image."""
            detections = Detections.empty()
            detections.metadata = {SOURCE_IMAGE_METADATA_FIELD: slice_img.copy()}
            return detections

        slicer = InferenceSlicer(
            callback=empty_callback, slice_wh=(100, 100), overlap_wh=(20, 20)
        )

        detections = slicer(image)

        assert detections.is_empty()
        assert SOURCE_IMAGE_METADATA_FIELD not in detections.metadata

    @pytest.mark.parametrize(
        "as_pil",
        [
            pytest.param(False, id="ndarray-input"),
            pytest.param(True, id="pil-input"),
        ],
    )
    def test_single_non_empty_slice_restores_source_image(self, as_pil: bool) -> None:
        """A single-slice grid still restores `source_image`, for both input types.

        `slice_wh` at least as large as the image produces exactly one slice, so
        `_merge_slice_detections` sees a single-element `non_empty` list — the path
        `merge_metadata_lenient` handles via its single-dictionary case. ndarray and PIL
        inputs must behave identically here.
        """
        rng = np.random.default_rng(8)
        array = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
        image: np.ndarray | Image.Image = Image.fromarray(array) if as_pil else array

        def callback(slice_img: np.ndarray) -> Detections:
            """Return one detection carrying its own tile as source image."""
            return Detections(
                xyxy=np.array([[10, 10, 50, 50]]),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                metadata={SOURCE_IMAGE_METADATA_FIELD: slice_img.copy()},
            )

        slicer = InferenceSlicer(callback=callback, slice_wh=(200, 200))
        with warnings.catch_warnings(record=True) as recorded_warnings:
            warnings.simplefilter("always")
            # `ImageType` is a constrained TypeVar, so narrow the union per branch.
            if isinstance(image, Image.Image):
                detections = slicer(image)
            else:
                detections = slicer(image)

        # Keep only the dropped-metadata-key warnings; `always` also records others.
        dropped_warnings = [
            w
            for w in recorded_warnings
            if issubclass(w.category, SupervisionWarnings)
            and "dropped metadata keys" in str(w.message)
        ]
        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image
        assert dropped_warnings == []

    def test_dropped_metadata_warning_fires_once_with_threads_and_nmm(self) -> None:
        """Metadata reconciliation still works with real threads and NMM combined.

        Combines `thread_workers > 1` (concurrent slice execution) with
        `OverlapFilter.NON_MAX_MERGE` and metadata that conflicts across slices — a
        combination no existing test exercises. `source_image` must still be restored,
        and the dropped-key warning must still fire exactly once, despite detections
        arriving from multiple worker threads.
        """
        rng = np.random.default_rng(11)
        image = rng.integers(0, 255, (512, 512, 3), dtype=np.uint8)
        counter_lock = threading.Lock()
        counter = {"count": 0}

        def callback(slice_img: np.ndarray) -> Detections:
            """Return overlapping detections with a per-tile id and source image."""
            with counter_lock:
                counter["count"] += 1
                tile_id = counter["count"]
            return Detections(
                xyxy=np.array([[10, 10, 60, 60], [12, 12, 62, 62]]),
                class_id=np.array([0, 0]),
                confidence=np.array([0.9, 0.8]),
                metadata={
                    SOURCE_IMAGE_METADATA_FIELD: slice_img,
                    "slice_id": tile_id,
                },
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            thread_workers=4,
            overlap_filter=OverlapFilter.NON_MAX_MERGE,
        )
        with warnings.catch_warnings(record=True) as recorded_warnings:
            warnings.simplefilter("always")
            detections = slicer(image)

        # Keep only the dropped-metadata-key warnings; `always` also records others.
        dropped_warnings = [
            w
            for w in recorded_warnings
            if issubclass(w.category, SupervisionWarnings)
            and "dropped metadata keys" in str(w.message)
        ]
        assert len(dropped_warnings) == 1
        assert "slice_id" in str(dropped_warnings[0].message)
        assert detections.metadata[SOURCE_IMAGE_METADATA_FIELD] is image


class TestInferenceSlicerDroppedMetadataWarning:
    """Dropped per-slice metadata keys are reported once per slicer instance."""

    @staticmethod
    def _non_uniform_callback(slice_img: np.ndarray) -> Detections:
        """Return one detection whose metadata differs from tile to tile."""
        return Detections(
            xyxy=np.array([[10, 10, 30, 30]]),
            class_id=np.array([0]),
            confidence=np.array([0.9]),
            metadata={
                "camera_id": int(slice_img[0, 0, 0]),
                "video_name": str(slice_img[0, 0, 1]),
                "shared": "constant",
            },
        )

    def test_warns_once_naming_every_dropped_key(self) -> None:
        """Non-uniform metadata across slices warns once, naming all lost keys.

        Pre-PR this scenario raised a `ValueError` naming the conflicting key; the
        lenient merge must not turn that into silent data loss.
        """
        rng = np.random.default_rng(10)
        image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=self._non_uniform_callback,
            slice_wh=(100, 100),
            overlap_wh=(20, 20),
        )

        with pytest.warns(SupervisionWarnings, match="dropped metadata keys") as record:
            detections = slicer(image)

        assert len(record) == 1
        message = str(record[0].message)
        assert "camera_id" in message
        assert "video_name" in message
        assert "shared" not in message
        assert detections.metadata["shared"] == "constant"

    def test_no_warning_when_metadata_is_uniform(self) -> None:
        """Slices agreeing on every metadata key merge without any warning.

        Guards against a warning that fires on the common case, which would train users
        to ignore it.
        """
        rng = np.random.default_rng(11)
        image = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)

        def callback(slice_img: np.ndarray) -> Detections:
            """Return one detection carrying identical metadata on every tile."""
            return Detections(
                xyxy=np.array([[10, 10, 30, 30]]),
                class_id=np.array([0]),
                confidence=np.array([0.9]),
                metadata={"camera_id": 7},
            )

        slicer = InferenceSlicer(
            callback=callback, slice_wh=(100, 100), overlap_wh=(20, 20)
        )

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            detections = slicer(image)

        assert [w for w in record if issubclass(w.category, SupervisionWarnings)] == []
        assert detections.metadata["camera_id"] == 7

    def test_warns_once_across_repeated_calls_with_threads(self) -> None:
        """One instance warns a single time even across threaded repeated calls.

        `thread_workers > 1` plus a second `__call__` is the case that would emit
        duplicates or race on the flag if the warn-once guard were unlocked.
        """
        rng = np.random.default_rng(12)
        image = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
        slicer = InferenceSlicer(
            callback=self._non_uniform_callback,
            slice_wh=(100, 100),
            overlap_wh=(20, 20),
            thread_workers=4,
        )

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            slicer(image)
            slicer(image)

        dropped = [w for w in record if "dropped metadata keys" in str(w.message)]
        assert len(dropped) == 1
        assert issubclass(dropped[0].category, SupervisionWarnings)


class TestInferenceSlicerPredictSlices:
    """Tests for
    :meth:`~supervision.detection.inference.inference_slicer.InferenceSlicer.predict_slices`.
    """

    @staticmethod
    def _make_fake_raster(data: np.ndarray, is_projected: bool) -> Any:
        """Build a minimal WindowedRasterDataset stub for raster tests."""

        class _FakeRaster:
            width: int = data.shape[2]
            height: int = data.shape[1]
            crs: object | None = SimpleNamespace(is_projected=is_projected)

            def read(self, window: Any) -> np.ndarray:
                (r0, r1), (c0, c1) = window
                return data[:, r0:r1, c0:c1]

        return _FakeRaster()

    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("thread_workers", [1, 4])
    def test_returns_unmerged_full_image_slices_in_source_order(
        self, batch_size: int, thread_workers: int
    ) -> None:
        """Overlapping detections stay unmerged in source order while call merges."""
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        image[:, :32, 0] = 1
        image[:, 64:, 0] = 2

        def single_callback(tile: np.ndarray) -> Detections:
            """Emit the same full-image object `[38, 10, 56, 30]` in both tiles."""
            if int(tile[0, 0, 0]) == 1:
                return Detections(
                    xyxy=np.array([[38.0, 10.0, 56.0, 30.0]], dtype=np.float32),
                    confidence=np.array([0.9], dtype=np.float32),
                    class_id=np.array([1]),
                    tracker_id=np.array([1]),
                )
            return Detections(
                xyxy=np.array([[6.0, 10.0, 24.0, 30.0]], dtype=np.float32),
                confidence=np.array([0.7], dtype=np.float32),
                class_id=np.array([1]),
                tracker_id=np.array([2]),
            )

        def batch_callback(tiles: list[np.ndarray]) -> list[Detections]:
            """Delegate batched tiles to single_callback preserving order."""
            return [single_callback(tile) for tile in tiles]

        slicer = InferenceSlicer(
            callback=single_callback if batch_size == 1 else batch_callback,
            slice_wh=(64, 64),
            overlap_wh=(32, 0),
            overlap_filter=OverlapFilter.NON_MAX_SUPPRESSION,
            iou_threshold=0.5,
            thread_workers=thread_workers,
            batch_size=batch_size,
        )

        slices = slicer.predict_slices(image)
        expected_regions = slicer._generate_offset(
            resolution_wh=(96, 64),
            slice_wh=(64, 64),
            overlap_wh=(32, 0),
        )
        assert len(slices) == len(expected_regions)

        expected_box = np.array([[38.0, 10.0, 56.0, 30.0]], dtype=np.float32)
        for (slice_xyxy, det), expected_xyxy in zip(
            slices, expected_regions, strict=True
        ):
            assert np.array_equal(slice_xyxy, expected_xyxy)
            assert len(det) == 1
            assert np.allclose(det.xyxy, expected_box)

        merged_call = slicer(image)
        assert len(merged_call) == 1
        assert np.allclose(merged_call.xyxy, expected_box)
        assert merged_call.tracker_id is not None
        assert merged_call.tracker_id.tolist() == [1]

        merged_direct = Detections.merge([d for _, d in slices]).with_nms(
            threshold=0.5, class_agnostic=False
        )
        assert np.allclose(merged_direct.xyxy, merged_call.xyxy)
        assert merged_direct.class_id is not None
        assert merged_call.class_id is not None
        assert np.array_equal(merged_direct.class_id, merged_call.class_id)

    def test_out_of_order_thread_completion_still_yields_source_order(self) -> None:
        """Faster later slices do not reorder `(slice_xyxy, detections)` pairs."""
        image = np.zeros((32, 128, 3), dtype=np.uint8)
        for idx in range(4):
            image[:, idx * 32 : (idx + 1) * 32, 0] = idx + 1

        gate = threading.Event()
        gate_signaled: list[bool] = []

        def callback(tile: np.ndarray) -> Detections:
            """Delay slice index 1 until slice index 3 signals completion."""
            marker = int(tile[0, 0, 0])
            if marker == 2:
                gate_signaled.append(gate.wait(timeout=2.0))
            elif marker == 4:
                gate.set()
            return Detections(
                xyxy=np.array([[1.0, 1.0, 5.0, 5.0]], dtype=np.float32),
                confidence=np.array([0.8]),
                class_id=np.array([marker]),
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=32,
            overlap_wh=0,
            thread_workers=3,
        )
        slices = slicer.predict_slices(image)

        assert gate_signaled == [True]
        assert [box.tolist() for box, _ in slices] == [
            [0, 0, 32, 32],
            [32, 0, 64, 32],
            [64, 0, 96, 32],
            [96, 0, 128, 32],
        ]
        assert [
            int(det.class_id[0]) for _, det in slices if det.class_id is not None
        ] == [1, 2, 3, 4]
        assert [float(det.xyxy[0, 0]) for _, det in slices] == [1.0, 33.0, 65.0, 97.0]

    def test_preserves_compact_masks_and_skipped_empty_slices(self) -> None:
        """Empty slices stay paired and non-origin compact masks translate offset."""
        image = np.zeros((32, 64, 3), dtype=np.uint8)
        image[:, 32:, 0] = 1

        def callback(tile: np.ndarray) -> Detections:
            """Return empty on the left origin slice and a mask on the right slice."""
            if int(tile[0, 0, 0]) == 0:
                return Detections.empty()
            mask = np.zeros((1, 32, 32), dtype=bool)
            mask[0, 4:12, 6:14] = True
            return Detections(
                xyxy=np.array([[6.0, 4.0, 14.0, 12.0]], dtype=np.float32),
                mask=mask,
                confidence=np.array([0.95]),
                class_id=np.array([0]),
            )

        slicer = InferenceSlicer(
            callback=callback,
            slice_wh=32,
            overlap_wh=0,
            compact_masks=True,
        )
        slices = slicer.predict_slices(image)
        assert len(slices) == 2

        box0, det0 = slices[0]
        box1, det1 = slices[1]
        assert box0.tolist() == [0, 0, 32, 32]
        assert det0.is_empty()

        assert box1.tolist() == [32, 0, 64, 32]
        assert len(det1) == 1
        assert np.allclose(det1.xyxy, [[38.0, 4.0, 46.0, 12.0]])
        assert isinstance(det1.mask, CompactMask)
        assert det1.mask.image_shape == (32, 64)
        dense = det1.mask.to_dense()
        assert dense.shape == (1, 32, 64)
        assert dense[0, 4:12, 38:46].all()
        assert int(dense.sum()) == 8 * 8

    def test_predicts_projected_raster_dataset(self) -> None:
        """Windowed rasters with projected CRSs slice lazily without full load."""
        data = np.zeros((3, 32, 64), dtype=np.uint16)
        raster = self._make_fake_raster(data, is_projected=True)

        def callback(tile: np.ndarray) -> Detections:
            assert tile.dtype == np.uint16
            return Detections(xyxy=np.array([[2.0, 3.0, 10.0, 12.0]], dtype=np.float32))

        slicer = InferenceSlicer(callback=callback, slice_wh=32, overlap_wh=0)
        slices = slicer.predict_slices(raster)
        assert [box.tolist() for box, _ in slices] == [[0, 0, 32, 32], [32, 0, 64, 32]]
        assert [det.xyxy.tolist() for _, det in slices] == [
            [[2.0, 3.0, 10.0, 12.0]],
            [[34.0, 3.0, 42.0, 12.0]],
        ]

    def test_raises_for_geographic_crs_raster_dataset(self) -> None:
        """Windowed rasters with geographic CRSs raise a ValueError."""
        data = np.zeros((3, 32, 64), dtype=np.uint16)
        raster = self._make_fake_raster(data, is_projected=False)

        def callback(tile: np.ndarray) -> Detections:
            return Detections.empty()

        slicer = InferenceSlicer(callback=callback, slice_wh=32, overlap_wh=0)
        with pytest.raises(ValueError, match="projected coordinate reference system"):
            slicer.predict_slices(raster)
