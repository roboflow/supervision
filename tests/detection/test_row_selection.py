"""Characterize row selection across detections, compact masks, and keypoints."""

from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pytest

from supervision import Detections, KeyPoints
from supervision.config import KEYPOINT_VISIBILITY_DATA_FIELD
from supervision.detection.shapes.compact_mask import CompactMask
from supervision.key_points.core import Index1D, Index2D
from supervision.utils.internal import SupervisionWarnings

#: Scalar selectors retain the row axis except when decoding a single compact mask.
_SCALAR_INDICES = [
    1,
    -1,
    pytest.param(np.int64(1), id="int64-scalar"),
    pytest.param(np.uint8(1), id="uint8-scalar"),
    pytest.param(np.array(1), id="zero-dimensional-int"),
]

#: Selectors with the same row positions as NumPy in all four containers.
_ROW_INDICES = [
    *_SCALAR_INDICES,
    pytest.param(np.array([True, False, True]), id="bool-mask"),
    pytest.param([True, False, True], id="bool-list"),
    pytest.param([np.True_, np.False_, np.True_], id="numpy-bool-list"),
    pytest.param([2, 0, 2], id="int-list-reordered-with-repeat"),
    pytest.param(np.array([2, 0, 2]), id="int-array-reordered-with-repeat"),
    pytest.param(np.array([2, 0, 2], dtype=np.uint8), id="uint8-array"),
    pytest.param(slice(1, None), id="slice"),
    pytest.param(slice(None, None, -1), id="negative-step-slice"),
    pytest.param([], id="empty-list"),
    pytest.param(np.array([], dtype=int), id="empty-int-array"),
    pytest.param(np.zeros(3, dtype=bool), id="all-false-mask"),
]

#: Use the public mask representation as a separate axis for detections.
_MaskKind = Literal["dense", "compact"]

#: NumPy changed the handling of zero-dimensional masks and nested indices.
_NUMPY_VERSION = np.lib.NumpyVersion(np.__version__)


def _mask_inputs() -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int_]]:
    """Build distinguishable masks with different positions and crop sizes."""
    masks = np.zeros((3, 5, 6), dtype=bool)
    masks[0, 0, 1:3] = True
    masks[1, 1:3, 3] = True
    masks[2, 3:5, 4:6] = True
    boxes = np.array([[1, 0, 2, 0], [3, 1, 3, 2], [4, 3, 5, 4]], dtype=int)
    return masks, boxes


def _detections(mask_kind: _MaskKind) -> Detections:
    """Build detections with all row fields and the requested mask storage."""
    masks, boxes = _mask_inputs()
    mask: npt.NDArray[np.bool_] | CompactMask = masks
    if mask_kind == "compact":
        mask = CompactMask.from_dense(masks, boxes, image_shape=(5, 6))
    return Detections(
        xyxy=boxes,
        mask=mask,
        confidence=np.array([0.6, 0.8, 0.9]),
        class_id=np.array([3, 5, 7]),
        tracker_id=np.array([71, 91, 21]),
        data={"names": ["first", "second", "third"], "scores": boxes[:, :2].copy()},
    )


def _compact_masks() -> CompactMask:
    """Build compact masks with distinguishable pixels and crop metadata."""
    masks, boxes = _mask_inputs()
    return CompactMask.from_dense(masks, boxes, image_shape=(5, 6))


def _keypoints() -> KeyPoints:
    """Build three skeletons with distinct row and anchor data."""
    return KeyPoints(
        xy=np.arange(24, dtype=np.float32).reshape(3, 4, 2),
        class_id=np.array([3, 5, 7], dtype=int),
        keypoint_confidence=(np.arange(12).reshape(3, 4) / 16).astype(np.float32),
        detection_confidence=np.array([0.6, 0.8, 0.9], dtype=np.float32),
        visible=np.array(
            [[True, False, False, True], [False, True, True, False], [True] * 4]
        ),
        data={
            "names": ["first", "second", "third"],
            "scores": np.arange(6).reshape(3, 2),
            KEYPOINT_VISIBILITY_DATA_FIELD: np.arange(12).reshape(3, 4),
        },
    )


def _assert_array_selection(
    actual: npt.NDArray[np.generic] | None,
    original: npt.NDArray[np.generic] | None,
    rows: npt.NDArray[np.int_],
    anchors: npt.NDArray[np.int_] | slice = slice(None),
) -> None:
    """Check that the result retains the selected array values and axes."""
    assert original is not None
    assert actual is not None
    np.testing.assert_array_equal(actual, original[rows][:, anchors])


def _assert_row_data(
    result: Detections | KeyPoints,
    original: Detections | KeyPoints,
    rows: npt.NDArray[np.int_],
) -> None:
    """Check values and storage types for list- and array-valued row data."""
    names = original.data["names"]
    assert result.data.keys() == original.data.keys()
    assert isinstance(names, list)
    assert isinstance(result.data["names"], list)
    assert result.data["names"] == [names[row] for row in rows]
    assert isinstance(result.data["scores"], np.ndarray)
    np.testing.assert_array_equal(
        result.data["scores"], np.asarray(original.data["scores"])[rows]
    )


def _assert_compact_rows(
    result: CompactMask, original: CompactMask, rows: npt.NDArray[np.int_]
) -> None:
    """Check that pixels, crop metadata, and the image shape follow selection."""
    np.testing.assert_array_equal(result.to_dense(), original.to_dense()[rows])
    np.testing.assert_array_equal(result.offsets, original.offsets[rows])
    np.testing.assert_array_equal(result.bbox_xyxy, original.bbox_xyxy[rows])
    assert result.image_shape == original.image_shape


def _assert_mask_selection(
    result: CompactMask | npt.NDArray[np.bool_],
    original: CompactMask,
    rows: npt.NDArray[np.int_],
) -> None:
    """Check the return type and row values for scalar and grouped masks."""
    if rows.ndim == 0:
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, original.to_dense()[rows])
    else:
        assert isinstance(result, CompactMask)
        _assert_compact_rows(result, original, rows)


def _assert_mask_copy(result: Detections, original: Detections) -> None:
    """Check dense storage or compact offsets for memory sharing."""
    if isinstance(original.mask, CompactMask):
        assert isinstance(result.mask, CompactMask)
        assert not np.shares_memory(result.mask.offsets, original.mask.offsets)
    else:
        assert isinstance(original.mask, np.ndarray)
        assert isinstance(result.mask, np.ndarray)
        assert not np.shares_memory(result.mask, original.mask)


def _assert_detection_rows(
    result: object, original: Detections, rows: npt.NDArray[np.int_]
) -> None:
    """Check that every detection field follows the chosen rows."""
    assert isinstance(result, Detections)
    np.testing.assert_array_equal(result.xyxy, original.xyxy[rows])
    np.testing.assert_array_equal(result.class_id, np.asarray(original.class_id)[rows])
    np.testing.assert_array_equal(
        result.confidence, np.asarray(original.confidence)[rows]
    )
    np.testing.assert_array_equal(
        result.tracker_id, np.asarray(original.tracker_id)[rows]
    )
    _assert_row_data(result, original, rows)
    if isinstance(original.mask, CompactMask):
        assert isinstance(result.mask, CompactMask)
        _assert_compact_rows(result.mask, original.mask, rows)
    else:
        assert isinstance(result.mask, np.ndarray)
        np.testing.assert_array_equal(result.mask, np.asarray(original.mask)[rows])


def _assert_keypoint_rows(
    result: object,
    original: KeyPoints,
    rows: npt.NDArray[np.int_],
    anchors: npt.NDArray[np.int_] | slice = slice(None),
) -> None:
    """Check that object fields follow rows and joint fields also follow anchors."""
    assert isinstance(result, KeyPoints)
    _assert_array_selection(result.xy, original.xy, rows, anchors)
    _assert_array_selection(
        result.keypoint_confidence, original.keypoint_confidence, rows, anchors
    )
    _assert_array_selection(result.visible, original.visible, rows, anchors)
    np.testing.assert_array_equal(result.class_id, np.asarray(original.class_id)[rows])
    np.testing.assert_array_equal(
        result.detection_confidence, np.asarray(original.detection_confidence)[rows]
    )
    _assert_row_data(result, original, rows)
    assert isinstance(result.data[KEYPOINT_VISIBILITY_DATA_FIELD], np.ndarray)
    np.testing.assert_array_equal(
        result.data[KEYPOINT_VISIBILITY_DATA_FIELD],
        np.asarray(original.data[KEYPOINT_VISIBILITY_DATA_FIELD])[rows][:, anchors],
    )


@pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
def test_detections_select_rejects_invalid_result_before_boolean_warning() -> None:
    """A selection whose result fails validation raises without a warning."""
    xyxy = np.ma.array(np.zeros((2, 4)), mask=[[False] * 4, [True] * 4])
    original = Detections(xyxy=xyxy)

    with pytest.raises(ValueError, match="finite numeric"):
        original.select(True)


@pytest.mark.parametrize("mask_kind", ["dense", "compact"])
class TestDetectionsRowSelection:
    """Characterize selection with both mask representations."""

    @pytest.mark.parametrize("index", _ROW_INDICES)
    def test_selects_numpy_rows(self, mask_kind: _MaskKind, index: Index1D) -> None:
        """NumPy row positions apply to every detection field."""
        original = _detections(mask_kind)
        rows = np.atleast_1d(np.arange(len(original))[index])

        result = original[cast(Any, index)]

        _assert_detection_rows(result, original, rows)

    @pytest.mark.parametrize("index", [False, True])
    def test_selects_integer_row_for_python_bool(
        self, mask_kind: _MaskKind, index: bool
    ) -> None:
        """A Python boolean currently selects its integer row."""
        original = _detections(mask_kind)
        rows = np.array([int(index)])

        with pytest.warns(
            SupervisionWarnings, match=r"deprecated in 0\.34\.0.*TypeError.*0\.37\.0"
        ):
            result = original.select(index)

        _assert_detection_rows(result, original, rows)

    @pytest.mark.parametrize(
        ("index", "error", "match"),
        [
            pytest.param(
                np.True_,
                TypeError,
                "Unsupported index type",
                id="numpy-bool-type-error",
            ),
            pytest.param(
                np.array(True),
                TypeError,
                "iteration over a 0-d array",
                id="zero-dimensional-bool-type-error",
            ),
            pytest.param(
                np.array([True, False]),
                IndexError,
                "boolean index did not match indexed array",
                id="short-mask-index-error",
            ),
            pytest.param(
                np.array([[0], [2]]),
                TypeError,
                "only integer scalar arrays",
                id="two-dimensional-int-type-error",
            ),
            pytest.param(
                5, IndexError, "list index out of range", id="row-out-of-range"
            ),
        ],
    )
    def test_rejects_current_unsupported_indices(
        self, mask_kind: _MaskKind, index: object, error: type[Exception], match: str
    ) -> None:
        """Unsupported indices currently raise with the recorded error."""
        original = _detections(mask_kind)

        with pytest.raises(error, match=match):
            original[cast(Any, index)]

    def test_slice_copies_array_fields(self, mask_kind: _MaskKind) -> None:
        """A detection slice owns its array data and mask storage."""
        original = _detections(mask_kind)
        index = slice(0, 2)

        result = original.select(index)

        assert not np.shares_memory(result.xyxy, original.xyxy)
        assert not np.shares_memory(result.confidence, original.confidence)
        assert not np.shares_memory(result.class_id, original.class_id)
        assert not np.shares_memory(result.tracker_id, original.tracker_id)
        assert not np.shares_memory(result.data["scores"], original.data["scores"])
        _assert_mask_copy(result, original)


class TestCompactMaskRowSelection:
    """Characterize indexing directly on encoded masks."""

    @pytest.mark.parametrize("index", _ROW_INDICES)
    def test_selects_numpy_rows(self, index: Index1D) -> None:
        """Scalar rows decode densely and other selections retain compact masks."""
        original = _compact_masks()
        rows = np.asarray(np.arange(len(original))[index])

        result = original[index]

        _assert_mask_selection(result, original, rows)

    @pytest.mark.parametrize(
        ("index", "rows", "message"),
        [
            pytest.param(
                False, 0, "Boolean scalar", id="python-bool-selects-dense-row-zero"
            ),
            pytest.param(
                True, 1, "Boolean scalar", id="python-bool-selects-dense-row-one"
            ),
            pytest.param(
                np.array([False, True]),
                [1],
                "Boolean mask length",
                id="short-mask-silently-selects-row-one",
            ),
            pytest.param([True, False], [0], "Boolean mask length", id="short-list"),
            pytest.param(
                np.array([False, True, True, False]),
                [1, 2],
                "Boolean mask length",
                id="long-mask",
            ),
            pytest.param(
                [True, False, False, False], [0], "Boolean mask length", id="long-list"
            ),
        ],
    )
    def test_retains_current_rows(
        self, index: Index1D, rows: int | list[int], message: str
    ) -> None:
        """Python booleans and mismatched masks currently select the recorded rows."""
        original = _compact_masks()

        with pytest.warns(
            SupervisionWarnings, match=rf"{message}.*deprecated in 0\.34\.0.*0\.37\.0"
        ):
            result = original[index]

        _assert_mask_selection(result, original, np.array(rows, dtype=int))

    @pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
    @pytest.mark.parametrize(
        ("index", "error", "match"),
        [
            pytest.param(
                np.True_,
                TypeError,
                "object is not iterable",
                id="numpy-bool-type-error",
            ),
            pytest.param(
                np.array(True),
                DeprecationWarning,
                "Calling nonzero on 0d arrays",
                id="zero-dimensional-bool-numpy-deprecation",
                marks=pytest.mark.skipif(
                    _NUMPY_VERSION >= "2.1.0", reason="NumPy raises a ValueError"
                ),
            ),
            pytest.param(
                np.array(True),
                ValueError,
                "nonzero on 0d arrays",
                id="zero-dimensional-bool-value-error",
                marks=pytest.mark.skipif(
                    _NUMPY_VERSION < "2.1.0", reason="NumPy emits a deprecation warning"
                ),
            ),
            pytest.param(
                np.array([False, False, False, True]),
                IndexError,
                "list index out of range",
                id="long-mask-selects-out-of-bounds-row",
            ),
            pytest.param(
                5, IndexError, "index 5 is out of bounds", id="row-out-of-range"
            ),
        ],
    )
    def test_rejects_current_unsupported_indices(
        self, index: object, error: type[Exception], match: str
    ) -> None:
        """Unsupported indices currently raise with the recorded error."""
        original = _compact_masks()

        with pytest.raises(error, match=match):
            original[cast(Index1D, index)]

    @pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
    def test_selects_no_rows_for_empty_bool_mask(self) -> None:
        """An empty boolean mask selects nothing, as it does for dense masks."""
        original = _compact_masks()

        result = original[np.array([], dtype=bool)]

        _assert_mask_selection(result, original, np.array([], dtype=int))

    def test_mask_length_comes_from_array_shape(self) -> None:
        """The selector length is its first axis, not what `__len__` reports."""

        class _ReportsThreeRows(np.ndarray):
            """Boolean array whose `__len__` disagrees with its shape."""

            def __len__(self) -> int:
                return 3

        original = _compact_masks()
        index = np.array([True, False]).view(_ReportsThreeRows)

        with pytest.warns(SupervisionWarnings, match="Boolean mask length 2"):
            result = original[index]

        _assert_mask_selection(result, original, np.array([0], dtype=int))

    @pytest.mark.parametrize(
        "index",
        [
            pytest.param(np.array([[0], [2]]), id="integer-array"),
            pytest.param(np.array([[True], [False], [True]]), id="boolean-array"),
            pytest.param([[0], [2]], id="nested-integer-list"),
            pytest.param([[True], [False], [True]], id="nested-boolean-list"),
            pytest.param([[0], [1, 2]], id="ragged-integer-list"),
            pytest.param(np.empty((0, 1, 1), dtype=int), id="empty-three-dimensional"),
        ],
    )
    def test_rejects_multidimensional_indices(self, index: object) -> None:
        """Row index arrays and lists must be one-dimensional."""
        original = _compact_masks()

        with pytest.raises(
            IndexError, match="CompactMask row index arrays must be one-dimensional"
        ):
            original[cast(Index1D, index)]


class TestKeyPointsRowSelection:
    """Characterize object and combined object/anchor selection."""

    @pytest.mark.parametrize("index", _ROW_INDICES)
    def test_selects_numpy_rows(self, index: Index1D) -> None:
        """NumPy row positions apply to every keypoint field."""
        original = _keypoints()
        rows = np.atleast_1d(np.arange(len(original))[index])

        result = original[index]

        _assert_keypoint_rows(result, original, rows)

    @pytest.mark.parametrize(
        ("index", "rows", "anchors"),
        [
            pytest.param(
                np.array(True), [0], slice(None), id="0d-true-selects-row-zero"
            ),
            pytest.param(
                np.array(False), [], slice(None), id="0d-false-selects-no-rows"
            ),
            pytest.param((np.array(False), 1), [], np.array([1]), id="empty-scalar"),
            pytest.param(
                (np.array(False), np.array(1)), [], np.array([1]), id="empty-0d"
            ),
            pytest.param(
                (np.array(True), np.array(1)), [0], np.array([1]), id="single-0d"
            ),
        ],
    )
    def test_retains_rows_for_zero_dimensional_bool(
        self, index: Index1D | Index2D, rows: list[int], anchors: np.ndarray | slice
    ) -> None:
        """A zero-dimensional boolean array selects the first object or none."""
        original = _keypoints()

        with pytest.warns(
            SupervisionWarnings, match=r"deprecated in 0\.34\.0.*TypeError.*0\.37\.0"
        ):
            result = original.select(index)

        _assert_keypoint_rows(result, original, np.array(rows, dtype=int), anchors)

    @pytest.mark.parametrize(
        ("index", "error", "match"),
        [
            pytest.param(
                True,
                IndexError,
                "boolean index has length 1, but object count is 3",
                id="python-bool-length-one-mask-index-error",
            ),
            pytest.param(
                np.True_,
                TypeError,
                "Unsupported index type",
                id="numpy-bool-type-error",
            ),
            pytest.param(
                np.array([True, False]),
                IndexError,
                "boolean index has length 2, but object count is 3",
                id="short-mask-index-error",
            ),
            pytest.param(
                np.array([[0], [2]]),
                TypeError,
                "only integer scalar arrays",
                id="two-dimensional-int-type-error",
            ),
            pytest.param(
                5, IndexError, "index 5 is out of bounds", id="row-out-of-range"
            ),
        ],
    )
    def test_rejects_current_unsupported_indices(
        self, index: object, error: type[Exception], match: str
    ) -> None:
        """Unsupported indices currently raise with the recorded error."""
        original = _keypoints()

        with pytest.raises(error, match=match):
            original[cast(Index1D, index)]

    @pytest.mark.parametrize(
        ("index", "expected"),
        [
            pytest.param((np.True_, 0), [[[0, 1], [2, 3], [4, 5]]], id="numpy-scalar"),
            pytest.param(
                (np.array(False), np.array(1)), np.empty((0, 1, 2)), id="empty-rows"
            ),
        ],
    )
    def test_numpy_bool_row_with_anchor(
        self, index: Index2D, expected: npt.ArrayLike
    ) -> None:
        """Boolean row selection retains the selected skeleton and joint axes."""
        original = KeyPoints(xy=np.arange(12, dtype=np.float32).reshape(2, 3, 2))

        with pytest.warns(SupervisionWarnings, match="Boolean scalar row indexing"):
            result = original[index]

        assert isinstance(result, KeyPoints)
        np.testing.assert_array_equal(result.xy, expected)

    @pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
    def test_rejects_invalid_result_before_boolean_warning(self) -> None:
        """A selection that cannot build a valid result raises without a warning."""
        original = KeyPoints(xy=np.zeros((1, 1, 2)), class_id=np.array([0]))

        with pytest.raises(ValueError, match="class_id"):
            original[False, 0]

    @pytest.mark.parametrize("row", _SCALAR_INDICES)
    @pytest.mark.parametrize(
        "anchor",
        [
            pytest.param([3, 0], id="anchor-list"),
            pytest.param(slice(1, None, 2), id="anchor-slice"),
            pytest.param(np.array([False, True, True, False]), id="anchor-bool-mask"),
        ],
    )
    def test_selects_one_row_and_numpy_anchors(
        self, row: Index1D, anchor: Index1D
    ) -> None:
        """Scalar rows keep the object axis while joint fields follow the anchors."""
        original = _keypoints()
        rows = np.atleast_1d(np.arange(len(original))[row])
        anchors = np.arange(original.xy.shape[1])[anchor]

        result = original.select((row, anchor))

        _assert_keypoint_rows(result, original, rows, anchors)

    @pytest.mark.parametrize(
        ("index", "rows", "anchors"),
        [
            pytest.param(slice(0, 2), [0, 1], [0, 1, 2, 3], id="row-slice"),
            pytest.param((slice(None), 2), [0, 1, 2], [2], id="scalar-anchor"),
            pytest.param(
                (slice(1, None), slice(None, None, -2)),
                [1, 2],
                [3, 1],
                id="row-and-anchor-slices",
            ),
            pytest.param((slice(None), [2, 0]), [0, 1, 2], [2, 0], id="anchor-list"),
            pytest.param(
                np.tile([True, False, True, False], (3, 1)),
                [0, 1, 2],
                [0, 2],
                id="per-row-anchor-mask",
            ),
        ],
    )
    def test_indexing_copies_array_fields(
        self, index: Index1D | Index2D, rows: list[int], anchors: list[int]
    ) -> None:
        """Indexed keypoints retain selected values in independent arrays."""
        original = _keypoints()
        original["frame"] = np.array(42)

        result = original[index]

        _assert_keypoint_rows(result, original, np.array(rows), np.array(anchors))
        assert isinstance(result, KeyPoints)
        np.testing.assert_array_equal(result.data["frame"], original.data["frame"])
        assert not np.shares_memory(result.xy, original.xy)
        assert not np.shares_memory(result.class_id, original.class_id)
        assert not np.shares_memory(
            result.keypoint_confidence, original.keypoint_confidence
        )
        assert not np.shares_memory(
            result.detection_confidence, original.detection_confidence
        )
        assert not np.shares_memory(result.visible, original.visible)
        assert not np.shares_memory(result.data["scores"], original.data["scores"])
        assert not np.shares_memory(result.data["frame"], original.data["frame"])
        assert not np.shares_memory(
            result.data[KEYPOINT_VISIBILITY_DATA_FIELD],
            original.data[KEYPOINT_VISIBILITY_DATA_FIELD],
        )

    def test_empty_keypoints_selection_owns_arrays(self) -> None:
        """Selecting from an empty KeyPoints returns arrays that own their data."""
        original = KeyPoints.empty()

        result = original.select(slice(None))

        assert result.xy.flags.owndata
        assert result.xy is not original.xy
