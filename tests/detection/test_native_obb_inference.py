"""Test native Inference oriented boxes and their compatibility fallbacks."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from decimal import Decimal
from fractions import Fraction
from typing import Any, NoReturn

import numpy as np
import pytest

import supervision as sv
from supervision import _cv2 as cv2
from supervision.config import (
    CLASS_HEADING_METADATA_FIELD,
    CLASS_NAME_DATA_FIELD,
    DETECTION_ID_DATA_FIELD,
    HEADING_DATA_FIELD,
    IMAGE_DIMENSIONS_METADATA_FIELD,
    NATIVE_OBB_DATA_FIELD,
    ORIENTED_BOX_COORDINATES,
    SOURCE_IMAGE_METADATA_FIELD,
)
from supervision.detection.overlap.iou import OverlapFilter
from supervision.utils.internal import SupervisionWarnings


def _response() -> dict[str, Any]:
    """Build same-footprint detections with opposite observed semantic fronts."""
    return {
        "task_type": "oriented-object-detection",
        "class_heading": {"plane": True, "stone": False},
        "image": {"width": 101, "height": 79},
        "predictions": [
            {
                "obb": [40.25, 30.75, 12.5, 25.75, -2.9],
                "class": "plane",
                "class_id": 7,
                "confidence": 0.6,
                "heading": True,
                "detection_id": "first",
            },
            {
                "obb": [40.25, 30.75, 12.5, 25.75, -2.9 + math.pi],
                "class": "plane",
                "class_id": 7,
                "confidence": 0.9,
                "heading": True,
                "detection_id": "second",
            },
        ],
    }


@pytest.fixture
def native_response_with_boxes() -> dict[str, Any]:
    """Provide native rows with distinct ordinary box coordinates."""
    response = _response()
    response["predictions"][0].update(x=50.0, y=40.0, width=20.0, height=10.0)
    response["predictions"][1].update(x=30.0, y=20.0, width=8.0, height=4.0)
    return response


def _ordinary_detections(response: dict[str, Any]) -> sv.Detections:
    """Parse the same payload through the ordinary Inference path."""
    ordinary_response = response.copy()
    del ordinary_response[CLASS_HEADING_METADATA_FIELD]
    return sv.Detections.from_inference(ordinary_response)


_CLASS_IDS = {"plane": 7, "stone": 8}

#: The first ``_response`` row's ``obb`` written as text, for lenient conversions.
_FIRST_OBB_TEXT = ("40.25", "30.75", "12.5", "25.75", "-2.9")

#: The first ``_response`` row's ``obb``, for nesting it in deprecated layouts.
_FIRST_OBB = [float(value) for value in _FIRST_OBB_TEXT]

#: Ordinary centre box that a prediction may carry beside its ``obb``.
_ORDINARY_BOX = {"x": 40, "y": 30, "width": 12, "height": 20}

#: Polygon points of a mask that only a response ``image`` can decode.
_TRIANGLE = [{"x": 35, "y": 25}, {"x": 45, "y": 25}, {"x": 40, "y": 35}]


def _refusing_obb(method: str, error: type[Exception]) -> np.ndarray:
    """Return the first ``obb`` as an array whose Python ``method`` raises ``error``.

    NumPy converts such an array without calling ``__iter__`` or ``__len__``.
    """

    def refuse(self: np.ndarray) -> NoReturn:
        """Raise instead of answering the Python protocol call."""
        raise error(method)

    subclass = type(f"Refusing{error.__name__}Array", (np.ndarray,), {method: refuse})
    return np.array(_FIRST_OBB).view(subclass)


class _UfuncFreeFloat(float):
    """Represent a float subclass that refuses every NumPy ufunc."""

    __array_ufunc__ = None


class _UfuncRaisingFloat(float):
    """Represent a float subclass whose NumPy ufunc hook raises."""

    def __array_ufunc__(self, *args: Any, **kwargs: Any) -> NoReturn:
        """Refuse the ufunc call with a TypeError."""
        raise TypeError("ufunc refused")


class _DriftingPrediction(Mapping[str, Any]):
    """Represent a prediction whose ``confidence`` is text on the first read only."""

    def __init__(self, prediction: dict[str, Any]) -> None:
        """Wrap a prediction and count reads of its ``confidence``."""
        self._prediction = prediction
        self._confidence_reads = 0

    def __getitem__(self, key: str) -> Any:
        """Return ``"0.6"`` for the first ``confidence`` read and ``0.7`` after."""
        if key != "confidence":
            return self._prediction[key]
        self._confidence_reads += 1
        return "0.6" if self._confidence_reads == 1 else 0.7

    def __iter__(self) -> Iterator[str]:
        """Iterate the wrapped prediction's keys."""
        return iter(self._prediction)

    def __len__(self) -> int:
        """Return the wrapped prediction's key count."""
        return len(self._prediction)


class _LookupOnlyPrediction(Mapping[str, Any]):
    """Represent a prediction that refuses iteration and repeated lookups."""

    def __init__(self, prediction: dict[str, Any]) -> None:
        """Wrap a prediction whose keys can only be looked up."""
        self._prediction = prediction
        self._reads: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        """Allow one lookup per key, including absent optional fields."""
        if key in self._reads:
            raise AssertionError(f"Repeated lookup of {key!r}")
        self._reads.add(key)
        return self._prediction[key]

    def __iter__(self) -> NoReturn:
        """Refuse iteration, which reading known fields never needs."""
        raise RuntimeError("no iteration")

    def __len__(self) -> NoReturn:
        """Refuse to count keys, which reading known fields never needs."""
        raise RuntimeError("no length")


class _UniterablePoints(list[dict[str, int]]):
    """Represent polygon points whose Python iteration raises RuntimeError."""

    def __iter__(self) -> NoReturn:
        """Refuse iteration with an error the point check does not name."""
        raise RuntimeError("no iteration")


def _id_dtypes(detections: sv.Detections) -> tuple[np.dtype[Any], np.dtype[Any]]:
    """Return the class_id and tracker_id dtypes, which Detections equality ignores."""
    return (
        np.asarray(detections.class_id).dtype,
        np.asarray(detections.tracker_id).dtype,
    )


def _tile_callback(tile_responses: list[dict[str, Any]]) -> Any:
    """Build a slicer callback answering each tile with its marked native response.

    The tile index is read from the red channel of the tile's top-left pixel, which
    ``_marked_image`` sets to ``index + 1``, so the answer is independent of the order
    in which the slicer visits tiles.
    """

    def predict(tile: np.ndarray) -> sv.Detections:
        """Parse the native response assigned to this tile."""
        response = {**tile_responses[int(tile[0, 0, 0]) - 1]}
        response["image"] = {"height": tile.shape[0], "width": tile.shape[1]}
        return sv.Detections.from_inference(response)

    return predict


def _marked_image(offsets: list[tuple[int, int]]) -> np.ndarray:
    """Build an image covering 64x64 tiles whose top-left pixel carries tile index."""
    image = np.zeros(
        (max(y for _, y in offsets) + 64, max(x for x, _ in offsets) + 64, 3),
        dtype=np.uint8,
    )
    for index, (x, y) in enumerate(offsets):
        image[y, x, 0] = index + 1
    return image


_TILE_OFFSETS = [(0, 0), (64, 0), (0, 64), (64, 64)]


def _tile_response(
    class_heading: dict[str, bool], classes: list[str]
) -> dict[str, Any]:
    """Build a native tile response predicting one separated row per class."""
    return {
        "task_type": "oriented-object-detection",
        "class_heading": class_heading,
        "image": {"width": 64, "height": 64},
        "predictions": [
            {
                "obb": [10.0 + 20 * index, 20.0, 8.0, 6.0, 0.0],
                "class": name,
                "class_id": _CLASS_IDS[name],
                "confidence": 0.8,
                "heading": class_heading[name],
                "detection_id": f"{name}-{index}",
            }
            for index, name in enumerate(classes)
        ],
    }


class TestNativeOBBInference:
    def test_empty_sliced_native_result_retains_full_image_contract(self) -> None:
        """An all-negative tiled image retains native schema and frozen class policy."""
        image = np.zeros((70, 100, 3), dtype=np.uint8)

        def predict(tile: np.ndarray) -> sv.Detections:
            """Return an empty native response carrying its source tile."""
            response = _response()
            response["image"] = {"height": tile.shape[0], "width": tile.shape[1]}
            response["predictions"] = []
            result = sv.Detections.from_inference(response)
            result.metadata[SOURCE_IMAGE_METADATA_FIELD] = tile
            return result

        slicer = sv.InferenceSlicer(callback=predict, slice_wh=64, overlap_wh=0)

        result = slicer(image)

        assert result.is_empty()
        assert result.metadata[NATIVE_OBB_DATA_FIELD] is True
        assert result.metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [70, 100]
        assert result.metadata[CLASS_HEADING_METADATA_FIELD] == {
            "plane": True,
            "stone": False,
        }
        assert result.metadata[SOURCE_IMAGE_METADATA_FIELD] is image
        corners = result.data[ORIENTED_BOX_COORDINATES]
        headings = result.data[HEADING_DATA_FIELD]
        detection_ids = result.data[DETECTION_ID_DATA_FIELD]
        assert isinstance(corners, np.ndarray)
        assert isinstance(headings, np.ndarray)
        assert isinstance(detection_ids, np.ndarray)
        assert corners.shape == (0, 4, 2)
        assert corners.dtype == np.float64
        assert headings.dtype == bool
        assert detection_ids.shape == (0,)

    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize(
        ("image_hw", "offsets"),
        [
            pytest.param((64, 128), [[0, 0], [64, 0]], id="equal-tiles"),
            pytest.param(
                (70, 100), [[0, 0], [64, 0], [0, 64], [64, 64]], id="clipped-tiles"
            ),
        ],
    )
    def test_sliced_native_geometry_and_dimensions_share_full_image_frame(
        self, image_hw: tuple[int, int], offsets: list[list[int]], batch_size: int
    ) -> None:
        """Tiled native results retain their ordered front and full-image dimensions."""
        image = np.zeros((*image_hw, 3), dtype=np.uint8)
        tile_results: list[sv.Detections] = []

        def predict(tile: np.ndarray) -> sv.Detections:
            """Parse a native model response in the tile's coordinate frame."""
            response = _response()
            response["image"] = {"height": tile.shape[0], "width": tile.shape[1]}
            response["predictions"] = response["predictions"][:1]
            response["predictions"][0]["obb"] = [3.25, 3, 4, 2, math.pi / 2]
            result = sv.Detections.from_inference(response)
            tile_results.append(result)
            return result

        def predict_batch(tiles: list[np.ndarray]) -> list[sv.Detections]:
            """Return native tile results through the public batch callback."""
            return [predict(tile) for tile in tiles]

        callback = predict if batch_size == 1 else predict_batch
        slicer = sv.InferenceSlicer(
            callback=callback,
            slice_wh=64,
            overlap_wh=0,
            batch_size=batch_size,
            thread_workers=2,
            overlap_filter=OverlapFilter.NONE,
        )

        with pytest.warns(SupervisionWarnings, match="oriented bounding boxes"):
            result = slicer(image)

        corners = result.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(corners, np.ndarray)
        assert corners.dtype == np.float64
        expected_corners = np.array([[4.25, 1], [4.25, 5], [2.25, 5], [2.25, 1]])
        np.testing.assert_allclose(
            corners.astype(np.float64),
            expected_corners[None] + np.array(offsets)[:, None],
            atol=1e-12,
        )
        assert result.metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == list(image_hw)
        assert result.metadata[CLASS_HEADING_METADATA_FIELD] == {
            "plane": True,
            "stone": False,
        }
        np.testing.assert_array_equal(result.data[HEADING_DATA_FIELD], True)
        np.testing.assert_array_equal(result.data[DETECTION_ID_DATA_FIELD], "first")
        assert tile_results[0].metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [64, 64]

    @pytest.mark.parametrize("second_geometry", ["obb", "quadrilateral", "both"])
    def test_keeps_workflow_quadrilaterals_in_prediction_order(
        self, second_geometry: str
    ) -> None:
        """A warp keeps the four corners and front, even beside a rectangular box."""
        response = _response()
        first, second = response["predictions"]
        warped = [[9.25, 1], [3, 2], [0, 7.5], [10, 6]]
        del first["obb"]
        first.update(geometry_type="quadrilateral", corners=warped)
        second.update({"class": "stone", "class_id": 8, "heading": False})
        if second_geometry == "quadrilateral":
            del second["obb"]
            other = [[12, 8], [18, 9], [17, 12], [13, 11]]
            second.update(geometry_type="quadrilateral", corners=other)
        else:
            second["obb"] = [15, 10, 6, 4, 0]
            if second_geometry == "both":
                second.update(geometry_type="quadrilateral", corners=warped)
            other = [[12, 8], [18, 8], [18, 12], [12, 12]]

        detections = sv.Detections.from_inference(response)

        corners = detections.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(corners, np.ndarray)
        assert corners.dtype == np.float64
        np.testing.assert_array_equal(corners, [warped, other])
        np.testing.assert_array_equal(
            detections.xyxy, [[0, 1, 10, 7.5], [12, 8, 18, 12]]
        )
        np.testing.assert_array_equal(
            detections.data[HEADING_DATA_FIELD], [True, False]
        )
        np.testing.assert_array_equal(
            detections.data[DETECTION_ID_DATA_FIELD], ["first", "second"]
        )
        np.testing.assert_array_equal(detections.class_id, [7, 8])
        assert (
            detections.metadata[CLASS_HEADING_METADATA_FIELD]
            == response["class_heading"]
        )

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"geometry_type": "polygon"}, id="wrong-tag"),
            pytest.param({"confidence": "0.9"}, id="legacy-coercion"),
            pytest.param({"corners": [[0, 0], [4, 0], [4, 3]]}, id="triangle"),
            pytest.param({"corners": [[0, 0], [4], [4, 3], [0, 3]]}, id="ragged"),
            pytest.param(
                {"corners": [[0, 0], [4, 0], [4, 3], [0, "3"]]}, id="numeric-string"
            ),
            pytest.param(
                {"corners": [[0, 0], [4, 0], [4, 3], [0, True]]}, id="boolean"
            ),
            pytest.param(
                {"corners": [[0, 0], [4, 0], [4, 3], [0, np.inf]]}, id="infinite"
            ),
            pytest.param({"corners": [[0, 0], [4, 3], [4, 0], [0, 3]]}, id="crossed"),
            pytest.param({"corners": [[0, 0], [4, 0], [2, 1], [0, 3]]}, id="concave"),
            pytest.param({"corners": [[0, 0], [4, 0], [4, 0], [0, 3]]}, id="duplicate"),
        ],
    )
    def test_invalid_quadrilateral_keeps_ordinary_fallback(
        self, native_response_with_boxes: dict[str, Any], overrides: dict[str, Any]
    ) -> None:
        """A malformed row leaves both predictions on the ordinary path."""
        response = native_response_with_boxes
        row = response["predictions"][1]
        del row["obb"]
        row.update(
            geometry_type="quadrilateral", corners=[[0, 0], [4, 0], [4, 3], [0, 3]]
        )
        row.update(overrides)

        detections = sv.Detections.from_inference(response)

        np.testing.assert_array_equal(
            detections.xyxy, [[40, 35, 60, 45], [26, 18, 34, 22]]
        )
        assert ORIENTED_BOX_COORDINATES not in detections.data

    @pytest.mark.parametrize("heading", [False, True])
    @pytest.mark.parametrize("angle", [0.0, math.pi / 2, -math.pi / 2, math.pi])
    def test_keeps_ordered_shape_and_front_axis(
        self, angle: float, heading: bool
    ) -> None:
        """Ordered axes and explicit directed or undirected capabilities stay intact."""
        response = _response()
        response["predictions"][0]["obb"][4] = angle
        response["class_heading"]["plane"] = heading
        for prediction in response["predictions"]:
            prediction["heading"] = heading

        detections = sv.Detections.from_inference(response)

        corners = detections.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(corners, np.ndarray)
        edge = corners[0, 1] - corners[0, 0]
        np.testing.assert_allclose(
            edge, [12.5 * math.cos(angle), 12.5 * math.sin(angle)], atol=1e-12
        )
        side = corners[0, 2] - corners[0, 1]
        np.testing.assert_allclose(
            side, [-25.75 * math.sin(angle), 25.75 * math.cos(angle)], atol=1e-12
        )
        assert corners.dtype == np.float64
        np.testing.assert_array_equal(
            detections.data[HEADING_DATA_FIELD], [heading, heading]
        )
        assert (
            detections.metadata[CLASS_HEADING_METADATA_FIELD]
            == response["class_heading"]
        )

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "field",
        [
            pytest.param("heading", id="missing-heading"),
            pytest.param("obb", id="missing-obb"),
            pytest.param("detection_id", id="missing-detection-id"),
        ],
    )
    def test_falls_back_when_native_field_is_missing(
        self, native_response_with_boxes: dict[str, Any], field: str
    ) -> None:
        """A missing native-only field leaves the ordinary boxes and data."""
        response = native_response_with_boxes
        del response["predictions"][0][field]
        expected = _ordinary_detections(response)

        detections = sv.Detections.from_inference(response)

        assert detections == expected
        np.testing.assert_array_equal(
            detections.xyxy, [[40.0, 35.0, 60.0, 45.0], [26.0, 18.0, 34.0, 22.0]]
        )
        assert detections.data.keys() == {CLASS_NAME_DATA_FIELD}

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize("field", ["class", "class_id", "confidence"])
    def test_propagates_ordinary_error_when_required_field_is_missing(
        self, native_response_with_boxes: dict[str, Any], field: str
    ) -> None:
        """Fields required by both parsers still trigger the ordinary KeyError."""
        response = native_response_with_boxes
        del response["predictions"][0][field]

        with pytest.raises(KeyError, match=rf"^'{field}'$"):
            sv.Detections.from_inference(response)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_response_without_class_heading_parses_as_ordinary_detections(
        self,
    ) -> None:
        """A payload predating ``class_heading`` keeps the ordinary parser."""
        response = {
            "task_type": "oriented-object-detection",
            "image": {"width": 101, "height": 79},
            "predictions": [
                {
                    "x": 50.0,
                    "y": 50.0,
                    "width": 20.0,
                    "height": 10.0,
                    "confidence": 0.9,
                    "class": "plane",
                    "class_id": 7,
                }
            ],
        }

        detections = sv.Detections.from_inference(response)

        np.testing.assert_allclose(detections.xyxy, [[40.0, 45.0, 60.0, 55.0]])
        assert CLASS_HEADING_METADATA_FIELD not in detections.metadata

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_legacy_response_without_predictions_returns_empty(self) -> None:
        """An absent predictions field yields empty detections without mutation."""
        response = {"task_type": "oriented-object-detection"}

        detections = sv.Detections.from_inference(response)

        assert len(detections) == 0
        assert np.asarray(detections.data[CLASS_NAME_DATA_FIELD]).shape == (0,)
        assert response == {"task_type": "oriented-object-detection"}

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("overrides", "native", "tracker_id"),
        [
            pytest.param({}, True, None, id="valid-native"),
            pytest.param(
                {"tracker_id": "7"}, True, [7, 7], id="deprecated-value-native"
            ),
            pytest.param(
                {"tracker_id": "7", "detection_id": ""},
                None,
                [7, 7],
                id="invalid-native-fallback",
            ),
            pytest.param(
                {"detection_id": "", "points": _TRIANGLE},
                None,
                None,
                id="fallback-polygon-loads-box-only",
            ),
            pytest.param(
                {"detection_id": "", "points": _TRIANGLE, **_ORDINARY_BOX},
                None,
                None,
                id="fallback-boxed-polygon-loads-box-only",
            ),
        ],
    )
    def test_missing_image_is_tolerated_without_dimensions(
        self,
        overrides: dict[str, Any],
        native: bool | None,
        tracker_id: list[int] | None,
    ) -> None:
        """A response without ``image`` loads box-only, natively or after fallback."""
        response = _response()
        del response["image"]
        for prediction in response["predictions"]:
            prediction.update(overrides)

        corners_shape = (len(response["predictions"]), 4, 2) if native else ()

        detections = sv.Detections.from_inference(response)

        assert len(detections) == len(response["predictions"])
        assert IMAGE_DIMENSIONS_METADATA_FIELD not in detections.metadata
        assert detections.metadata.get(NATIVE_OBB_DATA_FIELD) is native
        corners = np.asarray(detections.data.get(ORIENTED_BOX_COORDINATES))
        assert corners.shape == corners_shape
        np.testing.assert_equal(detections.tracker_id, tracker_id)
        assert detections.mask is None

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            pytest.param("class_heading", None, id="null-class-heading"),
            pytest.param("class_heading", [True], id="non-dict-class-heading"),
            pytest.param(
                "class_heading",
                {"plane": True, "stone": 1},
                id="non-boolean-capability",
            ),
            pytest.param(
                "class_heading", {"plane": True, 7: False}, id="non-string-class-name"
            ),
            pytest.param(
                "class_heading", {"stone": False}, id="missing-predicted-class"
            ),
            pytest.param("class_heading", {"plane": False}, id="contradictory-heading"),
            pytest.param(
                "image", {"width": "101", "height": 79}, id="non-integer-image-width"
            ),
        ],
    )
    def test_falls_back_when_native_response_field_is_invalid(
        self, native_response_with_boxes: dict[str, Any], field: str, value: Any
    ) -> None:
        """Invalid native response metadata leaves ordinary detections."""
        response = native_response_with_boxes
        response[field] = value
        expected = _ordinary_detections(response)

        detections = sv.Detections.from_inference(response)

        assert detections == expected

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        "overrides",
        [
            pytest.param({"obb": [40, 30, 0, 20, 0]}, id="zero-width"),
            pytest.param({"obb": [40, 30, 12, -20, 0]}, id="negative-height"),
            pytest.param({"obb": [math.nan, 30, 12, 20, 0]}, id="nan-center"),
            pytest.param({"obb": [40, 30, 12, 20, math.inf]}, id="infinite-angle"),
            pytest.param({"obb": [40, 30, 12, 20]}, id="incomplete-tuple"),
            pytest.param({"confidence": math.nan}, id="nan-confidence"),
            pytest.param({"confidence": math.inf}, id="infinite-confidence"),
            pytest.param({"confidence": -0.1}, id="negative-confidence"),
            pytest.param({"confidence": 1.1}, id="confidence-above-one"),
            pytest.param({"heading": 1}, id="non-boolean-heading"),
            pytest.param({"detection_id": ""}, id="empty-identity"),
            pytest.param({"class_id": 7.9}, id="non-integral-class-id"),
            pytest.param({"class_id": True}, id="boolean-class-id"),
            pytest.param(
                {"class": "stone", "heading": False}, id="conflicting-class-id"
            ),
            pytest.param(
                {"obb": [1.7e308, 0, 1.7e308, 1, 0], "confidence": "0.6"},
                id="deprecated-value-with-corner-beyond-float-range",
            ),
        ],
    )
    def test_falls_back_when_native_prediction_is_invalid(
        self, native_response_with_boxes: dict[str, Any], overrides: dict[str, Any]
    ) -> None:
        """A malformed native row falls back for the entire response, without a NumPy
        warning."""
        response = native_response_with_boxes
        response["predictions"][0].update(overrides)
        expected = _ordinary_detections(response)

        detections = sv.Detections.from_inference(response)

        np.testing.assert_array_equal(detections.xyxy, expected.xyxy)
        np.testing.assert_array_equal(detections.class_id, expected.class_id)
        np.testing.assert_array_equal(detections.confidence, expected.confidence)
        np.testing.assert_equal(detections.data, expected.data)
        assert detections.metadata == expected.metadata

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            pytest.param(
                "obb", [40, 30, 12, 20, 0] * 2, r"require \[cx", id="extra-tuple"
            ),
            pytest.param("obb", "40.25", r"require \[cx", id="scalar-string-obb"),
        ],
    )
    def test_warns_and_falls_back_on_invalid_native_numeric_fields(
        self,
        native_response_with_boxes: dict[str, Any],
        field: str,
        value: Any,
        message: str,
    ) -> None:
        """Malformed numeric fields trigger the native warning and ordinary parser."""
        response = native_response_with_boxes
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0][field] = value
        expected = _ordinary_detections(response)

        with pytest.warns(SupervisionWarnings, match=message):
            detections = sv.Detections.from_inference(response)

        assert detections == expected

    @pytest.mark.parametrize(
        "tracker_ids",
        [
            pytest.param([3, 4], id="two-rows"),
            pytest.param([0, 2**40], id="large-and-zero"),
            pytest.param([3, 4.0], id="integral-float"),
        ],
    )
    @pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
    def test_parses_tracker_id_present_on_every_row(
        self, tracker_ids: list[int | float]
    ) -> None:
        """A tracker_id on every native row becomes an int64 tracker_id array."""
        response = _response()
        for prediction, tracker_id in zip(response["predictions"], tracker_ids):
            prediction["tracker_id"] = tracker_id

        detections = sv.Detections.from_inference(response)

        assert detections.tracker_id is not None
        assert detections.tracker_id.dtype == np.int64
        np.testing.assert_array_equal(detections.tracker_id, tracker_ids)

    @pytest.mark.parametrize(
        ("deprecated", "plain"),
        [
            pytest.param(
                {"confidence": "0.6"}, {"confidence": 0.6}, id="string-confidence"
            ),
            pytest.param(
                {"confidence": True}, {"confidence": 1.0}, id="boolean-confidence"
            ),
            pytest.param(
                {"confidence": Decimal("0.6")},
                {"confidence": 0.6},
                id="decimal-confidence",
            ),
            pytest.param(
                {"confidence": np.array(0.6)},
                {"confidence": 0.6},
                id="zero-dimensional-confidence",
            ),
            pytest.param({"obb": list(_FIRST_OBB_TEXT)}, {}, id="string-obb"),
            pytest.param(
                {"obb": [Decimal(value) for value in _FIRST_OBB_TEXT]},
                {},
                id="decimal-obb",
            ),
            pytest.param(
                {"obb": [40, 30, True, True, False]},
                {"obb": [40, 30, 1, 1, 0]},
                id="boolean-obb",
            ),
            pytest.param({"obb": [_FIRST_OBB]}, {}, id="nested-obb"),
            pytest.param(
                {"obb": [[value] for value in _FIRST_OBB]}, {}, id="column-obb"
            ),
            pytest.param(
                {"obb": range(40, 45)}, {"obb": [40, 41, 42, 43, 44]}, id="range-obb"
            ),
            pytest.param(
                {"class_id": np.timedelta64(7, "ns")}, {}, id="timedelta-class-id"
            ),
            pytest.param(
                {"tracker_id": "7"}, {"tracker_id": 7}, id="string-tracker-id"
            ),
            pytest.param(
                {"tracker_id": 7.9}, {"tracker_id": 7}, id="fractional-tracker-id"
            ),
            pytest.param(
                {"tracker_id": -7.9},
                {"tracker_id": -7},
                id="negative-fractional-tracker-id",
            ),
            pytest.param(
                {"tracker_id": True}, {"tracker_id": 1}, id="boolean-tracker-id"
            ),
            pytest.param(
                {"tracker_id": Decimal("7.5")},
                {"tracker_id": 7},
                id="decimal-tracker-id",
            ),
            pytest.param(
                {"confidence": "0.6", "obb": [_FIRST_OBB], "tracker_id": "7"},
                {"tracker_id": 7},
                id="several-fields",
            ),
        ],
    )
    def test_warns_once_and_parses_deprecated_values_natively(
        self, deprecated: dict[str, Any], plain: dict[str, Any]
    ) -> None:
        """A value that 0.33.0 converted parses natively as before, with one warning."""
        response = _response()
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(plain)
        expected = sv.Detections.from_inference(response)
        response["predictions"][0].update(deprecated)

        with pytest.warns(SupervisionWarnings, match=r"deprecated in `0\.33\.1`") as w:
            detections = sv.Detections.from_inference(response)

        assert detections == expected
        assert _id_dtypes(detections) == _id_dtypes(expected)
        assert [item.category for item in w] == [SupervisionWarnings]

    @pytest.mark.filterwarnings("error::supervision.utils.internal.SupervisionWarnings")
    @pytest.mark.parametrize(
        ("unusual", "plain"),
        [
            pytest.param(
                {"obb": _refusing_obb("__iter__", TypeError)},
                {},
                id="obb-iteration-raises-type-error",
            ),
            pytest.param(
                {"obb": _refusing_obb("__iter__", NotImplementedError)},
                {},
                id="obb-iteration-raises-not-implemented-error",
            ),
            pytest.param(
                {"obb": _refusing_obb("__iter__", OverflowError)},
                {},
                id="obb-iteration-raises-overflow-error",
            ),
            pytest.param(
                {"obb": _refusing_obb("__len__", RuntimeError)},
                {},
                id="obb-length-raises-runtime-error",
            ),
            pytest.param(
                {"class_id": _UfuncFreeFloat(7.0)}, {}, id="class-id-refuses-ufuncs"
            ),
            pytest.param(
                {"class_id": _UfuncRaisingFloat(7.0)},
                {},
                id="class-id-ufunc-hook-raises",
            ),
            pytest.param(
                {"tracker_id": _UfuncFreeFloat(3.0)},
                {"tracker_id": 3},
                id="tracker-id-refuses-ufuncs",
            ),
        ],
    )
    def test_parses_values_refusing_python_protocols_natively(
        self, unusual: dict[str, Any], plain: dict[str, Any]
    ) -> None:
        """Arrays refusing iteration and floats refusing ufuncs parse like plain values,
        as 0.33.0 parsed them."""
        response = _response()
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(plain)
        expected = sv.Detections.from_inference(response)
        response["predictions"][0].update(unusual)

        detections = sv.Detections.from_inference(response)

        assert detections == expected
        assert _id_dtypes(detections) == _id_dtypes(expected)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "prediction_type",
        [
            pytest.param(_DriftingPrediction, id="value-changing-between-reads"),
            pytest.param(_LookupOnlyPrediction, id="single-lookup-without-iteration"),
        ],
    )
    def test_reads_each_prediction_once(
        self, prediction_type: Callable[[dict[str, Any]], Mapping[str, Any]]
    ) -> None:
        """Native parsing looks up each needed value once, as 0.33.0 read it."""
        response = _response()
        response["predictions"] = [prediction_type(response["predictions"][0])]

        detections = sv.Detections.from_inference(response)

        np.testing.assert_array_equal(detections.confidence, [0.6])
        assert detections.metadata[NATIVE_OBB_DATA_FIELD] is True

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_mask_retry_keeps_first_read_values_and_obb_bounds(self) -> None:
        """A fallback retried without masks loads the values and bounds of its first
        read."""
        response = _response()
        del response["image"]["height"]
        prediction = response["predictions"][0]
        prediction.update(
            obb=[40, 30, 12, 20, 0],
            detection_id="",
            points=_TRIANGLE,
            x=1.7e308,
            y=30,
            width=1.7e308,
            height=20,
        )
        response["predictions"] = [_DriftingPrediction(prediction)]

        detections = sv.Detections.from_inference(response)

        np.testing.assert_array_equal(detections.confidence, [0.6])
        np.testing.assert_array_equal(detections.xyxy, [[34, 20, 46, 40]])
        assert detections.mask is None

    def test_warns_and_parses_deprecated_image_size_natively(self) -> None:
        """An image size that 0.33.0 read as an integer still gives its dimensions."""
        response = _response()
        response["image"]["width"] = np.timedelta64(101, "ns")

        with pytest.warns(SupervisionWarnings, match=r"deprecated in `0\.33\.1`"):
            detections = sv.Detections.from_inference(response)

        assert detections.metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [79, 101]
        assert np.shape(detections.data[ORIENTED_BOX_COORDINATES]) == (2, 4, 2)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_merges_deprecated_value_response_with_strict_response(self) -> None:
        """Tiles parsed with and without deprecated values share the native schema."""
        strict, deprecated = _response(), _response()
        strict["predictions"] = strict["predictions"][:1]
        deprecated["predictions"] = deprecated["predictions"][1:]
        deprecated["predictions"][0]["confidence"] = "0.9"
        tiles = [sv.Detections.from_inference(strict)]
        tiles.append(sv.Detections.from_inference(deprecated))

        merged = sv.Detections.merge(tiles)

        assert merged == sv.Detections.from_inference(_response())
        assert np.asarray(merged.class_id).dtype == np.int64

    @pytest.mark.parametrize(
        ("native", "overrides", "tracker_id", "confidence"),
        [
            pytest.param({}, {"tracker_id": "7"}, [7], 0.6, id="string-tracker-id"),
            pytest.param({}, {"tracker_id": 7.9}, [7], 0.6, id="fractional-tracker-id"),
            pytest.param(
                {}, {"tracker_id": Decimal(7)}, [7], 0.6, id="decimal-tracker-id"
            ),
            pytest.param({}, {"confidence": "0.6"}, None, 0.6, id="string-confidence"),
            pytest.param(
                {},
                {"confidence": Decimal("0.6")},
                None,
                0.6,
                id="decimal-confidence",
            ),
            pytest.param({}, {"confidence": True}, None, 1.0, id="boolean-confidence"),
            pytest.param(
                {}, {"obb": list(_FIRST_OBB_TEXT)}, None, 0.6, id="string-obb"
            ),
            pytest.param(
                {},
                {"obb": [Decimal(value) for value in _FIRST_OBB_TEXT]},
                None,
                0.6,
                id="decimal-obb",
            ),
            pytest.param(
                {},
                {"obb": [[40.25, 30.75, 12.5, 25.75, -2.9]]},
                None,
                0.6,
                id="nested-obb",
            ),
            pytest.param(
                {"obb": [1e308, 30, 1e307, 20, 0]},
                {"tracker_id": "7"},
                [7],
                0.6,
                id="huge-finite-obb",
            ),
            pytest.param(
                {"obb": [0, 0, 1.7e308, 1.7e308, math.pi / 4]},
                {"tracker_id": "7"},
                [7],
                0.6,
                id="extent-beyond-float-range",
            ),
            pytest.param(
                {"obb": [2.0**53, 30, 2, 20, 0]},
                {"tracker_id": "7"},
                [7],
                0.6,
                id="large-centre-small-extent",
            ),
            pytest.param(
                {},
                {"confidence": "0.6", **dict.fromkeys(_ORDINARY_BOX)},
                None,
                0.6,
                id="null-ordinary-box",
            ),
            pytest.param(
                {},
                {"tracker_id": "7", **{k: str(v) for k, v in _ORDINARY_BOX.items()}},
                [7],
                0.6,
                id="string-ordinary-box",
            ),
        ],
    )
    def test_warns_and_falls_back_to_obb_bounds_without_ordinary_box(
        self,
        native: dict[str, Any],
        overrides: dict[str, Any],
        tracker_id: list[int] | None,
        confidence: float,
    ) -> None:
        """A row failing native validation without a finite ordinary box takes its exact
        ``obb`` bounds."""
        response = _response()
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(native)
        expected = sv.Detections.from_inference(response)
        response["predictions"][0].update(overrides, detection_id="")

        with pytest.warns(SupervisionWarnings, match="failed native oriented-box"):
            detections = sv.Detections.from_inference(response)

        np.testing.assert_array_equal(detections.xyxy, expected.xyxy)
        np.testing.assert_equal(detections.tracker_id, tracker_id)
        np.testing.assert_array_equal(detections.confidence, [confidence])
        assert detections.data.keys() == {CLASS_NAME_DATA_FIELD}

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        "obb",
        [
            pytest.param([40, 30, 0, 20, 0], id="zero-width"),
            pytest.param([1.7e308, 0, 1.7e308, 1, 0], id="corner-beyond-float-range"),
            pytest.param(
                ["1.7e308", "0", "1.7e308", "1", "0"],
                id="string-corner-beyond-float-range",
            ),
        ],
    )
    def test_obb_without_finite_bounds_raises(self, obb: list[Any]) -> None:
        """An invalid row whose ``obb`` gives no finite bounds fails in the ordinary
        parser, as in 0.33.0."""
        response = _response()
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(obb=obb, detection_id="")

        with pytest.raises(KeyError, match=r"^'x'$"):
            sv.Detections.from_inference(response)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("tracker_ids", "row_count", "image_width", "partial_logs"),
        [
            pytest.param([3, None], 2, 101, 1, id="some-rows"),
            pytest.param([None, 4], 2, 101, 1, id="only-second-row"),
            pytest.param([], 0, 101, 0, id="empty-payload"),
            pytest.param(
                [3, None],
                2,
                np.timedelta64(101, "ns"),
                1,
                id="some-rows-with-deprecated-image-width",
            ),
        ],
    )
    def test_ignores_tracker_id_unless_present_on_every_row(
        self,
        tracker_ids: list[int | None],
        row_count: int,
        image_width: Any,
        partial_logs: int,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A partial or empty native tracker_id payload leaves tracker_id unset, and a
        partial one is logged once."""
        response = _response()
        response["image"]["width"] = image_width
        response["predictions"] = response["predictions"][:row_count]
        for prediction, tracker_id in zip(response["predictions"], tracker_ids):
            if tracker_id is not None:
                prediction["tracker_id"] = tracker_id

        with caplog.at_level(
            "WARNING", logger="supervision.detection.inference.adapters"
        ):
            detections = sv.Detections.from_inference(response)

        assert len(detections) == row_count
        assert detections.tracker_id is None
        assert caplog.text.count("Partial tracker_id") == partial_logs

    def test_missing_tracker_id_does_not_invoke_default_factory(self) -> None:
        """A missing tracker ID stays absent in the input and drops batch tracking."""
        response = _response()
        rows = response["predictions"]
        rows[0]["tracker_id"] = 3
        untracked = defaultdict(int, rows[1])
        rows[1] = untracked

        detections = sv.Detections.from_inference(response)

        assert "tracker_id" not in untracked
        assert detections.tracker_id is None

    @pytest.mark.parametrize(
        "predictions",
        [pytest.param([], id="empty-list"), pytest.param(None, id="none")],
    )
    def test_preserves_empty_class_contract(self, predictions: Any) -> None:
        """An empty image keeps frozen capabilities and an empty corner array."""
        response = _response()
        response["predictions"] = predictions

        detections = sv.Detections.from_inference(response)

        corners = detections.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(corners, np.ndarray)
        assert corners.shape == (0, 4, 2)
        assert detections.xyxy.shape == (0, 4)
        assert detections.xyxy.dtype == np.float64
        assert detections.confidence is not None
        assert detections.confidence.shape == (0,)
        assert (
            detections.metadata[CLASS_HEADING_METADATA_FIELD]
            == response["class_heading"]
        )

    @pytest.mark.parametrize(
        ("confidences", "winner"),
        [
            pytest.param([0.6, 0.9], 1, id="second-row-wins"),
            pytest.param([0.9, 0.6], 0, id="first-row-wins"),
        ],
    )
    def test_nms_retains_selected_observed_front(
        self, confidences: list[float], winner: int
    ) -> None:
        """Rotated NMS selects one row with its original direction and identity."""
        response = _response()
        for prediction, confidence in zip(response["predictions"], confidences):
            prediction["confidence"] = confidence
        source = sv.Detections.from_inference(response)

        result = source.with_nms(threshold=0.5)

        source_corners = source.data[ORIENTED_BOX_COORDINATES]
        source_ids = source.data[DETECTION_ID_DATA_FIELD]
        assert isinstance(source_corners, np.ndarray)
        assert isinstance(source_ids, np.ndarray)
        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES], source_corners[[winner]]
        )
        np.testing.assert_array_equal(
            result.data[DETECTION_ID_DATA_FIELD], source_ids[[winner]]
        )

    @pytest.mark.parametrize(
        ("confidences", "winner"),
        [
            pytest.param([0.6, 0.9], 1, id="second-row-wins"),
            pytest.param([0.9, 0.6], 0, id="first-row-wins"),
        ],
    )
    def test_nmm_retains_exact_winner_instead_of_refitting(
        self, confidences: list[float], winner: int
    ) -> None:
        """Conflicting fronts select the highest-confidence observed rectangle."""
        response = _response()
        response["predictions"][1]["obb"][0] += 1.0
        for prediction, confidence in zip(response["predictions"], confidences):
            prediction["confidence"] = confidence
        source = sv.Detections.from_inference(response)

        result = source.with_nmm(threshold=0.5)

        source_corners = source.data[ORIENTED_BOX_COORDINATES]
        source_ids = source.data[DETECTION_ID_DATA_FIELD]
        assert isinstance(source_corners, np.ndarray)
        assert isinstance(source_ids, np.ndarray)
        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES], source_corners[[winner]]
        )
        np.testing.assert_array_equal(
            result.data[DETECTION_ID_DATA_FIELD], source_ids[[winner]]
        )
        np.testing.assert_array_equal(result.confidence, [confidences[winner]])

    def test_nmm_box_overlap_keeps_highest_confidence_row_mask(self) -> None:
        """Overlapping native boxes merge while retaining only the winner's mask."""
        source = sv.Detections.from_inference(_response())
        masks = np.zeros((2, 79, 101), dtype=bool)
        masks[0, :5, :10] = True
        masks[1, 5:10, :10] = True
        source.mask = masks

        result = source.with_nmm(overlap_on="box")

        assert len(result) == 1
        np.testing.assert_array_equal(result.mask, masks[1:])

    @pytest.mark.parametrize("method", ["with_nms", "with_nmm"])
    def test_equal_confidence_tie_keeps_one_input_row_unchanged(
        self, method: str
    ) -> None:
        """A tie keeps exactly one tied row, with its own front and identity."""
        response = _response()
        response["predictions"][1]["obb"][0] += 1.0
        for prediction in response["predictions"]:
            prediction["confidence"] = 0.8
        source = sv.Detections.from_inference(response)

        result = getattr(source, method)(threshold=0.5)

        assert len(result) == 1
        survivor = list(source.data["detection_id"]).index(
            result.data["detection_id"][0]
        )
        source_corners = source.data[ORIENTED_BOX_COORDINATES]
        assert isinstance(source_corners, np.ndarray)
        np.testing.assert_array_equal(
            result.data[ORIENTED_BOX_COORDINATES], source_corners[[survivor]]
        )
        np.testing.assert_array_equal(result.confidence, [0.8])

    @pytest.mark.parametrize(
        ("method", "class_agnostic", "expected_ids"),
        [
            pytest.param("with_nms", False, ["first", "second"], id="nms-class-aware"),
            pytest.param("with_nms", True, ["second"], id="nms-class-agnostic"),
            pytest.param("with_nmm", False, ["first", "second"], id="nmm-class-aware"),
            pytest.param("with_nmm", True, ["second"], id="nmm-class-agnostic"),
        ],
    )
    def test_rows_of_different_classes_merge_only_when_class_agnostic(
        self, method: str, class_agnostic: bool, expected_ids: list[str]
    ) -> None:
        """Overlapping rows of different class_id stay apart unless class agnostic."""
        response = _response()
        second = response["predictions"][1]
        second["class"], second["class_id"], second["heading"] = "stone", 8, False
        source = sv.Detections.from_inference(response)

        result = getattr(source, method)(threshold=0.5, class_agnostic=class_agnostic)

        assert sorted(result.data["detection_id"]) == expected_ids

    @pytest.mark.parametrize(
        ("state", "message"),
        [
            pytest.param(
                "mixed", "cannot mix ordinary", id="mixed-native-and-ordinary"
            ),
            pytest.param(
                "corners", "requires ordered corners and heading", id="missing-corners"
            ),
            pytest.param(
                "heading", "requires ordered corners and heading", id="missing-heading"
            ),
            pytest.param("classes", "requires class identifiers", id="missing-classes"),
            pytest.param(
                "conflicting",
                "Conflicting native OBB class heading",
                id="conflicting-class-policy",
            ),
        ],
    )
    def test_nmm_rejects_inconsistent_mutable_native_container(
        self, state: str, message: str
    ) -> None:
        """Public container edits cannot merge mixed or incomplete native semantics."""
        source = sv.Detections.from_inference(_response())
        if state == "mixed":
            source.data[NATIVE_OBB_DATA_FIELD] = np.array([True, False])
        elif state == "corners":
            del source.data[ORIENTED_BOX_COORDINATES]
        elif state == "heading":
            del source.data[HEADING_DATA_FIELD]
        elif state == "classes":
            source.class_id = None
        else:
            source.data[HEADING_DATA_FIELD] = np.array([True, False])

        with pytest.raises(ValueError, match=message):
            source.with_nmm(threshold=0.5, class_agnostic=True)

    def test_nms_uses_rotated_overlap_instead_of_enclosing_aabb(self) -> None:
        """Thin crossing rectangles share AABBs but not enough rotated area."""
        response = _response()
        response["predictions"][0]["obb"] = [40, 30, 30, 2, math.pi / 4]
        response["predictions"][1]["obb"] = [40, 30, 30, 2, -math.pi / 4]
        source = sv.Detections.from_inference(response)

        result = source.with_nms(threshold=0.5)

        assert len(result) == 2

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        ("extra", "expected_xyxy"),
        [
            pytest.param({"points": None}, [40, 35, 60, 45], id="null-points"),
            pytest.param({"points": 5}, [40, 35, 60, 45], id="scalar-points"),
            pytest.param(
                {"points": [{"x": 1}, {"x": 2}, {"x": 3}]},
                [40, 35, 60, 45],
                id="points-without-y",
            ),
            pytest.param(
                {"points": [{"x": [1, 2], "y": [1, 2]}] * 3},
                [40, 35, 60, 45],
                id="list-valued-points",
            ),
            pytest.param(
                {"points": [{"x": [], "y": []}] * 3},
                [40, 35, 60, 45],
                id="empty-list-points",
            ),
            pytest.param(
                {"points": np.array([1, 2, 3])},
                [40, 35, 60, 45],
                id="numpy-points",
            ),
            pytest.param(
                {"points": memoryview(bytes(48)).cast("d", (3, 2))},
                [40, 35, 60, 45],
                id="multi-dimensional-memoryview-points",
            ),
            pytest.param(
                {"points": _UniterablePoints(_TRIANGLE)},
                [40, 35, 60, 45],
                id="points-refusing-iteration",
            ),
            pytest.param(
                {
                    "x": Decimal("50"),
                    "y": Decimal("40"),
                    "width": Decimal("20"),
                    "height": Decimal("10"),
                },
                [40, 35, 60, 45],
                id="decimal-ordinary-box",
            ),
            pytest.param(
                {"x": Decimal("50")},
                [34, 20, 46, 40],
                id="decimal-and-float-ordinary-box",
            ),
            pytest.param(
                {"rle": {"size": [0, 1], "counts": [0]}},
                [40, 35, 60, 45],
                id="zero-size-rle",
            ),
            pytest.param(
                {"_supervision_bounds": None},
                [40, 35, 60, 45],
                id="reserved-looking-key",
            ),
            pytest.param(
                {"x": 1.7e308, "width": 1.7e308},
                [34, 20, 46, 40],
                id="ordinary-edge-overflows",
            ),
        ],
    )
    @pytest.mark.parametrize("compact_masks", [False, True])
    def test_fallback_loads_rows_with_fields_native_parsing_ignored(
        self,
        native_response_with_boxes: dict[str, Any],
        extra: dict[str, Any],
        expected_xyxy: list[int],
        compact_masks: bool,
    ) -> None:
        """Unread fields cannot stop a load; an unusable box gives `obb` bounds."""
        response = native_response_with_boxes
        for prediction in response["predictions"]:
            # Every row carries the field, so no mask is dropped only for being partial.
            prediction.update(extra)
        row = response["predictions"][0]
        row.update({"obb": [40, 30, 12, 20, 0], "detection_id": ""})

        detections = sv.Detections.from_inference(response, compact_masks=compact_masks)

        assert len(detections) == len(response["predictions"])
        np.testing.assert_array_equal(detections.xyxy[0], expected_xyxy)
        assert detections.mask is None

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_fallback_keeps_masks_of_readable_string_vertices(
        self, native_response_with_boxes: dict[str, Any]
    ) -> None:
        """Vertices the ordinary parser can convert give the masks of their numbers."""
        response = native_response_with_boxes
        vertices = [{"x": 10, "y": 10}, {"x": 20, "y": 10}, {"x": 20, "y": 20}]
        for row in response["predictions"]:
            row["detection_id"] = ""
            row["points"] = vertices
        expected = sv.Detections.from_inference(response)
        for row in response["predictions"]:
            row["points"] = [
                {k: str(v) for k, v in point.items()} for point in vertices
            ]

        detections = sv.Detections.from_inference(response)

        assert expected.mask is not None
        assert np.asarray(expected.mask).sum(axis=(1, 2)).min() > 1
        np.testing.assert_array_equal(detections.mask, expected.mask)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize("compact_masks", [False, True])
    @pytest.mark.parametrize(
        "task_type", ["oriented-object-detection", "object-detection"]
    )
    @pytest.mark.parametrize(
        "mask_field",
        [
            pytest.param(
                {"rle": {"size": [79, 101], "counts": [100.9, 50.9, 7829.9]}},
                id="fractional-rle-counts",
            ),
            pytest.param(
                {
                    "rle": {
                        "size": [79, 101],
                        "counts": np.array([100.9, 50.9, 7829.9], dtype=object),
                    }
                },
                id="fractional-object-array-rle-counts",
            ),
            pytest.param(
                {"rle": {"size": [79, 101], "counts": [100.9, 50.9, Decimal(7829)]}},
                id="fractional-rle-counts-mixed-with-decimal",
            ),
            pytest.param(
                {"rle": {"size": [79, 101], "counts": [Decimal("100.1"), 50, 7829]}},
                id="fractional-decimal-count",
            ),
            pytest.param(
                {"rle": {"size": [79, 101], "counts": [100, Fraction(101, 2), 7829]}},
                id="fractional-fraction-count",
            ),
            pytest.param(
                {
                    "rle": {"size": [79, 101], "counts": [100.9, 50, 7829]},
                    "points": _TRIANGLE,
                },
                id="fractional-rle-with-valid-polygon",
            ),
            pytest.param(
                {
                    "rle_mask": {"size": [2, 2], "counts": [0.5, 4]},
                    "points": _TRIANGLE,
                },
                id="fractional-resized-rle-mask-with-valid-polygon",
            ),
            pytest.param(
                {"rle": {"size": [79, 101], "counts": [100.9, 50.9, "7829"]}},
                id="fractional-rle-counts-mixed-with-text",
            ),
        ],
    )
    def test_mask_distorted_by_integer_cast_loads_box_only(
        self,
        mask_field: dict[str, Any],
        task_type: str,
        compact_masks: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A lossy integer cast triggers a box-only warning in either parser."""
        response = _response()
        response["task_type"] = task_type
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(mask_field, detection_id="", **_ORDINARY_BOX)

        with caplog.at_level(
            "WARNING", logger="supervision.detection.inference.adapters"
        ):
            detections = sv.Detections.from_inference(
                response, compact_masks=compact_masks
            )

        np.testing.assert_array_equal(detections.xyxy, [[34, 20, 46, 40]])
        assert detections.mask is None
        assert "falling back to box-only detection" in caplog.text

    @pytest.mark.parametrize("compact_masks", [False, True])
    @pytest.mark.parametrize(
        "task_type", ["oriented-object-detection", "object-detection"]
    )
    @pytest.mark.parametrize(
        ("x", "y"),
        [
            pytest.param(3e9, 2.5e9, id="beyond-int32"),
            pytest.param(65, -4096, id="far-above"),
        ],
    )
    def test_oversized_polygon_vertex_is_clipped(
        self, task_type: str, compact_masks: bool, x: float, y: float
    ) -> None:
        """Both parsers preserve the clipped raster of a distant triangle tip."""
        response = _response()
        response["task_type"] = task_type
        response["predictions"] = response["predictions"][:1]
        row = response["predictions"][0]
        row.update(detection_id="", **_ORDINARY_BOX)
        row["points"] = [
            {"x": 35, "y": 25},
            {"x": x, "y": y},
            {"x": 40, "y": 35},
        ]
        limits = np.iinfo(np.int32)
        polygon = np.array([[35, 25], [x, y], [40, 35]])
        reference = polygon.clip(limits.min, limits.max).astype(np.int32)
        expected = np.zeros((79, 101), dtype=np.uint8)
        cv2.fillPoly(expected, [reference], color=(1,))

        detections = sv.Detections.from_inference(response, compact_masks=compact_masks)

        assert detections.mask is not None
        actual = (
            detections.mask.to_dense()
            if isinstance(detections.mask, sv.CompactMask)
            else detections.mask
        )
        np.testing.assert_array_equal(actual[0], expected)

    @pytest.mark.parametrize("compact_masks", [False, True])
    def test_vertex_beyond_float_range_drops_batch_masks(
        self,
        native_response_with_boxes: dict[str, Any],
        compact_masks: bool,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A vertex too large for float64 drops all masks and keeps both boxes."""
        response = native_response_with_boxes
        response["task_type"] = "object-detection"
        first, second = response["predictions"]
        first["points"] = _TRIANGLE
        second["points"] = [*_TRIANGLE[:2], {"x": 10**400, "y": 35}]

        with caplog.at_level(
            "WARNING", logger="supervision.detection.inference.adapters"
        ):
            detections = sv.Detections.from_inference(
                response, compact_masks=compact_masks
            )

        np.testing.assert_array_equal(
            detections.xyxy, [[40, 35, 60, 45], [26, 18, 34, 22]]
        )
        assert detections.mask is None
        assert "vertex outside the int32 range" in caplog.text

    @pytest.mark.parametrize("compact_masks", [False, True])
    def test_oversized_vertex_does_not_hide_nonfinite_coordinate(
        self, native_response_with_boxes: dict[str, Any], compact_masks: bool
    ) -> None:
        """A nonfinite vertex still raises when another coordinate overflows."""
        response = native_response_with_boxes
        response["task_type"] = "object-detection"
        response["predictions"][0]["points"] = [
            *_TRIANGLE[:2],
            {"x": 10**400, "y": math.nan},
        ]

        with pytest.raises(ValueError, match="vertex that is not a finite number"):
            sv.Detections.from_inference(response, compact_masks=compact_masks)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_fallback_ignores_numpy_error_settings(
        self, native_response_with_boxes: dict[str, Any]
    ) -> None:
        """Strict NumPy error settings cannot stop a fallback load."""
        response = native_response_with_boxes
        row = response["predictions"][0]
        row.update({"detection_id": "", "width": np.float64(5e-324)})

        with np.errstate(all="raise"):
            detections = sv.Detections.from_inference(response)

        assert len(detections) == len(response["predictions"])

    @pytest.mark.parametrize(
        ("obb", "box"),
        [
            pytest.param([1.7e308, 0, 1.7e308, 1, 0], _ORDINARY_BOX, id="number-obb"),
            pytest.param(
                ["1.7e308", "0", "1.7e308", "1", "0"], _ORDINARY_BOX, id="string-obb"
            ),
            pytest.param(
                ["1.7e308", "0", "1.7e308", "1", "0"],
                {},
                id="string-obb-without-ordinary-box",
            ),
        ],
    )
    def test_native_parse_follows_numpy_error_settings(
        self, obb: list[Any], box: dict[str, int]
    ) -> None:
        """Strict NumPy error settings raise on a corner overflow, as in 0.33.0."""
        response = _response()
        response["predictions"] = response["predictions"][:1]
        response["predictions"][0].update(box, obb=obb)

        with (
            np.errstate(all="raise"),
            pytest.raises(FloatingPointError, match="overflow"),
        ):
            sv.Detections.from_inference(response)

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_fallback_that_still_raises_logs_no_mask_warning(
        self,
        native_response_with_boxes: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A failure unrelated to masks is not reported as a mask failure."""
        response = native_response_with_boxes
        for row in response["predictions"]:
            row["tracker_id"] = "7.0"
        caplog.set_level("WARNING", logger="supervision.detection.shapes.native_obb")
        monkeypatch.setattr(
            "supervision.detection.shapes.native_obb.logger.handlers",
            [caplog.handler],
        )
        with pytest.raises(ValueError, match="invalid literal"):
            sv.Detections.from_inference(response)

        assert not caplog.records

    def test_ordinary_response_still_rejects_malformed_points(
        self, native_response_with_boxes: dict[str, Any]
    ) -> None:
        """The box-only retry does not hide mask errors of ordinary responses."""
        response = native_response_with_boxes
        response["task_type"] = "object-detection"
        response["predictions"][0]["points"] = [{"x": [1, 2], "y": [1, 2]}] * 3

        with pytest.raises(ValueError, match="Polygon must have shape"):
            sv.Detections.from_inference(response)


class TestNativeOBBInferenceSlicer:
    @pytest.mark.parametrize(
        "overlap_filter",
        [OverlapFilter.NON_MAX_SUPPRESSION, OverlapFilter.NON_MAX_MERGE],
    )
    @pytest.mark.parametrize(
        ("non_empty_tiles", "expected_count"),
        [
            pytest.param([], 0, id="all-empty-tiles"),
            pytest.param([0], 1, id="first-tile-non-empty"),
            pytest.param([3], 1, id="last-tile-non-empty"),
            pytest.param([0, 3], 2, id="separated-tiles-non-empty"),
        ],
    )
    def test_mixed_empty_and_non_empty_tiles_keep_native_schema(
        self,
        overlap_filter: OverlapFilter,
        non_empty_tiles: list[int],
        expected_count: int,
    ) -> None:
        """Empty and non-empty native tiles merge into one typed native result."""
        class_heading = {"plane": True, "stone": False}
        responses = [
            _tile_response(class_heading, ["plane"] if index in non_empty_tiles else [])
            for index in range(len(_TILE_OFFSETS))
        ]
        slicer = sv.InferenceSlicer(
            callback=_tile_callback(responses),
            slice_wh=64,
            overlap_wh=0,
            overlap_filter=overlap_filter,
        )

        result = slicer(_marked_image(_TILE_OFFSETS))

        assert len(result) == expected_count
        assert result.metadata[NATIVE_OBB_DATA_FIELD] is True
        assert result.metadata[CLASS_HEADING_METADATA_FIELD] == class_heading
        assert result.metadata[IMAGE_DIMENSIONS_METADATA_FIELD] == [128, 128]
        corners = result.data[ORIENTED_BOX_COORDINATES]
        headings = result.data[HEADING_DATA_FIELD]
        detection_ids = result.data[DETECTION_ID_DATA_FIELD]
        assert isinstance(corners, np.ndarray)
        assert isinstance(headings, np.ndarray)
        assert isinstance(detection_ids, np.ndarray)
        assert corners.shape == (expected_count, 4, 2)
        assert corners.dtype == np.float64
        assert headings.dtype == bool
        assert detection_ids.shape == (expected_count,)

    @pytest.mark.parametrize(
        "overlap_filter",
        [OverlapFilter.NON_MAX_SUPPRESSION, OverlapFilter.NON_MAX_MERGE],
    )
    @pytest.mark.parametrize(
        ("first_tile", "second_tile"),
        [
            pytest.param(
                ({"plane": True, "stone": False}, []),
                ({"plane": False, "stone": False}, []),
                id="all-empty-tiles-contradict",
            ),
            pytest.param(
                ({"plane": True, "stone": False}, ["plane"]),
                ({"plane": False, "stone": False}, []),
                id="non-empty-tile-contradicts-empty-tile",
            ),
            pytest.param(
                ({"plane": True, "stone": False}, ["plane", "stone"]),
                ({"plane": True, "stone": True}, ["plane"]),
                id="maps-differ-only-on-class-absent-from-one-tile",
            ),
        ],
    )
    def test_rejects_conflicting_class_heading_maps(
        self,
        overlap_filter: OverlapFilter,
        first_tile: tuple[dict[str, bool], list[str]],
        second_tile: tuple[dict[str, bool], list[str]],
    ) -> None:
        """Tiles that disagree on the frozen class_heading map cannot be merged."""
        responses = [_tile_response(*first_tile), _tile_response(*second_tile)]
        slicer = sv.InferenceSlicer(
            callback=_tile_callback(responses),
            slice_wh=64,
            overlap_wh=0,
            overlap_filter=overlap_filter,
        )

        with pytest.raises(ValueError, match="class_heading"):
            slicer(_marked_image(_TILE_OFFSETS[:2]))

    def test_rejects_class_heading_changed_in_place_by_reused_result(self) -> None:
        """A reused result whose map a later tile flips in place still conflicts."""
        reused = sv.Detections.from_inference(
            _tile_response({"plane": True, "stone": False}, [])
        )
        tiles: list[np.ndarray] = []

        def predict(tile: np.ndarray) -> sv.Detections:
            """Return the reused result, flipping its map after the first tile."""
            if tiles:
                reused.metadata[CLASS_HEADING_METADATA_FIELD]["plane"] = False
            tiles.append(tile)
            return reused

        slicer = sv.InferenceSlicer(callback=predict, slice_wh=64, overlap_wh=0)

        with pytest.raises(ValueError, match="class_heading"):
            slicer(_marked_image(_TILE_OFFSETS[:2]))


def test_unmarked_obb_extension_keeps_ordinary_detection_contract() -> None:
    """An unrelated extension cannot change the existing task discriminator."""
    response = {
        "image": {"width": 100, "height": 100},
        "predictions": [
            {
                "x": 20,
                "y": 30,
                "width": 10,
                "height": 8,
                "confidence": 0.9,
                "class_id": 0,
                "class": "object",
                "obb": "caller-owned extension",
            }
        ],
    }

    detections = sv.Detections.from_inference(response)

    np.testing.assert_array_equal(detections.xyxy, [[15, 26, 25, 34]])
    assert ORIENTED_BOX_COORDINATES not in detections.data


def test_ordinary_response_ignores_reserved_looking_bounds_key() -> None:
    """A caller key cannot replace the centre box of an ordinary prediction."""
    response = {
        "predictions": [
            {
                "x": 40,
                "y": 30,
                "width": 12,
                "height": 20,
                "class": "plane",
                "class_id": 7,
                "confidence": 0.6,
                "_supervision_bounds": [0, 0, 1, 1],
            }
        ]
    }

    detections = sv.Detections.from_inference(response)

    np.testing.assert_array_equal(detections.xyxy, [[34, 20, 46, 40]])
