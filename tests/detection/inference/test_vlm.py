import array
from collections import UserList
from collections.abc import Callable
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from contextlib import nullcontext as does_not_raise
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

import supervision.detection.core as detection_core
from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.core import Detections
from supervision.detection.inference.vlm import (
    VLM,
    from_florence_2,
    from_google_gemini_2_0,
    from_google_gemini_2_5,
    from_google_gemini_3_5,
    from_google_gemini_3_6,
    from_google_gemini_3_7,
    from_moondream,
    from_paligemma,
    from_qwen_2_5_vl,
)
from tests.helpers import (
    BrokenIterationList,
    EndlessSequence,
    MaskForwardingProxy,
    SelfNestingSequence,
    UnreadableClassArray,
    UnreadableDtypeArray,
    object_box_with_cell,
)


@pytest.mark.parametrize(
    ("exception", "result", "resolution_wh", "classes", "expected_results"),
    [
        (
            does_not_raise(),
            "",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # empty text
        (
            does_not_raise(),
            "",
            (1000, 1000),
            ["cat", "dog"],
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # empty text, classes
        (
            does_not_raise(),
            "\n",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # newline only
        (
            does_not_raise(),
            "the quick brown fox jumps over the lazy dog.",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # random text, no location
        (
            does_not_raise(),
            "<loc0256><loc0768><loc0768> cat",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # partial location
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768><loc0768> cat",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # extra loc
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768>",
            (1000, 1000),
            None,
            (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0).astype(str)),
        ),  # no class
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> catt",
            (1000, 1000),
            ["cat", "dog"],
            (np.empty((0, 4)), np.empty(0), np.empty(0).astype(str)),
        ),  # invalid class
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> cat",
            (1000, 1000),
            None,
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                None,
                np.array(["cat"]).astype(str),
            ),
        ),  # single box, no classes
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> black cat",
            (1000, 1000),
            None,
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                None,
                np.array(["black cat"]).astype(np.dtype("U")),
            ),
        ),  # class with space
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> black-cat",
            (1000, 1000),
            None,
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                None,
                np.array(["black-cat"]).astype(np.dtype("U")),
            ),
        ),  # class with hyphen
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> black_cat",
            (1000, 1000),
            None,
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                None,
                np.array(["black_cat"]).astype(np.dtype("U")),
            ),
        ),  # class with underscore
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> cat ;",
            (1000, 1000),
            ["cat", "dog"],
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                np.array([0]),
                np.array(["cat"]).astype(str),
            ),
        ),  # correct class filter
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> cat ; "
            "<loc0256><loc0256><loc0768><loc0768> dog",
            (1000, 1000),
            ["cat", "dog"],
            (
                np.array([[250.0, 250.0, 750.0, 750.0], [250.0, 250.0, 750.0, 750.0]]),
                np.array([0, 1]),
                np.array(["cat", "dog"]).astype(np.dtype("U")),
            ),
        ),  # multiple correct boxes, classes
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> cat ; "
            "<loc0256><loc0256><loc0768> cat",
            (1000, 1000),
            ["cat", "dog"],
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                np.array([0]),
                np.array(["cat"]).astype(str),
            ),
        ),  # partial valid boxes
        (
            does_not_raise(),
            "<loc0256><loc0256><loc0768><loc0768> cat ; "
            "<loc0256><loc0256><loc0768><loc0768><loc0768> cat",
            (1000, 1000),
            ["cat", "dog"],
            (
                np.array([[250.0, 250.0, 750.0, 750.0]]),
                np.array([0]),
                np.array(["cat"]).astype(str),
            ),
        ),  # partial valid again
        (
            pytest.raises(
                ValueError,
                match=(
                    r"Both dimensions in resolution must be positive\. "
                    r"Got \(0, 1000\)"
                ),
            ),
            "<loc0256><loc0256><loc0768><loc0768> cat",
            (0, 1000),
            None,
            None,
        ),  # zero width -> ValueError
        (
            pytest.raises(
                ValueError,
                match=(
                    r"Both dimensions in resolution must be positive\. "
                    r"Got \(1000, -200\)"
                ),
            ),
            "<loc0256><loc0256><loc0768><loc0768> dog",
            (1000, -200),
            None,
            None,
        ),  # negative height -> ValueError
    ],
)
def test_from_paligemma(
    exception: AbstractContextManager[object],
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None,
    expected_results: tuple[np.ndarray, np.ndarray | None, np.ndarray],
) -> None:
    with exception:
        parsed = from_paligemma(
            result=result, resolution_wh=resolution_wh, classes=classes
        )
        np.testing.assert_array_equal(parsed[0], expected_results[0])
        np.testing.assert_array_equal(parsed[1], expected_results[1])
        np.testing.assert_array_equal(parsed[2], expected_results[2])


@pytest.mark.parametrize(
    ("exception", "result", "resolution_wh", "expected_results"),
    [
        (
            does_not_raise(),
            {},
            (640, 480),
            np.empty((0, 4)),
        ),  # empty dict
        (
            does_not_raise(),
            {"objects": []},
            (640, 480),
            np.empty((0, 4)),
        ),  # empty objects list
        (
            does_not_raise(),
            {"objects": "not a list"},
            (640, 480),
            np.empty((0, 4)),
        ),  # objects is not a list
        (
            does_not_raise(),
            {
                "objects": [
                    {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
                ]
            },
            (640, 480),
            np.array([[64.0, 96.0, 192.0, 192.0]]),
        ),  # single box
        (
            does_not_raise(),
            {
                "objects": [
                    {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
                    {"x_min": 0.5, "y_min": 0.6, "x_max": 0.7, "y_max": 0.8},
                ]
            },
            (640, 480),
            np.array([[64.0, 96.0, 192.0, 192.0], [320.0, 288.0, 448.0, 384.0]]),
        ),  # multiple boxes
        (
            does_not_raise(),
            {
                "objects": [
                    {"x_min": 0.1, "y_min": 0.2},  # missing x_max, y_max
                    {"x_min": 0.5, "y_min": 0.6, "x_max": 0.7, "y_max": 0.8},
                ]
            },
            (640, 480),
            np.array([[320.0, 288.0, 448.0, 384.0]]),
        ),  # partial valid boxes
        pytest.param(
            does_not_raise(),
            {
                "objects": [
                    {"x_min": 0, "y_min": 0, "x_max": 10**400, "y_max": 1},
                    {"x_min": "0.125", "y_min": 0.25, "x_max": 0.75, "y_max": 0.5},
                ]
            },
            (640, 480),
            np.array([[80.0, 120.0, 480.0, 240.0]]),
            id="skip-float64-conversion-overflow-keep-numeric-string",
        ),
        (
            does_not_raise(),
            {
                "objects": [
                    {"x_min": 0.0, "y_min": 0.0, "x_max": 1.0, "y_max": 1.0},
                ]
            },
            (1000, 800),
            np.array([[0.0, 0.0, 1000.0, 800.0]]),
        ),  # full image box
        (
            pytest.raises(
                ValueError,
                match=(
                    r"Both dimensions in resolution_wh must be positive\. "
                    r"Got \(0, 480\)"
                ),
            ),
            {
                "objects": [
                    {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
                ]
            },
            (0, 480),
            None,
        ),  # zero width -> ValueError
        (
            pytest.raises(
                ValueError,
                match=(
                    r"Both dimensions in resolution_wh must be positive\. "
                    r"Got \(640, -100\)"
                ),
            ),
            {
                "objects": [
                    {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
                ]
            },
            (640, -100),
            None,
        ),  # negative height -> ValueError
    ],
)
def test_from_moondream(
    exception: AbstractContextManager[object],
    result: dict[str, Any],
    resolution_wh: tuple[int, int],
    expected_results: np.ndarray | None,
) -> None:
    """Check raw Moondream box coordinates and resolution validation."""
    with exception:
        xyxy = from_moondream(
            result=result,
            resolution_wh=resolution_wh,
        )
        if expected_results is not None:
            np.testing.assert_array_equal(xyxy, expected_results)


@pytest.mark.parametrize(
    ("florence_result", "resolution_wh", "expected_results", "exception"),
    [
        (  # Object detection: empty
            {"<OD>": {"bboxes": [], "labels": []}},
            (10, 10),
            (np.empty((0, 4), dtype=np.float32), np.array([]), None, None),
            DoesNotRaise(),
        ),
        (  # Object detection: two detections
            {
                "<OD>": {
                    "bboxes": [[4, 4, 6, 6], [5, 5, 7, 7]],
                    "labels": ["car", "door"],
                }
            },
            (10, 10),
            (
                np.array([[4, 4, 6, 6], [5, 5, 7, 7]], dtype=np.float32),
                np.array(["car", "door"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Caption: unsupported
            {"<CAPTION>": "A green car parked in front of a yellow building."},
            (10, 10),
            None,
            pytest.raises(ValueError, match="<CAPTION> not supported"),
        ),
        (  # Detailed Caption: unsupported
            {
                "<DETAILED_CAPTION>": "The image shows a blue Volkswagen Beetle parked "
                "in front of a yellow building with two brown doors, surrounded by "
                "trees and a clear blue sky."
            },
            (10, 10),
            None,
            pytest.raises(ValueError, match="<DETAILED_CAPTION> not supported"),
        ),
        (  # More Detailed Caption: unsupported
            {
                "<MORE_DETAILED_CAPTION>": "The image shows a vintage Volkswagen "
                "Beetle car parked on a "
                "cobblestone street in front of a yellow building with two wooden "
                "doors. The car is painted in a bright turquoise color and has a "
                "white stripe running along the side. It has two doors on either side "
                "of the car, one on top of the other, and a small window on the "
                "front. The building appears to be old and dilapidated, with peeling "
                "paint and crumbling walls. The sky is blue and there are trees in "
                "the background."
            },
            (10, 10),
            None,
            pytest.raises(ValueError, match="<MORE_DETAILED_CAPTION> not supported"),
        ),
        (  # Caption to Phrase Grounding: empty
            {"<CAPTION_TO_PHRASE_GROUNDING>": {"bboxes": [], "labels": []}},
            (10, 10),
            (np.empty((0, 4), dtype=np.float32), np.array([]), None, None),
            DoesNotRaise(),
        ),
        (  # Caption to Phrase Grounding: two detections
            {
                "<CAPTION_TO_PHRASE_GROUNDING>": {
                    "bboxes": [[4, 4, 6, 6], [5, 5, 7, 7]],
                    "labels": ["a green car", "a yellow building"],
                }
            },
            (10, 10),
            (
                np.array([[4, 4, 6, 6], [5, 5, 7, 7]], dtype=np.float32),
                np.array(["a green car", "a yellow building"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Dense Region caption: empty
            {"<DENSE_REGION_CAPTION>": {"bboxes": [], "labels": []}},
            (10, 10),
            (np.empty((0, 4), dtype=np.float32), np.array([]), None, None),
            DoesNotRaise(),
        ),
        (  # Caption to Phrase Grounding: two detections
            {
                "<DENSE_REGION_CAPTION>": {
                    "bboxes": [[4, 4, 6, 6], [5, 5, 7, 7]],
                    "labels": ["a green car", "a yellow building"],
                }
            },
            (10, 10),
            (
                np.array([[4, 4, 6, 6], [5, 5, 7, 7]], dtype=np.float32),
                np.array(["a green car", "a yellow building"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Region proposal
            {
                "<REGION_PROPOSAL>": {
                    "bboxes": [[4, 4, 6, 6], [5, 5, 7, 7]],
                    "labels": ["", ""],
                }
            },
            (10, 10),
            (
                np.array([[4, 4, 6, 6], [5, 5, 7, 7]], dtype=np.float32),
                None,
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Referring Expression Segmentation
            {
                "<REFERRING_EXPRESSION_SEGMENTATION>": {
                    "polygons": [[[1, 1, 2, 1, 2, 2, 1, 2]]],
                    "labels": [""],
                }
            },
            (10, 10),
            (
                np.array([[1.0, 1.0, 2.0, 2.0]], dtype=np.float32),
                None,
                np.array(
                    [
                        [
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        ]
                    ],
                    dtype=bool,
                ),
                None,
            ),
            DoesNotRaise(),
        ),
        (  # OCR: unsupported
            {"<OCR>": "A"},
            (10, 10),
            None,
            pytest.raises(ValueError, match="<OCR> not supported"),
        ),
        (  # OCR with Region: obb boxes
            {
                "<OCR_WITH_REGION>": {
                    "quad_boxes": [[2, 2, 6, 4, 5, 6, 1, 5], [4, 4, 5, 5, 4, 6, 3, 5]],
                    "labels": ["some text", "other text"],
                }
            },
            (10, 10),
            (
                np.array([[1, 2, 6, 6], [3, 4, 5, 6]], dtype=np.float32),
                np.array(["some text", "other text"]),
                None,
                np.array(
                    [[[2, 2], [6, 4], [5, 6], [1, 5]], [[4, 4], [5, 5], [4, 6], [3, 5]]]
                ),
            ),
            DoesNotRaise(),
        ),
        (  # Open Vocabulary Detection
            {
                "<OPEN_VOCABULARY_DETECTION>": {
                    "bboxes": [[4, 4, 6, 6], [5, 5, 7, 7]],
                    "bboxes_labels": ["cat", "cat"],
                    "polygon": [],
                    "polygons_labels": [],
                }
            },
            (10, 10),
            (
                np.array([[4, 4, 6, 6], [5, 5, 7, 7]], dtype=np.float32),
                np.array(["cat", "cat"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Region to Category: empty
            {"<REGION_TO_CATEGORY>": "No object detected."},
            (10, 10),
            (np.empty((0, 4), dtype=np.float32), np.array([]), None, None),
            DoesNotRaise(),
        ),
        (  # Region to Category: detected
            {"<REGION_TO_CATEGORY>": "some object<loc_300><loc_400><loc_500><loc_600>"},
            (10, 10),
            (
                np.array([[3, 4, 5, 6]], dtype=np.float32),
                np.array(["some object"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
        (  # Region to Description: empty
            {"<REGION_TO_DESCRIPTION>": "No object detected."},
            (10, 10),
            (np.empty((0, 4), dtype=np.float32), np.array([]), None, None),
            DoesNotRaise(),
        ),
        (  # Region to Description: detected
            {"<REGION_TO_DESCRIPTION>": "descr<loc_300><loc_400><loc_500><loc_600>"},
            (10, 10),
            (
                np.array([[3, 4, 5, 6]], dtype=np.float32),
                np.array(["descr"]),
                None,
                None,
            ),
            DoesNotRaise(),
        ),
    ],
)
def test_florence_2(
    florence_result: dict[str, Any],
    resolution_wh: tuple[int, int],
    expected_results: tuple[
        np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None
    ],
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = from_florence_2(florence_result, resolution_wh)
        np.testing.assert_array_equal(result[0], expected_results[0])
        if expected_results[1] is None:
            assert result[1] is None
        else:
            np.testing.assert_array_equal(result[1], expected_results[1])
        if expected_results[2] is None:
            assert result[2] is None
        else:
            np.testing.assert_array_equal(result[2], expected_results[2])
        if expected_results[3] is None:
            assert result[3] is None
        else:
            np.testing.assert_array_equal(result[3], expected_results[3])


@pytest.mark.parametrize(
    ("florence_result", "match"),
    [
        pytest.param(
            {
                "<REGION_TO_CATEGORY>": (
                    "some object<loc_300><loc_400><loc_500><loc_600>"
                ),
                "<REGION_TO_DESCRIPTION>": "other",
            },
            "single element",
            id="multiple-top-level-tasks",
        ),
        pytest.param(
            {"<REGION_TO_CATEGORY>": 123},
            "Expected string as <REGION_TO_CATEGORY> result",
            id="non-string-region-result",
        ),
        pytest.param(
            {"<REGION_TO_CATEGORY>": "some object"},
            "Expected string to end in location tags",
            id="missing-location-tags",
        ),
    ],
)
def test_florence_2_invalid_payloads_raise_value_error(
    florence_result: dict[str, object], match: str
) -> None:
    """Malformed Florence 2 region payloads raise `ValueError`."""
    with pytest.raises(ValueError, match=match):
        from_florence_2(florence_result, (10, 10))


_LONGDOUBLE_MAX = np.finfo(np.longdouble).max
_REQUIRES_WIDER_LONGDOUBLE = pytest.mark.skipif(
    np.finfo(np.longdouble).maxexp <= np.finfo(np.float64).maxexp,
    reason="longdouble has no extra exponent range beyond float64",
)


#: Corners of the square `(1, 2)` to `(5, 4)` as flat x, y pairs.
_SQUARE_COORDINATES = np.array([1, 2, 5, 2, 5, 4, 1, 4])


class TestFromFlorence2Segmentation:
    """`from_florence_2` over segmentation tasks whose instances hold polygon lists."""

    @pytest.mark.parametrize(
        "task", ["<REFERRING_EXPRESSION_SEGMENTATION>", "<REGION_TO_SEGMENTATION>"]
    )
    def test_merges_polygons_of_one_instance(self, task: str) -> None:
        """An instance split into two polygons yields one detection with both parts."""
        florence_result = {
            task: {
                "polygons": [[[1, 1, 3, 1, 3, 3, 1, 3], [6, 6, 8, 6, 8, 8, 6, 8]]],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 1:4, 1:4] = True
        expected_mask[0, 6:9, 6:9] = True

        xyxy, labels, masks, obb = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 8, 8]], dtype=np.float32))
        assert labels is None
        np.testing.assert_array_equal(masks, expected_mask)
        assert obb is None

    def test_keeps_separate_instances_apart(self) -> None:
        """Polygons of different instances stay separate detections."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[1, 1, 3, 1, 3, 3, 1, 3]], [[6, 6, 8, 6, 8, 8, 6, 8]]],
                "labels": ["", ""],
            }
        }

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(
            xyxy, np.array([[1, 1, 3, 3], [6, 6, 8, 8]], dtype=np.float32)
        )
        assert masks is not None
        assert masks.shape == (2, 10, 10)
        assert masks[0, 1:4, 1:4].all()
        assert masks[1, 6:9, 6:9].all()
        assert masks.sum() == 18

    @pytest.mark.parametrize(
        "polygons",
        [
            pytest.param([[], [[1, 1, 3, 1, 3, 3, 1, 3]]], id="empty-instance"),
            pytest.param(
                [[[], []], [[1, 1, 3, 1, 3, 3, 1, 3]]], id="instance-of-empty-parts"
            ),
            pytest.param(
                [[[9, 9, 10, 10]], [[1, 1, 3, 1, 3, 3, 1, 3]]],
                id="instance-of-degenerate-part",
            ),
        ],
    )
    def test_skips_instance_without_usable_polygon(self, polygons: list[Any]) -> None:
        """An instance without a polygon of 3+ vertices is skipped."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": polygons,
                "labels": ["", ""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 1:4, 1:4] = True

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 3, 3]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)

    @pytest.mark.parametrize(
        "polygons_of_instance",
        [
            pytest.param([[], [1, 1, 3, 1, 3, 3, 1, 3]], id="empty-part-beside-valid"),
            pytest.param(
                [[1, 1, 3, 1, 3, 3, 1, 3], [9, 9, 10, 10]],
                id="degenerate-part-beside-valid",
            ),
        ],
    )
    def test_unusable_part_does_not_widen_merged_box(
        self, polygons_of_instance: list[Any]
    ) -> None:
        """A part under the minimum vertex count changes neither box nor mask."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [polygons_of_instance],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 1:4, 1:4] = True

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 3, 3]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)

    @pytest.mark.parametrize(
        "polygons",
        [
            pytest.param([], id="no-instances"),
            pytest.param([[], []], id="empty-instances"),
            pytest.param([[[]]], id="instance-of-empty-part"),
        ],
    )
    def test_without_usable_instance_returns_documented_empty_shapes(
        self, polygons: list[Any]
    ) -> None:
        """A result without a usable instance returns `(0, 4)` and `(0, h, w)`."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {"polygons": polygons, "labels": []}
        }

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 8))

        assert xyxy.shape == (0, 4)
        assert masks is not None
        assert masks.shape == (0, 8, 10)

    @pytest.mark.parametrize(
        "polygons",
        [
            pytest.param([[], []], id="empty-instances"),
            pytest.param([[[]]], id="instance-of-empty-part"),
        ],
    )
    def test_from_vlm_without_usable_instance_yields_empty_detections(
        self, polygons: list[Any]
    ) -> None:
        """`Detections.from_vlm` returns no detections when no instance is usable."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": polygons,
                "labels": [""] * len(polygons),
            }
        }

        detections = Detections.from_vlm(
            vlm=VLM.FLORENCE_2, result=florence_result, resolution_wh=(10, 10)
        )
        assert len(detections) == 0
        assert detections.xyxy.shape == (0, 4)

    def test_merged_instance_follows_width_height_order(self) -> None:
        """On a non-square frame the mask is `(h, w)` and the box spans both parts."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[1, 1, 3, 1, 3, 3, 1, 3], [8, 5, 10, 5, 10, 7, 8, 7]]],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 8, 12), dtype=bool)
        expected_mask[0, 1:4, 1:4] = True
        expected_mask[0, 5:8, 8:11] = True

        xyxy, _, masks, _ = from_florence_2(florence_result, (12, 8))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 10, 7]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)

    def test_overlapping_parts_are_united_in_one_mask(self) -> None:
        """Overlapping parts of one instance are united, not summed or XOR-ed."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[1, 1, 5, 1, 5, 5, 1, 5], [3, 3, 7, 3, 7, 7, 3, 7]]],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 1:6, 1:6] = True
        expected_mask[0, 3:8, 3:8] = True

        _, _, masks, _ = from_florence_2(florence_result, (10, 10))
        np.testing.assert_array_equal(masks, expected_mask)

    def test_rounds_sub_pixel_vertices(self) -> None:
        """Sub-pixel vertices round to the nearest pixel in both mask and box."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[2.4, 2.6, 7.6, 2.6, 7.6, 7.4, 2.4, 7.4]]],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 3:8, 2:9] = True

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[2, 3, 8, 7]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)

    def test_accepts_float_resolution(self) -> None:
        """A float `resolution_wh` is cast to int as `polygon_to_mask` does."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[1, 1, 3, 1, 3, 3, 1, 3]]],
                "labels": [""],
            }
        }

        _, _, masks, _ = from_florence_2(florence_result, (10.0, 10.0))  # type: ignore[arg-type]
        assert masks is not None
        assert masks.shape == (1, 10, 10)

    def test_from_vlm_keeps_instance_order_with_multi_part_instance(self) -> None:
        """`Detections.from_vlm` yields one detection per instance, in input order."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [
                    [[1, 1, 3, 1, 3, 3, 1, 3], [5, 1, 7, 1, 7, 3, 5, 3]],
                    [[1, 6, 3, 6, 3, 8, 1, 8]],
                ],
                "labels": ["", ""],
            }
        }

        detections = Detections.from_vlm(
            vlm=VLM.FLORENCE_2, result=florence_result, resolution_wh=(10, 10)
        )

        np.testing.assert_array_equal(
            detections.xyxy, np.array([[1, 1, 7, 3], [1, 6, 3, 8]], dtype=np.float32)
        )
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == (2, 10, 10)
        assert detections.mask[0].sum() == 18
        assert detections.mask[1].sum() == 9

    @pytest.mark.parametrize(
        "bad_part",
        [
            pytest.param([0, 0, 10], id="odd-length"),
            pytest.param(
                np.ma.array(
                    _SQUARE_COORDINATES,
                    mask=[True, False, False, False, False, False, False, False],
                ),
                id="masked-polygon",
            ),
            pytest.param(
                [[[[np.ma.array([1, 1, 5, 1, 5, 5], mask=True)]]]],
                id="deep-masked-polygon",
            ),
            pytest.param(
                [[1, 1], np.ma.array([5, 1], mask=[False, True]), [5, 5]],
                id="masked-row",
            ),
            pytest.param(
                [np.ma.array(1, mask=True), 1, 5, 1, 5, 5], id="masked-scalar"
            ),
            pytest.param(
                np.ma.array(np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=False),
                id="structured",
            ),
            pytest.param([0, 0, float("nan"), 5, 5, 5], id="nan-vertex"),
            pytest.param([0, 0, float("inf"), 5, 5, 5], id="inf-vertex"),
            pytest.param([0, 0, 1e308, 0, 0, 10], id="huge-float-vertex"),
            pytest.param([0, 0, 2147483647.6, 0, 0, 10], id="rounds-past-int32"),
            pytest.param([0, 0, 10**400, 0, 0, 10], id="float64-overflow"),
            pytest.param(np.array([0, 0, 5 + 2j, 0, 0, 5]), id="complex-vertices"),
            pytest.param(
                np.array(
                    [
                        [[np.array(np.complex128(1 + 1j), dtype=object), 1]],
                        [[5, 1]],
                        [[5, 5]],
                    ],
                    dtype=object,
                ),
                id="object-wrapped-complex-contour",
            ),
            pytest.param(
                np.array([0, 0, _LONGDOUBLE_MAX, 0, 0, 10], dtype=np.longdouble),
                marks=_REQUIRES_WIDER_LONGDOUBLE,
                id="longdouble-float64-overflow",
            ),
            pytest.param("not-a-polygon", id="string-part"),
            pytest.param(np.array(0.5), id="zero-dim-array-part"),
            pytest.param(["a", "b", "c", "d", "e", "f"], id="non-numeric-part"),
        ],
    )
    def test_skips_malformed_and_out_of_range_polygon_parts(
        self,
        bad_part: Any,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Invalid polygon shapes and coordinates are skipped without warnings."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[bad_part], [[1, 1, 3, 1, 3, 3, 1, 3]]],
                "labels": ["", ""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 1:4, 1:4] = True

        with np.errstate(over="raise"):
            xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 3, 3]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)
        assert list(recwarn) == []

    @pytest.mark.parametrize(
        "bad_instance",
        [
            pytest.param("invalid", id="string-instance"),
            pytest.param(None, id="null-instance"),
            pytest.param(np.array(0.5), id="zero-dim-array-instance"),
        ],
    )
    def test_skips_non_sequence_segmentation_instances(self, bad_instance: Any) -> None:
        """Non-sequence instance entries are skipped while valid siblings survive."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [bad_instance, [[1, 1, 3, 1, 3, 3, 1, 3]]],
                "labels": ["", ""],
            }
        }

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 1, 3, 3]], dtype=np.float32))
        assert masks is not None
        assert masks.shape == (1, 10, 10)

    @pytest.mark.parametrize(
        "part",
        [
            pytest.param([1, 2, 5, 2, 5, 4, 1, 4], id="flat-coordinates"),
            pytest.param([[1, 2], [5, 2], [5, 4], [1, 4]], id="point-pairs"),
            pytest.param(
                np.array([[[1, 2]], [[5, 2]], [[5, 4]], [[1, 4]]], dtype=np.int32),
                id="opencv-column-contour",
            ),
            pytest.param(
                np.array([[[1, 2], [5, 2], [5, 4], [1, 4]]], dtype=np.int32),
                id="opencv-row-contour",
            ),
            pytest.param(
                np.array([[1, 2, 5, 2, 5, 4, 1, 4]]), id="flat-coordinates-in-one-row"
            ),
            pytest.param(
                np.array([[1, 2], [5, 2], [5, 4], [1, 4]]).reshape(2, 2, 2),
                id="grouped-point-pairs",
            ),
            pytest.param(_SQUARE_COORDINATES.reshape(2, 4), id="2x4"),
            pytest.param(_SQUARE_COORDINATES.reshape(8, 1), id="8x1"),
            pytest.param(_SQUARE_COORDINATES.reshape(4, 2, 1), id="4x2x1"),
            pytest.param(_SQUARE_COORDINATES.reshape(1, 1, 8), id="1x1x8"),
            pytest.param(_SQUARE_COORDINATES.reshape(2, 1, 4), id="2x1x4"),
            pytest.param(_SQUARE_COORDINATES.reshape(1, 2, 4), id="1x2x4"),
            pytest.param([[1, 2, 5, 2], [5, 4, 1, 4]], id="nested-lists"),
            pytest.param(
                np.array(
                    [[[np.array(1, dtype=object), 2]], [[5, 2]], [[5, 4]], [[1, 4]]],
                    dtype=object,
                ),
                id="object-wrapped-real-contour",
            ),
        ],
    )
    def test_accepts_polygon_part_shapes(self, part: Any) -> None:
        """All supported polygon layouts yield the same box and mask."""
        florence_result = {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[part]],
                "labels": [""],
            }
        }
        expected_mask = np.zeros((1, 10, 10), dtype=bool)
        expected_mask[0, 2:5, 1:6] = True

        xyxy, _, masks, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 2, 5, 4]], dtype=np.float32))
        np.testing.assert_array_equal(masks, expected_mask)


class TestFromFlorence2Validation:
    """Validation and finite-value filtering across Florence-2 box and OCR tasks."""

    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    @pytest.mark.parametrize(
        "box",
        [
            pytest.param([np.array(1 + 0j), 2, 5, 7], id="wrapped-complex-element"),
            pytest.param(np.array([1, 2, 5, 7], dtype=complex), id="complex-array"),
            pytest.param([np.complex64(1), 2, 5, 7], id="numpy-complex-element"),
        ],
    )
    def test_keeps_zero_imaginary_complex_box(self, box: Any) -> None:
        """A complex box with zero imaginary part keeps its detection as in 0.34.1."""
        florence_result = {"<OD>": {"bboxes": [box], "labels": ["cat"]}}

        xyxy, labels, _, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 2, 5, 7]], dtype=np.float32))
        np.testing.assert_array_equal(labels, np.array(["cat"]))

    @pytest.mark.parametrize(
        "labels",
        [
            pytest.param(array.array("Q", [1, 2**63 + 1]), id="typed-buffer"),
            pytest.param(np.array([1, 2**63 + 1], dtype=np.uint64), id="uint64-array"),
        ],
    )
    def test_keeps_exact_integer_label_values(self, labels: Any) -> None:
        """Typed label containers keep their integer dtype and exact values."""
        florence_result = {
            "<OD>": {"bboxes": [[0, 0, 2, 2], [3, 3, 5, 5]], "labels": labels}
        }

        _, class_names, _, _ = from_florence_2(florence_result, (10, 10))

        assert class_names is not None
        assert class_names.tolist() == [1, 2**63 + 1]

    def test_keeps_tuple_entries_of_object_label_array(self) -> None:
        """A one-dimensional object array of tuples stays aligned with its boxes."""
        labels = np.empty(1, dtype=object)
        labels[0] = ("car", "red")
        florence_result = {"<OD>": {"bboxes": [[0, 0, 2, 2]], "labels": labels}}

        _, class_names, _, _ = from_florence_2(florence_result, (10, 10))

        assert class_names is not None
        assert class_names.tolist() == [("car", "red")]

    @pytest.mark.parametrize(
        "labels",
        [
            pytest.param([None], id="null-entry"),
            pytest.param((3,), id="numeric-tuple"),
            pytest.param(np.array([""]), id="empty-string"),
            pytest.param([np.array("cat")], id="scalar-array"),
            pytest.param(np.array(["cat", 7], dtype=object), id="mixed-object-array"),
            pytest.param(np.array(["cat"], dtype="U32"), id="fixed-width-unicode"),
            pytest.param(["cat", 7], id="mixed-list"),
            pytest.param([{"name": "cat"}], id="mapping-entry"),
            pytest.param(np.ma.array(["cat"], mask=[True]), id="masked-array"),
            pytest.param(
                np.array(["cat "]).view(np.char.chararray),
                id="trailing-space-chararray",
            ),
        ],
    )
    def test_preserves_one_dimensional_labels(self, labels: Any) -> None:
        """Keep scalar label entries, including a missing label in a valid sequence."""
        boxes = [[1, 2, 3, 4]] * len(labels)
        result = {"<OD>": {"bboxes": boxes, "labels": labels}}
        expected = np.asarray(labels)

        _, actual, _, _ = from_florence_2(result, (10, 10))

        assert actual is not None
        # Array subclasses compare and mask differently from the released plain array.
        assert type(actual) is np.ndarray
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        ("task", "box_key", "label_key", "box"),
        [
            pytest.param("<OD>", "bboxes", "labels", [1, 2, 3, 4], id="od"),
            pytest.param(
                "<OPEN_VOCABULARY_DETECTION>",
                "bboxes",
                "bboxes_labels",
                [1, 2, 3, 4],
                id="open-vocabulary",
            ),
            pytest.param(
                "<OCR_WITH_REGION>",
                "quad_boxes",
                "labels",
                [1, 2, 3, 2, 3, 4, 1, 4],
                id="ocr",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("labels", "expected"),
        [
            pytest.param(
                np.array(["cat", 7], dtype=object),
                np.array([7], dtype=object),
                id="object",
            ),
            pytest.param(
                np.array(["cat", "dog"], dtype="U32"),
                np.array(["dog"], dtype="U32"),
                id="unicode",
            ),
            pytest.param(["cat", 7], np.array([7]), id="mixed-list"),
        ],
    )
    def test_keeps_label_dtype_after_filtering(
        self,
        task: str,
        box_key: str,
        label_key: str,
        box: list[int],
        labels: npt.NDArray[Any] | list[Any],
        expected: npt.NDArray[Any],
    ) -> None:
        """Skipping an invalid box preserves the remaining label's value and dtype."""
        result = {task: {box_key: [[], box], label_key: labels}}

        _, actual, _, _ = from_florence_2(result, (10, 10))

        assert actual is not None
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        ("florence_result", "expect_obb"),
        [
            pytest.param({"<OD>": {"bboxes": [], "labels": []}}, False, id="od-empty"),
            pytest.param(
                {"<REGION_PROPOSAL>": {"bboxes": [], "labels": []}},
                False,
                id="region-proposal-empty",
            ),
            pytest.param(
                {
                    "<OPEN_VOCABULARY_DETECTION>": {
                        "bboxes": [],
                        "bboxes_labels": [],
                    }
                },
                False,
                id="open-vocab-empty",
            ),
            pytest.param(
                {"<OCR_WITH_REGION>": {"quad_boxes": [], "labels": []}},
                True,
                id="ocr-empty",
            ),
        ],
    )
    def test_empty_tasks_return_documented_shapes(
        self, florence_result: dict[str, Any], expect_obb: bool
    ) -> None:
        """Empty box and OCR payloads return `(0, 4)` and `(0, 4, 2)` arrays."""
        xyxy, labels, masks, obb = from_florence_2(florence_result, (10, 10))

        assert xyxy.shape == (0, 4)
        assert xyxy.dtype == np.float32
        assert masks is None
        if expect_obb:
            assert obb is not None
            assert obb.shape == (0, 4, 2)
            assert obb.dtype == np.float32
        else:
            assert obb is None
        if labels is not None:
            assert labels.shape == (0,)

    @pytest.mark.parametrize(
        "bad_box",
        [
            pytest.param(BrokenIterationList([1, 2, 5, 6]), id="broken-iterator"),
            pytest.param(SelfNestingSequence(), id="self-nesting"),
            pytest.param(
                [np.ma.masked, 2, 5, 6],
                id="masked-constant",
                marks=pytest.mark.filterwarnings(
                    "error:.*converting a masked element to nan:UserWarning"
                ),
            ),
        ],
    )
    def test_from_vlm_preserves_sibling_of_invalid_sequence(self, bad_box: Any) -> None:
        """An invalid box leaves its valid sibling and paired label intact."""
        result = {"<OD>": {"bboxes": [bad_box, [2, 3, 6, 7]], "labels": ["bad", "cat"]}}

        detections = Detections.from_vlm(
            vlm=VLM.FLORENCE_2, result=result, resolution_wh=(10, 10)
        )

        np.testing.assert_array_equal(detections.xyxy, [[2, 3, 6, 7]])
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize(
        "kind",
        [
            pytest.param(UnreadableClassArray, id="unreadable-class"),
            pytest.param(UnreadableDtypeArray, id="unreadable-dtype"),
        ],
    )
    def test_keeps_unmasked_array_subclass_box(self, kind: type[np.ndarray]) -> None:
        """An unmasked box converts even when its class or dtype cannot be read."""
        box = np.array([1, 2, 5, 6]).view(kind)
        result = {"<OD>": {"bboxes": [box], "labels": ["cat"]}}

        detections = Detections.from_vlm(
            vlm=VLM.FLORENCE_2, result=result, resolution_wh=(10, 10)
        )

        np.testing.assert_array_equal(detections.xyxy, [[1, 2, 5, 6]])

    @pytest.mark.parametrize(
        "bad_box",
        [
            None,
            pytest.param([1, 2, 3], id="three-coordinates"),
            pytest.param(
                np.ma.array([1, 2, 5, 6], mask=[True, False, False, False]),
                id="masked-box",
            ),
            pytest.param(
                MaskForwardingProxy(
                    np.ma.array([1, 2, 5, 6], mask=[True, False, False, False])
                ),
                id="mask-forwarding-proxy",
            ),
            pytest.param([np.ma.array(1, mask=True), 2, 5, 6], id="masked-scalar"),
            pytest.param(
                object_box_with_cell(BrokenIterationList([1])), id="broken-list-cell"
            ),
            pytest.param(
                object_box_with_cell(EndlessSequence()), id="endless-sequence-cell"
            ),
            pytest.param(
                np.ma.array(np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=False),
                id="structured-box",
            ),
            pytest.param([1, 2, 3, 4, 5], id="five-coordinates"),
            pytest.param([1, 2, "bad", 4], id="non-numeric"),
            pytest.param([1, 2, float("nan"), 4], id="nan"),
            pytest.param([1, 2, float("inf"), 4], id="infinite"),
            pytest.param([0, 0, 5e38, 5e38], id="float32-overflow"),
            pytest.param([0, 0, 10**400, 4], id="float64-overflow"),
            pytest.param(np.array([0, 0, 2 + 1j, 4]), id="complex-box"),
            pytest.param(
                np.array([0, 0, np.complex128(2 + 1j), 4], dtype=object),
                id="complex-object-box",
            ),
            pytest.param(
                [0, "0", np.complex128(2 + 1j), 4], id="mixed-text-and-complex-box"
            ),
            pytest.param(
                np.array([0, 0, _LONGDOUBLE_MAX, 4], dtype=np.longdouble),
                marks=_REQUIRES_WIDER_LONGDOUBLE,
                id="longdouble-float64-overflow",
            ),
        ],
    )
    def test_skips_malformed_boxes_keeping_paired_labels(
        self,
        bad_box: Any,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """A bad Florence-2 box drops its paired label and preserves valid siblings."""
        florence_result = {
            "<OD>": {
                "bboxes": [bad_box, [2, 3, 6, 7]],
                "labels": ["bad", "cat"],
            }
        }

        with np.errstate(over="raise"):
            xyxy, labels, _, _ = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[2, 3, 6, 7]], dtype=np.float32))
        np.testing.assert_array_equal(labels, np.array(["cat"]))
        assert list(recwarn) == []

    @pytest.mark.parametrize(
        "bad_quad",
        [
            None,
            pytest.param([1, 2, 3], id="short-quad"),
            pytest.param([[0, 0, 1, 0, 1, 1, 0, 1]], id="nested-quad"),
            pytest.param([0, 0, float("nan"), 0, 1, 1, 0, 1], id="nan"),
            pytest.param([0, 0, float("inf"), 0, 1, 1, 0, 1], id="infinite"),
            pytest.param([0, 0, 5e38, 0, 1, 1, 0, 1], id="float32-overflow"),
            pytest.param([0, 0, 10**400, 0, 1, 1, 0, 1], id="float64-overflow"),
            pytest.param(np.array([0, 0, 2 + 1j, 0, 2, 1, 0, 1]), id="complex-quad"),
            pytest.param(
                np.array([0, 0, _LONGDOUBLE_MAX, 0, 1, 1, 0, 1], dtype=np.longdouble),
                marks=_REQUIRES_WIDER_LONGDOUBLE,
                id="longdouble-float64-overflow",
            ),
            pytest.param([0, 0, "bad", 0, 1, 1, 0, 1], id="non-numeric"),
        ],
    )
    def test_skips_malformed_ocr_quads_keeping_paired_labels(
        self,
        bad_quad: Any,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """A bad OCR quad drops its paired label and preserves valid siblings."""
        florence_result = {
            "<OCR_WITH_REGION>": {
                "quad_boxes": [bad_quad, [2, 2, 6, 4, 5, 6, 1, 5]],
                "labels": ["bad", "ok"],
            }
        }

        with np.errstate(over="raise"):
            xyxy, labels, _, obb = from_florence_2(florence_result, (10, 10))

        np.testing.assert_array_equal(xyxy, np.array([[1, 2, 6, 6]], dtype=np.float32))
        np.testing.assert_array_equal(labels, np.array(["ok"]))
        assert obb is not None
        np.testing.assert_array_equal(
            obb, np.array([[[2, 2], [6, 4], [5, 6], [1, 5]]], dtype=np.float32)
        )
        assert list(recwarn) == []

    def test_all_invalid_ocr_quads_return_empty_shapes(self) -> None:
        """When every OCR quad is invalid, return `(0, 4)` and `(0, 4, 2)` arrays."""
        florence_result = {
            "<OCR_WITH_REGION>": {
                "quad_boxes": [[1, 2, 3]],
                "labels": ["bad"],
            }
        }

        with np.errstate(over="raise"):
            xyxy, labels, _, obb = from_florence_2(florence_result, (10, 10))

        assert xyxy.shape == (0, 4)
        assert labels is not None
        assert labels.shape == (0,)
        assert obb is not None
        assert obb.shape == (0, 4, 2)

    @pytest.mark.parametrize(
        ("florence_result", "match"),
        [
            pytest.param(
                {"<OD>": {"bboxes": [[1, 2, 3, 4]], "labels": []}},
                "equal numbers of boxes",
                id="od-length-mismatch",
            ),
            pytest.param(
                {
                    "<OCR_WITH_REGION>": {
                        "quad_boxes": [[0, 0, 1, 0, 1, 1, 0, 1]],
                        "labels": [],
                    }
                },
                "equal numbers of quad_boxes",
                id="ocr-length-mismatch",
            ),
            pytest.param(
                {"<OD>": {"bboxes": "invalid", "labels": []}},
                "Expected bboxes to be a sequence",
                id="string-bboxes",
            ),
            pytest.param(
                {"<OD>": {"bboxes": None, "labels": []}},
                "Expected bboxes to be a sequence",
                id="null-bboxes",
            ),
            pytest.param(
                {"<OD>": {"bboxes": [[1, 2, 3, 4]], "labels": None}},
                "Expected labels to be a sequence",
                id="null-od-labels",
            ),
            pytest.param(
                {"<OD>": {"bboxes": [[1, 2, 3, 4]], "labels": {"0": "cat"}}},
                "Expected labels to be a sequence",
                id="mapping-od-labels",
            ),
            pytest.param(
                {
                    "<OCR_WITH_REGION>": {
                        "quad_boxes": [[0, 0, 1, 0, 1, 1, 0, 1]],
                        "labels": [["text"]],
                    }
                },
                "Expected labels to be a sequence",
                id="nested-ocr-labels",
            ),
            pytest.param(
                {
                    "<OPEN_VOCABULARY_DETECTION>": {
                        "bboxes": [[1, 2, 3, 4]],
                        "bboxes_labels": np.array([["cat"]]),
                    }
                },
                "Expected bboxes_labels to be a sequence",
                id="nested-open-vocab-labels",
            ),
            pytest.param(
                {
                    "<OPEN_VOCABULARY_DETECTION>": {
                        "bboxes": [[1, 2, 3, 4]],
                        "bboxes_labels": None,
                    }
                },
                "Expected bboxes_labels to be a sequence",
                id="null-open-vocab-labels",
            ),
        ],
    )
    def test_mismatched_or_non_sequence_fields_raise_value_error(
        self, florence_result: dict[str, Any], match: str
    ) -> None:
        """Reject mismatched counts, malformed containers and nested labels."""
        with pytest.raises(ValueError, match=match):
            from_florence_2(florence_result, (10, 10))

    @pytest.mark.parametrize(
        "task", ["<REGION_TO_CATEGORY>", "<REGION_TO_DESCRIPTION>"]
    )
    def test_region_tasks_overflow_returns_empty(
        self,
        task: str,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Huge resolutions that overflow `float32` return empty `(0, 4)` cleanly."""
        florence_result = {task: "cat<loc_0><loc_0><loc_500><loc_500>"}

        xyxy, labels, _, _ = from_florence_2(florence_result, (10**39, 10**39))

        assert xyxy.shape == (0, 4)
        assert labels is not None
        assert labels.shape == (0,)
        assert list(recwarn) == []

    def test_region_tasks_accept_int_subclass_without_float(self) -> None:
        """`int` subclasses blocking `__float__` still scale Florence-2 region tags."""

        class _FloatlessInt(int):
            def __float__(self) -> float:
                raise TypeError("float conversion is not supported")

        florence_result = {
            "<REGION_TO_CATEGORY>": "cat<loc_300><loc_400><loc_500><loc_600>"
        }

        xyxy, labels, _, _ = from_florence_2(
            florence_result, (_FloatlessInt(10), _FloatlessInt(10))
        )

        np.testing.assert_array_equal(xyxy, np.array([[3, 4, 5, 6]], dtype=np.float32))
        np.testing.assert_array_equal(labels, np.array(["cat"]))


@pytest.mark.parametrize(
    ("exception", "result", "resolution_wh", "classes", "expected_detections"),
    [
        (
            does_not_raise(),
            "",
            (100, 100),
            None,
            Detections.empty(),
        ),  # empty text -> empty detections (aligned with other VLM parsers)
        (
            does_not_raise(),
            "random text",
            (100, 100),
            None,
            Detections.empty(),
        ),  # random text -> empty detections
        (
            does_not_raise(),
            "<|ref|>cat<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>",
            (1000, 1000),
            None,
            Detections(
                xyxy=np.array([[100.1, 200.2, 300.3, 400.4]]),
                class_id=np.array([0]),
                data={CLASS_NAME_DATA_FIELD: np.array(["cat"])},
            ),
        ),  # single box, no classes
        (
            does_not_raise(),
            "<|ref|>cat<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>",
            (1000, 1000),
            ["cat", "dog"],
            Detections(
                xyxy=np.array([[100.1, 200.2, 300.3, 400.4]]),
                class_id=np.array([0]),
                data={CLASS_NAME_DATA_FIELD: np.array(["cat"])},
            ),
        ),  # single box, with classes
        (
            does_not_raise(),
            "<|ref|>person<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>",
            (1000, 1000),
            ["cat", "dog"],
            Detections.empty(),
        ),  # single box, wrong class
        (
            does_not_raise(),
            (
                "<|ref|>cat<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>"
                "<|ref|>dog<|/ref|><|det|>[[500, 600, 700, 800]]<|/det|>"
            ),
            (1000, 1000),
            ["cat"],
            Detections(
                xyxy=np.array([[100.1, 200.2, 300.3, 400.4]]),
                class_id=np.array([0]),
                data={CLASS_NAME_DATA_FIELD: np.array(["cat"])},
            ),
        ),  # multiple boxes, one class correct
        (
            pytest.raises(ValueError, match="ref tags \\(1\\)"),
            "<|ref|>cat<|/ref|>",
            (100, 100),
            None,
            None,
        ),  # only ref
        (
            pytest.raises(ValueError, match="ref tags \\(0\\)"),
            "<|det|>[[100, 200, 300, 400]]<|/det|>",
            (100, 100),
            None,
            None,
        ),  # only det
    ],
)
def test_from_deepseek_vl_2(
    exception: AbstractContextManager[object],
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None,
    expected_detections: Detections,
) -> None:
    with exception:
        detections = Detections.from_vlm(
            vlm=VLM.DEEPSEEK_VL_2,
            result=result,
            resolution_wh=resolution_wh,
            classes=classes,
        )

        if expected_detections is None:
            return

        assert len(detections) == len(expected_detections)

        if len(detections) == 0:
            return

        assert np.allclose(detections.xyxy, expected_detections.xyxy, atol=1e-1)
        assert detections.class_id is not None
        assert expected_detections.class_id is not None
        assert np.array_equal(detections.class_id, expected_detections.class_id)
        assert np.array_equal(
            detections.data[CLASS_NAME_DATA_FIELD],
            expected_detections.data[CLASS_NAME_DATA_FIELD],
        )


@pytest.mark.parametrize(
    ("result", "classes"),
    [
        pytest.param("", None, id="empty_string"),
        pytest.param("no tags here", None, id="no_tags"),
        pytest.param("", ["cat"], id="empty_string_with_classes"),
    ],
)
def test_from_deepseek_vl_2_empty_parse_returns_empty_detections(
    result: str, classes: list[str] | None
) -> None:
    """A result with no ref/det pairs yields empty Detections instead of raising."""
    detections = Detections.from_vlm(
        vlm=VLM.DEEPSEEK_VL_2,
        result=result,
        resolution_wh=(1000, 1000),
        classes=classes,
    )
    assert len(detections) == 0
    assert detections.xyxy.shape == (0, 4)


@pytest.mark.parametrize(
    "resolution_wh",
    [
        pytest.param((0, 0), id="zero"),
        pytest.param((-640, 480), id="negative-width"),
        pytest.param((640, -480), id="negative-height"),
    ],
)
def test_from_deepseek_vl_2_rejects_non_positive_resolution(
    resolution_wh: tuple[int, int],
) -> None:
    """A non-positive resolution must raise instead of producing mirrored boxes."""
    result = "<|ref|>cat<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>"

    with pytest.raises(ValueError, match="must be positive"):
        Detections.from_vlm(
            vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=resolution_wh
        )


@pytest.mark.parametrize(
    "bad_box",
    [
        pytest.param("[]", id="empty-brackets"),
        pytest.param("[100, 200, 300]", id="three-coordinates"),
        pytest.param("[100, 200, 300, 400, 500]", id="five-coordinates"),
        pytest.param("[100, 200, bad, 400]", id="non-numeric"),
        pytest.param("[100, 200, , 400]", id="missing-coordinate-token"),
        pytest.param("[100, 200, nan, 400]", id="nan"),
        pytest.param("[100, 200, inf, 400]", id="infinite"),
        pytest.param(f"[0, 0, {10**400}, 400]", id="float64-conversion-overflow"),
    ],
)
def test_from_deepseek_vl_2_skips_malformed_and_non_finite_boxes_keeping_valid_sibling(
    bad_box: str,
) -> None:
    """A malformed DeepSeek box does not discard or alter its valid sibling."""
    result = (
        f"<|ref|>dog<|/ref|><|det|>[{bad_box}]<|/det|>"
        "<|ref|>cat<|/ref|><|det|>[[250, 125, 500, 750]]<|/det|>"
    )

    detections = Detections.from_vlm(
        vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=(1998, 1998)
    )

    np.testing.assert_allclose(detections.xyxy, [[500.0, 250.0, 1000.0, 1500.0]])
    np.testing.assert_array_equal(detections.class_id, [0])
    np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])


class TestDeepSeekBoxRecovery:
    @pytest.mark.parametrize(
        "boxes",
        [
            pytest.param("[ [1,2,3,4], []]", id="outer-space"),
            pytest.param("[null, [1,2,3,4]]", id="unbracketed-item"),
            pytest.param("[[], [1,2,\n3,4]]", id="multiline"),
            pytest.param("[[[5,6,7,8]], [1,2,3,4]]", id="nested-item"),
            pytest.param('[[5,6,"[",8], [1,2,3,4]]', id="quoted-bracket"),
            pytest.param('["[5,6,7,8]", [1,2,3,4]]', id="quoted-box"),
            pytest.param('[{"box":[5,6,7,8]}, [1,2,3,4]]', id="object-item"),
            pytest.param("[1,2,3,4]", id="single-flat-box"),
        ],
    )
    def test_keeps_only_valid_boxes(self, boxes: str) -> None:
        """Valid boxes survive malformed siblings without promoting nested lists."""
        result = f"<|ref|>cat<|/ref|><|det|>{boxes}<|/det|>"

        detections = Detections.from_vlm(
            vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=(999, 999)
        )

        np.testing.assert_array_equal(detections.xyxy, [[1, 2, 3, 4]])
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])
        np.testing.assert_array_equal(detections.class_id, [0])

    def test_underflow_preserves_finite_rows_and_labels(self) -> None:
        """Tiny coordinates round to zero while overflow removes only its own label."""
        result = (
            "<|ref|>dog<|/ref|><|det|>[[5e-324,0,500,500]]<|/det|>"
            "<|ref|>huge<|/ref|><|det|>[[0,0,5e38,5e38]]<|/det|>"
            "<|ref|>cat<|/ref|><|det|>[[1,2,3,4]]<|/det|>"
        )

        with np.errstate(under="raise"):
            detections = Detections.from_vlm(
                vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=(999, 999)
            )

        np.testing.assert_array_equal(detections.xyxy, [[0, 0, 500, 500], [1, 2, 3, 4]])
        np.testing.assert_array_equal(
            detections.data[CLASS_NAME_DATA_FIELD], ["dog", "cat"]
        )
        np.testing.assert_array_equal(detections.class_id, [1, 0])


@pytest.mark.parametrize(
    "overflow_box",
    [
        pytest.param("[0, 0, 5e38, 5e38]", id="float32-cast-overflow"),
        pytest.param("[0, 0, 1e308, 1e308]", id="float64-scaling-overflow"),
    ],
)
def test_from_deepseek_vl_2_keeps_boxes_that_stay_finite_after_scaling(
    overflow_box: str,
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Boxes that overflow float32 or scaling are dropped without RuntimeWarning."""
    result = f"<|ref|>huge<|/ref|><|det|>[{overflow_box}, [250, 125, 500, 750]]<|/det|>"

    detections = Detections.from_vlm(
        vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=(1998, 1998)
    )

    np.testing.assert_allclose(detections.xyxy, [[500.0, 250.0, 1000.0, 1500.0]])
    np.testing.assert_array_equal(detections.class_id, [0])
    np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["huge"])
    assert list(recwarn) == []


def test_from_deepseek_vl_2_all_boxes_overflow_returns_empty_detections() -> None:
    """When every DeepSeek box overflows scaling, return empty integer-id result."""
    result = "<|ref|>huge<|/ref|><|det|>[[0, 0, 5e38, 5e38]]<|/det|>"

    detections = Detections.from_vlm(
        vlm=VLM.DEEPSEEK_VL_2, result=result, resolution_wh=(999, 999)
    )

    assert len(detections) == 0
    assert detections.xyxy.shape == (0, 4)
    assert detections.class_id is not None
    assert detections.class_id.dtype == int


def test_from_vlm_unsupported_future_enum_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown VLM members should raise instead of returning empty detections."""

    class FakeVLM:
        PALIGEMMA = object()
        FLORENCE_2 = object()
        QWEN_2_5_VL = object()
        QWEN_3_VL = object()
        DEEPSEEK_VL_2 = object()
        GOOGLE_GEMINI_2_0 = object()
        GOOGLE_GEMINI_2_5 = object()
        GOOGLE_GEMINI_3_5 = object()
        GOOGLE_GEMINI_3_6 = object()
        GOOGLE_GEMINI_3_7 = object()
        MOONDREAM = object()
        KOSMOS_2 = object()
        FUTURE = object()

    monkeypatch.setattr(detection_core, "VLM", FakeVLM)
    monkeypatch.setattr(
        detection_core,
        "_validate_vlm_parameters",
        lambda vlm, result, kwargs: vlm,
    )

    with pytest.raises(ValueError, match="Unsupported VLM value"):
        Detections.from_vlm(vlm=FakeVLM.FUTURE, result="ignored")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("parser", "result"),
    [
        pytest.param(
            from_google_gemini_2_0, "[1, 2, 3]", id="gemini_2_0_non_dict_items"
        ),
        pytest.param(from_google_gemini_2_0, "42", id="gemini_2_0_non_list"),
        pytest.param(
            from_google_gemini_2_5, "[1, 2, 3]", id="gemini_2_5_non_dict_items"
        ),
        pytest.param(from_google_gemini_2_5, "42", id="gemini_2_5_non_list"),
        pytest.param(
            from_google_gemini_3_5, "[1, 2, 3]", id="gemini_3_5_non_dict_items"
        ),
        pytest.param(from_google_gemini_3_5, "42", id="gemini_3_5_non_list"),
        pytest.param(from_qwen_2_5_vl, "[1, 2, 3]", id="qwen_2_5_non_dict_items"),
        pytest.param(from_qwen_2_5_vl, "42", id="qwen_2_5_non_list"),
        pytest.param(from_google_gemini_3_6, "{}", id="gemini_3_6_boxes_key_absent"),
        pytest.param(
            from_google_gemini_3_6, '{"boxes":"x"}', id="gemini_3_6_boxes_not_list"
        ),
        pytest.param(
            from_google_gemini_3_6, '{"boxes":[]}', id="gemini_3_6_boxes_empty"
        ),
        pytest.param(
            from_google_gemini_3_6,
            '{"boxes":[{"box_2d":[100,100,200,200]}]}',
            id="gemini_3_6_item_missing_label",
        ),
        pytest.param(
            from_google_gemini_3_6,
            '{"boxes":[{"label":"cat"}]}',
            id="gemini_3_6_item_missing_box_2d",
        ),
        pytest.param(from_google_gemini_3_7, "{}", id="gemini_3_7_boxes_key_absent"),
        pytest.param(
            from_google_gemini_3_7, '{"boxes":"x"}', id="gemini_3_7_boxes_not_list"
        ),
        pytest.param(
            from_google_gemini_3_7, '{"boxes":[]}', id="gemini_3_7_boxes_empty"
        ),
        pytest.param(
            from_google_gemini_3_7,
            '{"boxes":[{"box_2d":[100,100,200,200]}]}',
            id="gemini_3_7_item_missing_label",
        ),
        pytest.param(
            from_google_gemini_3_7,
            '{"boxes":[{"label":"cat"}]}',
            id="gemini_3_7_item_missing_box_2d",
        ),
    ],
)
def test_vlm_parsers_degrade_on_malformed_json(
    parser: Callable[..., tuple[np.ndarray, ...]], result: str
) -> None:
    """Valid JSON of the wrong shape should yield empty results, not raise."""
    kwargs: dict[str, Any] = {"resolution_wh": (640, 480)}
    if parser is from_qwen_2_5_vl:
        kwargs["input_wh"] = (640, 480)

    xyxy = parser(result=result, **kwargs)[0]

    assert xyxy.shape == (0, 4)


class TestFromVlmCornerOrdering:
    """Tests that `from_vlm` returns boxes obeying the `xyxy` corner ordering."""

    @pytest.mark.parametrize(
        ("vlm", "result", "kwargs"),
        [
            pytest.param(
                VLM.GOOGLE_GEMINI_2_0,
                '[{"box_2d": [400, 300, 100, 200], "label": "cat"}]',
                {},
                id="gemini-2.0",
            ),
            pytest.param(
                VLM.GOOGLE_GEMINI_2_5,
                '[{"box_2d": [400, 300, 100, 200], "label": "cat"}]',
                {},
                id="gemini-2.5",
            ),
            pytest.param(
                VLM.GOOGLE_GEMINI_3_5,
                '[{"box_2d": [400, 300, 100, 200], "label": "cat"}]',
                {},
                id="gemini-3.5",
            ),
            pytest.param(
                VLM.QWEN_2_5_VL,
                '[{"bbox_2d": [300, 400, 200, 100], "label": "cat"}]',
                {"input_wh": (1000, 800)},
                id="qwen-2.5-vl",
            ),
            pytest.param(
                VLM.QWEN_3_VL,
                '```json\n[{"bbox_2d": [300, 400, 200, 100], "label": "cat"}]\n```',
                {},
                id="qwen-3-vl",
            ),
            pytest.param(
                VLM.FLORENCE_2,
                {"<OD>": {"bboxes": [[300.0, 400.0, 200.0, 100.0]], "labels": ["cat"]}},
                {},
                id="florence-2",
            ),
            pytest.param(
                VLM.PALIGEMMA,
                "<loc0400><loc0300><loc0100><loc0200> cat",
                {"classes": ["cat"]},
                id="paligemma",
            ),
            pytest.param(
                VLM.MOONDREAM,
                {"objects": [{"x_min": 0.4, "y_min": 0.5, "x_max": 0.1, "y_max": 0.2}]},
                {},
                id="moondream",
            ),
            pytest.param(
                VLM.DEEPSEEK_VL_2,
                "<|ref|>cat<|/ref|><|det|>[[900, 800, 100, 200]]<|/det|>",
                {},
                id="deepseek-vl-2",
            ),
        ],
    )
    def test_transposed_model_corners_are_ordered(
        self, vlm: VLM, result: str | dict[str, Any], kwargs: dict[str, Any]
    ) -> None:
        """A model that emits a corner pair backwards still yields a valid box."""
        detections = Detections.from_vlm(
            vlm, result, resolution_wh=(1000, 800), **kwargs
        )

        assert np.all(detections.xyxy[:, 0] <= detections.xyxy[:, 2])
        assert np.all(detections.xyxy[:, 1] <= detections.xyxy[:, 3])

    @pytest.mark.parametrize(
        "vlm",
        [
            pytest.param(VLM.GOOGLE_GEMINI_2_5, id="gemini-2.5"),
            pytest.param(VLM.GOOGLE_GEMINI_3_5, id="gemini-3.5"),
        ],
    )
    def test_transposed_gemini_masks_stay_inside_ordered_boxes(self, vlm: VLM) -> None:
        """Place Gemini masks after normalizing reversed box corners."""
        result = (
            '[{"box_2d": [400, 300, 100, 200], '
            '"mask": "data:image/png;base64,'
            "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAAAAACoWZBhAAAAEUlEQVR4nGP8zwADTHAWzZgA"
            'cU0BE/ldZcMAAAAASUVORK5CYII=", "label": "cat"}]'
        )

        detections = Detections.from_vlm(vlm, result, resolution_wh=(1000, 800))

        assert isinstance(detections.mask, np.ndarray)
        np.testing.assert_array_equal(
            detections.xyxy, np.array([[200, 80, 300, 320]], dtype=np.float64)
        )
        assert detections.mask.shape == (1, 800, 1000)
        assert detections.mask[0, 80:320, 200:300].all()
        assert detections.mask.sum() == 24_000

    def test_transposed_box_keeps_its_region(self) -> None:
        """Ordering the corners must not move the region the box describes."""
        transposed = Detections.from_vlm(
            VLM.GOOGLE_GEMINI_2_5,
            '[{"box_2d": [400, 300, 100, 200], "label": "cat"}]',
            resolution_wh=(1000, 800),
        )
        upright = Detections.from_vlm(
            VLM.GOOGLE_GEMINI_2_5,
            '[{"box_2d": [100, 200, 400, 300], "label": "cat"}]',
            resolution_wh=(1000, 800),
        )
        assert np.array_equal(transposed.xyxy, upright.xyxy)

    def test_ordered_model_corners_are_unchanged(self) -> None:
        """A correctly ordered box must pass through untouched, dtype included."""
        detections = Detections.from_vlm(
            VLM.FLORENCE_2,
            {"<OD>": {"bboxes": [[10.0, 20.0, 30.0, 40.0]], "labels": ["cat"]}},
            resolution_wh=(1000, 800),
        )
        assert np.array_equal(detections.xyxy, np.array([[10.0, 20.0, 30.0, 40.0]]))
        assert detections.xyxy.dtype == np.float32


class TestFromKosmos2:
    """`Detections.from_vlm(VLM.KOSMOS_2, ...)` over grounded caption results."""

    @pytest.mark.parametrize(
        ("result", "resolution_wh", "expected_xyxy", "expected_class_name"),
        [
            pytest.param(
                ("", []),
                (1000, 1000),
                np.empty((0, 4)),
                np.array([], dtype=object),
                id="empty-result",
            ),
            pytest.param(
                ("An image of a cat and a dog.", []),
                (1000, 1000),
                np.empty((0, 4)),
                np.array([], dtype=object),
                id="caption-without-entities",
            ),
            pytest.param(
                ("An image of a cat.", [("a cat", (12, 17), [(0.2, 0.3, 0.6, 0.7)])]),
                (1000, 1000),
                np.array([[200.0, 300.0, 600.0, 700.0]]),
                np.array(["a cat"]),
                id="single-entity",
            ),
            pytest.param(
                (
                    "An image of a cat and a dog.",
                    [
                        ("a cat", (12, 17), [(0.2, 0.3, 0.6, 0.7)]),
                        ("a dog", (23, 28), [(0.5, 0.6, 0.8, 0.9)]),
                    ],
                ),
                (500, 500),
                np.array([[100.0, 150.0, 300.0, 350.0], [250.0, 300.0, 400.0, 450.0]]),
                np.array(["a cat", "a dog"]),
                id="two-entities-scaled-to-smaller-resolution",
            ),
            # A phrase grounding several regions must not collapse to its first box.
            pytest.param(
                (
                    "Two cats.",
                    [("a cat", (4, 8), [(0.1, 0.1, 0.3, 0.3), (0.5, 0.5, 0.7, 0.7)])],
                ),
                (100, 100),
                np.array([[10.0, 10.0, 30.0, 30.0], [50.0, 50.0, 70.0, 70.0]]),
                np.array(["a cat", "a cat"]),
                id="one-detection-per-box-of-entity",
            ),
            # A box whose corner pairs arrive swapped must come back ordered.
            pytest.param(
                ("A cat.", [("a cat", (0, 5), [(0.6, 0.7, 0.2, 0.3)])]),
                (1000, 1000),
                np.array([[200.0, 300.0, 600.0, 700.0]]),
                np.array(["a cat"]),
                id="transposed-corners-ordered",
            ),
            # Non-tuple/list three-element sequences remain accepted as entities.
            pytest.param(
                (
                    "A cat.",
                    [UserList(["a cat", (0, 5), [(0.25, 0.125, 0.5, 0.75)]])],
                ),
                (800, 400),
                np.array([[200.0, 50.0, 400.0, 300.0]]),
                np.array(["a cat"]),
                id="userlist-entity-sequence",
            ),
        ],
    )
    def test_parses_entities(
        self,
        result: tuple[str, list[Any]],
        resolution_wh: tuple[int, int],
        expected_xyxy: np.ndarray,
        expected_class_name: np.ndarray,
    ) -> None:
        """Each grounded box becomes a detection scaled to the target resolution."""
        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=resolution_wh
        )
        assert np.allclose(detections.xyxy, expected_xyxy)
        np.testing.assert_array_equal(
            detections.data[CLASS_NAME_DATA_FIELD], expected_class_name
        )

    def test_repeated_phrase_shares_one_class_id(self) -> None:
        """Two entities naming the same phrase must map to the same class id."""
        result = (
            "A cat and another cat.",
            [
                ("a cat", (0, 5), [(0.1, 0.1, 0.2, 0.2)]),
                ("a dog", (10, 15), [(0.3, 0.3, 0.4, 0.4)]),
                ("a cat", (20, 25), [(0.5, 0.5, 0.6, 0.6)]),
            ],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=(100, 100)
        )
        np.testing.assert_array_equal(detections.class_id, np.array([0, 1, 0]))

    def test_classes_filter_assigns_index_into_classes(self) -> None:
        """`class_id` must index into `classes`, not into the surviving detections."""
        result = (
            "An image of a cat and a dog.",
            [
                ("a cat", (12, 17), [(0.2, 0.3, 0.6, 0.7)]),
                ("a dog", (23, 28), [(0.5, 0.6, 0.8, 0.9)]),
            ],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2,
            result=result,
            resolution_wh=(1000, 1000),
            classes=["a bird", "a dog"],
        )

        assert np.allclose(detections.xyxy, np.array([[500.0, 600.0, 800.0, 900.0]]))
        np.testing.assert_array_equal(detections.class_id, np.array([1]))
        np.testing.assert_array_equal(
            detections.data[CLASS_NAME_DATA_FIELD], np.array(["a dog"])
        )

    @pytest.mark.parametrize(
        ("result", "classes"),
        [
            pytest.param(("", []), None, id="no-entities"),
            pytest.param(
                ("A cat.", [("a cat", (0, 5), [(0.1, 0.1, 0.2, 0.2)])]),
                ["a dog"],
                id="every-entity-filtered-out",
            ),
        ],
    )
    def test_empty_outcome_keeps_class_id_integer(
        self, result: tuple[str, list[Any]], classes: list[str] | None
    ) -> None:
        """An empty result must not leave `class_id` as a float array."""
        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2,
            result=result,
            resolution_wh=(100, 100),
            classes=classes,
        )
        assert len(detections) == 0
        assert detections.class_id is not None
        assert detections.class_id.dtype == int

    @pytest.mark.parametrize(
        ("result", "kwargs", "exception"),
        [
            pytest.param(
                "not a tuple",
                {"resolution_wh": (100, 100)},
                pytest.raises(ValueError, match="Invalid VLM result type"),
                id="result-is-not-tuple",
            ),
            pytest.param(
                ("caption", [], "extra"),
                {"resolution_wh": (100, 100)},
                pytest.raises(ValueError, match="caption, entities"),
                id="result-is-not-pair",
            ),
            pytest.param(
                ("A cat.", [("a cat", (0, 5), [(0.1, 0.1, 0.2, 0.2)])]),
                {"resolution_wh": (0, 100)},
                pytest.raises(ValueError, match="must be positive"),
                id="non-positive-resolution",
            ),
            pytest.param(
                ("A cat.", [("a cat", (0, 5), [(0.1, 0.1, 0.2, 0.2)])]),
                {},
                pytest.raises(ValueError, match="Missing required argument"),
                id="missing-resolution",
            ),
        ],
    )
    def test_invalid_input_raises(
        self, result: Any, kwargs: dict[str, Any], exception: Any
    ) -> None:
        """Malformed results and resolutions must fail loudly, not silently."""
        with exception:
            Detections.from_vlm(vlm=VLM.KOSMOS_2, result=result, **kwargs)

    @pytest.mark.parametrize(
        "bad_box",
        [
            None,
            pytest.param((0.1, 0.2, 0.3), id="three-coordinates"),
            pytest.param((0.1, 0.2, 0.3, 0.4, 0.5), id="five-coordinates"),
            pytest.param((0.1, 0.2, "bad", 0.4), id="non-numeric"),
            pytest.param([[0.1, 0.2, 0.3, 0.4]], id="nested-coordinates"),
            pytest.param((0.1, 0.2, float("nan"), 0.4), id="nan"),
            pytest.param((0.1, 0.2, float("inf"), 0.4), id="infinite"),
            pytest.param((0, 0, 10**400, 1), id="float64-conversion-overflow"),
        ],
    )
    def test_skips_malformed_and_non_finite_boxes_keeping_valid_sibling(
        self, bad_box: Any
    ) -> None:
        """A malformed Kosmos-2 box does not discard or alter its valid sibling."""
        result = (
            "An image of objects.",
            [
                ("bad", (0, 3), [bad_box]),
                ("a cat", (4, 9), [(0.25, 0.125, 0.5, 0.75)]),
            ],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=(800, 400)
        )

        np.testing.assert_allclose(detections.xyxy, [[200.0, 50.0, 400.0, 300.0]])
        np.testing.assert_array_equal(detections.class_id, [0])
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["a cat"])

    @pytest.mark.parametrize(
        "bad_entity",
        [
            None,
            pytest.param("abc", id="str-entity"),
            pytest.param(("only-two", (0, 8)), id="wrong-entity-arity"),
            pytest.param((123, (0, 3), [(0.1, 0.1, 0.2, 0.2)]), id="non-str-phrase"),
            pytest.param(("bad", (0, 3), None), id="null-boxes"),
            pytest.param(("bad", (0, 3), np.array(0.5)), id="zero-dim-array-boxes"),
        ],
    )
    def test_skips_malformed_entity_entries_keeping_valid_sibling(
        self, bad_entity: Any
    ) -> None:
        """A malformed entity tuple is skipped while preserving valid detections."""
        result = (
            "An image of a cat.",
            [bad_entity, ("a cat", (0, 5), [(0.25, 0.125, 0.5, 0.75)])],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=(800, 400)
        )

        np.testing.assert_allclose(detections.xyxy, [[200.0, 50.0, 400.0, 300.0]])
        np.testing.assert_array_equal(detections.class_id, [0])
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["a cat"])

    def test_keeps_boxes_that_stay_finite_after_scaling(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        """Boxes that overflow during scaling are dropped without warning."""
        result = (
            "Two objects.",
            [
                ("huge", (0, 4), [(0.0, 0.0, 1e308, 1e308)]),
                ("a cat", (5, 10), [(0.1, 0.2, 0.3, 0.4)]),
            ],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=(1000, 1000)
        )

        np.testing.assert_allclose(detections.xyxy, [[100.0, 200.0, 300.0, 400.0]])
        np.testing.assert_array_equal(detections.class_id, [0])
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["a cat"])
        assert list(recwarn) == []

    def test_all_boxes_overflow_returns_empty_detections(self) -> None:
        """When every Kosmos-2 box overflows scaling, return empty integer-id result."""
        result = (
            "Huge box.",
            [("huge", (0, 4), [(0.0, 0.0, 1e308, 1e308)])],
        )

        detections = Detections.from_vlm(
            vlm=VLM.KOSMOS_2, result=result, resolution_wh=(1000, 1000)
        )

        assert len(detections) == 0
        assert detections.xyxy.shape == (0, 4)
        assert detections.class_id is not None
        assert detections.class_id.dtype == int


class TestPaliGemmaPunctuatedLabels:
    """Open-vocabulary labels retain punctuation during detection parsing."""

    @pytest.mark.parametrize(
        "label", ["person (left)", "cat/dog", "person's hand", "v2.0"]
    )
    def test_preserves_class_filter_matches(self, label: str) -> None:
        """A punctuated label remains intact and matches its requested class."""
        response = (
            f"<loc0000><loc0000><loc0512><loc0512> {label}; "
            "<loc0000><loc0000><loc0256><loc0256> other"
        )

        boxes, class_ids, names = from_paligemma(response, (100, 100), [label])
        np.testing.assert_array_equal(boxes, [[0, 0, 50, 50]])
        np.testing.assert_array_equal(class_ids, [0])
        np.testing.assert_array_equal(names, [label])

    def test_keeps_multiple_unfiltered_labels_and_token_boundary(self) -> None:
        """Punctuation is preserved across detection and end-of-sequence boundaries."""
        response = (
            "<loc0000><loc0000><loc0512><loc0512> cat/dog; "
            "<loc0000><loc0000><loc0256><loc0256> person (left)</s>"
        )

        boxes, class_ids, names = from_paligemma(response, (100, 100))
        np.testing.assert_array_equal(boxes, [[0, 0, 50, 50], [0, 0, 25, 25]])
        assert class_ids is None
        np.testing.assert_array_equal(names, ["cat/dog", "person (left)"])


class TestPaliGemmaScalingOverflow:
    """Drop overflowing PaliGemma boxes without a NumPy scaling warning."""

    def test_keeps_valid_sibling_when_box_overflows(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        """An overflowing `<locXXXX>` box is skipped while keeping its valid sibling."""
        response = (
            "<loc0256><loc0000><loc0768><loc9999> dog; "
            "<loc0128><loc0256><loc0512><loc0768> cat"
        )

        boxes, class_ids, names = from_paligemma(response, (10**308, 1024))

        np.testing.assert_allclose(boxes, [[2.5e307, 128.0, 7.5e307, 512.0]])
        assert class_ids is None
        np.testing.assert_array_equal(names, ["cat"])
        assert list(recwarn) == []

    def test_returns_empty_when_all_boxes_overflow(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        """When every box overflows scaling, return empty `(0, 4)` and `int` ids."""
        response = "<loc9999><loc9999><loc9999><loc9999> dog"

        boxes, class_ids, names = from_paligemma(
            response, (10**308, 10**308), classes=["dog"]
        )

        assert boxes.shape == (0, 4)
        assert class_ids is not None
        assert class_ids.shape == (0,)
        assert class_ids.dtype == int
        assert names.shape == (0,)
        assert list(recwarn) == []

    def test_accepts_int_subclass_without_float(self) -> None:
        """`int` subclasses blocking `__float__` still scale PaliGemma boxes."""

        class _FloatlessInt(int):
            def __float__(self) -> float:
                raise TypeError("float conversion is not supported")

        response = "<loc0000><loc0000><loc0512><loc0512> cat"

        boxes, class_ids, names = from_paligemma(
            response, (_FloatlessInt(1024), _FloatlessInt(1024))
        )

        np.testing.assert_array_equal(boxes, [[0.0, 0.0, 512.0, 512.0]])
        assert class_ids is None
        np.testing.assert_array_equal(names, ["cat"])
