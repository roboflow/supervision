import re
import warnings
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from supervision.annotators.utils import (
    ColorLookup,
    Trace,
    _resolve_annotator_color,
    _resolve_color_idx,
    _resolve_detection_color,
    _resolve_detection_color_idx,
    get_labels_text,
    hex_to_rgba,
    is_valid_hex,
    resolve_text_background_xyxy,
    rgba_to_hex,
    snap_boxes,
    wrap_text,
)
from supervision.detection.core import Detections
from supervision.draw.color import Color, ColorPalette
from supervision.geometry.core import Position
from tests.helpers import _create_detections


@pytest.mark.parametrize(
    ("detections", "detection_idx", "color_lookup", "expected_result", "exception"),
    [
        (
            _create_detections(
                xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]],
                class_id=[5, 3],
                tracker_id=[2, 6],
            ),
            0,
            ColorLookup.INDEX,
            0,
            DoesNotRaise(),
        ),  # multiple detections; index lookup
        (
            _create_detections(
                xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]],
                class_id=[5, 3],
                tracker_id=[2, 6],
            ),
            0,
            ColorLookup.CLASS,
            5,
            DoesNotRaise(),
        ),  # multiple detections; class lookup
        (
            _create_detections(
                xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]],
                class_id=[5, 3],
                tracker_id=[2, 6],
            ),
            0,
            ColorLookup.TRACK,
            2,
            DoesNotRaise(),
        ),  # multiple detections; track lookup
        (
            Detections.empty(),
            0,
            ColorLookup.INDEX,
            None,
            pytest.raises(ValueError, match="out of bounds for detections of length 0"),
        ),  # no detections; index lookup; out of bounds
        (
            _create_detections(
                xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]],
                class_id=[5, 3],
                tracker_id=[2, 6],
            ),
            2,
            ColorLookup.INDEX,
            None,
            pytest.raises(ValueError, match="Detection index 2"),
        ),  # multiple detections; index lookup; out of bounds
        (
            _create_detections(xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]]),
            0,
            ColorLookup.CLASS,
            None,
            pytest.raises(
                ValueError,
                match="^"
                + re.escape(
                    "Could not resolve color by class because "
                    "Detections do not have class_id. If using an annotator, "
                    "try setting color_lookup to sv.ColorLookup.INDEX or "
                    "sv.ColorLookup.TRACK."
                )
                + "$",
            ),
        ),  # multiple detections; class lookup; no class_id
        (
            _create_detections(xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]]),
            0,
            ColorLookup.TRACK,
            None,
            pytest.raises(ValueError, match="resolve color by track"),
        ),  # multiple detections; class lookup; no track_id
        (
            _create_detections(xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]]),
            0,
            np.array([1, 0]),
            1,
            DoesNotRaise(),
        ),  # multiple detections; custom lookup; correct length
        (
            _create_detections(xyxy=[[10, 10, 20, 20], [20, 20, 30, 30]]),
            0,
            np.array([1]),
            None,
            pytest.raises(ValueError, match="Length of color lookup 1"),
        ),  # multiple detections; custom lookup; wrong length
    ],
)
def test_resolve_color_idx(
    detections: Detections,
    detection_idx: int,
    color_lookup: ColorLookup | np.ndarray,
    expected_result: int | None,
    exception: AbstractContextManager[object],
) -> None:
    """Detection resolver maps each lookup to its palette index or raises."""
    with exception:
        result = _resolve_detection_color_idx(
            detections=detections,
            detection_idx=detection_idx,
            color_lookup=color_lookup,
        )
        assert result == expected_result


_CLASS_IDS = np.array([5, 3, 7])
_TRACKER_IDS = np.array([2, 6, 4])


_DEFAULT_FIELDS: dict[str, object] = {
    "count": 3,
    "class_id": _CLASS_IDS,
    "tracker_id": _TRACKER_IDS,
}


@pytest.mark.parametrize(
    ("instance_idx", "color_lookup", "fields", "expected_result"),
    [
        pytest.param(0, ColorLookup.INDEX, {}, 0, id="index-first"),
        pytest.param(1, ColorLookup.INDEX, {}, 1, id="index-second"),
        pytest.param(0, ColorLookup.CLASS, {}, 5, id="class-first"),
        pytest.param(1, ColorLookup.CLASS, {}, 3, id="class-second"),
        pytest.param(0, ColorLookup.TRACK, {}, 2, id="track-first"),
        pytest.param(1, ColorLookup.TRACK, {}, 6, id="track-second"),
        pytest.param(0, ColorLookup.KEYPOINT, {"keypoint_idx": 4}, 4, id="keypoint"),
    ],
)
def test_resolve_color_idx_from_fields(
    instance_idx: int,
    color_lookup: ColorLookup,
    fields: dict[str, object],
    expected_result: int,
) -> None:
    """Field-level resolver maps each lookup to its palette index.

    Rows override only the fields that differ from `_DEFAULT_FIELDS`.
    """
    result = _resolve_color_idx(
        instance_idx=instance_idx,
        color_lookup=color_lookup,
        **{**_DEFAULT_FIELDS, **fields},  # type: ignore[arg-type]
    )

    assert result == expected_result


@pytest.mark.parametrize(
    ("instance_idx", "color_lookup", "fields", "error_type", "message"),
    [
        pytest.param(
            3,
            ColorLookup.INDEX,
            {},
            ValueError,
            "Instance index 3 is out of bounds for length 3",
            id="out-of-bounds",
        ),
        pytest.param(
            0,
            ColorLookup.CLASS,
            {"class_id": None},
            ValueError,
            "Could not resolve color by class because class_id is not available",
            id="class-no-class-id",
        ),
        pytest.param(
            0,
            ColorLookup.TRACK,
            {"tracker_id": None},
            ValueError,
            "Could not resolve color by track because tracker_id is not available",
            id="track-no-tracker-id",
        ),
        pytest.param(
            0,
            ColorLookup.KEYPOINT,
            {},
            ValueError,
            "ColorLookup.KEYPOINT is only valid for keypoint annotators",
            id="keypoint-no-keypoint-idx",
        ),
    ],
)
def test_resolve_color_idx_from_fields_raises(
    instance_idx: int,
    color_lookup: ColorLookup,
    fields: dict[str, object],
    error_type: type[Exception],
    message: str,
) -> None:
    """Field-level resolver rejects unusable input with a specific message.

    Rows override only the fields that differ from `_DEFAULT_FIELDS`.
    """
    with pytest.raises(error_type, match=message):
        _resolve_color_idx(
            instance_idx=instance_idx,
            color_lookup=color_lookup,
            **{**_DEFAULT_FIELDS, **fields},  # type: ignore[arg-type]
        )


def test_resolve_color_accepts_negative_class_id() -> None:
    """Negative class ids map deterministically instead of aborting annotation."""
    detections = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[-1])
    palette = ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])

    result = _resolve_detection_color(
        color=palette,
        detections=detections,
        detection_idx=0,
        color_lookup=ColorLookup.CLASS,
    )

    assert result == Color.from_hex("#0000ff")


def test_resolve_color_accepts_palette_from_src_namespace() -> None:
    """Palette instances imported through src.supervision still resolve by index."""
    SrcColorPalette = import_module("src.supervision.draw.color").ColorPalette

    detections = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])

    result = _resolve_detection_color(
        color=SrcColorPalette.DEFAULT,
        detections=detections,
        detection_idx=0,
        color_lookup=ColorLookup.CLASS,
    )

    assert result.as_bgr() == (251, 81, 163)


def test_detection_annotator_color_rejects_keypoint_lookup() -> None:
    """Detection annotators reject the keypoint-only lookup and list valid ones."""
    detections = _create_detections(xyxy=[[0, 0, 10, 10]], class_id=[0])
    expected_message = (
        "ColorLookup.KEYPOINT is only valid for keypoint annotators; "
        "supported lookups for detection annotators: INDEX, CLASS, TRACK."
    )

    with pytest.raises(ValueError, match=f"^{re.escape(expected_message)}$"):
        _resolve_annotator_color(
            color=Color.RED,
            detections=detections,
            detection_idx=0,
            color_lookup=ColorLookup.CLASS,
            custom_color_lookup=ColorLookup.KEYPOINT,
        )


@pytest.mark.parametrize(
    ("text", "max_line_length", "expected_result", "exception"),
    [
        (None, None, [""], DoesNotRaise()),  # text is None
        ("", None, [""], DoesNotRaise()),  # empty string
        ("   \t  ", 3, [""], DoesNotRaise()),  # whitespace-only (spaces + tab)
        (12345, None, ["12345"], DoesNotRaise()),  # plain integer
        (-6789, None, ["-6789"], DoesNotRaise()),  # negative integer
        (np.int64(1000), None, ["1000"], DoesNotRaise()),  # NumPy int64
        pytest.param(0, None, ["0"], DoesNotRaise(), id="integer-zero"),
        pytest.param(0, 10, ["0"], DoesNotRaise(), id="integer-zero-wrapped"),
        pytest.param(np.int64(0), None, ["0"], DoesNotRaise(), id="numpy-int-zero"),
        pytest.param(0.0, None, ["0.0"], DoesNotRaise(), id="float-zero"),
        pytest.param(False, None, ["False"], DoesNotRaise(), id="boolean-false"),
        ([1, 2, 3], None, ["[1, 2, 3]"], DoesNotRaise()),  # list to string
        (
            "When you play the game of thrones, you win or you die.\nFear cuts deeper than swords.\nA mind needs books as a sword needs a whetstone.",  # noqa: E501
            None,
            [
                "When you play the game of thrones, you win or you die.",
                "Fear cuts deeper than swords.",
                "A mind needs books as a sword needs a whetstone.",
            ],
            DoesNotRaise(),
        ),  # Game-of-Thrones quotes, multiline
        ("\n", None, [""], DoesNotRaise()),  # single newline
        (
            "valarmorghulisvalardoharis",
            6,
            ["valarm", "orghul", "isvala", "rdohar", "is"],
            DoesNotRaise(),
        ),  # long Valyrian phrase, wrapped
        (
            "Winter is coming\nFire and blood",
            10,
            [
                "Winter is",
                "coming",
                "Fire and",
                "blood",
            ],
            DoesNotRaise(),
        ),  # mix of short/long with newline
        (
            "What is dead may never die",
            0,
            None,
            pytest.raises(ValueError, match="max_line_length must be"),
        ),  # width 0 - invalid
        (
            "A Lannister always pays his debts",
            -1,
            None,
            pytest.raises(ValueError, match="positive integer"),
        ),  # width -1 - invalid
        (None, 10, [""], DoesNotRaise()),  # text None, width set
        pytest.param(
            "abc\n", 80, ["abc"], DoesNotRaise(), id="trailing-newline-wrapped"
        ),
        pytest.param(
            "line1\n\nline3\n",
            80,
            ["line1", "", "line3"],
            DoesNotRaise(),
            id="blank-middle-line-trailing-newline-wrapped",
        ),
        pytest.param("\n", 80, [""], DoesNotRaise(), id="single-newline-wrapped"),
        pytest.param(
            "a\rb", 80, ["a", "b"], DoesNotRaise(), id="carriage-return-wrapped"
        ),
    ],
)
def test_wrap_text(
    text: object,
    max_line_length: int | None,
    expected_result: list[str],
    exception: AbstractContextManager[object],
) -> None:
    with exception:
        result = wrap_text(text=text, max_line_length=max_line_length)
        assert result == expected_result


def test_resolve_text_background_xyxy_rejects_unknown_position() -> None:
    """Unsupported positions must raise instead of returning an implicit None."""
    with pytest.raises(ValueError, match="Unsupported position"):
        resolve_text_background_xyxy(
            center_coordinates=(10, 10),
            text_wh=(20, 10),
            position=cast(Position, "invalid"),
        )


def test_trace_put_requires_tracker_id_before_mutation() -> None:
    """Trace.put must not mutate internal history before validating tracker ids."""
    trace = Trace()
    detections = _create_detections(xyxy=[[0, 0, 1, 1]], class_id=[0])

    before_frame_id = trace.current_frame_id
    before_history = trace.frame_id.copy()
    before_xy = trace.xy.copy()
    before_tracker_id = trace.tracker_id.copy()

    with pytest.raises(ValueError, match="tracker_id"):
        trace.put(detections)

    assert trace.current_frame_id == before_frame_id
    assert np.array_equal(trace.frame_id, before_history)
    assert np.array_equal(trace.xy, before_xy)
    assert np.array_equal(trace.tracker_id, before_tracker_id)


@pytest.mark.parametrize(
    ("hex_color", "expected_rgba"),
    [
        ("#FF00FF", (255, 0, 255, 255)),
        ("FF00FF", (255, 0, 255, 255)),
        ("#FF00FF80", (255, 0, 255, 128)),
        ("00FF0080", (0, 255, 0, 128)),
        ("  #ff00ff80  ", (255, 0, 255, 128)),
        ("abcdef", (171, 205, 239, 255)),
        pytest.param("#F0F", (255, 0, 255, 255), id="shorthand-rgb-prefixed"),
        pytest.param("f0f", (255, 0, 255, 255), id="shorthand-rgb-no-prefix"),
        pytest.param("#F0F8", (255, 0, 255, 136), id="shorthand-rgba-prefixed"),
        pytest.param("  #fff  ", (255, 255, 255, 255), id="shorthand-rgb-whitespace"),
    ],
)
def test_hex_to_rgba_valid(
    hex_color: str, expected_rgba: tuple[int, int, int, int]
) -> None:
    assert hex_to_rgba(hex_color) == expected_rgba


@pytest.mark.parametrize(
    "hex_color",
    [
        pytest.param("#FF00F", id="five-digits"),
        pytest.param("#GGHHII", id="non-hex-digits"),
        pytest.param("#FF", id="two-digits"),
        pytest.param("#GGG", id="short-form-non-hex-digits"),
        pytest.param("##FFF", id="short-form-multiple-prefixes"),
        pytest.param("1234567", id="seven-digits"),
        pytest.param("##000000", id="multiple-prefixes"),
        pytest.param("#-10000", id="signed-channel"),
        pytest.param("#+1+1+1", id="plus-signs"),
        pytest.param("# 1 1 1", id="embedded-spaces"),
    ],
)
def test_hex_to_rgba_invalid(hex_color: str) -> None:
    """Invalid formats raise instead of being normalized into valid colors."""
    with pytest.raises(ValueError, match="Invalid hex"):
        hex_to_rgba(hex_color)


@pytest.mark.parametrize("helper", [hex_to_rgba, is_valid_hex])
def test_hex_helpers_raise_attribute_error_for_non_string(helper: Any) -> None:
    """A non-string value fails with the `AttributeError` that 0.34.1 raised."""
    with pytest.raises(AttributeError):
        helper(None)


@pytest.mark.parametrize(
    ("rgba", "expected_hex"),
    [
        ((0, 0, 0, 0), "#00000000"),
        ((255, 0, 255, 255), "#FF00FFFF"),
        ((0, 255, 0, 128), "#00FF0080"),
        ((255, 255, 255, 255), "#FFFFFFFF"),
    ],
)
def test_rgba_to_hex(rgba: tuple[int, int, int, int], expected_hex: str) -> None:
    assert rgba_to_hex(rgba) == expected_hex


@pytest.mark.parametrize(
    "rgba",
    [
        (255, 0, 0),
        (256, 0, 0, 255),
        (-1, 0, 0, 255),
        (255, 0, 0, -1),
    ],
)
def test_rgba_to_hex_invalid(rgba: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="RGBA must be a 4-tuple"):
        rgba_to_hex(rgba)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("hex_color", "expected_result"),
    [
        ("#FF00FF", True),
        ("ff00ff", True),
        ("00FF0080", True),
        (" 00ff0080 ", True),
        ("#XYZ123", False),
        ("FF00F", False),
        ("#FFF", False),
        ("#1234567", False),
    ],
)
def test_is_valid_hex(hex_color: str, expected_result: bool) -> None:
    assert is_valid_hex(hex_color) is expected_result


class TestGetLabelsText:
    """Tests for the get_labels_text helper."""

    def test_returns_custom_labels_when_provided(self) -> None:
        """Custom labels are returned as-is without inspecting detections."""
        detections = _create_detections(xyxy=[[0, 0, 1, 1]], class_id=[0])
        custom = ["cat"]
        assert get_labels_text(detections, custom) is custom

    @pytest.mark.parametrize(
        ("detections", "expected"),
        [
            pytest.param(
                _create_detections(
                    xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
                    class_id=[0, 1],
                    data={"class_name": np.array(["cat", "dog"])},
                ),
                ["cat", "dog"],
                id="class-name-data-field",
            ),
            # str() coercion is load-bearing when class_name holds a non-str dtype.
            pytest.param(
                _create_detections(
                    xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
                    class_id=[0, 1],
                    data={"class_name": np.array([1, 2])},
                ),
                ["1", "2"],
                id="class-name-non-str-dtype",
            ),
            # No class_name data: class_id strings.
            pytest.param(
                _create_detections(xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]], class_id=[5, 3]),
                ["5", "3"],
                id="class-id-fallback",
            ),
            pytest.param(
                _create_detections(xyxy=[[0, 0, 1, 1]], class_id=[7]),
                ["7"],
                id="class-id-fallback-single-detection",
            ),
            # No class_id either: detection indices.
            pytest.param(
                _create_detections(xyxy=[[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]]),
                ["0", "1", "2"],
                id="index-fallback",
            ),
            pytest.param(
                _create_detections(xyxy=[[0, 0, 1, 1]]),
                ["0"],
                id="index-fallback-single-detection",
            ),
        ],
    )
    def test_derives_labels_from_detections(
        self, detections: Detections, expected: list[str]
    ) -> None:
        """Without custom labels: class_name data, then class_id, then index."""
        assert get_labels_text(detections, None) == expected

    def test_custom_labels_take_precedence_over_class_name(self) -> None:
        """Custom labels win over the class_name branch specifically."""
        detections = _create_detections(
            xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
            class_id=[0, 1],
            data={"class_name": np.array(["cat", "dog"])},
        )
        custom = ["a", "b"]
        assert get_labels_text(detections, custom) is custom

    def test_empty_detections(self) -> None:
        """Empty detections produce an empty label list, via the class_id branch."""
        detections = Detections.empty()
        assert detections.class_id is not None
        assert get_labels_text(detections, None) == []

    def test_raises_on_class_name_length_mismatch(self) -> None:
        """A class_name array shorter than detections raises instead of truncating."""
        detections = _create_detections(
            xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
            class_id=[0, 1],
            data={"class_name": np.array(["cat", "dog"])},
        )
        detections.data["class_name"] = np.array(["cat"])  # bypass alignment checks

        with pytest.raises(ValueError, match="class_name"):
            get_labels_text(detections, None)

    def test_raises_on_class_id_length_mismatch(self) -> None:
        """A class_id array shorter than detections raises instead of truncating."""
        detections = _create_detections(
            xyxy=[[0, 0, 1, 1], [1, 1, 2, 2]],
            class_id=[0, 1],
        )
        detections.class_id = np.array([0])  # bypass alignment checks

        with pytest.raises(ValueError, match="class_id"):
            get_labels_text(detections, None)


class TestTraceEmptyFrames:
    """Tests for Trace.put on frames that contain no detections."""

    def test_empty_detections_without_tracker_id_are_accepted(self) -> None:
        """A frame that detected nothing has no tracker ids to require."""
        trace = Trace()

        trace.put(Detections.empty())

        assert len(trace.xy) == 0
        assert len(trace.tracker_id) == 0

    def test_empty_detections_advance_frame_counter(self) -> None:
        """An empty frame is still an elapsed frame for the max_size window."""
        trace = Trace()

        trace.put(Detections.empty())

        assert trace.current_frame_id == 1

    def test_track_reappearing_after_long_gap_drops_its_stale_trail(self) -> None:
        """A history that fills max_size is pruned by elapsed frames on reappearance."""
        trace = Trace(max_size=3)
        for x in (10, 20, 30):
            trace.put(
                _create_detections(
                    xyxy=[[x, 0, x + 5, 5]], class_id=[0], tracker_id=[1]
                )
            )
        for _ in range(5):
            trace.put(Detections.empty())

        trace.put(
            _create_detections(xyxy=[[90, 0, 95, 5]], class_id=[0], tracker_id=[1])
        )

        assert np.array_equal(trace.get(tracker_id=1), np.array([[92.5, 2.5]]))

    def test_track_reappearing_with_under_filled_history_keeps_its_trail(
        self,
    ) -> None:
        """Below max_size stored frames the prune gate stays shut on reappearance."""
        trace = Trace(max_size=5)
        for x in (10, 20):
            trace.put(
                _create_detections(
                    xyxy=[[x, 0, x + 5, 5]], class_id=[0], tracker_id=[1]
                )
            )
        for _ in range(20):
            trace.put(Detections.empty())

        trace.put(
            _create_detections(xyxy=[[90, 0, 95, 5]], class_id=[0], tracker_id=[1])
        )

        assert np.array_equal(
            trace.get(tracker_id=1),
            np.array([[12.5, 2.5], [22.5, 2.5], [92.5, 2.5]]),
        )

    def test_center_of_mass_anchor_accepts_empty_first_frame(self) -> None:
        """An empty batch never reaches the mask-requiring anchor lookup.

        `Position.CENTER_OF_MASS` normally demands a detection mask, but an empty batch
        is short-circuited before `get_anchors_coordinates` is called, so it must not
        raise even though it carries no mask.
        """
        trace = Trace(anchor=Position.CENTER_OF_MASS)

        trace.put(Detections.empty())

        assert len(trace.xy) == 0
        assert trace.current_frame_id == 1

    def test_center_of_mass_anchor_records_masked_batch_after_empty_frame(
        self,
    ) -> None:
        """A populated, masked frame after an empty one still records an anchor."""
        trace = Trace(anchor=Position.CENTER_OF_MASS)
        trace.put(Detections.empty())
        mask = np.zeros((1, 100, 100), dtype=bool)
        mask[0, 40:60, 30:70] = True
        detections = _create_detections(
            xyxy=[[30, 40, 70, 60]],
            mask=list(mask),
            class_id=[0],
            tracker_id=[1],
        )

        trace.put(detections)

        assert trace.xy.shape == (1, 2)

    def test_center_of_mass_anchor_still_requires_mask_on_populated_batch(
        self,
    ) -> None:
        """A populated, maskless batch still raises for `CENTER_OF_MASS`.

        The empty-batch short-circuit must not swallow the mask requirement for frames
        that actually carry detections.
        """
        trace = Trace(anchor=Position.CENTER_OF_MASS)
        trace.put(Detections.empty())
        detections = _create_detections(
            xyxy=[[30, 40, 70, 60]], class_id=[0], tracker_id=[1]
        )

        with pytest.raises(ValueError, match="without a detection mask"):
            trace.put(detections)


class TestTraceUnusableTrackerIds:
    """Tests for Trace.put handling unusable tracker IDs directly."""

    @pytest.mark.parametrize(
        "tracker_id",
        [
            pytest.param(np.array([None, 7], dtype=object), id="object-none"),
            pytest.param(np.array([np.nan, 7.0]), id="float-nan"),
            pytest.param(np.array([np.inf, 7.0]), id="float-pos-inf"),
            pytest.param(np.array([-np.inf, 7.0]), id="float-neg-inf"),
            pytest.param(
                np.ma.masked_array([1, 7], mask=[True, False]),
                id="masked-array",
            ),
            pytest.param(np.array([1e20, 7.0]), id="float-overflow"),
            pytest.param(
                np.array([2**63, 7], dtype=np.uint64),
                id="uint64-overflow",
            ),
            pytest.param(np.array([1.2, 7.0]), id="fractional-float"),
            pytest.param(np.array([True, 7], dtype=object), id="object-bool"),
            pytest.param(np.array(["2", 7], dtype=object), id="numeric-string"),
        ],
    )
    def test_put_skips_unusable_tracker_ids_without_warnings(
        self, tracker_id: np.ndarray
    ) -> None:
        """Direct Trace.put drops unusable IDs while keeping buffer lengths aligned."""
        trace = Trace()
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [40, 40, 60, 60]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=tracker_id,
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            trace.put(detections)

        assert caught == []
        np.testing.assert_array_equal(trace.tracker_id, [7])
        np.testing.assert_array_equal(trace.frame_id, [0])
        np.testing.assert_array_equal(trace.xy, [[50.0, 50.0]])

    def test_put_keeps_negative_integer_tracker_ids(self) -> None:
        """Direct Trace.put continues to accept negative integer IDs."""
        trace = Trace()
        detections = _create_detections(
            xyxy=[[0, 0, 10, 10], [20, 20, 30, 30]],
            class_id=[0, 0],
            tracker_id=[-3, 7],
        )

        trace.put(detections)

        np.testing.assert_array_equal(trace.tracker_id, [-3, 7])
        np.testing.assert_array_equal(trace.frame_id, [0, 0])

    def test_put_all_unusable_frame_advances_counter_like_empty(self) -> None:
        """A frame with only unusable IDs advances current_frame_id without points."""
        trace = Trace()
        detections = Detections(
            xyxy=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32),
            class_id=np.array([0, 0]),
            tracker_id=np.array([None, np.nan], dtype=object),
        )

        trace.put(detections)

        assert trace.current_frame_id == 1
        assert len(trace.frame_id) == 0
        assert len(trace.xy) == 0
        assert len(trace.tracker_id) == 0


@pytest.mark.parametrize(
    ("xyxy", "expected"),
    [
        pytest.param(
            [-10, 10, 30, 50], [0, 10, 40, 50], id="off-left-edge-shifts-right"
        ),
        pytest.param(
            [310, 200, 350, 250],
            [280, 190, 320, 240],
            id="off-right-and-bottom-edges-shift-in",
        ),
        pytest.param(
            [-20, 10, 350, 50],
            [0, 10, 370, 50],
            id="wider-than-frame-from-outside-keeps-left-edge",
        ),
        pytest.param(
            [10, 10, 400, 50],
            [0, 10, 390, 50],
            id="wider-than-frame-from-inside-keeps-left-edge",
        ),
        pytest.param(
            [10, 10, 40, 300],
            [10, 0, 40, 290],
            id="taller-than-frame-from-inside-keeps-top-edge",
        ),
    ],
)
def test_snap_boxes_snaps_box_into_frame_prioritizing_top_left(
    xyxy: list[float], expected: list[float]
) -> None:
    """A box moves into the frame; one too large for it keeps its top-left."""
    snapped = snap_boxes(np.array([xyxy], dtype=np.float32), (320, 240))

    assert np.array_equal(snapped, np.array([expected], dtype=np.float32))
