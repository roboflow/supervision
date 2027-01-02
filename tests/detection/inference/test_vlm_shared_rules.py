"""Characterize the shared box, class ID, and resolution rules of VLM parsers."""

import json
import sys
from base64 import b64encode
from io import BytesIO
from typing import Any

import numpy as np
import pytest
from PIL import Image

from supervision.config import CLASS_NAME_DATA_FIELD
from supervision.detection.core import Detections
from supervision.detection.inference.vlm import VLM
from supervision.validators import _validate_resolution

#: Qwen models share a fenced list of boxes.
_QWEN_MODELS = (VLM.QWEN_2_5_VL, VLM.QWEN_3_VL)

#: Gemini models with the same finite-box requirement after scaling.
_GEMINI_MODELS = (
    VLM.GOOGLE_GEMINI_2_0,
    VLM.GOOGLE_GEMINI_2_5,
    VLM.GOOGLE_GEMINI_3_5,
    VLM.GOOGLE_GEMINI_3_6,
    VLM.GOOGLE_GEMINI_3_7,
)

#: An integer with one digit more than Python converts from text, where limited.
_OVERSIZED_INTEGER = "9" * (getattr(sys, "get_int_max_str_digits", lambda: 0)() + 1)

#: Models with resolution handling specific to the sample response.
_RESOLUTION_EXCEPTIONS = (VLM.FLORENCE_2, VLM.MOONDREAM)


class _FloatlessInt(int):
    """Integer whose float conversion raises, as an `int` subclass may override."""

    def __float__(self) -> float:
        """Refuse float conversion so validation must not rely on it."""
        raise TypeError("float conversion is not supported")


def _box_response(vlm: VLM, items: list[object]) -> str:
    """Encode box items in the model's format, preserving malformed entries."""
    if vlm in _QWEN_MODELS:
        qwen_items = [
            {
                "bbox_2d" if key == "box_2d" else key: value
                for key, value in item.items()
            }
            if isinstance(item, dict)
            else item
            for item in items
        ]
        return f"```json\n{json.dumps(qwen_items)}\n```"
    if vlm in (VLM.GOOGLE_GEMINI_3_6, VLM.GOOGLE_GEMINI_3_7):
        return json.dumps({"boxes": items})
    return json.dumps(items)


def _labeled_response(vlm: VLM, labels: list[str]) -> str | tuple[str, list[object]]:
    """Build model-native samples with one valid box per label in input order."""
    if vlm == VLM.DEEPSEEK_VL_2:
        return "".join(
            f"<|ref|>{label}<|/ref|><|det|>[[100, 200, 300, 400]]<|/det|>"
            for label in labels
        )
    if vlm == VLM.KOSMOS_2:
        entities: list[object] = [
            (label, (i * 2, i * 2 + 1), [(0.1, 0.2, 0.3, 0.4)])
            for i, label in enumerate(labels)
        ]
        return " ".join(labels), entities
    return _box_response(
        vlm, [{"box_2d": [100, 200, 300, 400], "label": label} for label in labels]
    )


def _resolution_response(
    vlm: VLM,
) -> str | dict[str, object] | tuple[str, list[object]]:
    """Provide one valid detection to exercise each model's resolution handling."""
    if vlm == VLM.PALIGEMMA:
        return "<loc0100><loc0200><loc0300><loc0400> cat"
    if vlm == VLM.FLORENCE_2:
        return {
            "<REFERRING_EXPRESSION_SEGMENTATION>": {
                "polygons": [[[1, 1, 3, 1, 3, 3, 1, 3]]],
                "labels": [""],
            }
        }
    if vlm == VLM.MOONDREAM:
        return {"objects": [{"x_min": 0.25, "y_min": 0.25, "x_max": 0.5, "y_max": 0.5}]}
    return _labeled_response(vlm, ["cat"])


class TestVlmFiniteBoxes:
    """Box validation across Qwen and Gemini response formats."""

    @pytest.mark.parametrize(
        "vlm",
        [pytest.param(vlm, id=vlm.value) for vlm in (*_QWEN_MODELS, *_GEMINI_MODELS)],
    )
    @pytest.mark.parametrize(
        "bad_item",
        [
            None,
            pytest.param({"label": "dog"}, id="missing-box-key"),
            pytest.param({"box_2d": [0, 0, 500, 500]}, id="missing-label"),
            pytest.param(
                {"box_2d": [0, 0, 500], "label": "dog"}, id="three-coordinates"
            ),
            pytest.param(
                {"box_2d": [0, 0, 500, 500, 600], "label": "dog"}, id="five-coordinates"
            ),
            pytest.param(
                {"box_2d": [0, 0, "bad", 500], "label": "dog"}, id="non-numeric"
            ),
            pytest.param(
                {"box_2d": [[0, 0, 500, 500]], "label": "dog"}, id="nested-coordinates"
            ),
            pytest.param(
                {"box_2d": [0, 0, float("nan"), 500], "label": "dog"}, id="nan"
            ),
            pytest.param(
                {"box_2d": [0, 0, float("inf"), 500], "label": "dog"}, id="infinite"
            ),
            pytest.param({"box_2d": None, "label": "dog"}, id="null-box"),
        ],
    )
    def test_keeps_only_valid_sibling(self, vlm: VLM, bad_item: object) -> None:
        """A malformed item does not discard or alter its valid sibling."""
        result = _box_response(
            vlm, [bad_item, {"box_2d": [100, 200, 300, 400], "label": "cat"}]
        )
        kwargs = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}
        expected = (
            [[100, 200, 300, 400]] if vlm in _QWEN_MODELS else [[200, 100, 400, 300]]
        )

        detections = Detections.from_vlm(
            vlm, result, resolution_wh=(1000, 1000), **kwargs
        )

        np.testing.assert_allclose(detections.xyxy, expected)
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize(
        ("vlm", "resolution_wh", "kwargs", "expected"),
        [
            pytest.param(
                VLM.QWEN_2_5_VL,
                (1000, 1000),
                {"input_wh": (10, 10)},
                [[0, 0, 500, 1000], [100, 100, 200, 200]],
                id="qwen-2-5-vl",
            ),
            pytest.param(
                VLM.QWEN_3_VL,
                (10000, 10000),
                {},
                [[0, 0, 50, 100], [10, 10, 20, 20]],
                id="qwen-3-vl",
            ),
            *(
                pytest.param(
                    vlm,
                    (2000, 2000),
                    {},
                    [[0, 0, 20, 10], [2, 2, 4, 4]],
                    id=vlm.value,
                )
                for vlm in _GEMINI_MODELS
            ),
        ],
    )
    def test_keeps_boxes_stay_finite_after_scaling(
        self,
        vlm: VLM,
        resolution_wh: tuple[int, int],
        kwargs: dict[str, tuple[int, int]],
        expected: list[list[int]],
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Finite input can overflow during rescaling and only that box is dropped."""
        result = _box_response(
            vlm,
            [
                {"box_2d": [0, 0, 5, 10], "label": "cat"},
                {"box_2d": [0, 0, 1e308, 1e308], "label": "dog"},
                {"box_2d": [1, 1, 2, 2], "label": "bird"},
            ],
        )

        detections = Detections.from_vlm(
            vlm,
            result,
            resolution_wh=resolution_wh,
            classes=["cat", "bird", "dog"],
            **kwargs,
        )

        np.testing.assert_allclose(detections.xyxy, expected)
        np.testing.assert_array_equal(detections.class_id, [0, 1])
        np.testing.assert_array_equal(
            detections.data[CLASS_NAME_DATA_FIELD], ["cat", "bird"]
        )
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_keeps_numeric_boxes_when_resolution_exceeds_int64(self) -> None:
        """A very large resolution does not leave an object array behind."""
        result = _box_response(
            VLM.QWEN_3_VL,
            [
                {"box_2d": [0, 0, 1e308, 10], "label": "dog"},
                {"box_2d": [0, 0, 5, 10], "label": "cat"},
            ],
        )

        detections = Detections.from_vlm(
            VLM.QWEN_3_VL, result, resolution_wh=(10**20, 1000)
        )

        assert detections.xyxy.dtype == np.dtype(float)
        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize(
        "bad_item",
        [
            None,
            pytest.param(
                ["x_min", "y_min", "x_max", "y_max"],
                id="sequence-of-key-names",
            ),
            pytest.param(
                {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3},
                id="missing-coordinate-key",
            ),
            pytest.param(
                {"x_min": 0.1, "y_min": 0.2, "x_max": "bad", "y_max": 0.4},
                id="non-numeric",
            ),
            pytest.param(
                {"x_min": [0.1], "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
                id="nested-coordinate",
            ),
            pytest.param(
                {"x_min": 0.1, "y_min": 0.2, "x_max": float("nan"), "y_max": 0.4},
                id="nan",
            ),
            pytest.param(
                {"x_min": 0.1, "y_min": 0.2, "x_max": float("inf"), "y_max": 0.4},
                id="infinite",
            ),
            pytest.param(
                {"x_min": 0.1, "y_min": None, "x_max": 0.3, "y_max": 0.4},
                id="null-coordinate",
            ),
        ],
    )
    def test_moondream_keeps_only_valid_sibling(self, bad_item: object) -> None:
        """A malformed Moondream entry does not discard or alter its valid sibling."""
        result = {
            "objects": [
                bad_item,
                {"x_min": 0.25, "y_min": 0.125, "x_max": 0.5, "y_max": 0.75},
            ]
        }

        detections = Detections.from_vlm(
            VLM.MOONDREAM, result, resolution_wh=(800, 400)
        )

        np.testing.assert_allclose(detections.xyxy, [[200, 50, 400, 300]])

    def test_moondream_keeps_boxes_stay_finite_after_scaling(
        self,
        recwarn: pytest.WarningsRecorder,
    ) -> None:
        """Finite Moondream coordinates can overflow scaling and only that box drops."""
        result = {
            "objects": [
                {"x_min": 0.0, "y_min": 0.0, "x_max": 0.5, "y_max": 1.0},
                {"x_min": 0.0, "y_min": 0.0, "x_max": 1e308, "y_max": 1e308},
                {"x_min": 0.1, "y_min": 0.1, "x_max": 0.2, "y_max": 0.2},
            ]
        }

        detections = Detections.from_vlm(
            VLM.MOONDREAM, result, resolution_wh=(1000, 1000)
        )

        np.testing.assert_allclose(
            detections.xyxy, [[0, 0, 500, 1000], [100, 100, 200, 200]]
        )
        assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]

    def test_moondream_returns_empty_arrays_when_all_boxes_overflow(self) -> None:
        """An entirely overflowing Moondream response yields empty float boxes."""
        result = {
            "objects": [
                {"x_min": 0.0, "y_min": 0.0, "x_max": 1e308, "y_max": 1e308},
            ]
        }

        detections = Detections.from_vlm(
            VLM.MOONDREAM, result, resolution_wh=(1000, 1000)
        )

        assert detections.xyxy.shape == (0, 4)
        assert detections.xyxy.dtype == np.dtype(float)

    @pytest.mark.parametrize(
        "vlm", [pytest.param(vlm, id=vlm.value) for vlm in _QWEN_MODELS]
    )
    def test_returns_empty_arrays_when_all_boxes_overflow(self, vlm: VLM) -> None:
        """An entirely overflowing Qwen response has the usual empty field types."""
        result = _box_response(vlm, [{"box_2d": [0, 0, 1e308, 10], "label": "dog"}])
        kwargs = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}

        detections = Detections.from_vlm(
            vlm, result, resolution_wh=(10000, 10000), **kwargs
        )

        labels = detections.data[CLASS_NAME_DATA_FIELD]
        assert detections.xyxy.shape == (0, 4)
        assert detections.xyxy.dtype == np.dtype(float)
        assert detections.class_id is not None
        assert detections.class_id.shape == (0,)
        assert detections.class_id.dtype == np.dtype(int)
        assert detections.confidence is not None
        assert detections.confidence.shape == (0,)
        assert detections.confidence.dtype == np.dtype(float)
        assert isinstance(labels, np.ndarray)
        assert labels.shape == (0,)
        assert labels.dtype == np.empty(0, dtype=str).dtype


@pytest.mark.parametrize(
    "vlm",
    [
        pytest.param(VLM.DEEPSEEK_VL_2, id="deepseek-vl-2"),
        pytest.param(VLM.KOSMOS_2, id="kosmos-2"),
        pytest.param(VLM.GOOGLE_GEMINI_2_5, id="gemini-2-5"),
        pytest.param(VLM.GOOGLE_GEMINI_3_6, id="gemini-3-6"),
    ],
)
@pytest.mark.parametrize(
    ("classes", "expected_ids", "expected_labels"),
    [
        pytest.param(None, [1, 0, 1], ["b", "a", "b"], id="sorted-label-ids"),
        pytest.param(["b", "a"], [0, 1, 0], ["b", "a", "b"], id="given-order"),
        pytest.param(["z"], [], [], id="all-labels-filtered-out"),
    ],
)
def test_vlm_class_ids_class_ids_follow_selected_order(
    vlm: VLM,
    classes: list[str] | None,
    expected_ids: list[int],
    expected_labels: list[str],
) -> None:
    """IDs follow sorted or supplied class order and stay integer when empty."""
    result = _labeled_response(vlm, ["b", "a", "b"])

    detections = Detections.from_vlm(
        vlm, result, resolution_wh=(100, 100), classes=classes
    )

    assert detections.class_id is not None
    assert np.issubdtype(detections.class_id.dtype, np.integer)
    np.testing.assert_array_equal(detections.class_id, expected_ids)
    np.testing.assert_array_equal(
        detections.data[CLASS_NAME_DATA_FIELD],
        np.asarray(expected_labels, dtype=str),
    )


class TestVlmSingleObject:
    """One detection object outside a list parses like a list of one."""

    @pytest.mark.parametrize(
        "vlm",
        [
            VLM.QWEN_2_5_VL,
            VLM.QWEN_3_VL,
            VLM.GOOGLE_GEMINI_2_0,
            VLM.GOOGLE_GEMINI_2_5,
            VLM.GOOGLE_GEMINI_3_5,
        ],
    )
    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("{}", id="bare"),
            pytest.param("```json\n{}\n```", id="fenced"),
        ],
    )
    def test_matches_list_of_one(self, vlm: VLM, template: str) -> None:
        """A lone object gives the same detection as the same object in a list."""
        box_key = "bbox_2d" if vlm in _QWEN_MODELS else "box_2d"
        item = json.dumps({box_key: [100, 200, 300, 400], "label": "cat"})
        input_wh = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}
        kwargs = dict(resolution_wh=(1000, 1000), classes=["dog", "cat"], **input_wh)
        listed = Detections.from_vlm(vlm, template.format(f"[{item}]"), **kwargs)

        single = Detections.from_vlm(vlm, template.format(item), **kwargs)

        assert len(single) == 1
        assert single == listed
        np.testing.assert_array_equal(single.class_id, [1])

    @pytest.mark.parametrize(
        "vlm",
        [VLM.GOOGLE_GEMINI_2_0, VLM.GOOGLE_GEMINI_2_5, VLM.GOOGLE_GEMINI_3_5],
    )
    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("{}", id="bare"),
            pytest.param("```json\n{}\n```", id="fenced"),
        ],
    )
    @pytest.mark.parametrize(
        "classes",
        [
            pytest.param(None, id="all-classes"),
            pytest.param(["cat", "dog"], id="class-filter"),
        ],
    )
    @pytest.mark.parametrize(
        "label",
        [
            pytest.param(["cat"], id="one-name-list"),
            pytest.param(["cat", "dog"], id="two-name-list"),
            pytest.param({"name": "cat"}, id="mapping"),
            pytest.param(None, id="null"),
            pytest.param(float("nan"), id="nan"),
            pytest.param(2**64, id="oversized-integer"),
        ],
    )
    def test_gemini_skips_label_that_is_not_a_string(
        self, vlm: VLM, template: str, classes: list[str] | None, label: Any
    ) -> None:
        """A lone Gemini object without a string label gives an empty result."""
        response = template.format(json.dumps({"box_2d": [1, 2, 3, 4], "label": label}))

        detections = Detections.from_vlm(
            vlm, response, resolution_wh=(1000, 1000), classes=classes
        )

        assert len(detections) == 0

    @pytest.mark.parametrize(
        "vlm", [VLM.QWEN_3_VL, VLM.GOOGLE_GEMINI_2_0, VLM.GOOGLE_GEMINI_2_5]
    )
    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("Here is the cat:\n{}", id="text-before"),
            pytest.param("{}\nThis is the format.", id="text-after"),
            pytest.param("{}Thanks", id="text-glued-to-closing-fence"),
            pytest.param("[]\nExample:\n{}", id="empty-list-before"),
            pytest.param('{}\n{{"count": 0}}', id="other-object-after"),
            pytest.param(
                '{}\n{{"detections": []\nNo objects found.',
                id="unclosed-object-and-text-after",
            ),
        ],
    )
    def test_fenced_object_beside_other_content_yields_nothing(
        self, vlm: VLM, template: str
    ) -> None:
        """A fenced object is no answer when the reply holds anything else."""
        box_key = "bbox_2d" if vlm in _QWEN_MODELS else "box_2d"
        item = json.dumps({box_key: [100, 200, 300, 400], "label": "cat"})
        result = template.format(f"```json\n{item}\n```")

        detections = Detections.from_vlm(vlm, result, resolution_wh=(1000, 1000))

        assert detections.is_empty()

    @pytest.mark.parametrize(
        "vlm", [VLM.QWEN_3_VL, VLM.GOOGLE_GEMINI_2_0, VLM.GOOGLE_GEMINI_2_5]
    )
    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("```json\n{}\n```\n{}", id="lone-objects"),
            pytest.param("```json\n[{}, {}", id="list"),
        ],
    )
    def test_reply_cut_inside_second_object_keeps_first(
        self, vlm: VLM, template: str
    ) -> None:
        """The complete object survives a cut after any character of the next one."""
        box_key = "bbox_2d" if vlm in _QWEN_MODELS else "box_2d"
        first = json.dumps({box_key: [100, 200, 300, 400], "label": "cat"})
        second = json.dumps(
            {
                "metadata": {},
                "tags": [{"flags": [True, False, None]}, -1.5e-07],
                "label": 'a "quoted" \\ }] \u732b [{',
                box_key: [500, 600, 700, 800],
            }
        )
        replies = [
            template.format(first, second[:end]) for end in range(1, len(second))
        ]

        results = [
            Detections.from_vlm(vlm, reply, resolution_wh=(1000, 1000))
            for reply in replies
        ]

        labels = [list(found.data.get(CLASS_NAME_DATA_FIELD, [])) for found in results]
        assert labels == [["cat"]] * len(replies)

    @pytest.mark.parametrize(
        "vlm", [VLM.QWEN_3_VL, VLM.GOOGLE_GEMINI_2_0, VLM.GOOGLE_GEMINI_2_5]
    )
    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("```json\n{}\n```\n{}", id="lone-objects"),
            pytest.param("```json\n[{}, {}", id="list"),
        ],
    )
    @pytest.mark.parametrize(
        "cut_object",
        [
            pytest.param('{"a": ' * 100_000, id="open-values"),
            pytest.param(
                f'{{"a": {"[" * 100_000}{"]" * 100_000}, "label": "do',
                id="closed-value",
            ),
        ],
    )
    def test_reply_cut_inside_too_deep_object_keeps_first(
        self, vlm: VLM, template: str, cut_object: str
    ) -> None:
        """Nesting that Python cannot decode in a cut object spares the one before."""
        box_key = "bbox_2d" if vlm in _QWEN_MODELS else "box_2d"
        first = json.dumps({box_key: [100, 200, 300, 400], "label": "cat"})

        detections = Detections.from_vlm(
            vlm, template.format(first, cut_object), resolution_wh=(1000, 1000)
        )

        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize("vlm", [VLM.GOOGLE_GEMINI_3_6, VLM.GOOGLE_GEMINI_3_7])
    def test_too_deep_cut_boxes_payload_keeps_complete_item(self, vlm: VLM) -> None:
        """A `boxes` list cut inside too deep nesting keeps earlier items."""
        item = '{"box_2d": [100, 200, 300, 400], "label": "cat"}'
        reply = f'{{"boxes": [{item}, ' + '{"a": ' * 100_000

        detections = Detections.from_vlm(vlm, reply, resolution_wh=(1000, 1000))

        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize("vlm", [VLM.GOOGLE_GEMINI_2_0, VLM.GOOGLE_GEMINI_2_5])
    @pytest.mark.parametrize("opening", ["```", "```JSON", " ```json", "```json "])
    def test_gemini_reads_object_beside_text_in_other_fence(
        self, vlm: VLM, opening: str
    ) -> None:
        """Text around an object matters only after a line that is exactly ```json."""
        item = '{"box_2d": [100, 200, 300, 400], "label": "cat"}'

        detections = Detections.from_vlm(
            vlm, f"One cat:\n{opening}\n{item}\n```", resolution_wh=(1000, 1000)
        )

        np.testing.assert_array_equal(detections.data[CLASS_NAME_DATA_FIELD], ["cat"])

    @pytest.mark.parametrize("vlm", [VLM.GOOGLE_GEMINI_2_5, VLM.GOOGLE_GEMINI_3_5])
    def test_gemini_preserves_mask_score_and_class(self, vlm: VLM) -> None:
        """A scored Gemini singleton keeps its mask, confidence and class ID."""
        mask_bytes = BytesIO()
        Image.fromarray(np.array([[255, 0], [255, 255]], dtype=np.uint8)).save(
            mask_bytes, format="PNG"
        )
        encoded_mask = b64encode(mask_bytes.getvalue()).decode("ascii")
        item = json.dumps(
            {
                "box_2d": [100, 200, 300, 400],
                "label": "cat",
                "confidence": 0.8,
                "mask": f"data:image/png;base64,{encoded_mask}",
            }
        )
        resolution_wh = (50, 50)
        classes = ["dog", "cat"]
        listed = Detections.from_vlm(
            vlm, f"[{item}]", resolution_wh=resolution_wh, classes=classes
        )

        single = Detections.from_vlm(
            vlm, item, resolution_wh=resolution_wh, classes=classes
        )

        assert single == listed
        assert isinstance(single.mask, np.ndarray)
        assert single.mask.any()
        assert single.confidence is not None
        np.testing.assert_allclose(single.confidence, np.array([0.8]))
        np.testing.assert_array_equal(single.class_id, [1])

    @pytest.mark.parametrize(
        ("result", "expected_labels"),
        [
            pytest.param(
                '{"tags": [], "bbox_2d": [100, 200, 300, 400], "label": "cat"}',
                ["cat"],
                id="empty-list-field",
            ),
            pytest.param(
                '{"tags": [{"name": "pet"}], "bbox_2d": [1, 2, 3, 4], "label": "cat"}',
                ["cat"],
                id="nonempty-list-field",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat [ {} ] ```x"}\n```',
                ["cat [ {} ] ```x"],
                id="brackets-and-fence-in-label",
            ),
            pytest.param(
                '{"metadata": {"bbox_2d": [1, 2, 3, 4], "label": "cat"}}',
                [],
                id="nested-metadata",
            ),
            pytest.param(
                '{"metadata": [{"bbox_2d": [1, 2, 3, 4], "label": "cat"}]}',
                ["cat"],
                id="array-under-any-key",
            ),
            pytest.param(
                '```json\n{"objects": [{"bbox_2d": [1, 2, 3, 4], "label": "cat"}, '
                '{"bbox_2d": [5, 6, 7, 8], "label": "dog"}]}\n```',
                ["cat", "dog"],
                id="fenced-wrapped-array",
            ),
            pytest.param(
                '{"bbox_2d": [0, 0, 99, 99], "label": "scene", '
                '"children": [{"bbox_2d": [1, 2, 3, 4], "label": "cat"}]}',
                ["cat"],
                id="array-in-object-with-own-box",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                '[{"bbox_2d": [5, 6, 7, 8], "label": "dog"}]',
                ["dog"],
                id="detection-array-takes-precedence",
            ),
            pytest.param(
                'Format: {"bbox_2d": [1, 2, 3, 4], "label": "cat"}',
                [],
                id="object-in-prose",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                '{"bbox_2d": [5, 6, 7, 8], "label": "dog"}',
                ["cat", "dog"],
                id="one-object-per-line",
            ),
            pytest.param(
                '```\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"},\n'
                '{"bbox_2d": [5, 6, 7, 8], "label": "dog"}\n```',
                ["cat", "dog"],
                id="comma-separated-objects",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n{"bbox_2d": [5, 6',
                ["cat"],
                id="truncated-second-object",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                '{"bbox_2d": [5, 6\n```',
                ["cat"],
                id="truncated-second-object-before-closing-fence",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                f'{{"bbox_2d": [5, 6, {_OVERSIZED_INTEGER}',
                ["cat"],
                id="truncated-inside-oversized-integer",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                + '{"a": ' * 100_000
                + "No objects found.",
                [],
                id="too-deep-second-object-and-text-after",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```\n'
                '```json\n{"bbox_2d": [5, 6, 7, 8], "label": "dog"}\n```',
                ["cat", "dog"],
                id="one-fence-per-object",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```\n```json',
                ["cat"],
                id="truncated-after-second-opening-fence",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```json\n',
                ["cat"],
                id="truncated-after-first-opening-fence",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```js',
                ["cat"],
                id="truncated-inside-second-opening-fence",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```JSON',
                ["cat"],
                id="truncated-after-uppercase-opening-fence",
            ),
            pytest.param(
                '```json\n{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n```Thanks\n'
                '```json\n{"bbox_2d": [5, 6, 7, 8], "label": "dog"}\n```',
                [],
                id="text-glued-to-first-closing-fence",
            ),
            pytest.param(
                f'{"-" * 6_500}\nExample: {{"bbox_2d": [1, 2, 3, 4], "label": "cat"}}',
                [],
                id="long-dash-line-before-object",
            ),
            pytest.param(
                f'{"+1" * 20_000}[1]\n{{"bbox_2d": [1, 2, 3, 4], "label": "cat"}}',
                [],
                id="long-sum-before-object",
            ),
            pytest.param(
                '{"bbox_2d": [1, 2, 3, 4], "label": "cat"}\n'
                '{"bbox_2d": [x1, y1, x2, y2]} is the format.',
                [],
                id="unreadable-second-object",
            ),
            pytest.param('{"bbox_2d": [1, 2], "label": "cat"}', [], id="short-box"),
            pytest.param('{"bbox_2d": [1, 2, 3, 4]}', [], id="missing-label"),
        ],
    )
    def test_qwen_reads_objects_without_array(
        self, result: str, expected_labels: list[str]
    ) -> None:
        """Qwen objects outside a list follow the same validity rules as items."""
        detections = Detections.from_vlm(
            VLM.QWEN_3_VL, result, resolution_wh=(1000, 1000)
        )

        assert list(detections.data.get(CLASS_NAME_DATA_FIELD, [])) == expected_labels

    @pytest.mark.parametrize(
        "unreadable",
        [
            pytest.param(f'{{"a": [{{"id": {_OVERSIZED_INTEGER}}}]}}', id="big-number"),
            pytest.param('{"a": [' * 100_000 + "1" + "]}" * 100_000, id="deep-nesting"),
        ],
    )
    def test_qwen_unreadable_object_yields_nothing(self, unreadable: str) -> None:
        """A value Python cannot decode beside an object gives no detections."""
        result = f'{{"bbox_2d": [1, 2, 3, 4], "label": "cat"}}\n{unreadable}'

        detections = Detections.from_vlm(
            VLM.QWEN_3_VL, result, resolution_wh=(1000, 1000)
        )

        assert detections.is_empty()


class TestVlmResolution:
    """Resolution outcomes for every VLM model."""

    @pytest.mark.parametrize(
        "vlm",
        [
            pytest.param(vlm, id=vlm.value)
            for vlm in VLM
            if vlm not in _RESOLUTION_EXCEPTIONS
        ],
    )
    @pytest.mark.parametrize(
        ("resolution_wh", "message"),
        [
            pytest.param((0, 0), "resolution must be positive", id="zero-dimensions"),
            pytest.param((-1, 480), "resolution must be positive", id="negative-width"),
            pytest.param((10**400, 480), "resolution_wh.*finite", id="width-overflow"),
            pytest.param((640, 10**400), "resolution_wh.*finite", id="height-overflow"),
            pytest.param((640.0, 480.0), "integers", id="float-tuple"),
            pytest.param([640, 480], "tuple", id="integer-list"),
            pytest.param((False, 480), "resolution must be positive", id="false-width"),
            pytest.param(
                (640, False), "resolution must be positive", id="false-height"
            ),
            pytest.param((True, 480.5), "integers", id="bool-width-float-height"),
            pytest.param(
                (np.timedelta64(640, "ns"), 480), "integers", id="timedelta-ns-width"
            ),
            pytest.param(
                (640, np.timedelta64(480, "D")), "integers", id="timedelta-days-height"
            ),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_shared_validation_rejects_resolution(
        self,
        vlm: VLM,
        resolution_wh: tuple[float, float] | list[int],
        message: str,
    ) -> None:
        """Dimensions must be positive integers convertible to finite floats."""
        result = _resolution_response(vlm)
        kwargs = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}

        with pytest.raises(ValueError, match=message):
            Detections.from_vlm(vlm, result, resolution_wh=resolution_wh, **kwargs)

    @pytest.mark.parametrize(
        "vlm",
        [
            pytest.param(vlm, id=vlm.value)
            for vlm in (
                VLM.PALIGEMMA,
                VLM.QWEN_2_5_VL,
                VLM.QWEN_3_VL,
                VLM.DEEPSEEK_VL_2,
            )
        ],
    )
    def test_shared_validation_accepts_int_subclass_without_float(
        self, vlm: VLM
    ) -> None:
        """The size check never converts an int subclass whose `__float__` raises.

        Parsers that convert dimensions themselves, such as Gemini and Kosmos-2, still
        fail later and are not covered here.
        """
        result = _resolution_response(vlm)
        kwargs = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}

        detections = Detections.from_vlm(
            vlm, result, resolution_wh=(_FloatlessInt(640), 480), **kwargs
        )

        assert len(detections) == 1

    @pytest.mark.parametrize(
        "input_wh",
        [
            pytest.param((10**400, 1000), id="width-overflow"),
            pytest.param((1000, 10**400), id="height-overflow"),
        ],
    )
    def test_qwen_2_5_vl_names_input_wh_when_too_large(
        self, input_wh: tuple[int, int]
    ) -> None:
        """An oversized input_wh is reported under its own parameter name."""
        result = _resolution_response(VLM.QWEN_2_5_VL)

        with pytest.raises(ValueError, match=r"input_wh.*finite"):
            Detections.from_vlm(
                VLM.QWEN_2_5_VL,
                result,
                resolution_wh=(640, 480),
                input_wh=input_wh,
            )

    @pytest.mark.parametrize(
        "vlm",
        [
            pytest.param(vlm, id=vlm.value)
            for vlm in VLM
            if vlm not in _RESOLUTION_EXCEPTIONS
        ],
    )
    def test_shared_validation_accepts_numpy_integers(self, vlm: VLM) -> None:
        """NumPy integer dimensions scale boxes exactly like Python ints."""
        result = _resolution_response(vlm)
        kwargs = {"input_wh": (1000, 1000)} if vlm == VLM.QWEN_2_5_VL else {}
        expected = Detections.from_vlm(vlm, result, resolution_wh=(640, 480), **kwargs)

        detections = Detections.from_vlm(
            vlm, result, resolution_wh=(np.int64(640), np.int32(480)), **kwargs
        )

        np.testing.assert_array_equal(detections.xyxy, expected.xyxy)

    @pytest.mark.parametrize(
        ("resolution_wh", "expected"),
        [
            pytest.param((np.int64(640), np.uint16(480)), (640, 480), id="numpy-ints"),
            pytest.param((True, 480), (1, 480), id="true-width"),
            pytest.param((640, True), (640, 1), id="true-height"),
        ],
    )
    @pytest.mark.filterwarnings(
        "ignore::supervision.utils.internal.SupervisionWarnings"
    )
    def test_shared_validation_returns_python_ints(
        self, resolution_wh: tuple[object, object], expected: tuple[int, int]
    ) -> None:
        """NumPy integer and deprecated boolean dimensions become Python ints."""
        resolution = _validate_resolution(resolution_wh)

        assert resolution == expected
        assert [type(size) for size in resolution] == [int, int]

    def test_shared_validation_accepts_largest_float_rounding_boundary(self) -> None:
        """An integer just above the largest float that still rounds to it passes."""
        boundary = int(sys.float_info.max) + 1

        assert _validate_resolution((boundary, 480)) == (boundary, 480)

    @pytest.mark.parametrize(
        "resolution_wh",
        [
            pytest.param((0, 0), id="zero-dimensions"),
            pytest.param((-1, 480), id="negative-width"),
        ],
    )
    def test_moondream_rejects_non_positive_resolution(
        self, resolution_wh: tuple[int, int]
    ) -> None:
        """Moondream reports non-positive dimensions as a resolution_wh error."""
        result = _resolution_response(VLM.MOONDREAM)

        with pytest.raises(ValueError, match="resolution_wh must be positive"):
            Detections.from_vlm(VLM.MOONDREAM, result, resolution_wh=resolution_wh)

    @pytest.mark.parametrize(
        "resolution_wh",
        [
            pytest.param((640.0, 480.0), id="contract-pending-float-tuple"),
            pytest.param([640, 480], id="contract-pending-integer-list"),
        ],
    )
    def test_moondream_accepts_float_tuple_and_integer_list(
        self, resolution_wh: tuple[float, float] | list[int]
    ) -> None:
        """Moondream currently scales boxes from a float tuple or integer list."""
        result = _resolution_response(VLM.MOONDREAM)

        detections = Detections.from_vlm(
            VLM.MOONDREAM, result, resolution_wh=resolution_wh
        )

        np.testing.assert_allclose(detections.xyxy, [[160, 120, 320, 240]])

    @pytest.mark.parametrize(
        ("resolution_wh", "expected_mask_shape"),
        [
            pytest.param((0, 0), (1, 0, 0), id="contract-pending-zero-dimensions"),
            pytest.param(
                (640.0, 480.0), (1, 480, 640), id="contract-pending-float-tuple"
            ),
            pytest.param([640, 480], (1, 480, 640), id="contract-pending-integer-list"),
        ],
    )
    def test_florence_segmentation_accepts_resolution_variants(
        self,
        resolution_wh: tuple[float, float] | list[int],
        expected_mask_shape: tuple[int, int, int],
    ) -> None:
        """Florence-2 segmentation currently accepts zero, float, and list sizes."""
        result = _resolution_response(VLM.FLORENCE_2)

        detections = Detections.from_vlm(
            VLM.FLORENCE_2, result, resolution_wh=resolution_wh
        )

        np.testing.assert_allclose(detections.xyxy, [[1, 1, 3, 3]])
        assert isinstance(detections.mask, np.ndarray)
        assert detections.mask.shape == expected_mask_shape

    def test_florence_segmentation_rejects_negative_width(self) -> None:
        """Florence-2 segmentation currently rejects a negative mask dimension."""
        result = _resolution_response(VLM.FLORENCE_2)
        resolution_wh = (-1, 480)

        with pytest.raises(ValueError, match="negative dimensions"):
            Detections.from_vlm(VLM.FLORENCE_2, result, resolution_wh=resolution_wh)
