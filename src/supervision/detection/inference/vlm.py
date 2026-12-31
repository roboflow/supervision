from __future__ import annotations

import array
import ast
import base64
import contextlib
import io
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from enum import Enum
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from supervision.detection.shapes.boxes import _sort_box_corners, denormalize_boxes
from supervision.detection.shapes.converters import (
    MIN_POLYGON_POINT_COUNT,
    polygon_to_mask,
    polygon_to_xyxy,
)
from supervision.utils.internal import (
    has_masked_values,
    reports_mask,
    unwrap_legacy_real_elements,
    warn_deprecated,
)
from supervision.validators import _validate_resolution


class VLM(Enum):
    """Enum specifying supported Vision-Language Models (VLMs).

    Attributes:
        PALIGEMMA: Google's PaliGemma vision-language model.
        FLORENCE_2: Microsoft's Florence-2 vision-language model.
        QWEN_2_5_VL: Qwen2.5-VL open vision-language model from Alibaba.
        QWEN_3_VL: Qwen3-VL open vision-language model from Alibaba.
        GOOGLE_GEMINI_2_0: Google Gemini 2.0 vision-language model.
        GOOGLE_GEMINI_2_5: Google Gemini 2.5 vision-language model.
        GOOGLE_GEMINI_3_5: Google Gemini 3.5 vision-language model.
        GOOGLE_GEMINI_3_6: Google Gemini 3.6 vision-language model.
        GOOGLE_GEMINI_3_7: Google Gemini 3.7 vision-language model.
        MOONDREAM: The Moondream vision-language model.
        KOSMOS_2: Microsoft's Kosmos-2 grounded vision-language model.
    """

    PALIGEMMA = "paligemma"
    FLORENCE_2 = "florence_2"
    QWEN_2_5_VL = "qwen_2_5_vl"
    QWEN_3_VL = "qwen_3_vl"
    DEEPSEEK_VL_2 = "deepseek_vl_2"
    GOOGLE_GEMINI_2_0 = "gemini_2_0"
    GOOGLE_GEMINI_2_5 = "gemini_2_5"
    GOOGLE_GEMINI_3_5 = "gemini_3_5"
    GOOGLE_GEMINI_3_6 = "gemini_3_6"
    GOOGLE_GEMINI_3_7 = "gemini_3_7"
    MOONDREAM = "moondream"
    KOSMOS_2 = "kosmos_2"

    @classmethod
    def list(cls) -> list[str]:
        return [c.value for c in cls]

    @classmethod
    def from_value(cls, value: VLM | str) -> VLM:
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            value = value.lower()
            try:
                return cls(value)
            except ValueError:
                raise ValueError(f"Invalid value: {value}. Must be one of {cls.list()}")
        raise ValueError(
            f"Invalid value type: {type(value)}. Must be an instance of "
            f"{cls.__name__} or str."
        )


RESULT_TYPES: dict[VLM, type] = {
    VLM.PALIGEMMA: str,
    VLM.FLORENCE_2: dict,
    VLM.QWEN_2_5_VL: str,
    VLM.QWEN_3_VL: str,
    VLM.DEEPSEEK_VL_2: str,
    VLM.GOOGLE_GEMINI_2_0: str,
    VLM.GOOGLE_GEMINI_2_5: str,
    VLM.GOOGLE_GEMINI_3_5: str,
    VLM.GOOGLE_GEMINI_3_6: str,
    VLM.GOOGLE_GEMINI_3_7: str,
    VLM.MOONDREAM: dict,
    VLM.KOSMOS_2: tuple,
}

REQUIRED_ARGUMENTS: dict[VLM, list[str]] = {
    VLM.PALIGEMMA: ["resolution_wh"],
    VLM.FLORENCE_2: ["resolution_wh"],
    VLM.QWEN_2_5_VL: ["input_wh", "resolution_wh"],
    VLM.QWEN_3_VL: ["resolution_wh"],
    VLM.DEEPSEEK_VL_2: ["resolution_wh"],
    VLM.GOOGLE_GEMINI_2_0: ["resolution_wh"],
    VLM.GOOGLE_GEMINI_2_5: ["resolution_wh"],
    VLM.GOOGLE_GEMINI_3_5: ["resolution_wh"],
    VLM.GOOGLE_GEMINI_3_6: ["resolution_wh"],
    VLM.GOOGLE_GEMINI_3_7: ["resolution_wh"],
    VLM.MOONDREAM: ["resolution_wh"],
    VLM.KOSMOS_2: ["resolution_wh"],
}

ALLOWED_ARGUMENTS: dict[VLM, list[str]] = {
    VLM.PALIGEMMA: ["resolution_wh", "classes"],
    VLM.FLORENCE_2: ["resolution_wh"],
    VLM.QWEN_2_5_VL: ["input_wh", "resolution_wh", "classes"],
    VLM.QWEN_3_VL: ["resolution_wh", "classes"],
    VLM.DEEPSEEK_VL_2: ["resolution_wh", "classes"],
    VLM.GOOGLE_GEMINI_2_0: ["resolution_wh", "classes"],
    VLM.GOOGLE_GEMINI_2_5: ["resolution_wh", "classes"],
    VLM.GOOGLE_GEMINI_3_5: ["resolution_wh", "classes"],
    VLM.GOOGLE_GEMINI_3_6: ["resolution_wh", "classes"],
    VLM.GOOGLE_GEMINI_3_7: ["resolution_wh", "classes"],
    VLM.MOONDREAM: ["resolution_wh"],
    VLM.KOSMOS_2: ["resolution_wh", "classes"],
}

SUPPORTED_TASKS_FLORENCE_2 = [
    "<OD>",
    "<CAPTION_TO_PHRASE_GROUNDING>",
    "<DENSE_REGION_CAPTION>",
    "<REGION_PROPOSAL>",
    "<OCR_WITH_REGION>",
    "<REFERRING_EXPRESSION_SEGMENTATION>",
    "<REGION_TO_SEGMENTATION>",
    "<OPEN_VOCABULARY_DETECTION>",
    "<REGION_TO_CATEGORY>",
    "<REGION_TO_DESCRIPTION>",
]


def _validate_vlm_parameters(
    vlm: VLM | str, result: Any, kwargs: dict[str, Any]
) -> VLM:
    """Validates the parameters and result type for a given Vision-Language Model (VLM).

    Args:
        vlm: The VLM enum or string specifying the model.
        result: The result object to validate (type depends on VLM).
        kwargs: Dictionary of arguments to validate against required/allowed lists.

    Returns:
        The validated VLM enum value.

    Raises:
        ValueError: If the VLM is invalid.
        ValueError: If the result type is invalid.
        ValueError: If the arguments are invalid.
    """
    if isinstance(vlm, str):
        try:
            vlm = VLM(vlm.lower())
        except ValueError:
            raise ValueError(
                f"Invalid vlm value: {vlm}. Must be one of {[e.value for e in VLM]}"
            )

    if not isinstance(result, RESULT_TYPES[vlm]):
        raise ValueError(
            f"Invalid VLM result type: {type(result)}. Must be {RESULT_TYPES[vlm]}"
        )

    required_args = REQUIRED_ARGUMENTS.get(vlm, [])
    for arg in required_args:
        if arg not in kwargs:
            raise ValueError(f"Missing required argument: {arg}")

    allowed_args = ALLOWED_ARGUMENTS.get(vlm, [])
    for arg in kwargs:
        if arg not in allowed_args:
            raise ValueError(f"Argument {arg} is not allowed for {vlm.name}")

    return vlm


def _class_ids_by_sorted_name(
    class_name: npt.NDArray[Any], *, source_names: list[str] | None = None
) -> npt.NDArray[np.int_]:
    """Assign integer class IDs in sorted label order.

    Args:
        class_name: Detection labels in output order.
        source_names: Original phrases for Kosmos-2, which builds its lookup
            from the labels before NumPy conversion. Defaults to `class_name`.

    Returns:
        Class IDs in detection order, with integer dtype even when empty.

    Raises:
        KeyError: If a detection label is absent from the source names.
        TypeError:
            - If a label is unhashable.
            - If the lookup names cannot be sorted together.

    Example:
        ```pycon
        >>> _class_ids_by_sorted_name(np.array(["dog", "cat", "dog"])).tolist()
        [1, 0, 1]

        ```
    """
    names = class_name if source_names is None else source_names
    unique_names = sorted(set(names))
    name_to_id = {name: index for index, name in enumerate(unique_names)}
    return np.array([name_to_id[name] for name in class_name], dtype=int)


def _class_keep_mask(
    class_name: npt.NDArray[Any], classes: list[str]
) -> npt.NDArray[np.bool_]:
    """Mark detections whose labels belong to the requested classes.

    Args:
        class_name: Detection labels in output order.
        classes: Class names to keep.

    Returns:
        A boolean mask aligned with `class_name`.

    Example:
        ```pycon
        >>> _class_keep_mask(np.array(["dog", "cat"]), ["cat"]).tolist()
        [False, True]

        ```
    """
    return np.array([name in classes for name in class_name], dtype=bool)


def _filter_by_classes(
    xyxy: npt.NDArray[Any],
    class_name: npt.NDArray[Any],
    classes: list[str],
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Keep detections whose class name is in `classes` and assign `class_id`.

    Shared by the VLM parsers (
    :func:`~supervision.detection.inference.vlm.from_paligemma`,
    :func:`~supervision.detection.inference.vlm.from_qwen_2_5_vl`,
    :func:`~supervision.detection.inference.vlm.from_deepseek_vl_2`,
    :func:`~supervision.detection.inference.vlm.from_google_gemini_2_0`, and
    :func:`~supervision.detection.inference.vlm.from_kosmos_2`). These parsers
    derive `class_id` from `classes.index(name)` for each kept label.

    Args:
        xyxy: Array of shape `(n, 4)` with box coordinates, aligned with
            `class_name`.
        class_name: Array of shape `(n,)` with class labels.
        classes: List of valid class names to keep; also used to assign
            `class_id` via `classes.index(name)`.

    Returns:
        A tuple of `(xyxy, class_name, class_id)` narrowed to the detections
            whose class name is in `classes`, where `class_id` is an array of
            shape `(n,)` with indices into `classes`.
    """
    mask = _class_keep_mask(class_name, classes)
    xyxy = xyxy[mask]
    class_name = class_name[mask]
    # `dtype=int` matters only when every detection is filtered out: an empty list
    # would otherwise make NumPy pick `float64` for an array of class indices.
    class_id = np.array([classes.index(name) for name in class_name], dtype=int)
    return xyxy, class_name, class_id


def from_paligemma(
    result: str, resolution_wh: tuple[int, int], classes: list[str] | None = None
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None, npt.NDArray[Any]]:
    """Parse bounding boxes from paligemma-formatted text, scale them to the specified
    resolution, and optionally filter by classes.

    Boxes whose coordinates overflow during scaling are skipped while keeping valid
    siblings from the same response.

    Args:
        result: String containing paligemma-formatted locations and labels.
        resolution_wh: tuple (width, height) to which we scale the box coordinates.
        classes: Optional list of valid class names. If provided, boxes and labels not
            in this list are filtered out.

    Returns:
        A tuple of `(xyxy, class_id, class_name)` where `xyxy` is an array of
            shape `(n, 4)` in format `[x1, y1, x2, y2]`, `class_id` is an
            optional array of shape `(n,)` with class indices, and `class_name`
            is an array of shape `(n,)` with class labels.
    """
    w, h = _validate_resolution(resolution_wh)

    # Labels end at a detection separator or model token, not at punctuation
    # inside an open-vocabulary class name.
    pattern = re.compile(
        r"(?<!<loc\d{4}>)<loc(\d{4})><loc(\d{4})><loc(\d{4})><loc(\d{4})> ([^;<]+)"
    )
    matches = pattern.findall(result)
    matches_arr: npt.NDArray[Any] = np.array(matches) if matches else np.empty((0, 5))

    if matches_arr.shape[0] == 0:
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0, dtype=str)

    xyxy_arr = np.array(matches_arr[:, [1, 0, 3, 2]], dtype=float)
    scale = np.array(
        [int.__float__(w), int.__float__(h), int.__float__(w), int.__float__(h)],
        dtype=np.float64,
    )
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        xyxy_arr = xyxy_arr.astype(int) / 1024 * scale
    class_name = np.char.strip(matches_arr[:, 4].astype(str))

    # Scaling large `<locXXXX>` values at wide resolutions can overflow float64.
    finite = np.isfinite(xyxy_arr).all(axis=1)
    if not finite.all():
        if not finite.any():
            return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty(0, dtype=str)
        xyxy_arr = xyxy_arr[finite]
        class_name = class_name[finite]

    class_id: npt.NDArray[Any] | None = None

    if classes is not None:
        xyxy_arr, class_name, class_id = _filter_by_classes(
            xyxy_arr, class_name, classes
        )

    return xyxy_arr, class_id, class_name


def recover_truncated_qwen_2_5_vl_response(text: str) -> Any | None:
    """Attempt to recover and parse a truncated or malformed JSON snippet from
    Qwen-2.5-VL output.

    This utility extracts a JSON-like portion from a string that may be truncated or
    malformed, cleans trailing commas, and attempts to parse it into a Python object.

    Args:
        text: Raw text containing the JSON snippet possibly truncated or
            incomplete.

    Returns:
        Parsed Python object (usually list) if recovery and parsing succeed;
            otherwise `None`.
    """
    try:
        first_bracket = text.find("[")
        if first_bracket == -1:
            return None
        snippet = text[first_bracket:]

        last_brace = snippet.rfind("}")
        if last_brace == -1:
            return None

        snippet = snippet[: last_brace + 1]

        prefix_end = snippet.find("[")
        if prefix_end == -1:
            return None

        prefix = snippet[: prefix_end + 1]
        body = snippet[prefix_end + 1 :].rstrip()

        if body.endswith(","):
            body = body[:-1].rstrip()

        repaired = prefix + body + "]"

        return json.loads(repaired)
    except Exception:
        return None


#: Consume quoted strings and keys whole so their brackets do not affect nesting.
_ARRAY_TOKENS = re.compile(
    r'[\[\]{}]|"(?:\\.|[^"\\])*"\s*:?|(?<!\w)\'(?:\\.|[^\'\\])*\'\s*:?'
)

#: Match blanks, commas and code fences up to the next detection object.
_NEXT_OBJECT = re.compile(r"(?:[\s,]|```\w*)*(?=\{)")

#: Match the same separators after the last detection object, up to a closing fence
#: that is cut off after one or two backticks.
_OBJECTS_END = re.compile(r"(?:[\s,]|```\w*)*`{0,2}")

#: Match a fence with text glued to it, unless it opens the block of a next object or
#: the reply is cut inside the `json` of an opening fence.
_FENCE_WITH_TEXT = re.compile(r"[\s,]*```(?!(?i:j|js|jso|json)\s*\Z)\w+\b(?![\s,]*\{)")

#: Split JSON into strings, also a cut-off one, brackets, and the text between them.
_JSON_PIECES = re.compile(r'"(?:\\.|[^"\\])*"?|[\[\]{}]|[^"\[\]{}]+')

#: Skip the four whitespace characters JSON permits between array items.
_JSON_WHITESPACE = re.compile(r"[ \t\r\n]*")

#: Match the rest of a cut-off text from the place where decoding fails: a string, or
#: what is left of a literal, number or unicode escape, or nothing. Blanks at the
#: end of a string are matched only after a lone backslash, because the string already
#: holds them otherwise, and matching them twice would take quadratic time.
_CUT_TOKEN = re.compile(r'"(?:\\.|[^"\\])*(?:\\[ \t\r\n]*)?|[-+.\w]*[ \t\r\n]*')

#: Endings that, before its closing bracket, complete a JSON value cut anywhere.
_JSON_ENDINGS = [
    # After a bracket or a value, inside a number, or before a value, colon or key.
    *("", "0", ":0", '"":0'),
    # Inside a literal.
    *(word[cut:] for word in ("true", "false", "null") for cut in range(1, len(word))),
    # Inside a string or a key, possibly after a backslash or inside a unicode escape.
    *(
        escape + quote
        for escape in ("", "\\", "0", "00", "000", "0000")
        for quote in ('"', '":0')
    ),
]


def _find_decodable_detection_array(text: str) -> int | None:
    """Return the index of the leftmost ``[`` whose JSON list holds a detection.

    A list that the end of the text cuts off counts with its complete items. A single
    recovery scan handles the lists left open at the same cut. A successfully decoded
    list without direct detections is skipped along with the arrays nested in it.
    The caller can search for nested detection keys if this scan finds no match.

    Args:
        text: Raw model response, possibly with prose and Markdown fences.

    Returns:
        Index into ``text``, or ``None`` when no list holds a detection.

    Example:
        ```pycon
        >>> _find_decodable_detection_array('See [1]: [{"bbox_2d": [1, 2, 3, 4]}, {')
        9
        >>> _find_decodable_detection_array('[1, 2]') is None
        True

        ```
    """
    decoder = json.JSONDecoder()
    decoded_until = 0
    checked_at = -1
    cut_off_lists: dict[int, list[Any]] = {}
    for bracket in re.finditer(r"\[", text):
        start = bracket.start()
        # Arrays nested in a list already decoded without detections are left
        # to the key scan of the caller, which keeps deeply nested input linear.
        if start < decoded_until:
            continue
        # A list that an enclosing cut-off list holds open has been read with it.
        decoded = cut_off_lists.get(start)
        if decoded is None:
            try:
                decoded, decoded_until = decoder.raw_decode(text, start)
            except json.JSONDecodeError as error:
                # A cut leaves at most one unfinished token after the error, any other
                # text means a broken list. All lists open at an error share the answer.
                if error.pos != checked_at and _CUT_TOKEN.fullmatch(text, error.pos):
                    # Try the enclosing list before any complete array in its last item.
                    cut_off_lists.update(_recover_lists_before_cut(text, start))
                checked_at = error.pos
                decoded = cut_off_lists.get(start, [])
            except ValueError:
                # Malformed JSON, or an integer above Python's digit limit.
                continue
            except RecursionError:
                break
        # The leftmost `[` decoding to a list with a detection object opens the array.
        # Items need a `bbox_2d` box; plain number lists or prose do not qualify.
        if any(isinstance(item, dict) and "bbox_2d" in item for item in decoded):
            return start
    return None


def _find_qwen_detection_array(text: str) -> int:
    """Return the index of the ``[`` that opens the Qwen detection array.

    The leftmost ``[`` that contains a complete JSON detection item wins,
    including an item before the cut in a truncated list. This prefers the
    enclosing list when an unfinished item holds its own array. When no such
    item can be decoded, including in Python literals, the innermost ``[``
    still open at the first enclosed ``bbox_2d`` key marks the array. Without a
    key, the first ``[`` that opens an object or an empty array is returned, or
    ``0`` when there is none.

    Args:
        text: Raw model response, possibly with prose and Markdown fences.

    Returns:
        Index into ``text`` where decoding of the detection array should start.
    """
    decodable = _find_decodable_detection_array(text)
    if decodable is not None:
        return decodable

    # Consume quoted strings as tokens so their brackets are not structural. The key
    # belongs to the innermost open object, and its array is the nearest ``[`` opened
    # before that object, so a stray ``[`` inside a label preceding the key is ignored.
    # A key outside every array (e.g. quoted in prose) defers to the next key.
    open_brackets: list[re.Match[str]] = []
    for token in _ARRAY_TOKENS.finditer(text):
        symbol = token.group()
        if symbol in ("[", "{"):
            open_brackets.append(token)
        elif symbol in ("]", "}"):
            if open_brackets:
                open_brackets.pop()
        # A `bbox_2d` key: the innermost `[` open before its object marks the array.
        elif (
            # A quoted token followed by a colon is an object key, not a string value.
            symbol.rstrip().endswith(":")
            # The key is `bbox_2d`, quoted for JSON or for a Python literal.
            and symbol.rstrip()[:-1].rstrip()
            in (
                '"bbox_2d"',
                "'bbox_2d'",
            )
        ):
            past_object = all(opened.group() != "{" for opened in open_brackets)
            for opened in reversed(open_brackets):
                if opened.group() == "{":
                    past_object = True
                elif past_object:
                    return opened.start()

    first_array = re.search(r"\[\s*(?=\{|\])", text)
    return first_array.start() if first_array else 0


def _as_finite_box(value: Any) -> npt.NDArray[np.float64] | None:
    """Convert four finite, float-convertible coordinates to a float64 box.

    Args:
        value: Raw box coordinates from a model response.

    Returns:
        An array of shape `(4,)`, or `None` when conversion or validation fails.

    Example:
        ```pycon
        >>> _as_finite_box([0, 0, 10, 20]).tolist()
        [0.0, 0.0, 10.0, 20.0]

        ```
    """
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            box = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    return box


def _open_json_brackets(text: str) -> list[int]:
    """Locate the brackets that a cut-off JSON object or list leaves open.

    Each bracket is decoded on its own, with the closed values inside it replaced by
    `null`, so the nesting may be deeper than Python can decode.

    Args:
        text: Text that starts with `{` or `[`.

    Returns:
        Indexes into `text`, outermost bracket first. Empty when the JSON is complete,
        or when the text holds anything else, such as prose.

    Example:
        ```pycon
        >>> _open_json_brackets('[{"tags": []}, {"label": "do')
        [0, 15]
        >>> _open_json_brackets('{"tags": [] No objects found.')
        []

        ```
    """
    # Reading integers as text avoids Python's digit limit.
    decoder = json.JSONDecoder(parse_int=str)
    closing = {"[": "]", "{": "}"}
    starts: list[int] = []
    levels: list[list[str]] = []
    try:
        for piece in _JSON_PIECES.finditer(text):
            symbol = piece.group()
            # An opening bracket starts a level of its own.
            if symbol in closing:
                starts.append(piece.start())
                levels.append([symbol])
                continue
            # A closing bracket turns its valid level into one value of the parent.
            if symbol in ("]", "}"):
                starts.pop()
                decoder.decode("".join(levels.pop()) + symbol)
                symbol = "null"
            # The outermost bracket is closed, so nothing is cut off.
            if not levels:
                return []
            levels[-1].append(symbol)

        for level in levels[:-1]:
            decoder.decode("".join(level) + "null" + closing[level[0]])
    except ValueError:
        return []

    innermost = "".join(levels[-1])
    for ending in _JSON_ENDINGS:
        with contextlib.suppress(ValueError):
            decoder.decode(innermost + ending + closing[innermost[0]])
            return starts
    return []


def _drop_unstackable_labels(
    boxes: list[Any], labels: list[Any]
) -> tuple[list[Any], list[Any]]:
    """Drop list labels that cannot share an array of class names with the others.

    Labels that are not lists win when the response holds any. Otherwise the first
    list that NumPy can stack sets the shape, and lists of another shape are skipped.
    A tuple, which a Python-style response can hold, counts as a list.

    Args:
        boxes: One box per detection.
        labels: One label per detection, as the response holds it.

    Returns:
        The boxes and labels that remain, still aligned.

    Example:
        ```pycon
        >>> _drop_unstackable_labels([1, 2], ["cat", ["dog"]])
        ([1], ['cat'])
        >>> _drop_unstackable_labels([1, 2], [["cat"], ["dog"]])
        ([1, 2], [['cat'], ['dog']])
        >>> _drop_unstackable_labels([1, 2], [["cat", "pet"], ["dog"]])
        ([1], [['cat', 'pet']])

        ```
    """
    shapes: dict[int, tuple[int, ...]] = {}
    for index, label in enumerate(labels):
        if not isinstance(label, (list, tuple)):
            shapes[index] = ()
            continue
        try:
            # Wrap the label, because the detection axis counts towards NumPy's limit.
            shapes[index] = np.asarray([label], dtype=str).shape[1:]
        except ValueError:
            # Ragged or too deeply nested labels fail even without their siblings.
            continue
    if not shapes:
        return [], []
    # A single value is the expected form, so list labels never displace one.
    shape = () if () in shapes.values() else next(iter(shapes.values()))
    kept = [index for index, candidate in shapes.items() if candidate == shape]
    return [boxes[index] for index in kept], [labels[index] for index in kept]


def _recover_lists_before_cut(text: str, start: int) -> dict[int, list[Any]]:
    """Recover the complete items of every JSON list that the end of the text cuts off.

    Validate that the text from `start` is a JSON prefix, then read items individually.
    The decoder consumes strings whole and never treats their braces as item boundaries.

    Args:
        text: Raw model response.
        start: Index of the outermost cut-off list.

    Returns:
        Complete items of each cut-off list by the index of its opening bracket. Empty
        when the text from `start` is not a truncated JSON list.

    Example:
        ```pycon
        >>> _recover_lists_before_cut('Boxes: [{"n": 1}, {"tags": ["a", "b', 7)
        {7: [{'n': 1}], 27: ['a']}

        ```
    """
    decoder = json.JSONDecoder()
    open_brackets = [start + index for index in _open_json_brackets(text[start:])]
    lists: dict[int, list[Any]] = {}
    # The items of a list end where the next open bracket starts its unfinished item.
    for opening, stop in zip(open_brackets, [*open_brackets[1:], len(text)]):
        if text[opening] != "[":
            continue
        items = lists[opening] = []
        position = _skip_json_whitespace(text, opening + 1)
        while position < stop:
            try:
                item, position = decoder.raw_decode(text, position)
            except (ValueError, RecursionError):
                break
            position = _skip_json_whitespace(text, position)
            # An item before anything but a comma is a number that the cut shortened.
            if position < len(text) and text[position] != ",":
                break
            items.append(item)
            position = _skip_json_whitespace(text, position + 1)
    return lists


def _skip_json_whitespace(text: str, position: int) -> int:
    """Return the index of the first character from `position` that is not a blank.

    Example:
        ```pycon
        >>> _skip_json_whitespace("[ 1]", 1)
        2

        ```
    """
    blanks = _JSON_WHITESPACE.match(text, position)
    return position if blanks is None else blanks.end()


def _recover_items_before_cut(text: str) -> list[Any] | None:
    """Recover complete top-level items preceding a cut in a JSON list.

    Args:
        text: Text that starts with the list.

    Returns:
        Complete items from the list, or `None` if the text is not a truncated
        JSON list.

    Example:
        ```pycon
        >>> _recover_items_before_cut('[{"n": 1}, {"n": 2}, {"meta": {"n": 3}')
        [{'n': 1}, {'n': 2}]

        ```
    """
    if not text.startswith("["):
        return None
    return _recover_lists_before_cut(text, start=0).get(0)


def _decode_lone_objects(text: str, box_key: str) -> list[dict[str, Any]]:
    r"""Decode a model response that is nothing but detection objects.

    Blanks, commas and code fences may stand around the objects, and a truncated
    response may end inside one more JSON object. With any other content, an object
    can be an example of the format, so none is read.

    Args:
        text: Raw model response.
        box_key: Key that marks a detection object, such as `bbox_2d`.

    Returns:
        Complete objects in response order, or an empty list when the response holds
        anything else.

    Example:
        ```pycon
        >>> cat = '{"box_2d": [1, 2, 3, 4], "label": "cat"}'
        >>> _decode_lone_objects(f"```json\n{cat}\n```", "box_2d")
        [{'box_2d': [1, 2, 3, 4], 'label': 'cat'}]
        >>> _decode_lone_objects(f"Format: {cat}", "box_2d")
        []

        ```
    """
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    position = 0
    while opening := _NEXT_OBJECT.match(text, position):
        try:
            item, position = decoder.raw_decode(text, opening.end())
        except (ValueError, RecursionError):
            # Cut off, malformed, an oversized integer or too deep nesting.
            rest = text[opening.end() :].rstrip()
            # A reply can close its code fence after the cut.
            rest = rest.removesuffix("```").rstrip()
            return objects if _open_json_brackets(rest) else []
        # An object without a box, or text glued to its closing fence, is no answer.
        if box_key not in item or _FENCE_WITH_TEXT.match(text, position):
            return []
        objects.append(item)
    return objects if _OBJECTS_END.fullmatch(text, position) else []


def from_qwen_2_5_vl(
    result: str,
    input_wh: tuple[int, int],
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None, npt.NDArray[Any]]:
    """Parse and rescale bounding boxes and class labels from Qwen-2.5-VL JSON output.

    The JSON is expected to be enclosed in triple backticks with the format:
      ```json
      [
          {"bbox_2d": [x1, y1, x2, y2], "label": "some class name"},
          ...
      ]
      ```

    A list held by another object, such as `{"detections": [...]}`, is accepted too.
    Without a list, detection objects are read only when the response is nothing
    else, apart from code fences. In any other text they can be an example of the
    format, so they are skipped.

    A truncated JSON list yields every complete detection before the cut. So do
    truncated lone objects, unless the cut-off one holds a list of detections. Items
    are skipped if they lack a four-coordinate box or any coordinate is non-finite
    before or after scaling, and if their label is a list that cannot share an array
    with the other labels.

    Args:
        result: String containing Qwen-2.5-VL JSON bounding box and label data.
        input_wh: Width and height of the coordinate space where boxes
            are normalized.
        resolution_wh: Target width and height to scale bounding boxes.
        classes: Optional list of valid class names to filter results. If provided,
            only boxes with a single label in this list are returned. A list
            containing exactly one label is treated as that label.

    Returns:
        A tuple of `(xyxy, class_id, class_name)` where `xyxy` has shape
            `(N, 4)` and `class_id` is an optional array of shape `(N,)`.
            `class_name` has shape `(N,)` for scalar names. Without a class
            filter, compatible list labels retain their trailing dimensions.

    Raises:
        ValueError: If `input_wh` or `resolution_wh` is not a tuple of two
            positive integers, or a dimension is too large to convert to a finite
            float.
    """
    in_w, in_h = _validate_resolution(input_wh, name="input_wh")
    out_w, out_h = _validate_resolution(resolution_wh)

    response = result.strip()
    # Decode from the detection array itself so Markdown fences and backticks
    # inside JSON strings never become payload delimiters.
    # Ignore the final fence before choosing between enclosing and nested arrays.
    payload = response.removesuffix("```").rstrip()
    start = _find_qwen_detection_array(payload)
    text = payload[start:].strip()

    # Recovery reads the unsliced response first: the last closing bracket can
    # belong to an unfinished box rather than the outer array.
    unsliced = text
    end = text.rfind("]")
    if end != -1:
        text = text[: end + 1].strip()

    try:
        data, _ = json.JSONDecoder().raw_decode(unsliced)
    except RecursionError:
        # Decoding the cut-off item would exceed the same depth limit, so it is
        # dropped before the items in front of it are decoded.
        data = _recover_items_before_cut(unsliced)
    except ValueError:
        # Recover complete top-level items before trying legacy malformed JSON repair.
        repaired = _recover_items_before_cut(unsliced)
        if repaired is None:
            repaired = recover_truncated_qwen_2_5_vl_response(unsliced)
        if repaired is None:
            repaired = recover_truncated_qwen_2_5_vl_response(text)
        if repaired is not None:
            data = repaired
        else:
            # A Python-style list may be followed by prose with more brackets.
            # Try each closing bracket until a complete literal is found.
            data = None
            for match in re.finditer(r"\]", text):
                try:
                    data = ast.literal_eval(text[: match.end()])
                    break
                except (ValueError, SyntaxError, TypeError):
                    continue
                except (MemoryError, RecursionError):
                    # Every longer slice would exceed the same parser limit.
                    break

    # Without a list of detections, the response can still be lone objects.
    if not (
        # Recovery of a malformed array can return a value that is not a list.
        isinstance(data, list)
        # An array can also be a field of a lone object, such as its tags.
        and any(isinstance(item, dict) and "bbox_2d" in item for item in data)
    ):
        data = _decode_lone_objects(response, "bbox_2d")

    boxes_list = []
    labels_list = []

    for item in data:
        if not isinstance(item, dict) or "bbox_2d" not in item or "label" not in item:
            continue
        box = _as_finite_box(item["bbox_2d"])
        if box is None:
            continue
        label = item["label"]
        if classes is not None:
            # Normalize each single name before comparing its shape with siblings.
            while isinstance(label, (list, tuple)) and len(label) == 1:
                label = label[0]
            if isinstance(label, (list, tuple)):
                continue
        boxes_list.append(box)
        labels_list.append(label)

    if classes is None:
        boxes_list, labels_list = _drop_unstackable_labels(boxes_list, labels_list)
    if not boxes_list:
        return (np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,), dtype=str))

    xyxy = np.array(boxes_list, dtype=float)
    class_name = np.array(labels_list, dtype=str)

    with np.errstate(over="ignore", invalid="ignore"):
        xyxy = xyxy / [in_w, in_h, in_w, in_h]
        xyxy = xyxy * [out_w, out_h, out_w, out_h]

    # An oversized resolution can leave an object array; keep the result numeric.
    xyxy = np.asarray(xyxy, dtype=float)
    # Scaling can overflow finite coordinates. Keep the same rows in both arrays.
    finite = np.isfinite(xyxy).all(axis=1)
    if not finite.all():
        if not finite.any():
            return (np.empty((0, 4)), np.empty(0, dtype=int), np.empty(0, dtype=str))
        xyxy = xyxy[finite]
        class_name = class_name[finite]

    class_id = None

    if classes is not None:
        xyxy, class_name, class_id = _filter_by_classes(xyxy, class_name, classes)

    return xyxy, class_id, class_name


def from_qwen_3_vl(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None, npt.NDArray[Any]]:
    """Parse and scale bounding boxes from Qwen-3-VL style JSON output.

    Args:
        result: String containing the Qwen-3-VL JSON output.
        resolution_wh: Target resolution `(width, height)` to scale bounding boxes.
        classes: Optional list of valid classes to filter results.

    Returns:
        A tuple of `(xyxy, class_id, class_name)` where `xyxy` is an array of
            shape `(N, 4)` in `(x_min, y_min, x_max, y_max)` format scaled to
            `resolution_wh`, `class_id` is an optional array of class indices,
            and `class_name` is an array of class names.
    """
    return from_qwen_2_5_vl(
        result=result,
        input_wh=(1000, 1000),
        resolution_wh=resolution_wh,
        classes=classes,
    )


def _deepseek_box_tokens(blob: str) -> Iterator[list[str]]:
    """Yield coordinates from direct box items without flattening nested lists.

    A malformed token can invalidate the whole response as JSON. Track brackets
    instead so each sibling goes through numeric validation independently.

    Args:
        blob: Contents of one DeepSeek detection tag.

    Yields:
        Comma-separated tokens for one box at a time.

    Example:
        ```pycon
        >>> list(_deepseek_box_tokens("[null, [1,2,3,4]]"))
        [['1', '2', '3', '4']]

        ```
    """
    stack: list[re.Match[str]] = []
    for token in _ARRAY_TOKENS.finditer(blob):
        symbol = token.group()
        if symbol in ("[", "{"):
            stack.append(token)
            continue
        if symbol not in ("]", "}") or not stack:
            continue
        opening = stack.pop()
        if symbol != "]" or opening.group() != "[":
            continue
        # Accept a standalone box or a direct child of the outer array only.
        if len(stack) > 1:
            continue
        if stack and stack[0].group() != "[":
            continue
        contents = blob[opening.end() : token.start()]
        if "[" not in contents:
            yield contents.split(",")


def from_deepseek_vl_2(
    result: str, resolution_wh: tuple[int, int], classes: list[str] | None = None
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None, npt.NDArray[Any]]:
    """Parse bounding boxes from deepseek-vl2-formatted text, scale them to the
    specified resolution, and optionally filter by classes.

    The DeepSeek-VL2 output typically contains pairs of <|ref|> ... <|/ref|> labels
    and <|det|> ... <|/det|> bounding box definitions. Each <|det|> section may
    contain one or more bounding boxes in the form [[x1, y1, x2, y2], [x1, y1, x2, y2], ...]
    (scaled to 0..999). For example:

    ```
    <|ref|>The giraffe at the back<|/ref|><|det|>[[580, 270, 999, 904]]<|/det|><|ref|>The giraffe at the front<|/ref|><|det|>[[26, 31, 632, 998]]<|/det|><|end▁of▁sentence|>
    ```

    Items that lack four coordinates or contain coordinates that do not convert to
    finite `float64` values or overflow `float32` after scaling are skipped.

    Args:
        result: String containing deepseek-vl2-formatted locations and labels.
        resolution_wh: Tuple (width, height) to which we scale the box coordinates.
        classes: Optional list of valid class names. If provided, boxes and labels not
            in this list are filtered out.

    Returns:
        A tuple of `(xyxy, class_id, class_name)` where `xyxy` is an array of
            shape `(n, 4)` in format `[x1, y1, x2, y2]`, `class_id` is an
            optional array of shape `(n,)` with class indices, and `class_name`
            is an array of shape `(n,)` with class labels. When the input
            contains no detections (or all are filtered by `classes`), `xyxy`
            has shape `(0, 4)` and `class_id` is an empty integer array.
    """  # noqa: E501

    width, height = _validate_resolution(resolution_wh)
    label_segments = re.findall(r"<\|ref\|>(.*?)<\|/ref\|>", result, flags=re.S)
    detection_segments = re.findall(r"<\|det\|>(.*?)<\|/det\|>", result, flags=re.S)

    if len(label_segments) != len(detection_segments):
        raise ValueError(
            f"Number of ref tags ({len(label_segments)}) "
            f"and det tags ({len(detection_segments)}) in the result must be equal."
        )

    xyxy_list: list[npt.NDArray[np.float64]] = []
    class_name_list: list[str] = []
    for label, detection_blob in zip(label_segments, detection_segments):
        current_class_name = label.strip()
        for parts in _deepseek_box_tokens(detection_blob):
            parsed_box = _as_finite_box(parts)
            if parsed_box is None:
                continue
            xyxy_list.append(parsed_box)
            class_name_list.append(current_class_name)

    class_name = np.asarray(class_name_list)
    if xyxy_list:
        # Tiny finite coordinates may round to zero even with strict caller settings.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            scaled = np.asarray(xyxy_list) / 999.0 * [width, height, width, height]
            xyxy = np.asarray(scaled, dtype=np.float32)
        finite = np.isfinite(xyxy).all(axis=1)
        if not finite.all():
            xyxy = xyxy[finite]
            class_name = class_name[finite]
    else:
        xyxy = np.empty((0, 4), dtype=np.float32)

    if class_name.size == 0:
        class_name = np.array([], dtype=object)

    if classes is not None:
        xyxy, class_name, class_id = _filter_by_classes(xyxy, class_name, classes)
    else:
        class_id = _class_ids_by_sorted_name(class_name)

    return xyxy, class_id, class_name


def _florence_2_sequence(value: Any, name: str) -> list[Any] | npt.NDArray[Any]:
    """Read Florence-2 sequence fields and check that labels are one-dimensional.

    Args:
        value: Raw field value from a Florence-2 task payload.
        name: Field name included in error messages.

    Returns:
        The original label array or a list of entries from `value`.

    Raises:
        ValueError: If `value` is a string, bytes, a mapping, or not iterable,
            or if a label contains a nested sequence.

    Example:
        ```pycon
        >>> _florence_2_sequence((1, 2, 3), "bboxes")
        [1, 2, 3]

        ```
    """
    # Iterating a mapping would substitute its keys for the field values.
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(
            f"Expected {name} to be a sequence of items, got {type(value)}."
        )
    is_label_field = name in ("labels", "bboxes_labels")
    items: list[Any] | npt.NDArray[Any]
    if is_label_field and isinstance(value, (np.ndarray, array.array, memoryview)):
        # Rebuilding an array from its elements can stringify numbers or narrow text.
        # Subclasses such as masked arrays and chararrays change values and
        # comparisons, so keep the plain array that 0.34.1 returned.
        items = np.asarray(value)
        if items.ndim != 1 or any(
            not isinstance(label, tuple) and np.ndim(label) != 0 for label in items
        ):
            raise ValueError(f"Expected {name} to be a sequence of scalar labels.")
        return items
    try:
        items = list(value)
    except TypeError as exc:
        raise ValueError(
            f"Expected {name} to be a sequence of items, got {type(value)}."
        ) from exc
    if is_label_field:
        for label in items:
            # A mapping entry is a zero-dimensional object that stays aligned.
            if np.ndim(label) != 0:
                raise ValueError(f"Expected {name} to be a sequence of scalar labels.")
    return items


def _as_florence_2_coordinates(value: Any) -> npt.NDArray[np.float64] | None:
    """Convert real Florence-2 coordinates without discarding imaginary values.

    Mask detection covers NumPy masked arrays (including `np.ma.masked` and 0-D
    arrays) passed directly, nested in lists or tuples up to NumPy's depth limit,
    or stored in object array cells. This covers stored items of subclasses such
    as namedtuples. Other containers and custom iteration, indexing or array
    protocols have no such guarantee.

    Args:
        value: Raw box, quadrilateral, or polygon coordinates from the model.

    Returns:
        The converted array, or `None` if coordinates have a nonzero imaginary part,
            are masked or cannot convert. Complex values with zero imaginary part
            convert to their real part with a deprecation warning. The caller
            validates shape and finiteness.

    Example:
        ```pycon
        >>> _as_florence_2_coordinates([1, 2]).tolist()
        [1.0, 2.0]
        >>> _as_florence_2_coordinates([1 + 2j, 2]) is None
        True

        ```
    """
    try:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            if has_masked_values(value):
                return None
            coordinates = np.asarray(value)
            if reports_mask(value):
                return None
            if coordinates.dtype.kind in "OSUc":
                # Object and text inference can conceal complex scalar types, and a
                # complex array holds them directly. Read every element on its own.
                elements, is_deprecated_type = unwrap_legacy_real_elements(
                    value, python_complex=True
                )
                # A complex value left over has a nonzero imaginary part.
                if any(
                    isinstance(element, (complex, np.complexfloating))
                    for element in elements.flat
                ):
                    return None
                if is_deprecated_type:
                    warn_deprecated(
                        "Complex Florence-2 coordinates with zero imaginary part are "
                        "deprecated in `0.34.2` and will be skipped from `0.37.0`. "
                        "Pass real numbers instead."
                    )
                value = elements
            # Cast the original values to preserve conversion of mixed real inputs.
            return np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError, np.ma.MaskError):
        return None


def _florence_2_valid_labels(
    labels: list[Any] | npt.NDArray[Any], indices: list[int]
) -> npt.NDArray[Any]:
    """Keep the supplied array dtype or infer it from surviving list entries.

    Example:
        ```pycon
        >>> labels = np.array(["cat", 7], dtype=object)
        >>> _florence_2_valid_labels(labels, [1]).tolist()
        [7]

        ```
    """
    if isinstance(labels, np.ndarray):
        return labels[indices]
    return np.asarray([labels[index] for index in indices])


def _florence_2_boxes_and_labels(
    raw_boxes: Any,
    labels: list[Any] | npt.NDArray[Any] | None = None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[Any] | None]:
    """Validate Florence-2 bounding boxes and keep any paired labels aligned.

    Boxes that are malformed, non-finite, or overflow `float32` are skipped together
    with their corresponding label.

    Args:
        raw_boxes: Raw `bboxes` field from a Florence-2 task payload.
        labels: Validated labels paired 1:1 with `raw_boxes`, or `None` for
            unlabeled region proposals.

    Returns:
        Tuple of `(xyxy, labels)` where `xyxy` has shape `(n, 4)` and `float32` dtype.

    Raises:
        ValueError: If `raw_boxes` is not a sequence or a provided label list has
            a different length.

    Example:
        ```pycon
        >>> boxes, labels = _florence_2_boxes_and_labels([[1, 2, 3, 4]], ["cat"])
        >>> boxes.tolist(), labels.tolist()
        ([[1.0, 2.0, 3.0, 4.0]], ['cat'])

        ```
    """
    box_list = _florence_2_sequence(raw_boxes, "bboxes")
    if labels is not None and len(box_list) != len(labels):
        raise ValueError(
            f"Expected equal numbers of boxes ({len(box_list)}) and "
            f"labels ({len(labels)})."
        )

    valid_boxes: list[npt.NDArray[np.float32]] = []
    valid_indices: list[int] = []
    for index, raw_box in enumerate(box_list):
        parsed = _as_florence_2_coordinates(raw_box)
        if parsed is None or parsed.shape != (4,) or not np.isfinite(parsed).all():
            continue
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            box_f32 = parsed.astype(np.float32)
        if not np.isfinite(box_f32).all():
            continue
        valid_boxes.append(box_f32)
        if labels is not None:
            valid_indices.append(index)

    xyxy = np.stack(valid_boxes) if valid_boxes else np.empty((0, 4), dtype=np.float32)
    label_array = None
    if labels is not None:
        label_array = _florence_2_valid_labels(labels, valid_indices)
    return xyxy, label_array


def _florence_2_ocr_quads_and_labels(
    raw_quads: Any,
    raw_labels: Any,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[Any], npt.NDArray[np.float32]]:
    """Validate Florence-2 OCR quadrilaterals and keep their labels aligned.

    Quads that cannot convert to eight finite `float32` coordinates are skipped
    together with their paired label.

    Args:
        raw_quads: Raw `quad_boxes` field from `<OCR_WITH_REGION>`.
        raw_labels: Raw `labels` field paired 1:1 with `raw_quads`.

    Returns:
        Tuple of `(xyxy, labels, xyxyxyxy)` with shapes `(n, 4)`, `(n,)`, and
        `(n, 4, 2)`.

    Raises:
        ValueError: If `raw_quads` or `raw_labels` is not a sequence or their lengths
            differ.

    Example:
        ```pycon
        >>> xyxy, labels, quads = _florence_2_ocr_quads_and_labels(
        ...     [[2, 2, 6, 4, 5, 6, 1, 5]], ["text"]
        ... )
        >>> xyxy.tolist(), labels.tolist(), quads.shape
        ([[1.0, 2.0, 6.0, 6.0]], ['text'], (1, 4, 2))

        ```
    """
    quad_list = _florence_2_sequence(raw_quads, "quad_boxes")
    label_list = _florence_2_sequence(raw_labels, "labels")
    if len(quad_list) != len(label_list):
        raise ValueError(
            f"Expected equal numbers of quad_boxes ({len(quad_list)}) and "
            f"labels ({len(label_list)})."
        )

    valid_xyxy: list[npt.NDArray[np.float32]] = []
    valid_quads: list[npt.NDArray[np.float32]] = []
    valid_indices: list[int] = []
    for index, raw_quad in enumerate(quad_list):
        quad = _as_florence_2_coordinates(raw_quad)
        if quad is None:
            continue
        if quad.shape not in ((8,), (4, 2)) or not np.isfinite(quad).all():
            continue
        quad = quad.reshape(4, 2)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            quad_f32 = quad.astype(np.float32)
        if not np.isfinite(quad_f32).all():
            continue
        valid_quads.append(quad_f32)
        valid_xyxy.append(np.asarray(polygon_to_xyxy(quad_f32), dtype=np.float32))
        valid_indices.append(index)

    labels = _florence_2_valid_labels(label_list, valid_indices)
    if not valid_quads:
        return (
            np.empty((0, 4), dtype=np.float32),
            labels,
            np.empty((0, 4, 2), dtype=np.float32),
        )
    return np.stack(valid_xyxy), labels, np.stack(valid_quads)


def _florence_2_segmentation_parts(
    polygons_of_instance: Any,
) -> list[npt.NDArray[np.int32]]:
    """Extract valid rounded `int32` polygon parts for one Florence-2 instance.

    Parts that are malformed, have odd coordinate counts, fewer than
    `MIN_POLYGON_POINT_COUNT` vertices, non-finite values, or coordinates outside
    `int32` range after rounding are skipped.

    Args:
        polygons_of_instance: Polygon parts as flat coordinates, `(k, 2)`
            point pairs, or `(k, 1, 2)` or `(1, k, 2)` OpenCV contours.

    Returns:
        List of `(k, 2)` `int32` vertex arrays ready for mask rasterization.

    Example:
        ```pycon
        >>> _florence_2_segmentation_parts([[1.4, 2.6, 3.0, 2.0, 3.0, 4.0]])
        [array([[1, 3],
               [3, 2],
               [3, 4]], dtype=int32)]

        ```
    """
    if isinstance(polygons_of_instance, (str, bytes)):
        return []
    try:
        part_iter = iter(polygons_of_instance)
    except TypeError:
        return []

    int32_info = np.iinfo(np.int32)
    polygons: list[npt.NDArray[np.int32]] = []
    for part in part_iter:
        if isinstance(part, (str, bytes)):
            continue
        coords = _as_florence_2_coordinates(part)
        if coords is None:
            continue
        # Every layout is read row-major as x, y pairs (flat lists, `(k, 2)` pairs,
        # OpenCV contours), as 0.34.1 did; an odd count has no pairing.
        if coords.size % 2 != 0:
            continue
        coords = coords.reshape(-1, 2)
        # Reject too-short or non-finite parts before rounding/casting to int32 so
        # malformed coordinates never emit RuntimeWarning or wrap to INT32_MIN.
        if len(coords) < MIN_POLYGON_POINT_COUNT or not np.isfinite(coords).all():
            continue
        rounded = np.round(coords)
        if (rounded < int32_info.min).any() or (rounded > int32_info.max).any():
            continue
        polygons.append(rounded.astype(np.int32))
    return polygons


def from_florence_2(
    result: dict[str, Any], resolution_wh: tuple[int, int]
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
]:
    """
    Parse results from the Florence 2 multi-model model.
    https://huggingface.co/microsoft/Florence-2-large

    For `<REFERRING_EXPRESSION_SEGMENTATION>` and `<REGION_TO_SEGMENTATION>`, each
    entry of `result["polygons"]` is one instance whose polygons are merged into a
    single mask and a single box. Polygons with fewer than three vertices or with
    malformed, masked, non-finite or out-of-range coordinates (`int32` after rounding)
    are ignored. An instance left without any usable polygon is skipped.

    Boxes and OCR quadrilaterals with malformed, masked, non-finite or
    `float32`-overflowing coordinates are skipped together with their paired labels.
    Empty results preserve the documented `(0, 4)` and `(0, 4, 2)` shapes.

    Mask detection covers NumPy masked arrays passed directly, nested in lists
    or tuples (including namedtuples), or stored in object array cells. Other
    containers and custom iteration, indexing or array protocols are outside
    this guarantee.

    Required labels must form a one-dimensional sequence, not a mapping. A
    `None` entry keeps its position, but the sequence itself cannot be `None`.

    Args:
        result: dict containing the model output
        resolution_wh: (output_width, output_height) to which we rescale the boxes.

    Returns:
        A tuple of `(xyxy, labels, masks, obb_boxes)` where `xyxy` is an array
            of shape `(n, 4)` in format `[x1, y1, x2, y2]`, `labels` is an
            optional array of shape `(n,)` with class labels, `masks` is an
            optional array of shape `(n, h, w)` with segmentation masks, and
            `obb_boxes` is an optional array of shape `(n, 4, 2)` with oriented
            bounding boxes.

    Raises:
        ValueError: If the top-level Florence 2 payload has multiple tasks.
        ValueError: If a task payload is malformed.
    """
    if len(result) != 1:
        raise ValueError(f"Expected result with a single element. Got: {result}")
    task = next(iter(result.keys()))
    if task not in SUPPORTED_TASKS_FLORENCE_2:
        raise ValueError(
            f"{task} not supported. Supported tasks are: {SUPPORTED_TASKS_FLORENCE_2}"
        )
    result = result[task]

    if task in ["<OD>", "<CAPTION_TO_PHRASE_GROUNDING>", "<DENSE_REGION_CAPTION>"]:
        label_list = _florence_2_sequence(result["labels"], "labels")
        xyxy, labels = _florence_2_boxes_and_labels(result["bboxes"], label_list)
        return xyxy, labels, None, None

    if task == "<REGION_PROPOSAL>":
        # provides labels, but they are ["", "", "", ...]
        xyxy, _ = _florence_2_boxes_and_labels(result["bboxes"])
        return xyxy, None, None, None

    if task == "<OCR_WITH_REGION>":
        xyxy, labels, xyxyxyxy = _florence_2_ocr_quads_and_labels(
            result["quad_boxes"], result["labels"]
        )
        return xyxy, labels, None, xyxyxyxy

    if task in ["<REFERRING_EXPRESSION_SEGMENTATION>", "<REGION_TO_SEGMENTATION>"]:
        width, height = map(int, resolution_wh)
        xyxy_list: list[npt.NDArray[Any]] = []
        masks_list: list[npt.NDArray[Any]] = []
        # Each entry of `result["polygons"]` is one instance, split into several
        # polygons when the object is not a single connected region. The parts are
        # merged so that every instance becomes exactly one detection.
        for polygons_of_instance in result["polygons"]:
            # The original Florence-2 processor returns float vertices, usually
            # between whole pixels; round them like the dataset loaders do, since
            # truncating shifts the mask and box up and to the left by up to a pixel.
            # Unusable parts are skipped so they never widen the box or raise.
            polygons = _florence_2_segmentation_parts(polygons_of_instance)
            if not polygons:
                continue
            mask = np.zeros((height, width), dtype=bool)
            for polygon in polygons:
                np.logical_or(mask, polygon_to_mask(polygon, (width, height)), out=mask)
            masks_list.append(mask)
            xyxy_list.append(polygon_to_xyxy(np.concatenate(polygons)))
            # per-instance labels also provided, but they are ["", "", "", ...]
            # when we figure out how to set class names, build them next to
            # `xyxy_list` so that skipped instances do not shift the alignment
        xyxy = np.array(xyxy_list, dtype=np.float32).reshape(-1, 4)
        # an empty list must still honour the documented `(n, h, w)` shape
        masks = (
            np.stack(masks_list)
            if masks_list
            else np.zeros((0, height, width), dtype=bool)
        )
        return xyxy, None, masks, None

    if task == "<OPEN_VOCABULARY_DETECTION>":
        # Also has "polygons" and "polygons_labels", but they don't seem to be used
        label_list = _florence_2_sequence(result["bboxes_labels"], "bboxes_labels")
        xyxy, labels = _florence_2_boxes_and_labels(result["bboxes"], label_list)
        return xyxy, labels, None, None

    if task in ["<REGION_TO_CATEGORY>", "<REGION_TO_DESCRIPTION>"]:
        if not isinstance(result, str):
            raise ValueError(f"Expected string as {task} result, got {type(result)}")

        if result == "No object detected.":
            return np.empty((0, 4), dtype=np.float32), np.array([]), None, None

        pattern = re.compile(r"<loc_(\d+)><loc_(\d+)><loc_(\d+)><loc_(\d+)>")
        match = pattern.search(result)
        if match is None:
            raise ValueError(
                f"Expected string to end in location tags, but got {result}"
            )

        w, h = _validate_resolution(resolution_wh)
        scale = [int.__float__(w), int.__float__(h), int.__float__(w), int.__float__(h)]
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            scaled = np.array([match.groups()], dtype=np.float64) * scale / 1000.0
            xyxy = scaled.astype(np.float32)
        if not np.isfinite(xyxy).all():
            return np.empty((0, 4), dtype=np.float32), np.array([]), None, None
        result_string = result[: match.start()]
        labels = np.array([result_string])
        return xyxy, labels, None, None

    raise RuntimeError(f"Unimplemented task: {task}")


def _is_valid_gemini_box(box: Any, resolution_wh: tuple[int, int]) -> bool:
    """Tell whether a Gemini box has finite coordinates after scaling.

    Args:
        box: The raw `box_2d` value of one response item.
        resolution_wh: Output image width and height.

    Returns:
        `True` when four float-convertible coordinates remain finite after scaling.
    """
    coordinates = _as_finite_box(box)
    if coordinates is None:
        return False
    width, height = resolution_wh
    # Match denormalization so an overflowing item is filtered before assembly.
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = coordinates * (np.array([height, width, height, width]) / 1000)
    return bool(np.isfinite(scaled).all())


def _valid_gemini_items(
    data: Iterable[Any], resolution_wh: tuple[int, int]
) -> Iterator[dict[str, Any]]:
    """Yield labeled Gemini items with valid boxes in response order.

    Args:
        data: Decoded Gemini response items.
        resolution_wh: Output image width and height for overflow validation.

    Yields:
        The original dict for each item whose box stays finite after scaling.

    Example:
        ```pycon
        >>> item = {"box_2d": [0, 0, 100, 100], "label": "cat"}
        >>> [entry["label"] for entry in _valid_gemini_items([{}, item], (640, 480))]
        ['cat']

        ```
    """
    for item in data:
        # Keep a labeled item whose box stays finite after scaling to the image.
        if (
            # Only objects carry the keys; other entries would break the lookups below.
            isinstance(item, dict)
            # The two fields a detection needs: where it is and what it is.
            and "box_2d" in item
            and "label" in item
            # Four finite numbers once scaled; it scales the box, so it runs last.
            and _is_valid_gemini_box(item["box_2d"], resolution_wh)
        ):
            yield item


def _strip_gemini_json_fence(result: str) -> str:
    """Unwrap the JSON payload of a Gemini response from its markdown fence.

    Args:
        result: Raw response text, which may wrap its JSON in a ```json fence.

    Returns:
        The contents of the first ```json fence, stripped of surrounding
            whitespace, or `result` unchanged when the response carries no fence.
    """
    lines = result.splitlines()
    for index, line in enumerate(lines):
        if line == "```json":
            fenced = "\n".join(lines[index + 1 :])
            return fenced.split("```")[0].strip()

    return result


def _recover_gemini_json_objects(text: str) -> list[Any]:
    """Salvage individual JSON objects from a malformed Gemini JSON array.

    At brace depth 0, decodes complete `{...}` objects with
    `json.JSONDecoder.raw_decode`, preserving braces inside JSON string values.
    Malformed or truncated objects are stepped through by brace depth so nested
    objects are not promoted and later valid entries can still be recovered.

    Args:
        text: The (fence-stripped) response text that failed `json.loads`.

    Returns:
        The list of successfully parsed objects, which may be empty.
    """
    decoder = json.JSONDecoder()
    objects: list[Any] = []
    depth = 0
    index = 0
    while index < len(text):
        char = text[index]
        if char == '"' and depth == 0:
            # Skip complete standalone JSON string entries (followed by a delimiter)
            # so unmatched braces inside them cannot skew depth tracking.
            try:
                _, end = decoder.raw_decode(text, index)
            except ValueError:
                end = -1
            if end != -1 and text[end:].lstrip()[:1] in ("", ",", "]"):
                index = end
                continue
        if char == "{":
            if depth == 0:
                try:
                    parsed, end = decoder.raw_decode(text, index)
                except (ValueError, RecursionError):
                    depth = 1
                    index += 1
                    continue
                if isinstance(parsed, dict):
                    objects.append(parsed)
                index = end
                continue
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
        index += 1
    return objects


def _recover_gemini_boxes_payload(text: str) -> dict[str, Any] | None:
    """Salvage the `boxes` array from a malformed Gemini structured response.

    :func:`~supervision.detection.inference.vlm._recover_gemini_json_objects` collects
    `{...}` spans that balance at depth 0, so
    it recovers nothing from a truncated `{"boxes": [...` response: the wrapper's own
    brace never closes, the scan never returns to depth 0, and every detection stays
    nested inside it. Slicing the text down to the `boxes` array first puts those
    detections back at depth 0, where the shared scanner can reach them.

    Args:
        text: The (fence-stripped) response text that failed `json.loads`.

    Returns:
        A payload dict holding the recovered detections, or `None` when the `boxes`
            array cannot be located.
    """
    key_index = text.find('"boxes"')
    if key_index == -1:
        return None

    array_index = text.find("[", key_index)
    if array_index == -1:
        return None

    return {"boxes": _recover_gemini_json_objects(text[array_index:])}


def _parse_gemini_json(result: str, recover: Callable[[str], Any]) -> Any:
    """Strip a Gemini response's markdown fence and decode its JSON payload.

    Shared by the Gemini parsers
    (:func:`~supervision.detection.inference.vlm.from_google_gemini_2_0`,
    :func:`~supervision.detection.inference.vlm.from_google_gemini_2_5`,
    :func:`~supervision.detection.inference.vlm.from_google_gemini_3_6`) that all
    fence-strip then `json.loads`, falling back to
    a recovery function on malformed or too deeply nested JSON - extracting it once
    keeps that strip/decode/recover sequence from drifting between callers as each
    targets a different malformed-response shape.

    Args:
        result: Raw response text, which may wrap its JSON in a ```json fence.
        recover: Called with the fence-stripped text when `json.loads` fails;
            returns the best-effort recovered payload.

    Returns:
        The decoded JSON value, or whatever `recover` returns when decoding fails.
    """
    stripped = _strip_gemini_json_fence(result)
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, RecursionError):
        return recover(stripped)


def _decode_lone_gemini_objects(text: str) -> list[dict[str, Any]]:
    """Decode a Gemini response that is nothing but detection objects.

    Objects whose label is not a string are skipped, because the parsers cannot sort
    or match every other JSON value as a class name.

    Args:
        text: Raw model response.

    Returns:
        Objects with a string label in response order, which may be none.

    Example:
        ```pycon
        >>> _decode_lone_gemini_objects('{"box_2d": [1, 2, 3, 4], "label": "cat"}')
        [{'box_2d': [1, 2, 3, 4], 'label': 'cat'}]
        >>> _decode_lone_gemini_objects('{"box_2d": [1, 2, 3, 4], "label": ["cat"]}')
        []

        ```
    """
    return [
        item
        for item in _decode_lone_objects(text, "box_2d")
        if isinstance(item.get("label"), str)
    ]


def _parse_gemini_boxes(
    items: list[dict[str, Any]],
    resolution_wh: tuple[int, int],
    classes: list[str] | None,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[np.bool_],
]:
    """Turn parsed Gemini detection items into box, class and confidence arrays.

    Shared by the Gemini parsers that speak the `box_2d`/`label` item schema, so the
    `classes` filter is evaluated exactly once per response. That single evaluation
    is handed back as `keep_mask`, flagging in input order which `items` entries
    survived the filter. Callers select their own mask representation with it -
    base64 PNG for Gemini 2.5, polygons for Gemini 3.6 - which keeps masks in
    lockstep with `xyxy`, `class_name` and `confidence` instead of each caller
    re-deriving the filter and drifting apart from this one.

    Args:
        items: Response items already narrowed to dicts holding `box_2d` and
            `label`; `confidence` is optional.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.
        classes: Optional list of valid class names. If provided, returned
            boxes/labels are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name, confidence, keep_mask)` where
            `xyxy` is an array of shape `(n, 4)` in format `[x1, y1, x2, y2]`,
            `class_id` is an array of shape `(n,)` with class indices,
            `class_name` is an array of shape `(n,)` with class labels,
            `confidence` is an optional array of shape `(n,)` with confidence
            scores, `None` when a kept item has no `confidence` (items removed by
            `classes` do not count), and `keep_mask` is a boolean array of shape
            `(len(items),)` marking the items kept by the `classes` filter.
    """
    w, h = _validate_resolution(resolution_wh)

    if not items:
        return (
            np.empty((0, 4)),
            np.array([], dtype=int),
            np.array([], dtype=str),
            np.array([], dtype=float),
            np.zeros(0, dtype=bool),
        )

    boxes_list: list[npt.NDArray[Any]] = []
    labels_list: list[str] = []

    for item in items:
        labels_list.append(item["label"])
        box = item["box_2d"]
        # Gemini bbox order is [y_min, x_min, y_max, x_max]
        absolute_box = denormalize_boxes(
            np.array([[box[1], box[0], box[3], box[2]]], dtype=np.float64),
            resolution_wh=(w, h),
            normalization_factor=1000,
        )
        boxes_list.append(_sort_box_corners(absolute_box)[0])

    xyxy = np.array(boxes_list, dtype=float)
    class_name = np.array(labels_list)
    class_id: npt.NDArray[Any]
    keep_mask: npt.NDArray[np.bool_]

    if classes is not None:
        keep_mask = _class_keep_mask(class_name, classes)
        xyxy = xyxy[keep_mask]
        class_name = class_name[keep_mask]
        # `dtype=int` matters only when every item is filtered out: an empty list
        # would otherwise make NumPy pick `float64` for an array of class indices.
        class_id = np.array([classes.index(name) for name in class_name], dtype=int)
    else:
        keep_mask = np.ones(len(items), dtype=bool)
        class_id = _class_ids_by_sorted_name(class_name)

    # Confidence is all-or-nothing like the masks, and over the same population: an
    # item dropped by `classes` must not null the scores of the items that were kept.
    kept_items = [item for item, keep in zip(items, keep_mask) if keep]
    confidence = (
        np.array([item["confidence"] for item in kept_items], dtype=float)
        if all("confidence" in item for item in kept_items)
        else None
    )
    return xyxy, class_id, class_name, confidence, keep_mask


def from_google_gemini_2_0(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any] | None, npt.NDArray[Any]]:
    """
    Parse and scale bounding boxes from Google Gemini style
    [JSON output](https://ai.google.dev/gemini-api/docs/vision?lang=python).

    The JSON is expected to be enclosed in triple backticks with the format, where
    `box_2d` is `[y_min, x_min, y_max, x_max]` normalized to 0-1000:
        ```json
        [
            {"box_2d": [y1, x1, y2, x2], "label": "some class name"},
            ...
        ]
        ```

    For example:
        ```json
        [
            {"box_2d": [10, 20, 110, 120], "label": "cat"},
            {"box_2d": [50, 100, 150, 200], "label": "dog"}
        ]
        ```

    Args:
        result: String containing the JSON snippet enclosed by triple backticks.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.
        classes: Optional list of valid class names. If provided, returned boxes/labels
            are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name)` where `xyxy` is an array of
            shape `(n, 4)` in format `[x1, y1, x2, y2]`, `class_id` is an
            optional array of shape `(n,)` with class indices, and `class_name`
            is an array of shape `(n,)` with class labels.

    """
    w, h = _validate_resolution(resolution_wh)

    data = _parse_gemini_json(result, _recover_gemini_json_objects)
    # Without a list, the response must be nothing but detection objects.
    if isinstance(data, dict):
        data = _decode_lone_gemini_objects(result)

    if not isinstance(data, list):
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,), dtype=str)

    labels = []
    xyxy_list = []

    for item in _valid_gemini_items(data, (w, h)):
        labels.append(item["label"])
        box = item["box_2d"]
        # Gemini bbox order is [y_min, x_min, y_max, x_max]
        xyxy_list.append([box[1], box[0], box[3], box[2]])

    if len(xyxy_list) == 0:
        return np.empty((0, 4)), np.empty((0,), dtype=int), np.empty((0,), dtype=str)

    xyxy = denormalize_boxes(
        np.array(xyxy_list, dtype=np.float64),
        resolution_wh=(w, h),
        normalization_factor=1000,
    )
    class_name = np.array(labels)
    class_id = None

    if classes is not None:
        xyxy, class_name, class_id = _filter_by_classes(xyxy, class_name, classes)

    return xyxy, class_id, class_name


def from_google_gemini_2_5(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
]:
    """
    Parse and scale bounding boxes and masks from Google Gemini 2.5 style
    [JSON output](https://ai.google.dev/gemini-api/docs/vision?lang=python).

    The JSON is expected to be enclosed in triple backticks with the format, where
    `box_2d` is `[y_min, x_min, y_max, x_max]` normalized to 0-1000:
        ```json
        [
            {
                "box_2d": [y1, x1, y2, x2],
                "mask": "data:image/png;base64,...",
                "label": "some class name",
                "confidence": 0.95,
            },
            ...
        ]
        ```

    Args:
        result: String containing the JSON snippet enclosed by triple backticks.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.
        classes: Optional list of valid class names. If provided, returned boxes/labels
            are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name, confidence, masks)` where
            `xyxy` is an array of shape `(n, 4)` in format `[x1, y1, x2, y2]`,
            `class_id` is an array of shape `(n,)` with class indices,
            `class_name` is an array of shape `(n,)` with class labels,
            `confidence` is an optional array of shape `(n,)` with confidence
            scores, and `masks` is an optional array of shape `(n, h, w)` with
            segmentation masks. Each mask PNG is a 0-255 probability map, kept
            where it is above `127` after resizing to its box. A box that leaves
            the image is returned as is, while its mask is cropped to the image.
    """
    w, h = _validate_resolution(resolution_wh)

    data = _parse_gemini_json(result, _recover_gemini_json_objects)
    # Without a list, the response must be nothing but detection objects.
    if isinstance(data, dict):
        data = _decode_lone_gemini_objects(result)

    empty_result = (
        np.empty((0, 4)),
        np.array([], dtype=int),
        np.array([], dtype=str),
        np.array([], dtype=float),
        None,
    )
    if not isinstance(data, list):
        return empty_result

    items = list(_valid_gemini_items(data, (w, h)))
    if not items:
        return empty_result

    xyxy, class_id, class_name, confidence, keep_mask = _parse_gemini_boxes(
        items, resolution_wh, classes
    )
    kept_items = [item for item, keep in zip(items, keep_mask) if keep]

    masks: npt.NDArray[Any] | None = None
    # Masks are all-or-nothing across the *kept* (class-filtered) detections: one
    # surviving item without a `mask` key leaves every surviving detection unmasked.
    # Checking against `kept_items` rather than the raw `items` list means a
    # class-filtered-out item that lacks a mask no longer nulls masks it never
    # contributed to. The `kept_items and` guard preserves the pre-existing
    # all-filtered-out contract (`masks=None`, not an empty array) — `all()` over
    # an empty `kept_items` is vacuously True and would otherwise wrongly enter the
    # decode branch below.
    if kept_items and all("mask" in item for item in kept_items):
        masks_list: list[npt.NDArray[Any]] = []
        # Exactly one append per kept item - including on every failure path below -
        # is what keeps `masks_list` index aligned with `xyxy`.
        for absolute_bbox, item in zip(xyxy, kept_items):
            png_str = item["mask"]
            # Not a base64 PNG data URI: an empty mask keeps `masks_list` aligned.
            if (
                # A non-string payload has no prefix to test and nothing to decode.
                not isinstance(png_str, str)
                # A string in another format (a different image type or no data URI).
                or not png_str.startswith("data:image/png;base64,")
            ):
                masks_list.append(np.zeros((h, w), dtype=bool))
                continue

            png_str = png_str.removeprefix("data:image/png;base64,")
            try:
                png_bytes = base64.b64decode(png_str)
                mask_img = Image.open(io.BytesIO(png_bytes)).convert("L")
            except Exception:
                masks_list.append(np.zeros((h, w), dtype=bool))
                continue

            y_min, y_max = int(absolute_bbox[1]), int(absolute_bbox[3])
            x_min, x_max = int(absolute_bbox[0]), int(absolute_bbox[2])
            bbox_height = y_max - y_min
            bbox_width = x_max - x_min
            if bbox_height <= 0 or bbox_width <= 0:
                masks_list.append(np.zeros((h, w), dtype=bool))
                continue

            # `box_2d` is only nominally within 0-1000, and a box that overshoots the
            # image (or a negative one, whose slice would wrap) cannot be assigned
            # into the mask as is. Keep only the part inside the image, as the
            # polygon masks of Gemini 3.6 do, and let a box wholly outside the
            # image degrade to an all-false mask like every other bad mask.
            visible_x_min, visible_x_max = max(x_min, 0), min(x_max, w)
            visible_y_min, visible_y_max = max(y_min, 0), min(y_max, h)
            if visible_x_min >= visible_x_max or visible_y_min >= visible_y_max:
                masks_list.append(np.zeros((h, w), dtype=bool))
                continue

            # Resample straight from the part of the PNG that lands inside the
            # image, so the mask keeps its alignment with the full box and a huge
            # box does not allocate an image larger than the frame.
            scale_x = mask_img.width / bbox_width
            scale_y = mask_img.height / bbox_height
            mask_img = mask_img.resize(
                (visible_x_max - visible_x_min, visible_y_max - visible_y_min),
                resample=Image.Resampling.BILINEAR,
                box=(
                    (visible_x_min - x_min) * scale_x,
                    (visible_y_min - y_min) * scale_y,
                    (visible_x_max - x_min) * scale_x,
                    (visible_y_max - y_min) * scale_y,
                ),
            )
            np_mask: npt.NDArray[np.bool_] = np.zeros((h, w), dtype=bool)
            # The PNG is a probability map from 0 to 255, and the bilinear resize
            # blends values along every edge. Binarize at the midpoint, as Google's
            # segmentation guide does, so pixels scored as unlikely stay outside.
            np_mask[visible_y_min:visible_y_max, visible_x_min:visible_x_max] = (
                np.array(mask_img) > 127
            )
            masks_list.append(np_mask)

        # A response whose items are all filtered out still owes the caller a 3D
        # array: `np.array([])` is shape `(0,)`, which `Detections` rejects.
        masks = np.array(masks_list) if masks_list else np.empty((0, h, w), dtype=bool)

    return (
        xyxy,
        class_id,
        class_name,
        confidence,
        masks,
    )


def from_google_gemini_3_5(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
]:
    """Parse and scale bounding boxes and masks from Google Gemini 3.5 style JSON
    output.

    Gemini 3.5 emits the same detection JSON as Gemini 2.5 (`box_2d` in
    `[y_min, x_min, y_max, x_max]` normalized to 0-1000, plus `label` and optional
    `mask`/`confidence`), so parsing delegates to
    :func:`~supervision.detection.inference.vlm.from_google_gemini_2_5`.

    Args:
        result: String containing the JSON snippet enclosed by triple backticks.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.
        classes: Optional list of valid class names. If provided, returned boxes/labels
            are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name, confidence, masks)` matching the
            :func:`~supervision.detection.inference.vlm.from_google_gemini_2_5` return
            contract.
    """
    return from_google_gemini_2_5(result, resolution_wh, classes)


def from_google_gemini_3_6(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
]:
    """Parse Google Gemini 3.6 detection and polygon segmentation output.

    Gemini 3.6 structured output wraps detections in a top-level `boxes` key, whose
    entries carry `box_2d` in `[y_min, x_min, y_max, x_max]` normalized to 0-1000, a
    `label`, and optionally `mask` and `confidence`. A `mask` is a polygon of
    `[x, y]` coordinates, also normalized to 0-1000 across the full image, rather
    than the base64 PNG cutout Gemini 2.5 emits.

    Masks are all-or-nothing for the whole response: if any item surviving the
    `classes` filter lacks a `mask` key, or no item carries both `box_2d` and
    `label`, `masks` is `None` for every returned detection. A polygon that is not
    at least three finite `[x, y]` pairs, or that overflows during scaling, degrades
    to an all-false mask, so masks stay index aligned with `xyxy`.

    Args:
        result: String containing the structured JSON response.
        resolution_wh: Width and height used to scale boxes and mask polygons.
        classes: Optional list of valid class names. If provided, returned
            boxes/labels are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name, confidence, masks)` where
            `xyxy` is an array of shape `(n, 4)` in format `[x1, y1, x2, y2]`,
            `class_id` is an array of shape `(n,)` with class indices,
            `class_name` is an array of shape `(n,)` with class labels,
            `confidence` is an optional array of shape `(n,)` with confidence
            scores, and `masks` is an optional boolean array of shape `(n, h, w)`
            with segmentation masks.
    """
    w, h = _validate_resolution(resolution_wh)

    payload = _parse_gemini_json(result, _recover_gemini_boxes_payload)

    if not isinstance(payload, dict) or not isinstance(payload.get("boxes"), list):
        return (
            np.empty((0, 4)),
            np.array([], dtype=int),
            np.array([], dtype=str),
            np.array([], dtype=float),
            None,
        )

    items = list(_valid_gemini_items(payload["boxes"], (w, h)))
    xyxy, class_id, class_name, confidence, keep_mask = _parse_gemini_boxes(
        items, resolution_wh, classes
    )
    kept_items = [item for item, keep in zip(items, keep_mask) if keep]

    # The all-or-nothing gate has to run over the filtered population, not the raw
    # response: an item dropped by `classes` would otherwise null the masks of every
    # item the caller actually kept.
    if not items or any("mask" not in item for item in kept_items):
        return xyxy, class_id, class_name, confidence, None

    masks_list: list[npt.NDArray[np.bool_]] = []
    scale = np.array([int.__float__(w), int.__float__(h)], dtype=np.float64)
    for item in kept_items:
        try:
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                polygon = np.asarray(item["mask"], dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            polygon = np.empty((0, 2), dtype=np.float64)

        # Not a polygon of finite `[x, y]` points: an empty mask keeps lists aligned.
        if (
            # Not a 2-D array, which the `shape` lookups below need.
            polygon.ndim != 2
            # Under three vertices enclose no area; points must be `[x, y]` pairs.
            or polygon.shape[0] < 3
            or polygon.shape[1] != 2
            # A full scan, so it runs last: NaN and infinite coordinates are invalid.
            or not np.isfinite(polygon).all()
        ):
            masks_list.append(np.zeros((h, w), dtype=bool))
            continue

        # Scaled vertices usually fall between whole pixels and `polygon_to_mask`
        # truncates them, which shifts the mask up and to the left of the `box_2d`
        # box by up to a pixel; round them like the dataset loaders do.
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            polygon = np.round(polygon * scale / 1000)
        if not np.isfinite(polygon).all():
            masks_list.append(np.zeros((h, w), dtype=bool))
            continue
        masks_list.append(polygon_to_mask(polygon, (w, h)).astype(bool))

    masks = np.stack(masks_list) if masks_list else np.empty((0, h, w), dtype=bool)
    return xyxy, class_id, class_name, confidence, masks


def from_google_gemini_3_7(
    result: str,
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any],
    npt.NDArray[Any] | None,
    npt.NDArray[Any] | None,
]:
    """Parse Google Gemini 3.7 structured detection and segmentation output.

    Gemini 3.7 uses the same top-level `boxes` object and polygon mask format as
    Gemini 3.6, so parsing delegates to
    :func:`~supervision.detection.inference.vlm.from_google_gemini_3_6`.

    Args:
        result: String containing the structured JSON response.
        resolution_wh: Width and height used to scale boxes and mask polygons.
        classes: Optional list of valid class names. If provided, returned
            boxes/labels are filtered to only those classes found here.

    Returns:
        A tuple of `(xyxy, class_id, class_name, confidence, masks)` matching the
            :func:`~supervision.detection.inference.vlm.from_google_gemini_3_6` return
            contract, including its all-or-nothing mask behavior.
    """
    return from_google_gemini_3_6(result, resolution_wh, classes)


def from_moondream(
    result: dict[str, Any],
    resolution_wh: tuple[int, int],
) -> npt.NDArray[Any]:
    """Parse and scale bounding boxes from moondream JSON output.

    The JSON is expected to have a key "objects" with a list of dictionaries:
      {
          "objects": [
              {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
              ...
          ]
      }

      For Example:
      {
          "objects": [
              {"x_min": 0.1, "y_min": 0.2, "x_max": 0.3, "y_max": 0.4},
              {"x_min": 0.5, "y_min": 0.6, "x_max": 0.7, "y_max": 0.8}
          ]
      }

    Each item must be a dictionary with all four coordinate keys shown above.
    The coordinates must be scalars that convert to finite `float64` values
    and remain finite after scaling. Items that fail these checks are skipped.

    Args:
        result: Dictionary containing the JSON output from the model.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.

    Returns:
        An array of shape `(n, 4)` containing the bounding boxes coordinates
            in format `[x1, y1, x2, y2]`.
    """
    w, h = resolution_wh
    if w <= 0 or h <= 0:
        raise ValueError(
            f"Both dimensions in resolution_wh must be positive. Got ({w}, {h})."
        )

    if "objects" not in result or not isinstance(result["objects"], list):
        return np.empty((0, 4), dtype=float)

    xyxy = []

    for item in result["objects"]:
        if not isinstance(item, dict) or not all(
            k in item for k in ("x_min", "y_min", "x_max", "y_max")
        ):
            continue

        box = _as_finite_box(
            [item["x_min"], item["y_min"], item["x_max"], item["y_max"]]
        )
        if box is None:
            continue

        xyxy.append(box)

    if len(xyxy) == 0:
        return cast(npt.NDArray[Any], np.empty((0, 4), dtype=float))

    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.asarray(
            denormalize_boxes(
                np.array(xyxy, dtype=np.float64),
                resolution_wh=(w, h),
            ),
            dtype=np.float64,
        )

    # Scaling can overflow finite coordinates to inf; drop only those rows.
    finite = np.isfinite(scaled).all(axis=1)
    if not finite.all():
        if not finite.any():
            return cast(npt.NDArray[Any], np.empty((0, 4), dtype=float))
        scaled = scaled[finite]

    return cast(npt.NDArray[Any], scaled)


def from_kosmos_2(
    result: tuple[str, list[Any]],
    resolution_wh: tuple[int, int],
    classes: list[str] | None = None,
) -> tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]]:
    """Parse and scale bounding boxes from a Kosmos-2 grounding result.

    Kosmos-2 returns the pair its `AutoProcessor.post_process_generation` produces: the
    generated caption, and one entity per grounded phrase. Each entity is
    `(phrase, (start, end), boxes)`, where `(start, end)` locates the phrase in the
    caption and `boxes` holds every region that phrase grounds to, normalized to
    `[0, 1]`:

    ```python
    result = (
        "An image of a cat and a dog.",
        [
            ("a cat", (12, 17), [(0.2, 0.3, 0.6, 0.7)]),
            ("a dog", (23, 28), [(0.5, 0.6, 0.8, 0.9)]),
        ],
    )
    ```

    Each entity must be a three-element `(phrase, span, boxes)` sequence with a
    string phrase and an iterable of boxes. Each box must convert to four finite
    `float64` coordinates and remain finite after scaling. Malformed entities,
    non-finite boxes, and boxes that overflow scaling are skipped.

    Args:
        result: The `(caption, entities)` pair returned by the model's post-processor.
        resolution_wh: (output_width, output_height) to which we rescale the boxes.
        classes: Optional list of valid class names. If provided, returned boxes/labels
            are filtered to only those classes found here, and `class_id` indexes into
            this list.

    Returns:
        A tuple of `(xyxy, class_id, class_name)`, where `xyxy` has shape `(n, 4)` in
            `[x1, y1, x2, y2]` format, and `class_id` and `class_name` have shape
            `(n,)`.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> from supervision.detection.inference.vlm import from_kosmos_2
        >>> result = (
        ...     "An image of a cat.",
        ...     [("a cat", (12, 17), [(0.2, 0.3, 0.6, 0.7)])],
        ... )
        >>> from_kosmos_2(result, resolution_wh=(1000, 1000))
        (array([[200., 300., 600., 700.]]), array([0]), array(['a cat'], dtype='<U5'))

        ```
    """
    w, h = _validate_resolution(resolution_wh)

    if len(result) != 2:
        raise ValueError(
            f"Invalid Kosmos-2 result: expected a (caption, entities) pair, "
            f"got {len(result)} elements."
        )
    _, entities = result

    normalized_xyxy: list[npt.NDArray[np.float64]] = []
    class_name_list: list[str] = []
    if isinstance(entities, Iterable) and not isinstance(entities, (str, bytes)):
        for entry in entities:
            if isinstance(entry, (str, bytes)):
                continue
            try:
                phrase, _span, boxes = entry
            except (TypeError, ValueError):
                continue
            if not isinstance(phrase, str) or isinstance(boxes, (str, bytes)):
                continue
            try:
                box_iter = iter(boxes)
            except TypeError:
                continue
            # One phrase grounds to every region it matches, so an entity carries an
            # iterable of boxes; each valid box becomes a detection under that phrase.
            for box in box_iter:
                parsed_box = _as_finite_box(box)
                if parsed_box is None:
                    continue
                normalized_xyxy.append(parsed_box)
                class_name_list.append(phrase)

    if normalized_xyxy:
        with np.errstate(over="ignore", invalid="ignore"):
            xyxy = np.asarray(
                denormalize_boxes(
                    np.array(normalized_xyxy, dtype=np.float64),
                    resolution_wh=(w, h),
                ),
                dtype=np.float64,
            )
        finite = cast(npt.NDArray[np.bool_], np.isfinite(xyxy).all(axis=1))
        if not finite.all():
            xyxy = xyxy[finite]
            class_name_list = [
                name for name, keep in zip(class_name_list, finite.tolist()) if keep
            ]
        class_name = (
            np.array(class_name_list) if class_name_list else np.array([], dtype=object)
        )
    else:
        xyxy = np.empty((0, 4), dtype=np.float64)
        class_name = np.array([], dtype=object)

    if classes is not None:
        xyxy, class_name, class_id = _filter_by_classes(xyxy, class_name, classes)
    else:
        class_id = _class_ids_by_sorted_name(class_name, source_names=class_name_list)

    return xyxy, class_id, class_name
