import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, NamedTuple
from unittest.mock import Mock, patch

import numpy as np
import pytest
import requests
import yaml

from supervision.io.file import (
    _download_to_file,
    _normalize_http_url,
    _NumpyYamlDumper,
    list_files_with_extensions,
    read_json_file,
    read_txt_file,
    read_yaml_file,
    save_json_file,
    save_text_file,
    save_yaml_file,
)

#: Variable-width string dtype of NumPy 2, absent from older NumPy releases.
_STRING_DTYPE = getattr(getattr(np, "dtypes", None), "StringDType", None)


def _object_array_cycle(length: int) -> np.ndarray:
    """Build one-item object arrays that each hold the next, the last the first."""
    arrays = [np.empty(1, dtype=object) for _ in range(length)]
    for array, following in zip(arrays, arrays[1:] + arrays[:1]):
        array[0] = following
    return arrays[0]


def _object_array_diamond(depth: int) -> np.ndarray:
    """Nest `depth` object arrays that each hold the previous level twice."""
    level = np.array([1, "cat"], dtype=object)
    for _ in range(depth):
        parent = np.empty(2, dtype=object)
        parent[0] = parent[1] = level
        level = parent
    return level


def _type_tree(value: Any) -> Any:
    """Return the type of `value`, or for a list the type trees of its items."""
    if isinstance(value, list):
        return [_type_tree(item) for item in value]
    return type(value)


class TestNormalizeHttpUrl:
    def test_returns_normalized_http_url(self) -> None:
        """Valid HTTPS URL is returned normalized."""
        # given
        url = "https://media.roboflow.com/quickstart/dog.jpeg"

        # when
        result = _normalize_http_url(url=url)

        # then
        assert result == url

    @pytest.mark.parametrize(
        ("url", "match"),
        [
            pytest.param(
                "file:///tmp/image.jpg", "Unsupported URL scheme", id="file-scheme"
            ),
            pytest.param(
                "ftp://example.com/image.jpg",
                "Unsupported URL scheme",
                id="ftp-scheme",
            ),
            pytest.param(
                "javascript:alert(1)",
                "Unsupported URL scheme",
                id="javascript-scheme",
            ),
            pytest.param(
                "data:text/plain;base64,aGk=",
                "Unsupported URL scheme",
                id="data-scheme",
            ),
            pytest.param("not a url", "Invalid URL", id="not-url"),
            pytest.param("http://", "Invalid URL", id="missing-host"),
            pytest.param(
                "https://foo\\bar/image.jpg", "Invalid URL", id="backslash-authority"
            ),
        ],
    )
    def test_rejects_invalid_url(self, url: str, match: str) -> None:
        """Invalid or non-HTTP(S) URLs raise ValueError."""
        with pytest.raises(ValueError, match=match):
            _normalize_http_url(url=url)


class TestDownloadToFile:
    def test_writes_response_content_to_target(self, tmp_path: Path) -> None:
        """Non-streaming download writes response bytes to the target path."""
        # given
        target = tmp_path / "subdir" / "file.bin"
        response = Mock()
        response.content = b"payload"
        response.raise_for_status.return_value = None

        # when
        with patch("supervision.io.file.requests.get", return_value=response) as get:
            _download_to_file("https://example.com/file.bin", target)

        # then
        get.assert_called_once_with(
            "https://example.com/file.bin",
            stream=False,
            allow_redirects=True,
            timeout=30.0,
        )
        assert target.read_bytes() == b"payload"
        assert list(target.parent.iterdir()) == [target]
        response.close.assert_called_once()

    def test_raises_and_leaves_no_file_on_http_error(self, tmp_path: Path) -> None:
        """HTTP error status raises and leaves no file behind."""
        # given
        target = tmp_path / "file.bin"
        response = Mock()
        response.raise_for_status.side_effect = requests.HTTPError("404")

        # when / then
        with (
            patch("supervision.io.file.requests.get", return_value=response),
            pytest.raises(requests.HTTPError, match="404"),
        ):
            _download_to_file("https://example.com/file.bin", target)

        assert not target.exists()
        response.close.assert_called_once()


FILE_1_CONTENT = """Line 1
Line 2
Line 3
"""

FILE_2_CONTENT = """   \nLine 2

Line 4

"""

FILE_3_CONTENT = """
Line 2

Line 4

"""


@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown_files() -> Iterator[None]:
    """Create the text fixtures used by the read tests and remove them after."""
    with open("file_1.txt", "w") as file:
        file.write(FILE_1_CONTENT)
    with open("file_2.txt", "w") as file:
        file.write(FILE_2_CONTENT)
    with open("file_3.txt", "w") as file:
        file.write(FILE_3_CONTENT)

    yield

    os.remove("file_1.txt")
    os.remove("file_2.txt")
    os.remove("file_3.txt")


@pytest.mark.parametrize(
    ("file_name", "skip_empty", "expected_result", "exception"),
    [
        ("file_1.txt", False, ["Line 1", "Line 2", "Line 3"], DoesNotRaise()),
        ("file_2.txt", True, ["Line 2", "Line 4"], DoesNotRaise()),
        ("file_2.txt", False, ["   ", "Line 2", "", "Line 4", ""], DoesNotRaise()),
        ("file_3.txt", True, ["Line 2", "Line 4"], DoesNotRaise()),
        ("file_3.txt", False, ["", "Line 2", "", "Line 4", ""], DoesNotRaise()),
        (
            "file_4.txt",
            True,
            None,
            pytest.raises(FileNotFoundError, match=r"file_4\.txt"),
        ),
    ],
)
def test_read_txt_file(
    file_name: str,
    skip_empty: bool,
    expected_result: list[str] | None,
    exception: AbstractContextManager[object],
) -> None:
    """Text files are read line by line, optionally skipping empty lines."""
    with exception:
        result = read_txt_file(file_name, skip_empty)
        assert result == expected_result


@pytest.mark.parametrize(
    ("filenames_to_create", "extension", "expected_names"),
    [
        pytest.param(
            ["image.jpg", "image.png"], ".jpg", {"image.jpg"}, id="leading-dot"
        ),
        pytest.param(["image.JPG"], "jpg", {"image.JPG"}, id="case-insensitive"),
        pytest.param(
            ["archive.tar.gz"], "tar.gz", {"archive.tar.gz"}, id="multi-part-full"
        ),
        pytest.param(
            ["archive.backup.tar.gz", "archive.backup.gz"],
            "tar.gz",
            {"archive.backup.tar.gz"},
            id="multi-part-filename-tail",
        ),
        pytest.param(
            ["archive.tar.gz", "data.gz"],
            "gz",
            {"archive.tar.gz", "data.gz"},
            id="multi-part-suffix",
        ),
    ],
)
def test_list_files_with_extensions_normalization(
    tmp_path: Path,
    filenames_to_create: list[str],
    extension: str,
    expected_names: set[str],
) -> None:
    """Extension matching normalizes leading dots, case, and multi-part extensions."""
    for filename in filenames_to_create:
        (tmp_path / filename).touch()

    result = list_files_with_extensions(directory=tmp_path, extensions=[extension])

    assert {p.name for p in result} == expected_names


def test_list_files_with_extensions_without_filter_ignores_directories(
    tmp_path: Path,
) -> None:
    """Directory entries are ignored when no extension filter is provided."""
    # given
    (tmp_path / "image.jpg").touch()
    (tmp_path / "labels").mkdir()

    # when
    result = list_files_with_extensions(directory=tmp_path)

    # then
    assert {p.name for p in result} == {"image.jpg"}


@pytest.mark.parametrize(
    ("fn_read_file", "file_name", "content"),
    [
        pytest.param(
            read_json_file,
            "data.json",
            '{"names": ["café", "고양이", "猫"]}',
            id="json",
        ),
        pytest.param(
            read_yaml_file,
            "data.yaml",
            "names:\n  - café\n  - 고양이\n  - 猫\n",
            id="yaml",
        ),
    ],
)
def test_read_structured_file_decodes_utf8_text(
    tmp_path: Path,
    fn_read_file: Callable[[Path], dict[str, Any]],
    file_name: str,
    content: str,
) -> None:
    """Non-ASCII text in a UTF-8 file reads back unchanged on every platform."""
    file_path = tmp_path / file_name
    file_path.write_bytes(content.encode("utf-8"))

    data = fn_read_file(file_path)

    assert data == {"names": ["café", "고양이", "猫"]}


class TestByteOrderMark:
    def test_read_txt_file_ignores_byte_order_mark(self, tmp_path: Path) -> None:
        """A UTF-8 byte order mark is not returned as part of the first line."""
        file_path = tmp_path / "labels.txt"
        file_path.write_bytes(b"\xef\xbb\xbf0 0.5 0.5 0.2 0.2\n")

        lines = read_txt_file(file_path)

        assert lines == ["0 0.5 0.5 0.2 0.2"]

    def test_read_json_file_ignores_byte_order_mark(self, tmp_path: Path) -> None:
        """A JSON file saved with a UTF-8 byte order mark still parses."""
        file_path = tmp_path / "data.json"
        file_path.write_bytes(b"\xef\xbb\xbf" + b'{"key": "value"}')

        data = read_json_file(file_path)

        assert data == {"key": "value"}

    def test_text_file_round_trips_non_ascii_lines(self, tmp_path: Path) -> None:
        """Lines written by save_text_file read back unchanged on every platform."""
        file_path = tmp_path / "names.txt"
        lines = ["café", "猫"]

        save_text_file(lines, file_path)

        assert read_txt_file(file_path) == lines
        assert file_path.read_bytes().decode("utf-8").splitlines() == lines


class TestSaveJsonFile:
    @pytest.mark.parametrize("value", [True, False])
    def test_saves_numpy_booleans(self, tmp_path: Path, value: bool) -> None:
        """NumPy booleans remain JSON booleans, including in nested fields."""
        file_path = tmp_path / "data.json"
        data = {"flag": np.bool_(value), "nested": {"flag": np.bool_(value)}}

        save_json_file(data, file_path)

        result = json.loads(file_path.read_text(encoding="utf-8"))
        assert result["flag"] is value
        assert result["nested"]["flag"] is value

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (True, True),
            (False, False),
            pytest.param(np.int64(7), 7, id="numpy-integer"),
            pytest.param(np.float32(0.5), 0.5, id="numpy-float"),
            pytest.param(np.array([1, 2]), [1, 2], id="numpy-array"),
            pytest.param(
                np.array([True, False]), [True, False], id="numpy-boolean-array"
            ),
        ],
    )
    def test_preserves_supported_values(
        self, tmp_path: Path, value: Any, expected: Any
    ) -> None:
        """Existing scalar and array values retain their JSON types and values."""
        file_path = tmp_path / "data.json"

        save_json_file({"value": value}, file_path)

        result = json.loads(file_path.read_text(encoding="utf-8"))["value"]
        assert result == expected
        assert type(result) is type(expected)

    @pytest.mark.parametrize(
        ("data", "expected"),
        [
            pytest.param({np.int64(1): 2}, {"1": 2}, id="integer-key"),
            pytest.param({np.float32(0.5): 2}, {"0.5": 2}, id="float-key"),
            pytest.param({np.longdouble(0.5): 2}, {"0.5": 2}, id="longdouble-key"),
            pytest.param({np.bool_(True): 2}, {"true": 2}, id="boolean-key"),
            pytest.param({np.str_("cat"): 2}, {"cat": 2}, id="string-key"),
            pytest.param(
                {"counts": [{np.int64(1): np.int64(2)}]},
                {"counts": [{"1": 2}]},
                id="nested-key",
            ),
            pytest.param(
                {"counts": np.array([{np.int64(1): 2}], dtype=object)},
                {"counts": [{"1": 2}]},
                id="key-in-object-array",
            ),
            pytest.param({PurePosixPath("a/b"): 1}, {"a/b": 1}, id="path-key"),
            pytest.param({"p": PurePosixPath("a/b")}, {"p": "a/b"}, id="posix-path"),
            pytest.param(
                {"p": [PureWindowsPath("a/b")]}, {"p": ["a\\b"]}, id="windows-path"
            ),
            pytest.param({1: "a", None: "b"}, {"1": "a", "null": "b"}, id="plain-keys"),
        ],
    )
    def test_saves_numpy_keys_and_paths(
        self, tmp_path: Path, data: dict[Any, Any], expected: dict[str, Any]
    ) -> None:
        """NumPy keys use the names of their Python values, and paths are strings."""
        file_path = tmp_path / "data.json"

        save_json_file(data, file_path)

        assert json.loads(file_path.read_text(encoding="utf-8")) == expected

    @pytest.mark.parametrize(
        "data",
        [
            pytest.param({PurePosixPath("a"): 1, "a": 2}, id="path-and-string"),
            pytest.param({"a": 2, PurePosixPath("a"): 1}, id="string-and-path"),
            pytest.param({np.int64(2): 1, "2": 2}, id="integer-and-string"),
            pytest.param({"true": 1, np.bool_(True): 2}, id="string-and-boolean"),
            pytest.param({PurePosixPath("2"): 1, 2: 2}, id="path-and-integer"),
            pytest.param({PurePosixPath("null"): 1, None: 2}, id="path-and-none"),
        ],
    )
    def test_colliding_key_raises_and_keeps_file(
        self, tmp_path: Path, data: dict[Any, Any]
    ) -> None:
        """Keys written with one name raise before the old file is replaced."""
        file_path = tmp_path / "data.json"
        file_path.write_text("{}")

        with pytest.raises(ValueError, match="collision"):
            save_json_file(data, file_path)

        assert file_path.read_text() == "{}"

    def test_does_not_change_input(self, tmp_path: Path) -> None:
        """Converting keys leaves the caller's dictionary as it was."""
        data = {"counts": {np.int64(1): 2}}

        save_json_file(data, tmp_path / "data.json")

        assert [type(key) for key in data["counts"]] == [np.int64]

    def test_reports_circular_data(self, tmp_path: Path) -> None:
        """Data that holds itself keeps the error of the json module."""
        data: dict[str, Any] = {}
        data["self"] = data

        with pytest.raises(ValueError, match="Circular reference"):
            save_json_file(data, tmp_path / "data.json")


class _Point(NamedTuple):
    """Tuple subclass whose instances PyYAML would tag as Python objects."""

    x: int
    y: int


class TestSaveYamlFile:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(np.str_("cat"), "cat", id="numpy-string"),
            pytest.param(np.bool_(True), True, id="numpy-boolean"),
            pytest.param(np.int64(7), 7, id="numpy-integer"),
            pytest.param(np.uint8(255), 255, id="numpy-unsigned-integer"),
            pytest.param(np.float32(0.5), 0.5, id="numpy-float"),
            pytest.param(np.longdouble(1.5), 1.5, id="numpy-longdouble"),
            pytest.param(
                np.longdouble(np.inf), float("inf"), id="numpy-longdouble-infinity"
            ),
            pytest.param(np.array([1, 2]), [1, 2], id="numpy-array"),
            pytest.param(
                np.array(np.longdouble(1.5)),
                1.5,
                id="numpy-zero-dimensional-longdouble-array",
            ),
            pytest.param(
                np.array([[0.5, 1.5]], dtype=np.float32),
                [[0.5, 1.5]],
                id="numpy-nested-float-array",
            ),
            pytest.param(
                np.array([True, False]), [True, False], id="numpy-boolean-array"
            ),
            pytest.param(
                np.array(["cat", "dog"]), ["cat", "dog"], id="numpy-string-array"
            ),
            pytest.param(("cat", "dog"), ["cat", "dog"], id="tuple"),
            pytest.param((1, (2, (3,))), [1, [2, [3]]], id="nested-tuple"),
            pytest.param([(1, 2), (3, 4)], [[1, 2], [3, 4]], id="list-of-tuples"),
            pytest.param((np.int64(1), np.str_("a")), [1, "a"], id="tuple-of-numpy"),
            pytest.param(_Point(1, 2), [1, 2], id="named-tuple"),
            pytest.param(
                np.array([np.int64(1), "cat"], dtype=object),
                [1, "cat"],
                id="numpy-object-array",
            ),
            pytest.param(
                np.array([np.array([1, 2]), "cat"], dtype=object),
                [[1, 2], "cat"],
                id="numpy-object-array-holding-array",
            ),
            pytest.param(
                None if _STRING_DTYPE is None else np.array(["cat"], _STRING_DTYPE()),
                ["cat"],
                marks=pytest.mark.skipif(
                    _STRING_DTYPE is None, reason="NumPy has no StringDType"
                ),
                id="numpy-variable-width-string-array",
            ),
        ],
    )
    def test_saves_values_as_plain_yaml(
        self, tmp_path: Path, value: Any, expected: Any
    ) -> None:
        """NumPy values and tuples load back as plain Python values."""
        file_path = tmp_path / "data.yaml"

        save_yaml_file({"value": value}, file_path)

        result = read_yaml_file(file_path)["value"]
        assert result == expected
        assert _type_tree(result) == _type_tree(expected)

    def test_saves_tuple_in_zero_dimensional_object_array(self, tmp_path: Path) -> None:
        """A tuple boxed in a scalar object array loads as a plain list."""
        file_path = tmp_path / "data.yaml"
        value = np.empty((), dtype=object)
        value[()] = (1, 2)

        save_yaml_file({"k": value}, file_path)

        assert yaml.safe_load(file_path.read_text(encoding="utf-8")) == {"k": [1, 2]}

    def test_saves_shared_tuple_with_alias(self, tmp_path: Path) -> None:
        """Shared tuple values remain shared after safe loading."""
        file_path = tmp_path / "data.yaml"
        shared = (1, 2)

        save_yaml_file({"values": (shared, shared)}, file_path)

        values = read_yaml_file(file_path)["values"]
        assert values == [[1, 2], [1, 2]]
        assert values[0] is values[1]

    def test_saves_tuple_cycle_with_alias(self, tmp_path: Path) -> None:
        """A cycle through a tuple remains a cycle after safe loading."""
        file_path = tmp_path / "data.yaml"
        items: list[Any] = []
        value = (items,)
        items.append(value)

        save_yaml_file({"value": value}, file_path)

        result = read_yaml_file(file_path)["value"]
        assert result[0][0] is result

    def test_saves_nested_tuple_key_for_full_loader(self, tmp_path: Path) -> None:
        """Nested tuple keys remain loadable by PyYAML's full loader."""
        file_path = tmp_path / "data.yaml"
        data = {"mapping": {(1, 2): "value"}}

        save_yaml_file(data, file_path)

        assert yaml.full_load(file_path.read_text(encoding="utf-8")) == data

    def test_saves_shared_tuple_keys_with_alias(self, tmp_path: Path) -> None:
        """A shared tuple key keeps its identity alongside a plain tuple value."""
        file_path = tmp_path / "data.yaml"
        shared = (1, 2)

        save_yaml_file({"plain": shared, "a": {shared: 1}, "b": {shared: 2}}, file_path)

        loaded = yaml.unsafe_load(file_path.read_text(encoding="utf-8"))
        assert loaded == {"plain": [1, 2], "a": {shared: 1}, "b": {shared: 2}}
        assert next(iter(loaded["a"])) is next(iter(loaded["b"]))

    def test_saves_tuple_shared_with_tagged_numpy_array(self, tmp_path: Path) -> None:
        """A tagged NumPy array retains a tuple shared with a plain value."""
        file_path = tmp_path / "data.yaml"
        shared = (1, 2)
        values = np.empty(1, dtype=object)
        values[0] = shared
        masked = np.ma.array(values, mask=[False])

        save_yaml_file({"plain": shared, "masked": masked}, file_path)

        loaded = yaml.unsafe_load(file_path.read_text(encoding="utf-8"))
        assert loaded["plain"] == [1, 2]
        assert loaded["masked"][0] == shared
        assert isinstance(loaded["masked"][0], tuple)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
        reason="np.longdouble has the float64 range on this platform",
    )
    @pytest.mark.parametrize(
        "make_value",
        [
            pytest.param(
                lambda: np.longdouble(np.finfo(np.float64).max) * 4,
                id="beyond-float-range",
            ),
            pytest.param(
                lambda: np.longdouble(np.nextafter(0.0, 1.0)) / 4,
                id="rounds-to-zero",
            ),
            pytest.param(
                lambda: np.array(np.longdouble(np.nextafter(0.0, 1.0)) / 4),
                id="zero-dimensional-rounds-to-zero",
            ),
        ],
    )
    def test_keeps_longdouble_outside_float_range(
        self, tmp_path: Path, make_value: Callable[[], Any]
    ) -> None:
        """A finite nonzero long double is written neither as infinity nor as zero."""
        file_path = tmp_path / "data.yaml"
        value = make_value()

        save_yaml_file({"value": value}, file_path)

        text = file_path.read_text(encoding="utf-8")
        assert yaml.unsafe_load(text)["value"] == value

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(
                np.array(["2024-01-01T00:00:00.5"], dtype="datetime64[ns]"),
                id="datetime-array",
            ),
            pytest.param(
                np.array(np.datetime64("2024-01-01", "ns")),
                id="zero-dimensional-datetime-array",
            ),
            pytest.param(
                np.array([5, -3], dtype="timedelta64[ms]"), id="timedelta-array"
            ),
            pytest.param(np.array([1 + 2j, 0.5]), id="complex-array"),
            pytest.param(np.array([b"cat", b"dog"]), id="bytes-array"),
            pytest.param(
                np.array([(1, 0.5)], dtype=[("id", "i4"), ("score", "f8")]),
                id="structured-array",
            ),
            pytest.param(
                np.ma.array([9, 4], mask=[True, False]), id="masked-integer-array"
            ),
            pytest.param(
                np.empty((0, 3), dtype=np.int16), id="empty-two-dimensional-array"
            ),
        ],
    )
    def test_keeps_tagged_array_without_plain_yaml_form(
        self, tmp_path: Path, value: np.ndarray
    ) -> None:
        """An array a plain YAML list cannot restore is written as PyYAML writes it."""
        file_path = tmp_path / "data.yaml"

        save_yaml_file({"value": value}, file_path)

        text = file_path.read_text(encoding="utf-8")
        assert text == yaml.dump(
            {"value": value},
            Dumper=yaml.Dumper,
            sort_keys=False,
            default_flow_style=None,
        )
        loaded = yaml.unsafe_load(text)["value"]
        assert type(loaded) is type(value)
        assert loaded.shape == value.shape
        assert loaded.dtype == value.dtype
        np.testing.assert_array_equal(np.ma.getdata(loaded), np.ma.getdata(value))
        np.testing.assert_array_equal(
            np.ma.getmaskarray(loaded), np.ma.getmaskarray(value)
        )

    @pytest.mark.parametrize(
        "length", [pytest.param(1, id="self-referencing"), pytest.param(2, id="pair")]
    )
    def test_keeps_tagged_object_array_cycle(self, tmp_path: Path, length: int) -> None:
        """A cycle of object arrays is written as PyYAML writes it, with an alias."""
        file_path = tmp_path / "data.yaml"
        value = _object_array_cycle(length)

        save_yaml_file({"value": value}, file_path)

        assert file_path.read_text(encoding="utf-8") == yaml.dump(
            {"value": value},
            Dumper=yaml.Dumper,
            sort_keys=False,
            default_flow_style=None,
        )

    def test_saves_object_array_reached_twice_with_alias(self, tmp_path: Path) -> None:
        """Nested object arrays reached twice are written once, then aliased."""
        file_path = tmp_path / "data.yaml"
        value = _object_array_diamond(16)

        save_yaml_file({"value": value}, file_path)

        # Written in full on every visit, the 2**16 leaves would take megabytes.
        assert file_path.stat().st_size < 4096
        level = read_yaml_file(file_path)["value"]
        # Only an alias loads as the same object, so every level must be one.
        for _ in range(16):
            assert level[0] is level[1]
            level = level[0]
        assert level == [1, "cat"]

    @pytest.mark.parametrize(
        "nan_type",
        [
            pytest.param(np.float32, id="float32"),
            pytest.param(np.float64, id="float64"),
        ],
    )
    def test_keeps_numpy_nan_keys_apart(
        self, tmp_path: Path, nan_type: Callable[[str], Any]
    ) -> None:
        """Distinct NumPy NaN keys load back as distinct keys with their values."""
        file_path = tmp_path / "data.yaml"
        data = {nan_type("nan"): "first", nan_type("nan"): "second"}

        save_yaml_file(data, file_path)

        loaded = yaml.unsafe_load(file_path.read_text(encoding="utf-8"))
        assert sorted(loaded.values()) == ["first", "second"]

    def test_saves_numpy_integer_keys_as_plain_integers(self, tmp_path: Path) -> None:
        """NumPy integer keys, as in a YOLO `names` mapping, stay integer keys."""
        file_path = tmp_path / "data.yaml"
        data = {"names": {np.int64(0): "cat", np.int64(1): "dog"}}

        save_yaml_file(data, file_path)

        assert read_yaml_file(file_path) == {"names": {0: "cat", 1: "dog"}}


def test_import_succeeds_when_numpy_raises_on_every_float_error() -> None:
    """Importing the package keeps working under a strict caller error policy."""
    code = "import numpy as np; np.seterr(all='raise'); import supervision"

    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert completed.returncode == 0, completed.stderr


def test_numpy_yaml_dumper_writes_values_a_safe_loader_reads() -> None:
    """NumPy strings, integers and tuples dumped with it load with a safe loader."""
    data = {"names": np.array(["cat", "dog"]), "nc": np.int64(2), "wh": (4, 3)}

    text = yaml.dump(data, Dumper=_NumpyYamlDumper)

    assert yaml.safe_load(text) == {"names": ["cat", "dog"], "nc": 2, "wh": [4, 3]}
