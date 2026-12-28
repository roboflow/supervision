import json
import os
import tempfile
import urllib.parse
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path, PurePath
from shutil import copyfileobj
from typing import Any, TextIO, cast

import numpy as np
import requests
import yaml

SUPERVISION_CACHE_DIR = Path(tempfile.gettempdir()) / "supervision"


def _normalize_http_url(url: str) -> str:
    """Validate and normalize an HTTP(S) URL.

    Args:
        url: URL to validate.

    Returns:
        Normalized URL string.

    Raises:
        ValueError: If the URL is invalid.
        ValueError: If the URL uses an unsupported scheme.
    """
    try:
        original_parsed_url = urllib.parse.urlparse(url)
        if "\\" in original_parsed_url.netloc:
            raise ValueError("URL authority contains a backslash")

        prepared_request = requests.Request(method="GET", url=url).prepare()
        prepared_url = prepared_request.url
        if prepared_url is None:
            raise ValueError("prepared URL is empty")

        parsed_url = urllib.parse.urlparse(prepared_url)
    except (requests.RequestException, ValueError) as error:
        raise ValueError(f"Invalid URL {url!r}: {error}") from error

    if parsed_url.scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported URL scheme {parsed_url.scheme!r} in {url!r}. "
            "Only HTTP and HTTPS URLs are supported."
        )
    if parsed_url.hostname is None:
        raise ValueError(f"Invalid URL {url!r}: no host supplied.")

    return prepared_url


def _download_to_file(
    url: str, target: Path, *, timeout: float = 30.0, stream: bool = False
) -> None:
    """Download `url` to `target` atomically using a temporary file and `os.replace`.

    Args:
        url: HTTP(S) URL to download.
        target: Destination file path. Parent directories are created as needed.
        timeout: Request timeout in seconds. Defaults to `30.0`.
        stream: If `True`, stream the response to disk in chunks and display a
            progress bar. If `False`, buffer the response in memory before
            writing. Defaults to `False`.

    Raises:
        requests.RequestException: If the request fails or returns an error status.
    """
    response = requests.get(url, stream=stream, allow_redirects=True, timeout=timeout)
    try:
        response.raise_for_status()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            delete=False, dir=target.parent, suffix=target.suffix
        ) as file:
            temp_path = Path(file.name)
            try:
                if stream:
                    from tqdm.auto import tqdm

                    file_size = int(response.headers.get("Content-Length", 0))
                    with tqdm.wrapattr(
                        response.raw, "read", total=file_size, desc="", colour="#a351fb"
                    ) as raw_response:
                        copyfileobj(raw_response, file)
                else:
                    file.write(response.content)
            except BaseException:
                file.close()
                temp_path.unlink(missing_ok=True)
                raise
    finally:
        response.close()

    try:
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)


def _json_key_name(key: Any) -> Any:
    """Return the name `json` writes for a key, or the key itself if it rejects it.

    Example:
        ```pycon
        >>> _json_key_name(2), _json_key_name(None), _json_key_name("a")
        ('2', 'null', 'a')

        ```
    """
    if key is None or isinstance(key, (int, float)):
        return json.dumps(key)
    return key


def _plain_json_key(key: Any) -> Any:
    """Return the Python value of a NumPy or path key that `json` rejects.

    Example:
        ```pycon
        >>> _plain_json_key(np.int64(1)), _plain_json_key("a")
        (1, 'a')

        ```
    """
    if isinstance(key, PurePath):
        return str(key)
    # `np.str_` and `np.float64` are `str` and `float`, which `json` accepts.
    if isinstance(key, np.generic) and not isinstance(key, (str, float)):
        # `.item()` gives an `np.longdouble` back unchanged.
        return float(key) if isinstance(key, np.floating) else key.item()
    return key


def _with_plain_json_keys(value: Any) -> Any:
    """Replace NumPy and path keys of nested dictionaries by plain Python keys.

    :mod:`json` never passes keys to the ``default`` hook of an encoder and raises on
    a key such as the ``np.int64`` class IDs from ``np.unique``. Containers are copied
    only where a key changes, so large exports without such keys are not duplicated.

    Args:
        value: Data to encode, possibly nested in dictionaries, lists or tuples.

    Returns:
        ``value`` itself when no key changes, otherwise a copy of the changed parts.

    Raises:
        ValueError: If a converted key is written with the name of another key.

    Example:
        ```pycon
        >>> _with_plain_json_keys({"counts": {np.int64(1): 2}})
        {'counts': {1: 2}}

        ```
    """
    if isinstance(value, dict):
        plain: dict[Any, Any] = {}
        is_changed = False
        converted_names = []
        for key, item in value.items():
            plain_key = _plain_json_key(key)
            if plain_key is not key:
                converted_names.append(_json_key_name(plain_key))
            plain_item = _with_plain_json_keys(item)
            is_changed |= plain_key is not key or plain_item is not item
            plain[plain_key] = plain_item
        if not is_changed:
            return value
        if converted_names:
            # `2` and `"2"` share a name but are distinct keys, so names are compared.
            names = Counter(_json_key_name(_plain_json_key(key)) for key in value)
            if any(names[name] > 1 for name in converted_names):
                raise ValueError("Normalized dictionary keys have a collision.")
        return plain
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            # Most items are numbers or strings, which hold no keys.
            if isinstance(item, (dict, list, tuple)):
                plain_item = _with_plain_json_keys(item)
                if plain_item is not item:
                    rest = map(_with_plain_json_keys, value[index + 1 :])
                    return [*value[:index], plain_item, *rest]
    return value


class NumpyJsonEncoder(json.JSONEncoder):
    """JSON encoder that writes NumPy values and paths as plain JSON values."""

    def iterencode(self, o: Any, _one_shot: bool = False) -> Iterator[str]:
        """Encode data whose dictionary keys may be NumPy scalars or paths."""
        try:
            o = _with_plain_json_keys(o)
        except RecursionError:
            # Data that holds itself: let `json` raise its circular reference error.
            pass
        return super().iterencode(o, _one_shot)

    def default(self, obj: Any) -> Any:
        """Convert supported NumPy values and paths to JSON-compatible values."""
        if isinstance(obj, PurePath):
            return str(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            # An object array can hold dictionaries, whose keys were not seen yet.
            return _with_plain_json_keys(obj.tolist())
        return super().default(obj)


#: Largest magnitude that ``float()`` rounds to zero: half the smallest subnormal
#: ``float``. It is itself zero unless ``np.longdouble`` is wider than ``float``.
with np.errstate(under="ignore"):
    # A caller may have set NumPy to raise on underflow before importing.
    _FLOAT_ROUNDS_TO_ZERO = np.longdouble(np.nextafter(0.0, 1.0)) / 2

#: NumPy dtype kinds of arrays written as plain YAML lists: fixed- and variable-width
#: strings, booleans, signed and unsigned integers, real floats, and objects, whose
#: items are represented one by one. Other arrays, such as datetimes, complex numbers
#: or bytes, keep the tag that PyYAML writes for them, which preserves their dtype.
_PLAIN_YAML_ARRAY_KINDS = "UTbiufO"


def _fits_float(value: np.generic) -> bool:
    """Return whether a NumPy float keeps its magnitude as a Python ``float``.

    A wider ``np.longdouble`` can hold finite values beyond the ``float`` range,
    which ``float()`` would turn into infinity, and nonzero values so small that
    ``float()`` would turn them into zero. The range is checked before any
    conversion, so the result does not depend on how NumPy reports the overflow.

    Args:
        value: NumPy floating-point scalar.

    Returns:
        ``True`` for zero, ``NaN``, infinities and values that convert to a nonzero
        finite ``float``, ``False`` for finite values beyond the ``float`` range
        and nonzero values that round to zero.

    Example:
        ```pycon
        >>> _fits_float(np.float32(0.5))
        True
        >>> _fits_float(np.longdouble("inf"))
        True
        >>> _fits_float(np.float64(5e-324))
        True

        ```
    """
    if not np.isfinite(value) or value == 0:
        return True
    magnitude = np.abs(value)
    return bool(
        _FLOAT_ROUNDS_TO_ZERO < magnitude and magnitude <= np.finfo(np.float64).max
    )


def _holds_itself(array: np.ndarray) -> bool:
    """Return whether an object array holds itself, directly or through object arrays.

    PyYAML recognises an object it has already written by its identity and writes an
    alias to it. Each array written as a plain list becomes a new list, so a cycle of
    object arrays written as lists would never end; such an array keeps its tag,
    which PyYAML can alias.

    Args:
        array: NumPy array to inspect.

    Returns:
        ``True`` when the object-array items of ``array``, followed through nested
        object arrays, lead back to ``array`` itself.

    Example:
        ```pycon
        >>> array = np.empty(1, dtype=object)
        >>> array[0] = array
        >>> _holds_itself(array)
        True
        >>> _holds_itself(np.array([np.array([1, 2]), "cat"], dtype=object))
        False

        ```
    """
    if array.dtype.kind != "O":
        return False
    pending = [array]
    visited = {id(array)}
    while pending:
        # `flat` yields the items themselves; iterating a multi-dimensional array
        # would yield its rows, which are object arrays too.
        for item in pending.pop().flat:
            if not isinstance(item, np.ndarray) or item.dtype.kind != "O":
                continue
            if item is array:
                return True
            if id(item) not in visited:
                visited.add(id(item))
                pending.append(item)
    return False


def _keeps_key_tag(key: Any) -> bool:
    """Return whether a mapping key keeps the tag PyYAML writes for it.

    A tuple key must load back hashable. A NumPy ``NaN`` written as a plain ``.nan``
    would load as the one ``float`` a loader returns for every ``.nan``, so distinct
    ``NaN`` keys would load as a single key.

    Args:
        key: Mapping key to inspect.

    Returns:
        ``True`` for a tuple and for a NumPy floating-point ``NaN``.

    Example:
        ```pycon
        >>> _keeps_key_tag(np.float32("nan")), _keeps_key_tag(float("nan"))
        (True, False)

        ```
    """
    # Tuple keys keep the tag to load back hashable, NumPy NaN keys to stay distinct.
    return isinstance(key, tuple) or (
        # A NumPy float NaN; the type check first keeps `np.isnan` to NumPy floats.
        isinstance(key, np.floating) and bool(np.isnan(key))
    )


class _NumpyYamlDumper(yaml.Dumper):
    """YAML dumper that writes common NumPy values and tuples as plain YAML values.

    NumPy strings, booleans, integers and real floating-point numbers, and arrays of
    them, are written as plain YAML values. PyYAML picks a representer by exact type,
    so without this dumper such a scalar is not written as the ``str``, ``bool``,
    ``int`` or ``float`` it stands for: it becomes a
    ``!!python/object/apply:numpy...`` tag, which ``yaml.safe_load`` refuses to read.

    A ``tuple`` value, including an instance of a ``tuple`` subclass such as a
    ``NamedTuple``, is written as a plain YAML sequence instead of a
    ``!!python/tuple`` tag, which ``yaml.safe_load`` also refuses to read. A safe
    loader reads it back as a ``list``. Tuple mapping keys retain PyYAML's
    Python-specific representation and may require a full or unsafe loader. NumPy
    ``NaN`` mapping keys keep their tags too, which only an unsafe loader reads: as
    plain ``.nan``, distinct ``NaN`` keys would load back as one key. A tuple or an
    object array reached more than once is written once and then as an alias.

    Other NumPy values, such as complex numbers, datetimes or bytes, and arrays of
    them, are written with the Python-specific tags that PyYAML gives them, which keep
    their dtype but which safe loaders reject. So are masked arrays and empty arrays
    with more than one dimension, whose mask or shape a plain list cannot hold, and
    object arrays that hold themselves, directly or through other object arrays. So
    is a finite ``np.longdouble`` too large for a ``float``, or a nonzero one too
    small for it, which a plain value would turn into infinity or zero.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import yaml
        >>> from supervision.io.file import _NumpyYamlDumper
        >>> data = {"names": np.array(["cat", "dog"])}
        >>> text = yaml.dump(data, Dumper=_NumpyYamlDumper)
        >>> yaml.safe_load(text)["names"]
        ['cat', 'dog']

        ```
    """

    _representing_tagged = False

    def represent_data(self, data: Any) -> yaml.Node:
        """Represent tuples and supported NumPy values as plain Python values."""
        if self._representing_tagged:
            return super().represent_data(data)
        if isinstance(data, (tuple, np.ndarray)):
            plain_key = ("plain", id(data))
            aliases = cast(Mapping[object, yaml.Node], self.represented_objects)
            if plain_key in aliases:
                # Written before as a plain sequence: the checks below would choose
                # the same again, so the alias is written without repeating them.
                self.alias_key = plain_key
                return aliases[plain_key]
        if isinstance(data, tuple):
            return self._represent_plain_sequence(data)
        # A plain list cannot hold a mask, the shape of an empty array with more
        # than one dimension or a cycle of object arrays, so those arrays keep the
        # tag PyYAML writes for them.
        # A plain list only for arrays with a plain YAML form and nothing a list loses.
        if (
            # NumPy array of a dtype kind with a plain form; others keep the dtype tag.
            isinstance(data, np.ndarray)
            and data.dtype.kind in _PLAIN_YAML_ARRAY_KINDS
            # A masked array keeps its tag because a plain list cannot hold the mask.
            and not isinstance(data, np.ma.MaskedArray)
            # An empty 2D+ array keeps its tag: a plain list cannot hold its shape.
            and not (data.size == 0 and data.ndim > 1)
            # A self-holding object array keeps its tag: as lists it would never end.
            # Last because it walks the nested arrays.
            and not _holds_itself(data)
        ):
            if data.dtype.kind == "O" and data.ndim > 0:
                # Each visit would write a new list in full, so object arrays that
                # nest one array twice would grow the file exponentially.
                return self._represent_plain_sequence(data)
            # A zero-dimensional `np.longdouble` array gives back a NumPy scalar, so
            # the scalar conversion below still has to run on the result.
            data = data.tolist()
            if isinstance(data, tuple):
                # A scalar object array can hide a tuple and its existing alias.
                return self.represent_data(data)
        if isinstance(data, np.generic):
            # The dtype kind, not the class, decides: `np.timedelta64` subclasses
            # `np.signedinteger`, and `tolist()` hands `np.longdouble` back unchanged.
            kind = data.dtype.kind
            if kind == "U":
                data = str(data)
            elif kind == "b":
                data = bool(data)
            elif kind in "iu":
                data = int(data)
            elif kind == "f" and _fits_float(data):
                data = float(data)
        if isinstance(data, (np.ndarray, np.generic)):
            return self._represent_tagged_data(data)
        return super().represent_data(data)

    def _represent_plain_sequence(
        self, data: tuple[Any, ...] | np.ndarray
    ) -> yaml.Node:
        """Write a tuple or object array as a plain sequence, aliased on later visits.

        PyYAML writes an alias for an object it has written before, found by its
        identity. Each visit of an object array would write a new list with a new
        identity, so the node is recorded under the identity of ``data`` instead,
        where :meth:`~supervision.io.file._NumpyYamlDumper.represent_data` finds it.

        Args:
            data: Tuple, or object array with at least one dimension.

        Returns:
            The sequence node.

        Example:
            ```pycon
            >>> shared = np.array([1, "cat"], dtype=object)
            >>> text = yaml.dump(
            ...     [shared, shared], Dumper=_NumpyYamlDumper, default_flow_style=None
            ... )
            >>> print(text, end="")
            - &id001 [1, cat]
            - *id001

            ```
        """
        # Keep the plain sequence node separate from PyYAML's native ID for
        # a tagged tuple key or NumPy reconstruction tuple.
        alias_key = None if self.ignore_aliases(data) else ("plain", id(data))
        self.alias_key = alias_key
        if alias_key is not None:
            self.object_keeper.append(data)
        items = data.tolist() if isinstance(data, np.ndarray) else data
        return self.represent_sequence("tag:yaml.org,2002:seq", items)

    def _represent_tagged_data(self, data: Any) -> yaml.Node:
        """Preserve PyYAML's native tags and aliases throughout reconstruction.

        Args:
            data: Object to represent using PyYAML's native rules.

        Returns:
            YAML node produced by PyYAML's native representer.

        Example:
            ```pycon
            >>> text = yaml.dump({("cat",): ("dog",)}, Dumper=_NumpyYamlDumper)
            >>> text.count("!!python/tuple")
            1
            >>> yaml.full_load(text)
            {('cat',): ['dog']}

            ```
        """
        self._representing_tagged = True
        try:
            return super().represent_data(data)
        finally:
            self._representing_tagged = False

    def represent_mapping(
        self, tag: str, mapping: Any, flow_style: bool | None = None
    ) -> yaml.MappingNode:
        """Tag tuple and NumPy ``NaN`` keys, and preserve aliases across mappings.

        See :func:`~supervision.io.file._keeps_key_tag` for the keys that keep their
        tag.
        """
        # Use PyYAML's own mapping representation unless some key must keep its tag.
        if (
            # Tagged data is represented natively end to end, with no key handling.
            self._representing_tagged
            # Not a mapping with `items()`, which the pairs below are read from.
            or not hasattr(mapping, "items")
            # No key needs its tag kept. This scans every key, so it runs last.
            or not any(_keeps_key_tag(key) for key in mapping)
        ):
            return super().represent_mapping(tag, mapping, flow_style)

        node = yaml.MappingNode(tag, [], flow_style=flow_style)
        if self.alias_key is not None:
            self.represented_objects[self.alias_key] = node
        pairs = list(mapping.items())
        if self.sort_keys:
            try:
                pairs.sort()
            except TypeError:
                pass
        best_style = True
        for key, value in pairs:
            if _keeps_key_tag(key):
                node_key = self._represent_tagged_data(key)
            else:
                node_key = self.represent_data(key)
            node_value = self.represent_data(value)
            if not (isinstance(node_key, yaml.ScalarNode) and not node_key.style):
                best_style = False
            if not (isinstance(node_value, yaml.ScalarNode) and not node_value.style):
                best_style = False
            node.value.append((node_key, node_value))
        if flow_style is None:
            node.flow_style = (
                self.default_flow_style
                if self.default_flow_style is not None
                else best_style
            )
        return node


def list_files_with_extensions(
    directory: str | Path, extensions: Sequence[str] | None = None
) -> list[Path]:
    """List files in a directory with specified extensions or all files if no extensions
    are provided.

    Args:
        directory: The directory path as a string or Path object.
        extensions: A list or tuple of file extensions to filter. Extensions may be
            supplied with or without a leading dot (e.g. ``'jpg'`` and
            ``'.jpg'`` are equivalent). Matching is case-insensitive.
            Multi-part extensions are supported (e.g. ``'tar.gz'``). Pass
            ``None`` (default) to list all files; pass an empty list to
            return no files.

    Returns:
        A list of Path objects for the matching files.

    Examples:
        ```pycon
        >>> import supervision as sv
        >>> from pathlib import Path
        >>> import tempfile
        >>> # Keep a reference to the directory object
        >>> tmp_dir_obj = tempfile.TemporaryDirectory()
        >>> tmpdir = tmp_dir_obj.name
        >>> # Create test files
        >>> (Path(tmpdir) / "test1.txt").touch()
        >>> (Path(tmpdir) / "test2.md").touch()
        >>> (Path(tmpdir) / "test3.py").touch()
        >>> # List all files in the directory
        >>> files = sv.list_files_with_extensions(directory=tmpdir)
        >>> len(files)
        3
        >>> # Leading dot accepted; matching is case-insensitive
        >>> files = sv.list_files_with_extensions(
        ...     directory=tmpdir, extensions=['.txt', 'md'])
        >>> len(files)
        2

        ```
    """

    directory = Path(directory)
    files_with_extensions: list[Path] = []

    if extensions is not None:
        candidates = [p for p in directory.glob("*") if p.is_file()]
        path_index: dict[Path, set[str]] = {}
        for path in candidates:
            suffixes = [suffix.lower().lstrip(".") for suffix in path.suffixes]
            path_index[path] = {
                ".".join(suffixes[index:]) for index in range(len(suffixes))
            }
        seen_paths: set[Path] = set()
        for ext in extensions:
            normalized_extension = ext.lower().lstrip(".")
            if not normalized_extension:
                continue
            for path, path_extensions in path_index.items():
                if path not in seen_paths and normalized_extension in path_extensions:
                    files_with_extensions.append(path)
                    seen_paths.add(path)
    else:
        files_with_extensions.extend(p for p in directory.glob("*") if p.is_file())

    return files_with_extensions


def read_txt_file(file_path: str | Path, skip_empty: bool = False) -> list[str]:
    """Read a text file and return a list of strings without newline characters.
    Optionally skip empty lines.

    The file is decoded as UTF-8, whatever the platform's default encoding is, and
    a leading byte order mark is ignored.

    Args:
        file_path: The file path as a string or Path object.
        skip_empty: If True, skip lines that are empty or contain only
            whitespace. Default is False.

    Returns:
        A list of strings representing the lines in the text file.

    Examples:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from supervision.io.file import read_txt_file, save_text_file
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     file_path = Path(tmpdir) / "test.txt"
        ...     save_text_file(["line1", " ", "line3"], file_path)
        ...     print(read_txt_file(file_path))
        ...     print(read_txt_file(file_path, skip_empty=True))
        ['line1', ' ', 'line3']
        ['line1', 'line3']

        ```
    """
    with _open_txt_file(file_path) as file:
        return _read_txt_lines(file, skip_empty=skip_empty)


def _open_txt_file(file_path: str | Path) -> TextIO:
    """Open a text file for reading as UTF-8, ignoring a leading byte order mark.

    The decoding matches :func:`~supervision.io.file.read_txt_file`. Callers that also
    need the open handle, for example to identify the file they read with
    :func:`os.fstat`, pair it with :func:`~supervision.io.file._read_txt_lines`.

    Args:
        file_path: Path to the text file.

    Returns:
        The open text handle, which the caller owns and must close, for example by
        using it in a ``with`` statement.

    Example:
        ```pycon
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     path = Path(directory) / "labels.txt"
        ...     _ = path.write_text("0 0.5 0.5", encoding="utf-8-sig")
        ...     with _open_txt_file(path) as file:
        ...         text = file.read()
        >>> text
        '0 0.5 0.5'

        ```
    """
    return open(str(file_path), encoding="utf-8-sig")


def _read_txt_lines(file: TextIO, skip_empty: bool = False) -> list[str]:
    r"""Read the lines of an open text file without their newline characters.

    Args:
        file: Text file opened with :func:`~supervision.io.file._open_txt_file`.
        skip_empty: If True, skip lines that are empty or contain only whitespace.

    Returns:
        The remaining lines of `file`.

    Example:
        ```pycon
        >>> import io
        >>> _read_txt_lines(io.StringIO("a\n\n  \n b\n"), skip_empty=True)
        ['a', ' b']
        >>> _read_txt_lines(io.StringIO("a\n\n b"))
        ['a', '', ' b']

        ```
    """
    if skip_empty:
        return [line.rstrip("\n") for line in file if line.strip()]
    return [line.rstrip("\n") for line in file]


def save_text_file(lines: list[str], file_path: str | Path) -> None:
    """Write a list of strings to a text file, each string on a new line.

    The file is written as UTF-8, the encoding
    :func:`~supervision.io.file.read_txt_file` reads.

    Args:
        lines: The list of strings to be written to the file.
        file_path: The file path as a string or Path object.
    """
    with open(str(file_path), "w", encoding="utf-8") as file:
        for line in lines:
            file.write(line + "\n")


def read_json_file(file_path: str | Path) -> dict[str, Any]:
    """Read a json file and return a dict.

    The file is decoded as UTF-8, the encoding JSON files are written in, whatever
    the platform's default encoding is. A leading byte order mark is ignored.

    Args:
        file_path: The file path as a string or Path object.

    Returns:
        A dict of annotations information

    Examples:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> from supervision.io.file import read_json_file, save_json_file
        >>> data = {"key": "value", "list": [1, 2, 3]}
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     file_path = Path(tmpdir) / "test.json"
        ...     save_json_file(data, file_path)
        ...     print(read_json_file(file_path))
        {'key': 'value', 'list': [1, 2, 3]}

        ```
    """
    with open(str(file_path), encoding="utf-8-sig") as file:
        data = json.load(file)
    return data  # type: ignore


def save_json_file(
    data: dict[str, Any], file_path: str | Path, indent: int = 3
) -> None:
    """Write a dict to a json file.

    NumPy numbers, booleans and arrays are written as plain JSON values, and a
    ``pathlib.Path`` as a string. Both also work as dictionary keys, so
    ``{np.int64(1): 2}`` is written as ``{"1": 2}``.

    Args:
        data: dict with unique keys and value as pair.
        file_path: The file path as a string or Path object.
        indent: Number of spaces used to indent each nesting level.

    Raises:
        ValueError: If a NumPy or path key is written with the name of another key.
    """
    # Encoded before opening, so data that cannot be written keeps the old file.
    text = json.dumps(data, cls=NumpyJsonEncoder, indent=indent)
    with open(str(file_path), "w") as fp:
        fp.write(text)


def read_yaml_file(file_path: str | Path) -> dict[str, Any]:
    """Read a yaml file and return a dict.

    The file is decoded as UTF-8, whatever the platform's default encoding is.

    Args:
        file_path: The file path as a string or Path object.

    Returns:
        A dict of content information
    """
    with open(str(file_path), encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data  # type: ignore


def save_yaml_file(data: dict[str, Any], file_path: str | Path) -> None:
    """Save a dict to a yaml file.

    NumPy strings, booleans, integers and real floating-point numbers, and arrays of
    them, are written as plain YAML values that
    :func:`~supervision.io.file.read_yaml_file` and other safe YAML loaders can
    read. A ``tuple`` value, including an instance of a ``tuple`` subclass such as a
    ``NamedTuple``, is written as a plain YAML sequence and loads back as a ``list``.
    Tuple mapping keys retain Python-specific tags and may require a full or unsafe
    YAML loader, depending on their contents. NumPy ``NaN`` mapping keys, such as
    ``np.float32("nan")``, keep their tags too, which only an unsafe YAML loader
    reads: as plain ``.nan``, distinct ``NaN`` keys would load back as one key.
    Other NumPy values, such as complex numbers, may still be written with
    Python-specific tags, which safe loaders reject. So are masked arrays, empty
    arrays with more than one dimension and object arrays that hold themselves,
    directly or through other object arrays. So is a finite ``np.longdouble`` too
    large for a ``float``, or a nonzero one too small for it, which a plain value
    would turn into infinity or zero.

    Args:
        data: dict with unique keys and value as pair.
        file_path: The file path as a string or Path object.
    """
    with open(str(file_path), "w") as outfile:
        yaml.dump(
            data,
            outfile,
            Dumper=_NumpyYamlDumper,
            sort_keys=False,
            default_flow_style=None,
        )
