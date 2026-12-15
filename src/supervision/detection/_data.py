import inspect
import logging
import warnings
from itertools import chain
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from supervision.detection.shapes._typing import _DetectionDataType, _MetadataType
from supervision.utils.internal import DeprecatedProperty, SupervisionWarnings
from supervision.validators import _validate_data

logger = logging.getLogger(__name__)

# NumPy before 1.24 builds an object array from items of different shapes and
# only warns, while later versions raise ValueError. np.exceptions is 1.25+.
_RaggedArrayWarning = getattr(np, "exceptions", np).VisibleDeprecationWarning


def as_array_unless_ragged(value: Any) -> Any:
    """Converts a value to an array unless NumPy cannot stack its items.

    Args:
        value: A list or an array.

    Returns:
        The value as an array, or the value unchanged when its items have
            different shapes, such as polygons with different vertex counts.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", _RaggedArrayWarning)
        try:
            return np.asarray(value)
        except (ValueError, _RaggedArrayWarning):
            return value


def _data_values_equal(a: Any, b: Any) -> bool:
    """Compare dense values as arrays and ragged lists one row at a time.

    Args:
        a: A data value: an array, or a list that may be ragged.
        b: The data value to compare with.

    Returns:
        True if both values hold equal rows, False otherwise.

    Example:
        ```pycon
        >>> _data_values_equal([[1, 2], [3]], [[1, 2], [3]])
        True
        >>> _data_values_equal([[1, 2], [3]], [[1, 2], [4]])
        False

        ```
    """
    if isinstance(a, list):
        a = as_array_unless_ragged(a)
    if isinstance(b, list):
        b = as_array_unless_ragged(b)
    if isinstance(a, list) and isinstance(b, list):
        # Equal row counts first, because `zip(strict=True)` raises on unequal lengths;
        # then every pair of rows must match.
        return len(a) == len(b) and all(
            _data_values_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, list) or isinstance(b, list):
        return False
    return bool(np.array_equal(a, b))


def is_data_equal(
    data_a: _DetectionDataType,
    data_b: _DetectionDataType,
) -> bool:
    """Compare per-object data for detections or key points.

    Args:
        data_a, data_b: The data payloads of the instances.

    Returns:
        True if the data payloads are equal, False otherwise.
    """
    # Same keys first, so the loop never reads a key `data_b` lacks; then equal values.
    return data_a.keys() == data_b.keys() and all(
        _data_values_equal(data_a[key], data_b[key]) for key in data_a
    )


def is_metadata_equal(metadata_a: _MetadataType, metadata_b: _MetadataType) -> bool:
    """Compares the metadata payloads of two Detections instances.

    Args:
        metadata_a, metadata_b: The metadata payloads of the instances.

    Returns:
        True if the metadata payloads are equal, False otherwise.
    """
    # Same keys first, so the loop never reads a key `metadata_b` lacks; then values.
    return set(metadata_a.keys()) == set(metadata_b.keys()) and all(
        metadata_values_equal(metadata_a[key], metadata_b[key]) for key in metadata_a
    )


def merge_data(
    data_list: list[_DetectionDataType],
) -> _DetectionDataType:
    """Merges the data payloads of a list of Detections instances.

    Warning: Assumes that empty detections were filtered-out before passing data to
    this function.

    Args:
        data_list: The data payloads of the Detections instances. Each data payload
            is a dictionary with the same keys, and the values are either lists or
            npt.NDArray[np.generic].

    Returns:
        A single data payload containing the merged data. Fields containing only
            arrays remain arrays; fields containing a list become lists.

    Raises:
        ValueError: If data values within a single object have different lengths.
        ValueError: If dictionaries have different keys.
    """
    if not data_list:
        return {}

    all_keys_sets = [set(data.keys()) for data in data_list]
    if not all(keys_set == all_keys_sets[0] for keys_set in all_keys_sets):
        raise ValueError("All data dictionaries must have the same keys to merge.")

    for data in data_list:
        lengths = [len(value) for value in data.values()]
        if len(set(lengths)) > 1:
            raise ValueError(
                "All data values within a single object must have equal length."
            )

    merged_data: dict[str, Any] = {key: [] for key in all_keys_sets[0]}
    for data in data_list:
        for key in data:
            merged_data[key].append(data[key])

    for key in merged_data:
        if all(isinstance(item, np.ndarray) for item in merged_data[key]):
            ndim = merged_data[key][0].ndim
            if ndim == 1:
                merged_data[key] = np.hstack(merged_data[key])
            elif ndim > 1:
                merged_data[key] = np.vstack(merged_data[key])
            else:
                raise ValueError(f"Unexpected array dimension for key '{key}'.")
        elif all(isinstance(item, (list, np.ndarray)) for item in merged_data[key]):
            # Copy arrays before splitting rows to keep array inputs independent.
            values = (
                item.copy() if isinstance(item, np.ndarray) else item
                for item in merged_data[key]
            )
            merged_data[key] = list(chain.from_iterable(values))
        else:
            raise ValueError(
                f"Inconsistent data types for key '{key}'. Only np.ndarray and list "
                f"types are allowed."
            )

    return cast(_DetectionDataType, merged_data)


def metadata_values_equal(value_a: Any, value_b: Any) -> bool:
    """Check whether two metadata values can merge into one.

    Any value type may be passed. For non-array operands, comparisons that raise
    `ValueError`, `RuntimeError` or `TypeError` resolve to `False`. Other
    exceptions propagate.

    Args:
        value_a, value_b: The metadata values to compare.

    Returns:
        True if both values are considered equal, False otherwise.
    """
    if isinstance(value_a, np.ndarray) and isinstance(value_b, np.ndarray):
        # `equal_nan` makes an array holding NaN equal to itself, but NumPy rejects
        # the argument for non-floating dtypes, so it is only passed when both
        # operands are float arrays.
        both_floating = np.issubdtype(value_a.dtype, np.floating) and np.issubdtype(
            value_b.dtype, np.floating
        )
        if both_floating:
            return bool(np.array_equal(value_a, value_b, equal_nan=True))
        return bool(np.array_equal(value_a, value_b))
    if isinstance(value_a, np.ndarray) or isinstance(value_b, np.ndarray):
        return False
    try:
        return bool(value_a == value_b)
    except (ValueError, RuntimeError, TypeError):
        # Containers of arrays (list/dict/tuple of ndarray) and tensor types return
        # an elementwise result whose truth value is ambiguous; treat as unequal.
        return False


def merge_metadata(metadata_list: list[_MetadataType]) -> _MetadataType:
    """Merge metadata from a list of metadata dictionaries.

    This function combines the metadata dictionaries. If a key appears in more than one
    dictionary, the values must be identical for the merge to succeed.

    Warning: Assumes that empty detections were filtered-out before passing metadata to
    this function.

    Args:
        metadata_list: A list of metadata dictionaries to merge.

    Returns:
        A single merged metadata dictionary.

    Raises:
        ValueError: If there are conflicting values for the same key.
        ValueError: If dictionaries have different keys.
    """
    if not metadata_list:
        return {}

    all_keys_sets = [set(metadata.keys()) for metadata in metadata_list]
    if not all(keys_set == all_keys_sets[0] for keys_set in all_keys_sets):
        raise ValueError("All metadata dictionaries must have the same keys to merge.")

    merged_metadata: _MetadataType = {}
    for metadata in metadata_list:
        for key, value in metadata.items():
            if key not in merged_metadata:
                merged_metadata[key] = value
                continue

            other_value = merged_metadata[key]
            if not metadata_values_equal(value, other_value):
                if isinstance(value, np.ndarray) or isinstance(other_value, np.ndarray):
                    raise ValueError(
                        f"Conflicting metadata for key: '{key}': "
                        f"{type(value)}, {type(other_value)}."
                    )
                raise ValueError(f"Conflicting metadata for key: '{key}'.")

    return merged_metadata


def merge_metadata_lenient(
    metadata_list: list[_MetadataType],
) -> tuple[_MetadataType, set[str]]:
    """Merge metadata dictionaries, dropping keys that cannot be reconciled.

    Unlike :func:`~supervision.detection._data.merge_metadata`, which
    raises on any disagreement, this variant applies a lenient policy: a key
    survives only when every dictionary carries it
    and all of its values compare equal under
    :func:`~supervision.detection._data.metadata_values_equal`. Every
    other key is dropped and reported back so the caller can react to the loss.

    A single traversal both detects conflicts and builds the merged dictionary;
    the surviving value is the one from the first dictionary that carried the key.

    Pass only authoritative metadata dictionaries. Usually these come from nonempty
    detections; native empty results can carry authoritative frame and class policy.

    Args:
        metadata_list: A list of metadata dictionaries to merge.

    Returns:
        A 2-tuple of the merged metadata dictionary and the set of dropped keys.

    Examples:
        ```pycon
        >>> from supervision.detection._data import merge_metadata_lenient
        >>> merge_metadata_lenient([{"a": 1, "b": 2}, {"a": 1, "b": 3}])
        ({'a': 1}, {'b'})

        ```
    """
    merged_metadata: _MetadataType = {}
    occurrences: dict[str, int] = {}
    conflicting: set[str] = set()

    for metadata in metadata_list:
        for key, value in metadata.items():
            occurrences[key] = occurrences.get(key, 0) + 1
            if key in conflicting:
                continue
            if key not in merged_metadata:
                merged_metadata[key] = value
            elif not metadata_values_equal(merged_metadata[key], value):
                conflicting.add(key)

    dropped_keys = {
        key
        for key, count in occurrences.items()
        if key in conflicting or count != len(metadata_list)
    }
    return {
        key: value for key, value in merged_metadata.items() if key not in dropped_keys
    }, dropped_keys


def get_data_item(
    data: _DetectionDataType,
    index: int | slice | list[int] | npt.NDArray[np.integer | np.bool_],
) -> _DetectionDataType:
    """Retrieve a subset of the data dictionary based on the given index.

    Boolean lists act as masks. Integer-list selection allocates positions only
    for the requested rows, independent of the total number of data rows.

    Args:
        data: The data dictionary of the Detections object.
        index: The index or indices specifying the subset to retrieve.

    Returns:
        A subset of the data dictionary corresponding to the specified index.
    """
    subset_data: _DetectionDataType = {}
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            subset_data[key] = value if value.ndim == 0 else value[index]
        elif isinstance(value, list):
            if isinstance(index, slice):
                subset_data[key] = value[index]
            elif isinstance(index, list):
                positions = np.asarray(index)
                if positions.dtype == bool:
                    # Only masks need full-row positions; integer selections
                    # must not allocate for rows that were not requested.
                    positions = np.arange(len(value))[positions]
                subset_data[key] = [value[i] for i in positions]
            elif isinstance(index, np.ndarray):
                # Boolean mask array: keep the rows where it is True.
                if index.dtype == bool:
                    subset_data[key] = [
                        value[i] for i, index_value in enumerate(index) if index_value
                    ]
                else:
                    subset_data[key] = [value[i] for i in index]
            elif isinstance(index, int):
                subset_data[key] = [value[index]]
            else:
                raise TypeError(f"Unsupported index type: {type(index)}")
        else:
            raise TypeError(f"Unsupported data type for key '{key}': {type(value)}")

    return subset_data


def stack_optional(
    values: list[npt.NDArray[np.generic] | None], name: str
) -> npt.NDArray[np.generic] | None:
    """Stack the optional per-object arrays of several objects along axis 0.

    Args:
        values: One array or `None` per object being merged.
        name: Field name, used in the error message.

    Returns:
        `None` when every value is `None`, otherwise the concatenated arrays.

    Raises:
        ValueError: If only some of the values are `None`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> stack_optional([np.array([1, 2]), np.array([3])], "class_id").tolist()
        [1, 2, 3]
        >>> stack_optional([None, None], "class_id") is None
        True

        ```
    """
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError(f"All or none of the '{name}' fields must be None")
    return cast(
        npt.NDArray[np.generic],
        np.concatenate(cast(list[npt.NDArray[np.generic]], values), axis=0),
    )


def array_equal_or_none(
    first: npt.NDArray[np.generic] | None, second: npt.NDArray[np.generic] | None
) -> bool:
    """Compare two optional arrays, where `None` equals only `None`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> array_equal_or_none(np.array([1, 2]), np.array([1, 2]))
        True
        >>> array_equal_or_none(np.array([1, 2]), None)
        False
        >>> array_equal_or_none(None, None)
        True

        ```
    """
    if first is None or second is None:
        return first is None and second is None
    return bool(np.array_equal(first, second))


def set_data_item(
    data: _DetectionDataType,
    key: str,
    value: npt.NDArray[np.generic] | list[Any],
    count: int,
) -> None:
    """Validate a value and store it under `key` in a data dictionary.

    A list is stored as an array, unless NumPy cannot build one array from it, as
    with entries of different shapes; such a list is stored as given.

    Args:
        data: The data dictionary to update in place.
        key: The key to set.
        value: A list or array with one entry per object, or a zero-dimensional array.
        count: The number of objects the entry has to match.

    Raises:
        TypeError: If `value` is not a `np.ndarray` or `list`.
        ValueError: If `value` does not match `count`.

    Examples:
        ```pycon
        >>> import numpy as np
        >>> data = {}
        >>> set_data_item(data, "name", ["a", "b"], 2)
        >>> data["name"].tolist()
        ['a', 'b']
        >>> set_data_item(data, "name", ["a"], 2)
        Traceback (most recent call last):
        ...
        ValueError: Shape of np.ndarray for key 'name' must be (2,)

        ```
    """
    if not isinstance(value, (np.ndarray, list)):
        raise TypeError("Value must be a np.ndarray or a list")
    if isinstance(value, list):
        # Keep a list of items with different shapes as the constructors do.
        value = as_array_unless_ragged(value)
    _validate_data({key: value}, count)
    data[key] = value


_DATA_DEPRECATION = "deprecated in `0.34.0`, removed in `0.37.0`"


class AcceptsDeprecatedData(type):
    """Metaclass that lets a class renamed from `data` to `payload` still take `data=`.

    The keyword is forwarded to `payload` with a deprecation warning before
    `__init__` runs, so it also reaches a subclass whose `__init__` a new
    `@dataclass` decoration generated again. When both are given, `data` wins, so
    `dataclasses.replace(obj, data=...)` keeps working: it passes the current
    `payload` together with the new `data`.

    Examples:
        ```pycon
        >>> import warnings
        >>> class Box(metaclass=AcceptsDeprecatedData):
        ...     def __init__(self, payload=None):
        ...         self.payload = payload
        >>> with warnings.catch_warnings(record=True):
        ...     Box(data={"a": 1}).payload
        {'a': 1}

        ```
    """

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        """Create an instance, mapping a `data` keyword onto `payload`."""
        if "data" in kwargs:
            warnings.warn(
                f"Warning: 'data' in '{cls.__name__}.__init__' is "
                f"{_DATA_DEPRECATION}: use 'payload' instead.",
                category=SupervisionWarnings,
                stacklevel=2,
            )
            kwargs["payload"] = kwargs.pop("data")
        return super().__call__(*args, **kwargs)

    @property
    def __signature__(cls) -> inspect.Signature:
        """Report the signature of `__init__` without `self`, as for a plain class."""
        init = cls.__init__  # type: ignore[misc]
        parameters = list(inspect.signature(init).parameters.values())[1:]
        return inspect.Signature(parameters)


def deprecated_data_property(class_name: str) -> DeprecatedProperty:
    """Build the `data` property that forwards to `payload`.

    Args:
        class_name: Name of the owning class, used in the warning text.

    Returns:
        A :class:`~supervision.utils.internal.DeprecatedProperty` whose getter and
        setter read and assign `payload`, each warning that `data` is deprecated.

    Examples:
        ```pycon
        >>> import warnings
        >>> class Box:
        ...     payload = {"a": 1}
        ...     data = deprecated_data_property("Box")
        >>> with warnings.catch_warnings(record=True):
        ...     Box().data
        {'a': 1}

        ```
    """
    message = (
        f"'{class_name}.data' {_DATA_DEPRECATION}. Use '{class_name}.payload' instead."
    )

    def getter(self: Any) -> _DetectionDataType:
        """Return `payload` and warn that `data` is deprecated."""
        warnings.warn(message, category=SupervisionWarnings, stacklevel=2)
        return cast(_DetectionDataType, self.payload)

    def setter(self: Any, value: _DetectionDataType) -> None:
        """Assign `payload` and warn that `data` is deprecated."""
        warnings.warn(message, category=SupervisionWarnings, stacklevel=2)
        self.payload = value

    return DeprecatedProperty(
        getter, setter, doc=f"Deprecated: use `{class_name}.payload`."
    )


def migrate_data_state(state: dict[str, Any]) -> dict[str, Any]:
    """Move the `data` entry of an instance state saved before the rename to `payload`.

    Args:
        state: Instance `__dict__` restored from a pickle or a copy.

    Returns:
        The state with `data` stored under `payload`; a state without `data`, or one
        that already has `payload`, is returned unchanged.

    Examples:
        ```pycon
        >>> migrate_data_state({"xyxy": 1, "data": {"a": 1}})
        {'xyxy': 1, 'payload': {'a': 1}}
        >>> migrate_data_state({"payload": {}})
        {'payload': {}}

        ```
    """
    if "data" in state and "payload" not in state:
        state = {("payload" if key == "data" else key): v for key, v in state.items()}
    return state
