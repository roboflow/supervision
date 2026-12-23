import functools
import inspect
import os
import warnings
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any, Generic, TypeVar

import numpy as np
import numpy.typing as npt


def _to_numpy(value: Any) -> npt.NDArray[Any]:
    """Return a NumPy property directly or convert a tensor through the CPU.

    A `bfloat16` tensor has no NumPy dtype, so it is widened to `float32` first; every
    other dtype keeps its own precision.
    """
    if isinstance(value, np.ndarray):
        return value
    tensor = value.cpu()
    if str(getattr(tensor, "dtype", None)) == "torch.bfloat16":
        tensor = tensor.float()
    result: npt.NDArray[Any] = tensor.numpy()
    return result


class SupervisionWarnings(Warning):
    """Supervision warning category.

    Set the deprecation warnings visibility for Supervision library. You can set the
    environment variable SUPERVISION_DEPRECATION_WARNING to '0' to disable the
    deprecation warnings. The legacy misspelled SUPERVISON_DEPRECATION_WARNING variable
    is still accepted.
    """

    pass


def format_warning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    """Format a warning the same way as the default formatter, but also include the
    category name in the output."""
    return f"{category.__name__}: {message}\n"


deprecation_warning_env = os.getenv(
    "SUPERVISION_DEPRECATION_WARNING",
    os.getenv("SUPERVISON_DEPRECATION_WARNING"),
)
if deprecation_warning_env == "0":
    warnings.simplefilter("ignore", SupervisionWarnings)
else:
    warnings.simplefilter("always", SupervisionWarnings)


def warn_deprecated(message: str) -> None:
    """Issue a warning that a function is deprecated.

    Args:
        message: The message to display when the function is called.
    """
    warnings.warn(message, category=SupervisionWarnings, stacklevel=2)


#: Warning stream for the ``stream`` argument of pydeprecate's ``deprecated``
#: decorator. pydeprecate emits ``FutureWarning`` by default, which the
#: ``SUPERVISION_DEPRECATION_WARNING`` filter above does not cover; routing decorated
#: deprecations through :class:`~supervision.utils.internal.SupervisionWarnings` lets
#: that setting silence them like :func:`~supervision.utils.internal.warn_deprecated`.
_DEPRECATION_WARNING_STREAM = functools.partial(
    warnings.warn, category=SupervisionWarnings
)

#: Keyword pydeprecate's ``deprecated`` decorator reads a custom warning template
#: from. pydeprecate 0.12 renamed its old keyword to ``message_template`` and warns
#: with ``FutureWarning`` whenever a decorator uses the old name.
_DEPRECATION_TEMPLATE_KEYWORD = "message_template"


def deprecated_parameter(
    old_parameter: str,
    new_parameter: str,
    map_function: Callable[[Any], Any] = lambda x: x,
    warning_message: str = "Warning: '{old_parameter}' in '{function_name}' is "
    "deprecated: use '{new_parameter}' instead.",
    **message_kwargs: Any,
) -> Callable[[Any], Any]:
    """A decorator to mark a function's parameter as deprecated and issue a warning when
    used.

    Args:
        old_parameter: The name of the deprecated parameter.
        new_parameter: The name of the parameter that should be used instead.
        map_function: A function used to map the value of the old
            parameter to the new parameter. Defaults to the identity function.
        warning_message: The warning message to be displayed when the
            deprecated parameter is used. Defaults to a generic warning message with
            placeholders for the old parameter, new parameter, and function name.
        **message_kwargs: Additional keyword arguments that can be used to customize
            the warning message.

    Returns:
        A decorator function that can be applied to mark a function's
            parameter as deprecated.

    Examples:
        ```pycon
        >>> from supervision.utils.internal import deprecated_parameter
        >>> import warnings
        >>> @deprecated_parameter(
        ...     old_parameter='old_name',
        ...     new_parameter='new_name'
        ... )
        ... def example_function(new_name=None):
        ...     return new_name
        >>> # Calling with new parameter works normally
        >>> example_function(new_name='value')
        'value'
        >>> # Calling with old parameter triggers warning but still works
        >>> with warnings.catch_warnings(record=True):
        ...     result = example_function(old_name='deprecated_value')
        ...     print(result)
        deprecated_value

        ```
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if old_parameter in kwargs:
                if args and hasattr(args[0], "__class__"):
                    class_name = args[0].__class__.__name__
                    function_name = f"{class_name}.{func.__name__}"
                else:
                    function_name = func.__name__

                warn_deprecated(
                    message=warning_message.format(
                        function_name=function_name,
                        old_parameter=old_parameter,
                        new_parameter=new_parameter,
                        **message_kwargs,
                    )
                )

                kwargs[new_parameter] = map_function(kwargs.pop(old_parameter))

            return func(*args, **kwargs)

        return wrapper

    return decorator


T = TypeVar("T")


class classproperty(Generic[T]):
    """A decorator that combines @classmethod and @property.

    It allows a method to be accessed as a property of the class, rather than an
    instance, similar to a classmethod.

    Usage:
        @classproperty
        def my_method(cls):
            ...
    """

    def __init__(self, fget: Callable[..., T]) -> None:
        """
        Args:
            The function that is called when the property is accessed.
        """
        self.fget = fget

    def __get__(self, owner_self: Any, owner_cls: type | None = None) -> T:
        """Override the __get__ method to return the result of the function call.

        Args:
            owner_self: The instance through which the attribute was accessed, or None.
                Irrelevant for class properties.
            owner_cls: The class through which the attribute was accessed.

        Returns:
            The result of calling the function stored in 'fget' with 'owner_cls'.
        """
        if self.fget is None:
            raise AttributeError("unreadable attribute")
        return self.fget(owner_cls)


def get_instance_variables(instance: Any, include_properties: bool = False) -> set[str]:
    """Get the public variables of a class instance.

    Args:
        instance: The instance of a class
        include_properties: Whether to include properties in the result

    Usage:
        ```pycon
        >>> from supervision.utils.internal import get_instance_variables
        >>> import numpy as np
        >>> from supervision import Detections
        >>> detections = Detections(xyxy=np.array([[1, 2, 3, 4]]))
        >>> variables = get_instance_variables(detections)
        >>> 'xyxy' in variables
        True
        >>> 'data' in variables
        True

        ```
    """
    if isinstance(instance, type):
        raise ValueError("Only class instances are supported, not classes.")

    fields = {
        name
        for name, val in inspect.getmembers(instance)
        if not callable(val) and not name.startswith("_")
    }

    if not include_properties:
        properties = {
            name
            for name, val in inspect.getmembers(instance.__class__)
            if isinstance(val, property)
        }
        fields -= properties

    return fields


def unwrap_legacy_real_scalar(
    value: Any, *, temporal: str = "none", python_complex: bool = False
) -> tuple[Any, bool]:
    """Unwrap one numeric value as 0.34.1 converted it and flag deprecated types.

    A one-element array, also nested or object-wrapped, is unwrapped to its element.
    A boolean, a NumPy complex number with zero imaginary part and, as `temporal`
    selects, a non-NaT date or time value converted to a number in 0.34.1. They are
    returned as a real number with the flag set, so the caller warns once and keeps
    the old result until the removal. Any other value is returned unchanged for the
    caller to validate.

    Args:
        value: Raw value, possibly wrapped in one-element arrays.
        temporal: `"none"` leaves date and time values alone, `"timedelta"` converts
            a `numpy.timedelta64` whose stored count is an integer, and `"any"`
            converts every non-NaT date and time value. All use the stored count.
        python_complex: Also convert a Python complex number with zero imaginary
            part, which only some 0.34.1 callers converted.

    Returns:
        The unwrapped value and whether a deprecated type was converted.

    Raises:
        ValueError: If a wrapping array is masked or contains itself.

    Example:
        ```pycon
        >>> unwrap_legacy_real_scalar(np.array(True))
        (1, True)
        >>> unwrap_legacy_real_scalar(7)
        (7, False)

        ```
    """
    seen: set[int] = set()
    while isinstance(value, np.ndarray) and value.size == 1:
        # A masked element has no value, and its hidden data must never stand in.
        if np.ma.is_masked(value):
            raise ValueError("masked value")
        # A self-referential object array has no scalar to unwrap.
        if id(value) in seen:
            raise ValueError("cyclic value")
        seen.add(id(value))
        value = value.flat[0]
    if isinstance(value, (bool, np.bool_)):
        return int(value), True
    if isinstance(value, np.complexfloating) or (
        python_complex and isinstance(value, complex)
    ):
        return (value.real, True) if value.imag == 0 else (value, False)
    is_timedelta = isinstance(value, np.timedelta64)
    is_datetime = isinstance(value, np.datetime64)
    if (is_timedelta or is_datetime) and temporal != "none" and not np.isnat(value):
        # Only an integer stored count converted before in `"timedelta"` mode; days
        # and shorter calendar-free units came back as `datetime.timedelta`.
        if temporal == "any" or (is_timedelta and isinstance(value.item(), int)):
            return int(value.astype(np.int64)), True
    return value, False


def _without_broadcast_repeats(values: npt.ArrayLike) -> np.ndarray:
    """Keep one copy along each zero-stride axis without expanding the view.

    Args:
        values: Array or array-like, possibly a broadcast view.

    Returns:
        An array holding one element along every axis that repeats one value.
        It is a view when the input is an array.

    Example:
        ```pycon
        >>> _without_broadcast_repeats(np.broadcast_to(np.arange(3), (1000, 3))).shape
        (1, 3)

        ```
    """
    array = np.asarray(values)
    if 0 not in array.strides:
        return array
    index = tuple(slice(1) if stride == 0 else slice(None) for stride in array.strides)
    return array[index]


def reports_mask(value: Any) -> bool:
    """Ask a value that is not a real masked array for its mask, as before.

    Args:
        value: Directly passed input of any class.

    Returns:
        Whether the value reports a masked element.

    Example:
        ```pycon
        >>> reports_mask([1, 2])
        False

        ```
    """
    real_masked = issubclass(type(value), np.ma.MaskedArray)
    return not real_masked and bool(np.ma.is_masked(value))


def has_masked_values(values: Any) -> bool:
    """Check the original input for masks after `np.asarray` has accepted it.

    Check NumPy masked arrays (including `np.ma.masked` and 0-D arrays) directly,
    in stored list or tuple items (including namedtuples), and as object array
    cells. Other containers and custom iteration, indexing or array protocols
    are outside this guarantee.

    Args:
        values: Original scalar, sequence or array, since conversion can drop masks.

    Returns:
        Whether a masked element occurs within NumPy's 64 nesting levels.

    Example:
        ```pycon
        >>> has_masked_values([np.ma.array([1, 2], mask=[False, True]), [3, 4]])
        True

        ```
    """
    # Visit shared rows at their shallowest depth before applying the depth limit.
    pending = deque([(values, 0)])
    seen = {id(values)}
    while pending:
        value, depth = pending.popleft()
        # The built-in readers below need the real type, but `isinstance` also
        # accepts the type a proxy only reports through `__class__`.
        kind = type(value)
        if issubclass(kind, np.ma.MaskedArray):
            mask = np.ma.getmask(value)
            if mask is not np.ma.nomask:
                mask = _without_broadcast_repeats(mask)
                # Structured masks need a boolean reduction across all fields.
                if mask.dtype.names is not None:
                    mask = np.ma.flatten_mask(mask)
                if mask.any():
                    return True
        # Read stored items even when a subclass overrides iteration.
        items: Iterator[Any]
        if depth < 64 and issubclass(kind, list):
            items = list.__iter__(value)
        elif depth < 64 and issubclass(kind, tuple):
            items = tuple.__iter__(value)
        elif issubclass(kind, np.ndarray) and np.asarray(value).dtype.kind == "O":
            # Cells are read past the depth limit: a 0-D array adds no dimension.
            # NumPy's flat iterator is limited to 32 dimensions even on NumPy 2.
            array = _without_broadcast_repeats(value)
            cells = map(array.item, range(array.size))
            items = (
                cell for cell in cells if issubclass(type(cell), np.ma.MaskedArray)
            )
        else:
            continue
        for item in items:
            if (
                not issubclass(type(item), (list, tuple, np.ndarray))
                or id(item) in seen
            ):
                continue
            seen.add(id(item))
            pending.append((item, depth + 1))
    return False


def unwrap_legacy_real_elements(
    values: Any, *, temporal: str = "none", python_complex: bool = False
) -> tuple[npt.NDArray[Any], bool]:
    """Apply :func:`~supervision.utils.internal.unwrap_legacy_real_scalar` to each
    element of `values`.

    Elements are read from an object array, so each keeps its own type and unit
    instead of being promoted to one common NumPy dtype.

    Args:
        values: Nested sequence or array of raw values.
        temporal: How date and time elements convert, as for the scalar helper.
        python_complex: Also convert Python complex numbers with zero imaginary part.

    Returns:
        An object array of the unwrapped elements in the shape of `values`, and
        whether any element had a deprecated type.

    Raises:
        ValueError: If any value is masked or a scalar wrapper contains itself.

    Example:
        ```pycon
        >>> elements, deprecated = unwrap_legacy_real_elements([[True, 2], [3, 4]])
        >>> elements.tolist(), deprecated
        ([[1, 2], [3, 4]], True)

        ```
    """
    if has_masked_values(values) or reports_mask(values):
        raise ValueError("masked value")
    source = np.asarray(values, dtype=object)
    elements: list[Any] = []
    deprecated = False
    for element in source.flat:
        element, flagged = unwrap_legacy_real_scalar(
            element, temporal=temporal, python_complex=python_complex
        )
        elements.append(element)
        deprecated = deprecated or flagged
    result = np.empty(len(elements), dtype=object)
    result[:] = elements
    return result.reshape(source.shape), deprecated
