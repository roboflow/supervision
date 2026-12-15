import functools
import inspect
import os
import warnings
from collections.abc import Callable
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


class DeprecatedProperty(property):
    """A property that only forwards an old name to its replacement.

    The subclass marks the alias, so helpers such as
    :func:`~supervision.utils.internal.get_instance_variables` can skip it without
    reading it and triggering its deprecation warning.
    """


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
        >>> 'payload' in variables
        True

        ```
    """
    if isinstance(instance, type):
        raise ValueError("Only class instances are supported, not classes.")

    instance_class = instance.__class__
    names = [name for name in dir(instance) if not name.startswith("_")]
    # Look the class attribute up without calling it, so a deprecated alias is
    # skipped without being read, which would warn.
    class_attributes = {
        name: inspect.getattr_static(instance_class, name, None) for name in names
    }
    fields = set()
    for name in names:
        attribute = class_attributes[name]
        # A deprecated alias repeats another field, so it never counts as one.
        if isinstance(attribute, DeprecatedProperty):
            continue
        if isinstance(attribute, property) and not include_properties:
            continue
        if not callable(getattr(instance, name)):
            fields.add(name)

    return fields
