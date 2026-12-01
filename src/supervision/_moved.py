"""Deprecation shims for modules that moved to a new import path."""

from __future__ import annotations

import importlib
import inspect
import sys
from collections.abc import Iterable, Mapping
from typing import Any

from deprecate import deprecated_class, deprecated_instance

from supervision.utils.internal import _DEPRECATION_WARNING_STREAM

#: Release that deprecates every path moved by the layout refactor.
_DEPRECATED_IN = "0.33.0"

#: Release that removes every path moved by the layout refactor.
_REMOVE_IN = "0.36.0"


def _deprecation_message(old_module_name: str, name: str, new_module_name: str) -> str:
    """Build the warning text that tells a caller where `name` lives now."""
    return (
        f"`{old_module_name}.{name}` is deprecated in `{_DEPRECATED_IN}` and will be "
        f"removed in `{_REMOVE_IN}`. Import `{name}` from `{new_module_name}` instead."
    )


def _deprecated_alias(
    old_module_name: str, name: str, new_module_name: str, target: Any
) -> Any:
    """Return an alias of `target` that warns once when it is first used.

    Classes and enums go through `deprecated_class`, so calling the alias builds the new
    class, `isinstance` and `issubclass` accept instances of either name, and
    subclassing still works. Every other object (functions, constants) is wrapped by
    `deprecated_instance`, which forwards reads and calls.
    """
    message = _deprecation_message(old_module_name, name, new_module_name)
    if inspect.isclass(target):
        stub = type(
            name,
            (),
            {"__doc__": target.__doc__, "__module__": old_module_name},
        )
        decorator = deprecated_class(
            target=target,
            deprecated_in=_DEPRECATED_IN,
            remove_in=_REMOVE_IN,
            stream=_DEPRECATION_WARNING_STREAM,
            message_template=message,
        )
        return decorator(stub)
    return deprecated_instance(
        target,
        name=name,
        deprecated_in=_DEPRECATED_IN,
        remove_in=_REMOVE_IN,
        stream=_DEPRECATION_WARNING_STREAM,
        message_template=message,
    )


def moved_module(old_module_name: str, targets: Mapping[str, Iterable[str]]) -> None:
    """Make a module that moved keep forwarding its public names.

    Call it once at the bottom of the old module's file. Each name listed under a
    new module becomes a deprecated alias of the object that new module holds, so
    an import through the old path keeps working and warns through the shared
    `SupervisionWarnings` stream. A module whose names landed in several new
    modules passes several entries in one call.

    Args:
        old_module_name: Dotted name of the module that moved, normally `__name__`.
        targets: Maps the dotted name of each new module to the public names it
            now holds.

    Raises:
        KeyError: If `old_module_name` is not an imported module.
        AttributeError: If a new module does not define a listed name.
    """
    old_module = sys.modules[old_module_name]
    for new_module_name, names in targets.items():
        new_module = importlib.import_module(new_module_name)
        for name in names:
            setattr(
                old_module,
                name,
                _deprecated_alias(
                    old_module_name, name, new_module_name, getattr(new_module, name)
                ),
            )
