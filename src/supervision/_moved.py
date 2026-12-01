"""Deprecation shims for modules that moved to a new import path."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable, Mapping

from supervision.utils.internal import warn_deprecated

#: Release that deprecates every path moved by the layout refactor.
_DEPRECATED_IN = "0.33.0"

#: Release that removes every path moved by the layout refactor.
_REMOVE_IN = "0.36.0"


def moved_module(old_module_name: str, targets: Mapping[str, Iterable[str]]) -> None:
    """Re-export moved objects and warn when the legacy module is imported.

    Call this at the bottom of the old module. Its exports retain their identity,
    including class names resolved by older pickles. A split module can list
    several destinations.

    Args:
        old_module_name: Dotted name of the module that moved, normally `__name__`.
        targets: Maps each destination module to the names to re-export from it.

    Raises:
        KeyError: If `old_module_name` is not an imported module.
        AttributeError: If a destination module does not define a listed name.
    """
    old_module = sys.modules[old_module_name]
    for new_module_name, names in targets.items():
        new_module = importlib.import_module(new_module_name)
        for name in names:
            setattr(old_module, name, getattr(new_module, name))

    destinations = " or ".join(f"`{name}`" for name in targets)
    warn_deprecated(
        f"`{old_module_name}` is deprecated in `{_DEPRECATED_IN}` and will be "
        f"removed in `{_REMOVE_IN}`. Import from {destinations} instead."
    )
