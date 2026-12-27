#!/usr/bin/env python3
"""Print the project dependencies with ``>=`` lower bounds pinned to ``==``.

Usage: ``pin_minimum_dependencies.py [--extra EXTRA ...] [PACKAGE ...]``. Without
packages every dependency is pinned, otherwise only the named ones. Each ``--extra``
adds the dependencies of that optional extra. The output is a requirements list that
installs the oldest versions the package claims to support.

Requires ``packaging``, plus ``tomli`` on Python 3.10.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from packaging.specifiers import SpecifierSet

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

_REQUIREMENT = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(\s*\[[^\]]*\])?([^;]*)(;.*)?$"
)
_LOWER_BOUND = re.compile(r">=\s*([^,\s]+)")


def _normalize(name: str) -> str:
    """Return the PEP 503 normalized form of a distribution name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def pin_minimum(requirement: str, selected: set[str]) -> str:
    """Replace the ``>=`` bound of a requirement with ``==`` when it is selected.

    Other specifiers on a pinned requirement are dropped. A minimum version that the
    full requirement excludes raises ``ValueError``; unselected requirements are
    returned unchanged.
    """
    match = _REQUIREMENT.match(requirement)
    if match is None:
        raise ValueError(f"cannot parse requirement {requirement!r}")
    name, extras, specifiers, marker = match.groups()
    lower_bound = _LOWER_BOUND.search(specifiers)
    if lower_bound is None or (selected and _normalize(name) not in selected):
        return requirement
    minimum = lower_bound.group(1)
    if not SpecifierSet(specifiers.strip().strip("()")).contains(
        minimum, prereleases=True
    ):
        raise ValueError(f"minimum {minimum} is excluded by {requirement!r}")
    return f"{name}{(extras or '').strip()}=={minimum}{marker or ''}"


def main() -> None:
    """Print the pinned dependencies of ``pyproject.toml``, one per line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packages", nargs="*", help="only pin these packages")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        help="also include this optional extra; can be repeated",
    )
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    args = parser.parse_args()

    selected = {_normalize(package) for package in args.packages}
    project = tomllib.loads(args.pyproject.read_text("utf-8"))["project"]
    dependencies = list(project["dependencies"])
    optional_dependencies = project.get("optional-dependencies", {})
    for extra in args.extra:
        if extra not in optional_dependencies:
            parser.error(f"unknown extra {extra!r}")
        dependencies.extend(optional_dependencies[extra])
    for dependency in dependencies:
        print(pin_minimum(dependency, selected))


if __name__ == "__main__":
    main()
