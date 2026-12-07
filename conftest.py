"""Apply metrics selection to both source doctests and the test suite."""

from pathlib import Path

import pytest
from _pytest.mark.expression import Expression


def _is_metrics_path(path: Path) -> bool:
    """Tell whether a path belongs to the `supervision.metrics` code or its tests."""
    posix_path = f"{path.as_posix()}/"
    return "/tests/metrics/" in posix_path or "/supervision/metrics/" in posix_path


def _deselects_metrics(markexpr: str) -> bool:
    """Tell whether the expression safely excludes metrics items.

    Use pytest's private ``Expression`` parser for its `-m` syntax. Defer to
    normal collection if evaluation depends on another marker or keyword filter.
    Invalid expressions are left for pytest to report.

    Example:
        >>> _deselects_metrics("not metrics")
        True
        >>> _deselects_metrics("not metrics or metrics")
        False
        >>> _deselects_metrics("metrics and skipif")
        False
    """
    if not markexpr:
        return False
    try:
        expression = Expression.compile(markexpr)
    except SyntaxError:
        return False

    uncertain = False

    def matches(name: str, /, **kwargs: object) -> bool:
        """Match the guaranteed marker and record any unknown conditions."""
        nonlocal uncertain
        if name != "metrics" or kwargs:
            uncertain = True
            return False
        return True

    selected = expression.evaluate(matches)
    return not selected and not uncertain


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Skip importing metrics modules when `-m` deselects them.

    A deselected module is still imported during collection, and the reference packages
    some metrics tests import at module level may not import in a minimal environment.
    """
    if _is_metrics_path(collection_path) and _deselects_metrics(
        config.option.markexpr or ""
    ):
        return True
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test and doctest of `supervision.metrics` with `metrics`.

    The metrics package needs the optional `metrics` extra and reference packages that
    some CI jobs do not install, so they deselect it with `-m "not metrics"`.
    """
    for item in items:
        if _is_metrics_path(Path(str(item.path))):
            item.add_marker(pytest.mark.metrics)
