"""Apply metrics selection to both source doctests and the test suite."""

from pathlib import Path

import pytest
from _pytest.mark.expression import Expression


def _is_metrics_path(path: Path) -> bool:
    """Tell whether a path belongs to the `supervision.metrics` code or its tests."""
    posix_path = f"{path.as_posix()}/"
    return "/tests/metrics/" in posix_path or "/supervision/metrics/" in posix_path


def _deselects_metrics(markexpr: str) -> bool:
    """Tell whether the expression rejects every item marked `metrics`.

    Use pytest's private ``Expression`` parser for its `-m` syntax, and try every
    value of the other markers and keyword filters the evaluation reads. Invalid
    expressions are left for pytest to report.

    Example:
        >>> _deselects_metrics("not slow and not metrics")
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

    pending: list[dict[str, bool]] = [{}]
    while pending:
        fixed = pending.pop()
        seen = dict(fixed)

        def matches(name: str, /, **kwargs: object) -> bool:
            """Hold `metrics` true and any other condition at its tried value."""
            if name == "metrics" and not kwargs:
                return True
            return seen.setdefault(f"{name}{sorted(kwargs.items())}", False)

        if expression.evaluate(matches):
            return False
        # Revisit each newly read condition as true, earlier new ones held false.
        new = [key for key in seen if key not in fixed]
        pending.extend(
            {**fixed, **dict.fromkeys(new[:index], False), key: True}
            for index, key in enumerate(new)
        )
    return True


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
