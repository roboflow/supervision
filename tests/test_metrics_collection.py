"""Verify marker selection for metrics tests and doctests."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def _count_metrics(markexpr: str, root: Path, environment: dict[str, str]) -> int:
    """Count items pytest collects from the metrics package and its tests."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "--color=no",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:xdist",
            "-m",
            markexpr,
            "src/supervision/metrics",
            "tests/metrics",
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        check=False,
        timeout=30,
    )
    stdout = completed.stdout.decode("utf-8", errors="replace")
    # Zero must mean nothing was imported, so a "(N deselected)" zero does not match.
    match = re.search(
        r"^(?:no tests collected in |(\d+)(?:/\d+)? tests? collected )",
        stdout,
        re.MULTILINE,
    )
    assert match, (
        f"Unexpected collection summary: {stdout.splitlines()[-1:]}\n"
        f"{completed.stderr!r}"
    )
    count = int(match[1] or 0)
    expected_exit = pytest.ExitCode.OK if count else pytest.ExitCode.NO_TESTS_COLLECTED
    assert completed.returncode == expected_exit, completed.stderr
    return count


@pytest.mark.parametrize(
    ("markexpr", "expected_count"),
    [
        pytest.param("not metrics", 0, id="excludes-metrics"),
        pytest.param("not slow and not metrics", 0, id="excludes-metrics-last"),
        pytest.param(
            "not metrics or metrics",
            None,
            marks=pytest.mark.metrics,
            id="includes-metrics",
        ),
    ],
)
def test_marker_expression_controls_metrics_collection(
    pytestconfig: pytest.Config, markexpr: str, expected_count: int | None
) -> None:
    """Skip metrics at collection only when the marker expression excludes them."""
    root = pytestconfig.rootpath
    environment = os.environ.copy()
    environment.pop("PYTEST_ADDOPTS", None)
    expected = (
        expected_count
        if expected_count is not None
        else _count_metrics("metrics", root, environment)
    )

    count = _count_metrics(markexpr, root, environment)

    assert count == expected
    assert expected_count == 0 or count > 0


@pytest.mark.metrics
def test_mixed_marker_expression_keeps_metrics_tests(
    pytestconfig: pytest.Config,
) -> None:
    """Keep metrics paths when another marker decides which items match."""
    environment = os.environ.copy()
    environment.pop("PYTEST_ADDOPTS", None)

    count = _count_metrics("metrics and skipif", pytestconfig.rootpath, environment)

    assert count > 0
