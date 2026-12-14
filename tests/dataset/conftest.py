"""Shared fixtures for dataset tests."""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def ragged_mask_with_hole() -> np.ndarray:
    """Build a ragged mask with a hole behind one-pixel-thick walls."""
    rows = [
        ".......",
        ".#.###.",
        ".#####.",
        "...###.",
        ".#..##.",
        ".####..",
        "..#..#.",
        "..#.#..",
        ".#####.",
        ".......",
    ]
    return np.array([[pixel == "#" for pixel in row] for row in rows])


def _with_zero_inode(
    stat_function: Callable[..., os.stat_result],
) -> Callable[..., os.stat_result]:
    """Wrap a stat function so that it reports inode 0."""

    def stat_without_inode(*args: Any, **kwargs: Any) -> os.stat_result:
        """Return the real file status with its inode number cleared."""
        fields = list(stat_function(*args, **kwargs))
        fields[stat.ST_INO] = 0
        return os.stat_result(fields)

    return stat_without_inode


def report_zero_inodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report inode 0 for every file, as `st_ino` allows without a file ID.

    Patches `Path.stat`, `os.stat` and `os.fstat` so that each code path hides the inode
    whichever of the three it calls, on every supported Python version.
    """
    monkeypatch.setattr(Path, "stat", _with_zero_inode(Path.stat))
    monkeypatch.setattr(os, "stat", _with_zero_inode(os.stat))
    monkeypatch.setattr(os, "fstat", _with_zero_inode(os.fstat))


@pytest.fixture
def hide_path_inodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide inodes from `Path.stat` only, so `shutil` still compares real file IDs."""
    monkeypatch.setattr(Path, "stat", _with_zero_inode(Path.stat))


@pytest.fixture
def hide_inodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide every file's inode for the duration of a test."""
    report_zero_inodes(monkeypatch)


@pytest.fixture(
    params=[pytest.param(False, id="inode"), pytest.param(True, id="no-inode")]
)
def inodes_hidden(request: pytest.FixtureRequest) -> bool:
    """Run a test once with real inodes and once with every inode reported as 0."""
    if request.param:
        request.getfixturevalue("hide_inodes")
    return bool(request.param)
