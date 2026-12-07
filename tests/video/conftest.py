"""Shared fixtures for video tests."""

from pathlib import Path

import numpy as np
import pytest

from supervision import _cv2 as cv2


@pytest.fixture
def dummy_video_path(tmp_path: Path) -> str:
    """Write a ten-frame video for processing and metadata tests."""
    path = str(tmp_path / "dummy_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(path, fourcc, 25, (640, 480))
    for _ in range(10):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


@pytest.fixture
def indexed_video_path(tmp_path: Path) -> str:
    """Write ten frames whose brightness identifies their positions."""
    path = str(tmp_path / "indexed_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, 25, (64, 48))
    for index in range(10):
        writer.write(np.full((48, 64, 3), 20 * index + 10, dtype=np.uint8))
    writer.release()
    return path
