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
