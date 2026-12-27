"""Tests for the arguments the Inference example scripts pass to a model."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "script",
    [
        "compact_mask/bench_inference_api.py",
        "count_people_in_zone/inference_example.py",
        "speed_estimation/inference_example.py",
        "time_in_zone/inference_file_example.py",
        "time_in_zone/inference_naive_stream_example.py",
        "tracking/inference_example.py",
        "traffic_analysis/inference_example.py",
    ],
)
def test_infer_receives_iou_threshold(repo_root: Path, script: str) -> None:
    """Inference ignores unknown keywords such as `iou`, so the exact name matters."""
    tree = ast.parse((repo_root / "examples" / script).read_text(encoding="utf-8"))

    infer_keywords = [
        {keyword.arg for keyword in node.keywords}
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(".infer")
    ]

    assert ["iou_threshold" in keywords for keywords in infer_keywords] == [True]
