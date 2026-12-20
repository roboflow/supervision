"""Regression tests for the docs-stat refresh utility."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


def _seed_targets(tmp_path: Path, phrase: str = "38,000+ GitHub stars") -> Path:
    """Write every contract target under a temporary root and return that root."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in ("index.md", "llms.txt", "llms.full.txt", "llms-100k.txt"):
        (docs / name).write_text(f"Supervision has {phrase}.\n", encoding="utf-8")
    (tmp_path / "mkdocs.yml").write_text(
        "extra:\n  github_stars: 38000\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def seeded_updater(updater: ModuleType, tmp_path: Path) -> ModuleType:
    """Point the updater at a temporary copy of every file it rewrites."""
    updater.__dict__["REPO_ROOT"] = _seed_targets(tmp_path)
    return updater


@pytest.mark.parametrize(
    ("stars", "expected"),
    [
        pytest.param(39_000, "39,000+ GitHub stars", id="exact-thousand"),
        pytest.param(39_749, "39,000+ GitHub stars", id="below-nearly-threshold"),
        pytest.param(39_750, "nearly 40,000 GitHub stars", id="at-nearly-threshold"),
        pytest.param(40_000, "40,000+ GitHub stars", id="next-exact-thousand"),
    ],
)
def test_format_star_phrase_uses_documented_rounding(
    updater: ModuleType, stars: int, expected: str
) -> None:
    """Keep milestone and nearly-threshold prose behavior stable."""
    actual = updater.format_star_phrase(stars)

    assert actual == expected


def test_apply_updates_rewrites_every_documented_target(
    seeded_updater: ModuleType, tmp_path: Path
) -> None:
    """Refresh the landing page, all three LLM summaries, and the JSON-LD counter."""
    changed = seeded_updater.apply_updates(39_750, check_only=False)

    assert changed == [
        "docs/index.md",
        "docs/llms.txt",
        "docs/llms.full.txt",
        "docs/llms-100k.txt",
        "mkdocs.yml",
    ]
    assert (tmp_path / "docs/llms.txt").read_text(
        encoding="utf-8"
    ) == "Supervision has nearly 40,000 GitHub stars.\n"
    assert (tmp_path / "mkdocs.yml").read_text(encoding="utf-8") == (
        "extra:\n  github_stars: 39750\n"
    )


def test_apply_updates_rejects_mkdocs_without_its_counter_value(
    seeded_updater: ModuleType, tmp_path: Path
) -> None:
    """A config that dropped github_stars fails rather than leaving JSON-LD stale."""
    (tmp_path / "mkdocs.yml").write_text("extra:\n  version: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"mkdocs\.yml is missing"):
        seeded_updater.apply_updates(39_750, check_only=False)


def test_apply_updates_check_mode_reports_drift_without_writing(
    seeded_updater: ModuleType, tmp_path: Path
) -> None:
    """Report an outdated marker while preserving the source in check-only mode."""
    index = tmp_path / "docs/index.md"
    original = index.read_text(encoding="utf-8")

    changed = seeded_updater.apply_updates(39_750, check_only=True)

    assert "docs/index.md" in changed
    assert index.read_text(encoding="utf-8") == original


def test_apply_updates_rejects_a_target_without_its_required_marker(
    seeded_updater: ModuleType, tmp_path: Path
) -> None:
    """Fail instead of silently treating a broken updater target as current."""
    (tmp_path / "docs/index.md").write_text(
        "Supervision documentation.\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match=r"docs/index\.md is missing"):
        seeded_updater.apply_updates(39_750, check_only=False)


def test_rewrite_prose_preserves_a_linked_star_label(updater: ModuleType) -> None:
    """The LLM summaries link the label, so only the count may be rewritten."""
    original = "It has nearly 50,000 [GitHub stars](https://example.com) today."

    actual = updater.rewrite_prose(original, "51,000+ GitHub stars")

    assert actual == "It has 51,000+ [GitHub stars](https://example.com) today."


def _write_stats(
    path: Path, stars: list[int], *, schema_version: int = 2, state: bool = True
) -> Path:
    """Write a repo stats SVG whose state records one period per star count."""
    history = [
        {"end": f"2026-12-{day:02d}", "stars": count}
        for day, count in enumerate(stars, 1)
    ]
    payload = json.dumps({"history": history, "schema_version": schema_version})
    element = (
        f'<metadata id="weekly-metrics-state">{payload}</metadata>' if state else ""
    )
    path.write_text(f"<svg>{element}</svg>\n", encoding="utf-8")
    return path


class TestReadStarCount:
    """Reading the recorded star count back from the repo stats SVG."""

    def test_returns_the_newest_recorded_period(
        self, updater: ModuleType, tmp_path: Path
    ) -> None:
        """Use the last period, since earlier ones are history."""
        stats = _write_stats(tmp_path / "repo-stats.svg", [38_000, 38_400, 39_750])

        actual = updater.read_star_count(stats)

        assert actual == 39_750

    @pytest.mark.parametrize(
        ("kwargs", "stars", "message"),
        [
            pytest.param({"state": False}, [1], "no repo stats state", id="no-state"),
            pytest.param(
                {"schema_version": 1}, [1], "schema version 1", id="old-schema"
            ),
            pytest.param({}, [], "no recorded period", id="empty-history"),
        ],
    )
    def test_rejects_a_file_without_a_usable_count(
        self,
        updater: ModuleType,
        tmp_path: Path,
        kwargs: dict[str, Any],
        stars: list[int],
        message: str,
    ) -> None:
        """Fail loudly instead of quoting a count the file does not hold."""
        stats = _write_stats(tmp_path / "repo-stats.svg", stars, **kwargs)

        with pytest.raises(ValueError, match=message):
            updater.read_star_count(stats)


@pytest.mark.parametrize(
    ("stars", "exit_code", "report"),
    [
        pytest.param(38_000, 0, "docs stats are current", id="current"),
        pytest.param(39_750, 1, "stale: docs/index.md", id="stale"),
    ],
)
def test_main_check_reports_drift_against_the_recorded_count(
    seeded_updater: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stars: int,
    exit_code: int,
    report: str,
) -> None:
    """Compare the docs with the stats file passed on the command line."""
    stats = _write_stats(tmp_path / "repo-stats.svg", [stars])
    monkeypatch.setattr(
        sys, "argv", ["update_docs_stats", "--check", "--stats-file", str(stats)]
    )

    actual = seeded_updater.main()

    assert actual == exit_code
    assert report in capsys.readouterr().out
