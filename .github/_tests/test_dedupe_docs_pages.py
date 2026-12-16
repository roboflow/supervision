"""Tests for the notebook-page deduplication run on the ``gh-pages`` checkout."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest


@pytest.fixture
def dedupe(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """Load the deduplication script."""
    return load_script("dedupe_docs_pages")


def _write_page(
    root: Path, version: str, body: str, *, head: str = "", section: str = "notebooks"
) -> Path:
    """Write one page under `section` for `version` and return its path."""
    page = root / version / section / "demo" / "index.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(f"<head>{head}</head><article>{body}</article>", encoding="utf-8")
    return page


def _sources(report: Any) -> dict[str, str]:
    """Map each replaced page's version to the version it now loads from."""
    return {
        page.split("/")[0]: source.split("/")[0] for page, source in report.replaced
    }


class TestDedupe:
    """What `dedupe` replaces, keeps and removes."""

    def test_unchanged_pages_load_from_the_version_that_last_changed(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Repeats point back to the change, ordered by version and not by name."""
        for version, body in [("0.9.0", "a"), ("0.10.0", "a"), ("0.11.0", "b")]:
            _write_page(tmp_path, version, body)
        _write_page(tmp_path, "0.12.0", "b")

        report = dedupe.dedupe(tmp_path)

        assert _sources(report) == {"0.10.0": "0.9.0", "0.12.0": "0.11.0"}

    def test_changed_page_is_kept(self, dedupe: ModuleType, tmp_path: Path) -> None:
        """A page whose content differs keeps its own copy."""
        _write_page(tmp_path, "1.0.0", "a")
        _write_page(tmp_path, "1.1.0", "b")

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_renamed_header_tab_is_a_change(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A loader would show the other release's tabs, so the page stays."""
        for version, tab in [("1.0.0", "About"), ("1.1.0", "Community")]:
            page = _write_page(tmp_path, version, "a")
            tabs = f'<nav class="md-tabs"><a href="../">{tab}</a></nav>'
            page.write_text(tabs + page.read_text(encoding="utf-8"), encoding="utf-8")

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_pages_outside_notebooks_are_left_alone(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A repeated guide page stays a real copy."""
        _write_page(tmp_path, "1.0.0", "a", section="how_to")
        _write_page(tmp_path, "1.1.0", "a", section="how_to")

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_same_image_name_with_other_bytes_is_a_change(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Identical markup embedding a different picture is not a repeat."""
        for version, picture in [("1.0.0", b"old"), ("1.1.0", b"new")]:
            _write_page(tmp_path, version, '<img src="a.png">')
            (tmp_path / version / "notebooks" / "demo" / "a.png").write_bytes(picture)

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_latest_and_develop_pages_are_left_alone(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Only numbered releases take part; ``.ipynb`` copies go everywhere."""
        pages = [_write_page(tmp_path, name, "a") for name in ("develop", "latest")]
        notebook = tmp_path / "latest" / "notebooks" / "demo" / "demo.ipynb"
        notebook.write_text("{}", encoding="utf-8")
        _write_page(tmp_path, "1.0.0", "a")
        before = [page.read_text(encoding="utf-8") for page in pages]

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []
        assert [page.read_text(encoding="utf-8") for page in pages] == before
        assert not notebook.exists()

    def test_dry_run_writes_nothing(self, dedupe: ModuleType, tmp_path: Path) -> None:
        """A dry run reports the replacement and leaves the file as it was."""
        _write_page(tmp_path, "1.0.0", "a")
        page = _write_page(tmp_path, "1.1.0", "a")
        before = page.read_text(encoding="utf-8")

        report = dedupe.dedupe(tmp_path, dry_run=True)

        assert _sources(report) == {"1.1.0": "1.0.0"}
        assert page.read_text(encoding="utf-8") == before

    def test_next_release_extends_the_same_source(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A later run points new repeats at a real page, never at a loader."""
        _write_page(tmp_path, "1.0.0", "a")
        _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)
        _write_page(tmp_path, "1.2.0", "a")

        report = dedupe.dedupe(tmp_path)

        assert _sources(report) == {"1.2.0": "1.0.0"}
        assert report.stale == []

    def test_redeployed_source_is_reported_stale(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A source that no longer holds the replaced content is named."""
        _write_page(tmp_path, "1.0.0", "a")
        _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)
        _write_page(tmp_path, "1.0.0", "rewritten")

        report = dedupe.dedupe(tmp_path)

        assert report.stale == ["1.1.0/notebooks/demo/index.html"]
        assert dedupe.main([str(tmp_path)]) == 1


class TestLoader:
    """What the replacement page asks the browser to do."""

    def test_assets_missing_from_the_requested_version_come_from_the_source(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A theme file only the source version has is rewritten to point there."""
        head = '<script src="../../main.1.js"></script>'
        _write_page(tmp_path, "1.0.0", "a", head=head)
        (tmp_path / "1.0.0" / "main.1.js").write_text("old", encoding="utf-8")
        page = _write_page(tmp_path, "1.1.0", "a")

        dedupe.dedupe(tmp_path)

        loader = page.read_text(encoding="utf-8")
        assert '"../../../1.0.0/notebooks/demo/"' in loader
        assert '[["../../main.1.js", "../../../1.0.0/main.1.js"]]' in loader

    def test_banner_is_stripped_only_while_the_release_is_newest(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """The older-version warning returns once another release ships."""
        _write_page(tmp_path, "1.0.0", "a")
        page = _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)
        assert "var isCurrent = true;" in page.read_text(encoding="utf-8")
        _write_page(tmp_path, "1.2.0", "b")

        dedupe.dedupe(tmp_path)

        assert "var isCurrent = false;" in page.read_text(encoding="utf-8")


@pytest.mark.parametrize(("budget", "status"), [("1", 0), ("0.000001", 1)])
def test_size_check_fails_over_budget(
    dedupe: ModuleType, tmp_path: Path, budget: str, status: int
) -> None:
    """The size check is the signal that the site is running out of room."""
    _write_page(tmp_path, "1.0.0", "a")

    result = dedupe.main([str(tmp_path), "--check-size-mb", budget])

    assert result == status


def test_publish_step_stages_only_tracked_files(
    workflow_step: Callable[[str, str, str], dict[str, Any]],
) -> None:
    """The gh-pages commit must not pick up leftovers of the source checkout."""
    step = workflow_step(
        "publish-docs.yml",
        "docs-build-deploy",
        "\N{COMPRESSION}️ Deduplicate unchanged notebook pages",
    )

    assert "git add -u\n" in step["run"]
    assert "git add -A" not in step["run"]
