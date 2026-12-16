"""Tests for the notebook-page deduplication run on the ``gh-pages`` checkout."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml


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


def _tabs(label: str) -> str:
    """Render the header tabs of a page with one link named `label`."""
    return f'<nav class="md-tabs"><a href="../">{label}</a></nav>'


def _sources(report: Any) -> dict[str, str]:
    """Map each replaced page's version to the version it now loads from."""
    return {
        page.split("/")[0]: source.split("/")[0] for page, source in report.replaced
    }


def _loads_from(page: Path) -> str | None:
    """Return the version a loader points at, or None for a real page."""
    marker = re.search(r"source=(\S+)", page.read_text(encoding="utf-8"))
    return marker.group(1) if marker else None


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

    @pytest.mark.parametrize(
        ("old_body", "new_body", "old_picture", "new_picture"),
        [
            pytest.param("a", "b", b"", b"", id="text"),
            pytest.param(
                "<pre>if a:\n    b()\nc()</pre>",
                "<pre>if a:\n    b()\n    c()</pre>",
                b"",
                b"",
                id="indentation",
            ),
            pytest.param(
                "<article>x</article>old",
                "<article>x</article>new",
                b"",
                b"",
                id="after-nested-article",
            ),
            pytest.param(
                '<img src="a.png">', '<img src="a.png">', b"1", b"2", id="image-bytes"
            ),
            pytest.param(
                "<img src=a.png>", "<img src=a.png>", b"1", b"2", id="unquoted-image"
            ),
            pytest.param(
                '<img srcset="a.png 2x">',
                '<img srcset="a.png 2x">',
                b"1",
                b"2",
                id="srcset-image",
            ),
        ],
    )
    def test_differing_page_is_kept(
        self,
        dedupe: ModuleType,
        tmp_path: Path,
        old_body: str,
        new_body: str,
        old_picture: bytes,
        new_picture: bytes,
    ) -> None:
        """A page a reader would see differently keeps its own copy."""
        for version, body, picture in [
            ("1.0.0", old_body, old_picture),
            ("1.1.0", new_body, new_picture),
        ]:
            page = _write_page(tmp_path, version, body)
            (page.parent / "a.png").write_bytes(picture)

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_renamed_header_tab_is_a_change(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A loader would show the other release's tabs, so the page stays."""
        for version, tab in [("1.0.0", "About"), ("1.1.0", "Community")]:
            page = _write_page(tmp_path, version, "a")
            page.write_text(
                _tabs(tab) + page.read_text(encoding="utf-8"), encoding="utf-8"
            )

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

    def test_changed_release_inserted_between_leaves_later_page_as_it_was(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A late patch release does not change what a newer release shows."""
        _write_page(tmp_path, "1.0.0", "a")
        later = _write_page(tmp_path, "1.2.0", "a")
        dedupe.dedupe(tmp_path)
        _write_page(tmp_path, "1.1.0", "b")

        report = dedupe.dedupe(tmp_path)

        assert report.stale == []
        assert _loads_from(later) == "1.0.0"

    def test_older_release_that_replaces_a_source_takes_over_its_loaders(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """No loader may point at a page that became a loader itself."""
        source = _write_page(tmp_path, "1.0.0", "a")
        dependent = _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)
        _write_page(tmp_path, "0.9.0", "a")

        report = dedupe.dedupe(tmp_path)

        assert report.stale == []
        assert [_loads_from(source), _loads_from(dependent)] == ["0.9.0", "0.9.0"]

    @pytest.mark.parametrize(
        ("body", "tab"),
        [
            pytest.param("rewritten", "About", id="article"),
            pytest.param("a", "Community", id="navigation"),
        ],
    )
    def test_changed_source_is_reported_stale(
        self, dedupe: ModuleType, tmp_path: Path, body: str, tab: str
    ) -> None:
        """A source that no longer holds the replaced content is named."""
        for version in ("1.0.0", "1.1.0"):
            _write_page(tmp_path, version, "a", head=_tabs("About"))
        dedupe.dedupe(tmp_path)
        _write_page(tmp_path, "1.0.0", body, head=_tabs(tab))

        report = dedupe.dedupe(tmp_path)

        assert report.stale == ["1.1.0/notebooks/demo/index.html"]


class TestRestore:
    """What `restore` puts back before a source version is overwritten."""

    def test_redeployed_source_leaves_dependents_with_their_content(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Restoring first means a redeploy cannot change or strand another page."""
        _write_page(tmp_path, "1.0.0", "a")
        dependent = _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)

        dedupe.restore(tmp_path, "1.0.0")
        _write_page(tmp_path, "1.0.0", "rewritten")
        report = dedupe.dedupe(tmp_path)

        assert "<article>a</article>" in dependent.read_text(encoding="utf-8")
        assert report.stale == []

    def test_only_loaders_of_the_named_version_are_restored(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Other loaders stay small."""
        _write_page(tmp_path, "1.0.0", "a")
        first = _write_page(tmp_path, "1.1.0", "a")
        _write_page(tmp_path, "1.2.0", "b")
        second = _write_page(tmp_path, "1.3.0", "b")
        dedupe.dedupe(tmp_path)

        dedupe.restore(tmp_path, "1.2.0")

        assert [_loads_from(first), _loads_from(second)] == ["1.0.0", None]

    def test_restored_newest_release_has_no_outdated_banner(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """The source page calls itself outdated; the newest release must not."""
        banner = '<aside class="md-banner md-banner--warning">old</aside>'
        _write_page(tmp_path, "1.0.0", "a", head=banner)
        newest = _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)

        dedupe.restore(tmp_path, "all")

        assert "md-banner" not in newest.read_text(encoding="utf-8")


class TestLoader:
    """What the replacement page asks the browser to do."""

    def test_requested_version_gets_the_files_it_lacks(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Missing files are copied over; files it already has stay its own."""
        head = '<script src="../../main.1.js"></script><link href="../../extra.css">'
        _write_page(tmp_path, "1.0.0", "a", head=head)
        (tmp_path / "1.0.0" / "main.1.js").write_text("theme", encoding="utf-8")
        (tmp_path / "1.0.0" / "extra.css").write_text("source", encoding="utf-8")
        _write_page(tmp_path, "1.1.0", "a")
        (tmp_path / "1.1.0" / "extra.css").write_text("own", encoding="utf-8")

        dedupe.dedupe(tmp_path)

        assert (tmp_path / "1.1.0" / "main.1.js").read_text("utf-8") == "theme"
        assert (tmp_path / "1.1.0" / "extra.css").read_text("utf-8") == "own"

    def test_loader_never_navigates_away(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Without the source page the reader keeps the URL and gets a link."""
        _write_page(tmp_path, "1.0.0", "a")
        page = _write_page(tmp_path, "1.1.0", "a")

        dedupe.dedupe(tmp_path)

        loader = page.read_text(encoding="utf-8")
        assert "location.replace" not in loader
        assert "http-equiv" not in loader
        assert '<a href="../../../1.0.0/notebooks/demo/">' in loader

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


@pytest.mark.parametrize(
    ("budget", "source_body", "status"),
    [
        pytest.param("1", "a", 0, id="within-budget"),
        pytest.param("0.000001", "a", 1, id="over-budget"),
        pytest.param("1", "rewritten", 1, id="stale-loader"),
    ],
)
def test_check_fails_over_budget_or_on_a_stale_loader(
    dedupe: ModuleType, tmp_path: Path, budget: str, source_body: str, status: int
) -> None:
    """The end-of-run check is what turns a publish run red."""
    for version in ("1.0.0", "1.1.0"):
        _write_page(tmp_path, version, "a")
    dedupe.dedupe(tmp_path)
    _write_page(tmp_path, "1.0.0", source_body)

    result = dedupe.main([str(tmp_path), "--check-size-mb", budget])

    assert result == status


def test_publish_step_stages_version_directories_and_tracked_files(
    workflow_step: Callable[[str, str, str], dict[str, Any]],
) -> None:
    """The gh-pages commit needs copied assets but no source-checkout leftovers."""
    step = workflow_step(
        "publish-docs.yml",
        "docs-build-deploy",
        "\N{COMPRESSION}️ Deduplicate unchanged notebook pages",
    )

    assert "git add -u\n" in step["run"]
    assert "git add -- [0-9]*\n" in step["run"]
    assert "git add -A" not in step["run"]


@pytest.mark.parametrize(
    ("workflow", "job", "earlier", "later"),
    [
        pytest.param(
            "publish-docs.yml",
            "docs-build-deploy",
            "--restore",
            'mike deploy --push "$MIKE_DOCS_VERSION"',
            id="release-restores-before-deploy",
        ),
        pytest.param(
            "docs-backfill.yml",
            "backfill",
            "--restore all",
            "<link rel=",
            id="backfill-restores-before-rewriting",
        ),
        pytest.param(
            "docs-backfill.yml",
            "backfill",
            "pin_cdn_scripts.py",
            'dedupe_docs_pages.py" .\n',
            id="backfill-deduplicates-after-rewriting",
        ),
        pytest.param(
            "docs-backfill.yml",
            "backfill",
            'dedupe_docs_pages.py" .\n',
            "git push origin gh-pages",
            id="backfill-deduplicates-before-pushing",
        ),
    ],
)
def test_workflow_orders_dedupe_around_rewrites(
    workflows_dir: Path, workflow: str, job: str, earlier: str, later: str
) -> None:
    """Loaders must be real pages whenever their source is being rewritten."""
    definition = yaml.safe_load((workflows_dir / workflow).read_text(encoding="utf-8"))
    script = "".join(step.get("run", "") for step in definition["jobs"][job]["steps"])

    assert earlier in script
    assert script.index(earlier) < script.index(later)
