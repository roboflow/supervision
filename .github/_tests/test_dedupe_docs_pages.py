"""Tests for the notebook-page deduplication run on the ``gh-pages`` checkout."""

from __future__ import annotations

import re
import shutil
import subprocess
import zlib
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any

import pytest


def _can_create_directory_symlink() -> bool:
    """Check whether the filesystem allows a directory symlink."""
    with TemporaryDirectory() as root:
        path = Path(root)
        (path / "release").mkdir()
        try:
            (path / "alias").symlink_to("release", target_is_directory=True)
        except OSError:
            return False
    return True


_requires_directory_symlinks = pytest.mark.skipif(
    not _can_create_directory_symlink(), reason="Directory symlinks are unavailable"
)


@pytest.fixture
def dedupe(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """Load the deduplication script."""
    return load_script("dedupe_docs_pages")


def _write_page(
    root: Path,
    version: str,
    body: str,
    *,
    head: str = "",
    section: str = "notebooks",
    name: str = "demo",
) -> Path:
    """Write one page under `section` for `version` and return its path."""
    page = root / version / section / name / "index.html"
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


_BANNER = '<aside class="md-banner md-banner--warning">old</aside>'
_BANNER_PLACES = [
    pytest.param(f"a{_BANNER}b", "", id="notebook-output"),
    pytest.param("a", _BANNER, id="release-shell"),
]
#: Runs the loader script at its own directory URL, serving the files it fetches from
#: disk and its elements by id, and prints what it writes.
_LOADER_HARNESS = r"""
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { fileURLToPath, pathToFileURL } = require("node:url");
const [loaderPath] = process.argv.slice(1);
const loader = fs.readFileSync(loaderPath, "utf8");
const script = loader.split("<script>")[1].split("</script>")[0];
const elements = new Map(
  [...loader.matchAll(/<script id="([^"]+)"[^>]*>([\s\S]*?)<\/script>/g)]
    .map(([, id, text]) => [id, { textContent: text }]),
);
let written = "";
const document = {
  open() {}, close() {}, write(html) { written += html; },
  getElementById: (id) => elements.get(id) ?? null,
};
const href = pathToFileURL(path.dirname(loaderPath) + path.sep).href;
const window = { location: { href, hash: "" } };
// Like Pages, a directory URL serves its index.html and a missing file is a 404.
const fetch = async (url) => {
  const target = new URL(url);
  const index = target.pathname.endsWith("/") ? "index.html" : "";
  const file = fileURLToPath(target) + index;
  return fs.existsSync(file)
    ? { ok: true, text: async () => fs.readFileSync(file, "utf8") }
    : { ok: false, status: 404 };
};
vm.runInNewContext(script, { window, document, fetch, URL });
setImmediate(() => process.stdout.write(written));
"""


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

    @pytest.mark.parametrize(
        "attributes",
        [
            pytest.param('class="md-tabs"', id="class-first"),
            pytest.param(
                "aria-label='Sections' class = 'md-tabs'", id="class-after-label"
            ),
        ],
    )
    def test_renamed_header_tab_is_a_change(
        self, dedupe: ModuleType, tmp_path: Path, attributes: str
    ) -> None:
        """A renamed tab prevents page reuse regardless of navigation attributes."""
        old = _write_page(tmp_path, "1.0.0", "a")
        new = _write_page(tmp_path, "1.1.0", "a")
        old_tabs = _tabs("About").replace('class="md-tabs"', attributes)
        new_tabs = _tabs("Community").replace('class="md-tabs"', attributes)
        old.write_text(old_tabs + old.read_text(encoding="utf-8"), encoding="utf-8")
        new.write_text(new_tabs + new.read_text(encoding="utf-8"), encoding="utf-8")

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    @pytest.mark.parametrize(
        ("markup", "resource"),
        [
            pytest.param(
                '<iframe src="preview/"></iframe>',
                "preview/index.html",
                id="directory-index",
            ),
            pytest.param(
                '<svg><image href="plot.png"></image></svg>', "plot.png", id="svg-image"
            ),
        ],
    )
    def test_differing_embedded_resource_keeps_page(
        self, dedupe: ModuleType, tmp_path: Path, markup: str, resource: str
    ) -> None:
        """Matching markup can load different files in different releases."""
        old = _write_page(tmp_path, "1.0.0", markup)
        new = _write_page(tmp_path, "1.1.0", markup)
        old_asset = old.parent / resource
        old_asset.parent.mkdir(parents=True, exist_ok=True)
        old_asset.write_bytes(b"old")
        new_asset = new.parent / resource
        new_asset.parent.mkdir(parents=True, exist_ok=True)
        new_asset.write_bytes(b"new")

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    def test_changed_github_navigation_keeps_page(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Different Github destinations matter even with the same link label."""
        _write_page(
            tmp_path,
            "1.0.0",
            "a",
            head='<footer><a href="https://github.com/org/old">GitHub</a></footer>',
        )
        _write_page(
            tmp_path,
            "1.1.0",
            "a",
            head='<footer><a href="https://github.com/org/new">GitHub</a></footer>',
        )

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []

    @_requires_directory_symlinks
    def test_latest_symlink_keeps_target_page_materialized(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """The latest alias continues to serve the numbered release's real page."""
        _write_page(tmp_path, "1.0.0", "a")
        latest = _write_page(tmp_path, "1.1.0", "a")
        (tmp_path / "latest").symlink_to("1.1.0", target_is_directory=True)

        report = dedupe.dedupe(tmp_path)

        assert report.replaced == []
        assert "<article>a</article>" in latest.read_text(encoding="utf-8")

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

    def test_missing_intervening_page_does_not_break_reuse(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Reuse matching content from the most recent release containing the page."""
        _write_page(tmp_path, "1.0.0", "a")
        _write_page(tmp_path, "1.1.0", "b", section="how_to")
        _write_page(tmp_path, "1.2.0", "a")

        report = dedupe.dedupe(tmp_path)

        assert _sources(report) == {"1.2.0": "1.0.0"}

    @pytest.mark.parametrize(
        "between",
        [
            pytest.param([], id="adjacent"),
            pytest.param(["1.1.0"], id="after-differing-release"),
        ],
    )
    def test_older_release_that_replaces_a_source_takes_over_its_loaders(
        self, dedupe: ModuleType, tmp_path: Path, between: list[str]
    ) -> None:
        """No loader may point at a page that became a loader itself."""
        source = _write_page(tmp_path, "1.0.0", "a")
        dependent = _write_page(tmp_path, "1.2.0", "a")
        dedupe.dedupe(tmp_path)
        for version in between:
            _write_page(tmp_path, version, "b")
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

    @pytest.mark.parametrize(
        "check",
        [
            pytest.param(
                lambda module, root: module.dedupe(root, dry_run=True), id="dedupe"
            ),
            pytest.param(
                lambda module, root: module.restore(root, "all", dry_run=True),
                id="restore",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ("version", "change", "stale"),
        [
            pytest.param("1.1.0", lambda path: None, [], id="unchanged"),
            pytest.param(
                "1.1.0",
                Path.unlink,
                ["1.1.0/notebooks/demo/index.html"],
                id="missing-requested-file",
            ),
            pytest.param(
                "1.1.0",
                lambda path: path.write_bytes(b"2"),
                ["1.1.0/notebooks/demo/index.html"],
                id="changed-requested-file",
            ),
            pytest.param(
                "1.0.0",
                lambda path: path.write_bytes(b"2"),
                [],
                id="changed-source-file",
            ),
        ],
    )
    def test_loader_is_checked_against_requested_release_files(
        self,
        dedupe: ModuleType,
        tmp_path: Path,
        check: Callable[[ModuleType, Path], Any],
        version: str,
        change: Callable[[Path], object],
        stale: list[str],
    ) -> None:
        """The shared article loads embedded files from the requested release."""
        for release in ("1.0.0", "1.1.0"):
            page = _write_page(tmp_path, release, '<img src="a.png">')
            (page.parent / "a.png").write_bytes(b"1")
        dedupe.dedupe(tmp_path)
        change(tmp_path / version / "notebooks" / "demo" / "a.png")

        report = check(dedupe, tmp_path)

        assert report.stale == stale

    def test_page_embedding_a_notebook_page_leaves_no_stale_loader(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Replacing an embedded notebook must not invalidate the embedding page."""
        _write_page(tmp_path, "1.0.0", "inner")
        for version in ("1.1.0", "1.2.0"):
            _write_page(tmp_path, version, "inner")
            frame = '<iframe src="../demo/"></iframe>'
            _write_page(tmp_path, version, frame, name="outer")
        dedupe.dedupe(tmp_path)

        report = dedupe.dedupe(tmp_path, dry_run=True)

        assert report.stale == []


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

    @pytest.mark.parametrize(
        "args",
        [
            pytest.param(["--restore", "1.0.0"], id="restore"),
            pytest.param([], id="dedupe"),
        ],
    )
    def test_command_fails_when_origin_changed(
        self, dedupe: ModuleType, tmp_path: Path, args: list[str]
    ) -> None:
        """A stale loader stops a workflow before it can publish."""
        origin = _write_page(tmp_path, "1.0.0", "a")
        _write_page(tmp_path, "1.1.0", "a")
        dedupe.dedupe(tmp_path)
        origin.write_text("<article>changed</article>", encoding="utf-8")

        status = dedupe.main([str(tmp_path), *args])

        assert status == 1

    @pytest.mark.parametrize(("body", "head"), _BANNER_PLACES)
    def test_restored_page_is_verbatim_requested_page(
        self, dedupe: ModuleType, tmp_path: Path, body: str, head: str
    ) -> None:
        """Neither notebook output nor the release's own banner is stripped."""
        _write_page(tmp_path, "1.0.0", body)
        newest = _write_page(tmp_path, "1.1.0", body, head=head)
        before = newest.read_text(encoding="utf-8")
        dedupe.dedupe(tmp_path)

        dedupe.restore(tmp_path, "all")

        assert newest.read_text(encoding="utf-8") == before


class TestLoader:
    """What the replacement page asks the browser to do."""

    def test_restore_keeps_requested_stylesheet(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """A previous stylesheet cannot replace a requested version's theme."""
        previous = _write_page(
            tmp_path, "1.0.0", "a", head='<link rel="stylesheet" href="old.css">'
        )
        current = _write_page(
            tmp_path, "1.1.0", "a", head='<link rel="stylesheet" href="new.css">'
        )
        (previous.parent / "old.css").write_text(
            "body { color: red }", encoding="utf-8"
        )
        (current.parent / "new.css").write_text(
            "body { color: blue }", encoding="utf-8"
        )

        dedupe.dedupe(tmp_path)

        report = dedupe.restore(tmp_path, "all")

        assert report.restored == ["1.1.0/notebooks/demo/index.html"]
        assert 'href="new.css"' in current.read_text(encoding="utf-8")
        assert 'href="old.css"' not in current.read_text(encoding="utf-8")

    def test_loader_links_to_source_for_non_script_clients(
        self, dedupe: ModuleType, tmp_path: Path
    ) -> None:
        """Without the source page the reader keeps the URL and gets a link."""
        _write_page(tmp_path, "1.0.0", "a")
        page = _write_page(tmp_path, "1.1.0", "a")

        dedupe.dedupe(tmp_path)

        loader = page.read_text(encoding="utf-8")
        assert (
            "<noscript><p>Read this page in version "
            '<a href="../../../1.0.0/notebooks/demo/">' in loader
        )

    @pytest.mark.skipif(shutil.which("node") is None, reason="requires Node.js")
    @pytest.mark.parametrize(("body", "head"), _BANNER_PLACES)
    def test_loaded_page_is_verbatim_requested_page(
        self, dedupe: ModuleType, tmp_path: Path, body: str, head: str
    ) -> None:
        """The browser gets the requested release's HTML around the shared article."""
        _write_page(tmp_path, "1.0.0", body)
        page = _write_page(tmp_path, "1.1.0", body, head=head)
        before = page.read_text(encoding="utf-8")
        dedupe.dedupe(tmp_path)
        node = shutil.which("node")
        assert node is not None

        completed = subprocess.run(
            [node, "--eval", _LOADER_HARNESS, "--", str(page)],
            capture_output=True,
            check=True,
            encoding="utf-8",
        )

        assert completed.stdout == before


@_requires_directory_symlinks
@pytest.mark.parametrize(
    ("alias", "target", "copies"),
    [
        pytest.param("latest", "1.0.0", 2, id="directory-alias"),
        pytest.param("copy.bin", "1.0.0/asset.bin", 2, id="file-alias"),
        pytest.param("1.0.0/back", "..", 1, id="link-to-parent"),
    ],
)
def test_size_counts_every_copy_the_uploader_dereferences(
    dedupe: ModuleType, tmp_path: Path, alias: str, target: str, copies: int
) -> None:
    """The Pages uploader archives what a link points at, once per link."""
    release = tmp_path / "1.0.0"
    release.mkdir()
    content = bytes(range(256)) * 400
    (release / "asset.bin").write_bytes(content)
    single = len(zlib.compress(content, 6)) / 1e6
    is_directory = (tmp_path / alias).parent.joinpath(target).is_dir()
    (tmp_path / alias).symlink_to(target, target_is_directory=is_directory)

    size = dedupe.compressed_size_mb(tmp_path)

    assert size == pytest.approx(copies * single)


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


@pytest.mark.parametrize(
    ("size_mb", "annotations"),
    [
        pytest.param(1_000, [], id="under-limit"),
        pytest.param(
            1_100,
            [
                "::warning::compressed site is 1100 MB, over the 1074 MB upload size "
                "at which GitHub Pages warns that a deployment might fail"
            ],
            id="over-limit",
        ),
    ],
)
def test_check_warns_when_compressed_site_exceeds_pages_limit(
    dedupe: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    size_mb: float,
    annotations: list[str],
) -> None:
    """A budget above the 1 GiB Pages upload limit passes, warning past that limit."""
    monkeypatch.setattr(dedupe, "compressed_size_mb", lambda root: size_mb)

    status = dedupe.main([str(tmp_path), "--check-size-mb", "2000"])

    output = capsys.readouterr().out.splitlines()
    assert status == 0
    assert [line for line in output if line.startswith("::")] == annotations
