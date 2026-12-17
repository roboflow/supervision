"""Store each notebook page only in the versions where its content changed.

Purpose:
    Keep the published ``gh-pages`` site under the GitHub Pages size limit without
    removing any version. ``mike`` publishes a full copy of the site per release, and
    rendered notebooks are most of its weight.
Scope:
    Only ``notebooks/`` pages of the numbered version directories, walked oldest
    first. A page matching the previous version's is replaced by a small loader, which
    keeps the requested URL and pulls in the page from the version where the content
    last changed. Every other page, and all of ``latest`` and ``develop``, stays a
    real copy. Copied ``.ipynb`` files are deleted everywhere, because no page links
    to them.

    "Unchanged" compares the ``<article>`` element byte for byte, the local files it
    embeds, and the header, tab and footer links. The theme hides the left menu on
    notebook pages, so that is not compared. The loaded page resolves its relative
    URLs in the requested version, so a file that version lacks is copied into it.
    A loader records a hash of what was compared. It is only as good as its source, so
    restore loaders before rewriting a source version, and deduplicate again after.
Usage:
    ``python .github/scripts/dedupe_docs_pages.py <gh-pages checkout root>``. Add
    ``--dry-run`` to report without writing, ``--report PATH`` to append the
    replaced-with table, ``--restore VERSION`` (or ``all``) to turn the loaders of
    that source back into real pages, or ``--check-size-mb N`` to only verify: it
    fails when the compressed site exceeds ``N`` or a loader's source has changed.
    Safe to re-run.
Used by:
    ``.github/workflows/publish-docs.yml`` and ``.github/workflows/docs-backfill.yml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zlib
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from string import Template
from urllib.parse import unquote

from packaging.version import InvalidVersion, Version

# Up to the last closing tag: a notebook output can hold an article of its own.
_ARTICLE_RE = re.compile(r"<article\b.*</article>", re.DOTALL)
_NAVIGATION_RE = re.compile(
    r"<header\b.*?</header>|"
    r"""<nav\b[^>]*\sclass\s*=\s*["']?md-tabs\b[^>]*>.*?</nav>|"""

    r"<footer\b.*?</footer>",
    re.DOTALL,
)
_LINK_RE = re.compile(r'<a\b[^>]*?\bhref="?([^" >]*)[^>]*>(.*?)</a>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
# Material's search worker is named in inline JSON config rather than in an attribute.
_SEARCH_WORKER_RE = re.compile(r'"search":\s*"([^"]+)"')
_OUTDATED_RE = re.compile(
    r'<aside class="md-banner md-banner--warning">.*?</aside>', re.DOTALL
)
# The number after the tool name is the format of the hashed content.
_MARKER_RE = re.compile(r"<!-- sv:docs-dedupe:1 source=(\S+) digest=(\w+) -->")
_EMBED_ATTRIBUTES = ("src", "srcset", "poster", "data")
_LOAD_ATTRIBUTES = (*_EMBED_ATTRIBUTES, "href")

_LOADER = Template(\
                   """<!DOCTYPE html>
<!-- sv:docs-dedupe:1 source=$source digest=$digest -->
<html>
<head>
<meta charset="utf-8">
<meta name="robots" content="noindex">
<title>Loading</title>
<script>
(function () {
  var source = new URL($href, window.location.href);
  var isCurrent = $current;
  function render(html) {
    document.open();
    document.write(html);
    document.close();
  }
  fetch(source)
    .then(function (response) {
      if (!response.ok) { throw new Error(response.status); }
      return response.text();
    })
    .then(function (html) {
      if (isCurrent) {
        html = html.replace(
          /<aside class="md-banner md-banner--warning">[\\s\\S]*?<\\/aside>/, "");
      }
      var hash = window.location.hash;
      render(html);
      if (hash) {
        window.addEventListener("load", function () {
          var target = document.getElementById(decodeURIComponent(hash.slice(1)));
          if (target) { target.scrollIntoView(); }
        });
      }
    })
    .catch(function () { render($fallback); });
})();
</script>
</head>
<body>
<noscript>$message</noscript>
</body>
</html>
""")


class _References(HTMLParser):
    """Collect the values of chosen attributes from every tag of a page."""

    def __init__(self, attributes: tuple[str, ...]) -> None:
        """Remember which attributes name a file."""
        super().__init__()
        self.found: list[str] = []
        self._attributes = attributes

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Keep each wanted value, one per candidate of a ``srcset``."""
        for name, value in attrs:
            if name not in self._attributes or not value:
                continue
            if name == "srcset":
                parts = [candidate.split() for candidate in value.split(",")]
                self.found += [part[0] for part in parts if part]
            else:
                self.found.append(value)


@dataclass
class Report:
    """What one run replaced, restored, removed, or could not vouch for."""

    replaced: list[tuple[str, str]] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    notebooks: Counter[str] = field(default_factory=Counter)
    stale: list[str] = field(default_factory=list)

    def markdown(self, *, dry_run: bool) -> str:
        """Render the replaced-with tables as Markdown."""
        title = "Docs dedupe (dry run)" if dry_run else "Docs dedupe"
        lines = [
            f"## {title}",
            "",
            f"{len(self.replaced)} page(s) replaced, "
            f"{sum(self.notebooks.values())} notebook copies removed.",
        ]
        if self.stale:
            lines += ["", "**Loaders whose source content changed or is missing:**", ""]
            lines += [f"- `{page}`" for page in self.stale]
        if self.replaced:
            lines += ["", "| Replaced page | Content now from |", "|---|---|"]
            lines += [f"| `{page}` | `{source}` |" for page, source in self.replaced]
        if self.notebooks:
            lines += ["", "| Directory | `.ipynb` copies removed |", "|---|---|"]
            lines += [
                f"| `{name}` | {count} |"
                for name, count in sorted(self.notebooks.items())
            ]
        return "\n".join(lines) + "\n"


def version_dirs(root: Path) -> list[Path]:
    """Return the numbered version directories under `root`, oldest release first."""
    found: list[tuple[Version, Path]] = []
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        try:
            found.append((Version(directory.name), directory))
        except InvalidVersion:
            continue
    return [directory for _, directory in sorted(found)]


def _references(html: str, attributes: tuple[str, ...]) -> list[str]:
    """List what the tags of `html` name in `attributes`."""
    parser = _References(attributes)
    parser.feed(html)
    parser.close()
    return parser.found


def _local_target(reference: str, page: Path, version_dir: Path) -> Path | None:
    """Return the file inside `version_dir` that a relative `reference` loads."""
    path = reference.split("#")[0].split("?")[0]
    # Absolute, scheme-qualified, and anchor-only references load nothing local.
    if not path or ":" in path or path.startswith("/"):
        return None
    target = Path(os.path.normpath(page.parent / unquote(path)))
    if version_dir not in target.parents:
        return None
    return target if target.is_file() else None


def _navigation(html: str) -> str:
    """List the links a reader sees around a notebook."""
    entries = []
    for block in _NAVIGATION_RE.findall(html):
        for target, label in _LINK_RE.findall(block):
            # The repository badge carries release counters, not navigation.
            if "github.com" not in target:
                entries.append(f"{target} {' '.join(_TAG_RE.sub(' ', label).split())}")
    return "\n".join(entries)


def page_key(page: Path, version_dir: Path) -> str | None:
    """Hash what a reader sees of a page, or return None without an article."""
    if not page.is_file():
        return None
    html = page.read_text(encoding="utf-8")
    article = _ARTICLE_RE.search(html)
    if article is None:
        return None
    content = article.group(0)
    digest = hashlib.sha256(content.encode())
    digest.update(_navigation(html).encode())
    # The same markup can embed a different picture under the same name.
    for reference in _references(content, _EMBED_ATTRIBUTES):
        target = _local_target(reference, page, version_dir)
        if target is not None:
            data = target.read_bytes()
            digest.update(f"\0{reference}\0{len(data)}\0".encode() + data)
    return digest.hexdigest()[:16]


def _marker(page: Path) -> tuple[str, str] | None:
    """Return the source version and hash of a loader, or None for a real page."""
    if not page.is_file():
        return None
    marker = _MARKER_RE.search(page.read_text(encoding="utf-8"))
    return (marker.group(1), marker.group(2)) if marker else None


def _origin(root: Path, relative: Path, name: str) -> Path:
    """Follow loaders from version `name` to the version holding the page itself.

    A source turns into a loader when an older release with the same page shows up.
    """
    seen: set[str] = set()
    while name not in seen:
        seen.add(name)
        marker = _marker(root / name / relative)
        if marker is None:
            break
        name = marker[0]
    return root / name


def _copy_missing_files(source_page: Path, source_dir: Path, version_dir: Path) -> None:
    """Give `version_dir` every file the source page loads that it lacks.

    Theme bundles are named by content, so another release may not have them. A file the
    version already has stays its own.
    """
    html = source_page.read_text(encoding="utf-8")
    references = _references(html, _LOAD_ATTRIBUTES) + _SEARCH_WORKER_RE.findall(html)
    for reference in references:
        target = _local_target(reference, source_page, source_dir)
        # Links to other pages are not files the page loads.
        if target is None or target.suffix == ".html":
            continue
        twin = version_dir / target.relative_to(source_dir)
        if not twin.resolve().is_relative_to(version_dir.resolve()):
            continue
        if not twin.exists():
            twin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, twin)


def _script_literal(value: object) -> str:
    """Encode `value` as JavaScript that cannot close the surrounding script tag."""
    return json.dumps(value).replace("<", "\\u003c")


def render_loader(
    page: Path,
    version_dir: Path,
    source_dir: Path,
    digest: str,
    *,
    is_current: bool,
) -> str:
    """Build the loader that serves `page` from the same path under `source_dir`."""
    source_page = source_dir / page.relative_to(version_dir)
    link = Path(os.path.relpath(source_page, page.parent)).as_posix()
    if source_page.name == "index.html":
        link = link.removesuffix("index.html")
    message = (
        f'<p>Read this page in version <a href="{link}">{source_dir.name}</a>, '
        "where its content last changed.</p>"
    )
    return _LOADER.substitute(
        source=source_dir.name,
        digest=digest,
        href=_script_literal(link),
        current=_script_literal(is_current),
        fallback=_script_literal(f'<!DOCTYPE html><meta charset="utf-8">{message}'),
        message=message,
    )


def _notebook_pages(version_dir: Path) -> list[Path]:
    """Return the rendered notebook pages of one version."""
    return sorted(version_dir.glob("notebooks/**/*.html"))


def dedupe(root: Path, *, dry_run: bool = False) -> Report:
    """Replace unchanged notebook pages with loaders and drop ``.ipynb`` copies.

    Args:
        root: The ``gh-pages`` checkout.
        dry_run: Report what would change without writing anything.

    Returns:
        The pages replaced, notebooks removed, and loaders that no longer match.
    """
    report = Report()
    directories = version_dirs(root)
    # Page path inside a version -> (version that holds the latest change, its hash).
    latest_change: dict[Path, tuple[Path, str]] = {}
    for version_dir in directories:
        is_current = version_dir == directories[-1]
        for page in _notebook_pages(version_dir):
            relative = page.relative_to(version_dir)
            marker = _marker(page)
            if marker:
                origin_dir, key = _origin(root, relative, marker[0]), marker[1]
                # Another page sits where the replaced content was.
                if page_key(origin_dir / relative, origin_dir) != key:
                    report.stale.append(page.relative_to(root).as_posix())
                    continue
            else:
                origin_dir, own_key = version_dir, page_key(page, version_dir)
                if own_key is None:
                    continue
                key = own_key
            previous = latest_change.get(relative)
            if previous is None or previous[1] != key:
                latest_change[relative] = (origin_dir, key)
                if not marker:
                    continue
            source_dir = latest_change[relative][0]
            if not marker:
                report.replaced.append(
                    (
                        page.relative_to(root).as_posix(),
                        (source_dir / relative).relative_to(root).as_posix(),
                    )
                )
            # Existing loaders are rendered again: the newest release stops being
            # current when the next one ships, which changes its banner handling.
            loader = render_loader(
                page, version_dir, source_dir, key, is_current=is_current
            )
            if not dry_run:
                _copy_missing_files(source_dir / relative, source_dir, version_dir)
                page.write_text(loader, encoding="utf-8")

    # Only published trees: a CI checkout also holds untracked source leftovers.
    for directory in [*directories, root / "develop", root / "latest"]:
        for notebook in sorted(directory.glob("notebooks/**/*.ipynb")):
            report.notebooks[directory.name] += 1
            if not dry_run:
                notebook.unlink()
    return report


def restore(root: Path, source: str, *, dry_run: bool = False) -> Report:
    """Turn loaders back into real pages before their source gets rewritten.

    Args:
        root: The ``gh-pages`` checkout.
        source: Restore the loaders of this version, or ``"all"``.
        dry_run: Report what would change without writing anything.

    Returns:
        The pages restored, and loaders that no longer match and were left alone.
    """
    report = Report()
    directories = version_dirs(root)
    for version_dir in directories:
        is_current = version_dir == directories[-1]
        for page in _notebook_pages(version_dir):
            marker = _marker(page)
            if marker is None or source not in ("all", marker[0]):
                continue
            relative = page.relative_to(version_dir)
            source_dir = _origin(root, relative, marker[0])
            if page_key(source_dir / relative, source_dir) != marker[1]:
                report.stale.append(page.relative_to(root).as_posix())
                continue
            report.restored.append(page.relative_to(root).as_posix())
            if dry_run:
                continue
            html = (source_dir / relative).read_text(encoding="utf-8")
            # An older tree calls itself outdated, which the newest release is not.
            if is_current:
                html = _OUTDATED_RE.sub("", html, count=1)
            _copy_missing_files(source_dir / relative, source_dir, version_dir)
            page.write_text(html, encoding="utf-8")
    return report


def compressed_size_mb(root: Path) -> float:
    """Estimate the Pages upload size in MB by compressing every published file."""
    total = 0
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != ".git"]
        for name in names:
            total += len(zlib.compress(Path(directory, name).read_bytes(), 6))
    return total / 1e6


def _check(root: Path, max_size_mb: float) -> int:
    """Fail on a loader with a changed source, or on a site over its size budget."""
    stale = dedupe(root, dry_run=True).stale
    for page in stale:
        print(
            f"::error::{page} shows other content than its version had. "
            "Restore it from the gh-pages history."
        )
    size = compressed_size_mb(root)
    print(f"compressed site size {size:.0f} MB, budget {max_size_mb:.0f} MB")
    return 1 if stale or size > max_size_mb else 0


def main(argv: list[str] | None = None) -> int:
    """Run the dedupe, the restore, or the check, from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--restore", metavar="VERSION")
    parser.add_argument("--check-size-mb", type=float)
    args = parser.parse_args(argv)
    root = args.root.resolve()

    if args.check_size_mb is not None:
        return _check(root, args.check_size_mb)

    if args.restore:
        report = restore(root, args.restore, dry_run=args.dry_run)
        summary = f"restored {len(report.restored)} page(s)"
    else:
        report = dedupe(root, dry_run=args.dry_run)
        if args.report:
            with args.report.open("a", encoding="utf-8") as stream:
                stream.write(report.markdown(dry_run=args.dry_run))
        summary = (
            f"replaced {len(report.replaced)} page(s), removed "
            f"{sum(report.notebooks.values())} notebook copies"
        )
    # A stale loader must not hold back the publish; the size check turns the run red.
    print(f"{summary}, {len(report.stale)} stale loader(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
