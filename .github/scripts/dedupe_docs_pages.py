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

    "Unchanged" compares the ``<article>`` element, the bytes of the local files it
    embeds, and the header, tab and footer links. The theme hides the left menu on
    notebook pages, so that is not compared.
    Each loader records a hash of the source article; a source that no longer matches
    makes the run exit nonzero.
Usage:
    ``python .github/scripts/dedupe_docs_pages.py <gh-pages checkout root>``. Add
    ``--dry-run`` to report without writing, ``--report PATH`` to append the
    replaced-with table, or ``--check-size-mb N`` to only measure the compressed site
    size and fail when it exceeds ``N``. Safe to re-run.
Used by:
    ``.github/workflows/publish-docs.yml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from string import Template

from packaging.version import InvalidVersion, Version

_ARTICLE_RE = re.compile(r"<article\b.*?</article>", re.DOTALL)
_EMBED_RE = re.compile(r'\bsrc="([^"]+)"')
_NAVIGATION_RE = re.compile(
    r'<header\b.*?</header>|<nav class="?md-tabs\b.*?</nav>|<footer\b.*?</footer>',
    re.DOTALL,
)
_LINK_RE = re.compile(r'<a\b[^>]*?\bhref="?([^" >]*)[^>]*>(.*?)</a>', re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
# Everything a page loads by relative path, including Material's search worker, which
# is named in its inline JSON config rather than in an attribute.
_REFERENCE_RE = re.compile(r'(?:\b(?:src|href)=|"search":\s*)"([^"]+)"')
_MARKER_RE = re.compile(r"<!-- sv:docs-dedupe source=(\S+) digest=(\w+) -->")

_LOADER = Template("""<!DOCTYPE html>
<!-- sv:docs-dedupe source=$source digest=$digest -->
<html>
<head>
<meta charset="utf-8">
<meta name="robots" content="noindex">
<title>Loading</title>
<script>
(function () {
  var source = new URL($href, window.location.href);
  var rewrites = $rewrites;
  var isCurrent = $current;
  fetch(source)
    .then(function (response) {
      if (!response.ok) { throw new Error(response.status); }
      return response.text();
    })
    .then(function (html) {
      rewrites.forEach(function (pair) {
        html = html.split('"' + pair[0] + '"').join('"' + pair[1] + '"');
      });
      if (isCurrent) {
        html = html.replace(
          /<aside class="md-banner md-banner--warning">[\\s\\S]*?<\\/aside>/, "");
      }
      var hash = window.location.hash;
      document.open();
      document.write(html);
      document.close();
      if (hash) {
        window.addEventListener("load", function () {
          var target = document.getElementById(decodeURIComponent(hash.slice(1)));
          if (target) { target.scrollIntoView(); }
        });
      }
    })
    .catch(function () {
      window.location.replace(
        source.href + window.location.search + window.location.hash);
    });
})();
</script>
<noscript><meta http-equiv="refresh" content="0; url=$link"></noscript>
</head>
<body>
<noscript><a href="$link">$link</a></noscript>
</body>
</html>
""")


@dataclass
class Report:
    """What one run replaced, removed, or could not vouch for."""

    replaced: list[tuple[str, str]] = field(default_factory=list)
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


def _local_target(reference: str, page: Path, version_dir: Path) -> Path | None:
    """Return the file inside `version_dir` that a relative `reference` loads."""
    path = reference.split("#")[0].split("?")[0]
    # Absolute, scheme-qualified, and anchor-only references load nothing local.
    if not path or ":" in path or path.startswith("/"):
        return None
    target = Path(os.path.normpath(page.parent / path))
    if version_dir not in target.parents or target.suffix == ".html":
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


def _article_digest(page: Path) -> str:
    """Hash the article alone, so a loader stays valid if the comparison changes.

    Returns an empty string for a missing page or article, which matches no marker.
    """
    if not page.is_file():
        return ""
    article = _ARTICLE_RE.search(page.read_text(encoding="utf-8"))
    if article is None:
        return ""
    return hashlib.sha256(article.group(0).encode()).hexdigest()[:16]


def page_key(page: Path, version_dir: Path) -> str | None:
    """Fingerprint what a reader sees of a page, or return None without an article."""
    html = page.read_text(encoding="utf-8")
    article = _ARTICLE_RE.search(html)
    if article is None:
        return None
    content = article.group(0)
    key = hashlib.sha256(" ".join(content.split()).encode())
    key.update(_navigation(html).encode())
    # The same markup can embed a different picture under the same name.
    for reference in _EMBED_RE.findall(content):
        target = _local_target(reference, page, version_dir)
        if target is not None:
            key.update(target.read_bytes())
    return key.hexdigest()


def _asset_rewrites(
    source_page: Path, source_dir: Path, page: Path, version_dir: Path
) -> list[tuple[str, str]]:
    """List references the loaded page must redirect into the source version.

    The loaded HTML resolves relative URLs against the requested version. A file that
    version lacks, or holds with other bytes, has to come from the source version.
    """
    rewrites: dict[str, str] = {}
    for reference in _REFERENCE_RE.findall(source_page.read_text(encoding="utf-8")):
        target = _local_target(reference, source_page, source_dir)
        if target is None:
            continue
        twin = version_dir / target.relative_to(source_dir)
        if twin.is_file() and twin.read_bytes() == target.read_bytes():
            continue
        rewrites[reference] = Path(os.path.relpath(target, page.parent)).as_posix()
    return sorted(rewrites.items())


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
    return _LOADER.substitute(
        source=source_dir.name,
        digest=digest,
        href=_script_literal(link),
        link=link,
        rewrites=_script_literal(
            _asset_rewrites(source_page, source_dir, page, version_dir)
        ),
        current=_script_literal(is_current),
    )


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
    # Page path inside a version -> (version that last changed it, its key).
    latest_change: dict[Path, tuple[Path, str | None]] = {}
    for version_dir in directories:
        is_current = version_dir == directories[-1]
        for page in sorted(version_dir.glob("notebooks/**/*.html")):
            relative = page.relative_to(version_dir)
            original = page.read_text(encoding="utf-8")
            marker = _MARKER_RE.search(original)
            previous = latest_change.get(relative)
            if marker:
                source_dir = root / marker.group(1)
                digest = marker.group(2)
                # A redeployed source version no longer holds what this page showed.
                if _article_digest(source_dir / relative) != digest:
                    report.stale.append(page.relative_to(root).as_posix())
                    continue
                if previous is None or previous[0] != source_dir:
                    previous = (source_dir, page_key(source_dir / relative, source_dir))
            else:
                key = page_key(page, version_dir)
                if key is None:
                    continue
                if previous is None or previous[1] != key:
                    latest_change[relative] = (version_dir, key)
                    continue
                source_dir = previous[0]
                digest = _article_digest(source_dir / relative)
                report.replaced.append(
                    (
                        page.relative_to(root).as_posix(),
                        (source_dir / relative).relative_to(root).as_posix(),
                    )
                )
            latest_change[relative] = previous
            # Existing loaders are rendered again: the newest release stops being
            # current when the next one ships, which changes its banner handling.
            loader = render_loader(
                page, version_dir, source_dir, digest, is_current=is_current
            )
            if loader != original and not dry_run:
                page.write_text(loader, encoding="utf-8")

    # Only published trees: a CI checkout also holds untracked source leftovers.
    for directory in [*directories, root / "develop", root / "latest"]:
        for notebook in sorted(directory.glob("notebooks/**/*.ipynb")):
            report.notebooks[directory.name] += 1
            if not dry_run:
                notebook.unlink()
    return report


def compressed_size_mb(root: Path) -> float:
    """Estimate the Pages upload size in MB by compressing every published file."""
    total = 0
    for directory, subdirectories, names in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name != ".git"]
        for name in names:
            total += len(zlib.compress(Path(directory, name).read_bytes(), 6))
    return total / 1e6


def main(argv: list[str] | None = None) -> int:
    """Run the dedupe, or the size check, from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--check-size-mb", type=float)
    args = parser.parse_args(argv)

    if args.check_size_mb is not None:
        size = compressed_size_mb(args.root)
        print(f"compressed site size {size:.0f} MB, budget {args.check_size_mb:.0f} MB")
        return 1 if size > args.check_size_mb else 0

    report = dedupe(args.root.resolve(), dry_run=args.dry_run)
    if args.report:
        with args.report.open("a", encoding="utf-8") as stream:
            stream.write(report.markdown(dry_run=args.dry_run))
    print(
        f"replaced {len(report.replaced)} page(s), removed "
        f"{sum(report.notebooks.values())} notebook copies, "
        f"{len(report.stale)} stale loader(s)"
    )
    # A stale loader shows other content than its version had, so stop the publish.
    return 1 if report.stale else 0


if __name__ == "__main__":
    sys.exit(main())
