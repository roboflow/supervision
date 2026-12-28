"""Store each notebook page only in the versions where its content changed.

Purpose:
    Keep the published ``gh-pages`` site under the GitHub Pages size limit without
    removing any version. ``mike`` publishes a full copy of the site per release, and
    rendered notebooks are most of its weight.
Scope:
    Walk numbered release directories oldest first. Compare each notebook with the
    most recent release containing that notebook, including across version gaps.
    Identical content can share a page via a JavaScript loader at the requested URL.
    Its fallback links to the source version. Keep ``latest`` and ``develop`` as real
    pages, including any numbered releases they point to. Remove published notebook
    copies.

    Compare article markup, local embedded files, and navigation links. Each loader
    keeps the requested release's HTML around the article, including styles and scripts.
    A page that cannot be compared is skipped and stays real: it has no article, or a
    local embedded file is missing, outside its release, or a notebook page that could
    itself be replaced.
    No embedded file is copied: the shared article loads them from the requested
    release. The loader records a digest of the source's article and navigation links
    with the requested release's embedded files, so dedupe and restore can detect a
    change on either side before a source redeploys.
Usage:
    ``python .github/scripts/dedupe_docs_pages.py <gh-pages checkout root>``. Add
    ``--dry-run`` to report without writing, ``--report PATH`` to append the
    replaced-with table, ``--restore VERSION`` (or ``all``) to turn the loaders of
    that source back into real pages, or ``--check-size-mb N`` to only verify: it
    fails when the compressed site exceeds ``N`` or a loader is stale. It only warns
    when the compressed site is over the upload size at which GitHub Pages warns that
    a deployment might fail.
    Safe to re-run.
Outputs:
    Loader HTML, restored notebook pages, and a summary of changes.
Failure:
    A loader is stale when its recorded content changed or is missing, or it lacks its
    stored shell. Replacing pages, and the size check that runs it, also treat a loader
    in a release that ``latest`` or ``develop`` serves as stale; restoring does not.
    One stale loader stops the whole run before any write: no page is replaced or
    restored, and no ``.ipynb`` copy is removed. The CLI then fails. It also fails
    when the size check is over its budget.
Used by:
    ``.github/workflows/publish-docs.yml`` and ``.github/workflows/docs-backfill.yml``.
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
from collections.abc import Iterator
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from string import Template
from urllib.parse import quote, unquote, urlsplit

from packaging.version import InvalidVersion, Version

# Up to the last closing tag: a notebook output can hold an article of its own.
_ARTICLE_RE = re.compile(r"<article\b.*</article>", re.DOTALL)
_NAVIGATION_RE = re.compile(
    r"<header\b.*?</header>|"
    r"<nav\b[^>]*\sclass\s*=\s*[\"']?md-tabs\b[^>]*>.*?</nav>|"
    r"<footer\b.*?</footer>",
    re.DOTALL,
)
_LINK_RE = re.compile(
    r'<a\b([^>]*?)\bhref=(?:"([^"]*)"|'
    r"'([^']*)'|([^\s>]+))([^>]*)>(.*?)</a>",
    re.DOTALL,
)
_TAG_RE = re.compile(r"<[^>]+>")
# The number after the tool name is the format of the hashed content.
_MARKER_RE = re.compile(
    r"\A<!DOCTYPE html>\s+<!-- sv:docs-dedupe:[12] source=(\S+) digest=(\w+) -->"
)
_LOADER_SHELL_RE = re.compile(
    r'<script id="sv-docs-shell" type="application/json">(.*?)</script>', re.DOTALL
)
_EMBED_ATTRIBUTES = ("src", "srcset", "poster", "data")
#: Upload size in MB above which ``actions/deploy-pages`` warns that a deployment might
#: fail. It compares the compressed artifact with 1 GiB.
_PAGES_LIMIT_MB = 2**30 / 1e6
#: Every reason a loader is reported as stale.
_STALE_CAUSES = (
    "changed or missing content, no stored shell, or, when replacing pages, "
    "served by latest/develop"
)

_LOADER = Template(
    """<!DOCTYPE html>
<!-- sv:docs-dedupe:2 source=$source digest=$digest -->
<html>
<head>
<meta charset="utf-8">
<meta name="robots" content="noindex">
<title>Loading</title>
<script id="sv-docs-shell" type="application/json">$shell</script>
<script>
(function () {
  var source = new URL($href, window.location.href);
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
    .then(function (sourceHtml) {
      var article = sourceHtml.match(/<article\\b[\\s\\S]*<\\/article>/);
      if (!article) { throw new Error("Missing notebook article"); }
      var shell = JSON.parse(document.getElementById("sv-docs-shell").textContent);
      var hash = window.location.hash;
      render(shell[0] + article[0] + shell[1]);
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
"""
)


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
            # SVG <image> uses href instead of the src used by HTML images.
            svg_image = tag == "image" and name in ("href", "xlink:href")
            if not value or (name not in self._attributes and not svg_image):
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
        """Render the replaced-with tables as Markdown.

        Examples:
            >>> Report().markdown(dry_run=True).splitlines()[0]
            '## Docs dedupe (dry run)'
        """
        title = "Docs dedupe (dry run)" if dry_run else "Docs dedupe"
        lines = [
            f"## {title}",
            "",
            f"{len(self.replaced)} page(s) replaced, "
            f"{sum(self.notebooks.values())} notebook copies removed.",
        ]
        if self.stale:
            lines += [
                "",
                f"**Stale loaders ({_STALE_CAUSES}); nothing was written:**",
                "",
            ]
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
    """Return the numbered version directories under `root`, oldest release first.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     (Path(root) / "1.0").mkdir()
        ...     [directory.name for directory in version_dirs(Path(root))]
        ['1.0']
    """
    found: list[tuple[Version, Path]] = []
    for directory in root.iterdir():
        if directory.is_symlink() or not directory.is_dir():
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


def _local_target(path: str, page: Path, version_dir: Path) -> Path | None:
    """Resolve a published resource without following references outside its version."""
    target = Path(os.path.normpath(page.parent / unquote(path)))
    if not target.is_relative_to(version_dir):
        return None
    try:
        target = target.resolve()
        if not target.is_relative_to(version_dir):
            return None
        if target.is_dir():
            # A directory URL serves its index on Pages. Validate the final hop too.
            target = (target / "index.html").resolve()
        if target.is_relative_to(version_dir) and target.is_file():
            return target
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def _navigation(html: str) -> str:
    """List the links a reader sees around a notebook."""
    entries = []
    for block in _NAVIGATION_RE.findall(html):
        for before, double, single, unquoted, after, label in _LINK_RE.findall(block):
            target = double or single or unquoted
            # Keep the repository destination while ignoring its hydrated counters.
            if "md-source" in before + after and "md-source__repository" in label:
                label = ""
            entries.append(f"{target} {' '.join(_TAG_RE.sub(' ', label).split())}")
    return "\n".join(entries)


def _can_be_replaced(target: Path, data: bytes, version_dir: Path) -> bool:
    """Tell whether `dedupe` may rewrite an embedded file, changing its bytes."""
    if target.suffix != ".html" or not target.is_relative_to(version_dir / "notebooks"):
        return False
    html = data.decode("utf-8", errors="replace")
    return _marker(html) is not None or _ARTICLE_RE.search(html) is not None


def page_key(
    page: Path, version_dir: Path, *, files_from: Path | None = None
) -> str | None:
    """Hash the article and its dependencies, or return None for an uncomparable page.

    Args:
        page: The page whose article and navigation links are hashed.
        version_dir: The release holding `page`.
        files_from: The release whose local embedded files the article loads, by
            default `version_dir`. A loader shows another release's article with the
            embedded files of the requested release, at the same relative path.

    Returns:
        A short digest, or None when the page has no article or one of its local
        embedded files is missing, outside the release, or a replaceable notebook page.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     page_key(Path(root) / "missing.html", Path(root)) is None
        True
    """
    version_dir = version_dir.resolve()
    page = page.resolve()
    if not page.is_relative_to(version_dir) or not page.is_file():
        return None
    html = page.read_text(encoding="utf-8")
    article = _ARTICLE_RE.search(html)
    if article is None:
        return None
    files_dir = version_dir if files_from is None else files_from.resolve()
    files_page = files_dir / page.relative_to(version_dir)
    content = article.group(0)
    digest = hashlib.sha256(content.encode())
    digest.update(_navigation(html).encode())

    # Matching markup can embed different files under the same relative names.
    references = _references(content, _EMBED_ATTRIBUTES)
    for reference in references:
        try:
            url = urlsplit(reference)
        except ValueError:
            return None
        # Remote references and same-page anchors are already compared in the markup.
        if url.scheme or url.netloc or not url.path:
            continue
        target = _local_target(url.path, files_page, files_dir)
        # A file that is missing or outside the release cannot be compared.
        if target is None:
            return None
        data = target.read_bytes()
        if _can_be_replaced(target, data, files_dir):
            return None
        digest.update(f"\0{reference}\0{len(data)}\0".encode() + data)
    return digest.hexdigest()[:16]


def _marker(html: str) -> tuple[str, str] | None:
    """Return the source version and hash of a loader, or None for a real page."""
    marker = _MARKER_RE.match(html)
    return (marker.group(1), marker.group(2)) if marker else None


def _origin(versions: dict[str, Path], relative: Path, name: str) -> Path | None:
    """Follow valid release loaders to the version holding the real page."""
    seen: set[str] = set()
    while name not in seen:
        directory = versions.get(name)
        if directory is None:
            return None
        page = directory / relative
        if page.resolve() != page or not page.is_file():
            return None
        marker = _marker(page.read_text(encoding="utf-8"))
        if marker is None:
            return directory
        seen.add(name)
        name = marker[0]
    return None


def _verified_origin(
    versions: dict[str, Path], page: Path, version_dir: Path, marker: tuple[str, str]
) -> Path | None:
    """Return the release a loader shows, or None if it no longer shows its content.

    A loader shows the source's article and navigation links with the embedded files of
    its own release, so its recorded digest is checked against that combination.

    Example:
        ```pycon
        >>> missing_source = Path("0.2/page.html"), Path("0.2"), ("0.1", "digest")
        >>> print(_verified_origin({}, *missing_source))
        None

        ```
    """
    relative = page.relative_to(version_dir)
    origin_dir = _origin(versions, relative, marker[0])
    if origin_dir is None:
        return None
    key = page_key(origin_dir / relative, origin_dir, files_from=version_dir)
    return origin_dir if key == marker[1] else None


def _page_shell(html: str, *, loader: bool) -> tuple[str, str] | None:
    """Return the requested version's HTML before and after the article."""
    if loader:
        match = _LOADER_SHELL_RE.search(html)
        if match is None:
            return None
        try:
            values = json.loads(match[1])
        except ValueError:
            return None
        if isinstance(values, list) and len(values) == 2:
            before, after = values
            if isinstance(before, str) and isinstance(after, str):
                return before, after
        return None
    article = _ARTICLE_RE.search(html)
    if article is None:
        return None
    return html[: article.start()], html[article.end() :]


def _script_literal(value: object) -> str:
    """Encode `value` as JavaScript that cannot close the surrounding script tag."""
    return json.dumps(value).replace("<", "\\u003c")


def render_loader(
    page: Path,
    version_dir: Path,
    source_dir: Path,
    digest: str,
    shell: tuple[str, str],
) -> str:
    """Build a loader that shares the source article and keeps the requested shell.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     requested = Path(root) / "1.1"
        ...     source = Path(root) / "1.0"
        ...     html = render_loader(
        ...         requested / "index.html", requested, source, "digest",
        ...         ("<main>", "</main>")
        ...     )
        ...     "<noscript>" in html
        True
    """
    source_page = source_dir / page.relative_to(version_dir)
    link = Path(os.path.relpath(source_page, page.parent)).as_posix()
    if source_page.name == "index.html":
        link = link.removesuffix("index.html")
    link = quote(link)
    source_name = escape(source_dir.name)
    message = (
        f'<p>Read this page in version <a href="{link}">{source_name}</a>, '
        "where its content last changed.</p>"
    )
    return _LOADER.substitute(
        source=source_dir.name,
        digest=digest,
        href=_script_literal(link),
        shell=_script_literal(shell),
        fallback=_script_literal(f'<!DOCTYPE html><meta charset="utf-8">{message}'),
        message=message,
    )


def _notebook_pages(version_dir: Path) -> list[Path]:
    """Return the rendered notebook pages of one version."""
    return sorted(
        page
        for page in version_dir.glob("notebooks/**/*.html")
        if page.resolve() == page
    )


def dedupe(root: Path, *, dry_run: bool = False) -> Report:
    """Replace unchanged notebook pages with loaders and drop ``.ipynb`` copies.

    Args:
        root: The ``gh-pages`` checkout.
        dry_run: Report what would change without writing anything.

    Returns:
        The pages replaced, notebooks removed, and stale loaders. If any loader is
        stale, nothing is written and only the stale loaders are reported.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     dedupe(Path(root), dry_run=True).replaced
        []
    """
    root = root.resolve()
    report = Report()
    directories = version_dirs(root)
    versions = {directory.name: directory for directory in directories}
    aliases = {(root / name).resolve() for name in ("develop", "latest")}
    updates: list[tuple[Path, str]] = []
    # Page path inside a version -> (version that holds the latest change, its hash).
    latest_change: dict[Path, tuple[Path, str]] = {}
    # Real page queued to become a loader -> version its content comes from.
    moved: dict[Path, Path] = {}
    for version_dir in directories:
        for page in _notebook_pages(version_dir):
            relative = page.relative_to(version_dir)
            html = page.read_text(encoding="utf-8")
            marker = _marker(html)
            shell = _page_shell(html, loader=marker is not None)
            if marker:
                origin_dir = _verified_origin(versions, page, version_dir, marker)
                key = marker[1]
                # Another page sits where the shown content was, or an older loader
                # lacks the destination release's shell.
                if shell is None or origin_dir is None:
                    report.stale.append(page.relative_to(root).as_posix())
                    continue
                # An older release may have taken that origin over earlier in this walk.
                origin_dir = moved.get(origin_dir / relative, origin_dir)
            elif shell is not None:
                origin_dir, own_key = version_dir, page_key(page, version_dir)
                # A page that cannot be compared is skipped and stays a real page.
                if own_key is None:
                    latest_change.pop(relative, None)
                    continue
                key = own_key
            else:
                latest_change.pop(relative, None)
                continue
            if version_dir in aliases:
                # A numbered release that backs latest/develop must remain a real page.
                if marker:
                    report.stale.append(page.relative_to(root).as_posix())
                else:
                    latest_change[relative] = (version_dir, key)
                continue
            previous = latest_change.get(relative)
            if previous is None or previous[1] != key:
                latest_change[relative] = (origin_dir, key)
                if not marker:
                    continue
            source_dir = latest_change[relative][0]
            if not marker:
                moved[page] = source_dir
                report.replaced.append(
                    (
                        page.relative_to(root).as_posix(),
                        (source_dir / relative).relative_to(root).as_posix(),
                    )
                )
            # Existing loaders are rendered again so a taken-over source is dropped.
            loader = render_loader(page, version_dir, source_dir, key, shell)
            updates.append((page, loader))

    # One stale loader aborts every replacement and notebook removal before any write.
    if report.stale:
        report.replaced.clear()
        return report
    if not dry_run:
        for page, loader in updates:
            page.write_text(loader, encoding="utf-8")

    # Skip symlink aliases already counted through their numbered release.
    for directory in [*directories, root / "develop", root / "latest"]:
        if directory.is_symlink():
            continue
        for notebook in sorted(directory.glob("notebooks/**/*.ipynb")):
            if notebook.resolve() != notebook:
                continue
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
        The pages restored, and stale loaders. If any loader is stale, no page is
        restored and only the stale loaders are reported.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     restore(Path(root), "all", dry_run=True).restored
        []
    """
    root = root.resolve()
    report = Report()
    directories = version_dirs(root)
    versions = {directory.name: directory for directory in directories}
    updates: list[tuple[Path, Path, tuple[str, str]]] = []
    for version_dir in directories:
        for page in _notebook_pages(version_dir):
            html = page.read_text(encoding="utf-8")
            marker = _marker(html)
            if marker is None or source not in ("all", marker[0]):
                continue
            relative = page.relative_to(version_dir)
            source_dir = _verified_origin(versions, page, version_dir, marker)
            shell = _page_shell(html, loader=True)
            # A loader must preserve its own HTML and still show its recorded content.
            if shell is None or source_dir is None:
                report.stale.append(page.relative_to(root).as_posix())
                continue
            updates.append((page, source_dir / relative, shell))
    # One stale loader aborts every restore before any write.
    if report.stale:
        return report
    for page, source_page, shell in updates:
        report.restored.append(page.relative_to(root).as_posix())
        if dry_run:
            continue
        source_html = source_page.read_text(encoding="utf-8")
        article = _ARTICLE_RE.search(source_html)
        if article is None:
            raise ValueError(f"Notebook article disappeared from {source_page}")
        page.write_text(shell[0] + article[0] + shell[1], encoding="utf-8")
    return report


def _loops_back(root: Path, directory: Path, name: str) -> bool:
    """Tell whether entering `name` leads back to a directory already being walked."""
    target = (directory / name).resolve()
    return any(
        parent.resolve().is_relative_to(target)
        for parent in (directory, *directory.parents)
        if parent.is_relative_to(root)
    )


def _published_files(root: Path) -> Iterator[Path]:
    """Yield every file path the Pages uploader archives.

    The uploader dereferences links, so linked content appears once for each path that
    reaches it.
    """
    root = root.resolve()
    for current, subdirectories, names in os.walk(root, followlinks=True):
        directory = Path(current)
        subdirectories[:] = [
            name
            for name in subdirectories
            if name != ".git" and not _loops_back(root, directory, name)
        ]
        for name in names:
            path = directory / name
            if path.is_file():
                yield path


def compressed_size_mb(root: Path) -> float:
    """Estimate the Pages upload size in MB by compressing every published file.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     compressed_size_mb(Path(root))
        0.0
    """
    sizes: dict[Path, int] = {}
    total = 0
    for path in _published_files(root):
        target = path.resolve()
        if target not in sizes:
            sizes[target] = len(zlib.compress(path.read_bytes(), 6))
        total += sizes[target]
    return total / 1e6


def _check(root: Path, max_size_mb: float) -> int:
    """Fail on a stale loader, or when the compressed site is over its size budget."""
    stale = dedupe(root, dry_run=True).stale
    for page in stale:
        print(
            f"::error::{page} is a stale loader ({_STALE_CAUSES}). "
            "Restore it from the gh-pages history."
        )
    size = compressed_size_mb(root)
    print(f"compressed site size {size:.0f} MB, budget {max_size_mb:.0f} MB")
    # A warning only, like GitHub's own deploy step; the budget is what fails a run.
    if size > _PAGES_LIMIT_MB:
        print(
            f"::warning::compressed site is {size:.0f} MB, over the "
            f"{_PAGES_LIMIT_MB:.0f} MB upload size at which GitHub Pages warns that a "
            "deployment might fail"
        )
    return 1 if stale or size > max_size_mb else 0


def main(argv: list[str] | None = None) -> int:
    """Run the dedupe, the restore, or the check, from the command line.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as root:
        ...     main([root, "--dry-run"])
        replaced 0 page(s), removed 0 notebook copies, 0 stale loader(s)
        0
    """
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
    for page in report.stale:
        print(
            f"::error::{page} is a stale loader ({_STALE_CAUSES}), "
            "so no page was written."
        )
    print(f"{summary}, {len(report.stale)} stale loader(s)")
    return int(bool(report.stale))


if __name__ == "__main__":
    sys.exit(main())
