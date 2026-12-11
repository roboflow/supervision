"""Release-contract checks for the cv2-free distribution."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 has no stdlib tomllib
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]

_OPENCV_DISTRIBUTIONS = {
    "opencv-python",
    "opencv-contrib-python",
    "opencv-python-headless",
    "opencv-contrib-python-headless",
}


def _iter_requirement_names(requirement_strings: Iterable[str]) -> Iterator[str]:
    """Yield lowercased PEP 508 distribution names parsed from requirement strings."""
    for requirement_string in requirement_strings:
        name = re.split(r"[\s\[<>=!~;()]", requirement_string, maxsplit=1)[0]
        yield name.lower()


def test_project_metadata_declares_no_opencv_distribution() -> None:
    """Keep every OpenCV distribution out of runtime dependencies and extras."""
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as f:
        pyproject = tomllib.load(f)

    project = pyproject["project"]
    optional_dependencies = project.get("optional-dependencies", {})

    declared_names = set(_iter_requirement_names(project.get("dependencies", [])))
    for extra_name, extra_requirements in optional_dependencies.items():
        assert extra_name.lower() != "opencv"
        declared_names.update(_iter_requirement_names(extra_requirements))

    assert not declared_names & _OPENCV_DISTRIBUTIONS


def _normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs (including newlines) to single spaces."""
    return " ".join(text.split())


class _MkDocsConfigLoader(yaml.SafeLoader):
    """Read mkdocs.yml, loading its MkDocs-specific tags such as `!ENV` as `None`."""


def _ignore_tag(loader: yaml.SafeLoader, suffix: str, node: yaml.Node) -> None:
    """Load a node with an unknown tag as `None`, which no navigation entry uses."""
    del loader, suffix, node


_MkDocsConfigLoader.add_multi_constructor("", _ignore_tag)


def _nav_pages(entries: object) -> Iterator[str]:
    """Yield every page path in an active, parsed mkdocs navigation tree."""
    if isinstance(entries, str):
        yield entries
    elif isinstance(entries, list):
        for entry in entries:
            yield from _nav_pages(entry)
    elif isinstance(entries, dict):
        for entry in entries.values():
            yield from _nav_pages(entry)


def test_release_docs_explain_opencv_migration() -> None:
    """Keep the no-OpenCV install and ambient-backend migration discoverable."""
    faq = (PROJECT_ROOT / "docs" / "faq.md").read_text(encoding="utf-8")
    changelog_page = "changelog/video_io.md"
    changelog = (PROJECT_ROOT / "docs" / changelog_page).read_text(encoding="utf-8")
    config_text = (PROJECT_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    # The loader subclasses yaml.SafeLoader, so it builds no arbitrary objects.
    config = yaml.load(config_text, _MkDocsConfigLoader)  # noqa: S506
    nav_pages = set(_nav_pages(config["nav"]))
    migration_page = "how_to/opencv_migration.md"
    migration = PROJECT_ROOT / "docs" / migration_page

    assert _normalize_whitespace("does not install OpenCV") in _normalize_whitespace(
        faq
    )
    visible_faq = re.sub(r"<!--.*?-->", "", faq, flags=re.DOTALL)
    assert f"]({migration_page})" in visible_faq
    assert _normalize_whitespace("no longer installs an OpenCV distribution") in (
        _normalize_whitespace(changelog)
    )
    assert {changelog_page, migration_page} <= nav_pages
    assert migration.is_file()
    migration_text = _normalize_whitespace(migration.read_text(encoding="utf-8"))
    assert _normalize_whitespace("opencv-python-headless supervision") in migration_text


def _gitignore_pattern_regex(pattern: str) -> re.Pattern[str]:
    """Translate one gitignore-style line into a regex over a docs-relative path."""
    directory_only = pattern.endswith("/")
    pattern = pattern.rstrip("/")
    anchored = "/" in pattern
    pattern = pattern.lstrip("/")
    body = ""
    position = 0
    while position < len(pattern):
        if pattern.startswith("**/", position):
            body += "(?:.*/)?"
            position += 3
        elif pattern.startswith("**", position):
            body += ".*"
            position += 2
        elif pattern[position] == "*":
            body += "[^/]*"
            position += 1
        elif pattern[position] == "?":
            body += "[^/]"
            position += 1
        elif pattern[position] == "[" and "]" in pattern[position + 2 :]:
            # A bracket expression runs to the first `]` after its first member,
            # which may itself be `]`; `!` or `^` right after `[` negates it.
            close = pattern.index("]", position + 2)
            members = pattern[position + 1 : close]
            negation = "^" if members[0] in "!^" else ""
            members = members.lstrip("!^").replace("\\", "\\\\")
            body += f"[{negation}{members}]"
            position = close + 1
        else:
            body += re.escape(pattern[position])
            position += 1
    prefix = "" if anchored else "(?:.*/)?"
    # A match on a parent directory also excludes everything below it.
    suffix = "/.*" if directory_only else "(?:/.*)?"
    return re.compile(f"^{prefix}{body}{suffix}$")


def _is_excluded(exclude_docs: str, page: str) -> bool:
    """Return whether mkdocs-style `exclude_docs` lines exclude `page`."""
    excluded = False
    for line in exclude_docs.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if _gitignore_pattern_regex(line.lstrip("!")).match(page):
            excluded = not negated
    return excluded


@pytest.mark.parametrize(
    "exclude_docs",
    [
        pytest.param("how_to/opencv_migration.md", id="exact-path"),
        pytest.param("how_to/opencv_*.md", id="glob-bypassing-substring-check"),
        pytest.param("/how_to/", id="anchored-directory"),
        pytest.param("**/opencv_migration.md", id="double-star-prefix"),
        pytest.param("opencv_migration.md", id="bare-file-name"),
        pytest.param("how_to/*\n!how_to/other.md", id="glob-with-unrelated-negation"),
        pytest.param("how_to/opencv_migration.[m]d", id="bracket-class"),
        pytest.param("how_to/opencv_migration.[a-z]d", id="bracket-range"),
        pytest.param("how_to/opencv_migration.[!x]d", id="negated-bracket-class"),
    ],
)
def test_exclude_docs_matcher_flags_migration_page(exclude_docs: str) -> None:
    """The matcher flags every pattern shape that drops the migration page."""
    assert _is_excluded(exclude_docs, "how_to/opencv_migration.md")


@pytest.mark.parametrize(
    "exclude_docs",
    [
        pytest.param("", id="empty"),
        pytest.param("how_to/other_*.md", id="other-glob"),
        pytest.param("how_to/*\n!how_to/opencv_migration.md", id="negated-back"),
        pytest.param("how_to/opencv_migration.[!m]d", id="bracket-excluding-m"),
        pytest.param("how_to/opencv_migration.[x-z]d", id="bracket-other-range"),
    ],
)
def test_exclude_docs_matcher_passes_unrelated_patterns(exclude_docs: str) -> None:
    """The matcher leaves the migration page alone for unrelated patterns."""
    assert not _is_excluded(exclude_docs, "how_to/opencv_migration.md")


def test_opencv_migration_page_is_not_excluded_from_docs() -> None:
    """Keep the migration page out of every `exclude_docs` pattern, globs included."""
    config_text = (PROJECT_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    # The loader subclasses yaml.SafeLoader, so it builds no arbitrary objects.
    config = yaml.load(config_text, _MkDocsConfigLoader)  # noqa: S506

    assert not _is_excluded(
        config.get("exclude_docs") or "", "how_to/opencv_migration.md"
    )
