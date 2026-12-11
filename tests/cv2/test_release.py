"""Release-contract checks for the cv2-free distribution."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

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
    assert migration_page not in (config.get("exclude_docs") or "")
    assert _normalize_whitespace("no longer installs an OpenCV distribution") in (
        _normalize_whitespace(changelog)
    )
    assert {changelog_page, migration_page} <= nav_pages
    assert migration.is_file()
    migration_text = _normalize_whitespace(migration.read_text(encoding="utf-8"))
    assert _normalize_whitespace("opencv-python-headless supervision") in migration_text
