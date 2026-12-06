#!/usr/bin/env python3
"""Validate the changelog index, the Unreleased entries and the topic pages."""

from __future__ import annotations

import re
import sys
from pathlib import Path

TOPIC_LABELS = (
    "Detections",
    "Masks and key points",
    "Annotators",
    "Video and utilities",
    "Datasets and metrics",
)
RELEASE_URL = "https://github.com/roboflow/supervision/releases/tag/"
INDEX_ROW_RE = re.compile(
    r'^(?P<indent> *)- (?:<a id="[^"]+"></a>)?\[(?P<version>[^\]]+)\]\((?P<url>[^)]+)\)'
)
MINOR_RE = re.compile(r"\d+\.\d+\.0")
VERSION_HEADING_RE = re.compile(r"^### (?P<version>\S+)\s*$")
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
ENTRY_LABEL_RE = re.compile(r"^- \*\*(?P<label>[^*]+)\*\*")


def _unreleased_section(text: str) -> str:
    """Return the text between the ``## Unreleased`` and ``## Releases`` headings."""
    start = text.find("## Unreleased")
    end = text.find("## Releases")
    if start == -1 or end == -1 or end < start:
        return ""
    return text[start + len("## Unreleased") : end]


def _check_unreleased(text: str) -> list[str]:
    """Return problems with the Unreleased entries of the changelog index.

    Every top-level line must be a bullet that starts with a bold topic label from
    ``TOPIC_LABELS``, because the release step moves entries to topic pages by label.
    """
    problems = []
    section = COMMENT_RE.sub("", _unreleased_section(text))
    for line in section.split("\n"):
        if not line.strip() or line.startswith((" ", "\t")):
            continue
        match = ENTRY_LABEL_RE.match(line)
        if match is None:
            problems.append(
                "Unreleased entry must be a bullet starting with a bold topic "
                f"label: {line[:60]!r}"
            )
        elif match.group("label") not in TOPIC_LABELS:
            problems.append(
                f"Unknown topic label {match.group('label')!r}; "
                f"use one of {', '.join(TOPIC_LABELS)}"
            )
    return problems


def _version_key(version: str) -> tuple[int, ...]:
    """Return a sortable key for a version; a post release sorts after its base."""
    return tuple(int(part) for part in re.findall(r"\d+", version))


def _index_versions(text: str) -> tuple[list[str], list[str]]:
    """Return the release versions listed in the index and any row problems.

    A top-level row must be a ``X.Y.0`` release; patch and post releases are nested
    under the row of their ``X.Y.0`` minor. Every row links to its GitHub release.
    """
    versions: list[str] = []
    problems = []
    minor = ""
    releases = text.partition("## Releases")[2]
    for line in releases.split("\n"):
        match = INDEX_ROW_RE.match(line)
        if match is None:
            continue
        version = match.group("version")
        versions.append(version)
        if match.group("url") != f"{RELEASE_URL}{version}":
            problems.append(f"Release {version} must link to {RELEASE_URL}{version}")
        if match.group("indent"):
            if not version.startswith(minor.removesuffix("0")):
                problems.append(f"Release {version} must be nested under its minor")
        elif MINOR_RE.fullmatch(version):
            minor = version
        else:
            problems.append(f"Release {version} must be nested under its minor")
    if len(set(versions)) != len(versions):
        problems.append("Release index lists a version more than once")
    return versions, problems


def _check_topic_page(text: str, index_versions: list[str], name: str) -> list[str]:
    """Return problems with one topic page: unknown, repeated or misordered releases."""
    problems = []
    seen: list[str] = []
    for line in text.split("\n"):
        match = VERSION_HEADING_RE.match(line)
        if match is None:
            continue
        version = match.group("version")
        if version not in index_versions:
            problems.append(f"{name}: release {version} is missing from the index")
        elif version in seen:
            problems.append(f"{name}: release {version} appears more than once")
        seen.append(version)
    keys = [_version_key(v) for v in seen]
    if keys != sorted(keys, reverse=True):
        problems.append(f"{name}: releases must be newest first")
    return problems


def check_repository(root: Path) -> list[str]:
    """Return every changelog problem found under the repository ``root``."""
    index = (root / "docs" / "changelog.md").read_text(encoding="utf-8")
    problems = _check_unreleased(index)
    versions, link_problems = _index_versions(index)
    problems += link_problems
    for page in sorted((root / "docs" / "changelog").glob("*.md")):
        problems += _check_topic_page(
            page.read_text(encoding="utf-8"), versions, page.name
        )
    return problems


def main() -> int:
    """Run the changelog checks and print each problem."""
    problems = check_repository(Path(__file__).resolve().parents[2])
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
