"""Tests for the changelog check run by pre-commit."""

from __future__ import annotations

import pytest
from check_changelog import (
    _check_topic_page,
    _check_unreleased,
    _index_versions,
)

INDEX_VERSIONS = ["0.3.0", "0.3.1", "0.2.0", "0.1.0"]


def _row(version: str, depth: int) -> str:
    """Build an index row for ``version`` indented by ``depth`` nesting levels."""
    url = f"https://github.com/roboflow/supervision/releases/tag/{version}"
    return f"{'    ' * depth}- [{version}]({url}) · Jan 1, 2023"


def _index(unreleased: str) -> str:
    """Build a changelog index whose Unreleased section holds ``unreleased``."""
    return f"# Changelog\n\n## Unreleased\n\n{unreleased}\n\n## Releases\n\n"


@pytest.mark.parametrize(
    ("entries", "expected_count"),
    [
        pytest.param("", 0, id="empty"),
        pytest.param("<!-- note -->", 0, id="comment-only"),
        pytest.param("- **Detections**: fix a bug.", 0, id="valid-label"),
        pytest.param(
            "- **Detections**: fix.\n    - detail\n- **Annotators**: add.",
            0,
            id="nested-detail-ignored",
        ),
        pytest.param("- fix a bug.", 1, id="missing-label"),
        pytest.param("- **Tracking**: fix a bug.", 1, id="unknown-label"),
        pytest.param("plain sentence", 1, id="not-a-bullet"),
        pytest.param(" - **Tracking**: fix.", 1, id="indented-unknown-label"),
        pytest.param("   - fix a bug.", 1, id="indented-missing-label"),
        pytest.param(" - **Detections**: fix.", 0, id="indented-valid-label"),
        pytest.param("- **Detections**: fix.\n  wrapped text", 0, id="wrapped-text"),
    ],
)
def test_unreleased_entry_problems(entries: str, expected_count: int) -> None:
    """Each invalid top-level entry yields one problem."""
    assert len(_check_unreleased(_index(entries))) == expected_count


def test_unreleased_ignores_inline_heading_mentions() -> None:
    """A prose mention of ``## Releases`` before the real heading ends nothing."""
    text = (
        "# Changelog\n\nSee the `## Releases` list below.\n\n"
        "## Unreleased\n\n- fix a bug.\n\n## Releases\n\n"
    )
    assert len(_check_unreleased(text)) == 1


class TestIndexVersions:
    """The release index must link every version to its GitHub release."""

    def test_reads_versions_and_accepts_matching_links(self) -> None:
        """Rows with the canonical release URL give versions and no problems."""
        row = (
            '- <a id="010"></a>[0.1.0]'
            "(https://github.com/roboflow/supervision/releases/tag/0.1.0) · Jan 1, 2023"
        )
        versions, problems = _index_versions(f"## Releases\n\n{row}\n")
        assert versions == ["0.1.0"]
        assert problems == []

    def test_flags_wrong_link(self) -> None:
        """A row whose URL does not match its version is reported."""
        row = "- [0.1.0](https://example.com/0.1.0) · Jan 1, 2023"
        _, problems = _index_versions(f"## Releases\n\n{row}\n")
        assert len(problems) == 1

    def test_accepts_patch_nested_under_its_minor(self) -> None:
        """Patch and post releases nested under their X.Y.0 row give no problems."""
        rows = "\n".join(
            [
                _row("0.30.0", 0),
                _row("0.30.2", 1),
                _row("0.30.0.post1", 1),
                _row("0.3.0", 0),
                _row("0.3.1", 1),
            ]
        )
        versions, problems = _index_versions(f"## Releases\n\n{rows}\n")
        assert versions == ["0.30.0", "0.30.2", "0.30.0.post1", "0.3.0", "0.3.1"]
        assert problems == []

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param([_row("0.3.1", 0)], id="top-level-patch"),
            pytest.param(
                [_row("0.30.0", 0), _row("0.3.1", 1)], id="nested-under-other-minor"
            ),
            pytest.param([_row("0.3.1", 1)], id="nested-before-any-minor"),
            pytest.param(
                [_row("0.3.0", 0), _row("0.3.1", 1), _row("0.3.2", 2)],
                id="nested-under-patch",
            ),
        ],
    )
    def test_flags_misplaced_patch(self, rows: list[str]) -> None:
        """A patch that is not nested under its own minor is reported."""
        _, problems = _index_versions("## Releases\n\n" + "\n".join(rows) + "\n")
        assert len(problems) == 1


def test_index_ignores_rows_before_releases_heading() -> None:
    """Intro links after a prose mention of the heading are not releases."""
    intro = "See the `## Releases` list.\n\n- [Topic](changelog/topic.md) — notes\n\n"
    row = _row("0.1.0", 0)
    versions, problems = _index_versions(f"{intro}## Releases\n\n{row}\n")
    assert versions == ["0.1.0"]
    assert problems == []


@pytest.mark.parametrize(
    ("page", "expected_count"),
    [
        pytest.param("### 0.3.0\n\n- a\n\n### 0.1.0\n\n- b\n", 0, id="valid"),
        pytest.param("### 0.3.1\n\n### 0.3.0\n\n### 0.2.0\n", 0, id="patch-first"),
        pytest.param("### 0.9.9\n\n- a\n", 1, id="unknown-release"),
        pytest.param("### 0.3.0\n\n### 0.3.0\n", 1, id="duplicate-release"),
        pytest.param("### 0.1.0\n\n### 0.3.0\n", 1, id="oldest-first"),
    ],
)
def test_topic_page_problems(page: str, expected_count: int) -> None:
    """Each rule violation yields one problem."""
    assert len(_check_topic_page(page, INDEX_VERSIONS, "page.md")) == expected_count
