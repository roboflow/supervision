"""Behaviour tests for the warn-only docs coverage report."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import pytest

PAGE_WITH_FOOTER = """\
---
title: Guide
description: Use LeadName and FrontName.
---
# Guide

Call `sv.BodyName()`.

## Related

- [sv.FooterName][supervision.FooterName]

### Cookbook

```python
# Not a heading
sv.NestedName()
```

## Author

TailName
"""

NOT_MEASURED_ARGUMENTS = (
    "::warning title=Docs coverage::docs coverage was not measured: invalid "
    "command-line arguments"
)


@pytest.fixture
def coverage(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """Load the docs coverage script under test."""
    return load_script("docs_coverage")


def _write(root: Path, relative: str, text: str) -> None:
    """Write ``text`` to ``relative`` under ``root``, creating its folders."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _cell(cell_type: str, source: str) -> dict[str, object]:
    """Return one notebook cell of ``cell_type`` holding ``source``, without outputs."""
    return {"cell_type": cell_type, "metadata": {}, "source": source}


def _notebook_json(cells: Sequence[dict[str, object]]) -> str:
    """Return notebook JSON holding ``cells`` in order."""
    return json.dumps({"cells": list(cells), "metadata": {}, "nbformat": 4})


def _notebook(markdown: str, code: str, output: str) -> str:
    """Return notebook JSON with one Markdown cell and one code cell with an output."""
    cells: list[dict[str, object]] = [
        {"cell_type": "markdown", "metadata": {}, "source": [markdown]},
        {
            "cell_type": "code",
            "metadata": {},
            "source": code,
            "outputs": [{"output_type": "stream", "name": "stdout", "text": [output]}],
        },
    ]
    return _notebook_json(cells)


def _seed_repo(root: Path, exported: Sequence[str], allow_list: str = "") -> Path:
    """Write an ``__all__`` and an allow-list under ``root``; return the allow-list."""
    _write(root, "src/supervision/__init__.py", f"__all__ = {list(exported)!r}\n")
    _write(root, "allow.txt", allow_list)
    return root / "allow.txt"


def _figures(output: str) -> dict[str, str]:
    """Map each printed ``label: value`` figure line to its value."""
    lines = output.splitlines()
    return dict(line.split(": ", 1) for line in lines[1:] if not line.startswith("::"))


def _warnings(output: str) -> list[str]:
    """Return the GitHub warning annotations printed in ``output``."""
    return [line for line in output.splitlines() if line.startswith("::warning")]


class TestReadMarkdown:
    """Word matching, footer stripping and code extraction of Markdown pages."""

    @pytest.mark.parametrize(
        ("text", "name", "expected"),
        [
            pytest.param("Call `sv.box_iou(a, b)`.", "box_iou", True, id="call"),
            pytest.param("Call sv.box_iou_batch(a).", "box_iou", False, id="prefix"),
            pytest.param("Use my_box_iou here.", "box_iou", False, id="suffix"),
            pytest.param("Pick a ColorPalette.", "Color", False, id="camel-prefix"),
            pytest.param("Use sv.Color.RED.", "Color", True, id="attribute-access"),
        ],
    )
    def test_matches_whole_words_only(
        self, coverage: ModuleType, text: str, name: str, expected: bool
    ) -> None:
        """A name inside a longer identifier does not count as a mention."""
        mentions = coverage.read_markdown(text)

        assert (name in mentions.words) is expected

    @pytest.mark.parametrize(
        "page",
        [
            pytest.param(PAGE_WITH_FOOTER, id="plain-heading"),
            pytest.param(
                PAGE_WITH_FOOTER.replace("## Related\n", "## Related {#related}\n"),
                id="heading-attributes",
            ),
        ],
    )
    def test_drops_front_matter_and_related_section(
        self, coverage: ModuleType, page: str
    ) -> None:
        """Front matter and the Related section, subheadings included, do not count."""
        names = {"FrontName", "BodyName", "FooterName", "NestedName", "TailName"}

        mentions = coverage.read_markdown(page)

        assert names & mentions.words == {"BodyName", "TailName"}

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                "---\ndescription: Use backend: FrontName\n---\nBody\n",
                {"Body"},
                id="yaml-invalid-front-matter",
            ),
            pytest.param(
                "Intro FrontName\n---\nBody\n---\n",
                {"Intro", "FrontName", "Body"},
                id="rule-after-first-line",
            ),
            pytest.param(
                "---\nFrontName\nBody\n",
                {"FrontName", "Body"},
                id="unclosed-block",
            ),
        ],
    )
    def test_strips_only_closed_leading_front_matter(
        self, coverage: ModuleType, text: str, expected: set[str]
    ) -> None:
        """Only a closed ``---`` block on the first line is front matter."""
        mentions = coverage.read_markdown(text)

        assert mentions.words & {"Intro", "FrontName", "Body"} == expected

    def test_code_words_hold_fences_and_cross_references(
        self, coverage: ModuleType
    ) -> None:
        """Only fence bodies and cross-references count as strict code."""
        page = (
            "```not``` a fence, FakeFence.\n"
            "Prose ProseName and `InlineName`.\n"
            '=== "Tab"\n\n'
            "    ```{ .py }\n    sv.TabName()\n    ```\n\n"
            "~~~python\nsv.TildeName()\n~~~\n"
            '```python title="TitleName"\npass\n```\n'
            "See [`sv.RefName`][supervision.RefName].\n\n"
            "    sv.IndentedName()\n"
        )
        names = {
            "FakeFence",
            "ProseName",
            "InlineName",
            "TabName",
            "TildeName",
            "TitleName",
            "RefName",
            "IndentedName",
        }

        mentions = coverage.read_markdown(page)

        assert names & mentions.code_words == {"TabName", "TildeName", "RefName"}


class TestReadNotebook:
    """Cell handling of cookbook notebooks."""

    def test_reads_cell_sources_without_outputs(self, coverage: ModuleType) -> None:
        """Markdown and code cells count; printed outputs do not."""
        notebook = _notebook("Use ProseName.", "sv.CodeName()", "OutputName")

        mentions = coverage.read_notebook(notebook)

        assert {"ProseName", "CodeName", "OutputName"} & mentions.words == {
            "ProseName",
            "CodeName",
        }

    def test_code_words_hold_code_cells_and_cross_references(
        self, coverage: ModuleType
    ) -> None:
        """Code cells and Markdown cross-references are strict; prose is not."""
        notebook = _notebook(
            markdown="Use ProseName and [sv.RefName][supervision.RefName].",
            code="sv.CodeName()",
            output="OutputName",
        )
        names = {"ProseName", "CodeName", "RefName"}

        mentions = coverage.read_notebook(notebook)

        assert names & mentions.code_words == {"CodeName", "RefName"}

    def test_related_section_spans_later_cells(self, coverage: ModuleType) -> None:
        """Cells after a ``## Related`` cell do not count until a level-two heading."""
        notebook = _notebook_json(
            cells=[
                _cell("markdown", "## Related"),
                _cell("markdown", "- [sv.LinkName][supervision.LinkName]"),
                _cell("code", "# Not a heading\nsv.CodeName()"),
                _cell("markdown", "## Next\n\nUse AfterName."),
            ]
        )
        names = {"LinkName", "CodeName", "AfterName"}

        mentions = coverage.read_notebook(notebook)

        assert (names & mentions.words, names & mentions.code_words) == (
            {"AfterName"},
            set(),
        )

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("[]", id="not-an-object"),
            pytest.param('{"cells": {}}', id="cells-not-a-list"),
            pytest.param('{"cells": [{"source": 1}]}', id="source-not-text"),
            pytest.param('{"cells": [{"cell_type": "code"}]}', id="source-missing"),
        ],
    )
    def test_rejects_malformed_notebook(self, coverage: ModuleType, text: str) -> None:
        """A notebook without a readable cell list raises ``ValueError``."""
        with pytest.raises(ValueError, match="notebook"):
            coverage.read_notebook(text)


@pytest.mark.parametrize(
    ("file_name", "text"),
    [
        pytest.param("page.md", "---\ndescription: FrontName\n---\nBody\n", id="page"),
        pytest.param("cookbook.ipynb", _notebook("Body", "x = 1", ""), id="notebook"),
    ],
)
def test_read_source_ignores_byte_order_mark(
    coverage: ModuleType, tmp_path: Path, file_name: str, text: str
) -> None:
    """A leading UTF-8 byte order mark hides neither front matter nor notebook JSON."""
    path = tmp_path / file_name
    path.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

    mentions = coverage.read_source(path)

    assert {"FrontName", "Body"} & mentions.words == {"Body"}


class TestReadExportedNames:
    """Parsing of the package ``__all__`` without importing it."""

    def test_reads_literal_list_without_duplicates(
        self, coverage: ModuleType, tmp_path: Path
    ) -> None:
        """Names come back in ``__all__`` order, each once."""
        _write(tmp_path, "__init__.py", "import os\n__all__ = ['b', 'a', 'b']\n")

        names = coverage.read_exported_names(tmp_path / "__init__.py")

        assert names == ("b", "a")

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param("x = 1\n", id="missing"),
            pytest.param("__all__ = NAMES + ['a']\n", id="computed"),
            pytest.param("__all__ = ['a']\n__all__ += ['b']\n", id="extended"),
            pytest.param("__all__ = ['a']\n__all__.append('b')\n", id="appended"),
            pytest.param("__all__ = ['a']\n__all__.extend(['b'])\n", id="extend-call"),
            pytest.param("__all__ = ['a']\n__all__[0] = 'b'\n", id="item-assigned"),
            pytest.param("__all__ = ['a', 'b']\ndel __all__[0]\n", id="item-deleted"),
            pytest.param(
                "__all__ = ['a']\nif True:\n    __all__.append('b')\n",
                id="nested-append",
            ),
            pytest.param("__all__ = ['a']\nnames = __all__\n", id="aliased"),
            pytest.param("__all__ = ['a', 1]\n", id="not-strings"),
        ],
    )
    def test_rejects_all_it_cannot_read_exactly(
        self, coverage: ModuleType, tmp_path: Path, source: str
    ) -> None:
        """An ``__all__`` the parser cannot read exactly raises ``ValueError``."""
        _write(tmp_path, "__init__.py", source)

        with pytest.raises(ValueError, match="__all__"):
            coverage.read_exported_names(tmp_path / "__init__.py")


class TestReadAllowList:
    """Parsing of the allow-list file."""

    def test_reads_names_with_reasons(
        self, coverage: ModuleType, tmp_path: Path
    ) -> None:
        """Comments and blank lines are skipped; reasons may contain colons."""
        _write(tmp_path, "allow.txt", "# note\n\nbox_iou: API only: see reference\n")

        entries, problems = coverage.read_allow_list(tmp_path / "allow.txt")

        assert (entries, problems) == ({"box_iou": "API only: see reference"}, [])

    @pytest.mark.parametrize(
        ("text", "expected_entries"),
        [
            pytest.param("box_iou\n", {}, id="no-reason"),
            pytest.param("box_iou:   \n", {}, id="empty-reason"),
            pytest.param("box iou: reason\n", {}, id="not-a-name"),
            pytest.param(
                "box_iou: reason\nbox_iou: again\n",
                {"box_iou": "reason"},
                id="repeated",
            ),
        ],
    )
    def test_reports_invalid_line_once(
        self,
        coverage: ModuleType,
        tmp_path: Path,
        text: str,
        expected_entries: dict[str, str],
    ) -> None:
        """Each invalid line yields one problem and adds no entry."""
        _write(tmp_path, "allow.txt", text)

        entries, problems = coverage.read_allow_list(tmp_path / "allow.txt")

        assert (entries, len(problems)) == (expected_entries, 1)


class TestMain:
    """End-to-end runs on a small repository tree."""

    @pytest.fixture
    def repo(self, tmp_path: Path) -> Path:
        """Seed Learn pages, the hub, a notebook and an example; return the root."""
        _write(tmp_path, "docs/how_to/guide.md", PAGE_WITH_FOOTER)
        _write(tmp_path, "docs/how_to/index.md", "Hub lists HubName.\n")
        _write(
            tmp_path,
            "docs/notebooks/cookbook.ipynb",
            _notebook("About CookbookName.", "x = 1", "OutputName"),
        )
        _write(tmp_path, "examples/demo/main.py", "sv.ExampleName()\n")
        _write(tmp_path, "examples/.venv/lib.py", "HiddenName\n")
        return tmp_path

    def test_counts_figures_before_allow_list(
        self, coverage: ModuleType, repo: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Every figure but the after-allow-list count ignores the allow-list."""
        exported = [
            "BodyName",
            "CookbookName",
            "ExampleName",
            "FrontName",
            "FooterName",
            "HubName",
            "OutputName",
            "HiddenName",
        ]
        allow_list = _seed_repo(repo, exported, "HubName: API only\n")

        exit_code = coverage.main(
            ["--root", str(repo), "--allow-list", str(allow_list)]
        )

        figures = _figures(capsys.readouterr().out)
        assert exit_code == 0
        assert figures == {
            "Exported names": "8",
            "Not mentioned in any Learn page": "7",
            "Not mentioned in Learn, cookbooks or examples": "5",
            "Allow-list size": "1",
            "Not covered after the allow-list": "4",
            "Stricter figure (fenced code blocks, notebook code cells, .py files, "
            "[sv.X][...] references)": "8 not in any Learn page, "
            "7 not in Learn, cookbooks or examples",
        }

    def test_warns_once_with_uncovered_names(
        self, coverage: ModuleType, repo: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """One annotation lists every uncovered name that is not allow-listed."""
        allow_list = _seed_repo(
            repo,
            ["BodyName", "FooterName", "MissingName", "HubName"],
            "HubName: API only\n",
        )

        exit_code = coverage.main(
            ["--root", str(repo), "--allow-list", str(allow_list)]
        )

        warnings = _warnings(capsys.readouterr().out)
        assert exit_code == 0
        assert warnings == [
            "::warning title=Docs coverage::Exported names in no Learn page, cookbook "
            "or example and not on the allow-list (2): FooterName, MissingName"
        ]

    @pytest.mark.parametrize(
        ("broken_file", "text", "expected"),
        [
            pytest.param(
                "docs/notebooks/broken.ipynb",
                "{",
                "docs/notebooks/broken.ipynb was skipped",
                id="broken-notebook",
            ),
            pytest.param(
                "allow.txt",
                "NotExported: reason\n",
                "allow-list entry NotExported is not in supervision.__all__",
                id="stale-allow-list-entry",
            ),
            pytest.param(
                "src/supervision/__init__.py",
                "__all__ = make_names()\n",
                "docs coverage was not measured",
                id="computed-all",
            ),
            pytest.param(
                "src/supervision/__init__.py",
                "__all__ = ['\\ud800']\n",
                "allow-list (1): \\ud800",
                id="unencodable-name",
            ),
        ],
    )
    def test_warns_and_exits_zero_on_bad_input(
        self,
        coverage: ModuleType,
        repo: Path,
        capsys: pytest.CaptureFixture[str],
        broken_file: str,
        text: str,
        expected: str,
    ) -> None:
        """Bad input becomes a warning annotation, never a failing exit code."""
        allow_list = _seed_repo(repo, ["BodyName"])
        _write(repo, broken_file, text)

        exit_code = coverage.main(
            ["--root", str(repo), "--allow-list", str(allow_list)]
        )

        warnings = _warnings(capsys.readouterr().out)
        assert exit_code == 0
        assert any(expected in warning for warning in warnings)

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            pytest.param(["--root"], [NOT_MEASURED_ARGUMENTS], id="missing-value"),
            pytest.param(["--unknown"], [NOT_MEASURED_ARGUMENTS], id="unknown-option"),
            pytest.param(["--help"], [], id="help"),
        ],
    )
    def test_exits_zero_on_invalid_arguments(
        self,
        coverage: ModuleType,
        capsys: pytest.CaptureFixture[str],
        argv: list[str],
        expected: list[str],
    ) -> None:
        """A usage error becomes a warning; help prints no warning; both exit 0."""
        exit_code = coverage.main(argv)

        assert (exit_code, _warnings(capsys.readouterr().out)) == (0, expected)

    def test_reports_unexpected_error_as_warning(
        self,
        coverage: ModuleType,
        repo: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A crash inside the measurement still exits 0, with one warning."""

        def fail(root: Path, allow_list_file: Path) -> list[str]:
            """Stand in for a measurement that fails in an unforeseen way."""
            raise RuntimeError("boom")

        monkeypatch.setattr(coverage, "run", fail)

        exit_code = coverage.main(["--root", str(repo)])

        assert (exit_code, _warnings(capsys.readouterr().out)) == (
            0,
            [
                "::warning title=Docs coverage::docs coverage was not measured: "
                "RuntimeError('boom')"
            ],
        )
