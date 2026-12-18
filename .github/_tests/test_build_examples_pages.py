"""Check the example pages against temporary inputs and the site's MkDocs hooks."""

from __future__ import annotations

import os
import posixpath
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from urllib.parse import quote, urlsplit

import markdown  # type: ignore[import-untyped, unused-ignore]
import pytest
from mkdocs.config import load_config
from mkdocs.structure.files import Files

_VIDEO = "https://github.com/org/repo/assets/12/12345678-1234-1234-1234-123456789abc"
_GIT = shutil.which("git") or "git"
_README = Path("examples/alpha/README.md")
_HIDE_NAVIGATION = "---\nhide:\n  - navigation\n---\n\n"
_REPO_GIT = "https://github.com/roboflow/supervision.git"
_CLONE_DEVELOP = f"git clone --depth 1 -b develop {_REPO_GIT}"
_FENCE = re.compile(r"( *)(`{3,}|~{3,})(.*)")


@pytest.fixture
def generator(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """Load the generator independently of the MkDocs plugin collection."""
    return load_script("build_examples_pages")


@pytest.fixture
def site_markdown(repo_root: Path) -> markdown.Markdown:
    """Build a renderer with the site's Markdown extensions and their settings."""
    config = load_config(str(repo_root / "mkdocs.yml"))
    return markdown.Markdown(
        extensions=config["markdown_extensions"],
        extension_configs=config["mdx_configs"],
    )


@pytest.fixture
def readmes(repo_root: Path) -> list[Path]:
    """Collect expected sources independently from all tracked examples files."""
    result = subprocess.check_output(
        [_GIT, "ls-files", "-z", "--", "examples"], cwd=repo_root, timeout=30
    )
    paths = [Path(name) for name in result.decode().split("\0") if name]
    return [
        path
        for path in paths
        # Only direct, visible example folders contribute a card.
        if (
            # Ignore the hand-written index and deeper documentation.
            len(path.parts) == 3
            # Scripts and data files have no page of their own.
            and path.name == "README.md"
            # Authors can opt out with either prefix.
            and not path.parent.name.startswith((".", "_"))
        )
    ]


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Build a throwaway repository with two tracked examples."""
    # A hook or CI runner can export these and redirect Git to the real repository.
    for variable in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    files = {
        "examples/alpha/README.md": "# Demo\n\nRun the demo.\n",
        "examples/alpha/docs/README.md": "# Nested\n\nNot an example.\n",
        "examples/zone/README.md": "# Demo\n\nRun the demo.\n",
        "examples/zone/.gitignore": "*.pt\n",
        "examples/zone/data/zone.json": "{}\n",
        "examples/zone/setup.sh": "true\n",
        "examples/zone/preview.svg": "<svg/>\n",
        "examples/zone/utils/__init__.py": "\n",
        "examples/zone/utils/general.py": "\n",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    subprocess.run([_GIT, "init", "-q"], cwd=tmp_path, check=True, timeout=30)
    subprocess.run([_GIT, "add", "-A"], cwd=tmp_path, check=True, timeout=30)
    return tmp_path


class TestTransform:
    def test_preserves_relative_code_indent_inside_nested_list(
        self, generator: ModuleType
    ) -> None:
        """Only the opening fence's indentation is added to each code line."""
        source = (
            "- outer\n  - inner\n\n    ```python\n    if ready:\n        run()\n"
            f"    {_VIDEO}\n    ```\n  - next\n"
        )

        page = generator.transform(source)

        assert page == (
            "- outer\n    - inner\n\n        ```python\n        if ready:\n"
            f"            run()\n        {_VIDEO}\n        ```\n    - next\n"
        )

    def test_doubles_tilde_fence_indent_like_backtick_fence(
        self, generator: ModuleType
    ) -> None:
        """A tilde fence inside a list item moves with the item's content."""
        source = "- item\n\n  ~~~sh\n  run\n  ~~~\n"

        page = generator.transform(source)

        assert page == "- item\n\n    ~~~sh\n    run\n    ~~~\n"

    def test_pairs_fences_by_character_and_length(self, generator: ModuleType) -> None:
        """Fence-like lines inside a longer or another kind of fence stay code."""
        source = (
            "- item\n\n  ~~~md\n    ```\n  ~~~\n\n"
            "  ````md\n    ```py\n    ```\n  ````\n"
            "\n  ```x``` is inline code\n    - nested\n"
        )

        page = generator.transform(source)

        assert page == (
            "- item\n\n    ~~~md\n      ```\n    ~~~\n\n"
            "    ````md\n      ```py\n      ```\n    ````\n"
            "\n    ```x``` is inline code\n        - nested\n"
        )
        # The real-README check relies on this pairing of the rendered fences.
        assert _fences(page) == [
            ("    ", "~~~md"),
            ("    ", "~~~"),
            ("    ", "````md"),
            ("    ", "````"),
        ]

    def test_aligns_closing_fence_with_opener(self, generator: ModuleType) -> None:
        """A less indented closer still belongs to the same list item."""
        source = "- item\n\n  ```sh\n  run\n ```\n"

        page = generator.transform(source)

        assert page == "- item\n\n    ```sh\n    run\n    ```\n"

    @pytest.mark.parametrize(
        "video",
        [
            pytest.param(_VIDEO, id="repository-asset"),
            pytest.param(
                _VIDEO.replace("org/repo/assets/12", "user-attachments/assets"),
                id="user-attachment",
            ),
        ],
    )
    def test_embeds_only_standalone_video_with_fallback(
        self, generator: ModuleType, video: str
    ) -> None:
        """Preserve inline URLs, alert markers and deep headings verbatim."""
        unchanged = f"#### Watch\n> [!IMPORTANT] See {video}\n"

        page = generator.transform(f"{unchanged}\n{video}\n")

        assert page == (
            f"{unchanged}\n"
            '<video controls preload="metadata" playsinline '
            f'style="width:100%;aspect-ratio:16/9" src="{video}"></video>\n'
            f"[video]({video})\n"
        )


class TestDiscovery:
    def test_only_tracked_folders_from_subdirectory(
        self,
        generator: ModuleType,
        checkout: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A build started below the root excludes drafts and nested READMEs."""
        draft = checkout / "examples" / "local_draft"
        draft.mkdir()
        (draft / "README.md").write_text("# Draft\n\nLocal.\n", encoding="utf-8")
        monkeypatch.chdir(draft)

        examples = generator.discover(checkout)

        assert [example.name for example in examples] == ["alpha", "zone"]

    def test_lists_nested_readme_among_files(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """Only the top README becomes the page, so a deeper one stays linked."""
        examples = generator.discover(checkout)

        assert examples[0].files == ("docs/README.md",)

    def test_flags_preview_without_listing_it(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """A tracked preview.svg is kept for the index card, not linked as a file."""
        examples = generator.discover(checkout)

        assert [(example.name, example.preview) for example in examples] == [
            ("alpha", False),
            ("zone", True),
        ]
        assert "preview.svg" not in examples[1].files

    def test_ignores_untracked_preview(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """A local, untracked preview.svg must not change what the site publishes."""
        (checkout / "examples/alpha/preview.svg").write_text("<svg/>", encoding="utf-8")

        examples = generator.discover(checkout)

        assert [(example.name, example.preview) for example in examples] == [
            ("alpha", False),
            ("zone", True),
        ]

    def test_skips_hidden_and_nested_readmes(self, generator: ModuleType) -> None:
        """A nested document or an opted-out example never gets a page."""
        paths = [
            Path("examples/foo/docs/README.md"),
            Path("examples/_private/README.md"),
            Path("examples/.hidden/README.md"),
        ]

        sources = generator.example_paths(paths)

        assert sources == []

    @pytest.mark.parametrize("name", ["index", "README"])
    def test_rejects_reserved_name(self, generator: ModuleType, name: str) -> None:
        """An example cannot replace the index page MkDocs builds for the folder."""
        path = Path(f"examples/{name}/README.md")

        with pytest.raises(ValueError, match=f"examples/{name}"):
            generator.example_paths([path])

    @pytest.mark.parametrize("reserved", ["examples", "examples.md"])
    def test_rejects_docs_collision(
        self, generator: ModuleType, checkout: Path, reserved: str
    ) -> None:
        """An authored docs page or directory must not overlap virtual pages."""
        target = checkout / "docs" / reserved
        target.parent.mkdir(parents=True)
        if target.suffix:
            target.touch()
        else:
            target.mkdir()

        with pytest.raises(ValueError, match=f"docs/{reserved}"):
            generator.discover(checkout)

    def test_names_missing_tracked_readme(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """A missing file must not silently drop a tracked example."""
        (checkout / _README).unlink()

        with pytest.raises(ValueError, match=re.escape(_README.as_posix())):
            generator.discover(checkout)

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("```sh\n# comment\n```\n\nText.", id="fenced-title"),
            pytest.param("<!--\n# Draft\n-->\n\nText.", id="commented-title"),
            pytest.param(
                "Intro <!--\n# Draft\n-->\n\nText.", id="comment-opened-after-prose"
            ),
            pytest.param(
                "<!-- first --> <!--\n# Draft\n-->\n\nText.", id="comment-reopened"
            ),
            pytest.param("# Title\n\n- install\n  the package", id="only-wrapped-list"),
            pytest.param("# Title\n\n<!-- note -->\n", id="only-html-comment"),
            pytest.param(
                "# Title\n\n## Setup\n\n- item\n\n> note\n\n```\nrun\n```",
                id="no-prose",
            ),
        ],
    )
    def test_names_invalid_readme(
        self, generator: ModuleType, checkout: Path, content: str
    ) -> None:
        """An unusable indexed source fails the build with its path."""
        (checkout / _README).write_text(content, encoding="utf-8")

        with pytest.raises(ValueError, match=re.escape(_README.as_posix())):
            generator.discover(checkout)

    @pytest.mark.parametrize(
        "intro",
        [
            pytest.param("[![A](a.svg)](one) [![B](b.svg)](two)", id="badges"),
            pytest.param("![Preview](preview.png)", id="image"),
            pytest.param(_VIDEO, id="video"),
            pytest.param("1. install\n\n> note\n\n## Hello", id="other-blocks"),
            pytest.param("- install\n  the package", id="wrapped-list"),
            pytest.param("<!-- note -->", id="html-comment"),
            pytest.param("<!--\nnote\n-->", id="multiline-html-comment"),
        ],
    )
    def test_selects_first_full_prose_paragraph(
        self, generator: ModuleType, checkout: Path, intro: str
    ) -> None:
        """Skip code, comments and non-prose, preserving the entire introduction."""
        source = (
            "```sh\n# comment\n```\n\n```py``` is inline code.\n\n"
            f"<!--\n# Draft\n-->\n\n# lowercase\n\n{intro}\n\n"
            "Use [this](https://one) and [that](https://two).\n"
            "Keep this sentence too.\n\nNext paragraph."
        )
        (checkout / _README).write_text(source, encoding="utf-8")

        example = generator.discover(checkout)[0]

        assert example.title == "lowercase"
        # The page header goes after this line, so it must be the visible title.
        assert example.readme.splitlines()[example.heading_line] == "# lowercase"
        assert example.summary == "Use this and that. Keep this sentence too."

    @pytest.mark.parametrize(
        "image",
        [
            pytest.param("![Preview](preview.png)", id="image"),
            pytest.param("[![A](a.svg)](one)", id="linked-badge"),
        ],
    )
    def test_keeps_paragraph_around_image_line(
        self, generator: ModuleType, checkout: Path, image: str
    ) -> None:
        """An image on its own line does not end the paragraph around it."""
        source = f"# Demo\n\nUse the tool\n{image}\non your video.\n\nMore.\n"
        (checkout / _README).write_text(source, encoding="utf-8")

        example = generator.discover(checkout)[0]

        assert example.summary == "Use the tool on your video."


@pytest.mark.parametrize(
    ("variables", "expected"),
    [
        pytest.param(
            {"DOCS_SOURCE_REF": "custom", "GITHUB_SHA": "abc"},
            "custom",
            id="local-override",
        ),
        pytest.param({"GITHUB_SHA": "abc"}, "abc", id="built-commit"),
        pytest.param({}, "develop", id="default-branch"),
    ],
)
def test_source_ref_precedence(
    generator: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    variables: dict[str, str],
    expected: str,
) -> None:
    """Published builds use the commit even when Mike publishes under latest."""
    # CI always sets GITHUB_SHA, so clear both before setting the case's own.
    monkeypatch.delenv("DOCS_SOURCE_REF", raising=False)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.setenv("MIKE_DOCS_VERSION", "latest")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)

    ref = generator.source_ref()

    assert ref == expected


def _edit_url(base: str, edit_uri: str | None) -> str | None:
    """Resolve dot segments in the MkDocs pencil URL as a browser would."""
    if edit_uri is None:
        return None
    url = urlsplit(base + edit_uri)
    return url._replace(path=posixpath.normpath(url.path)).geturl()


def _fences(text: str) -> list[tuple[str, str]]:
    """Pair fence openers and closers as Markdown does, keeping each line's indent."""
    found = []
    opener = ""
    for line in text.splitlines():
        match = _FENCE.fullmatch(line)
        if not match:
            continue
        indent, marker, info = match.groups()
        if not opener:
            # A backtick in a backtick fence's info string makes the line inline code.
            if marker[0] == "`" and "`" in info:
                continue
            opener = marker
        # Only a bare run of the opener's character, at least as long, closes it.
        elif marker[0] == opener[0] and len(marker) >= len(opener) and not info.strip():
            opener = ""
        else:
            continue
        found.append((indent, marker + info))
    return found


def _doubled_fences(source: str) -> list[str]:
    """Expect each fence at twice its opener's indent, the closer aligned to it."""
    expected = []
    opener_indent = ""
    for position, (indent, fence) in enumerate(_fences(source)):
        # Openers and closers alternate, so even positions hold the openers.
        if position % 2 == 0:
            opener_indent = indent
        expected.append(opener_indent * 2 + fence)
    return expected


def _rendered_text(renderer: markdown.Markdown, source: str, tag: str) -> list[str]:
    """Render Markdown as the site does and return the visible text of each ``tag``."""
    html = renderer.reset().convert(source)
    bodies = re.findall(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}>", html, re.DOTALL)
    return [" ".join(re.sub(r"<[^>]+>", "", body).split()) for body in bodies]


class TestPages:
    def test_exact_source_and_visible_file_links(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """The header after the H1 links tracked files and data at the same ref."""
        folder = checkout / "examples/zone"
        (folder / "local.pt").touch()
        example = next(
            item for item in generator.discover(checkout) if item.name == folder.name
        )
        repo = "https://github.com/roboflow/supervision"

        page = generator.render_page(example, "abc123")

        tree = f"{repo}/tree/abc123/examples/{folder.name}"
        assert page.startswith(_HIDE_NAVIGATION + "# Demo\n\n")
        assert f"[View source on GitHub]({tree})" in page
        assert "`abc123`" in page
        data = f"{repo}/blob/abc123/examples/{folder.name}/data/zone.json"
        assert f"[`zone.json`]({data})" in page
        assert (
            f"[`setup.sh`]({repo}/blob/abc123/examples/{folder.name}/setup.sh)" in page
        )
        assert "README.md" not in page
        assert ".gitignore" not in page
        assert "local.pt" not in page
        assert page.endswith("Run the demo.\n")

    def test_header_follows_comment_opened_on_h1_line(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """A comment the H1 line opens closes before the source button appears."""
        (checkout / _README).write_text(
            "# Demo <!-- note\nmore -->\n\nRun the demo.\n", encoding="utf-8"
        )
        example = next(
            item
            for item in generator.discover(checkout)
            if item.name == _README.parent.name
        )

        page = generator.render_page(example, "abc123")

        assert page.index("more -->") < page.index("[View source on GitHub]")

    def test_files_form_a_tree_without_preview(
        self, generator: ModuleType, checkout: Path
    ) -> None:
        """Files are a nested list sorted by name, and the page holds no image."""
        example = next(
            item for item in generator.discover(checkout) if item.name == "zone"
        )
        blob = "https://github.com/roboflow/supervision/blob/abc123/examples/zone"
        tree = [
            "- `data/`",
            f"    - [`zone.json`]({blob}/data/zone.json)",
            f"- [`setup.sh`]({blob}/setup.sh)",
            "- `utils/`",
            f"    - [`__init__.py`]({blob}/utils/__init__.py)",
            f"    - [`general.py`]({blob}/utils/general.py)",
        ]

        page = generator.render_page(example, "abc123")

        assert "**Files**\n\n" + "\n".join(tree) + "\n\n" in page
        assert "![" not in page
        assert "zone.svg" not in page

    @pytest.mark.parametrize(
        ("ref", "commands"),
        [
            pytest.param("develop", [_CLONE_DEVELOP], id="develop-unchanged"),
            pytest.param(
                "abc123",
                [
                    "git init supervision",
                    f"git -C supervision fetch --depth 1 {_REPO_GIT} abc123",
                    "git -C supervision checkout FETCH_HEAD",
                ],
                id="commit-fetched",
            ),
        ],
    )
    def test_clone_fetches_linked_ref(
        self, generator: ModuleType, ref: str, commands: list[str]
    ) -> None:
        """Install steps fetch the linked ref; clones of other repositories stay."""
        other = "git clone -b develop https://github.com/roboflow/rf-detr.git"
        readme = (
            f"# Demo\n\n- install\n\n  ```bash\n  {_CLONE_DEVELOP}\n  {other}\n  ```\n"
        )
        example = generator.Example("demo", "Demo", "Run it.", readme, 0, ())

        page = generator.render_page(example, ref)

        steps = "".join(f"    {command}\n" for command in [*commands, other])
        assert page.endswith(f"- install\n\n    ```bash\n{steps}    ```\n")

    @pytest.mark.parametrize(
        ("name", "stem"),
        [
            pytest.param("demo", "demo", id="plain"),
            pytest.param("demo#1", "demo%231", id="reserved-character"),
        ],
    )
    def test_index_hides_navigation_and_links_preview(
        self, generator: ModuleType, name: str, stem: str
    ) -> None:
        """A card shows the preview as a link, then the title, above its rule."""
        example = generator.Example(name, "Demo", "Run it.", "# Demo\n", 0, (), True)

        index = generator.render_index([example])

        assert index.startswith(_HIDE_NAVIGATION + "# Examples\n")
        assert (
            f"-   [![Demo preview]({stem}.svg)]({stem}.md)\n\n    [**Demo**]({stem}.md)"
            in index
        )

    @pytest.mark.parametrize(
        ("summary", "expected"),
        [
            pytest.param(
                "Count cars. Then report.", "Count cars.", id="first-sentence"
            ),
            pytest.param(
                "Use e.g. a camera and more. Next.",
                "Use e.g. a camera and more.",
                id="abbreviation",
            ),
            pytest.param(
                "Run `echo Hello. World` now. Then stop.",
                "Run `echo Hello. World` now.",
                id="period-in-code-span",
            ),
            pytest.param(
                "Run ``echo Hello. World`` now. Then stop.",
                "Run ``echo Hello. World`` now.",
                id="period-in-double-backtick-span",
            ),
            pytest.param(
                "Run ``a ` b. C`` now. Then stop.",
                "Run ``a ` b. C`` now.",
                id="backtick-inside-double-backtick-span",
            ),
            pytest.param("word " * 50, " ".join(["word"] * 32) + "…", id="cut-at-word"),
            pytest.param(
                "Intro text " * 12 + "`some very long code span that keeps going`",
                ("Intro text " * 12).rstrip() + "…",
                id="open-code-span",
            ),
            pytest.param(
                "Intro text " * 12 + "``some very long code span that keeps going``",
                ("Intro text " * 12).rstrip() + "…",
                id="open-double-backtick-span",
            ),
        ],
    )
    def test_card_summary_is_brief(
        self, generator: ModuleType, summary: str, expected: str
    ) -> None:
        """A card keeps one sentence, cut at a word and never inside a code span."""
        example = generator.Example("demo", "Demo", summary, "# Demo\n", 0, ())

        index = generator.render_index([example])

        assert f"---\n\n    {expected}\n\n" in index

    def test_cards_have_rule_and_only_relative_title_link(
        self,
        generator: ModuleType,
        repo_root: Path,
        site_markdown: markdown.Markdown,
    ) -> None:
        """Render real summaries through the site's Markdown extension pipeline."""
        examples = generator.discover(repo_root)

        html = site_markdown.convert(generator.render_index(examples))

        assert '<div class="grid cards">' in html
        cards = re.findall(r"<li>(.*?)</li>", html, re.DOTALL)
        assert cards
        assert [card.count("<hr />") for card in cards] == [1] * len(examples)
        for card, example in zip(cards, examples, strict=True):
            page = f"{quote(example.name)}.md"
            link = f'<a href="{page}">'
            # The title always links to its page; a preview adds a second, same link.
            assert f"{link}<strong>{example.title}</strong></a>" in card
            assert card.count(link) == 1 + example.preview
            assert (f"{link}<img" in card) == example.preview
            assert set(re.findall(r'<a href="([^"]+)"', card)) == {page}

    def test_real_readmes_keep_titles_summaries_and_indented_fences(
        self,
        generator: ModuleType,
        repo_root: Path,
        readmes: list[Path],
        site_markdown: markdown.Markdown,
    ) -> None:
        """Each source keeps its visible H1, a whole paragraph and fence indents."""
        sources = {
            path.parent.name: (repo_root / path).read_text(encoding="utf-8")
            for path in readmes
        }

        examples = generator.discover(repo_root)
        pages = {
            example.name: generator.render_page(example, "abc123")
            for example in examples
        }

        assert sorted(pages) == sorted(sources)
        for example in examples:
            source, page = sources[example.name], pages[example.name]
            # Rendering is the oracle: it hides code and comments as readers see them.
            title = _rendered_text(site_markdown, f"# {example.title}", "h1")
            assert title == _rendered_text(site_markdown, source, "h1")[:1]
            summary = _rendered_text(site_markdown, example.summary, "p")
            assert summary[0] in _rendered_text(site_markdown, source, "p")
            fences = ["".join(fence) for fence in _fences(page)]
            assert fences == _doubled_fences(source)
            assert f"-b develop {_REPO_GIT}" not in page

    def test_hook_generates_expected_pages_and_edit_links(
        self, repo_root: Path, readmes: list[Path]
    ) -> None:
        """MkDocs dispatch must produce a page and a working pencil per source."""
        config = load_config(str(repo_root / "mkdocs.yml"))
        base = "https://github.com/roboflow/supervision/edit/develop/"
        expected = {
            f"examples/{p.parent.name}.md": base + quote(p.as_posix()) for p in readmes
        }
        # Each folder with a tracked preview publishes it beside its page.
        tracked = subprocess.check_output(
            [_GIT, "ls-files", "-z", "--", "examples"], cwd=repo_root, timeout=30
        ).decode()
        previews = {
            f"examples/{p.parent.name}.svg": None
            for p in readmes
            if f"{p.parent.as_posix()}/preview.svg" in tracked.split("\0")
        }

        files = config.plugins.run_event("files", Files([]), config=config)

        assert expected
        assert all((repo_root / path).is_file() for path in readmes)
        assert {
            file.src_uri: _edit_url(config["edit_uri"], file.edit_uri) for file in files
        } == {"examples/index.md": None, **expected, **previews}


def test_edit_link_encodes_reserved_characters(
    generator: ModuleType, checkout: Path
) -> None:
    """A folder name with a fragment character must stay inside the edit path."""
    folder = checkout / "examples/demo#1"
    folder.mkdir()
    (folder / "README.md").write_text("# Demo\n\nRun it.\n", encoding="utf-8")
    subprocess.run([_GIT, "add", "examples"], cwd=checkout, check=True, timeout=30)
    config = SimpleNamespace(
        config_file_path=str(checkout / "mkdocs.yml"),
        site_dir=str(checkout / "site"),
        use_directory_urls=True,
        plugins=SimpleNamespace(_current_plugin=None),
    )

    files = generator.on_files(Files([]), config)

    page = next(file for file in files if file.src_uri == "examples/demo#1.md")
    assert page.edit_uri == "../examples/demo%231/README.md"
