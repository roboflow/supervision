"""Generate the Examples tab from the runnable examples in this checkout.

Purpose:
    Keep the site index, source links and individual pages in sync with the
    example READMEs without requiring authors to maintain a second set of pages.
Scope:
    Read tracked sources under ``examples/`` relative to the MkDocs configuration.
    Adapt GitHub list indentation and standalone video links for Python-Markdown.
    Point README clones of ``develop`` at the ref each page links.
Usage:
    MkDocs dispatches ``on_files`` on build and serve. Set ``DOCS_SOURCE_REF`` to
    override the build's ``GITHUB_SHA`` or the local default, ``develop``.
Outputs:
    Virtual Markdown files, and each example's tracked ``preview.svg`` as a page
    asset. The checkout and the Git index stay unchanged.
Failure:
    Git errors, collisions, missing sources and incomplete introductions stop the
    build so a broken index cannot silently replace the published examples.
Used by:
    The hook in ``mkdocs.yml`` and offline tests in ``.github/_tests/``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

if TYPE_CHECKING:
    from mkdocs.config.defaults import MkDocsConfig  # type: ignore[import-not-found, unused-ignore]
    from mkdocs.structure.files import Files  # type: ignore[import-not-found, unused-ignore]

_REPO = "https://github.com/roboflow/supervision"
_VIDEO = re.compile(
    r"https://github\.com/(?:[\w.-]+/)+assets/(?:\d+/)?"
    r"[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}"
)
_LINK = re.compile(r"\[([^\[\]]*)\]\((?:[^()]|\([^()]*\))*\)")
_LIST_OR_QUOTE = re.compile(r"(?:>|(?:[-*+]|\d+[.)])\s)")
_NON_PROSE = re.compile(r"(?:#{1,6}(?:\s|$)|[-_*]{3,}$|https?://\S+$)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# A code span opens and closes on backtick runs of the same length.
_CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)")
# A backtick fence's info string cannot hold a backtick; such a line is inline code.
_FENCE_OPENER = re.compile(r"`{3,}(?=[^`]*$)|~{3,}")
_CLONE = re.compile(
    r"(?P<indent>[ \t]*)git clone"
    # The README checks out the development branch ...
    r"(?=.*\s(?:-b|--branch)[ =]develop\s)"
    # ... of this repository, into the default folder its next command enters.
    rf".*\s{re.escape(_REPO)}(?:\.git)?[ \t]*"
)
# An example folder may hold this tracked image, shown on its index card.
_PREVIEW = "preview.svg"
# Examples are one flat page set, so the site's left navigation adds nothing.
_FRONT_MATTER = "---\nhide:\n  - navigation\n---\n\n"
_BRIEF_LIMIT = 160


@dataclass(frozen=True)
class Example:
    """Keep the original README and its card metadata together with tracked files.

    Attributes:
        name: Folder name under ``examples/``, also the page name.
        title: Text of the first H1 outside code fences and HTML comments.
        summary: First prose paragraph after the title, as plain text.
        readme: README source, unchanged.
        heading_line: Zero-based index of the H1 line in ``readme``.
        files: Tracked files to link, relative to the example folder, without
            the preview image.
        preview: Whether the folder tracks a ``preview.svg`` illustration.

    Example:
        ```pycon
        >>> readme = "# Demo\\n\\nRun it.\\n"
        >>> example = Example("demo", "Demo", "Run it.", readme, 0, ("run.py",))
        >>> example.readme.splitlines()[example.heading_line]
        '# Demo'

        ```
    """

    name: str
    title: str
    summary: str
    readme: str
    heading_line: int
    files: tuple[str, ...]
    preview: bool = False


@dataclass(frozen=True)
class _Line:
    """Describe the extra indentation and Markdown context of one source line."""

    text: str
    padding: int
    fenced: bool
    visible: str
    commented: bool = False
    comment_open: bool = False


def _uncommented(line: str, comment: bool) -> tuple[str, bool]:
    """Cut HTML comments out of one line, carrying an open comment across lines.

    Delimiters count in order and anywhere outside inline code, so text before and
    after a comment stays visible and an opener after prose hides later lines.

    Args:
        line: Source line outside any code fence.
        comment: Whether a comment opened on an earlier line is still open.

    Returns:
        The visible text of the line, and whether a comment is open after it.

    Example:
        ```pycon
        >>> _uncommented("Hi <!-- a --> there <!--", False)
        ('Hi  there ', True)
        >>> _uncommented("hidden --> shown", True)
        (' shown', False)
        >>> _uncommented("`<!--` stays", False)
        ('`<!--` stays', False)

        ```
    """
    spans = [match.span() for match in _CODE_SPAN.finditer(line)]
    visible: list[str] = []
    position = 0
    while True:
        if comment:
            end = line.find("-->", position)
            if end < 0:
                return "".join(visible), True
            position, comment = end + len("-->"), False
            continue
        start = line.find("<!--", position)
        # An opener inside an inline code span is literal text.
        while start >= 0 and any(a < start < b for a, b in spans):
            start = line.find("<!--", start + 1)
        if start < 0:
            visible.append(line[position:])
            return "".join(visible), False
        visible.append(line[position:start])
        position, comment = start + len("<!--"), True


def _lines(readme: str) -> Iterator[_Line]:
    """Share fence and comment boundaries between title, summary and re-indentation.

    Example:
        ```pycon
        >>> [(line.padding, line.fenced) for line in _lines("  ~~~\\n  x\\n  ~~~\\n")]
        [(2, True), (2, True), (2, True)]
        >>> [line.commented for line in _lines("<!--\\n# Draft\\n-->\\n# Title\\n")]
        [True, True, True, False]
        >>> source = "Text <!--\\n# Draft\\n-->\\n# Title\\n"
        >>> [line.commented for line in _lines(source)]
        [False, True, True, False]

        ```
    """
    fence = ""
    padding = 0
    comment = False
    for line in readme.splitlines(keepends=True):
        content = line.lstrip(" ")
        if fence:
            # A shorter run of backticks inside a longer fence is literal code.
            if content.startswith(fence) and not content.rstrip().strip(fence[0]):
                # Align closers with their opener before shifting the block.
                line = " " * padding + content
                fence = ""
            yield _Line(line, padding, True, line)
            continue

        padding = len(line) - len(content)
        opener = None if comment else _FENCE_OPENER.match(content)
        if opener:
            fence = opener.group()
            yield _Line(line, padding, True, line)
            continue
        # An HTML comment hides everything up to its closing marker, headings included.
        visible, now_open = _uncommented(line, comment)
        hidden = (comment or now_open or visible != line) and not visible.strip()
        comment = now_open
        yield _Line(line, padding, False, visible, hidden, comment_open=now_open)


def _heading_end(readme: str, heading_line: int) -> int:
    """Return the index of the line after the H1, past a comment the H1 line opens.

    Example:
        ```pycon
        >>> _heading_end("# Demo\\n\\nRun it.\\n", 0)
        1
        >>> _heading_end("# Demo <!-- note\\nmore -->\\n\\nRun it.\\n", 0)
        2

        ```
    """
    for number, line in enumerate(_lines(readme)):
        # A header placed inside an open comment would never render.
        if number >= heading_line and not line.comment_open:
            return number + 1
    return len(readme.splitlines())


def transform(readme: str) -> str:
    """Adapt GitHub list indentation and video links for the docs renderer.

    Args:
        readme: Markdown source, including its original line endings.

    Returns:
        Markdown with doubled list indentation and a fallback for each video.

    Example:
        ```pycon
        >>> transform("  - nested")
        '    - nested'

        ```
    """
    output = []
    for line in _lines(readme):
        indent = " " * line.padding
        url = line.text.strip()
        if not line.fenced and _VIDEO.fullmatch(url):
            ending = line.text[len(line.text.rstrip("\r\n")) :]
            output.append(
                f'{indent * 2}<video controls preload="metadata" playsinline '
                f'style="width:100%;aspect-ratio:16/9" src="{url}"></video>\n'
                f"{indent * 2}[video]({url}){ending}"
            )
        else:
            output.append(indent + line.text)
    return "".join(output)


def _summary(lines: Iterable[_Line], path: Path) -> str:
    """Read the first complete prose paragraph, stripping images and link targets.

    Example:
        ```pycon
        >>> source = "# T\\n\\n<!-- note -->\\n\\nRun [it](x).\\n"
        >>> _summary(_lines(source), Path("README.md"))
        'Run it.'

        ```
    """
    paragraph: list[str] = []
    continuation = False
    for line in lines:
        # An HTML comment is invisible, so it is neither prose nor a paragraph break.
        if line.commented:
            continue
        text = line.visible.strip()
        # Wrapped list and quote paragraphs can continue without another marker.
        if not text or line.fenced or text.startswith("#"):
            continuation = False
        elif _LIST_OR_QUOTE.match(text):
            continuation = True
        if line.fenced or continuation or _NON_PROSE.match(text):
            text = ""
        # A blank or non-prose line ends the paragraph once it has started.
        if not text:
            if paragraph:
                break
            continue
        # Remove images first so linked badges reduce to empty links.
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        text = _LINK.sub(r"\1", text).strip()
        # A line holding only images adds no words and keeps the paragraph open.
        if text:
            paragraph.append(text)

    if not paragraph:
        raise ValueError(f"{path.as_posix()} has no prose paragraph after the H1")
    return " ".join(paragraph)


def _brief(summary: str) -> str:
    """Shorten a card summary to its first sentence, cut at a word under the limit.

    Example:
        ```pycon
        >>> _brief("Run `a. B` now. Then stop.")
        'Run `a. B` now.'

        ```
    """
    spans = [match.span() for match in _CODE_SPAN.finditer(summary)]
    text = summary
    for boundary in _SENTENCE_END.finditer(summary):
        # A period inside a code span does not end the sentence.
        if not any(start < boundary.start() < end for start, end in spans):
            text = summary[: boundary.start()]
            break
    if len(text) <= _BRIEF_LIMIT:
        return text
    text = text[:_BRIEF_LIMIT].rsplit(" ", 1)[0].rstrip(",;:")
    # Every cut is a prefix of the summary, so its length is its position in the spans.
    for start, end in spans:
        # A cut inside a code span would leave an open backtick run and break the card.
        if start < len(text) < end:
            text = text[:start].rstrip()
            break
    return text + "…"


def _tracked(root: Path, pathspec: str) -> list[Path]:
    """Read NUL-delimited paths relative to the config, even in a subdirectory.

    Example:
        ```python
        # The root must be a Git checkout.
        readmes = _tracked(Path("."), ":(glob)examples/*/README.md")
        ```
    """
    git = shutil.which("git") or "git"
    result = subprocess.run(  # noqa: S603 - fixed Git subcommand, no shell.
        [git, "ls-files", "-z", "--", pathspec],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    return [Path(name) for name in result.stdout.decode().split("\0") if name]


def example_paths(paths: Iterable[Path]) -> list[Path]:
    """Keep direct, visible example READMEs and reserve the index page name.

    Args:
        paths: README paths relative to the repository root.

    Returns:
        Paths shaped ``examples/<name>/README.md``, without folders that start
        with ``.`` or ``_``.

    Raises:
        ValueError: A folder is named ``index`` or ``README``, which MkDocs maps
            to the generated index page.

    Example:
        ```pycon
        >>> paths = [Path("examples/demo/README.md"), Path("examples/_wip/README.md")]
        >>> [path.as_posix() for path in example_paths(paths)]
        ['examples/demo/README.md']

        ```
    """
    sources = []
    for path in paths:
        name = path.parent.name
        if len(path.parts) != 3 or name.startswith((".", "_")):
            continue
        if name in {"index", "README"}:
            raise ValueError(f"{path.as_posix()} conflicts with examples/index.md")
        sources.append(path)
    return sources


def _files(root: Path, folder: Path) -> tuple[str, ...]:
    """List visible tracked files relative to the example for display on GitHub.

    Example:
        ```python
        # The root must be a Git checkout.
        names = _files(Path("."), Path("examples/tracking"))
        ```
    """
    paths = _tracked(root, f":(literal){folder.as_posix()}")
    visible = []
    for path in paths:
        relative = path.relative_to(folder)
        # The top README is the page itself; deeper ones stay linked.
        if relative.as_posix() == "README.md":
            continue
        if not any(part.startswith(".") for part in relative.parts):
            visible.append(relative.as_posix())
    return tuple(visible)


def _read_example(root: Path, path: Path) -> Example:
    """Find the first title outside code and comments, then the introduction after it.

    Example:
        ```python
        # The root must be a Git checkout with a tracked README.
        example = _read_example(Path("."), Path("examples/tracking/README.md"))
        ```
    """
    try:
        readme = (root / path).read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ValueError(f"Missing tracked README: {path.as_posix()}") from error

    lines = _lines(readme)
    for number, line in enumerate(lines):
        if line.fenced or line.commented:
            continue
        heading = re.fullmatch(r"#\s+(.+)", line.visible.strip())
        if heading:
            files = _files(root, path.parent)
            return Example(
                name=path.parent.name,
                title=heading[1],
                summary=_summary(lines, path),
                readme=readme,
                heading_line=number,
                files=tuple(name for name in files if name != _PREVIEW),
                preview=_PREVIEW in files,
            )
    raise ValueError(f"{path.as_posix()} has no H1 outside code fences or comments")


def discover(root: Path) -> list[Example]:
    """Read the tracked examples relative to the repository root.

    Args:
        root: Directory containing the site's MkDocs configuration.

    Returns:
        Validated examples in Git's path order.

    Raises:
        ValueError: A source is missing, lacks prose or a title, or conflicts
            with another page.

    Example:
        ```python
        # The root must be a Git checkout, and only tracked READMEs are found.
        names = [example.name for example in discover(Path("."))]
        ```
    """
    for reserved in ("docs/examples", "docs/examples.md"):
        if (root / reserved).exists():
            raise ValueError(f"{reserved} conflicts with generated example pages")
    paths = _tracked(root, ":(glob)examples/*/README.md")
    return [_read_example(root, path) for path in example_paths(paths)]


def source_ref() -> str:
    """Prefer a local override, then the built commit, then the development branch.

    Returns:
        ``DOCS_SOURCE_REF``, else ``GITHUB_SHA``, else ``develop``.

    Example:
        ```pycon
        >>> from unittest.mock import patch
        >>> with patch.dict(os.environ, {"DOCS_SOURCE_REF": "v1"}):
        ...     source_ref()
        'v1'

        ```
    """
    return os.getenv("DOCS_SOURCE_REF") or os.getenv("GITHUB_SHA") or "develop"


def _file_tree(files: tuple[str, ...], url: str) -> list[str]:
    """Render paths as a nested Markdown list of code-styled links, sorted by name.

    Example:
        ```pycon
        >>> _file_tree(("a/b.py", "c.py"), "https://x/blob/r")
        ['- `a/`', '    - [`b.py`](https://x/blob/r/a/b.py)', '- [`c.py`](https://x/blob/r/c.py)']

        ```
    """
    lines: list[str] = []

    def walk(paths: list[str], prefix: str, depth: int) -> None:
        """Add one folder level, then recurse into each sub-folder."""
        children: dict[str, list[str]] = {}
        for path in paths:
            name, _, rest = path.partition("/")
            children.setdefault(name, []).append(rest)
        for name in sorted(children):
            indent = "    " * depth
            if children[name] == [""]:
                lines.append(f"{indent}- [`{name}`]({url}/{quote(prefix + name)})")
            else:
                lines.append(f"{indent}- `{name}/`")
                walk(children[name], f"{prefix}{name}/", depth + 1)

    walk(list(files), "", 0)
    return lines


def _checkout(line: str, ref: str) -> str:
    """Swap a README's shallow clone of ``develop`` for a shallow fetch of ``ref``.

    ``git clone -b`` cannot take a commit, so the commands fetch ``ref`` into a new
    ``supervision`` folder, the one the README's next ``cd`` enters.

    Example:
        ```pycon
        >>> line = f"  git clone --depth 1 -b develop {_REPO}.git\\n"
        >>> print(_checkout(line, "abc123"), end="")
          git init supervision
          git -C supervision fetch --depth 1 https://.../supervision.git abc123
          git -C supervision checkout FETCH_HEAD

        ```
    """
    command = line.rstrip("\r\n")
    clone = _CLONE.fullmatch(command)
    if ref == "develop" or not clone:
        return line
    ending = line[len(command) :]
    steps = (
        "git init supervision",
        f"git -C supervision fetch --depth 1 {_REPO}.git {ref}",
        "git -C supervision checkout FETCH_HEAD",
    )
    return (ending or "\n").join(clone["indent"] + step for step in steps) + ending


def render_page(example: Example, ref: str) -> str:
    """Insert a source button and the tracked files as a tree after the README title.

    The page hides the left navigation. The preview image belongs to the index card
    only.

    Args:
        example: Source and metadata for one page.
        ref: Git ref matching the published code. README clones of ``develop``
            fetch this ref instead, unless it is ``develop``.

    Returns:
        Markdown ready for MkDocs, including the original H1.

    Example:
        ```pycon
        >>> example = Example("demo", "Demo", "Run it.", "# Demo\\n", 0, ("run.py",))
        >>> print(render_page(example, "abc123"))
        ---
        hide:
          - navigation
        ---
        <BLANKLINE>
        # Demo
        <BLANKLINE>
        [View source on GitHub](https://github.com/.../tree/abc123/examples/demo)...
        <BLANKLINE>
        **Files**
        <BLANKLINE>
        - [`run.py`](https://github.com/.../blob/abc123/examples/demo/run.py)
        <BLANKLINE>
        <BLANKLINE>

        ```
    """
    folder = quote(f"{ref}/examples/{example.name}")
    button = f"[View source on GitHub]({_REPO}/tree/{folder}){{ .md-button }}"
    header = f"\n{button} `{ref}`\n\n"
    if example.files:
        tree = _file_tree(example.files, f"{_REPO}/blob/{folder}")
        header += "**Files**\n\n" + "\n".join(tree) + "\n\n"
    lines = example.readme.splitlines(keepends=True)
    split = _heading_end(example.readme, example.heading_line)
    # Install steps must fetch the code the source button links, not a moving branch.
    body = "".join(_checkout(line, ref) for line in lines[split:])
    # The header is written for Python-Markdown already, so only the README is adapted.
    return _FRONT_MATTER + transform("".join(lines[:split])) + header + transform(body)


def render_index(examples: Iterable[Example]) -> str:
    """Present each example as a Material card: preview, title and a short summary.

    Args:
        examples: Sources in display order.

    Returns:
        Markdown for the Examples tab, with the left navigation hidden.

    Example:
        ```pycon
        >>> example = Example("demo", "Demo", "Run it. Then stop.", "# Demo\\n", 0, ())
        >>> cards = render_index([example])
        >>> "[**Demo**](demo.md)" in cards and "Then stop" not in cards
        True

        ```
    """
    cards = []
    for example in examples:
        stem = quote(example.name)
        page = f"{stem}.md"
        image = ""
        if example.preview:
            alt = f"{example.title} preview"
            image = f"[![{alt}]({stem}.svg)]({page})\n\n    "
        cards.append(
            f"-   {image}[**{example.title}**]({page})\n\n"
            f"    ---\n\n    {_brief(example.summary)}\n\n"
        )
    return (
        _FRONT_MATTER
        + '# Examples\n\n<div class="grid cards" markdown>\n\n'
        + "".join(cards)
        + "</div>\n"
    )


def on_files(files: Files, config: MkDocsConfig) -> Files:
    """Register virtual pages during MkDocs file collection.

    Args:
        files: Files collected by MkDocs and earlier plugins.
        config: Site configuration supplied by MkDocs.

    Returns:
        The collection extended with the index and editable example pages.

    Example:
        MkDocs calls the hook once it is listed in ``mkdocs.yml``. The config
        must sit in a Git checkout with tracked example READMEs.

        ```yaml
        hooks:
          - .github/scripts/build_examples_pages.py
        ```
    """
    from mkdocs.structure.files import File  # type: ignore[import-not-found, unused-ignore]

    root = Path(config.config_file_path).parent
    examples = discover(root)
    ref = source_ref()
    files.append(
        File.generated(config, "examples/index.md", content=render_index(examples))
    )
    for example in examples:
        if example.preview:
            files.append(
                File.generated(
                    config=config,
                    src_uri=f"examples/{example.name}.svg",
                    abs_src_path=str(root / "examples" / example.name / _PREVIEW),
                )
            )
        page = File.generated(
            config=config,
            src_uri=f"examples/{example.name}.md",
            content=render_page(example, ref),
        )
        page.edit_uri = f"../examples/{quote(example.name)}/README.md"
        files.append(page)
    return files
