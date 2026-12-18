"""Report how many names of ``supervision.__all__`` the docs actually use.

Purpose:
    Show which exported names a reader can only find in the API reference, so new
    guides can target them and a newly exported name without any guide is noticed.
Scope:
    Learn pages are ``docs/how_to/*.md`` without the hub ``docs/how_to/index.md``;
    cookbooks are ``docs/notebooks/*.ipynb``; examples are ``examples/**/*.md`` and
    ``examples/**/*.py``. Front matter and every ``## Related`` section are removed
    before matching, so a name in ``description:`` or in a footer link does not count.
    Notebooks contribute their cell sources, never their outputs; a ``## Related``
    section spans the cells after it until the next level-one or level-two heading.
    Only ATX (``#``) headings start or end a section, with or without a ``{#id}``
    attribute list; mdformat rewrites Setext headings in Markdown files to ATX.
    Paths with a dot-prefixed part are skipped.
Matching:
    A name counts as mentioned when it appears as a whole word, so ``box_iou`` is not
    found inside ``box_iou_batch``. The three headline numbers ignore the allow-list,
    which only decides which uncovered names are warned about. A stricter figure counts
    only fenced code blocks, notebook code cells, ``.py`` files and ``[sv.X][...]``
    cross-references, and is printed beside the headline numbers. A fence's opening
    line, such as a ``title=`` caption, is not code. Indented code blocks and fences
    inside a ``>`` blockquote count as prose, since content tabs and admonitions
    indent prose the same way and the docs quote no code.
Usage:
    Run ``python .github/scripts/docs_coverage.py``; ``--root`` and ``--allow-list``
    point it at another tree or another allow-list file.
Outputs:
    The figures on stdout, and one GitHub ``::warning::`` annotation listing every name
    that no page mentions and the allow-list does not cover.
Failure:
    Warn only: the command always exits 0. Invalid arguments, an unreadable
    ``__all__``, source file or allow-list line become a ``::warning::`` annotation
    instead of an error, and a character stdout cannot encode is printed escaped.
Used by:
    ``.github/workflows/ci-build-docs.yml`` runs it before the docs build.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOW_LIST_FILE = Path(__file__).resolve().with_name("docs_coverage_allowlist.txt")

INIT_FILE = Path("src", "supervision", "__init__.py")
LEARN_DIR = Path("docs", "how_to")
LEARN_HUB = "index.md"
NOTEBOOKS_DIR = Path("docs", "notebooks")
EXAMPLES_DIR = Path("examples")

WARNING_TITLE = "Docs coverage"
# The footer heading to remove; a heading of this level or higher ends its section.
RELATED_LEVEL = "##"
RELATED_TITLE = "Related"

# A maximal run of word characters; a name is mentioned as a whole word exactly when it
# equals one of these runs, which is what the regex ``\bname\b`` tests for identifiers.
WORD_RE = re.compile(r"\w+")
# An opening code fence, indented when it sits inside a content tab. A backtick fence's
# info string holds no backtick, so a line such as ```` ```x``` text ```` stays prose.
FENCE_RE = re.compile(r"^[ \t]*(?P<marker>`{3,}(?=[^`]*$)|~{3,})")
# An ATX heading: at most three spaces of indent, then the hashes, the title and an
# optional ``{#id}`` attribute list, which ``attr_list`` in ``mkdocs.yml`` enables.
HEADING_RE = re.compile(
    r"^ {0,3}(?P<level>#{1,6})(?:[ \t]+(?P<title>.*?))?[ \t#]*"
    r"(?:[ \t]+\{[^}\n]*\}[ \t]*)?$"
)
# Front matter opens on the first line and closes on the next ``---`` or ``...`` line.
FRONT_MATTER_OPEN_RE = re.compile(r"^-{3}[ \t]*$")
FRONT_MATTER_CLOSE_RE = re.compile(r"^(?:-{3}|\.{3})[ \t]*$")
# An API cross-reference such as ``[sv.Detections][supervision.Detections]``.
CROSS_REFERENCE_RE = re.compile(r"\[`?(?P<label>sv\.[\w.]+)`?\]\[[^\]]*\]")


@dataclass(frozen=True)
class Mentions:
    """Whole words found in docs sources, split by how strongly they count.

    Attributes:
        words: Every word outside front matter and ``## Related`` sections.
        code_words: Words inside fenced code blocks, notebook code cells, ``.py``
            files and ``[sv.X][...]`` cross-references, used by the stricter figure.
    """

    words: frozenset[str] = frozenset()
    code_words: frozenset[str] = frozenset()

    def __or__(self, other: Mentions) -> Mentions:
        """Return the words of both sources combined."""
        return Mentions(
            words=self.words | other.words,
            code_words=self.code_words | other.code_words,
        )


@dataclass(frozen=True)
class CoverageReport:
    """Coverage figures of the exported names, each list kept in ``__all__`` order.

    Attributes:
        exported: Every exported name, without duplicates.
        not_in_learn: Names no Learn page mentions.
        not_anywhere: Names no Learn page, cookbook or example mentions.
        strict_not_in_learn: Names no Learn page uses in code or a cross-reference.
        strict_not_anywhere: Names no Learn page, cookbook or example uses in code or a
            cross-reference.
        allow_list_size: How many names the allow-list holds.
        uncovered: Names of ``not_anywhere`` that are not on the allow-list.
    """

    exported: tuple[str, ...]
    not_in_learn: tuple[str, ...]
    not_anywhere: tuple[str, ...]
    strict_not_in_learn: tuple[str, ...]
    strict_not_anywhere: tuple[str, ...]
    allow_list_size: int
    uncovered: tuple[str, ...]


def _words(text: str) -> frozenset[str]:
    """Return the set of whole words in ``text``."""
    return frozenset(WORD_RE.findall(text))


def _is_all_name(node: ast.AST) -> bool:
    """Return whether a syntax node is the plain name ``__all__``."""
    return isinstance(node, ast.Name) and node.id == "__all__"


def _all_assignment_values(module: ast.Module) -> list[ast.expr | None]:
    """Return the value of each top-level assignment of ``__all__``.

    An annotation without a value is returned as ``None``.
    """
    values: list[ast.expr | None] = []
    for node in module.body:
        if isinstance(node, ast.Assign) and any(map(_is_all_name, node.targets)):
            values.append(node.value)
        elif isinstance(node, ast.AnnAssign) and _is_all_name(node.target):
            values.append(node.value)
    return values


def _all_name_count(module: ast.Module) -> int:
    """Return how many times the name ``__all__`` appears anywhere in ``module``."""
    return sum(map(_is_all_name, ast.walk(module)))


def read_exported_names(init_file: Path) -> tuple[str, ...]:
    """Return the names a package ``__init__.py`` lists in its literal ``__all__``.

    The file is parsed, not imported, so none of the package's dependencies has to be
    installed. Duplicates are dropped; the first occurrence keeps its position.

    Args:
        init_file: The ``__init__.py`` file holding ``__all__``.

    Returns:
        The exported names in ``__all__`` order.

    Raises:
        ValueError: If ``__all__`` is missing, not a literal list or tuple of strings,
            or named anywhere besides its one top-level assignment, since the count
            would be unreliable. Any other use is refused, even a harmless read such
            as ``len(__all__)``, because a use such as ``+=``, ``append``, an item
            assignment or ``del``, at any depth, can change the list.

    Examples:
        ```pycon
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     init_file = Path(folder, "__init__.py")
        ...     _ = init_file.write_text('__all__ = ["Detections", "box_iou"]\\n')
        ...     read_exported_names(init_file)
        ('Detections', 'box_iou')

        ```
    """
    module = ast.parse(init_file.read_text(encoding="utf-8"), filename=str(init_file))
    values = _all_assignment_values(module)
    name_count = _all_name_count(module)
    # Readable only as one top-level assignment with a value, naming `__all__` nowhere
    # else, since any other use may extend, change or replace the list.
    if len(values) != 1 or values[0] is None or name_count != 1:
        raise ValueError(
            f"{init_file} must assign `__all__` once, as a literal list of strings, "
            f"and name it nowhere else; found {len(values)} top-level assignment(s) "
            f"and {name_count} use(s) of the name"
        )
    try:
        names = ast.literal_eval(values[0])
    except ValueError as error:
        raise ValueError(f"{init_file}: `__all__` is not a literal value") from error
    if not isinstance(names, (list, tuple)):
        raise ValueError(f"{init_file}: `__all__` is not a list or tuple")
    if not all(isinstance(name, str) for name in names):
        raise ValueError(f"{init_file}: `__all__` holds a value that is not a string")
    return tuple(dict.fromkeys(names))


def _front_matter_length(lines: Sequence[str]) -> int:
    """Return how many leading lines form a front matter block, or 0 without one.

    The block is found by its delimiters, never parsed as YAML, so front matter that is
    not valid YAML is still removed.
    """
    if not lines or not FRONT_MATTER_OPEN_RE.match(lines[0]):
        return 0
    for index in range(1, len(lines)):
        if FRONT_MATTER_CLOSE_RE.match(lines[index]):
            return index + 1
    return 0


def _closes_fence(line: str, marker: str) -> bool:
    """Return whether ``line`` closes a code fence opened with ``marker``."""
    stripped = line.strip()
    return len(stripped) >= len(marker) and stripped == marker[0] * len(stripped)


def _in_related_after(line: str, in_related: bool) -> bool:
    """Return whether ``line`` and the lines after it are in a ``## Related`` section.

    Only a heading of level one or two starts or ends a section, so a ``###`` heading
    inside the Related section stays part of it.
    """
    match = HEADING_RE.match(line)
    if match is None or len(match.group("level")) > len(RELATED_LEVEL):
        return in_related
    heading = (match.group("level"), match.group("title"))
    return heading == (RELATED_LEVEL, RELATED_TITLE)


def _kept_markdown_lines(
    text: str, *, front_matter: bool, in_related: bool
) -> tuple[list[tuple[bool, str]], bool]:
    """Return ``(is_code, line)`` pairs outside front matter and Related sections.

    Fences are tracked before headings, so a ``# comment`` inside a code block never
    ends a section or starts one. ``in_related`` says whether the text starts inside a
    Related section; the returned flag says whether it ends inside one, so a notebook
    can carry the section across cells.
    """
    lines = text.splitlines()
    start = _front_matter_length(lines) if front_matter else 0
    fence = ""
    kept: list[tuple[bool, str]] = []
    for line in lines[start:]:
        if fence:
            is_code = True
            if _closes_fence(line, fence):
                fence = ""
        elif match := FENCE_RE.match(line):
            # The opening line holds the info string, such as a ``title=`` caption,
            # so it counts as prose and only the lines after it as code.
            is_code = False
            fence = match.group("marker")
        else:
            is_code = False
            in_related = _in_related_after(line, in_related)
        if not in_related:
            kept.append((is_code, line))
    return kept, in_related


def _markdown_mentions(
    text: str, *, front_matter: bool, in_related: bool
) -> tuple[Mentions, bool]:
    """Return the words of Markdown text and whether it ends in a Related section."""
    lines, in_related = _kept_markdown_lines(
        text=text, front_matter=front_matter, in_related=in_related
    )
    kept: list[str] = []
    code: list[str] = []
    for is_code, line in lines:
        kept.append(line)
        if is_code:
            code.append(line)
        else:
            code.extend(ref.group("label") for ref in CROSS_REFERENCE_RE.finditer(line))
    words = _words("\n".join(kept))
    return Mentions(words=words, code_words=_words("\n".join(code))), in_related


def read_markdown(text: str, *, front_matter: bool = True) -> Mentions:
    r"""Return the words of a Markdown page, without front matter and Related sections.

    Args:
        text: The Markdown source.
        front_matter: Whether to remove a leading ``---`` front matter block.

    Returns:
        Every kept word, and the words of fenced code blocks and ``[sv.X][...]``
        references. An indented code block counts as prose, because the docs indent
        content-tab and admonition prose the same way.

    Examples:
        ```pycon
        >>> page = (
        ...     "---\ndescription: Use sv.box_iou.\n---\n"
        ...     "Call [sv.Detections][supervision.Detections].\n"
        ...     "```python\nsv.LabelAnnotator()\n```\n"
        ...     "## Related\n- sv.ImageSink\n"
        ... )
        >>> mentions = read_markdown(page)
        >>> sorted(name for name in mentions.words if name[0].isupper())
        ['Call', 'Detections', 'LabelAnnotator']
        >>> sorted(name for name in mentions.code_words if name[0].isupper())
        ['Detections', 'LabelAnnotator']

        ```
    """
    mentions, _ = _markdown_mentions(text, front_matter=front_matter, in_related=False)
    return mentions


def _cell_source(cell: object) -> tuple[str, str]:
    """Return a notebook cell's type and its source joined into one string.

    Raises:
        ValueError: If the cell is not a JSON object, or its source is missing or not
            text.
    """
    if not isinstance(cell, dict):
        raise ValueError("a notebook cell is not a JSON object")
    source = cell.get("source")
    if isinstance(source, list) and all(isinstance(part, str) for part in source):
        source = "".join(source)
    if not isinstance(source, str):
        raise ValueError("a notebook cell source is missing or not text")
    return str(cell.get("cell_type", "")), source


def read_notebook(text: str) -> Mentions:
    """Return the words of a notebook's code and Markdown cells, never of its outputs.

    A ``## Related`` section runs across cells until a Markdown cell holds the next
    level-one or level-two heading, so the cells between them do not count.

    Args:
        text: The ``.ipynb`` JSON document.

    Returns:
        The words of every code and Markdown cell outside Related sections; Markdown
        cells add code words only from fenced code blocks and ``[sv.X][...]``
        references.

    Raises:
        ValueError: If ``text`` is not JSON or holds no list of cells.
    """
    notebook = json.loads(text)
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise ValueError("the notebook holds no list of cells")
    mentions = Mentions()
    in_related = False
    for cell in cells:
        cell_type, source = _cell_source(cell)
        if cell_type == "code" and not in_related:
            words = _words(source)
            mentions |= Mentions(words=words, code_words=words)
        elif cell_type == "markdown":
            # A cell may start with a rule, so it never holds front matter; fences
            # restart per cell, while the Related section carries over to the next.
            cell_mentions, in_related = _markdown_mentions(
                text=source, front_matter=False, in_related=in_related
            )
            mentions |= cell_mentions
    return mentions


def read_source(path: Path) -> Mentions:
    """Return the words of one Markdown page, notebook or Python file.

    A ``.py`` file counts as code throughout, comments and docstrings included. A
    leading UTF-8 byte order mark is dropped, as mkdocs drops it.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is not UTF-8, or a notebook is malformed.
    """
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".ipynb":
        return read_notebook(text)
    if path.suffix == ".py":
        words = _words(text)
        return Mentions(words=words, code_words=words)
    return read_markdown(text)


def _visible_files(directory: Path, pattern: str) -> list[Path]:
    """Return the files under ``directory`` matching ``pattern``, without hidden paths.

    ``pathlib`` globbing, unlike ``glob.glob``, enters dot-prefixed directories, so a
    local virtual environment under ``examples/`` would otherwise count as an example.
    """
    files = (path for path in directory.glob(pattern) if path.is_file())
    return sorted(path for path in files if not _is_hidden(path, directory))


def _is_hidden(path: Path, directory: Path) -> bool:
    """Return whether any part of ``path`` below ``directory`` starts with a dot."""
    return any(part.startswith(".") for part in path.relative_to(directory).parts)


def learn_pages(root: Path) -> list[Path]:
    """Return the Learn pages under ``root``, without the hub page."""
    pages = _visible_files(root / LEARN_DIR, "*.md")
    return [page for page in pages if page.name != LEARN_HUB]


def other_sources(root: Path) -> list[Path]:
    """Return the cookbook notebooks and example pages and scripts under ``root``."""
    return [
        *_visible_files(root / NOTEBOOKS_DIR, "*.ipynb"),
        *_visible_files(root / EXAMPLES_DIR, "**/*.md"),
        *_visible_files(root / EXAMPLES_DIR, "**/*.py"),
    ]


def _read_sources(paths: Iterable[Path], root: Path) -> tuple[Mentions, list[str]]:
    """Combine the words of the readable files and describe each skipped file."""
    mentions = Mentions()
    problems: list[str] = []
    for path in paths:
        try:
            mentions |= read_source(path)
        except (OSError, ValueError) as error:
            problems.append(f"{path.relative_to(root).as_posix()} was skipped: {error}")
    return mentions, problems


def read_allow_list(path: Path) -> tuple[dict[str, str], list[str]]:
    """Return the allow-listed names with their reasons, and a problem per invalid line.

    Each entry is one line ``<name>: <reason>``; blank lines and lines starting with
    ``#`` are ignored. A malformed or repeated entry is reported and skipped.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the file is not UTF-8.
    """
    entries: dict[str, str] = {}
    problems: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, reason = (part.strip() for part in line.partition(":"))
        if not name.isidentifier() or not reason:
            problems.append(
                f"{path.name}:{number}: expected `<name>: <reason>`, got {line!r}"
            )
        elif name in entries:
            problems.append(f"{path.name}:{number}: {name} is listed twice")
        else:
            entries[name] = reason
    return entries, problems


def _missing(names: Sequence[str], words: Collection[str]) -> tuple[str, ...]:
    """Return the names, in their original order, that ``words`` does not contain."""
    return tuple(name for name in names if name not in words)


def measure(
    exported: Sequence[str],
    learn: Mentions,
    other: Mentions,
    allowed: Collection[str],
) -> CoverageReport:
    """Return the coverage figures of ``exported`` names.

    Args:
        exported: The exported names, in ``__all__`` order.
        learn: Words of the Learn pages.
        other: Words of the cookbooks and examples.
        allowed: Names that need no guide; they only shrink ``uncovered``.

    Returns:
        The coverage report.
    """
    not_anywhere = _missing(exported, learn.words | other.words)
    return CoverageReport(
        exported=tuple(exported),
        not_in_learn=_missing(exported, learn.words),
        not_anywhere=not_anywhere,
        strict_not_in_learn=_missing(exported, learn.code_words),
        strict_not_anywhere=_missing(exported, learn.code_words | other.code_words),
        allow_list_size=len(allowed),
        uncovered=tuple(name for name in not_anywhere if name not in allowed),
    )


def _annotation(message: str) -> str:
    """Return a GitHub Actions warning annotation carrying ``message`` on one line."""
    escaped = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    return f"::warning title={WARNING_TITLE}::{escaped}"


def format_report(report: CoverageReport) -> list[str]:
    """Return the printed figures, then one warning naming every uncovered name."""
    lines = [
        "Docs coverage of supervision.__all__ (whole words; front matter, the Learn "
        "hub and '## Related' sections removed)",
        f"Exported names: {len(report.exported)}",
        f"Not mentioned in any Learn page: {len(report.not_in_learn)}",
        f"Not mentioned in Learn, cookbooks or examples: {len(report.not_anywhere)}",
        f"Allow-list size: {report.allow_list_size}",
        f"Not covered after the allow-list: {len(report.uncovered)}",
        "Stricter figure (fenced code blocks, notebook code cells, .py files, "
        f"[sv.X][...] references): {len(report.strict_not_in_learn)} not in any "
        f"Learn page, {len(report.strict_not_anywhere)} not in Learn, cookbooks or "
        "examples",
    ]
    if report.uncovered:
        lines.append(
            _annotation(
                "Exported names in no Learn page, cookbook or example and not on the "
                f"allow-list ({len(report.uncovered)}): {', '.join(report.uncovered)}"
            )
        )
    return lines


def run(root: Path, allow_list_file: Path) -> list[str]:
    """Measure the docs under ``root`` and return every output line.

    Args:
        root: The repository root.
        allow_list_file: The allow-list of names that need no guide.

    Returns:
        The figures and the warning annotations; a single warning when ``__all__``
        cannot be read.
    """
    try:
        exported = read_exported_names(root / INIT_FILE)
    except (OSError, SyntaxError, ValueError) as error:
        return [_annotation(f"docs coverage was not measured: {error}")]
    try:
        allowed, problems = read_allow_list(allow_list_file)
    except (OSError, ValueError) as error:
        allowed, problems = {}, [f"the allow-list was not read: {error}"]
    problems += [
        f"allow-list entry {name} is not in supervision.__all__; remove it"
        for name in allowed
        if name not in exported
    ]
    learn, learn_problems = _read_sources(learn_pages(root), root)
    other, other_problems = _read_sources(other_sources(root), root)
    report = measure(exported, learn=learn, other=other, allowed=allowed)
    issues = [*problems, *learn_problems, *other_problems]
    return [*format_report(report), *map(_annotation, issues)]


def _print_lines(lines: Iterable[str]) -> None:
    """Print ``lines``, escaping every character stdout cannot encode.

    A name such as a lone surrogate would otherwise raise ``UnicodeEncodeError`` while
    printing, outside the warn-only boundary.
    """
    encoding = sys.stdout.encoding or "utf-8"
    text = "\n".join(lines)
    print(text.encode(encoding, errors="backslashreplace").decode(encoding))


def main(argv: Sequence[str] | None = None) -> int:
    """Print the docs coverage figures; always return 0, since the check only warns."""
    parser = argparse.ArgumentParser(
        description="Report how many names of supervision.__all__ the docs use."
    )
    parser.add_argument(
        "--root", type=Path, default=REPO_ROOT, help="repository root to measure"
    )
    parser.add_argument(
        "--allow-list",
        type=Path,
        default=ALLOW_LIST_FILE,
        help="file of names that need no guide, one '<name>: <reason>' per line",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as error:
        # argparse exits after printing help (code 0) or a usage error (code 2); a
        # usage error becomes a warning so the job still passes.
        if error.code:
            message = "docs coverage was not measured: invalid command-line arguments"
            _print_lines([_annotation(message)])
        return 0
    try:
        lines = run(args.root, args.allow_list)
    except Exception as error:
        # Warn-only boundary: an unforeseen failure is reported, never fails the job.
        lines = [_annotation(f"docs coverage was not measured: {error!r}")]
    _print_lines(lines)
    return 0


if __name__ == "__main__":
    sys.exit(main())
