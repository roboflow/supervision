"""Check fenced Python examples against the current Supervision API."""

from __future__ import annotations

import ast
import os
import re
import textwrap
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from shlex import split
from subprocess import CompletedProcess

import pytest

from supervision import _cv2
from tests._doc_example_static import check_example
from tests.conftest import REPO_ROOT
from tests.helpers import run_python_source

_FENCE = re.compile(r"^\s*(`{3,})([^`]*)$")
Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class _Example:
    """Identify a fence by its owner and content, with its source for diagnostics."""

    id: str
    code: str
    module: str | None


def _iter_definitions(node: ast.AST, qualname: str) -> Iterator[tuple[str, Definition]]:
    """Yield every class and function under ``node`` with its qualified name."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            child_qualname = f"{qualname}.{child.name}" if qualname else child.name
            yield child_qualname, child
            yield from _iter_definitions(child, child_qualname)
        else:
            yield from _iter_definitions(child, qualname)


def _python_fences(text: str) -> Iterator[str]:
    """Collect Python fences while respecting the delimiters of other code fences."""
    width = 0
    python = False
    lines: list[str] = []
    for line in text.splitlines():
        fence = _FENCE.fullmatch(line)
        if not width:
            if fence:
                width = len(fence[1])
                info = fence[2].strip()
                if info.startswith("{") and info.endswith("}"):
                    try:
                        attributes = split(info[1:-1])
                    except ValueError:
                        # Malformed attributes do not declare a language.
                        attributes = []
                    language = next(
                        (attr for attr in attributes if attr.startswith(".")), ""
                    )
                    python = language in {".py", ".python"}
                else:
                    python = info.split(maxsplit=1)[:1] == ["python"]
        elif fence and len(fence[1]) >= width and not fence[2].strip():
            if python:
                yield textwrap.dedent("\n".join(lines)).strip("\n") + "\n"
            lines.clear()
            width = 0
        elif python:
            lines.append(line)
    if width and python:
        raise ValueError("Unclosed Python fence")


def _examples(text: str, owner: str, module: str | None = None) -> Iterator[_Example]:
    """Attach stable IDs, distinguishing identical copies within the same owner."""
    occurrences: Counter[str] = Counter()
    for code in _python_fences(text):
        digest = sha256(code.encode()).hexdigest()[:12]
        occurrences[digest] += 1
        suffix = f"-{occurrences[digest]}" if occurrences[digest] > 1 else ""
        yield _Example(f"{owner}:{digest}{suffix}", code, module)


def _source_examples(path: Path) -> Iterator[_Example]:
    """Collect module, class, and function docstring fences without importing them."""
    relative = path.relative_to(REPO_ROOT)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(relative))
    parts = relative.with_suffix("").parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    module = ".".join(parts)
    for name, node in [("<module>", tree), *_iter_definitions(tree, "")]:
        docstring = ast.get_docstring(node)
        if docstring:
            yield from _examples(docstring, f"{relative.as_posix()}:{name}", module)


_SOURCE = [
    example
    for path in sorted((REPO_ROOT / "src/supervision").rglob("*.py"))
    for example in _source_examples(path)
]
_MARKDOWN = [
    example
    for path in [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]
    for example in _examples(
        path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).as_posix()
    )
]
_FALLBACK_ONLY_LIMITS = {
    "src/supervision/_cv2/__init__.py:_reject_aborting_text_scale:"
    + sha256(b"_reject_aborting_text_scale(1.0)\n").hexdigest()[:12]: (
        "OpenCV fallback does not define the native text-scale guard.",
        "NameError: name '_reject_aborting_text_scale' is not defined",
    ),
}


class _UnavailableExample(Exception):
    """Signal the documented runtime limitation of an example."""


def _execution_parameter(example: _Example) -> pytest.ParameterSet:
    """Mark only the observed failure on the backend affected by the limitation."""
    limit = _FALLBACK_ONLY_LIMITS.get(example.id)
    if limit is None or _cv2.BACKEND_NAME != "fallback":
        return pytest.param(example, None, id=example.id)
    reason, error = limit
    mark = pytest.mark.xfail(reason=reason, raises=_UnavailableExample, strict=True)
    return pytest.param(example, error, id=example.id, marks=mark)


def _assert_execution(
    result: CompletedProcess[str], expected_error: str | None
) -> None:
    """Require successful execution or surface a specifically listed example error."""
    if (
        expected_error is not None
        and result.returncode == 3
        and result.stderr.rstrip().endswith(expected_error)
    ):
        raise _UnavailableExample(expected_error)
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_example_limits_match_collected_fences() -> None:
    """Each recorded runtime limitation identifies an existing source fence."""
    assert _FALLBACK_ONLY_LIMITS.keys() <= {example.id for example in _SOURCE}


@pytest.mark.parametrize(
    ("info", "expected"),
    [
        pytest.param("{ .python .numbered }", ["pass\n"], id="python-language"),
        pytest.param("{ .pycon .python }", [], id="pycon-language"),
        pytest.param("{ .bash .py }", [], id="bash-language"),
        pytest.param('{ .bash title="Example .py" }', [], id="python-in-title"),
        pytest.param('{ .bash title="Unclosed }', [], id="malformed-attributes"),
    ],
)
def test_fences_follow_first_language_class(info: str, expected: list[str]) -> None:
    """Python fences use the first class to determine the language."""
    text = f"```{info}\npass\n```"

    blocks = list(_python_fences(text))

    assert blocks == expected


@pytest.mark.parametrize(
    "example",
    [pytest.param(example, id=example.id) for example in [*_SOURCE, *_MARKDOWN]],
)
def test_python_example_resolves_supervision_api(example: _Example) -> None:
    """Each fenced Python example must parse and use current Supervision APIs."""
    tree = ast.parse(example.code, filename=example.id)
    module = import_module(example.module) if example.module else None
    package = module.__package__ if module else None
    namespace = vars(module) if module else None

    check_example(tree, package=package, namespace=namespace)


@pytest.mark.parametrize(
    ("example", "expected_error"),
    [_execution_parameter(example) for example in _SOURCE],
)
def test_source_python_example_runs(
    example: _Example, expected_error: str | None, tmp_path: Path
) -> None:
    """Each source fence runs with local fixtures and external model stand-ins."""
    environment = {
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), os.environ.get("PYTHONPATH", ""))
        ),
    }
    source = (
        "from tests._doc_example_runner import run_example\n"
        f"run_example({example.code!r}, {example.id!r}, "
        f"{example.module!r}, {str(tmp_path)!r})"
    )

    result = run_python_source(source, env=environment, timeout=30)

    _assert_execution(result, expected_error)
