"""Guard that fenced Python examples are valid Python and name existing APIs."""

import ast
import inspect
import re
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

import supervision as sv

PACKAGE_ROOT = Path(sv.__file__).parent
REPO_ROOT = Path(__file__).parents[1]
PYTHON_FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)
# Plain fences and the MkDocs `{ .py hl_lines="1" }` form, at any indent.
MARKDOWN_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```[ \t]*(?:\{[ \t]*\.)?(?:python|py)\b[^\n]*\n"
    r"(?P<body>.*?)^(?P=indent)```",
    re.MULTILINE | re.DOTALL,
)

Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


def _iter_definitions(node: ast.AST, qualname: str) -> Iterator[tuple[str, Definition]]:
    """Yield every class and function under ``node`` with its qualified name."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            child_qualname = f"{qualname}.{child.name}" if qualname else child.name
            yield child_qualname, child
            yield from _iter_definitions(child, child_qualname)
        else:
            yield from _iter_definitions(child, qualname)


def _collect_python_examples() -> list[tuple[str, str]]:
    """Return ``(id, code)`` for every fenced ``python`` block in a docstring.

    These blocks are not run as doctests, so nothing else checks that they parse.
    """
    examples = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        owners: list[tuple[str, ast.Module | Definition]] = [
            ("<module>", tree),
            *_iter_definitions(tree, ""),
        ]
        for qualname, node in owners:
            docstring = ast.get_docstring(node)
            if not docstring:
                continue
            for index, match in enumerate(PYTHON_FENCE.finditer(docstring)):
                example_id = (
                    f"{path.relative_to(PACKAGE_ROOT).as_posix()}:{qualname}:{index}"
                )
                examples.append((example_id, textwrap.dedent(match.group(1))))
    return examples


def _collect_markdown_examples() -> list[tuple[str, str]]:
    """Return ``(path:line, code)`` for every Python block in README and docs."""
    pages = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]
    examples = []
    for path in pages:
        name = path.relative_to(REPO_ROOT).as_posix()
        # The changelog describes APIs as they were at each release.
        if name.startswith("docs/changelog"):
            continue
        text = path.read_text(encoding="utf-8")
        for match in MARKDOWN_FENCE.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            examples.append((f"{name}:{line}", textwrap.dedent(match["body"])))
    return examples


def _supervision_chain(node: ast.Attribute) -> list[str]:
    """Return ``["a", "b"]`` for ``sv.a.b`` and an empty list for other chains."""
    names: list[str] = []
    value: ast.expr = node
    while isinstance(value, ast.Attribute):
        names.insert(0, value.attr)
        value = value.value
    return names if isinstance(value, ast.Name) and value.id == "sv" else []


def _is_inspectable(value: object) -> bool:
    """Tell whether the attributes of ``value`` are known without running an example."""
    if inspect.ismodule(value) or inspect.isclass(value):
        return True
    # Constants such as ``sv.Color.BLACK`` and enum members.
    return type(value).__module__.partition(".")[0] == "supervision"


def _resolves(names: list[str]) -> bool:
    """Follow ``names`` from ``sv``, as far as is known statically."""
    target: object = sv
    for name in names:
        if not _is_inspectable(target):
            return True
        if not hasattr(target, name):
            return name in getattr(target, "__dataclass_fields__", {})
        target = getattr(target, name)
    return True


@pytest.mark.parametrize(
    "example",
    [
        pytest.param(code, id=example_id)
        for example_id, code in _collect_python_examples()
    ],
)
def test_docstring_python_example_parses(example: str) -> None:
    """A fenced ``python`` example in a docstring must be valid Python syntax."""
    ast.parse(example)


@pytest.mark.parametrize(
    ("chain", "expected"),
    [
        pytest.param("Color.BLACK.as_bgr", True, id="constant-method"),
        pytest.param("Color.BLACK.removed_method", False, id="removed-constant-method"),
        pytest.param("Position.CENTER.value", True, id="enum-member-value"),
        pytest.param("Detections.xyxy", True, id="field-without-default"),
        pytest.param("BoundingBoxAnnotator", False, id="removed-class"),
    ],
)
def test_name_resolution(chain: str, expected: bool) -> None:
    """Names are followed through constants, and removed ones are reported."""
    assert _resolves(chain.split(".")) is expected


@pytest.mark.parametrize(
    "example",
    [
        pytest.param(code, id=example_id)
        for example_id, code in [
            *_collect_python_examples(),
            *_collect_markdown_examples(),
        ]
    ],
)
def test_python_example_names_resolve(example: str) -> None:
    """Every ``sv.`` name in an example exists, even where the example never runs."""
    chains = [
        _supervision_chain(node)
        for node in ast.walk(ast.parse(example))
        if isinstance(node, ast.Attribute)
    ]

    missing = [f"sv.{'.'.join(names)}" for names in chains if not _resolves(names)]

    assert missing == []
