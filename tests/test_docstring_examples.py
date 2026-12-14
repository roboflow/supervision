"""Guard that fenced Python examples parse and that their ``sv.`` names exist."""

import ast
import contextlib
import functools
import importlib
import inspect
import json
import re
import textwrap
from collections.abc import Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path

import pytest

import supervision as sv
from tests.helpers import run_python_source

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


@functools.cache
def _bare_import_modules() -> frozenset[str]:
    """Return the modules that ``import supervision`` alone loads.

    A fresh interpreter is asked, because other tests import more of the package.
    """
    result = run_python_source(
        "import json, sys, supervision; print(json.dumps(list(sys.modules)))",
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return frozenset(json.loads(result.stdout))


def _imported_modules(tree: ast.AST) -> set[str]:
    """Return the ``supervision`` modules that the imports in ``tree`` may load."""
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            # ``from a import b`` loads the module ``a.b`` when ``b`` is one.
            targets.extend(f"{node.module}.{alias.name}" for alias in node.names)
    modules: set[str] = set()
    for target in targets:
        parts = target.split(".")
        if parts[0] == "supervision":
            modules.update(".".join(parts[: end + 1]) for end in range(len(parts)))
    return modules


def _resolves(names: list[str], modules: AbstractSet[str]) -> bool:
    """Follow ``names`` from ``sv``, as far as is known statically.

    A step into a submodule counts only when ``modules`` lists it, because this process
    may have imported more of the package than a reader of the example has.
    """
    target: object = sv
    for name in names:
        if not _is_inspectable(target):
            return True
        submodule = f"{target.__name__}.{name}" if inspect.ismodule(target) else ""
        if submodule in modules:
            # Not an attribute yet when nothing but the example imports it. The
            # error means that ``name`` is a plain name and not a module.
            with contextlib.suppress(ModuleNotFoundError):
                importlib.import_module(submodule)
        if not hasattr(target, name):
            return name in getattr(target, "__dataclass_fields__", {})
        target = getattr(target, name)
        if (
            inspect.ismodule(target)
            and target.__name__ == submodule
            and submodule not in modules
        ):
            return False
    return True


def _missing_names(example: str, bare_modules: AbstractSet[str]) -> list[str]:
    """Return the ``sv.`` names in ``example`` that do not resolve for its reader."""
    tree = ast.parse(example)
    modules = bare_modules | _imported_modules(tree)
    chains = [
        _supervision_chain(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
    ]
    return [
        f"sv.{'.'.join(names)}" for names in chains if not _resolves(names, modules)
    ]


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
    ("markdown", "expected"),
    [
        pytest.param("```python\nx = 1\n```\n", "x = 1\n", id="plain"),
        pytest.param(
            '=== "Tab"\n\n    ```python\n    x = 1\n    ```\n',
            "    x = 1\n",
            id="indented",
        ),
        pytest.param(
            '```{ .py hl_lines="1" }\nx = 1\n```\n', "x = 1\n", id="attribute-list"
        ),
    ],
)
def test_markdown_fence_captures_example_body(markdown: str, expected: str) -> None:
    """Each fence style of the docs is matched, so its code does not go unchecked."""
    bodies = [match["body"] for match in MARKDOWN_FENCE.finditer(markdown)]

    assert bodies == [expected]


@pytest.mark.parametrize(
    ("example", "expected"),
    [
        pytest.param("sv.Color.BLACK.as_bgr", True, id="constant-method"),
        pytest.param(
            "sv.Color.BLACK.removed_method", False, id="removed-constant-method"
        ),
        pytest.param("sv.Position.CENTER.value", True, id="enum-member-value"),
        pytest.param("sv.Detections.xyxy", True, id="field-without-default"),
        pytest.param("sv.BoundingBoxAnnotator", False, id="removed-class"),
        pytest.param(
            "sv.detection.core.Detections", True, id="submodule-of-bare-import"
        ),
        pytest.param("sv.assets.download_assets", False, id="submodule-never-imported"),
        pytest.param(
            "import supervision.assets\nsv.assets.download_assets",
            True,
            id="submodule-imported-by-example",
        ),
        pytest.param(
            "from supervision.assets import VideoAssets\nsv.assets.download_assets",
            True,
            id="name-imported-from-submodule",
        ),
        pytest.param(
            "from supervision import assets\nsv.assets.download_assets",
            True,
            id="submodule-imported-from-package",
        ),
    ],
)
def test_name_resolution(example: str, expected: bool) -> None:
    """Removed names are reported, and so are submodules a reader never imported."""
    # Stands for another test having imported the submodule earlier in the session.
    importlib.import_module("supervision.assets")
    bare_modules = {"supervision.detection", "supervision.detection.core"}

    missing = _missing_names(example, bare_modules)

    assert (not missing) is expected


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
    """``sv.`` names in an example, run or not, exist as far as is known statically."""
    missing = _missing_names(example, _bare_import_modules())

    assert missing == []
