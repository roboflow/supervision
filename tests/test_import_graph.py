"""Verify the import graph of the theme modules."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

import supervision

PACKAGE_ROOT = Path(supervision.__file__).parent
THEME_PACKAGES = ("image", "io", "draw", "video")
LEAF_MODULES = ("supervision.draw.color", "supervision.image.types")


def _module_name(path: Path, package_root: Path) -> str:
    """Return the dotted module name of a source file under the package root."""
    relative = path.relative_to(package_root.parent).with_suffix("")
    return ".".join(relative.parts)


def _is_type_checking_test(node: ast.expr) -> bool:
    """Tell whether an `if` test is `TYPE_CHECKING` or `typing.TYPE_CHECKING`."""
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    return isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"


def _module_level_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """Collect statements that run on import, skipping `TYPE_CHECKING` blocks.

    Imports in module-level `if`, `with`, and loop bodies count. Function and class
    bodies are not entered, so imports inside functions do not count.
    """
    statements: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.If) and _is_type_checking_test(node.test):
            statements.extend(_module_level_statements(node.orelse))
        elif isinstance(node, ast.If):
            statements.extend(_module_level_statements(node.body))
            statements.extend(_module_level_statements(node.orelse))
        elif isinstance(node, ast.Try):
            statements.extend(_module_level_statements(node.body))
            for handler in node.handlers:
                statements.extend(_module_level_statements(handler.body))
            statements.extend(_module_level_statements(node.orelse))
            statements.extend(_module_level_statements(node.finalbody))
        elif isinstance(
            node, (ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)
        ):
            statements.extend(_module_level_statements(node.body))
            if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                statements.extend(_module_level_statements(node.orelse))
        else:
            statements.append(node)
    return statements


def _imported_modules(path: Path, package: str, known: set[str]) -> set[str]:
    """Return the known modules that a file imports at module level."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in _module_level_statements(tree.body):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            imported.add(module)
            imported.update(f"{module}.{alias.name}" for alias in node.names)
    return imported & known


def _import_graph(package_root: Path = PACKAGE_ROOT) -> dict[str, set[str]]:
    """Map direct imports between theme modules, excluding package initializers."""
    files = sorted(
        path
        for package in THEME_PACKAGES
        for path in (package_root / package).glob("*.py")
        if path.name != "__init__.py"
    )
    modules = {_module_name(path, package_root): path for path in files}
    known = set(modules)
    return {
        module: _imported_modules(path, module.rpartition(".")[0], known)
        for module, path in modules.items()
    }


def _find_cycle(graph: dict[str, set[str]]) -> list[str]:
    """Return one import cycle as a list of modules, or an empty list if none."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(module: str) -> list[str]:
        """Depth-first search that returns the cycle closed at `module`, if any."""
        state[module] = 1
        stack.append(module)
        for target in sorted(graph[module]):
            if state.get(target) == 1:
                return [*stack[stack.index(target) :], target]
            if target not in state:
                cycle = visit(target)
                if cycle:
                    return cycle
        stack.pop()
        state[module] = 2
        return []

    for module in sorted(graph):
        if module not in state:
            cycle = visit(module)
            if cycle:
                return cycle
    return []


class TestThemePackageImportGraph:
    """Check direct imports among the theme modules for cycles and leaf edges."""

    def test_module_level_imports_have_no_cycle(self) -> None:
        """Module-level imports among `image`, `draw`, `io` and `video` form no
        cycle."""
        graph = _import_graph()

        cycle = _find_cycle(graph)

        assert not cycle, " -> ".join(cycle)

    def test_leaf_modules_import_no_other_theme_module(self) -> None:
        """`draw/color.py` and `image/types.py` import no other theme module."""
        graph = _import_graph()

        imports = {module: graph[module] for module in LEAF_MODULES}

        assert imports == {module: set() for module in LEAF_MODULES}

    @pytest.mark.parametrize(
        "back_edge",
        [
            pytest.param("from supervision.image import ops", id="absolute"),
            pytest.param("from ..image import ops", id="relative-package"),
            pytest.param("from ..image.ops import crop_image", id="relative-module"),
            pytest.param(
                "import contextlib\n"
                "with contextlib.suppress(ImportError):\n"
                "    from supervision.image import ops",
                id="inside-with-block",
            ),
        ],
    )
    def test_detects_cycles_with_absolute_and_relative_imports(
        self, tmp_path: Path, back_edge: str
    ) -> None:
        """Report a cycle through absolute, relative, or nested module imports."""
        package_root = tmp_path / "supervision"
        image = package_root / "image"
        draw = package_root / "draw"
        image.mkdir(parents=True)
        draw.mkdir()
        (image / "ops.py").write_text(
            "from supervision.draw import color\n", encoding="utf-8"
        )
        (draw / "color.py").write_text(back_edge + "\n", encoding="utf-8")

        cycle = _find_cycle(_import_graph(package_root))

        assert cycle == [
            "supervision.draw.color",
            "supervision.image.ops",
            "supervision.draw.color",
        ]
