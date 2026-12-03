from __future__ import annotations

import ast
from pathlib import Path

import supervision

PACKAGE_ROOT = Path(supervision.__file__).parent
THEME_PACKAGES = ("image", "io", "draw", "video")
LEAF_MODULES = ("supervision.draw.color", "supervision.image.types")


def _module_name(path: Path) -> str:
    """Return the dotted module name of a source file under the package root."""
    relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
    return ".".join(relative.parts)


def _is_type_checking_test(node: ast.expr) -> bool:
    """Tell whether an `if` test is `TYPE_CHECKING` or `typing.TYPE_CHECKING`."""
    if isinstance(node, ast.Name):
        return node.id == "TYPE_CHECKING"
    return isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"


def _module_level_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """Collect statements that run on import, skipping `TYPE_CHECKING` blocks.

    Function and class bodies are not entered, so imports inside functions do not count.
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
        else:
            statements.append(node)
    return statements


def _imported_modules(path: Path, known: set[str]) -> set[str]:
    """Return the known modules that a file imports at module level."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in _module_level_statements(tree.body):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    return imported & known


def _import_graph() -> dict[str, set[str]]:
    """Map each module of the theme packages to the theme modules it imports."""
    files = sorted(
        path
        for package in THEME_PACKAGES
        for path in (PACKAGE_ROOT / package).glob("*.py")
        if path.name != "__init__.py"
    )
    known = {_module_name(path) for path in files}
    return {_module_name(path): _imported_modules(path, known) for path in files}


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
    """The `image`, `draw`, `io` and `video` packages must not import each other in a
    ring."""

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
