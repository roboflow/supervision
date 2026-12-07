"""Resolve Supervision references and check call signatures without running examples."""

import ast
import importlib
import importlib.util
import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial

import supervision as sv

_UNKNOWN = object()


@dataclass(frozen=True)
class _Instance:
    """Represent the result of a constructor without constructing it."""

    cls: type


def _is_supervision(name: str) -> bool:
    """Tell whether a qualified name belongs to Supervision."""
    return name.split(".", 1)[0] == "supervision"


def _known_positional(args: list[ast.expr]) -> tuple[list[object], bool]:
    """Count explicit arguments and unpack literal sequences when possible."""
    known: list[object] = []
    unknown = False
    for arg in args:
        if not isinstance(arg, ast.Starred):
            known.append(_UNKNOWN)
        elif isinstance(arg.value, (ast.List, ast.Tuple)):
            entries, extra = _known_positional(arg.value.elts)
            known.extend(entries)
            unknown |= extra
        else:
            unknown = True
    return known, unknown


def _mapping_keys(node: ast.expr) -> tuple[set[str], bool]:
    """Read explicit keyword names in a literal mapping, including nested unpacking."""
    if not isinstance(node, ast.Dict):
        return set(), True

    keys: set[str] = set()
    unknown = False
    for key, value in zip(node.keys, node.values):
        if key is None:
            nested, extra = _mapping_keys(value)
            keys.update(nested)
            unknown |= extra
        elif isinstance(key, ast.Constant):
            if not isinstance(key.value, str):
                raise TypeError("keywords must be strings")
            keys.add(key.value)
        else:
            unknown = True
    return keys, unknown


def _bind_call(signature: inspect.Signature, node: ast.Call) -> None:
    """Require at least one valid binding for the explicit arguments and unpackings."""
    positional, extra_positional = _known_positional(node.args)
    keywords: dict[str, object] = {}
    extra_keywords = False
    for kw in node.keywords:
        keys, unknown = ({kw.arg}, False) if kw.arg else _mapping_keys(kw.value)
        duplicates = keys.intersection(keywords)
        if duplicates:
            raise TypeError(f"multiple values for keyword argument {min(duplicates)!r}")
        keywords.update(dict.fromkeys(keys, _UNKNOWN))
        extra_keywords |= unknown

    parameters = signature.parameters.values()
    if any(p.kind == p.VAR_KEYWORD for p in parameters):
        # A positional-only parameter name is legal as a separate **kwargs key.
        # Signature.bind rejects it when the positional-only parameter has a default.
        for parameter in parameters:
            if parameter.kind == parameter.POSITIONAL_ONLY:
                keywords.pop(parameter.name, None)

    # Unknown unpackings may be empty. Additional positional arguments can only
    # help until the fixed positional parameters are filled; further values go
    # to *args and cannot satisfy a missing parameter.
    positional_slots = sum(
        p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in parameters
    )
    max_extra = max(0, positional_slots - len(positional)) if extra_positional else 0
    error: TypeError | None = None
    for extra in range(max_extra + 1):
        args = positional + [_UNKNOWN] * extra
        supplied = keywords.copy()
        try:
            bound = signature.bind_partial(*args, **supplied)
        except TypeError:
            if error is None:
                raise
            break
        if extra_keywords:
            supplied.update(
                (p.name, _UNKNOWN)
                for p in parameters
                if p.name not in bound.arguments
                and p.default is p.empty
                and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            )
        try:
            signature.bind(*args, **supplied)
        except TypeError as exc:
            error = exc
        else:
            return
    assert error is not None
    raise error


class _Checker(ast.NodeVisitor):
    """Follow Supervision aliases and check references in lexical scopes."""

    def __init__(self, package: str | None, namespace: dict[str, object]) -> None:
        """Set the package context and prebind the conventional package names."""
        self.package = package
        self.names = {"sv": sv, "supervision": sv, **namespace}
        self.errors: list[str] = []

    def _error(self, node: ast.stmt | ast.expr, message: str) -> None:
        """Record an error with the corresponding line within the fence."""
        self.errors.append(f"line {node.lineno}: {message}")

    @contextmanager
    def _scope(self) -> Iterator[None]:
        """Keep nested local bindings from overwriting the surrounding namespace."""
        outer = self.names
        self.names = outer.copy()
        try:
            yield
        finally:
            self.names = outer

    def _assign(self, target: ast.expr, value: object = _UNKNOWN) -> None:
        """Track simple aliases and invalidate names assigned unknown values."""
        if isinstance(target, ast.Name):
            self.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            for entry in target.elts:
                self._assign(entry)
        elif isinstance(target, ast.Starred):
            self._assign(target.value)
        else:
            self.visit(target)

    def visit_Import(self, node: ast.Import) -> None:
        """Resolve package imports and record the name Python actually binds."""
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            value = _UNKNOWN
            if _is_supervision(alias.name):
                try:
                    module = importlib.import_module(alias.name)
                    value = module if alias.asname else sv
                except ImportError as exc:
                    self._error(node, f"import {alias.name}: {exc}")
            self.names[alias.asname or root] = value

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Resolve Supervision from-imports, including explicit submodule imports."""
        name = node.module or ""
        if node.level and self.package:
            try:
                name = importlib.util.resolve_name(
                    "." * node.level + name, self.package
                )
            except ImportError as exc:
                self._error(node, str(exc))
                return
        if not _is_supervision(name):
            for alias in node.names:
                self.names[alias.asname or alias.name] = _UNKNOWN
            return

        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            self._error(node, f"import {name}: {exc}")
            return
        for alias in node.names:
            if alias.name == "*":
                exports = getattr(
                    module,
                    "__all__",
                    [n for n in vars(module) if not n.startswith("_")],
                )
                self.names.update((n, getattr(module, n)) for n in exports)
                continue
            try:
                value = getattr(module, alias.name, _UNKNOWN)
                if value is _UNKNOWN:
                    value = importlib.import_module(f"{name}.{alias.name}")
            except ImportError as exc:
                self._error(node, f"cannot import {alias.name!r} from {name}: {exc}")
                value = _UNKNOWN
            self.names[alias.asname or alias.name] = value

    def visit_Name(self, node: ast.Name) -> object:
        """Return a binding when its value is statically known."""
        return self.names.get(node.id, _UNKNOWN)

    def visit_Attribute(self, node: ast.Attribute) -> object:
        """Resolve known chains and methods on instances."""
        owner = self.visit(node.value)
        if owner is _UNKNOWN or owner is None or not isinstance(node.ctx, ast.Load):
            return _UNKNOWN
        if isinstance(owner, _Instance):
            descriptor = inspect.getattr_static(owner.cls, node.attr, _UNKNOWN)
            if isinstance(descriptor, property):
                return _UNKNOWN
            attribute: object = getattr(owner.cls, node.attr, _UNKNOWN)
            if isinstance(descriptor, (classmethod, staticmethod)):
                return attribute
            if callable(attribute) and (
                inspect.isfunction(descriptor) or inspect.ismethoddescriptor(descriptor)
            ):
                return partial(attribute, _UNKNOWN)
            return attribute
        try:
            attribute = getattr(owner, node.attr)
            return attribute
        except AttributeError as exc:
            self._error(node, f"{ast.unparse(node)}: {exc}")
            return _UNKNOWN

    def visit_Call(self, node: ast.Call) -> object:
        """Check a resolved callable and preserve the type of constructor results."""
        target = self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            self.visit(keyword.value)
        if isinstance(target, _Instance):
            target = self._instance_callable(target)
        if target is _UNKNOWN or target is None:
            return _UNKNOWN
        if not callable(target):
            self._error(node, f"{ast.unparse(node.func)} is not callable")
            return _UNKNOWN

        result = _Instance(target) if isinstance(target, type) else _UNKNOWN
        if (
            len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value is Ellipsis
        ):
            return result

        try:
            signature = inspect.signature(target)
        except (ValueError, TypeError):
            # Native OpenCV objects reexported by the backend have no signature.
            module = getattr(target, "__module__", None)
            if module is not None and _is_supervision(module):
                self._error(
                    node, f"cannot inspect signature of {ast.unparse(node.func)}"
                )
        else:
            try:
                _bind_call(signature, node)
            except TypeError as exc:
                self._error(node, f"{ast.unparse(node.func)}{signature}: {exc}")
        return result

    def _instance_callable(self, instance: _Instance) -> object:
        """Bind the class's call method without instantiating the object."""
        method = getattr(instance.cls, "__call__", _UNKNOWN)
        # A non-callable instance can still inherit the class constructor from type.
        if not callable(method) or getattr(method, "__objclass__", None) is type:
            return instance
        return partial(method, _UNKNOWN)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Track aliases introduced by assignment."""
        value = self.visit(node.value)
        for target in node.targets:
            self._assign(target, _UNKNOWN if value is None else value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Check the annotation and track its assigned value when present."""
        self.visit(node.annotation)
        if node.value is not None:
            value = self.visit(node.value)
            self._assign(node.target, _UNKNOWN if value is None else value)

    def visit_With(self, node: ast.With) -> None:
        """Resolve a context manager's binding when its annotation returns self."""
        for item in node.items:
            value = self.visit(item.context_expr)
            if item.optional_vars is None:
                continue
            entered = _UNKNOWN
            if isinstance(value, _Instance):
                method = getattr(value.cls, "__enter__", None)
                result = getattr(method, "__annotations__", {}).get("return")
                if result in (value.cls, value.cls.__name__):
                    entered = value
            self._assign(item.optional_vars, entered)
        for statement in node.body:
            self.visit(statement)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        """Check a loop without interpreting the values it iterates."""
        self.visit(node.iter)
        self._assign(node.target)
        for statement in [*node.body, *node.orelse]:
            self.visit(statement)

    visit_AsyncFor = visit_For

    def visit_If(self, node: ast.If) -> None:
        """Check both branches and retain only bindings that agree afterward."""
        self.visit(node.test)
        branches = []
        for body in (node.body, node.orelse):
            with self._scope():
                for statement in body:
                    self.visit(statement)
                branches.append(self.names)
        first, second = branches
        self.names = {
            name: value for name, value in first.items() if second.get(name) is value
        }

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Check the class declaration and prevent class-local binding leakage."""
        for expression in [*node.bases, *node.keywords, *node.decorator_list]:
            self.visit(expression)
        self.names[node.name] = _UNKNOWN
        with self._scope():
            for statement in node.body:
                self.visit(statement)

    def _mask_parameters(self, args: ast.arguments) -> None:
        """Hide names shadowed by unknown function parameters."""
        for arg in [
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            args.vararg,
            args.kwarg,
        ]:
            if arg is not None:
                self.names[arg.arg] = _UNKNOWN

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Check a function in a scope where its parameters are unknown."""
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)
        self.names[node.name] = _UNKNOWN
        with self._scope():
            self._mask_parameters(node.args)
            for statement in node.body:
                self.visit(statement)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        """Check a lambda in a scope where its parameters are unknown."""
        self.visit(node.args)
        with self._scope():
            self._mask_parameters(node.args)
            self.visit(node.body)

    def _visit_comprehension(
        self, generators: list[ast.comprehension], expressions: list[ast.expr]
    ) -> None:
        """Check comprehension expressions with their iteration variables in scope."""
        with self._scope():
            for generator in generators:
                self.visit(generator.iter)
                self._assign(generator.target)
                for condition in generator.ifs:
                    self.visit(condition)
            for expression in expressions:
                self.visit(expression)

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.GeneratorExp
    ) -> None:
        """Check individual elements after binding the comprehension's targets."""
        self._visit_comprehension(node.generators, [node.elt])

    visit_SetComp = visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        """Check mapping keys and values after binding the comprehension's targets."""
        self._visit_comprehension(node.generators, [node.key, node.value])


def check_example(
    tree: ast.Module,
    *,
    package: str | None = None,
    namespace: dict[str, object] | None = None,
) -> None:
    """Check Supervision imports, attribute chains, and call signatures."""
    checker = _Checker(package, namespace or {})
    checker.visit(tree)
    if checker.errors:
        raise AssertionError("\n".join(checker.errors))
