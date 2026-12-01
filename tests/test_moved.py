from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from enum import Enum

import pytest

from supervision._moved import moved_module
from supervision.utils.internal import SupervisionWarnings

OLD_MODULE = "fake_pkg_old.module"
NEW_MODULE_A = "fake_pkg_new.module_a"
NEW_MODULE_B = "fake_pkg_new.module_b"
FAKE_MODULES = (OLD_MODULE, NEW_MODULE_A, NEW_MODULE_B)


class Shape:
    """A class that moved."""

    def __init__(self, sides: int = 3) -> None:
        self.sides = sides

    @classmethod
    def square(cls) -> Shape:
        """Build the four-sided shape."""
        return cls(4)


class Mode(Enum):
    """An enum that moved."""

    FAST = 1
    SLOW = 2


def add_one(value: int, *, extra: int = 0) -> int:
    """A function that moved."""
    return value + 1 + extra


def make_new_module(name: str, **members: object) -> types.ModuleType:
    """Create a module object holding `members` and register it by name."""
    module = types.ModuleType(name)
    for key, value in members.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


@pytest.fixture
def fake_modules() -> Iterator[Callable[[], types.ModuleType]]:
    """Register two new modules and an empty old one, then remove all three."""
    make_new_module(NEW_MODULE_A, Shape=Shape, Mode=Mode, add_one=add_one)
    make_new_module(NEW_MODULE_B, LIMIT=7, NAMES=("a", "b"))
    old = make_new_module(OLD_MODULE)
    yield lambda: old
    for name in FAKE_MODULES:
        sys.modules.pop(name, None)


@pytest.mark.filterwarnings(
    "ignore::supervision.utils.internal.SupervisionWarnings",
)
class TestMovedModule:
    """`moved_module` forwards each listed name to the object in its new module."""

    def test_class_builds_the_new_class(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """Calling the old class name returns an instance of the new class."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["Shape"]})

        built = old.Shape(5)

        assert isinstance(built, Shape)
        assert built.sides == 5

    def test_class_isinstance_holds_both_ways(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """An instance of the new class is an instance of the old name."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["Shape"]})

        assert isinstance(Shape(), old.Shape)
        assert isinstance(old.Shape(), Shape)

    def test_class_keeps_its_classmethod(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """A classmethod reached through the old name builds the new class."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["Shape"]})

        assert old.Shape.square().sides == 4

    def test_enum_member_is_the_new_member(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """An enum member read through the old name is the new enum's member."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["Mode"]})

        assert old.Mode.FAST is Mode.FAST
        assert old.Mode(2) is Mode.SLOW

    def test_function_forwards_arguments(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """A function called through the old name receives its arguments."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["add_one"]})

        assert old.add_one(1, extra=10) == 12

    def test_constants_forward_their_value(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """Constants of a second new module are reachable through the old name."""
        old = fake_modules()
        moved_module(OLD_MODULE, {NEW_MODULE_A: ["add_one"], NEW_MODULE_B: ["LIMIT"]})

        assert old.LIMIT + 1 == 8
        assert old.add_one(0) == 1

    def test_warns_when_legacy_module_is_loaded(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """Loading the legacy module warns before the caller uses its exports."""
        fake_modules()

        with pytest.warns(
            SupervisionWarnings,
            match=r"fake_pkg_old\.module.*0\.33\.0.*0\.36\.0.*fake_pkg_new\.module_a",
        ):
            moved_module(OLD_MODULE, {NEW_MODULE_A: ["Shape"]})

    def test_missing_name_raises(
        self, fake_modules: Callable[[], types.ModuleType]
    ) -> None:
        """A name its new module does not define is an error, not a silent skip."""
        fake_modules()

        with pytest.raises(AttributeError):
            moved_module(OLD_MODULE, {NEW_MODULE_A: ["not_there"]})
