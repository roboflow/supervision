import json
import os
import subprocess
import sys
import warnings
from collections import UserList, deque
from contextlib import AbstractContextManager
from contextlib import ExitStack as DoesNotRaise
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from supervision.detection.core import Detections
from supervision.utils.internal import (
    SupervisionWarnings,
    format_warning,
    get_instance_variables,
    has_masked_values,
    unwrap_legacy_real_elements,
    unwrap_legacy_real_scalar,
)
from tests.helpers import BrokenIterationList, ClassProxy, MaskForwardingProxy


class MockClass:
    def __init__(self) -> None:
        self.public = 0
        self._protected = 1
        self.__private = 2

    def public_method(self) -> None:
        pass

    def _protected_method(self) -> None:
        pass

    def __private_method(self) -> None:
        pass

    @property
    def public_property(self) -> int:
        return 0

    @property
    def _protected_property(self) -> int:
        return 1

    @property
    def __private_property(self) -> int:
        return 2


@dataclass
class MockDataclass:
    public: int = 0
    _protected: int = 1
    __private: int = 2

    public_field: int = field(default=0)
    _protected_field: int = field(default=1)
    __private_field: int = field(default=2)

    public_field_with_factory: dict[str, int] = field(default_factory=dict)
    _protected_field_with_factory: dict[str, int] = field(default_factory=dict)
    __private_field_with_factory: dict[str, int] = field(default_factory=dict)

    def public_method(self) -> None:
        pass

    def _protected_method(self) -> None:
        pass

    def __private_method(self) -> None:
        pass

    @property
    def public_property(self) -> int:
        return 0

    @property
    def _protected_property(self) -> int:
        return 1

    @property
    def __private_property(self) -> int:
        return 2


def _warning_messages_for_env(
    *, new_env: str | None, legacy_env: str | None
) -> list[str]:
    """Run the deprecation-warning path under a controlled environment."""
    env = os.environ.copy()
    env.pop("SUPERVISION_DEPRECATION_WARNING", None)
    env.pop("SUPERVISON_DEPRECATION_WARNING", None)
    if new_env is not None:
        env["SUPERVISION_DEPRECATION_WARNING"] = new_env
    if legacy_env is not None:
        env["SUPERVISON_DEPRECATION_WARNING"] = legacy_env

    script = """
import json
import warnings
from supervision.utils.internal import warn_deprecated

with warnings.catch_warnings(record=True) as recorded:
    warn_deprecated("deprecated")

print(json.dumps([str(item.message) for item in recorded]))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    messages: list[str] = json.loads(completed.stdout)
    return messages


@pytest.mark.parametrize(
    ("input_instance", "include_properties", "expected", "exception"),
    [
        (
            MockClass,
            False,
            None,
            pytest.raises(ValueError, match="Only class instances are supported"),
        ),
        (
            MockClass(),
            False,
            {"public"},
            DoesNotRaise(),
        ),
        (
            MockClass(),
            True,
            {"public", "public_property"},
            DoesNotRaise(),
        ),
        (
            MockDataclass(),
            False,
            {"public", "public_field", "public_field_with_factory"},
            DoesNotRaise(),
        ),
        (
            MockDataclass(),
            True,
            {"public", "public_field", "public_field_with_factory", "public_property"},
            DoesNotRaise(),
        ),
        (
            Detections,
            False,
            None,
            pytest.raises(ValueError, match="Only class instances are supported"),
        ),
        (
            Detections,
            True,
            None,
            pytest.raises(ValueError, match="Only class instances are supported"),
        ),
        (
            Detections.empty(),
            False,
            {
                "xyxy",
                "class_id",
                "confidence",
                "mask",
                "tracker_id",
                "data",
                "metadata",
            },
            DoesNotRaise(),
        ),
        (
            Detections.empty(),
            True,
            {
                "xyxy",
                "class_id",
                "confidence",
                "mask",
                "tracker_id",
                "data",
                "metadata",
                "area",
                "box_area",
                "box_aspect_ratio",
            },
            DoesNotRaise(),
        ),
        (
            Detections(xyxy=np.array([[1, 2, 3, 4]])),
            False,
            {
                "xyxy",
                "class_id",
                "confidence",
                "mask",
                "tracker_id",
                "data",
                "metadata",
            },
            DoesNotRaise(),
        ),
        (
            Detections(
                xyxy=np.array([[1, 2, 3, 4], [5, 6, 7, 8]]),
                class_id=np.array([1, 2]),
                confidence=np.array([0.1, 0.2]),
                mask=np.array([[[1]], [[2]]], dtype=bool),
                tracker_id=np.array([1, 2]),
                data={"key_1": [1, 2], "key_2": [3, 4]},
            ),
            False,
            {
                "xyxy",
                "class_id",
                "confidence",
                "mask",
                "tracker_id",
                "data",
                "metadata",
            },
            DoesNotRaise(),
        ),
    ],
)
def test_get_instance_variables(
    input_instance: Any,
    include_properties: bool,
    expected: set[str],
    exception: AbstractContextManager[object],
) -> None:
    """Instance variables are listed, with properties included on request."""
    with exception:
        result = get_instance_variables(
            input_instance, include_properties=include_properties
        )
        assert result == expected


def test_supervision_warning_formatter_is_not_global() -> None:
    """Supervision warning formatting is opt-in, not global warnings state."""
    assert warnings.formatwarning is not format_warning
    assert format_warning("message", SupervisionWarnings, "file.py", 1) == (
        "SupervisionWarnings: message\n"
    )


@pytest.mark.parametrize(
    ("new_env", "legacy_env", "expected_count"),
    [
        pytest.param("0", "1", 0, id="prefer-new-env"),
        pytest.param(None, "0", 0, id="legacy-fallback"),
        pytest.param("1", "0", 1, id="new-env-enables-warning"),
    ],
)
def test_supervision_warning_env_var_controls_deprecation_warnings(
    new_env: str | None, legacy_env: str | None, expected_count: int
) -> None:
    """SUPERVISION_DEPRECATION_WARNING keeps precedence over the legacy alias."""
    messages = _warning_messages_for_env(new_env=new_env, legacy_env=legacy_env)
    assert len(messages) == expected_count


def test_deprecation_template_import_raises_no_future_warning() -> None:
    """Importing supervision succeeds with ``FutureWarning`` as an error."""
    command = [
        sys.executable,
        "-W",
        "error::FutureWarning",
        "-c",
        "import supervision",
    ]

    completed = subprocess.run(command, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("value", "options", "expected", "is_deprecated_type"),
    [
        pytest.param(np.array(True), {}, 1, True, id="bool-array"),
        pytest.param(np.complex64(2), {}, 2.0, True, id="numpy-complex"),
        pytest.param(2 + 0j, {}, 2 + 0j, False, id="python-complex-unchanged"),
        pytest.param(
            2 + 0j, {"python_complex": True}, 2.0, True, id="python-complex-converted"
        ),
        pytest.param(
            np.timedelta64(3, "Y"), {"temporal": "timedelta"}, 3, True, id="year-count"
        ),
        pytest.param(
            np.timedelta64(3, "D"),
            {"temporal": "timedelta"},
            np.timedelta64(3, "D"),
            False,
            id="day-timedelta-unchanged",
        ),
        pytest.param(
            np.datetime64(3, "D"), {"temporal": "any"}, 3, True, id="datetime-count"
        ),
        pytest.param(
            np.timedelta64(3, "ns"), {}, np.timedelta64(3, "ns"), False, id="off"
        ),
        pytest.param(7, {}, 7, False, id="plain-number"),
    ],
)
def test_unwrap_legacy_real_scalar(
    value: Any, options: dict[str, Any], expected: Any, is_deprecated_type: bool
) -> None:
    """Types that 0.34.1 converted come back as numbers with the deprecation flag."""
    result, flagged = unwrap_legacy_real_scalar(value, **options)

    assert result == expected
    assert flagged is is_deprecated_type


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(np.ma.masked, id="masked-constant"),
        pytest.param(np.ma.array([3.0], mask=[True]), id="masked-element"),
    ],
)
def test_unwrap_legacy_real_scalar_rejects_masked_values(value: Any) -> None:
    """A masked value never supplies its hidden data."""
    with pytest.raises(ValueError, match="masked"):
        unwrap_legacy_real_scalar(value)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.ma.array([1, 2], mask=[False, True]), id="masked-array"),
        pytest.param(
            [np.ma.array([1, 2], mask=[False, True]), [3, 4]], id="masked-row"
        ),
        pytest.param([[1, np.ma.masked], [3, 4]], id="masked-constant"),
        pytest.param(
            MaskForwardingProxy(np.ma.array([1, 2], mask=[False, True])),
            id="mask-forwarding-proxy",
        ),
    ],
)
def test_unwrap_legacy_real_elements_rejects_masked_values(values: Any) -> None:
    """Masked coordinates stay missing even when nested in a sequence."""
    with pytest.raises(ValueError, match="masked"):
        unwrap_legacy_real_elements(values)


def test_unwrap_legacy_real_elements_keeps_structured_unmasked_input() -> None:
    """A structured masked array with nothing masked is not reported as masked."""
    values = np.ma.array(np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=False)

    elements, deprecated = unwrap_legacy_real_elements(values)

    assert elements.shape == (1,)
    assert not deprecated


def _masked_cell_under_lists(levels: int) -> Any:
    """Wrap a 0-D object array holding a masked scalar in nested lists."""
    value: Any = np.empty((), dtype=object)
    value[()] = np.ma.array(7, mask=True)
    for _ in range(levels):
        value = [value]
    return value


def _nested_masked_object_cells() -> np.ndarray:
    """Store a masked scalar inside a list inside an object array cell."""
    values = np.empty(1, dtype=object)
    values[0] = [np.ma.masked]
    return values


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param(ClassProxy([1, 2]), False, id="proxy-list"),
        pytest.param(ClassProxy((1, 2)), False, id="proxy-tuple"),
        pytest.param(ClassProxy(np.array([1, 2])), False, id="proxy-array"),
        pytest.param(
            _masked_cell_under_lists(64), True, id="object-cell-at-depth-limit"
        ),
        pytest.param(_nested_masked_object_cells(), True, id="nested-object-cells"),
        pytest.param(deque([np.ma.masked]), False, id="deque"),
        pytest.param(UserList([[np.ma.masked]]), False, id="user-list"),
        pytest.param(BrokenIterationList([np.ma.masked]), True, id="stored-mask"),
        pytest.param(
            np.broadcast_to(np.array([1, np.ma.masked], object), (2**40, 2)),
            True,
            id="broadcast-object-cells",
        ),
        pytest.param(
            np.broadcast_to(np.uint8(0), (2**60,)).view(np.ma.MaskedArray),
            False,
            id="broadcast-unmasked",
        ),
        pytest.param(memoryview(bytes(4)).cast("B", (2, 2)), False, id="memoryview"),
        pytest.param(
            np.ma.array(np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=False),
            False,
            id="structured-unmasked",
        ),
        pytest.param(
            np.ma.array(
                np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=[(False, True)]
            ),
            True,
            id="structured-masked",
        ),
        pytest.param(
            np.ma.array(
                np.zeros(1, dtype=[("x", "f8"), ("y", "f8")]), mask=[(True, False)]
            ),
            True,
            id="structured-masked-first-field",
        ),
    ],
)
def test_has_masked_values_scans_supported_inputs(values: Any, expected: bool) -> None:
    """Scan stored list items and NumPy masks without entering other sequences."""
    assert has_masked_values(values) is expected


def test_has_masked_values_handles_self_referential_list() -> None:
    """A list containing itself has no masked values."""
    values: list[Any] = []
    values.append(values)

    assert not has_masked_values(values)
