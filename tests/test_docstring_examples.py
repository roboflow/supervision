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
from importlib.util import find_spec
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
_EXECUTED_HOW_TO_PAGES = {
    "benchmark_a_model",
    "classify_images",
    "count_in_zone",
    "detect_and_annotate",
    "detect_small_objects",
    "filter_detections",
    "fuse_detections",
    "opencv_migration",
    "process_datasets",
    "save_detections",
    "semantic_segmentation",
    "track_objects",
    "use_compact_masks",
    "visualize_depth",
}
# Most fences are self-contained; these recreate the exact earlier tutorial steps used.
_BENCHMARK_DATASET = ("fde2692ea604",)
_RFDETR_EVALUATION = (*_BENCHMARK_DATASET, "2e67d5c98bdd", "8f6e72b59772")
_BENCHMARK_RESULTS = (*_RFDETR_EVALUATION, "012a66629ffe", "20a0e4ece4df")
_HOW_TO_PREREQUISITES = {
    "benchmark_a_model": {
        "8f6e72b59772": (*_BENCHMARK_DATASET, "2e67d5c98bdd"),
        "6fe7338e7b76": (*_BENCHMARK_DATASET, "a8aa98ecb0d7"),
        "4178be67e53e": (*_BENCHMARK_DATASET, "d3962820f5f6"),
        "012a66629ffe": _RFDETR_EVALUATION,
        "20a0e4ece4df": (*_RFDETR_EVALUATION, "012a66629ffe"),
        "5ca8b73dcb61": (
            *_BENCHMARK_DATASET,
            "a8aa98ecb0d7",
            "6fe7338e7b76",
            "012a66629ffe",
        ),
        "7b2e69817ec5": (
            *_BENCHMARK_DATASET,
            "d3962820f5f6",
            "4178be67e53e",
            "012a66629ffe",
        ),
        "45771e760597": _BENCHMARK_RESULTS,
        "27b78a8846d9": _BENCHMARK_RESULTS,
        "c387ece75330": _BENCHMARK_RESULTS,
        "761c5e987784": _BENCHMARK_RESULTS,
        "b9c4b8200756": (*_BENCHMARK_RESULTS, "c387ece75330"),
        "edb6d9867949": (*_BENCHMARK_RESULTS, "c387ece75330"),
        "9c1fe3244e1a": (*_BENCHMARK_RESULTS, "761c5e987784"),
        "02814b428e27": (*_BENCHMARK_RESULTS, "761c5e987784"),
    },
    "classify_images": {
        "34029177aa67": ("88b6b2e6fa93",),
        "ed108fb3c37a": ("88b6b2e6fa93",),
        "524b02702dc1": ("88b6b2e6fa93",),
        "d987cd709751": ("88b6b2e6fa93",),
        "fea97bec226c": ("88b6b2e6fa93",),
        "6462e92d3e4d": ("88b6b2e6fa93", "d987cd709751"),
        "0219ae4cb9bb": ("88b6b2e6fa93", "d987cd709751", "6462e92d3e4d"),
        "a37ace926d41": ("88b6b2e6fa93", "fea97bec226c"),
        "bb1c68c02b82": ("88b6b2e6fa93", "34029177aa67"),
    },
    "count_in_zone": {
        "67801a0140eb": ("2690b746fee3",),
        "1028998ede2b": ("2690b746fee3",),
        "f433d4c322a9": ("2690b746fee3", "1028998ede2b"),
        "1a41e127a63e": ("2690b746fee3", "1028998ede2b", "f433d4c322a9"),
        "a71d2f941b68": ("2690b746fee3", "1028998ede2b"),
    },
    "fuse_detections": {
        "43826129e343": ("6de53ac0249e",),
        "9b8b23dc43c1": ("2bf510ad4067",),
        "734a31e15c78": ("6de53ac0249e",),
        "6401649f904d": ("6de53ac0249e",),
        "e9b2961d1fa3": ("6de53ac0249e", "6401649f904d"),
        "c9527c41eaaf": ("6de53ac0249e",),
    },
    "process_datasets": {
        "d842372cd43e": ("1a99ff1199df",),
        "32fe99181df9": ("1a99ff1199df",),
        "1496e42411dd": ("1a99ff1199df",),
        "d8f1ce403195": ("637e48e71bd0",),
        "123e0c75fc2e": ("637e48e71bd0", "d8f1ce403195"),
        "2bc78f3066af": ("637e48e71bd0",),
        "908878afe6be": ("2642527f376c",),
        "5db7e4eb3aec": ("2642527f376c",),
        "f9c789a55a63": ("949491fbab23",),
        "1a1eba786f5b": ("949491fbab23",),
        "92d98e498cdd": ("25096949b0a9",),
    },
    "semantic_segmentation": {
        "6f9d1f46519e": ("0d873341a577",),
        "56431fd56511": ("0d873341a577",),
        "c509356d9995": ("0d873341a577",),
        "489977c93d89": ("0d873341a577",),
        "584299b2c32d": ("0e3f18a7a726",),
        "fcabc3704b47": ("0e3f18a7a726",),
        "e6a08ba9e649": ("0d873341a577", "489977c93d89"),
        "007a8735535b": ("0d873341a577", "489977c93d89"),
        "c51c8a2c1ebe": ("0d873341a577", "489977c93d89"),
        "6dbcb7bb2293": ("0d873341a577", "6f9d1f46519e"),
        "68cdd464e63f": ("0d873341a577", "6f9d1f46519e"),
        "98cf3e3f62c3": ("0d873341a577", "6f9d1f46519e"),
    },
    "visualize_depth": {
        "4daeb965e785": ("3d4b94a99e3e",),
        "3cfbc94820ad": ("3d4b94a99e3e",),
        "7daeed57bb3e": ("3d4b94a99e3e",),
        "1000cd48f939": ("3d4b94a99e3e",),
        "097ab8500d07": ("3d4b94a99e3e",),
        "911be1a0e29d": ("3d4b94a99e3e",),
        "201f2439b9b5": ("3d4b94a99e3e",),
        "6dece4bc8465": ("3d4b94a99e3e", "097ab8500d07"),
        "bae172bd2fb8": ("3d4b94a99e3e", "097ab8500d07", "6dece4bc8465"),
        "4bdad4b8c3f5": ("3d4b94a99e3e", "1000cd48f939", "6dece4bc8465"),
    },
}
_HOW_TO_LIMITS = {
    "docs/how_to/process_datasets.md:32fe99181df9": (
        "COCO polygon rasterization requires the optional pycocotools package.",
        'ImportError: mask_rasterizer="pycocotools" requires supervision[coco]. '
        'Install it with: pip install "supervision[coco]"',
        "pycocotools",
    ),
}
_HOW_TO_PAGES = {f"docs/how_to/{page}.md" for page in _EXECUTED_HOW_TO_PAGES}
_HOW_TO = {
    example.id: example
    for example in _MARKDOWN
    if example.id.rsplit(":", 1)[0] in _HOW_TO_PAGES
}
_PREREQUISITES = {
    f"docs/how_to/{page}.md:{digest}": tuple(
        f"docs/how_to/{page}.md:{earlier}" for earlier in prerequisites
    )
    for page, page_prerequisites in _HOW_TO_PREREQUISITES.items()
    for digest, prerequisites in page_prerequisites.items()
}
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
    """Mark only observed failures in environments affected by a limitation."""
    limit = (
        _FALLBACK_ONLY_LIMITS.get(example.id)
        if _cv2.BACKEND_NAME == "fallback"
        else None
    )
    how_to_limit = _HOW_TO_LIMITS.get(example.id)
    if how_to_limit is not None:
        reason, error, dependency = how_to_limit
        if find_spec(dependency) is None:
            limit = (reason, error)
    if limit is None:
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


def test_example_limits_match_collected_fences() -> None:
    """Each recorded runtime limitation identifies an existing source fence."""
    assert _FALLBACK_ONLY_LIMITS.keys() <= {example.id for example in _SOURCE}
    assert _HOW_TO_LIMITS.keys() <= _HOW_TO.keys()
    assert _HOW_TO_PAGES == {identity.rsplit(":", 1)[0] for identity in _HOW_TO}


def test_how_to_prerequisites_precede_target_fences() -> None:
    """Replay only fences that a reader encounters before the target fence."""
    positions = {identity: index for index, identity in enumerate(_HOW_TO)}

    invalid = {
        (target, earlier)
        for target, prerequisites in _PREREQUISITES.items()
        for earlier in prerequisites
        if target not in positions
        or earlier not in positions
        or positions[earlier] >= positions[target]
    }

    assert not invalid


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
    [_execution_parameter(example) for example in [*_SOURCE, *_HOW_TO.values()]],
)
def test_python_example_runs(
    example: _Example,
    expected_error: str | None,
    tmp_path: Path,
    example_matplotlib_cache: Path,
) -> None:
    """Each enabled fence runs with local fixtures and external model stand-ins."""
    environment = {
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(example_matplotlib_cache),
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "PYTHONPATH": os.pathsep.join(
            (str(REPO_ROOT), os.environ.get("PYTHONPATH", ""))
        ),
    }
    prerequisites = tuple(
        (_HOW_TO[identity].code, identity)
        for identity in _PREREQUISITES.get(example.id, ())
    )
    source = (
        "from tests._doc_example_runner import run_example\n"
        f"run_example({example.code!r}, {example.id!r}, "
        f"{example.module!r}, {str(tmp_path)!r}, {prerequisites!r})"
    )

    result = run_python_source(source, env=environment, timeout=30)

    _assert_execution(result, expected_error)


@pytest.fixture(scope="session")
def example_matplotlib_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Reuse a local Matplotlib font cache across isolated example processes."""
    return tmp_path_factory.mktemp("example-matplotlib")
