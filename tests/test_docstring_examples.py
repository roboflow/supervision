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
_HEADING = re.compile(r"^ {0,3}#{1,6} +(.+?)\s*#*\s*$")
_TAB = re.compile(r'^ *===(?P<new_group>!)? "(?P<label>[^"]+)"\s*$')
Definition = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
_TabChoice = tuple[int, int]

# These sections explicitly refer back to one workflow on a page with several.
_REPLAY_OVERRIDES: dict[tuple[str, str], tuple[str, set[str]]] = {
    ("docs/how_to/classify_images.md", "Sort Images by Predicted Class"): (
        "",
        {"Load a Result", "Ultralytics"},
    ),
    ("docs/how_to/semantic_segmentation.md", "Paint the Raw Class Map"): (
        "Class map",
        {"Load a Result"},
    ),
    ("docs/how_to/semantic_segmentation.md", "Keep Memory Low with Compact Masks"): (
        "Class map",
        {"Load a Result"},
    ),
}


@dataclass(frozen=True)
class _Fence:
    """Record a Python fence and its section and tabs."""

    code: str
    section: str
    choices: tuple[_TabChoice, ...]


@dataclass(frozen=True)
class _Example:
    """Identify a fence by its owner and content, with its source for diagnostics."""

    id: str
    code: str
    module: str | None
    prerequisites: tuple[tuple[str, str], ...] = ()


def _iter_definitions(node: ast.AST, qualname: str) -> Iterator[tuple[str, Definition]]:
    """Yield every class and function under ``node`` with its qualified name."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            child_qualname = f"{qualname}.{child.name}" if qualname else child.name
            yield child_qualname, child
            yield from _iter_definitions(child, child_qualname)
        else:
            yield from _iter_definitions(child, qualname)


def _python_fences(text: str) -> tuple[list[_Fence], dict[int, list[str]]]:
    """Collect Python fences with their enclosing Markdown tab choices."""
    blocks: list[_Fence] = []
    groups: dict[int, list[str]] = {}
    active_tabs: list[tuple[int, int, int]] = []
    section = ""
    width = 0
    python = False
    lines: list[str] = []
    for number, line in enumerate(text.splitlines()):
        fence = _FENCE.fullmatch(line)
        if not width:
            if not line.strip():
                continue
            if heading := _HEADING.fullmatch(line):
                section = heading[1]
            tab = _TAB.fullmatch(line)
            indent = len(line) - len(line.lstrip())
            # A sibling tab continues the group until content dedents out of it.
            group = number
            while active_tabs and indent < active_tabs[-1][0] + 4:
                tab_indent, previous_group, _ = active_tabs.pop()
                if tab and indent == tab_indent and not tab["new_group"]:
                    group = previous_group
                    break
            if tab:
                labels = groups.setdefault(group, [])
                active_tabs.append((indent, group, len(labels)))
                labels.append(tab["label"].partition(",")[0].strip())
                continue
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
                choices = tuple((group, variant) for _, group, variant in active_tabs)
                code = textwrap.dedent("\n".join(lines)).strip("\n") + "\n"
                blocks.append(_Fence(code, section, choices))
            lines.clear()
            width = 0
        elif python:
            lines.append(line)
    if width and python:
        raise ValueError("Unclosed Python fence")
    return blocks, groups


def _examples(text: str, owner: str, module: str | None = None) -> Iterator[_Example]:
    """Identify fences and select earlier Markdown fences on the reader's tab path."""
    occurrences: Counter[str] = Counter()
    earlier: list[tuple[_Fence, str]] = []
    blocks, groups = _python_fences(text)
    for block in blocks:
        digest = sha256(block.code.encode()).hexdigest()[:12]
        occurrences[digest] += 1
        suffix = f"-{occurrences[digest]}" if occurrences[digest] > 1 else ""
        identity = f"{owner}:{digest}{suffix}"
        label = ""
        if block.choices:
            group, variant = block.choices[-1]
            label = groups[group][variant]
        override = _REPLAY_OVERRIDES.get((owner, block.section))
        sections = None
        if override is not None:
            label, sections = override
        selected = {
            group: labels.index(label) if label in labels else 0
            for group, labels in groups.items()
        }
        selected.update(block.choices)
        prerequisites = tuple(
            (previous.code, previous_id)
            for previous, previous_id in earlier
            if (sections is None or previous.section in sections)
            and all(selected[group] == variant for group, variant in previous.choices)
        )
        yield _Example(identity, block.code, module, prerequisites)
        if module is None:
            earlier.append((block, identity))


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
_MARKDOWN_PAGES = {
    path.relative_to(REPO_ROOT).as_posix(): list(
        _examples(
            path.read_text(encoding="utf-8"), path.relative_to(REPO_ROOT).as_posix()
        )
    )
    for path in [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").rglob("*.md"))]
}
_MARKDOWN = [example for page in _MARKDOWN_PAGES.values() for example in page]
# These pages still receive static API checks while their runtime fixtures are pending.
_DEFERRED_MARKDOWN_PAGES = {
    "README.md",
    "docs/about.md",
    "docs/assets.md",
    "docs/changelog/annotators.md",
    "docs/changelog/datasets_metrics.md",
    "docs/changelog/detections.md",
    "docs/changelog/masks_key_points.md",
    "docs/changelog/video_io.md",
    "docs/changelog.md",
    "docs/classification/core.md",
    "docs/code_of_conduct.md",
    "docs/contact.md",
    "docs/contributing/ai_assisted.md",
    "docs/contributing/development.md",
    "docs/contributing/first_contribution.md",
    "docs/contributing/index.md",
    "docs/cookbooks.md",
    "docs/datasets/core.md",
    "docs/deprecated.md",
    "docs/depth/annotators.md",
    "docs/depth/core.md",
    "docs/detection/annotators.md",
    "docs/detection/compact_mask.md",
    "docs/detection/core.md",
    "docs/detection/metrics.md",
    "docs/detection/tools/inference_slicer.md",
    "docs/detection/tools/line_zone.md",
    "docs/detection/tools/polygon_zone.md",
    "docs/detection/tools/save_detections.md",
    "docs/detection/tools/smoother.md",
    "docs/detection/utils/boxes.md",
    "docs/detection/utils/converters.md",
    "docs/detection/utils/iou_and_nms.md",
    "docs/detection/utils/masks.md",
    "docs/detection/utils/polygons.md",
    "docs/detection/utils/vlms.md",
    "docs/faq.md",
    "docs/index.md",
    "docs/keypoint/angles.md",
    "docs/keypoint/annotators.md",
    "docs/keypoint/core.md",
    "docs/license.md",
    "docs/metrics/aggregate.md",
    "docs/metrics/common_values.md",
    "docs/metrics/f1_score.md",
    "docs/metrics/match_detections.md",
    "docs/metrics/mean_average_precision.md",
    "docs/metrics/mean_average_recall.md",
    "docs/metrics/precision.md",
    "docs/metrics/recall.md",
    "docs/utils/conversion.md",
    "docs/utils/draw.md",
    "docs/utils/file.md",
    "docs/utils/geometry.md",
    "docs/utils/image.md",
    "docs/utils/image_window.md",
    "docs/utils/iterables.md",
    "docs/utils/notebook.md",
    "docs/utils/video.md",
}
_RUNNABLE_MARKDOWN = [
    example
    for path, page in _MARKDOWN_PAGES.items()
    if path not in _DEFERRED_MARKDOWN_PAGES
    for example in page
]
_HOW_TO_LIMITS = {
    "docs/how_to/process_datasets.md:32fe99181df9": (
        "COCO polygon rasterization requires the optional pycocotools package.",
        'ImportError: mask_rasterizer="pycocotools" requires supervision[coco]. '
        'Install it with: pip install "supervision[coco]"',
        "pycocotools",
    ),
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
    """Each recorded runtime limitation identifies an existing runnable fence."""
    assert _FALLBACK_ONLY_LIMITS.keys() <= {example.id for example in _SOURCE}
    assert _HOW_TO_LIMITS.keys() <= {example.id for example in _RUNNABLE_MARKDOWN}


def test_deferred_markdown_pages_exist() -> None:
    """Each deferred runtime entry names a page in the collection."""
    assert not _DEFERRED_MARKDOWN_PAGES.difference(_MARKDOWN_PAGES)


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

    blocks, _ = _python_fences(text)

    assert [block.code for block in blocks] == expected


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        pytest.param("matching_target", ["common", "local"], id="matching-label"),
        pytest.param(
            "same_tab_target", ["common", "local", "matching_target"], id="same-tab"
        ),
        pytest.param(
            "untabbed_target", ["common", "default", "other"], id="default-variants"
        ),
    ],
)
def test_markdown_replays_earlier_fences_on_selected_tabs(
    target: str, expected: list[str]
) -> None:
    """Replay untabbed steps and only the selected variant of each earlier tab group."""
    page = textwrap.dedent("""\
        ```python
        common
        ```
        === "First"
            ```python
            default
            ```
        === "Inference, Local"
            ```python
            # Editing a setup step leaves it on the same tab path.
            local
            ```

        ## Run
        === "Other"
            ```python
            other
            ```
        === "Inference"
            ```python
            matching_target
            ```
            ```python
            same_tab_target
            ```

        ```python
        untabbed_target
        ```
        """)

    example = next(e for e in _examples(page, "guide.md") if e.code.strip() == target)

    assert [code.splitlines()[-1] for code, _ in example.prerequisites] == expected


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
    [_execution_parameter(example) for example in [*_SOURCE, *_RUNNABLE_MARKDOWN]],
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
    source = (
        "from tests._doc_example_runner import run_example\n"
        f"run_example({example.code!r}, {example.id!r}, "
        f"{example.module!r}, {str(tmp_path)!r}, {example.prerequisites!r})"
    )

    result = run_python_source(source, env=environment, timeout=30)

    _assert_execution(result, expected_error)


@pytest.fixture(scope="session")
def example_matplotlib_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Reuse a local Matplotlib font cache across isolated example processes."""
    return tmp_path_factory.mktemp("example-matplotlib")
