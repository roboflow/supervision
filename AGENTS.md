# Agent Guidelines for `supervision`

Behave like a senior contributor: precise, efficient, maintainable. When this file and [CONTRIBUTING.md](.github/CONTRIBUTING.md) conflict, **CONTRIBUTING.md wins**.

______________________________________________________________________

## 1. Before You Code

- Read the task thoroughly; group clarifications into one ask.
- Outline a plan before making changes.
- Check whether the feature already exists under a different name.
- Confirm alignment with `src/supervision/` architecture.
- For pull request reviews, follow [.github/skills/code-review/SKILL.md](.github/skills/code-review/SKILL.md), whose rules decide what is reported and the outcome.
- A review covers every change in the pull request: the whole diff from the merge base to the head, never only the latest commits. A review that ran on an earlier head no longer covers the pull request once later commits change code, tests, docs, or the changelog, including commits that answer review findings and merges that edit `docs/changelog.md`; before merging, review the whole diff again at the final head. Do not merge on a **Review incomplete** outcome, or while a **Must fix** or an unconfirmed finding from any reviewer, local or on GitHub, has neither a fix nor a reply. When an AI agent wrote the change, a different agent reviews it, for example Codex reviewing a change Claude implemented; the agent that wrote the code does not review it, and that includes a fix a reviewing agent writes for its own finding.

______________________________________________________________________

## 2. Repository Architecture

**Package root**: `src/supervision/` — all library code. **Tests**: `tests/` — mirrors `src/supervision/`. **Public API**: `src/supervision/__init__.py`.

```
src/supervision/
├── detection/
│   ├── core.py          — Detections dataclass; all model connectors as classmethods
│   ├── smoother.py      — DetectionsSmoother
│   ├── shapes/          — pure NumPy helpers: boxes, converters, masks, polygons; CompactMask
│   ├── overlap/         — IoU, NMS, NMM, fusion, matching
│   ├── zones/           — LineZone, PolygonZone
│   └── inference/       — VLM connectors (Florence-2, Gemini, Qwen, PaliGemma), InferenceSlicer, framework adapters
├── image/               — image types, cv2/PIL conversion, pixel ops (crop, resize, letterbox, tint), ImageSink, load_image_from_url, ImageWindow, notebook plots
├── draw/                — Color, ColorPalette, drawing primitives
├── video/               — VideoInfo, VideoSink, get_video_frames_generator, process_video, FPSMonitor
├── io/                  — CSVSink, JSONSink, file helpers (JSON, YAML, text, download)
├── annotators/core.py   — BoxAnnotator, MaskAnnotator, LabelAnnotator, … each: .annotate(scene, detections)
├── key_points/          — KeyPoints, EdgeAnnotator, VertexAnnotator (use this, NOT keypoint/ — see §4)
├── dataset/core.py      — DetectionDataset / ClassificationDataset (YOLO / COCO / Pascal VOC)
├── geometry/core.py     — Point, Rect, Vector, Position
├── metrics/             — mAP, confusion matrix (requires --extra metrics)
├── utils/internal.py    — warn_deprecated, deprecated_parameter, internal helpers
└── config.py            — string constants; always import from here, never use literals
```

### Key design patterns

- **`Detections` is the lingua franca** — every connector, tracker, and annotator speaks `Detections`. New connector = `@classmethod from_<framework>(cls, result) -> Detections`.
- **Annotators are composable** — receive `scene` (BGR `np.ndarray`) + `detections`, return annotated copy.
- **`data` dict extensibility** — per-detection metadata in `detections.data` as `np.ndarray` aligned with `xyxy`. Keys are constants from `config.py`. Key points use the `keypoints_*` keys: one row of `K` key points per box, present joints first and `""`-named padding last.
- **Vectorized throughout** — NumPy arrays, no Python loops in hot paths. Never write `for det in detections`.
- **Lazy-import heavy deps** — `torch`, `transformers`, `ultralytics` must be imported inside the function that needs them, never at module top level.

______________________________________________________________________

## 3. Agent-Critical Rules

These supplement [CONTRIBUTING.md](.github/CONTRIBUTING.md) — covering gaps or agent-specific failure modes.

**Doc headings**: `###` max in docstrings and docs. `####` renders identically to bold in mkdocs — use `**bold**` instead.

**Docstring API references**: reference local classes, functions, and methods with Sphinx roles (`:class:`, `:func:`, or `:meth:`) and fully qualified targets rooted at `supervision.` rather than plain code literals or relative names. Use `~` to display a short name, for example, \`\`:class:\`~supervision.detection.core.Detections\`\`\`.

**Type hints**: required on all new code. mypy is enforced by pre-commit (`.pre-commit-config.yaml`).

**Function docstrings**: every new or modified function, including private helpers and tests, must have a succinct docstring explaining its purpose. Put function-level why/what/how context inside the function docstring, not in a comment before the function. Public APIs still require the full Google-style structure described below.

**Readable argument lists**: do not put multi-branch conditional expressions inside function or constructor arguments. If an argument needs more than a simple `a if condition else b`, assign it to a named local variable before the call.

**Keyword arguments in wrapped calls**: when formatting already spreads a call over several lines, prefer passing its arguments by keyword where the signature allows it, as long as that adds no lines.

**Inline comments**: write code so the intent is clear from names, small helpers, and straightforward control flow. For non-trivial logic inside a function that still needs context, add concise inline comments explaining why the code exists, what invariant it protects, and how the tricky part works. Do not put comments before functions; use the function docstring instead. Do not comment obvious assignments, mechanical plumbing, lint-only changes, typing-only changes, or pure docs edits.

**Complex conditions**: a boolean expression that spans several lines, nests an `and`/`or` group, or has four or more operands is never obvious. Follow [CONTRIBUTING.md §Readability](.github/CONTRIBUTING.md#readability): one comment above the statement for what the whole condition decides, and one comment above each operand group and each nested group for why it is there. Keep each comment to one line; a multi-line comment needs a reason one line cannot carry. The same rules apply to a `return` statement or an assignment whose value is such an expression, including `return a and b`, `x = a or b`, a bare boolean such as `return a < b <= c` or `return (x & y) | ~z` that crosses the same limits, and a multi-line `x = y if cond else z` (also chained `a if c1 else b if c2 else d`, or a one-line conditional with a complex condition): one comment above the `return` or assignment for what the value means, and one comment above each operand group, the condition and each branch inside its parentheses for why it is there. A `return` or assignment of a name, a call, or a simple one-line expression, including a one-line conditional with a plain test, needs no comment. A conditional passed as an argument is assigned to a named local first, then commented there. An `if` three or more levels deep inside a function names its case in a comment. Simplify only without changing operand order or short-circuit evaluation, because operands often guard later ones and cheap checks run first for speed.

**Naming**: follow [CONTRIBUTING.md §Naming](.github/CONTRIBUTING.md#naming). Drop only general-purpose words the module path already states; keep domain words and any name imported by another module explicit; never alias a module function inside a class; merge duplicate helpers.

**Doctest determinism** — output must be reproducible across platforms:

- Use `# doctest: +ELLIPSIS` for floats that vary by platform.
- Seed any RNG before calling it.
- Never assert `dict` or `set` iteration order.
- No network access. Read and write files only inside a `tempfile` directory or file, or `supervision/assets/`.
- An example that needs no optional extra, external data, network or device must be a `pycon` doctest, not a `python` block ([CONTRIBUTING.md §Doctests](.github/CONTRIBUTING.md#doctests)).

**⚠ Test structure** — agents frequently fail here; read [CONTRIBUTING.md §Tests](.github/CONTRIBUTING.md#tests) carefully: AAA structure, class grouping (a class needs two or more tests; a lone test is a plain function), extend or parametrize an existing test before writing a new one, module-level imports unless the test depends on a local one, repeated case-building in a private helper or fixture, bare simple parametrized values, `pytest.param(..., id="semantic-slug")` for compound or unclear cases (never parallel `ids`), one-line docstring per test.

**Reference parity tests** — follow [CONTRIBUTING.md §Reference parity tests](.github/CONTRIBUTING.md#reference-parity-tests): evaluate the live reference package on the same inputs, and keep it in development dependencies only.

For branching, commit, code style, and API design conventions see [CONTRIBUTING.md](.github/CONTRIBUTING.md).

______________________________________________________________________

## 4. Deprecated Module Aliases

`supervision.keypoint` deprecated since `0.27.0`, removed in `0.31.0`. Always import from `supervision.key_points`, not `supervision.keypoint`.

______________________________________________________________________

## 5. Deprecating APIs

**No breaking API change without proper deprecation, or proof that the past behaviour was wrong.** Breaking means code that runs on the last release raises, or gets a different type, value or meaning: stricter validation, a new callback argument type or a new result dtype count, not only removals and renames. Deprecation is the default. Skip it only when a reproducer on the last release shows an incorrect result, a crash or corrupted data; say so in the pull request and the changelog entry. See [CONTRIBUTING.md §Deprecation policy](.github/CONTRIBUTING.md#deprecation-policy).

**Minimum window**: deprecated APIs must remain for at least **3 minor releases** before removal. Example: deprecated in `0.29.0` → removed in `0.32.0`.

- Moved or renamed module: leave a file at the old path that imports the public names from the replacement modules, lists them in `__all__` and calls `deprecate.deprecated_module` with `stream=_DEPRECATION_WARNING_STREAM` and `target=` set to the new module, so the warning names it (a module that splits across several new modules passes a `message_template` naming them instead). The plain imports and `__all__` keep the names typed.
- Module with no new home: `supervision.utils.internal.warn_deprecated` in the deprecated module's own `__init__.py`
- Parameter renamed (old→new): `supervision.utils.internal.deprecated_parameter` decorator
- Public function, method, or class: `@deprecated` from `pydeprecate`

Always name the version introduced and the removal version:

```python
warn_deprecated("'foo' deprecated in `0.29.0`, removed in `0.32.0`. Use 'bar'.")
```

**Keep `@deprecated` wrappers minimal.** `pydeprecate` owns the warning and the forwarding, so the wrapper only needs to name the target and call `void(...)`:

```python
@deprecated(
    target=_new_name,
    deprecated_in="0.32.0",
    remove_in="0.35.0",
    stream=_DEPRECATION_WARNING_STREAM,  # lets SUPERVISION_DEPRECATION_WARNING=0 silence it
)
def old_name(x: int) -> str:
    """Deprecated: use :func:`new_name`."""
    return void(x)  # type: ignore[no-any-return]
```

- Do not write tests that assert the deprecation warning is emitted, or that internal code emits none; the warning is `pydeprecate`'s behavior, not ours. Test only that a deprecated name forwards its arguments. If a test must catch a warning, use `pytest.warns(..., match=...)` with a specific message pattern, and silence the rest with `@pytest.mark.filterwarnings("ignore::supervision.utils.internal.SupervisionWarnings")`.
- Do not cast the return value of `void(...)`; add `# type: ignore[no-any-return]` instead.

______________________________________________________________________

## 6. Implementing Features

- Minimal implementation; type hints and Google docstrings with usage examples.
- Tests covering new functionality and edge cases (see [CONTRIBUTING.md §Tests](.github/CONTRIBUTING.md#tests)).
- Update docstrings and mkdocs entries as needed.
- Add an entry under `## Unreleased` in [docs/changelog.md](docs/changelog.md) for every functional change or bug fix, including user-visible behavior changes. Skip changelog entries for lint-only, type-only, formatting-only, and pure documentation-only changes. A changed public parameter or return annotation, such as a return type widened to `Any`, is user-visible and needs an entry. Never write to the topic pages under `docs/changelog/`; only the release step does.
- Start each entry with a bold topic label: `**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**` or `**Datasets and metrics**`. The label decides which topic page the entry moves to at release.
- If work has open PR, changelog entry must link that PR (`[#N](https://github.com/roboflow/supervision/pull/N)`), not source issue. PR link only, even if issue exists.

### Releasing

Ongoing changes stay under `## Unreleased` in `docs/changelog.md` until a release is cut. The release owner then triages that section:

1. Move each entry to the topic page in `docs/changelog/` that matches its label, under a new `### <version>` heading at the top of the page. Merge duplicate or closely related entries, and drop entries that were reverted before release.
   - Entry format on topic pages: `- **<Short label>**: <what changed and what to do>. ([#N](https://github.com/roboflow/supervision/pull/N))`. The label names the change kind (`Added`, `Fixed`, `Changed`, `Removed`, `Deprecated`) or the feature; the PR link is last, in parentheses. Do not lead with the PR link.
   - Code examples must use APIs that exist in the current codebase. Do not keep an example whose API was later removed or renamed.
2. An entry that spans several topics goes to its primary topic, with a link to the others. Never copy an entry to two pages.
3. Add the release to the `## Releases` list in `docs/changelog.md`: version, date in italics, the topic title in bold (the H1 of the GitHub release body without its `vX.Y.Z:` prefix, if it has one), and a link to the version's tag page, `/releases/tag/<version>` under <https://github.com/roboflow/supervision/releases>. A new `X.Y.0` minor goes at the top. A patch or post release (`X.Y.Z`, `X.Y.0.postN`) is nested one level under the row of its `X.Y.0` minor, oldest first (a new patch goes last in its group), after any note lines of that minor.
4. Empty `## Unreleased`, keeping its HTML comment.

**Extending `Detections`**: store metadata in `detections.data` as `np.ndarray` aligned with `xyxy`; define the key as a constant in `config.py` (e.g. `CLASS_NAME_DATA_FIELD`, `ORIENTED_BOX_COORDINATES`).

**New model connector** (`detection/core.py`):

```python
@classmethod
def from_myframework(cls, result) -> "Detections":
    import myframework  # noqa: F401 — lazy import

    xyxy = ...  # (N, 4)
    return cls(
        xyxy=xyxy,
        confidence=...,
        class_id=...,
        data={CLASS_NAME_DATA_FIELD: np.array([...])},
    )
```

VLM connectors go in `detection/inference/vlm.py`, not `core.py`.

______________________________________________________________________

## 7. Bugs & Refactoring

**Bugs**: reproduce → write failing test → minimal fix → verify no regressions.

**Refactoring**: preserve behavior and API; reduce duplication; avoid sweeping changes unless requested; apply §5 deprecation when removing public API.

______________________________________________________________________

## 8. Before You Commit

```bash
uv run pytest --cov=supervision
uv run pre-commit run --all-files
```

Capture a baseline before changes to avoid introducing new failures:

```bash
STASH_BEFORE=$(git rev-parse refs/stash 2>/dev/null)
git stash push --include-untracked
uv run pytest -q 2>&1 | tee /tmp/baseline.txt
[ "$(git rev-parse refs/stash 2>/dev/null)" != "$STASH_BEFORE" ] && git stash pop
uv run pytest -q 2>&1 | tee /tmp/after.txt
diff /tmp/baseline.txt /tmp/after.txt
```

Any test passing in baseline but failing after = blocker.

## GitHub Actions

- Keep public CI on standard GitHub-hosted runners.
- Cancel superseded PR runs with a workflow-specific concurrency group. Preserve every push test run for regression tracing. Serialize documentation publishing without cancelling active pushes.
- Apply path filters only to PR events. Filter PR link checks to Markdown and their configuration. Filter PR GitHub configuration tests to their scripts, fixtures, documentation, and dependency inputs. Keep required checks triggered for every PR so path filters cannot block merging.
- Keep the full Python version matrix on Linux, and the oldest and newest matrix versions on macOS and Windows. This reduces repeated OS and Python combinations while retaining every Python minor and platform. Preserve OpenCV backend and isolated wheel coverage on every OS.
- Set a timeout on every runner job, including reusable workflows and result guardians.
- Cache dependencies in test workflows. Disable caching when building or publishing releases so publishing jobs cannot restore caches from test runs. Retain distribution artifacts for three days.
- Pin actions to full commit SHAs with release-version comments. Keep the GitHub Actions Dependabot ecosystem enabled.
- Default workflow permissions to read-only and elevate individual jobs only when needed. Disable checkout credential persistence unless that checkout must push.
- Pass event values through environment variables and quote shell expansions. Never interpolate branch names, dispatch inputs, or release metadata into shell code.
- Keep the conflict labeler API-only. A `pull_request_target` job must never check out or execute PR code.
