# Contributing to Supervision 🛠️

Thank you for your interest in contributing to Supervision! We are actively improving this library to reduce the amount of work you need to do to solve common computer vision problems.

Please read and follow our [Code of Conduct](CODE_OF_CONDUCT.md). It describes the expected behavior for everyone who takes part in the project.

<!-- --8<-- [start:callouts] -->

> ⚠️ **You must sign the Contributor License Agreement (CLA).** The `cla-assistant` GitHub bot asks you to sign it when you open your first pull request, and we can only review and merge pull requests from contributors who have signed.

> 💡 **Contribute from a personal fork.** GitHub does not let maintainers push to a pull request branch that lives in an organization-owned fork, so we could not fix a small issue or rebase for you. Keep **Allow edits by maintainers** enabled on your pull request.

<!-- --8<-- [end:callouts] -->

Contributing with an AI coding assistant? See [AI-assisted contributions](https://github.com/roboflow/supervision/blob/develop/docs/contributing/ai_assisted.md).

<!-- --8<-- [start:features] -->

## Contribution guidelines

We welcome contributions to:

1. Add a new feature to the library (guidance below).
2. Improve our documentation and add examples to make it clear how to leverage the supervision library.
3. Report bugs and issues in the project.
4. Submit a request for a new feature.
5. Improve our test coverage.

### Contributing features ✨

Supervision is designed to provide generic utilities to solve problems. Thus, we focus on contributions that can have an impact on a wide range of projects.

For example, counting objects that cross a line anywhere on an image is a common problem in computer vision, but counting objects that cross a line 75% of the way through is less useful.

Before you contribute a new feature, consider submitting an Issue to discuss the feature so the community can weigh in and assist.

<!-- --8<-- [end:features] -->

<!-- --8<-- [start:first_fork] -->

## How to contribute changes

### 1. Fork the repository

Fork `roboflow/supervision` into your **personal** GitHub account (click "Fork" in the top corner of the repository). Avoid organization-owned forks: maintainers cannot push to their pull request branches, which makes small fixes and rebases slower for everyone.

<!-- --8<-- [end:first_fork] -->

<!-- --8<-- [start:first_setup] -->

### 2. Clone and set up the upstream remote

A shallow clone of `develop` is enough for most contributions:

```bash
git clone --depth 1 -b develop https://github.com/YOUR_USERNAME/supervision.git
cd supervision
git remote add -t develop upstream https://github.com/roboflow/supervision.git
git fetch upstream
```

Replace `YOUR_USERNAME` with your GitHub username. Drop `--depth 1` if you need the full history.

### 3. Install the project

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/), then install the project with the development and documentation dependencies and verify the setup:

```bash
uv sync --group dev --group docs --extra metrics
uv run pytest
```

### 4. Create a branch

Branch from `upstream/develop`, with a prefix that describes the change:

```bash
git checkout -b <prefix>/<short-description> upstream/develop
```

- `feat/`: new features (for example `feat/line-counter`)
- `fix/`: bug fixes (for example `fix/memory-leak`)
- `docs/`: documentation changes (for example `docs/update-readme`)
- `chore/`: maintenance or tooling changes (for example `chore/update-dependencies`)
- `test/`: adding or modifying tests (for example `test/add-unit-tests`)
- `refactor/`: code refactoring without behavior changes (for example `refactor/simplify-algorithm`)

### 5. Make the change and check it

When you add a new function, include:

1. Docstrings for the function and all parameters.
2. Unit tests for the function.
3. A usage example in the documentation.
4. An entry in the docs so the API reference is generated.
5. A Google Colab with minimal code that tests the feature or reproduces the bug, whenever possible. Make sure it opens without any access restrictions.

Before you commit, run the checks locally:

```bash
uv run pre-commit run --all-files
uv run pytest
```

### 6. Commit and push

Stage the files you changed and use a conventional commit message, `<type>[optional scope]: <description>`:

```bash
git add src/supervision/path/to/file.py tests/path/to/test_file.py  # replace with the files you changed
git commit -m "feat: add line counter functionality"
git push -u origin <prefix>/<short-description>
```

Common types:

- `feat`: a new feature
- `fix`: a bug fix
- `docs`: documentation only changes
- `style`: changes that do not affect the meaning of the code (white-space, formatting, etc)
- `refactor`: a code change that neither fixes a bug nor adds a feature
- `perf`: a code change that improves performance
- `test`: adding missing tests or correcting existing tests
- `chore`: changes to the build process or auxiliary tools and libraries

<!-- --8<-- [end:first_setup] -->

<!-- --8<-- [start:first_pr_open] -->

### 7. Open the pull request

Go to your fork on GitHub, click "Pull requests", then "New pull request". Set the `base` branch to `develop`, fill in the description template, and create the pull request.

<!-- --8<-- [end:first_pr_open] -->

<!-- --8<-- [start:first_pr_next] -->

Then:

- Sign the CLA when the bot asks.
- Keep **Allow edits by maintainers** enabled.
- Wait for CI. All tests and linting checks must pass before a pull request can be merged.

A maintainer reviews every pull request, gives feedback and may ask for changes.

<!-- --8<-- [end:first_pr_next] -->

<!-- --8<-- [start:design] -->

## API design principles

Supervision APIs should remain generic, composable, and predictable across model families. Before adding a new integration, annotator option, or data conversion method, check the existing `sv.Detections`, `sv.KeyPoints`, and annotator patterns and follow these principles:

1. **Model integrations normalize raw external outputs into existing Supervision containers.** Use `sv.Detections` for detection, segmentation, and other instance-level predictions that include boxes, masks, class ids, confidence scores, or extra per-instance fields. Use `sv.KeyPoints` for keypoint and pose predictions. Store an available per-instance confidence vector in `KeyPoints.detection_confidence`; leave it `None` when the source does not provide one. `sv.Detections` has no keypoint field; `KeyPoints.as_detections()` derives boxes from the key points when a `Detections` object is needed, for example for tracking.
2. **Do not add a `from_<model>` method when the model already returns a Supervision object.** `from_*` methods are for converting raw outputs from external packages such as Ultralytics, Transformers, Inference, or MediaPipe. If a model's `predict()` method already returns `sv.Detections`, keep that result type and store additional structured payloads in `detections.data` or `detections.metadata` using documented keys.
3. **Annotators render data; filtering and visibility are container state.** Filtering by confidence, class id, tracker id, geometry, or custom data should happen before annotation through the container slicing APIs. When detection confidence is available, use `detections[detections.confidence > 0.7]` or `key_points[key_points.detection_confidence > 0.5]` to select instances. Per-point presentation state, such as a `KeyPoints.visible` mask, may live on the container and be honored consistently by annotators.
4. **Annotator constructor arguments should describe visual presentation, not model-quality gates.** Use constructor arguments for color, thickness, opacity, text, position, style, and generic visualization parameters such as sigma levels. Annotators may skip invalid geometry defensively, including missing points, zero-area boxes, non-finite coordinates, or points marked invisible on the container. They should not introduce confidence thresholds or model-specific quality gates as rendering options.

<!-- --8<-- [end:design] -->

<!-- --8<-- [start:style] -->

## Code style and quality

### Pre-commit

The project uses [pre-commit](https://pre-commit.com/) to keep code quality consistent, and the same checks run in CI on every pull request. Run them before you commit:

```bash
uv run pre-commit run --all-files
```

If a hook reports an issue, fix it and re-run until everything passes. To run the checks automatically on every commit, install the git hook once:

```bash
uv run pre-commit install
```

### Docstrings

All new functions and classes need docstrings in the [Google Python docstring style](https://google.github.io/styleguide/pyguide.html#383-functions-and-methods), with a usage example. See [Doctests](#doctests) for how to write examples that the test suite verifies.

When a docstring refers to a local class, function, or method, use the Sphinx cross-reference role (`:class:`, `:func:`, or `:meth:`) with a fully qualified target rooted at `supervision.` instead of a plain code literal or relative name. Prefix the target with `~` to display only its short name, for example, \`\`:class:\`~supervision.detection.core.Detections\`\`\`.

### Naming

Keep names short: the module path already supplies context, so a name does not repeat it.

- Drop only general-purpose words (such as `helper`, `utils`, or a suffix that restates the package's own noun) that the module or package path already states.
- Never drop a domain word that tells the reader what the code acts on.
- A function or class that other modules or tests import keeps an explicit name: the importing line has no module context to lean on.
- Private functions and classes, and everything inside a private module, may be renamed freely when these rules apply. Public names follow the [deprecation policy](#deprecation-policy), so propose a rename in the pull request instead of making it.
- One helper per behavior: before adding a private helper, search the package for an existing one.
- A name that deliberately mirrors an external API keeps that API's spelling.
- Do not alias a module-level function inside a class (`_helper = staticmethod(_helper)`); call the function directly.

### Type checking

Type hints are required on all new code. mypy runs in the pre-commit hooks, so your pull request fails CI if mypy reports errors.

### Readability

Avoid multi-branch conditional expressions inside function or constructor arguments. If an argument needs more than a simple `a if condition else b`, assign it to a named local variable before the call.

**Complex conditions** need plain-English inline comments. A boolean expression is complex when it spans more than one line, nests an `and`/`or` group inside another, or combines four or more operands. It need not contain `and` or `or`: comparisons (also chained ones such as `a < b <= c`), `not`, `in`, and the `&`, `|`, `^` and `~` operators on boolean arrays or masks all count, and each comparison or mask counts as one operand. This applies to `if`, `elif` and `while` tests, conditional expressions, `assert` statements, comprehension filters, and `and`/`or` chains in `return` statements or assignments. Many of these conditions are fast-path guards that stay in one expression for speed, so the comments must say what the structure no longer shows:

- Put a comment directly above the statement that says what the whole condition decides, for example which inputs take the fast path.
- Inside the parentheses, give each group of operands its own comment on the line above the group. A group is a run of operands that checks one thing, such as "plain NumPy arrays with native byte order". Every nested `and`/`or` group gets its own comment as well. A condition without enclosing parentheses, such as `x = a and any(...)`, may instead explain each group in the comment above the statement.
- Explain why the group is there: what it rules out, or which later operand relies on it. Do not restate the operands in words.
- Keep each comment to one line. Shorten a sentence that overflows the line length instead of wrapping it. Use a second line only when one line cannot carry a non-obvious reason, such as an invariant a later operand depends on or the origin of a numeric bound.
- Before you comment, check whether the condition can be simpler: a named helper predicate, an early return, or an inner `if` for an operand that does real work. Keep the operand order and the short-circuit evaluation. Operands often guard later ones (a type check before `.dtype`, cheap checks before a full-array scan), so never reorder them or move them into local variables that are evaluated before the condition.

```python
# Fast path in Detections.with_nmm (excerpt): assemble axis-aligned rows directly.
if (
    # Subclasses need the per-group merge to preserve their behavior.
    type(self) is Detections
    # Rows support no mask, dense boolean masks and CompactMask with int32 geometry.
    and _has_row_mergeable_mask(self.mask)
    # Plain dictionaries let the row assembler select the winner's data.
    and type(self.metadata) is dict
    and type(self.data) is dict
    # Oriented boxes and native OBB rows need specialized merge rules.
    and ORIENTED_BOX_COORDINATES not in self.data
    and NATIVE_OBB_DATA_FIELD not in self.data
    # Remaining column, finiteness and nonempty group checks omitted.
):
    return _merge_box_rows(self, merge_groups)
```

**Complex `return` statements and assignments** follow the same rules as complex `if` tests. A `return` or an assignment (`x = ...`, `self.x = ...`, `x[i] = ...`, an annotated or augmented assignment) is complex when the returned or assigned value is a boolean expression or a conditional expression (`a if cond else b`) that spans more than one line, nests an `and`/`or` group or another conditional inside it, or combines four or more operands. A chained `a if c1 else b if c2 else d` is always complex. A boolean on its own can be complex too: `return a < b <= c`, `return (x & y) | ~z` on masks, or a comparison of computed values such as `return abs(a - b) <= tol * max(abs(a), abs(b))` is returned or assigned with no `and`/`or` at all, and still hides what it decides, so it follows the same rules by the operand count and line span above. The condition of a conditional expression counts as well: a complex condition makes the whole expression complex, even on one line. Wrap the value in parentheses so each group and each branch can carry its own comment:

- Put a comment directly above the `return` or assignment that says what the value means, such as the question a boolean answers or the cases a conditional expression chooses between. Do not describe the operands one by one.
- Inside the parentheses, comment each operand group, each nested `and`/`or` group, the condition, and each branch of a multi-line `a if cond else b`, on the line above it and for the same reason: what it rules out, which case the branch handles, or which later operand relies on it.
- A `return` or assignment of a name, a call, a literal, or a short one-line expression, including a one-line `a if x is None else b` with a plain test or a single comparison such as `return a == b`, needs no comment. Do not comment a tuple or a dict only because it spans several lines; comment it only when an element holds a complex condition.
- A conditional expression passed as an argument stays under the argument rule at the top of this section: assign it to a named local variable first, then comment that assignment.
- The simplification and ordering rules above apply unchanged: prefer a named helper predicate, an early return, or an `if`/`else` statement, and keep operand order and short-circuit evaluation.

```python
# Whether two boxes describe the same object, so they can be merged.
return (
    # Boxes of different classes never describe the same object.
    class_a == class_b
    # The costly overlap test runs last, after the cheap class check.
    and compute_iou(box_a, box_b) >= iou_threshold
)

# Own the data when the result would otherwise share memory with `self`.
owned = (
    values.copy()
    # A slice is a view, and a non-None `base` means `values` already views another buffer.
    if (is_slice or values.base is not None)
    else values
)
```

**Nested branches**: an `if` statement three or more levels deep inside a function gets a one-line comment that names the case it handles, either directly above the `if` or as the first line of its body. Prefer an early return or a helper that removes the nesting when it costs nothing in a hot path.

### Performance

- Avoid unnecessary copies of NumPy arrays.
- Prefer vectorized operations over Python loops in hot paths.
- Lazy-import heavy framework dependencies (`torch`, `transformers`, `ultralytics`) inside the function that needs them, never at module top level.

### Deprecation policy

**We do not accept a breaking API change without a proper deprecation cycle, unless you prove that the past behaviour was wrong.** A change is breaking when code that runs on the last release raises after it, or gets a different type, value or meaning. Removing or renaming a name is one case; stricter input validation, a new callback argument type and a new result dtype are others. A breaking change needs one of these, and the pull request says which:

- **A deprecation cycle** (the default): keep the old behaviour, warn, and name the version that changes it. Enhancements, stricter validation, cleanups and consistency changes all take this route.
- **Proof that the past behaviour was wrong**: it returned an incorrect result, crashed or corrupted data, shown by a reproducer run on the last release. "Cleaner", "more consistent" or "matches the docstring" is not proof. The changelog entry says what breaks and why it could not be deprecated.

Deprecated APIs must stay for at least **3 minor releases** before removal. For example, an API deprecated in `0.29.0` can be removed in `0.32.0`. Always state both the deprecation version and the planned removal version.

- **Moved or renamed module**: a file at the old path that imports the public names from the new modules, lists them in `__all__` and calls `deprecate.deprecated_module` from `pydeprecate`, so the old path exports the same objects and warns when a name is read from it.
- **Module with no new home**: `supervision.utils.internal.warn_deprecated` in the deprecated module's `__init__.py`.
- **Renamed parameter**: the `supervision.utils.internal.deprecated_parameter` decorator.
- **Public function, method, or class**: `@deprecated` from `pydeprecate`.

<!-- --8<-- [end:style] -->

<!-- --8<-- [start:docs] -->

## Documentation

The documentation lives in the `docs` folder and is built with [mkdocs](https://www.mkdocs.org/). To preview it locally:

```bash
uv run --group docs mkdocs serve
```

Then open `http://127.0.0.1:8000` in your browser.

- New public functions and classes need an entry in the docs so the API reference is generated, and a reference in the `mkdocs.yml` navigation where applicable.
- CI runs the `python` blocks of `README.md` and `docs/` (changelog excluded) with `phmdoctest`. Put `<!--phmdoctest-skip-->` above a block that needs a model, file, network or optional package, and `<!--phmdoctest-share-names-->` above one whose names later blocks use. Blocks indented inside tabs and `{ .py }` fences are not run; `tests/test_docstring_examples.py` still checks that the `sv.` names in them, and in `src/` examples, exist, as far as that is known statically. To check locally: `uv run phmdoctest pyproject.toml`, then `MPLBACKEND=Agg uv run --extra metrics pytest doc-tests -k "not test_nothing_passes"`; without that variable a plot example can open a window and wait for you to close it.
- Add an entry under `## Pending` in [`docs/changelog.md`](https://github.com/roboflow/supervision/blob/develop/docs/changelog.md) for every functional change or bug fix, starting with a bold topic label (`**Detections**`, `**Masks and key points**`, `**Annotators**`, `**Video and utilities**` or `**Datasets and metrics**`). Skip it for lint-only, type-only (unless a public parameter or return annotation changes), formatting-only and documentation-only changes. The release owner moves entries to the topic pages in `docs/changelog/`.

## Cookbooks

We are always looking for new examples that help others solve a real problem. To add a cookbook:

- Create a new notebook in the [`docs/notebooks`](https://github.com/roboflow/supervision/tree/develop/docs/notebooks) folder.
- Add a link to it in [`docs/theme/cookbooks.html`](https://github.com/roboflow/supervision/blob/develop/docs/theme/cookbooks.html), with the notebook path, a title, labels, author and supervision version.
- Use the [Count Objects Crossing the Line](https://supervision.roboflow.com/develop/notebooks/count-objects-crossing-the-line/) cookbook as a template, including the "Open in Colab" button at the top.
- Pin the `supervision` version the notebook uses.
- Keep the notebook self-contained: include the download and installation commands for any external data or libraries.
- Annotate the code with comments, linking to the documentation of each tool you use.

To add a runnable example, create `examples/<name>/README.md` with an H1 title and an opening prose paragraph, next to the example's scripts. Once git tracks the folder it appears on the docs **Examples** tab on its own, with a card and a page, so there is nothing to add to `docs/theme/cookbooks.html` or `mkdocs.yml`. The page links each tracked file in the folder except the README itself, dot-prefixed paths and `preview.svg`, which becomes the card image. Run `git add examples/<name>` to preview it locally with `mkdocs serve`, because an untracked folder is never listed. A folder name that starts with `_` or `.` is skipped, and the names `index` and `README` are rejected.

<!-- --8<-- [end:docs] -->

<!-- --8<-- [start:tests] -->

## Tests

[`pytest`](https://docs.pytest.org/en/7.1.x/) runs the tests:

```bash
uv run pytest
uv run pytest --cov=supervision  # with coverage
```

### Test structure

Follow **Arrange-Act-Assert (AAA)**: one setup block, one action, one assertion group per test. Never put two independent actions in the same test.

**Class grouping:** Group two or more related tests into a class. The class name carries the unit under test; method names describe the expected outcome only, not the mechanism. A class holding a single test, with no setup and no further tests expected, is written as a plain test function instead, with the unit under test in the function name.

```python
class TestDetectionsWithNms:
    def test_keeps_highest_confidence_detection(self): ...
    def test_suppresses_lower_score_when_overlap_exceeds_threshold(self): ...
    def test_raises_when_confidence_missing(self): ...
```

**Extend before you add:** before writing a new test function, look for a test of the same behavior and add a case to its parametrization, or parametrize it. Write a separate test only when the arrange or assert steps really differ; a test body that branches on the case is a sign they do.

**Imports at module level:** put imports at the top of the test module. Keep an import inside a function only when the test depends on it being there:

- the import itself is under test, such as deprecated, moved or lazy-imported paths;
- it must run after the test patches `sys.modules` or the environment, or inside a subprocess;
- the test observes its side effect or warning;
- the dependency is optional and a module-level import would break collection (use `pytest.importorskip` where a skip is the right outcome).

**Share case-building code:** when tests repeat the same setup, such as building detections, writing a dataset or an image to `tmp_path`, or wrapping a custom annotator, move it into a private `_helper` function or a fixture. Keep it in the test module; move it to `conftest.py` or `tests/helpers.py` once a second module needs it. The helper holds the setup only: the values a test asserts on stay visible in the test or its parameters.

**Parametrize aggressively:** Two or more structurally identical tests should become a single `@pytest.mark.parametrize` test. Pass classes or factory functions, not instances of stateful objects, because parameters are built once at collection. Use bare strings, numbers, booleans, and `None` values. Use `pytest.param(..., id="semantic-slug")` when a case passes a function, object, or compound setup; needs a per-case mark; or would otherwise produce an unclear or empty ID. Never use a parallel `ids=[...]` list: co-locate an explicit ID with its arguments so it survives reordering. Move a trailing comment that only names a case into that ID; retain comments only when they explain a non-obvious invariant.

```python
@pytest.mark.parametrize(
    ("overlap_metric", "expected_keep"),
    [
        pytest.param(OverlapMetric.IOU, [True, True], id="iou-keeps-both"),
        pytest.param(OverlapMetric.IOS, [True, False], id="ios-suppresses-small"),
    ],
)
def test_overlap_metric_determines_suppression(
    overlap_metric: OverlapMetric, expected_keep: list[bool]
) -> None:
    """Small box inside large: IOU keeps both; IOS suppresses small."""
    ...
```

**Docstrings:** Every test function or method needs at least a one-line docstring, within the project line length configured in `pyproject.toml`. Describe the scenario, not the implementation.

### Reference parity tests

When tests claim parity with or compare results to a reference implementation or golden standard, compute the reference results using the live package on the same inputs rather than hardcoded expected values. Keep reference packages in the development dependency group; do not add them to runtime dependencies or optional extras.

> **Exception:** a reference package that is also a documented, opt-in runtime backend may additionally appear in an optional extra. Currently this covers only `pycocotools` in the `coco` extra, which backs `mask_rasterizer="pycocotools"`; test-only reference packages stay in the development group. Revisit this exception when the default rasterizer changes (no earlier than `0.35.0`), after deciding whether to port the algorithm natively or make `pycocotools` a core dependency.

### Doctests

An example that runs on a base install of `supervision`, with no optional extras, external files, network or devices, **must** be a doctest, so the test suite verifies it. Reviewers ask for the change when such an example is a plain ```` ```python ```` block.

Needing input is not a reason to skip the doctest when a few lines can stand in for it:

- Build arrays, `Detections`, `KeyPoints` or datasets in the example, and create small images with NumPy or Pillow.
- Replace a model with a stub callback that returns `sv.Detections`.
- Write files only inside `tempfile.TemporaryDirectory()`. Never use a hard-coded path such as `/tmp/...` or a path relative to the working directory.

Use a plain ```` ```python ```` block only when the example needs a third-party package or optional extra, model weights or an API key, a real input file that the example cannot create in a few lines (for example a video), the network, a display or camera, is intentionally incomplete pseudocode, or only shows the shape of a data structure that a doctest in the same docstring already exercises.

Doctests run as part of the test suite via `--doctest-modules` in `pyproject.toml`. The `ELLIPSIS` and `NORMALIZE_WHITESPACE` flags are enabled globally, so `...` matches any output fragment and minor whitespace differences are ignored.

```bash
uv run pytest --doctest-modules src/
```

Use the `Example:` section of a Google-style docstring and wrap the doctest in a ```` ```pycon ```` fence, with exactly one blank line before the closing fence (without it, the fence is read as expected output). The `check-doctest-fences` pre-commit hook rejects `>>>` lines outside a `pycon` fence and a wrong blank line. Prefix each input line with `>>>` and each continuation line with `...`, and place the expected output immediately after the last input line:

````python
def clip_boxes(xyxy: np.ndarray, resolution_wh: tuple) -> np.ndarray:
    """Clip bounding boxes to frame boundaries.

    Args:
        xyxy: Box coordinates as (N, 4) float array.
        resolution_wh: Frame size as (width, height).

    Returns:
        Clipped boxes as (N, 4) float array.

    Example:
        ```pycon
        >>> import numpy as np
        >>> import supervision as sv
        >>> boxes = np.array([[-10, -5, 120, 80]], dtype=np.float32)
        >>> sv.clip_boxes(boxes, resolution_wh=(100, 60))
        array([[ 0.,  0., 100.,  60.]], dtype=float32)

        ```
    """
````

Rules of thumb:

- **Print output**: write the printed string as expected output, without quotes.
- **`None` return**: no output line needed; suppress it with an assignment or `_ =`.
- **Large or variable arrays**: use `ELLIPSIS`, for example `array([...])`.
- **Integer arrays**: assert `.tolist()` when the dtype can differ between platforms or NumPy versions.
- **Unstable values**: do not assert timings, `dict` or `set` iteration order, or pixel measurements that depend on the OpenCV version. Assert a property that always holds, such as `fps >= 0.0`.
- **Errors**: show them with `Traceback (most recent call last):` followed by the exception line.
- **`# doctest: +SKIP`**: a last resort for genuinely non-runnable lines, such as a GPU-only call inside an otherwise runnable example. Prefer splitting the example into two blocks.

<!-- --8<-- [end:tests] -->

## License

By contributing, you agree that your contributions will be licensed under the [MIT license](../LICENSE.md).
