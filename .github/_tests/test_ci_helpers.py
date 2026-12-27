"""Tests for the remaining standalone helper scripts under `.github/scripts`."""

from __future__ import annotations

from pathlib import Path

import augment_links
import pytest
from check_doctest_fences import _check_content
from pin_minimum_dependencies import main, pin_minimum
from verify_clean_wheel import _validate_manifest


class TestCheckContent:
    """Doctest fence validation used by the pre-commit hook."""

    @pytest.mark.parametrize(
        ("content", "expected_count"),
        [
            pytest.param("```pycon\n>>> len([1])\n1\n\n```\n", 0, id="well-formed"),
            pytest.param(">>> len([1])\n1\n", 1, id="prompt-outside-fence"),
            pytest.param(
                "```pycon\n>>> len([1])\n1\n```\n", 1, id="missing-blank-line"
            ),
            pytest.param("plain prose, no doctest\n", 0, id="no-doctest"),
        ],
    )
    def test_counts_violations(self, content: str, expected_count: int) -> None:
        """Each malformed doctest block yields exactly one violation."""
        violations = _check_content(content, Path("src/example.py"))

        assert len(violations) == expected_count

    def test_violation_names_the_file_and_line(self) -> None:
        """A violation is reported as `path:line: message` so editors can jump to it."""
        violations = _check_content(">>> len([1])\n1\n", Path("src/example.py"))

        assert violations[0].startswith("src/example.py:1: ")


class TestAugmentLinksInFile:
    """Rewriting of relative markdown links to absolute GitHub URLs."""

    @pytest.mark.parametrize(
        ("repo_kwargs", "expected_repo"),
        [
            pytest.param({}, "roboflow/supervision", id="defaults-to-upstream"),
            pytest.param(
                {"repo": "someone/supervision"}, "someone/supervision", id="given-fork"
            ),
        ],
    )
    def test_rewrites_a_link_to_an_existing_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        repo_kwargs: dict[str, str],
        expected_repo: str,
    ) -> None:
        """A link to a real file becomes a blob URL on the branch, in the given repo.

        A fork PR passes its fork because its branch does not exist upstream; without
        `repo` the links keep pointing at upstream.
        """
        repo_root = tmp_path / "repo"
        docs_dir = repo_root / "docs"
        docs_dir.mkdir(parents=True)
        target = repo_root / "LICENSE.md"
        target.write_text("MIT", encoding="utf-8")
        page = docs_dir / "page.md"
        page.write_text("see [license](../LICENSE.md)", encoding="utf-8")
        monkeypatch.setattr(augment_links, "get_repo_root", lambda: str(repo_root))

        augment_links.augment_links_in_file(str(page), branch="develop", **repo_kwargs)

        assert (
            page.read_text(encoding="utf-8")
            == f"see [license](https://github.com/{expected_repo}/blob/develop/LICENSE.md)"
        )

    def test_leaves_absolute_urls_untouched(self, tmp_path: Path) -> None:
        """Links that already point at a host are passed through unchanged."""
        page = tmp_path / "page.md"
        original = "see [docs](https://supervision.roboflow.com/latest/)"
        page.write_text(original, encoding="utf-8")

        augment_links.augment_links_in_file(str(page), branch="develop")

        assert page.read_text(encoding="utf-8") == original

    def test_ignores_non_markdown_files(self, tmp_path: Path) -> None:
        """Only `.md` files are processed; anything else is left alone."""
        script = tmp_path / "notes.txt"
        original = "see [license](LICENSE.md)"
        script.write_text(original, encoding="utf-8")

        augment_links.augment_links_in_file(str(script), branch="develop")

        assert script.read_text(encoding="utf-8") == original


def test_validate_manifest_rejects_an_incomplete_manifest(tmp_path: Path) -> None:
    """A manifest missing expected checks is a hard error, not a silent pass."""
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("# comment only\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected fallback manifest"):
        _validate_manifest(manifest)


class TestPinMinimum:
    """Pinning of ``>=`` lower bounds to ``==`` for minimum-version CI."""

    @pytest.mark.parametrize(
        ("requirement", "selected", "expected"),
        [
            pytest.param("numpy>=1.21.2", set(), "numpy==1.21.2", id="pins-all"),
            pytest.param(
                "pydeprecate>=0.9,<0.16", set(), "pydeprecate==0.9", id="drops-upper"
            ),
            pytest.param(
                "scipy[extra]>=1.10; python_version>='3.10'",
                set(),
                "scipy[extra]==1.10; python_version>='3.10'",
                id="keeps-extras-and-marker",
            ),
            pytest.param("numpy>=1.21.2", {"numpy"}, "numpy==1.21.2", id="selected"),
            pytest.param("pillow>=9.4", {"numpy"}, "pillow>=9.4", id="not-selected"),
            pytest.param("Py_YAML>=5.3", {"py-yaml"}, "Py_YAML==5.3", id="normalized"),
            pytest.param("tqdm<5", set(), "tqdm<5", id="no-lower-bound"),
        ],
    )
    def test_pins_requirement(
        self, requirement: str, selected: set[str], expected: str
    ) -> None:
        """Selected (or all) lower bounds become exact pins; the rest stay as is."""
        assert pin_minimum(requirement, selected) == expected

    @pytest.mark.parametrize(
        "requirement",
        [
            pytest.param("example>=1,!=1", id="excluded"),
            pytest.param("example>=1,!=1.0.*", id="excluded-wildcard"),
            pytest.param("example>=1,>1", id="strict-bound"),
            pytest.param("example>=1,>=2", id="higher-second-bound"),
        ],
    )
    def test_rejects_excluded_minimum(self, requirement: str) -> None:
        """A minimum that the full requirement excludes is not pinned."""
        with pytest.raises(ValueError, match="is excluded by"):
            pin_minimum(requirement, set())


class TestPinMinimumMain:
    """Command line that prints the pinned dependencies of a ``pyproject.toml``."""

    @pytest.fixture
    def pyproject(self, tmp_path: Path) -> Path:
        """Write a project with one core dependency and two optional extras."""
        path = tmp_path / "pyproject.toml"
        path.write_text(
            "[project]\n"
            'dependencies = ["numpy>=1.21.2"]\n'
            'optional-dependencies.coco = ["pycocotools>=2.0.11"]\n'
            'optional-dependencies.metrics = ["pandas>=2"]\n',
            encoding="utf-8",
        )
        return path

    @pytest.mark.parametrize(
        ("arguments", "expected"),
        [
            pytest.param([], ["numpy==1.21.2"], id="core-only"),
            pytest.param(
                ["--extra", "metrics"], ["numpy==1.21.2", "pandas==2"], id="one-extra"
            ),
            pytest.param(
                ["--extra", "coco", "--extra", "metrics"],
                ["numpy==1.21.2", "pycocotools==2.0.11", "pandas==2"],
                id="two-extras",
            ),
        ],
    )
    def test_prints_core_and_requested_extras(
        self,
        pyproject: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        arguments: list[str],
        expected: list[str],
    ) -> None:
        """Extras are printed after the core dependencies, only when requested."""
        monkeypatch.setattr(
            "sys.argv", ["pin", "--pyproject", str(pyproject), *arguments]
        )

        main()

        assert capsys.readouterr().out.splitlines() == expected

    def test_rejects_unknown_extra(
        self,
        pyproject: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A mistyped extra fails the command instead of being skipped."""
        monkeypatch.setattr(
            "sys.argv", ["pin", "--pyproject", str(pyproject), "--extra", "metric"]
        )

        with pytest.raises(SystemExit):
            main()

        assert "unknown extra 'metric'" in capsys.readouterr().err
