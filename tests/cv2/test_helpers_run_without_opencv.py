"""Test the subprocess helper independently of the active OpenCV backend."""

from pathlib import Path

from tests import helpers


class TestRunWithoutOpenCV:
    """Run snippets in a fresh interpreter with the native module blocked."""

    def test_cv2_import_raises_in_child(self) -> None:
        """Report the blocker error when a snippet imports OpenCV directly."""
        source = "import cv2"

        completed = helpers.run_without_opencv(source)

        assert completed.returncode == 1
        assert (
            completed.stderr.splitlines()[-1] == "ModuleNotFoundError: blocked for test"
        )

    def test_other_imports_and_env_overrides_reach_child(self) -> None:
        """Import the checkout in a child with a caller-provided environment."""
        source = (
            "from __future__ import annotations\n"
            "import os\n"
            "import supervision\n"
            "from supervision import _cv2\n"
            "print(os.environ['SV_TEST_VALUE'], _cv2.BACKEND_NAME)\n"
            "print(supervision.__file__)"
        )

        completed = helpers.run_without_opencv(
            source, env={"PYTHONPATH": "", "SV_TEST_VALUE": "child"}
        )

        assert completed.returncode == 0, completed.stderr
        output, import_path = completed.stdout.splitlines()
        assert output == "child fallback"
        source_root = Path(helpers.__file__).resolve().parents[1] / "src"
        assert Path(import_path).resolve().is_relative_to(source_root)
