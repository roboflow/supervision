"""Test the subprocess helper independently of the active OpenCV backend."""

from tests.helpers import run_without_opencv


class TestRunWithoutOpenCV:
    """Run snippets in a fresh interpreter with the native module blocked."""

    def test_cv2_import_raises_in_child(self) -> None:
        """Report the blocker error when a snippet imports OpenCV directly."""
        source = "import cv2"

        completed = run_without_opencv(source)

        assert completed.returncode == 1
        assert (
            completed.stderr.splitlines()[-1] == "ModuleNotFoundError: blocked for test"
        )

    def test_other_imports_and_env_overrides_reach_child(self) -> None:
        """Keep the source tree importable with a caller-provided environment."""
        source = (
            "from __future__ import annotations\n"
            "import os\n"
            "from supervision import _cv2\n"
            "print(os.environ['SV_TEST_VALUE'], _cv2.BACKEND_NAME)"
        )

        completed = run_without_opencv(
            source, env={"PYTHONPATH": "", "SV_TEST_VALUE": "child"}
        )

        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == "child fallback"
