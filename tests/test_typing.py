"""AC-002: executor/context type agreement is enforced statically by mypy."""

from __future__ import annotations

from pathlib import Path

import mypy.api
import pytest

REPO = Path(__file__).resolve().parent.parent
FIXTURES = REPO / "tests" / "typing_fixtures"
CONFIG = REPO / "pyproject.toml"


def _run_mypy(target: Path, tmp_path: Path) -> tuple[str, int]:
    stdout, stderr, status = mypy.api.run(
        [
            "--config-file",
            str(CONFIG),
            "--cache-dir",
            str(tmp_path / "mypy-cache"),
            str(target),
        ]
    )
    return stdout + stderr, status


@pytest.mark.ac("AC-002")
def test_matching_executor_and_context_pass_mypy(tmp_path: Path) -> None:
    output, status = _run_mypy(FIXTURES / "matching.py", tmp_path)
    assert status == 0, output
    assert "Success" in output


@pytest.mark.ac("AC-002")
def test_mismatched_executor_context_fails_mypy_naming_types(tmp_path: Path) -> None:
    output, status = _run_mypy(FIXTURES / "mismatched.py", tmp_path)
    assert status != 0
    expected = (FIXTURES / "mismatched.expected.txt").read_text(encoding="utf-8").splitlines()
    for fragment in expected:
        if fragment.strip():
            assert fragment.strip() in output, output
