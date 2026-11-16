"""Process crash inside state 2 (AC-007).

The child runs states a and b; b calls ``os._exit(1)`` before it returns, so state a has
committed and state b has not. The parent then inspects the file and resumes in a new process,
either with ``force=True`` (lease still live) or after the lease expired (clock injected into
the child, no real waiting).
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from statewalk import Runner, RunStatus, SQLiteStore, StepKind
from tests.subproc import defs
from tests.subproc.launch import LATER, T0, T0_DT, raw_rows, run_worker

pytestmark = pytest.mark.subprocess

CRASH_EXIT = defs.CRASH_EXIT_CODE
ONE_HOUR = timedelta(hours=1)


def _crash_run(db: Path, run_id: str) -> None:
    crashed = run_worker("start", db, run_id, "--machine", "linear", "--crash", "--clock", T0)
    assert crashed.returncode == CRASH_EXIT, crashed.stderr
    assert crashed.stdout == ""  # os._exit runs no Python code, so nothing is printed


def _reader(db: Path) -> Runner[defs.Ctx]:
    return Runner(defs.build_machine("linear"), SQLiteStore(db), clock=lambda: T0_DT)


@pytest.mark.ac("AC-007")
def test_crash_in_state_two_leaves_running_row_with_state_one_checkpoint(tmp_path: Path) -> None:
    db = tmp_path / "crash.db"
    _crash_run(db, "crash-1")

    reader = _reader(db)
    info = reader.get_run("crash-1")
    assert info.status is RunStatus.RUNNING
    assert info.position == "b"
    assert info.step_count == 1
    assert info.lease_owner is not None
    # The lease taken at T0 is still live at T0 (expiry is T0 + 1 h).
    assert info.lease_expires_at == T0_DT + ONE_HOUR

    stored = SQLiteStore(db).get_run("crash-1")
    assert stored is not None
    assert defs.Ctx.model_validate_json(stored.context_json).log == ["a"]

    history = reader.history("crash-1")
    assert [(s.seq, s.kind, s.state) for s in history.steps] == [(1, StepKind.EXECUTOR, "a")]
    assert [(t.from_state, t.to_state) for t in history.transitions] == [("a", "b")]


@pytest.mark.ac("AC-007")
def test_live_lease_refuses_plain_resume_and_leaves_row_unchanged(tmp_path: Path) -> None:
    db = tmp_path / "live.db"
    _crash_run(db, "live-1")
    before = raw_rows(db, "live-1")

    refused = run_worker("resume", db, "live-1", "--machine", "linear", "--clock", T0)

    assert refused.returncode == 2, refused.stderr
    assert refused.error == "RunBusyError"
    assert refused.payload is not None and "leased until" in refused.payload["message"]
    assert raw_rows(db, "live-1") == before


@pytest.mark.ac("AC-007")
@pytest.mark.parametrize(
    "takeover",
    [
        pytest.param(("--force", "--clock", T0), id="force-with-live-lease"),
        pytest.param(("--clock", LATER), id="lease-expired"),
    ],
)
def test_interrupted_state_two_reruns_after_takeover(
    tmp_path: Path, takeover: tuple[str, ...]
) -> None:
    db = tmp_path / "rerun.db"
    _crash_run(db, "rerun-1")

    resumed = run_worker("resume", db, "rerun-1", "--machine", "linear", *takeover)

    assert resumed.returncode == 0, resumed.stderr
    assert resumed.payload is not None
    assert resumed.payload["status"] == "completed"
    assert resumed.payload["context"]["log"] == ["a", "b", "c"]

    reader = _reader(db)
    info = reader.get_run("rerun-1")
    assert info.status is RunStatus.COMPLETED
    assert info.step_count == 3

    history = reader.history("rerun-1")
    # State b ran exactly once in the history: the crashed attempt left no step record.
    assert [(s.seq, s.kind, s.state) for s in history.steps] == [
        (1, StepKind.EXECUTOR, "a"),
        (2, StepKind.EXECUTOR, "b"),
        (3, StepKind.EXECUTOR, "c"),
    ]
    assert all(s.error is None for s in history.steps)
    # The context in the row agrees with the last snapshot in history.
    assert history.steps[-1].context.log == ["a", "b", "c"]
    assert [s.context.log for s in history.steps] == [["a"], ["a", "b"], ["a", "b", "c"]]
    assert [(t.from_state, t.to_state) for t in history.transitions] == [("a", "b"), ("b", "c")]
