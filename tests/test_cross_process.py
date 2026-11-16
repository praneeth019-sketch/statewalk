"""Pause in one process, resume in another (AC-006), drift refusals (AC-008), history (AC-009).

Every run lives in a SQLite file under ``tmp_path``. Writes happen in child processes started
by ``tests.subproc.launch``; reads of raw bytes use a read-only connection.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from statewalk import Runner, SQLiteStore, StepKind
from tests.subproc import defs
from tests.subproc.launch import T0, T0_DT, Child, raw_rows, run_worker, write_raw

pytestmark = pytest.mark.subprocess

VALID = '{"approved": true, "note": "ok"}'
EXECUTOR = StepKind.EXECUTOR
WAIT = StepKind.WAIT
RESUME = StepKind.RESUME


def _start_at_gate(db: Path, run_id: str) -> None:
    started = run_worker("start", db, run_id, "--machine", "gate", "--clock", T0)
    assert started.returncode == 0, started.stderr
    assert started.payload is not None and started.payload["status"] == "waiting"


def _resume(db: Path, run_id: str, *extra: str) -> Child:
    return run_worker("resume", db, run_id, "--machine", "gate", "--clock", T0, *extra)


def _inspect(db: Path) -> Runner[defs.Ctx]:
    """A parent-side Runner used only for reads (history, get_run) on the same file."""
    return Runner(defs.build_machine("gate"), SQLiteStore(db), clock=lambda: T0_DT)


@pytest.mark.ac("AC-006")
def test_run_paused_in_one_process_completes_in_another(tmp_path: Path) -> None:
    db = tmp_path / "pause.db"
    paused = run_worker("start", db, "pause-1", "--machine", "gate", "--clock", T0)
    assert paused.returncode == 0, paused.stderr
    assert paused.payload is not None
    assert paused.payload["status"] == "waiting"
    assert paused.payload["position"] == "gate"
    assert paused.payload["expects"] == "tests.subproc.defs.Approval"
    assert paused.payload["context"]["log"] == ["prep"]

    # Process A has exited; a third process reads the waiting row.
    got = run_worker("get", db, "pause-1", "--machine", "gate", "--clock", T0)
    assert got.returncode == 0, got.stderr
    assert got.payload is not None and got.payload["info"]["status"] == "waiting"

    done = run_worker("resume", db, "pause-1", "--machine", "gate", "--clock", T0, "--input", VALID)
    assert done.returncode == 0, done.stderr
    assert done.payload is not None
    assert done.payload["status"] == "completed"
    assert done.payload["context"]["log"] == ["prep", "finish"]
    assert done.payload["context"]["approved"] is True
    assert done.payload["context"]["note"] == "ok"


INVALID_INPUTS = [
    pytest.param(None, id="missing"),
    pytest.param('[true, "ok"]', id="wrong-type-list"),
    pytest.param('{"approved": "maybe"}', id="invalid-value"),
    pytest.param('{"approved": true, "surprise": 1}', id="unexpected-field"),
]


@pytest.mark.ac("AC-006")
@pytest.mark.parametrize("supplied", INVALID_INPUTS)
def test_invalid_resume_input_is_refused_and_leaves_run_waiting(
    tmp_path: Path, supplied: str | None
) -> None:
    db = tmp_path / "invalid.db"
    _start_at_gate(db, "bad-1")
    before = raw_rows(db, "bad-1")
    extra = () if supplied is None else ("--input", supplied)

    refused = run_worker("resume", db, "bad-1", "--machine", "gate", "--clock", T0, *extra)

    assert refused.returncode == 2, refused.stderr
    assert refused.error == "InvalidResumeInputError"
    assert raw_rows(db, "bad-1") == before
    # A third process confirms the run is still waiting at the gate.
    got = run_worker("get", db, "bad-1", "--machine", "gate", "--clock", T0)
    assert got.payload is not None
    assert got.payload["info"]["status"] == "waiting"
    assert got.payload["info"]["position"] == "gate"


@pytest.mark.ac("AC-006")
def test_unknown_and_completed_ids_raise_their_errors(tmp_path: Path) -> None:
    db = tmp_path / "ids.db"
    _start_at_gate(db, "ids-1")

    unknown = run_worker(
        "resume", db, "no-such-run", "--machine", "gate", "--clock", T0, "--input", VALID
    )
    assert unknown.returncode == 2
    assert unknown.error == "RunNotFoundError"

    done = _resume(db, "ids-1", "--input", VALID)
    assert done.returncode == 0
    before = raw_rows(db, "ids-1")

    again = _resume(db, "ids-1", "--input", VALID)
    assert again.returncode == 2
    assert again.error == "RunNotResumableError"
    assert raw_rows(db, "ids-1") == before


DRIFT_CASES = [
    pytest.param("bumped", "current class has schema_version 2", id="schema-version-bump"),
    pytest.param("extra", "bump schema_version", id="same-version-schema-change"),
]


@pytest.mark.ac("AC-008")
@pytest.mark.parametrize(("variant", "message"), DRIFT_CASES)
def test_context_change_between_pause_and_resume_is_refused(
    tmp_path: Path, variant: str, message: str
) -> None:
    db = tmp_path / "drift.db"
    _start_at_gate(db, "drift-1")
    before = raw_rows(db, "drift-1")

    refused = run_worker(
        "resume",
        db,
        "drift-1",
        "--machine",
        "gate",
        "--variant",
        variant,
        "--clock",
        T0,
        "--input",
        VALID,
    )

    assert refused.returncode == 2, refused.stderr
    assert refused.error == "ContextVersionError"
    assert refused.payload is not None and message in refused.payload["message"]
    assert raw_rows(db, "drift-1") == before


@pytest.mark.ac("AC-008")
def test_unrestorable_stored_context_is_refused_and_row_is_untouched(tmp_path: Path) -> None:
    db = tmp_path / "corrupt.db"
    _start_at_gate(db, "corrupt-1")
    # Out-of-band damage: the stored context no longer validates as Ctx (log must be a list).
    write_raw(
        db,
        "UPDATE runs SET context_json = ? WHERE run_id = ?",
        ('{"log": "not-a-list", "approved": false, "note": ""}', "corrupt-1"),
    )
    before = raw_rows(db, "corrupt-1")

    refused = _resume(db, "corrupt-1", "--input", VALID)

    assert refused.returncode == 2
    assert refused.error == "ContextRestoreError"
    assert raw_rows(db, "corrupt-1") == before


@pytest.mark.ac("AC-009")
def test_history_after_cross_process_resume_matches_the_run(tmp_path: Path) -> None:
    db = tmp_path / "history.db"
    _start_at_gate(db, "hist-1")
    done = _resume(db, "hist-1", "--input", VALID)
    assert done.returncode == 0

    history = _inspect(db).history("hist-1")

    assert [s.kind for s in history.steps] == [EXECUTOR, WAIT, RESUME, EXECUTOR]
    assert [s.state for s in history.steps] == ["prep", "gate", "gate", "finish"]
    assert [s.seq for s in history.steps] == [1, 2, 3, 4]
    assert all(s.error is None for s in history.steps)
    resume_step = history.steps[2]
    assert resume_step.input == {"approved": True, "note": "ok"}
    # Every snapshot restores as the machine's context class.
    assert all(isinstance(s.context, defs.Ctx) for s in history.steps)
    assert [s.context.log for s in history.steps] == [
        ["prep"],
        ["prep"],
        ["prep"],
        ["prep", "finish"],
    ]
    assert history.steps[2].context.approved is True
    assert [(t.from_state, t.to_state) for t in history.transitions] == [
        ("prep", "gate"),
        ("gate", "finish"),
    ]

    untyped = _inspect(db).history("hist-1", typed=False)
    assert isinstance(untyped.steps[-1].context, dict)
    assert untyped.steps[-1].context["log"] == ["prep", "finish"]
