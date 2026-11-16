"""Two processes resume the same waiting run (AC-017).

Barrier mechanism. Each resume child takes an optional ``--barrier DIR``. Its
``Runner._after_read_hook`` (a test-only seam) creates ``DIR/ready-<pid>`` and then polls until
two ``ready-*`` files exist. Both children therefore read the run row before either one
commits, so the revision compare-and-set decides the outcome. Every poll has a timeout
(``BARRIER_TIMEOUT_S``): a broken barrier makes the child exit 4 and the test fails instead of
hanging. Each round uses its own directory under ``tmp_path``.

Variant 1 (both read, then commit) runs 20 rounds in one test to expose flakiness.
Variant 2 holds the winner's executor on a file barrier, so its lease is live when the loser
starts, and checks that the loser is refused by the lease, not by completion.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from statewalk import Runner, RunRow, RunStatus, SQLiteStore, StepKind
from tests.subproc import defs
from tests.subproc.launch import (
    T0,
    T0_DT,
    Child,
    finish,
    kill_if_running,
    raw_rows,
    run_worker,
    spawn_worker,
    wait_for_path,
)

pytestmark = pytest.mark.subprocess

RUN = "race-1"
RACE_ROUNDS = 20
ONE_HOUR = timedelta(hours=1)


def _setup_waiting(db: Path, machine: str) -> RunRow:
    """Create the run in-process (setup only) and return the stored row it waits on."""
    runner = Runner(defs.build_machine(machine), SQLiteStore(db), clock=lambda: T0_DT)
    result = runner.run(RUN, defs.Ctx())
    assert result.status is RunStatus.WAITING
    stored = SQLiteStore(db).get_run(RUN)
    assert stored is not None
    return stored


def _one_race(base: Path) -> None:
    base.mkdir(parents=True)
    db = base / "race.db"
    barrier = base / "barrier"
    barrier.mkdir()
    waiting = _setup_waiting(db, "terminal")

    extra = ("--machine", "terminal", "--clock", T0, "--barrier", str(barrier))
    first = spawn_worker(
        "resume", db, RUN, *extra, "--input", '{"approved": true, "note": "first"}'
    )
    second = spawn_worker(
        "resume", db, RUN, *extra, "--input", '{"approved": true, "note": "second"}'
    )
    try:
        outcomes = [finish(first), finish(second)]
    finally:
        kill_if_running(first)
        kill_if_running(second)

    detail = [(c.returncode, c.stdout, c.stderr) for c in outcomes]
    winners = [c for c in outcomes if c.returncode == 0]
    losers = [c for c in outcomes if c.returncode != 0]
    assert len(winners) == 1 and len(losers) == 1, detail
    winner, loser = winners[0], losers[0]
    assert loser.returncode == 2, detail
    assert loser.error == "RunBusyError", detail
    # Refused by the revision compare-and-set at commit, not by the lease check.
    assert loser.payload is not None
    assert "changed the run first" in loser.payload["message"], detail
    assert winner.payload is not None and winner.payload["status"] == "completed", detail

    # One commit won: the revision advanced once and the row is completed.
    stored = SQLiteStore(db).get_run(RUN)
    assert stored is not None
    assert stored.status is RunStatus.COMPLETED
    assert stored.revision == waiting.revision + 1
    # Wait and resume records do not count toward step_count, so the race leaves it unchanged.
    assert stored.step_count == waiting.step_count

    history = Runner(defs.build_machine("terminal"), SQLiteStore(db)).history(RUN)
    assert [s.kind for s in history.steps] == [StepKind.EXECUTOR, StepKind.WAIT, StepKind.RESUME]
    resumes = [s for s in history.steps if s.kind is StepKind.RESUME]
    assert len(resumes) == 1
    assert resumes[0].input["note"] == winner.payload["context"]["note"]


@pytest.mark.ac("AC-017")
def test_two_simultaneous_resumes_exactly_one_wins(tmp_path: Path) -> None:
    for round_no in range(RACE_ROUNDS):
        _one_race(tmp_path / f"round-{round_no:02d}")


@pytest.mark.ac("AC-017")
def test_late_loser_is_refused_by_the_live_lease_not_by_completion(tmp_path: Path) -> None:
    db = tmp_path / "late.db"
    _setup_waiting(db, "blocking")
    entered = tmp_path / "entered"
    release = tmp_path / "release"

    winner = spawn_worker(
        "resume",
        db,
        RUN,
        "--machine",
        "blocking",
        "--clock",
        T0,
        "--input",
        '{"approved": true, "note": "winner"}',
        "--hold-entered",
        str(entered),
        "--hold-release",
        str(release),
    )
    try:
        wait_for_path(entered, winner)
        leased = SQLiteStore(db).get_run(RUN)
        assert leased is not None
        assert leased.status is RunStatus.RUNNING
        assert leased.lease_owner is not None
        assert leased.lease_expires_at == T0_DT + ONE_HOUR

        late = run_worker(
            "resume",
            db,
            RUN,
            "--machine",
            "blocking",
            "--clock",
            T0,
            "--input",
            '{"approved": true, "note": "late"}',
        )
        assert late.returncode == 2, late.stderr
        assert late.error == "RunBusyError"
        assert late.error != "RunNotResumableError"
        assert late.payload is not None
        assert f"leased until {T0_DT + ONE_HOUR}" in late.payload["message"]

        release.touch()
        done: Child = finish(winner)
    finally:
        kill_if_running(winner)

    assert done.returncode == 0, done.stderr
    assert done.payload is not None
    assert done.payload["status"] == "completed"
    assert done.payload["context"]["note"] == "winner"
    assert done.payload["context"]["log"] == ["prep", "work", "finish"]

    history = Runner(defs.build_machine("blocking"), SQLiteStore(db)).history(RUN)
    assert [s.kind for s in history.steps] == [
        StepKind.EXECUTOR,
        StepKind.WAIT,
        StepKind.RESUME,
        StepKind.EXECUTOR,
        StepKind.EXECUTOR,
    ]
    assert [s.state for s in history.steps] == ["prep", "gate", "gate", "work", "finish"]
    assert [s.input for s in history.steps if s.kind is StepKind.RESUME] == [
        {"approved": True, "note": "winner"}
    ]
    # Exactly one RESUME record exists: the late loser wrote nothing.
    assert raw_rows(db, RUN)[0]
