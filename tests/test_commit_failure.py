"""Commit faults on SQLiteStore: rollback before COMMIT, and a failure after a durable COMMIT.

Both variants use the private ``_before_commit`` / ``_after_commit`` seams of SQLiteStore,
so the fault lands inside the real write path and the file is reopened as a new store.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field

from statewalk import (
    RunBusyError,
    Runner,
    RunRow,
    RunStatus,
    SQLiteStore,
    StateExecutor,
    StateMachine,
    StepRow,
    TransitionRow,
    WorkflowContext,
)
from tests.conftest import FakeClock

LEASE = timedelta(hours=1)


class Trail(WorkflowContext):
    log: list[str] = Field(default_factory=list)


class Append(StateExecutor[Trail]):
    def __init__(self, name: str) -> None:
        self._name = name

    def execute(self, ctx: Trail) -> Trail:
        return ctx.model_copy(update={"log": [*ctx.log, self._name]})


def build_machine() -> StateMachine[Trail]:
    machine: StateMachine[Trail] = StateMachine("trail", context_type=Trail, start="a")
    machine.add_state("a", Append("a"), next=["b"])
    machine.add_state("b", Append("b"), next=["c"])
    machine.add_state("c", Append("c"))
    return machine


class FailBeforeCommit(SQLiteStore):
    """Raises inside the Nth commit's transaction, after all of its writes, before COMMIT.

    Also records the stored row and history after every successful commit, so the test can
    compare a reopened file against the state that existed before the failed commit.
    """

    def __init__(self, path: Path, run_id: str, fail_on: int) -> None:
        super().__init__(path)
        self._run_id = run_id
        self._fail_on = fail_on
        self.calls = 0
        self.snapshots: list[tuple[RunRow, list[StepRow], list[TransitionRow]]] = []

    def _before_commit(self, conn: Any) -> None:
        self.calls += 1
        if self.calls == self._fail_on:
            raise RuntimeError("injected fault before COMMIT")

    def _after_commit(self) -> None:
        row = self.get_run(self._run_id)
        assert row is not None
        steps, transitions = self.get_history(self._run_id)
        self.snapshots.append((row, steps, transitions))


class FailAfterCommit(SQLiteStore):
    """Lets the Nth commit reach the disk, then raises from ``_after_commit``."""

    def __init__(self, path: Path, fail_on: int) -> None:
        super().__init__(path)
        self._fail_on = fail_on
        self.calls = 0

    def _after_commit(self) -> None:
        self.calls += 1
        if self.calls == self._fail_on:
            raise RuntimeError("injected fault after COMMIT")


@pytest.mark.ac("AC-016")
def test_commit_fault_before_commit_rolls_back_to_the_previous_state(
    tmp_path: Path, clock: FakeClock
) -> None:
    path = tmp_path / "rollback.db"
    faulty = FailBeforeCommit(path, "tx-1", fail_on=2)
    runner = Runner(build_machine(), faulty, lease_duration=LEASE, clock=clock)

    with pytest.raises(RuntimeError, match="injected fault before COMMIT"):
        runner.run("tx-1", Trail())

    # The second commit failed: its steps, transitions and run update must all be absent.
    assert faulty.calls == 2 and len(faulty.snapshots) == 1
    before_row, before_steps, before_transitions = faulty.snapshots[0]

    reopened = SQLiteStore(path)
    row = reopened.get_run("tx-1")
    assert row is not None
    assert row.model_dump() == before_row.model_dump()
    assert row.context_json == before_row.context_json
    assert row.position == before_row.position
    assert row.revision == before_row.revision
    assert row.step_count == before_row.step_count

    steps, transitions = reopened.get_history("tx-1")
    assert steps == before_steps
    assert transitions == before_transitions
    assert len(steps) == 1 and len(transitions) == 1


@pytest.mark.ac("AC-016")
@pytest.mark.parametrize("variant", ["lease_expired", "force"])
def test_failure_after_durable_commit_leaves_a_leased_run_that_resumes(
    variant: str, tmp_path: Path, clock: FakeClock
) -> None:
    path = tmp_path / "after.db"
    faulty = FailAfterCommit(path, fail_on=2)
    runner = Runner(build_machine(), faulty, lease_duration=LEASE, clock=clock)

    with pytest.raises(RuntimeError, match="injected fault after COMMIT"):
        runner.run("tx-2", Trail())

    # The second commit is durable even though the call raised afterwards.
    stored = SQLiteStore(path).get_run("tx-2")
    assert stored is not None
    assert stored.status is RunStatus.RUNNING
    assert stored.lease_owner is not None
    assert stored.lease_expires_at is not None and stored.lease_expires_at > clock()
    assert stored.revision == 2
    assert len(SQLiteStore(path).get_history("tx-2")[0]) == 2

    resumer = Runner(build_machine(), SQLiteStore(path), lease_duration=LEASE, clock=clock)
    if variant == "force":
        done = resumer.resume("tx-2", force=True)
        assert done.status is RunStatus.COMPLETED
        return

    with pytest.raises(RunBusyError):
        resumer.resume("tx-2")
    assert resumer.get_run("tx-2").status is RunStatus.RUNNING

    clock.set(stored.lease_expires_at + timedelta(seconds=1))
    done = resumer.resume("tx-2")
    assert done.status is RunStatus.COMPLETED
    assert done.context.log == ["a", "b", "c"]
